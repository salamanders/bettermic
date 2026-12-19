#!/usr/bin/env python3
"""
Reusable Pixel 4 fleet hardware QA & silent near-ultrasound bench tool.

Subcommands:
  build-probes     Synthesize verified inaudible 18.5-22.0 kHz ZC and multi-band 8x8 bench WAV probes.
  analyze-us-soak  Measure multi-chunk silent ultrasound clock drift (analytic-envelope GCC-PHAT),
                   quadratic thermal curvature, zero-drop continuity, and real-air audible leakage.
  analyze-8x8      Score all speakers, 3-ch mic capsules, Farina FR/THD, ultrasound SNR,
                   simultaneous play+record Wand health, and acoustic reciprocity.
  analyze-quiet    Audit per-capsule multi-band self-noise floors, charger coil-whine spurs,
                   and T7 passive ambient-noise cross-correlation.

Safety note:
  Restrict 18.5-22.0 kHz active ultrasound playback to adult-only, pet-free bench or lab sessions.
  Never emit active ultrasound around children or pets.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt


def parabolic_peak(y: np.ndarray, idx: int) -> float:
    """Sub-sample parabolic interpolation around peak index."""
    if idx <= 0 or idx >= len(y) - 1:
        return float(idx)
    y0, y1, y2 = float(y[idx - 1]), float(y[idx]), float(y[idx + 1])
    den = y0 - 2.0 * y1 + y2
    if abs(den) < 1e-18:
        return float(idx)
    return float(idx) + float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))


def band_gcc_phat(
    seg: np.ndarray,
    ref: np.ndarray,
    sr: int,
    f_lo: float,
    f_hi: float,
    analytic_envelope: bool = False,
    use_abs: bool = False,
) -> tuple[float, float]:
    """
    Band-masked GCC-PHAT correlation against a known reference waveform.

    Zeros all FFT bins outside [f_lo, f_hi] BEFORE PHAT magnitude whitening so
    out-of-band filter-edge transients cannot create fake edge spikes.
    When analytic_envelope=True, keeps only positive in-band frequencies and takes
    the complex envelope |ifft(R)| to eliminate 50 us (20 kHz) carrier-cycle hopping
    on narrowband near-ultrasound bursts.
    """
    n = 1 << (len(seg) + len(ref) - 1).bit_length()
    s0 = np.asarray(seg, dtype=np.float64) - float(np.mean(seg))
    r0 = np.asarray(ref, dtype=np.float64) - float(np.mean(ref))

    if analytic_envelope:
        freqs = np.fft.fftfreq(n, 1.0 / sr)
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        FS = np.fft.fft(s0, n=n)
        FR = np.fft.fft(r0, n=n)
        R = np.zeros(n, dtype=np.complex128)
        Rb = FS[mask] * np.conj(FR[mask])
        R[mask] = Rb / (np.abs(Rb) + 1e-12)
        cc = np.abs(np.fft.ifft(R, n=n))
    else:
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        FS = np.fft.rfft(s0, n=n)
        FR = np.fft.rfft(r0, n=n)
        R = np.zeros_like(FS)
        Rb = FS[mask] * np.conj(FR[mask])
        R[mask] = Rb / (np.abs(Rb) + 1e-12)
        cc = np.fft.irfft(R, n=n)

    valid = cc[: max(1, len(seg) - len(ref) + 1)]
    if use_abs and not analytic_envelope:
        valid = np.abs(valid)
    idx = int(np.argmax(valid))
    denom = float(np.median(np.abs(valid))) + 1e-12
    snr = float(valid[idx] / denom)
    return parabolic_peak(valid, idx), snr


def make_bandlimited_zc(
    n_samples: int,
    sr: int,
    f_lo: float,
    f_hi: float,
    taper_hz: float = 250.0,
    fade_ms: float = 20.0,
    root: int = 1,
    strict_highpass_hz: float | None = None,
    peak_amp: float = 0.80,
) -> np.ndarray:
    """Generate a smooth band-limited Zadoff-Chu (CAZAC) probe sequence."""
    n = np.arange(n_samples, dtype=np.float64)
    zc = np.exp(-1j * np.pi * float(root) * n * (n + 1.0) / float(n_samples))
    spec = np.fft.fft(zc)
    af = np.abs(np.fft.fftfreq(n_samples, 1.0 / sr))

    w_f = np.zeros(n_samples, dtype=np.float64)
    inner_lo = f_lo + taper_hz
    inner_hi = f_hi - taper_hz
    w_f[(af >= inner_lo) & (af <= inner_hi)] = 1.0
    lo_ramp = (af >= f_lo) & (af < inner_lo)
    hi_ramp = (af > inner_hi) & (af <= f_hi)
    if taper_hz > 0:
        w_f[lo_ramp] = 0.5 * (1.0 - np.cos(np.pi * (af[lo_ramp] - f_lo) / taper_hz))
        w_f[hi_ramp] = 0.5 * (1.0 + np.cos(np.pi * (af[hi_ramp] - inner_hi) / taper_hz))

    sig = np.real(np.fft.ifft(spec * w_f))
    fade = min(n_samples // 4, int(round(fade_ms * 1e-3 * sr)))
    win = np.ones(n_samples, dtype=np.float64)
    if fade > 0:
        win[:fade] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / fade))
        win[-fade:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade) / fade))
    sig *= win

    if strict_highpass_hz is not None:
        sos_hp = butter(10, strict_highpass_hz, btype="highpass", fs=sr, output="sos")
        sig = sosfiltfilt(sos_hp, sig)
        sig *= win

    sig = sig / (float(np.max(np.abs(sig))) + 1e-12) * peak_amp
    return sig


def build_probes(out_dir: Path, sr: int = 48000) -> dict:
    """Generate both the strictly-inaudible ultrasound probe and the 3.0 s multi-band 8x8 probe."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strictly-inaudible 18.5-22.0 kHz ZC burst (400 ms inside 1.0 s WAV)
    n_us = 19183  # prime (~0.3996 s)
    us_sig = make_bandlimited_zc(
        n_us,
        sr=sr,
        f_lo=18500.0,
        f_hi=22000.0,
        taper_hz=300.0,
        fade_ms=25.0,
        root=1,
        strict_highpass_hz=18200.0,
        peak_amp=0.80,
    )
    us_wav = np.zeros(sr, dtype=np.float64)
    us_wav[int(0.20 * sr) : int(0.20 * sr) + n_us] = us_sig

    # Verify audible leakage (< 17.5 kHz) is deeply suppressed
    F = np.abs(np.fft.rfft(us_wav)) ** 2
    ff = np.fft.rfftfreq(len(us_wav), 1.0 / sr)
    e_aud = float(np.sum(F[(ff >= 20.0) & (ff <= 17500.0)]))
    e_us = float(np.sum(F[(ff >= 18500.0) & (ff <= 22000.0)]))
    leak_db = 10.0 * np.log10((e_aud + 1e-30) / (e_us + 1e-30))
    if leak_db >= -70.0:
        raise RuntimeError(f"Ultrasound probe audible leakage too high: {leak_db:.1f} dB")

    sf.write(str(out_dir / "probe_silent_us_zc.wav"), us_wav.astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(out_dir / "silent_us_zc_ref.wav"), us_sig.astype(np.float32), sr, subtype="PCM_16")

    # 2. 3.0 s multi-band bench probe: Farina log sweep + ultrasound ZC + audible ZC
    sweep_dur = 1.5
    n_sw = int(round(sweep_dur * sr))
    f0, f1 = 50.0, 23500.0
    t_sw = np.arange(n_sw, dtype=np.float64) / sr
    k_sw = sweep_dur / np.log(f1 / f0)
    sw = np.sin(2.0 * np.pi * f0 * k_sw * (np.exp(t_sw / k_sw) - 1.0))
    fade_sw = int(0.015 * sr)
    sw[:fade_sw] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_sw) / fade_sw))
    sw[-fade_sw:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_sw) / fade_sw))
    sw *= 0.70

    n_au = 7199  # prime (~0.150 s)
    au_sig = make_bandlimited_zc(
        n_au,
        sr=sr,
        f_lo=300.0,
        f_hi=16000.0,
        taper_hz=150.0,
        fade_ms=10.0,
        root=7,
        strict_highpass_hz=None,
        peak_amp=0.75,
    )

    combo = np.zeros(int(3.0 * sr), dtype=np.float64)
    combo[int(0.10 * sr) : int(0.10 * sr) + n_sw] = sw
    combo[int(1.80 * sr) : int(1.80 * sr) + n_us] = us_sig
    combo[int(2.40 * sr) : int(2.40 * sr) + n_au] = au_sig

    sf.write(str(out_dir / "probe_hw_char.wav"), combo.astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(out_dir / "hw_sweep_ref.wav"), sw.astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(out_dir / "hw_zc_ultrasound_ref.wav"), us_sig.astype(np.float32), sr, subtype="PCM_16")
    sf.write(str(out_dir / "hw_zc_audible_ref.wav"), au_sig.astype(np.float32), sr, subtype="PCM_16")

    meta = {
        "sr": sr,
        "totalSec": 3.0,
        "silentUsAudibleLeakageDb": round(float(leak_db), 1),
        "sweep": {"startSec": 0.1, "durSec": sweep_dur, "f0": f0, "f1": f1, "samples": n_sw},
        "ultrasoundZc": {"startSec": 1.8, "samples": n_us, "bandHz": [18500, 22000]},
        "audibleZc": {"startSec": 2.4, "samples": n_au, "bandHz": [300, 16000]},
    }
    (out_dir / "probe_hw_char_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def farina_deconvolve(
    seg: np.ndarray, sweep_ref: np.ndarray, sr: int, f0: float = 50.0, f1: float = 23500.0
) -> dict:
    """Farina inverse-filter deconvolution separating linear IR from 2nd/3rd harmonics."""
    n_sw = len(sweep_ref)
    dur = n_sw / float(sr)
    t = np.arange(n_sw, dtype=np.float64) / sr
    inv = sweep_ref[::-1] * np.exp(-t * np.log(f1 / f0) / dur)
    inv /= np.sqrt(np.mean(inv ** 2) + 1e-18)

    nfft = 1 << (len(seg) + n_sw - 1).bit_length()
    ir = np.fft.irfft(np.fft.rfft(seg, n=nfft) * np.fft.rfft(inv, n=nfft), n=nfft)
    search = ir[n_sw - 1 : len(seg) + n_sw - 1]
    pk = int(np.argmax(np.abs(search)))
    pk_abs = (n_sw - 1) + pk

    lin_ir = ir[max(0, pk_abs - int(0.005 * sr)) : min(len(ir), pk_abs + int(0.035 * sr))]
    dt2 = int(round(dur * np.log(2.0) / np.log(f1 / f0) * sr))
    dt3 = int(round(dur * np.log(3.0) / np.log(f1 / f0) * sr))
    h_win = int(0.020 * sr)

    def energy_around(center: int) -> float:
        lo = max(0, center - h_win // 2)
        hi = min(len(ir), center + h_win // 2)
        return float(np.sum(ir[lo:hi] ** 2)) if hi > lo else 1e-18

    e_lin = energy_around(pk_abs)
    e_h2 = energy_around(pk_abs - dt2)
    e_h3 = energy_around(pk_abs - dt3)
    thd_db = 10.0 * np.log10((e_h2 + e_h3 + 1e-18) / (e_lin + 1e-18))

    n_ir_fft = 4096
    spec = np.abs(np.fft.rfft(lin_ir, n=n_ir_fft))
    freqs = np.fft.rfftfreq(n_ir_fft, 1.0 / sr)
    band_centers = [
        80, 125, 200, 250, 350, 500, 1000, 2000, 4000, 8000,
        12000, 16000, 18000, 19000, 20000, 21000, 22000, 23000,
    ]
    bands_db = {}
    for fc in band_centers:
        bw = fc * 0.12 if fc < 16000 else 500.0
        mask = (freqs >= fc - bw) & (freqs <= fc + bw)
        val = float(np.sqrt(np.mean(spec[mask] ** 2) + 1e-24)) if np.any(mask) else 1e-12
        bands_db[str(fc)] = round(20.0 * np.log10(val), 2)

    ref_1k = bands_db["1000"]
    bands_rel_1k = {k: round(v - ref_1k, 2) for k, v in bands_db.items()}
    return {
        "pkSample": pk_abs - (n_sw - 1),
        "thdDb": round(float(thd_db), 1),
        "bandsRawDb": bands_db,
        "bandsRel1kDb": bands_rel_1k,
        "spec": spec,
        "freqs": freqs,
    }


def quiet_spectrum_audit(sig_1d: np.ndarray, sr: int) -> dict:
    """Compute multi-band RMS floors (dBFS) and strongest >500 Hz tonal spur (coil whine check)."""
    x = np.asarray(sig_1d, dtype=np.float64) - float(np.mean(sig_1d))
    n_blk = len(x) // sr
    if n_blk < 1:
        rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(x ** 2) + 1e-18)))
        return {
            "broadbandDbfs": round(rms_db, 2),
            "subBassDbfs": round(rms_db, 2),
            "speechDbfs": round(rms_db, 2),
            "hfDbfs": round(rms_db, 2),
            "ultrasoundDbfs": round(rms_db, 2),
            "spurHz": 0.0,
            "spurPromDb": 0.0,
        }

    win = np.hanning(sr)
    win_norm = float(np.sum(win ** 2))
    freqs = np.fft.rfftfreq(sr, 1.0 / sr)
    psd = np.zeros(len(freqs), dtype=np.float64)
    for b in range(n_blk):
        seg = x[b * sr : (b + 1) * sr] * win
        psd += (np.abs(np.fft.rfft(seg)) ** 2) / win_norm
    psd /= float(n_blk)

    scale = 2.0 / float(sr)

    def band_db(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        return round(float(10.0 * np.log10(scale * float(np.sum(psd[m])) + 1e-30)), 2)

    m_spur = (freqs >= 500.0) & (freqs <= 22000.0)
    ps, fs = psd[m_spur], freqs[m_spur]
    med = float(np.median(ps)) + 1e-30
    idx = int(np.argmax(ps))
    return {
        "broadbandDbfs": round(float(20.0 * np.log10(float(np.sqrt(np.mean(x ** 2) + 1e-18)))), 2),
        "subBassDbfs": band_db(50.0, 200.0),
        "speechDbfs": band_db(300.0, 8000.0),
        "hfDbfs": band_db(8000.0, 16000.0),
        "ultrasoundDbfs": band_db(18500.0, 22000.0),
        "spurHz": round(float(fs[idx]), 1),
        "spurPromDb": round(float(10.0 * np.log10((ps[idx] + 1e-30) / med)), 1),
    }


def _load_concat_chunks(phone_dir: Path) -> tuple[np.ndarray, int]:
    chunks = sorted(phone_dir.glob("audio_*.wav"))
    if not chunks:
        chunks = sorted(phone_dir.glob("audio_*.flac"))
    if not chunks:
        raise FileNotFoundError(f"No audio_*.wav or audio_*.flac in {phone_dir}")
    parts = [sf.read(str(p), dtype="float64", always_2d=True)[0] for p in chunks]
    return np.concatenate(parts, axis=0), len(chunks)


def analyze_us_soak(
    session_dir: Path,
    ref_path: Path,
    tx_serial: str,
    first_burst_max_sec: float = 7.0,
    self_template: bool = True,
) -> dict:
    """
    Analyze a multi-chunk silent 18.5-22.0 kHz ultrasound clock-curvature soak.

    When self_template=True, tracks bursts 1..N against each RX phone's own
    multipath-colored burst 0 (with +60 ms echo tail) instead of the dry reference.
    Across real 3-5 m rooms, this eliminates narrowband multipath peak hopping
    (cutting RMS error from >9 ms down to 1-11 us).
    """
    ref, sr = sf.read(str(ref_path), dtype="float64")
    schedule = json.loads((session_dir / "burst_schedule.json").read_text(encoding="utf-8"))
    serials = sorted(
        p.name for p in session_dir.iterdir()
        if p.is_dir() and (any(p.glob("audio_*.wav")) or any(p.glob("audio_*.flac")))
    )
    if tx_serial not in serials:
        raise ValueError(f"TX serial {tx_serial} not found in {session_dir} (found {serials})")

    t_sched0 = float(schedule[0]["approxSec"])
    arrivals: dict[str, np.ndarray] = {}
    snrs_map: dict[str, list[float]] = {}
    best_ch: dict[str, int] = {}
    chunks_count: dict[str, int] = {}
    tx_aud_during: list[float] = []
    tx_aud_quiet: list[float] = []

    for s in serials:
        audio, nchunks = _load_concat_chunks(session_dir / s)
        chunks_count[s] = nchunks
        search_end = min(len(audio), int(round(first_burst_max_sec * sr)))
        b0_res = [
            band_gcc_phat(audio[:search_end, c], ref, sr, 18500.0, 22000.0, analytic_envelope=True)
            for c in range(audio.shape[1])
        ]
        c_best = int(np.argmax([r[1] for r in b0_res]))
        best_ch[s] = c_best
        b0_samp = b0_res[c_best][0]
        s_off = b0_samp / sr - t_sched0

        # Build per-phone multipath-colored template from burst 0 when tracking across real rooms
        tpl = ref
        tpl_pre = 0
        if self_template and s != tx_serial:
            tpl_pre = min(int(round(b0_samp)), int(0.005 * sr))
            tpl_end = min(len(audio), int(round(b0_samp)) + len(ref) + int(0.060 * sr))
            if tpl_end - (int(round(b0_samp)) - tpl_pre) > len(ref):
                tpl = audio[int(round(b0_samp)) - tpl_pre : tpl_end, c_best]

        arr_s = []
        snr_s = []
        for b in schedule:
            t_exp = float(b["approxSec"]) + s_off
            i0 = max(0, int(round((t_exp - 0.8) * sr)))
            i1 = min(len(audio), int(round((t_exp + 1.2) * sr)))
            if i1 - i0 <= len(tpl) + 10:
                arr_s.append(np.nan)
                snr_s.append(0.0)
                continue
            seg = audio[i0:i1, c_best]
            lag, snr = band_gcc_phat(seg, tpl, sr, 18500.0, 22000.0, analytic_envelope=True)
            arr_s.append(i0 + lag + tpl_pre if snr > 8.0 else np.nan)
            snr_s.append(snr)

            if s == tx_serial and snr > 8.0:
                b0 = int(round(lag))
                b1 = min(len(seg), b0 + len(ref))
                q0 = max(0, b0 - int(0.6 * sr))
                q1 = q0 + len(ref)
                if b1 - b0 == len(ref) and q1 <= len(seg):
                    ff = np.fft.rfftfreq(len(ref), 1.0 / sr)
                    m_aud = (ff >= 100.0) & (ff <= 16000.0)
                    p_dur = float(np.mean(np.abs(np.fft.rfft(seg[b0:b1]))[m_aud] ** 2))
                    p_qui = float(np.mean(np.abs(np.fft.rfft(seg[q0:q1]))[m_aud] ** 2))
                    tx_aud_during.append(10.0 * np.log10(p_dur + 1e-30))
                    tx_aud_quiet.append(10.0 * np.log10(p_qui + 1e-30))

        arrivals[s] = np.array(arr_s, dtype=np.float64)
        snrs_map[s] = snr_s

    tx_arr = arrivals[tx_serial]
    tx_sec = (tx_arr - np.nanmin(tx_arr)) / sr
    rx_results = {}
    for s in serials:
        if s == tx_serial:
            continue
        rx_arr = arrivals[s]
        valid = np.isfinite(tx_arr) & np.isfinite(rx_arr)
        t_v = tx_sec[valid]
        dt_us = (rx_arr[valid] - tx_arr[valid]) / sr * 1e6
        dt_us = dt_us - dt_us[0]

        p1 = np.polyfit(t_v, dt_us, 1)
        r1 = dt_us - np.polyval(p1, t_v)
        p2 = np.polyfit(t_v, dt_us, 2)
        r2 = dt_us - np.polyval(p2, t_v)
        t_mid = 0.5 * (t_v[0] + t_v[-1])
        mid_curv = float(np.polyval(p2, t_mid) - np.polyval(p1, t_mid))
        max_jump = float(np.max(np.abs(np.diff(r2)))) if len(r2) > 1 else 0.0

        meta_p = session_dir / s / "meta.json"
        pid = json.loads(meta_p.read_text(encoding="utf-8")).get("phoneId", s) if meta_p.is_file() else s
        good_snrs = [v for v in snrs_map[s] if v > 8.0]
        rx_results[s] = {
            "phoneId": pid,
            "chunks": chunks_count[s],
            "bestCh": best_ch[s],
            "detectedBursts": int(np.sum(valid)),
            "totalBursts": len(schedule),
            "medUsEnvPhat": round(float(np.median(good_snrs)), 1) if good_snrs else 0.0,
            "sroPpmVsTx": round(float(p1[0]), 3),
            "linearRmsUs": round(float(np.sqrt(np.mean(r1 ** 2))), 2),
            "quadraticRmsUs": round(float(np.sqrt(np.mean(r2 ** 2))), 2),
            "midpointCurvatureUs": round(mid_curv, 2),
            "maxStepJumpUs": round(max_jump, 2),
            "zeroDroppedSamples": bool(max_jump < 20.83),
        }

    aud_delta_db = float(np.median(np.array(tx_aud_during) - np.array(tx_aud_quiet))) if tx_aud_during else 0.0
    out = {
        "session": session_dir.name,
        "txSerial": tx_serial,
        "txChunks": chunks_count[tx_serial],
        "burstCount": len(schedule),
        "txAudibleLeakageDeltaDb": round(aud_delta_db, 2),
        "rxPhones": rx_results,
    }
    (session_dir / "silent_us_soak_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def analyze_quiet(session_dir: Path, max_t7_sec: int = 240, max_t7_phones: int = 8) -> dict:
    """Audit all mic capsules' multi-band self-noise floors and run T7 passive cross-correlation."""
    serials = sorted(
        p.name for p in session_dir.iterdir()
        if p.is_dir() and (any(p.glob("audio_*.wav")) or any(p.glob("audio_*.flac")))
    )
    sr = 48000
    noise_scores = {}
    ch0_sigs = {}

    for s in serials:
        audio, _ = _load_concat_chunks(session_dir / s)
        meta_p = session_dir / s / "meta.json"
        pid = json.loads(meta_p.read_text(encoding="utf-8")).get("phoneId", s) if meta_p.is_file() else s
        # Use up to 60 s from the middle for Welch PSD audit
        start = min(max(0, len(audio) // 4), max(0, len(audio) - 60 * sr))
        seg = audio[start : min(len(audio), start + 60 * sr)]
        noise_scores[s] = {
            "phoneId": pid,
            "capsules": [quiet_spectrum_audit(seg[:, c], sr) for c in range(audio.shape[1])],
        }
        t7_len = min(len(audio), max_t7_sec * sr)
        ch0_sigs[s] = audio[:t7_len, 0]

    # T7 passive ambient-noise cross-correlation (200-4000 Hz, 4 s whitened blocks)
    t7_pairs = []
    sub_serials = serials[:max_t7_phones]
    blk = 4 * sr
    nfft = 1 << (2 * blk - 1).bit_length()
    ff = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = (ff >= 200.0) & (ff <= 4000.0)
    max_lag = int(0.5 * sr)

    for a, b in combinations(sub_serials, 2):
        n_common = min(len(ch0_sigs[a]), len(ch0_sigs[b]))
        n_blks = n_common // blk
        if n_blks < 1:
            continue
        acc = np.zeros(len(ff), dtype=np.complex128)
        for k in range(n_blks):
            xa = ch0_sigs[a][k * blk : (k + 1) * blk]
            xb = ch0_sigs[b][k * blk : (k + 1) * blk]
            FA = np.fft.rfft(xa - float(np.mean(xa)), n=nfft)
            FB = np.fft.rfft(xb - float(np.mean(xb)), n=nfft)
            R = FA[band] * np.conj(FB[band])
            acc[band] += R / (np.abs(R) + 1e-12)
        cc = np.fft.irfft(acc, n=nfft)
        lags = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
        idx = int(np.argmax(np.abs(lags)))
        lag_ms = (idx - max_lag) / sr * 1000.0
        snr = float(np.abs(lags[idx]) / (float(np.median(np.abs(lags))) + 1e-12))
        t7_pairs.append({"pair": [a, b], "peakToMedian": round(snr, 1), "lagMs": round(lag_ms, 3)})

    out = {"session": session_dir.name, "noiseAudit": noise_scores, "t7PassivePairs": t7_pairs}
    (session_dir / "quiet_audit_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def analyze_8x8(session_dir: Path, probes_dir: Path) -> dict:
    """Run full N x N round-robin hardware scorecard (speakers, 24 mics, ultrasound, Wand, reciprocity)."""
    sweep_ref, sr = sf.read(str(probes_dir / "hw_sweep_ref.wav"), dtype="float64")
    zc_us_ref, _ = sf.read(str(probes_dir / "hw_zc_ultrasound_ref.wav"), dtype="float64")
    zc_au_ref, _ = sf.read(str(probes_dir / "hw_zc_audible_ref.wav"), dtype="float64")
    slots = json.loads((session_dir / "roundrobin_slots.json").read_text(encoding="utf-8"))

    serials = [s["hwSerial"] for s in slots]
    audios, phone_ids = {}, {}
    for s in serials:
        audios[s], _ = _load_concat_chunks(session_dir / s)
        meta_p = session_dir / s / "meta.json"
        phone_ids[s] = json.loads(meta_p.read_text(encoding="utf-8")).get("phoneId", s) if meta_p.is_file() else s

    quiet_stats = {
        s: [quiet_spectrum_audit(audios[s][: min(len(audios[s]), 4 * sr), c], sr) for c in range(audios[s].shape[1])]
        for s in serials
    }

    matrix: dict[str, dict] = {tx: {} for tx in serials}
    us_snrs, au_snrs = [], []
    rx_specs = {}
    self_rec = {}

    for slot in slots:
        tx = slot["hwSerial"]
        t0 = float(slot["approxStartSec"])
        i_lo = max(0, int((t0 - 0.5) * sr))
        i_hi = int((t0 + 4.5) * sr)

        for rx in serials:
            a = audios[rx]
            seg_all = a[i_lo : min(len(a), i_hi)]
            if len(seg_all) < int(3.0 * sr):
                continue

            far = farina_deconvolve(seg_all[:, 0], sweep_ref, sr, 50.0, 23500.0)
            spec, freqs = far.pop("spec"), far.pop("freqs")
            band_m = (freqs >= 300.0) & (freqs <= 10000.0)
            rx_specs[(tx, rx)] = np.log10(spec[band_m] + 1e-12)

            sweep_start = far["pkSample"]
            est_us = sweep_start + int(round(1.70 * sr))
            est_au = sweep_start + int(round(2.30 * sr))

            ch_info = []
            best_au_snr, best_us_snr = -1.0, 0.0
            for c in range(seg_all.shape[1]):
                sig_c = seg_all[:, c]
                peak_db = round(20.0 * np.log10(float(np.max(np.abs(sig_c))) + 1e-12), 2)
                clips = int(np.sum(np.abs(sig_c) >= 0.999))

                a0 = max(0, est_au - int(0.15 * sr))
                a1 = min(len(sig_c), est_au + len(zc_au_ref) + int(0.15 * sr))
                au_lag, au_snr = (
                    band_gcc_phat(sig_c[a0:a1], zc_au_ref, sr, 300.0, 16000.0, analytic_envelope=False)
                    if a1 - a0 > len(zc_au_ref) + 10
                    else (0.0, 0.0)
                )
                au_lag += a0

                u0 = max(0, est_us - int(0.15 * sr))
                u1 = min(len(sig_c), est_us + len(zc_us_ref) + int(0.15 * sr))
                _, us_snr = (
                    band_gcc_phat(sig_c[u0:u1], zc_us_ref, sr, 18500.0, 22000.0, analytic_envelope=True)
                    if u1 - u0 > len(zc_us_ref) + 10
                    else (0.0, 0.0)
                )

                bi0 = max(0, int(round(au_lag)))
                bi1 = min(len(sig_c), bi0 + len(zc_au_ref))
                b_rms_db = round(20.0 * np.log10(float(np.sqrt(np.mean(sig_c[bi0:bi1] ** 2) + 1e-18))), 2)
                ch_info.append(
                    {
                        "ch": c,
                        "peakDbfs": peak_db,
                        "clips": clips,
                        "burstRmsDbfs": b_rms_db,
                        "auPhat": round(au_snr, 1),
                        "usEnvPhat": round(us_snr, 1),
                    }
                )
                if au_snr > best_au_snr:
                    best_au_snr = au_snr
                    best_us_snr = us_snr

            matrix[tx][rx] = {
                "auPhat": round(best_au_snr, 1),
                "usEnvPhat": round(best_us_snr, 1),
                "thdDb": far["thdDb"],
                "bandsRel1kDb": far["bandsRel1kDb"],
                "channels": ch_info,
            }
            if tx != rx:
                au_snrs.append(best_au_snr)
                us_snrs.append(best_us_snr)
            else:
                self_rec[tx] = {
                    "phoneId": phone_ids[tx],
                    "peakDbfs": [c["peakDbfs"] for c in ch_info],
                    "clips": [c["clips"] for c in ch_info],
                    "auPhat": [c["auPhat"] for c in ch_info],
                    "usEnvPhat": [c["usEnvPhat"] for c in ch_info],
                    "thdDb": far["thdDb"],
                }

    recip_corrs = [
        float(np.corrcoef(rx_specs[(a, b)], rx_specs[(b, a)])[0, 1])
        for a, b in combinations(serials, 2)
        if (a, b) in rx_specs and (b, a) in rx_specs
    ]
    all_bands = list(next(iter(next(iter(matrix.values())).values()))["bandsRel1kDb"].keys())
    fleet_fr = {
        k: round(
            float(
                np.median(
                    [matrix[tx][rx]["bandsRel1kDb"][k] for tx in serials for rx in serials if tx != rx and rx in matrix[tx]]
                )
            ),
            1,
        )
        for k in all_bands
    }

    out = {
        "session": session_dir.name,
        "phonesCount": len(serials),
        "crossPathsCount": len(au_snrs),
        "ultrasound18p5_22kHz": {
            "medEnvPhat": round(float(np.median(us_snrs)), 1) if us_snrs else 0.0,
            "minEnvPhat": round(float(np.min(us_snrs)), 1) if us_snrs else 0.0,
            "pathsAbove8x": int(sum(1 for v in us_snrs if v > 8.0)),
        },
        "audible0p3_16kHz": {
            "medPhat": round(float(np.median(au_snrs)), 1) if au_snrs else 0.0,
            "minPhat": round(float(np.min(au_snrs)), 1) if au_snrs else 0.0,
        },
        "reciprocity300_10kHzCorr": {
            "median": round(float(np.median(recip_corrs)), 3) if recip_corrs else 0.0,
            "min": round(float(np.min(recip_corrs)), 3) if recip_corrs else 0.0,
            "max": round(float(np.max(recip_corrs)), 3) if recip_corrs else 0.0,
        },
        "fleetMedianFreqResponseRel1kDb": fleet_fr,
        "selfRecordingWandCheck": self_rec,
        "quietBaseline": quiet_stats,
    }
    (session_dir / "hw_8x8_scorecard.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pixel 4 fleet hardware QA & silent ultrasound bench tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-probes", help="Synthesize verified silent ultrasound & multi-band bench probes.")
    p_build.add_argument("--out", type=Path, default=Path("recordings/probes"))

    p_us = sub.add_parser("analyze-us-soak", help="Analyze silent 18.5-22.0 kHz ultrasound clock soak.")
    p_us.add_argument("session_dir", type=Path)
    p_us.add_argument("--ref", type=Path, default=Path("recordings/probes/silent_us_zc_ref.wav"))
    p_us.add_argument("--tx", required=True, help="Hardware serial / folder name of transmitting phone.")
    p_us.add_argument("--first-burst-max-sec", type=float, default=7.0)
    p_us.add_argument("--dry-ref", action="store_true", help="Disable self-template multipath tracking.")

    p_8x8 = sub.add_parser("analyze-8x8", help="Analyze N x N round-robin hardware characterization capture.")
    p_8x8.add_argument("session_dir", type=Path)
    p_8x8.add_argument("--probes-dir", type=Path, default=Path("recordings/probes"))

    p_q = sub.add_parser("analyze-quiet", help="Audit 24-mic self-noise floors, coil whine spurs, and T7 tomography.")
    p_q.add_argument("session_dir", type=Path)
    p_q.add_argument("--max-t7-sec", type=int, default=240)

    args = parser.parse_args(argv)
    if args.cmd == "build-probes":
        res = build_probes(args.out)
    elif args.cmd == "analyze-us-soak":
        res = analyze_us_soak(args.session_dir, args.ref, args.tx, args.first_burst_max_sec, self_template=not args.dry_ref)
    elif args.cmd == "analyze-8x8":
        res = analyze_8x8(args.session_dir, args.probes_dir)
    elif args.cmd == "analyze-quiet":
        res = analyze_quiet(args.session_dir, args.max_t7_sec)
    else:
        return 2

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
