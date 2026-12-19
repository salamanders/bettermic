#!/usr/bin/env python3
"""
BetterMic Stage 1-3 Multi-Phone Acoustic Physics Engine (swarm_geometry.py)

Performs:
  Stage 1: Unsynchronized 3D Acoustic Self-Calibration (Acoustic SLAM) fusing
           loop-closed inter-phone TDOAs, Sabine direct+diffuse ILD, hardware
           crystal skew (timestamps.csv), and sharp-impulse within-phone 3-mic
           IMU-anchored bearings -> rigid sample-synchronized 3P-mic wavefield.
  Stage 2: Room Acoustics Mapping from natural impulsive probes (frequency-
           dependent RT60(f), EDT, per-location DRR, Sabine critical distance,
           and diffuse-field per-capsule coloration EQ).
  Stage 3: Continuous 3D Motion Trajectory Tracking via GPU 3D SRP-PHAT +
           Sabine ILD likelihood smoothed with a forward-backward RTS Kalman
           smoother.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, csd, fftconvolve, filtfilt, find_peaks, iirnotch, sosfiltfilt, welch

C_SOUND = 343.0
PIXEL4_MIC_LEN_M = 0.142
PIXEL4XL_MIC_LEN_M = 0.155
_SINC_LUT_CACHE: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray]] = {}


@dataclass
class PhoneRecord:
    name: str
    short_name: str
    path: Path
    audio: np.ndarray          # (N_i, C_i) float32
    sr: int
    ppm_hw: float              # legacy intra-phone timestamps.csv diagnostic only (NOT inter-phone SRO)
    ts_max_resid_ms: float
    meta: dict
    R_p2w: np.ndarray          # (3, 3) phone-frame -> World ENU
    top_dir_w: np.ndarray      # (3,) Bottom->Top unit vector in World ENU
    screen_dir_w: np.ndarray   # (3,) Screen normal in World ENU
    mic_len_m: float
    is_flat: bool
    mag_ut: float = 50.0       # measured magnetometer norm in uT (indoor hard-iron diagnostic)


@dataclass
class GeometrySolution:
    phone_pos_enu: np.ndarray       # (P, 3) meters in World ENU
    capsule_pos_enu: np.ndarray     # (P, 3, 3) meters per capsule (Top=ch0, Back=ch1, Bottom=ch2)
    clock_offset_s: np.ndarray      # (P,) residual hardware clock offset in seconds
    coarse_shift_samp: np.ndarray   # (P,) initial coarse integer shift
    ppm_rel: np.ndarray             # (P,) solved acoustic inter-phone SRO relative to ref (ppm)
    mic_gain_db: np.ndarray         # (P,) static mic gain offset in dB
    critical_dist_m: float          # Sabine critical distance D_c
    event_times_s: np.ndarray       # (K,) ref-timeline times of SLAM events
    event_pos_enu: np.ndarray       # (K, 3) solved 3D event positions
    tdoa_median_ms: float
    tdoa_p90_ms: float
    tdoa_inlier_pct: float
    val_tdoa_median_ms: float       # held-out 20% cross-validation TDOA error
    ild_corr_full: float
    ild_corr_pure_dist: float
    ild_mae_db: float
    blind_imu_corr: float
    blind_imu_rmse_us: float
    joint_imu_corr: float
    joint_imu_rmse_us: float
    yaw_bias_deg: float
    n_tdoa_edges: int
    n_imu_obs: int
    lower_bound_dist_m: np.ndarray  # (P, P) model-free triangle-inequality lower bound
    sro_acoustic_ppm: np.ndarray | None = None
    phone_yaw_delta_deg: np.ndarray | None = None
    notched_tonals: dict[str, list[float]] | None = None
    t_mid_s: float = 0.0


@dataclass
class RoomAcoustics:
    clap_times_trim_s: list[float]
    clap_pos_enu: np.ndarray        # (N_claps, 3)
    clap_drr_5ms_db: list[float]
    clap_rt60_broad_s: list[float]
    rt60_by_band_s: dict[str, float]
    rt60_broad_s: float
    edt_broad_s: float
    drr_median_db: float
    critical_dist_m: float
    early_reflections_ms: list[float]
    diffuse_eq_freqs_hz: np.ndarray
    diffuse_eq_gain_db: np.ndarray  # (P, 3, F_eq) bounded inverse coloration EQ
    edc_time_ms: np.ndarray | None = None
    edc_raw_db: np.ndarray | None = None
    capsule_health: np.ndarray | None = None         # (P, 3, F_eq) in [0..1], zero-weights dead/rolled-off HF ports
    diffuse_coh_12_freqs_hz: np.ndarray | None = None
    diffuse_coh_12: np.ndarray | None = None         # (P, F_coh) measured ch1-ch2 diffuse field coherence
    boundary_phone_idx: int | None = None            # index of flat face-down boundary-mic reference phone (if any)


@dataclass
class TrajectoryResult:
    times_trim_s: np.ndarray        # (T_tr,) seconds in trimmed timeline
    pos_raw_enu: np.ndarray         # (T_tr, 3) raw SRP-PHAT+ILD peaks
    pos_smooth_enu: np.ndarray      # (T_tr, 3) RTS-Kalman smoothed 3D path
    vel_smooth_mps: np.ndarray      # (T_tr, 3) estimated walking velocity (m/s)
    confidence: np.ndarray          # (T_tr,) SRP-PHAT directness confidence [0..1]
    nearest_phone_idx: np.ndarray   # (T_tr,) index of closest phone
    nearest_dist_m: np.ndarray      # (T_tr,) distance to closest phone (m)
    active_mask: np.ndarray         # (T_tr,) bool active acoustic frames


def bandpass(x: np.ndarray, sr: int, lo: float = 300.0, hi: float = 6000.0) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0).astype(np.float32)


def envelope_hz(x_1d: np.ndarray, sr: int, rate_hz: int = 200) -> np.ndarray:
    hop = max(1, sr // rate_hz)
    n = len(x_1d) // hop
    if n == 0:
        return np.array([float(np.sqrt(np.mean(x_1d * x_1d) + 1e-16))], dtype=np.float32)
    frames = x_1d[: n * hop].reshape(n, hop)
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-16).astype(np.float32)


def discover_phone_dirs(in_dir: Path) -> list[Path]:
    found: dict[str, Path] = {}
    for pattern in ("*/*/audio_000.flac", "*/audio_000.flac", "*/*/audio_000.wav", "*/audio_000.wav"):
        for f in sorted(in_dir.glob(pattern)):
            found.setdefault(f.parent.name, f.parent)
        if found:
            break
    if not found:
        raise FileNotFoundError(f"No multi-phone audio_000.flac/wav found under {in_dir}")
    return [found[k] for k in sorted(found)]


def load_phone_audio(phone_dir: Path, expected_sr: int = 48000) -> tuple[np.ndarray, int]:
    chunks = sorted(phone_dir.glob("audio_*.flac")) or sorted(phone_dir.glob("audio_*.wav"))
    if not chunks:
        raise FileNotFoundError(f"No audio_NNN.flac/wav in {phone_dir}")
    parts = []
    for ch in chunks:
        x, sr = sf.read(str(ch), dtype="float32", always_2d=True)
        if sr != expected_sr:
            raise ValueError(f"{ch}: expected {expected_sr} Hz, got {sr} Hz")
        parts.append(x)
    return np.concatenate(parts, axis=0), expected_sr


def _parse_imu_rotation(meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    g = np.array(meta.get("gravityMps2", [0.0, 0.0, 9.81]), dtype=np.float64)
    mag = np.array(meta.get("magneticFieldUt", [0.0, 25.0, -40.0]), dtype=np.float64)
    g_norm = np.linalg.norm(g)
    mag_ut = float(np.linalg.norm(mag))
    u_p = g / g_norm if g_norm > 1e-3 else np.array([0.0, 0.0, 1.0])
    e_raw = np.cross(mag, u_p)
    e_norm = np.linalg.norm(e_raw)
    if e_norm > 1e-3:
        e_p = e_raw / e_norm
    else:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(u_p[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e_p = np.cross(fallback, u_p)
        e_p /= np.linalg.norm(e_p)
    n_p = np.cross(u_p, e_p)
    R_p2w = np.vstack([e_p, n_p, u_p])
    top_w = R_p2w @ np.array([0.0, 1.0, 0.0])
    scr_w = R_p2w @ np.array([0.0, 0.0, 1.0])
    is_flat = bool(abs(scr_w[2]) > 0.85)
    return R_p2w, top_w, scr_w, is_flat, mag_ut


def _parse_clock_skew_ppm(phone_dir: Path, sr: int) -> tuple[float, float]:
    ts_path = phone_dir / "timestamps.csv"
    if not ts_path.exists():
        return 0.0, 0.0
    rows = list(csv.DictReader(ts_path.open()))
    if len(rows) < 2:
        return 0.0, 0.0
    frames = np.array([int(r["frame_position"]) for r in rows], dtype=np.float64)
    boot_s = np.array([int(r["boottime_ns"]) for r in rows], dtype=np.float64) * 1e-9
    dt = boot_s - boot_s[0]
    if dt[-1] <= 0.1:
        return 0.0, 0.0
    coef = np.polyfit(dt, frames - frames[0], 1)
    resid_ms = (frames - frames[0] - np.polyval(coef, dt)) / sr * 1000.0
    ppm = float((coef[0] - sr) / sr * 1e6)
    return ppm, float(np.max(np.abs(resid_ms)))


def load_swarm_dataset(in_dir: Path, expected_sr: int = 48000) -> tuple[list[PhoneRecord], int]:
    phone_dirs = discover_phone_dirs(in_dir)
    records: list[PhoneRecord] = []
    for pdir in phone_dirs:
        x, sr = load_phone_audio(pdir, expected_sr=expected_sr)
        if x.shape[1] < 3:
            # Pad to 3 channels cleanly if a device fell back to mono/stereo
            pad = np.repeat(x[:, -1:], 3 - x.shape[1], axis=1)
            x = np.concatenate([x, pad], axis=1)
        meta_path = pdir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        ppm_hw, max_res = _parse_clock_skew_ppm(pdir, sr)
        R_p2w, top_w, scr_w, is_flat, mag_ut = _parse_imu_rotation(meta)
        model = str(meta.get("deviceModel", pdir.name)).lower()
        mic_len = PIXEL4XL_MIC_LEN_M if "xl" in model or "xl" in pdir.name.lower() else PIXEL4_MIC_LEN_M
        records.append(
            PhoneRecord(
                name=pdir.name,
                short_name=pdir.name.split("-")[-1],
                path=pdir,
                audio=x,
                sr=sr,
                ppm_hw=ppm_hw,
                ts_max_resid_ms=max_res,
                meta=meta,
                R_p2w=R_p2w,
                top_dir_w=top_w,
                screen_dir_w=scr_w,
                mic_len_m=mic_len,
                is_flat=is_flat,
                mag_ut=mag_ut,
            )
        )
    # F2: Pick loudest phone strictly in 300-3000 Hz speech band (immune to HF pinhole rolloff)
    rms_list = [float(np.sqrt(np.mean(bandpass(r.audio[:, 1], r.sr, 300.0, 3000.0) ** 2))) for r in records]
    ref_idx = int(np.argmax(rms_list))
    return records, ref_idx


def _get_sinc_lut(num_taps: int = 64, n_phases: int = 2048, beta: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Builds and caches a 64-tap Kaiser-windowed sinc polyphase LUT (<0.001 dB droop at 18 kHz)."""
    key = (num_taps, n_phases, beta)
    if key in _SINC_LUT_CACHE:
        return _SINC_LUT_CACHE[key]
    half = num_taps // 2
    k_off = np.arange(-half + 1, half + 1, dtype=np.float64)
    phases = np.linspace(0.0, 1.0, n_phases + 1, dtype=np.float64)
    x = phases[:, None] - k_off[None, :]
    u = np.clip(x / float(half), -1.0, 1.0)
    win = np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / np.i0(beta)
    h = np.sinc(x) * win
    h /= np.sum(h, axis=1, keepdims=True)
    res = (h.astype(np.float32), k_off.astype(np.int64))
    _SINC_LUT_CACHE[key] = res
    return res


def _sinc_resample_phone(
    audio_nc: np.ndarray,
    t_grid: np.ndarray,
    shift_samp: float,
    rel_ppm: float,
    t_mid_samp: float = 0.0,
    num_taps: int = 64,
    beta: float = 8.0,
) -> np.ndarray:
    """
    Single-pass >=64-tap Kaiser-windowed sinc affine resampler onto rigid master timeline.
    Eliminates Catmull-Rom HF rolloff (-5 dB @ 18 kHz -> <0.001 dB @ 18 kHz) with zero warping.
    """
    N_in, C_ch = audio_nc.shape
    N_out = len(t_grid)
    out = np.zeros((N_out, C_ch), dtype=np.float32)
    src = (t_grid - shift_samp) + (t_grid - t_mid_samp) * (rel_ppm * 1e-6)
    half = num_taps // 2
    valid = (src >= float(half)) & (src < float(N_in - half - 1))
    idx_v = src[valid]
    if len(idx_v) == 0:
        return out

    lut, k_off = _get_sinc_lut(num_taps=num_taps, n_phases=2048, beta=beta)
    n_phases = lut.shape[0] - 1
    v_pos = np.where(valid)[0]
    device = torch.device("cuda" if torch.cuda.is_available() and len(idx_v) >= 8192 else "cpu")

    if device.type == "cuda":
        lut_t = torch.from_numpy(lut).to(device)
        k_t = torch.from_numpy(k_off).to(device)
        audio_t = torch.from_numpy(np.ascontiguousarray(audio_nc, dtype=np.float32)).to(device)
        out_v = np.empty((len(idx_v), C_ch), dtype=np.float32)
        chunk = 131072
        with torch.no_grad():
            for s0 in range(0, len(idx_v), chunk):
                s1 = min(len(idx_v), s0 + chunk)
                iv = idx_v[s0:s1]
                fl = np.floor(iv).astype(np.int64)
                fr = (iv - fl) * n_phases
                p0 = np.floor(fr).astype(np.int64)
                pf = (fr - p0).astype(np.float32)
                fl_t = torch.from_numpy(fl).to(device)
                p0_t = torch.from_numpy(p0).to(device)
                pf_t = torch.from_numpy(pf).to(device).unsqueeze(1)
                w = lut_t[p0_t] * (1.0 - pf_t) + lut_t[p0_t + 1] * pf_t
                g_idx = fl_t.unsqueeze(1) + k_t.unsqueeze(0)
                vals = audio_t[g_idx]
                out_v[s0:s1] = torch.einsum("bt,btc->bc", w, vals).cpu().numpy()
        out[v_pos] = out_v
        del lut_t, k_t, audio_t
    else:
        chunk = 32768
        out_v = np.empty((len(idx_v), C_ch), dtype=np.float32)
        for s0 in range(0, len(idx_v), chunk):
            s1 = min(len(idx_v), s0 + chunk)
            iv = idx_v[s0:s1]
            fl = np.floor(iv).astype(np.int64)
            fr = (iv - fl) * n_phases
            p0 = np.floor(fr).astype(np.int64)
            pf = (fr - p0).astype(np.float32)[:, None]
            w = lut[p0] * (1.0 - pf) + lut[p0 + 1] * pf
            vals = audio_nc[fl[:, None] + k_off[None, :]]
            out_v[s0:s1] = np.einsum("bt,btc->bc", w, vals)
        out[v_pos] = out_v
    return out


def _smooth_band_mask(freqs: np.ndarray, f_lo: float = 300.0, f_hi: float = 6500.0, taper: float = 200.0) -> np.ndarray:
    lo_r = np.clip((freqs - (f_lo - 0.5 * taper)) / max(taper, 1.0), 0.0, 1.0)
    hi_r = np.clip(((f_hi + 2.0 * taper) - freqs) / max(4.0 * taper, 1.0), 0.0, 1.0)
    return (0.5 * (1.0 - np.cos(np.pi * lo_r)) * 0.5 * (1.0 - np.cos(np.pi * hi_r))).astype(np.float32)


def _gcc_phat_subsample(
    a: np.ndarray,
    b: np.ndarray,
    sr: int,
    max_lag_samp: int,
    f_lo: float | None = None,
    f_hi: float | None = None,
) -> tuple[float, float]:
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    R = np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n))
    R /= np.abs(R) + 1e-10
    if f_lo is not None and f_hi is not None:
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        R *= _smooth_band_mask(freqs, f_lo, f_hi)
    c = np.fft.irfft(R, n)
    c_win = np.concatenate([c[-max_lag_samp:], c[: max_lag_samp + 1]])
    idx = int(np.argmax(c_win))
    snr = float(c_win[idx] / (np.median(np.abs(c_win)) + 1e-12))
    if 0 < idx < len(c_win) - 1:
        y0, y1, y2 = float(c_win[idx - 1]), float(c_win[idx]), float(c_win[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    return float((idx - max_lag_samp + delta) / sr), snr


def compute_all_phone_quiet_mask(
    wavefield: np.ndarray,
    sr: int,
    hop_s: float = 0.05,
    pct_per_phone: float = 28.0,
) -> tuple[np.ndarray, int]:
    """
    All-P-phone AND quiet-frame detector strictly in 300-3000 Hz speech band.
    A frame is quiet ONLY when EVERY phone is simultaneously quiet, preventing
    quiet far-room speakers (heard by 1-2 doorway phones) from leaking into noise stats.
    Returns (quiet_mask_bool (T_q,), hop_samples).
    """
    P, N, C_ch = wavefield.shape
    hop = max(1, int(round(hop_s * sr)))
    n_fr = N // hop
    if n_fr < 4:
        return np.ones(max(1, n_fr), dtype=bool), hop
    chs = [1, 2] if C_ch >= 3 else list(range(C_ch))
    E_pt = np.zeros((P, n_fr), dtype=np.float64)
    for i in range(P):
        e_acc = np.zeros(n_fr, dtype=np.float64)
        for c in chs:
            bp = bandpass(wavefield[i, : n_fr * hop, c], sr, 300.0, 3000.0)
            e_acc += np.mean(bp.reshape(n_fr, hop).astype(np.float64) ** 2, axis=1)
        E_pt[i] = e_acc / len(chs)
    thresh = np.percentile(E_pt, pct_per_phone, axis=1) + 1e-18
    quiet_and = np.all(E_pt <= thresh[:, None], axis=0)
    min_frames = max(12, int(0.08 * n_fr))
    if int(np.sum(quiet_and)) < min_frames:
        # Fallback: frames with lowest worst-case normalized energy across ALL phones
        rel_max = np.max(E_pt / thresh[:, None], axis=0)
        order = np.argsort(rel_max)
        quiet_and = np.zeros(n_fr, dtype=bool)
        quiet_and[order[:min_frames]] = True
    return quiet_and, hop


def notch_single_phone_tonals(
    synced: np.ndarray,
    phones: list[PhoneRecord],
    sr: int,
    q_factor: float = 40.0,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """
    F5: Automatic single-phone narrowband hardware tonal whine notch filter.
    Computes Welch PSD strictly inside contiguous quiet runs (zero splice artifacts!)
    to detect persistent narrowband lines on >=2 capsules of a phone (e.g. pixel4-ec53e7
    1 kHz whine) and removes them cleanly with zero-phase high-Q IIR notches.
    """
    from scipy.ndimage import label as nd_label

    P, N, C_ch = synced.shape
    out = synced.copy()
    notched: dict[str, list[float]] = {}
    quiet_fr, hop = compute_all_phone_quiet_mask(synced, sr, hop_s=0.05, pct_per_phone=30.0)
    if int(np.sum(quiet_fr)) < 8:
        return out, notched

    # Collect contiguous quiet runs so FFT windows NEVER straddle hard splice boundaries
    lb_q, n_runs = nd_label(quiet_fr)
    raw_runs: list[tuple[int, int]] = []
    for r_id in range(1, n_runs + 1):
        ix = np.where(lb_q == r_id)[0]
        s0, s1 = int(ix[0] * hop), min(N, int((ix[-1] + 1) * hop))
        if s1 - s0 >= 2048:
            raw_runs.append((s0, s1))
    if not raw_runs:
        return out, notched

    max_run = max(s1 - s0 for s0, s1 in raw_runs)
    nperseg = min(16384, 1 << int(np.floor(np.log2(max_run))))
    nperseg = max(2048, nperseg)
    runs = [(s0, s1) for s0, s1 in raw_runs if (s1 - s0) >= nperseg]
    if not runs:
        nperseg = 2048
        runs = raw_runs

    freqs = np.fft.rfftfreq(nperseg, 1.0 / sr)
    F_w = len(freqs)
    band = (freqs >= 200.0) & (freqs <= 16000.0)
    med_win = max(15, int(round(120.0 / max(freqs[1] - freqs[0], 1e-6))) | 1)
    ex_pc = np.zeros((P, C_ch, F_w), dtype=np.float64)
    for i in range(P):
        for c in range(C_ch):
            p_acc = np.zeros(F_w, dtype=np.float64)
            w_tot = 0.0
            for s0, s1 in runs:
                _, pxx = welch(synced[i, s0:s1, c], fs=sr, nperseg=nperseg)
                w = float(s1 - s0)
                p_acc += pxx * w
                w_tot += w
            pdb = 10.0 * np.log10(p_acc / max(w_tot, 1.0) + 1e-20)
            med = median_filter(pdb, size=med_win)
            ex_pc[i, c] = pdb - med

    # Phone-level consistent prominence: 2nd-highest across its 3 channels (requires >=2 capsules!)
    ex_cons = np.sort(ex_pc, axis=1)[:, -2, :] if C_ch >= 2 else ex_pc[:, 0, :]
    cross_med = np.median(ex_cons, axis=0) if P >= 3 else np.zeros(F_w)

    for i in range(P):
        diff_vs_peers = ex_cons[i] - cross_med
        # Single-phone hardware whine: strong on >=2 capsules (>=9.0 dB) AND clearly stronger than peers (>=5.0 dB),
        # or extreme isolated narrow line (>=12.0 dB & >=4.0 dB over peers).
        cand = band & (((ex_cons[i] >= 9.0) & (diff_vs_peers >= 5.0)) | ((ex_cons[i] >= 12.0) & (diff_vs_peers >= 4.0)))
        if not np.any(cand):
            continue
        score = np.where(cand, ex_cons[i], 0.0)
        df = freqs[1] - freqs[0]
        pks, _ = find_peaks(score, height=7.5, distance=max(1, int(round(30.0 / max(df, 1e-6)))))
        if len(pks) == 0:
            continue
        pks = pks[np.argsort(score[pks])[::-1][:3]]
        freqs_hit = []
        for pk in pks:
            f0 = float(freqs[pk])
            b_n, a_n = iirnotch(f0, Q=q_factor, fs=sr)
            for c in range(C_ch):
                out[i, :, c] = filtfilt(b_n, a_n, out[i, :, c].astype(np.float64)).astype(np.float32)
            freqs_hit.append(round(f0, 1))
        if freqs_hit:
            notched[phones[i].name] = freqs_hit
    return out, notched


def detect_sharp_impulses(ref_audio_1d: np.ndarray, sr: int, min_sep_s: float = 0.8) -> list[float]:
    """Automatically detects natural sharp impulsive probes (claps/snaps) without hardcoding."""
    hp = bandpass(ref_audio_1d, sr, 1000.0, 14000.0)
    win5 = max(1, int(0.005 * sr))
    win200 = max(1, int(0.200 * sr))
    e_sq = hp * hp
    e5 = np.maximum(uniform_filter1d(e_sq, size=win5, mode="constant"), 0.0)
    e200 = np.maximum(uniform_filter1d(e_sq, size=win200, mode="constant"), 0.0)
    crest = e5 / (e200 + 1e-10)
    rms_all = float(np.sqrt(np.mean(e_sq) + 1e-16))
    peaks, _ = find_peaks(crest, height=9.0, distance=int(min_sep_s * sr), prominence=5.0)
    out = []
    for pk in peaks:
        if np.sqrt(e5[pk]) > max(1.8 * rms_all, 3e-3):
            out.append(float(pk / sr))
    return out


def detect_multiphone_impulses(
    wavefield: np.ndarray,
    sr: int,
    min_sep_s: float = 0.45,
) -> list[float]:
    """
    Detects room-wide sharp impulsive probes (claps/snaps) via multi-phone crest-factor
    consensus across all P phones' Back+Bottom mics. Prevents both single-phone misses
    (e.g., when a clap is far from ref_idx) and single-phone handling bumps.
    """
    P, N, C_ch = wavefield.shape
    if N < int(0.3 * sr):
        return []
    win5 = max(1, int(0.005 * sr))
    win200 = max(1, int(0.200 * sr))
    chs = [1, 2] if C_ch >= 3 else list(range(C_ch))

    crests = np.zeros((P, N), dtype=np.float32)
    e5_all = np.zeros((P, N), dtype=np.float32)
    rms_list = []
    for i in range(P):
        # Average energy across primary Back + Bottom capsules for each phone
        e_sq = np.zeros(N, dtype=np.float32)
        for c in chs:
            hp = bandpass(wavefield[i, :, c], sr, 1000.0, 14000.0)
            e_sq += hp * hp
        e_sq /= len(chs)
        e5 = np.maximum(uniform_filter1d(e_sq, size=win5, mode="constant"), 0.0)
        e200 = np.maximum(uniform_filter1d(e_sq, size=win200, mode="constant"), 0.0)
        crests[i] = e5 / (e200 + 1e-10)
        e5_all[i] = e5
        rms_list.append(float(np.sqrt(np.mean(e_sq) + 1e-16)))

    # 70th-percentile crest across phones ensures true room-wide acoustic impulse (not single-phone bump)
    # while tolerating 1-2 obstructed or distant phones.
    cons_crest = np.percentile(crests, 70.0, axis=0)
    cons_amp = np.sqrt(np.median(e5_all, axis=0) + 1e-16)
    med_rms = float(np.median(rms_list))
    peaks, _ = find_peaks(cons_crest, height=8.5, distance=int(min_sep_s * sr), prominence=4.5)
    out = []
    for pk in peaks:
        if cons_amp[pk] > max(1.8 * med_rms, 2.5e-3):
            out.append(float(pk / sr))
    return out


def solve_3d_acoustic_slam(
    phones: list[PhoneRecord],
    ref_idx: int,
    n_restarts: int = 1024,
    seed: int = 42,
) -> tuple[GeometrySolution, np.ndarray, tuple[int, int]]:
    """
    Stage 1 (V6 Deep-GPU): Solves 3D phone positions (World ENU), joint acoustic affine clocks
    (offset + inter-phone SRO from claps + voiced speech across the full take, dropping
    bogus timestamps.csv ppm_hw), gravity-locked per-phone yaw refinement (weak compass
    prior for indoor hard-iron distortion), Sabine critical distance, and 3D event
    positions using dense multi-start coalesced GPU bundle adjustment (with joint SRO)
    + two-stage FP64 Adam/L-BFGS refinement, then builds the single-pass 64-tap Kaiser-sinc
    rigid wavefield and notches single-phone hardware tonal whines.
    """
    t0 = time.time()
    P = len(phones)
    sr = phones[0].sr
    N_ref = len(phones[ref_idx].audio)

    # 1. Pure integer coarse envelope shift in 300-3000 Hz (F2+F3: NEVER inject timestamps.csv ppm_hw!)
    envs = [envelope_hz(bandpass(ph.audio[:, 1], sr, 300.0, 3000.0), sr, 200) for ph in phones]
    ref_e = envs[ref_idx] - envs[ref_idx].mean()
    coarse_samp = np.zeros(P, dtype=np.int64)
    coarse_aligned = np.zeros((P, N_ref, 3), dtype=np.float32)
    for i, ph in enumerate(phones):
        if i != ref_idx:
            e0 = envs[i] - envs[i].mean()
            cc = fftconvolve(ref_e, e0[::-1], mode="full")
            coarse_samp[i] = int(round(((int(np.argmax(cc)) - (len(e0) - 1)) / 200.0) * sr))
        sh = int(coarse_samp[i])
        src0, dst0 = max(0, -sh), max(0, sh)
        L_copy = min(len(ph.audio) - src0, N_ref - dst0)
        if L_copy > 0:
            coarse_aligned[i, dst0 : dst0 + L_copy] = ph.audio[src0 : src0 + L_copy]

    # Active recording bounds strictly in 300-3000 Hz (sample-aligned reference timeline)
    win_e = envelope_hz(bandpass(coarse_aligned[ref_idx, :, 1], sr, 300.0, 3000.0), sr, 200)
    e_db = 20.0 * np.log10(win_e + 1e-12)
    nf_all = float(np.percentile(e_db, 15.0))
    active_idx = np.where(e_db > (nf_all + 12.0))[0]
    t_lo = max(0.0, active_idx[0] / 200.0 - 3.0) if len(active_idx) else 0.0
    t_hi = min(N_ref / sr, active_idx[-1] / 200.0 + 3.0) if len(active_idx) else N_ref / sr
    s0_trim, s1_trim = int(t_lo * sr), int(t_hi * sr)

    # 2. Extract loop-closed inter-phone TDOAs via smooth band-limited GCC-PHAT (300-6500 Hz)
    #    using BOTH voiced speech across the full take AND all detected room-wide claps!
    if P < 3:
        raise RuntimeError(f"3D acoustic SLAM requires at least 3 phones (got {P})")
    bp1 = np.stack([bandpass(coarse_aligned[i, :, 1], sr, 300.0, 6500.0) for i in range(P)], axis=0)
    # F2: Measure ILD energy strictly in healthy 300-3000 Hz speech band on Back+Bottom mics
    bp_omni_e = np.mean(
        np.stack([bandpass(coarse_aligned[i, :, 1:], sr, 300.0, 3000.0) ** 2 for i in range(P)], axis=0),
        axis=2,
    )
    impulse_times = detect_multiphone_impulses(coarse_aligned, sr, min_sep_s=0.45)

    pairs = [(i, j) for i in range(P) for j in range(i + 1, P)]
    min_tri = 1 if P == 3 else 2
    min_edges = 3 if P == 3 else (5 if P == 4 else max(6, P + 2))
    min_phones = min(5, P)
    max_lag = int(0.030 * sr)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pair_i_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    pair_j_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)

    def _scan_gcc_events(
        win_s: float,
        hop_s: float,
        explicit_times: list[float] | None = None,
    ) -> list[tuple[float, dict[tuple[int, int], tuple[float, float]], np.ndarray]]:
        win_n = int(win_s * sr)
        hop_n = int(hop_s * sr)
        nfft_g = 1 << int(np.ceil(np.log2(2 * win_n)))
        freqs_g = np.fft.rfftfreq(nfft_g, 1.0 / sr)
        bl_mask_t = torch.from_numpy(_smooth_band_mask(freqs_g, 300.0, 6500.0)).to(device=device)
        hann_t = torch.hann_window(win_n, periodic=False, device=device, dtype=torch.float32)

        if explicit_times is not None:
            starts_g = [max(0, min(N_ref - win_n, int(tc * sr - win_n // 2))) for tc in explicit_times]
            snr_thr = 3.8
            req_tri = 1
            req_edges = max(3, min_edges - 2)
            w_boost = 2.5
        else:
            scan_lo = max(0, int(max(0.0, t_lo) * sr))
            scan_hi = min(N_ref - win_n, int(t_hi * sr))
            starts_g = list(range(scan_lo, scan_hi, hop_n))
            snr_thr = 5.2
            req_tri = min_tri
            req_edges = min_edges
            w_boost = 1.0

        evs_out = []
        with torch.no_grad():
            for s0 in starts_g:
                segs = bp1[:, s0 : s0 + win_n]
                rms = np.sqrt(np.mean(segs * segs, axis=1))
                if explicit_times is None and np.percentile(rms, 70) < 1.2e-4:
                    continue
                x_t = torch.from_numpy(segs).to(device=device, dtype=torch.float32) * hann_t.unsqueeze(0)
                X_f = torch.fft.rfft(x_t, n=nfft_g, dim=1)
                R_p = X_f[pair_i_t] * X_f[pair_j_t].conj()
                R_p = (R_p / (R_p.abs() + 1e-10)) * bl_mask_t.unsqueeze(0)
                c_p = torch.fft.irfft(R_p, n=nfft_g, dim=1)
                cw = torch.cat([c_p[:, -max_lag:], c_p[:, : max_lag + 1]], dim=1)
                med_abs = cw.abs().median(dim=1).values + 1e-12
                pk_v, pk_i = cw.max(dim=1)
                snrs = (pk_v / med_abs).cpu().numpy()
                pks = pk_i.cpu().numpy()
                cw_np = cw.cpu().numpy()

                tau = np.zeros((P, P), dtype=np.float64)
                snr_m = np.zeros((P, P), dtype=np.float64)
                n_cw = cw_np.shape[1]
                for idx_p, (i_p, j_p) in enumerate(pairs):
                    idx = int(pks[idx_p])
                    if 0 < idx < n_cw - 1:
                        y0, y1, y2 = float(cw_np[idx_p, idx - 1]), float(cw_np[idx_p, idx]), float(cw_np[idx_p, idx + 1])
                        denom = y0 - 2.0 * y1 + y2
                        delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
                    else:
                        delta = 0.0
                    lag = float((idx - max_lag + delta) / sr)
                    tau[i_p, j_p] = lag
                    tau[j_p, i_p] = -lag
                    snr_m[i_p, j_p] = snr_m[j_p, i_p] = float(snrs[idx_p])

                good = {}
                for i_p, j_p in pairs:
                    if snr_m[i_p, j_p] < snr_thr:
                        continue
                    ok = sum(
                        1
                        for k_p in range(P)
                        if k_p != i_p
                        and k_p != j_p
                        and snr_m[i_p, k_p] >= snr_thr
                        and snr_m[j_p, k_p] >= snr_thr
                        and abs(tau[i_p, j_p] + tau[j_p, k_p] + tau[k_p, i_p]) < 0.00018
                    )
                    if ok >= req_tri:
                        good[(i_p, j_p)] = (tau[i_p, j_p], snr_m[i_p, j_p] * w_boost)
                if len(good) >= req_edges and len({p for pair in good for p in pair}) >= min_phones:
                    e_seg = bp_omni_e[:, s0 : s0 + win_n].reshape(P, 20, win_n // 20)
                    evs_out.append(((s0 + win_n / 2) / sr, good, np.max(np.mean(e_seg, axis=2), axis=1)))
        return evs_out

    scan_hop_s = 0.06 if n_restarts >= 64 else 0.10
    raw_ev = _scan_gcc_events(0.30, scan_hop_s, explicit_times=None)
    clap_ev = _scan_gcc_events(0.18, 0.10, explicit_times=impulse_times) if impulse_times else []
    raw_ev.extend(clap_ev)
    raw_ev.sort(key=lambda item: item[0])

    # Reject gross single-pair multipath reflection jumps (> 7 ms from pair median)
    pair_meds = {}
    D_lb = np.zeros((P, P), dtype=np.float64)
    for i, j in pairs:
        vals = np.array([g[(i, j)][0] for _, g, _ in raw_ev if (i, j) in g], dtype=np.float64)
        med = float(np.median(vals)) if len(vals) else 0.0
        pair_meds[(i, j)] = med
        inliers = vals[np.abs(vals - med) < 0.006]
        if len(inliers) >= 5:
            span_s = float(np.percentile(inliers, 98) - np.percentile(inliers, 2))
            D_lb[i, j] = D_lb[j, i] = span_s * C_SOUND / 2.0

    ev_times_list, ev_obs, ev_energy_list = [], [], []
    for t_c, g, en in raw_ev:
        g2 = {pr: v for pr, v in g.items() if abs(v[0] - pair_meds[pr]) < 0.007}
        is_clap_ev = any(abs(t_c - tc) < 0.15 for tc in impulse_times)
        if len(g2) >= (max(3, min_edges - 2) if is_clap_ev else min_edges):
            ev_times_list.append(t_c)
            ev_obs.append(g2)
            ev_energy_list.append(en)

    K = len(ev_times_list)
    if K < 5:
        raise RuntimeError(f"Insufficient loop-closed multi-phone TDOA events ({K}) for 3D SLAM")
    ev_times = np.array(ev_times_list, dtype=np.float64)
    t_mid_s = float(np.median(ev_times))
    ev_dt = ev_times - t_mid_s
    ev_energy = np.array(ev_energy_list, dtype=np.float64)

    # 3. F1+F2 clean intra-phone clap ITDs:
    #    ch0-ch2 strictly in 800-6000 Hz (below ch0 pinhole rolloff!) AND ch1-ch2 in 800-8000 Hz!
    bp0_cl = np.stack([bandpass(coarse_aligned[i, :, 0], sr, 800.0, 6000.0) for i in range(P)], axis=0)
    bp1_cl = np.stack([bandpass(coarse_aligned[i, :, 1], sr, 800.0, 8000.0) for i in range(P)], axis=0)
    bp2_cl_6k = np.stack([bandpass(coarse_aligned[i, :, 2], sr, 800.0, 6000.0) for i in range(P)], axis=0)
    bp2_cl_8k = np.stack([bandpass(coarse_aligned[i, :, 2], sr, 800.0, 8000.0) for i in range(P)], axis=0)
    # Each clap observation: (k_cl, phone_i, t_meas_s, r_corr, baseline_frac)
    # baseline_frac = 1.00 for ch0-ch2 (full L), 0.76 for ch1-ch2 (Back at +0.26*L to Bottom at -0.50*L)
    clap_obs: list[tuple[int, int, float, float, float]] = []
    for t_imp in impulse_times:
        k_cl = int(np.argmin(np.abs(ev_times - t_imp)))
        if abs(ev_times[k_cl] - t_imp) > 0.35:
            continue
        pk_ref = int(t_imp * sr)
        w0, w1 = max(0, pk_ref - int(0.025 * sr)), min(N_ref, pk_ref + int(0.025 * sr))
        for i in range(P):
            for u_arr, v_arr, b_frac in (
                (bp0_cl[i, w0:w1], bp2_cl_6k[i, w0:w1], 1.00),
                (bp1_cl[i, w0:w1], bp2_cl_8k[i, w0:w1], 0.76),
            ):
                mx = max(float(np.max(np.abs(u_arr))), float(np.max(np.abs(v_arr))))
                if mx < 1e-4:
                    continue
                hits = np.where((np.abs(u_arr) + np.abs(v_arr)) > 0.5 * mx)[0]
                if not len(hits):
                    continue
                onset = int(hits[0])
                a0, a1 = max(0, onset - 48), min(len(u_arr), onset + 144)
                u, v = u_arr[a0:a1], v_arr[a0:a1]
                if len(u) < 64:
                    continue
                ml = 24
                cc = np.correlate(u, v, mode="full")
                mid = len(u) - 1
                sub = cc[mid - ml : mid + ml + 1]
                kp = int(np.argmax(sub))
                r_corr = float(sub[kp] / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))
                if r_corr >= 0.42:
                    if 0 < kp < len(sub) - 1:
                        y0, y1, y2 = float(sub[kp - 1]), float(sub[kp]), float(sub[kp + 1])
                        denom = y0 - 2.0 * y1 + y2
                        delta_k = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
                    else:
                        delta_k = 0.0
                    clap_obs.append((k_cl, i, float((kp - ml + delta_k) / sr), r_corr, b_frac))

    # Helper Phase A: Coalesced dense FP32 GPU bundle adjustment WITH joint acoustic SRO!
    # Eliminates CUDA index_add_ atomic contention via dense (B, K, P, P) arrival-difference tensors
    # so 512-1024+ restarts run in seconds on GTX 1080 Ti while jointly exploring (geometry <-> SRO).
    def _run_batched_bundle(
        ev_indices: np.ndarray,
        n_batch: int,
        run_seed: int,
        n_iters: int = 2400,
        top_k: int = 16,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        remap = {int(old): new for new, old in enumerate(ev_indices)}
        K_sub = len(ev_indices)
        obs_mask_np = np.zeros((K_sub, P, P), dtype=np.float32)
        obs_d_np = np.zeros((K_sub, P, P), dtype=np.float32)
        obs_w_np = np.zeros((K_sub, P, P), dtype=np.float32)
        for old_k in ev_indices:
            nk = remap[int(old_k)]
            for (i_e, j_e), (t_val, snr) in ev_obs[int(old_k)].items():
                obs_mask_np[nk, i_e, j_e] = 1.0
                obs_d_np[nk, i_e, j_e] = float(t_val * C_SOUND)
                obs_w_np[nk, i_e, j_e] = float(min(np.sqrt(snr), 6.0))
        n_obs = max(1.0, float(np.sum(obs_mask_np)))
        b_dev = torch.device("cpu") if (n_batch * K_sub * P * P < 30000) else device
        obs_mask_t = torch.from_numpy(obs_mask_np).to(device=b_dev)
        obs_d_t = torch.from_numpy(obs_d_np).to(device=b_dev)
        obs_w_t = torch.from_numpy(obs_w_np).to(device=b_dev)
        tdt_b = torch.tensor(ev_dt[ev_indices], dtype=torch.float32, device=b_dev)
        t_logE_b = torch.tensor(10.0 * np.log10(ev_energy[ev_indices] + 1e-16), dtype=torch.float32, device=b_dev)
        t_ild_b = t_logE_b - t_logE_b.mean(dim=1, keepdim=True)
        solve_sro = bool((ev_times[ev_indices].max() - ev_times[ev_indices].min()) >= 4.0)

        # Chunk only very large restart counts (>1024) to stay well within 11 GB GPU VRAM
        chunk_max = 1024 if (K_sub * P * P <= 40000) else 512
        all_tot, all_m, all_s, all_d, all_sro, all_g, all_dc = [], [], [], [], [], [], []
        done = 0
        chunk_idx = 0
        while done < n_batch:
            cur_b = min(chunk_max, n_batch - done)
            torch.manual_seed(run_seed + chunk_idx * 9973)
            m_xy = (torch.randn(cur_b, P, 2, device=b_dev, dtype=torch.float32) * 1.25).detach().requires_grad_(True)
            m_z_raw = (torch.randn(cur_b, P, 1, device=b_dev, dtype=torch.float32) * 0.15).detach().requires_grad_(True)
            c_delta = (torch.randn(cur_b, P, device=b_dev, dtype=torch.float32) * 0.4).detach().requires_grad_(True)
            sro_sc = (
                (torch.randn(cur_b, P, device=b_dev, dtype=torch.float32) * 0.12).detach().requires_grad_(True)
                if solve_sro
                else torch.zeros(cur_b, P, device=b_dev, dtype=torch.float32)
            )
            s_xy = (torch.randn(cur_b, K_sub, 2, device=b_dev, dtype=torch.float32) * 1.8).detach().requires_grad_(True)
            s_z_raw = torch.zeros(cur_b, K_sub, 1, device=b_dev, dtype=torch.float32, requires_grad=True)
            g_db = torch.zeros(cur_b, P, device=b_dev, dtype=torch.float32, requires_grad=True)
            log_dc = torch.zeros(cur_b, 1, 1, device=b_dev, dtype=torch.float32, requires_grad=True)

            opt_params = [m_xy, m_z_raw, c_delta, s_xy, s_z_raw, g_db, log_dc]
            if solve_sro:
                opt_params.append(sro_sc)
            opt = torch.optim.Adam(opt_params, lr=0.05)

            for it in range(n_iters):
                opt.zero_grad()
                m_z = 0.35 * torch.tanh(m_z_raw)
                m = torch.cat([m_xy - m_xy.mean(1, keepdim=True), m_z - m_z.mean(1, keepdim=True)], dim=2)
                s_z = 0.55 + 0.35 * torch.tanh(s_z_raw)
                s = torch.cat([s_xy, s_z], dim=2)
                cdc = c_delta - c_delta.mean(1, keepdim=True)
                sro_ppm = (sro_sc - sro_sc.mean(1, keepdim=True)) * 100.0 if solve_sro else sro_sc
                sro_mps = sro_ppm * (1e-6 * C_SOUND)
                gc = g_db - g_db.mean(1, keepdim=True)
                D_c = 0.6 + 9.4 * torch.sigmoid(log_dc)

                diff_r = s[:, :, None, :] - m[:, None, :, :]
                r_sq = (diff_r * diff_r).sum(dim=3)
                d_kp = torch.sqrt(r_sq.clamp(min=6.4e-3))
                arr_kp = d_kp + cdc[:, None, :] + sro_mps[:, None, :] * tdt_b[None, :, None]
                err_kij = (arr_kp[:, :, :, None] - arr_kp[:, :, None, :]) - obs_d_t[None, :, :, :]
                w_err = obs_w_t[None, :, :, :] * err_kij
                hub = (
                    torch.nn.functional.huber_loss(w_err, torch.zeros_like(w_err), delta=0.025, reduction="none")
                    * obs_mask_t[None, :, :, :]
                )
                loss_tdoa = (hub.sum(dim=(1, 2, 3)) / n_obs) * 500.0

                E_pred = 10.0 * torch.log10(1.0 / (r_sq + 0.16) + 1.0 / (D_c**2)) + gc[:, None, :]
                ild_p = E_pred - E_pred.mean(dim=2, keepdim=True)
                loss_ild = (
                    torch.nn.functional.huber_loss(
                        ild_p, t_ild_b[None, :, :].expand(cur_b, K_sub, P), delta=2.0, reduction="none"
                    ).mean(dim=(1, 2))
                    * 4.5
                )

                m_rad = torch.sqrt((m * m).sum(dim=2) + 1e-8)
                s_rad = torch.sqrt((s * s).sum(dim=2) + 1e-8)
                loss_reg = (
                    0.25 * (gc**2).mean(dim=1)
                    + 0.02 * (m**2).mean(dim=(1, 2))
                    + 0.002 * torch.relu(D_c.squeeze(-1).squeeze(-1) - 2.5).pow(2)
                    + 0.50 * torch.relu(m_rad - 4.5).pow(2).mean(dim=1)
                    + 0.50 * torch.relu(s_rad - 6.5).pow(2).mean(dim=1)
                )
                if solve_sro:
                    sro_span = sro_ppm.max(dim=1).values - sro_ppm.min(dim=1).values
                    loss_reg = (
                        loss_reg
                        + 0.0015 * ((sro_ppm / 45.0) ** 2).mean(dim=1)
                        + 6.0 * (torch.relu(torch.abs(sro_ppm) - 48.0).pow(2) / (15.0**2)).mean(dim=1)
                        + 4.0 * (torch.relu(sro_span - 82.0).pow(2) / (12.0**2))
                    )
                tot = loss_tdoa + loss_ild + loss_reg
                tot.sum().backward()
                opt.step()
                if it == int(0.55 * n_iters):
                    for pg in opt.param_groups:
                        pg["lr"] = 0.012
                elif it == int(0.82 * n_iters):
                    for pg in opt.param_groups:
                        pg["lr"] = 0.0025

            with torch.no_grad():
                m_z = 0.35 * torch.tanh(m_z_raw)
                all_tot.append(tot.cpu().numpy().astype(np.float64))
                all_m.append(torch.cat([m_xy - m_xy.mean(1, keepdim=True), m_z - m_z.mean(1, keepdim=True)], dim=2).cpu().numpy().astype(np.float64))
                s_z = 0.55 + 0.35 * torch.tanh(s_z_raw)
                all_s.append(torch.cat([s_xy, s_z], dim=2).cpu().numpy().astype(np.float64))
                all_d.append(((c_delta - c_delta.mean(1, keepdim=True)) / C_SOUND).cpu().numpy().astype(np.float64))
                sro_out = ((sro_sc - sro_sc.mean(1, keepdim=True)) * 100.0) if solve_sro else torch.zeros(cur_b, P, device=b_dev)
                all_sro.append(sro_out.cpu().numpy().astype(np.float64))
                all_g.append((g_db - g_db.mean(1, keepdim=True)).cpu().numpy().astype(np.float64))
                all_dc.append((0.6 + 9.4 * torch.sigmoid(log_dc)).squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float64))
            done += cur_b
            chunk_idx += 1

        if device.type == "cuda":
            torch.cuda.empty_cache()

        tot_all = np.concatenate(all_tot, axis=0)
        m_all = np.concatenate(all_m, axis=0)
        s_all = np.concatenate(all_s, axis=0)
        d_all = np.concatenate(all_d, axis=0)
        sro_all = np.concatenate(all_sro, axis=0)
        g_all = np.concatenate(all_g, axis=0)
        dc_all = np.concatenate(all_dc, axis=0)

        order = np.argsort(tot_all).tolist()
        k_lim = max(1, min(top_k, n_batch))
        chosen: list[int] = []
        dmats: list[np.ndarray] = []
        for idx_b in order:
            dmat = np.linalg.norm(m_all[idx_b, :, None, :] - m_all[idx_b, None, :, :], axis=2)
            if not chosen or all(float(np.sqrt(np.mean((dmat - prev) ** 2))) > 0.05 for prev in dmats):
                chosen.append(int(idx_b))
                dmats.append(dmat)
                if len(chosen) >= k_lim:
                    break
        for idx_b in order:
            if len(chosen) >= k_lim:
                break
            if int(idx_b) not in chosen:
                chosen.append(int(idx_b))

        return [
            (m_all[b], s_all[b], d_all[b], sro_all[b], g_all[b], float(dc_all[b]))
            for b in chosen
        ]

    # Helper Phase B: fast single-thread CPU FP64 joint polish WITH affine clock (offset + acoustic SRO),
    # gravity-locked per-phone horizontal yaw refinement (F4), and two-stage Huber L-BFGS tightening!
    def _run_fp64_joint_polish(
        ev_indices: np.ndarray,
        m_init: np.ndarray,
        s_init: np.ndarray,
        d_init: np.ndarray,
        g_init: np.ndarray,
        dc_init: float,
        use_claps: bool,
        sro_init: np.ndarray | None = None,
        n_iters: int = 650,
        deep_polish: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            cpu = torch.device("cpu")
            remap = {int(old): new for new, old in enumerate(ev_indices)}
            ok_l, oi_l, oj_l, od_l, ow_l = [], [], [], [], []
            for old_k in ev_indices:
                for (i_e, j_e), (t_val, snr) in ev_obs[int(old_k)].items():
                    ok_l.append(remap[int(old_k)])
                    oi_l.append(i_e)
                    oj_l.append(j_e)
                    od_l.append(t_val * C_SOUND)
                    ow_l.append(min(np.sqrt(snr), 6.0))
            tk_p = torch.tensor(ok_l, dtype=torch.long, device=cpu)
            ti_p = torch.tensor(oi_l, dtype=torch.long, device=cpu)
            tj_p = torch.tensor(oj_l, dtype=torch.long, device=cpu)
            td_p = torch.tensor(od_l, dtype=torch.float64, device=cpu)
            tw_p = torch.tensor(ow_l, dtype=torch.float64, device=cpu)
            tdt_p = torch.tensor(ev_dt[ev_indices], dtype=torch.float64, device=cpu)
            t_logE_p = torch.tensor(10.0 * np.log10(ev_energy[ev_indices] + 1e-16), dtype=torch.float64, device=cpu)
            t_ild_p = t_logE_p - t_logE_p.mean(dim=1, keepdim=True)

            # Only solve acoustic SRO when time span is meaningful (>= 4 s)
            solve_sro = bool((ev_times[ev_indices].max() - ev_times[ev_indices].min()) >= 4.0)

            m_t = torch.tensor(m_init, dtype=torch.float64, device=cpu, requires_grad=True)
            s_t = torch.tensor(s_init, dtype=torch.float64, device=cpu, requires_grad=True)
            cd_t = torch.tensor(d_init * C_SOUND, dtype=torch.float64, device=cpu, requires_grad=True)
            # Parameterize sro_sc so 1.0 == 100 ppm (~1 cm over 30 s) matching meter-scale gradients
            sro_init_arr = (
                (np.asarray(sro_init, dtype=np.float64) / 100.0)
                if (sro_init is not None and solve_sro)
                else np.zeros(P, dtype=np.float64)
            )
            sro_sc = torch.tensor(sro_init_arr, dtype=torch.float64, device=cpu, requires_grad=solve_sro)
            # F4: Per-phone horizontal yaw delta around World-Z (keeps gravity tilt 100% locked!)
            dpsi_rad = torch.zeros(P, dtype=torch.float64, device=cpu, requires_grad=use_claps)
            g_t = torch.tensor(g_init, dtype=torch.float64, device=cpu, requires_grad=True)
            dc_t = torch.tensor(np.log(max(0.6, dc_init)), dtype=torch.float64, device=cpu, requires_grad=True)

            valid_claps = []
            if use_claps:
                for k_c, i_c, tm_c, rc_c, bf_c in clap_obs:
                    if k_c in remap:
                        valid_claps.append((remap[k_c], i_c, tm_c, rc_c, bf_c))
            has_cl = len(valid_claps) >= 4
            if has_cl:
                ck = torch.tensor([c[0] for c in valid_claps], dtype=torch.long, device=cpu)
                ci = torch.tensor([c[1] for c in valid_claps], dtype=torch.long, device=cpu)
                cdm = torch.tensor([c[2] * C_SOUND for c in valid_claps], dtype=torch.float64, device=cpu)
                cw = torch.tensor([c[3] for c in valid_claps], dtype=torch.float64, device=cpu)
                cbf = torch.tensor([c[4] for c in valid_claps], dtype=torch.float64, device=cpu)
                t_top0 = torch.tensor(np.stack([ph.top_dir_w for ph in phones], axis=0), dtype=torch.float64, device=cpu)
                t_mlen = torch.tensor([ph.mic_len_m for ph in phones], dtype=torch.float64, device=cpu)
                # F4: Down-weight compass prior (sigma >= 40 deg; 60 deg if hard-iron distorted |mag| outside 42..60 uT)
                yaw_sigma_rad = torch.tensor(
                    [np.radians(60.0 if (ph.mag_ut < 42.0 or ph.mag_ut > 60.0) else 40.0) for ph in phones],
                    dtype=torch.float64,
                    device=cpu,
                )

            params = [m_t, s_t, cd_t, g_t, dc_t]
            if solve_sro:
                params.append(sro_sc)
            if has_cl:
                params.append(dpsi_rad)

            huber_delta = [0.015]

            def _eval_loss() -> torch.Tensor:
                mc = m_t - m_t.mean(0, keepdim=True)
                cdc = cd_t - cd_t.mean()
                sro_ppm_t = (sro_sc - sro_sc.mean()) * 100.0 if solve_sro else torch.zeros(P, dtype=torch.float64, device=cpu)
                sro_mps = sro_ppm_t * (1e-6 * C_SOUND)
                gc = g_t - g_t.mean()
                Dc = torch.exp(dc_t).clamp(0.6, 10.0)

                di = torch.norm(s_t[tk_p] - mc[ti_p], dim=1).clamp(min=0.08)
                dj = torch.norm(s_t[tk_p] - mc[tj_p], dim=1).clamp(min=0.08)
                err_m = (di - dj) + (cdc[ti_p] - cdc[tj_p]) + (sro_mps[ti_p] - sro_mps[tj_p]) * tdt_p[tk_p] - td_p
                # Scale Huber weight by (0.015 / delta) so tightening delta preserves exact TDOA-vs-ILD balance!
                tdoa_w = 600.0 * (0.015 / huber_delta[0])
                loss = torch.nn.functional.huber_loss(tw_p * err_m, torch.zeros_like(err_m), delta=huber_delta[0]) * tdoa_w

                r_mat = torch.norm(s_t[:, None, :] - mc[None, :, :], dim=2)
                E_pred = 10.0 * torch.log10(1.0 / (r_mat**2 + 0.16) + 1.0 / (Dc**2)) + gc[None, :]
                ild_p = E_pred - E_pred.mean(dim=1, keepdim=True)
                loss = loss + torch.nn.functional.huber_loss(ild_p, t_ild_p, delta=2.0) * 4.5

                if has_cl:
                    cos_p = torch.cos(dpsi_rad)
                    sin_p = torch.sin(dpsi_rad)
                    top_rot = torch.stack(
                        [
                            cos_p * t_top0[:, 0] - sin_p * t_top0[:, 1],
                            sin_p * t_top0[:, 0] + cos_p * t_top0[:, 1],
                            t_top0[:, 2],
                        ],
                        dim=1,
                    )
                    vec = s_t[ck] - mc[ci]
                    u_dir = vec / torch.norm(vec, dim=1, keepdim=True).clamp(min=0.15)
                    pred_c = -(t_mlen[ci] * cbf) * torch.sum(u_dir * top_rot[ci], dim=1)
                    loss = loss + torch.nn.functional.huber_loss(cw * (pred_c - cdm), torch.zeros_like(cdm), delta=0.018) * 60.0
                    loss = loss + 0.20 * torch.mean((dpsi_rad / yaw_sigma_rad) ** 2)

                m_rad = torch.sqrt((mc * mc).sum(dim=1) + 1e-8)
                s_rad = torch.sqrt((s_t * s_t).sum(dim=1) + 1e-8)
                loss = (
                    loss
                    + 0.25 * torch.mean(gc**2)
                    + 0.005 * torch.mean(mc**2)
                    + 0.002 * (torch.relu(Dc - 2.5) ** 2)
                    + 12.0 * torch.mean(torch.relu(torch.abs(mc[:, 2]) - 0.38) ** 2)
                    + 5.0 * torch.mean(torch.relu(torch.abs(s_t[:, 2] - 0.55) - 0.55) ** 2)
                    + 0.50 * torch.mean(torch.relu(m_rad - 4.5) ** 2)
                    + 0.50 * torch.mean(torch.relu(s_rad - 6.0) ** 2)
                )
                if solve_sro:
                    # Zero-bias quartz-crystal SRO prior inside +-48 ppm from mean + pairwise spread wall (>82 ppm)
                    sro_span_t = torch.max(sro_ppm_t) - torch.min(sro_ppm_t)
                    loss = (
                        loss
                        + 0.0015 * torch.mean((sro_ppm_t / 45.0) ** 2)
                        + 6.0 * torch.mean(torch.relu(torch.abs(sro_ppm_t) - 48.0) ** 2 / (15.0**2))
                        + 4.0 * (torch.relu(sro_span_t - 82.0) ** 2 / (12.0**2))
                    )
                return loss

            opt_p = torch.optim.Adam(params, lr=0.005)
            for _ in range(min(300 if deep_polish else 220, n_iters)):
                opt_p.zero_grad()
                _eval_loss().backward()
                opt_p.step()

            # Stage B1: 2nd-order L-BFGS polish cleanly resolves coupled (geometry <-> acoustic SRO) valley!
            opt_lbfgs = torch.optim.LBFGS(
                params, lr=0.8, max_iter=120 if deep_polish else 80, history_size=40, line_search_fn="strong_wolfe"
            )

            def _closure():
                opt_lbfgs.zero_grad()
                l_val = _eval_loss()
                l_val.backward()
                return l_val

            opt_lbfgs.step(_closure)

            # Stage B2 (deep GPU runs): gentle IRLS Huber tightening suppresses multipath outliers without losing ILD/IMU!
            if deep_polish:
                huber_delta[0] = 0.012
                opt_lbfgs2 = torch.optim.LBFGS(
                    params, lr=0.7, max_iter=80, history_size=40, line_search_fn="strong_wolfe"
                )

                def _closure2():
                    opt_lbfgs2.zero_grad()
                    l_val = _eval_loss()
                    l_val.backward()
                    return l_val

                opt_lbfgs2.step(_closure2)

            with torch.no_grad():
                mc_t = m_t - m_t.mean(0, keepdim=True)
                cdc_t = cd_t - cd_t.mean()
                sro_ppm_t = (sro_sc - sro_sc.mean()) * 100.0 if solve_sro else torch.zeros(P, dtype=torch.float64, device=cpu)
                sro_mps = sro_ppm_t * (1e-6 * C_SOUND)
                gc_t = g_t - g_t.mean()
                Dc_t = torch.exp(dc_t).clamp(0.6, 10.0)
                di_e = torch.norm(s_t[tk_p] - mc_t[ti_p], dim=1).clamp(min=0.08)
                dj_e = torch.norm(s_t[tk_p] - mc_t[tj_p], dim=1).clamp(min=0.08)
                err_ms_t = torch.abs((di_e - dj_e) + (cdc_t[ti_p] - cdc_t[tj_p]) + (sro_mps[ti_p] - sro_mps[tj_p]) * tdt_p[tk_p] - td_p) / C_SOUND * 1000.0
                tdoa_med_ms = float(torch.median(err_ms_t).item())
                tdoa_p90_ms = float(torch.quantile(err_ms_t, 0.90).item())
                r_mat_e = torch.norm(s_t[:, None, :] - mc_t[None, :, :], dim=2)
                E_pred_e = 10.0 * torch.log10(1.0 / (r_mat_e**2 + 0.16) + 1.0 / (Dc_t**2)) + gc_t[None, :]
                ild_mae_db = float(torch.mean(torch.abs((E_pred_e - E_pred_e.mean(dim=1, keepdim=True)) - t_ild_p)).item())
                z_pen = float(torch.mean(torch.relu(torch.abs(mc_t[:, 2]) - 0.38) ** 2).item())
                sro_pen = float(torch.mean(torch.relu(torch.abs(sro_ppm_t) - 48.0) ** 2 / (15.0**2)).item()) if solve_sro else 0.0
                sro_span_v = float((torch.max(sro_ppm_t) - torch.min(sro_ppm_t)).item()) if solve_sro else 0.0
                sro_span_pen = max(0.0, (sro_span_v - 82.0) / 12.0) ** 2
                s_out_pen = float(torch.mean(torch.relu(torch.norm(s_t, dim=1) - 6.0) ** 2).item())
                select_score = (
                    tdoa_med_ms / 0.025
                    + tdoa_p90_ms / 0.45
                    + ild_mae_db / 1.35
                    + 4.0 * z_pen
                    + 1.5 * sro_pen
                    + 2.0 * sro_span_pen
                    + 0.5 * s_out_pen
                )
                if has_cl:
                    cos_p = torch.cos(dpsi_rad)
                    sin_p = torch.sin(dpsi_rad)
                    top_rot = torch.stack(
                        [
                            cos_p * t_top0[:, 0] - sin_p * t_top0[:, 1],
                            sin_p * t_top0[:, 0] + cos_p * t_top0[:, 1],
                            t_top0[:, 2],
                        ],
                        dim=1,
                    )
                    vec_e = s_t[ck] - mc_t[ci]
                    u_dir_e = vec_e / torch.norm(vec_e, dim=1, keepdim=True).clamp(min=0.15)
                    pred_c_e = -(t_mlen[ci] * cbf) * torch.sum(u_dir_e * top_rot[ci], dim=1)
                    clap_rmse_us = float(torch.sqrt(torch.mean(((pred_c_e - cdm) / C_SOUND) ** 2)).item() * 1e6)
                    select_score += clap_rmse_us / 38.0

                mc_o = mc_t.numpy()
                s_o = s_t.numpy()
                d_o = (cdc_t / C_SOUND).numpy()
                sro_o = sro_ppm_t.numpy()
                dpsi_o = np.degrees(dpsi_rad.numpy()) if has_cl else np.zeros(P, dtype=np.float64)
                g_o = gc_t.numpy()
                dc_o = float(Dc_t.item())
            return mc_o, s_o, d_o, sro_o, dpsi_o, g_o, dc_o, select_score
        finally:
            torch.set_num_threads(prev_threads)

    # 4. Phase A: Dense multi-start GPU 3D Bundle Adjustment WITH joint SRO
    all_idx = np.arange(K, dtype=np.int64)
    deep_run = n_restarts >= 64
    phase_a_cands = _run_batched_bundle(
        all_idx,
        n_batch=n_restarts,
        run_seed=seed,
        n_iters=2600 if deep_run else 1600,
        top_k=20 if deep_run else 5,
    )

    # 5. Blind rigid ENU orientation alignment via clean F1+F2 intra-phone clap bearings (1 deg -> 0.1 deg!)
    top_dir_w = np.stack([ph.top_dir_w for ph in phones], axis=0)
    mic_len = np.array([ph.mic_len_m for ph in phones], dtype=np.float64)
    has_claps = len(clap_obs) >= 4

    def _align_to_enu(m_cand: np.ndarray, s_cand: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        if not has_claps:
            return 0.0, 0.0, 0.0, m_cand.copy(), s_cand.copy()
        orient_cands: list[tuple[np.ndarray, np.ndarray]] = [(m_cand, s_cand)]
        if P >= 3:
            m_c0 = m_cand - m_cand.mean(axis=0, keepdims=True)
            _, sv, vt = np.linalg.svd(m_c0, full_matrices=False)
            if sv[0] > 1e-6 and (sv[2] / sv[0]) < 0.45:
                R_pca = vt.copy()
                if np.linalg.det(R_pca) < 0:
                    R_pca[2] *= -1.0
                s_pca = (s_cand - m_cand.mean(axis=0, keepdims=True)) @ R_pca.T
                m_pca = m_c0 @ R_pca.T
                if float(np.median(s_pca[:, 2])) < 0.0:
                    R_flip = np.diag([1.0, -1.0, -1.0])
                    m_pca = m_pca @ R_flip.T
                    s_pca = s_pca @ R_flip.T
                orient_cands.append((m_pca, s_pca))

        def _eval_yaw(m_base: np.ndarray, s_base: np.ndarray, mirror: float, yaw_deg: float):
            M_mir = np.diag([1.0, mirror, 1.0])
            th = np.radians(yaw_deg)
            R = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
            mr = (m_base @ M_mir.T) @ R.T
            sr_p = (s_base @ M_mir.T) @ R.T
            preds, meas = [], []
            for k_c, i_c, t_meas, _, b_frac in clap_obs:
                v = sr_p[k_c] - mr[i_c]
                u = v / (np.linalg.norm(v) + 1e-12)
                preds.append(-(mic_len[i_c] * b_frac / C_SOUND) * float(np.dot(u, top_dir_w[i_c])))
                meas.append(t_meas)
            preds_a, meas_a = np.array(preds), np.array(meas)
            rmse_us = float(np.sqrt(np.mean((preds_a - meas_a) ** 2)) * 1e6)
            corr = float(np.corrcoef(preds_a, meas_a)[0, 1]) if np.std(preds_a) > 1e-12 else 0.0
            return rmse_us, corr, float(yaw_deg), mr, sr_p

        best_meta = None
        for o_i, (m_base, s_base) in enumerate(orient_cands):
            for mirror in (1.0, -1.0):
                for yaw_deg in range(0, 360, 1):
                    res_y = _eval_yaw(m_base, s_base, mirror, float(yaw_deg))
                    if best_meta is None or res_y[0] < best_meta[0][0]:
                        best_meta = (res_y, o_i, mirror, float(yaw_deg))
        # Fine 0.1-degree local polish around best coarse yaw
        best_align, best_oi, best_mir, best_y0 = best_meta
        m_b, s_b = orient_cands[best_oi]
        for y_fine in np.linspace(best_y0 - 1.5, best_y0 + 1.5, 31):
            res_f = _eval_yaw(m_b, s_b, best_mir, float(y_fine))
            if res_f[0] < best_align[0]:
                best_align = res_f
        return best_align

    # 6. Phase B: Multi-basin FP64 joint polish solving 3D geometry + acoustic affine clock + F4 gravity-locked yaw
    best_joint = None
    for m_c, s_c, d_c, sro_c, g_c, dc_c in phase_a_cands:
        b_rmse, b_corr, y_deg, m_en, s_en = _align_to_enu(m_c, s_c)
        res = _run_fp64_joint_polish(
            all_idx, m_en, s_en, d_c, g_c, dc_c, use_claps=has_claps, sro_init=sro_c, n_iters=650, deep_polish=deep_run
        )
        if best_joint is None or res[7] < best_joint[0]:
            best_joint = (res[7], b_rmse, b_corr, y_deg, res)
    _, blind_rmse_us, blind_corr, yaw_best_deg, (m_enu, s_enu, delta_s, sro_zm_ppm, dpsi_deg, g_sol, Dc_sol, _) = best_joint
    ppm_rel = sro_zm_ppm - sro_zm_ppm[ref_idx]

    # Apply refined gravity-locked per-phone horizontal yaw delta around World +Z (tilt unchanged!)
    for i, ph in enumerate(phones):
        th = np.radians(float(dpsi_deg[i]))
        Rz = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
        ph.R_p2w = Rz @ ph.R_p2w
        ph.top_dir_w = ph.R_p2w @ np.array([0.0, 1.0, 0.0])
        ph.screen_dir_w = ph.R_p2w @ np.array([0.0, 0.0, 1.0])
    top_dir_w = np.stack([ph.top_dir_w for ph in phones], axis=0)

    # 7. Genuine zero-leakage 80/20 held-out cross-validation (Phase A + Phase B on 80% split ONLY!)
    val_mask = np.zeros(K, dtype=bool)
    val_mask[0::5] = True
    train_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]
    val_errs_ms = []
    if len(train_idx) >= 5 and len(val_idx) >= 1:
        cv_cands = _run_batched_bundle(
            train_idx,
            n_batch=min(256, n_restarts) if deep_run else min(24, n_restarts),
            run_seed=seed + 101,
            n_iters=1800 if deep_run else 1200,
            top_k=8 if deep_run else 4,
        )
        best_cv = None
        for m_cv0, s_cv0, d_cv0, sro_cv0, g_cv0, dc_cv0 in cv_cands:
            res_cv = _run_fp64_joint_polish(
                train_idx, m_cv0, s_cv0, d_cv0, g_cv0, dc_cv0, use_claps=False, sro_init=sro_cv0, n_iters=450, deep_polish=deep_run
            )
            if best_cv is None or res_cv[7] < best_cv[7]:
                best_cv = res_cv
        m_cv, _, d_cv, sro_cv, _, _, _, _ = best_cv
        fit_k, fit_i, fit_j, fit_d = [], [], [], []
        test_edges = []
        valid_v = []
        for kv in val_idx:
            items = list(ev_obs[int(kv)].items())
            if len(items) < 3:
                continue
            fit_it, tst_it = (items[0::2], items[1::2]) if len(items) >= 6 else (items[:-1], items[-1:])
            loc_id = len(valid_v)
            valid_v.append(int(kv))
            dt_v = ev_dt[int(kv)]
            for (i_e, j_e), (t_e, _) in fit_it:
                fit_k.append(loc_id)
                fit_i.append(i_e)
                fit_j.append(j_e)
                t_corr = t_e - (sro_cv[i_e] - sro_cv[j_e]) * 1e-6 * dt_v
                fit_d.append(t_corr * C_SOUND)
            for (i_t, j_t), (t_t, _) in tst_it:
                test_edges.append((loc_id, i_t, j_t, t_t, dt_v))
        if valid_v:
            m_f = torch.tensor(m_cv, dtype=torch.float32, device=device)
            d_f = torch.tensor(d_cv * C_SOUND, dtype=torch.float32, device=device)
            sk_all = torch.tensor(
                np.tile([0.0, 0.0, 0.5], (len(valid_v), 1)), dtype=torch.float32, device=device, requires_grad=True
            )
            fk = torch.tensor(fit_k, dtype=torch.long, device=device)
            fi = torch.tensor(fit_i, dtype=torch.long, device=device)
            fj = torch.tensor(fit_j, dtype=torch.long, device=device)
            fd = torch.tensor(fit_d, dtype=torch.float32, device=device)
            ov = torch.optim.Adam([sk_all], lr=0.10)
            for _ in range(250):
                ov.zero_grad()
                e = (
                    torch.norm(sk_all[fk] - m_f[fi], dim=1)
                    - torch.norm(sk_all[fk] - m_f[fj], dim=1)
                    + (d_f[fi] - d_f[fj])
                    - fd
                )
                torch.nn.functional.huber_loss(e, torch.zeros_like(e), delta=0.03).backward()
                ov.step()
            sk_np = sk_all.detach().cpu().numpy().astype(np.float64)
            for loc_id, i_t, j_t, t_t, dt_v in test_edges:
                pred_t = (
                    np.linalg.norm(sk_np[loc_id] - m_cv[i_t]) - np.linalg.norm(sk_np[loc_id] - m_cv[j_t])
                ) / C_SOUND + (d_cv[i_t] - d_cv[j_t]) + (sro_cv[i_t] - sro_cv[j_t]) * 1e-6 * dt_v
                val_errs_ms.append(abs(pred_t - t_t) * 1000.0)
    val_med_ms = float(np.median(val_errs_ms)) if val_errs_ms else 0.0

    # Compute final fit diagnostics (including affine acoustic SRO term)
    obs_k, obs_i, obs_j, obs_d_m = [], [], [], []
    for k, g in enumerate(ev_obs):
        for (i, j), (t_val, _) in g.items():
            obs_k.append(k)
            obs_i.append(i)
            obs_j.append(j)
            obs_d_m.append(t_val * C_SOUND)
    obs_k_arr = np.array(obs_k, dtype=np.int64)
    obs_i_arr = np.array(obs_i, dtype=np.int64)
    obs_j_arr = np.array(obs_j, dtype=np.int64)
    obs_d_arr = np.array(obs_d_m, dtype=np.float64)

    di = np.linalg.norm(s_enu[obs_k_arr] - m_enu[obs_i_arr], axis=1)
    dj = np.linalg.norm(s_enu[obs_k_arr] - m_enu[obs_j_arr], axis=1)
    sro_dt = (sro_zm_ppm[obs_i_arr] - sro_zm_ppm[obs_j_arr]) * 1e-6 * ev_dt[obs_k_arr]
    err_ms = np.abs(((di - dj) / C_SOUND + (delta_s[obs_i_arr] - delta_s[obs_j_arr]) + sro_dt) - obs_d_arr / C_SOUND) * 1000.0

    r_mat = np.linalg.norm(s_enu[:, None, :] - m_enu[None, :, :], axis=2)
    E_pred = 10.0 * np.log10(1.0 / (r_mat**2 + 0.16) + 1.0 / (Dc_sol**2)) + g_sol[None, :]
    ild_p = E_pred - E_pred.mean(axis=1, keepdims=True)
    ild_m = 10.0 * np.log10(ev_energy + 1e-16)
    ild_m -= ild_m.mean(axis=1, keepdims=True)
    E_pure = 10.0 * np.log10(1.0 / (r_mat**2 + 0.16) + 1.0 / (Dc_sol**2))
    E_pure -= E_pure.mean(axis=1, keepdims=True)

    joint_imu_corr, joint_imu_rmse_us = blind_corr, blind_rmse_us
    if has_claps:
        c_preds = [
            -(mic_len[i_c] * b_frac / C_SOUND)
            * float(np.dot((s_enu[k_c] - m_enu[i_c]) / (np.linalg.norm(s_enu[k_c] - m_enu[i_c]) + 1e-12), top_dir_w[i_c]))
            for k_c, i_c, _, _, b_frac in clap_obs
        ]
        c_meas = [t_m for _, _, t_m, _, _ in clap_obs]
        joint_imu_rmse_us = float(np.sqrt(np.mean((np.array(c_preds) - np.array(c_meas)) ** 2)) * 1e6)
        joint_imu_corr = float(np.corrcoef(c_preds, c_meas)[0, 1])

    # F1: Exact 3D coordinates of all 3P capsules (ch0=Top pinhole, ch1=Back bump near top, ch2=Bottom edge)
    capsule_pos = np.zeros((P, 3, 3), dtype=np.float64)
    for i, ph in enumerate(phones):
        L = ph.mic_len_m
        loc_offsets = np.array([
            [0.0, +0.50 * L, 0.0],     # ch0: Top edge pinhole
            [0.0, +0.26 * L, -0.004],  # ch1: Back camera bump (~3.4 cm below Top, ~10.8 cm above Bottom)
            [0.0, -0.50 * L, 0.0],     # ch2: Bottom edge (14.2-15.5 cm baseline from Top)
        ])
        for c in range(3):
            capsule_pos[i, c] = m_enu[i] + ph.R_p2w @ loc_offsets[c]

    # 8. Single-pass 64-tap Kaiser-windowed sinc resampling onto rigid [s0_trim, s1_trim) timeline (F3!)
    N_trim = s1_trim - s0_trim
    t_grid_trim = np.arange(s0_trim, s1_trim, dtype=np.float64)
    t_mid_samp = t_mid_s * sr
    synced = np.zeros((P, N_trim, 3), dtype=np.float32)
    for i, ph in enumerate(phones):
        shift_exact = float(coarse_samp[i]) - (delta_s[i] - delta_s[ref_idx]) * sr
        synced[i] = _sinc_resample_phone(
            ph.audio,
            t_grid_trim,
            shift_exact,
            float(ppm_rel[i]),
            t_mid_samp=t_mid_samp,
            num_taps=64,
            beta=8.0,
        )

    # 9. F5: Remove single-phone persistent narrowband hardware whines (e.g. ec53e7 1 kHz tone) before fusion
    synced, notched_tonals = notch_single_phone_tonals(synced, phones, sr=sr, q_factor=40.0)

    geom = GeometrySolution(
        phone_pos_enu=m_enu,
        capsule_pos_enu=capsule_pos,
        clock_offset_s=delta_s,
        coarse_shift_samp=coarse_samp,
        ppm_rel=ppm_rel,
        mic_gain_db=g_sol,
        critical_dist_m=Dc_sol,
        event_times_s=ev_times,
        event_pos_enu=s_enu,
        tdoa_median_ms=float(np.median(err_ms)),
        tdoa_p90_ms=float(np.percentile(err_ms, 90)),
        tdoa_inlier_pct=float(np.mean(err_ms < 0.1) * 100.0),
        val_tdoa_median_ms=val_med_ms,
        ild_corr_full=float(np.corrcoef(ild_p.ravel(), ild_m.ravel())[0, 1]),
        ild_corr_pure_dist=float(np.corrcoef(E_pure.ravel(), ild_m.ravel())[0, 1]),
        ild_mae_db=float(np.mean(np.abs(ild_p - ild_m))),
        blind_imu_corr=blind_corr,
        blind_imu_rmse_us=blind_rmse_us,
        joint_imu_corr=joint_imu_corr,
        joint_imu_rmse_us=joint_imu_rmse_us,
        yaw_bias_deg=float(yaw_best_deg),
        n_tdoa_edges=len(obs_d_arr),
        n_imu_obs=len(clap_obs),
        lower_bound_dist_m=D_lb,
        sro_acoustic_ppm=ppm_rel,
        phone_yaw_delta_deg=dpsi_deg,
        notched_tonals=notched_tonals,
        t_mid_s=t_mid_s,
    )
    print(
        f"[Stage 1 SLAM V5] {P} phones ({3*P} mics) solved in {time.time()-t0:.1f}s | "
        f"TDOA med={geom.tdoa_median_ms:.4f} ms ({geom.tdoa_median_ms*0.343*1000:.1f} mm), "
        f"80/20 CV={geom.val_tdoa_median_ms:.4f} ms | "
        f"Blind IMU r={geom.blind_imu_corr:+.3f} (joint {geom.joint_imu_corr:+.3f}) | "
        f"ILD r={geom.ild_corr_full:+.3f} | "
        f"SRO=[{', '.join(f'{phones[i].short_name}:{ppm_rel[i]:+.1f}' for i in range(P))}] ppm"
        + (f" | Notched={notched_tonals}" if notched_tonals else "")
    )
    return geom, synced, (s0_trim, s1_trim)


def map_room_acoustics(
    synced: np.ndarray,
    phones: list[PhoneRecord],
    geom: GeometrySolution,
    trim_bounds: tuple[int, int],
    ref_idx: int,
) -> RoomAcoustics:
    """
    Stage 2: Maps frequency-dependent RT60(f), EDT, per-location DRR, early
    reflection delays, and diffuse-field per-capsule spectral coloration EQ.
    """
    P, N_trim, C_ch = synced.shape
    sr = phones[0].sr
    t_trim_offset = trim_bounds[0] / sr

    # 1. Detect natural room-wide impulsive probes (claps) via multi-phone consensus
    clap_times = detect_multiphone_impulses(synced, sr, min_sep_s=0.45)
    bands = [
        ("125-300Hz", (125.0, 300.0)),
        ("300-700Hz", (300.0, 700.0)),
        ("700-1500Hz", (700.0, 1500.0)),
        ("1500-3500Hz", (1500.0, 3500.0)),
        ("3500-8000Hz", (3500.0, 8000.0)),
    ]
    rt60_band_vals: dict[str, list[float]] = {b[0]: [] for b in bands}
    clap_drrs, clap_rt60s, clap_edts, clap_pos_list = [], [], [], []
    early_peaks_ms: list[float] = []
    edc_len = int(0.40 * sr)
    edc_curves_db: list[np.ndarray] = []

    for tc in clap_times:
        pk = int(tc * sr)
        if pk < int(0.05 * sr) or pk + int(0.65 * sr) >= N_trim:
            continue
        # Match clap to nearest SLAM event position
        k_near = int(np.argmin(np.abs(geom.event_times_s - (tc + t_trim_offset))))
        clap_pos_list.append(geom.event_pos_enu[k_near])

        drr_c, rt_c, edt_c = [], [], []
        for pi in range(P):
            seg_raw = synced[pi, pk - int(0.02 * sr) : pk + int(0.60 * sr), 2]
            seg_b = bandpass(seg_raw, sr, 200.0, 8000.0)
            mx = int(np.argmax(np.abs(seg_b[: int(0.06 * sr)])))
            tail_full = seg_b[mx : mx + int(0.50 * sr)]
            # Detect if speech resumes inside the 500ms tail (energy rebound > +6 dB over preceding 50ms)
            # and truncate Schroeder integration cleanly before speech!
            e_10ms = uniform_filter1d(tail_full**2, size=int(0.015 * sr))
            end_i = len(tail_full)
            for idx_r in range(int(0.08 * sr), len(e_10ms) - int(0.02 * sr), int(0.01 * sr)):
                if e_10ms[idx_r] > 3.5 * np.min(e_10ms[int(0.04 * sr) : idx_r]):
                    end_i = idx_r
                    break
            tail = tail_full[: max(int(0.18 * sr), end_i)]
            nf = float(np.percentile(tail**2, 15.0))
            e2 = np.maximum(tail**2 - nf, 0.0)
            e_dir = float(np.sum(e2[: int(0.005 * sr)]))
            e_rev = float(np.sum(e2[int(0.005 * sr) : min(len(e2), int(0.40 * sr))]))
            drr_c.append(10.0 * np.log10((e_dir + 1e-20) / (e_rev + 1e-20)))

            edc = np.cumsum(e2[::-1])[::-1]
            edc_db = 10.0 * np.log10(edc / (edc[0] + 1e-20) + 1e-12)
            if len(edc_db) >= edc_len:
                edc_curves_db.append(edc_db[:edc_len:24])  # 0.5 ms grid
            i5 = np.where(edc_db <= -5.0)[0]
            i10 = np.where(edc_db <= -10.0)[0]
            i25 = np.where(edc_db <= -25.0)[0]
            if len(i10):
                edt_c.append(6.0 * i10[0] / sr)
            if len(i5) and len(i25) and i25[0] > i5[0]:
                rt_est = 3.0 * (i25[0] - i5[0]) / sr
                if 0.12 <= rt_est <= 1.2:
                    rt_c.append(rt_est)

            # Early reflections (3..45 ms) peaks in smoothed energy envelope
            env_er = uniform_filter1d(tail[: int(0.045 * sr)] ** 2, size=int(0.0015 * sr))
            pks_er, _ = find_peaks(env_er[int(0.003 * sr) :], distance=int(0.0025 * sr), prominence=0.02 * np.max(env_er))
            for pe in pks_er[:3]:
                early_peaks_ms.append(float((pe + int(0.003 * sr)) / sr * 1000.0))

            # Frequency-dependent RT60(f)
            for bname, (flo, fhi) in bands:
                sb = bandpass(seg_raw, sr, flo, fhi)
                tb = sb[mx : mx + len(tail)]
                nfb = float(np.percentile(tb**2, 15.0))
                eb2 = np.maximum(tb**2 - nfb, 0.0)
                edcb = np.cumsum(eb2[::-1])[::-1]
                edcb_db = 10.0 * np.log10(edcb / (edcb[0] + 1e-20) + 1e-12)
                j5 = np.where(edcb_db <= -5.0)[0]
                j25 = np.where(edcb_db <= -25.0)[0]
                if len(j5) and len(j25) and j25[0] > j5[0]:
                    rtb = 3.0 * (j25[0] - j5[0]) / sr
                    if 0.12 <= rtb <= 1.2:
                        rt60_band_vals[bname].append(rtb)

        clap_drrs.append(float(np.median(drr_c)) if drr_c else -4.0)
        clap_rt60s.append(float(np.median(rt_c)) if rt_c else 0.40)
        clap_edts.append(float(np.median(edt_c)) if edt_c else 0.35)

    rt60_by_band = {
        bname: float(np.median(vals)) if vals else 0.40
        for bname, vals in rt60_band_vals.items()
    }
    rt60_broad = float(np.median(clap_rt60s)) if clap_rt60s else 0.40
    edt_broad = float(np.median(clap_edts)) if clap_edts else 0.35
    drr_med = float(np.median(clap_drrs)) if clap_drrs else -4.5

    if edc_curves_db:
        edc_raw_db = np.median(np.vstack(edc_curves_db), axis=0).astype(np.float32)
        edc_time_ms = (np.arange(len(edc_raw_db)) * 24.0 / sr * 1000.0).astype(np.float32)
    else:
        edc_time_ms, edc_raw_db = None, None

    # Summarize dominant early reflection arrival bins (histogram peaks in 3..45 ms)
    if early_peaks_ms:
        hist, edges = np.histogram(early_peaks_ms, bins=np.arange(3.0, 46.0, 2.0))
        top_bins = np.argsort(hist)[-5:][::-1]
        early_ref_ms = sorted(float(0.5 * (edges[b] + edges[b + 1])) for b in top_bins if hist[b] >= 2)
    else:
        early_ref_ms = []

    # 2. 21-Capsule Diffuse-Field Self-Calibration + Capsule Health Mask + ch1-ch2 Diffuse Coherence!
    #    Use late clap decay tails (50..280 ms post-clap) where room sound is genuinely diffuse and
    #    spatially uniform across all P phones; blend with moderate diffuse speech frames if <2 claps.
    tail_chunks = []
    for tc in clap_times:
        s_a = int((tc + 0.050) * sr)
        s_b = min(N_trim, int((tc + 0.280) * sr))
        if s_b - s_a >= 2048:
            tail_chunks.append(np.arange(s_a, s_b))

    if len(tail_chunks) >= 2:
        diff_samples = np.concatenate(tail_chunks)
        calib_src = f"{len(tail_chunks)} late clap tails"
    else:
        env_all = np.mean(
            np.stack([envelope_hz(bandpass(synced[i, :, 1], sr, 300.0, 3000.0), sr, 50) for i in range(P)], axis=0),
            axis=0,
        )
        thr_lo = float(np.percentile(env_all, 25.0)) * 2.5
        cand_act = env_all > thr_lo
        if np.sum(cand_act) >= 20:
            hi_cap = float(np.percentile(env_all[cand_act], 80.0))
            act_frames = np.where(cand_act & (env_all <= hi_cap))[0]
        else:
            act_frames = np.where(cand_act)[0]
        if len(act_frames) < 10:
            act_frames = np.arange(len(env_all))
        hop50 = sr // 50
        diff_samples = np.concatenate([np.arange(f * hop50, min(N_trim, (f + 1) * hop50)) for f in act_frames])
        calib_src = "diffuse speech frames"

    nperseg = 1024
    freqs_eq = np.fft.rfftfreq(nperseg, 1.0 / sr)
    F_eq = len(freqs_eq)
    psd_all = np.zeros((P, C_ch, F_eq), dtype=np.float64)
    for i in range(P):
        for c in range(C_ch):
            _, pxx = welch(synced[i, diff_samples, c], fs=sr, nperseg=nperseg)
            psd_all[i, c] = pxx + 1e-18

    # Normalize each capsule by healthy 400-2800 Hz speech anchor so we calibrate coloration, not distance
    sb = (freqs_eq >= 400.0) & (freqs_eq <= 2800.0)
    psd_norm = psd_all / np.mean(psd_all[:, :, sb], axis=2, keepdims=True)

    # Identify flat face-down Crown-PZM boundary-mic reference phone (e.g. pixel4-3ee5bf) if present
    flat_indices = [i for i, ph in enumerate(phones) if ph.is_flat]
    boundary_phone_idx = flat_indices[0] if flat_indices else None

    # Construct comb-free reference diffuse spectrum:
    # - 120..7500 Hz: median across all phones' unobstructed Back (ch1) + flat boundary phone
    # - >7500 Hz: median across all phones' full-bandwidth Bottom (ch2)
    med_ch1 = np.median(psd_norm[:, 1, :], axis=0)
    med_ch2 = np.median(psd_norm[:, 2, :], axis=0)
    if boundary_phone_idx is not None:
        # Blend flat boundary phone's comb-free response gently with cross-phone diffuse median
        ref_mid = 0.65 * med_ch1 + 0.35 * psd_norm[boundary_phone_idx, 1, :]
    else:
        ref_mid = med_ch1
    # Smooth frequency crossover from ch1 (flat 120-7kHz) to ch2 (full HF bandwidth >7kHz)
    w_hf = np.clip((freqs_eq - 6000.0) / 3000.0, 0.0, 1.0)
    ref_psd = (1.0 - w_hf) * ref_mid + w_hf * med_ch2

    # F2: Compute per-capsule frequency-dependent health weight in [0..1]
    # Automatically detects blocked ports (44bc2f ch0 -25 dB @ 8-12 kHz) and non-XL ch0 HF rolloff (-20 dB > 10 kHz)
    capsule_health = np.ones((P, C_ch, F_eq), dtype=np.float32)
    uhf_band = (freqs_eq >= 12000.0) & (freqs_eq <= 18000.0)
    for i in range(P):
        for c in range(C_ch):
            rel_db = 10.0 * np.log10((psd_norm[i, c] + 1e-18) / (ref_psd + 1e-18))
            rel_smooth = uniform_filter1d(rel_db, size=9)
            # Smoothly zero-weight any capsule band dropping > 8 dB below healthy peer median
            h_f = np.clip((rel_smooth + 14.0) / 6.0, 0.0, 1.0)
            # Explicitly protect against non-XL ch0 pinhole rolloff above 8 kHz (F2!)
            if c == 0:
                ch0_vs_ch2_uhf = float(
                    10.0 * np.log10(
                        (np.mean(psd_norm[i, 0, uhf_band]) + 1e-18) / (np.mean(psd_norm[i, 2, uhf_band]) + 1e-18)
                    )
                )
                if ch0_vs_ch2_uhf < -6.0:
                    # Smooth cosine rolloff to 0.0 from 6.5 kHz to 8.2 kHz
                    hf_cut = 1.0 - np.clip((freqs_eq - 6500.0) / 1700.0, 0.0, 1.0)
                    h_f = np.minimum(h_f, 0.5 * (1.0 - np.cos(np.pi * hf_cut)))
            capsule_health[i, c] = h_f.astype(np.float32)

    # Smooth bounded diffuse-field inverse coloration EQ (only boosts healthy capsule bands!)
    eq_gain_db = np.zeros((P, C_ch, F_eq), dtype=np.float32)
    eq_band = (freqs_eq >= 110.0) & (freqs_eq <= 14000.0)
    for i in range(P):
        max_eq = 5.0 if phones[i].is_flat else 4.0
        for c in range(C_ch):
            diff_db = 10.0 * np.log10((ref_psd + 1e-18) / (psd_norm[i, c] + 1e-18))
            smooth_db = uniform_filter1d(diff_db, size=11)
            # Gate EQ strictly by capsule health so rolled-off/blocked ports are NEVER boosted!
            smooth_db = smooth_db * capsule_health[i, c]
            smooth_db[~eq_band] = 0.0
            eq_gain_db[i, c] = np.clip(smooth_db, -max_eq, max_eq).astype(np.float32)

    # 3. Measure real intra-phone ch1-ch2 diffuse field coherence directly from late clap tails (CDR!)
    #    Strictly uses ch1-ch2 (10-12 cm wide baseline, NEVER co-located/rolled-off ch0-ch1!)
    diffuse_coh_12 = np.zeros((P, F_eq), dtype=np.float32)
    for i, ph in enumerate(phones):
        d12 = float(np.linalg.norm(geom.capsule_pos_enu[i, 1] - geom.capsule_pos_enu[i, 2]))
        if d12 < 0.03:
            d12 = 0.76 * ph.mic_len_m
        theo_sinc = np.sinc(2.0 * freqs_eq * d12 / C_SOUND).astype(np.float64)
        if len(tail_chunks) >= 2 and C_ch >= 3:
            s11_acc = np.zeros(F_eq, dtype=np.float64)
            s22_acc = np.zeros(F_eq, dtype=np.float64)
            s12_acc = np.zeros(F_eq, dtype=np.complex128)
            for idx_ch in tail_chunks:
                _, p11 = welch(synced[i, idx_ch, 1], fs=sr, nperseg=nperseg)
                _, p22 = welch(synced[i, idx_ch, 2], fs=sr, nperseg=nperseg)
                _, p12 = csd(synced[i, idx_ch, 1], synced[i, idx_ch, 2], fs=sr, nperseg=nperseg)
                s11_acc += p11
                s22_acc += p22
                s12_acc += p12
            meas_coh = np.real(s12_acc) / np.sqrt(np.maximum(s11_acc * s22_acc, 1e-24))
            meas_coh = uniform_filter1d(np.clip(meas_coh, -0.5, 0.98), size=5)
            # Blend 70% measured clap-tail diffuse coherence + 30% physical isotropic sinc prior
            diffuse_coh_12[i] = np.clip(0.70 * meas_coh + 0.30 * theo_sinc, -0.4, 0.98).astype(np.float32)
        else:
            diffuse_coh_12[i] = np.clip(theo_sinc, -0.4, 0.98).astype(np.float32)

    print(
        f"[Stage 2 Acoustics V5] {len(clap_times)} natural claps ({calib_src}) | "
        f"RT60={rt60_broad:.2f}s (EDT={edt_broad:.2f}s) | "
        f"Bands: " + ", ".join(f"{k}={v:.2f}s" for k, v in rt60_by_band.items())
        + f" | DRR_5ms={drr_med:+.1f} dB | D_c={geom.critical_dist_m:.2f} m"
        + (f" | Boundary ref={phones[boundary_phone_idx].short_name}" if boundary_phone_idx is not None else "")
    )
    return RoomAcoustics(
        clap_times_trim_s=clap_times,
        clap_pos_enu=np.array(clap_pos_list, dtype=np.float64) if clap_pos_list else np.zeros((0, 3)),
        clap_drr_5ms_db=clap_drrs,
        clap_rt60_broad_s=clap_rt60s,
        rt60_by_band_s=rt60_by_band,
        rt60_broad_s=rt60_broad,
        edt_broad_s=edt_broad,
        drr_median_db=drr_med,
        critical_dist_m=geom.critical_dist_m,
        early_reflections_ms=early_ref_ms,
        diffuse_eq_freqs_hz=freqs_eq,
        diffuse_eq_gain_db=eq_gain_db,
        edc_time_ms=edc_time_ms,
        edc_raw_db=edc_raw_db,
        capsule_health=capsule_health,
        diffuse_coh_12_freqs_hz=freqs_eq,
        diffuse_coh_12=diffuse_coh_12,
        boundary_phone_idx=boundary_phone_idx,
    )


def _rts_kalman_smooth_3d(
    obs_pos: np.ndarray,
    obs_conf: np.ndarray,
    dt: float,
    sigma_acc: float = 1.8,
    sigma_obs_base: float = 0.25,
    gate_m: float = 1.6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Forward-backward Rauch-Tung-Striebel (RTS) Kalman smoother with 3D constant-velocity
    human walking dynamics and soft Huber innovation gating to reject multipath jumps.
    State x = [px, py, pz, vx, vy, vz]^T.
    """
    T = len(obs_pos)
    F = np.eye(6, dtype=np.float64)
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    Q = np.zeros((6, 6), dtype=np.float64)
    q_pp = 0.25 * (dt**4) * (sigma_acc**2)
    q_pv = 0.50 * (dt**3) * (sigma_acc**2)
    q_vv = (dt**2) * (sigma_acc**2)
    for d in range(3):
        Q[d, d] = q_pp
        Q[d, d + 3] = Q[d + 3, d] = q_pv
        Q[d + 3, d + 3] = q_vv
    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    # Initialize at first high-confidence observation
    good_idx = np.where(obs_conf > 0.25)[0]
    p_init = obs_pos[good_idx[0]] if len(good_idx) else np.zeros(3)
    x_filt = np.zeros((T, 6), dtype=np.float64)
    P_filt = np.zeros((T, 6, 6), dtype=np.float64)
    x_pred = np.zeros((T, 6), dtype=np.float64)
    P_pred = np.zeros((T, 6, 6), dtype=np.float64)

    x_cur = np.concatenate([p_init, np.zeros(3)])
    P_cur = np.diag([1.0, 1.0, 0.5, 0.5, 0.5, 0.2])

    for t in range(T):
        if t == 0:
            xp, Pp = x_cur, P_cur
        else:
            xp = F @ x_filt[t - 1]
            Pp = F @ P_filt[t - 1] @ F.T + Q
        x_pred[t] = xp
        P_pred[t] = Pp

        conf = float(obs_conf[t])
        if conf > 0.08:
            y = obs_pos[t] - H @ xp
            r_std = sigma_obs_base / max(conf, 0.08)
            # Soft Huber innovation inflation rejects isolated single-frame wall-reflection jumps
            innov = float(np.linalg.norm(y))
            if t > 0 and innov > gate_m:
                r_std *= (innov / gate_m) ** 1.5
            R = np.diag([r_std**2, r_std**2, (r_std * 1.4) ** 2])
            S = H @ Pp @ H.T + R
            K_g = Pp @ H.T @ np.linalg.inv(S)
            x_filt[t] = xp + K_g @ y
            P_filt[t] = (np.eye(6) - K_g @ H) @ Pp
        else:
            x_filt[t] = xp
            P_filt[t] = Pp

    # Backward RTS pass
    x_sm = x_filt.copy()
    P_sm = P_filt.copy()
    for t in range(T - 2, -1, -1):
        C_g = P_filt[t] @ F.T @ np.linalg.inv(P_pred[t + 1])
        x_sm[t] = x_filt[t] + C_g @ (x_sm[t + 1] - x_pred[t + 1])
        P_sm[t] = P_filt[t] + C_g @ (P_sm[t + 1] - P_pred[t + 1]) @ C_g.T

    return x_sm[:, :3], x_sm[:, 3:]


def track_3d_trajectory(
    synced: np.ndarray,
    phones: list[PhoneRecord],
    geom: GeometrySolution,
    hop_s: float = 0.035,
    win_s: float = 0.22,
    fine_res_m: float = 0.03,
    acoustics: RoomAcoustics | None = None,
) -> TrajectoryResult:
    """
    Stage 3 (V6 Deep-GPU): Continuous 3D speaker motion tracking via coarse-to-fine
    21-capsule GPU 3D SRP-PHAT + Sabine-ILD spatial likelihood (10 cm coarse full-room
    multi-peak -> 3 cm ultra-fine 3D subgrids + sub-grid parabolic interpolation,
    fractional-sample GCC-PHAT lookup, 35 ms hops), smoothed with an outlier-gated
    forward-backward RTS Kalman smoother.
    """
    t0 = time.time()
    P, N_trim, C_ch = synced.shape
    sr = phones[0].sr
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build full-room 3D coarse search grid (10 cm XY x 8 cm Z) centered on phones + SLAM events
    all_pts = np.vstack([geom.phone_pos_enu, geom.event_pos_enu])
    ex_lo, ex_hi = float(np.percentile(all_pts[:, 0], 2) - 1.5), float(np.percentile(all_pts[:, 0], 98) + 1.5)
    ny_lo, ny_hi = float(np.percentile(all_pts[:, 1], 2) - 1.5), float(np.percentile(all_pts[:, 1], 98) + 1.5)
    ex_lo, ex_hi = max(ex_lo, -5.5), min(ex_hi, 5.5)
    ny_lo, ny_hi = max(ny_lo, -5.5), min(ny_hi, 5.5)
    gz_lo, gz_hi = 0.05, 1.17
    gx = np.arange(ex_lo, ex_hi + 0.01, 0.10)
    gy = np.arange(ny_lo, ny_hi + 0.01, 0.10)
    gz = np.arange(gz_lo, gz_hi + 0.01, 0.08)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()]).astype(np.float32)  # (G, 3)

    # Precompute exact per-capsule pairwise coarse grid fractional delays (all 3 capsules!) & Sabine ILD
    pairs = [(i, j) for i in range(P) for j in range(i + 1, P)]
    n_pairs = len(pairs)
    use_caps = [0, 1, 2] if C_ch >= 3 else list(range(C_ch))
    n_caps = len(use_caps)

    # Capsule health weights in 300-5000 Hz (ch0 pinhole gets 0.85 baseline weight, healthy ch1/ch2 get 1.0)
    cap_health_p = np.ones((P, n_caps), dtype=np.float32)
    if acoustics is not None and acoustics.capsule_health is not None:
        sb_h = (acoustics.diffuse_eq_freqs_hz >= 300.0) & (acoustics.diffuse_eq_freqs_hz <= 5000.0)
        for p_i in range(P):
            for ci, c_raw in enumerate(use_caps):
                h_val = float(np.mean(acoustics.capsule_health[p_i, c_raw, sb_h])) if np.any(sb_h) else 1.0
                cap_health_p[p_i, ci] = h_val * (0.85 if c_raw == 0 else 1.0)
    else:
        for ci, c_raw in enumerate(use_caps):
            if c_raw == 0:
                cap_health_p[:, ci] = 0.85

    pair_w_np = np.zeros((n_caps, n_pairs), dtype=np.float32)
    for ci in range(n_caps):
        for idx_p, (i, j) in enumerate(pairs):
            pair_w_np[ci, idx_p] = cap_health_p[i, ci] * cap_health_p[j, ci]
    pair_w_np /= max(float(np.sum(pair_w_np)), 1e-8)

    dists_gp = np.linalg.norm(grid_pts[:, None, :] - geom.phone_pos_enu[None, :, :].astype(np.float32), axis=2)
    tau_coarse_list = []
    for c_raw in use_caps:
        dists_c = np.linalg.norm(grid_pts[:, None, :] - geom.capsule_pos_enu[None, :, c_raw, :].astype(np.float32), axis=2)
        tau_c = np.empty((n_pairs, len(grid_pts)), dtype=np.float32)
        for idx_p, (i, j) in enumerate(pairs):
            tau_c[idx_p] = (dists_c[:, i] - dists_c[:, j]) / C_SOUND * sr
        tau_coarse_list.append(tau_c)

    E_grid_db = 10.0 * np.log10(1.0 / (dists_gp**2 + 0.16) + 1.0 / (geom.critical_dist_m**2)) + geom.mic_gain_db[None, :]
    ild_grid = (E_grid_db - E_grid_db.mean(axis=1, keepdims=True)).astype(np.float32)

    # Bandpass all 3 capsules in 300-5000 Hz for 21-capsule SRP-PHAT and 300-3000 Hz on Back+Bottom for Sabine ILD
    bp_srp = [np.stack([bandpass(synced[i, :, c_raw], sr, 300.0, 5000.0) for i in range(P)], axis=0) for c_raw in use_caps]
    ild_caps = [1, 2] if C_ch >= 3 else list(range(C_ch))
    bp_ild = [np.stack([bandpass(synced[i, :, c_raw], sr, 300.0, 3000.0) for i in range(P)], axis=0) for c_raw in ild_caps]

    win_n = max(64, int(round(win_s * sr)))
    hop_n = max(16, int(round(hop_s * sr)))
    hann = np.hanning(win_n).astype(np.float32)
    nfft = 1 << int(np.ceil(np.log2(2 * win_n)))
    max_lag = int(0.030 * sr)
    bl_mask_t = torch.from_numpy(_smooth_band_mask(np.fft.rfftfreq(nfft, 1.0 / sr), 300.0, 5000.0)).to(device=device)

    starts = list(range(0, max(1, N_trim - win_n + 1), hop_n))
    T_tr = len(starts)
    times_tr = np.array([(s0 + 0.5 * win_n) / sr for s0 in starts], dtype=np.float64)

    # Speech-level activity threshold (ignores faint late-tail creaks/rustles during silence)
    frame_e = np.array(
        [
            float(sum(np.mean(bp_c[:, s0 : s0 + win_n] ** 2) for bp_c in bp_ild) / len(bp_ild))
            for s0 in starts
        ]
    )
    nf_e = float(np.percentile(frame_e, 15.0))
    pk_e = float(np.percentile(frame_e, 95.0))
    active_mask = frame_e > max(nf_e * 10.0, pk_e * 0.0018, 1e-10)

    # GPU tensors for vectorized fractional-sample coarse-to-fine 21-capsule SRP-PHAT
    max_f_idx = float(2 * max_lag - 1.001)
    tau_coarse_t = [
        torch.from_numpy(tc + max_lag).to(device=device, dtype=torch.float32).clamp(0.0, max_f_idx)
        for tc in tau_coarse_list
    ]
    pair_w_t = torch.from_numpy(pair_w_np).to(device=device, dtype=torch.float32)  # (n_caps, n_pairs)
    ild_grid_t = torch.from_numpy(ild_grid).to(device=device, dtype=torch.float32)
    pair_i_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    pair_j_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
    hann_t = torch.from_numpy(hann).to(device=device, dtype=torch.float32)

    phone_pos_t = torch.tensor(geom.phone_pos_enu, dtype=torch.float32, device=device)  # (P, 3)
    cap_pos_t = torch.tensor(geom.capsule_pos_enu[:, use_caps, :], dtype=torch.float32, device=device)  # (P, n_caps, 3)
    mic_gain_t = torch.tensor(geom.mic_gain_db, dtype=torch.float32, device=device)  # (P,)
    inv_dc2 = float(1.0 / (geom.critical_dist_m**2))

    # Fine 3D subgrid template around each of top-K coarse peaks (fine_res_m = 0.03 m -> 13x13x13 = 2197 pts/peak)
    fine_half = 6
    fine_side = 2 * fine_half + 1
    fine_1d = np.arange(-fine_half, fine_half + 1, dtype=np.float32) * float(fine_res_m)
    FX, FY, FZ = np.meshgrid(fine_1d, fine_1d, fine_1d, indexing="ij")
    fine_offsets_t = torch.from_numpy(np.column_stack([FX.ravel(), FY.ravel(), FZ.ravel()])).to(device=device)
    n_cube = fine_offsets_t.shape[0]
    n_top_peaks = 6
    lo_bound_t = torch.tensor([ex_lo, ny_lo, gz_lo], dtype=torch.float32, device=device)
    hi_bound_t = torch.tensor([ex_hi, ny_hi, gz_hi], dtype=torch.float32, device=device)

    def _frac_srp_eval(cc_list: list[torch.Tensor], tau_list: list[torch.Tensor]) -> torch.Tensor:
        srp_out = torch.zeros(tau_list[0].shape[1], device=device, dtype=torch.float32)
        for ci in range(n_caps):
            tf = tau_list[ci]
            i0 = tf.floor().long()
            fr = tf - i0.to(torch.float32)
            v0 = torch.gather(cc_list[ci], 1, i0)
            v1 = torch.gather(cc_list[ci], 1, i0 + 1)
            val = v0 * (1.0 - fr) + v1 * fr
            srp_out = srp_out + (val * pair_w_t[ci].unsqueeze(1)).sum(dim=0)
        return srp_out

    pos_raw = np.zeros((T_tr, 3), dtype=np.float64)
    conf = np.zeros(T_tr, dtype=np.float64)

    with torch.no_grad():
        for t_i, s0 in enumerate(starts):
            if not active_mask[t_i]:
                continue
            # Measured ILD strictly in 300-3000 Hz across Back + Bottom capsules
            e_p = None
            for bp_c in bp_ild:
                seg_i = torch.from_numpy(bp_c[:, s0 : s0 + win_n]).to(device=device, dtype=torch.float32)
                e_c = seg_i.square().mean(dim=1)
                e_p = e_c if e_p is None else (e_p + e_c)
            e_p = (e_p / float(len(bp_ild))).clamp(min=1e-16)
            db_p = 10.0 * torch.log10(e_p)
            ild_meas = db_p - db_p.mean()

            # Compute per-capsule band-limited GCC-PHAT curves on GPU
            cc_list = []
            for ci in range(n_caps):
                seg = torch.from_numpy(bp_srp[ci][:, s0 : s0 + win_n]).to(device=device, dtype=torch.float32)
                X_f = torch.fft.rfft(seg * hann_t.unsqueeze(0), n=nfft, dim=1)
                R = X_f[pair_i_t] * X_f[pair_j_t].conj()
                R = (R / (R.abs() + 1e-10)) * bl_mask_t.unsqueeze(0)
                cc = torch.fft.irfft(R, n=nfft, dim=1)
                cc_list.append(torch.cat([cc[:, -max_lag:], cc[:, : max_lag + 1]], dim=1))

            # Stage 3A: Full-room coarse 10 cm x 10 cm x 8 cm evaluation
            srp_coarse = _frac_srp_eval(cc_list, tau_coarse_t)
            srp_mean = srp_coarse.mean()
            srp_std = srp_coarse.std().clamp(min=1e-6)
            srp_z = (srp_coarse - srp_mean) / srp_std
            ild_mse = (ild_grid_t - ild_meas.unsqueeze(0)).square().mean(dim=1)
            comb_coarse = srp_z - 0.14 * ild_mse

            # Extract top-K spatially distinct coarse peaks (NMS >= 0.35 m) so reflections never mask direct peak
            k_pool = min(160, len(grid_pts))
            _, top_idx_t = torch.topk(comb_coarse, k_pool)
            top_idx_np = top_idx_t.cpu().numpy()
            centers_list = []
            for gi in top_idx_np:
                pt = grid_pts[int(gi)]
                if all(float(np.linalg.norm(pt - prev)) >= 0.35 for prev in centers_list):
                    centers_list.append(pt)
                    if len(centers_list) >= n_top_peaks:
                        break
            if not centers_list:
                centers_list.append(grid_pts[int(top_idx_np[0])])

            # Stage 3B: Ultra-fine 3 cm x 3 cm x 3 cm 3D GPU subgrid around every selected coarse peak
            centers_t = torch.from_numpy(np.stack(centers_list, axis=0)).to(device=device)  # (K_pk, 3)
            fine_pts_t = (centers_t[:, None, :] + fine_offsets_t[None, :, :]).reshape(-1, 3)
            fine_pts_t = torch.maximum(torch.minimum(fine_pts_t, hi_bound_t), lo_bound_t)  # (G_f, 3)

            tau_fine_list = []
            for ci in range(n_caps):
                dc_f = torch.norm(fine_pts_t[:, None, :] - cap_pos_t[None, :, ci, :], dim=2)  # (G_f, P)
                tf_c = ((dc_f[:, pair_i_t] - dc_f[:, pair_j_t]).transpose(0, 1) * (sr / C_SOUND) + max_lag).clamp(0.0, max_f_idx)
                tau_fine_list.append(tf_c)

            srp_fine = _frac_srp_eval(cc_list, tau_fine_list)
            srp_z_fine = (srp_fine - srp_mean) / srp_std
            dp_f = torch.norm(fine_pts_t[:, None, :] - phone_pos_t[None, :, :], dim=2)
            E_f = 10.0 * torch.log10(1.0 / (dp_f.square() + 0.16) + inv_dc2) + mic_gain_t[None, :]
            ild_f = E_f - E_f.mean(dim=1, keepdim=True)
            ild_mse_f = (ild_f - ild_meas.unsqueeze(0)).square().mean(dim=1)
            comb_fine = srp_z_fine - 0.14 * ild_mse_f

            best_f = int(torch.argmax(comb_fine).item())
            peak_z = float(srp_z_fine[best_f].item())
            best_pt = fine_pts_t[best_f].cpu().numpy().astype(np.float64)

            # Sub-grid 3D quadratic parabolic refinement inside the winning 3 cm cube -> < 1 cm precision!
            pk_id = best_f // n_cube
            loc_id = best_f % n_cube
            cube_scores = comb_fine[pk_id * n_cube : (pk_id + 1) * n_cube].view(fine_side, fine_side, fine_side).cpu().numpy()
            ix = loc_id // (fine_side * fine_side)
            iy = (loc_id // fine_side) % fine_side
            iz = loc_id % fine_side
            for axis, (ic, s_vals) in enumerate([
                (ix, cube_scores[:, iy, iz]),
                (iy, cube_scores[ix, :, iz]),
                (iz, cube_scores[ix, iy, :]),
            ]):
                if 0 < ic < fine_side - 1:
                    y0, y1, y2 = float(s_vals[ic - 1]), float(s_vals[ic]), float(s_vals[ic + 1])
                    denom = y0 - 2.0 * y1 + y2
                    if denom < -1e-9:
                        delta_v = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
                        best_pt[axis] += delta_v * float(fine_res_m)

            best_pt[0] = float(np.clip(best_pt[0], ex_lo, ex_hi))
            best_pt[1] = float(np.clip(best_pt[1], ny_lo, ny_hi))
            best_pt[2] = float(np.clip(best_pt[2], gz_lo, gz_hi))
            pos_raw[t_i] = best_pt
            conf[t_i] = float(np.clip((peak_z - 2.0) / 6.0, 0.0, 1.0))

    if device.type == "cuda":
        torch.cuda.empty_cache()

    pos_smooth, vel_smooth = _rts_kalman_smooth_3d(pos_raw, conf, dt=hop_s)
    dists_tr = np.linalg.norm(pos_smooth[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2)  # (T_tr, P)
    nearest_phone = np.argmin(dists_tr, axis=1)
    nearest_dist = np.min(dists_tr, axis=1)

    if np.any(active_mask):
        print(
            f"[Stage 3 Trajectory V6] Fine {fine_res_m*100:.0f}cm 3D GPU grid ({hop_s*1000:.0f}ms hop, {n_caps}-cap): "
            f"{T_tr} frames ({np.sum(conf > 0.3)} high-conf locks) in {time.time()-t0:.1f}s | "
            f"Path span: E=[{pos_smooth[active_mask,0].min():+.2f},{pos_smooth[active_mask,0].max():+.2f}]m, "
            f"N=[{pos_smooth[active_mask,1].min():+.2f},{pos_smooth[active_mask,1].max():+.2f}]m | "
            f"Dist to closest phone: {nearest_dist[active_mask].min():.2f}..{nearest_dist[active_mask].max():.2f} m"
        )
    else:
        print(f"[Stage 3 Trajectory V6] Tracked {T_tr} frames (0 active frames) in {time.time()-t0:.1f}s")
    return TrajectoryResult(
        times_trim_s=times_tr,
        pos_raw_enu=pos_raw,
        pos_smooth_enu=pos_smooth,
        vel_smooth_mps=vel_smooth,
        confidence=conf,
        nearest_phone_idx=nearest_phone,
        nearest_dist_m=nearest_dist,
        active_mask=active_mask,
    )


def render_geometry_and_acoustics_plots(
    phones: list[PhoneRecord],
    geom: GeometrySolution,
    acoustics: RoomAcoustics,
    traj: TrajectoryResult,
    out_dir: Path,
    derev_mono: np.ndarray | None = None,
    sr: int = 48000,
) -> None:
    """Renders clean dark-theme room floorplan + 3D trajectory + 3-panel room acoustics diagnostic PNGs."""
    plt.style.use("dark_background")

    # Figure 1: Top-Down ENU Room Floorplan + 7 Phones + IMU Arrows + Tracked Motion Trajectory
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), dpi=140, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("#111418")
    for ax in (ax1, ax2):
        ax.set_facecolor("#181c22")

    # Identify contiguous active walking span for clean trajectory & dynamics view
    t_view_lo, t_view_hi = float(traj.times_trim_s[0]), float(traj.times_trim_s[-1])
    conf_act = traj.active_mask & (traj.confidence >= 0.25)
    if np.any(conf_act):
        idx_act = np.where(conf_act)[0]
        gaps = np.where(np.diff(traj.times_trim_s[idx_act]) > 5.0)[0]
        if len(gaps):
            splits = np.split(idx_act, gaps + 1)
            idx_act = max(splits, key=len)
        i0, i1 = idx_act[0], idx_act[-1] + 1
        pts = traj.pos_smooth_enu[i0:i1]
        ts = traj.times_trim_s[i0:i1]
        t_view_lo = max(float(traj.times_trim_s[0]), float(ts[0]) - 2.0)
        t_view_hi = min(float(traj.times_trim_s[-1]), float(ts[-1]) + 2.5)
        sc = ax1.scatter(pts[:, 0], pts[:, 1], c=ts, cmap="plasma", s=24, alpha=0.88, zorder=3, label="Tracked speaker path")
        ax1.plot(pts[:, 0], pts[:, 1], color="#ffffff", alpha=0.25, lw=1.2, zorder=2)
        cb = fig.colorbar(sc, ax=ax1, fraction=0.045, pad=0.03)
        cb.set_label("Time (s)", color="#cfd8e3")
        placed_marks: list[np.ndarray] = []
        for t_mark in np.linspace(ts[0], ts[-1], 6):
            jm = int(np.argmin(np.abs(ts - t_mark)))
            p_m = pts[jm, :2]
            if any(np.linalg.norm(p_m - pm) < 0.35 for pm in placed_marks):
                continue
            placed_marks.append(p_m)
            ax1.annotate(
                f"{ts[jm]:.0f}s",
                (p_m[0], p_m[1]),
                textcoords="offset points",
                xytext=(7, 6),
                fontsize=8,
                color="#ffe082",
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.15", "fc": "#111418", "ec": "none", "alpha": 0.65},
            )

    # Plot detected claps anchored cleanly to the RTS-smoothed 3D trajectory
    if acoustics.clap_times_trim_s:
        clap_pts = np.array([
            traj.pos_smooth_enu[int(np.argmin(np.abs(traj.times_trim_s - tc)))]
            for tc in acoustics.clap_times_trim_s
        ])
        ax1.scatter(
            clap_pts[:, 0],
            clap_pts[:, 1],
            marker="*",
            s=190,
            color="#ffca28",
            edgecolors="#111",
            zorder=5,
            label=f"Clap RIR probes ({len(clap_pts)})",
        )

    # Plot phones + compass arrows with collision-free staggered callouts
    order_e = np.argsort(geom.phone_pos_enu[:, 0])
    offsets_tbl = [
        (-14, -18), (-42, 16), (-18, -28), (12, 24), (24, -12), (24, -26), (-36, 18), (14, 14)
    ]
    for rank, i in enumerate(order_e):
        ph = phones[i]
        x, y, _ = geom.phone_pos_enu[i]
        color = "#ff7043" if ph.is_flat else "#4fc3f7"
        marker = "s" if ph.is_flat else "^"
        ax1.scatter(x, y, s=110, color=color, marker=marker, edgecolors="#fff", lw=0.8, zorder=6)
        d_vec = ph.top_dir_w if ph.is_flat else ph.screen_dir_w
        ax1.arrow(x, y, 0.25 * d_vec[0], 0.25 * d_vec[1], head_width=0.07, color=color, alpha=0.85, zorder=5)
        ox, oy = offsets_tbl[rank % len(offsets_tbl)]
        ax1.annotate(
            f"{ph.short_name}" + (" (flat)" if ph.is_flat else ""),
            (x, y),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.6,
            color="#e3f2fd",
            bbox={"boxstyle": "round,pad=0.14", "fc": "#111418", "ec": "none", "alpha": 0.65},
            arrowprops={"arrowstyle": "-", "color": "#90a4ae", "lw": 0.65, "alpha": 0.75},
            zorder=7,
        )

    ax1.set_title(
        f"Self-Calibrated 3D Room Map (ENU) — TDOA {geom.tdoa_median_ms*1000:.0f} us ({geom.tdoa_median_ms*343:.1f} mm), IMU r={geom.blind_imu_corr:+.2f}",
        fontsize=9.8,
        color="#eef4fa",
    )
    ax1.set_xlabel("East (m)")
    ax1.set_ylabel("North (m)")
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.grid(True, alpha=0.18)
    ax1.legend(loc="lower right", fontsize=8, framealpha=0.65)

    # Right panel: Distance to nearest phone + walking speed over active recording span
    vm = (traj.times_trim_s >= t_view_lo) & (traj.times_trim_s <= t_view_hi)
    if not np.any(vm):
        vm = np.ones_like(traj.times_trim_s, dtype=bool)
    ax2.plot(traj.times_trim_s[vm], traj.nearest_dist_m[vm], color="#4fc3f7", lw=1.8, label="Distance to closest phone (m)")
    ax2.axhline(acoustics.critical_dist_m, color="#ff8a65", ls="--", lw=1.2, label=f"Sabine Critical Distance ({acoustics.critical_dist_m:.2f} m)")
    speed = np.linalg.norm(traj.vel_smooth_mps, axis=1)
    ax2_r = ax2.twinx()
    ax2_r.plot(traj.times_trim_s[vm], speed[vm], color="#81c784", alpha=0.65, lw=1.2, label="Estimated speed (m/s)")
    ax2_r.set_ylabel("Speed (m/s)", color="#81c784")
    ax2_r.set_ylim(0, max(2.2, float(np.max(speed[vm]) * 1.25)))
    ax2.set_title("Tracked Distance & Motion Dynamics (Active Span)", fontsize=9.8, color="#eef4fa")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Distance (m)", color="#4fc3f7")
    ax2.grid(True, alpha=0.18)
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.65)
    fig.tight_layout()
    fig.savefig(str(out_dir / "room_geometry_trajectory.png"), facecolor=fig.get_facecolor())
    plt.close(fig)

    # Figure 2: 3-Panel Room Acoustics — Schroeder Decay Curves, Band RT60(f), & Per-Phone Diffuse EQ
    fig2, (bx0, bx1, bx2) = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=140, gridspec_kw={"width_ratios": [1.05, 1.0, 1.15]})
    fig2.patch.set_facecolor("#111418")
    for ax in (bx0, bx1, bx2):
        ax.set_facecolor("#181c22")

    # Panel 1: Real Natural-Clap Schroeder Energy Decay Curves (Raw vs Stage 4 Pure-Physics)
    if acoustics.edc_time_ms is not None and acoustics.edc_raw_db is not None:
        bx0.plot(acoustics.edc_time_ms, acoustics.edc_raw_db, color="#ff8a65", lw=1.8, label=f"Raw Room (RT60 {acoustics.rt60_broad_s:.2f}s)")
    if derev_mono is not None and acoustics.clap_times_trim_s:
        edc_len = int(0.40 * sr)
        der_curves = []
        for tc in acoustics.clap_times_trim_s:
            pk = int(tc * sr)
            if pk < int(0.03 * sr) or pk + int(0.50 * sr) >= len(derev_mono):
                continue
            seg = bandpass(derev_mono[pk - int(0.02 * sr) : pk + int(0.50 * sr)], sr, 200.0, 8000.0)
            mx = int(np.argmax(np.abs(seg[: int(0.06 * sr)])))
            tail = seg[mx : mx + edc_len]
            if len(tail) < edc_len:
                continue
            nf = float(np.percentile(tail**2, 15.0))
            e2 = np.maximum(tail**2 - nf, 0.0)
            edc = np.cumsum(e2[::-1])[::-1]
            der_curves.append(10.0 * np.log10(edc / (edc[0] + 1e-20) + 1e-12)[::24])
        if der_curves:
            t_ms = np.arange(len(der_curves[0])) * 24.0 / sr * 1000.0
            bx0.plot(t_ms, np.median(np.vstack(der_curves), axis=0), color="#4fc3f7", lw=1.9, label="Stage 4 Pure Physics")
    bx0.axhline(-25.0, color="#90a4ae", ls=":", lw=0.9, alpha=0.6)
    bx0.set_ylim(-42, 2)
    bx0.set_xlim(0, 380)
    bx0.set_title(f"Schroeder Decay Curves ({len(acoustics.clap_times_trim_s)} Claps)", fontsize=9.6, color="#eef4fa")
    bx0.set_xlabel("Time after direct arrival (ms)")
    bx0.set_ylabel("Energy Decay (dB)")
    bx0.grid(True, alpha=0.18)
    bx0.legend(fontsize=8, framealpha=0.65)

    # Panel 2: Band RT60(f)
    bnames = list(acoustics.rt60_by_band_s.keys())
    bshort = [b.replace("Hz", "") for b in bnames]
    bvals = [acoustics.rt60_by_band_s[k] for k in bnames]
    bars = bx1.bar(bshort, bvals, color="#4fc3f7", alpha=0.85, edgecolor="#90caf9")
    bx1.axhline(acoustics.rt60_broad_s, color="#ffca28", ls="--", lw=1.3, label=f"Broadband = {acoustics.rt60_broad_s:.2f} s")
    for bar, v in zip(bars, bvals):
        bx1.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}s", ha="center", va="bottom", fontsize=8, color="#eee")
    bx1.set_ylim(0, max(bvals + [0.55]) * 1.25)
    bx1.set_title(f"Room RT60(f) — DRR = {acoustics.drr_median_db:+.1f} dB", fontsize=9.6, color="#eef4fa")
    bx1.set_xlabel("Frequency Band (Hz)")
    bx1.set_ylabel("RT60 (seconds)")
    bx1.tick_params(axis="x", labelsize=7.5)
    bx1.grid(True, axis="y", alpha=0.18)
    bx1.legend(fontsize=8)

    # Panel 3: Diffuse-field per-phone EQ curves (Bottom mic ch2)
    fm = (acoustics.diffuse_eq_freqs_hz >= 120.0) & (acoustics.diffuse_eq_freqs_hz <= 10000.0)
    for i, ph in enumerate(phones):
        lw = 2.2 if ph.is_flat else 1.2
        ls = "--" if ph.is_flat else "-"
        bx2.semilogx(
            acoustics.diffuse_eq_freqs_hz[fm],
            acoustics.diffuse_eq_gain_db[i, 2, fm],
            lw=lw,
            ls=ls,
            label=f"{ph.short_name}" + (" (flat)" if ph.is_flat else ""),
        )
    bx2.axhline(0.0, color="#888", lw=0.8)
    bx2.set_title("Diffuse-Field Capsule Coloration EQ", fontsize=9.6, color="#eef4fa")
    bx2.set_xlabel("Frequency (Hz)")
    bx2.set_ylabel("Correction Gain (dB)")
    bx2.set_ylim(-4.5, 4.5)
    bx2.grid(True, which="both", alpha=0.18)
    bx2.legend(fontsize=7.3, ncol=2, loc="lower left", framealpha=0.6)

    fig2.tight_layout()
    fig2.savefig(str(out_dir / "room_acoustics_map.png"), facecolor=fig2.get_facecolor())
    plt.close(fig2)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    in_dir = root / "android_recorder" / "tools" / "uploads"
    out_dir = root / "recordings" / "swarm_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    phones, ref_idx = load_swarm_dataset(in_dir)
    geom, synced, bounds = solve_3d_acoustic_slam(phones, ref_idx)
    acoustics = map_room_acoustics(synced, phones, geom, bounds, ref_idx)
    traj = track_3d_trajectory(synced, phones, geom)
    render_geometry_and_acoustics_plots(phones, geom, acoustics, traj, out_dir)
    print(f"Plots saved to {out_dir / 'room_geometry_trajectory.png'} and {out_dir / 'room_acoustics_map.png'}")
