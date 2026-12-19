#!/usr/bin/env python3
"""
Reusable Multi-Phone T4 Spatial Separation & Dereverberation Toolkit (PyTorch FP32).

Implements the validated real-room pipeline from SWARM_RESEARCH_GUIDE.md:
  1. Multipath-proof start/end self-correlated clock alignment (cancels echoes to <1 us).
  2. Band-limited, Zadoff-Chu-anchored, phase-referenced Farina RTF extraction.
  3. 1-scalar air-temperature RIR time-warp (alpha = c_old / c_new) for calibration aging.
  4. Multi-channel GPU WPE dereverberation (default taps=6, delay=2).
  5. Hybrid DAS (< f_bass_hz, preserves human chest bass) + N-constraint LCMV (>= f_bass_hz).
  6. Smooth N-beam spatial Wiener post-filter with frame-level voice-dominance silence gate.
  7. Blind / warm-started OverIVA / AuxIVA and hybrid < f_lcmv_max LCMV / > f_iva_min AuxIVA.
  8. Exact least-squares N-source SIR/SDR, lag-aligned SI-SDR, and spectral balance helpers.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, sosfiltfilt

_FLEET_DIR = Path(__file__).resolve().parent.parent / "capture" / "fleet"
if str(_FLEET_DIR) not in sys.path:
    sys.path.insert(0, str(_FLEET_DIR))
import hw_fleet_bench as bench


def si_sdr(est: np.ndarray, ref: np.ndarray, sr: int = 48000, max_lag_sec: float = 0.030) -> float:
    """Scale-Invariant Signal-to-Distortion Ratio (dB) with sub-ms lag alignment."""
    e = np.asarray(est, dtype=np.float64) - float(np.mean(est))
    r = np.asarray(ref, dtype=np.float64) - float(np.mean(ref))
    max_lag = int(round(max_lag_sec * sr))
    nfft = 1 << (len(e) + len(r) - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(e, n=nfft) * np.conj(np.fft.rfft(r, n=nfft)), n=nfft)
    lags = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    lag = int(np.argmax(lags)) - max_lag
    if lag > 0:
        e_al, r_al = e[lag:], r[: len(e) - lag]
    elif lag < 0:
        e_al, r_al = e[: len(r) + lag], r[-lag:]
    else:
        e_al, r_al = e, r
    length = min(len(e_al), len(r_al))
    e_al, r_al = e_al[:length], r_al[:length]
    alpha = float(np.dot(e_al, r_al) / (np.dot(r_al, r_al) + 1e-18))
    target = alpha * r_al
    noise = e_al - target
    return float(10.0 * np.log10((np.sum(target ** 2) + 1e-18) / (np.sum(noise ** 2) + 1e-18)))


def bss_nsrc_sir_sdr(
    est: np.ndarray,
    ref_target: np.ndarray,
    ref_interferers: list[np.ndarray],
    max_lag_samp: int = 960,
) -> tuple[float, float]:
    """Least-squares N-source SIR and SDR (dB) with bounded group-delay alignment."""
    all_refs = [ref_target] + ref_interferers
    length = min(len(est), *(len(r) for r in all_refs))
    e = np.asarray(est[:length], dtype=np.float64) - float(np.mean(est[:length]))
    st = np.asarray(ref_target[:length], dtype=np.float64) - float(np.mean(ref_target[:length]))
    ints = [np.asarray(ri[:length], dtype=np.float64) - float(np.mean(ri[:length])) for ri in ref_interferers]

    nfft = 1 << (2 * length - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(e, n=nfft) * np.conj(np.fft.rfft(st, n=nfft)), n=nfft)
    lags = np.concatenate([cc[-max_lag_samp:], cc[: max_lag_samp + 1]])
    lag = int(np.argmax(lags)) - max_lag_samp
    if lag > 0:
        e = e[lag:]
        st = st[: length - lag]
        ints = [ri[: length - lag] for ri in ints]
    elif lag < 0:
        e = e[: length + lag]
        st = st[-lag:]
        ints = [ri[-lag:] for ri in ints]

    basis = np.column_stack([st] + ints)
    coeffs, _, _, _ = np.linalg.lstsq(basis, e, rcond=None)
    e_targ = coeffs[0] * st
    e_int = np.zeros_like(e_targ)
    for k, ri in enumerate(ints):
        e_int += coeffs[k + 1] * ri
    e_res = e - e_targ - e_int
    sir = 10.0 * np.log10((np.sum(e_targ ** 2) + 1e-18) / (np.sum(e_int ** 2) + 1e-18))
    sdr = 10.0 * np.log10((np.sum(e_targ ** 2) + 1e-18) / (np.sum((e_int + e_res) ** 2) + 1e-18))
    return float(sir), float(sdr)


def spectral_balance_db(x: np.ndarray, sr: int = 48000, max_sec: float = 19.0) -> dict[str, float]:
    """Energy in bass/mid/harsh bands (dB relative to 300-1000 Hz vocal body)."""
    xa = x[: min(len(x), int(round(max_sec * sr)))]
    xa = xa - float(np.mean(xa))
    nfft = 1 << (len(xa) - 1).bit_length()
    pwr = np.abs(np.fft.rfft(xa, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)

    def band_db(lo: float, hi: float) -> float:
        mask = (freqs >= lo) & (freqs <= hi)
        return float(10.0 * np.log10(np.sum(pwr[mask]) + 1e-30))

    body = band_db(300.0, 1000.0)
    return {
        "bass100_300": round(band_db(100.0, 300.0) - body, 1),
        "mid1k_4k": round(band_db(1000.0, 4000.0) - body, 1),
        "harsh4k_10k": round(band_db(4000.0, 10000.0) - body, 1),
    }


def load_concat_audio(phone_dir: Path) -> np.ndarray:
    """Load and concatenate audio_*.wav (or .flac) chunks for one phone."""
    chunks = sorted(phone_dir.glob("audio_*.wav"))
    if not chunks:
        chunks = sorted(phone_dir.glob("audio_*.flac"))
    if not chunks:
        raise FileNotFoundError(f"No audio chunks found in {phone_dir}")
    parts = [sf.read(str(p), dtype="float64", always_2d=True)[0] for p in chunks]
    return np.concatenate(parts, axis=0)


def resample_clock_aligned(audio: np.ndarray, t_start_samp: float, sro_ratio: float, n_out: int) -> np.ndarray:
    """Cubic Catmull-Rom fractional resampling onto a master clock grid."""
    idx = t_start_samp + np.arange(n_out, dtype=np.float64) * sro_ratio
    idx = np.clip(idx, 0.0, len(audio) - 1.0001)
    i0 = np.floor(idx).astype(np.int64)
    f = (idx - i0)[:, None]
    im1 = np.clip(i0 - 1, 0, len(audio) - 1)
    i1 = np.clip(i0 + 1, 0, len(audio) - 1)
    i2 = np.clip(i0 + 2, 0, len(audio) - 1)
    y0, y1, y2, y3 = audio[im1], audio[i0], audio[i1], audio[i2]
    return 0.5 * (
        (2.0 * y1)
        + (-y0 + y2) * f
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * (f ** 2)
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * (f ** 3)
    )


def align_fleet_clock(
    raw_audio: dict[str, np.ndarray],
    serials: list[str],
    ref_phone: str,
    zc_au_ref: np.ndarray,
    t_sync_start: float,
    t_sync_end: float,
    sr: int = 48000,
    pre_sync_sec: float = 9.5,
    search_pad_sec: tuple[float, float] = (1.5, 4.0),
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """
    Multipath-proof start/end self-correlated clock alignment across phones.

    Locks t0 inside [t_sync_start - pad_lo, t_sync_start + pad_hi] on the strongest
    polarity-safe channel, then correlates each phone's own start-burst waveform
    against its own end-burst waveform on that same channel so identical room
    multipath cancels to <1 us.
    """
    expected_span_s = t_sync_end - t_sync_start
    pad_lo, pad_hi = search_pad_sec

    def find_t0_and_span(a: np.ndarray) -> tuple[float, float]:
        i0 = max(0, int((t_sync_start - pad_lo) * sr))
        i1 = min(len(a), int((t_sync_start + pad_hi) * sr))
        res = [
            bench.band_gcc_phat(a[i0:i1, c], zc_au_ref, sr, 300.0, 16000.0, use_abs=True)
            for c in range(a.shape[1])
        ]
        ch = int(np.argmax([r[1] for r in res]))
        t0 = i0 + res[ch][0]
        s0 = max(0, int(round(t0)) - int(2.40 * sr))
        s1 = min(len(a), int(round(t0)) + int(0.35 * sr))
        e0 = max(0, int(round(s0 + (expected_span_s - 1.5) * sr)))
        e1 = min(len(a), int(round(s1 + (expected_span_s + 1.5) * sr)))
        lag_e, _ = bench.band_gcc_phat(a[e0:e1, ch], a[s0:s1, ch], sr, 300.0, 16000.0)
        return t0, (e0 + lag_e) - s0

    _, ref_span = find_t0_and_span(raw_audio[ref_phone])
    n_master = int(ref_span + int((pre_sync_sec + 3.0) * sr))
    aligned: dict[str, np.ndarray] = {}
    sro_ppm: dict[str, float] = {}
    for s in serials:
        t0, span_s = find_t0_and_span(raw_audio[s])
        sro = span_s / ref_span
        sro_ppm[s] = round((sro - 1.0) * 1e6, 3)
        t_start = t0 - int(round(pre_sync_sec * sr)) * sro
        aligned[s] = resample_clock_aligned(raw_audio[s], t_start, sro, n_master)
    return aligned, sro_ppm


def warp_rir_time_axis(ir_nm: np.ndarray, alpha: float, anchor_idx: int = 0) -> np.ndarray:
    """
    Stretch/compress room impulse response(s) around anchor_idx by factor alpha = c_old / c_new.

    Uses cubic Catmull-Rom interpolation: ir_warped[n] = ir[anchor + (n - anchor) / alpha].
    Passing alpha = c_old / c_new scales every reflection arrival delay proportionally:
    delay_new = d / c_new = delay_old * (c_old / c_new) = delay_old * alpha.
    """
    if abs(alpha - 1.0) < 1e-8:
        return ir_nm.copy()
    n_len = ir_nm.shape[0]
    src_idx = anchor_idx + (np.arange(n_len, dtype=np.float64) - anchor_idx) / alpha
    valid = (src_idx >= 0.0) & (src_idx <= n_len - 1.0001)
    idx_c = np.clip(src_idx, 0.0, n_len - 1.0001)
    i0 = np.floor(idx_c).astype(np.int64)
    f = (idx_c - i0)[:, None]
    im1 = np.clip(i0 - 1, 0, n_len - 1)
    i1 = np.clip(i0 + 1, 0, n_len - 1)
    i2 = np.clip(i0 + 2, 0, n_len - 1)
    y0, y1, y2, y3 = ir_nm[im1], ir_nm[i0], ir_nm[i1], ir_nm[i2]
    out = 0.5 * (
        (2.0 * y1)
        + (-y0 + y2) * f
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * (f ** 2)
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * (f ** 3)
    )
    out[~valid, :] = 0.0
    return out


def extract_farina_rtf(
    seg_nm: np.ndarray,
    sweep_ref: np.ndarray,
    zc_au_ref: np.ndarray,
    sr: int,
    n_fft: int,
    device: torch.device,
    early_ms: float = 30.0,
    speed_scale_alpha: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """
    Band-limited (220 Hz-16.5 kHz) Farina deconvolution anchored to audible ZC,
    optional 1-scalar air-temperature time-warp, and phase-referencing to ref_mic.
    """
    n_len, n_m = seg_nm.shape
    sos_bp = butter(4, [220.0, 16500.0], btype="bandpass", fs=sr, output="sos")

    zc_lags = []
    for m in range(n_m):
        lag, snr = bench.band_gcc_phat(seg_nm[:, m], zc_au_ref, sr, 300.0, 16000.0, use_abs=True)
        if snr > 15.0:
            zc_lags.append(lag)
    exp_sw = int(round(float(np.median(zc_lags)) - 2.30 * sr)) if zc_lags else None

    n_sw = len(sweep_ref)
    dur = n_sw / float(sr)
    t = np.arange(n_sw, dtype=np.float64) / sr
    inv = sosfiltfilt(sos_bp, sweep_ref[::-1] * np.exp(-t * np.log(23500.0 / 50.0) / dur))
    inv /= np.sqrt(np.mean(inv ** 2) + 1e-18)

    nfft_conv = 1 << (n_len + n_sw - 1).bit_length()
    finv = np.fft.rfft(inv, n=nfft_conv)
    irs = np.zeros((n_len, n_m), dtype=np.float64)
    for m in range(n_m):
        sig_bp = sosfiltfilt(sos_bp, seg_nm[:, m])
        ir = np.fft.irfft(np.fft.rfft(sig_bp, n=nfft_conv) * finv, n=nfft_conv)
        irs[:, m] = ir[n_sw - 1 : n_len + n_sw - 1]

    # Guard against clipped or sidelobe ZC anchors by cross-checking global Farina impulse peak.
    if exp_sw is None:
        srch_lo, srch_hi = 0, n_len
    else:
        srch_lo = max(0, exp_sw - int(0.040 * sr))
        srch_hi = min(n_len, exp_sw + int(0.040 * sr))
        local_pk = float(np.max(np.abs(irs[srch_lo:srch_hi, :]))) if srch_hi > srch_lo else 0.0
        global_pk = float(np.max(np.abs(irs)))
        if global_pk > 2.5 * local_pk:
            srch_lo, srch_hi = 0, n_len

    pks = []
    pk_energies = []
    for m in range(n_m):
        loc = int(np.argmax(np.abs(irs[srch_lo:srch_hi, m])))
        pks.append(srch_lo + loc)
        pk_energies.append(float(np.max(np.abs(irs[srch_lo:srch_hi, m]))))

    ref_mic = int(np.argmax(pk_energies))
    pks_arr = np.array(pks)
    t0_idx = int(np.min(pks_arr)) - int(0.003 * sr)
    win_len = min(n_fft, int(round((early_ms + 3.0) * 1e-3 * sr)))
    t0_idx = max(0, min(t0_idx, n_len - win_len))
    ir_early = irs[t0_idx : t0_idx + win_len, :].copy()

    if abs(speed_scale_alpha - 1.0) >= 1e-8:
        anchor = max(0, min(win_len - 1, int(pks_arr[ref_mic]) - t0_idx))
        ir_early = warp_rir_time_axis(ir_early, speed_scale_alpha, anchor_idx=anchor)

    fade = min(win_len // 4, int(0.005 * sr))
    if fade > 0:
        taper = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade) / fade))
        ir_early[-fade:, :] *= taper[:, None]

    H = np.fft.rfft(ir_early, n=n_fft, axis=0)
    ref_ph = H[:, ref_mic : ref_mic + 1] / (np.abs(H[:, ref_mic : ref_mic + 1]) + 1e-12)
    H_aligned = H * np.conj(ref_ph)
    H_norm = H_aligned / (np.linalg.norm(H_aligned, axis=-1, keepdims=True) + 1e-12)
    return torch.from_numpy(H_norm.astype(np.complex64)).to(device), ref_mic


def gpu_wpe_dereverb(Y_ftm: torch.Tensor, taps: int = 6, delay: int = 2, iters: int = 3) -> torch.Tensor:
    """Multi-channel Weighted Prediction Error (WPE) dereverberation in FP32."""
    device = Y_ftm.device
    F, T, M = Y_ftm.shape
    if taps <= 0 or T <= delay + taps + 20:
        return Y_ftm
    K = M * taps
    Y_tilde = torch.zeros((F, T, K), dtype=torch.complex64, device=device)
    for k in range(taps):
        shift = delay + k
        Y_tilde[:, shift:, k * M : (k + 1) * M] = Y_ftm[:, : T - shift, :]

    Z = Y_ftm.clone()
    eye_K = torch.eye(K, dtype=torch.complex64, device=device).unsqueeze(0)
    for _ in range(iters):
        lam = torch.clamp(torch.mean(Z.real ** 2 + Z.imag ** 2, dim=-1), min=1e-7)
        inv_lam = (1.0 / lam).unsqueeze(-1)
        Yt_w = Y_tilde * inv_lam
        R = torch.einsum("ftk,ftl->fkl", Yt_w.conj(), Y_tilde)
        tr = torch.clamp(R.real.diagonal(dim1=-2, dim2=-1).mean(dim=-1), min=1e-6)
        R_reg = R + (2e-3 * tr)[:, None, None] * eye_K
        P = torch.einsum("ftk,ftm->fkm", Yt_w.conj(), Y_ftm)
        G = torch.linalg.solve(R_reg, P)
        Z = Y_ftm - torch.einsum("ftk,fkm->ftm", Y_tilde, G)
    return Z


def compute_hybrid_lcmv_weights(
    h_target: torch.Tensor,
    h_interferers: list[torch.Tensor],
    Rn_fmm: torch.Tensor,
    sr: int,
    f_bass_hz: float = 300.0,
    bass_mode: str = "das",
    diag_load: float = 0.04,
    interf_weight: float = 3.5,
) -> torch.Tensor:
    """
    Hybrid beamformer:
      - Above f_bass_hz: (1 + len(h_interferers))-constraint LCMV null-steerer.
      - Below f_bass_hz: 'das' (default, preserves human chest bass despite room hum),
        'mvdr', or 'lcmv'.
    """
    F, M = h_target.shape
    device = h_target.device
    n_c = 1 + len(h_interferers)
    eye_M = torch.eye(M, dtype=torch.complex64, device=device).unsqueeze(0)
    tr = torch.clamp(Rn_fmm.real.diagonal(dim1=-2, dim2=-1).mean(dim=-1), min=1e-8)

    R_int = torch.zeros_like(Rn_fmm)
    for hi in h_interferers:
        R_int = R_int + torch.einsum("fm,fn->fmn", hi, hi.conj())
    R_tot = Rn_fmm + (diag_load * tr)[:, None, None] * eye_M + (interf_weight * tr)[:, None, None] * R_int
    C = torch.stack([h_target] + h_interferers, dim=-1)  # (F, M, n_c)
    Rinv_C = torch.linalg.solve(R_tot, C)
    G = torch.einsum("fmi,fmj->fij", C.conj(), Rinv_C)
    G_reg = G + 2e-3 * torch.eye(n_c, dtype=torch.complex64, device=device).unsqueeze(0)
    rhs = torch.zeros((F, n_c, 1), dtype=torch.complex64, device=device)
    rhs[:, 0, 0] = 1.0
    lam = torch.linalg.solve(G_reg, rhs)
    w_lcmv = torch.einsum("fmi,fik->fm", Rinv_C, lam)
    wn = torch.linalg.norm(w_lcmv, dim=-1, keepdim=True)
    w_lcmv = torch.where(wn > 5.0, w_lcmv * (5.0 / (wn + 1e-12)), w_lcmv)

    if f_bass_hz <= 0.0 or bass_mode == "lcmv":
        return w_lcmv

    freqs = torch.linspace(0.0, sr / 2.0, F, device=device)
    if bass_mode == "das":
        w_low = h_target
    elif bass_mode == "mvdr":
        R_low = Rn_fmm + (0.10 * tr)[:, None, None] * eye_M
        Rh = torch.linalg.solve(R_low, h_target.unsqueeze(-1)).squeeze(-1)
        w_low = Rh / (torch.einsum("fm,fm->f", h_target.conj(), Rh).unsqueeze(-1) + 1e-12)
        wln = torch.linalg.norm(w_low, dim=-1, keepdim=True)
        w_low = torch.where(wln > 3.0, w_low * (3.0 / (wln + 1e-12)), w_low)
    else:
        raise ValueError(f"Unsupported bass_mode: {bass_mode}")

    alpha = torch.sigmoid((freqs - f_bass_hz) / 18.0).unsqueeze(-1)
    return (1.0 - alpha) * w_low + alpha * w_lcmv


def apply_nbeam_wiener(
    beams: list[torch.Tensor],
    Pn_list: list[torch.Tensor],
    floor_db: float = -24.0,
    beta: float = 2.0,
    use_silence_gate: bool = True,
    sr: int = 48000,
    n_fft: int = 2048,
) -> list[torch.Tensor]:
    """Smooth 3x3 TF N-beam spatial Wiener post-filter + optional voice-dominance silence gate."""
    device = beams[0].device
    k3 = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=device) / 9.0
    powers_s = []
    for Y in beams:
        P = Y.real ** 2 + Y.imag ** 2
        powers_s.append(torch.nn.functional.conv2d(P[None, None], k3, padding=1)[0, 0])

    g_min = 10.0 ** (floor_db / 20.0)
    # Speech band bins for frame-level dominance gate (250 Hz - 4 kHz)
    f_lo = max(1, int(round(250.0 * n_fft / sr)))
    f_hi = min(beams[0].shape[0], int(round(4000.0 * n_fft / sr)))
    k1 = torch.ones((1, 1, 15), dtype=torch.float32, device=device) / 15.0

    # Pre-smooth frame-level speech energies if silence gate is enabled
    frame_e = []
    if use_silence_gate:
        for Ps in powers_s:
            et = torch.mean(Ps[f_lo:f_hi, :], dim=0)
            frame_e.append(torch.nn.functional.conv1d(et[None, None], k1, padding=7)[0, 0])

    outs = []
    for i, Y in enumerate(beams):
        Pi = powers_s[i]
        P_other = sum(powers_s[j] for j in range(len(beams)) if j != i)
        Pn = Pn_list[i][:, None]
        G = torch.clamp(Pi / (Pi + beta * P_other + 1.5 * Pn + 1e-12), min=g_min, max=1.0)
        Yi = Y * G
        if use_silence_gate:
            Ei = frame_e[i]
            E_other = sum(frame_e[j] for j in range(len(beams)) if j != i)
            En = torch.mean(Pn_list[i][f_lo:f_hi])
            gate = torch.clamp(Ei / (Ei + 0.35 * E_other + 2.0 * En + 1e-12), min=0.05, max=1.0)
            Yi = Yi * gate[None, :]
        outs.append(Yi)
    return outs


def gpu_overiva_blind(
    X_ftm: torch.Tensor,
    n_src: int = 2,
    n_iter: int = 35,
    use_pca: bool = False,
    pca_dim: int = 6,
) -> torch.Tensor:
    """
    Overdetermined Independent Vector Analysis (OverIVA, Laplace spherical source prior)
    with minimal-distortion projection back onto channel 0.
    """
    device = X_ftm.device
    F, T, M = X_ftm.shape
    X = X_ftm.permute(0, 2, 1).contiguous()  # (F, M, T)

    if use_pca and M > pca_dim:
        Cx = torch.einsum("fmt,fnt->fmn", X, X.conj()) / float(T)
        Cx = 0.5 * (Cx + Cx.conj().transpose(-1, -2))
        _, evecs = torch.linalg.eigh(Cx)
        U_top = evecs[:, :, -pca_dim:]
        X_red = torch.einsum("fmk,fmt->fkt", U_top.conj(), X)
        M_eff = pca_dim
    else:
        X_red = X
        M_eff = M

    Cx_r = torch.einsum("fkt,flt->fkl", X_red, X_red.conj()) / float(T)
    Cx_r = 0.5 * (Cx_r + Cx_r.conj().transpose(-1, -2))
    tr_r = torch.clamp(Cx_r.real.diagonal(dim1=-2, dim2=-1).mean(dim=-1), min=1e-10)
    eye_M = torch.eye(M_eff, dtype=torch.complex64, device=device).unsqueeze(0)
    Cx_r = Cx_r + (1e-4 * tr_r)[:, None, None] * eye_M
    ev, ec = torch.linalg.eigh(Cx_r)
    ev = torch.clamp(ev, min=1e-9)
    W_white = torch.einsum("fkl,fl->fkl", ec, 1.0 / torch.sqrt(ev)) @ ec.conj().transpose(-1, -2)
    Z = torch.einsum("fkl,flt->fkt", W_white, X_red)

    W = torch.zeros((F, n_src, M_eff), dtype=torch.complex64, device=device)
    for k in range(n_src):
        W[:, k, k] = 1.0
    eye_S = torch.eye(n_src, dtype=torch.complex64, device=device).unsqueeze(0)
    eps = 1e-6

    for _ in range(n_iter):
        Y = torch.einsum("fkm,fmt->fkt", W.conj(), Z)
        r = torch.sqrt(torch.clamp(torch.sum(Y.real ** 2 + Y.imag ** 2, dim=0), min=eps))
        phi = 1.0 / (r + eps)
        for k in range(n_src):
            Z_w = Z * phi[k][None, None, :]
            V_k = torch.einsum("fkt,flt->fkl", Z_w, Z.conj()) / float(T)
            V_k = 0.5 * (V_k + V_k.conj().transpose(-1, -2)) + 1e-4 * eye_M
            G_w = torch.einsum("fkm,flm->fkl", W.conj(), W) + 1e-5 * eye_S
            e_k = torch.zeros((F, n_src, 1), dtype=torch.complex64, device=device)
            e_k[:, k, 0] = 1.0
            u_k = torch.einsum("fkm,fkl->fml", W, torch.linalg.solve(G_w, e_k)).squeeze(-1)
            w_new = torch.linalg.solve(V_k, u_k.unsqueeze(-1)).squeeze(-1)
            denom = torch.sqrt(torch.clamp(torch.einsum("fm,fmn,fn->f", w_new.conj(), V_k, w_new).real, min=1e-8))
            W[:, k, :] = w_new / denom.unsqueeze(-1)

    Y = torch.einsum("fkm,fmt->fkt", W.conj(), Z)
    x0 = X[:, 0, :]
    Ry = torch.einsum("fkt,flt->fkl", Y, Y.conj()) + 1e-6 * eye_S
    ryx = torch.einsum("fkt,ft->fk", Y.conj(), x0)
    alpha = torch.linalg.solve(Ry, ryx.unsqueeze(-1)).squeeze(-1)
    return (alpha.unsqueeze(-1) * Y).permute(1, 0, 2).contiguous()


def hybrid_lcmv_auxiva_split(
    lcmv_beams: list[torch.Tensor],
    sr: int,
    n_fft: int,
    f_lcmv_max: float = 1200.0,
    f_iva_min: float = 1500.0,
    n_iter: int = 35,
) -> list[torch.Tensor]:
    """
    Keep calibrated LCMV beams strictly below f_lcmv_max (where thermal drift is tiny)
    and apply blind N-channel AuxIVA cleanup above f_iva_min (smooth cosine crossover).

    Uses the full broadband radius across all frequencies inside AuxIVA to lock
    permutations cleanly to the coherent low-band LCMV beam ordering!
    """
    n_src = len(lcmv_beams)
    device = lcmv_beams[0].device
    # Stack LCMV beams: (F, T, n_src)
    X_b = torch.stack(lcmv_beams, dim=-1)
    # Run AuxIVA on the stacked beams; identity init preserves exact actor ordering (A=0, B=1)!
    Y_iva = gpu_overiva_blind(X_b, n_src=n_src, n_iter=n_iter, use_pca=False)

    F = X_b.shape[0]
    freqs = torch.linspace(0.0, sr / 2.0, F, device=device)
    blend = torch.clamp((freqs - f_lcmv_max) / max(1.0, f_iva_min - f_lcmv_max), 0.0, 1.0)
    w_hi = (0.5 * (1.0 - torch.cos(np.pi * blend))).unsqueeze(-1)  # (F, 1)
    return [(1.0 - w_hi) * lcmv_beams[k] + w_hi * Y_iva[k] for k in range(n_src)]


def studio_detin_eq(x: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Gentle bounded studio EQ: 90 Hz HPF, mild 300 Hz warmth, 8 kHz de-harshing."""
    sos_hp = butter(4, 90.0, btype="highpass", fs=sr, output="sos")
    y = sosfiltfilt(sos_hp, x)
    nfft = 1 << (len(y) - 1).bit_length()
    Y = np.fft.rfft(y, n=nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    eq_db = (
        3.5 * np.exp(-0.5 * ((np.log2(np.maximum(f, 20.0) / 300.0)) / 0.75) ** 2)
        - 4.0 * np.exp(-0.5 * ((np.log2(np.maximum(f, 20.0) / 8000.0)) / 0.60) ** 2)
        - 6.0 * (1.0 / (1.0 + np.exp(-(f - 14000.0) / 600.0)))
    )
    y_eq = np.fft.irfft(Y * (10.0 ** (eq_db / 20.0)), n=nfft)[: len(y)]
    peak = float(np.max(np.abs(y_eq))) + 1e-12
    return (y_eq / peak * 0.84).astype(np.float64)


def run_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-phone T4 WPE + Hybrid LCMV + AuxIVA separator.")
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--actors", required=True, help="Comma-separated actor folder/serial names.")
    parser.add_argument("--array", required=True, help="Comma-separated array folder/serial names.")
    parser.add_argument("--probes-dir", type=Path, default=Path("recordings/probes"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wpe-taps", type=int, default=6)
    parser.add_argument("--f-bass-hz", type=float, default=300.0)
    parser.add_argument("--bass-mode", choices=["das", "mvdr", "lcmv"], default="das")
    parser.add_argument("--no-wiener", action="store_true")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr, n_fft, hop = 48000, 2048, 512
    win = torch.hann_window(n_fft, device=device)
    sweep_ref, _ = sf.read(str(args.probes_dir / "hw_sweep_ref.wav"), dtype="float64")
    zc_au_ref, _ = sf.read(str(args.probes_dir / "hw_zc_audible_ref.wav"), dtype="float64")
    sched = json.loads(args.schedule.read_text(encoding="utf-8"))

    actors = [s.strip() for s in args.actors.split(",") if s.strip()]
    array_s = [s.strip() for s in args.array.split(",") if s.strip()]
    all_s = actors + array_s
    raw = {s: load_concat_audio(args.session_dir / s) for s in all_s}
    pre_sync = 9.5
    aligned, sro_ppm = align_fleet_clock(
        raw, all_s, array_s[0], zc_au_ref, float(sched["syncStartSec"]), float(sched["syncEndSec"]), sr, pre_sync
    )
    X_arr = np.concatenate([aligned[s] for s in array_s], axis=1)
    n_master = X_arr.shape[0]
    t_ss = float(sched["syncStartSec"])

    def sl(k0: str, k1: str, p0: float = 0.0, p1: float = 0.0) -> slice:
        return slice(
            max(0, int(round((pre_sync + float(sched[k0]) - t_ss - p0) * sr))),
            min(n_master, int(round((pre_sync + float(sched[k1]) - t_ss + p1) * sr))),
        )

    def stft_mc(x: np.ndarray) -> torch.Tensor:
        xt = torch.from_numpy(x.T.astype(np.float32)).to(device)
        return torch.stft(xt, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).permute(1, 2, 0).contiguous()

    def istft_1(Y: torch.Tensor, length: int) -> np.ndarray:
        return torch.istft(Y, n_fft=n_fft, hop_length=hop, window=win, length=length).detach().cpu().numpy().astype(np.float64)

    X_q = stft_mc(X_arr[sl("quietStartSec", "quietEndSec")])
    Rn = torch.einsum("ftm,ftn->fmn", X_q, X_q.conj()) / max(1, X_q.shape[1])

    labels = ["A", "B", "R"][: len(actors)]
    hs = []
    for lbl in labels:
        h, _ = extract_farina_rtf(X_arr[sl(f"cal{lbl}StartSec", f"cal{lbl}EndSec", 0.3, 0.5)], sweep_ref, zc_au_ref, sr, n_fft, device)
        hs.append(h)

    live_key0 = "liveOverlapStartSec" if "liveOverlapStartSec" in sched else "liveChaosStartSec"
    live_key1 = "liveOverlapEndSec" if "liveOverlapEndSec" in sched else "liveChaosEndSec"
    x_live = X_arr[sl(live_key0, live_key1)]
    Z_live = gpu_wpe_dereverb(stft_mc(x_live), taps=args.wpe_taps, delay=2, iters=3)

    ws = [
        compute_hybrid_lcmv_weights(
            hs[i], [hs[j] for j in range(len(hs)) if j != i], Rn, sr, f_bass_hz=args.f_bass_hz, bass_mode=args.bass_mode
        )
        for i in range(len(hs))
    ]
    beams = [torch.einsum("fm,ftm->ft", w.conj(), Z_live) for w in ws]
    if not args.no_wiener:
        pns = [torch.clamp(torch.einsum("fm,fmn,fn->f", w.conj(), Rn, w).real, min=1e-12) for w in ws]
        beams = apply_nbeam_wiener(beams, pns, sr=sr, n_fft=n_fft)

    args.out.mkdir(parents=True, exist_ok=True)
    for lbl, Y in zip(labels, beams):
        sig = istft_1(Y, len(x_live))
        sig_norm = (sig / (np.max(np.abs(sig)) + 1e-12) * 0.84).astype(np.float32)
        sf.write(str(args.out / f"separated_{lbl}.wav"), sig_norm, sr, subtype="PCM_16")
    summary = {"session": args.session_dir.name, "device": str(device), "mics": X_arr.shape[1], "sroPpm": sro_ppm}
    (args.out / "t4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
