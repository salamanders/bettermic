#!/usr/bin/env python3
"""Kitchen-Sink Offline Evaluation on the 60s Flashlight Walk Recording (v2 — Fast & Calibrated).

Uses an asymmetric low-latency WOLA STFT (512-pt causal lookback, 64-pt 2ms hop,
128-pt 4ms synthesis taper -> 4.0 ms algorithmic delay, 62.5 Hz bins, -240 dB bypass error)
and tests 14 pure-math algorithms head-to-head across 4 experiments:
  EXP 1: Fixed Listening Cone (Walk In & Out — Left, Center, Right cones)
  EXP 2: Dynamic Flashlight Tracking (Follow Me vs Aim Away across all 60 s)
  EXP 3: Real-Voice Simultaneous 2-Person Cocktail Party (exact linear superposition, 0 dB mix)
  EXP 4: Clock Drift Stress Test (0 ms, 1.25 ms [1 min], 5 ms [4 min], 25 ms [20 min])

All calibration (d_eff, tau0, FL/FR gain, empirical H_cal, and room on-target score scale)
is learned STRICTLY from the first half (0-30 s) and evaluated on held-out 30-60 s!
"""

import json
import time
import wave
from pathlib import Path

import numpy as np
from scipy import signal

from analyze_walk import (
    C_SOUND,
    gcc_phat,
    load_csv,
    load_wav_stereo,
    load_yuyv_frames,
    resample_cam2_to_cam1,
    track_flashlight,
)

FS = 32000
NFFT = 512      # 16 ms causal lookback (62.5 Hz bins)
HOP = 64        # 2 ms hop
SYN_LEN = 128   # 4 ms synthesis taper -> 4.0 ms algorithmic delay
FREQS = np.fft.rfftfreq(NFFT, d=1.0 / FS)
NBINS = len(FREQS)


def make_asymmetric_wola_windows():
    n_tail = SYN_LEN
    n_hist = NFFT - n_tail
    hann_syn = np.hanning(n_tail + 1)[:-1]
    w_a = np.zeros(NFFT, dtype=np.float64)
    w_a[:448] = 0.5 * (1.0 - np.cos(np.pi * np.arange(448) / 448.0))
    w_a[448:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(64) / 64.0))
    w_a = np.maximum(w_a, 1e-4)
    w_s = np.zeros(NFFT, dtype=np.float64)
    w_s[n_hist:] = hann_syn / w_a[n_hist:]
    overlap_sum = (w_a[n_hist : n_hist + HOP] * w_s[n_hist : n_hist + HOP]) + (
        w_a[n_hist + HOP :] * w_s[n_hist + HOP :]
    )
    w_s[n_hist : n_hist + HOP] /= overlap_sum
    w_s[n_hist + HOP :] /= overlap_sum
    return w_a, w_s


W_A, W_S = make_asymmetric_wola_windows()


def stft_wola(x: np.ndarray) -> np.ndarray:
    pad_l = NFFT - HOP
    xp = np.pad(x, (pad_l, NFFT), mode="constant")
    n_frames = (len(x) + HOP - 1) // HOP + 2
    idx = np.arange(n_frames)[:, None] * HOP + np.arange(NFFT)[None, :]
    return np.fft.rfft(xp[idx] * W_A[None, :], axis=1)


def istft_wola(X: np.ndarray, n_samples: int) -> np.ndarray:
    frames = np.fft.irfft(X, n=NFFT, axis=1)
    tail = frames[:, NFFT - SYN_LEN :] * W_S[None, NFFT - SYN_LEN :]
    n_frames = X.shape[0]
    out = np.zeros(n_frames * HOP + SYN_LEN, dtype=np.float64)
    out[0 : n_frames * HOP] += tail[:, :HOP].reshape(-1)
    out[HOP : HOP + n_frames * HOP] += tail[:, HOP:].reshape(-1)
    return out[HOP : HOP + n_samples]


def verify_wola():
    rng = np.random.default_rng(42)
    x = rng.standard_normal(16000)
    y = istft_wola(stft_wola(x), len(x))
    return float(10 * np.log10(np.mean((x[512:-512] - y[512:-512]) ** 2) / (np.mean(x[512:-512] ** 2) + 1e-18) + 1e-24))


def write_wav_mono(path: Path, y: np.ndarray, fs: int = FS):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.rint(np.clip(y, -0.999, 0.999) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm.tobytes())


def ema_time(x: np.ndarray, alpha: float) -> np.ndarray:
    """Fast causal exponential moving average along axis 0 using scipy.signal.lfilter!"""
    return signal.lfilter([alpha], [1.0, -(1.0 - alpha)], x, axis=0)


def calibrate_cameras(a1_cal: np.ndarray, a2_cal: np.ndarray, v1_cal: np.ndarray, v2_cal: np.ndarray):
    """Learn per-camera FR/FL gain, 1-4 kHz d_eff & tau0, empirical per-bin RTF,
    and room on-target 1-4 kHz coherence scale STRICTLY from calibration split (0-30s)."""
    cal = {}
    for name, arr, vang in [("cam1", a1_cal, v1_cal), ("cam2", a2_cal, v2_cal)]:
        FL = stft_wola(arr[:, 0])
        FR = stft_wola(arr[:, 1])
        nf = min(len(FL), len(vang))
        FL, FR, va = FL[:nf], FR[:nf], vang[:nf]

        b_sp = (FREQS >= 500) & (FREQS <= 3500)
        e_frame = 10 * np.log10(np.mean(np.abs(FL[:, b_sp]) ** 2, axis=1) + 1e-15)
        active = (e_frame > np.percentile(e_frame, 20) + 10.0) & np.isfinite(va)

        p_l = np.mean(np.abs(FL[active]) ** 2, axis=0) + 1e-15
        p_r = np.mean(np.abs(FR[active]) ** 2, axis=0) + 1e-15
        g_fr_over_fl = np.sqrt(p_r / p_l)

        win_n, hop_n = int(0.5 * FS), int(0.25 * FS)
        itds, angs = [], []
        for s0 in range(0, len(arr) - win_n, hop_n):
            f_idx = (s0 + win_n // 2) // HOP
            if f_idx >= nf or not np.isfinite(va[f_idx]):
                continue
            seg = arr[s0 : s0 + win_n]
            if 10 * np.log10(np.mean(seg[:, 0] ** 2) + 1e-15) > -44.0:
                tau, _ = gcc_phat(seg[:, 0], seg[:, 1], FS, max_tau=0.0004, interp=2, f_lo=1000, f_hi=4000)
                itds.append(tau)
                angs.append(va[f_idx])
        itds, angs = np.array(itds), np.array(angs)
        sv = np.sin(np.deg2rad(angs))
        coef = np.polyfit(sv, itds, 1)
        for _ in range(3):
            res = np.abs(itds - np.polyval(coef, sv))
            inl = res < max(20e-6, 2.2 * np.median(res))
            if inl.sum() >= 8:
                coef = np.polyfit(sv[inl], itds[inl], 1)
        slope_s, off_s = float(coef[0]), float(coef[1])

        # Empirical per-bin phase model across 6 angle buckets
        ang_edges = np.linspace(np.percentile(va[active], 5), np.percentile(va[active], 95), 7)
        bin_sin, bin_csd = [], []
        for b in range(len(ang_edges) - 1):
            sel = active & (va >= ang_edges[b]) & (va < ang_edges[b + 1])
            if sel.sum() >= 30:
                bin_sin.append(np.mean(np.sin(np.deg2rad(va[sel]))))
                bin_csd.append(np.mean(FR[sel] * np.conj(FL[sel]), axis=0))
        bin_sin = np.array(bin_sin)
        bin_csd = np.array(bin_csd)
        bin_w = np.abs(bin_csd)

        phi0_f = np.zeros(NBINS)
        slope_phi_f = 2.0 * np.pi * FREQS * slope_s
        for fi in range(1, NBINS):
            if FREQS[fi] < 200 or FREQS[fi] > 4500 or len(bin_sin) < 3:
                continue
            exp_ph = 2.0 * np.pi * FREQS[fi] * (slope_s * bin_sin + off_s)
            raw_ph = np.angle(bin_csd[:, fi])
            unwrapped = exp_ph + np.angle(np.exp(1j * (raw_ph - exp_ph)))
            W = np.diag(bin_w[:, fi] + 1e-15)
            X = np.column_stack([bin_sin, np.ones_like(bin_sin)])
            try:
                beta = np.linalg.solve(X.T @ W @ X + 1e-12 * np.eye(2), X.T @ W @ unwrapped)
                blend = 0.7 if (400 <= FREQS[fi] <= 3800) else 0.25
                slope_phi_f[fi] = blend * beta[0] + (1.0 - blend) * (2.0 * np.pi * FREQS[fi] * slope_s)
                phi0_f[fi] = blend * beta[1] + (1.0 - blend) * (2.0 * np.pi * FREQS[fi] * off_s)
            except np.linalg.LinAlgError:
                pass

        # Measure room on-target 1-4 kHz PHAT alignment median so masks pass on-target voice at ~0 dB!
        b_hi = (FREQS >= 1000) & (FREQS <= 4000)
        C_hi = ema_time(FR[:, b_hi] * np.conj(FL[:, b_hi]), 0.12)
        U_hi = C_hi / (np.abs(C_hi) + 1e-12)
        ph_true = 2.0 * np.pi * FREQS[None, b_hi] * (slope_s * np.sin(np.deg2rad(np.nan_to_num(va)))[:, None] + off_s)
        srp_on = np.real(np.mean(U_hi * np.exp(-1j * ph_true), axis=1))
        srp_on_med = float(np.median(srp_on[active]))

        cal[name] = {
            "g_fr_over_fl": g_fr_over_fl,
            "slope_s": slope_s,
            "off_s": off_s,
            "d_eff_m": slope_s * C_SOUND,
            "phi0_f": phi0_f,
            "slope_phi_f": slope_phi_f,
            "srp_on_med": max(0.15, srp_on_med),
        }
    return cal


def steering_phase(cal_c: dict, theta_deg: np.ndarray, use_empirical: bool = True, d_override: float = None):
    sin_t = np.sin(np.deg2rad(theta_deg))[:, None]
    if d_override is not None:
        return 2.0 * np.pi * FREQS[None, :] * ((d_override / C_SOUND) * sin_t)
    if use_empirical:
        return cal_c["phi0_f"][None, :] + cal_c["slope_phi_f"][None, :] * sin_t
    return 2.0 * np.pi * FREQS[None, :] * (cal_c["slope_s"] * sin_t + cal_c["off_s"])


def run_gsc_2mic(FL: np.ndarray, FR: np.ndarray, cal_c: dict, theta_deg: np.ndarray,
                 use_empirical: bool = True, mu: float = 0.08, wng_max: float = 1.8):
    g = cal_c["g_fr_over_fl"][None, :]
    FR_eq = FR / (g + 1e-6)
    ph = steering_phase(cal_c, theta_deg, use_empirical=use_empirical)
    FR_aligned = FR_eq * np.exp(-1j * ph)
    Y_sum = 0.5 * (FL + FR_aligned)
    Y_null = 0.5 * (FL - FR_aligned)

    T, F = Y_sum.shape
    Y_gsc = Y_sum.copy()
    # Vectorized over active frequency bins (350-4500 Hz)
    b_ad = (FREQS >= 350) & (FREQS <= 4500)
    idx = np.where(b_ad)[0]
    S_b = Y_sum[:, idx]
    N_b = Y_null[:, idx]
    G_b = np.empty_like(S_b)
    w = np.zeros(len(idx), dtype=np.complex128)
    p_n = np.full(len(idx), 1e-6, dtype=np.float64)
    p_s = np.full(len(idx), 1e-6, dtype=np.float64)
    for t in range(T):
        st = S_b[t]
        nt = N_b[t]
        et = st - w * nt
        G_b[t] = et
        pn = nt.real * nt.real + nt.imag * nt.imag
        ps = st.real * st.real + st.imag * st.imag
        p_n = 0.92 * p_n + 0.08 * pn
        p_s = 0.92 * p_s + 0.08 * ps
        gate = pn / (ps + pn + 1e-12)
        w = 0.995 * w + (mu * gate / (p_n + 0.05 * p_s + 1e-8)) * et * np.conj(nt)
        mag = np.abs(w)
        over = mag > wng_max
        if np.any(over):
            w[over] *= wng_max / mag[over]
    Y_gsc[:, idx] = G_b
    return Y_sum, Y_null, Y_gsc


def smooth_freq(M: np.ndarray, ksize: int = 5) -> np.ndarray:
    kernel = np.ones(ksize, dtype=np.float64) / ksize
    return signal.lfilter(kernel, [1.0], np.pad(M, ((0, 0), (ksize // 2, ksize // 2)), mode="edge"), axis=1)[:, ksize - 1 :]


def run_all_methods(a1: np.ndarray, a2: np.ndarray, a2_sync: np.ndarray,
                    deg1: np.ndarray, deg2: np.ndarray, cal: dict):
    n_samples = len(a1)
    FL1 = stft_wola(a1[:, 0])
    FR1 = stft_wola(a1[:, 1])
    FL2 = stft_wola(a2[:, 0])
    FR2 = stft_wola(a2[:, 1])
    FL2s = stft_wola(a2_sync[:, 0])
    FR2s = stft_wola(a2_sync[:, 1])

    T = FL1.shape[0]
    d1 = np.resize(deg1, T) if len(deg1) < T else deg1[:T]
    d2 = np.resize(deg2, T) if len(deg2) < T else deg2[:T]

    g1 = cal["cam1"]["g_fr_over_fl"][None, :]
    g2 = cal["cam2"]["g_fr_over_fl"][None, :]
    FR1_eq = FR1 / (g1 + 1e-6)
    FR2_eq = FR2 / (g2 + 1e-6)

    S1, N1, G1 = run_gsc_2mic(FL1, FR1, cal["cam1"], d1, use_empirical=True)
    S2, N2, G2 = run_gsc_2mic(FL2, FR2, cal["cam2"], d2, use_empirical=True)

    b_voice = (FREQS >= 300) & (FREQS <= 3500)
    e1_v = ema_time(np.mean(np.abs(S1[:, b_voice]) ** 2, axis=1), 0.03)
    e2_v = ema_time(np.mean(np.abs(S2[:, b_voice]) ** 2, axis=1), 0.03)
    p_sel1 = (1.0 / (1.0 + np.exp(-6.0 * (10 * np.log10((e1_v + 1e-12) / (e2_v + 1e-12))))))[:, None]

    Y_primary_S = S2
    Y_primary_G = G2
    outputs = {}

    # 01-05: Raw, ILD, DAS, Linear GSC
    outputs["01_Raw_Cam1"] = a1[:, 0].copy()
    outputs["02_Raw_Cam2"] = a2[:, 0].copy()
    outputs["03_ILD_Proximity"] = istft_wola(p_sel1 * FL1 + (1.0 - p_sel1) * FL2, n_samples)
    outputs["04_DAS_Calibrated"] = istft_wola(S2, n_samples)
    outputs["05_GSC_Linear_Only"] = istft_wola(G2, n_samples)

    # 06: OLD B2a (400-2000 Hz, flat guessed 8 cm spacing — yesterday's audio_core!)
    b_old = (FREQS >= 400) & (FREQS <= 2000)
    ph1_old = steering_phase(cal["cam1"], d1, use_empirical=False, d_override=0.08)[:, b_old]
    ph2_old = steering_phase(cal["cam2"], d2, use_empirical=False, d_override=0.08)[:, b_old]
    C1_o = ema_time(FR1_eq[:, b_old] * np.conj(FL1[:, b_old]), 0.18)
    C2_o = ema_time(FR2_eq[:, b_old] * np.conj(FL2[:, b_old]), 0.18)
    s1_o = np.sum(np.abs(C1_o) * np.exp(-0.5 * (np.angle(C1_o * np.exp(-1j * ph1_old)) / 0.45) ** 2), axis=1) / (np.sum(np.abs(C1_o), axis=1) + 1e-12)
    s2_o = np.sum(np.abs(C2_o) * np.exp(-0.5 * (np.angle(C2_o * np.exp(-1j * ph2_old)) / 0.45) ** 2), axis=1) / (np.sum(np.abs(C2_o), axis=1) + 1e-12)
    m_old = ema_time(np.clip(s1_o * s2_o, 0.08, 1.0), 0.25)[:, None]
    outputs["06_Old_B2a_400_2k_8cm"] = istft_wola(Y_primary_S * m_old, n_samples)

    # Precompute 1000-4000 Hz PHAT unit cross-spectra (sweet spot where r = +0.97!)
    b_hi = (FREQS >= 1000) & (FREQS <= 4000)
    f_hi = FREQS[b_hi]
    # Causal 32 ms EMA on complex cross-spectrum suppresses diffuse reverb variance while staying <25ms!
    C1_hi = ema_time(FR1_eq[:, b_hi] * np.conj(FL1[:, b_hi]), 0.08)
    C2_hi = ema_time(FR2_eq[:, b_hi] * np.conj(FL2[:, b_hi]), 0.08)
    U1_hi = C1_hi / (np.abs(C1_hi) + 1e-12)
    U2_hi = C2_hi / (np.abs(C2_hi) + 1e-12)

    ph1_cal = steering_phase(cal["cam1"], d1, use_empirical=False)
    ph2_cal = steering_phase(cal["cam2"], d2, use_empirical=False)
    ph1_hi = ph1_cal[:, b_hi]
    ph2_hi = ph2_cal[:, b_hi]

    # Room-calibrated reference on-target alignment from 0-30s!
    ref1 = cal["cam1"]["srp_on_med"]
    ref2 = cal["cam2"]["srp_on_med"]

    # 07: NEW B2a (1000-4000 Hz PHAT, room-normalized so on-target passes at ~0 dB!)
    # Real part of unit phasor alignment: +1 when exact, 0 when diffuse/90deg, negative when opposite!
    srp1_tgt = np.real(np.mean(U1_hi * np.exp(-1j * ph1_hi), axis=1))
    srp2_tgt = np.real(np.mean(U2_hi * np.exp(-1j * ph2_hi), axis=1))
    # Normalize each camera by its 0-30s on-target median (so on-target -> ~1.0, off-target -> ~0.0)
    g1_srp = np.clip((srp1_tgt - 0.08) / max(0.15, ref1 - 0.08), 0.0, 1.0)
    g2_srp = np.clip((srp2_tgt - 0.08) / max(0.15, ref2 - 0.08), 0.0, 1.0)
    m_new_b2a = ema_time(np.clip((g1_srp * g2_srp) ** 0.85, 0.05, 1.0), 0.15)[:, None]
    outputs["07_New_B2a_1k_4k_Cal"] = istft_wola(Y_primary_S * m_new_b2a, n_samples)

    # 08: SRP-PHAT Wideband Dual-Cam Competitive Cone Gate (uses our 3.5-deg tracker directly!)
    # Scan 3-deg grid [-48..+48] in one fast matrix multiply!
    grid = np.arange(-48.0, 48.1, 3.0)  # 33 angles
    sin_g = np.sin(np.deg2rad(grid))
    # Steering matrices: (n_grid, n_hi)
    E1_g = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam1"]["slope_s"] * sin_g[:, None] + cal["cam1"]["off_s"]))
    E2_g = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam2"]["slope_s"] * sin_g[:, None] + cal["cam2"]["off_s"]))
    # Angular PHAT spectrum for every frame: (T, 33)
    P1_grid = np.real(U1_hi @ E1_g.T) / len(f_hi)
    P2_grid = np.real(U2_hi @ E2_g.T) / len(f_hi)

    # Target cone peak (within +/- 6 deg of target angle) vs best competing peak (>= 16 deg away)
    in_c1 = np.abs(grid[None, :] - d1[:, None]) <= 6.0
    in_c2 = np.abs(grid[None, :] - d2[:, None]) <= 6.0
    out_c1 = np.abs(grid[None, :] - d1[:, None]) >= 16.0
    out_c2 = np.abs(grid[None, :] - d2[:, None]) >= 16.0

    p1_in = np.max(np.where(in_c1, P1_grid, -1.0), axis=1)
    p1_out = np.max(np.where(out_c1, P1_grid, -1.0), axis=1)
    p2_in = np.max(np.where(in_c2, P2_grid, -1.0), axis=1)
    p2_out = np.max(np.where(out_c2, P2_grid, -1.0), axis=1)

    # Margin > 0 iff target cone beats EVERY off-axis angle by a real margin on BOTH cameras!
    margin1 = (p1_in - p1_out) / max(0.15, ref1)
    margin2 = (p2_in - p2_out) / max(0.15, ref2)
    joint_margin = 0.5 * (margin1 + margin2)
    # Require BOTH cameras not strongly preferring an off-axis source (min of the two margins!)
    min_margin = np.minimum(margin1, margin2)
    score_srp = 0.55 * joint_margin + 0.45 * min_margin
    # Smooth sigmoid centered slightly below 0 so on-target passes near 1.0 (0 dB loss!)
    m_srp_gate = 1.0 / (1.0 + np.exp(-7.5 * (score_srp + 0.06)))
    m_srp_gate = ema_time(np.clip(m_srp_gate, 0.04, 1.0), 0.14)[:, None]
    outputs["08_SRP_PHAT_DualGate"] = istft_wola(Y_primary_G * m_srp_gate, n_samples)

    # 09: Per-Subband Competitive Mask (B6 calibrated in 1-4 kHz) — shines during simultaneous overlap!
    # Vectorized per-bin competition across 8 angles
    grid_b6 = np.array([-45.0, -30.0, -18.0, -6.0, 6.0, 18.0, 30.0, 45.0])
    tgt_c1 = np.cos(np.angle(U1_hi * np.exp(-1j * ph1_hi)))
    tgt_c2 = np.cos(np.angle(U2_hi * np.exp(-1j * ph2_hi)))
    comp_c1 = np.full_like(tgt_c1, -1.0)
    comp_c2 = np.full_like(tgt_c2, -1.0)
    for ga in grid_b6:
        p1g = 2.0 * np.pi * f_hi[None, :] * (cal["cam1"]["slope_s"] * np.sin(np.deg2rad(ga)) + cal["cam1"]["off_s"])
        p2g = 2.0 * np.pi * f_hi[None, :] * (cal["cam2"]["slope_s"] * np.sin(np.deg2rad(ga)) + cal["cam2"]["off_s"])
        c1g = np.cos(np.angle(U1_hi * np.exp(-1j * p1g)))
        c2g = np.cos(np.angle(U2_hi * np.exp(-1j * p2g)))
        comp_c1 = np.where((np.abs(ga - d1) >= 18.0)[:, None], np.maximum(comp_c1, c1g), comp_c1)
        comp_c2 = np.where((np.abs(ga - d2) >= 18.0)[:, None], np.maximum(comp_c2, c2g), comp_c2)
    llr_sub = smooth_freq((tgt_c1 - comp_c1) + (tgt_c2 - comp_c2), ksize=7)
    llr_frm = np.mean((tgt_c1 - comp_c1) + (tgt_c2 - comp_c2), axis=1, keepdims=True)
    # Center sigmoid at -0.15 so on-target passes cleanly near 0.9-1.0!
    m_b6 = np.empty((T, NBINS), dtype=np.float64)
    m_b6[:, :] = 1.0 / (1.0 + np.exp(-5.0 * (llr_frm + 0.25)))
    m_b6[:, b_hi] = 1.0 / (1.0 + np.exp(-4.5 * (0.65 * llr_sub + 0.35 * llr_frm + 0.25)))
    m_b6 = ema_time(np.clip(m_b6, 0.05, 1.0), 0.18)
    outputs["09_B6_Subband_1k_4k"] = istft_wola(Y_primary_S * m_b6, n_samples)

    # 10: GSC + Dual-Cam Calibrated Target-to-Null Wiener Post-Filter (Balanced)
    pS1 = ema_time(np.abs(S1[:, b_hi]) ** 2, 0.08)
    pN1 = ema_time(np.abs(N1[:, b_hi]) ** 2, 0.08)
    pS2 = ema_time(np.abs(S2[:, b_hi]) ** 2, 0.08)
    pN2 = ema_time(np.abs(N2[:, b_hi]) ** 2, 0.08)
    # TNR per bin in [-1, +1]: (|S|^2 - |N|^2) / (|S|^2 + |N|^2) == Re(conj(FL)*FR_aligned) / avg_power!
    tnr1_b = (pS1 - pN1) / (pS1 + pN1 + 1e-12)
    tnr2_b = (pS2 - pN2) / (pS2 + pN2 + 1e-12)
    tnr1_s = smooth_freq(tnr1_b, ksize=7)
    tnr2_s = smooth_freq(tnr2_b, ksize=7)
    tnr_f = 0.5 * (np.mean(tnr1_b, axis=1, keepdims=True) / max(0.15, ref1) +
                   np.mean(tnr2_b, axis=1, keepdims=True) / max(0.15, ref2))
    tnr_sub = 0.5 * (tnr1_s / max(0.15, ref1) + tnr2_s / max(0.15, ref2))
    m_tnr = np.empty((T, NBINS), dtype=np.float64)
    m_tnr[:, :] = 1.0 / (1.0 + np.exp(-5.0 * (tnr_f - 0.42)))
    m_tnr[:, b_hi] = 1.0 / (1.0 + np.exp(-4.5 * (0.55 * tnr_sub + 0.45 * tnr_f - 0.42)))
    m_tnr = ema_time(np.clip(m_tnr, 0.05, 1.0), 0.18)
    outputs["10_GSC_DualTNR_Wiener"] = istft_wola(Y_primary_G * m_tnr, n_samples)

    # 11: KITCHEN-SINK HYBRID (GSC Linear Null + SRP-PHAT DualGate + Subband B6/TNR!)
    # Combines:
    #   - SRP-PHAT DualGate (passes on-target at ~0 dB, crushes single off-axis speaker by -20 dB!)
    #   - Per-subband B6 + TNR (carves out simultaneous overlapping talkers in time-frequency!)
    m_sub_comb = np.sqrt(np.clip(m_b6 * m_tnr, 1e-6, 1.0))
    m_hybrid = np.clip(0.50 * m_srp_gate + 0.50 * (m_srp_gate * m_sub_comb) / np.maximum(m_srp_gate, 0.25), 0.04, 1.0)
    # Better: geometric blend preserving ~0 dB on-target when BOTH agree, dropping hard when EITHER rejects!
    m_hybrid = np.clip((m_srp_gate ** 0.70) * (m_sub_comb ** 0.55), 0.03, 1.0)
    m_hybrid = ema_time(m_hybrid, 0.20)
    outputs["11_KitchenSink_Hybrid"] = istft_wola(Y_primary_G * m_hybrid, n_samples)

    # 12: SHARP STAGE BUBBLE (Aggressive SRP-PHAT + Subband B6 for maximum cone sharpness!)
    m_sharp_gate = 1.0 / (1.0 + np.exp(-11.0 * (score_srp - 0.02)))
    m_sharp_gate = ema_time(np.clip(m_sharp_gate, 0.02, 1.0), 0.14)[:, None]
    m_sharp = ema_time(np.clip(m_sharp_gate * (m_b6 ** 0.65), 0.02, 1.0), 0.20)
    outputs["12_StageBubble_Sharp"] = istft_wola(Y_primary_G * m_sharp, n_samples)

    # 13 & 14: 4-Mic Coherent Regularized MVDR (RAW async vs HW-timestamp resampled -20.80 ppm!)
    def run_4mic_mvdr(FL1_, FR1_, FL2_, FR2_, ph1_, ph2_, align_xtau=False):
        X = np.stack([FL1_, FR1_ / (g1 + 1e-6), FL2_, FR2_ / (g2 + 1e-6)], axis=2)
        Y_out = np.zeros((T, NBINS), dtype=np.complex128)
        ph12 = np.zeros((T, NBINS), dtype=np.float64)
        if align_xtau:
            blk = 250
            for t0 in range(0, T, blk):
                t1 = min(T, t0 + blk)
                ph12[t0:t1] = np.angle(np.mean(FL2_[t0:t1] * np.conj(FL1_[t0:t1]), axis=0))[None, :]
        b_mv = (FREQS >= 200) & (FREQS <= 4000)
        idx_mv = np.where(b_mv)[0]
        I4 = np.eye(4, dtype=np.complex128)[None, :, :]
        R_m = np.broadcast_to(1e-4 * I4, (len(idx_mv), 4, 4)).copy()
        Y_out[:, ~b_mv] = FL2_[:, ~b_mv]
        w_cur = np.zeros((len(idx_mv), 4), dtype=np.complex128)
        w_cur[:, 2] = 1.0
        for t in range(T):
            x_t = X[t, idx_mv, :]
            if t % 4 == 0:
                R_m = 0.94 * R_m + 0.06 * (x_t[:, :, None] * np.conj(x_t[:, None, :]))
            if t % 16 == 0:
                d = np.stack([
                    np.ones(len(idx_mv), dtype=np.complex128),
                    np.exp(1j * ph1_[t, idx_mv]),
                    np.exp(1j * ph12[t, idx_mv]),
                    np.exp(1j * (ph12[t, idx_mv] + ph2_[t, idx_mv])),
                ], axis=1)
                tr = np.real(np.trace(R_m, axis1=1, axis2=2))[:, None, None] / 4.0
                u = np.linalg.solve(R_m + (0.12 * tr + 1e-7) * I4, d[:, :, None])[:, :, 0]
                w_cur = u / (np.sum(np.conj(d) * u, axis=1, keepdims=True) + 1e-12)
            Y_out[t, idx_mv] = np.sum(np.conj(w_cur) * x_t, axis=1)
        return istft_wola(Y_out, n_samples)

    outputs["13_4Mic_Coherent_RAW"] = run_4mic_mvdr(FL1, FR1, FL2, FR2, ph1_cal, ph2_cal, align_xtau=False)
    outputs["14_4Mic_Coherent_HWSync"] = run_4mic_mvdr(FL1, FR1, FL2s, FR2s, ph1_cal, ph2_cal, align_xtau=True)
    return outputs


def band_rms_db(x: np.ndarray, mask_samples: np.ndarray, f_lo=300, f_hi=4000) -> float:
    b, a = signal.butter(4, [f_lo / (FS / 2), f_hi / (FS / 2)], btype="band")
    xf = signal.lfilter(b, a, x)
    return float(10 * np.log10(np.mean(xf[mask_samples] ** 2) + 1e-15))


def eval_separation(y_out, s_tgt, s_int):
    b, a = signal.butter(4, [300 / (FS / 2), 4000 / (FS / 2)], btype="band")
    y = signal.lfilter(b, a, y_out)[1024:-512]
    st = signal.lfilter(b, a, s_tgt)[1024:-512]
    si = signal.lfilter(b, a, s_int)[1024:-512]

    def best_proj(sig, ref):
        best_c, best_e, best_lag = 0.0, 0.0, 0
        for lag in range(-16, 17):
            s_a, r_a = (sig[lag:], ref[: len(ref) - lag]) if lag >= 0 else (sig[: len(sig) + lag], ref[-lag:])
            c = np.dot(s_a, r_a) / (np.dot(r_a, r_a) + 1e-15)
            e = (c * c) * np.dot(r_a, r_a)
            if e > best_e:
                best_e, best_c, best_lag = e, c, lag
        return best_c, best_e, best_lag

    _, et, lag_t = best_proj(y, st)
    _, ei, _ = best_proj(y, si)
    sir_db = 10 * np.log10((et + 1e-15) / (ei + 1e-15))
    s_a, r_a = (y[lag_t:], st[: len(st) - lag_t]) if lag_t >= 0 else (y[: len(y) + lag_t], st[-lag_t:])
    alpha = np.dot(s_a, r_a) / (np.dot(r_a, r_a) + 1e-15)
    proj = alpha * r_a
    noise = s_a - proj
    sisdr = 10 * np.log10((np.dot(proj, proj) + 1e-15) / (np.dot(noise, noise) + 1e-15))
    tgt_gain = 10 * np.log10((et + 1e-15) / (np.dot(st, st) + 1e-15))
    int_gain = 10 * np.log10((ei + 1e-15) / (np.dot(si, si) + 1e-15))
    return float(sir_db), float(sisdr), float(tgt_gain), float(int_gain)


def main():
    t0_all = time.monotonic()
    err_wola = verify_wola()
    print(f"[WOLA CHECK] 512/64/128 asymmetric STFT (4.0 ms delay) bypass reconstruction error = {err_wola:.1f} dB")

    sdir = Path("recordings/20261130_151739_flashlight_walk_60s")
    out_wav_dir = sdir / "kitchen_sink_outputs"
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((sdir / "meta.json").read_text())
    w, h = meta["video_width"], meta["video_height"]

    fs, a1 = load_wav_stereo(sdir / "cam1.wav")
    _, a2 = load_wav_stereo(sdir / "cam2.wav")
    y1 = load_yuyv_frames(sdir / "cam1_video.yuyv", w, h)
    y2 = load_yuyv_frames(sdir / "cam2_video.yuyv", w, h)
    vts1 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam1_video_ts.csv")])
    vts2 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam2_video_ts.csv")])

    t0_1 = meta["cameras"]["cam1"]["est_t0_mono_s"]
    r1 = meta["cameras"]["cam1"]["meas_rate_hz"]
    t0_2 = meta["cameras"]["cam2"]["est_t0_mono_s"]
    r2 = meta["cameras"]["cam2"]["meas_rate_hz"]

    tr1 = track_flashlight(y1, w, h)
    tr2 = track_flashlight(y2, w, h)
    a2_sync = resample_cam2_to_cam1(a1, a2, t0_1, r1, t0_2, r2)

    n_samples = len(a1)
    n_hops = (n_samples + HOP - 1) // HOP + 2
    t_hops_mono = t0_1 + (np.arange(n_hops) * HOP) / r1

    def interp_ang_smooth(vts, tr):
        det = tr["detected"]
        raw = np.interp(t_hops_mono, vts[det], tr["angle_deg"][det])
        sm = ema_time(raw, 0.03)
        dt_near = np.min(np.abs(t_hops_mono[:, None] - vts[det][None, :]), axis=1)
        return sm, dt_near <= 0.5

    v1_h, v1_ok = interp_ang_smooth(vts1, tr1)
    v2_h, v2_ok = interp_ang_smooth(vts2, tr2)

    half_s = int(30.0 * FS)
    half_h = half_s // HOP
    cal = calibrate_cameras(a1[:half_s], a2[:half_s], np.where(v1_ok[:half_h], v1_h[:half_h], np.nan),
                            np.where(v2_ok[:half_h], v2_h[:half_h], np.nan))
    print("\n[CALIBRATION LEARNED FROM FIRST HALF 0-30s ONLY (HELD-OUT EVAL ON 30-60s)]")
    for cn in ["cam1", "cam2"]:
        c = cal[cn]
        g_mid = 20 * np.log10(np.median(c["g_fr_over_fl"][(FREQS >= 400) & (FREQS <= 3500)]))
        print(f"  {cn}: d_eff={c['d_eff_m']*100:.2f} cm | tau0={c['off_s']*1e6:+.1f} us | FR/FL={g_mid:+.2f} dB | on-target 1-4k SRP={c['srp_on_med']:.3f}")

    b_sp, a_sp = signal.butter(4, [400 / (FS / 2), 3500 / (FS / 2)], btype="band")
    sp_env = np.sqrt(signal.lfilter(np.ones(int(0.1 * FS)) / int(0.1 * FS), 1.0, signal.lfilter(b_sp, a_sp, a2[:, 0]) ** 2) + 1e-15)
    sp_db = 20 * np.log10(sp_env)
    is_speech = sp_db > (np.percentile(sp_db, 15) + 9.0)

    v1_samp = np.interp(np.arange(n_samples), np.arange(n_hops) * HOP, v1_h)
    v2_samp = np.interp(np.arange(n_samples), np.arange(n_hops) * HOP, v2_h)
    held_out = np.arange(n_samples) >= half_s

    # ================= EXP 1: FIXED LISTENING CONES =================
    print("\n" + "=" * 88)
    print("EXP 1: FIXED LISTENING CONE ('WALK IN AND OUT') — HELD-OUT SECOND HALF (30-60s)")
    print("=" * 88)
    exp1_results = {}
    for cone_name, tgt1, tgt2 in [
        ("FIXED_LEFT (-18/-22 deg)", -18.0, -22.0),
        ("FIXED_RIGHT (+24/+29 deg)", +24.0, +29.0),
        ("FIXED_CENTER (0/+2 deg)", 0.0, +2.0),
    ]:
        outs = run_all_methods(a1, a2, a2_sync, np.full(n_hops, tgt1), np.full(n_hops, tgt2), cal)
        err_ang = 0.5 * (np.abs(v1_samp - tgt1) + np.abs(v2_samp - tgt2))
        m_in = held_out & is_speech & (err_ang <= 7.0)
        m_far = held_out & is_speech & (err_ang >= (18.0 if "CENTER" in cone_name else 28.0))
        far_lbl = ">=18d" if "CENTER" in cone_name else ">=28d"
        ref_in = band_rms_db(outs["02_Raw_Cam2"], m_in, 300, 4000)
        ref_far = band_rms_db(outs["02_Raw_Cam2"], m_far, 300, 4000)
        ref_hi = band_rms_db(outs["02_Raw_Cam2"], m_in, 2000, 4000)

        print(f"\n--- {cone_name} | held-out speech: IN={m_in.sum()/FS:.1f}s, FAR({far_lbl})={m_far.sum()/FS:.1f}s ---")
        print(f"  {'Method':<26} | {'InConeLoss':>10} {'Hi2-4kLoss':>10} | {'FarDrop':>8} | {'NET SWING':>10}")
        exp1_results[cone_name] = {}
        for mname, y in outs.items():
            in_db = band_rms_db(y, m_in, 300, 4000) - ref_in
            hi_db = band_rms_db(y, m_in, 2000, 4000) - ref_hi
            far_db = band_rms_db(y, m_far, 300, 4000) - ref_far
            swing = in_db - far_db
            exp1_results[cone_name][mname] = {"in_loss": in_db, "hi_loss": hi_db, "far_drop": far_db, "swing": swing}
            print(f"  {mname:<26} | {in_db:+9.2f}dB {hi_db:+9.2f}dB | {far_db:+7.2f}dB | {swing:+9.2f} dB")

        if "LEFT" in cone_name or "RIGHT" in cone_name:
            tag = "left" if "LEFT" in cone_name else "right"
            for mn in ["02_Raw_Cam2", "05_GSC_Linear_Only", "06_Old_B2a_400_2k_8cm", "08_SRP_PHAT_DualGate", "11_KitchenSink_Hybrid", "12_StageBubble_Sharp"]:
                write_wav_mono(out_wav_dir / f"exp1_fixed_{tag}_{mn}.wav", outs[mn] * 3.0)

    # ================= EXP 2: DYNAMIC FLASHLIGHT TRACKING =================
    print("\n" + "=" * 88)
    print("EXP 2: DYNAMIC FLASHLIGHT TRACKING ('FOLLOW ME' vs 'AIM AWAY') — HELD-OUT 30-60s")
    print("=" * 88)
    outs_follow = run_all_methods(a1, a2, a2_sync, v1_h, v2_h, cal)
    away1 = np.where(v1_h < 3.0, +28.0, -22.0)
    away2 = np.where(v2_h < 3.0, +32.0, -25.0)
    outs_away = run_all_methods(a1, a2, a2_sync, away1, away2, cal)

    m_sp_ho = held_out & is_speech
    ref_sp = band_rms_db(outs_follow["02_Raw_Cam2"], m_sp_ho, 300, 4000)
    ref_sp_hi = band_rms_db(outs_follow["02_Raw_Cam2"], m_sp_ho, 2000, 4000)
    print(f"  {'Method':<26} | {'FollowLoss':>10} {'FollowHi2-4':>11} | {'AimAway':>8} | {'TRACK GAIN':>10}")
    exp2_results = {}
    for mname in outs_follow:
        fl = band_rms_db(outs_follow[mname], m_sp_ho, 300, 4000) - ref_sp
        fhi = band_rms_db(outs_follow[mname], m_sp_ho, 2000, 4000) - ref_sp_hi
        aw = band_rms_db(outs_away[mname], m_sp_ho, 300, 4000) - ref_sp
        gain = fl - aw
        exp2_results[mname] = {"follow_loss": fl, "follow_hi": fhi, "away_drop": aw, "track_gain": gain}
        print(f"  {mname:<26} | {fl:+9.2f}dB {fhi:+10.2f}dB | {aw:+7.2f}dB | {gain:+9.2f} dB")

    for mn in ["02_Raw_Cam2", "08_SRP_PHAT_DualGate", "11_KitchenSink_Hybrid", "12_StageBubble_Sharp"]:
        write_wav_mono(out_wav_dir / f"exp2_follow_{mn}.wav", outs_follow[mn] * 3.0)
        write_wav_mono(out_wav_dir / f"exp2_away_{mn}.wav", outs_away[mn] * 3.0)

    # ================= EXP 3: SIMULTANEOUS 2-PERSON OVERLAP =================
    print("\n" + "=" * 88)
    print("EXP 3: REAL-VOICE SIMULTANEOUS 2-PERSON OVERLAP (HELD-OUT LEFT + HELD-OUT RIGHT, 0 dB MIX)")
    print("=" * 88)
    sL1, sL2 = slice(int(30.0 * FS), int(32.5 * FS)), slice(int(50.0 * FS), int(52.5 * FS))
    sR1, sR2 = slice(int(40.5 * FS), int(44.5 * FS)), slice(int(59.0 * FS), int(60.0 * FS))
    L_c1 = np.concatenate([a1[sL1], a1[sL2]], axis=0)
    L_c2 = np.concatenate([a2[sL1], a2[sL2]], axis=0)
    L_c2s = np.concatenate([a2_sync[sL1], a2_sync[sL2]], axis=0)
    R_c1 = np.concatenate([a1[sR1], a1[sR2]], axis=0)
    R_c2 = np.concatenate([a2[sR1], a2[sR2]], axis=0)
    R_c2s = np.concatenate([a2_sync[sR1], a2_sync[sR2]], axis=0)

    N_mix = min(len(L_c1), len(R_c1))
    L_c1, L_c2, L_c2s = L_c1[:N_mix], L_c2[:N_mix], L_c2s[:N_mix]
    R_c1, R_c2, R_c2s = R_c1[:N_mix], R_c2[:N_mix], R_c2s[:N_mix]
    scale_R = (np.sqrt(np.mean(L_c2[:, 0] ** 2)) + 1e-12) / (np.sqrt(np.mean(R_c2[:, 0] ** 2)) + 1e-12)
    R_c1 *= scale_R; R_c2 *= scale_R; R_c2s *= scale_R

    M_c1, M_c2, M_c2s = L_c1 + R_c1, L_c2 + R_c2, L_c2s + R_c2s
    n_mix_hops = (N_mix + HOP - 1) // HOP + 2
    outs_iso_L = run_all_methods(M_c1, M_c2, M_c2s, np.full(n_mix_hops, -18.5), np.full(n_mix_hops, -22.0), cal)
    outs_iso_R = run_all_methods(M_c1, M_c2, M_c2s, np.full(n_mix_hops, +23.5), np.full(n_mix_hops, +28.5), cal)

    print(f"  {'Method':<26} | {'IsoL SIR':>8} {'IsoR SIR':>8} {'AVG SIR':>8} | {'AVG SI-SDR':>10} | {'TgtGain':>8} {'IntDrop':>8}")
    exp3_results = {}
    for mname in outs_iso_L:
        sirL, sdrL, tgL, igL = eval_separation(outs_iso_L[mname], L_c2[:, 0], R_c2[:, 0])
        sirR, sdrR, tgR, igR = eval_separation(outs_iso_R[mname], R_c2[:, 0], L_c2[:, 0])
        exp3_results[mname] = {
            "sir_L": sirL, "sir_R": sirR, "avg_sir": 0.5 * (sirL + sirR),
            "avg_sisdr": 0.5 * (sdrL + sdrR), "tgt_gain": 0.5 * (tgL + tgR), "int_drop": 0.5 * (igL + igR),
        }
        r = exp3_results[mname]
        print(f"  {mname:<26} | {sirL:+7.2f}d {sirR:+7.2f}d {r['avg_sir']:+7.2f}d | {r['avg_sisdr']:+9.2f}dB | {r['tgt_gain']:+7.2f}d {r['int_drop']:+7.2f}d")

    write_wav_mono(out_wav_dir / "exp3_mix_raw.wav", M_c2[:, 0] * 3.0)
    write_wav_mono(out_wav_dir / "exp3_truth_left.wav", L_c2[:, 0] * 3.0)
    write_wav_mono(out_wav_dir / "exp3_truth_right.wav", R_c2[:, 0] * 3.0)
    for mn in ["05_GSC_Linear_Only", "06_Old_B2a_400_2k_8cm", "08_SRP_PHAT_DualGate", "09_B6_Subband_1k_4k", "11_KitchenSink_Hybrid", "12_StageBubble_Sharp", "14_4Mic_Coherent_HWSync"]:
        write_wav_mono(out_wav_dir / f"exp3_iso_left_{mn}.wav", outs_iso_L[mn] * 3.0)
        write_wav_mono(out_wav_dir / f"exp3_iso_right_{mn}.wav", outs_iso_R[mn] * 3.0)

    # ================= EXP 4: CLOCK DRIFT STRESS TEST =================
    print("\n" + "=" * 88)
    print("EXP 4: CLOCK DRIFT STRESS TEST ON SIMULTANEOUS 2-PERSON OVERLAP (-20.80 ppm)")
    print("=" * 88)
    keys4 = ["08_SRP_PHAT_DualGate", "09_B6_Subband_1k_4k", "11_KitchenSink_Hybrid", "12_StageBubble_Sharp", "13_4Mic_Coherent_RAW"]
    print(f"  {'Shift (equiv time)':<22} | {'08_SRP':>9} {'09_B6Sub':>9} {'11_Hybrid':>9} {'12_Sharp':>9} {'13_4MicCoh':>10}")
    exp4_results = {}
    for shift_ms, desc in [(0.0, "0.0ms (synced)"), (1.25, "1.25ms (1 min)"), (5.0, "5.0ms (4 min)"), (25.0, "25.0ms (20 min)")]:
        sh = int(round(shift_ms * 1e-3 * FS))
        M_c2_sh = np.roll(M_c2s, sh, axis=0)
        oL = run_all_methods(M_c1, M_c2_sh, M_c2_sh, np.full(n_mix_hops, -18.5), np.full(n_mix_hops, -22.0), cal)
        oR = run_all_methods(M_c1, M_c2_sh, M_c2_sh, np.full(n_mix_hops, +23.5), np.full(n_mix_hops, +28.5), cal)
        row = {}
        for mn in keys4:
            sL, _, _, _ = eval_separation(oL[mn], L_c2[:, 0], R_c2[:, 0])
            sR, _, _, _ = eval_separation(oR[mn], R_c2[:, 0], L_c2[:, 0])
            row[mn] = 0.5 * (sL + sR)
        exp4_results[desc] = row
        print(f"  {desc:<22} | {row[keys4[0]]:+8.2f}d {row[keys4[1]]:+8.2f}d {row[keys4[2]]:+8.2f}d {row[keys4[3]]:+8.2f}d {row[keys4[4]]:+9.2f}d")

    summary = {
        "wola_bypass_err_db": err_wola,
        "calibration_0_30s": {
            cn: {"d_eff_cm": cal[cn]["d_eff_m"] * 100.0, "tau0_us": cal[cn]["off_s"] * 1e6, "srp_on_med": cal[cn]["srp_on_med"]}
            for cn in ["cam1", "cam2"]
        },
        "exp1_fixed_cones": exp1_results,
        "exp2_dynamic_tracking": exp2_results,
        "exp3_simultaneous_overlap": exp3_results,
        "exp4_clock_drift": exp4_results,
    }
    (out_wav_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved WAV clips and summary.json -> {out_wav_dir} (total runtime: {time.monotonic() - t0_all:.1f}s)")


if __name__ == "__main__":
    main()
