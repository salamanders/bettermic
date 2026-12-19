#!/usr/bin/env python3
"""
Offline algorithm benchmark on a saved dual-C925e recording folder.

Evaluates:
  1. Clip acoustic diagnostics (coherence, ITD stability, cross-cam STO/SRO over full clip).
  2. Held-out single-source test (first 6 s calibrate, last 14 s test):
     on-target preservation (0 deg) vs off-target rejection (30, 45, 90 deg) per band.
  3. Semi-synthetic overlapping 2-source test (mixing two uncorrelated time segments of
     the real clip with a 30 deg spatial shift) to measure simultaneous-talker SIR gain.
  4. Real-time CPU speed (RTF) on this Raspberry Pi 3B.
  5. Writes short comparison WAV files into <clip_dir>/eval_outputs/ for listening.
"""

import argparse
import json
import os
import time
import wave

import numpy as np
from scipy import signal

C_SOUND = 343.0
D_NOMINAL = 0.08  # Nominal C925e mic spacing (8 cm)
B_ARMS = 0.75     # Nominal arms-reach spacing between webcams (75 cm)
NFFT = 512        # 16 ms @ 32 kHz
HOP = 256         # 8 ms @ 32 kHz


def read_wav_stereo(path):
    with wave.open(path, "rb") as wf:
        fs = wf.getframerate()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, nch).astype(np.float64) / 32768.0
    return fs, arr


def write_wav_mono(path, x, fs):
    x_clip = np.clip(x, -0.99, 0.99)
    pcm = (x_clip * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm.tobytes())


def gcc_phat(x, y, fs, max_tau=0.25, interp=4):
    n = len(x) + len(y)
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(x, n=nfft)
    Y = np.fft.rfft(y, n=nfft)
    R = X * np.conj(Y)
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (freqs >= 300.0) & (freqs <= 6000.0)
    Rp = np.zeros_like(R)
    Rp[band] = R[band] / np.maximum(np.abs(R[band]), 1e-12)
    cc = np.fft.irfft(Rp, n=interp * nfft)
    max_shift = min(int(interp * fs * max_tau), interp * nfft // 2)
    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    idx = int(np.argmax(cc))
    delta = 0.0
    if 0 < idx < len(cc) - 1:
        y0, y1, y2 = cc[idx - 1], cc[idx], cc[idx + 1]
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            delta = 0.5 * (y0 - y2) / den
    mask = np.ones(len(cc), dtype=bool)
    mask[max(0, idx - 2 * interp) : min(len(cc), idx + 2 * interp + 1)] = False
    psr = float(cc[idx] / (np.std(cc[mask]) + 1e-12))
    tau = ((idx + delta) - max_shift) / float(interp * fs)
    return tau, psr


def align_signals(s1, s2, fs, sto_s, sro_ppm=0.0):
    n = min(len(s1), len(s2))
    t_idx = np.arange(n, dtype=np.float64)
    src_idx = (t_idx - sto_s * fs) * (1.0 - sro_ppm * 1e-6)
    valid = (src_idx >= 1) & (src_idx < len(s2) - 2)
    i0 = int(np.argmax(valid))
    i1 = len(valid) - int(np.argmax(valid[::-1]))
    s2_al = np.zeros((i1 - i0, s2.shape[1]), dtype=np.float64)
    for ch in range(s2.shape[1]):
        s2_al[:, ch] = np.interp(src_idx[i0:i1], np.arange(len(s2)), s2[:, ch])
    return s1[i0:i1], s2_al


def stft_multi(x, fs):
    out = []
    for ch in range(x.shape[1]):
        f, _, Z = signal.stft(x[:, ch], fs=fs, nperseg=NFFT, noverlap=NFFT - HOP)
        out.append(Z)
    return f, np.stack(out, axis=-1)


def istft_mono(Z, fs):
    _, x = signal.istft(Z, fs=fs, nperseg=NFFT, noverlap=NFFT - HOP)
    return x


def estimate_rtf_and_coh(Z2, frame_mask):
    """Estimate RTF h (F, 2) and magnitude-squared coherence gamma2 (F,) on loud cal frames."""
    Zm = Z2[:, frame_mask, :]
    p00 = np.mean(np.abs(Zm[:, :, 0]) ** 2, axis=1) + 1e-18
    p11 = np.mean(np.abs(Zm[:, :, 1]) ** 2, axis=1) + 1e-18
    p10 = np.mean(Zm[:, :, 1] * np.conj(Zm[:, :, 0]), axis=1)
    h = np.ones((Z2.shape[0], 2), dtype=np.complex128)
    h[:, 1] = p10 / p00
    coh2 = np.clip((np.abs(p10) ** 2) / (p00 * p11), 0.0, 1.0)
    return h, coh2


def estimate_rtf_multi(Z, frame_mask):
    Zm = Z[:, frame_mask, :]
    ref = Zm[:, :, 0:1]
    csd = np.mean(Zm * np.conj(ref), axis=1)
    psd0 = np.maximum(np.real(csd[:, 0:1]), 1e-18)
    h = csd / psd0
    h[:, 0] = 1.0 + 0j
    return h


def shift_rtf(h, freqs, delays_s):
    phase = np.exp(-1j * 2.0 * np.pi * freqs[:, None] * np.asarray(delays_s)[None, :])
    return h * phase


def apply_das(Z, d_vec):
    denom = np.sum(np.abs(d_vec) ** 2, axis=1, keepdims=True) + 1e-12
    w = d_vec / denom
    return np.einsum("fc,ftc->ft", np.conj(w), Z)


def apply_mvdr_reg(Z_train, Z_test, d_target, diag_load=0.05):
    F, _, C = Z_test.shape
    Y = np.zeros((F, Z_test.shape[1]), dtype=np.complex128)
    for fi in range(F):
        X = Z_train[fi]
        R = (X.T.conj() @ X) / max(X.shape[0], 1)
        tr = np.real(np.trace(R)) / C + 1e-12
        R_reg = R + diag_load * tr * np.eye(C)
        d = d_target[fi]
        Rinv_d = np.linalg.solve(R_reg, d)
        w = Rinv_d / (np.vdot(d, Rinv_d) + 1e-12)
        Y[fi] = np.conj(w) @ Z_test[fi].T
    return Y


def smooth_ema(M, alpha=0.55):
    out = np.empty_like(M)
    out[:, 0] = M[:, 0]
    for t in range(1, M.shape[1]):
        out[:, t] = alpha * M[:, t] + (1.0 - alpha) * out[:, t - 1]
    return out


def ipd_err_matrix(Z2, d2):
    cross = Z2[:, :, 1] * np.conj(Z2[:, :, 0])
    target_phase = np.angle(d2[:, 1])[:, None]
    meas_phase = np.angle(cross)
    return np.angle(np.exp(1j * (meas_phase - target_phase)))


def mask_b0_raw_ipd(Z1, Z2, d1, d2, sigma=0.45, floor=0.08):
    """Previous baseline M4: unweighted per-bin IPD mask multiplied across both cameras."""
    e1 = ipd_err_matrix(Z1, d1)
    e2 = ipd_err_matrix(Z2, d2)
    m1 = smooth_ema(np.exp(-0.5 * (e1 / sigma) ** 2))
    m2 = smooth_ema(np.exp(-0.5 * (e2 / sigma) ** 2))
    return np.clip(m1 * m2, floor, 1.0)


def mask_b1_coh_weighted(Z1, Z2, d1, d2, coh1, coh2, sigma=0.45, floor=0.08):
    """Coherence-weighted per-bin mask: fades mask toward 1.0 where room coherence is low."""
    e1 = ipd_err_matrix(Z1, d1)
    e2 = ipd_err_matrix(Z2, d2)
    # Weight each bin by calibrated coherence; low-coherence bins stay open instead of muffling
    w1 = np.clip((coh1 - 0.15) / 0.55, 0.0, 1.0)[:, None]
    w2 = np.clip((coh2 - 0.15) / 0.55, 0.0, 1.0)[:, None]
    m1 = 1.0 - w1 * (1.0 - np.exp(-0.5 * (e1 / sigma) ** 2))
    m2 = 1.0 - w2 * (1.0 - np.exp(-0.5 * (e2 / sigma) ** 2))
    return np.clip(smooth_ema(m1 * m2), floor, 1.0)


def mask_b2a_broadband_from_mid(Z1, Z2, d1, d2, coh1, coh2, freqs, sigma=0.45, floor=0.10):
    """Frame-level broadband mask computed strictly from coherent 400-2000 Hz speech band."""
    band = (freqs >= 400.0) & (freqs <= 2000.0)
    e1 = ipd_err_matrix(Z1[band], d1[band])
    e2 = ipd_err_matrix(Z2[band], d2[band])
    p1 = np.abs(Z1[band, :, 0]) ** 2
    p2 = np.abs(Z2[band, :, 0]) ** 2
    wt1 = (coh1[band, None] ** 2) * p1
    wt2 = (coh2[band, None] ** 2) * p2
    s1 = np.exp(-0.5 * (e1 / sigma) ** 2)
    s2 = np.exp(-0.5 * (e2 / sigma) ** 2)
    g1 = np.sum(wt1 * s1, axis=0) / (np.sum(wt1, axis=0) + 1e-18)
    g2 = np.sum(wt2 * s2, axis=0) / (np.sum(wt2, axis=0) + 1e-18)
    # Power-law contrast curve (pushes high-agreement frames near 1.0, low-agreement toward floor)
    g = np.clip((g1 * g2) ** 1.3, floor, 1.0)
    # Normalize so typical on-target agreement (~0.75) sits near 1.0
    g = np.clip(g / 0.72, floor, 1.0)
    g_s = np.empty_like(g)
    g_s[0] = g[0]
    for t in range(1, len(g)):
        g_s[t] = 0.45 * g[t] + 0.55 * g_s[t - 1]
    return np.broadcast_to(g_s[None, :], (len(freqs), Z1.shape[1])).copy()


def mask_b2b_subband_hybrid(Z1, Z2, d1, d2, coh1, coh2, freqs, sigma=0.50, floor=0.10):
    """
    Hybrid subband-tied mask:
      - In 400-2000 Hz (coherent band): uses per-bin dual-cam IPD mask (separates overlapping speech!).
      - Outside 400-2000 Hz (low-freq <400 Hz & reverberant highs >2 kHz): transfers the frame's
        coherent speech-band agreement score smoothly so highs do not muffle at 0 deg.
    """
    F, T, _ = Z1.shape
    band = (freqs >= 400.0) & (freqs <= 2000.0)

    e1 = ipd_err_matrix(Z1, d1)
    e2 = ipd_err_matrix(Z2, d2)
    s1 = np.exp(-0.5 * (e1 / sigma) ** 2)
    s2 = np.exp(-0.5 * (e2 / sigma) ** 2)
    # Per-bin combined score with gentle calibration headroom
    bin_mask = np.clip(smooth_ema(np.sqrt(s1 * s2), alpha=0.55), floor, 1.0)

    # Frame-level score strictly from coherent 400-2000 Hz bins
    wt1 = (coh1[band, None] ** 2) * (np.abs(Z1[band, :, 0]) ** 2)
    wt2 = (coh2[band, None] ** 2) * (np.abs(Z2[band, :, 0]) ** 2)
    g1 = np.sum(wt1 * s1[band], axis=0) / (np.sum(wt1, axis=0) + 1e-18)
    g2 = np.sum(wt2 * s2[band], axis=0) / (np.sum(wt2, axis=0) + 1e-18)
    g_frame = np.clip((np.sqrt(g1 * g2) / 0.80) ** 1.8, floor, 1.0)
    gf_s = np.empty_like(g_frame)
    gf_s[0] = g_frame[0]
    for t in range(1, T):
        gf_s[t] = 0.45 * g_frame[t] + 0.55 * gf_s[t - 1]

    # Blend per-bin mask (weighted by coherence) with frame-level speech-band mask
    c_avg = 0.5 * (coh1 + coh2)
    w_bin = np.where(band, np.clip((c_avg - 0.15) / 0.45, 0.0, 1.0), 0.0)[:, None]
    # Normalize per-bin mask slightly for on-target headroom
    bin_norm = np.clip((bin_mask / 0.82) ** 1.4, floor, 1.0)
    M = w_bin * bin_norm + (1.0 - w_bin) * gf_s[None, :]
    return np.clip(M, floor, 1.0)


def mask_b3_cosine_wiener(Z1, Z2, d1, d2, coh1, coh2, freqs, floor=0.10):
    """
    Phase-aligned cross-spectrum cosine Wiener mask (drift-immune):
      c_i(f,t) = Re(Z_R * conj(Z_L) * exp(-j*phi_target)) / (|Z_L||Z_R|) in [-1, 1].
    Transfers coherent mid-band cosine score to high frequencies.
    """
    def cam_cos(Z, d):
        cross = Z[:, :, 1] * np.conj(Z[:, :, 0]) * np.exp(-1j * np.angle(d[:, 1])[:, None])
        denom = np.abs(Z[:, :, 0]) * np.abs(Z[:, :, 1]) + 1e-18
        return np.real(cross) / denom

    c1 = smooth_ema(cam_cos(Z1, d1), alpha=0.50)
    c2 = smooth_ema(cam_cos(Z2, d2), alpha=0.50)
    c_both = 0.5 * (c1 + c2)
    # Map cosine [-1, 1] -> soft Wiener gain [floor, 1] with threshold around 0.2
    m_bin = np.clip((c_both - 0.15) / 0.60, floor, 1.0)

    band = (freqs >= 400.0) & (freqs <= 2000.0)
    wt = (0.5 * (coh1[band] + coh2[band]))[:, None] * (np.abs(Z1[band, :, 0]) ** 2)
    c_frame = np.sum(wt * c_both[band], axis=0) / (np.sum(wt, axis=0) + 1e-18)
    m_frame = np.clip((c_frame - 0.15) / 0.55, floor, 1.0)

    w_bin = np.where(band, np.clip((0.5 * (coh1 + coh2) - 0.15) / 0.45, 0.0, 1.0), 0.0)[:, None]
    return np.clip(w_bin * m_bin + (1.0 - w_bin) * m_frame[None, :], floor, 1.0)


def mask_b6_competitive_llr(Z1, Z2, d1, d2, coh1, coh2, freqs, h1_base, h2_base, target_ang,
                             scan_angles=(-60, -30, 0, 30, 60), sigma=0.35, floor=0.08):
    """
    Competitive angle-ratio mask (drift-immune):
      Compares phase match at target_ang against competing off-target angles across the room.
      Uses both per-bin likelihood ratio (0.4-2 kHz) and frame-level speech-band ratio.
    """
    band = (freqs >= 400.0) & (freqs <= 2000.0)
    tau_in_fn = lambda a: (D_NOMINAL / C_SOUND) * np.sin(np.radians(a))

    def score_angle(ang):
        da = shift_rtf(h1_base, freqs, [0.0, tau_in_fn(ang)])
        db = shift_rtf(h2_base, freqs, [0.0, tau_in_fn(ang)])
        e1 = ipd_err_matrix(Z1, da)
        e2 = ipd_err_matrix(Z2, db)
        # Coherence-weighted log-likelihood (negative squared phase error)
        ll = -0.5 * ((e1 / sigma) ** 2 * coh1[:, None] + (e2 / sigma) ** 2 * coh2[:, None])
        return ll

    ll_tgt = score_angle(target_ang)
    # Competing angles at least 25 deg away from target
    comp_angles = [a for a in scan_angles if abs(a - target_ang) >= 25]
    ll_comp = np.max(np.stack([score_angle(a) for a in comp_angles], axis=0), axis=0)

    # Frame-level competitive log-likelihood ratio over coherent 400-2000 Hz speech band
    pwr = np.abs(Z1[band, :, 0]) ** 2 + np.abs(Z2[band, :, 0]) ** 2
    p_norm = pwr / (np.sum(pwr, axis=0, keepdims=True) + 1e-18)
    llr_frame = np.sum(p_norm * (ll_tgt[band] - ll_comp[band]), axis=0)
    # Sigmoid on frame LLR (positive => target wins; negative => off-target wins)
    g_frame = 1.0 / (1.0 + np.exp(-3.5 * llr_frame))
    gf_s = np.empty_like(g_frame)
    gf_s[0] = g_frame[0]
    for t in range(1, len(g_frame)):
        gf_s[t] = 0.45 * g_frame[t] + 0.55 * gf_s[t - 1]
    gf_s = np.clip(gf_s, floor, 1.0)

    # Per-bin competitive ratio in coherent band (separates simultaneous talkers in T-F!)
    llr_bin = smooth_ema(ll_tgt - ll_comp, alpha=0.50)
    g_bin = np.clip(1.0 / (1.0 + np.exp(-2.2 * llr_bin)), floor, 1.0)

    c_avg = 0.5 * (coh1 + coh2)
    w_bin = np.where(band, np.clip((c_avg - 0.25) / 0.50, 0.0, 1.0), 0.0)[:, None]
    return np.clip(0.5 * w_bin * g_bin + (1.0 - 0.5 * w_bin) * gf_s[None, :], floor, 1.0)


def band_gain_db(Z_ref, Z_out, freqs, frame_mask, lo, hi):
    fb = (freqs >= lo) & (freqs < hi)
    p_ref = np.mean(np.abs(Z_ref[fb][:, frame_mask]) ** 2) + 1e-20
    p_out = np.mean(np.abs(Z_out[fb][:, frame_mask]) ** 2) + 1e-20
    return 10.0 * np.log10(p_out / p_ref)


def main():
    parser = argparse.ArgumentParser(description="Offline evaluation on saved dual-C925e clip.")
    parser.add_argument("clip_dir", help="Path to saved recording folder")
    args = parser.parse_args()

    with open(os.path.join(args.clip_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    fs1, s1_raw = read_wav_stereo(os.path.join(args.clip_dir, "cam1.wav"))
    fs2, s2_raw = read_wav_stereo(os.path.join(args.clip_dir, "cam2.wav"))
    assert fs1 == fs2
    fs = fs1
    hw_sro = float(meta.get("rel_sro_ppm_cam1_minus_cam2", 0.0))

    print("=" * 78)
    print(f"OFFLINE EVALUATION: {os.path.basename(args.clip_dir)} ({len(s1_raw)/fs:.2f}s @ {fs} Hz)")
    print("=" * 78)

    # 1. Acoustic Diagnostics over full 20s clip
    print("\n--- 1. Clip Acoustic Diagnostics ---")
    for name, s in [("cam1", s1_raw), ("cam2", s2_raw)]:
        tau, psr = gcc_phat(s[: 4 * fs, 0], s[: 4 * fs, 1], fs, max_tau=0.001, interp=4)
        f_c, Cxy = signal.coherence(s[:, 0], s[:, 1], fs=fs, nperseg=1024)
        bands = [(200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 7000)]
        c_str = ", ".join([f"{lo}-{hi}Hz={np.mean(Cxy[(f_c>=lo)&(f_c<hi)]):.2f}" for lo, hi in bands])
        print(f"  [{name}] ITD={tau*1e6:+.1f} us (PSR={psr:.1f}) | Coh: {c_str}")

    # Calibrate STO on first 4 seconds ONLY
    n_cal_sto = 4 * fs
    sto_cal, psr_sto = gcc_phat(s1_raw[:n_cal_sto, 0], s2_raw[:n_cal_sto, 0], fs, max_tau=0.25, interp=2)
    print(f"  [Cal 0..4s] Cross-cam STO={sto_cal*1000:+.2f} ms (PSR={psr_sto:.1f}) | HW SRO={hw_sro:+.2f} ppm")

    # Track cross-cam lag over 2s windows to check real drift across all 20s
    win = 2 * fs
    lags = []
    for st_i in range(0, min(len(s1_raw), len(s2_raw)) - win, win):
        t_i, p_i = gcc_phat(s1_raw[st_i : st_i + win, 0], s2_raw[st_i : st_i + win, 0], fs, max_tau=0.25, interp=4)
        if p_i > 5.0 and abs(t_i - sto_cal) < 0.005:
            lags.append(((st_i + win / 2) / fs, t_i * 1e6, p_i))
    if len(lags) >= 3:
        ts_a = np.array([x[0] for x in lags])
        ls_a = np.array([x[1] for x in lags])
        slope_a, _ = np.polyfit(ts_a, ls_a, 1)
        print(f"  [Full 20s acoustic drift] {slope_a:+.2f} ppm across {len(lags)} strong 2s windows "
              f"(lag span: {ls_a.min():.0f}..{ls_a.max():.0f} us)")

    # Align both ways
    s1_ns, s2_ns = align_signals(s1_raw, s2_raw, fs, sto_cal, sro_ppm=0.0)
    s1_sr, s2_sr = align_signals(s1_raw, s2_raw, fs, sto_cal, sro_ppm=hw_sro)

    f_x, C12 = signal.coherence(s1_sr[:, 0], s2_sr[:, 0], fs=fs, nperseg=1024)
    print("  [Cross-cam Coh after STO+HW_SRO] "
          f"200-500Hz={np.mean(C12[(f_x>=200)&(f_x<500)]):.2f}, "
          f"0.5-1kHz={np.mean(C12[(f_x>=500)&(f_x<1000)]):.2f}, "
          f"1-2kHz={np.mean(C12[(f_x>=1000)&(f_x<2000)]):.2f}, "
          f"2-4kHz={np.mean(C12[(f_x>=2000)&(f_x<4000)]):.2f}")

    # STFT & 6s train / 14s test split
    freqs, Z4_sr = stft_multi(np.hstack([s1_sr, s2_sr]), fs)
    _, Z4_ns = stft_multi(np.hstack([s1_ns, s2_ns]), fs)
    t_split = int(6.0 * fs / HOP)
    Z_tr, Z_te = Z4_sr[:, :t_split, :], Z4_sr[:, t_split:, :]
    Z_te_ns = Z4_ns[:, t_split:, :]

    sp = (freqs >= 300.0) & (freqs <= 4000.0)
    e_tr = np.mean(np.abs(Z_tr[sp, :, 0]) ** 2, axis=0)
    e_te = np.mean(np.abs(Z_te[sp, :, 0]) ** 2, axis=0)
    tr_loud = e_tr >= np.percentile(e_tr, 55)
    te_loud = e_te >= np.percentile(e_te, 55)
    te_quiet = e_te <= np.percentile(e_te, 20)

    h1, coh1 = estimate_rtf_and_coh(Z_tr[:, :, 0:2], tr_loud)
    h2, coh2 = estimate_rtf_and_coh(Z_tr[:, :, 2:4], tr_loud)
    h4 = estimate_rtf_multi(Z_tr, tr_loud)
    Z_ref = Z_te[:, :, 0]

    def tau_in(ang):
        return (D_NOMINAL / C_SOUND) * np.sin(np.radians(ang))

    def tau_arm(ang):
        return (B_ARMS / C_SOUND) * np.sin(np.radians(ang))

    # Define candidate pipelines
    def run_b0(Z, ang):
        d1 = shift_rtf(h1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h2, freqs, [0.0, tau_in(ang)])
        return apply_das(Z[:, :, 0:2], d1) * mask_b0_raw_ipd(Z[:, :, 0:2], Z[:, :, 2:4], d1, d2)

    def run_b1(Z, ang):
        d1 = shift_rtf(h1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h2, freqs, [0.0, tau_in(ang)])
        return apply_das(Z[:, :, 0:2], d1) * mask_b1_coh_weighted(Z[:, :, 0:2], Z[:, :, 2:4], d1, d2, coh1, coh2)

    def run_b2a(Z, ang):
        d1 = shift_rtf(h1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h2, freqs, [0.0, tau_in(ang)])
        return apply_das(Z[:, :, 0:2], d1) * mask_b2a_broadband_from_mid(Z[:, :, 0:2], Z[:, :, 2:4], d1, d2, coh1, coh2, freqs)

    def run_b2b(Z, ang):
        d1 = shift_rtf(h1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h2, freqs, [0.0, tau_in(ang)])
        return apply_das(Z[:, :, 0:2], d1) * mask_b2b_subband_hybrid(Z[:, :, 0:2], Z[:, :, 2:4], d1, d2, coh1, coh2, freqs)

    def run_b3(Z, ang):
        d1 = shift_rtf(h1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h2, freqs, [0.0, tau_in(ang)])
        return apply_das(Z[:, :, 0:2], d1) * mask_b3_cosine_wiener(Z[:, :, 0:2], Z[:, :, 2:4], d1, d2, coh1, coh2, freqs)

    def run_b4(Z, ang):
        d4 = shift_rtf(h4, freqs, [0.0, tau_in(ang), tau_arm(ang), tau_arm(ang) + tau_in(ang)])
        return apply_mvdr_reg(Z_tr, Z, d4, diag_load=0.05)

    def run_b5(Z, ang):
        d4 = shift_rtf(h4, freqs, [0.0, tau_in(ang), tau_arm(ang), tau_arm(ang) + tau_in(ang)])
        y4 = apply_mvdr_reg(Z_tr, Z, d4, diag_load=0.05)
        d1 = shift_rtf(h1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h2, freqs, [0.0, tau_in(ang)])
        return y4 * mask_b2b_subband_hybrid(Z[:, :, 0:2], Z[:, :, 2:4], d1, d2, coh1, coh2, freqs)

    def run_b6(Z, ang):
        d1 = shift_rtf(h1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h2, freqs, [0.0, tau_in(ang)])
        return apply_das(Z[:, :, 0:2], d1) * mask_b6_competitive_llr(
            Z[:, :, 0:2], Z[:, :, 2:4], d1, d2, coh1, coh2, freqs, h1, h2, ang
        )

    methods = [
        ("B0: Old Per-Bin IPD Mask (Baseline M4, No SRO)", run_b0, Z_te_ns),
        ("B1: Coherence-Weighted Per-Bin IPD (No SRO)", run_b1, Z_te_ns),
        ("B2a: Broadband Mask from 0.4-2kHz (No SRO)", run_b2a, Z_te_ns),
        ("B2b: Subband-Tied Hybrid IPD Mask (No SRO)", run_b2b, Z_te_ns),
        ("B3: Cosine Cross-Spectrum Wiener Mask (No SRO)", run_b3, Z_te_ns),
        ("B4: 4-Mic Coherent MVDR (STO+HW_SRO)", run_b4, Z_te),
        ("B5: 4-Mic MVDR + B2b Subband Mask (STO+HW_SRO)", run_b5, Z_te),
        ("B6: Competitive Angle-Ratio Mask (No SRO)", run_b6, Z_te_ns),
    ]

    print("\n--- 2. Held-Out 14s Single-Source Test (Passband Preservation vs Off-Axis Rejection) ---")
    print("Goal: 0 deg near 0 dB across ALL bands (including 2-4kHz!); 30/45/90 deg strongly negative.")
    print(f"{'Method':<48} | {'0d Full':>7} {'0d 2-4k':>7} | {'Net@30':>6} {'Net@45':>6} {'Net@90':>6} | {'30d Lo':>6} {'30d Hi':>6} | {'RTF':>5}")
    print("-" * 116)

    saved_outputs = {}
    test_dur_s = Z_te.shape[1] * HOP / fs

    for label, fn, Z_in in methods:
        t0 = time.perf_counter()
        Y0 = fn(Z_in, 0)
        elapsed = time.perf_counter() - t0
        rtf = elapsed / test_dur_s
        Y30 = fn(Z_in, 30)
        Y45 = fn(Z_in, 45)
        Y90 = fn(Z_in, 90)

        g0_full = band_gain_db(Z_ref, Y0, freqs, te_loud, 300, 4000)
        g0_hi = band_gain_db(Z_ref, Y0, freqs, te_loud, 2000, 4000)
        g30_full = band_gain_db(Z_ref, Y30, freqs, te_loud, 300, 4000)
        g45_full = band_gain_db(Z_ref, Y45, freqs, te_loud, 300, 4000)
        g90_full = band_gain_db(Z_ref, Y90, freqs, te_loud, 300, 4000)

        # Net rejection in low (250-800 Hz) and high (2-4 kHz) at 30 deg
        g0_lo = band_gain_db(Z_ref, Y0, freqs, te_loud, 250, 800)
        g30_lo = band_gain_db(Z_ref, Y30, freqs, te_loud, 250, 800)
        g30_hi = band_gain_db(Z_ref, Y30, freqs, te_loud, 2000, 4000)

        net30 = g0_full - g30_full
        net45 = g0_full - g45_full
        net90 = g0_full - g90_full
        net30_lo = g0_lo - g30_lo
        net30_hi = g0_hi - g30_hi

        print(f"{label:<48} | {g0_full:+6.1f}dB {g0_hi:+6.1f}dB | {net30:+5.1f}d {net45:+5.1f}d {net90:+5.1f}d | "
              f"{net30_lo:+5.1f}d {net30_hi:+5.1f}d | {rtf:4.2f}x")

        if label.startswith(("B0:", "B2a:", "B2b:", "B6:")):
            key = label.split(":")[0]
            saved_outputs[key] = (Y0, Y30, Y45)

    # 3. Semi-Synthetic Overlapping 2-Talker Test (0 dB Input SIR, 30 deg & 45 deg separation)
    # Mixes Segment A (target at 0 deg) + Segment B (uncorrelated clip 6s later, rotated +30/+45 deg)
    print("\n--- 3. Semi-Synthetic Simultaneous 2-Source Mix Test (0 dB Input SIR) ---")
    print("Note: Built by mixing two uncorrelated 6s halves of this clip, rotating interferer by +30/+45 deg.")
    half = Z_te.shape[1] // 2
    Z_A = Z_te[:, :half, :]
    Z_B_base = Z_te[:, half : 2 * half, :]
    # Normalize B to equal RMS as A (0 dB input SIR)
    scale_b = np.sqrt(np.mean(np.abs(Z_A[sp, :, 0]) ** 2) / (np.mean(np.abs(Z_B_base[sp, :, 0]) ** 2) + 1e-18))
    Z_B_base = Z_B_base * scale_b
    e_a = np.mean(np.abs(Z_A[sp, :, 0]) ** 2, axis=0)
    a_loud = e_a >= np.percentile(e_a, 50)

    for sep_ang in [30, 45]:
        # Rotate interferer B in space by sep_ang relative to target A
        rot = np.exp(-1j * 2.0 * np.pi * freqs[:, None] * np.array([0.0, tau_in(sep_ang), tau_arm(sep_ang), tau_arm(sep_ang) + tau_in(sep_ang)])[None, :])
        Z_B = Z_B_base * rot[:, None, :]
        Z_mix = Z_A + Z_B
        print(f"\n  [Simultaneous Overlap @ {sep_ang} deg separation, Input SIR = 0.0 dB]")
        print(f"  {'Method':<48} | {'Target Gain':>11} | {'Interf Gain':>11} | {'Output SIR':>10}")
        for label, fn, _ in methods:
            # For linear+mask methods, evaluate the SAME mask computed on the MIX applied to A and B separately
            # to measure true target preservation vs interferer attenuation under overlap!
            if label.startswith("B4:"):
                # Linear MVDR trained on interferer-like cov (mix cov minus target proxy -> here use Z_B cov as ideal noise cov upper bound)
                d4 = h4
                Y_t = apply_mvdr_reg(Z_B, Z_A, d4, diag_load=0.05)
                Y_i = apply_mvdr_reg(Z_B, Z_B, d4, diag_load=0.05)
            else:
                d1, d2 = h1, h2
                if label.startswith("B0:"):
                    M = mask_b0_raw_ipd(Z_mix[:, :, 0:2], Z_mix[:, :, 2:4], d1, d2)
                    Y_t = apply_das(Z_A[:, :, 0:2], d1) * M
                    Y_i = apply_das(Z_B[:, :, 0:2], d1) * M
                elif label.startswith("B1:"):
                    M = mask_b1_coh_weighted(Z_mix[:, :, 0:2], Z_mix[:, :, 2:4], d1, d2, coh1, coh2)
                    Y_t = apply_das(Z_A[:, :, 0:2], d1) * M
                    Y_i = apply_das(Z_B[:, :, 0:2], d1) * M
                elif label.startswith("B2a:"):
                    M = mask_b2a_broadband_from_mid(Z_mix[:, :, 0:2], Z_mix[:, :, 2:4], d1, d2, coh1, coh2, freqs)
                    Y_t = apply_das(Z_A[:, :, 0:2], d1) * M
                    Y_i = apply_das(Z_B[:, :, 0:2], d1) * M
                elif label.startswith("B2b:"):
                    M = mask_b2b_subband_hybrid(Z_mix[:, :, 0:2], Z_mix[:, :, 2:4], d1, d2, coh1, coh2, freqs)
                    Y_t = apply_das(Z_A[:, :, 0:2], d1) * M
                    Y_i = apply_das(Z_B[:, :, 0:2], d1) * M
                elif label.startswith("B3:"):
                    M = mask_b3_cosine_wiener(Z_mix[:, :, 0:2], Z_mix[:, :, 2:4], d1, d2, coh1, coh2, freqs)
                    Y_t = apply_das(Z_A[:, :, 0:2], d1) * M
                    Y_i = apply_das(Z_B[:, :, 0:2], d1) * M
                elif label.startswith("B5:"):
                    M = mask_b2b_subband_hybrid(Z_mix[:, :, 0:2], Z_mix[:, :, 2:4], d1, d2, coh1, coh2, freqs)
                    Y_t = apply_mvdr_reg(Z_B, Z_A, h4, diag_load=0.05) * M
                    Y_i = apply_mvdr_reg(Z_B, Z_B, h4, diag_load=0.05) * M
                elif label.startswith("B6:"):
                    M = mask_b6_competitive_llr(Z_mix[:, :, 0:2], Z_mix[:, :, 2:4], d1, d2, coh1, coh2, freqs, h1, h2, 0)
                    Y_t = apply_das(Z_A[:, :, 0:2], d1) * M
                    Y_i = apply_das(Z_B[:, :, 0:2], d1) * M

            gt = band_gain_db(Z_A[:, :, 0], Y_t, freqs, a_loud, 300, 4000)
            gi = band_gain_db(Z_B[:, :, 0], Y_i, freqs, a_loud, 300, 4000)
            sir = gt - gi
            print(f"  {label:<48} | {gt:+9.1f} dB | {gi:+9.1f} dB | {sir:+8.1f} dB")

    # 4. Write comparison WAV files for listening
    out_dir = os.path.join(args.clip_dir, "eval_outputs")
    os.makedirs(out_dir, exist_ok=True)
    write_wav_mono(os.path.join(out_dir, "raw_cam1_fl.wav"), istft_mono(Z_ref, fs), fs)
    for key, (Y0, Y30, Y45) in saved_outputs.items():
        write_wav_mono(os.path.join(out_dir, f"{key}_steer0_on_tv.wav"), istft_mono(Y0, fs), fs)
        write_wav_mono(os.path.join(out_dir, f"{key}_steer30_off_tv.wav"), istft_mono(Y30, fs), fs)
        write_wav_mono(os.path.join(out_dir, f"{key}_steer45_off_tv.wav"), istft_mono(Y45, fs), fs)
    print(f"\nSaved listenable WAV files to {out_dir}")


if __name__ == "__main__":
    main()
