#!/usr/bin/env python3
"""
Bench directionality test for two Logitech C925e webcams spaced arms-reach apart
with live TV audio in the room.

Measures pro and con data across candidate algorithms using an honest train/test split:
  - First 5 s: calibrate TV Relative Transfer Function (RTF), cross-cam STO, and SRO.
  - Last 10 s: measure TV passband loss (0 deg) and TV rejection (30 deg, 45 deg, 90 deg)
    across frequency bands, plus quiet-frame noise penalty and AGC stability.
"""

import re
import subprocess
import threading
import time

import numpy as np
from scipy import signal

import sys
from pathlib import Path

_RPI_NODE_DIR = Path(__file__).resolve().parents[2] / "capture" / "rpi_node"
if str(_RPI_NODE_DIR) not in sys.path:
    sys.path.insert(0, str(_RPI_NODE_DIR))
from devices import require_dual_audio

FS = 32000
C_SOUND = 343.0
D_NOMINAL = 0.08   # Nominal C925e internal mic spacing (8 cm)
B_ARMS = 0.75      # Approximate arms-reach spacing between webcams (75 cm)
NFFT = 512         # 16 ms window at 32 kHz
HOP = 256          # 8 ms hop
AUDIO_DEVS = []


def record_dual(duration_s=15):
    """Capture simultaneous 32 kHz stereo audio from both webcams."""
    results = {}
    barrier = threading.Barrier(2)
    chunk_bytes = 1024 * 4

    def worker(name, dev):
        cmd = [
            "arecord", "-D", dev, "-f", "S16_LE",
            "-r", str(FS), "-c", "2", "-t", "raw", "-d", str(duration_s),
        ]
        barrier.wait()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        chunks, ts_list, cf_list = [], [], []
        nbytes = 0
        while True:
            buf = proc.stdout.read(chunk_bytes)
            if not buf:
                break
            ts_list.append(time.monotonic())
            nbytes += len(buf)
            cf_list.append(nbytes // 4)
            chunks.append(buf)
        err = proc.stderr.read().decode("utf-8", errors="replace")
        proc.wait()
        xruns = len(re.findall(r"overrun|underrun|xrun", err, re.IGNORECASE))
        raw = b"".join(chunks)
        arr = np.frombuffer(raw, dtype=np.int16)
        n_frames = len(arr) // 2
        st = arr[: n_frames * 2].reshape(-1, 2).astype(np.float64) / 32768.0
        ts = np.array(ts_list)
        cf = np.array(cf_list, dtype=np.float64)
        sel = slice(20, max(25, len(ts) - 20))
        rate, _ = np.polyfit(ts[sel] - ts[sel][0], cf[sel], 1)
        results[name] = {
            "stereo": st,
            "xruns": xruns,
            "rate": rate,
            "ppm": (rate - FS) / FS * 1e6,
        }

    threads = [threading.Thread(target=worker, args=(n, d)) for n, d in AUDIO_DEVS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def gcc_phat(x, y, max_tau=0.20, interp=4):
    """Return GCC-PHAT delay tau (s) where x(t) ~ y(t - tau) and peak-to-sidelobe ratio."""
    n = len(x) + len(y)
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(x, n=nfft)
    Y = np.fft.rfft(y, n=nfft)
    R = X * np.conj(Y)
    freqs = np.fft.rfftfreq(nfft, 1.0 / FS)
    band = (freqs >= 300.0) & (freqs <= 6000.0)
    Rp = np.zeros_like(R)
    Rp[band] = R[band] / np.maximum(np.abs(R[band]), 1e-12)
    cc = np.fft.irfft(Rp, n=interp * nfft)
    max_shift = min(int(interp * FS * max_tau), interp * nfft // 2)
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
    tau = ((idx + delta) - max_shift) / float(interp * FS)
    return tau, psr


def align_signals(s1, s2, sto_s, sro_ppm=0.0):
    """Shift and optionally resample s2 to align with s1 using STO (s) and SRO (ppm)."""
    n = min(len(s1), len(s2))
    t_idx = np.arange(n, dtype=np.float64)
    # s1[t] ~ s2[t - sto*FS] with rate scaling (1 - sro*1e-6)
    src_idx = (t_idx - sto_s * FS) * (1.0 - sro_ppm * 1e-6)
    valid = (src_idx >= 1) & (src_idx < len(s2) - 2)
    i0 = int(np.argmax(valid))
    i1 = len(valid) - int(np.argmax(valid[::-1]))
    s2_aligned = np.zeros((i1 - i0, s2.shape[1]), dtype=np.float64)
    for ch in range(s2.shape[1]):
        s2_aligned[:, ch] = np.interp(src_idx[i0:i1], np.arange(len(s2)), s2[:, ch])
    return s1[i0:i1], s2_aligned


def stft_multi(x):
    """Compute STFT of shape (F, T, C) for multi-channel audio (N, C)."""
    out = []
    for ch in range(x.shape[1]):
        f, _, Z = signal.stft(x[:, ch], fs=FS, nperseg=NFFT, noverlap=NFFT - HOP)
        out.append(Z)
    return f, np.stack(out, axis=-1)


def band_power_db(Z_ref, Z_out, freqs, frame_mask, lo, hi):
    """Return average power gain (dB) of Z_out relative to Z_ref in [lo, hi) Hz."""
    fb = (freqs >= lo) & (freqs < hi)
    p_ref = np.mean(np.abs(Z_ref[fb][:, frame_mask]) ** 2) + 1e-20
    p_out = np.mean(np.abs(Z_out[fb][:, frame_mask]) ** 2) + 1e-20
    return 10.0 * np.log10(p_out / p_ref)


def estimate_rtf(Z, frame_mask):
    """Estimate normalized Relative Transfer Function h(f) relative to ch 0 via cross-PSD."""
    # Z: (F, T, C)
    Zm = Z[:, frame_mask, :]
    ref = Zm[:, :, 0:1]
    csd = np.mean(Zm * np.conj(ref), axis=1)  # (F, C)
    psd0 = np.maximum(np.real(csd[:, 0:1]), 1e-18)
    h = csd / psd0
    h[:, 0] = 1.0 + 0j
    return h


def shift_rtf(h, freqs, delays_s):
    """Rotate calibrated RTF h (F, C) by per-channel delay shift delays_s (C,)."""
    phase = np.exp(-1j * 2.0 * np.pi * freqs[:, None] * np.asarray(delays_s)[None, :])
    return h * phase


def apply_das(Z, d_vec):
    """Apply normalized Delay-and-Sum / matched-filter beamformer."""
    # d_vec: (F, C)
    denom = np.sum(np.abs(d_vec) ** 2, axis=1, keepdims=True) + 1e-12
    w = d_vec / denom  # (F, C), w^H d = 1
    return np.einsum("fc,ftc->ft", np.conj(w), Z)


def apply_mvdr_reg(Z_train, Z_test, d_target, diag_load=0.05):
    """Regularized MVDR/LCMV beamformer trained on Z_train covariance, applied to Z_test."""
    F, _, C = Z_test.shape
    Y = np.zeros((F, Z_test.shape[1]), dtype=np.complex128)
    for fi in range(F):
        X = Z_train[fi]  # (T_tr, C)
        R = (X.T.conj() @ X) / max(X.shape[0], 1)
        tr = np.real(np.trace(R)) / C + 1e-12
        R_reg = R + diag_load * tr * np.eye(C)
        d = d_target[fi]
        try:
            Rinv_d = np.linalg.solve(R_reg, d)
            w = Rinv_d / (np.vdot(d, Rinv_d) + 1e-12)
        except np.linalg.LinAlgError:
            w = d / (np.vdot(d, d) + 1e-12)
        Y[fi] = np.conj(w) @ Z_test[fi].T
    return Y


def ipd_soft_mask(Z2, d2, freqs, sigma_rad=0.45, floor=0.08):
    """
    Compute vision-guided IPD soft time-frequency mask from a 2-mic stereo pair.
    Compares measured phase difference angle(Z_R * conj(Z_L)) against target RTF phase.
    Smooths mask over 3 time frames to reduce musical noise.
    """
    # Normalize channel gain using |d2| before phase comparison
    g = np.abs(d2[:, 1]) + 1e-6
    cross = Z2[:, :, 1] * np.conj(Z2[:, :, 0])
    target_phase = np.angle(d2[:, 1])[:, None]
    meas_phase = np.angle(cross)
    # Circular phase error in [-pi, pi]
    err = np.angle(np.exp(1j * (meas_phase - target_phase)))
    # Also check amplitude ratio consistency softly (optional; kept pure phase here)
    M = np.exp(-0.5 * (err / sigma_rad) ** 2)
    # Slight temporal smoothing (causal 3-frame EMA)
    M_s = np.empty_like(M)
    M_s[:, 0] = M[:, 0]
    alpha = 0.55
    for t in range(1, M.shape[1]):
        M_s[:, t] = alpha * M[:, t] + (1.0 - alpha) * M_s[:, t - 1]
    return np.clip(M_s, floor, 1.0)


def main():
    global AUDIO_DEVS
    AUDIO_DEVS = require_dual_audio(prefix="Cam")
    print("=" * 74)
    print("TV BENCH DIRECTIONALITY TEST (ARMS-REACH DUAL C925e)")
    print("=" * 74)
    print(f"Auto-detected audio: {AUDIO_DEVS}")
    dur = 15
    print(f"Recording {dur}s simultaneous 32 kHz stereo from both C925e webcams...")
    res = record_dual(dur)
    s1_raw = res["Cam1"]["stereo"]
    s2_raw = res["Cam2"]["stereo"]
    rel_ppm = res["Cam1"]["ppm"] - res["Cam2"]["ppm"]
    print(f"Capture complete. Xruns: Cam1={res['Cam1']['xruns']}, Cam2={res['Cam2']['xruns']} | "
          f"HW clock SRO: {rel_ppm:+.1f} ppm")

    # 1. Basic acoustic picture (arms-reach geometry)
    print("\n--- 1. Raw Room Acoustic Picture ---")
    for name, s in [("Cam1", s1_raw), ("Cam2", s2_raw)]:
        fl, fr = s[:, 0], s[:, 1]
        rms_l = 20 * np.log10(np.sqrt(np.mean(fl**2)) + 1e-12)
        rms_r = 20 * np.log10(np.sqrt(np.mean(fr**2)) + 1e-12)
        tau, psr = gcc_phat(fl, fr, max_tau=0.001, interp=8)
        f_c, Cxy = signal.coherence(fl, fr, fs=FS, nperseg=1024)
        # Check FL/FR gain ratio in loud vs quiet 0.5s blocks (AGC check)
        blk = FS // 2
        nb = len(fl) // blk
        el = np.array([np.mean(fl[i * blk : (i + 1) * blk] ** 2) for i in range(nb)])
        er = np.array([np.mean(fr[i * blk : (i + 1) * blk] ** 2) for i in range(nb)])
        ord_i = np.argsort(el)
        ratio_loud = 10 * np.log10(np.mean(el[ord_i[-5:]]) / (np.mean(er[ord_i[-5:]]) + 1e-15))
        ratio_quiet = 10 * np.log10(np.mean(el[ord_i[:5]]) / (np.mean(er[ord_i[:5]]) + 1e-15))
        snr_est = 10 * np.log10(np.mean(el[ord_i[-5:]]) / (np.mean(el[ord_i[:5]]) + 1e-15))
        print(f"  [{name}] RMS FL={rms_l:.1f} dBFS, FR={rms_r:.1f} dBFS (FL-FR: loud={ratio_loud:+.1f} dB, quiet={ratio_quiet:+.1f} dB)")
        print(f"         Dynamic range (top25% vs bot25%): {snr_est:.1f} dB | "
              f"Within-cam ITD={tau*1e6:+.1f} us (PSR={psr:.1f})")
        c_lo = float(np.mean(Cxy[(f_c >= 250) & (f_c < 800)]))
        c_md = float(np.mean(Cxy[(f_c >= 800) & (f_c < 2000)]))
        c_hi = float(np.mean(Cxy[(f_c >= 2000) & (f_c < 4000)]))
        print(f"         Within-cam coherence |gamma|^2: 250-800Hz={c_lo:.3f}, 0.8-2kHz={c_md:.3f}, 2-4kHz={c_hi:.3f}")

    # Inter-camera ILD, STO, acoustic SRO, and cross-cam coherence
    ild_db = 10 * np.log10((np.mean(s1_raw[:, 0] ** 2) + 1e-15) / (np.mean(s2_raw[:, 0] ** 2) + 1e-15))
    print(f"  [Cam1 vs Cam2] Inter-camera ILD (Cam1 - Cam2): {ild_db:+.1f} dB")

    # Estimate STO from first 5 seconds ONLY (honest calibration split)
    n_cal = 5 * FS
    sto_cal, psr_sto = gcc_phat(s1_raw[:n_cal, 0], s2_raw[:n_cal, 0], max_tau=0.25, interp=4)
    print(f"  [Cal 0..5s] Cross-camera STO={sto_cal*1000:+.2f} ms (PSR={psr_sto:.1f})")

    # Check cross-camera drift across 2.5s windows for diagnostics
    win = int(2.5 * FS)
    w_t, w_lag = [], []
    for st_i in range(0, min(len(s1_raw), len(s2_raw)) - win, win):
        t_i, p_i = gcc_phat(s1_raw[st_i : st_i + win, 0], s2_raw[st_i : st_i + win, 0], max_tau=0.25, interp=4)
        if p_i > 5.0 and abs(t_i - sto_cal) < 0.005:
            w_t.append((st_i + win / 2) / FS)
            w_lag.append(t_i * 1e6)
    sro_acoust = 0.0
    if len(w_t) >= 3:
        sro_acoust, _ = np.polyfit(w_t, w_lag, 1)
        print(f"  [Acoustic drift check] Cross-cam SRO={sro_acoust:+.2f} ppm across {len(w_t)} windows")
    else:
        print(f"  [Acoustic drift check] Too few strong cross-cam windows ({len(w_t)}); using HW SRO={rel_ppm:+.1f} ppm")
        sro_acoust = rel_ppm

    # Align streams two ways: (A) STO only (no SRO comp), (B) STO + HW SRO comp
    s1_a, s2_a_nosro = align_signals(s1_raw, s2_raw, sto_cal, sro_ppm=0.0)
    s1_b, s2_b_sro = align_signals(s1_raw, s2_raw, sto_cal, sro_ppm=rel_ppm)

    # Measure cross-camera coherence after alignment
    f_x, C12 = signal.coherence(s1_b[:, 0], s2_b_sro[:, 0], fs=FS, nperseg=1024)
    print("  [Cross-cam Coherence after STO+SRO align] "
          f"250-800Hz={np.mean(C12[(f_x>=250)&(f_x<800)]):.3f}, "
          f"0.8-2kHz={np.mean(C12[(f_x>=800)&(f_x<2000)]):.3f}, "
          f"2-4kHz={np.mean(C12[(f_x>=2000)&(f_x<4000)]):.3f}")

    # STFT on aligned 4-ch signals: split 0..5s (train/cal) vs 5..end (held-out test)
    X4_sro = np.hstack([s1_b, s2_b_sro])
    X4_nosro = np.hstack([s1_a, s2_a_nosro])
    freqs, Z4 = stft_multi(X4_sro)
    _, Z4_nosro = stft_multi(X4_nosro)

    t_split = int(5.0 * FS / HOP)
    Z_tr = Z4[:, :t_split, :]
    Z_te = Z4[:, t_split:, :]
    Z_te_nosro = Z4_nosro[:, t_split:, :]

    # Active TV speech frames vs quietest room frames in train & test
    sp_band = (freqs >= 300.0) & (freqs <= 4000.0)
    e_tr = np.mean(np.abs(Z_tr[sp_band, :, 0]) ** 2, axis=0)
    e_te = np.mean(np.abs(Z_te[sp_band, :, 0]) ** 2, axis=0)
    tr_loud = e_tr >= np.percentile(e_tr, 60)
    te_loud = e_te >= np.percentile(e_te, 60)
    te_quiet = e_te <= np.percentile(e_te, 20)

    # Calibrate TV RTFs from first 5s loud frames
    h_c1 = estimate_rtf(Z_tr[:, :, 0:2], tr_loud)
    h_c2 = estimate_rtf(Z_tr[:, :, 2:4], tr_loud)
    h_4 = estimate_rtf(Z_tr, tr_loud)

    Z_ref = Z_te[:, :, 0]  # Reference: raw Cam1 FL

    # Evaluate steering shifts away from TV direction:
    # 0 deg (on-TV), 30 deg (home demo 2m@4m), 45 deg, 90 deg
    angles = [0, 30, 45, 90]

    print("\n--- 2. Head-to-Head Algorithm Test on Held-Out 10s TV Audio ---")
    print("Metric: Gain relative to raw Cam1 FL (dB) on active TV frames (300-4000 Hz).")
    print("        0 deg should stay near 0 dB; 30/45/90 deg should be strongly NEGATIVE (rejection!).")
    print("        'Noise@30' = gain on quietest 20% frames when steered 30 deg off TV (negative is better).")

    def eval_method(title, compute_fn):
        print(f"\n[{title}]")
        print("  Steer | Full(0.3-4k) | 250-800Hz | 0.8-2kHz | 2-4kHz | 4-7kHz | QuietFloor")
        for ang in angles:
            Y = compute_fn(ang)
            g_full = band_power_db(Z_ref, Y, freqs, te_loud, 300, 4000)
            g_lo = band_power_db(Z_ref, Y, freqs, te_loud, 250, 800)
            g_md = band_power_db(Z_ref, Y, freqs, te_loud, 800, 2000)
            g_hi = band_power_db(Z_ref, Y, freqs, te_loud, 2000, 4000)
            g_vh = band_power_db(Z_ref, Y, freqs, te_loud, 4000, 7000)
            g_q = band_power_db(Z_ref, Y, freqs, te_quiet, 300, 4000)
            print(f"  {ang:3d} deg | {g_full:+10.1f} dB | {g_lo:+7.1f} dB | {g_md:+6.1f} dB | "
                  f"{g_hi:+4.1f} dB | {g_vh:+4.1f} dB | {g_q:+8.1f} dB")

    def tau_in(ang):
        return (D_NOMINAL / C_SOUND) * np.sin(np.radians(ang))

    def tau_arm(ang):
        return (B_ARMS / C_SOUND) * np.sin(np.radians(ang))

    # Method 1: 2-mic DAS on Cam1
    eval_method(
        "M1: Single-C925e 2-Mic Delay-and-Sum (Calibrated RTF)",
        lambda ang: apply_das(Z_te[:, :, 0:2], shift_rtf(h_c1, freqs, [0.0, tau_in(ang)])),
    )

    # Method 2: 2-mic Regularized MVDR/LCMV (noise+TV cov from train -> nulls TV when steered away!)
    eval_method(
        "M2: Single-C925e 2-Mic Regularized MVDR (diag_load=0.05)",
        lambda ang: apply_mvdr_reg(Z_tr[:, :, 0:2], Z_te[:, :, 0:2],
                                   shift_rtf(h_c1, freqs, [0.0, tau_in(ang)]), diag_load=0.05),
    )

    # Method 3: Single-C925e Vision-Guided IPD Soft T-F Mask (Path A1, 1 cam)
    def m3_fn(ang):
        d1 = shift_rtf(h_c1, freqs, [0.0, tau_in(ang)])
        y1 = apply_das(Z_te[:, :, 0:2], d1)
        mask1 = ipd_soft_mask(Z_te[:, :, 0:2], d1, freqs, sigma_rad=0.45, floor=0.08)
        return y1 * mask1

    eval_method("M3: Single-C925e DAS + Vision-Guided IPD Soft Mask (Path A1 - 1 Cam)", m3_fn)

    # Method 4: Dual-Webcam Intersected Spatial T-F Mask (Path A1 full - DRIFT IMMUNE!)
    # Notice: uses Z_te_nosro (NO clock drift compensation needed between webcams!)
    def m4_fn(ang):
        d1 = shift_rtf(h_c1, freqs, [0.0, tau_in(ang)])
        d2 = shift_rtf(h_c2, freqs, [0.0, tau_in(ang)])
        y1 = apply_das(Z_te_nosro[:, :, 0:2], d1)
        m1 = ipd_soft_mask(Z_te_nosro[:, :, 0:2], d1, freqs, sigma_rad=0.45, floor=0.08)
        m2 = ipd_soft_mask(Z_te_nosro[:, :, 2:4], d2, freqs, sigma_rad=0.45, floor=0.08)
        m_both = np.clip(m1 * m2, 0.08, 1.0)
        return y1 * m_both

    eval_method("M4: Dual-C925e Intersected IPD Mask (Path A1 Full - Drift-Immune, No SRO Comp)", m4_fn)

    # Method 5A: 4-Mic Coherent Regularized MVDR across BOTH webcams (STO + HW SRO comp, Path A2)
    def m5a_fn(ang):
        dt_in = tau_in(ang)
        dt_arm = tau_arm(ang)
        d4 = shift_rtf(h_4, freqs, [0.0, dt_in, dt_arm, dt_arm + dt_in])
        return apply_mvdr_reg(Z_tr, Z_te, d4, diag_load=0.05)

    eval_method("M5A: 4-Mic Coherent MVDR Across Both Cams (STO + HW SRO Comp, Path A2)", m5a_fn)

    # Method 5B: 4-Mic Coherent MVDR + Intersected IPD Mask (STO + HW SRO comp)
    def m5b_fn(ang):
        dt_in = tau_in(ang)
        dt_arm = tau_arm(ang)
        d4 = shift_rtf(h_4, freqs, [0.0, dt_in, dt_arm, dt_arm + dt_in])
        y4 = apply_mvdr_reg(Z_tr, Z_te, d4, diag_load=0.05)
        d1 = shift_rtf(h_c1, freqs, [0.0, dt_in])
        d2 = shift_rtf(h_c2, freqs, [0.0, dt_in])
        m1 = ipd_soft_mask(Z_te[:, :, 0:2], d1, freqs, sigma_rad=0.45, floor=0.08)
        m2 = ipd_soft_mask(Z_te[:, :, 2:4], d2, freqs, sigma_rad=0.45, floor=0.08)
        return y4 * np.clip(m1 * m2, 0.08, 1.0)

    eval_method("M5B: 4-Mic Coherent MVDR + Dual-Cam IPD Mask (Path A1+A2 Hybrid)", m5b_fn)

    print("\nBENCH TEST COMPLETE.")


if __name__ == "__main__":
    main()
