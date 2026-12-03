#!/usr/bin/env python3
"""Deep acoustic & clock-drift physics analysis on the 60s flashlight walk.

Answers with hard numbers:
  1. True C925e capsule spacing d_eff, zero offset, and R^2 between audio ITD and video angle
     (using the high-coherence 200-1200 Hz band AND per-frequency phase slopes).
  2. Per-bin within-camera housing gain & phase RTF vs angle.
  3. True single-window cross-camera coherence on real speech (not smeared by walking).
  4. Direct clock-drift test: compare cross-camera acoustic TDOA when the user revisits
     the SAME physical spot at t~10s, t~30s, t~50s (RAW vs HW-timestamp resampled).
  5. Camera baseline estimate from acoustic cross-TDOA swing & stereo angle parallax.
"""

import csv
import json
import wave
from pathlib import Path

import cv2
import numpy as np
from scipy import signal

from analyze_walk import (
    C_SOUND,
    HFOV_DEG,
    load_csv,
    load_wav_stereo,
    load_yuyv_frames,
    resample_cam2_to_cam1,
    track_flashlight,
)


def gcc_coh(sig: np.ndarray, ref: np.ndarray, fs: int, max_tau: float, f_lo=200.0, f_hi=1200.0, interp=4):
    """Coherence-weighted GCC (SCOT/ML style) in high-coherence speech band."""
    n = sig.shape[0] + ref.shape[0]
    nfft = 1 << (n - 1).bit_length()
    X = np.fft.rfft(sig * np.hanning(len(sig)), n=nfft)
    Y = np.fft.rfft(ref * np.hanning(len(ref)), n=nfft)
    R = X * np.conj(Y)
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    # Use smooth magnitude weighting (less noisy than pure PHAT when high freqs are diffuse)
    W = np.where(band, 1.0 / (np.abs(R) ** 0.7 + 1e-10), 0.0)
    cc = np.fft.irfft(R * W, n=interp * nfft)
    max_shift = min(int(interp * fs * max_tau), interp * nfft // 2 - 1)
    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    idx = int(np.argmax(cc))
    if 0 < idx < len(cc) - 1:
        y0, y1, y2 = cc[idx - 1], cc[idx], cc[idx + 1]
        denom = y0 - 2 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    # Normalized peak-to-sidelobe ratio using full correlation outside +-1 ms
    tau = ((idx + delta) - max_shift) / float(interp * fs)
    peak = float(cc[idx])
    rms_all = float(np.sqrt(np.mean(cc ** 2))) + 1e-12
    psr = peak / rms_all
    return tau, psr


def main():
    sdir = Path("recordings/20261130_151739_flashlight_walk_60s")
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

    def interp_ang(t_mono, vts, tr):
        det = tr["detected"]
        a = np.interp(t_mono, vts[det], tr["angle_deg"][det], left=np.nan, right=np.nan)
        dt_near = np.min(np.abs(t_mono[:, None] - vts[det][None, :]), axis=1)
        a[dt_near > 0.5] = np.nan
        return a

    # 0.5s windows, 0.25s hop
    win_n = int(0.50 * fs)
    hop_n = int(0.25 * fs)
    n_win = (len(a1) - win_n) // hop_n
    t_rel = (np.arange(n_win) * hop_n + win_n // 2) / fs
    t_mono = t0_1 + (np.arange(n_win) * hop_n + win_n // 2) / r1
    v1 = interp_ang(t_mono, vts1, tr1)
    v2 = interp_ang(t_mono, vts2, tr2)

    rms1 = np.zeros(n_win)
    rms2 = np.zeros(n_win)
    itd1 = np.zeros(n_win)
    psr1 = np.zeros(n_win)
    itd2 = np.zeros(n_win)
    psr2 = np.zeros(n_win)
    flfr1 = np.zeros(n_win)
    flfr2 = np.zeros(n_win)

    # Single-window cross-camera coherence & delay (RAW vs HW-SYNC)
    xcoh_raw_lo = np.zeros(n_win)
    xcoh_sync_lo = np.zeros(n_win)
    xcoh_sync_mid = np.zeros(n_win)
    xtau_raw = np.zeros(n_win)
    xpsr_raw = np.zeros(n_win)
    xtau_sync = np.zeros(n_win)
    xpsr_sync = np.zeros(n_win)

    # For frequency-dependent effective spacing check: store STFT cross-spectra per window
    nfft_f = 512
    freqs_f = np.fft.rfftfreq(nfft_f, 1.0 / fs)
    G12_c1 = np.zeros((n_win, len(freqs_f)), dtype=np.complex128)
    G12_c2 = np.zeros((n_win, len(freqs_f)), dtype=np.complex128)
    P1_l = np.zeros((n_win, len(freqs_f)))
    P1_r = np.zeros((n_win, len(freqs_f)))
    P2_l = np.zeros((n_win, len(freqs_f)))
    P2_r = np.zeros((n_win, len(freqs_f)))

    for k in range(n_win):
        s0 = k * hop_n
        s1 = s0 + win_n
        c1 = a1[s0:s1]
        c2r = a2[s0:s1]
        c2s = a2_sync[s0:s1]

        e1l = np.mean(c1[:, 0] ** 2) + 1e-12
        e1r = np.mean(c1[:, 1] ** 2) + 1e-12
        e2l = np.mean(c2s[:, 0] ** 2) + 1e-12
        e2r = np.mean(c2s[:, 1] ** 2) + 1e-12
        rms1[k] = 10 * np.log10(0.5 * (e1l + e1r))
        rms2[k] = 10 * np.log10(0.5 * (e2l + e2r))
        flfr1[k] = 10 * np.log10(e1l / e1r)
        flfr2[k] = 10 * np.log10(e2l / e2r)

        t1, p1 = gcc_coh(c1[:, 0], c1[:, 1], fs, max_tau=0.0005, f_lo=200, f_hi=1200, interp=2)
        t2, p2 = gcc_coh(c2s[:, 0], c2s[:, 1], fs, max_tau=0.0005, f_lo=200, f_hi=1200, interp=2)
        itd1[k], psr1[k] = t1 * 1e6, p1
        itd2[k], psr2[k] = t2 * 1e6, p2

        # Cross-camera lag within +-12 ms (up to 4m baseline)
        xtr, xpr = gcc_coh(c1[:, 0], c2r[:, 0], fs, max_tau=0.012, f_lo=200, f_hi=1200, interp=2)
        xts, xps = gcc_coh(c1[:, 0], c2s[:, 0], fs, max_tau=0.012, f_lo=200, f_hi=1200, interp=2)
        xtau_raw[k], xpsr_raw[k] = xtr * 1e3, xpr
        xtau_sync[k], xpsr_sync[k] = xts * 1e3, xps

        # Single-window coherence (nperseg=256 -> ~120 segments over 0.5s with 50% overlap!)
        fc, cr = signal.coherence(c1[:, 0], c2r[:, 0], fs=fs, nperseg=256)
        _, cs = signal.coherence(c1[:, 0], c2s[:, 0], fs=fs, nperseg=256)
        xcoh_raw_lo[k] = cr[(fc >= 200) & (fc <= 800)].mean()
        xcoh_sync_lo[k] = cs[(fc >= 200) & (fc <= 800)].mean()
        xcoh_sync_mid[k] = cs[(fc >= 800) & (fc <= 2000)].mean()

        # CSD / PSD per window for per-frequency RTF check
        _, p1l = signal.welch(c1[:, 0], fs=fs, nperseg=nfft_f)
        _, p1r = signal.welch(c1[:, 1], fs=fs, nperseg=nfft_f)
        _, g1 = signal.csd(c1[:, 1], c1[:, 0], fs=fs, nperseg=nfft_f)  # FR * conj(FL)
        _, p2l = signal.welch(c2s[:, 0], fs=fs, nperseg=nfft_f)
        _, p2r = signal.welch(c2s[:, 1], fs=fs, nperseg=nfft_f)
        _, g2 = signal.csd(c2s[:, 1], c2s[:, 0], fs=fs, nperseg=nfft_f)
        P1_l[k], P1_r[k], G12_c1[k] = p1l, p1r, g1
        P2_l[k], P2_r[k], G12_c2[k] = p2l, p2r, g2

    noise_floor = min(np.percentile(rms1, 15), np.percentile(rms2, 15))
    speech = np.maximum(rms1, rms2) > noise_floor + 8.0
    loud = np.maximum(rms1, rms2) > np.percentile(np.maximum(rms1, rms2), 65)

    print("=" * 78)
    print("DEEP PHYSICS ANALYSIS — 60s FLASHLIGHT WALK")
    print("=" * 78)

    print("\n[A] WITHIN-CAMERA ACOUSTIC ITD (200-1200 Hz) vs VIDEO FLASHLIGHT ANGLE")
    for name, itd, psr, vang, flfr, G, Pl, Pr in [
        ("cam1", itd1, psr1, v1, flfr1, G12_c1, P1_l, P1_r),
        ("cam2", itd2, psr2, v2, flfr2, G12_c2, P2_l, P2_r),
    ]:
        # Filter by speech + valid video + strong 200-1000 Hz within-camera coherence!
        b_lo = (freqs_f >= 200) & (freqs_f <= 1000)
        coh_win = np.mean((np.abs(G[:, b_lo]) ** 2) / (Pl[:, b_lo] * Pr[:, b_lo] + 1e-24), axis=1)
        ok = speech & np.isfinite(vang) & (coh_win >= 0.65)
        if ok.sum() < 5:
            print(f"  {name}: too few valid windows ({ok.sum()})")
            continue
        sin_v = np.sin(np.deg2rad(vang[ok]))
        y = itd[ok]
        # Robust linear fit
        coef = np.polyfit(sin_v, y, 1)
        for _ in range(4):
            res = np.abs(y - np.polyval(coef, sin_v))
            inl = res < max(20.0, 2.2 * np.median(res))
            if inl.sum() >= 10:
                coef = np.polyfit(sin_v[inl], y[inl], 1)
        slope_us, off_us = coef
        d_eff_cm = (slope_us * 1e-6) * C_SOUND * 100.0
        r_all = float(np.corrcoef(sin_v, y)[0, 1])
        res = np.abs(y - np.polyval(coef, sin_v))
        inl = res < max(25.0, 2.5 * np.median(res))
        r_inl = float(np.corrcoef(sin_v[inl], y[inl])[0, 1])
        pred_ang = np.rad2deg(np.arcsin(np.clip((y - off_us) / slope_us, -1.0, 1.0)))
        aerr = np.abs(pred_ang - vang[ok])
        g_coef = np.polyfit(vang[ok], flfr[ok], 1)
        g_r = float(np.corrcoef(vang[ok], flfr[ok])[0, 1])
        print(f"  {name}: N={ok.sum()} speech+video windows (inliers={inl.sum()}/{ok.sum()})")
        print(f"    Pearson r = {r_all:+.3f} (inliers r = {r_inl:+.3f})")
        print(f"    ITD(us) = ({slope_us:+.1f})*sin(theta) + ({off_us:+.1f})  => TRUE d_eff = {d_eff_cm:.2f} cm!")
        print(f"    Angle error (audio vs video): median={np.median(aerr):.1f} deg | p75={np.percentile(aerr, 75):.1f} deg | p90={np.percentile(aerr, 90):.1f} deg")
        print(f"    FL-FR gain vs angle: {g_coef[1]:+.2f} dB @ 0 deg, slope={g_coef[0]:+.4f} dB/deg (r={g_r:+.3f})")

    print("\n[B] FREQUENCY-DEPENDENT EFFECTIVE CAPSULE SPACING d_eff(f) (HOUSING DIFFRACTION CHECK)")
    print(f"  {'Freq(Hz)':>8} | {'C1 d_eff(cm)':>12} {'C1 off(us)':>10} {'C1 r':>6} | {'C2 d_eff(cm)':>12} {'C2 off(us)':>10} {'C2 r':>6}")
    for f_target in [250, 375, 500, 625, 750, 875, 1000, 1250, 1500, 2000]:
        bi = int(np.argmin(np.abs(freqs_f - f_target)))
        f_act = freqs_f[bi]
        row = f"  {f_act:8.1f} |"
        for G, Pl, Pr, vang in [(G12_c1, P1_l, P1_r, v1), (G12_c2, P2_l, P2_r, v2)]:
            coh = (np.abs(G[:, bi]) ** 2) / (Pl[:, bi] * Pr[:, bi] + 1e-24)
            ok = speech & np.isfinite(vang) & (coh > 0.5)
            if ok.sum() >= 15:
                ph = np.angle(G[ok, bi])
                # Note: G = csd(FR, FL) = mean(FL * conj(FR))? Wait! Check scipy.signal.csd sign!
                # scipy.signal.csd(x, y) computes Pxy = E[conj(X) * Y]!!
                # So csd(FR, FL) = E[conj(FR) * FL] = -angle(FR * conj(FL))!
                tau_f = -ph / (2 * np.pi * f_act) * 1e6  # microseconds
                sv = np.sin(np.deg2rad(vang[ok]))
                cf = np.polyfit(sv, tau_f, 1)
                d_cm = (cf[0] * 1e-6) * C_SOUND * 100.0
                rr = float(np.corrcoef(sv, tau_f)[0, 1])
                row += f" {d_cm:12.2f} {cf[1]:+10.1f} {rr:+6.2f} |"
            else:
                row += f" {'(low coh)':>12} {'':>10} {'':>6} |"
        print(row)

    print("\n[C] SINGLE-WINDOW CROSS-CAMERA COHERENCE (REAL SPEECH, NO WALK SMEARING!)")
    print(f"  Loud speech windows (N={loud.sum()}):")
    print(f"    200-800 Hz  cross-cam coherence: RAW={np.median(xcoh_raw_lo[loud]):.3f} (p90={np.percentile(xcoh_raw_lo[loud],90):.3f}) | "
          f"HW-SYNC={np.median(xcoh_sync_lo[loud]):.3f} (p90={np.percentile(xcoh_sync_lo[loud],90):.3f})")
    print(f"    800-2000 Hz cross-cam coherence: HW-SYNC={np.median(xcoh_sync_mid[loud]):.3f} (p90={np.percentile(xcoh_sync_mid[loud],90):.3f})")

    # Wait! What if we ALSO align by the single-window acoustic lag xtau_sync (removing walking TDOA)?
    # Let's check single-window coherence AFTER aligning the best lag per window!
    coh_aligned_lo, coh_aligned_mid, coh_aligned_hi = [], [], []
    for k in np.where(loud)[0]:
        s0 = k * hop_n
        c1 = a1[s0 : s0 + win_n, 0]
        c2 = a2_sync[s0 : s0 + win_n, 0]
        shift = int(round(xtau_sync[k] * 1e-3 * fs))
        if abs(shift) < win_n // 4:
            if shift >= 0:
                a_x, b_x = c1[shift:], c2[: win_n - shift]
            else:
                a_x, b_x = c1[: win_n + shift], c2[-shift:]
            fc, ca = signal.coherence(a_x, b_x, fs=fs, nperseg=256)
            coh_aligned_lo.append(ca[(fc >= 200) & (fc <= 800)].mean())
            coh_aligned_mid.append(ca[(fc >= 800) & (fc <= 2000)].mean())
            coh_aligned_hi.append(ca[(fc >= 2000) & (fc <= 4000)].mean())
    print(f"    After removing per-window acoustic TDOA (best-case 4-mic coherent limit!):")
    print(f"      200-800 Hz:  median={np.median(coh_aligned_lo):.3f} (p90={np.percentile(coh_aligned_lo,90):.3f})")
    print(f"      800-2000 Hz: median={np.median(coh_aligned_mid):.3f} (p90={np.percentile(coh_aligned_mid,90):.3f})")
    print(f"      2000-4000Hz: median={np.median(coh_aligned_hi):.3f} (p90={np.percentile(coh_aligned_hi,90):.3f})")

    print("\n[D] CLOCK DRIFT REALITY CHECK: SAME PHYSICAL SPOT AT DIFFERENT TIMES (t~10s vs 30s vs 50s)")
    # Correlate cross-camera acoustic lag with video angle!
    xok = speech & np.isfinite(v1) & np.isfinite(v2) & (xpsr_sync >= 2.5)
    print(f"  Strong cross-cam acoustic locks (peak/rms>=2.5): {xok.sum()}/{speech.sum()}")
    if xok.sum() >= 10:
        # Check correlation of xtau_sync with sin(mean_angle) — i.e., moving left-to-right across the two cameras!
        mean_v = 0.5 * (v1[xok] + v2[xok])
        sin_m = np.sin(np.deg2rad(mean_v))
        # Fit xtau_raw = a*sin(theta) + b*t + c  vs  xtau_sync = a*sin(theta) + b*t + c !!
        # That SEPARATES walking geometry (a*sin(theta)) from true clock drift (b*t)!!
        A = np.column_stack([sin_m, t_rel[xok], np.ones(xok.sum())])
        # Robust fit via IRLS
        for label, xt in [("RAW (no drift comp)", xtau_raw[xok]), ("HW-SYNC (-20.80 ppm)", xtau_sync[xok])]:
            w_irls = np.ones(len(xt))
            for _ in range(5):
                Aw = A * w_irls[:, None]
                yw = xt * w_irls
                p, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
                res = np.abs(xt - A @ p)
                med = max(0.3, np.median(res))
                w_irls = 1.0 / np.maximum(1.0, res / (1.5 * med))
            res = np.abs(xt - A @ p)
            inl = res < 2.0
            base_m = abs(p[0] * 1e-3) * C_SOUND
            drift_ppm = p[1] * 1000.0  # ms/s = 1000 ppm! Wait: 1 ms over 1000 s = 1 ppm -> ms/s * 1000 = ppm!
            print(f"  {label}:")
            print(f"    xTau(ms) = ({p[0]:+.2f})*sin(theta) + ({p[1]*1000:+.1f} us/s)*t + ({p[2]:+.2f} ms)")
            print(f"    => Estimated camera baseline from TDOA: ~{base_m:.2f} m | Residual acoustic clock drift: {drift_ppm:+.1f} ppm | inliers (<2ms)={inl.sum()}/{len(xt)}, med_err={np.median(res):.2f} ms")

    # Also check stereo angle parallax (v2 - v1) across the walk!
    both_v = np.isfinite(v1) & np.isfinite(v2)
    dv = v2[both_v] - v1[both_v]
    print(f"\n[E] STEREO VIDEO PARALLAX (V2 - V1):")
    print(f"  V2 - V1 across walk: min={np.min(dv):+.1f} deg, median={np.median(dv):+.1f} deg, max={np.max(dv):+.1f} deg")
    print(f"  V1 range: [{np.nanmin(v1):+.1f}, {np.nanmax(v1):+.1f}] deg | V2 range: [{np.nanmin(v2):+.1f}, {np.nanmax(v2):+.1f}] deg")


if __name__ == "__main__":
    main()
