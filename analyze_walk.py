#!/usr/bin/env python3
"""Deep physics and synchronization diagnostic for a recorded BetterMic session.

Checks:
  1. Video flashlight tracking (160x90 YUYV @ 5 fps) and contact sheet visualization.
  2. Within-camera acoustic ITD (GCC-PHAT) vs video flashlight angle (sign, effective d, R^2, error).
  3. Within-camera FL/FR gain mismatch vs angle (static offset vs housing shadowing).
  4. Inter-camera ILD (Cam1 vs Cam2 loudness) vs walk trajectory.
  5. Within-camera and cross-camera magnitude-squared coherence on real human speech.
  6. Inter-camera clock drift (-20.8 ppm) measured acoustically vs HW timestamps over 60 s.
"""

import argparse
import csv
import json
import os
import wave
from pathlib import Path

import cv2
import numpy as np
from scipy import signal

C_SOUND = 343.0
HFOV_DEG = 70.42  # Logitech C925e 16:9 horizontal FOV


def load_wav_stereo(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as w:
        fs = w.getframerate()
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, nch).astype(np.float64) / 32768.0
    return fs, arr


def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_yuyv_frames(path: Path, width: int, height: int) -> np.ndarray:
    """Return uint8 array of shape (N, height, width, 2) YUYV."""
    raw = np.fromfile(path, dtype=np.uint8)
    frame_bytes = width * height * 2
    n_frames = len(raw) // frame_bytes
    return raw[: n_frames * frame_bytes].reshape(n_frames, height, width, 2)


def track_flashlight(yuyv_frames: np.ndarray, width: int, height: int):
    """Track brightest localized hotspot per frame in Y channel.

    Returns dict with arrays: u, v, angle_deg, peak_y, bg_y, snr_y, detected, blob_area.
    """
    n = yuyv_frames.shape[0]
    fx = (width / 2.0) / np.tan(np.deg2rad(HFOV_DEG / 2.0))
    cx = (width - 1) / 2.0

    # Background median across time suppresses static room lights/windows!
    Y_all = yuyv_frames[:, :, :, 0].astype(np.float32)
    bg_median = np.median(Y_all, axis=0)

    u = np.full(n, np.nan)
    v = np.full(n, np.nan)
    ang = np.full(n, np.nan)
    peak_y = np.zeros(n)
    peak_diff = np.zeros(n)
    bg_mean = np.zeros(n)
    area = np.zeros(n)
    detected = np.zeros(n, dtype=bool)

    for i in range(n):
        Y = Y_all[i]
        bg_mean[i] = float(np.mean(Y))
        # Difference from temporal median isolates the MOVING flashlight cleanly!
        diff = np.clip(Y - bg_median, 0.0, 255.0)
        # Mild 3x3 Gaussian blur to suppress single-pixel sensor noise
        diff_s = cv2.GaussianBlur(diff, (3, 3), 0)
        Y_s = cv2.GaussianBlur(Y, (3, 3), 0)

        p_diff = float(diff_s.max())
        p_raw = float(Y_s.max())
        peak_diff[i] = p_diff
        peak_y[i] = p_raw

        # Prefer moving-bright spot (diff_s) so static bright doorways/lights never hijack tracking
        score = diff_s
        p_val = p_diff
        thresh_min = 28.0

        if p_val >= thresh_min:
            # Connected component around global maximum, thresholded at 60% of peak
            thr = max(thresh_min, 0.60 * p_val)
            mask = (score >= thr).astype(np.uint8)
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            max_idx = np.unravel_index(int(np.argmax(score)), score.shape)
            lbl = labels[max_idx]
            if lbl > 0:
                comp = (labels == lbl)
                w_pix = score * comp
                ys, xs = np.nonzero(comp)
                ws = w_pix[ys, xs]
                cx_f = float(np.sum(xs * ws) / np.sum(ws))
                cy_f = float(np.sum(ys * ws) / np.sum(ws))
                u[i] = cx_f
                v[i] = cy_f
                # Positive angle = right of camera optical center (+u)
                ang[i] = float(np.rad2deg(np.arctan2(cx_f - cx, fx)))
                area[i] = float(len(xs))
                detected[i] = True

    return {
        "u": u,
        "v": v,
        "angle_deg": ang,
        "peak_y": peak_y,
        "peak_diff": peak_diff,
        "bg_mean": bg_mean,
        "area": area,
        "detected": detected,
        "bg_median": bg_median,
    }


def gcc_phat(sig: np.ndarray, refsig: np.ndarray, fs: int, max_tau: float, interp: int = 8,
             f_lo: float = 300.0, f_hi: float = 3000.0):
    """Band-limited GCC-PHAT delay tau (seconds) where positive tau means `sig` lags `refsig`
    (i.e. sig(t) ~ refsig(t - tau), or equivalently refsig leads sig by tau).
    Wait: check sign explicitly:
      SIG * conj(REFSIG) = |X|^2 exp(-j 2 pi f tau) when sig(t) = refsig(t - tau).
      Wait: in numpy irfft, R(k) = exp(-j 2 pi k tau fs / N) peaks at +lag = +tau * fs!
      So if sig = FL and refsig = FR, positive tau means FL lags FR (FR leads FL = sound from RIGHT!).
    """
    n = sig.shape[0] + refsig.shape[0]
    nfft = 1 << (n - 1).bit_length()
    SIG = np.fft.rfft(sig, n=nfft)
    REFSIG = np.fft.rfft(refsig, n=nfft)
    R = SIG * np.conj(REFSIG)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    R = np.where(band, R / (np.abs(R) + 1e-12), 0.0)
    cc = np.fft.irfft(R, n=interp * nfft)
    max_shift = min(int(interp * fs * max_tau), interp * nfft // 2 - 1)
    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    idx = int(np.argmax(cc))
    # Parabolic interpolation around peak
    if 0 < idx < len(cc) - 1:
        y0, y1, y2 = cc[idx - 1], cc[idx], cc[idx + 1]
        denom = (y0 - 2 * y1 + y2)
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
    else:
        delta = 0.0
    shift = (idx + delta) - max_shift
    tau = shift / float(interp * fs)
    peak = float(cc[idx])
    med = float(np.median(np.abs(cc))) + 1e-12
    psr = peak / med
    return tau, psr


def build_contact_sheet(y1, y2, tr1, tr2, ts1, ts2, t_start, out_path: Path):
    """Render 12 paired frames (Cam1 left, Cam2 right) across the 60s walk."""
    n_rows = 6
    n_cols = 2  # 2 pairs per row -> 12 time slices
    n_slices = n_rows * n_cols
    dur = min(ts1[-1], ts2[-1]) - t_start
    target_times = np.linspace(2.0, max(3.0, dur - 2.0), n_slices)

    scale = 2
    fw, fh = y1.shape[2] * scale, y1.shape[1] * scale
    pad = 6
    pair_w = fw * 2 + pad
    cell_h = fh + 24
    canvas = np.zeros((n_rows * cell_h + pad, n_cols * (pair_w + pad) + pad, 3), dtype=np.uint8)

    for k, dt in enumerate(target_times):
        t_abs = t_start + dt
        i1 = int(np.argmin(np.abs(ts1 - t_abs)))
        i2 = int(np.argmin(np.abs(ts2 - t_abs)))

        bgr1 = cv2.cvtColor(y1[i1], cv2.COLOR_YUV2BGR_YUY2)
        bgr2 = cv2.cvtColor(y2[i2], cv2.COLOR_YUV2BGR_YUY2)
        # Boost visibility slightly for human inspection while keeping hotspot obvious
        bgr1_s = cv2.resize(np.clip(bgr1.astype(np.float32) * 1.8, 0, 255).astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST)
        bgr2_s = cv2.resize(np.clip(bgr2.astype(np.float32) * 1.8, 0, 255).astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST)

        if tr1["detected"][i1]:
            cx, cy = int(round(tr1["u"][i1] * scale)), int(round(tr1["v"][i1] * scale))
            cv2.drawMarker(bgr1_s, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        if tr2["detected"][i2]:
            cx, cy = int(round(tr2["u"][i2] * scale)), int(round(tr2["v"][i2] * scale))
            cv2.drawMarker(bgr2_s, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)

        r = k // n_cols
        c = k % n_cols
        x0 = pad + c * (pair_w + pad)
        y0 = pad + r * cell_h

        a1 = f"{tr1['angle_deg'][i1]:+.1f}d" if tr1["detected"][i1] else "none"
        a2 = f"{tr2['angle_deg'][i2]:+.1f}d" if tr2["detected"][i2] else "none"
        hdr = f"t={dt:4.1f}s | C1:{a1} (Y={tr1['peak_y'][i1]:.0f}) | C2:{a2} (Y={tr2['peak_y'][i2]:.0f})"
        cv2.putText(canvas, hdr, (x0 + 2, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1, cv2.LINE_AA)
        canvas[y0 + 22 : y0 + 22 + fh, x0 : x0 + fw] = bgr1_s
        canvas[y0 + 22 : y0 + 22 + fh, x0 + fw + pad : x0 + 2 * fw + pad] = bgr2_s

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def resample_cam2_to_cam1(a1: np.ndarray, a2: np.ndarray, t0_1: float, rate_1: float,
                           t0_2: float, rate_2: float) -> np.ndarray:
    """Align Cam2 onto Cam1's exact sample timeline using HW monotonic timestamps (STO + SRO)."""
    n1 = len(a1)
    # Sample k of cam1 occurred at t = t0_1 + k / rate_1.
    # At that exact monotonic time t, cam2 sample index is (t - t0_2) * rate_2.
    k1 = np.arange(n1, dtype=np.float64)
    idx2 = ((t0_1 - t0_2) + k1 / rate_1) * rate_2
    # Linear / cubic interpolation (for audio bandwidth up to 8 kHz @ 32 kHz, windowed sinc or cubic is best)
    # Let's use fast vectorized Catmull-Rom cubic interpolation for sub-sample phase accuracy!
    i0 = np.floor(idx2).astype(np.int64)
    f = idx2 - i0
    valid = (i0 >= 1) & (i0 < len(a2) - 2)
    i0c = np.clip(i0, 1, len(a2) - 3)
    out = np.zeros_like(a1)
    for ch in range(2):
        y_m1 = a2[i0c - 1, ch]
        y_0 = a2[i0c, ch]
        y_p1 = a2[i0c + 1, ch]
        y_p2 = a2[i0c + 2, ch]
        # Cubic Hermite / Catmull-Rom
        a = -0.5 * y_m1 + 1.5 * y_0 - 1.5 * y_p1 + 0.5 * y_p2
        b = y_m1 - 2.5 * y_0 + 2.0 * y_p1 - 0.5 * y_p2
        c = -0.5 * y_m1 + 0.5 * y_p1
        d = y_0
        val = ((a * f + b) * f + c) * f + d
        out[:, ch] = np.where(valid, val, 0.0)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session_dir", type=str)
    parser.add_argument("--contact-sheet", type=str, default="")
    args = parser.parse_args()

    sdir = Path(args.session_dir)
    meta = json.loads((sdir / "meta.json").read_text())
    w = meta["video_width"]
    h = meta["video_height"]

    fs1, a1 = load_wav_stereo(sdir / "cam1.wav")
    fs2, a2 = load_wav_stereo(sdir / "cam2.wav")
    assert fs1 == fs2 == 32000
    fs = fs1

    y1 = load_yuyv_frames(sdir / "cam1_video.yuyv", w, h)
    y2 = load_yuyv_frames(sdir / "cam2_video.yuyv", w, h)
    vts1 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam1_video_ts.csv")])
    vts2 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam2_video_ts.csv")])

    t0_1 = meta["cameras"]["cam1"]["est_t0_mono_s"]
    r1 = meta["cameras"]["cam1"]["meas_rate_hz"]
    t0_2 = meta["cameras"]["cam2"]["est_t0_mono_s"]
    r2 = meta["cameras"]["cam2"]["meas_rate_hz"]

    print("=" * 78)
    print(f"SESSION PHYSICS & SYNC DIAGNOSTIC: {sdir.name}")
    print("=" * 78)

    # 1. Video flashlight tracking
    tr1 = track_flashlight(y1, w, h)
    tr2 = track_flashlight(y2, w, h)
    print(f"\n[1] VIDEO FLASHLIGHT TRACKING ({w}x{h} YUYV @ 5 fps, hFOV={HFOV_DEG} deg)")
    for name, tr, vts in [("cam1", tr1, vts1), ("cam2", tr2, vts2)]:
        det = tr["detected"]
        angs = tr["angle_deg"][det]
        print(
            f"  {name}: detected {det.sum()}/{len(det)} frames ({100*det.mean():.1f}%) | "
            f"angle range [{np.min(angs):+.1f}, {np.max(angs):+.1f}] deg (span {np.ptp(angs):.1f} deg) | "
            f"median peakY={np.median(tr['peak_y']):.1f} bgY={np.median(tr['bg_mean']):.1f} "
            f"med_area={np.median(tr['area'][det]):.1f} px"
        )

    if args.contact_sheet:
        build_contact_sheet(y1, y2, tr1, tr2, vts1, vts2, t0_1, Path(args.contact_sheet))
        print(f"  Saved contact sheet -> {args.contact_sheet}")

    # Interpolate video angles onto arbitrary monotonic timestamps
    def interp_angle(t_mono, vts, tr):
        det = tr["detected"]
        if det.sum() < 2:
            return np.full_like(t_mono, np.nan)
        a = np.interp(t_mono, vts[det], tr["angle_deg"][det], left=np.nan, right=np.nan)
        # Mask gaps > 1.0 s from nearest detected frame
        dt_near = np.min(np.abs(t_mono[:, None] - vts[det][None, :]), axis=1)
        a[dt_near > 0.6] = np.nan
        return a

    # 2. Align cam2 to cam1 using HW timestamps
    a2_sync = resample_cam2_to_cam1(a1, a2, t0_1, r1, t0_2, r2)

    # 3. Windowed acoustic analysis across the 60s walk (0.25s hop, 0.50s window)
    win_s = 0.50
    hop_s = 0.25
    win_n = int(win_s * fs)
    hop_n = int(hop_s * fs)
    n_win = (len(a1) - win_n) // hop_n

    t_rel = np.zeros(n_win)
    t_mono = np.zeros(n_win)
    rms1_db = np.zeros(n_win)
    rms2_db = np.zeros(n_win)
    fl_fr_db1 = np.zeros(n_win)
    fl_fr_db2 = np.zeros(n_win)
    itd1_us = np.zeros(n_win)
    psr1 = np.zeros(n_win)
    itd2_us = np.zeros(n_win)
    psr2 = np.zeros(n_win)
    xtau_raw_ms = np.zeros(n_win)
    xpsr_raw = np.zeros(n_win)
    xtau_sync_ms = np.zeros(n_win)
    xpsr_sync = np.zeros(n_win)

    for k in range(n_win):
        s0 = k * hop_n
        s1 = s0 + win_n
        tc = s0 + win_n // 2
        t_rel[k] = tc / fs
        t_mono[k] = t0_1 + tc / r1

        c1 = a1[s0:s1]
        c2_r = a2[s0:s1]
        c2_s = a2_sync[s0:s1]

        e1_l = np.mean(c1[:, 0] ** 2) + 1e-12
        e1_r = np.mean(c1[:, 1] ** 2) + 1e-12
        e2_l = np.mean(c2_s[:, 0] ** 2) + 1e-12
        e2_r = np.mean(c2_s[:, 1] ** 2) + 1e-12

        rms1_db[k] = 10 * np.log10(0.5 * (e1_l + e1_r))
        rms2_db[k] = 10 * np.log10(0.5 * (e2_l + e2_r))
        fl_fr_db1[k] = 10 * np.log10(e1_l / e1_r)
        fl_fr_db2[k] = 10 * np.log10(e2_l / e2_r)

        tau1, p1 = gcc_phat(c1[:, 0], c1[:, 1], fs, max_tau=0.0006, interp=2, f_lo=300, f_hi=2500)
        tau2, p2 = gcc_phat(c2_s[:, 0], c2_s[:, 1], fs, max_tau=0.0006, interp=2, f_lo=300, f_hi=2500)
        itd1_us[k] = tau1 * 1e6
        psr1[k] = p1
        itd2_us[k] = tau2 * 1e6
        psr2[k] = p2

        xt_r, xp_r = gcc_phat(c1[:, 0], c2_r[:, 0], fs, max_tau=0.025, interp=2, f_lo=250, f_hi=2000)
        xt_s, xp_s = gcc_phat(c1[:, 0], c2_s[:, 0], fs, max_tau=0.025, interp=2, f_lo=250, f_hi=2000)
        xtau_raw_ms[k] = xt_r * 1e3
        xpsr_raw[k] = xp_r
        xtau_sync_ms[k] = xt_s * 1e3
        xpsr_sync[k] = xp_s

    ang1_v = interp_angle(t_mono, vts1, tr1)
    ang2_v = interp_angle(t_mono, vts2, tr2)

    # Identify active speech windows (above noise floor + 8 dB)
    noise_floor = min(np.percentile(rms1_db, 15), np.percentile(rms2_db, 15))
    speech = (np.maximum(rms1_db, rms2_db) > noise_floor + 8.0)
    print(f"\n[2] SPEECH ACTIVITY & INTER-CAMERA LOUDNESS (ILD)")
    print(f"  Estimated room noise floor: {noise_floor:.1f} dBFS | Active speech windows: {speech.sum()}/{n_win} ({speech.sum()*hop_s:.1f}s)")
    ild = rms1_db - rms2_db
    print(f"  Inter-camera ILD (cam1 - cam2) during speech: min={np.min(ild[speech]):+.1f} dB, "
          f"p10={np.percentile(ild[speech], 10):+.1f} dB, median={np.median(ild[speech]):+.1f} dB, "
          f"p90={np.percentile(ild[speech], 90):+.1f} dB, max={np.max(ild[speech]):+.1f} dB (swing {np.ptp(ild[speech]):.1f} dB)")

    # 4. Correlate Acoustic ITD vs Video Flashlight Angle!
    print(f"\n[3] ACOUSTIC ITD vs VIDEO FLASHLIGHT ANGLE (DOES AUDIO MATCH VIDEO?!)")
    for name, itd_us, psr, ang_v, flfr in [
        ("cam1", itd1_us, psr1, ang1_v, fl_fr_db1),
        ("cam2", itd2_us, psr2, ang2_v, fl_fr_db2),
    ]:
        ok = speech & np.isfinite(ang_v) & (psr >= 6.0)
        print(f"  --- {name} (valid speech+video+PSR>=6 windows: {ok.sum()}) ---")
        if ok.sum() >= 5:
            sin_a = np.sin(np.deg2rad(ang_v[ok]))
            y_itd = itd_us[ok]
            # Robust fit (Huber/iteratively reweighted least squares) against outliers
            coef = np.polyfit(sin_a, y_itd, 1)
            for _ in range(3):
                resid = np.abs(y_itd - np.polyval(coef, sin_a))
                inlier = resid < max(40.0, 2.5 * np.median(resid))
                if inlier.sum() >= 5:
                    coef = np.polyfit(sin_a[inlier], y_itd[inlier], 1)
            slope_us, offset_us = coef
            d_eff_cm = (slope_us * 1e-6) * C_SOUND * 100.0
            corr = float(np.corrcoef(sin_a, y_itd)[0, 1])
            pred_sin = np.clip((y_itd - offset_us) / (slope_us + 1e-9), -1.0, 1.0)
            pred_ang = np.rad2deg(np.arcsin(pred_sin))
            ang_err = np.abs(pred_ang - ang_v[ok])
            # Also check FL/FR gain ratio correlation with angle (housing shadowing!)
            g_coef = np.polyfit(ang_v[ok], flfr[ok], 1)
            g_corr = float(np.corrcoef(ang_v[ok], flfr[ok])[0, 1])
            print(f"    Pearson r(sin(video_deg), ITD_us) = {corr:+.3f}")
            print(f"    Robust linear fit: ITD = ({slope_us:+.1f} us)*sin(theta) + ({offset_us:+.1f} us)")
            print(f"    => Effective capsule spacing d_eff = {d_eff_cm:+.2f} cm  (sign {'MATCHES' if d_eff_cm > 0 else 'INVERTED vs'} +deg=right!)")
            print(f"    => Audio-predicted angle error vs video: median={np.median(ang_err):.1f} deg, p75={np.percentile(ang_err, 75):.1f} deg, p90={np.percentile(ang_err, 90):.1f} deg")
            print(f"    => FL-FR gain vs angle: {g_coef[1]:+.2f} dB at 0 deg, slope={g_coef[0]:+.4f} dB/deg (r={g_corr:+.3f})")

    # 5. Within-camera and Cross-camera Coherence on Real Human Speech
    print(f"\n[4] COHERENCE ON REAL HUMAN VOICE (TOP 25% LOUDEST SPEECH WINDOWS)")
    loud_idx = np.where(np.maximum(rms1_db, rms2_db) >= np.percentile(np.maximum(rms1_db, rms2_db), 75))[0]
    # Stitch loud segments for PSD/coherence
    c1_loud = np.concatenate([a1[k * hop_n : k * hop_n + hop_n] for k in loud_idx], axis=0)
    c2_raw_loud = np.concatenate([a2[k * hop_n : k * hop_n + hop_n] for k in loud_idx], axis=0)
    c2_sync_loud = np.concatenate([a2_sync[k * hop_n : k * hop_n + hop_n] for k in loud_idx], axis=0)

    bands = [(200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
    f_c, coh_c1 = signal.coherence(c1_loud[:, 0], c1_loud[:, 1], fs=fs, nperseg=512)
    _, coh_c2 = signal.coherence(c2_sync_loud[:, 0], c2_sync_loud[:, 1], fs=fs, nperseg=512)
    _, coh_x_raw = signal.coherence(c1_loud[:, 0], c2_raw_loud[:, 0], fs=fs, nperseg=512)
    _, coh_x_sync = signal.coherence(c1_loud[:, 0], c2_sync_loud[:, 0], fs=fs, nperseg=512)

    print(f"  {'Band (Hz)':<12} {'Cam1 FL-FR':>12} {'Cam2 FL-FR':>12} {'Cross RAW':>12} {'Cross HW-Sync':>14}")
    for lo, hi in bands:
        m = (f_c >= lo) & (f_c < hi)
        print(f"  {lo:4d}-{hi:4d}    {coh_c1[m].mean():12.3f} {coh_c2[m].mean():12.3f} {coh_x_raw[m].mean():12.3f} {coh_x_sync[m].mean():14.3f}")

    # 6. Clock Drift Reality Check over 60 seconds!
    print(f"\n[5] CROSS-CAMERA CLOCK DRIFT CHECK OVER 60s (HW -20.80 ppm vs ACOUSTIC LAG)")
    xok_r = speech & (xpsr_raw >= 6.0)
    xok_s = speech & (xpsr_sync >= 6.0)
    print(f"  Strong cross-cam acoustic peaks (PSR>=6): RAW={xok_r.sum()}/{speech.sum()}, HW-SYNC={xok_s.sum()}/{speech.sum()}")
    if xok_r.sum() >= 6:
        slope_r, int_r = np.polyfit(t_rel[xok_r], xtau_raw_ms[xok_r], 1)
        print(f"  RAW acoustic cross-lag trend:      {int_r:+.2f} ms @ t=0, slope={slope_r*1000:+.1f} us/s (includes walk + drift), range [{np.min(xtau_raw_ms[xok_r]):+.2f}, {np.max(xtau_raw_ms[xok_r]):+.2f}] ms")
    if xok_s.sum() >= 6:
        slope_s, int_s = np.polyfit(t_rel[xok_s], xtau_sync_ms[xok_s], 1)
        print(f"  HW-SYNC acoustic cross-lag trend:  {int_s:+.2f} ms @ t=0, slope={slope_s*1000:+.1f} us/s (pure walk TDOA), range [{np.min(xtau_sync_ms[xok_s]):+.2f}, {np.max(xtau_sync_ms[xok_s]):+.2f}] ms")

    # Print a 2-second timeline table so we can see the ENTIRE walk!
    print(f"\n[6] 2-SECOND TIMELINE OF THE 60s WALK")
    print(f"  {'t(s)':>5} | {'C1_dB':>6} {'C2_dB':>6} {'ILD':>5} | {'V1_deg':>7} {'ITD1us':>7} {'P1':>4} | {'V2_deg':>7} {'ITD2us':>7} {'P2':>4} | {'xTau_ms':>7} {'xP':>4}")
    for k in range(0, n_win, 8):  # every 2.0 s
        v1s = f"{ang1_v[k]:+6.1f}" if np.isfinite(ang1_v[k]) else "   nan"
        v2s = f"{ang2_v[k]:+6.1f}" if np.isfinite(ang2_v[k]) else "   nan"
        print(
            f"  {t_rel[k]:5.1f} | {rms1_db[k]:6.1f} {rms2_db[k]:6.1f} {ild[k]:+5.1f} | "
            f"{v1s:>7} {itd1_us[k]:+7.1f} {psr1[k]:4.1f} | "
            f"{v2s:>7} {itd2_us[k]:+7.1f} {psr2[k]:4.1f} | "
            f"{xtau_sync_ms[k]:+7.2f} {xpsr_sync[k]:4.1f}"
        )


if __name__ == "__main__":
    main()
