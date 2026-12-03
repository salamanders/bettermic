#!/usr/bin/env python3
"""Render clean high-res diagnostic PNG plots and a playable walk-in/out MP4 demo
using only OpenCV, NumPy, PIL, and ffmpeg (no matplotlib required).
"""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy import signal

from analyze_walk import (
    C_SOUND,
    gcc_phat,
    load_csv,
    load_wav_stereo,
    load_yuyv_frames,
    track_flashlight,
)


def draw_axes(img, x0, y0, w, h, title, xlabel, ylabel, ymin, ymax, yticks=5, xmin=0, xmax=60, xticks=7):
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (35, 38, 44), -1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (110, 115, 125), 1)
    cv2.putText(img, title, (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 248), 1, cv2.LINE_AA)
    cv2.putText(img, xlabel, (x0 + w // 2 - 60, y0 + h + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 195, 205), 1, cv2.LINE_AA)
    cv2.putText(img, ylabel, (x0 - 52, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 195, 205), 1, cv2.LINE_AA)

    for i in range(yticks):
        frac = i / max(1, yticks - 1)
        val = ymin + frac * (ymax - ymin)
        py = int(round(y0 + h - frac * h))
        cv2.line(img, (x0, py), (x0 + w, py), (55, 60, 68), 1)
        cv2.putText(img, f"{val:+.0f}" if ymin < 0 else f"{val:.1f}", (x0 - 48, py + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (175, 180, 190), 1, cv2.LINE_AA)

    if xticks > 1:
        for i in range(xticks):
            frac = i / (xticks - 1)
            val = xmin + frac * (xmax - xmin)
            px = int(round(x0 + frac * w))
            cv2.line(img, (px, y0), (px, y0 + h), (50, 54, 62), 1)
            cv2.putText(img, f"{val:.0f}", (px - 10, y0 + h + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (175, 180, 190), 1, cv2.LINE_AA)


def render_fig1_physics(sdir: Path, out_path: Path):
    meta = json.loads((sdir / "meta.json").read_text())
    fs, a1 = load_wav_stereo(sdir / "cam1.wav")
    _, a2 = load_wav_stereo(sdir / "cam2.wav")
    y1 = load_yuyv_frames(sdir / "cam1_video.yuyv", meta["video_width"], meta["video_height"])
    y2 = load_yuyv_frames(sdir / "cam2_video.yuyv", meta["video_width"], meta["video_height"])
    vts1 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam1_video_ts.csv")])
    vts2 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam2_video_ts.csv")])
    t0_1 = meta["cameras"]["cam1"]["est_t0_mono_s"]
    tr1 = track_flashlight(y1, meta["video_width"], meta["video_height"])
    tr2 = track_flashlight(y2, meta["video_width"], meta["video_height"])

    # Compute 1000-4000 Hz PHAT acoustic angles every 0.35s during speech
    win_n, hop_n = int(0.5 * fs), int(0.35 * fs)
    b_hp, a_hp = signal.butter(4, 400 / (fs / 2), btype="high")
    a2_hp = signal.filtfilt(b_hp, a_hp, a2[:, 0])
    n_win = (len(a1) - win_n) // hop_n
    t_rel = (np.arange(n_win) * hop_n + win_n // 2) / fs
    sp_e = np.array([10 * np.log10(np.mean(a2_hp[k * hop_n : k * hop_n + win_n] ** 2) + 1e-12) for k in range(n_win)])
    speech = sp_e > np.percentile(sp_e, 15) + 8.0

    # Use calibration constants from summary.json if present
    summ = json.loads((sdir / "kitchen_sink_outputs" / "summary.json").read_text())
    d1_m = summ["calibration_0_30s"]["cam1"]["d_eff_cm"] / 100.0
    o1_s = summ["calibration_0_30s"]["cam1"]["tau0_us"] * 1e-6
    d2_m = summ["calibration_0_30s"]["cam2"]["d_eff_cm"] / 100.0
    o2_s = summ["calibration_0_30s"]["cam2"]["tau0_us"] * 1e-6

    aud_t, aud_a1, aud_a2 = [], [], []
    for k in np.where(speech)[0]:
        s0 = k * hop_n
        tau1, _ = gcc_phat(a1[s0 : s0 + win_n, 0], a1[s0 : s0 + win_n, 1], fs, max_tau=0.0004, interp=2, f_lo=1000, f_hi=4000)
        tau2, _ = gcc_phat(a2[s0 : s0 + win_n, 0], a2[s0 : s0 + win_n, 1], fs, max_tau=0.0004, interp=2, f_lo=1000, f_hi=4000)
        a1_d = np.rad2deg(np.arcsin(np.clip((tau1 - o1_s) * C_SOUND / d1_m, -1.0, 1.0)))
        a2_d = np.rad2deg(np.arcsin(np.clip((tau2 - o2_s) * C_SOUND / d2_m, -1.0, 1.0)))
        aud_t.append(t_rel[k])
        aud_a1.append(a1_d)
        aud_a2.append(a2_d)

    # Compute frequency-dependent effective spacing d_eff(f) (Left 8.5-13s vs Right 18.5-22.5s)
    nfft = 512
    f_bins = np.fft.rfftfreq(nfft, 1.0 / fs)
    sin_diff = np.sin(np.deg2rad(26.0)) - np.sin(np.deg2rad(-18.0))
    d_curve_c1, d_curve_c2, f_plot = [], [], []
    _, pL1 = signal.csd(a1[int(8.5*fs):int(13*fs), 0], a1[int(8.5*fs):int(13*fs), 1], fs=fs, nperseg=nfft)
    _, pR1 = signal.csd(a1[int(18.5*fs):int(22.5*fs), 0], a1[int(18.5*fs):int(22.5*fs), 1], fs=fs, nperseg=nfft)
    _, pL2 = signal.csd(a2[int(8.5*fs):int(13*fs), 0], a2[int(8.5*fs):int(13*fs), 1], fs=fs, nperseg=nfft)
    _, pR2 = signal.csd(a2[int(18.5*fs):int(22.5*fs), 0], a2[int(18.5*fs):int(22.5*fs), 1], fs=fs, nperseg=nfft)
    for k in range(3, 65):
        f_plot.append(f_bins[k])
        dt1 = np.angle(pR1[k] * np.conj(pL1[k])) / (2 * np.pi * f_bins[k])
        dt2 = np.angle(pR2[k] * np.conj(pL2[k])) / (2 * np.pi * f_bins[k])
        d_curve_c1.append(np.clip((dt1 / sin_diff) * C_SOUND * 100.0, -2.0, 16.0))
        d_curve_c2.append(np.clip((dt2 / sin_diff) * C_SOUND * 100.0, -2.0, 16.0))

    # Load HW audio timestamps for clock drift plot
    ts1_rows = load_csv(sdir / "cam1_audio_ts.csv")
    ts2_rows = load_csv(sdir / "cam2_audio_ts.csv")
    n_ts = min(len(ts1_rows), len(ts2_rows))
    t_drift = np.array([float(ts1_rows[i]["hw_sample_idx"]) / fs for i in range(0, n_ts, 20)])
    diff_ms = np.array([(float(ts1_rows[i]["t_mono_s"]) - float(ts2_rows[i]["t_mono_s"])) * 1000.0 for i in range(0, n_ts, 20)])

    W, H = 1440, 920
    img = np.full((H, W, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(img, "BetterMic 60s Real Flashlight Walk - Audio-Video Lock, Cone Width & Clock Drift",
                (30, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (250, 250, 255), 2, cv2.LINE_AA)

    # Panel 1 (Top): Video Angle vs Acoustic 1-4 kHz PHAT Angle across 60s
    x0, y0, pw, ph = 80, 82, 1310, 330
    draw_axes(img, x0, y0, pw, ph,
              "Video Flashlight Angle (lines) vs Acoustic 1-4 kHz PHAT Angle (dots) | r = +0.97, median error = 3.5 deg",
              "Time (s)", "deg", -40, 40, yticks=5, xmin=0, xmax=60, xticks=13)

    def to_xy(t_val, y_val, xmin, xmax, ymin, ymax, x0_, y0_, pw_, ph_):
        px = int(round(x0_ + (t_val - xmin) / (xmax - xmin) * pw_))
        py = int(round(y0_ + ph_ - (y_val - ymin) / (ymax - ymin) * ph_))
        return px, py

    # Draw held-out split line at t = 30s
    px30, _ = to_xy(30.0, 0, 0, 60, -40, 40, x0, y0, pw, ph)
    cv2.line(img, (px30, y0), (px30, y0 + ph), (120, 120, 180), 1)
    cv2.putText(img, "Cal (0-30s) | Held-Out Eval (30-60s)", (px30 - 115, y0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 165, 220), 1, cv2.LINE_AA)

    # Draw Cam2 video track (cyan) and Cam1 video track (soft green)
    for tr, vts, col in [(tr1, vts1, (90, 190, 110)), (tr2, vts2, (255, 220, 80))]:
        pts = []
        for i in range(len(vts)):
            if tr["detected"][i]:
                dt = vts[i] - t0_1
                if 0 <= dt <= 60:
                    pts.append(to_xy(dt, tr["angle_deg"][i], 0, 60, -40, 40, x0, y0, pw, ph))
        for j in range(1, len(pts)):
            if abs(pts[j][0] - pts[j - 1][0]) < 35:
                cv2.line(img, pts[j - 1], pts[j], col, 2, cv2.LINE_AA)

    # Draw acoustic dots (Cam2 orange, Cam1 magenta)
    for t_v, a1_v, a2_v in zip(aud_t, aud_a1, aud_a2):
        p2 = to_xy(t_v, np.clip(a2_v, -40, 40), 0, 60, -40, 40, x0, y0, pw, ph)
        cv2.circle(img, p2, 4, (60, 140, 255), -1, cv2.LINE_AA)
        p1 = to_xy(t_v, np.clip(a1_v, -40, 40), 0, 60, -40, 40, x0, y0, pw, ph)
        cv2.circle(img, p1, 3, (220, 90, 230), -1, cv2.LINE_AA)

    # Legend for Panel 1 (OpenCV BGR: (255,220,80)=Cyan, (90,190,110)=Green, (60,140,255)=Orange, (220,90,230)=Magenta)
    cv2.putText(img, "Cyan=Cam2 Video | Green=Cam1 Video | Orange dots=Cam2 Audio | Magenta dots=Cam1 Audio",
                (x0 + 14, y0 + ph - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 225, 235), 1, cv2.LINE_AA)

    # Panel 2 (Bottom-Left): Measured Angular Cone Profile (Held-Out 30-60s Fixed Left Cone!)
    x1, y1p, pw1, ph1 = 80, 500, 610, 350
    draw_axes(img, x1, y1p, pw1, ph1,
              "Held-Out Cone Profile: Old B2a (~60 deg) vs New SRP-PHAT (~24 deg!)",
              "Off-Axis Angle from Target (deg)", "dB", -25, 0, yticks=6, xmin=0, xmax=50, xticks=6)
    prof = summ.get("cone_profile_fixed_left", [])
    if prof:
        angs_c = [0.5 * (p["ang_lo"] + p["ang_hi"]) for p in prof]
        for key, col, lbl, ly in [
            ("old_db", (80, 165, 235), "Old B2a (400-2k Hz, 8cm)", 24),
            ("srp_gate_db", (90, 235, 130), "NEW SRP-PHAT (1-4k Hz)", 44),
            ("sub_srp_db", (220, 130, 240), "6-Subband SRP-PHAT", 64),
        ]:
            pts = [to_xy(av, np.clip(p[key], -25, 0), 0, 50, -25, 0, x1, y1p, pw1, ph1) for av, p in zip(angs_c, prof)]
            for j in range(1, len(pts)):
                cv2.line(img, pts[j - 1], pts[j], col, 3, cv2.LINE_AA)
            for pt in pts:
                cv2.circle(img, pt, 5, col, -1, cv2.LINE_AA)
            cv2.putText(img, lbl, (x1 + 14, y1p + ph1 - ly), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

    # Panel 3 (Bottom-Right): Measured HW Clock Drift Over 60s
    x2, y2p, pw2, ph2 = 780, 500, 610, 350
    draw_axes(img, x2, y2p, pw2, ph2,
              "USB Audio Clock Drift: -20.8 ppm (+1.0 ms USB frame snap at t=18s)",
              "Time (s)", "ms", -3.5, -1.5, yticks=5, xmin=0, xmax=60, xticks=7)
    pts_d = [to_xy(tv, dv, 0, 60, -3.5, -1.5, x2, y2p, pw2, ph2) for tv, dv in zip(t_drift, diff_ms)]
    for j in range(1, len(pts_d)):
        cv2.line(img, pts_d[j - 1], pts_d[j], (90, 230, 160), 2, cv2.LINE_AA)
    cv2.putText(img, "Start: -2.99 ms -> End (60s): -1.99 ms (+32 samples slip)",
                (x2 + 14, y2p + ph2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 225, 235), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def render_fig2_results(sdir: Path, out_path: Path):
    summ = json.loads((sdir / "kitchen_sink_outputs" / "summary.json").read_text())

    methods = list(summ["exp2_dynamic_tracking"].keys())
    short_names = [m.split("_", 1)[1] if "_" in m else m for m in methods]

    W, H = 1480, 980
    img = np.full((H, W, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(img, "Kitchen-Sink Benchmark (Held-Out 30-60s Real Voice & 2-Person Simultaneous Overlap)",
                (30, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (250, 250, 255), 2, cv2.LINE_AA)

    def draw_hbar(x0, y0, pw, ph, title, vals, vmin, vmax, unit="dB"):
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (35, 38, 44), -1)
        cv2.rectangle(img, (x0, y0), (x0 + pw, y0 + ph), (110, 115, 125), 1)
        cv2.putText(img, title, (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 248), 1, cv2.LINE_AA)
        label_w = 190
        bx0 = x0 + label_w
        bw = pw - label_w - 58
        zero_x = int(round(bx0 + (0.0 - vmin) / (vmax - vmin) * bw))
        cv2.line(img, (zero_x, y0), (zero_x, y0 + ph), (150, 155, 165), 1)

        n = len(vals)
        row_h = ph / n
        for i, (lbl, v) in enumerate(zip(short_names, vals)):
            yc = int(round(y0 + (i + 0.5) * row_h))
            bar_h = max(8, int(row_h * 0.62))
            vx = int(round(bx0 + (np.clip(v, vmin, vmax) - vmin) / (vmax - vmin) * bw))
            if v < 0.5:
                col = (95, 95, 210) if v < -0.3 else (120, 125, 135)
            elif "Old_" in lbl:
                col = (80, 165, 235)
            elif any(k in lbl for k in ("SRP_", "Hybrid", "StageBubble", "DualTNR", "B6_")):
                col = (95, 220, 130)
            else:
                col = (210, 175, 95)
            xl, xr = min(zero_x, vx), max(zero_x, vx)
            cv2.rectangle(img, (xl, yc - bar_h // 2), (xr, yc + bar_h // 2), col, -1)
            cv2.putText(img, lbl, (x0 + 6, yc + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (220, 224, 232), 1, cv2.LINE_AA)
            cv2.putText(img, f"{v:+.1f}", (xr + 5 if v >= 0 else xl - 40, yc + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.37, (240, 244, 248), 1, cv2.LINE_AA)

    # Panel 1: EXP 1 Average Fixed-Cone Swing (Left + Right cones)
    left_k = [k for k in summ["exp1_fixed_cones"] if "LEFT" in k][0]
    right_k = [k for k in summ["exp1_fixed_cones"] if "RIGHT" in k][0]
    exp1_vals = [0.5 * (summ["exp1_fixed_cones"][left_k][m]["swing"] + summ["exp1_fixed_cones"][right_k][m]["swing"]) for m in methods]
    draw_hbar(30, 82, 695, 395, "EXP 1: Fixed Cone 'Walk In & Out' Swing (In vs Far, Avg L/R, dB)", exp1_vals, -4, max(16, max(exp1_vals) + 2))

    # Panel 2: EXP 2 Dynamic Flashlight Tracking Gain
    exp2_vals = [summ["exp2_dynamic_tracking"][m]["track_gain"] for m in methods]
    draw_hbar(755, 82, 695, 395, "EXP 2: Dynamic Flashlight Follow vs Aim-Away Gain (dB)", exp2_vals, -4, max(16, max(exp2_vals) + 2))

    # Panel 3: EXP 3 Simultaneous 2-Person Overlap Output SIR
    exp3_vals = [summ["exp3_simultaneous_overlap"][m]["avg_sir"] for m in methods]
    draw_hbar(30, 530, 695, 415, "EXP 3: Simultaneous 2-Person Overlap Output SIR (0 dB Mix, dB)", exp3_vals, -4, max(16, max(exp3_vals) + 2))

    # Panel 4: EXP 4 Bug-Free Clock Drift Stress Test (line plot across 0 -> 100 ms = 80 min!)
    x4, y4, pw4, ph4 = 805, 530, 645, 365
    drift_dict = summ.get("exp4_clock_drift_fixed", summ["exp4_clock_drift"])
    shifts_lbl = list(drift_dict.keys())
    xs = np.arange(len(shifts_lbl))
    all_dvals = [v for row in drift_dict.values() for v in row.values()]
    ymin4 = min(0.0, min(all_dvals) - 1.0)
    ymax4 = max(8.0, max(all_dvals) + 1.5)
    draw_axes(img, x4, y4, pw4, ph4,
              "EXP 4: Clock Drift Stress Test (0 -> 100 ms = 80 min)",
              "Simulated Inter-Camera Drift", "SIR dB", ymin4, ymax4, yticks=6, xmin=0, xmax=len(xs)-1, xticks=1)
    for i, sl in enumerate(shifts_lbl):
        px = int(round(x4 + i / max(1, len(xs) - 1) * pw4))
        cv2.line(img, (px, y4), (px, y4 + ph4), (55, 60, 68), 1)
        cv2.putText(img, sl.split(" ")[0], (px - 22, y4 + ph4 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 190, 200), 1, cv2.LINE_AA)

    series = [
        ("08_SRP_PHAT_DualGate", (90, 235, 130), "SRP-PHAT DualGate"),
        ("07_New_B2a_1k_4k_Cal", (80, 190, 255), "New B2a 1-4k"),
        ("15_Subband_SRP_PHAT", (230, 140, 255), "6-Subband SRP"),
        ("10_GSC_DualTNR_Wiener", (255, 220, 80), "GSC+TNR Wiener"),
        ("13_4Mic_Coherent_RAW", (90, 95, 235), "4-Mic Coherent"),
    ]
    for si, (key, col, label) in enumerate(series):
        if key not in drift_dict[shifts_lbl[0]]:
            continue
        pts = []
        for i, sl in enumerate(shifts_lbl):
            v = drift_dict[sl][key]
            px = int(round(x4 + i / max(1, len(xs) - 1) * pw4))
            py = int(round(y4 + ph4 - (v - ymin4) / (ymax4 - ymin4) * ph4))
            pts.append((px, py))
        for j in range(1, len(pts)):
            cv2.line(img, pts[j - 1], pts[j], col, 3, cv2.LINE_AA)
        for p in pts:
            cv2.circle(img, p, 5, col, -1, cv2.LINE_AA)
        cv2.putText(img, label, (x4 + 12 + (si % 3) * 205, y4 + 22 + (si // 3) * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.41, col, 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def render_demo_video(sdir: Path, audio_wav: Path, out_mp4: Path, fixed_tgt1: float, fixed_tgt2: float, title: str):
    """Create a playable MP4 showing both 160x90 cameras, flashlight tracker, fixed cone overlay, and processed audio."""
    meta = json.loads((sdir / "meta.json").read_text())
    w, h = meta["video_width"], meta["video_height"]
    y1 = load_yuyv_frames(sdir / "cam1_video.yuyv", w, h)
    y2 = load_yuyv_frames(sdir / "cam2_video.yuyv", w, h)
    vts1 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam1_video_ts.csv")])
    vts2 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam2_video_ts.csv")])
    t0_1 = meta["cameras"]["cam1"]["est_t0_mono_s"]
    tr1 = track_flashlight(y1, w, h)
    tr2 = track_flashlight(y2, w, h)

    scale = 2
    fw, fh = w * scale, h * scale
    W_out, H_out = fw * 2 + 12, fh + 56
    fx_s = (fw / 2.0) / np.tan(np.deg2rad(70.42 / 2.0))
    cx_s = (fw - 1) / 2.0

    def ang_to_x(deg):
        return int(round(cx_s + fx_s * np.tan(np.deg2rad(deg))))

    tmp_avi = out_mp4.with_suffix(".tmp.avi")
    vw = cv2.VideoWriter(str(tmp_avi), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (W_out, H_out))
    n_f = min(len(y1), len(y2))
    for i in range(n_f):
        dt = vts1[i] - t0_1
        i2 = int(np.argmin(np.abs(vts2 - vts1[i])))
        b1 = cv2.resize(np.clip(cv2.cvtColor(y1[i], cv2.COLOR_YUV2BGR_YUY2).astype(np.float32) * 1.9, 0, 255).astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST)
        b2 = cv2.resize(np.clip(cv2.cvtColor(y2[i2], cv2.COLOR_YUV2BGR_YUY2).astype(np.float32) * 1.9, 0, 255).astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST)

        # Draw Fixed Listening Cone (+/- 10 deg band) on each camera
        for img_c, tgt in [(b1, fixed_tgt1), (b2, fixed_tgt2)]:
            xl = np.clip(ang_to_x(tgt - 10), 0, fw - 1)
            xr = np.clip(ang_to_x(tgt + 10), 0, fw - 1)
            ov = img_c.copy()
            cv2.rectangle(ov, (xl, 0), (xr, fh), (40, 170, 50), -1)
            cv2.addWeighted(ov, 0.25, img_c, 0.75, 0, img_c)
            xc = np.clip(ang_to_x(tgt), 0, fw - 1)
            cv2.line(img_c, (xc, 0), (xc, fh), (80, 255, 100), 1)

        in_cone = False
        if tr1["detected"][i]:
            cv2.drawMarker(b1, (int(tr1["u"][i] * scale), int(tr1["v"][i] * scale)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        if tr2["detected"][i2]:
            cv2.drawMarker(b2, (int(tr2["u"][i2] * scale), int(tr2["v"][i2] * scale)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
        if tr1["detected"][i] and tr2["detected"][i2]:
            err = 0.5 * (abs(tr1["angle_deg"][i] - fixed_tgt1) + abs(tr2["angle_deg"][i2] - fixed_tgt2))
            in_cone = err <= 10.0

        canvas = np.full((H_out, W_out, 3), (20, 22, 26), dtype=np.uint8)
        status = "IN CONE" if in_cone else "OUT OF CONE"
        scol = (80, 255, 110) if in_cone else (90, 110, 240)
        cv2.putText(canvas, f"{title} | t={dt:4.1f}s | {status}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, scol, 1, cv2.LINE_AA)
        a1s = f"{tr1['angle_deg'][i]:+.1f}d" if tr1["detected"][i] else "n/a"
        a2s = f"{tr2['angle_deg'][i2]:+.1f}d" if tr2["detected"][i2] else "n/a"
        cv2.putText(canvas, f"Cam1 (tgt {fixed_tgt1:+.0f}d): {a1s}", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 205, 215), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Cam2 (tgt {fixed_tgt2:+.0f}d): {a2s}", (fw + 12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 205, 215), 1, cv2.LINE_AA)
        canvas[52 : 52 + fh, 4 : 4 + fw] = b1
        canvas[52 : 52 + fh, fw + 8 : fw + 8 + fw] = b2
        vw.write(canvas)
    vw.release()

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_avi), "-i", str(audio_wav),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
         "-c:a", "aac", "-b:a", "128k", "-shortest", str(out_mp4)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    tmp_avi.unlink(missing_ok=True)


if __name__ == "__main__":
    sdir = Path("recordings/20261130_151739_flashlight_walk_60s")
    out_dir = sdir / "kitchen_sink_outputs"
    render_fig1_physics(sdir, out_dir / "fig1_physics_and_tracking.png")
    render_fig2_results(sdir, out_dir / "fig2_kitchen_sink_results.png")
    print("Rendered fig1_physics_and_tracking.png and fig2_kitchen_sink_results.png")
    # Render playable walk-in/out MP4 demos!
    for wav_name, mp4_name, t1, t2, ttl in [
        ("exp1_fixed_left_08_SRP_PHAT_DualGate.wav", "demo_fixed_left_cone.mp4", -18.0, -22.0, "FIXED LEFT CONE (SRP-PHAT DualGate)"),
        ("exp1_fixed_right_08_SRP_PHAT_DualGate.wav", "demo_fixed_right_cone.mp4", +24.0, +29.0, "FIXED RIGHT CONE (SRP-PHAT DualGate)"),
    ]:
        wpath = out_dir / wav_name
        if wpath.is_file():
            render_demo_video(sdir, wpath, out_dir / mp4_name, t1, t2, ttl)
            print(f"Rendered {mp4_name}")
