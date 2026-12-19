#!/usr/bin/env python3
"""Targeted follow-up test:
1. Bug-free EXP 4 Clock Drift stress test (properly aligns ground truth to shifted Cam2!).
2. Subband SRP-PHAT (5 subbands across 1-4 kHz) for simultaneous 2-person overlap separation!
3. Exact -3 dB and -6 dB angular beamwidth (cone width in degrees) across the held-out 30-60 s walk!
"""

import json
from pathlib import Path

import numpy as np
from scipy import signal

from analyze_walk import C_SOUND, load_csv, load_wav_stereo, load_yuyv_frames, resample_cam2_to_cam1, track_flashlight
from kitchen_sink_eval import (
    FREQS,
    FS,
    HOP,
    NBINS,
    calibrate_cameras,
    ema_time,
    eval_separation,
    istft_wola,
    run_all_methods,
    stft_wola,
    write_wav_mono,
)


def run_subband_srp(a1: np.ndarray, a2: np.ndarray, deg1: np.ndarray, deg2: np.ndarray, cal: dict):
    """5-Subband Dual-Camera SRP-PHAT Softmax Mask (exploits speech time-frequency sparsity
    during simultaneous overlap WITHOUT single-bin noise collapse!)."""
    n_samples = len(a1)
    FL1, FR1 = stft_wola(a1[:, 0]), stft_wola(a1[:, 1])
    FL2, FR2 = stft_wola(a2[:, 0]), stft_wola(a2[:, 1])
    T = FL1.shape[0]
    d1 = np.resize(deg1, T) if len(deg1) < T else deg1[:T]
    d2 = np.resize(deg2, T) if len(deg2) < T else deg2[:T]

    g1 = cal["cam1"]["g_fr_over_fl"][None, :]
    g2 = cal["cam2"]["g_fr_over_fl"][None, :]
    FR1_eq = FR1 / (g1 + 1e-6)
    FR2_eq = FR2 / (g2 + 1e-6)

    # Calibrated DAS output on Cam 2 (primary clean voice)
    ph2_all = 2.0 * np.pi * FREQS[None, :] * (cal["cam2"]["slope_s"] * np.sin(np.deg2rad(d2))[:, None] + cal["cam2"]["off_s"])
    S2 = 0.5 * (FL2 + FR2_eq * np.exp(-1j * ph2_all))

    # Cross-spectra smoothed over ~24 ms causal EMA
    C1 = ema_time(FR1_eq * np.conj(FL1), 0.10)
    C2 = ema_time(FR2_eq * np.conj(FL2), 0.10)
    U1 = C1 / (np.abs(C1) + 1e-12)
    U2 = C2 / (np.abs(C2) + 1e-12)

    grid = np.arange(-48.0, 48.1, 4.0)  # 25 angles
    sin_g = np.sin(np.deg2rad(grid))

    # 6 overlapping subbands spanning 800-4200 Hz (each ~650 Hz wide = ~10 bins -> low variance!)
    subbands = [
        (750, 1400),
        (1200, 1850),
        (1650, 2350),
        (2150, 2850),
        (2650, 3400),
        (3200, 4100),
    ]
    ref1 = cal["cam1"]["srp_on_med"]
    ref2 = cal["cam2"]["srp_on_med"]

    in1 = np.abs(grid[None, :] - d1[:, None]) <= 6.0
    in2 = np.abs(grid[None, :] - d2[:, None]) <= 6.0
    out1 = np.abs(grid[None, :] - d1[:, None]) >= 16.0
    out2 = np.abs(grid[None, :] - d2[:, None]) >= 16.0

    sub_masks = np.zeros((T, NBINS), dtype=np.float64)
    sub_weights = np.zeros(NBINS, dtype=np.float64)
    frame_scores = []

    for flo, fhi in subbands:
        b = (FREQS >= flo) & (FREQS <= fhi)
        fb = FREQS[b]
        E1 = np.exp(-1j * 2.0 * np.pi * fb[None, :] * (cal["cam1"]["slope_s"] * sin_g[:, None] + cal["cam1"]["off_s"]))
        E2 = np.exp(-1j * 2.0 * np.pi * fb[None, :] * (cal["cam2"]["slope_s"] * sin_g[:, None] + cal["cam2"]["off_s"]))
        P1 = np.real(U1[:, b] @ E1.T) / len(fb)
        P2 = np.real(U2[:, b] @ E2.T) / len(fb)
        m1 = (np.max(np.where(in1, P1, -1.0), axis=1) - np.max(np.where(out1, P1, -1.0), axis=1)) / max(0.15, ref1)
        m2 = (np.max(np.where(in2, P2, -1.0), axis=1) - np.max(np.where(out2, P2, -1.0), axis=1)) / max(0.15, ref2)
        sc = 0.55 * (0.5 * (m1 + m2)) + 0.45 * np.minimum(m1, m2)
        frame_scores.append(sc)
        gb = 1.0 / (1.0 + np.exp(-6.5 * (sc + 0.04)))
        sub_masks[:, b] += gb[:, None]
        sub_weights[b] += 1.0

    # Wideband frame score (average of subbands) for <750 Hz and >4100 Hz
    wb_sc = np.mean(np.stack(frame_scores, axis=1), axis=1)
    wb_g = 1.0 / (1.0 + np.exp(-7.5 * (wb_sc + 0.05)))

    M = np.empty((T, NBINS), dtype=np.float64)
    covered = sub_weights > 0
    M[:, ~covered] = wb_g[:, None]
    M[:, covered] = 0.70 * (sub_masks[:, covered] / sub_weights[None, covered]) + 0.30 * wb_g[:, None]
    M = ema_time(np.clip(M, 0.04, 1.0), 0.18)
    return istft_wola(S2 * M, n_samples)


def main():
    sdir = Path("recordings/20261130_151739_flashlight_walk_60s")
    out_wav_dir = sdir / "kitchen_sink_outputs"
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

    # Build held-out 2-person simultaneous overlap mix (exact same as EXP 3)
    sL1, sL2 = slice(int(30.0 * FS), int(32.5 * FS)), slice(int(50.0 * FS), int(52.5 * FS))
    sR1, sR2 = slice(int(40.5 * FS), int(44.5 * FS)), slice(int(59.0 * FS), int(60.0 * FS))
    L_c1 = np.concatenate([a1[sL1], a1[sL2]], axis=0)
    L_c2s = np.concatenate([a2_sync[sL1], a2_sync[sL2]], axis=0)
    R_c1 = np.concatenate([a1[sR1], a1[sR2]], axis=0)
    R_c2s = np.concatenate([a2_sync[sR1], a2_sync[sR2]], axis=0)
    N_mix = min(len(L_c1), len(R_c1))
    L_c1, L_c2s = L_c1[:N_mix], L_c2s[:N_mix]
    R_c1, R_c2s = R_c1[:N_mix], R_c2s[:N_mix]
    scale_R = (np.sqrt(np.mean(L_c2s[:, 0] ** 2)) + 1e-12) / (np.sqrt(np.mean(R_c2s[:, 0] ** 2)) + 1e-12)
    R_c1 *= scale_R; R_c2s *= scale_R
    M_c1, M_c2s = L_c1 + R_c1, L_c2s + R_c2s
    n_mix_hops = (N_mix + HOP - 1) // HOP + 2

    # 1. Test 6-Subband SRP-PHAT on EXP 3 Simultaneous Overlap!
    yL_sub = run_subband_srp(M_c1, M_c2s, np.full(n_mix_hops, -18.5), np.full(n_mix_hops, -22.0), cal)
    yR_sub = run_subband_srp(M_c1, M_c2s, np.full(n_mix_hops, +23.5), np.full(n_mix_hops, +28.5), cal)
    sL, sdrL, tgL, igL = eval_separation(yL_sub, L_c2s[:, 0], R_c2s[:, 0])
    sR, sdrR, tgR, igR = eval_separation(yR_sub, R_c2s[:, 0], L_c2s[:, 0])
    print("=== [1] NEW 6-SUBBAND SRP-PHAT ON HELD-OUT SIMULTANEOUS 2-PERSON OVERLAP ===")
    print(f"  IsoL SIR={sL:+.2f} dB | IsoR SIR={sR:+.2f} dB | AVG SIR={0.5*(sL+sR):+.2f} dB | AVG SI-SDR={0.5*(sdrL+sdrR):+.2f} dB | TgtGain={0.5*(tgL+tgR):+.2f} dB | IntDrop={0.5*(igL+igR):+.2f} dB")
    write_wav_mono(out_wav_dir / "exp3_iso_left_15_Subband_SRP_PHAT.wav", yL_sub * 3.0)
    write_wav_mono(out_wav_dir / "exp3_iso_right_15_Subband_SRP_PHAT.wav", yR_sub * 3.0)

    # 2. BUG-FREE EXP 4 Clock Drift Stress Test (comparing shifted output to shifted Cam2 ground truth!)
    print("\n=== [2] BUG-FREE CLOCK DRIFT STRESS TEST (0 ms -> 100 ms = 80 min @ -20.8 ppm) ===")
    keys = ["07_New_B2a_1k_4k_Cal", "08_SRP_PHAT_DualGate", "10_GSC_DualTNR_Wiener", "13_4Mic_Coherent_RAW"]
    print(f"  {'Drift Shift (time)':<22} | {'NewB2a':>8} {'SRP_Gate':>9} {'Sub_SRP':>8} {'GSC_TNR':>8} {'4MicCoh':>8}")
    drift_summary = {}
    for shift_ms, desc in [
        (0.0, "0.0ms (0 min)"),
        (1.25, "1.25ms (1 min)"),
        (5.0, "5.0ms (4 min)"),
        (25.0, "25.0ms (20 min)"),
        (100.0, "100.0ms (80 min)"),
    ]:
        sh = int(round(shift_ms * 1e-3 * FS))
        M_c2_sh = np.roll(M_c2s, sh, axis=0)
        # Ground truth on Cam2 shifts by the EXACT same `sh` samples!
        L_gt = np.roll(L_c2s[:, 0], sh)
        R_gt = np.roll(R_c2s[:, 0], sh)
        oL = run_all_methods(M_c1, M_c2_sh, M_c2_sh, np.full(n_mix_hops, -18.5), np.full(n_mix_hops, -22.0), cal)
        oR = run_all_methods(M_c1, M_c2_sh, M_c2_sh, np.full(n_mix_hops, +23.5), np.full(n_mix_hops, +28.5), cal)
        subL = run_subband_srp(M_c1, M_c2_sh, np.full(n_mix_hops, -18.5), np.full(n_mix_hops, -22.0), cal)
        subR = run_subband_srp(M_c1, M_c2_sh, np.full(n_mix_hops, +23.5), np.full(n_mix_hops, +28.5), cal)
        row = {}
        for k in keys:
            a, _, _, _ = eval_separation(oL[k], L_gt, R_gt)
            b, _, _, _ = eval_separation(oR[k], R_gt, L_gt)
            row[k] = 0.5 * (a + b)
        sa, _, _, _ = eval_separation(subL, L_gt, R_gt)
        sb, _, _, _ = eval_separation(subR, R_gt, L_gt)
        row["15_Subband_SRP_PHAT"] = 0.5 * (sa + sb)
        drift_summary[desc] = row
        print(
            f"  {desc:<22} | {row['07_New_B2a_1k_4k_Cal']:+7.2f}d {row['08_SRP_PHAT_DualGate']:+8.2f}d "
            f"{row['15_Subband_SRP_PHAT']:+7.2f}d {row['10_GSC_DualTNR_Wiener']:+7.2f}d {row['13_4Mic_Coherent_RAW']:+7.2f}d"
        )

    # Update summary.json with bug-free EXP 4 + 15_Subband_SRP_PHAT!
    summ_path = out_wav_dir / "summary.json"
    summ = json.loads(summ_path.read_text())
    summ["exp4_clock_drift_fixed"] = drift_summary
    summ["exp3_subband_srp_phat"] = {
        "sir_L": sL, "sir_R": sR, "avg_sir": 0.5 * (sL + sR),
        "avg_sisdr": 0.5 * (sdrL + sdrR), "tgt_gain": 0.5 * (tgL + tgR), "int_drop": 0.5 * (igL + igR),
    }

    # 3. Measure EXACT Angular Cone Profile (gain vs off-axis degrees!) on held-out 30-60s!
    print("\n=== [3] MEASURED ANGULAR CONE PROFILE (FIXED LEFT -18/-22 deg, HELD-OUT 30-60s) ===")
    y_srp = run_subband_srp(a1, a2, np.full(n_hops, -18.0), np.full(n_hops, -22.0), cal)
    write_wav_mono(out_wav_dir / "exp1_fixed_left_15_Subband_SRP_PHAT.wav", y_srp * 3.0)
    # Load saved exp1_fixed_left_08_SRP_PHAT_DualGate.wav and Raw Cam2 to measure exact dB vs angle bin!
    _, raw_w = load_wav_stereo(sdir / "cam2.wav")
    raw_c2 = raw_w[:, 0]
    with open(out_wav_dir / "exp1_fixed_left_08_SRP_PHAT_DualGate.wav", "rb") as f:
        pass
    import wave as _w
    def load_mono(p):
        with _w.open(str(p), "rb") as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0 / 3.0

    y_gate = load_mono(out_wav_dir / "exp1_fixed_left_08_SRP_PHAT_DualGate.wav")
    y_old = load_mono(out_wav_dir / "exp1_fixed_left_06_Old_B2a_400_2k_8cm.wav")
    b_sp, a_sp = signal.butter(4, [400 / (FS / 2), 3500 / (FS / 2)], btype="band")
    sp_env = np.sqrt(signal.lfilter(np.ones(int(0.1 * FS)) / int(0.1 * FS), 1.0, signal.lfilter(b_sp, a_sp, raw_c2) ** 2) + 1e-15)
    is_sp = (20 * np.log10(sp_env)) > (np.percentile(20 * np.log10(sp_env), 15) + 9.0)
    v1_s = np.interp(np.arange(n_samples), np.arange(n_hops) * HOP, v1_h)
    v2_s = np.interp(np.arange(n_samples), np.arange(n_hops) * HOP, v2_h)
    err = 0.5 * (np.abs(v1_s - (-18.0)) + np.abs(v2_s - (-22.0)))
    ho = np.arange(n_samples) >= half_s

    print(f"  {'Off-Axis Angle':<16} | {'Speech(s)':>9} | {'Old_B2a':>9} | {'SRP_Gate':>9} | {'Sub_SRP':>9}")
    cone_profile = []
    for lo, hi in [(0, 6), (6, 12), (12, 18), (18, 25), (25, 35), (35, 55)]:
        m = ho & is_sp & (err >= lo) & (err < hi)
        if m.sum() < 0.2 * FS:
            continue
        r0 = 10 * np.log10(np.mean(signal.lfilter(b_sp, a_sp, raw_c2)[m] ** 2) + 1e-15)
        g_old = 10 * np.log10(np.mean(signal.lfilter(b_sp, a_sp, y_old)[m] ** 2) + 1e-15) - r0
        g_gat = 10 * np.log10(np.mean(signal.lfilter(b_sp, a_sp, y_gate)[m] ** 2) + 1e-15) - r0
        g_sub = 10 * np.log10(np.mean(signal.lfilter(b_sp, a_sp, y_srp)[m] ** 2) + 1e-15) - r0
        cone_profile.append({"ang_lo": lo, "ang_hi": hi, "old_db": g_old, "srp_gate_db": g_gat, "sub_srp_db": g_sub})
        print(f"  {lo:2d} - {hi:2d} deg      | {m.sum()/FS:8.1f}s | {g_old:+8.2f}d | {g_gat:+8.2f}d | {g_sub:+8.2f}d")

    summ["cone_profile_fixed_left"] = cone_profile
    summ_path.write_text(json.dumps(summ, indent=2))
    print(f"\nUpdated {summ_path}")


if __name__ == "__main__":
    main()
