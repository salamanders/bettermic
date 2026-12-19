#!/usr/bin/env python3
"""Option 3 Evaluation: Pretrained Neural Speech Separation (ONNX on Pi 4B CPU)
guided by Dual-C925e 1-4 kHz Stereo SRP-PHAT Flashlight Angle Selection.

Tests:
  1. ConvTasNet_Libri2Mix_sepnoisy_16k (20 MB ONNX) + Stereo Flashlight Angle Selector
  2. MossFormer2-SS-16K (228 MB ONNX) + Stereo Flashlight Angle Selector
  3. Neural-Mask Stereo Projection (applies neural Wiener mask to 32 kHz audio)

Compares directly against our pure-math SRP-PHAT DualGate (+4.9 dB SIR) on the EXACT
same held-out 30-60s simultaneous 2-person real-voice overlap from the user's 60s recording,
measuring:
  - Exact Output SIR (dB), SI-SDR (dB), Target Gain, Interferer Drop
  - Automatic Flashlight Track Selection (did stereo phase pick the right speaker?)
  - Real Pi 4B CPU wall time & Real-Time Factor (RTF)
  - Also tests both direct 16 kHz neural waveform and 32 kHz neural-masked audio!
"""

import json
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import signal

from analyze_walk import C_SOUND, load_csv, load_wav_stereo, load_yuyv_frames, resample_cam2_to_cam1, track_flashlight
from kitchen_sink_eval import (
    FREQS,
    FS,
    HOP,
    calibrate_cameras,
    ema_time,
    eval_separation,
    istft_wola,
    stft_wola,
    write_wav_mono,
)


def make_ort_session(onnx_path: str, n_threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = n_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def run_onnx_bss(sess: ort.InferenceSession, mix_32k: np.ndarray, chunk_s: float = None):
    """Run 16 kHz 2-speaker ONNX BSS model on 32 kHz mono audio.

    Returns (s0_32k, s1_32k, elapsed_s, rtf).
    """
    n_orig = len(mix_32k)
    # Downsample 32 kHz -> 16 kHz cleanly
    mix_16k = signal.resample_poly(mix_32k, 1, 2).astype(np.float32)
    # Normalize input RMS cleanly to -22 dBFS (neural models expect speech near ~0.08 RMS!)
    rms_in = float(np.sqrt(np.mean(mix_16k ** 2)) + 1e-9)
    gain_norm = 0.08 / rms_in
    # Avoid clipping
    peak_after = float(np.max(np.abs(mix_16k * gain_norm)))
    if peak_after > 0.90:
        gain_norm *= 0.90 / peak_after
    x_norm = (mix_16k * gain_norm).astype(np.float32)

    inp_name = sess.get_inputs()[0].name
    t0 = time.monotonic()

    if chunk_s is None or len(x_norm) <= int(chunk_s * 16000):
        # MossFormer2 uses encoder kernel=16, stride=8, and chunk=256 -> require (L-16)/8 + 1 == 256*K => L = 2048*K + 8
        orig_16 = len(x_norm)
        k_blk = int(np.ceil((orig_16 - 8) / 2048.0))
        pad_target = max(2056, k_blk * 2048 + 8)
        x_pad = np.pad(x_norm, (0, pad_target - orig_16)) if pad_target > orig_16 else x_norm
        out = sess.run(None, {inp_name: x_pad[None, :]})[0]  # (1, 2, T)
        s0_16 = out[0, 0, :orig_16].astype(np.float64) / gain_norm
        s1_16 = out[0, 1, :orig_16].astype(np.float64) / gain_norm
    else:
        # Chunked overlap-add with permutation stitching via correlation on overlap region!
        win = int(chunk_s * 16000)
        ov = int(0.5 * 16000)
        hop_c = win - ov
        s0_16 = np.zeros(len(x_norm), dtype=np.float64)
        s1_16 = np.zeros(len(x_norm), dtype=np.float64)
        w_acc = np.zeros(len(x_norm), dtype=np.float64)
        fade = np.ones(win, dtype=np.float64)
        ramp = np.linspace(0.0, 1.0, ov)
        fade[:ov] = ramp
        fade[-ov:] = ramp[::-1]

        pos = 0
        first = True
        while pos < len(x_norm):
            end = min(pos + win, len(x_norm))
            seg = x_norm[pos:end]
            pad_len = 0
            if len(seg) < 16000:
                pad_len = 16000 - len(seg)
                seg = np.pad(seg, (0, pad_len))
            out = sess.run(None, {inp_name: seg[None, :]})[0]
            c0 = out[0, 0, : len(seg) - pad_len].astype(np.float64) / gain_norm
            c1 = out[0, 1, : len(seg) - pad_len].astype(np.float64) / gain_norm
            L = len(c0)
            if not first and L > ov:
                # Stitch permutation using overlap correlation
                prev0 = s0_16[pos : pos + ov] / (w_acc[pos : pos + ov] + 1e-9)
                prev1 = s1_16[pos : pos + ov] / (w_acc[pos : pos + ov] + 1e-9)
                score_same = np.dot(prev0, c0[:ov]) + np.dot(prev1, c1[:ov])
                score_swap = np.dot(prev0, c1[:ov]) + np.dot(prev1, c0[:ov])
                if score_swap > score_same:
                    c0, c1 = c1, c0
            fw = fade[:L].copy()
            if first:
                fw[: min(ov, L)] = 1.0
            if end == len(x_norm):
                fw[max(0, L - ov) :] = 1.0
            s0_16[pos:end] += c0 * fw
            s1_16[pos:end] += c1 * fw
            w_acc[pos:end] += fw
            first = False
            if end == len(x_norm):
                break
            pos += hop_c
        s0_16 /= np.maximum(w_acc, 1e-9)
        s1_16 /= np.maximum(w_acc, 1e-9)

    elapsed = time.monotonic() - t0
    dur_s = n_orig / float(FS)
    rtf = elapsed / dur_s

    # Upsample back to 32 kHz to match recording sample rate & exact sample length
    s0_32 = signal.resample_poly(s0_16, 2, 1)[:n_orig]
    s1_32 = signal.resample_poly(s1_16, 2, 1)[:n_orig]
    if len(s0_32) < n_orig:
        s0_32 = np.pad(s0_32, (0, n_orig - len(s0_32)))
        s1_32 = np.pad(s1_32, (0, n_orig - len(s1_32)))
    return s0_32, s1_32, elapsed, rtf


def score_track_direction_srp(track_32k: np.ndarray, other_32k: np.ndarray,
                              a1: np.ndarray, a2: np.ndarray,
                              tgt_deg1: float, tgt_deg2: float, cal: dict):
    """Project separated neural tracks onto stereo pairs via Wiener mask and estimate
    each track's true acoustic angle + target alignment using 1-4 kHz Dual-Cam SRP-PHAT!

    Returns:
      score_tgt:  joint dual-cam SRP-PHAT score at target angle
      est_deg1:   estimated acoustic angle of this track on Cam 1
      est_deg2:   estimated acoustic angle of this track on Cam 2
      masked_32k: neural Wiener mask applied cleanly to 32 kHz Cam 2 DAS audio
    """
    S_t = stft_wola(track_32k)
    S_o = stft_wola(other_32k)
    # Soft Wiener TF mask isolating ONLY time-frequency bins belonging to `track_32k`!
    P_t = np.abs(S_t) ** 2
    P_o = np.abs(S_o) ** 2
    M_t = P_t / (P_t + P_o + 1e-12)  # (T, NBINS) in [0, 1]

    # Mask BOTH FL and FR of BOTH cameras with the exact same real scalar mask M_t!
    # Preserves 100% of inter-mic phase while erasing the competing speaker!
    FL1 = stft_wola(a1[:, 0]) * M_t
    FR1 = (stft_wola(a1[:, 1]) / (cal["cam1"]["g_fr_over_fl"][None, :] + 1e-6)) * M_t
    FL2 = stft_wola(a2[:, 0]) * M_t
    FR2 = (stft_wola(a2[:, 1]) / (cal["cam2"]["g_fr_over_fl"][None, :] + 1e-6)) * M_t

    b_hi = (FREQS >= 1000) & (FREQS <= 4000)
    f_hi = FREQS[b_hi]

    # Sum weighted cross-spectrum over time (using track energy weight so silent frames don't pollute!)
    C1 = np.sum(FR1[:, b_hi] * np.conj(FL1[:, b_hi]), axis=0)
    C2 = np.sum(FR2[:, b_hi] * np.conj(FL2[:, b_hi]), axis=0)
    U1 = C1 / (np.abs(C1) + 1e-12)
    U2 = C2 / (np.abs(C2) + 1e-12)

    grid = np.arange(-48.0, 48.1, 2.0)
    sin_g = np.sin(np.deg2rad(grid))
    E1 = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam1"]["slope_s"] * sin_g[:, None] + cal["cam1"]["off_s"]))
    E2 = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam2"]["slope_s"] * sin_g[:, None] + cal["cam2"]["off_s"]))
    P1_ang = np.real(E1 @ U1) / len(f_hi)
    P2_ang = np.real(E2 @ U2) / len(f_hi)

    est_deg1 = float(grid[int(np.argmax(P1_ang))])
    est_deg2 = float(grid[int(np.argmax(P2_ang))])

    # Target alignment score on both cameras
    p1_tgt = float(np.real(np.mean(U1 * np.exp(-1j * 2.0 * np.pi * f_hi * (cal["cam1"]["slope_s"] * np.sin(np.deg2rad(tgt_deg1)) + cal["cam1"]["off_s"])))))
    p2_tgt = float(np.real(np.mean(U2 * np.exp(-1j * 2.0 * np.pi * f_hi * (cal["cam2"]["slope_s"] * np.sin(np.deg2rad(tgt_deg2)) + cal["cam2"]["off_s"])))))
    score_tgt = 0.5 * (p1_tgt + p2_tgt)

    # Also build 32 kHz neural-masked audio (preserves crisp 8-16 kHz highs above 16 kHz model cutoff!)
    ph2 = 2.0 * np.pi * FREQS[None, :] * (cal["cam2"]["slope_s"] * np.sin(np.deg2rad(tgt_deg2)) + cal["cam2"]["off_s"])
    FL2_raw = stft_wola(a2[:, 0])
    FR2_raw = stft_wola(a2[:, 1]) / (cal["cam2"]["g_fr_over_fl"][None, :] + 1e-6)
    S2_das = 0.5 * (FL2_raw + FR2_raw * np.exp(-1j * ph2))
    # Above 7.5 kHz, tie mask to 4-7.5 kHz mean mask
    M_full = M_t.copy()
    hi_ref = np.mean(M_t[:, (FREQS >= 3000) & (FREQS <= 7200)], axis=1, keepdims=True)
    M_full[:, FREQS > 7500] = hi_ref
    masked_32k = istft_wola(S2_das * M_full, len(track_32k))
    return score_tgt, est_deg1, est_deg2, masked_32k


def main():
    sdir = Path("recordings/20261130_151739_flashlight_walk_60s")
    out_dir = sdir / "neural_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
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
    cal = calibrate_cameras(a1[:half_s], a2[:half_s],
                            np.where(v1_ok[:half_h], v1_h[:half_h], np.nan),
                            np.where(v2_ok[:half_h], v2_h[:half_h], np.nan))

    # Build the EXACT SAME held-out 30-60s 2-person simultaneous overlap mix (0 dB)!
    sL1, sL2 = slice(int(30.0 * FS), int(32.5 * FS)), slice(int(50.0 * FS), int(52.5 * FS))
    sR1, sR2 = slice(int(40.5 * FS), int(44.5 * FS)), slice(int(59.0 * FS), int(60.0 * FS))
    L_c1 = np.concatenate([a1[sL1], a1[sL2]], axis=0)
    L_c2 = np.concatenate([a2[sL1], a2[sL2]], axis=0)
    R_c1 = np.concatenate([a1[sR1], a1[sR2]], axis=0)
    R_c2 = np.concatenate([a2[sR1], a2[sR2]], axis=0)
    N_mix = min(len(L_c1), len(R_c1))
    L_c1, L_c2 = L_c1[:N_mix], L_c2[:N_mix]
    R_c1, R_c2 = R_c1[:N_mix], R_c2[:N_mix]
    scale_R = (np.sqrt(np.mean(L_c2[:, 0] ** 2)) + 1e-12) / (np.sqrt(np.mean(R_c2[:, 0] ** 2)) + 1e-12)
    R_c1 *= scale_R
    R_c2 *= scale_R
    M_c1, M_c2 = L_c1 + R_c1, L_c2 + R_c2

    write_wav_mono(out_dir / "mix_raw_0dB.wav", M_c2[:, 0] * 3.0)
    write_wav_mono(out_dir / "truth_left.wav", L_c2[:, 0] * 3.0)
    write_wav_mono(out_dir / "truth_right.wav", R_c2[:, 0] * 3.0)

    print("=" * 86)
    print("OPTION 3 TEST: PRETRAINED NEURAL BSS + DUAL-CAM FLASHLIGHT ANGLE SELECTION (Pi 4B CPU)")
    print("Mix: 5.0 s held-out real recording (User Left -18/-22d + User Right +24/+29d, 0 dB mix)")
    print("Pure-math baseline (SRP-PHAT DualGate): AVG SIR = +4.86 dB, SI-SDR = -1.97 dB")
    print("=" * 86)

    models = [
        ("ConvTasNet_sepnoisy_16k (20MB)", "models/convtasnet_sepnoisy_16k/convtasnet_sepnoisy_16k.onnx"),
        ("MossFormer2_SS_16k (228MB)", "models/mossformer2_ss_16k/mossformer2_ss_16k.onnx"),
    ]

    results = {}
    for mlabel, mpath in models:
        print(f"\n--- Running {mlabel} on 5.0 s overlap mix ---")
        sess = make_ort_session(mpath, n_threads=4)
        s0, s1, elapsed, rtf = run_onnx_bss(sess, M_c2[:, 0])
        print(f"  Pi 4B CPU time: {elapsed:.2f} s for 5.0 s audio -> RTF = {rtf:.2f}x real time")

        # Check oracle quality of each separated track against L and R
        sir0L, sdr0L, _, _ = eval_separation(s0, L_c2[:, 0], R_c2[:, 0])
        sir1L, sdr1L, _, _ = eval_separation(s1, L_c2[:, 0], R_c2[:, 0])
        sir0R, sdr0R, _, _ = eval_separation(s0, R_c2[:, 0], L_c2[:, 0])
        sir1R, sdr1R, _, _ = eval_separation(s1, R_c2[:, 0], L_c2[:, 0])
        print(f"  Raw neural track 0: vs Left SIR={sir0L:+.2f} dB (SI-SDR {sdr0L:+.2f}) | vs Right SIR={sir0R:+.2f} dB (SI-SDR {sdr0R:+.2f})")
        print(f"  Raw neural track 1: vs Left SIR={sir1L:+.2f} dB (SI-SDR {sdr1L:+.2f}) | vs Right SIR={sir1R:+.2f} dB (SI-SDR {sdr1R:+.2f})")

        # Now run AUTOMATIC Stereo Flashlight Selection (ZERO oracle knowledge!)
        sc0_L, e0_c1, e0_c2, m0_L = score_track_direction_srp(s0, s1, M_c1, M_c2, -18.5, -22.0, cal)
        sc1_L, e1_c1, e1_c2, m1_L = score_track_direction_srp(s1, s0, M_c1, M_c2, -18.5, -22.0, cal)
        sc0_R, _, _, m0_R = score_track_direction_srp(s0, s1, M_c1, M_c2, +23.5, +28.5, cal)
        sc1_R, _, _, m1_R = score_track_direction_srp(s1, s0, M_c1, M_c2, +23.5, +28.5, cal)

        print(f"  Auto Stereo Angle Estimate: track 0 -> ({e0_c1:+.0f}d, {e0_c2:+.0f}d) | track 1 -> ({e1_c1:+.0f}d, {e1_c2:+.0f}d)")
        pick_L = 0 if sc0_L >= sc1_L else 1
        pick_R = 0 if sc0_R >= sc1_R else 1
        print(f"  Flashlight Auto-Pick: Left (-18/-22d) -> track {pick_L} (scores {sc0_L:+.3f} vs {sc1_L:+.3f}) | "
              f"Right (+24/+29d) -> track {pick_R} (scores {sc0_R:+.3f} vs {sc1_R:+.3f})")

        y_auto_L = s0 if pick_L == 0 else s1
        y_auto_R = s0 if pick_R == 0 else s1
        ym_auto_L = m0_L if pick_L == 0 else m1_L
        ym_auto_R = m0_R if pick_R == 0 else m1_R

        sL, dL, tgL, igL = eval_separation(y_auto_L, L_c2[:, 0], R_c2[:, 0])
        sR, dR, tgR, igR = eval_separation(y_auto_R, R_c2[:, 0], L_c2[:, 0])
        msL, mdL, mtgL, migL = eval_separation(ym_auto_L, L_c2[:, 0], R_c2[:, 0])
        msR, mdR, mtgR, migR = eval_separation(ym_auto_R, R_c2[:, 0], L_c2[:, 0])

        print(f"  => AUTO-SELECTED DIRECT NEURAL (16k):  IsoL SIR={sL:+.2f} dB, IsoR SIR={sR:+.2f} dB | AVG SIR={0.5*(sL+sR):+.2f} dB | AVG SI-SDR={0.5*(dL+dR):+.2f} dB")
        print(f"  => AUTO-SELECTED NEURAL MASK (32k):    IsoL SIR={msL:+.2f} dB, IsoR SIR={msR:+.2f} dB | AVG SIR={0.5*(msL+msR):+.2f} dB | AVG SI-SDR={0.5*(mdL+mdR):+.2f} dB")

        tag = "convtasnet" if "ConvTasNet" in mlabel else "mossformer2"
        write_wav_mono(out_dir / f"{tag}_auto_left_16k.wav", y_auto_L * 3.0)
        write_wav_mono(out_dir / f"{tag}_auto_right_16k.wav", y_auto_R * 3.0)
        write_wav_mono(out_dir / f"{tag}_auto_left_32k_mask.wav", ym_auto_L * 3.0)
        write_wav_mono(out_dir / f"{tag}_auto_right_32k_mask.wav", ym_auto_R * 3.0)

        results[tag] = {
            "elapsed_s": elapsed,
            "rtf": rtf,
            "est_angles": [[e0_c1, e0_c2], [e1_c1, e1_c2]],
            "pick_L": pick_L,
            "pick_R": pick_R,
            "direct_16k": {"sir_L": sL, "sir_R": sR, "avg_sir": 0.5 * (sL + sR), "avg_sisdr": 0.5 * (dL + dR)},
            "mask_32k": {"sir_L": msL, "sir_R": msR, "avg_sir": 0.5 * (msL + msR), "avg_sisdr": 0.5 * (mdL + mdR)},
        }

    (out_dir / "neural_overlap_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved results & WAVs -> {out_dir}")


if __name__ == "__main__":
    main()
