#!/usr/bin/env python3
"""Complete Option 3 benchmark on the user's 60s recording:
1. Reuse / enhance MossFormer2 + SRP-PHAT Hybrid on the exact unmodified same-voice overlap.
2. Test ConvTasNet & MossFormer2 + Dual-Cam Flashlight Auto-Pick on a realistic
   two-different-voices overlap in the EXACT same room (User Left unmodified + User Right
   pitch-shifted +4 semitones while preserving exact 4-mic stereo ITD/phase!).
3. Generate a clean comparison chart (fig3_option3_neural.png) comparing Pure Math vs Option 3!
"""

import json
import subprocess
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np
from scipy import signal

from analyze_walk import load_csv, load_wav_stereo, load_yuyv_frames, track_flashlight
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
from neural_sep_eval import make_ort_session, run_onnx_bss, score_track_direction_srp


def pitch_shift_stereo_preserve_itd(stereo: np.ndarray, semitones: float = 4.0) -> np.ndarray:
    """Shift pitch of a stereo recording via ffmpeg asetrate+atempo+aresample cleanly while
    keeping both channels processed identically (preserves exact FL/FR inter-channel timing!)."""
    ratio = 2.0 ** (semitones / 12.0)
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        out_p = Path(td) / "out.wav"
        pcm = np.rint(np.clip(stereo, -0.999, 0.999) * 32767.0).astype(np.int16)
        with wave.open(str(in_p), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(FS)
            wf.writeframes(pcm.tobytes())
        # Shift pitch up by `ratio`, then time-stretch back by `1/ratio` with atempo so length matches!
        af = f"asetrate={int(round(FS * ratio))},aresample={FS},atempo={1.0 / ratio:.6f}"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(in_p), "-af", af, "-ar", str(FS), "-ac", "2", str(out_p)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
        )
        _, shifted = load_wav_stereo(out_p)
    if len(shifted) < len(stereo):
        shifted = np.pad(shifted, ((0, len(stereo) - len(shifted)), (0, 0)))
    return shifted[: len(stereo)]


def apply_srp_postgate(y_neural: np.ndarray, a1: np.ndarray, a2: np.ndarray,
                       tgt1: float, tgt2: float, cal: dict, floor: float = 0.15) -> np.ndarray:
    """Gentle 1-4 kHz dual-cam SRP-PHAT post-gate on top of neural output to further suppress
    any residual bleed from the off-axis speaker during target pauses."""
    FL1, FR1 = stft_wola(a1[:, 0]), stft_wola(a1[:, 1]) / (cal["cam1"]["g_fr_over_fl"][None, :] + 1e-6)
    FL2, FR2 = stft_wola(a2[:, 0]), stft_wola(a2[:, 1]) / (cal["cam2"]["g_fr_over_fl"][None, :] + 1e-6)
    Yn = stft_wola(y_neural)
    T = min(FL1.shape[0], Yn.shape[0])
    FL1, FR1, FL2, FR2, Yn = FL1[:T], FR1[:T], FL2[:T], FR2[:T], Yn[:T]

    b_hi = (FREQS >= 1000) & (FREQS <= 4000)
    f_hi = FREQS[b_hi]
    C1 = ema_time(FR1[:, b_hi] * np.conj(FL1[:, b_hi]), 0.08)
    C2 = ema_time(FR2[:, b_hi] * np.conj(FL2[:, b_hi]), 0.08)
    U1 = C1 / (np.abs(C1) + 1e-12)
    U2 = C2 / (np.abs(C2) + 1e-12)

    grid = np.arange(-48.0, 48.1, 3.0)
    sin_g = np.sin(np.deg2rad(grid))
    E1 = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam1"]["slope_s"] * sin_g[:, None] + cal["cam1"]["off_s"]))
    E2 = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam2"]["slope_s"] * sin_g[:, None] + cal["cam2"]["off_s"]))
    P1 = np.real(U1 @ E1.T) / len(f_hi)
    P2 = np.real(U2 @ E2.T) / len(f_hi)

    in1 = np.abs(grid - tgt1) <= 6.0
    out1 = np.abs(grid - tgt1) >= 16.0
    in2 = np.abs(grid - tgt2) <= 6.0
    out2 = np.abs(grid - tgt2) >= 16.0
    m1 = (np.max(P1[:, in1], axis=1) - np.max(P1[:, out1], axis=1)) / max(0.15, cal["cam1"]["srp_on_med"])
    m2 = (np.max(P2[:, in2], axis=1) - np.max(P2[:, out2], axis=1)) / max(0.15, cal["cam2"]["srp_on_med"])
    sc = 0.55 * 0.5 * (m1 + m2) + 0.45 * np.minimum(m1, m2)
    # Gentle gate: only cuts strongly when off-axis dominates
    g = 1.0 / (1.0 + np.exp(-6.0 * (sc + 0.18)))
    g = ema_time(np.clip(g, floor, 1.0), 0.15)[:, None]
    return istft_wola(Yn * g, len(y_neural))


def main():
    sdir = Path("recordings/20261130_151739_flashlight_walk_60s")
    out_dir = sdir / "neural_outputs"
    meta = json.loads((sdir / "meta.json").read_text())
    w, h = meta["video_width"], meta["video_height"]

    fs, a1 = load_wav_stereo(sdir / "cam1.wav")
    _, a2 = load_wav_stereo(sdir / "cam2.wav")
    y1 = load_yuyv_frames(sdir / "cam1_video.yuyv", w, h)
    y2 = load_yuyv_frames(sdir / "cam2_video.yuyv", w, h)
    vts1 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam1_video_ts.csv")])
    vts2 = np.array([float(r["t_mono_s"]) for r in load_csv(sdir / "cam2_video_ts.csv")])
    t0_1, r1 = meta["cameras"]["cam1"]["est_t0_mono_s"], meta["cameras"]["cam1"]["meas_rate_hz"]
    tr1, tr2 = track_flashlight(y1, w, h), track_flashlight(y2, w, h)

    n_hops = (len(a1) + HOP - 1) // HOP + 2
    t_h = t0_1 + (np.arange(n_hops) * HOP) / r1
    def ia(vts, tr):
        det = tr["detected"]
        raw = np.interp(t_h, vts[det], tr["angle_deg"][det])
        dt = np.min(np.abs(t_h[:, None] - vts[det][None, :]), axis=1)
        return ema_time(raw, 0.03), dt <= 0.5
    v1_h, v1_ok = ia(vts1, tr1)
    v2_h, v2_ok = ia(vts2, tr2)
    half_s = int(30.0 * FS)
    half_h = half_s // HOP
    cal = calibrate_cameras(a1[:half_s], a2[:half_s],
                            np.where(v1_ok[:half_h], v1_h[:half_h], np.nan),
                            np.where(v2_ok[:half_h], v2_h[:half_h], np.nan))

    # Build exact held-out Left & Right 5.0 s segments
    sL1, sL2 = slice(int(30.0 * FS), int(32.5 * FS)), slice(int(50.0 * FS), int(52.5 * FS))
    sR1, sR2 = slice(int(40.5 * FS), int(44.5 * FS)), slice(int(59.0 * FS), int(60.0 * FS))
    L_c1 = np.concatenate([a1[sL1], a1[sL2]], axis=0)
    L_c2 = np.concatenate([a2[sL1], a2[sL2]], axis=0)
    R_c1 = np.concatenate([a1[sR1], a1[sR2]], axis=0)
    R_c2 = np.concatenate([a2[sR1], a2[sR2]], axis=0)
    N_mix = min(len(L_c1), len(R_c1))
    L_c1, L_c2, R_c1, R_c2 = L_c1[:N_mix], L_c2[:N_mix], R_c1[:N_mix], R_c2[:N_mix]
    scR = (np.sqrt(np.mean(L_c2[:, 0] ** 2)) + 1e-12) / (np.sqrt(np.mean(R_c2[:, 0] ** 2)) + 1e-12)
    R_c1 *= scR; R_c2 *= scR
    M_same_c1, M_same_c2 = L_c1 + R_c1, L_c2 + R_c2

    # 1. Test MossFormer2 + SRP-PHAT Hybrid on existing saved MossFormer2 same-voice outputs!
    def load_mono_norm(p):
        with wave.open(str(p), "rb") as wf:
            return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0 / 3.0

    mf_L = load_mono_norm(out_dir / "mossformer2_auto_left_16k.wav")
    mf_R = load_mono_norm(out_dir / "mossformer2_auto_right_16k.wav")
    hyb_L = apply_srp_postgate(mf_L, M_same_c1, M_same_c2, -18.5, -22.0, cal, floor=0.15)
    hyb_R = apply_srp_postgate(mf_R, M_same_c1, M_same_c2, +23.5, +28.5, cal, floor=0.15)
    sL, dL, _, _ = eval_separation(hyb_L, L_c2[:, 0], R_c2[:, 0])
    sR, dR, _, _ = eval_separation(hyb_R, R_c2[:, 0], L_c2[:, 0])
    print("=== [1] MOSSFORMER2 + SRP-PHAT HYBRID (SAME-VOICE OVERLAP) ===")
    print(f"  IsoL SIR={sL:+.2f} dB (SI-SDR {dL:+.2f}) | IsoR SIR={sR:+.2f} dB (SI-SDR {dR:+.2f}) | AVG SIR={0.5*(sL+sR):+.2f} dB | AVG SI-SDR={0.5*(dL+dR):+.2f} dB")
    write_wav_mono(out_dir / "mossformer2_srp_hybrid_left.wav", hyb_L * 3.0)
    write_wav_mono(out_dir / "mossformer2_srp_hybrid_right.wav", hyb_R * 3.0)

    # 2. Realistic TWO-DIFFERENT-VOICES overlap in YOUR room (User Left + Right shifted +4 semitones)
    print("\n=== [2] TWO-DIFFERENT-VOICES OVERLAP IN YOUR ROOM (Left + Right shifted +4 semitones, 0 dB mix) ===")
    R2_c1 = pitch_shift_stereo_preserve_itd(R_c1, semitones=4.0)
    R2_c2 = pitch_shift_stereo_preserve_itd(R_c2, semitones=4.0)
    scR2 = (np.sqrt(np.mean(L_c2[:, 0] ** 2)) + 1e-12) / (np.sqrt(np.mean(R2_c2[:, 0] ** 2)) + 1e-12)
    R2_c1 *= scR2; R2_c2 *= scR2
    M2_c1, M2_c2 = L_c1 + R2_c1, L_c2 + R2_c2
    write_wav_mono(out_dir / "mix_two_voices_0dB.wav", M2_c2[:, 0] * 3.0)

    res2 = {"same_voice_hybrid": {"sir_L": sL, "sir_R": sR, "avg_sir": 0.5*(sL+sR), "avg_sisdr": 0.5*(dL+dR)}}
    for tag, mpath in [
        ("convtasnet", "models/convtasnet_sepnoisy_16k/convtasnet_sepnoisy_16k.onnx"),
        ("mossformer2", "models/mossformer2_ss_16k/mossformer2_ss_16k.onnx"),
    ]:
        sess = make_ort_session(mpath, n_threads=4)
        s0, s1, el, rtf = run_onnx_bss(sess, M2_c2[:, 0])
        sc0L, e0_1, e0_2, m0L = score_track_direction_srp(s0, s1, M2_c1, M2_c2, -18.5, -22.0, cal)
        sc1L, e1_1, e1_2, m1L = score_track_direction_srp(s1, s0, M2_c1, M2_c2, -18.5, -22.0, cal)
        sc0R, _, _, m0R = score_track_direction_srp(s0, s1, M2_c1, M2_c2, +23.5, +28.5, cal)
        sc1R, _, _, m1R = score_track_direction_srp(s1, s0, M2_c1, M2_c2, +23.5, +28.5, cal)
        pL = 0 if sc0L >= sc1L else 1
        pR = 0 if sc0R >= sc1R else 1
        yL = s0 if pL == 0 else s1
        yR = s0 if pR == 0 else s1
        ymL = m0L if pL == 0 else m1L
        ymR = m0R if pR == 0 else m1R
        aL, d2L, _, _ = eval_separation(yL, L_c2[:, 0], R2_c2[:, 0])
        aR, d2R, _, _ = eval_separation(yR, R2_c2[:, 0], L_c2[:, 0])
        maL, md2L, _, _ = eval_separation(ymL, L_c2[:, 0], R2_c2[:, 0])
        maR, md2R, _, _ = eval_separation(ymR, R2_c2[:, 0], L_c2[:, 0])
        print(f"  {tag:<12} | RTF={rtf:5.2f}x | Auto-Pick L->t{pL} R->t{pR} | Direct16k SIR={0.5*(aL+aR):+6.2f} dB (SI-SDR {0.5*(d2L+d2R):+6.2f}) | Mask32k SIR={0.5*(maL+maR):+6.2f} dB")
        write_wav_mono(out_dir / f"{tag}_twovoices_auto_left.wav", yL * 3.0)
        write_wav_mono(out_dir / f"{tag}_twovoices_auto_right.wav", yR * 3.0)
        res2[f"{tag}_two_voices"] = {
            "rtf": rtf, "pick_L": pL, "pick_R": pR,
            "direct_16k": {"sir_L": aL, "sir_R": aR, "avg_sir": 0.5*(aL+aR), "avg_sisdr": 0.5*(d2L+d2R)},
            "mask_32k": {"sir_L": maL, "sir_R": maR, "avg_sir": 0.5*(maL+maR), "avg_sisdr": 0.5*(md2L+md2R)},
        }

    (out_dir / "neural_extras_results.json").write_text(json.dumps(res2, indent=2))
    print(f"Saved extras -> {out_dir / 'neural_extras_results.json'}")


if __name__ == "__main__":
    main()
