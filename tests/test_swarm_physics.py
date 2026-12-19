"""Automated unit, synthetic ground-truth, edge-case, and artifact tests for BetterMic."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from nara_wpe.utils import istft, stft
from nara_wpe.wpe import wpe as nara_wpe_cpu

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "processing"
if str(PROC_DIR) not in sys.path:
    sys.path.insert(0, str(PROC_DIR))

from swarm_geometry import (
    C_SOUND,
    PhoneRecord,
    RoomAcoustics,
    TrajectoryResult,
    _gcc_phat_subsample,
    _rts_kalman_smooth_3d,
    _sinc_resample_phone,
    compute_all_phone_quiet_mask,
    detect_multiphone_impulses,
    detect_sharp_impulses,
    notch_single_phone_tonals,
    solve_3d_acoustic_slam,
    track_3d_trajectory,
)
from swarm_reconstruct import (
    _cepstral_smooth_gain,
    _gpu_lopo_score_candidate,
    _min_phase_transfer,
    _transparent_peak_limiter,
    _wpe_gpu_block,
    apply_close_mic_voice_model,
    geometric_steered_mvdr_gpu,
    gpu_multichannel_ctf_deconv,
    separate_speakers_wespeaker_hybrid,
    spatial_rt60_mmse_lsa,
    zone_local_multiphone_wpe,
)


class TestSwarmPhysics(unittest.TestCase):
    def test_gcc_phat_sub_sample_accuracy(self) -> None:
        rng = np.random.default_rng(42)
        sr = 48000
        n = 16384
        base = rng.standard_normal(n).astype(np.float64)
        # Shift by exact fractional delay +23.4 samples using frequency-domain linear phase
        delay_samp = 23.4
        freqs = np.fft.rfftfreq(n)
        shifted = np.fft.irfft(np.fft.rfft(base) * np.exp(-2j * np.pi * freqs * delay_samp), n=n)
        # _gcc_phat_subsample(a, b) returns positive tau when a lags b
        tau_s, snr = _gcc_phat_subsample(shifted, base, sr, max_lag_samp=int(0.01 * sr))
        est_samp = tau_s * sr
        self.assertGreater(snr, 20.0)
        self.assertAlmostEqual(est_samp, delay_samp, delta=0.25)

    def test_detect_sharp_impulses_and_silence_edge(self) -> None:
        sr = 48000
        # Edge case: pure silence must return empty list without error
        self.assertEqual(detect_sharp_impulses(np.zeros(sr * 3, dtype=np.float32), sr), [])

        rng = np.random.default_rng(7)
        sig = (rng.standard_normal(sr * 5) * 1e-4).astype(np.float32)
        true_times = [1.2, 3.6]
        for t_c in true_times:
            idx = int(t_c * sr)
            sig[idx : idx + 24] += (0.5 * np.exp(-np.arange(24) / 6.0)).astype(np.float32)
        peaks_s = detect_sharp_impulses(sig, sr)
        self.assertEqual(len(peaks_s), 2)
        for p_s, t_c in zip(peaks_s, true_times):
            self.assertAlmostEqual(p_s, t_c, delta=0.03)

    def test_rts_kalman_smoother_reduces_noise_and_handles_dropouts(self) -> None:
        rng = np.random.default_rng(11)
        n_t = 120
        dt = 0.1
        t = np.arange(n_t) * dt
        truth = np.column_stack([np.cos(0.4 * t), np.sin(0.4 * t), np.full(n_t, 1.4)])
        noisy = truth + rng.normal(0.0, 0.35, size=truth.shape)
        conf = np.ones(n_t, dtype=np.float64)
        # Simulate complete observation dropout in the middle
        conf[45:60] = 0.0
        noisy[45:60] = 9.0
        smooth, vel = _rts_kalman_smooth_3d(noisy, conf, dt=dt)
        self.assertTrue(np.all(np.isfinite(smooth)))
        self.assertTrue(np.all(np.isfinite(vel)))
        valid = conf > 0
        raw_rmse = float(np.sqrt(np.mean((noisy[valid] - truth[valid]) ** 2)))
        sm_rmse = float(np.sqrt(np.mean((smooth[valid] - truth[valid]) ** 2)))
        self.assertLess(sm_rmse, raw_rmse * 0.55)
        # During dropout, smoother must interpolate cleanly instead of jumping to outlier 9.0
        dropout_err = float(np.max(np.abs(smooth[45:60] - truth[45:60])))
        self.assertLess(dropout_err, 0.8)

    def test_wpe_gpu_block_dereverberation_gain(self) -> None:
        rng = np.random.default_rng(123)
        sr = 16000
        n_ch = 4
        dur_s = 6.0
        n_s = int(sr * dur_s)
        # Sparse speech-like bursts (envelopes modulated noise) convolved with 0.40 s exponential RIR
        src = np.zeros(n_s, dtype=np.float64)
        for k in range(6):
            st = int((0.4 + k * 0.9) * sr)
            en = st + int(0.35 * sr)
            src[st:en] = rng.standard_normal(en - st) * np.hanning(en - st)

        rir_len = int(0.45 * sr)
        t_rir = np.arange(rir_len) / sr
        env = np.exp(-6.9078 * t_rir / 0.40)  # RT60 = 0.40 s
        mix = np.zeros((n_ch, n_s), dtype=np.float32)
        direct_ref = np.zeros(n_s, dtype=np.float64)
        for c in range(n_ch):
            h = rng.standard_normal(rir_len) * env * 0.25
            h[:16] = 0.0
            h[8 + c] = 1.0  # crisp direct path
            y_c = np.convolve(src, h)[:n_s]
            mix[c] = y_c.astype(np.float32)
            if c == 0:
                direct_ref = np.convolve(src, np.eye(1, 16, 8 + c)[0])[:n_s]

        Y_cft = np.stack([stft(mix[c], size=512, shift=128).T for c in range(n_ch)], axis=1)  # (F, C, T)
        Z_gpu = _wpe_gpu_block(Y_cft, taps=14, delay=2, iterations=4, diag_load=1e-5, power_floor_rel=1e-4)
        self.assertTrue(np.all(np.isfinite(Z_gpu)))
        y_out = istft(Z_gpu[:, 0, :].T, size=512, shift=128)[:n_s]

        # Measure energy reduction strictly in late reverberation tails (60..300 ms after bursts end)
        tail_mask = np.zeros(n_s, dtype=bool)
        act_mask = np.abs(direct_ref) > 0.05
        for k in range(6):
            tail_st = int((0.4 + k * 0.9 + 0.35 + 0.05) * sr)
            tail_en = tail_st + int(0.25 * sr)
            tail_mask[tail_st:tail_en] = True

        in_drr = 10.0 * np.log10(np.mean(mix[0, act_mask] ** 2) / (np.mean(mix[0, tail_mask] ** 2) + 1e-16))
        out_drr = 10.0 * np.log10(np.mean(y_out[act_mask] ** 2) / (np.mean(y_out[tail_mask] ** 2) + 1e-16))
        gain_db = out_drr - in_drr
        self.assertGreater(gain_db, 7.0)

        # Verify against stock nara_wpe reference on the same block
        Z_ref = nara_wpe_cpu(Y_cft.transpose(0, 1, 2), taps=14, delay=2, iterations=3)
        y_ref = istft(Z_ref[:, 0, :].T, size=512, shift=128)[:n_s]
        ref_drr = 10.0 * np.log10(np.mean(y_ref[act_mask] ** 2) / (np.mean(y_ref[tail_mask] ** 2) + 1e-16))
        self.assertGreaterEqual(out_drr, ref_drr - 1.5)

    def test_spatial_rt60_mmse_lsa_attenuation_and_silence_edge(self) -> None:
        sr = 48000
        nfft, hop = 1024, 256
        acoustics = RoomAcoustics(
            clap_times_trim_s=[],
            clap_pos_enu=np.zeros((0, 3), dtype=np.float64),
            clap_drr_5ms_db=[],
            clap_rt60_broad_s=[],
            rt60_by_band_s={"125-300": 0.55, "300-700": 0.50, "700-1500": 0.48, "1500-3500": 0.45, "3500-8000": 0.40},
            rt60_broad_s=0.50,
            edt_broad_s=0.35,
            drr_median_db=-3.0,
            critical_dist_m=3.0,
            early_reflections_ms=[],
            diffuse_eq_freqs_hz=np.linspace(0, 24000, 32),
            diffuse_eq_gain_db=np.zeros((1, 3, 32), dtype=np.float32),
        )
        traj = TrajectoryResult(
            times_trim_s=np.linspace(0.0, 2.0, 20),
            pos_raw_enu=np.zeros((20, 3)),
            pos_smooth_enu=np.tile([0.0, 2.0, 1.4], (20, 1)),
            vel_smooth_mps=np.zeros((20, 3)),
            confidence=np.ones(20),
            nearest_phone_idx=np.zeros(20, dtype=int),
            nearest_dist_m=np.full(20, 2.0),
            active_mask=np.ones(20, dtype=bool),
        )
        F_bins, T_fr = nfft // 2 + 1, 200

        # Edge case 1: pure zero silence -> zero NaN/Inf
        Z_zero = spatial_rt60_mmse_lsa(
            np.zeros((F_bins, T_fr), dtype=np.complex64),
            np.zeros((F_bins, T_fr), dtype=np.float32),
            np.zeros(F_bins, dtype=np.float32),
            acoustics,
            traj,
            sr=sr,
        )
        self.assertTrue(np.all(np.isfinite(Z_zero)))

        # Functional test: impulse at frame 20 with exponential tail -> late tail suppressed > direct onset
        Y = np.zeros((F_bins, T_fr), dtype=np.complex64)
        for t_i in range(20, T_fr):
            amp = float(np.exp(-0.08 * (t_i - 20)))
            Y[:, t_i] = amp * (1.0 + 0.0j)
        P_diff = (np.abs(Y) ** 2).astype(np.float32)
        P_noise = np.full(F_bins, 1e-6, dtype=np.float32)
        Z_out = spatial_rt60_mmse_lsa(Y, P_diff, P_noise, acoustics, traj, sr=sr)
        self.assertTrue(np.all(np.isfinite(Z_out)))
        onset_ratio = float(np.mean(np.abs(Z_out[:, 20:23])) / (np.mean(np.abs(Y[:, 20:23])) + 1e-12))
        tail_ratio = float(np.mean(np.abs(Z_out[:, 45:65])) / (np.mean(np.abs(Y[:, 45:65])) + 1e-12))
        self.assertGreater(onset_ratio, tail_ratio * 1.4)

    def test_close_mic_voice_model_level_stabilization_and_empty_mask(self) -> None:
        sr = 48000
        dur_s = 6.0
        n_s = int(sr * dur_s)
        t = np.arange(n_s) / sr
        t_20 = np.arange(int(dur_s / 0.02)) * 0.02

        # Edge case: empty speaker mask -> clean zero waveform, zero NaN
        out_empty, st_empty = apply_close_mic_voice_model(
            np.zeros(n_s, dtype=np.float32), np.zeros_like(t_20, dtype=np.float32), 200.0, sr=sr
        )
        self.assertEqual(len(out_empty), n_s)
        self.assertTrue(np.all(np.isfinite(out_empty)))
        self.assertEqual(st_empty["active_s"], 0.0)

        # Functional test: two harmonic voice turns differing by 18 dB (near vs far room)
        sig = np.zeros(n_s, dtype=np.float32)
        mask = np.zeros_like(t_20, dtype=np.float32)
        voice = (0.6 * np.sin(2 * np.pi * 180 * t) + 0.3 * np.sin(2 * np.pi * 540 * t) + 0.15 * np.sin(2 * np.pi * 1400 * t))
        # Turn 1 (loud near-mic): 0.5..2.0 s at amplitude 0.25
        sig[int(0.5 * sr) : int(2.0 * sr)] = (0.25 * voice[int(0.5 * sr) : int(2.0 * sr)]).astype(np.float32)
        mask[(t_20 >= 0.5) & (t_20 <= 2.0)] = 1.0
        # Turn 2 (quiet next-room): 3.2..4.8 s at amplitude 0.031 (-18 dB quieter!)
        sig[int(3.2 * sr) : int(4.8 * sr)] = (0.031 * voice[int(3.2 * sr) : int(4.8 * sr)]).astype(np.float32)
        mask[(t_20 >= 3.2) & (t_20 <= 4.8)] = 1.0

        out, st = apply_close_mic_voice_model(sig, mask, spk_f0_hz=180.0, sr=sr, target_rms_db=-20.0)
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertLessEqual(float(np.max(np.abs(out))), 0.85)  # respects -1.5 dBFS limiter
        self.assertGreater(st["turn_rms_std_before_db"], 7.0)
        self.assertLess(st["turn_rms_std_after_db"], 1.5)

    def test_synthetic_3d_slam_recovers_known_geometry_and_clocks(self) -> None:
        rng = np.random.default_rng(99)
        sr = 48000
        dur_s = 12.0
        n_s = int(sr * dur_s)

        # Ground-truth 5-phone 3D array (meters) and unknown recording start offsets (seconds)
        true_phones = np.array([
            [-0.9, -0.3, 0.0],
            [-0.3, 0.25, 0.05],
            [0.25, -0.15, -0.05],
            [0.85, 0.2, 0.0],
            [0.0, -0.95, 0.08],
        ], dtype=np.float64)
        true_phones -= true_phones.mean(axis=0, keepdims=True)
        true_offsets_s = np.array([0.0, 0.042, -0.037, 0.019, -0.024], dtype=np.float64)

        # 16 synthetic broadband acoustic bursts walking around the room
        n_ev = 16
        angles = np.linspace(0.0, 2.0 * np.pi, n_ev, endpoint=False)
        true_sources = np.column_stack([
            1.9 * np.cos(angles),
            1.9 * np.sin(angles),
            0.55 + 0.15 * np.sin(2.0 * angles),
        ])
        ev_times = np.linspace(1.2, 10.6, n_ev)

        # Synthesize clean multi-phone waveforms with exact physical propagation delay + Sabine 1/r attenuation
        phones: list[PhoneRecord] = []
        bursts = [
            rng.standard_normal(int(0.32 * sr)) * np.hanning(int(0.32 * sr))
            for _ in range(n_ev)
        ]
        for i in range(len(true_phones)):
            wav = (rng.standard_normal(n_s) * 1e-4).astype(np.float64)
            for k, t_ev in enumerate(ev_times):
                dist_m = float(np.linalg.norm(true_sources[k] - true_phones[i]))
                t_arr = t_ev + dist_m / C_SOUND + true_offsets_s[i]
                amp = 0.25 / np.sqrt(dist_m**2 + 0.16)
                s_idx = int(round(t_arr * sr))
                frac = t_arr * sr - s_idx
                b = bursts[k]
                # Sub-sample fractional delay via Fourier shift
                f_b = np.fft.rfftfreq(len(b))
                b_sh = np.fft.irfft(np.fft.rfft(b) * np.exp(-2j * np.pi * f_b * frac), n=len(b))
                if 0 <= s_idx and s_idx + len(b_sh) < n_s:
                    wav[s_idx : s_idx + len(b_sh)] += amp * b_sh
            audio3 = np.stack([wav, wav, wav], axis=1).astype(np.float32)
            phones.append(
                PhoneRecord(
                    name=f"syn-{i}",
                    short_name=f"syn{i}",
                    path=Path("/dev/null"),
                    audio=audio3,
                    sr=sr,
                    ppm_hw=0.0,
                    ts_max_resid_ms=0.0,
                    meta={},
                    R_p2w=np.eye(3),
                    top_dir_w=np.array([1.0, 0.0, 0.0]),
                    screen_dir_w=np.array([0.0, 0.0, 1.0]),
                    mic_len_m=0.145,
                    is_flat=False,
                )
            )

        geom, synced, trim_bounds = solve_3d_acoustic_slam(phones, ref_idx=0, n_restarts=16, seed=42)
        self.assertLess(geom.tdoa_median_ms, 0.15)
        self.assertEqual(synced.shape[0], 5)
        self.assertEqual(synced.shape[2], 3)

        # Pairwise phone distances are invariant to rigid rotation/reflection/translation!
        d_true, d_est = [], []
        for i in range(5):
            for j in range(i + 1, 5):
                d_true.append(float(np.linalg.norm(true_phones[i] - true_phones[j])))
                d_est.append(float(np.linalg.norm(geom.phone_pos_enu[i] - geom.phone_pos_enu[j])))
        dist_err_m = float(np.median(np.abs(np.array(d_est) - np.array(d_true))))
        self.assertLess(dist_err_m, 0.15)

        # Total recovered hardware offset = (-coarse_shift_samp / sr) + fine clock_offset_s
        off_true_zm = true_offsets_s - np.mean(true_offsets_s)
        total_est_s = (-geom.coarse_shift_samp / sr) + geom.clock_offset_s
        off_est_zm = total_est_s - np.mean(total_est_s)
        clk_err_ms = float(np.max(np.abs(off_est_zm - off_true_zm)) * 1000.0)
        self.assertLess(clk_err_ms, 0.50)

        # Verify resampled synced wavefield aligns to exact physical propagation delay (d_i - d_0)/c!
        w_ref = synced[0, :, 1]
        pk_ref = int(np.argmax(np.abs(w_ref)))
        w0 = max(0, pk_ref - int(0.15 * sr))
        w1 = min(synced.shape[1], pk_ref + int(0.20 * sr))
        t_pk_s = (pk_ref + trim_bounds[0]) / sr
        best_ev = int(np.argmin(np.abs(ev_times - t_pk_s)))
        for i in range(1, 5):
            tau_meas_s, snr_m = _gcc_phat_subsample(synced[i, w0:w1, 1], synced[0, w0:w1, 1], sr, int(0.02 * sr))
            tau_phys_s = (
                float(np.linalg.norm(true_sources[best_ev] - true_phones[i]))
                - float(np.linalg.norm(true_sources[best_ev] - true_phones[0]))
            ) / C_SOUND
            self.assertGreater(snr_m, 15.0)
            self.assertAlmostEqual(tau_meas_s * 1000.0, tau_phys_s * 1000.0, delta=0.40)

    def test_generated_v5_outputs_and_report_integrity(self) -> None:
        out_dir = ROOT / "recordings" / "swarm_out"
        report_path = out_dir / "report.json"
        if not report_path.exists():
            self.skipTest("report.json not yet generated")
        rep = json.loads(report_path.read_text())
        self.assertEqual(rep.get("pipeline_version"), "v5")
        self.assertLess(rep["stage1_geometry"]["tdoa_median_ms"], 0.05)
        self.assertGreater(rep["stage1_geometry"]["blind_imu_corr"], 0.75)
        self.assertGreater(rep["stage1_geometry"]["joint_imu_corr"], 0.85)
        self.assertGreater(rep["stage1_geometry"]["sabine_ild_corr"], 0.78)
        d_raw = rep["stage4_dereverb_claps"]["raw"]["drr_late_db"]
        d_der = rep["stage4_dereverb_claps"]["derev_pure_physics"]["drr_late_db"]
        self.assertGreater(d_der - d_raw, 12.0)
        d5_raw = rep["stage4_dereverb_claps"]["raw"]["drr_5ms_db"]
        d5_der = rep["stage4_dereverb_claps"]["derev_pure_physics"]["drr_5ms_db"]
        self.assertGreater(d5_der - d5_raw, 3.0)

        # Verify F5 caught ec53e7 ~1 kHz tonal whine and Stage 2 found flat boundary mic 3ee5bf
        tonals = rep["stage1_geometry"]["notched_tonals_hz"]
        self.assertIn("pixel4-ec53e7", tonals)
        self.assertTrue(any(985.0 <= fq <= 1020.0 for fq in tonals["pixel4-ec53e7"]))
        self.assertEqual(rep["stage2_acoustics"]["boundary_ref_phone"], "pixel4-3ee5bf")

        # Verify ONLY clean final files exist in swarm_out (no old 01_..16_ progress clutter!)
        old_clutter = list(out_dir.glob("[0-1][0-9]_*.wav"))
        self.assertEqual(old_clutter, [], f"Leftover intermediate WAVs: {old_clutter}")
        self.assertFalse((out_dir / "listen").exists(), "Leftover listen/ scratch directory")

        wav_names = [
            "original_single_phone.wav",
            "speaker_1.wav",
            "speaker_2.wav",
        ]
        lengths = set()
        for fn in wav_names:
            p = out_dir / fn
            self.assertTrue(p.exists(), f"Missing {fn}")
            info = sf.info(str(p))
            self.assertEqual(info.samplerate, 48000)
            self.assertEqual(info.subtype, "PCM_24")
            x, _ = sf.read(str(p), dtype="float32")
            lengths.add(len(x))
            self.assertTrue(np.all(np.isfinite(x)), f"Non-finite values in {fn}")
            self.assertLessEqual(float(np.max(np.abs(x))), 0.99, f"Clipping in {fn}")
            self.assertGreater(float(np.max(np.abs(x))), 0.10, f"Silent output in {fn}")
        self.assertEqual(len(lengths), 1, "All final WAVs must be exact same sample length")

        # Verify Stage 2 multi-phone consensus caught all 5 natural claps & phone array stayed compact
        self.assertGreaterEqual(rep["stage2_acoustics"]["n_natural_claps"], 5)
        self.assertGreaterEqual(rep["stage1_geometry"]["critical_dist_m"], 0.6)
        self.assertLessEqual(rep["stage1_geometry"]["critical_dist_m"], 8.0)
        max_phone_r = max(
            float(np.linalg.norm(info["enu_m"])) for info in rep["stage1_geometry"]["phones"].values()
        )
        self.assertLess(max_phone_r, 3.0, f"Phone radius drifted unphysically: {max_phone_r:.2f} m")
        self.assertLess(rep["stage1_geometry"]["heldout_val_tdoa_median_ms"], 0.08)

        # Verify claps are smoothly crest-tamed without clipping or hard-zero mute holes
        trk1, _ = sf.read(str(out_dir / "speaker_1.wav"), dtype="float32")
        is_cont_follow = rep.get("continuous_follow", {}).get("mode") == "continuous_3d_spatial_follow"
        clap_ceil = 0.55 if is_cont_follow else 0.15
        claps_exp = rep.get("clap_times_export_s", [])
        if len(claps_exp) >= 2:
            c2 = claps_exp[1]
            c2_pk = float(np.max(np.abs(trk1[int((c2 - 0.03) * 48000) : int((c2 + 0.05) * 48000)])))
            self.assertLess(c2_pk, clap_ceil, f"Clap 2 untamed in speaker_1.wav (peak={c2_pk:.2f})")
        if len(claps_exp) >= 5:
            c_end = claps_exp[-2]
            ce_pk = float(np.max(np.abs(trk1[int((c_end - 0.03) * 48000) : int((claps_exp[-1] + 0.08) * 48000)])))
            self.assertLess(ce_pk, clap_ceil, f"End claps untamed in speaker_1.wav (peak={ce_pk:.2f})")

        # Verify all next-room Speaker 2 turns survive cleanly with strong isolation & zero hard cutoffs
        trk2, _ = sf.read(str(out_dir / "speaker_2.wav"), dtype="float32")
        s2_segs = rep["stage5_diarization"]["spk2_segments_s"]
        self.assertGreaterEqual(len(s2_segs), 2, f"Expected >=2 Speaker 2 turns, got {s2_segs}")
        for ta, tb in s2_segs:
            seg_pk = float(np.max(np.abs(trk2[int(max(0.0, ta) * 48000) : int(tb * 48000)])))
            self.assertGreater(seg_pk, 0.18, f"Speaker 2 segment [{ta},{tb}] too quiet (peak={seg_pk:.2f})")
        if is_cont_follow:
            w60 = int(0.060 * 48000)
            for nm_chk, sig_chk in (("speaker_1.wav", trk1), ("speaker_2.wav", trk2)):
                min_w_rms = float(np.min(np.sqrt(np.mean(sig_chk[: (len(sig_chk) // w60) * w60].reshape(-1, w60) ** 2, axis=1))))
                self.assertGreater(min_w_rms, 1e-5, f"{nm_chk} has a hard-zero mute cutoff (min_rms={min_w_rms:.2e})")
            self.assertGreater(rep["outputs"]["speaker_1.wav"]["crosstalk_isolation_db"], 25.0)
            self.assertGreater(rep["outputs"]["speaker_2.wav"]["crosstalk_isolation_db"], 8.0)

        # Verify LOPO linear re-synthesis proves zero deleted/hallucinated words
        lopo = rep["lopo_linear_resynthesis"]
        self.assertGreater(lopo["broadband_median_env_corr"], 0.65)
        self.assertGreater(lopo["strict_lopo_6to1"]["median_fir_env_corr"], 0.65)

        # Verify clean 2-player index.html exists and obeys UI conciseness rules
        html = (out_dir / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("mode", html.lower())
        self.assertIn("original_single_phone.wav", html)
        self.assertIn("speaker_1.wav", html)
        self.assertIn("speaker_2.wav", html)

    def test_sinc_resampler_hf_passband_18khz(self) -> None:
        sr = 48000
        n = sr
        t = np.arange(n, dtype=np.float64) / sr
        sine18 = np.sin(2.0 * np.pi * 18000.0 * t).astype(np.float32)[:, None]
        out = _sinc_resample_phone(sine18, np.arange(n, dtype=np.float64), shift_samp=0.5, rel_ppm=0.0, num_taps=64)
        mid = slice(2000, n - 2000)
        droop_db = float(20.0 * np.log10(np.sqrt(np.mean(out[mid] ** 2)) / np.sqrt(np.mean(sine18[mid] ** 2))))
        # 64-tap Kaiser-sinc loses <0.05 dB at 18 kHz (vs -5 dB for Catmull-Rom)
        self.assertGreater(droop_db, -0.05)

    def test_notch_single_phone_tonals_removes_1khz_whine_without_touching_peers(self) -> None:
        rng = np.random.default_rng(31)
        sr = 48000
        n = sr * 6
        t = np.arange(n, dtype=np.float64) / sr
        wf = (rng.standard_normal((4, n, 3)) * 1e-3).astype(np.float32)
        # Inject persistent 1002 Hz hardware whine on Phone 2 ONLY (+20 dB above narrowband floor)
        tone = (3e-3 * np.sin(2.0 * np.pi * 1002.0 * t)).astype(np.float32)
        wf[2] += tone[:, None]
        phones = [
            PhoneRecord(
                name=f"p-{i}", short_name=f"p{i}", path=Path("/dev/null"), audio=np.zeros((1, 3), np.float32),
                sr=sr, ppm_hw=0.0, ts_max_resid_ms=0.0, meta={}, R_p2w=np.eye(3),
                top_dir_w=np.array([1.0, 0.0, 0.0]), screen_dir_w=np.array([0.0, 0.0, 1.0]),
                mic_len_m=0.142, is_flat=False,
            )
            for i in range(4)
        ]
        cleaned, notched = notch_single_phone_tonals(wf, phones, sr=sr)
        self.assertIn("p-2", notched)
        self.assertTrue(any(990.0 <= f0 <= 1015.0 for f0 in notched["p-2"]))
        self.assertNotIn("p-0", notched)
        self.assertNotIn("p-1", notched)
        self.assertNotIn("p-3", notched)
        # Verify >12 dB attenuation right at 1002 Hz on Phone 2
        from scipy.signal import welch
        f, p_before = welch(wf[2, :, 1], fs=sr, nperseg=16384)
        _, p_after = welch(cleaned[2, :, 1], fs=sr, nperseg=16384)
        k1 = int(np.argmin(np.abs(f - 1002.0)))
        atten_db = float(10.0 * np.log10((p_before[k1] + 1e-20) / (p_after[k1] + 1e-20)))
        self.assertGreater(atten_db, 12.0)

    def test_all_phone_quiet_mask_excludes_single_phone_room2_speech(self) -> None:
        rng = np.random.default_rng(55)
        sr = 48000
        n = sr * 6
        wf = (rng.standard_normal((5, n, 3)) * 1e-4).astype(np.float32)
        # Inject Room-2 speaker burst on Phone 0 ONLY during 2.0..3.5 s (Phones 1..4 stay quiet!)
        t = np.arange(int(1.5 * sr)) / sr
        burst = (5e-3 * np.sin(2.0 * np.pi * 650.0 * t)).astype(np.float32)
        wf[0, int(2.0 * sr) : int(3.5 * sr), :] += burst[:, None]
        q_mask, hop = compute_all_phone_quiet_mask(wf, sr, hop_s=0.05, pct_per_phone=35.0)
        b0, b1 = int(2.1 / 0.05), int(3.4 / 0.05)
        self.assertFalse(np.any(q_mask[b0:b1]), "Room-2 single-phone speech leaked into all-phone quiet mask!")

    def test_min_phase_and_cepstral_smoothing_properties(self) -> None:
        nfft = 1024
        freqs = np.fft.rfftfreq(nfft, 1.0 / 48000)
        mag = (1.0 + 0.8 * np.exp(-0.5 * ((freqs - 2000.0) / 600.0) ** 2)).astype(np.float64)
        H = _min_phase_transfer(mag, nfft)
        self.assertTrue(np.allclose(np.abs(H), mag, rtol=1e-4))
        h = np.fft.irfft(H, n=nfft)
        # Causal minimum-phase impulse response concentrates almost all energy in first half (zero pre-ringing)
        self.assertGreater(float(np.sum(h[: nfft // 2] ** 2)), 0.99 * float(np.sum(h**2)))
        G = np.full((nfft // 2 + 1, 20), 0.5, dtype=np.float64)
        G[50, :] = 0.05  # sharp spectral notch
        G_sm = _cepstral_smooth_gain(G, nfft=nfft, sr=48000)
        self.assertTrue(np.all(np.isfinite(G_sm)))
        self.assertGreater(float(G_sm[50, 10]), 0.15)  # sharp musical-noise spike smoothed cleanly

    def test_synthetic_slam_recovers_nonzero_acoustic_sro_ignoring_ppm_hw(self) -> None:
        rng = np.random.default_rng(108)
        sr = 48000
        dur_s = 14.0
        n_s = int(sr * dur_s)
        true_phones = np.array([
            [-0.9, -0.3, 0.0], [-0.3, 0.25, 0.05], [0.25, -0.15, -0.05], [0.85, 0.2, 0.0], [0.0, -0.95, 0.08]
        ], dtype=np.float64)
        true_phones -= true_phones.mean(axis=0, keepdims=True)
        true_offsets_s = np.array([0.0, 0.018, -0.022, 0.015, -0.012], dtype=np.float64)
        true_sro_ppm = np.array([0.0, 45.0, -35.0, 30.0, -25.0], dtype=np.float64)
        bogus_ppm_hw = np.array([0.0, -80.0, +75.0, -60.0, +90.0], dtype=np.float64)

        n_ev = 20
        # 2-lap varied-radius revisit trajectory (periodic every 2*pi, breaking both radial & SRO-geometry degeneracy)
        ang = np.linspace(0.0, 4.0 * np.pi, n_ev, endpoint=False)
        rad = 1.55 + 0.55 * np.cos(2.0 * ang)
        srcs = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), 0.55 + 0.15 * np.sin(ang)])
        dur_s = 16.0
        n_s = int(sr * dur_s)
        ev_t = np.linspace(1.0, 14.5, n_ev) + rng.uniform(-0.15, 0.15, size=n_ev)
        ev_amps = rng.uniform(0.18, 0.40, size=n_ev)
        bursts = [rng.standard_normal(int(0.30 * sr)) * np.hanning(int(0.30 * sr)) * ev_amps[k] for k in range(n_ev)]
        phones: list[PhoneRecord] = []
        for i in range(5):
            wav = (rng.standard_normal(n_s) * 1e-4).astype(np.float64)
            for k, t_ev in enumerate(ev_t):
                d_m = float(np.linalg.norm(srcs[k] - true_phones[i]))
                # True acoustic arrival sample time under phone i's crystal rate (1 + sro_i * 1e-6)
                t_arr = (t_ev + d_m / C_SOUND) * (1.0 + true_sro_ppm[i] * 1e-6) + true_offsets_s[i]
                amp = 1.0 / np.sqrt(d_m**2 + 0.16)
                s_idx = int(round(t_arr * sr))
                frac = t_arr * sr - s_idx
                b = bursts[k]
                f_b = np.fft.rfftfreq(len(b))
                b_sh = np.fft.irfft(np.fft.rfft(b) * np.exp(-2j * np.pi * f_b * frac), n=len(b))
                if 0 <= s_idx and s_idx + len(b_sh) < n_s:
                    wav[s_idx : s_idx + len(b_sh)] += amp * b_sh
            phones.append(
                PhoneRecord(
                    name=f"sro-{i}", short_name=f"sro{i}", path=Path("/dev/null"),
                    audio=np.stack([wav, wav, wav], axis=1).astype(np.float32),
                    sr=sr, ppm_hw=float(bogus_ppm_hw[i]), ts_max_resid_ms=0.0, meta={},
                    R_p2w=np.eye(3), top_dir_w=np.array([1.0, 0.0, 0.0]),
                    screen_dir_w=np.array([0.0, 0.0, 1.0]), mic_len_m=0.145, is_flat=False,
                )
            )
        geom, synced, trim_bounds = solve_3d_acoustic_slam(phones, ref_idx=0, n_restarts=16, seed=42)
        self.assertLess(geom.tdoa_median_ms, 0.15)
        # Recovered acoustic SRO (relative to phone 0) must match true_sro_ppm to < 2 ppm (ignoring bogus ppm_hw!)
        sro_err = float(np.max(np.abs(geom.ppm_rel - true_sro_ppm)))
        self.assertLess(sro_err, 2.0, f"Acoustic SRO recovery failed: est={geom.ppm_rel}, true={true_sro_ppm}")
        # Verify synced wavefield TDOA matches exact physical delay at BOTH first and last event
        # AND residual SRO drift across the full recording is eliminated to < 0.05 ms!
        errs_by_k: dict[int, list[float]] = {}
        for k_chk in (0, n_ev - 1):
            t_local = ev_t[k_chk] - trim_bounds[0] / sr
            c_idx = int(t_local * sr)
            w0, w1 = max(0, c_idx - int(0.08 * sr)), min(synced.shape[1], c_idx + int(0.32 * sr))
            errs_by_k[k_chk] = []
            for i in range(1, 5):
                tau_m, snr_m = _gcc_phat_subsample(synced[i, w0:w1, 1], synced[0, w0:w1, 1], sr, int(0.02 * sr))
                tau_p = (
                    float(np.linalg.norm(srcs[k_chk] - true_phones[i]))
                    - float(np.linalg.norm(srcs[k_chk] - true_phones[0]))
                ) / C_SOUND
                self.assertGreater(snr_m, 12.0)
                err_ms = (tau_m - tau_p) * 1000.0
                errs_by_k[k_chk].append(err_ms)
                self.assertAlmostEqual(tau_m * 1000.0, tau_p * 1000.0, delta=0.45)
        drift_ms = np.abs(np.array(errs_by_k[n_ev - 1]) - np.array(errs_by_k[0]))
        self.assertLess(float(np.max(drift_ms)), 0.05, f"Residual SRO drift remained in synced audio: {drift_ms}")

    def test_multiphone_impulse_consensus_catches_single_phone_miss_and_rejects_bumps(self) -> None:
        sr = 48000
        P, dur_s = 4, 5.0
        n_s = int(sr * dur_s)
        rng = np.random.default_rng(17)
        wf = (rng.standard_normal((P, n_s, 3)) * 1e-4).astype(np.float32)
        # Two closely-spaced room claps (0.60 s apart): Phone 0 misses clap #1 completely!
        clap_times = [1.20, 1.80]
        pulse = (0.4 * np.exp(-np.arange(24) / 6.0)).astype(np.float32)
        for ci, tc in enumerate(clap_times):
            idx = int(tc * sr)
            for p in range(P):
                if ci == 0 and p == 0:
                    continue  # simulate single occluded phone missing clap #1
                wf[p, idx : idx + 24, 1:] += pulse[:, None]
        # Add a single-phone handling bump at 3.5 s on Phone 0 ONLY (must be rejected!)
        b_idx = int(3.5 * sr)
        wf[0, b_idx : b_idx + 24, 1:] += (0.8 * pulse)[:, None]

        found = detect_multiphone_impulses(wf, sr, min_sep_s=0.45)
        self.assertEqual(len(found), 2, f"Expected 2 consensus claps, got {found}")
        for f_s, t_c in zip(found, clap_times):
            self.assertAlmostEqual(f_s, t_c, delta=0.03)

    def test_slam_three_phone_array_and_silent_trajectory(self) -> None:
        rng = np.random.default_rng(77)
        sr = 48000
        dur_s = 8.0
        n_s = int(sr * dur_s)
        true_phones = np.array([[-0.8, -0.3, 0.0], [0.7, -0.2, 0.05], [0.0, 0.75, -0.05]], dtype=np.float64)
        true_phones -= true_phones.mean(axis=0, keepdims=True)
        true_offsets_s = np.array([0.0, 0.021, -0.015], dtype=np.float64)
        n_ev = 12
        ang = np.linspace(0.0, 2.0 * np.pi, n_ev, endpoint=False)
        srcs = np.column_stack([1.6 * np.cos(ang), 1.6 * np.sin(ang), np.full(n_ev, 0.55)])
        ev_t = np.linspace(0.9, 6.9, n_ev)
        bursts = [rng.standard_normal(int(0.28 * sr)) * np.hanning(int(0.28 * sr)) for _ in range(n_ev)]
        phones: list[PhoneRecord] = []
        for i in range(3):
            wav = (rng.standard_normal(n_s) * 1e-4).astype(np.float64)
            for k, t_ev in enumerate(ev_t):
                d_m = float(np.linalg.norm(srcs[k] - true_phones[i]))
                t_arr = t_ev + d_m / C_SOUND + true_offsets_s[i]
                s_idx = int(round(t_arr * sr))
                if 0 <= s_idx and s_idx + len(bursts[k]) < n_s:
                    wav[s_idx : s_idx + len(bursts[k])] += (0.25 / np.sqrt(d_m**2 + 0.16)) * bursts[k]
            phones.append(
                PhoneRecord(
                    name=f"p3-{i}", short_name=f"p3_{i}", path=Path("/dev/null"),
                    audio=np.stack([wav, wav, wav], axis=1).astype(np.float32),
                    sr=sr, ppm_hw=0.0, ts_max_resid_ms=0.0, meta={},
                    R_p2w=np.eye(3), top_dir_w=np.array([1.0, 0.0, 0.0]),
                    screen_dir_w=np.array([0.0, 0.0, 1.0]), mic_len_m=0.145, is_flat=False,
                )
            )
        geom, synced, _ = solve_3d_acoustic_slam(phones, ref_idx=0, n_restarts=8, seed=42)
        self.assertLess(geom.tdoa_median_ms, 0.25)
        self.assertEqual(synced.shape[0], 3)
        # Verify silent input does not crash track_3d_trajectory
        tr_sil = track_3d_trajectory(np.zeros((3, sr * 2, 3), dtype=np.float32), phones, geom)
        self.assertTrue(np.all(np.isfinite(tr_sil.pos_smooth_enu)))
        self.assertFalse(np.any(tr_sil.active_mask))

    def test_close_mic_voice_model_smooth_gate_no_step_click(self) -> None:
        sr = 48000
        dur_s = 3.0
        n_s = int(sr * dur_s)
        t = np.arange(n_s) / sr
        t_20 = np.arange(int(dur_s / 0.02)) * 0.02
        # Continuous 200 Hz harmonic tone with a smooth ramp mask crossing 0.45
        sig = (0.15 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        mask = np.clip((t_20 - 0.5) / 0.5, 0.0, 1.0).astype(np.float32)
        mask = np.minimum(mask, np.clip((2.5 - t_20) / 0.5, 0.0, 1.0)).astype(np.float32)
        out, _ = apply_close_mic_voice_model(sig, mask, spk_f0_hz=200.0, sr=sr)
        # Check 5 ms RMS curve around mask crossing 0.45 (t ~ 0.725s & 2.275s): must have zero > 3 dB step jump!
        hop = int(0.005 * sr)
        rms_db = 20.0 * np.log10(np.sqrt(np.mean(out[: (n_s // hop) * hop].reshape(-1, hop) ** 2, axis=1) + 1e-12))
        max_step_db = float(np.max(np.abs(np.diff(rms_db[int(0.55 / 0.005) : int(2.45 / 0.005)]))))
        self.assertLess(max_step_db, 3.0, f"Detected step discontinuity in gate: {max_step_db:.2f} dB")

    def test_single_speaker_collapse_guard(self) -> None:
        trk1_path = ROOT / "recordings" / "swarm_out" / "speaker_1.wav"
        if not trk1_path.exists():
            self.skipTest("speaker_1.wav not generated yet")
        x, sr = sf.read(str(trk1_path), dtype="float32")
        solo = x[int(1.0 * sr) : int(15.0 * sr)]
        res = separate_speakers_wespeaker_hybrid(solo, [], tmp_dir=Path("/tmp"), sr=sr, n_speakers=2)
        self.assertEqual(res.n_speakers_found, 1, f"Forced false 2-speaker split: {res.spk2_segments_s}")
        self.assertEqual(len(res.spk2_segments_s), 0)
        self.assertEqual(float(np.max(np.abs(res.spk2_raw_48k))), 0.0)

    def test_zone_local_wpe_linear_time_unshift_preserves_far_phone_impulse(self) -> None:
        from swarm_geometry import GeometrySolution

        sr = 48000
        dur_s = 3.0
        n_s = int(sr * dur_s)
        rng = np.random.default_rng(701)
        # 2 phones separated by 3.0 m (~420 samples delay): verifies linear time-domain unshift
        # produces ZERO circular -1024-sample wraparound and ZERO far-phone attenuation!
        p_pos = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
        cap_pos = np.zeros((2, 3, 3), dtype=np.float64)
        for p in range(2):
            for c, dy in enumerate([0.07, 0.035, -0.07]):
                cap_pos[p, c] = p_pos[p] + np.array([0.0, dy, 0.0])
        s_pos = np.array([0.0, 0.5, 0.5], dtype=np.float64)
        d0 = float(np.linalg.norm(s_pos - p_pos[0]))
        d1 = float(np.linalg.norm(s_pos - p_pos[1]))
        lag_samp = int(round((d1 - d0) / C_SOUND * sr))
        self.assertGreater(lag_samp, 300)

        # Clean impulse + speech-like noise bursts so block exceeds quiet threshold
        src = (rng.standard_normal(n_s) * 2e-4).astype(np.float32)
        for t_b in (0.6, 1.3, 2.0):
            idx = int(t_b * sr)
            src[idx : idx + 2400] += (0.08 * rng.standard_normal(2400) * np.hanning(2400)).astype(np.float32)
        imp_idx = int(1.6 * sr)
        src[imp_idx] += 0.55

        X = np.zeros((2, n_s, 3), dtype=np.float32)
        X[0] = src[:, None]
        X[1, lag_samp:] = src[: n_s - lag_samp, None]

        geom = GeometrySolution(
            phone_pos_enu=p_pos, capsule_pos_enu=cap_pos, clock_offset_s=np.zeros(2),
            coarse_shift_samp=np.zeros(2, dtype=np.int64), ppm_rel=np.zeros(2),
            mic_gain_db=np.zeros(2), critical_dist_m=3.0, event_times_s=np.array([1.5]),
            event_pos_enu=s_pos[None, :], tdoa_median_ms=0.0, tdoa_p90_ms=0.0,
            tdoa_inlier_pct=100.0, val_tdoa_median_ms=0.0, ild_corr_full=1.0,
            ild_corr_pure_dist=1.0, ild_mae_db=0.0, blind_imu_corr=1.0, blind_imu_rmse_us=0.0,
            joint_imu_corr=1.0, joint_imu_rmse_us=0.0, yaw_bias_deg=0.0, n_tdoa_edges=1,
            n_imu_obs=0, lower_bound_dist_m=np.zeros((2, 2)),
        )
        traj = TrajectoryResult(
            times_trim_s=np.linspace(0.0, dur_s, 30), pos_raw_enu=np.tile(s_pos, (30, 1)),
            pos_smooth_enu=np.tile(s_pos, (30, 1)), vel_smooth_mps=np.zeros((30, 3)),
            confidence=np.ones(30), nearest_phone_idx=np.zeros(30, dtype=int),
            nearest_dist_m=np.full(30, d0), active_mask=np.ones(30, dtype=bool),
        )
        Z_out, _ = zone_local_multiphone_wpe(X, sr, geom=geom, traj=traj, block_s=3.0, taps=6, iterations=2)
        y_far = istft(Z_out[:, 4, :].T, size=1024, shift=256)[:n_s]
        far_imp = imp_idx + lag_samp
        # Far-phone direct impulse must stay sharp at exact sample (NOT attenuated to 0.24x or wrapped -1024!)
        self.assertGreater(float(np.max(np.abs(y_far[far_imp - 3 : far_imp + 4]))), 0.45)
        pre_wrap = float(np.max(np.abs(y_far[far_imp - 1040 : far_imp - 1000])))
        self.assertLess(pre_wrap, 0.01, f"Circular -1024-sample pre-echo leaked: {pre_wrap:.4f}")

    def test_transparent_peak_limiter_zero_distortion_below_ceiling(self) -> None:
        sr = 48000
        t = np.arange(sr, dtype=np.float64) / sr
        clean = 0.50 * np.sin(2.0 * np.pi * 440.0 * t)
        self.assertTrue(np.allclose(_transparent_peak_limiter(clean, sr, ceil_db=-1.5), clean))
        hot = 0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        hot[24000:24200] *= 3.8
        lim = _transparent_peak_limiter(hot, sr, ceil_db=-1.5)
        ceil_lin = 10.0 ** (-1.5 / 20.0)
        self.assertLessEqual(float(np.max(np.abs(lim))), ceil_lin + 1e-6)
        # Steady region away from transient must remain untouched (0% THD)
        self.assertTrue(np.allclose(lim[:20000], hot[:20000]))

    def test_mvdr_psd_diffuse_coherence_guard_stays_finite(self) -> None:
        from swarm_geometry import GeometrySolution

        sr = 48000
        n_s = sr * 2
        rng = np.random.default_rng(702)
        p_pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.6, 0.0]], dtype=np.float64)
        cap_pos = np.zeros((3, 3, 3), dtype=np.float64)
        for p in range(3):
            for c, dy in enumerate([0.071, 0.037, -0.071]):
                cap_pos[p, c] = p_pos[p] + np.array([0.0, dy, 0.0])
        s_pos = np.array([0.0, -1.0, 0.5], dtype=np.float64)
        src = (0.05 * rng.standard_normal(n_s)).astype(np.float32)
        X = np.zeros((3, n_s, 3), dtype=np.float32)
        for p in range(3):
            for c in range(3):
                X[p, :, c] = src + (rng.standard_normal(n_s) * 1e-3).astype(np.float32)
        Z = stft(X.transpose(0, 2, 1).reshape(9, n_s), size=1024, shift=256).transpose(2, 0, 1).astype(np.complex64)
        pci = [[3 * p + c for c in range(3)] for p in range(3)]
        freqs_eq = np.fft.rfftfreq(1024, 1.0 / sr)
        # Deliberately inject aggressive measured ch1-ch2 coherence that would break naive non-PSD matrix!
        bad_coh = np.full((3, len(freqs_eq)), 0.97, dtype=np.float32)
        ac = RoomAcoustics(
            clap_times_trim_s=[], clap_pos_enu=np.zeros((0, 3)), clap_drr_5ms_db=[], clap_rt60_broad_s=[],
            rt60_by_band_s={"300-700Hz": 0.4}, rt60_broad_s=0.4, edt_broad_s=0.3, drr_median_db=-3.0,
            critical_dist_m=3.0, early_reflections_ms=[], diffuse_eq_freqs_hz=freqs_eq,
            diffuse_eq_gain_db=np.zeros((3, 3, len(freqs_eq)), dtype=np.float32),
            diffuse_coh_12_freqs_hz=freqs_eq, diffuse_coh_12=bad_coh,
        )
        geom = GeometrySolution(
            phone_pos_enu=p_pos, capsule_pos_enu=cap_pos, clock_offset_s=np.zeros(3),
            coarse_shift_samp=np.zeros(3, dtype=np.int64), ppm_rel=np.zeros(3),
            mic_gain_db=np.zeros(3), critical_dist_m=3.0, event_times_s=np.array([1.0]),
            event_pos_enu=s_pos[None, :], tdoa_median_ms=0.0, tdoa_p90_ms=0.0,
            tdoa_inlier_pct=100.0, val_tdoa_median_ms=0.0, ild_corr_full=1.0,
            ild_corr_pure_dist=1.0, ild_mae_db=0.0, blind_imu_corr=1.0, blind_imu_rmse_us=0.0,
            joint_imu_corr=1.0, joint_imu_rmse_us=0.0, yaw_bias_deg=0.0, n_tdoa_edges=1,
            n_imu_obs=0, lower_bound_dist_m=np.zeros((3, 3)),
        )
        traj = TrajectoryResult(
            times_trim_s=np.linspace(0.0, 2.0, 20), pos_raw_enu=np.tile(s_pos, (20, 1)),
            pos_smooth_enu=np.tile(s_pos, (20, 1)), vel_smooth_mps=np.zeros((20, 3)),
            confidence=np.ones(20), nearest_phone_idx=np.zeros(20, dtype=int),
            nearest_dist_m=np.full(20, 1.2), active_mask=np.ones(20, dtype=bool),
        )
        Y_mvdr, _, _ = geometric_steered_mvdr_gpu(Z, pci, geom, traj, acoustics=ac, ref_phone_idx=0, sr=sr)
        y_out = istft(Y_mvdr.T, size=1024, shift=256)[:n_s]
        self.assertTrue(np.all(np.isfinite(y_out)))
        self.assertLess(float(np.max(np.abs(y_out))), 2.0)

    def test_index_html_clean_js_and_race_guard(self) -> None:
        html_path = ROOT / "recordings" / "swarm_out" / "index.html"
        if not html_path.exists():
            self.skipTest("index.html not present")
        html = html_path.read_text(encoding="utf-8")
        self.assertNotIn(".forEach(", html)
        self.assertIn("runId", html)
        self.assertIn("cancel()", html)
        self.assertNotIn("mode", html.lower())

    def test_fine_3cm_gpu_trajectory_localizes_moving_3d_source(self) -> None:
        from swarm_geometry import GeometrySolution

        rng = np.random.default_rng(801)
        sr = 48000
        dur_s = 3.0
        n_s = int(sr * dur_s)
        p_pos = np.array([
            [-0.9, -0.4, 0.0],
            [0.85, -0.35, 0.05],
            [0.45, 0.85, -0.04],
            [-0.55, 0.75, 0.08],
        ], dtype=np.float64)
        cap_pos = np.zeros((4, 3, 3), dtype=np.float64)
        for p in range(4):
            for c, dz in enumerate([0.071, 0.037, -0.071]):
                cap_pos[p, c] = p_pos[p] + np.array([0.0, dz, 0.0])

        # Source smoothly moves linearly from (-0.6, -1.0, 0.45) to (+0.7, -0.5, 0.75)
        t_samp = np.arange(n_s, dtype=np.float64) / sr
        src_pos_t = np.column_stack([
            -0.6 + 1.3 * (t_samp / dur_s),
            -1.0 + 0.5 * (t_samp / dur_s),
            0.45 + 0.30 * (t_samp / dur_s),
        ])
        # Modulated broadband signal with realistic quiet intro/outro pauses
        src_wav = np.zeros(n_s, dtype=np.float64)
        a_s, b_s = int(0.45 * sr), int(2.55 * sr)
        t_sub = t_samp[a_s:b_s]
        src_wav[a_s:b_s] = 0.25 * rng.standard_normal(b_s - a_s) * (0.55 + 0.45 * np.sin(2.0 * np.pi * 3.0 * t_sub))
        synced = np.zeros((4, n_s, 3), dtype=np.float32)
        for p in range(4):
            for c in range(3):
                d_t = np.linalg.norm(src_pos_t - cap_pos[p, c][None, :], axis=1)
                idx_src = np.arange(n_s, dtype=np.float64) - (d_t / C_SOUND) * sr
                amp = 1.0 / np.sqrt(d_t**2 + 0.16)
                synced[p, :, c] = (np.interp(idx_src, np.arange(n_s), src_wav, left=0.0, right=0.0) * amp).astype(np.float32)
        synced += (rng.standard_normal(synced.shape) * 1e-4).astype(np.float32)

        phones = [
            PhoneRecord(
                name=f"tr-{i}", short_name=f"tr{i}", path=Path("/dev/null"), audio=synced[i],
                sr=sr, ppm_hw=0.0, ts_max_resid_ms=0.0, meta={}, R_p2w=np.eye(3),
                top_dir_w=np.array([0.0, 1.0, 0.0]), screen_dir_w=np.array([0.0, 0.0, 1.0]),
                mic_len_m=0.142, is_flat=False,
            )
            for i in range(4)
        ]
        geom = GeometrySolution(
            phone_pos_enu=p_pos, capsule_pos_enu=cap_pos, clock_offset_s=np.zeros(4),
            coarse_shift_samp=np.zeros(4, dtype=np.int64), ppm_rel=np.zeros(4),
            mic_gain_db=np.zeros(4), critical_dist_m=3.5, event_times_s=np.array([0.5, 2.5]),
            event_pos_enu=np.array([[-0.6, -1.0, 0.45], [0.7, -0.5, 0.75]]),
            tdoa_median_ms=0.0, tdoa_p90_ms=0.0, tdoa_inlier_pct=100.0, val_tdoa_median_ms=0.0,
            ild_corr_full=1.0, ild_corr_pure_dist=1.0, ild_mae_db=0.0, blind_imu_corr=1.0,
            blind_imu_rmse_us=0.0, joint_imu_corr=1.0, joint_imu_rmse_us=0.0, yaw_bias_deg=0.0,
            n_tdoa_edges=1, n_imu_obs=0, lower_bound_dist_m=np.zeros((4, 4)),
        )
        traj = track_3d_trajectory(synced, phones, geom, hop_s=0.04, win_s=0.22, fine_res_m=0.03)
        self.assertTrue(np.all(np.isfinite(traj.pos_smooth_enu)))
        # Check interior frames against exact ground-truth 3D trajectory
        mid = (traj.times_trim_s >= 0.65) & (traj.times_trim_s <= 2.35) & traj.active_mask
        self.assertGreater(int(np.sum(mid)), 20)
        true_at_tr = np.column_stack([
            -0.6 + 1.3 * (traj.times_trim_s[mid] / dur_s),
            -1.0 + 0.5 * (traj.times_trim_s[mid] / dur_s),
            0.45 + 0.30 * (traj.times_trim_s[mid] / dur_s),
        ])
        err_m = np.linalg.norm(traj.pos_smooth_enu[mid] - true_at_tr, axis=1)
        self.assertLess(float(np.median(err_m)), 0.12, f"Fine 3cm 3D trajectory median error too high: {np.median(err_m):.3f} m")

    def test_joint_convolutive_wpd_dereverb_and_distortionless(self) -> None:
        from swarm_geometry import GeometrySolution

        rng = np.random.default_rng(802)
        sr = 48000
        dur_s = 4.5
        n_s = int(sr * dur_s)
        p_pos = np.array([[-0.6, -0.3, 0.0], [0.6, -0.3, 0.0], [0.0, 0.65, 0.05], [-0.2, 0.3, -0.04]], dtype=np.float64)
        cap_pos = np.zeros((4, 3, 3), dtype=np.float64)
        for p in range(4):
            for c, dy in enumerate([0.07, 0.035, -0.07]):
                cap_pos[p, c] = p_pos[p] + np.array([0.0, dy, 0.0])
        s_pos = np.array([0.0, -1.1, 0.55], dtype=np.float64)

        # Sparse speech-like bursts convolved with 0.35 s room impulse responses across 4 phones x 3 mics
        src = np.zeros(n_s, dtype=np.float64)
        act_mask = np.zeros(n_s, dtype=bool)
        tail_mask = np.zeros(n_s, dtype=bool)
        for k in range(5):
            st = int((0.35 + k * 0.80) * sr)
            en = st + int(0.24 * sr)
            src[st:en] = rng.standard_normal(en - st) * np.hanning(en - st)
            act_mask[st + int(0.02 * sr) : en - int(0.02 * sr)] = True
            tail_mask[en + int(0.04 * sr) : min(n_s, en + int(0.26 * sr))] = True

        rir_len = int(0.40 * sr)
        t_rir = np.arange(rir_len) / sr
        env = np.exp(-6.9078 * t_rir / 0.35)
        X = np.zeros((4, n_s, 3), dtype=np.float32)
        for p in range(4):
            for c in range(3):
                d = float(np.linalg.norm(s_pos - cap_pos[p, c]))
                lag = int(round((d / C_SOUND) * sr))
                h = rng.standard_normal(rir_len) * env * 0.14
                h[: max(1, lag + 10)] = 0.0
                if lag < rir_len:
                    h[lag] = 1.0 / np.sqrt(d**2 + 0.16)
                X[p, :, c] = (np.convolve(src, h)[:n_s] + rng.standard_normal(n_s) * 2e-4).astype(np.float32)

        Z = stft(X.transpose(0, 2, 1).reshape(12, n_s), size=1024, shift=256).transpose(2, 0, 1).astype(np.complex64)
        pci = [[3 * p + c for c in range(3)] for p in range(4)]
        geom = GeometrySolution(
            phone_pos_enu=p_pos, capsule_pos_enu=cap_pos, clock_offset_s=np.zeros(4),
            coarse_shift_samp=np.zeros(4, dtype=np.int64), ppm_rel=np.zeros(4),
            mic_gain_db=np.zeros(4), critical_dist_m=3.0, event_times_s=np.array([1.0]),
            event_pos_enu=s_pos[None, :], tdoa_median_ms=0.0, tdoa_p90_ms=0.0,
            tdoa_inlier_pct=100.0, val_tdoa_median_ms=0.0, ild_corr_full=1.0,
            ild_corr_pure_dist=1.0, ild_mae_db=0.0, blind_imu_corr=1.0, blind_imu_rmse_us=0.0,
            joint_imu_corr=1.0, joint_imu_rmse_us=0.0, yaw_bias_deg=0.0, n_tdoa_edges=1,
            n_imu_obs=0, lower_bound_dist_m=np.zeros((4, 4)),
        )
        traj = TrajectoryResult(
            times_trim_s=np.linspace(0.0, dur_s, 45), pos_raw_enu=np.tile(s_pos, (45, 1)),
            pos_smooth_enu=np.tile(s_pos, (45, 1)), vel_smooth_mps=np.zeros((45, 3)),
            confidence=np.ones(45), nearest_phone_idx=np.zeros(45, dtype=int),
            nearest_dist_m=np.full(45, 1.0), active_mask=np.ones(45, dtype=bool),
        )
        Y_wpd, _, _ = geometric_steered_mvdr_gpu(
            Z, pci, geom, traj, ref_phone_idx=0, sr=sr, win_s=2.2, wpd_taps=14, wpd_iters=8, verbose=False
        )
        y_wpd = istft(Y_wpd.T, size=1024, shift=256)[:n_s]
        self.assertTrue(np.all(np.isfinite(y_wpd)))
        raw_drr = 10.0 * np.log10(np.mean(X[0, act_mask, 2] ** 2) / (np.mean(X[0, tail_mask, 2] ** 2) + 1e-16))
        wpd_drr = 10.0 * np.log10(np.mean(y_wpd[act_mask] ** 2) / (np.mean(y_wpd[tail_mask] ** 2) + 1e-16))
        self.assertGreater(wpd_drr - raw_drr, 6.0, f"Joint WPD DRR gain too low: {wpd_drr - raw_drr:+.2f} dB")

    def test_gpu_multichannel_ctf_deconv_1spk_and_2spk_and_silence(self) -> None:
        rng = np.random.default_rng(803)
        sr = 48000
        dur_s = 3.2
        n_s = int(sr * dur_s)
        nfft, hop = 1024, 256

        # Edge case 1: pure silence -> finite zero output, zero crash
        F_b = nfft // 2 + 1
        Z_sil = np.zeros((F_b, 6, 80), dtype=np.complex64)
        S_sil = np.zeros((F_b, 80), dtype=np.complex64)
        S_sil_out, st_sil = gpu_multichannel_ctf_deconv(Z_sil, S_sil, sr=sr, n_outer=3, n_pcg=6, verbose=False)
        self.assertTrue(np.all(np.isfinite(S_sil_out)))
        self.assertEqual(st_sil["n_blocks_refined"], 0)

        # Functional 1-speaker test: 6-channel reverberant bursts
        src1 = np.zeros(n_s, dtype=np.float64)
        act_m = np.zeros(n_s, dtype=bool)
        tail_m = np.zeros(n_s, dtype=bool)
        for k in range(4):
            st = int((0.25 + k * 0.70) * sr)
            en = st + int(0.18 * sr)
            src1[st:en] = rng.standard_normal(en - st) * np.hanning(en - st)
            act_m[st + int(0.02 * sr) : en - int(0.02 * sr)] = True
            tail_m[en + int(0.04 * sr) : min(n_s, en + int(0.22 * sr))] = True

        rir_len = int(0.25 * sr)
        t_r = np.arange(rir_len) / sr
        env_r = np.exp(-6.9078 * t_r / 0.30)
        C = 6
        X1 = np.zeros((C, n_s), dtype=np.float32)
        for c in range(C):
            h = rng.standard_normal(rir_len) * env_r * 0.18
            h[: 40 + 4 * c] = 0.0
            h[20 + 4 * c] = 1.0
            X1[c] = (np.convolve(src1, h)[:n_s] + rng.standard_normal(n_s) * 2e-4).astype(np.float32)
        X1_stft = stft(X1, size=nfft, shift=hop).transpose(2, 0, 1).astype(np.complex64)
        S1_init = X1_stft[:, 0, :].copy()
        S1_ref, st1 = gpu_multichannel_ctf_deconv(
            X1_stft, S1_init, sr=sr, L_pre=2, L_post=18, block_s=3.2, n_outer=10, n_pcg=16, sp_weight=0.10, anc_weight=0.12, verbose=False
        )
        self.assertTrue(np.all(np.isfinite(S1_ref)))
        self.assertGreaterEqual(st1["n_blocks_refined"], 1)
        self.assertGreaterEqual(st1["recon_snr_after_db"], st1["recon_snr_before_db"] - 0.2)
        y1_out = istft(S1_ref.T, size=nfft, shift=hop)[:n_s]
        drr_in = 10.0 * np.log10(np.mean(X1[0, act_m] ** 2) / (np.mean(X1[0, tail_m] ** 2) + 1e-16))
        drr_out = 10.0 * np.log10(np.mean(y1_out[act_m] ** 2) / (np.mean(y1_out[tail_m] ** 2) + 1e-16))
        self.assertGreater(drr_out - drr_in, 1.5, f"CTF Deconv 1-spk DRR gain too low: {drr_out - drr_in:+.2f} dB")

        # Functional 2-speaker overlap test: 2 spatially distinct sources observed by 6 mics
        src2 = np.zeros(n_s, dtype=np.float64)
        src2[int(0.6 * sr) : int(2.4 * sr)] = rng.standard_normal(int(1.8 * sr)) * np.hanning(int(1.8 * sr)) * 0.7
        X2 = np.zeros((C, n_s), dtype=np.float32)
        for c in range(C):
            h1 = np.zeros(64); h1[12 + 3 * c] = 1.0 - 0.08 * c
            h2 = np.zeros(64); h2[30 - 3 * c] = 0.4 + 0.12 * c
            X2[c] = (np.convolve(src1, h1)[:n_s] + np.convolve(src2, h2)[:n_s] + rng.standard_normal(n_s) * 2e-4).astype(np.float32)
        X2_stft = stft(X2, size=nfft, shift=hop).transpose(2, 0, 1).astype(np.complex64)
        # Initialize with leaky stems (20% cross-bleed)
        s1_dirty = (src1 + 0.20 * src2).astype(np.float32)
        s2_dirty = (src2 + 0.20 * src1).astype(np.float32)
        S_pair_in = np.stack([stft(s1_dirty, size=nfft, shift=hop).T, stft(s2_dirty, size=nfft, shift=hop).T], axis=1).astype(np.complex64)
        T_2 = min(X2_stft.shape[2], S_pair_in.shape[2])
        S_pair_out, st2 = gpu_multichannel_ctf_deconv(
            X2_stft[:, :, :T_2], S_pair_in[:, :, :T_2], sr=sr, L_pre=3, L_post=10, block_s=3.2, n_outer=8, n_pcg=16, verbose=False
        )
        self.assertTrue(np.all(np.isfinite(S_pair_out)))
        self.assertEqual(st2["n_speakers"], 2)
        self.assertGreater(st2["recon_snr_after_db"], 10.0)

    def test_gpu_lopo_scorer_prefers_clean_over_distorted_or_reverberant(self) -> None:
        rng = np.random.default_rng(804)
        sr = 48000
        dur_s = 3.0
        n_s = int(sr * dur_s)
        # Modulated dry speech-like source + 1 synthetic clap at 0.30 s
        t = np.arange(n_s, dtype=np.float64) / sr
        dry = np.zeros(n_s, dtype=np.float64)
        for k in range(5):
            a = int((0.75 + k * 0.42) * sr)
            b = a + int(0.22 * sr)
            dry[a:b] = rng.standard_normal(b - a) * np.hanning(b - a) * 0.35
        clap_s = 0.30
        dry[int(clap_s * sr) : int(clap_s * sr) + 16] += 0.7 * np.exp(-np.arange(16) / 4.0)

        # Synthetic room impulse response to held-out phone (RT60 = 0.40 s)
        rir_len = int(0.40 * sr)
        h_ho = rng.standard_normal(rir_len) * np.exp(-6.9078 * (np.arange(rir_len) / sr) / 0.40) * 0.22
        h_ho[:30] = 0.0
        h_ho[24] = 1.0
        y_ho = (np.convolve(dry, h_ho)[:n_s] + rng.standard_normal(n_s) * 2e-3).astype(np.float32)

        # Candidate A: clean dry signal
        c_clean = dry.astype(np.float32)
        # Candidate B: distorted / deleted-words candidate (zeros out half of speech + adds fake burst!)
        c_dist = dry.copy().astype(np.float32)
        c_dist[int(1.4 * sr) : int(2.6 * sr)] = 0.0
        c_dist[int(1.8 * sr) : int(2.1 * sr)] = (rng.standard_normal(int(0.3 * sr)) * 0.25).astype(np.float32)
        # Candidate C: heavily reverberant signal from a DIFFERENT room microphone (genuine LOPO!)
        h_other = rng.standard_normal(rir_len) * np.exp(-6.9078 * (np.arange(rir_len) / sr) / 0.40) * 0.25
        h_other[:26] = 0.0
        h_other[18] = 1.0
        c_rev = (np.convolve(dry, h_other)[:n_s] + rng.standard_normal(n_s) * 2e-3).astype(np.float32)

        segs = [(0.70, 1.85), (1.85, 2.90)]
        sc_rev = _gpu_lopo_score_candidate(c_rev, y_ho, c_rev, segs, [clap_s], sr=sr)
        sc_clean = _gpu_lopo_score_candidate(c_clean, y_ho, c_rev, segs, [clap_s], sr=sr, baseline_metrics=sc_rev)
        sc_dist = _gpu_lopo_score_candidate(c_dist, y_ho, c_rev, segs, [clap_s], sr=sr, baseline_metrics=sc_rev)

        self.assertGreater(sc_clean["score"], sc_rev["score"], f"Clean failed to beat reverb: {sc_clean} vs {sc_rev}")
        self.assertGreater(sc_clean["score"], sc_dist["score"], f"Clean failed to beat distorted: {sc_clean} vs {sc_dist}")
        self.assertGreater(sc_clean["lopo_env_corr"], sc_dist["lopo_env_corr"] + 0.15)

    def test_close_mic_voice_model_finite_after_hard_zero_notches(self) -> None:
        sr = 48000
        dur_s = 4.0
        n_s = int(sr * dur_s)
        t = np.arange(n_s, dtype=np.float64) / sr
        t_20 = np.arange(int(dur_s / 0.02)) * 0.02
        # Loud broadband speech burst followed immediately by exact 0.0 silence (triggers FP cancellation
        # in unclamped uniform_filter1d sliding sums!)
        rng = np.random.default_rng(901)
        sig = np.zeros(n_s, dtype=np.float32)
        a, b = int(0.4 * sr), int(1.6 * sr)
        sig[a:b] = (0.35 * np.sin(2.0 * np.pi * 210.0 * t[a:b]) + 0.08 * rng.standard_normal(b - a)).astype(np.float32)
        # Hard-zero notch right inside speech (like a clap notch) + exact zero tail
        sig[int(1.0 * sr) : int(1.15 * sr)] = 0.0
        mask = ((t_20 >= 0.4) & (t_20 <= 1.6)).astype(np.float32)
        out, st = apply_close_mic_voice_model(sig, mask, spk_f0_hz=210.0, sr=sr)
        self.assertTrue(np.all(np.isfinite(out)), "apply_close_mic_voice_model emitted NaN/Inf after zero notch!")
        self.assertGreater(float(np.max(np.abs(out))), 0.10)
        self.assertTrue(np.isfinite(st["turn_rms_std_after_db"]))

    def test_spatial_rt60_mmse_lsa_cdr_sign_preserves_direct_path_over_wrong_doa(self) -> None:
        from swarm_geometry import GeometrySolution

        sr = 48000
        nfft, hop = 1024, 256
        n_s = sr * 2
        rng = np.random.default_rng(902)
        # 1 phone along Y with ch1 at +0.055 m and ch2 at -0.055 m (11 cm baseline!)
        p_pos = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        cap_pos = np.array([[[0.0, 0.071, 0.0], [0.0, 0.055, 0.0], [0.0, -0.055, 0.0]]], dtype=np.float64)
        s_true = np.array([0.0, 1.5, 0.0], dtype=np.float64)   # closer to ch1 (tau_12 < 0)
        s_wrong = np.array([0.0, -1.5, 0.0], dtype=np.float64) # opposite side (tau_12 > 0)

        # Direct-path broadband source at 1.5..4.5 kHz arriving at ch1 and ch2 with exact geometric delay
        from swarm_geometry import bandpass
        dry = bandpass(rng.standard_normal(n_s).astype(np.float32), sr, 1500.0, 4500.0) * 0.25
        d1 = float(np.linalg.norm(s_true - cap_pos[0, 1]))
        d2 = float(np.linalg.norm(s_true - cap_pos[0, 2]))
        lag_samp = (d2 - d1) / C_SOUND * sr  # > 0: ch2 lags ch1
        f_n = np.fft.rfftfreq(n_s)
        ch1 = dry
        ch2 = np.fft.irfft(np.fft.rfft(dry) * np.exp(-2j * np.pi * f_n * lag_samp), n=n_s).astype(np.float32)
        X3 = np.stack([ch1, ch1, ch2], axis=0)
        Z_wpe = stft(X3, size=nfft, shift=hop).transpose(2, 0, 1).astype(np.complex64)
        Y_mvdr = Z_wpe[:, 1, :].copy()
        P_diff = (np.abs(Y_mvdr) ** 2 * 0.01).astype(np.float32)  # low Polack reverb so CDR dominates
        P_noise = np.full(Z_wpe.shape[0], 1e-8, dtype=np.float32)

        freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
        ac = RoomAcoustics(
            clap_times_trim_s=[], clap_pos_enu=np.zeros((0, 3)), clap_drr_5ms_db=[], clap_rt60_broad_s=[],
            rt60_by_band_s={"1500-3500Hz": 0.45}, rt60_broad_s=0.45, edt_broad_s=0.30, drr_median_db=-3.0,
            critical_dist_m=3.0, early_reflections_ms=[], diffuse_eq_freqs_hz=freqs,
            diffuse_eq_gain_db=np.zeros((1, 3, len(freqs)), dtype=np.float32),
            diffuse_coh_12_freqs_hz=freqs,
            diffuse_coh_12=np.sinc(2.0 * freqs * 0.11 / C_SOUND)[None, :].astype(np.float32),
        )
        geom = GeometrySolution(
            phone_pos_enu=p_pos, capsule_pos_enu=cap_pos, clock_offset_s=np.zeros(1),
            coarse_shift_samp=np.zeros(1, dtype=np.int64), ppm_rel=np.zeros(1), mic_gain_db=np.zeros(1),
            critical_dist_m=3.0, event_times_s=np.array([1.0]), event_pos_enu=s_true[None, :],
            tdoa_median_ms=0.0, tdoa_p90_ms=0.0, tdoa_inlier_pct=100.0, val_tdoa_median_ms=0.0,
            ild_corr_full=1.0, ild_corr_pure_dist=1.0, ild_mae_db=0.0, blind_imu_corr=1.0,
            blind_imu_rmse_us=0.0, joint_imu_corr=1.0, joint_imu_rmse_us=0.0, yaw_bias_deg=0.0,
            n_tdoa_edges=0, n_imu_obs=0, lower_bound_dist_m=np.zeros((1, 1)),
        )

        def _make_traj(pos):
            return TrajectoryResult(
                times_trim_s=np.linspace(0.0, 2.0, 20), pos_raw_enu=np.tile(pos, (20, 1)),
                pos_smooth_enu=np.tile(pos, (20, 1)), vel_smooth_mps=np.zeros((20, 3)),
                confidence=np.ones(20), nearest_phone_idx=np.zeros(20, dtype=int),
                nearest_dist_m=np.full(20, 1.5), active_mask=np.ones(20, dtype=bool),
            )

        Z_true = spatial_rt60_mmse_lsa(
            Y_mvdr, P_diff, P_noise, ac, _make_traj(s_true), sr=sr, beta_rev=1.5, cdr_weight=0.70,
            Z_wpe_fct=Z_wpe, phone_ch_indices=[[0, 1, 2]], geom=geom, ref_phone_idx=0, verbose=False,
        )
        Z_wrong = spatial_rt60_mmse_lsa(
            Y_mvdr, P_diff, P_noise, ac, _make_traj(s_wrong), sr=sr, beta_rev=1.5, cdr_weight=0.70,
            Z_wpe_fct=Z_wpe, phone_ch_indices=[[0, 1, 2]], geom=geom, ref_phone_idx=0, verbose=False,
        )
        band = (freqs >= 1500.0) & (freqs <= 4500.0)
        e_true = float(np.mean(np.abs(Z_true[band, 10:-10]) ** 2))
        e_wrong = float(np.mean(np.abs(Z_wrong[band, 10:-10]) ** 2))
        # Correct +2j CDR sign MUST pass markedly more direct-path energy on true DOA than opposite DOA!
        self.assertGreater(e_true, e_wrong * 1.4, f"CDR phase sign inverted! e_true={e_true:.4e}, e_wrong={e_wrong:.4e}")

    def test_hybrid_wpd_mvdr_and_2spk_ctf_crosstalk_isolation(self) -> None:
        from swarm_geometry import GeometrySolution

        rng = np.random.default_rng(903)
        sr = 48000
        dur_s = 3.2
        n_s = int(sr * dur_s)
        nfft, hop = 1024, 256
        p_pos = np.array([[-0.6, -0.3, 0.0], [0.6, -0.3, 0.0], [0.0, 0.65, 0.05]], dtype=np.float64)
        cap_pos = np.zeros((3, 3, 3), dtype=np.float64)
        for p in range(3):
            for c, dy in enumerate([0.07, 0.035, -0.07]):
                cap_pos[p, c] = p_pos[p] + np.array([0.0, dy, 0.0])
        s_pos = np.array([0.0, -1.0, 0.5], dtype=np.float64)

        # Two non-overlapping speakers (S1 in 0.2..1.4s, S2 in 1.8..2.9s) observed by 9 mics
        s1 = np.zeros(n_s, dtype=np.float64)
        s2 = np.zeros(n_s, dtype=np.float64)
        s1[int(0.2 * sr) : int(1.4 * sr)] = rng.standard_normal(int(1.2 * sr)) * np.hanning(int(1.2 * sr)) * 0.35
        s2[int(1.8 * sr) : int(2.9 * sr)] = rng.standard_normal(int(1.1 * sr)) * np.hanning(int(1.1 * sr)) * 0.20
        X = np.zeros((3, n_s, 3), dtype=np.float32)
        for p in range(3):
            for c in range(3):
                h1 = np.zeros(48); h1[8 + 3 * p + c] = 1.0; h1[28 + c] = 0.22
                h2 = np.zeros(48); h2[24 - 3 * p + c] = 0.8; h2[40 - c] = 0.18
                X[p, :, c] = (np.convolve(s1, h1)[:n_s] + np.convolve(s2, h2)[:n_s] + rng.standard_normal(n_s) * 2e-4).astype(np.float32)

        Z = stft(X.transpose(0, 2, 1).reshape(9, n_s), size=nfft, shift=hop).transpose(2, 0, 1).astype(np.complex64)
        pci = [[3 * p + c for c in range(3)] for p in range(3)]
        geom = GeometrySolution(
            phone_pos_enu=p_pos, capsule_pos_enu=cap_pos, clock_offset_s=np.zeros(3),
            coarse_shift_samp=np.zeros(3, dtype=np.int64), ppm_rel=np.zeros(3), mic_gain_db=np.zeros(3),
            critical_dist_m=3.0, event_times_s=np.array([1.0]), event_pos_enu=s_pos[None, :],
            tdoa_median_ms=0.0, tdoa_p90_ms=0.0, tdoa_inlier_pct=100.0, val_tdoa_median_ms=0.0,
            ild_corr_full=1.0, ild_corr_pure_dist=1.0, ild_mae_db=0.0, blind_imu_corr=1.0,
            blind_imu_rmse_us=0.0, joint_imu_corr=1.0, joint_imu_rmse_us=0.0, yaw_bias_deg=0.0,
            n_tdoa_edges=1, n_imu_obs=0, lower_bound_dist_m=np.zeros((3, 3)),
        )
        traj = TrajectoryResult(
            times_trim_s=np.linspace(0.0, dur_s, 32), pos_raw_enu=np.tile(s_pos, (32, 1)),
            pos_smooth_enu=np.tile(s_pos, (32, 1)), vel_smooth_mps=np.zeros((32, 3)),
            confidence=np.ones(32), nearest_phone_idx=np.zeros(32, dtype=int),
            nearest_dist_m=np.full(32, 1.0), active_mask=np.ones(32, dtype=bool),
        )
        # 1. Verify hybrid frequency-split WPD + short-window MVDR stays finite and preserves broadband energy
        Y_hyb, _, _ = geometric_steered_mvdr_gpu(
            Z, pci, geom, traj, ref_phone_idx=0, sr=sr, win_s=1.60, wpd_taps=8, wpd_iters=6,
            wpd_max_hz=2600.0, hyb_hf_win_s=0.48, verbose=False,
        )
        y_hyb = istft(Y_hyb.T, size=nfft, shift=hop)[:n_s]
        self.assertTrue(np.all(np.isfinite(y_hyb)))
        self.assertGreater(float(np.max(np.abs(y_hyb))), 0.05)

        # 2. Verify 2-speaker CTF deconv preserves >25 dB crosstalk isolation (zero off-speaker bleed!)
        S_in = np.stack([stft(s1.astype(np.float32), size=nfft, shift=hop).T, stft(s2.astype(np.float32), size=nfft, shift=hop).T], axis=1).astype(np.complex64)
        Tc = min(Z.shape[2], S_in.shape[2])
        t_c = (np.arange(Tc) * hop + nfft / 2.0) / sr
        act_kt = np.stack([((t_c >= 0.2) & (t_c <= 1.4)).astype(np.float32), ((t_c >= 1.8) & (t_c <= 2.9)).astype(np.float32)], axis=0)
        S_out, _ = gpu_multichannel_ctf_deconv(
            Z[:, :, :Tc], S_in[:, :, :Tc], spk_activity_kt=act_kt, sr=sr, L_pre=2, L_post=10,
            block_s=3.2, n_outer=6, n_pcg=12, off_spk_penalty=45.0, verbose=False,
        )
        y2_out = istft(S_out[:, 1, :].T, size=nfft, shift=hop)[:n_s]
        self.assertTrue(np.all(np.isfinite(y2_out)))
        e_s2_on = float(np.mean(y2_out[int(1.9 * sr) : int(2.8 * sr)] ** 2))
        e_s2_bleed = float(np.mean(y2_out[int(0.3 * sr) : int(1.3 * sr)] ** 2)) + 1e-20
        xt_db = 10.0 * np.log10(e_s2_on / e_s2_bleed)
        self.assertGreater(xt_db, 25.0, f"2-spk CTF leaked Speaker 1 into Speaker 2: xt={xt_db:.1f} dB")

    def test_lopo_scorer_unaliased_4200hz_band(self) -> None:
        from swarm_geometry import bandpass

        rng = np.random.default_rng(904)
        sr = 48000
        dur_s = 2.5
        n_s = int(sr * dur_s)
        # Pure 3800-4450 Hz signal (above 4000 Hz Nyquist of naive 8 kHz decimation!)
        dry_hf = bandpass(rng.standard_normal(n_s).astype(np.float32), sr, 3800.0, 4450.0) * 0.25
        h = np.zeros(128, dtype=np.float32)
        h[36] = 1.0
        h[64] = 0.25
        y_ho = (np.convolve(dry_hf, h)[:n_s] + rng.standard_normal(n_s) * 1e-4).astype(np.float32)
        sc = _gpu_lopo_score_candidate(dry_hf, y_ho, y_ho, [(0.2, 2.3)], [], sr=sr)
        self.assertGreater(sc["lopo_hi_corr"], 0.70, f"High-band LOPO aliased or broken: {sc}")

    def test_active_span_beamformer_preserves_noise_and_lsa_scale(self) -> None:
        from swarm_geometry import GeometrySolution

        rng = np.random.default_rng(905)
        sr = 48000
        dur_s = 5.0
        n_s = int(sr * dur_s)
        nfft, hop = 1024, 256
        p_pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.6, 0.0]], dtype=np.float64)
        cap_pos = np.zeros((3, 3, 3), dtype=np.float64)
        for p in range(3):
            for c, dy in enumerate([0.07, 0.035, -0.07]):
                cap_pos[p, c] = p_pos[p] + np.array([0.0, dy, 0.0])
        s_pos = np.array([0.0, -1.0, 0.5], dtype=np.float64)
        # Speech burst ONLY inside 2.0..3.0 s; background noise across all 5 s
        src = (rng.standard_normal(n_s) * 1e-3).astype(np.float32)
        src[int(2.2 * sr) : int(2.9 * sr)] += (0.08 * rng.standard_normal(int(0.7 * sr))).astype(np.float32)
        X = np.zeros((3, n_s, 3), dtype=np.float32)
        for p in range(3):
            for c in range(3):
                X[p, :, c] = src + (rng.standard_normal(n_s) * 2e-3).astype(np.float32)
        Z = stft(X.transpose(0, 2, 1).reshape(9, n_s), size=nfft, shift=hop).transpose(2, 0, 1).astype(np.complex64)
        pci = [[3 * p + c for c in range(3)] for p in range(3)]
        freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
        ac = RoomAcoustics(
            clap_times_trim_s=[], clap_pos_enu=np.zeros((0, 3)), clap_drr_5ms_db=[], clap_rt60_broad_s=[],
            rt60_by_band_s={"300-700Hz": 0.45}, rt60_broad_s=0.45, edt_broad_s=0.30, drr_median_db=-3.0,
            critical_dist_m=3.0, early_reflections_ms=[], diffuse_eq_freqs_hz=freqs,
            diffuse_eq_gain_db=np.zeros((3, 3, len(freqs)), dtype=np.float32),
        )
        geom = GeometrySolution(
            phone_pos_enu=p_pos, capsule_pos_enu=cap_pos, clock_offset_s=np.zeros(3),
            coarse_shift_samp=np.zeros(3, dtype=np.int64), ppm_rel=np.zeros(3), mic_gain_db=np.zeros(3),
            critical_dist_m=3.0, event_times_s=np.array([2.5]), event_pos_enu=s_pos[None, :],
            tdoa_median_ms=0.0, tdoa_p90_ms=0.0, tdoa_inlier_pct=100.0, val_tdoa_median_ms=0.0,
            ild_corr_full=1.0, ild_corr_pure_dist=1.0, ild_mae_db=0.0, blind_imu_corr=1.0,
            blind_imu_rmse_us=0.0, joint_imu_corr=1.0, joint_imu_rmse_us=0.0, yaw_bias_deg=0.0,
            n_tdoa_edges=1, n_imu_obs=0, lower_bound_dist_m=np.zeros((3, 3)),
        )
        traj = TrajectoryResult(
            times_trim_s=np.linspace(0.0, dur_s, 50), pos_raw_enu=np.tile(s_pos, (50, 1)),
            pos_smooth_enu=np.tile(s_pos, (50, 1)), vel_smooth_mps=np.zeros((50, 3)),
            confidence=np.ones(50), nearest_phone_idx=np.zeros(50, dtype=int),
            nearest_dist_m=np.full(50, 1.2), active_mask=np.ones(50, dtype=bool),
        )
        Y_full, Pd_f, Pn_f = geometric_steered_mvdr_gpu(Z, pci, geom, traj, acoustics=ac, ref_phone_idx=0, sr=sr, verbose=False)
        Y_span, Pd_s, Pn_s = geometric_steered_mvdr_gpu(
            Z, pci, geom, traj, acoustics=ac, ref_phone_idx=0, sr=sr, active_span_s=(1.8, 3.2), verbose=False
        )
        # P_noise_f inside active_span_s must NOT collapse toward zero compared to full-span P_noise_f!
        ratio_pn = float(np.median(Pn_s) / (np.median(Pn_f) + 1e-18))
        self.assertGreater(ratio_pn, 0.35, f"active_span_s collapsed P_noise_f: ratio={ratio_pn:.3f}")
        Z_lsa_f = spatial_rt60_mmse_lsa(Y_full, Pd_f, Pn_f, ac, traj, sr=sr, verbose=False)
        Z_lsa_s = spatial_rt60_mmse_lsa(Y_span, Pd_s, Pn_s, ac, traj, sr=sr, verbose=False)
        fr0, fr1 = int(2.3 * sr / hop), int(2.8 * sr / hop)
        e_f = float(np.mean(np.abs(Z_lsa_f[:, fr0:fr1]) ** 2))
        e_s = float(np.mean(np.abs(Z_lsa_s[:, fr0:fr1]) ** 2))
        diff_db = abs(10.0 * np.log10((e_s + 1e-18) / (e_f + 1e-18)))
        self.assertLess(diff_db, 1.5, f"active_span_s diverged from full-span MMSE-LSA by {diff_db:.2f} dB")

    def test_bounded_3d_smoother_zero_extrapolation_runaway(self) -> None:
        from swarm_follow import _smooth_person_3d_bounded

        dt = 0.035
        T = 2000  # 70 seconds
        t = np.arange(T) * dt
        obs = np.zeros((T, 3), dtype=np.float64)
        conf = np.zeros(T, dtype=np.float64)

        # Speaker only observed between t = 30.0 s and 36.0 s while moving at ~0.6 m/s
        act = (t >= 30.0) & (t <= 36.0)
        obs[act, 0] = -2.1 + 0.55 * (t[act] - 33.0) / 3.0
        obs[act, 1] = 1.8 - 0.40 * (t[act] - 33.0) / 3.0
        obs[act, 2] = 0.45
        conf[act] = 0.85

        pos_sm, vel_sm = _smooth_person_3d_bounded(obs, conf, dt=dt, vel_tau_s=0.45, sigma_acc=0.6)
        self.assertTrue(np.all(np.isfinite(pos_sm)))
        self.assertTrue(np.all(np.isfinite(vel_sm)))
        # Across all 70 seconds (including 30 s before first observation!), position must remain near [-2.1, 1.8, 0.45]
        center = np.array([-2.1, 1.8, 0.45])
        max_dev = float(np.max(np.linalg.norm(pos_sm - center[None, :], axis=1)))
        self.assertLess(max_dev, 1.1, f"Bounded 3D smoother drifted outside observed room zone: max_dev={max_dev:.2f} m")

    def test_continuous_follow_track_spatial_isolation_and_zero_hard_cutoff(self) -> None:
        from swarm_follow import build_multi_person_continuous_tracks
        from swarm_geometry import GeometrySolution, bandpass

        rng = np.random.default_rng(906)
        sr = 48000
        dur_s = 3.6
        n_s = int(sr * dur_s)
        nfft, hop = 1024, 256

        p_pos = np.array(
            [
                [-0.55, -0.35, 0.0],
                [0.55, -0.35, 0.0],
                [0.35, 0.55, 0.04],
                [-1.10, 0.95, 0.25],
            ],
            dtype=np.float64,
        )
        cap_pos = np.zeros((4, 3, 3), dtype=np.float64)
        for p in range(4):
            for c, dy in enumerate([0.071, 0.037, -0.071]):
                cap_pos[p, c] = p_pos[p] + np.array([0.0, dy, 0.0])

        pos_s1 = np.array([0.25, -0.55, 0.45], dtype=np.float64)  # Close to table phones
        pos_s2 = np.array([-1.85, 1.65, 0.50], dtype=np.float64)  # Distant Room-2 speaker

        t = np.arange(n_s, dtype=np.float64) / sr
        # S1: solo 0.35..1.35 s + overlap 1.50..2.10 s (220 Hz harmonic series + formant noise)
        # S2: overlap 1.50..2.10 s + solo 2.25..3.25 s (335 Hz harmonic series + formant noise, quieter at array)
        s1_src = np.zeros(n_s, dtype=np.float64)
        s2_src = np.zeros(n_s, dtype=np.float64)
        harm1 = sum((1.0 / h) * np.sin(2.0 * np.pi * (220.0 * h) * t) for h in range(1, 9))
        harm2 = sum((1.0 / h) * np.sin(2.0 * np.pi * (335.0 * h) * t) for h in range(1, 8))
        harm1 += 0.25 * bandpass(rng.standard_normal(n_s).astype(np.float32), sr, 300.0, 3400.0)
        harm2 += 0.25 * bandpass(rng.standard_normal(n_s).astype(np.float32), sr, 350.0, 3800.0)

        for a_s, b_s in ((0.35, 1.35), (1.50, 2.10)):
            ia, ib = int(a_s * sr), int(b_s * sr)
            s1_src[ia:ib] = 0.28 * harm1[ia:ib] * np.hanning(ib - ia)
        for a_s, b_s in ((1.50, 2.10), (2.25, 3.25)):
            ia, ib = int(a_s * sr), int(b_s * sr)
            s2_src[ia:ib] = 0.16 * harm2[ia:ib] * np.hanning(ib - ia)

        # Add a sharp clap at pos_s1 at t = 0.20 s
        ic = int(0.20 * sr)
        s1_src[ic : ic + 18] += 0.85 * np.exp(-np.arange(18) / 4.0)

        X = np.zeros((4, n_s, 3), dtype=np.float32)
        for p in range(4):
            for c in range(3):
                d1 = float(np.linalg.norm(pos_s1 - cap_pos[p, c]))
                d2 = float(np.linalg.norm(pos_s2 - cap_pos[p, c]))
                l1 = int(round((d1 / C_SOUND) * sr))
                l2 = int(round((d2 / C_SOUND) * sr))
                h1 = np.zeros(640, dtype=np.float64)
                h2 = np.zeros(640, dtype=np.float64)
                h1[l1] = 1.0 / np.sqrt(d1**2 + 0.16)
                h1[min(639, l1 + 38 + 5 * p)] = 0.24 / np.sqrt(d1**2 + 0.40)  # early room reflection
                h2[l2] = 1.0 / np.sqrt(d2**2 + 0.16)
                h2[min(639, l2 + 44 + 4 * p)] = 0.22 / np.sqrt(d2**2 + 0.50)
                X[p, :, c] = (
                    np.convolve(s1_src, h1)[:n_s]
                    + np.convolve(s2_src, h2)[:n_s]
                    + rng.standard_normal(n_s) * 2.5e-4
                ).astype(np.float32)

        Z = stft(X.transpose(0, 2, 1).reshape(12, n_s), size=nfft, shift=hop).transpose(2, 0, 1).astype(np.complex64)
        pci = [[3 * p + c for c in range(3)] for p in range(4)]
        freqs_eq = np.fft.rfftfreq(nfft, 1.0 / sr)
        ac = RoomAcoustics(
            clap_times_trim_s=[0.20],
            clap_pos_enu=pos_s1[None, :],
            clap_drr_5ms_db=[0.0],
            clap_rt60_broad_s=[0.42],
            rt60_by_band_s={"300-700Hz": 0.42, "700-1500Hz": 0.42},
            rt60_broad_s=0.42,
            edt_broad_s=0.30,
            drr_median_db=0.0,
            critical_dist_m=3.1,
            early_reflections_ms=[4.0, 8.0],
            diffuse_eq_freqs_hz=freqs_eq,
            diffuse_eq_gain_db=np.zeros((4, 3, len(freqs_eq)), dtype=np.float32),
            diffuse_coh_12_freqs_hz=freqs_eq,
            diffuse_coh_12=np.tile(np.sinc(2.0 * freqs_eq * 0.11 / C_SOUND)[None, :], (4, 1)).astype(np.float32),
        )
        geom = GeometrySolution(
            phone_pos_enu=p_pos,
            capsule_pos_enu=cap_pos,
            clock_offset_s=np.zeros(4),
            coarse_shift_samp=np.zeros(4, dtype=np.int64),
            ppm_rel=np.zeros(4),
            mic_gain_db=np.zeros(4),
            critical_dist_m=3.1,
            event_times_s=np.array([0.8, 2.7]),
            event_pos_enu=np.vstack([pos_s1, pos_s2]),
            tdoa_median_ms=0.0,
            tdoa_p90_ms=0.0,
            tdoa_inlier_pct=100.0,
            val_tdoa_median_ms=0.0,
            ild_corr_full=1.0,
            ild_corr_pure_dist=1.0,
            ild_mae_db=0.0,
            blind_imu_corr=1.0,
            blind_imu_rmse_us=0.0,
            joint_imu_corr=1.0,
            joint_imu_rmse_us=0.0,
            yaw_bias_deg=0.0,
            n_tdoa_edges=6,
            n_imu_obs=0,
            lower_bound_dist_m=np.zeros((4, 4)),
        )

        def _mk_tr(pos: np.ndarray) -> TrajectoryResult:
            d_p = np.linalg.norm(pos[None, :] - p_pos, axis=1)
            return TrajectoryResult(
                times_trim_s=np.linspace(0.0, dur_s, 60),
                pos_raw_enu=np.tile(pos, (60, 1)),
                pos_smooth_enu=np.tile(pos, (60, 1)),
                vel_smooth_mps=np.zeros((60, 3)),
                confidence=np.ones(60),
                nearest_phone_idx=np.full(60, int(np.argmin(d_p)), dtype=int),
                nearest_dist_m=np.full(60, float(np.min(d_p))),
                active_mask=np.ones(60, dtype=bool),
            )

        t_20 = np.arange(int(dur_s / 0.02)) * 0.02
        cal1 = (((t_20 >= 0.35) & (t_20 <= 1.35)) | ((t_20 >= 1.50) & (t_20 <= 2.10))).astype(np.float32)
        cal2 = (((t_20 >= 1.50) & (t_20 <= 2.10)) | ((t_20 >= 2.25) & (t_20 <= 3.25))).astype(np.float32)

        outs = build_multi_person_continuous_tracks(
            Z,
            X,
            pci,
            geom,
            ac,
            person_trajs=[_mk_tr(pos_s1), _mk_tr(pos_s2)],
            person_f0s_hz=[220.0, 335.0],
            person_cal_masks_20ms=[cal1, cal2],
            sr=sr,
            cv_model=None,
        )
        y1, _, st1 = outs[0]
        y2, _, st2 = outs[1]
        self.assertTrue(np.all(np.isfinite(y1)))
        self.assertTrue(np.all(np.isfinite(y2)))

        # 1. Zero hard-zero digital mute cutoffs: every 60 ms window across the recording has non-zero continuous energy!
        w_chk = int(0.060 * sr)
        min_rms1 = float(np.min(np.sqrt(np.mean(y1[: (n_s // w_chk) * w_chk].reshape(-1, w_chk) ** 2, axis=1))))
        min_rms2 = float(np.min(np.sqrt(np.mean(y2[: (n_s // w_chk) * w_chk].reshape(-1, w_chk) ** 2, axis=1))))
        self.assertGreater(min_rms1, 1e-6, "Track 1 suffered a hard-zero mute cutoff!")
        self.assertGreater(min_rms2, 1e-6, "Track 2 suffered a hard-zero mute cutoff!")

        # 2. Both tracks achieve strong positive spatial crosstalk isolation (including distant Speaker 2!)
        s1_solo = (t >= 0.45) & (t <= 1.25)
        s2_solo = (t >= 2.35) & (t <= 3.15)
        ov_span = (t >= 1.58) & (t <= 2.02)
        xt1_db = 10.0 * np.log10(float(np.mean(y1[s1_solo] ** 2)) / (float(np.mean(y1[s2_solo] ** 2)) + 1e-18))
        xt2_db = 10.0 * np.log10(float(np.mean(y2[s2_solo] ** 2)) / (float(np.mean(y2[s1_solo] ** 2)) + 1e-18))
        self.assertGreater(xt1_db, 12.0, f"Continuous follow Track 1 crosstalk isolation too low: {xt1_db:.1f} dB")
        self.assertGreater(xt2_db, 10.0, f"Continuous follow Track 2 crosstalk isolation too low: {xt2_db:.1f} dB")

        # 3. Overlap preservation: neither speaker is ducked/killed during simultaneous overlap!
        ov1_db = 10.0 * np.log10(float(np.mean(y1[ov_span] ** 2)) / (float(np.mean(y1[s1_solo] ** 2)) + 1e-18))
        ov2_db = 10.0 * np.log10(float(np.mean(y2[ov_span] ** 2)) / (float(np.mean(y2[s2_solo] ** 2)) + 1e-18))
        self.assertGreater(ov1_db, -6.0, f"Speaker 1 collapsed during overlap: {ov1_db:+.1f} dB")
        self.assertGreater(ov2_db, -6.0, f"Speaker 2 collapsed during overlap: {ov2_db:+.1f} dB")


if __name__ == "__main__":
    unittest.main()
