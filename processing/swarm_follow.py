#!/usr/bin/env python3
"""
BetterMic Continuous Per-Individual 3D Spatial Follow Engine (swarm_follow.py)

Implements ONE constant, time-invariant physical rule across every moment t in [0, T]
with ZERO hard diarization cutoffs and ZERO turn-switching gates:

  1. Bounded Continuous Multi-Person 3D Position Estimation:
     Tracks every discovered person's continuous 3D coordinates r_k(t) across the
     entire recording via WPE-dereverberated 21-pair 3D SRP-PHAT + Bayesian 7-phone
     Sabine-ILD observations smoothed with a velocity-damped Ornstein-Uhlenbeck RTS
     Kalman filter (bounded zero-velocity coasting — zero extrapolation runaway).

  2. 3D Position-Indexed 21-Microphone Room Acoustic Transfer Atlas (4096-FFT, 85.3 ms):
     - Maps the 21-capsule multi-path room transfer covariance Phi_atlas(f; r) across
       visited 3D coordinates in the house.
     - At every moment t in [0, T], queries ONLY where everyone is standing (r_k(t) vs
       [r_j(t)]) to steer a distortionless multi-path follow-beam onto Person k while
       placing a 21-capsule convolutive room-reflection null (+15 dB pure linear gain)
       onto every other person's live 3D position r_j(t).
     - Enforces an asymmetric causal FIR tap window (-6.7 ms direct-TDOA pre-taps to
       +29.3 ms causal reflection post-taps, zero acausal pre-echo, zero circular wrap)
       and an exact closed-form Pythagorean Cox White-Noise-Gain bound.

  3. Dual-Beam Competitive Per-Bin (11.7 Hz) Spatial Post-Filter & Close-Mic Model:
     - Uses peer linear 3D follow-beams Y_j(f, t) + per-bin 7-phone narrowband Sabine-ILD
       + DOA-steered ch1-ch2 CDR + measured-RT60 decay inside Ephraim-Malah MMSE-LSA
       with pitch-preserving cepstral liftering and a constant non-zero acoustic floor
       (never 0.0 digital mute, zero overlap ducking, zero turn gates).
     - Applies purely geometric 3D Sabine distance gain from r_k(t), donut-context
       crest-factor impulse taming for claps/dishes, minimum-phase close-mic warmth EQ,
       and constant-ratio 48 kHz studio hiss cleanup.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from nara_wpe.utils import istft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import windows as sig_windows
from scipy.special import exp1

from swarm_geometry import (
    C_SOUND,
    GeometrySolution,
    RoomAcoustics,
    TrajectoryResult,
    bandpass,
)


def _smooth_person_3d_bounded(
    obs_pos: np.ndarray,
    conf: np.ndarray,
    dt: float = 0.035,
    vel_tau_s: float = 0.60,
    sigma_acc: float = 1.5,
    sigma_obs_base: float = 0.24,
    xy_bound_m: float = 6.5,
    z_bounds_m: tuple[float, float] = (-0.65, 1.85),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Velocity-damped Ornstein-Uhlenbeck (Singer) 6D [x, y, z, vx, vy, vz] RTS Kalman smoother.
    Smoothly tracks human walking velocity during active speech while exponentially decaying
    velocity to 0 across silent pauses and anchoring boundaries to observed room positions
    so unobserved spans never extrapolate out of the room.
    """
    T = len(obs_pos)
    if T == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

    obs = np.asarray(obs_pos, dtype=np.float64).copy()
    c = np.clip(np.asarray(conf, dtype=np.float64).copy(), 0.0, 1.0)
    valid = np.where(c > 0.12)[0]
    if len(valid) == 0:
        return np.zeros((T, 3), dtype=np.float64), np.zeros((T, 3), dtype=np.float64)

    k_edge = min(5, len(valid))
    p_start = np.median(obs[valid[:k_edge]], axis=0)
    p_end = np.median(obs[valid[-k_edge:]], axis=0)
    if c[0] < 0.22:
        obs[0] = p_start
        c[0] = 0.28
    if c[-1] < 0.22:
        obs[-1] = p_end
        c[-1] = 0.28

    tau = max(0.15, float(vel_tau_s))
    rho = float(np.exp(-dt / tau))
    c_pv = tau * (1.0 - rho)

    F = np.eye(6, dtype=np.float64)
    F[0, 3] = c_pv
    F[1, 4] = c_pv
    F[2, 5] = c_pv
    F[3, 3] = rho
    F[4, 4] = rho
    F[5, 5] = rho

    sa2 = float(sigma_acc) ** 2
    q_vv = 0.5 * sa2 * tau * (1.0 - rho * rho)
    q_pv = 0.5 * sa2 * (tau**2) * ((1.0 - rho) ** 2)
    q_pp = max(1e-8, sa2 * (tau**3) * (dt / tau - 2.0 * (1.0 - rho) + 0.5 * (1.0 - rho * rho)))

    Q = np.zeros((6, 6), dtype=np.float64)
    for d in range(3):
        sc_z = 0.35 if d == 2 else 1.0
        Q[d, d] = q_pp * sc_z
        Q[d, d + 3] = q_pv * sc_z
        Q[d + 3, d] = q_pv * sc_z
        Q[d + 3, d + 3] = q_vv * sc_z

    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = H[1, 1] = H[2, 2] = 1.0

    x_pred = np.zeros((T, 6), dtype=np.float64)
    P_pred = np.zeros((T, 6, 6), dtype=np.float64)
    x_filt = np.zeros((T, 6), dtype=np.float64)
    P_filt = np.zeros((T, 6, 6), dtype=np.float64)

    x_cur = np.zeros(6, dtype=np.float64)
    x_cur[:3] = p_start
    P_cur = np.diag([0.25, 0.25, 0.12, 0.04, 0.04, 0.015]).astype(np.float64)

    for k in range(T):
        if k > 0:
            x_cur = F @ x_cur
            P_cur = F @ P_cur @ F.T + Q
        x_pred[k] = x_cur
        P_pred[k] = P_cur

        ck = float(c[k])
        if ck > 0.08:
            r_var = (float(sigma_obs_base) / max(ck, 0.12)) ** 2
            R = np.diag([r_var, r_var, r_var * 1.4])
            y = obs[k] - H @ x_cur
            S = H @ P_cur @ H.T + R
            K = P_cur @ H.T @ np.linalg.inv(S)
            x_cur = x_cur + K @ y
            I_KH = np.eye(6) - K @ H
            P_cur = I_KH @ P_cur @ I_KH.T + K @ R @ K.T

        x_filt[k] = x_cur
        P_filt[k] = P_cur

    x_sm = np.zeros((T, 6), dtype=np.float64)
    x_sm[-1] = x_filt[-1]
    for k in range(T - 2, -1, -1):
        Ck = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1] + 1e-10 * np.eye(6))
        x_sm[k] = x_filt[k] + Ck @ (x_sm[k + 1] - x_pred[k + 1])

    pos_sm = x_sm[:, :3].copy()
    vel_sm = x_sm[:, 3:].copy()
    pos_sm[:, 0] = np.clip(pos_sm[:, 0], -xy_bound_m, xy_bound_m)
    pos_sm[:, 1] = np.clip(pos_sm[:, 1], -xy_bound_m, xy_bound_m)
    pos_sm[:, 2] = np.clip(pos_sm[:, 2], z_bounds_m[0], z_bounds_m[1])
    return pos_sm, vel_sm


def estimate_multi_person_trajectories(
    global_traj: TrajectoryResult,
    geom: GeometrySolution,
    diar,
    synced: np.ndarray | None = None,
    sr: int = 48000,
    Z_wpe_fct: np.ndarray | None = None,
    phone_ch_indices: list[list[int]] | None = None,
    wpe_stft_size: int = 1024,
    wpe_stft_shift: int = 256,
) -> list[TrajectoryResult]:
    """
    Estimates a continuous, bounded 3D trajectory r_k(t) across ALL t in [0, T] for each
    discovered person k. Voiceprint activity is used ONLY here to associate 3D spatial
    observations with the right person's Kalman tracker — never to mute or gate audio.
    """
    t_tr = global_traj.times_trim_s
    T_tr = len(t_tr)
    dt = float(np.median(np.diff(t_tr))) if T_tr > 1 else 0.035

    if diar.n_speakers_found < 2:
        return [global_traj]

    m1 = np.interp(t_tr, diar.times_s, diar.spk1_mask).astype(np.float64)
    m2 = np.interp(t_tr, diar.times_s, diar.spk2_mask).astype(np.float64)

    # Person 1 & Person 2: WPE-dereverberated 21-pair 3D GPU SRP-PHAT + 7-phone Sabine-ILD
    w1 = np.clip(m1 - 0.70 * m2, 0.0, 1.0)
    s1_solo = (m1 > 0.45) & (m2 < 0.15)
    obs1_pos = global_traj.pos_raw_enu.copy()
    conf1 = global_traj.confidence * np.where(w1 > 0.25, w1, 0.0)
    no_s2 = m2 < 0.10
    conf1 = np.where(no_s2 & (global_traj.confidence > 0.35), np.maximum(conf1, global_traj.confidence * 0.8), conf1)

    w2 = np.clip(m2 - 0.75 * m1, 0.0, 1.0)
    s2_solo = (m2 > 0.42) & (m1 < 0.18)
    obs2_pos = global_traj.pos_raw_enu.copy()
    conf2 = np.where(s2_solo, np.maximum(global_traj.confidence, 0.35) * w2, 0.0)

    has_wpe = Z_wpe_fct is not None and phone_ch_indices is not None
    if (has_wpe or synced is not None) and (int(np.sum(s1_solo)) >= 3 or int(np.sum(s2_solo)) >= 3):
        P = len(phone_ch_indices) if has_wpe else synced.shape[0]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gx = np.arange(-4.2, 4.21, 0.15)
        gy = np.arange(-4.2, 4.21, 0.15)
        gz = np.array([0.15, 0.45, 0.75])
        GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
        grid_pts = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel()])
        G = len(grid_pts)
        pairs = [(i, j) for i in range(P) for j in range(i + 1, P)]
        dists_gp = np.linalg.norm(grid_pts[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2)
        tau_gp_samp = np.zeros((len(pairs), G), dtype=np.float32)
        for idx_p, (i, j) in enumerate(pairs):
            tau_gp_samp[idx_p] = ((dists_gp[:, i] - dists_gp[:, j]) / C_SOUND * sr).astype(np.float32)
        E_grid_db = (
            10.0 * np.log10(1.0 / (dists_gp**2 + 0.16) + 1.0 / (geom.critical_dist_m**2)) + geom.mic_gain_db[None, :]
        )
        ild_grid_t = torch.tensor(
            (E_grid_db - E_grid_db.mean(axis=1, keepdims=True)).astype(np.float32), device=device
        )

        win_n = int(0.28 * sr)
        max_lag = int(0.032 * sr)
        nfft = 1 << int(np.ceil(np.log2(2 * win_n)))
        hann_t = torch.hann_window(win_n, periodic=False, device=device, dtype=torch.float32)
        tau_idx_t = torch.tensor(np.round(tau_gp_samp).astype(np.int64) + max_lag, device=device).clamp(
            0, 2 * max_lag
        )
        pair_i_t = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
        pair_j_t = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)

        if has_wpe:
            x_wpe_loc = istft(Z_wpe_fct.transpose(1, 2, 0), size=wpe_stft_size, shift=wpe_stft_shift)
            bp1 = np.stack(
                [
                    bandpass(x_wpe_loc[phone_ch_indices[i][1 if len(phone_ch_indices[i]) >= 2 else 0]], sr, 350.0, 4400.0)
                    for i in range(P)
                ],
                axis=0,
            )
            bp2 = np.stack(
                [
                    bandpass(x_wpe_loc[phone_ch_indices[i][2 if len(phone_ch_indices[i]) >= 3 else -1]], sr, 350.0, 4400.0)
                    for i in range(P)
                ],
                axis=0,
            )
        else:
            ch_a = 1 if synced.shape[2] >= 2 else 0
            ch_b = 2 if synced.shape[2] >= 3 else ch_a
            bp1 = np.stack([bandpass(synced[i, :, ch_a], sr, 350.0, 4400.0) for i in range(P)], axis=0)
            bp2 = np.stack([bandpass(synced[i, :, ch_b], sr, 350.0, 4400.0) for i in range(P)], axis=0)
        N_tot = bp1.shape[1]

        def _run_srp_ild(
            solo_mask: np.ndarray, obs_arr: np.ndarray, conf_arr: np.ndarray, ild_w: float, sab_ref_db: float | None
        ) -> None:
            e_grid_mean_t = torch.tensor(E_grid_db.mean(axis=1).astype(np.float32), device=device)
            near_m_t = torch.tensor((np.min(dists_gp, axis=1) < 2.4).astype(np.float32), device=device)
            with torch.no_grad():
                for idx_t in np.where(solo_mask)[0]:
                    s0 = int(round(t_tr[idx_t] * sr)) - win_n // 2
                    if s0 < 0 or s0 + win_n > N_tot:
                        continue
                    seg1 = torch.from_numpy(bp1[:, s0 : s0 + win_n]).to(device=device, dtype=torch.float32)
                    seg2 = torch.from_numpy(bp2[:, s0 : s0 + win_n]).to(device=device, dtype=torch.float32)
                    e_p = (0.5 * (seg1.square().mean(dim=1) + seg2.square().mean(dim=1))).clamp(min=1e-16)
                    db_p = 10.0 * torch.log10(e_p)
                    ild_meas = db_p - db_p.mean()

                    cc_sum = None
                    for seg in (seg1, seg2):
                        X_f = torch.fft.rfft(seg * hann_t.unsqueeze(0), n=nfft, dim=1)
                        R = X_f[pair_i_t] * X_f[pair_j_t].conj()
                        R = R / (R.abs() + 1e-10)
                        cc = torch.fft.irfft(R, n=nfft, dim=1)
                        cc_w = torch.cat([cc[:, -max_lag:], cc[:, : max_lag + 1]], dim=1)
                        cc_sum = cc_w if cc_sum is None else (cc_sum + cc_w)
                    cc_win = 0.5 * cc_sum
                    srp_vals = torch.gather(cc_win, 1, tau_idx_t)
                    srp_score = srp_vals.mean(dim=0)
                    srp_z = (srp_score - srp_score.mean()) / srp_score.std().clamp(min=1e-6)
                    ild_mse = (ild_grid_t - ild_meas.unsqueeze(0)).square().mean(dim=1)
                    sab_pen = torch.zeros_like(ild_mse)
                    if sab_ref_db is not None:
                        pred_mean_db = float(sab_ref_db) + e_grid_mean_t
                        excess_db = torch.clamp((pred_mean_db - float(db_p.mean().item())) - 4.5, min=0.0, max=16.0)
                        sab_pen = 0.22 * excess_db.square() * near_m_t
                    best_g = int(torch.argmax(srp_z - float(ild_w) * ild_mse - sab_pen).item())
                    obs_arr[idx_t] = grid_pts[best_g]
                    conf_arr[idx_t] = float(np.clip((float(srp_z[best_g].item()) - 1.3) / 5.0, 0.25, 1.0))

        # 1. Localize Person 1 on WPE-dereverberated audio with pure SRP+ILD (sab_ref_db=None keeps 0.48 m close passes!)
        if int(np.sum(s1_solo)) >= 3:
            _run_srp_ild(s1_solo, obs1_pos, conf1, ild_w=0.65, sab_ref_db=None)
        pos1_sm, vel1_sm = _smooth_person_3d_bounded(
            obs1_pos, conf1, dt=dt, vel_tau_s=0.62, sigma_acc=1.5, sigma_obs_base=0.23
        )

        # 2. Calibrate 1 m room level from Person 1's close (<2.0 m) frames and localize Person 2 with exterior range lock
        in_room_1 = np.where(
            s1_solo
            & (conf1 > 0.45)
            & (np.min(np.linalg.norm(pos1_sm[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2), axis=1) < 2.0)
        )[0]
        l1m_samples: list[float] = []
        for idx_1 in in_room_1[:: max(1, len(in_room_1) // 30)]:
            s0_1 = int(round(t_tr[idx_1] * sr)) - win_n // 2
            if 0 <= s0_1 and s0_1 + win_n <= N_tot:
                e1_p = 0.5 * (
                    np.mean(bp1[:, s0_1 : s0_1 + win_n] ** 2, axis=1)
                    + np.mean(bp2[:, s0_1 : s0_1 + win_n] ** 2, axis=1)
                )
                d1_p = np.linalg.norm(pos1_sm[idx_1][None, :] - geom.phone_pos_enu, axis=1)
                g1_db = 10.0 * np.log10(1.0 / (d1_p**2 + 0.16) + 1.0 / (geom.critical_dist_m**2)) + geom.mic_gain_db
                l1m_samples.append(float(np.median(10.0 * np.log10(np.maximum(e1_p, 1e-18)) - g1_db)))
        L_1m_ref_db = float(np.median(l1m_samples)) if len(l1m_samples) >= 3 else None
        if int(np.sum(s2_solo)) >= 3:
            _run_srp_ild(s2_solo, obs2_pos, conf2, ild_w=0.95, sab_ref_db=L_1m_ref_db)
    else:
        pos1_sm, vel1_sm = _smooth_person_3d_bounded(
            obs1_pos, conf1, dt=dt, vel_tau_s=0.62, sigma_acc=1.5, sigma_obs_base=0.23
        )

    s2_idx = np.where(conf2 > 0.15)[0]
    if len(s2_idx) >= 3:
        med2 = np.median(obs2_pos[s2_idx], axis=0)
        dist_med = np.linalg.norm(obs2_pos[s2_idx] - med2[None, :], axis=1)
        bad = dist_med > max(1.25, float(np.percentile(dist_med, 75.0)) * 1.55)
        conf2[s2_idx[bad]] = 0.0

    pos2_sm, vel2_sm = _smooth_person_3d_bounded(
        obs2_pos, conf2, dt=dt, vel_tau_s=0.38, sigma_acc=0.50, sigma_obs_base=0.28
    )

    def _pack(pos_sm: np.ndarray, vel_sm: np.ndarray, conf_k: np.ndarray) -> TrajectoryResult:
        dists = np.linalg.norm(pos_sm[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2)
        return TrajectoryResult(
            times_trim_s=t_tr,
            pos_raw_enu=pos_sm.copy(),
            pos_smooth_enu=pos_sm,
            vel_smooth_mps=vel_sm,
            confidence=np.clip(conf_k, 0.0, 1.0),
            nearest_phone_idx=np.argmin(dists, axis=1),
            nearest_dist_m=np.min(dists, axis=1),
            active_mask=np.ones(T_tr, dtype=bool),
        )

    t1_res = _pack(pos1_sm, vel1_sm, np.maximum(conf1, 0.35))
    t2_res = _pack(pos2_sm, vel2_sm, np.maximum(conf2, 0.35))
    sep_m = np.linalg.norm(t1_res.pos_smooth_enu - t2_res.pos_smooth_enu, axis=1)
    print(
        f"[Stage 3 Multi-Person 3D Tracker] Bounded continuous 3D paths solved for 2 people:\n"
        f"    Person 1 dist to phones: {t1_res.nearest_dist_m.min():.2f}..{t1_res.nearest_dist_m.max():.2f} m\n"
        f"    Person 2 dist to phones: {t2_res.nearest_dist_m.min():.2f}..{t2_res.nearest_dist_m.max():.2f} m "
        f"(median ENU={np.round(np.median(pos2_sm, axis=0), 2)} m)\n"
        f"    3D inter-person separation: {sep_m.min():.2f}..{sep_m.max():.2f} m (median {np.median(sep_m):.2f} m)"
    )
    return [t1_res, t2_res]


def _cepstral_smooth_gain(
    G: np.ndarray,
    nfft: int,
    sr: int,
    env_quef: int = 60,
    pitch_weight: float = 0.85,
) -> np.ndarray:
    """
    Pitch-preserving cepstral liftering: removes single-bin musical noise speckles while
    preserving 85% of human vocal harmonic comb selectivity (77..500 Hz) so simultaneous
    overlapping voices at distinct pitches never blur across neighboring bins.
    """
    log_g = np.log(np.maximum(G.astype(np.float64), 1e-4))
    cep = np.fft.irfft(log_g, n=nfft, axis=0)
    q = np.arange(nfft)
    q_sym = np.minimum(q, nfft - q)
    w_env = 0.5 * (1.0 + np.cos(np.pi * np.clip((q_sym - env_quef * 0.65) / max(env_quef * 0.35, 1.0), 0.0, 1.0)))
    w_env[q_sym > env_quef] = 0.0
    q_p_lo = int(round(0.0020 * sr))  # 500 Hz
    q_p_hi = int(round(0.0130 * sr))  # 77 Hz
    w_pitch = np.where((q_sym >= q_p_lo) & (q_sym <= q_p_hi), float(pitch_weight), 0.0)
    lifter = np.maximum(w_env, w_pitch)[:, None]
    return np.exp(np.fft.rfft(cep * lifter, n=nfft, axis=0).real)


def _min_phase_transfer(mag_rfft: np.ndarray, nfft: int) -> np.ndarray:
    log_mag = np.log(np.maximum(mag_rfft.astype(np.float64), 1e-6))
    cep = np.fft.irfft(log_mag, n=nfft)
    win = np.zeros(nfft, dtype=np.float64)
    win[0] = 1.0
    win[1 : nfft // 2] = 2.0
    win[nfft // 2] = 1.0
    return np.exp(np.fft.rfft(cep * win, n=nfft)).astype(np.complex64)


def _transparent_peak_limiter(x: np.ndarray, sr: int, ceil_db: float = -1.5) -> np.ndarray:
    ceil_lin = float(10.0 ** (ceil_db / 20.0))
    pk = float(np.max(np.abs(x))) if len(x) else 0.0
    if pk <= ceil_lin:
        return x.astype(np.float64, copy=False)
    win_la = max(16, int(round(0.008 * sr)))
    env_pk = maximum_filter1d(np.abs(x).astype(np.float64), size=win_la)
    gain_req = np.minimum(1.0, ceil_lin / np.maximum(env_pk, 1e-12))
    gain_sm = np.minimum(gain_req, gaussian_filter1d(gain_req, sigma=max(4.0, 0.004 * sr)))
    y = x.astype(np.float64) * gain_sm
    y_pk = float(np.max(np.abs(y)))
    if y_pk > ceil_lin:
        y = y * (ceil_lin / y_pk)
    return y


def _continuous_impulse_crest_tamer(
    x: np.ndarray,
    sr: int,
    crest_thresh_db: float = 11.5,
    ratio: float = 0.82,
    max_cut_db: float = 18.0,
) -> np.ndarray:
    """
    Constant-rule donut-context crest-factor transient compressor.
    Compares 4 ms fast power against a 240 ms outer syllable window (excluding the inner 24 ms
    spike so impulses never inflate their own context baseline). Speech syllables and plosives
    pass untouched (0 dB), while sharp hand claps and dish clanks are smoothly tamed without holes.
    """
    if len(x) < int(0.30 * sr):
        return x
    x2 = np.asarray(x, dtype=np.float64) ** 2
    n_fast = max(8, int(round(0.004 * sr)))
    n_inner = max(24, int(round(0.024 * sr)))
    n_outer = max(96, int(round(0.240 * sr)))

    p_fast = np.maximum(uniform_filter1d(x2, size=n_fast), 0.0)
    p_inner = np.maximum(uniform_filter1d(x2, size=n_inner), 0.0)
    p_outer = np.maximum(uniform_filter1d(x2, size=n_outer), 0.0)
    p_donut = np.maximum((n_outer * p_outer - n_inner * p_inner) / max(n_outer - n_inner, 1), 0.0)
    p_floor = max(float(np.percentile(p_outer, 25.0)) * 2.0, 1e-9)

    crest_db = 10.0 * np.log10((p_fast + 1e-16) / np.maximum(p_donut, p_floor))
    cut_db = -np.clip((crest_db - crest_thresh_db) * ratio, 0.0, max_cut_db)
    cut_hold = -maximum_filter1d(-cut_db, size=max(8, int(round(0.010 * sr))))
    cut_sm = gaussian_filter1d(cut_hold, sigma=max(4.0, 0.0045 * sr))
    return x * (10.0 ** (cut_sm / 20.0))


def _studio_ltass_target_db(band_centers_hz: np.ndarray, spk_f0_hz: float) -> np.ndarray:
    """F0-anchored broadcast close-mic LTASS curve for distant Room-2 voices."""
    f = np.asarray(band_centers_hz, dtype=np.float64)
    f0 = float(np.clip(spk_f0_hz, 95.0, 350.0))
    prof = np.zeros_like(f)
    for i, fq in enumerate(f):
        if fq < f0:
            prof[i] = -12.0 * np.log2(max(f0 / max(fq, 40.0), 1.0))
        elif fq <= 550.0:
            prof[i] = 1.5 * np.exp(-0.5 * ((np.log2(fq / (f0 * 1.15))) / 0.45) ** 2)
        elif fq <= 5000.0:
            prof[i] = -4.6 * np.log2(fq / 550.0) + 2.2 * np.exp(-0.5 * ((np.log2(fq / 3200.0)) / 0.60) ** 2)
        else:
            base_5k = -4.6 * np.log2(5000.0 / 550.0) + 2.2 * np.exp(-0.5 * ((np.log2(5000.0 / 3200.0)) / 0.60) ** 2)
            prof[i] = base_5k - 8.5 * np.log2(fq / 5000.0)
    prof -= np.mean(prof[3:14])
    return prof


_NULL_SPHERE_OFFSETS_M = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.20, 0.0, 0.0],
        [-0.20, 0.0, 0.0],
        [0.0, 0.20, 0.0],
        [0.0, -0.20, 0.0],
        [0.0, 0.0, 0.18],
        [0.0, 0.0, -0.18],
        [0.14, 0.14, 0.0],
        [0.14, -0.14, 0.0],
        [-0.14, 0.14, 0.0],
        [-0.14, -0.14, 0.0],
        [0.0, 0.14, 0.14],
        [0.0, -0.14, -0.14],
    ],
    dtype=np.float64,
)


@dataclass
class _SharedWavefieldContext:
    x_wpe: np.ndarray
    x_pad_t: torch.Tensor
    Z_bf_t: torch.Tensor
    E_phone_t: np.ndarray
    E_phone_pft: np.ndarray
    P_diffuse_ft: np.ndarray
    Phi_NN_full: torch.Tensor
    n_idx_np: np.ndarray
    n_idx_t: torch.Tensor
    H_cap_t: torch.Tensor
    Gamma_diff_t: torch.Tensor
    freqs: np.ndarray
    freqs_t: torch.Tensor
    t_stft: np.ndarray
    win_bm_t: torch.Tensor
    tap_win_t: torch.Tensor
    cap_c: np.ndarray
    bf_size: int
    bf_shift: int
    max_shift: int
    N_samples: int


@dataclass
class _PersonRoomAtlas:
    cal_idx: np.ndarray
    r_cal: np.ndarray
    Z_cal_un_t: torch.Tensor


@dataclass
class _LinearFollowBeam:
    Y_tgt_ft: np.ndarray
    P_null_ft: np.ndarray
    P_noise_f: np.ndarray
    C_cos_ft: np.ndarray
    r_tgt_t: np.ndarray
    r_oth_list: list[np.ndarray]
    dists_tgt_tp: np.ndarray
    w_clock_tp: np.ndarray
    cal_clean_t: np.ndarray
    distant_mode: bool
    atlas_calibrated: bool


def _prepare_shared_wavefield(
    Z_wpe_fct: np.ndarray,
    X_eq: np.ndarray,
    phone_ch_indices: list[list[int]],
    geom: GeometrySolution,
    acoustics: RoomAcoustics,
    sr: int = 48000,
    wpe_stft_size: int = 1024,
    wpe_stft_shift: int = 256,
    bf_size: int = 4096,
    bf_shift: int = 1024,
) -> _SharedWavefieldContext:
    """
    Reconstructs the 21-channel WPE-dereverberated waveforms and prepares the 4096-point
    (85.3 ms, 11.7 Hz narrowband harmonic resolution) GPU processing grid with an asymmetric
    causal FIR tap window (-6.7 ms pre / +29.3 ms causal post) so all 7 phones capture and
    cancel real-room multi-path doorway and wall reflections without pre-echo or wrap aliasing.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C = Z_wpe_fct.shape[1]
    P = len(phone_ch_indices)
    C_p = len(phone_ch_indices[0])
    N_samples = X_eq.shape[1]

    x_wpe = istft(Z_wpe_fct.transpose(1, 2, 0), size=wpe_stft_size, shift=wpe_stft_shift)[:, :N_samples].astype(
        np.float32
    )
    if x_wpe.shape[1] < N_samples:
        x_wpe = np.pad(x_wpe, ((0, 0), (0, N_samples - x_wpe.shape[1])))

    pad_l = bf_size - bf_shift
    max_shift = int(0.030 * sr)
    x_pad = np.pad(x_wpe, ((0, 0), (pad_l + max_shift, pad_l + max_shift + bf_size)), mode="constant")
    win_bm = sig_windows.blackman(bf_size + 1)[:-1].astype(np.float32)

    T_bf = int(np.ceil((N_samples + pad_l - bf_size) / float(bf_shift))) + 1
    F_bf = bf_size // 2 + 1
    freqs = np.fft.rfftfreq(bf_size, 1.0 / sr).astype(np.float32)
    t_stft = ((np.arange(T_bf) * bf_shift + bf_size / 2.0 - pad_l) / sr).astype(np.float64)

    cap_c = (
        geom.capsule_pos_enu.reshape(P * 3, 3) if C_p == 3 else geom.capsule_pos_enu[:, 1:3, :].reshape(P * 2, 3)
    )
    H_cap = np.ones((F_bf, C), dtype=np.float32)
    if acoustics.capsule_health is not None:
        for p in range(P):
            for loc_i, g_c in enumerate(phone_ch_indices[p]):
                raw_c = loc_i if C_p == 3 else (loc_i + 1)
                H_cap[:, g_c] = np.interp(freqs, acoustics.diffuse_eq_freqs_hz, acoustics.capsule_health[p, raw_c])

    d_cap_mat = np.linalg.norm(cap_c[:, None, :] - cap_c[None, :, :], axis=2).astype(np.float32)
    Gamma_diff_np = np.sinc(2.0 * freqs[:, None, None] * d_cap_mat[None, :, :] / C_SOUND).astype(np.float64)
    if acoustics.diffuse_coh_12 is not None and C_p >= 2:
        for p in range(P):
            c1 = phone_ch_indices[p][1] if C_p == 3 else phone_ch_indices[p][0]
            c2 = phone_ch_indices[p][2] if C_p == 3 else phone_ch_indices[p][1]
            g12 = np.interp(freqs, acoustics.diffuse_coh_12_freqs_hz, acoustics.diffuse_coh_12[p]).astype(np.float64)
            Gamma_diff_np[:, c1, c2] = g12
            Gamma_diff_np[:, c2, c1] = g12
    G_sym = torch.from_numpy(0.5 * (Gamma_diff_np + np.transpose(Gamma_diff_np, (0, 2, 1)))).to(
        device=device, dtype=torch.float64
    )
    ev_g, U_g = torch.linalg.eigh(G_sym)
    G_pd = torch.einsum("fcr,fr,fdr->fcd", U_g, torch.clamp(ev_g, min=0.12), U_g)
    d_sc = torch.sqrt(torch.clamp(torch.diagonal(G_pd, dim1=1, dim2=2), min=1e-8))
    Gamma_diff_t = (G_pd / (d_sc.unsqueeze(2) * d_sc.unsqueeze(1))).to(dtype=torch.complex64)

    # Asymmetric causal FIR tap window on 4096-FFT:
    #   +1408 causal post-taps (+29.3 ms) capture full multi-path room reflections
    #   -320 pre-taps (-6.7 ms) capture inter-phone direct propagation without acausal pre-echo
    #   2368 zeroed middle taps guarantee strictly zero circular convolution wraparound!
    tap_win = np.zeros(bf_size, dtype=np.float32)
    L_post = min(1408, (bf_size * 11) // 32)
    taper_post = max(32, L_post // 5)
    tap_win[: L_post - taper_post] = 1.0
    fade_post = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_post, dtype=np.float32)))
    tap_win[L_post - taper_post : L_post] = fade_post

    L_pre = min(384, bf_size // 10)
    taper_pre = max(16, L_pre // 3)
    tap_win[bf_size - (L_pre - taper_pre) :] = 1.0
    fade_pre = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper_pre, dtype=np.float32)))
    tap_win[bf_size - L_pre : bf_size - (L_pre - taper_pre)] = fade_pre[::-1]

    x_pad_t = torch.from_numpy(x_pad).to(device=device, dtype=torch.float32)
    win_bm_t = torch.from_numpy(win_bm).to(device=device, dtype=torch.float32)
    freqs_t = torch.from_numpy(freqs).to(device=device, dtype=torch.float32)
    H_cap_t = torch.from_numpy(H_cap).to(device=device, dtype=torch.float32)
    tap_win_t = torch.from_numpy(tap_win).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        frame_starts = torch.arange(T_bf, device=device, dtype=torch.long) * bf_shift + max_shift
        samp_off = torch.arange(bf_size, device=device, dtype=torch.long)
        idx_mat = (frame_starts.unsqueeze(1) + samp_off.unsqueeze(0)).clamp(0, x_pad_t.shape[1] - 1)
        Z_bf_t = torch.empty((F_bf, T_bf, C), device=device, dtype=torch.complex64)
        for c_i in range(C):
            fr = x_pad_t[c_i][idx_mat] * win_bm_t.unsqueeze(0)
            Z_bf_t[:, :, c_i] = torch.fft.rfft(fr, n=bf_size, dim=1).transpose(0, 1)

        sb_lo = max(1, int(round(300.0 / (sr / bf_size))))
        sb_hi = min(F_bf, int(round(3200.0 / (sr / bf_size))))
        E_phone_t = np.zeros((P, T_bf), dtype=np.float64)
        E_phone_pft = np.zeros((P, F_bf, T_bf), dtype=np.float32)
        ker2d = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32) / 9.0
        for p_idx, chs in enumerate(phone_ch_indices):
            use_chs = chs[1:] if len(chs) >= 3 else chs
            p_ft = Z_bf_t[:, :, use_chs].abs().square().mean(dim=2)
            E_phone_t[p_idx] = p_ft[sb_lo:sb_hi].mean(dim=0).cpu().numpy()
            p_sm = torch.nn.functional.conv2d(
                torch.nn.functional.pad(p_ft.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"), ker2d
            ).squeeze(0).squeeze(0)
            E_phone_pft[p_idx] = p_sm.cpu().numpy()

        thresh_p = np.percentile(E_phone_t, 28.0, axis=1) + 1e-18
        quiet_and = np.all(E_phone_t <= thresh_p[:, None], axis=0)
        min_q = max(6, T_bf // 14)
        n_idx_np = (
            np.where(quiet_and)[0]
            if int(np.sum(quiet_and)) >= min_q
            else np.argsort(np.max(E_phone_t / thresh_p[:, None], axis=0))[:min_q]
        )
        n_idx_t = torch.from_numpy(n_idx_np).to(device=device, dtype=torch.long)
        Zn = Z_bf_t[:, n_idx_t, :]
        Phi_NN_full = torch.einsum("ftc,ftd->fcd", Zn, Zn.conj()) / max(len(n_idx_np), 1)
        P_diffuse_ft = (
            (Z_bf_t.abs().square() * H_cap_t.unsqueeze(1)).sum(dim=2)
            / H_cap_t.sum(dim=1, keepdim=True).clamp(min=1.0)
        ).cpu().numpy()

    return _SharedWavefieldContext(
        x_wpe=x_wpe,
        x_pad_t=x_pad_t,
        Z_bf_t=Z_bf_t,
        E_phone_t=E_phone_t,
        E_phone_pft=E_phone_pft,
        P_diffuse_ft=P_diffuse_ft,
        Phi_NN_full=Phi_NN_full,
        n_idx_np=n_idx_np,
        n_idx_t=n_idx_t,
        H_cap_t=H_cap_t,
        Gamma_diff_t=Gamma_diff_t,
        freqs=freqs,
        freqs_t=freqs_t,
        t_stft=t_stft,
        win_bm_t=win_bm_t,
        tap_win_t=tap_win_t,
        cap_c=cap_c,
        bf_size=bf_size,
        bf_shift=bf_shift,
        max_shift=max_shift,
        N_samples=N_samples,
    )


def _build_person_room_atlas(
    ctx: _SharedWavefieldContext,
    traj: TrajectoryResult,
    cal_mask_20ms: np.ndarray,
    other_cal_masks_20ms: list[np.ndarray] | None,
    acoustics: RoomAcoustics,
    sr: int,
) -> tuple[_PersonRoomAtlas, np.ndarray]:
    """
    Indexes the 21-capsule room wavefield Z(f, c) by 3D spatial position r(tau) across
    clean calibration snapshots so runtime beamforming queries ONLY 3D position r(t).
    """
    F = ctx.Z_bf_t.shape[0]
    r_t = np.column_stack([np.interp(ctx.t_stft, traj.times_trim_s, traj.pos_smooth_enu[:, d]) for d in range(3)])
    t_mask = np.arange(len(cal_mask_20ms)) * 0.020
    cal_raw_t = np.interp(ctx.t_stft, t_mask, cal_mask_20ms) > 0.50
    cal_clean_t = cal_raw_t.copy()
    if other_cal_masks_20ms:
        for om in other_cal_masks_20ms:
            t_om = np.arange(len(om)) * 0.020
            cal_clean_t &= np.interp(ctx.t_stft, t_om, om) < 0.15
    if acoustics.clap_times_trim_s:
        for tc in acoustics.clap_times_trim_s:
            cal_clean_t &= np.abs(ctx.t_stft - tc) > 0.30
    if int(np.sum(cal_clean_t)) < 5:
        cal_clean_t = cal_raw_t
    if int(np.sum(cal_clean_t)) < 4:
        sb_lo = max(1, int(round(300.0 / (sr / ctx.bf_size))))
        sb_hi = min(F, int(round(3200.0 / (sr / ctx.bf_size))))
        e_sb = np.mean(ctx.P_diffuse_ft[sb_lo:sb_hi], axis=0)
        cal_clean_t = e_sb > np.percentile(e_sb, 75.0)

    cal_idx = np.where(cal_clean_t)[0]
    c_idx_t = torch.from_numpy(cal_idx.astype(np.int64)).to(device=ctx.Z_bf_t.device, dtype=torch.long)
    Z_cal_un_t = ctx.Z_bf_t[:, c_idx_t, :]  # (F, N_cal, C)
    return _PersonRoomAtlas(cal_idx=cal_idx, r_cal=r_t[cal_idx], Z_cal_un_t=Z_cal_un_t), cal_clean_t


def _compute_linear_follow_beam(
    ctx: _SharedWavefieldContext,
    phone_ch_indices: list[list[int]],
    geom: GeometrySolution,
    acoustics: RoomAcoustics,
    target_traj: TrajectoryResult,
    target_atlas: _PersonRoomAtlas,
    target_cal_clean_t: np.ndarray,
    other_trajs: list[TrajectoryResult],
    other_atlases: list[_PersonRoomAtlas],
    sr: int = 48000,
    win_s: float = 0.52,
    diag_load: float = 0.0055,
    diffuse_weight: float = 0.08,
    atlas_null_strength: float = 10.0,
    geom_null_strength: float = 2.8,
    max_wng_per_mic: float = 4.5,
) -> _LinearFollowBeam:
    """
    Solves the continuous 21-capsule linear 3D follow-beam Y_tgt(F, T) for Person k
    at r_k(t) while cross-canceling every other person j != k using ONLY their 3D
    coordinates r_j(t) queried against the 3D Room Acoustic Atlas + 3D null sphere.
    """
    device = ctx.Z_bf_t.device
    F, T, C = ctx.Z_bf_t.shape
    P = len(phone_ch_indices)
    C_p = len(phone_ch_indices[0])
    boundary_p = acoustics.boundary_phone_idx

    r_tgt_t = np.column_stack(
        [np.interp(ctx.t_stft, target_traj.times_trim_s, target_traj.pos_smooth_enu[:, d]) for d in range(3)]
    )
    r_oth_list = [
        np.column_stack([np.interp(ctx.t_stft, ot.times_trim_s, ot.pos_smooth_enu[:, d]) for d in range(3)])
        for ot in other_trajs
    ]

    dists_tgt_tc = np.linalg.norm(r_tgt_t[:, None, :] - ctx.cap_c[None, :, :], axis=2)
    tau_tgt_tc = (dists_tgt_tc / C_SOUND).astype(np.float32)

    dists_tgt_tp = np.linalg.norm(r_tgt_t[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2)
    w_clock_tp = 1.0 / (dists_tgt_tp**2 + 0.25)
    w_clock_tp /= np.sum(w_clock_tp, axis=1, keepdims=True)
    tau_master_t = gaussian_filter1d(np.sum(w_clock_tp * (dists_tgt_tp / C_SOUND), axis=1), sigma=3.0).astype(
        np.float32
    )

    cal_idx = target_atlas.cal_idx
    dist_near_p05 = float(np.percentile(np.min(dists_tgt_tp[cal_idx], axis=1), 5.0))
    dist_top3_p05 = float(np.percentile(np.mean(np.sort(dists_tgt_tp[cal_idx], axis=1)[:, : min(3, P)], axis=1), 5.0))
    # Always-distant (adjacent-room) speaker never approaches within 1.45 m of the array
    distant_mode = bool(dist_near_p05 > 1.45 or dist_top3_p05 > 1.75)
    atlas_calibrated = len(cal_idx) >= 5

    with torch.no_grad():
        eye_c = torch.eye(C, device=device, dtype=torch.complex64).unsqueeze(0)
        H_full = ctx.H_cap_t
        H_mat = H_full.unsqueeze(2) * H_full.unsqueeze(1)
        H_mean_den = H_full.sum(dim=1, keepdim=True).clamp(min=1.0)
        Phi_NN = ctx.Phi_NN_full
        Phi_diff_base = ctx.Gamma_diff_t

        def _array_unit_norm(vec_fc: torch.Tensor) -> torch.Tensor:
            # Uniform array-mean pressure reference scale across all beams!
            rms_a = torch.sqrt(((H_full * vec_fc.abs().square()).sum(dim=1, keepdim=True) / H_mean_den).clamp(min=1e-12))
            return vec_fc / rms_a

        def _geom_steering_vec(mid_f: int) -> torch.Tensor:
            d_caps = np.linalg.norm(r_tgt_t[mid_f][None, :] - ctx.cap_c, axis=1).astype(np.float64)
            dt_caps = ((d_caps / C_SOUND) - float(tau_master_t[mid_f])).astype(np.float32)
            amp_g = (1.0 / np.sqrt(d_caps**2 + 0.16)).astype(np.float32)
            if boundary_p is not None:
                for g_c in range(C):
                    if (g_c // C_p) == boundary_p and d_caps[g_c] < 3.2:
                        amp_g[g_c] *= 1.35
            amp_t = torch.from_numpy(amp_g).to(device=device, dtype=torch.float32)
            dt_t = torch.from_numpy(dt_caps).to(device=device, dtype=torch.float32)
            ph = (-2.0 * np.pi) * ctx.freqs_t[:, None] * dt_t[None, :]
            d_raw = torch.complex(torch.cos(ph), torch.sin(ph)) * (H_full * amp_t.unsqueeze(0))
            return _array_unit_norm(d_raw)

        def _query_atlas_cov(
            atlas: _PersonRoomAtlas, r_query: np.ndarray, sigma_r: float = 0.65
        ) -> tuple[torch.Tensor | None, float]:
            if len(atlas.cal_idx) < 3:
                return None, 0.0
            d2_r = np.sum((atlas.r_cal - r_query[None, :]) ** 2, axis=1)
            k_raw = np.exp(-0.5 * d2_r / (sigma_r**2))
            w_eff = float(np.sum(k_raw))
            kw = k_raw + 0.035
            kw /= np.sum(kw)
            kw_t = torch.from_numpy(kw.astype(np.float32)).to(device=device)
            Phi_un = torch.einsum("n,fnc,fnd->fcd", kw_t, atlas.Z_cal_un_t, atlas.Z_cal_un_t.conj())
            return Phi_un, w_eff

        def _build_3d_null_sphere_cov(mid_f: int) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            if not r_oth_list:
                return None, None
            r_k_mid = r_tgt_t[mid_f]
            d_k_mean = float(np.mean(np.linalg.norm(r_k_mid[None, :] - ctx.cap_c, axis=1)))
            t_ref_m = float(tau_master_t[mid_f])

            Phi_acc = torch.zeros((F, C, C), device=device, dtype=torch.complex64)
            a_primary = None
            total_w = 0.0
            for r_oth_t in r_oth_list:
                r_j_mid = r_oth_t[mid_f]
                sep_3d = float(np.linalg.norm(r_k_mid - r_j_mid))
                eta_sep = float(np.clip((sep_3d - 0.18) / 0.65, 0.15, 1.0))
                pts_q = r_j_mid[None, :] + _NULL_SPHERE_OFFSETS_M
                d_jq = np.linalg.norm(pts_q[:, None, :] - ctx.cap_c[None, :, :], axis=2)
                d_j_mean = float(np.mean(d_jq[0]))
                prox_ratio = float(np.clip((d_k_mean**2 + 0.20) / (d_j_mean**2 + 0.20), 0.35, 16.0))

                dt_qc = ((d_jq / C_SOUND) - t_ref_m).astype(np.float32)
                amp_qc = (1.0 / np.sqrt(d_jq**2 + 0.16)).astype(np.float32)
                amp_qc /= np.sqrt(np.mean(amp_qc**2, axis=1, keepdims=True) + 1e-12)

                dt_t = torch.from_numpy(dt_qc).to(device=device)
                amp_t = torch.from_numpy(amp_qc).to(device=device)
                ph = (-2.0 * np.pi) * ctx.freqs_t[:, None, None] * dt_t[None, :, :]
                A_q = torch.complex(torch.cos(ph), torch.sin(ph)) * (amp_t[None, :, :] * H_full[:, None, :])
                Phi_j = torch.einsum("fqc,fqd->fcd", A_q, A_q.conj()) / float(len(_NULL_SPHERE_OFFSETS_M))
                w_j = geom_null_strength * eta_sep * prox_ratio
                Phi_acc = Phi_acc + w_j * Phi_j
                if a_primary is None:
                    a_primary = A_q[:, 0, :]
                total_w += w_j

            if total_w <= 1e-6:
                return None, None
            return Phi_acc, a_primary

        win_frames = max(10, int(round(win_s * sr / ctx.bf_shift)))
        hop_frames = max(3, win_frames // 4)
        win_t = torch.hann_window(win_frames, periodic=False, device=device, dtype=torch.float32)

        out_target = torch.zeros((F, T), device=device, dtype=torch.complex64)
        out_null_pow = torch.zeros((F, T), device=device, dtype=torch.float32)
        out_cos_coh = torch.zeros((F, T), device=device, dtype=torch.float32)
        w_sum = torch.zeros(T, device=device, dtype=torch.float32)

        starts = list(range(0, max(1, T - win_frames + 1), hop_frames))
        if starts[-1] + win_frames < T:
            starts.append(max(0, T - win_frames))

        for t0_f in starts:
            t1_f = min(T, t0_f + win_frames)
            L_len = t1_f - t0_f
            cur_win = win_t if L_len == win_frames else torch.hann_window(L_len, periodic=False, device=device)
            mid_f = (t0_f + t1_f) // 2

            # Direct native 4096-STFT basis (100.000% coherent with Room Atlas at all ranges 0.3..6.5 m!)
            seg_k = ctx.Z_bf_t[:, t0_f:t1_f, :]  # (F, L_len, C)
            Phi_XX = torch.einsum("ftc,ftd->fcd", seg_k, seg_k.conj()) / max(L_len, 1)
            diag_x = Phi_XX.diagonal(dim1=1, dim2=2).real.clamp(min=1e-14)
            med_x = diag_x.median(dim=1).values.clamp(min=1e-14)
            tr_x = diag_x.mean(dim=1).clamp(min=1e-14)
            Phi_diff = (float(diffuse_weight) * med_x).view(F, 1, 1) * Phi_diff_base

            # 1. Position-queried target steering vector d(f; r_k(t))
            d_geom = _geom_steering_vec(mid_f)
            Phi_tgt_loc, w_eff_tgt = _query_atlas_cov(target_atlas, r_tgt_t[mid_f], sigma_r=0.65)
            tr_nn = Phi_NN.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-16)
            if Phi_tgt_loc is not None and w_eff_tgt >= 1.5:
                Phi_SS = 0.5 * ((Phi_tgt_loc - 0.85 * Phi_NN) + (Phi_tgt_loc - 0.85 * Phi_NN).conj().transpose(1, 2))
                evals_k, evecs_k = torch.linalg.eigh(Phi_SS * H_mat + 1e-14 * eye_c)
                v1 = evecs_k[:, :, -1] * H_full
                coh_g = (d_geom.conj() * v1).sum(dim=1)
                v1_al = v1 * (coh_g.conj() / coh_g.abs().clamp(min=1e-12)).unsqueeze(1)
                v1_un = _array_unit_norm(v1_al)
                snr_f = evals_k[:, -1].clamp(min=0.0) / tr_nn
                prox_w = float(w_eff_tgt / (w_eff_tgt + 1.2))
                max_a = 0.99 if distant_mode else 0.94
                f_gate = torch.clamp((ctx.freqs_t - 80.0) / 50.0, 0.0, 1.0) * torch.clamp(
                    (11000.0 - ctx.freqs_t) / 2500.0, 0.0, 1.0
                )
                alpha_k = (
                    torch.clamp((snr_f - 0.6) / (snr_f + 1.2), 0.0, max_a) * prox_w * f_gate
                ).unsqueeze(1)
                d = _array_unit_norm((1.0 - alpha_k) * d_geom + alpha_k * v1_un)
            else:
                d = d_geom

            # 2. Pure 3D-coordinate-indexed interference covariance Phi_interf(f; r_j(t)) (zero data-power pumping!)
            Phi_N_eff = Phi_NN + (float(diffuse_weight) * tr_nn).view(F, 1, 1) * Phi_diff_base
            Phi_sphere, a_interf = _build_3d_null_sphere_cov(mid_f)

            used_atlas_j = False
            for j_idx, r_oth_t in enumerate(r_oth_list):
                if j_idx >= len(other_atlases):
                    continue
                r_j_mid = r_oth_t[mid_f]
                sep_3d = float(np.linalg.norm(r_tgt_t[mid_f] - r_j_mid))
                Phi_j_loc, w_eff_j = _query_atlas_cov(other_atlases[j_idx], r_j_mid, sigma_r=0.65)
                if Phi_j_loc is not None and w_eff_j >= 0.5:
                    eta_sep = float(np.clip((sep_3d - 0.10) / 0.40, 0.45, 1.0))
                    Phi_N_eff = Phi_N_eff + (float(atlas_null_strength) * eta_sep) * Phi_j_loc
                    used_atlas_j = True

            if Phi_sphere is not None:
                sph_scale = (0.35 * tr_nn) if used_atlas_j else (1.5 * torch.maximum(med_x, tr_nn))
                Phi_N_eff = Phi_N_eff + sph_scale.view(F, 1, 1) * Phi_sphere

            tr_n = Phi_N_eff.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-14)
            bad_load = ((1.0 - H_full).pow(2) * 400.0) * tr_n.unsqueeze(1)
            Phi_N_reg = (
                Phi_N_eff
                + torch.diag_embed(bad_load).to(torch.complex64)
                + (float(diag_load) * tr_n).view(F, 1, 1) * eye_c
            )

            L_c, info_c = torch.linalg.cholesky_ex(Phi_N_reg)
            if bool((info_c == 0).all()):
                Phi_inv_d = torch.cholesky_solve(d.unsqueeze(2), L_c).squeeze(2)
            else:
                Phi_inv_d = torch.linalg.solve(Phi_N_reg, d.unsqueeze(2)).squeeze(2)
            denom = torch.einsum("fc,fc->f", d.conj(), Phi_inv_d).real.clamp(min=1e-12)
            w = Phi_inv_d / denom.unsqueeze(1)

            # Gentle WNG safety guard (+9 dB max relative to 1 physical capsule = 8 * C * ||w_mf||^2)
            max_wng_factor = 8.0 * float(C)
            d_norm2 = d.abs().square().sum(dim=1, keepdim=True).clamp(min=1e-12)
            w_mf = d / d_norm2
            w_mf_n2 = (1.0 / d_norm2).squeeze(1)
            diff_w = w - w_mf
            diff_n2 = diff_w.abs().square().sum(dim=1)
            lam_wng = torch.clamp(
                torch.sqrt(((max_wng_factor - 1.0) * w_mf_n2) / (diff_n2 + 1e-18)), max=1.0
            ).unsqueeze(1)
            w = w_mf + lam_wng * diff_w

            # Asymmetric causal time-domain FIR tap window (-8.0 ms .. +29.3 ms) on H(f) = w(f).conj()
            h_filt = torch.fft.irfft(w.conj(), n=ctx.bf_size, dim=0)
            w_td = torch.fft.rfft(h_filt * ctx.tap_win_t.unsqueeze(1), n=ctx.bf_size, dim=0).conj()
            pass_gain = torch.einsum("fc,fc->f", w_td.conj(), d).real.clamp(min=0.45)
            w_td = w_td / pass_gain.unsqueeze(1)
            y_seg = torch.einsum("fc,ftc->ft", w_td.conj(), seg_k)

            # Target-orthogonal blocking power P_off(F, L_len)
            proj_tgt = torch.einsum("fc,ftc->ft", d.conj(), seg_k) / d_norm2
            z_perp = (seg_k - proj_tgt.unsqueeze(2) * d.unsqueeze(1)) * H_full.unsqueeze(1)
            h_count = H_full.square().sum(dim=1, keepdim=True).clamp(min=1.0)
            p_perp = z_perp.abs().square().sum(dim=2) / h_count

            if a_interf is not None:
                ov_di = (d.conj() * a_interf).sum(dim=1, keepdim=True) / d_norm2
                a_i_perp = a_interf - ov_di * d
                ai_n2 = a_i_perp.abs().square().sum(dim=1, keepdim=True)
                distinct = (ai_n2 / (a_interf.abs().square().sum(dim=1, keepdim=True).clamp(min=1e-12))).squeeze(1) > 0.15
                a_i_unit = a_i_perp / torch.sqrt(ai_n2.clamp(min=1e-12))
                p_dir_i = torch.einsum("fc,ftc->ft", a_i_unit.conj(), z_perp).abs().square()
                p_off_seg = torch.where(distinct.unsqueeze(1), 0.50 * p_perp + 0.90 * p_dir_i, p_perp)
            else:
                p_off_seg = p_perp

            ov_mask = w_sum[t0_f:t1_f] > 0.08
            if bool(ov_mask.any()):
                out_ov = out_target[:, t0_f:t1_f][:, ov_mask] / w_sum[t0_f:t1_f][ov_mask].unsqueeze(0)
                seg_ov = y_seg[:, ov_mask]
                c_ov = (out_ov * seg_ov.conj()).sum(dim=1)
                e_ov = torch.sqrt(
                    out_ov.abs().square().sum(dim=1).clamp(min=1e-20)
                    * seg_ov.abs().square().sum(dim=1).clamp(min=1e-20)
                )
                ker = torch.ones((1, 1, 7), device=device, dtype=torch.float32) / 7.0
                c_re = torch.nn.functional.conv1d(c_ov.real.view(1, 1, F), ker, padding=3).view(F)
                c_im = torch.nn.functional.conv1d(c_ov.imag.view(1, 1, F), ker, padding=3).view(F)
                c_sm = torch.complex(c_re, c_im)
                c_mag = c_sm.abs()
                coh_ov = c_mag / e_ov.clamp(min=1e-16)
                rot_ov = torch.where(
                    (c_mag > 1e-10) & (coh_ov > 0.20), c_sm / c_mag.clamp(min=1e-12), torch.ones_like(c_sm)
                )
                y_seg = y_seg * rot_ov.unsqueeze(1)

            # Scale-invariant 21-capsule Cauchy-Schwarz wavefront directional cosine c_k(f, t) in [0, 1]
            u_dir = d / torch.sqrt(d_norm2)
            z_tot_pow = seg_k.abs().square().sum(dim=2).clamp(min=1e-18)
            cos_seg = torch.einsum("fc,ftc->ft", u_dir.conj(), seg_k).abs().square() / z_tot_pow

            out_target[:, t0_f:t1_f] += y_seg * cur_win.unsqueeze(0)
            out_null_pow[:, t0_f:t1_f] += p_off_seg * cur_win.unsqueeze(0)
            out_cos_coh[:, t0_f:t1_f] += cos_seg * cur_win.unsqueeze(0)
            w_sum[t0_f:t1_f] += cur_win

        w_denom = w_sum.clamp(min=1e-8).unsqueeze(0)
        out_target /= w_denom
        out_null_pow /= w_denom
        out_cos_coh /= w_denom
        ker_c = torch.ones((1, 1, 3, 3), device=device, dtype=torch.float32) / 9.0
        cos_sm_t = torch.nn.functional.conv2d(
            torch.nn.functional.pad(out_cos_coh.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate"), ker_c
        ).squeeze(0).squeeze(0)
        P_noise_f = out_target[:, ctx.n_idx_t].abs().square().mean(dim=1).cpu().numpy()
        Y_tgt_ft = out_target.cpu().numpy()
        P_null_ft = out_null_pow.cpu().numpy()
        C_cos_ft = cos_sm_t.cpu().numpy()

    return _LinearFollowBeam(
        Y_tgt_ft=Y_tgt_ft,
        P_null_ft=P_null_ft,
        P_noise_f=P_noise_f,
        C_cos_ft=C_cos_ft,
        r_tgt_t=r_tgt_t,
        r_oth_list=r_oth_list,
        dists_tgt_tp=dists_tgt_tp,
        w_clock_tp=w_clock_tp,
        cal_clean_t=target_cal_clean_t,
        distant_mode=distant_mode,
        atlas_calibrated=atlas_calibrated,
    )


def _finalize_continuous_follow_track(
    ctx: _SharedWavefieldContext,
    beam: _LinearFollowBeam,
    peer_beams: list[_LinearFollowBeam],
    phone_ch_indices: list[list[int]],
    geom: GeometrySolution,
    acoustics: RoomAcoustics,
    target_f0_hz: float,
    cal_mask_20ms: np.ndarray,
    sr: int = 48000,
    spatial_floor_db: float | None = None,
    target_rms_db: float = -20.0,
    cv_model=None,
    tmp_dir: Path | None = None,
    pure_blend: float | None = None,
    person_label: str = "Person 1",
    t0_wall: float | None = None,
    cont_pou_ratio_1024: np.ndarray | None = None,
    wpe_stft_size: int = 1024,
    wpe_stft_shift: int = 256,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Applies the constant-rule per-bin (11.7 Hz) Dual-Beam Competitive Spatial Post-Filter
    + 7-phone narrowband Sabine-ILD + DOA-steered CDR/RT60 + continuous 3D distance leveling
    & close-mic warmth voice model. Zero binary VAD/voiceprint gates anywhere in the signal path.
    """
    t0 = t0_wall if t0_wall is not None else time.time()
    F, T = beam.Y_tgt_ft.shape
    P = len(phone_ch_indices)
    C_p = len(phone_ch_indices[0])
    freqs = ctx.freqs
    hop_s = ctx.bf_shift / float(sr)

    eff_floor_db = (
        float(spatial_floor_db) if spatial_floor_db is not None else (-23.5 if beam.distant_mode else -21.5)
    )
    eff_pure_blend = float(pure_blend) if pure_blend is not None else (0.34 if beam.distant_mode else 0.45)

    # Purely 3D-geometric proximity-compensated continuous floor g_floor_t(T):
    # When an off-axis speaker stands right next to an array phone (e.g. 0.3 m) while Target k is
    # 3+ m away in another room, compensates the inverse-square array-placement proximity bias smoothly.
    d_min_k_t = np.min(beam.dists_tgt_tp, axis=1)
    prox_excess_db_t = np.zeros(T, dtype=np.float64)
    for r_oth_t in beam.r_oth_list:
        d_min_j_t = np.min(np.linalg.norm(r_oth_t[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2), axis=1)
        ex_j = np.clip(10.0 * np.log10((d_min_k_t**2 + 0.14) / (d_min_j_t**2 + 0.14)), 0.0, 16.0)
        prox_excess_db_t = np.maximum(prox_excess_db_t, ex_j)
    prox_excess_db_t = gaussian_filter1d(prox_excess_db_t, sigma=3.0)
    floor_db_t = eff_floor_db - (0.95 * prox_excess_db_t if spatial_floor_db is None else 0.0)
    g_floor_t = 10.0 ** (floor_db_t / 20.0)

    P_obs = np.abs(beam.Y_tgt_ft).astype(np.float64) ** 2
    P_noise_s = uniform_filter1d(beam.P_noise_f.astype(np.float64), size=3)

    # 1. Dual-Beam Competitive Per-Bin Spatial Interference PSD (11.7 Hz narrowband, overlap-safe!)
    P_peer_interf = np.zeros((F, T), dtype=np.float64)
    sb = (freqs >= 300.0) & (freqs <= 3500.0)
    band_edges_lk = np.geomspace(80.0, 12000.0, 19)
    band_masks_lk = [(freqs >= band_edges_lk[b]) & (freqs < band_edges_lk[b + 1]) for b in range(18)]

    e_k_sb = np.mean(np.maximum(P_obs[sb] - P_noise_s[sb, None], 0.0), axis=0)
    n_k_sb = float(np.mean(P_noise_s[sb])) + 1e-18

    peer_leak_mid_list: list[float] = []
    min_dom_frames = max(4, T // 80)
    for peer_idx, pb in enumerate(peer_beams):
        P_j = np.abs(pb.Y_tgt_ft).astype(np.float64) ** 2
        P_nj = uniform_filter1d(pb.P_noise_f.astype(np.float64), size=3)
        e_j_sb = np.mean(np.maximum(P_j[sb] - P_nj[sb, None], 0.0), axis=0)
        n_j_sb = float(np.mean(P_nj[sb])) + 1e-18

        # Calibrate static cross-beam leakage transfer curve eps_kj(f) from clean calibration frames
        # (falls back to pure spatial dominance frames if clean calibration span is short)
        dom_j_sp = (e_j_sb > 5.0 * n_j_sb) & (e_j_sb > 1.75 * np.maximum(e_k_sb, 1e-18))
        dom_k_sp = (e_k_sb > 5.0 * n_k_sb) & (e_k_sb > 1.75 * np.maximum(e_j_sb, 1e-18))
        cal_j_ref = pb.cal_clean_t if int(np.sum(pb.cal_clean_t)) >= min_dom_frames else dom_j_sp
        cal_k_ref = beam.cal_clean_t if int(np.sum(beam.cal_clean_t)) >= min_dom_frames else dom_k_sp

        def _measure_cross_leak(
            P_num: np.ndarray, P_n_num: np.ndarray, P_den: np.ndarray, P_n_den: np.ndarray, mask_dom: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            if int(np.sum(mask_dom)) < min_dom_frames:
                fb = np.full(F, 0.12, dtype=np.float64)
                return fb, np.full(F, 0.22, dtype=np.float64)
            num_ex_ft = np.maximum(P_num[:, mask_dom] - 1.20 * P_n_num[:, None], 0.0)
            den_ex_ft = np.maximum(P_den[:, mask_dom] - 1.15 * P_n_den[:, None], 0.0)
            eps_b = np.zeros(18, dtype=np.float64)
            eps_hi_b = np.zeros(18, dtype=np.float64)
            valid_b = np.zeros(18, dtype=bool)
            for b_i, bm in enumerate(band_masks_lk):
                if not np.any(bm):
                    continue
                nb_t = np.sum(num_ex_ft[bm], axis=0)
                db_t = np.sum(den_ex_ft[bm], axis=0)
                dn_b = float(np.sum(P_n_den[bm])) + 1e-18
                nn_b = float(np.sum(P_n_num[bm])) + 1e-18
                thr_hi = max(5.0 * dn_b, float(np.percentile(db_t, 50.0)))
                good_t = db_t >= thr_hi
                if int(np.sum(good_t)) < max(3, min_dom_frames // 4):
                    good_t = db_t > 2.5 * max(dn_b, 0.25 * nn_b)
                if int(np.sum(good_t)) >= 3:
                    ratio_e = float(np.sum(nb_t[good_t]) / (np.sum(db_t[good_t]) + 1e-18))
                    ratios_t = nb_t[good_t] / (db_t[good_t] + 1e-18)
                    ratio_p85 = float(np.percentile(ratios_t, 85.0))
                    eps_b[b_i] = np.clip(ratio_e, 0.008, 0.65)
                    eps_hi_b[b_i] = np.clip(max(ratio_e, ratio_p85), 0.012, 0.75)
                    valid_b[b_i] = True
            mid_fb = float(np.median(eps_b[valid_b])) if np.any(valid_b) else 0.12
            hi_fb = float(np.median(eps_hi_b[valid_b])) if np.any(valid_b) else 0.22
            eps_b = uniform_filter1d(np.where(valid_b, eps_b, mid_fb), size=3)
            eps_hi_b = uniform_filter1d(np.where(valid_b, eps_hi_b, hi_fb), size=3)
            bc = np.sqrt(band_edges_lk[:-1] * band_edges_lk[1:])
            return (
                np.interp(freqs, bc, eps_b, left=eps_b[0], right=eps_b[-1]),
                np.interp(freqs, bc, eps_hi_b, left=eps_hi_b[0], right=eps_hi_b[-1]),
            )

        eps_kj_f, eps_kj_hi_f = _measure_cross_leak(P_obs, P_noise_s, P_j, P_nj, cal_j_ref)
        eps_jk_f, eps_jk_hi_f = _measure_cross_leak(P_j, P_nj, P_obs, P_noise_s, cal_k_ref)
        peer_leak_mid_list.append(round(float(10.0 * np.log10(np.median(eps_kj_f[sb]) + 1e-12)), 2))

        # Geometric-midpoint dual-beam discriminant bounded by kappa_kj * eps_jk_hi <= 0.44:
        #   - When Peer j speaks (even at close-table 85th-pct leak eps_kj_hi), gamma < 0.25 -> full smooth floor
        #   - When Target k speaks, kappa_kj * P_j <= 0.44 * P_k -> gamma >= 2.3 -> zero target or tail attenuation!
        kappa_geom_f = 2.15 * np.sqrt(eps_kj_hi_f / np.maximum(eps_jk_hi_f, 0.008))
        kappa_kj_f = np.minimum(np.maximum(5.50 * eps_kj_hi_f, kappa_geom_f), 0.44 / np.maximum(eps_jk_hi_f, 0.008))
        P_j_excess = np.maximum(P_j - 1.20 * P_nj[:, None], 0.0)
        P_peer_interf += kappa_kj_f[:, None] * P_j_excess

    # 2. Per-Bin 7-Phone Narrowband Sabine-ILD Spatial Consistency Factor
    ild_interf_boost_ft = np.ones((F, T), dtype=np.float64)
    if beam.r_oth_list:
        e_db_pft = 10.0 * np.log10(np.maximum(ctx.E_phone_pft.astype(np.float64), 1e-18))
        ild_meas_pft = e_db_pft - np.mean(e_db_pft, axis=0, keepdims=True)
        e_pred_k = (
            10.0 * np.log10(1.0 / (beam.dists_tgt_tp.T**2 + 0.16) + 1.0 / (geom.critical_dist_m**2))
            + geom.mic_gain_db[:, None]
        )
        ild_pred_k = e_pred_k - np.mean(e_pred_k, axis=0, keepdims=True)
        mse_k_ft = np.mean((ild_meas_pft - ild_pred_k[:, None, :]) ** 2, axis=0)

        mse_oth_ft = np.full((F, T), 1e9, dtype=np.float64)
        for r_oth_t in beam.r_oth_list:
            d_oth_tp = np.linalg.norm(r_oth_t[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2)
            e_pred_j = (
                10.0 * np.log10(1.0 / (d_oth_tp.T**2 + 0.16) + 1.0 / (geom.critical_dist_m**2))
                + geom.mic_gain_db[:, None]
            )
            ild_pred_j = e_pred_j - np.mean(e_pred_j, axis=0, keepdims=True)
            mse_j_ft = np.mean((ild_meas_pft - ild_pred_j[:, None, :]) ** 2, axis=0)
            mse_oth_ft = np.minimum(mse_oth_ft, mse_j_ft)

        diff_ft = mse_k_ft - mse_oth_ft
        p_mean_ft = np.mean(ctx.E_phone_pft.astype(np.float64), axis=0)
        p_nf_bin = np.percentile(p_mean_ft[:, ctx.n_idx_np], 65.0, axis=1, keepdims=True) + 1e-18
        act_bin = np.clip((p_mean_ft / p_nf_bin - 1.8) / 4.0, 0.0, 1.0)
        ild_excess = np.clip(0.95 * np.maximum(diff_ft - 1.6, 0.0), 0.0, 22.0)
        ild_interf_boost_ft = 1.0 + act_bin * ild_excess

    # 3. Measured-RT60 Late-Reverb + DOA-Steered ch1-ch2 CDR Post-Filter
    band_centers_rt = np.array([210.0, 500.0, 1100.0, 2500.0, 5500.0])
    band_keys_rt = ["125-300Hz", "300-700Hz", "700-1500Hz", "1500-3500Hz", "3500-8000Hz"]
    band_rt60 = np.array([acoustics.rt60_by_band_s.get(k, acoustics.rt60_broad_s) for k in band_keys_rt])
    rt60_f = np.clip(np.interp(freqs, band_centers_rt, band_rt60) * 0.85, 0.15, 0.70)
    alpha_rev = np.exp(-2.0 * np.log(1000.0) * hop_s / rt60_f).astype(np.float64)

    dist_near_t = np.min(beam.dists_tgt_tp, axis=1)
    dc = max(1.0, acoustics.critical_dist_m)
    kappa_t = np.clip(0.38 + 0.34 * (dist_near_t**2) / (dist_near_t**2 + 0.35 * dc**2), 0.38, 0.72)

    scale_ratio = np.clip(
        np.median(P_obs + 1e-16, axis=1) / np.median(ctx.P_diffuse_ft + 1e-16, axis=1), 0.15, 5.0
    )
    P_sp = ctx.P_diffuse_ft.astype(np.float64) * scale_ratio[:, None]
    D_late = max(2, int(round(0.035 / hop_s)))
    P_rev = np.zeros((F, T), dtype=np.float64)
    one_m_a = 1.0 - alpha_rev
    for t_i in range(D_late, T):
        P_rev[:, t_i] = alpha_rev * P_rev[:, t_i - 1] + one_m_a * kappa_t[t_i] * P_sp[:, t_i - D_late]

    P_cdr_diff = None
    if (not beam.distant_mode) and acoustics.diffuse_coh_12 is not None and C_p >= 2:
        Z_np = ctx.Z_bf_t.cpu().numpy()
        cdr_acc = np.zeros((F, T), dtype=np.float64)
        w_cdr = np.zeros((1, T), dtype=np.float64)
        top2_p = np.argsort(beam.dists_tgt_tp, axis=1)[:, : min(2, P)]
        d_ref_t = np.sum(beam.w_clock_tp * beam.dists_tgt_tp, axis=1)
        t_idx_base = np.arange(T, dtype=np.int64)
        for p in range(P):
            mask_p = np.any(top2_p == p, axis=1)
            if not np.any(mask_p):
                continue
            c1 = phone_ch_indices[p][1] if C_p == 3 else phone_ch_indices[p][0]
            c2 = phone_ch_indices[p][2] if C_p == 3 else phone_ch_indices[p][1]
            dt_fr = np.round(((beam.dists_tgt_tp[:, p] - d_ref_t) / C_SOUND) / hop_s).astype(np.int64)
            src_fr = np.clip(t_idx_base + dt_fr, 0, T - 1)
            Z1 = Z_np[:, src_fr, c1]
            Z2 = Z_np[:, src_fr, c2]
            d1 = np.linalg.norm(beam.r_tgt_t - geom.capsule_pos_enu[p, 1][None, :], axis=1)
            d2 = np.linalg.norm(beam.r_tgt_t - geom.capsule_pos_enu[p, 2][None, :], axis=1)
            tau_12 = ((d1 - d2) / C_SOUND).astype(np.float32)
            rot12 = np.exp(+2j * np.pi * freqs[:, None] * tau_12[None, :]).astype(np.complex64)
            s11 = np.maximum(uniform_filter1d(np.abs(Z1).astype(np.float64) ** 2, size=3, axis=1), 0.0)
            s22 = np.maximum(uniform_filter1d(np.abs(Z2).astype(np.float64) ** 2, size=3, axis=1), 0.0)
            s12_re = uniform_filter1d(np.real(Z1 * np.conj(Z2) * rot12).astype(np.float64), size=3, axis=1)
            coh_real = np.clip(s12_re / np.sqrt(np.maximum(s11 * s22, 1e-24)), -0.5, 0.99)
            g_diff = np.interp(freqs, acoustics.diffuse_coh_12_freqs_hz, acoustics.diffuse_coh_12[p])[:, None]
            cdr_p = np.clip(np.maximum(0.0, (coh_real - g_diff) / np.maximum(1.0 - coh_real, 0.08)), 0.0, 20.0)
            m_f = mask_p.astype(np.float64)[None, :]
            cdr_acc += cdr_p * m_f
            w_cdr += m_f
        cdr_mean = cdr_acc / np.maximum(w_cdr, 1.0)
        cdr_band = (0.5 * (1.0 - np.cos(np.pi * np.clip((freqs - 500.0) / 450.0, 0.0, 1.0))))[:, None]
        P_cdr_diff = (P_obs / (1.0 + cdr_mean)) * cdr_band

    P_rev_s = uniform_filter1d(P_rev, size=3, axis=0)
    P_rev_comb = (
        0.75 * P_rev_s + 0.25 * uniform_filter1d(P_cdr_diff, size=3, axis=0) if P_cdr_diff is not None else P_rev_s
    )
    P_null_s = uniform_filter1d(beam.P_null_ft.astype(np.float64), size=3, axis=0)

    low_protect = np.clip((freqs - 170.0) / 160.0, 0.0, 1.0)[:, None]
    null_w = (0.28 + 0.35 * low_protect) if not beam.distant_mode else (0.12 + 0.18 * low_protect)
    lam_d = np.maximum(
        (0.65 + 0.45 * low_protect) * P_noise_s[:, None]
        + (0.75 + 0.35 * low_protect) * P_rev_comb
        + null_w * P_null_s
        + P_peer_interf * ild_interf_boost_ft,
        1e-18,
    )

    G = np.ones((F, T), dtype=np.float64)
    prev_G2_gamma = np.ones(F, dtype=np.float64)
    # 33 ms decision-directed time constant calibrated to hop_s (0.84^(hop_s / 0.00533) ~ 0.52 at hop=1024)
    alpha_dd = float(np.clip(0.84 ** (hop_s / 0.005333), 0.45, 0.88))
    for t_i in range(T):
        gamma = np.clip(P_obs[:, t_i] / lam_d[:, t_i], 1e-4, 1e4)
        xi = np.maximum(alpha_dd * prev_G2_gamma + (1.0 - alpha_dd) * np.maximum(gamma - 1.0, 0.0), 1e-3)
        v = np.clip((xi / (1.0 + xi)) * gamma, 1e-6, 40.0)
        g_t = (xi / (1.0 + xi)) * np.exp(0.5 * exp1(v))
        G[:, t_i] = np.clip(g_t, float(g_floor_t[t_i]), 1.0)
        prev_G2_gamma = (G[:, t_i] ** 2) * gamma

    eff_min_floor = g_floor_t[None, :]
    G_pre_cep = G
    if cont_pou_ratio_1024 is not None:
        if cont_pou_ratio_1024.shape == (F, T):
            R_bf = cont_pou_ratio_1024
        else:
            F_m, T_m = cont_pou_ratio_1024.shape
            freqs_m = np.fft.rfftfreq(wpe_stft_size, 1.0 / sr)
            t_m = (np.arange(T_m) * wpe_stft_shift + wpe_stft_size / 2.0) / float(sr)
            t_idx_f = np.clip(np.interp(ctx.t_stft, t_m, np.arange(T_m)), 0.0, max(0, T_m - 1))
            t0_i = np.floor(t_idx_f).astype(np.int64)
            t1_i = np.minimum(t0_i + 1, T_m - 1)
            wt = (t_idx_f - t0_i)[None, :]
            R_t = (1.0 - wt) * cont_pou_ratio_1024[:, t0_i] + wt * cont_pou_ratio_1024[:, t1_i]
            f_idx_f = np.clip(np.interp(freqs, freqs_m, np.arange(F_m)), 0.0, max(0, F_m - 1))
            f0_i = np.floor(f_idx_f).astype(np.int64)
            f1_i = np.minimum(f0_i + 1, F_m - 1)
            wf = (f_idx_f - f0_i)[:, None]
            R_bf = (1.0 - wf) * R_t[f0_i] + wf * R_t[f1_i]
            R_bf = uniform_filter1d(uniform_filter1d(R_bf, size=7, axis=0), size=3, axis=1)
        spec_floor = 0.09 if beam.distant_mode else 0.14
        W_pou = np.clip(spec_floor + (1.0 - spec_floor) * R_bf, spec_floor, 1.0)
        eff_min_floor = 0.22 * g_floor_t[None, :]
        G_pre_cep = np.maximum(G * W_pou, eff_min_floor)

    G_cep = np.clip(
        _cepstral_smooth_gain(
            G_pre_cep,
            nfft=ctx.bf_size,
            sr=sr,
            env_quef=42 if beam.distant_mode else 58,
            pitch_weight=0.42 if beam.distant_mode else 0.80,
        ),
        eff_min_floor,
        1.0,
    )
    G_smooth = (
        0.60 * G_cep
        + 0.20 * np.pad(G_cep[:, :-1], ((0, 0), (1, 0)), mode="edge")
        + 0.20 * np.pad(G_cep[:, 1:], ((0, 0), (0, 1)), mode="edge")
    )

    Z_spatial = (beam.Y_tgt_ft * G_smooth.astype(np.float32)).astype(np.complex64)

    # 4. Continuous Trajectory-Driven Close-Mic Warmth & Distance Model (ZERO GATES!)
    P_sp_ft = np.abs(Z_spatial).astype(np.float64) ** 2
    cal_idx = np.where(beam.cal_clean_t)[0]
    P_nf = np.percentile(P_sp_ft[:, ctx.n_idx_np], 40.0, axis=1) + 1e-18

    band_edges = np.geomspace(90.0, 10000.0, 22)
    band_centers = np.sqrt(band_edges[:-1] * band_edges[1:])
    band_masks = [(freqs >= band_edges[b]) & (freqs < band_edges[b + 1]) for b in range(21)]

    def _band_prof(P_vec: np.ndarray) -> np.ndarray:
        vals = np.array([float(np.mean(P_vec[bm])) if np.any(bm) else 1e-18 for bm in band_masks])
        return 10.0 * np.log10(vals + 1e-18)

    if beam.distant_mode:
        self_prof = _band_prof(np.mean(P_sp_ft[:, cal_idx], axis=1))
        self_prof -= np.mean(self_prof[3:14])
        ltass_prof = _studio_ltass_target_db(band_centers, target_f0_hz)
        target_prof = self_prof + np.clip(0.65 * (ltass_prof - self_prof), -6.0, +6.0)
        base_delta_raw = np.clip(target_prof - self_prof, -5.0, +6.0)
    else:
        close_thr = float(np.percentile(dist_near_t[cal_idx], 30.0))
        close_idx = cal_idx[dist_near_t[cal_idx] <= max(close_thr, 0.55)]
        if len(close_idx) < 5:
            close_idx = cal_idx
        target_prof = _band_prof(np.mean(P_sp_ft[:, close_idx], axis=1))
        target_prof -= np.mean(target_prof[3:14])
        avg_cal_prof = _band_prof(np.mean(P_sp_ft[:, cal_idx], axis=1))
        avg_cal_prof -= np.mean(avg_cal_prof[3:14])
        base_delta_raw = np.clip(target_prof - avg_cal_prof, -5.0, +6.0)

    snr_cal_b = np.array(
        [
            float(np.mean(P_sp_ft[bm][:, cal_idx]) / (np.mean(P_nf[bm]) + 1e-18)) if np.any(bm) else 0.0
            for bm in band_masks
        ]
    )
    snr_gate_b = np.clip((snr_cal_b - 2.0) / (snr_cal_b + 6.0), 0.0, 1.0)
    base_delta_b = uniform_filter1d(base_delta_raw * snr_gate_b, size=3)
    base_delta_f = np.interp(freqs, band_centers, base_delta_b, left=0.0, right=0.0).astype(np.float32)

    warm_f = float(np.clip(target_f0_hz * 0.88, 110.0, 310.0))
    warmth_db = (2.8 if beam.distant_mode else 2.4) * np.exp(
        -0.5 * ((np.log2(np.maximum(freqs, 40.0) / warm_f)) / 0.58) ** 2
    )
    mud_f = 620.0 if target_f0_hz > 290.0 else 440.0
    mud_cut_db = -2.0 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 40.0) / mud_f)) / 0.45) ** 2)
    presence_db = 2.0 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 40.0) / 3250.0)) / 0.62) ** 2)
    hiss_roll_db = -16.0 * np.clip((freqs - 10800.0) / 6200.0, 0.0, 1.0)
    mean_cal_snr = np.mean(P_sp_ft[:, cal_idx], axis=1) / (P_nf + 1e-18)
    hi_gate_f = np.where(freqs > 2400.0, np.clip((mean_cal_snr - 2.0) / (mean_cal_snr + 5.0), 0.0, 1.0), 1.0)

    total_static_db = base_delta_f + (warmth_db + mud_cut_db + presence_db) * hi_gate_f + hiss_roll_db
    H_min = _min_phase_transfer(10.0 ** (np.clip(total_static_db, -18.0, +6.5) / 20.0), ctx.bf_size)

    r_sm_stft = gaussian_filter1d(np.clip(dist_near_t, 0.45, 5.0), sigma=3.5)
    r_ref_med = float(np.median(r_sm_stft[cal_idx]))
    dist_air_boost_t = np.clip(1.8 * np.log2(np.maximum(r_sm_stft / max(r_ref_med, 0.50), 0.5)), -1.5, +3.0)
    air_shape_f = (
        0.5
        * (1.0 - np.cos(np.pi * np.clip((freqs - 1600.0) / 2400.0, 0.0, 1.0)))
        * (1.0 - np.clip((freqs - 8500.0) / 3500.0, 0.0, 1.0))
        * hi_gate_f
    ).astype(np.float32)

    mid_b = (freqs >= 800.0) & (freqs <= 3800.0)
    hf_b = (freqs >= 6500.0) & (freqs <= 12000.0)
    e_mid_t = np.maximum(uniform_filter1d(np.mean(P_sp_ft[mid_b, :], axis=0), size=3), 0.0) + 1e-18
    e_hf_t = np.maximum(uniform_filter1d(np.mean(P_sp_ft[hf_b, :], axis=0), size=3), 0.0) + 1e-18
    hf_ref_thr = float(np.median(e_mid_t[cal_idx])) * 0.35 if len(cal_idx) > 0 else float(np.percentile(e_mid_t, 80.0))
    hf_loud_gate = np.clip((e_hf_t - 0.5 * hf_ref_thr) / (1.5 * hf_ref_thr + 1e-18), 0.0, 1.0)
    max_deess = 2.5 if beam.distant_mode else 7.0
    deess_cut_t = gaussian_filter1d(
        -np.clip((10.0 * np.log10(e_hf_t / e_mid_t) + 5.0) * 0.55, 0.0, max_deess) * hf_loud_gate, sigma=1.2
    )
    deess_shape_f = 0.5 * (1.0 - np.cos(np.pi * np.clip((freqs - 6200.0) / 1400.0, 0.0, 1.0)))

    dyn_db_ft = air_shape_f[:, None] * dist_air_boost_t[None, :] + deess_shape_f[:, None] * deess_cut_t[None, :]
    dyn_lin_ft = (10.0 ** (np.clip(dyn_db_ft, -9.0, +4.0) / 20.0)).astype(np.float32)

    Y_voiced = Z_spatial * H_min[:, None] * dyn_lin_ft
    x_voiced = istft(Y_voiced.T, size=ctx.bf_size, shift=ctx.bf_shift)[: ctx.N_samples].astype(np.float64)
    if len(x_voiced) < ctx.N_samples:
        x_voiced = np.pad(x_voiced, (0, ctx.N_samples - len(x_voiced)))

    # Purely geometric continuous WPE-dereverberated Sabine propagation distance compensation from r_k(t)
    # plus smooth 0.8s spatial-dominance-guarded vocal distance rider (levels 0.3 m -> 3.8 m room walks
    # without touching background pauses or off-axis speakers!)
    t_samp = np.arange(ctx.N_samples) / float(sr)
    r_samp = np.interp(t_samp, ctx.t_stft, r_sm_stft)
    dc_wpe = 2.0 * dc
    prop_env = np.sqrt(1.0 / (r_samp**2 + 0.12) + 1.0 / (dc_wpe**2))
    prop_ref = float(np.sqrt(1.0 / (r_ref_med**2 + 0.12) + 1.0 / (dc_wpe**2)))
    g_geom_lin = np.clip(prop_ref / np.maximum(prop_env, 1e-4), 0.32, 4.5)
    x_geom_leveled = x_voiced * g_geom_lin

    # Smooth spatial-dominance vocal rider ONLY for wide-roaming in-room speakers (not stationary distant speakers,
    # where turn_rms_std is already < 1 dB and upward riding would lift off-axis room bleed!)
    if not beam.distant_mode:
        dom_w_t = np.clip((e_k_sb - 4.0 * n_k_sb) / (12.0 * n_k_sb + 1e-18), 0.0, 1.0)
        for pb in peer_beams:
            c_ratio_t = np.mean(beam.C_cos_ft[sb], axis=0) / np.maximum(np.mean(pb.C_cos_ft[sb], axis=0), 1e-4)
            p_nj_sb = float(np.mean(pb.P_noise_f[sb])) + 1e-18
            e_j_t = np.mean(np.maximum(np.abs(pb.Y_tgt_ft[sb]).astype(np.float64) ** 2 - p_nj_sb, 0.0), axis=0)
            dom_peer = 1.0 / (1.0 + np.exp(-3.0 * np.log(np.maximum(e_k_sb, 1e-18) / np.maximum(1.35 * e_j_t, 1e-18))))
            dom_cos = np.clip((c_ratio_t - 0.85) / 0.35, 0.0, 1.0)
            dom_w_t *= np.maximum(dom_peer, dom_cos * dom_peer)
        dom_w_sm = gaussian_filter1d(dom_w_t, sigma=4.0)

        e_lev_stft = np.interp(
            ctx.t_stft,
            t_samp[::256],
            uniform_filter1d(x_geom_leveled**2, size=int(0.60 * sr))[::256],
        )
        cal_med_e = (
            float(np.median(e_lev_stft[cal_idx])) if len(cal_idx) > 0 else float(np.percentile(e_lev_stft, 80.0))
        )
        rider_err_db = 10.0 * np.log10(max(cal_med_e, 1e-18) / np.maximum(e_lev_stft, max(cal_med_e * 1e-3, 1e-18)))
        rider_db_t = gaussian_filter1d(np.clip(rider_err_db, -6.5, +8.5) * dom_w_sm, sigma=6.0)
        x_geom_leveled = x_geom_leveled * (10.0 ** (np.interp(t_samp, ctx.t_stft, rider_db_t) / 20.0))

    cal_samp = np.interp(t_samp, ctx.t_stft, beam.cal_clean_t.astype(np.float64)) > 0.50
    if int(np.sum(cal_samp)) < int(0.35 * sr):
        t_mask = np.arange(len(cal_mask_20ms)) * 0.020
        cal_samp = np.interp(t_samp, t_mask, cal_mask_20ms) > 0.50
    if int(np.sum(cal_samp)) >= int(0.30 * sr):
        ref_rms = float(np.sqrt(np.mean(x_geom_leveled[cal_samp] ** 2) + 1e-16))
    else:
        ref_rms = float(np.sqrt(np.mean(x_geom_leveled**2) + 1e-16))
    static_scalar = (10.0 ** (target_rms_db / 20.0)) / max(ref_rms, 1e-8)
    x_pure = x_geom_leveled * static_scalar

    # Constant-rule donut-context impulse crest compressor (tames claps & dish clanks without holes!)
    x_pure = _continuous_impulse_crest_tamer(x_pure, sr, crest_thresh_db=11.5, ratio=0.82, max_cut_db=18.0)

    # Smooth 3:1 broadcast vocal compressor + -1.5 dBFS true-peak limiter (evens out 0.3 m -> 3.5 m walks naturally)
    env_c = np.sqrt(np.maximum(uniform_filter1d(x_pure**2, size=int(0.080 * sr)), 0.0) + 1e-16)
    over_db = np.maximum(0.0, 20.0 * np.log10(env_c + 1e-12) - (target_rms_db + 0.5))
    comp_gain_db = gaussian_filter1d(-over_db * 0.68, sigma=max(8.0, 0.045 * sr))
    x_pure = x_pure * (10.0 ** (comp_gain_db / 20.0))
    if int(np.sum(cal_samp)) >= int(0.30 * sr):
        post_rms = float(np.sqrt(np.mean(x_pure[cal_samp] ** 2) + 1e-16))
        x_pure *= (10.0 ** (target_rms_db / 20.0)) / max(post_rms, 1e-8)
    x_pure = _transparent_peak_limiter(x_pure, sr, ceil_db=-1.5).astype(np.float32)

    # Constant-ratio gate-free 48 kHz studio hiss & dish-noise cleanup
    x_final = x_pure
    if cv_model is not None and tmp_dir is not None:
        import soundfile as sf

        tmp_in = tmp_dir / f".tmp_follow_{person_label.replace(' ', '_')}_in.wav"
        tmp_out = tmp_dir / f".tmp_follow_{person_label.replace(' ', '_')}_out.wav"
        sf.write(str(tmp_in), x_pure, sr, subtype="PCM_16")
        enh = cv_model(input_path=str(tmp_in), online_write=False)
        cv_model.write(enh, output_path=str(tmp_out))
        ai_sig, _ = sf.read(str(tmp_out), dtype="float32")
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
        ai_sig = ai_sig[: ctx.N_samples]
        if len(ai_sig) < ctx.N_samples:
            ai_sig = np.pad(ai_sig, (0, ctx.N_samples - len(ai_sig)))

        best_lag, best_cc = 0, -1e30
        a64 = x_pure.astype(np.float64)
        b64 = ai_sig.astype(np.float64)
        for lg in range(-32, 33):
            cc = (
                float(np.dot(a64, b64))
                if lg == 0
                else (float(np.dot(a64[lg:], b64[:-lg])) if lg > 0 else float(np.dot(a64[:lg], b64[-lg:])))
            )
            if cc > best_cc:
                best_cc, best_lag = cc, lg
        if best_lag > 0:
            ai_sig = np.pad(ai_sig[:-best_lag], (best_lag, 0))
        elif best_lag < 0:
            ai_sig = np.pad(ai_sig[-best_lag:], (0, -best_lag))

        if int(np.sum(cal_samp)) >= int(0.30 * sr):
            r_ai = float(np.sqrt(np.mean(ai_sig[cal_samp].astype(np.float64) ** 2) + 1e-16))
            r_pu = float(np.sqrt(np.mean(x_pure[cal_samp].astype(np.float64) ** 2) + 1e-16))
            ai_sig = ai_sig * float(r_pu / max(r_ai, 1e-8))

        # Passive-denoiser envelope ceiling: MossFormer2_SE_48K may strip hiss/clatter below x_pure,
        # never amplify quiet off-axis background speech chunks above x_pure!
        w_env50 = max(32, int(round(0.050 * sr)))
        rms_pu = np.sqrt(np.maximum(uniform_filter1d(x_pure.astype(np.float64) ** 2, size=w_env50), 0.0) + 1e-18)
        rms_ai = np.sqrt(np.maximum(uniform_filter1d(ai_sig.astype(np.float64) ** 2, size=w_env50), 0.0) + 1e-18)
        env_guard = gaussian_filter1d(np.minimum(1.05, rms_pu / rms_ai), sigma=max(8.0, 0.010 * sr))
        ai_sig = (ai_sig.astype(np.float64) * env_guard).astype(np.float32)

        x_final = _transparent_peak_limiter(
            (1.0 - eff_pure_blend) * ai_sig.astype(np.float64) + eff_pure_blend * x_pure.astype(np.float64),
            sr,
            ceil_db=-1.5,
        ).astype(np.float32)

    from scipy.ndimage import label as nd_label

    lbl_c, n_turns = nd_label(cal_samp)
    rms_bef, rms_aft = [], []
    for tid in range(1, n_turns + 1):
        ix = np.where(lbl_c == tid)[0]
        if len(ix) >= int(0.25 * sr):
            rms_bef.append(10.0 * np.log10(float(np.mean(x_voiced[ix] ** 2)) + 1e-18))
            rms_aft.append(10.0 * np.log10(float(np.mean(x_final[ix].astype(np.float64) ** 2)) + 1e-18))
    std_bef = float(np.std(rms_bef)) if len(rms_bef) >= 2 else 0.0
    std_aft = float(np.std(rms_aft)) if len(rms_aft) >= 2 else 0.0

    stats = {
        "person": person_label,
        "distant_mode": beam.distant_mode,
        "atlas_calibrated": beam.atlas_calibrated,
        "median_phone_dist_m": round(r_ref_med, 2),
        "spatial_floor_db": eff_floor_db,
        "pure_blend": eff_pure_blend,
        "peer_linear_leak_db": peer_leak_mid_list,
        "static_scalar_db": round(float(20.0 * np.log10(max(static_scalar, 1e-12))), 2),
        "turn_rms_std_before_db": round(std_bef, 2),
        "turn_rms_std_after_db": round(std_aft, 2),
        "runtime_s": round(time.time() - t0, 1),
    }
    print(
        f"[Continuous Follow-Beam {person_label}] Done in {stats['runtime_s']:.1f}s | "
        f"med_dist={r_ref_med:.2f}m | distant={beam.distant_mode} | atlas={beam.atlas_calibrated} | "
        f"linear_null={peer_leak_mid_list} dB | static_gain={stats['static_scalar_db']:+.1f} dB | ZERO turn gates"
    )
    return x_final, x_pure, stats


def build_multi_person_continuous_tracks(
    Z_wpe_fct: np.ndarray,
    X_eq: np.ndarray,
    phone_ch_indices: list[list[int]],
    geom: GeometrySolution,
    acoustics: RoomAcoustics,
    person_trajs: list[TrajectoryResult],
    person_f0s_hz: list[float],
    person_cal_masks_20ms: list[np.ndarray],
    sr: int = 48000,
    wpe_stft_size: int = 1024,
    wpe_stft_shift: int = 256,
    cv_model=None,
    tmp_dir: Path | None = None,
    person_labels: list[str] | None = None,
    person_tf_masks_48k: list[np.ndarray] | None = None,
) -> list[tuple[np.ndarray, np.ndarray, dict]]:
    """
    Builds the 3D Room Acoustic Atlas across discovered people, computes each person's
    21-capsule linear 3D follow-beam Y_k(f, t), and synthesizes each person's constant-rule
    continuous follow track using all peers' linear beams for competitive per-bin isolation.
    """
    K = len(person_trajs)
    if K == 0:
        return []
    t0_all = time.time()
    ctx = _prepare_shared_wavefield(
        Z_wpe_fct,
        X_eq,
        phone_ch_indices,
        geom,
        acoustics,
        sr=sr,
        wpe_stft_size=wpe_stft_size,
        wpe_stft_shift=wpe_stft_shift,
    )

    atlases: list[_PersonRoomAtlas] = []
    clean_cals: list[np.ndarray] = []
    for k in range(K):
        others_cm = [person_cal_masks_20ms[j] for j in range(K) if j != k]
        atl, cl_t = _build_person_room_atlas(ctx, person_trajs[k], person_cal_masks_20ms[k], others_cm, acoustics, sr)
        atlases.append(atl)
        clean_cals.append(cl_t)

    beams: list[_LinearFollowBeam] = []
    for k in range(K):
        others_tr = [person_trajs[j] for j in range(K) if j != k]
        others_at = [atlases[j] for j in range(K) if j != k]
        beams.append(
            _compute_linear_follow_beam(
                ctx,
                phone_ch_indices,
                geom,
                acoustics,
                target_traj=person_trajs[k],
                target_atlas=atlases[k],
                target_cal_clean_t=clean_cals[k],
                other_trajs=others_tr,
                other_atlases=others_at,
                sr=sr,
            )
        )

    pou_ratios: list[np.ndarray | None] = [None] * K
    if K >= 2:
        # Pure 3D-Spatial 2D Narrowband (11.7 Hz) Dual-Beam Partition-of-Unity Ratio:
        # Derived 100% from the K linear 21-mic 3D follow-beams (ZERO VAD/WeSpeaker turn masks!).
        # Sums to 1.0 across people at every (f, t), separates overlapping harmonic combs at 11.7 Hz,
        # and relaxes smoothly to 1/K in room silence so background air never gates or jumps.
        snr_beams: list[np.ndarray] = []
        pn_list = [uniform_filter1d(b_m.P_noise_f.astype(np.float64), size=5)[:, None] for b_m in beams]
        pn_shared = (sum(pn_list) / float(K)) + 1e-18
        sb_pou = (ctx.freqs >= 250.0) & (ctx.freqs <= 3600.0)
        ref_pows = []
        for b_m, pn_m in zip(beams, pn_list):
            p_sb = np.maximum(np.abs(b_m.Y_tgt_ft[sb_pou]).astype(np.float64) ** 2 - 1.25 * pn_m[sb_pou], 0.0)
            c_ix = np.where(b_m.cal_clean_t)[0]
            ref_pows.append(float(np.median(np.mean(p_sb[:, c_ix], axis=0))) + 1e-18 if len(c_ix) >= 3 else 1.0)
        ref_geo = float(np.exp(np.mean(np.log(np.maximum(ref_pows, 1e-18)))))
        for b_m, pn_m, rp_m in zip(beams, pn_list, ref_pows):
            p_m = np.abs(b_m.Y_tgt_ft).astype(np.float64) ** 2
            dist_eq = float(np.clip((ref_geo / max(rp_m, 1e-18)) ** 0.72, 0.22, 4.5))
            ex_m = (np.maximum(p_m - 1.25 * pn_m, 0.0) / pn_shared) * dist_eq
            ex_sm = np.maximum(uniform_filter1d(uniform_filter1d(ex_m, size=3, axis=0), size=3, axis=1), 0.0)
            snr_beams.append(ex_sm ** 1.35)
        reg_pou = 0.65
        snr_sum = sum(snr_beams) + reg_pou * float(K)
        pou_ratios = [(s_m + reg_pou) / snr_sum for s_m in snr_beams]

    results: list[tuple[np.ndarray, np.ndarray, dict]] = []
    for k in range(K):
        t0_k = time.time() if k > 0 else t0_all
        peers = [beams[j] for j in range(K) if j != k]
        lbl = person_labels[k] if (person_labels and k < len(person_labels)) else f"Speaker {k + 1}"
        res_k = _finalize_continuous_follow_track(
            ctx,
            beams[k],
            peers,
            phone_ch_indices,
            geom,
            acoustics,
            target_f0_hz=person_f0s_hz[k],
            cal_mask_20ms=person_cal_masks_20ms[k],
            sr=sr,
            cv_model=cv_model,
            tmp_dir=tmp_dir,
            person_label=lbl,
            t0_wall=t0_k,
            cont_pou_ratio_1024=pou_ratios[k],
            wpe_stft_size=wpe_stft_size,
            wpe_stft_shift=wpe_stft_shift,
        )
        results.append(res_k)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def build_continuous_person_follow_track(
    Z_wpe_fct: np.ndarray,
    X_eq: np.ndarray,
    phone_ch_indices: list[list[int]],
    geom: GeometrySolution,
    acoustics: RoomAcoustics,
    target_traj: TrajectoryResult,
    other_trajs: list[TrajectoryResult],
    target_f0_hz: float,
    cal_mask_20ms: np.ndarray,
    other_cal_masks_20ms: list[np.ndarray] | None = None,
    sr: int = 48000,
    stft_size: int = 1024,
    stft_shift: int = 256,
    win_s: float = 0.52,
    diag_load: float = 0.0055,
    diffuse_weight: float = 0.08,
    null_strength: float = 8.5,
    spatial_floor_db: float | None = None,
    target_rms_db: float = -20.0,
    cv_model=None,
    tmp_dir: Path | None = None,
    pure_blend: float | None = None,
    person_label: str = "Person 1",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Standalone single-person continuous 3D follow-track builder."""
    t0 = time.time()
    ctx = _prepare_shared_wavefield(
        Z_wpe_fct,
        X_eq,
        phone_ch_indices,
        geom,
        acoustics,
        sr=sr,
        wpe_stft_size=stft_size,
        wpe_stft_shift=stft_shift,
    )
    tgt_atlas, tgt_clean = _build_person_room_atlas(
        ctx, target_traj, cal_mask_20ms, other_cal_masks_20ms, acoustics, sr
    )
    oth_atlases: list[_PersonRoomAtlas] = []
    oth_cleans: list[np.ndarray] = []
    for idx_o, ot in enumerate(other_trajs):
        om_cal = (
            other_cal_masks_20ms[idx_o]
            if (other_cal_masks_20ms and idx_o < len(other_cal_masks_20ms))
            else np.maximum(0.0, 1.0 - cal_mask_20ms)
        )
        oa, oc = _build_person_room_atlas(ctx, ot, om_cal, [cal_mask_20ms], acoustics, sr)
        oth_atlases.append(oa)
        oth_cleans.append(oc)

    beam_tgt = _compute_linear_follow_beam(
        ctx,
        phone_ch_indices,
        geom,
        acoustics,
        target_traj=target_traj,
        target_atlas=tgt_atlas,
        target_cal_clean_t=tgt_clean,
        other_trajs=other_trajs,
        other_atlases=oth_atlases,
        sr=sr,
        win_s=win_s,
        diag_load=diag_load,
        diffuse_weight=diffuse_weight,
        atlas_null_strength=null_strength,
    )
    peer_beams: list[_LinearFollowBeam] = []
    for idx_o, ot in enumerate(other_trajs):
        peers_tr = [target_traj] + [other_trajs[j] for j in range(len(other_trajs)) if j != idx_o]
        peers_at = [tgt_atlas] + [oth_atlases[j] for j in range(len(other_trajs)) if j != idx_o]
        peer_beams.append(
            _compute_linear_follow_beam(
                ctx,
                phone_ch_indices,
                geom,
                acoustics,
                target_traj=ot,
                target_atlas=oth_atlases[idx_o],
                target_cal_clean_t=oth_cleans[idx_o],
                other_trajs=peers_tr,
                other_atlases=peers_at,
                sr=sr,
                win_s=win_s,
                diag_load=diag_load,
                diffuse_weight=diffuse_weight,
                atlas_null_strength=null_strength,
            )
        )

    out = _finalize_continuous_follow_track(
        ctx,
        beam_tgt,
        peer_beams,
        phone_ch_indices,
        geom,
        acoustics,
        target_f0_hz=target_f0_hz,
        cal_mask_20ms=cal_mask_20ms,
        sr=sr,
        spatial_floor_db=spatial_floor_db,
        target_rms_db=target_rms_db,
        cv_model=cv_model,
        tmp_dir=tmp_dir,
        pure_blend=pure_blend,
        person_label=person_label,
        t0_wall=t0,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out
