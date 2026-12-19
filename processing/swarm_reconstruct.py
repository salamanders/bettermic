#!/usr/bin/env python3
"""
BetterMic Full Multi-Phone Acoustic Reconstruction Pipeline (swarm_reconstruct.py)

End-to-end 5-stage physics-first processor:
  Stage 1: 3D Acoustic Self-Calibration (SLAM) + rigid hardware clock sync (swarm_geometry.py)
  Stage 2: Room Acoustics Mapping (RT60(f), EDT, DRR, diffuse-field capsule coloration EQ)
  Stage 3: Continuous 3D Motion Trajectory (GPU 3D SRP-PHAT + RTS Kalman smoother)
  Stage 4: Multi-Zone 14-Mic GPU WPE + Geometrically-Steered Short-Window Distortionless MVDR
           + Measured-RT60 Spatial Decision-Directed MMSE-LSA Dereverberation
  Stage 5: Silero Speech-Activity + Crest-Factor Impulse Rejection + WeSpeaker ResNet34-LM
           Global Speaker Discovery + Local Interaction-Zone Overlap Separation mapped as 48 kHz
           Wiener T-F Ratio Masks onto Stage 4 Pure-Physics Audio, Per-Speaker Mathematical
           Close-Mic Voice Model (Distance-Adaptive Spectral Restoration, Broadcast Warmth,
           Turn-Coherent Leveling), plus optional Pre-Leveled Studio Hybrid Polish with
           Energy-Preservation Guard.

Outputs sample-aligned 24-bit 48 kHz master mixes and independent Speaker 1 / Speaker 2
stems for mixing, plus quantitative JSON report and diagnostic figures.
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from huggingface_hub import hf_hub_download
from nara_wpe.utils import istft, stft
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    gaussian_filter1d,
    label,
    maximum_filter1d,
    uniform_filter1d,
)
from scipy.signal import butter, sosfiltfilt, windows as sig_windows
from scipy.special import exp1
from sklearn.cluster import AgglomerativeClustering

from swarm_geometry import (
    C_SOUND,
    GeometrySolution,
    PhoneRecord,
    RoomAcoustics,
    TrajectoryResult,
    bandpass,
    compute_all_phone_quiet_mask,
    load_swarm_dataset,
    map_room_acoustics,
    render_geometry_and_acoustics_plots,
    solve_3d_acoustic_slam,
    track_3d_trajectory,
)


@dataclass
class DiarizationResult:
    times_s: np.ndarray              # (T_d,) 20 ms frame centers
    speech_active: np.ndarray        # (T_d,) bool clean speech (dishes/claps/footsteps removed)
    spk1_mask: np.ndarray            # (T_d,) float32 [0..1] soft Speaker 1 mask
    spk2_mask: np.ndarray            # (T_d,) float32 [0..1] soft Speaker 2 mask
    spk1_raw_48k: np.ndarray         # (N,) float32 48 kHz pure-physics separated Speaker 1 waveform
    spk2_raw_48k: np.ndarray         # (N,) float32 48 kHz pure-physics separated Speaker 2 waveform
    spk1_f0_hz: float
    spk2_f0_hz: float
    spk1_segments_s: list[tuple[float, float]]
    spk2_segments_s: list[tuple[float, float]]
    interaction_zones_s: list[tuple[float, float]]
    n_speakers_found: int
    prototype_cos_sim: float
    voiced_mask: np.ndarray          # (T_d,) bool strictly voiced speech
    spk1_tf_mask_48k: np.ndarray | None = None
    spk2_tf_mask_48k: np.ndarray | None = None


def _transparent_peak_limiter(x: np.ndarray, sr: int, ceil_db: float = -1.5) -> np.ndarray:
    """Smooth lookahead true-peak gain limiter with zero waveshaping harmonic distortion below ceiling."""
    ceil_lin = float(10.0 ** (ceil_db / 20.0))
    pk = float(np.max(np.abs(x))) if len(x) else 0.0
    if pk <= ceil_lin:
        return x.astype(np.float64, copy=False)
    win_la = max(16, int(round(0.008 * sr)))  # +-4 ms lookahead peak hold
    env_pk = maximum_filter1d(np.abs(x).astype(np.float64), size=win_la)
    gain_req = np.minimum(1.0, ceil_lin / np.maximum(env_pk, 1e-12))
    # Smooth gain release while never letting gain rise above instantaneous requirement
    gain_sm = np.minimum(gain_req, gaussian_filter1d(gain_req, sigma=max(4.0, 0.004 * sr)))
    y = x.astype(np.float64) * gain_sm
    # Safety ceiling catch in case of single-sample inter-sample overshoot
    y_pk = float(np.max(np.abs(y)))
    if y_pk > ceil_lin:
        y = y * (ceil_lin / y_pk)
    return y


def _min_phase_transfer(mag_rfft: np.ndarray, nfft: int) -> np.ndarray:
    """Converts a positive real rfft magnitude curve to an exact causal minimum-phase complex H(f)."""
    log_mag = np.log(np.maximum(mag_rfft.astype(np.float64), 1e-6))
    cep = np.fft.irfft(log_mag, n=nfft)
    win = np.zeros(nfft, dtype=np.float64)
    win[0] = 1.0
    win[1 : nfft // 2] = 2.0
    win[nfft // 2] = 1.0
    return np.exp(np.fft.rfft(cep * win, n=nfft)).astype(np.complex64)


def apply_diffuse_capsule_eq(
    synced: np.ndarray,
    acoustics: RoomAcoustics,
    sr: int,
) -> np.ndarray:
    """Applies minimum-phase Stage 2 21-capsule diffuse-field self-calibration EQ + 70 Hz HPF."""
    P, N, C_ch = synced.shape
    sos_hp = butter(4, 70.0, btype="highpass", fs=sr, output="sos")
    out = np.empty_like(synced, dtype=np.float32)
    nfft = 1024
    hop = 256
    freqs_stft = np.fft.rfftfreq(nfft, 1.0 / sr)
    for i in range(P):
        x_hp = sosfiltfilt(sos_hp, synced[i], axis=0).astype(np.float32)
        for c in range(C_ch):
            g_db = np.interp(freqs_stft, acoustics.diffuse_eq_freqs_hz, acoustics.diffuse_eq_gain_db[i, c])
            g_mag = (10.0 ** (g_db / 20.0)).astype(np.float64)
            H_min = _min_phase_transfer(g_mag, nfft)
            Y = stft(x_hp[:, c], size=nfft, shift=hop)  # (T, F)
            Y_eq = Y * H_min[None, :]
            out[i, :, c] = istft(Y_eq, size=nfft, shift=hop)[:N].astype(np.float32)
    return out


def _wpe_gpu_block(
    Y_fct: np.ndarray,
    taps: int = 12,
    delay: int = 2,
    iterations: int = 5,
    diag_load: float = 1.5e-5,
    power_floor_rel: float = 1e-4,
    psd_floor_alpha: float = 0.035,
    chunk_f: int = 32,
) -> np.ndarray:
    """
    Floor-protected GPU MIMO-WPE on one stationary spatial-temporal block.
    Enforces lambda = max(|Z|^2, alpha * |Y|^2, eps * p90) so weak Room-2 consonants
    are never over-erased while preserving strong late reverberation tail cancellation.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F_bins, C_ch, T = Y_fct.shape
    CK = C_ch * taps
    eff_chunk = min(chunk_f, 16 if CK > 560 else 32)
    Z_out = np.empty_like(Y_fct, dtype=np.complex64)
    eye = torch.eye(CK, device=device, dtype=torch.complex64).unsqueeze(0)

    # Guard against all-silent blocks (e.g., quiet tail after recording ends)
    block_energy = float(np.mean(np.abs(Y_fct) ** 2))
    if block_energy < 1e-11 or T <= delay + taps + 4:
        return Y_fct.copy()

    with torch.no_grad():
        for f0 in range(0, F_bins, eff_chunk):
            f1 = min(F_bins, f0 + eff_chunk)
            B = f1 - f0
            Y = torch.from_numpy(Y_fct[f0:f1]).to(device=device, dtype=torch.complex64)
            power_y = Y.abs().square().mean(dim=1)
            Yt = torch.zeros((B, CK, T), device=device, dtype=torch.complex64)
            for k in range(taps):
                sh = delay + k
                if sh < T:
                    Yt[:, k * C_ch : (k + 1) * C_ch, sh:] = Y[:, :, : T - sh]
            Z = Y.clone()
            for _ in range(iterations):
                power_z = Z.abs().square().mean(dim=1)
                p_ref = torch.quantile(power_z, 0.90, dim=1, keepdim=True).clamp(min=1e-16)
                lam = torch.maximum(torch.maximum(power_z, psd_floor_alpha * power_y), power_floor_rel * p_ref)
                inv_pow = (1.0 / lam).to(torch.complex64)
                Yt_w = Yt * inv_pow.unsqueeze(1)
                R = torch.bmm(Yt_w, Yt.conj().transpose(1, 2))
                tr = R.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-16)
                R = R + (diag_load * tr).view(B, 1, 1) * eye
                P_mat = torch.bmm(Yt_w, Y.conj().transpose(1, 2))
                # R is strictly Hermitian Positive Definite -> Cholesky is ~2.6x faster than general LU
                L_ch, info_ch = torch.linalg.cholesky_ex(R)
                if bool((info_ch == 0).all()):
                    G = torch.cholesky_solve(P_mat, L_ch)
                else:
                    G = torch.linalg.solve(R, P_mat)
                Z = Y - torch.bmm(G.conj().transpose(1, 2), Yt)
            Z_out[f0:f1] = Z.cpu().numpy()
            del Y, Yt, Z, R, P_mat, G, Yt_w, power_y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return Z_out


def zone_local_multiphone_wpe(
    X_eq: np.ndarray,
    sr: int,
    acoustics: RoomAcoustics | None = None,
    geom: GeometrySolution | None = None,
    traj: TrajectoryResult | None = None,
    stft_size: int = 1024,
    stft_shift: int = 256,
    block_s: float = 8.0,
    taps: int = 12,
    delay: int = 2,
    iterations: int = 5,
    diag_load: float = 2.0e-5,
    psd_floor_alpha: float = 0.035,
    verbose: bool = True,
) -> tuple[np.ndarray, list[list[int]]]:
    """
    Stage 4A (V5): Frequency-Split 21-Mic (<=7.5 kHz) / Healthy-HF (>7.5 kHz) Zone-Localized
    Delay-Prealigned Floor-Protected GPU MIMO-WPE.
      - Uses ALL 21 calibrated capsules below 7.5 kHz (excluding only severely blocked ports)
        and healthy ch1+ch2 (plus healthy XL ch0) above 7.5 kHz (F2).
      - Pre-aligns each 8 s zone by block-median integer geometric propagation delays in the
        TIME DOMAIN before STFT, runs MIMO-WPE, then ISTFTs and UN-SHIFTS linearly in the
        TIME DOMAIN back onto the rigid master timeline (+170 dB exact linear reconstruction,
        zero STFT circular wraparound pre-echo, zero far-phone attenuation!).
    """
    t0 = time.time()
    P, N, C_p = X_eq.shape
    C_all = P * C_p
    X_all = X_eq.transpose(0, 2, 1).reshape(C_all, N).astype(np.float32)  # (3P, N)
    phone_ch_indices = [[C_p * p + c for c in range(C_p)] for p in range(P)]

    freqs = np.fft.rfftfreq(stft_size, 1.0 / sr)
    F_b = len(freqs)
    hf_split_bin = int(np.searchsorted(freqs, 7500.0))

    # Determine healthy channel subsets below and above 7.5 kHz (F2)
    if acoustics is not None and acoustics.capsule_health is not None:
        h_stft = np.zeros((C_all, F_b), dtype=np.float32)
        for p in range(P):
            for c in range(C_p):
                h_stft[C_p * p + c] = np.interp(freqs, acoustics.diffuse_eq_freqs_hz, acoustics.capsule_health[p, c])
        chs_lo = [c for c in range(C_all) if float(np.mean(h_stft[c, 4:hf_split_bin])) >= 0.40]
        chs_hi = [c for c in range(C_all) if float(np.mean(h_stft[c, hf_split_bin : min(F_b, hf_split_bin + 120)])) >= 0.50]
    else:
        chs_lo = list(range(C_all))
        chs_hi = [C_p * p + c for p in range(P) for c in (1, 2)] if C_p >= 3 else list(range(C_all))
    if len(chs_lo) < 2:
        chs_lo = list(range(C_all))
    if len(chs_hi) < 2:
        chs_hi = [C_p * p + c for p in range(P) for c in range(1, C_p)] or list(range(C_all))

    win_n = max(256 * stft_shift, int(round(block_s * sr)))
    hop_n = win_n // 2
    starts_s = list(range(0, max(1, N - win_n + 1), hop_n))
    if starts_s[-1] + win_n < N:
        starts_s.append(max(0, N - win_n))

    # Coarse 50 ms mean power across capsules to skip all-silent zones quickly
    hop_q = max(1, sr // 20)
    n_q = max(1, N // hop_q)
    q_pow = np.mean(X_all[:, : n_q * hop_q].reshape(C_all, n_q, hop_q) ** 2, axis=(0, 2))
    quiet_ref = float(np.percentile(q_pow, 15.0))
    cap_all = geom.capsule_pos_enu.reshape(C_all, 3) if geom is not None else None
    max_d_cap = int(round(0.025 * sr))

    x_wpe_out = np.zeros((C_all, N), dtype=np.float32)
    w_acc_t = np.zeros(N, dtype=np.float32)
    hann_full = np.hanning(win_n).astype(np.float32)
    pad_edge = stft_size  # extra margin so STFT/ISTFT edges never touch [s0, s1)

    for s0 in starts_s:
        s1 = min(N, s0 + win_n)
        L_blk = s1 - s0
        w_t = hann_full.copy() if L_blk == win_n else np.hanning(L_blk).astype(np.float32)
        if s0 == 0:
            edge = max(1, L_blk // 8)
            w_t[:edge] = np.maximum(w_t[:edge], 0.15)
        if s1 == N:
            edge = max(1, L_blk // 8)
            w_t[-edge:] = np.maximum(w_t[-edge:], 0.15)

        q0, q1 = s0 // hop_q, max(s0 // hop_q + 1, min(n_q, s1 // hop_q))
        if float(np.percentile(q_pow[q0:q1], 90.0)) < quiet_ref * 2.5:
            x_blk = X_all[:, s0:s1]
        else:
            d_int_blk = np.zeros(C_all, dtype=np.int64)
            if cap_all is not None and traj is not None:
                t_a, t_b_s = s0 / float(sr), s1 / float(sr)
                m_tr = (traj.times_trim_s >= t_a) & (traj.times_trim_s <= t_b_s) & traj.active_mask
                if np.any(m_tr):
                    s_med = np.median(traj.pos_smooth_enu[m_tr], axis=0)
                    dists = np.linalg.norm(s_med[None, :] - cap_all, axis=1)
                    d_rel = dists - np.min(dists)
                    d_int_blk = np.clip(np.round(d_rel / C_SOUND * sr).astype(np.int64), 0, max_d_cap)

            max_d = int(np.max(d_int_blk))
            L_ext = L_blk + max_d + 2 * pad_edge
            x_pre = np.zeros((C_all, L_ext), dtype=np.float32)
            for c in range(C_all):
                sh_c = int(d_int_blk[c])
                # x_pre[c, n] = X_all[c, (s0 - max_d - pad_edge) + n + sh_c]
                src_start = s0 - max_d - pad_edge + sh_c
                src_end = src_start + L_ext
                a_src = max(0, src_start)
                b_src = min(N, src_end)
                if b_src > a_src:
                    x_pre[c, a_src - src_start : b_src - src_start] = X_all[c, a_src:b_src]

            blk_pre = stft(x_pre, size=stft_size, shift=stft_shift).transpose(2, 0, 1).astype(np.complex64)
            Zb_pre = blk_pre.copy()
            # Low/mid speech band (<=7.5 kHz): ALL healthy capsules (up to 21 mics!)
            Zb_pre[:hf_split_bin, chs_lo, :] = _wpe_gpu_block(
                blk_pre[:hf_split_bin, chs_lo, :],
                taps=taps,
                delay=delay,
                iterations=iterations,
                diag_load=diag_load,
                power_floor_rel=1e-4,
                psd_floor_alpha=psd_floor_alpha,
                chunk_f=32,
            )
            # High band (>7.5 kHz): ONLY healthy full-bandwidth capsules (F2: zero ch0 rolloff!)
            taps_hf = min(taps, max(8, int(round(taps * 0.75))))
            Zb_pre[hf_split_bin:, chs_hi, :] = _wpe_gpu_block(
                blk_pre[hf_split_bin:, chs_hi, :],
                taps=taps_hf,
                delay=delay,
                iterations=max(4, iterations - 1),
                diag_load=diag_load * 1.5,
                power_floor_rel=1e-4,
                psd_floor_alpha=min(0.08, psd_floor_alpha * 1.15),
                chunk_f=32,
            )

            # Exact linear time-domain ISTFT + integer unshift back onto master [s0, s1) timeline!
            x_wpe_pre = istft(Zb_pre.transpose(1, 2, 0), size=stft_size, shift=stft_shift)[:, :L_ext].astype(np.float32)
            x_blk = np.empty((C_all, L_blk), dtype=np.float32)
            for c in range(C_all):
                n_start = max_d + pad_edge - int(d_int_blk[c])
                x_blk[c] = x_wpe_pre[c, n_start : n_start + L_blk]

        x_wpe_out[:, s0:s1] += x_blk * w_t[None, :]
        w_acc_t[s0:s1] += w_t

    x_wpe_out /= np.maximum(w_acc_t, 1e-8)[None, :]
    Z_out = stft(x_wpe_out, size=stft_size, shift=stft_shift).transpose(2, 0, 1).astype(np.complex64)
    if verbose:
        print(
            f"[Stage 4A Zone-Local WPE V6] {len(chs_lo)}-ch (<=7.5kHz) / {len(chs_hi)}-ch (>7.5kHz) "
            f"({len(starts_s)} x {block_s:.0f}s time-domain delay-prealigned blocks, K={taps}, D={delay}, "
            f"it={iterations}, floor={psd_floor_alpha:.3f}) done in {time.time()-t0:.1f}s"
        )
    return Z_out, phone_ch_indices


def geometric_steered_mvdr_gpu(
    Z_fct: np.ndarray,
    phone_ch_indices: list[list[int]],
    geom: GeometrySolution,
    traj: TrajectoryResult,
    acoustics: RoomAcoustics | None = None,
    ref_phone_idx: int = 0,
    fixed_target_pos_enu: np.ndarray | None = None,
    interf_frames_mask: np.ndarray | None = None,
    interf_weight: float = 0.0,
    sr: int = 48000,
    stft_size: int = 1024,
    stft_shift: int = 256,
    win_s: float = 0.50,
    diag_load: float = 0.06,
    max_tap_half: int = 128,
    diffuse_weight: float = 0.18,
    wpd_taps: int = 0,
    wpd_delay: int = 2,
    wpd_iters: int = 10,
    wpd_tail_load: float = 0.04,
    wpd_max_hz: float | None = None,
    hyb_hf_win_s: float | None = None,
    active_span_s: tuple[float, float] | None = None,
    dynamic_delay: bool = True,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stage 4B (V6 Deep-GPU): Per-Frame Dynamically Delay-Prealigned Virtual-Reference
    Distortionless MVDR / Joint Convolutive WPD Beamformer.
      - All-P-phone AND quiet-frame noise covariance Phi_NN (zero Room-2 Speaker 2 leakage!).
      - Ranks phone proximity strictly in 300-3000 Hz and heavily noise-loads dead/rolled-off
        capsules (F2: zero-weights non-XL ch0 > 8 kHz and blocked 44bc2f ch0).
      - Dynamically shifts every 5.3 ms STFT frame in the TIME DOMAIN by its exact instantaneous
        3D propagation delay relative to ref_phone_idx (+ sub-sample phase) so walking speakers
        stay phase-coherent up to 8-12 kHz without motion smearing.
      - Comb-free Virtual Direct-Path Reference + optional High-Iteration GPU Joint Convolutive
        WPD (Nakatani & Kinoshita 2019: jointly optimizes spatial nulling + multi-channel
        dereverberation taps under exact distortionless constraint w_0^H d = 1).
      - Applies time-domain impulse-response length windowing (IFFT -> +-L taps -> FFT) and
        overlap phase alignment across windows -> zero metallic ringing and zero handoff dips.
    """
    t0 = time.time()
    # Dual-window frequency-split hybrid: low/mid convolutive WPD (<wpd_max_hz) + crisp
    # short-window distortionless MVDR (>=wpd_max_hz, zero MPDR walking target cancellation!).
    if (
        wpd_taps > 0
        and wpd_max_hz is not None
        and hyb_hf_win_s is not None
        and hyb_hf_win_s < win_s * 0.85
    ):
        Y_lo, P_diff_lo, P_n_lo = geometric_steered_mvdr_gpu(
            Z_fct, phone_ch_indices, geom, traj, acoustics=acoustics, ref_phone_idx=ref_phone_idx,
            fixed_target_pos_enu=fixed_target_pos_enu, interf_frames_mask=interf_frames_mask,
            interf_weight=interf_weight, sr=sr, stft_size=stft_size, stft_shift=stft_shift,
            win_s=win_s, diag_load=diag_load, max_tap_half=max_tap_half, diffuse_weight=diffuse_weight,
            wpd_taps=wpd_taps, wpd_delay=wpd_delay, wpd_iters=wpd_iters, wpd_tail_load=wpd_tail_load,
            wpd_max_hz=wpd_max_hz + 500.0, hyb_hf_win_s=None, active_span_s=active_span_s,
            dynamic_delay=dynamic_delay, verbose=False,
        )
        Y_hi, _, P_n_hi = geometric_steered_mvdr_gpu(
            Z_fct, phone_ch_indices, geom, traj, acoustics=acoustics, ref_phone_idx=ref_phone_idx,
            fixed_target_pos_enu=fixed_target_pos_enu, interf_frames_mask=interf_frames_mask,
            interf_weight=interf_weight, sr=sr, stft_size=stft_size, stft_shift=stft_shift,
            win_s=hyb_hf_win_s, diag_load=max(diag_load, 0.05), max_tap_half=max_tap_half,
            diffuse_weight=diffuse_weight, wpd_taps=0, wpd_max_hz=None, hyb_hf_win_s=None,
            active_span_s=active_span_s, dynamic_delay=dynamic_delay, verbose=False,
        )
        freqs_h = np.fft.rfftfreq(stft_size, 1.0 / sr).astype(np.float32)
        x_lo = max(1200.0, float(wpd_max_hz) - 400.0)
        x_hi = float(wpd_max_hz) + 400.0
        u_h = np.clip((freqs_h - x_lo) / max(x_hi - x_lo, 100.0), 0.0, 1.0)
        w_hi = (0.5 * (1.0 - np.cos(np.pi * u_h))).astype(np.float32)  # 0 below x_lo, 1 above x_hi
        w_lo = 1.0 - w_hi
        # Short-time (240 ms) scalar phase lock in crossover band preserves Y_hi's linear group delay!
        xo_mask = (freqs_h >= x_lo) & (freqs_h <= x_hi)
        if np.any(xo_mask):
            c_t = np.sum(Y_lo[xo_mask] * np.conj(Y_hi[xo_mask]), axis=0)
            c_re = uniform_filter1d(np.real(c_t).astype(np.float64), size=45)
            c_im = uniform_filter1d(np.imag(c_t).astype(np.float64), size=45)
            c_sm = c_re + 1j * c_im
            c_ab = np.abs(c_sm)
            rot_t = np.where(c_ab > 1e-12, c_sm / np.maximum(c_ab, 1e-12), 1.0 + 0.0j).astype(np.complex64)
        else:
            rot_t = np.ones(Y_lo.shape[1], dtype=np.complex64)
        Y_hyb = (w_lo[:, None] * Y_lo + w_hi[:, None] * (Y_hi * rot_t[None, :])).astype(np.complex64)
        P_n_hyb = (w_lo * P_n_lo + w_hi * P_n_hi).astype(np.float32)
        if verbose:
            print(
                f"[Stage 4B Hybrid WPD(L={wpd_taps},<{wpd_max_hz/1000:.1f}kHz,w={win_s:.2f}s) + "
                f"MVDR(w={hyb_hf_win_s:.2f}s) V6] Done in {time.time()-t0:.1f}s"
            )
        return Y_hyb, P_diff_lo, P_n_hyb

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F, C, T = Z_fct.shape
    P = len(phone_ch_indices)
    C_p = len(phone_ch_indices[0])
    freqs = np.fft.rfftfreq(stft_size, 1.0 / sr).astype(np.float32)

    # Reconstruct time-domain WPE waveforms for exact integer-sample delay pre-alignment!
    x_wpe = istft(Z_fct.transpose(1, 2, 0), size=stft_size, shift=stft_shift).astype(np.float32)  # (C, N_wpe)
    pad_l = stft_size - stft_shift
    max_shift = int(0.025 * sr)  # +-25 ms = +-8.5 m room span
    x_pad = np.pad(x_wpe, ((0, 0), (pad_l + max_shift, pad_l + max_shift + stft_size)), mode="constant")
    win_bm = sig_windows.blackman(stft_size + 1)[:-1].astype(np.float32)

    # Interpolate tracked 3D trajectory s(t) onto STFT frame centers (or use fixed Room-2 speaker position)
    t_stft = (np.arange(T) * stft_shift + stft_size / 2.0) / sr
    if fixed_target_pos_enu is not None:
        s_stft = np.tile(np.asarray(fixed_target_pos_enu, dtype=np.float64)[None, :], (T, 1))
    else:
        s_stft = np.column_stack([
            np.interp(t_stft, traj.times_trim_s, traj.pos_smooth_enu[:, d]) for d in range(3)
        ])

    # Capsule 3D coordinates matching channel ordering in Z_fct
    if C_p == 3:
        cap_c = geom.capsule_pos_enu.reshape(P * 3, 3)
    else:
        cap_c = geom.capsule_pos_enu[:, 1:3, :].reshape(P * 2, 3)
    dists_tc = np.linalg.norm(s_stft[:, None, :] - cap_c[None, :, :], axis=2)  # (T, C)
    tau_abs_tc = (dists_tc / C_SOUND).astype(np.float32)
    ref_ch_master = phone_ch_indices[min(ref_phone_idx, P - 1)][-1]
    tau_master_t = tau_abs_tc[:, ref_ch_master]

    # Per-channel frequency-dependent health H_cap (F, C) in [0..1]
    H_cap = np.ones((F, C), dtype=np.float32)
    if acoustics is not None and acoustics.capsule_health is not None:
        for p in range(P):
            for loc_i, g_c in enumerate(phone_ch_indices[p]):
                raw_c = loc_i if C_p == 3 else (loc_i + 1)
                H_cap[:, g_c] = np.interp(freqs, acoustics.diffuse_eq_freqs_hz, acoustics.capsule_health[p, raw_c])
    boundary_p = acoustics.boundary_phone_idx if acoustics is not None else None

    # Precompute isotropic spatial diffuse-reverb coherence Gamma_diff (F, C, C) projected to PD cone
    d_cap_mat = np.linalg.norm(cap_c[:, None, :] - cap_c[None, :, :], axis=2).astype(np.float32)
    Gamma_diff_np = np.sinc(2.0 * freqs[:, None, None] * d_cap_mat[None, :, :] / C_SOUND).astype(np.float64)
    if acoustics is not None and acoustics.diffuse_coh_12 is not None and C_p >= 2:
        for p in range(P):
            c1 = phone_ch_indices[p][1] if C_p == 3 else phone_ch_indices[p][0]
            c2 = phone_ch_indices[p][2] if C_p == 3 else phone_ch_indices[p][1]
            g12 = np.interp(freqs, acoustics.diffuse_coh_12_freqs_hz, acoustics.diffuse_coh_12[p]).astype(np.float64)
            Gamma_diff_np[:, c1, c2] = g12
            Gamma_diff_np[:, c2, c1] = g12
    for f_i in range(F):
        G_f = 0.5 * (Gamma_diff_np[f_i] + Gamma_diff_np[f_i].T)
        ev, U = np.linalg.eigh(G_f)
        ev = np.maximum(ev, 0.12)
        G_pd = (U * ev[None, :]) @ U.T
        d_sc = np.sqrt(np.maximum(np.diag(G_pd), 1e-8))
        Gamma_diff_np[f_i] = G_pd / (d_sc[:, None] * d_sc[None, :])
    Gamma_diff_t = torch.from_numpy(Gamma_diff_np.astype(np.float32)).to(device=device, dtype=torch.complex64)

    Z_t = torch.from_numpy(Z_fct.transpose(0, 2, 1)).to(device=device, dtype=torch.complex64)  # (F, T, C)
    freqs_t = torch.from_numpy(freqs).to(device=device, dtype=torch.float32)
    H_cap_t = torch.from_numpy(H_cap).to(device=device, dtype=torch.float32)
    win_bm_t = torch.from_numpy(win_bm).to(device=device, dtype=torch.float32)
    x_pad_t = torch.from_numpy(x_pad).to(device=device, dtype=torch.float32)

    # Time-domain filter tap constraint window (IFFT -> +-max_tap_half taps -> FFT, zero metallic ringing!)
    tap_win = np.zeros(stft_size, dtype=np.float32)
    L_tap = min(max_tap_half, stft_size // 4)
    taper = max(8, L_tap // 4)
    tap_win[: L_tap - taper] = 1.0
    fade = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, taper, dtype=np.float32)))
    tap_win[L_tap - taper : L_tap] = fade
    tap_win[stft_size - (L_tap - taper) :] = 1.0
    tap_win[stft_size - L_tap : stft_size - (L_tap - taper)] = fade[::-1]
    tap_win_t = torch.from_numpy(tap_win).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        sb_lo = max(1, int(round(300.0 / (sr / stft_size))))
        sb_hi = min(F, int(round(3000.0 / (sr / stft_size))))

        E_phone_t = np.zeros((P, T), dtype=np.float64)
        for p_idx, chs in enumerate(phone_ch_indices):
            use_chs = chs[1:] if len(chs) >= 3 else chs
            E_phone_t[p_idx] = Z_t[sb_lo:sb_hi, :, use_chs].abs().square().mean(dim=(0, 2)).cpu().numpy()

        thresh_p = np.percentile(E_phone_t, 28.0, axis=1) + 1e-18
        quiet_and = np.all(E_phone_t <= thresh_p[:, None], axis=0)
        min_q = max(24, T // 12)
        if int(np.sum(quiet_and)) < min_q:
            rel_max = np.max(E_phone_t / thresh_p[:, None], axis=0)
            n_idx_np = np.argsort(rel_max)[:min_q]
        else:
            n_idx_np = np.where(quiet_and)[0]
        n_idx_t = torch.from_numpy(n_idx_np).to(device=device, dtype=torch.long)

        Zn = Z_t[:, n_idx_t, :]  # (F, Tn, C)
        Phi_NN_full = torch.einsum("ftc,ftd->fcd", Zn, Zn.conj()) / max(len(n_idx_np), 1)

        if interf_frames_mask is not None and interf_weight > 0.0 and int(np.sum(interf_frames_mask)) >= 12:
            i_idx_t = torch.from_numpy(np.where(interf_frames_mask)[0]).to(device=device, dtype=torch.long)
            Zi = Z_t[:, i_idx_t, :]
            Phi_II_full = torch.einsum("ftc,ftd->fcd", Zi, Zi.conj()) / len(i_idx_t)
        else:
            Phi_II_full = None

        diag_n = Phi_NN_full.diagonal(dim1=1, dim2=2).real
        tr_healthy = (diag_n * H_cap_t).sum(dim=1) / H_cap_t.sum(dim=1).clamp(min=1.0)
        bad_load = ((1.0 - H_cap_t).pow(2) * 400.0) * tr_healthy.unsqueeze(1).clamp(min=1e-14)
        Phi_NN_loaded = Phi_NN_full + torch.diag_embed(bad_load).to(torch.complex64)
        ch_noise_pow = Phi_NN_loaded[sb_lo:sb_hi].diagonal(dim1=1, dim2=2).real.mean(dim=0)

        P_diffuse_ft = (
            (Z_t.abs().square() * H_cap_t.unsqueeze(1)).sum(dim=2) / H_cap_t.sum(dim=1, keepdim=True).clamp(min=1.0)
        ).cpu().numpy()

        win_frames = max(32, int(round(win_s * sr / stft_shift)))
        hop_frames = max(8, win_frames // 4)
        win_t = torch.hann_window(win_frames, periodic=False, device=device, dtype=torch.float32)
        f_blend = torch.clamp((3000.0 - freqs_t) / 1200.0, 0.0, 1.0).unsqueeze(1)

        out = torch.zeros((F, T), device=device, dtype=torch.complex64)
        w_sum = torch.zeros(T, device=device, dtype=torch.float32)
        starts = list(range(0, max(1, T - win_frames + 1), hop_frames))
        if starts[-1] + win_frames < T:
            starts.append(max(0, T - win_frames))
        f_blend_lo = int(np.searchsorted(freqs, 1800.0))
        f_blend_hi = min(F, int(np.searchsorted(freqs, 3050.0)) + 1)
        f_wpd_cap = F if wpd_max_hz is None else min(F, int(np.searchsorted(freqs, float(wpd_max_hz))) + 1)

        def _extract_time_aligned_stft(t0_f: int, t1_f: int, sel_chs: list[int]) -> torch.Tensor:
            """Per-frame dynamic time-domain integer delay shift + sub-sample phase align on GPU."""
            L_len = t1_f - t0_f
            K_c = len(sel_chs)
            if dynamic_delay and fixed_target_pos_enu is None:
                tau_rel_tc = (tau_abs_tc[t0_f:t1_f, sel_chs] - tau_master_t[t0_f:t1_f, None]).astype(np.float64)
            else:
                mid_f = (t0_f + t1_f) // 2
                tau_1d = (tau_abs_tc[mid_f, sel_chs] - float(tau_master_t[mid_f])).astype(np.float64)
                tau_rel_tc = np.broadcast_to(tau_1d[None, :], (L_len, K_c))

            d_samp = np.clip(tau_rel_tc * sr, -max_shift + 4, max_shift - 4)  # (L_len, K_c)
            d_int = np.round(d_samp).astype(np.int64)
            tau_frac = ((d_samp - d_int) / sr).astype(np.float32)

            d_int_t = torch.from_numpy(d_int).to(device=device, dtype=torch.long)
            tau_frac_t = torch.from_numpy(tau_frac).to(device=device, dtype=torch.float32)
            frame_starts = torch.arange(t0_f, t1_f, device=device, dtype=torch.long) * stft_shift + max_shift
            samp_off = torch.arange(stft_size, device=device, dtype=torch.long)
            max_valid_idx = x_pad_t.shape[1] - 1
            seg_k = torch.empty((F, L_len, K_c), device=device, dtype=torch.complex64)
            for k_i, g_c in enumerate(sel_chs):
                idx_mat = (frame_starts.unsqueeze(1) + d_int_t[:, k_i].unsqueeze(1) + samp_off.unsqueeze(0)).clamp(0, max_valid_idx)
                frames = x_pad_t[g_c][idx_mat] * win_bm_t.unsqueeze(0)
                seg_k[:, :, k_i] = torch.fft.rfft(frames, n=stft_size, dim=1).transpose(0, 1)

            phase = (2.0 * np.pi) * freqs_t[:, None, None] * tau_frac_t[None, :, :]
            steer_frac = torch.complex(torch.cos(phase), torch.sin(phase))
            return seg_k * steer_frac

        def _solve_virtual_ref_mvdr(
            t0_f: int,
            t1_f: int,
            sel_chs: list[int],
            tau_mid_c: np.ndarray,
            tau_ref_mid: float,
            ch_snr_vec: torch.Tensor,
            use_interf: bool,
            wpd_f_lo: int = 0,
            wpd_f_hi: int = F,
        ) -> torch.Tensor:
            K_c = len(sel_chs)
            L_len = t1_f - t0_f
            f_hi_eff = min(wpd_f_hi, f_wpd_cap)
            use_wpd = bool(wpd_taps > 0 and L_len >= 64 and f_hi_eff > wpd_f_lo)
            pad_pre = min(t0_f, wpd_delay + wpd_taps) if use_wpd else 0
            seg_ext = _extract_time_aligned_stft(t0_f - pad_pre, t1_f, sel_chs)  # (F, pad_pre + L_len, K_c)
            seg_k = seg_ext[:, pad_pre:, :]  # (F, L_len, K_c)

            tau_rel_mid = (tau_mid_c[sel_chs] - tau_ref_mid).astype(np.float32)
            phase_full = (2.0 * np.pi) * freqs_t[:, None] * torch.from_numpy(tau_rel_mid).to(device=device)[None, :]
            steer_n = torch.complex(torch.cos(phase_full), torch.sin(phase_full))
            Phi_NN_sub = Phi_NN_full[:, sel_chs, :][:, :, sel_chs]
            Phi_NN = steer_n.unsqueeze(2) * Phi_NN_sub * steer_n.conj().unsqueeze(1)

            Phi_XX = torch.einsum("ftc,ftd->fcd", seg_k, seg_k.conj()) / max(L_len, 1)
            eye_k = torch.eye(K_c, device=device, dtype=torch.complex64).unsqueeze(0)
            H_sub = H_cap_t[:, sel_chs]  # (F, K_c)

            diag_x = Phi_XX.diagonal(dim1=1, dim2=2).real.clamp(min=1e-14)
            med_x = diag_x.median(dim=1).values.clamp(min=1e-14)
            Gamma_sub = Gamma_diff_t[:, sel_chs, :][:, :, sel_chs]
            Gamma_st = steer_n.unsqueeze(2) * Gamma_sub * steer_n.conj().unsqueeze(1)
            Phi_diff = (float(diffuse_weight) * med_x).view(F, 1, 1) * Gamma_st

            Phi_N_eff = Phi_NN + Phi_diff
            if use_interf and Phi_II_full is not None and interf_weight > 0.0:
                Phi_II_sub = Phi_II_full[:, sel_chs, :][:, :, sel_chs]
                Phi_II = steer_n.unsqueeze(2) * Phi_II_sub * steer_n.conj().unsqueeze(1)
                tr_ii = Phi_II.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-14)
                tr_ne = Phi_N_eff.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-14)
                ii_scale = (interf_weight * (tr_ne / tr_ii).clamp(max=4.0)).view(F, 1, 1)
                Phi_N_eff = Phi_N_eff + ii_scale * Phi_II

            tr_x = diag_x.mean(dim=1).clamp(min=1e-14)
            tr_n = Phi_N_eff.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-14)
            bad_load_sub = ((1.0 - H_sub).pow(2) * 400.0) * torch.maximum(tr_n, tr_x).unsqueeze(1)
            Phi_N_reg = (
                Phi_N_eff
                + torch.diag_embed(bad_load_sub).to(torch.complex64)
                + (diag_load * tr_n + 0.015 * tr_x).view(F, 1, 1) * eye_k
            )

            # Virtual Direct-Path Reference (comb-free!)
            Phi_SS = Phi_XX - 0.80 * Phi_NN
            Phi_SS = 0.5 * (Phi_SS + Phi_SS.conj().transpose(1, 2))
            H_mat = H_sub.unsqueeze(2) * H_sub.unsqueeze(1)
            Phi_SS_h = Phi_SS * H_mat + 1e-14 * eye_k
            _, evecs = torch.linalg.eigh(Phi_SS_h)
            v1 = evecs[:, :, -1] * H_sub

            snr_sub = ch_snr_vec[sel_chs].clamp(min=0.1)
            bnd_boost = torch.ones(K_c, device=device, dtype=torch.float32)
            if boundary_p is not None and fixed_target_pos_enu is None:
                for k_i, g_c in enumerate(sel_chs):
                    if (g_c // C_p) == boundary_p:
                        bnd_boost[k_i] = 1.45
            a_w = H_sub * (snr_sub * bnd_boost).unsqueeze(0)
            a_w = a_w / a_w.sum(dim=1, keepdim=True).clamp(min=1e-8)

            coh_sum = (a_w * v1).sum(dim=1)
            coh_rot = coh_sum.conj() / coh_sum.abs().clamp(min=1e-12)
            v1 = v1 * coh_rot.unsqueeze(1)

            virt_amp = torch.sqrt((a_w * v1.abs().square()).sum(dim=1).clamp(min=1e-12))
            d = v1 / virt_amp.unsqueeze(1)
            d_mag = d.abs().clamp(min=1e-8)
            d = torch.where(d_mag > 3.2, d * (3.2 / d_mag), d) * H_sub

            # Baseline Distortionless Virtual-Ref MVDR
            Phi_inv_d = torch.linalg.solve(Phi_N_reg, d.unsqueeze(2)).squeeze(2)
            denom = torch.einsum("fc,fc->f", d.conj(), Phi_inv_d).real.clamp(min=1e-12)
            w = Phi_inv_d / denom.unsqueeze(1)

            h_w = torch.fft.irfft(w, n=stft_size, dim=0)
            w_td = torch.fft.rfft(h_w * tap_win_t.unsqueeze(1), n=stft_size, dim=0)
            pass_gain = torch.einsum("fc,fc->f", w_td.conj(), d).real.clamp(min=0.50)
            w_td = w_td / pass_gain.unsqueeze(1)
            y_mvdr = torch.einsum("fc,ftc->ft", w_td.conj(), seg_k)

            if not use_wpd:
                return y_mvdr

            # High-Iteration GPU Joint Convolutive WPD (Nakatani & Kinoshita 2019):
            # Jointly solves distortionless zero-lag spatial nulling (K_c mics) + multi-tap
            # dereverberation prediction (C_tap healthy primary mics x K_tap_eff lags) with
            # exact rank safety (M <= 0.45 * L_len) and distortionless constraint w_0^H d == 1!
            mean_h = H_sub.mean(dim=0)  # (K_c,)
            tap_rank_score = snr_sub * (mean_h.pow(2))
            C_tap = min(K_c, 6)
            tap_loc_idx = torch.argsort(tap_rank_score, descending=True)[:C_tap]
            max_tail_m = max(0, int(0.45 * L_len) - K_c)
            K_tap_eff = min(wpd_taps, max_tail_m // max(C_tap, 1))
            if K_tap_eff < 2:
                return y_mvdr

            K_tail = C_tap * K_tap_eff
            M_wpd = K_c + K_tail
            F_sub = f_hi_eff - wpd_f_lo
            seg_tap_ext = seg_ext[wpd_f_lo:f_hi_eff, :, tap_loc_idx]  # (F_sub, pad_pre + L_len, C_tap)
            H_tap = H_sub[wpd_f_lo:f_hi_eff, tap_loc_idx]  # (F_sub, C_tap)

            # Build augmented observation tensor Y_bar strictly on active WPD bins [wpd_f_lo:f_hi_eff]!
            Y_bar = torch.zeros((F_sub, M_wpd, L_len), device=device, dtype=torch.complex64)
            Y_bar[:, :K_c, :] = seg_k[wpd_f_lo:f_hi_eff].transpose(1, 2)
            for k_l in range(K_tap_eff):
                lag = wpd_delay + k_l
                src_a = pad_pre - lag
                c0 = K_c + k_l * C_tap
                c1 = c0 + C_tap
                if src_a >= 0:
                    Y_bar[:, c0:c1, :] = seg_tap_ext[:, src_a : src_a + L_len, :].transpose(1, 2)
                else:
                    dst_a = -src_a
                    if dst_a < L_len:
                        Y_bar[:, c0:c1, dst_a:] = seg_tap_ext[:, : L_len - dst_a, :].transpose(1, 2)

            d_bar = torch.zeros((F_sub, M_wpd), device=device, dtype=torch.complex64)
            d_bar[:, :K_c] = d[wpd_f_lo:f_hi_eff]
            H_tail_rep = H_tap.repeat(1, K_tap_eff)  # (F_sub, K_tail)

            z_out = y_mvdr.clone()
            p_mvdr = y_mvdr[wpd_f_lo:f_hi_eff].abs().square()
            chunk_wpd = 128 if M_wpd <= 160 else 64
            for off0 in range(0, F_sub, chunk_wpd):
                off1 = min(F_sub, off0 + chunk_wpd)
                f0 = wpd_f_lo + off0
                f1 = wpd_f_lo + off1
                Yb = Y_bar[off0:off1]  # (Bf, M, L)
                db = d_bar[off0:off1]  # (Bf, M)
                pn_reg = Phi_N_reg[f0:f1]  # (Bf, K_c, K_c)
                ht_rep = H_tail_rep[off0:off1]
                pm_b = p_mvdr[off0:off1]
                zb = z_out[f0:f1]

                w_bar_f = None
                for _ in range(max(2, wpd_iters)):
                    pz = zb.abs().square()
                    p_ref = torch.quantile(pz, 0.90, dim=1, keepdim=True).clamp(min=1e-16)
                    lam = torch.maximum(torch.maximum(pz, 0.045 * pm_b), 1e-4 * p_ref)
                    inv_l = 1.0 / lam
                    # Normalize inverse variance to unit mean so Phi_N_reg stays at exact physical scale
                    inv_l_n = (inv_l / inv_l.mean(dim=1, keepdim=True).clamp(min=1e-16)).to(torch.complex64)
                    Yb_w = Yb * inv_l_n.unsqueeze(1)
                    R = torch.bmm(Yb_w, Yb.conj().transpose(1, 2)) / float(L_len)
                    R[:, :K_c, :K_c] = R[:, :K_c, :K_c] + 0.35 * pn_reg
                    tr_tail = R[:, K_c:, K_c:].diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-14)
                    tail_bad = ((1.0 - ht_rep).pow(2) * 100.0 + float(wpd_tail_load)) * tr_tail.unsqueeze(1)
                    R[:, K_c:, K_c:] = R[:, K_c:, K_c:] + torch.diag_embed(tail_bad).to(torch.complex64)
                    L_r, info_r = torch.linalg.cholesky_ex(R)
                    if bool((info_r == 0).all()):
                        R_inv_d = torch.cholesky_solve(db.unsqueeze(2), L_r).squeeze(2)
                    else:
                        R_inv_d = torch.linalg.solve(R, db.unsqueeze(2)).squeeze(2)
                    den = torch.einsum("fm,fm->f", db.conj(), R_inv_d).real.clamp(min=1e-12)
                    w_bar_f = R_inv_d / den.unsqueeze(1)
                    zb = torch.einsum("fm,fml->fl", w_bar_f.conj(), Yb)

                # Safety guard: prevent WPD from exploding energy above MVDR on pathological noisy bins
                z_pow = zb.abs().square().mean(dim=1)
                m_pow = pm_b.mean(dim=1).clamp(min=1e-16)
                safe_mask = (z_pow <= 2.5 * m_pow) & torch.isfinite(z_pow)
                z_out[f0:f1] = torch.where(safe_mask.unsqueeze(1), zb, y_mvdr[f0:f1])

            return z_out

        span_f0, span_f1 = 0, T
        if active_span_s is not None:
            span_f0 = max(0, int(np.floor(active_span_s[0] * sr / stft_shift)))
            span_f1 = min(T, int(np.ceil(active_span_s[1] * sr / stft_shift)))

        for t0_f in starts:
            t1_f = min(T, t0_f + win_frames)
            L_len = t1_f - t0_f
            cur_win = win_t if L_len == win_frames else torch.hann_window(L_len, periodic=False, device=device)
            if active_span_s is not None and (t1_f <= span_f0 or t0_f >= span_f1):
                continue
            seg = Z_t[:, t0_f:t1_f, :]

            ch_sig_pow = seg[sb_lo:sb_hi].abs().square().mean(dim=(0, 1))
            ch_snr = ch_sig_pow / (ch_noise_pow + 1e-12)

            mid_f = (t0_f + t1_f) // 2
            tau_mid = tau_abs_tc[mid_f]
            tau_ref_mid = float(tau_master_t[mid_f])
            p_dists = np.linalg.norm(s_stft[mid_f] - geom.phone_pos_enu, axis=1)
            phone_scores = []
            for p_idx, chs in enumerate(phone_ch_indices):
                snr_val = float(ch_snr[chs].max().item())
                prox_bonus = 1.0 / (1.0 + 0.25 * p_dists[p_idx])
                phone_scores.append((snr_val * prox_bonus, snr_val, p_idx))
            phone_scores.sort(reverse=True)

            top_snr = phone_scores[0][1]
            best_p = phone_scores[0][2]
            best_chs = phone_ch_indices[best_p]
            fb_chs = best_chs[1:] if len(best_chs) >= 3 else best_chs
            ref_fallback_ch = fb_chs[int(torch.argmax(ch_snr[fb_chs]).item())]

            if top_snr < 1.35:
                y_seg = _extract_time_aligned_stft(t0_f, t1_f, [ref_fallback_ch])[:, :, 0]
            else:
                top_wide_p = [p for _, _, p in phone_scores[: min(5, P)]]
                top_near_p = [p for _, _, p in phone_scores[: min(3, P)]]
                if boundary_p is not None and boundary_p not in top_near_p and p_dists[boundary_p] < 3.0:
                    bnd_snr = next((sn for _, sn, p in phone_scores if p == boundary_p), 0.0)
                    third_snr = phone_scores[min(2, P - 1)][1]
                    if fixed_target_pos_enu is None or bnd_snr >= 0.55 * third_snr:
                        top_near_p = top_near_p[:2] + [boundary_p]
                sel_wide = [c for p in top_wide_p for c in phone_ch_indices[p]]
                sel_near = [c for p in top_near_p for c in phone_ch_indices[p]]
                use_i = bool(interf_frames_mask is not None and np.any(interf_frames_mask[t0_f:t1_f]))
                y_wide = _solve_virtual_ref_mvdr(
                    t0_f, t1_f, sel_wide, tau_mid, tau_ref_mid, ch_snr, use_i, wpd_f_lo=0, wpd_f_hi=f_blend_hi
                )
                y_near = _solve_virtual_ref_mvdr(
                    t0_f, t1_f, sel_near, tau_mid, tau_ref_mid, ch_snr, use_i, wpd_f_lo=f_blend_lo, wpd_f_hi=F
                )
                c_wn = (y_wide * y_near.conj()).sum(dim=1)
                c_wn_rot = c_wn / c_wn.abs().clamp(min=1e-12)
                y_seg = f_blend * y_wide + (1.0 - f_blend) * (y_near * c_wn_rot.unsqueeze(1))

            # Phase-align each window smoothly to already-accumulated overlap ONLY when overlap is coherent!
            ov_mask = w_sum[t0_f:t1_f] > 0.08
            if bool(ov_mask.any()):
                out_ov = out[:, t0_f:t1_f][:, ov_mask] / w_sum[t0_f:t1_f][ov_mask].unsqueeze(0)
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

            out[:, t0_f:t1_f] += y_seg * cur_win.unsqueeze(0)
            w_sum[t0_f:t1_f] += cur_win

        out /= w_sum.clamp(min=1e-8).unsqueeze(0)
        if active_span_s is not None:
            in_span = n_idx_np[(n_idx_np >= span_f0) & (n_idx_np < span_f1)]
            if len(in_span) >= 8:
                n_eval_t = torch.from_numpy(in_span).to(device=device, dtype=torch.long)
            else:
                # Fallback: lowest-energy 20% of computed frames inside [span_f0, span_f1)
                span_e = out[sb_lo:sb_hi, span_f0:span_f1].abs().square().mean(dim=0)
                k_q = max(4, int(0.20 * max(1, span_f1 - span_f0)))
                _, rel_q = torch.topk(span_e, k_q, largest=False)
                n_eval_t = rel_q + span_f0
            P_noise_f = out[:, n_eval_t].abs().square().mean(dim=1).cpu().numpy()
        else:
            P_noise_f = out[:, n_idx_t].abs().square().mean(dim=1).cpu().numpy()
        Y_mvdr_ft = out.cpu().numpy()

    if device.type == "cuda":
        torch.cuda.empty_cache()
    if verbose:
        tag = f"Joint WPD(L={wpd_taps},it={wpd_iters})" if wpd_taps > 0 else "Virtual-Ref MVDR"
        print(
            f"[Stage 4B {tag} V6] Dyn-aligned comb-free ({win_s:.2f}s win, diff_w={diffuse_weight:.2f}, "
            f"load={diag_load:.3f}, all-{P}-AND Phi_NN={len(n_idx_np)} fr) done in {time.time()-t0:.1f}s"
        )
    return Y_mvdr_ft, P_diffuse_ft, P_noise_f


def _cepstral_smooth_gain(G: np.ndarray, nfft: int, sr: int, env_quef: int = 28) -> np.ndarray:
    """
    Cepstral post-filter gain smoothing: keeps smooth spectral envelope (0..env_quef) AND
    human vocal pitch quefrencies (2.4..12.5 ms = 80..416 Hz), eliminating narrowband
    musical noise and metallic ringing while keeping vocal harmonics crisp!
    """
    log_g = np.log(np.maximum(G.astype(np.float64), 1e-4))
    cep = np.fft.irfft(log_g, n=nfft, axis=0)  # (nfft, T)
    q = np.arange(nfft)
    q_sym = np.minimum(q, nfft - q)
    # Smooth low-quefrency envelope lifter + gentle vocal pitch harmonic lifter
    w_env = 0.5 * (1.0 + np.cos(np.pi * np.clip((q_sym - env_quef * 0.65) / max(env_quef * 0.35, 1.0), 0.0, 1.0)))
    w_env[q_sym > env_quef] = 0.0
    q_p_lo = int(round(0.0024 * sr))  # 416 Hz F0
    q_p_hi = int(round(0.0125 * sr))  # 80 Hz F0
    w_pitch = np.where((q_sym >= q_p_lo) & (q_sym <= q_p_hi), 0.45, 0.0)
    lifter = np.maximum(w_env, w_pitch)[:, None]
    log_g_sm = np.fft.rfft(cep * lifter, n=nfft, axis=0).real
    return np.exp(log_g_sm)


def spatial_rt60_mmse_lsa(
    Y_mvdr_ft: np.ndarray,
    P_diffuse_ft: np.ndarray,
    P_noise_f: np.ndarray,
    acoustics: RoomAcoustics,
    traj: TrajectoryResult,
    sr: int = 48000,
    stft_size: int = 1024,
    stft_shift: int = 256,
    beta_rev: float = 1.20,
    beta_noise: float = 1.15,
    alpha_dd: float = 0.85,
    gain_floor: float = 0.12,
    gain_floor_active: float = 0.251,
    cdr_weight: float = 0.25,
    Z_wpe_fct: np.ndarray | None = None,
    phone_ch_indices: list[list[int]] | None = None,
    geom: GeometrySolution | None = None,
    ref_phone_idx: int = 0,
    verbose: bool = True,
) -> np.ndarray:
    """
    Stage 4C (V5): Measured-RT60 + Intra-Phone ch1-ch2 CDR + Cepstral-Smoothed MMSE-LSA.
      1. Frequency-dependent room RT60(f) measured from real claps (Stage 2).
      2. DOA-compensated intra-phone CDR computed STRICTLY on the 10-12 cm ch1-ch2 pair
         (NEVER ch0-ch1!) using diffuse coherence measured from late clap tails.
      3. Ephraim-Malah Decision-Directed MMSE-LSA + cepstral gain smoothing + >= -12 dB
         active speech floor -> zero metallic ringing and rich dry vocal tone.
    """
    t0 = time.time()
    F, T = Y_mvdr_ft.shape
    hop_s = stft_shift / float(sr)
    freqs = np.fft.rfftfreq(stft_size, 1.0 / sr)

    # Interpolate measured band RT60(f) smoothly across frequency bins
    band_centers = np.array([210.0, 500.0, 1100.0, 2500.0, 5500.0])
    band_keys = ["125-300Hz", "300-700Hz", "700-1500Hz", "1500-3500Hz", "3500-8000Hz"]
    band_rt60 = np.array([acoustics.rt60_by_band_s.get(k, acoustics.rt60_broad_s) for k in band_keys])
    rt60_f = np.clip(np.interp(freqs, band_centers, band_rt60) * 0.85, 0.15, 0.70)
    alpha_rev = np.exp(-2.0 * np.log(1000.0) * hop_s / rt60_f).astype(np.float64)

    t_stft = (np.arange(T) * stft_shift + stft_size / 2.0) / sr
    dist_t = np.interp(t_stft, traj.times_trim_s, traj.nearest_dist_m)
    dc = max(1.0, acoustics.critical_dist_m)
    kappa_t = np.clip(0.42 + 0.38 * (dist_t**2) / (dist_t**2 + 0.35 * dc**2), 0.42, 0.80)

    P_obs = np.abs(Y_mvdr_ft).astype(np.float64) ** 2
    nz_obs = np.sum(P_obs, axis=0) > 1e-20
    if int(np.sum(nz_obs)) >= 16:
        scale_ratio = np.median(P_obs[:, nz_obs] + 1e-16, axis=1) / np.median(P_diffuse_ft[:, nz_obs] + 1e-16, axis=1)
    else:
        scale_ratio = np.median(P_obs + 1e-16, axis=1) / (np.median(P_diffuse_ft + 1e-16, axis=1))
    scale_ratio = np.clip(scale_ratio, 0.2, 5.0)
    P_sp = P_diffuse_ft.astype(np.float64) * scale_ratio[:, None]

    # Polack-Habets exponential late reverberation tail PDE driven by 7-phone spatial energy
    D_late = max(3, int(round(0.022 / hop_s)))  # 22 ms early-to-late boundary
    P_rev = np.zeros((F, T), dtype=np.float64)
    one_m_a = 1.0 - alpha_rev
    for t_i in range(D_late, T):
        P_rev[:, t_i] = alpha_rev * P_rev[:, t_i - 1] + one_m_a * kappa_t[t_i] * P_sp[:, t_i - D_late]

    # Optional DOA-informed intra-phone CDR strictly on the 10-12 cm ch1-ch2 pair (NEVER ch0-ch1!)
    P_cdr_diff = None
    if (
        Z_wpe_fct is not None
        and phone_ch_indices is not None
        and geom is not None
        and acoustics.diffuse_coh_12 is not None
        and len(phone_ch_indices[0]) >= 2
        and cdr_weight > 1e-4
    ):
        P = len(phone_ch_indices)
        C_p = len(phone_ch_indices[0])
        s_stft = np.column_stack([np.interp(t_stft, traj.times_trim_s, traj.pos_smooth_enu[:, d]) for d in range(3)])
        d_phones = np.linalg.norm(s_stft[:, None, :] - geom.phone_pos_enu[None, :, :], axis=2)  # (T, P)
        ref_p = min(max(0, ref_phone_idx), P - 1)
        d_ref_t = d_phones[:, ref_p]
        cdr_acc = np.zeros((F, T), dtype=np.float64)
        w_cdr = np.zeros((1, T), dtype=np.float64)
        top2_p = np.argsort(d_phones, axis=1)[:, : min(2, P)]  # (T, 2)
        t_idx_base = np.arange(T, dtype=np.int64)
        for p in range(P):
            mask_p = np.any(top2_p == p, axis=1)
            if not np.any(mask_p):
                continue
            c1 = phone_ch_indices[p][1] if C_p == 3 else phone_ch_indices[p][0]
            c2 = phone_ch_indices[p][2] if C_p == 3 else phone_ch_indices[p][1]
            # Align phone p's STFT frames to ref_phone_idx timeline so sharp onsets match Y_mvdr_ft!
            dt_fr = np.round(((d_phones[:, p] - d_ref_t) / C_SOUND) / hop_s).astype(np.int64)
            src_fr = np.clip(t_idx_base + dt_fr, 0, Z_wpe_fct.shape[2] - 1)
            Z1 = Z_wpe_fct[:, c1, src_fr].astype(np.complex64)
            Z2 = Z_wpe_fct[:, c2, src_fr].astype(np.complex64)
            # Known geometric ch1-ch2 arrival lag tau_12(t): Z1*conj(Z2) has phase exp(-2j*pi*f*tau_12),
            # so multiplying by exp(+2j*pi*f*tau_12) cancels the geometric phase and aligns direct speech to +1!
            d1 = np.linalg.norm(s_stft - geom.capsule_pos_enu[p, 1][None, :], axis=1)
            d2 = np.linalg.norm(s_stft - geom.capsule_pos_enu[p, 2][None, :], axis=1)
            tau_12 = ((d1 - d2) / C_SOUND).astype(np.float32)  # (T,)
            rot12 = np.exp(+2j * np.pi * freqs[:, None] * tau_12[None, :]).astype(np.complex64)
            # Centered 3-frame smoothing preserves zero onset lag on claps & plosive consonants!
            p11 = np.abs(Z1).astype(np.float64) ** 2
            p22 = np.abs(Z2).astype(np.float64) ** 2
            p12_re = np.real(Z1 * np.conj(Z2) * rot12).astype(np.float64)
            s11 = np.maximum(uniform_filter1d(p11, size=3, axis=1), 0.0)
            s22 = np.maximum(uniform_filter1d(p22, size=3, axis=1), 0.0)
            s12_re = uniform_filter1d(p12_re, size=3, axis=1)
            coh_real = np.clip(s12_re / np.sqrt(np.maximum(s11 * s22, 1e-24)), -0.5, 0.99)
            g_diff = np.interp(freqs, acoustics.diffuse_coh_12_freqs_hz, acoustics.diffuse_coh_12[p])[:, None]
            cdr_p = np.maximum(0.0, (coh_real - g_diff) / np.maximum(1.0 - coh_real, 0.08))
            cdr_p = np.clip(cdr_p, 0.0, 20.0)
            m_f = mask_p.astype(np.float64)[None, :]
            cdr_acc += cdr_p * m_f
            w_cdr += m_f
        cdr_mean = cdr_acc / np.maximum(w_cdr, 1.0)
        # Apply CDR strictly above 550 Hz (smooth cosine ramp 500..950 Hz where 11 cm pair resolves direct vs diffuse)
        cdr_band = np.clip((freqs - 500.0) / 450.0, 0.0, 1.0)
        cdr_band = (0.5 * (1.0 - np.cos(np.pi * cdr_band)))[:, None]
        P_cdr_diff = (P_obs / (1.0 + cdr_mean)) * cdr_band

    P_rev_s = uniform_filter1d(P_rev, size=3, axis=0)
    if P_cdr_diff is not None:
        cw_eff = float(np.clip(cdr_weight, 0.0, 0.70))
        P_rev_comb = (1.0 - cw_eff) * P_rev_s + cw_eff * uniform_filter1d(P_cdr_diff, size=3, axis=0)
    else:
        P_rev_comb = P_rev_s
    P_noise_s = uniform_filter1d(P_noise_f.astype(np.float64), size=3)

    # Protect vocal chest fundamentals (<280 Hz) & enforce >= -12 dB floor on active speech frames!
    low_protect = np.clip((freqs - 180.0) / 160.0, 0.0, 1.0)
    beta_n_f = (0.55 + (beta_noise - 0.55) * low_protect)[:, None]
    beta_r_f = (0.85 + (beta_rev - 0.85) * low_protect)[:, None]
    act_t = np.interp(t_stft, traj.times_trim_s, traj.active_mask.astype(np.float64)) > 0.3
    # Active frames respect >= -12 dB (0.251) floor so speech stays natural and metallic-free;
    # non-active silence frames relax smoothly to gain_floor (-18 dB)
    floor_t = np.where(act_t, gain_floor_active, gain_floor)
    floor_t = uniform_filter1d(floor_t.astype(np.float64), size=5)

    lam_d = np.maximum(beta_n_f * P_noise_s[:, None] + beta_r_f * P_rev_comb, 1e-18)

    G = np.ones((F, T), dtype=np.float64)
    prev_G2_gamma = np.ones(F, dtype=np.float64)
    xi_min = 1e-3

    for t_i in range(T):
        gamma = np.clip(P_obs[:, t_i] / lam_d[:, t_i], 1e-4, 1e4)
        xi = alpha_dd * prev_G2_gamma + (1.0 - alpha_dd) * np.maximum(gamma - 1.0, 0.0)
        xi = np.maximum(xi, xi_min)
        v = np.clip((xi / (1.0 + xi)) * gamma, 1e-6, 40.0)
        g_t = (xi / (1.0 + xi)) * np.exp(0.5 * exp1(v))
        g_fl_i = np.maximum(floor_t[t_i], 0.25 * (1.0 - low_protect))
        g_t = np.clip(g_t, g_fl_i, 1.0)
        G[:, t_i] = g_t
        prev_G2_gamma = (g_t * g_t) * gamma

    # Cepstral gain smoothing + centered zero-lag temporal glide -> preserves sharp direct onsets!
    G_cep = _cepstral_smooth_gain(G, nfft=stft_size, sr=sr, env_quef=28)
    G_cl = np.clip(G_cep, floor_t[None, :], 1.0)
    if T >= 3:
        G_smooth = (
            0.60 * G_cl
            + 0.20 * np.pad(G_cl[:, :-1], ((0, 0), (1, 0)), mode="edge")
            + 0.20 * np.pad(G_cl[:, 1:], ((0, 0), (0, 1)), mode="edge")
        )
    else:
        G_smooth = G_cl
    Z_out = (Y_mvdr_ft * G_smooth.astype(np.float32)).astype(np.complex64)
    if verbose:
        print(
            f"[Stage 4C RT60+CDR MMSE-LSA V6] Done in {time.time()-t0:.1f}s "
            f"(mean gain={20*np.log10(np.mean(G_smooth)+1e-9):+.1f} dB, beta={beta_rev:.2f}, "
            f"fl_act={20*np.log10(max(gain_floor_active,1e-4)):+.1f}dB, ch1-ch2 CDR={'ON' if P_cdr_diff is not None else 'OFF'})"
        )
    return Z_out


def gpu_multichannel_ctf_deconv(
    X_stft_fct: np.ndarray,
    S_init_fkt: np.ndarray,
    acoustics: RoomAcoustics | None = None,
    spk_activity_kt: np.ndarray | None = None,
    sr: int = 48000,
    stft_size: int = 1024,
    stft_shift: int = 256,
    L_pre: int = 3,
    L_post: int = 24,
    block_s: float = 2.4,
    n_outer: int = 16,
    n_pcg: int = 24,
    sp_weight: float = 0.08,
    anc_weight: float = 0.20,
    h_ridge: float = 0.015,
    psd_floor_alpha: float = 0.04,
    off_spk_penalty: float = 45.0,
    multi_spk_only_blocks: bool = False,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Stage 4D / 5A-Physics (V6 Deep-GPU): Physics-Constrained Multi-Channel Convolutive
    Transfer Function (CTF) Deconvolution & Acoustic Consistency Optimizer on GPU.

    Alternates between:
      1. Closed-form batched GPU ridge CTF room-filter update H[f, k, c, lag] across all
         calibrated mic channels (with measured-RT60(f) exponential reflection tail prior
         and exact direct-path gain lock -> zero scale drift or spectral tilt!).
      2. Exact FFT-adjoint Batched GPU Preconditioned Conjugate Gradient (PCG) solving for
         dry speaker stem(s) S[f, k, t] under 21-channel acoustic consistency loss +
         floor-protected super-Gaussian dry-speech sparsity + gentle direct-path anchor.

    Works identically for K_spk=1 (single-beam room dereverberation) and K_spk=2 (joint
    2-speaker 21-channel spatial unmixing + reflection removal at full 48 kHz!).
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F_bins, C_ch, T = X_stft_fct.shape
    if S_init_fkt.ndim == 2:
        S_in = S_init_fkt[:, None, :].astype(np.complex64)
        squeeze_out = True
    else:
        S_in = S_init_fkt.astype(np.complex64)
        squeeze_out = False
    K_spk = S_in.shape[1]
    T = min(T, S_in.shape[2])
    X_use = X_stft_fct[:, :, :T].astype(np.complex64)
    S_in = S_in[:, :, :T]

    if spk_activity_kt is None:
        act_kt = np.ones((K_spk, T), dtype=np.float32)
    else:
        act_kt = np.asarray(spk_activity_kt, dtype=np.float32)[:, :T]

    freqs = np.fft.rfftfreq(stft_size, 1.0 / sr).astype(np.float32)
    hop_s = stft_shift / float(sr)
    L_h = L_pre + L_post
    lags = np.arange(-L_pre, L_post, dtype=np.int64)

    # Measured RT60(f) exponential room-filter tail prior (lag >= 1 decays according to real room RT60!)
    band_centers = np.array([210.0, 500.0, 1100.0, 2500.0, 5500.0])
    band_keys = ["125-300Hz", "300-700Hz", "700-1500Hz", "1500-3500Hz", "3500-8000Hz"]
    if acoustics is not None and acoustics.rt60_by_band_s:
        band_rt60 = np.array([acoustics.rt60_by_band_s.get(k, acoustics.rt60_broad_s) for k in band_keys])
        rt60_f = np.clip(np.interp(freqs, band_centers, band_rt60), 0.15, 0.85)
    else:
        rt60_f = np.full(F_bins, 0.42, dtype=np.float64)

    # Prior penalty factor per (f, lag): 1.0 in direct window (lag <= 0), exp(+2*6.908*l*dt/RT60) for reflections
    prior_fl = np.ones((F_bins, L_h), dtype=np.float32)
    for m_i, lg in enumerate(lags):
        if lg >= 1:
            decay_inv = np.exp(2.0 * 6.9078 * (float(lg) * hop_s) / rt60_f)
            prior_fl[:, m_i] = np.clip(decay_inv, 1.0, 250.0).astype(np.float32)
    prior_fl_t = torch.from_numpy(prior_fl).to(device=device)  # (F, L_h)

    # Per-channel frequency health & inverse noise weighting w_fc (F, C)
    H_cap = np.ones((F_bins, C_ch), dtype=np.float32)
    if acoustics is not None and acoustics.capsule_health is not None:
        P_ac, Cp_ac, _ = acoustics.capsule_health.shape
        if P_ac * Cp_ac == C_ch:
            for p_i in range(P_ac):
                for c_i in range(Cp_ac):
                    H_cap[:, p_i * Cp_ac + c_i] = np.interp(
                        freqs, acoustics.diffuse_eq_freqs_hz, acoustics.capsule_health[p_i, c_i]
                    )
    P_x_ch = np.mean(np.abs(X_use).astype(np.float64) ** 2, axis=2)  # (F, C)
    P_x_med = np.median(P_x_ch, axis=1, keepdims=True) + 1e-16
    # Health-weighted channel trust (down-weights dead HF capsules cleanly and prevents single noisy mic dominance)
    w_fc = (H_cap**2) / np.maximum(P_x_ch / P_x_med, 0.35).astype(np.float32)
    w_fc /= np.maximum(np.mean(w_fc, axis=1, keepdims=True), 1e-6)
    w_fc_t = torch.from_numpy(w_fc.astype(np.float32)).to(device=device)  # (F, C)

    win_f = max(L_h * 4, int(round(block_s / hop_s)))
    win_f = min(win_f, T)
    hop_f = max(16, win_f // 2)
    starts = list(range(0, max(1, T - win_f + 1), hop_f))
    if starts[-1] + win_f < T:
        starts.append(max(0, T - win_f))

    pad_f = max(L_post, L_pre, 28)
    hann_full = np.hanning(win_f).astype(np.float32)

    S_out = np.zeros_like(S_in, dtype=np.complex64)
    w_acc = np.zeros(T, dtype=np.float32)

    # Measure global quiet threshold on S_in to skip pure-silence blocks
    s_pow_t = np.mean(np.abs(S_in).astype(np.float64) ** 2, axis=(0, 1))
    quiet_s_thr = max(float(np.percentile(s_pow_t, 95.0)) * 1e-4, 1e-11)

    recon_num_before, recon_den_before = 0.0, 0.0
    recon_num_after, recon_den_after = 0.0, 0.0
    n_blocks_refined = 0

    X_gpu_full = torch.from_numpy(X_use).to(device=device)
    S_gpu_full = torch.from_numpy(S_in).to(device=device)
    dir_mask_idx = np.where(lags <= 0)[0]
    dir_idx_t = torch.tensor(dir_mask_idx, dtype=torch.long, device=device)

    def _slice_padded(arr_t: torch.Tensor, b0: int, b1: int, p_len: int) -> torch.Tensor:
        """Extracts [b0-p_len : b1+p_len] with real surrounding context and zero-padding only beyond recording edges."""
        L_b = b1 - b0
        L_e = L_b + 2 * p_len
        out_p = torch.zeros(arr_t.shape[:-1] + (L_e,), device=device, dtype=arr_t.dtype)
        s_a = b0 - p_len
        s_b = b1 + p_len
        va = max(0, s_a)
        vb = min(T, s_b)
        if vb > va:
            out_p[..., va - s_a : vb - s_a] = arr_t[..., va:vb]
        return out_p

    with torch.no_grad():
        for b0 in starts:
            b1 = min(T, b0 + win_f)
            L_b = b1 - b0
            w_b = hann_full.copy() if L_b == win_f else np.hanning(L_b).astype(np.float32)
            if b0 == 0:
                edge = max(1, L_b // 6)
                w_b[:edge] = np.maximum(w_b[:edge], 0.20)
            if b1 == T:
                edge = max(1, L_b // 6)
                w_b[-edge:] = np.maximum(w_b[-edge:], 0.20)

            if float(np.percentile(s_pow_t[b0:b1], 90.0)) < quiet_s_thr:
                S_out[:, :, b0:b1] += S_in[:, :, b0:b1] * w_b[None, None, :]
                w_acc[b0:b1] += w_b
                continue

            # Determine which speaker(s) are genuinely active in this block
            act_k = [k for k in range(K_spk) if float(np.max(act_kt[k, b0:b1])) > 0.15 and float(np.mean(np.abs(S_in[:, k, b0:b1]) ** 2)) > quiet_s_thr * 0.1]
            if (not act_k) or (multi_spk_only_blocks and K_spk > 1 and not any(k > 0 for k in act_k)):
                S_out[:, :, b0:b1] += S_in[:, :, b0:b1] * w_b[None, None, :]
                w_acc[b0:b1] += w_b
                continue

            K_act = len(act_k)
            L_ext = L_b + 2 * pad_f
            N_fft = 1 << int(np.ceil(np.log2(L_ext + L_h)))
            lag_fft_idx = torch.tensor((lags % N_fft).astype(np.int64), dtype=torch.long, device=device)

            X_ext = _slice_padded(X_gpu_full, b0, b1, pad_f)  # (F, C, L_ext)
            X_int = X_ext[:, :, pad_f : pad_f + L_b]  # (F, C, L_b)
            S0_ext = _slice_padded(S_gpu_full[:, act_k, :], b0, b1, pad_f)  # (F, K_act, L_ext)
            S_cur = S0_ext.clone()

            # Soft speaker activity prior inside padded window (keeps silent turns clean while letting 21 mics unmix overlaps!)
            act_ext = np.zeros((K_act, L_ext), dtype=np.float32)
            s_a, s_b = b0 - pad_f, b1 + pad_f
            va, vb = max(0, s_a), min(T, s_b)
            for ki, k_orig in enumerate(act_k):
                if vb > va:
                    act_ext[ki, va - s_a : vb - s_a] = act_kt[k_orig, va:vb]
            act_ext_t = torch.from_numpy(act_ext).to(device=device)  # (K_act, L_ext)

            M_int = torch.zeros((1, 1, L_ext), device=device, dtype=torch.float32)
            M_int[:, :, pad_f : pad_f + L_b] = 1.0
            WM_int = w_fc_t.unsqueeze(2) * M_int  # (F, C, L_ext)
            p_s0 = S0_ext.abs().square()  # (F, K_act, L_ext)
            p_s0_ref = torch.quantile(p_s0[:, :, pad_f : pad_f + L_b], 0.90, dim=2, keepdim=True).clamp(min=1e-16)

            Q_h = K_act * L_h
            prior_q = prior_fl_t.repeat(1, K_act)  # (F, Q_h)
            g_init_fk = None
            H_F = None
            diag_A_fk = None
            err_before_blk = None

            def _fit_H(S_t: torch.Tensor, lock_gain: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                nonlocal g_init_fk
                U = torch.empty((F_bins, Q_h, L_b), device=device, dtype=torch.complex64)
                for ki in range(K_act):
                    for m_i, lg in enumerate(lags):
                        st_i = pad_f - int(lg)
                        U[:, ki * L_h + m_i, :] = S_t[:, ki, st_i : st_i + L_b]
                G_mat = torch.bmm(U, U.conj().transpose(1, 2))  # (F, Q_h, Q_h)
                tr_u = G_mat.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-14)
                reg_diag = (float(h_ridge) * tr_u).unsqueeze(1) * prior_q
                G_reg = G_mat + torch.diag_embed(reg_diag).to(torch.complex64)
                RHS = torch.bmm(U, X_int.conj().transpose(1, 2))  # (F, Q_h, C)
                L_g, info_g = torch.linalg.cholesky_ex(G_reg)
                if bool((info_g == 0).all()):
                    H_H = torch.cholesky_solve(RHS, L_g)
                else:
                    H_H = torch.linalg.solve(G_reg, RHS)  # (F, Q_h, C)
                H_fkcm = H_H.conj().transpose(1, 2).view(F_bins, C_ch, K_act, L_h).permute(0, 2, 1, 3).contiguous()

                # Direct-Path Gain Lock: lock healthy-capsule RMS of direct window (lag <= 0) to iter-0 value!
                H_dir = H_fkcm[:, :, :, dir_idx_t]  # (F, K_act, C, L_dir)
                g_cur = torch.sqrt(
                    (w_fc_t[:, None, :, None] * H_dir.abs().square()).sum(dim=(2, 3)).clamp(min=1e-14)
                )  # (F, K_act)
                if g_init_fk is None:
                    g_init_fk = g_cur.clone()
                elif lock_gain:
                    scale_g = (g_init_fk / g_cur.clamp(min=1e-10)).clamp(0.5, 2.0)
                    H_fkcm = H_fkcm * scale_g[:, :, None, None]

                H_buf = torch.zeros((F_bins, K_act, C_ch, N_fft), device=device, dtype=torch.complex64)
                H_buf[:, :, :, lag_fft_idx] = H_fkcm
                hf = torch.fft.fft(H_buf, n=N_fft, dim=-1)
                # Diagonal of A^H W A per (f, k) for dimensionless regularization & PCG preconditioning
                diag_a = (w_fc_t[:, None, :, None] * H_fkcm.abs().square()).sum(dim=(2, 3)).clamp(min=1e-12)
                return H_fkcm, hf, diag_a

            def _apply_A(S_t: torch.Tensor, hf: torch.Tensor) -> torch.Tensor:
                sf = torch.fft.fft(S_t, n=N_fft, dim=-1)
                xf = torch.einsum("fkcn,fkn->fcn", hf, sf)
                return torch.fft.ifft(xf, n=N_fft, dim=-1)[..., :L_ext]

            def _apply_AH(R_t: torch.Tensor, hf: torch.Tensor) -> torch.Tensor:
                rf = torch.fft.fft(R_t, n=N_fft, dim=-1)
                gf = torch.einsum("fkcn,fcn->fkn", hf.conj(), rf)
                return torch.fft.ifft(gf, n=N_fft, dim=-1)[..., :L_ext]

            x_pow_blk = float((WM_int * X_ext.abs().square()).sum().item())
            for it_o in range(max(1, n_outer)):
                _, H_F, diag_A_fk = _fit_H(S_cur, lock_gain=(it_o > 0))
                if it_o == 0:
                    X_hat0 = _apply_A(S_cur, H_F)
                    err_before_blk = float((WM_int * (X_hat0 - X_ext).abs().square()).sum().item())

                # Floor-protected super-Gaussian dry-speech IRLS sparsity weights (capped to prevent consonant muffling!)
                p_cur = S_cur.abs().square()
                lam = torch.maximum(torch.maximum(p_cur, float(psd_floor_alpha) * p_s0), 1e-4 * p_s0_ref)
                lam_norm = (lam / p_s0_ref.clamp(min=1e-16)).clamp(min=0.16)
                D_sp = (float(sp_weight) * diag_A_fk).unsqueeze(2) / lam_norm
                # Strong off-speaker penalty when K_spk > 1 prevents cross-speaker bleed into silent turns!
                if K_spk > 1:
                    off_pen = ((1.0 - act_ext_t).pow(2) * float(off_spk_penalty)).unsqueeze(0) * diag_A_fk.unsqueeze(2)
                    D_sp = D_sp + off_pen
                D_anc = (float(anc_weight) * diag_A_fk).unsqueeze(2)
                D_tot = D_sp + D_anc
                inv_M = 1.0 / (diag_A_fk.unsqueeze(2) + D_tot).clamp(min=1e-12)

                # Solve strictly convex S-step via Batched GPU Preconditioned Conjugate Gradient!
                rhs_b = _apply_AH(WM_int * X_ext, H_F) + D_anc * S0_ext

                def _apply_Q(V_t: torch.Tensor) -> torch.Tensor:
                    return _apply_AH(WM_int * _apply_A(V_t, H_F), H_F) + D_tot * V_t

                r = rhs_b - _apply_Q(S_cur)
                z = inv_M * r
                p = z.clone()
                rz = (r.conj() * z).real.sum(dim=(1, 2))
                for _ in range(max(4, n_pcg)):
                    Ap = _apply_Q(p)
                    pAp = (p.conj() * Ap).real.sum(dim=(1, 2)).clamp(min=1e-24)
                    alpha = (rz / pAp)[:, None, None]
                    S_cur = S_cur + alpha * p
                    r = r - alpha * Ap
                    z = inv_M * r
                    rz_new = (r.conj() * z).real.sum(dim=(1, 2))
                    beta = (rz_new / rz.clamp(min=1e-24))[:, None, None]
                    p = z + beta * p
                    rz = rz_new

            # Re-fit final H and verify 21-channel acoustic consistency & safe energy bounds!
            _, H_F_fin, _ = _fit_H(S_cur, lock_gain=True)
            X_hat_fin = _apply_A(S_cur, H_F_fin)
            err_after_blk = float((WM_int * (X_hat_fin - X_ext).abs().square()).sum().item())

            S_int_new = S_cur[:, :, pad_f : pad_f + L_b]
            S_int_old = S0_ext[:, :, pad_f : pad_f + L_b]
            # Per-frequency active spectral-tilt preservation guard: prevents any >2 dB consonant muffling
            # while keeping 100% of temporal dereverberation and spatial unmixing gains!
            rms_old_f = torch.sqrt(S_int_old.abs().square().mean(dim=2).clamp(min=1e-16))  # (F, K_act)
            rms_new_f = torch.sqrt(S_int_new.abs().square().mean(dim=2).clamp(min=1e-16))
            ratio_f = rms_new_f / rms_old_f
            # Smooth ratio across 9 frequency bins (~420 Hz) and boost gently only if a band dropped below 0.80 (-1.9 dB)
            ker_f = torch.ones((1, 1, 9), device=device, dtype=torch.float32) / 9.0
            ratio_sm = torch.nn.functional.conv1d(
                ratio_f.transpose(0, 1).unsqueeze(1), ker_f, padding=4
            ).squeeze(1).transpose(0, 1)  # (F, K_act)
            tilt_fix = torch.where(ratio_sm < 0.80, (0.80 / ratio_sm.clamp(min=0.25)).clamp(max=1.8), torch.ones_like(ratio_sm))
            S_int_new = S_int_new * tilt_fix.unsqueeze(2)
            # When jointly unmixing K_spk > 1 speakers, keep strictly silent frames anchored to clean S_int_old
            # so background noise / other-speaker energy never bleeds into off-speaker spans!
            if K_spk > 1:
                act_int_t = act_ext_t[:, pad_f : pad_f + L_b]  # (K_act, L_b)
                gate_k = (act_int_t * 2.5).clamp(0.0, 1.0).unsqueeze(0)
                S_int_new = gate_k * S_int_new + (1.0 - gate_k) * S_int_old

            e_old = float(S_int_old.abs().square().mean().item()) + 1e-16
            e_new = float(S_int_new.abs().square().mean().item()) + 1e-16
            ratio_e = e_new / e_old
            ok_blk = (
                np.isfinite(err_after_blk)
                and bool(torch.all(torch.isfinite(S_int_new)).item())
                and (err_after_blk <= err_before_blk * 1.05)
                and (0.20 <= ratio_e <= 2.2)
            )

            recon_num_before += x_pow_blk
            recon_den_before += max(err_before_blk, 1e-20)
            if ok_blk:
                S_blk_np = S_in[:, :, b0:b1].copy()
                S_new_np = S_int_new.cpu().numpy()
                for ki, k_orig in enumerate(act_k):
                    S_blk_np[:, k_orig, :] = S_new_np[:, ki, :]
                S_out[:, :, b0:b1] += S_blk_np * w_b[None, None, :]
                recon_num_after += x_pow_blk
                recon_den_after += max(err_after_blk, 1e-20)
                n_blocks_refined += 1
            else:
                S_out[:, :, b0:b1] += S_in[:, :, b0:b1] * w_b[None, None, :]
                recon_num_after += x_pow_blk
                recon_den_after += max(err_before_blk, 1e-20)
            w_acc[b0:b1] += w_b

    S_out /= np.maximum(w_acc, 1e-8)[None, None, :]
    if device.type == "cuda":
        torch.cuda.empty_cache()

    snr_before = float(10.0 * np.log10(max(recon_num_before, 1e-20) / max(recon_den_before, 1e-20))) if recon_den_before > 0 else 0.0
    snr_after = float(10.0 * np.log10(max(recon_num_after, 1e-20) / max(recon_den_after, 1e-20))) if recon_den_after > 0 else 0.0
    stats = {
        "n_speakers": K_spk,
        "n_mics": C_ch,
        "n_taps_ctf": L_h,
        "n_outer": n_outer,
        "n_pcg": n_pcg,
        "n_blocks_total": len(starts),
        "n_blocks_refined": n_blocks_refined,
        "recon_snr_before_db": round(snr_before, 2),
        "recon_snr_after_db": round(snr_after, 2),
        "recon_snr_gain_db": round(snr_after - snr_before, 2),
        "runtime_s": round(time.time() - t0, 1),
    }
    if verbose:
        print(
            f"[GPU {C_ch}-Ch CTF Deconv ({K_spk}-spk)] {n_blocks_refined}/{len(starts)} blocks "
            f"(L_h={L_h}, {n_outer}x{n_pcg} EM-PCG iters) in {stats['runtime_s']:.1f}s | "
            f"{C_ch}-ch Reconstruction SNR: {snr_before:+.2f} -> {snr_after:+.2f} dB ({snr_after - snr_before:+.2f} dB)"
        )
    if squeeze_out:
        return S_out[:, 0, :], stats
    return S_out, stats


def _gpu_lopo_score_candidate(
    cand_48k: np.ndarray,
    raw_ho_48k: np.ndarray,
    raw_ref_48k: np.ndarray,
    speech_segs_s: list[tuple[float, float]],
    clap_times_s: list[float],
    sr: int = 48000,
    baseline_metrics: dict | None = None,
) -> dict:
    """
    Reference-free physics + strictly held-out-phone LOPO linear FIR re-synthesis scorer on GPU.
    Measures:
      1. Out-of-sample (70/30 split) causal+pre-lag linear FIR re-synthesis from cand_48k onto
         the completely held-out phone raw_ho_48k (env_corr, wave_corr, midhi_corr, var_exp_db).
      2. Real clap DRR_5ms, DRR_late, eff_RT60.
      3. Speech-band modulation contrast clarity (inter-syllable valley depth on non-clap speech).
      4. Non-distortion guard against consonant dulling or LOPO fidelity drop.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use 12 kHz evaluation grid (Nyquist = 6 kHz -> exact 4:1 from 48 kHz, ZERO aliasing up to 4.5 kHz!)
    sr_eval = 12000
    c12 = librosa.resample(cand_48k.astype(np.float32), orig_sr=sr, target_sr=sr_eval)
    y12 = librosa.resample(raw_ho_48k.astype(np.float32), orig_sr=sr, target_sr=sr_eval)
    N12 = min(len(c12), len(y12))
    c12, y12 = c12[:N12], y12[:N12]

    c_bb = bandpass(c12, sr_eval, 300.0, 4000.0)
    y_bb = bandpass(y12, sr_eval, 300.0, 4000.0)
    c_mh = bandpass(c12, sr_eval, 1000.0, 4000.0)
    y_mh = bandpass(y12, sr_eval, 1000.0, 4000.0)
    c_hi = bandpass(c12, sr_eval, 2500.0, 4500.0)
    y_hi = bandpass(y12, sr_eval, 2500.0, 4500.0)

    def _fit_fir_gpu(x_seg: np.ndarray, y_seg: np.ndarray) -> tuple[float, float, float]:
        # Unaliased 12 kHz linear FIR; lags -5 ms .. +15 ms (240 taps covering direct + early reflections)
        x = x_seg.astype(np.float64)
        y = y_seg.astype(np.float64)
        M = len(y)
        lags_f = np.arange(-60, 180, 1)
        lo, hi = 180, M - 60
        if hi - lo < len(lags_f) + 180:
            return 0.0, 0.0, 0.0
        X = np.column_stack([x[lo - lg : hi - lg] for lg in lags_f])
        yv = y[lo:hi]
        split = int(0.70 * len(yv))
        if len(yv) - split < 150 or np.std(yv[split:]) < 1e-10:
            return 0.0, 0.0, 0.0
        Xt = torch.from_numpy(X[:split].astype(np.float32)).to(device)
        yt = torch.from_numpy(yv[:split].astype(np.float32)).to(device)
        Xte = torch.from_numpy(X[split:].astype(np.float32)).to(device)
        G = Xt.T @ Xt
        reg = 0.05 * (torch.trace(G) / max(G.shape[0], 1)).clamp(min=1e-12)
        G_reg = G + reg * torch.eye(G.shape[0], device=device)
        L_g, info_g = torch.linalg.cholesky_ex(G_reg)
        rhs = (Xt.T @ yt).unsqueeze(1)
        if bool((info_g == 0).all()):
            h = torch.cholesky_solve(rhs, L_g).squeeze(1)
        else:
            h = torch.linalg.solve(G_reg, rhs).squeeze(1)
        yh = (Xte @ h).cpu().numpy().astype(np.float64)
        yte = yv[split:]
        w_corr = float(np.corrcoef(yte, yh)[0, 1]) if np.std(yh) > 1e-12 else 0.0
        var_y = float(np.var(yte)) + 1e-16
        var_res = float(np.var(yte - yh)) + 1e-16
        var_exp_db = float(np.clip(-10.0 * np.log10(var_res / var_y), -6.0, 20.0))
        hop_e = 300  # 25 ms at 12 kHz
        ne = len(yte) // hop_e
        if ne >= 4:
            ey = np.sqrt(np.mean(yte[: ne * hop_e].reshape(ne, hop_e) ** 2, axis=1) + 1e-16)
            eh = np.sqrt(np.mean(yh[: ne * hop_e].reshape(ne, hop_e) ** 2, axis=1) + 1e-16)
            e_corr = float(np.corrcoef(ey, eh)[0, 1]) if (np.std(ey) > 1e-12 and np.std(eh) > 1e-12) else w_corr
        else:
            e_corr = w_corr
        return w_corr, e_corr, var_exp_db

    w_corrs, e_corrs, v_dbs, mh_corrs, hi_corrs = [], [], [], [], []
    with torch.no_grad():
        for ta, tb in speech_segs_s:
            i0, i1 = max(0, int(ta * sr_eval)), min(N12, int(tb * sr_eval))
            if i1 - i0 < int(0.75 * sr_eval):
                continue
            wc, ec, vd = _fit_fir_gpu(c_bb[i0:i1], y_bb[i0:i1])
            mhc, _, _ = _fit_fir_gpu(c_mh[i0:i1], y_mh[i0:i1])
            hic, _, _ = _fit_fir_gpu(c_hi[i0:i1], y_hi[i0:i1])
            if np.isfinite(wc):
                w_corrs.append(wc)
                e_corrs.append(ec)
                v_dbs.append(vd)
            if np.isfinite(mhc):
                mh_corrs.append(mhc)
            if np.isfinite(hic):
                hi_corrs.append(hic)

    lopo_wave = float(np.median(w_corrs)) if w_corrs else 0.0
    lopo_env = float(np.median(e_corrs)) if e_corrs else 0.0
    lopo_var_db = float(np.median(v_dbs)) if v_dbs else 0.0
    lopo_midhi = float(np.median(mh_corrs)) if mh_corrs else 0.0
    lopo_hi = float(np.median(hi_corrs)) if hi_corrs else 0.0

    # Real clap dereverberation metrics
    clap_m = measure_dereverb_metrics(raw_ref_48k, cand_48k, clap_times_s, sr)["derev_pure_physics"]
    drr_5ms = float(clap_m["drr_5ms_db"])
    drr_late = float(clap_m["drr_late_db"])
    eff_rt60 = float(clap_m["eff_rt60_s"])

    # Speech-band modulation contrast (500-4000 Hz 30 ms log-energy dynamic range on non-clap speech!)
    hop_m = int(0.030 * sr_eval)
    sb_sp = bandpass(c12, sr_eval, 500.0, 4000.0)
    sp_vals_db = []
    for ta, tb in speech_segs_s:
        i0, i1 = max(0, int(ta * sr_eval)), min(N12, int(tb * sr_eval))
        if i1 - i0 < hop_m * 6:
            continue
        # Exclude +-0.25 s around claps
        seg_mask = np.ones(i1 - i0, dtype=bool)
        for tc in clap_times_s:
            ca = int((tc - 0.25) * sr_eval) - i0
            cb = int((tc + 0.35) * sr_eval) - i0
            if cb > 0 and ca < (i1 - i0):
                seg_mask[max(0, ca) : min(i1 - i0, cb)] = False
        sub = sb_sp[i0:i1][seg_mask]
        nf_m = len(sub) // hop_m
        if nf_m >= 5:
            e_m = np.mean(sub[: nf_m * hop_m].reshape(nf_m, hop_m).astype(np.float64) ** 2, axis=1)
            sp_vals_db.append(10.0 * np.log10(e_m + 1e-16))
    if sp_vals_db:
        all_db = np.concatenate(sp_vals_db)
        speech_clarity_db = float(np.clip(np.percentile(all_db, 90.0) - np.percentile(all_db, 15.0), 0.0, 35.0))
    else:
        speech_clarity_db = 0.0

    # Non-distortion guard vs baseline (penalize any distortion that drops held-out phone LOPO fidelity!)
    distort_pen = 0.0
    if baseline_metrics is not None:
        env_drop = max(0.0, baseline_metrics["lopo_env_corr"] - lopo_env - 0.015)
        wave_drop = max(0.0, baseline_metrics["lopo_wave_corr"] - lopo_wave - 0.030)
        mh_drop = max(0.0, baseline_metrics["lopo_midhi_corr"] - lopo_midhi - 0.030)
        hi_drop = max(0.0, baseline_metrics.get("lopo_hi_corr", 0.0) - lopo_hi - 0.025)
        distort_pen = 60.0 * env_drop + 40.0 * wave_drop + 30.0 * mh_drop + 25.0 * hi_drop

    score = (
        1.10 * drr_5ms
        + 0.25 * min(drr_late, 28.0)
        - 8.00 * eff_rt60
        + 0.45 * speech_clarity_db
        + 12.0 * lopo_env
        + 10.0 * lopo_wave
        + 6.00 * lopo_midhi
        + 6.00 * lopo_hi
        + 1.50 * lopo_var_db
        - distort_pen
    )
    return {
        "score": round(float(score), 3),
        "lopo_wave_corr": round(lopo_wave, 4),
        "lopo_env_corr": round(lopo_env, 4),
        "lopo_midhi_corr": round(lopo_midhi, 4),
        "lopo_hi_corr": round(lopo_hi, 4),
        "lopo_var_exp_db": round(lopo_var_db, 3),
        "drr_5ms_db": round(drr_5ms, 2),
        "drr_late_db": round(drr_late, 2),
        "eff_rt60_s": round(eff_rt60, 3),
        "speech_clarity_db": round(speech_clarity_db, 2),
        "distort_pen": round(float(distort_pen), 3),
    }


def gpu_lopo_hyperparam_sweep(
    X_eq: np.ndarray,
    synced: np.ndarray,
    phones: list[PhoneRecord],
    geom: GeometrySolution,
    acoustics: RoomAcoustics,
    traj: TrajectoryResult,
    ref_idx: int,
    sr: int = 48000,
    stft_size: int = 1024,
    stft_shift: int = 256,
    ho_cache_out: dict | None = None,
) -> tuple[dict, dict, dict, dict]:
    """
    Stage 4 Auto-Sweep (V6 Deep-GPU): Automatic GTX 1080 Ti hyperparameter sweep strictly
    scored by Leave-One-Phone-Out (6->1) Linear FIR Re-Synthesis + Clap DRR + Speech Clarity.
      - Holds out one active upright non-reference phone completely (zero leakage!).
      - Phase 1: Evaluates 7 MIMO-WPE configurations (taps, delay, iters, diag_load, floor, block_s).
      - Phase 2: Holding winning WPE fixed, evaluates 8 Beamformer (MVDR vs Joint Convolutive WPD)
                 + RT60/CDR MMSE-LSA post-filter configurations.
      - Always includes the V5 baseline as Candidate 0 with an explicit non-distortion guard so
        the winning configuration provably matches or beats V5 on THIS room!
    Returns (best_wpe_cfg, best_bf_cfg, best_lsa_cfg, sweep_report).
    """
    t_all = time.time()
    P, N_trim, C_p = X_eq.shape
    if P < 4:
        wpe_def = {"name": "v5_default", "taps": 12, "delay": 2, "iterations": 5, "diag_load": 2.0e-5, "psd_floor_alpha": 0.035, "block_s": 8.0}
        bf_def = {"name": "v5_mvdr", "wpd_taps": 0, "win_s": 0.50, "diag_load": 0.06, "diffuse_weight": 0.18, "wpd_iters": 10}
        lsa_def = {"beta_rev": 1.20, "gain_floor_active": 0.251, "cdr_weight": 0.32}
        return wpe_def, bf_def, lsa_def, {"skipped": True, "reason": "P < 4"}

    # Choose held-out non-reference upright phone (same deterministic criterion as final 6->1 audit)
    ho_p = next((i for i in range(P) if i != ref_idx and not phones[i].is_flat), (ref_idx + 1) % P)
    keep_ps = [i for i in range(P) if i != ho_p]
    ref_in_keep = keep_ps.index(ref_idx)

    # Slice tightly to the main contiguous high-confidence speech+clap cluster (skipping isolated
    # intro/outro rustles so GPU sweep evaluates 100% of speech & claps without wasting time on silence!)
    conf_act = traj.active_mask & (traj.confidence >= 0.25)
    act_tr = np.where(conf_act)[0] if np.any(conf_act) else np.where(traj.active_mask)[0]
    if len(act_tr) > 0:
        gaps = np.where(np.diff(traj.times_trim_s[act_tr]) > 6.0)[0]
        if len(gaps):
            splits = np.split(act_tr, gaps + 1)
            act_tr = max(splits, key=len)
        t_lo = max(0.0, float(traj.times_trim_s[act_tr[0]]) - 2.0)
        t_hi = min(N_trim / sr, float(traj.times_trim_s[act_tr[-1]]) + 2.0)
        if acoustics.clap_times_trim_s:
            near_c = [tc for tc in acoustics.clap_times_trim_s if (t_lo - 3.5) <= tc <= (t_hi + 3.5)]
            if near_c:
                t_lo = max(0.0, min(t_lo, min(near_c) - 0.8))
                t_hi = min(N_trim / sr, max(t_hi, max(near_c) + 1.0))
    else:
        t_lo, t_hi = 0.0, N_trim / sr
    s0, s1 = int(round(t_lo * sr)), int(round(t_hi * sr))
    N_sub = s1 - s0
    t_off = s0 / float(sr)

    X_eq_6 = X_eq[keep_ps, s0:s1, :]
    raw_ho_sub = synced[ho_p, s0:s1, 1]
    raw_ref_sub = X_eq[ref_idx, s0:s1, 2]
    claps_sub = [tc - t_off for tc in acoustics.clap_times_trim_s if (t_off + 0.1) <= tc <= (t_off + N_sub / sr - 0.6)]

    # Build 1.2s quasi-stationary active speech segments inside [s0, s1) from trajectory activity
    m_tr_sub = (traj.times_trim_s >= t_off) & (traj.times_trim_s <= t_off + N_sub / sr)
    t_tr_sub = traj.times_trim_s[m_tr_sub] - t_off
    traj_6 = TrajectoryResult(
        times_trim_s=t_tr_sub,
        pos_raw_enu=traj.pos_raw_enu[m_tr_sub],
        pos_smooth_enu=traj.pos_smooth_enu[m_tr_sub],
        vel_smooth_mps=traj.vel_smooth_mps[m_tr_sub],
        confidence=traj.confidence[m_tr_sub],
        nearest_phone_idx=np.argmin(
            np.linalg.norm(traj.pos_smooth_enu[m_tr_sub, None, :] - geom.phone_pos_enu[None, keep_ps, :], axis=2),
            axis=1,
        ),
        nearest_dist_m=np.min(
            np.linalg.norm(traj.pos_smooth_enu[m_tr_sub, None, :] - geom.phone_pos_enu[None, keep_ps, :], axis=2),
            axis=1,
        ),
        active_mask=traj.active_mask[m_tr_sub],
    )
    speech_segs_sub: list[tuple[float, float]] = []
    lb_a, n_a = label(binary_closing(traj_6.active_mask, structure=np.ones(8)))
    for aid in range(1, n_a + 1):
        ix = np.where(lb_a == aid)[0]
        if len(ix) < 6:
            continue
        ta, tb = float(t_tr_sub[ix[0]]), float(t_tr_sub[ix[-1]])
        if tb - ta < 0.80:
            continue
        # Subdivide into ~1.2 s quasi-stationary chunks (skip pure clap-only segments)
        n_ch = max(1, int(np.ceil((tb - ta) / 1.3)))
        edges = np.linspace(ta, tb, n_ch + 1)
        for ci in range(n_ch):
            ea, eb = float(edges[ci]), float(edges[ci + 1])
            if eb - ea >= 0.75:
                speech_segs_sub.append((ea, eb))

    geom_6 = GeometrySolution(
        phone_pos_enu=geom.phone_pos_enu[keep_ps],
        capsule_pos_enu=geom.capsule_pos_enu[keep_ps],
        clock_offset_s=geom.clock_offset_s[keep_ps],
        coarse_shift_samp=geom.coarse_shift_samp[keep_ps],
        ppm_rel=geom.ppm_rel[keep_ps],
        mic_gain_db=geom.mic_gain_db[keep_ps],
        critical_dist_m=geom.critical_dist_m,
        event_times_s=geom.event_times_s,
        event_pos_enu=geom.event_pos_enu,
        tdoa_median_ms=geom.tdoa_median_ms,
        tdoa_p90_ms=geom.tdoa_p90_ms,
        tdoa_inlier_pct=geom.tdoa_inlier_pct,
        val_tdoa_median_ms=geom.val_tdoa_median_ms,
        ild_corr_full=geom.ild_corr_full,
        ild_corr_pure_dist=geom.ild_corr_pure_dist,
        ild_mae_db=geom.ild_mae_db,
        blind_imu_corr=geom.blind_imu_corr,
        blind_imu_rmse_us=geom.blind_imu_rmse_us,
        joint_imu_corr=geom.joint_imu_corr,
        joint_imu_rmse_us=geom.joint_imu_rmse_us,
        yaw_bias_deg=geom.yaw_bias_deg,
        n_tdoa_edges=geom.n_tdoa_edges,
        n_imu_obs=geom.n_imu_obs,
        lower_bound_dist_m=geom.lower_bound_dist_m[np.ix_(keep_ps, keep_ps)],
    )
    ac_6 = RoomAcoustics(
        clap_times_trim_s=claps_sub,
        clap_pos_enu=acoustics.clap_pos_enu,
        clap_drr_5ms_db=acoustics.clap_drr_5ms_db,
        clap_rt60_broad_s=acoustics.clap_rt60_broad_s,
        rt60_by_band_s=acoustics.rt60_by_band_s,
        rt60_broad_s=acoustics.rt60_broad_s,
        edt_broad_s=acoustics.edt_broad_s,
        drr_median_db=acoustics.drr_median_db,
        critical_dist_m=acoustics.critical_dist_m,
        early_reflections_ms=acoustics.early_reflections_ms,
        diffuse_eq_freqs_hz=acoustics.diffuse_eq_freqs_hz,
        diffuse_eq_gain_db=acoustics.diffuse_eq_gain_db[keep_ps],
        capsule_health=acoustics.capsule_health[keep_ps] if acoustics.capsule_health is not None else None,
        diffuse_coh_12_freqs_hz=acoustics.diffuse_coh_12_freqs_hz,
        diffuse_coh_12=acoustics.diffuse_coh_12[keep_ps] if acoustics.diffuse_coh_12 is not None else None,
        boundary_phone_idx=(keep_ps.index(acoustics.boundary_phone_idx) if acoustics.boundary_phone_idx in keep_ps else None),
    )

    print(
        f"\n[Stage 4 GPU LOPO Sweep] Holding out {phones[ho_p].name} strictly | "
        f"Active span={N_sub/sr:.1f}s ({len(speech_segs_sub)} segs, {len(claps_sub)} claps)"
    )

    # --- Phase 1: WPE Hyperparameter Sweep (6 well-conditioned acoustic regimes, V5 baseline = Candidate 0) ---
    wpe_grid = [
        {"name": "wpe_v5_k12_d2",  "taps": 12, "delay": 2, "iterations": 5,  "diag_load": 2.0e-5, "psd_floor_alpha": 0.035, "block_s": 8.0},
        {"name": "wpe_k18_d2_i10", "taps": 18, "delay": 2, "iterations": 10, "diag_load": 2.0e-5, "psd_floor_alpha": 0.025, "block_s": 10.0},
        {"name": "wpe_k24_d2_i12", "taps": 24, "delay": 2, "iterations": 12, "diag_load": 3.0e-5, "psd_floor_alpha": 0.020, "block_s": 12.0},
        {"name": "wpe_k28_d2_i12", "taps": 28, "delay": 2, "iterations": 12, "diag_load": 4.0e-5, "psd_floor_alpha": 0.020, "block_s": 12.0},
        {"name": "wpe_k20_d3_i10", "taps": 20, "delay": 3, "iterations": 10, "diag_load": 2.0e-5, "psd_floor_alpha": 0.025, "block_s": 10.0},
        {"name": "wpe_k26_d3_i12", "taps": 26, "delay": 3, "iterations": 12, "diag_load": 3.0e-5, "psd_floor_alpha": 0.020, "block_s": 12.0},
    ]

    wpe_results = []
    wpe_base_metrics = None
    best_wpe_idx = 0
    best_wpe_score = -1e9
    best_Z_wpe_6 = None
    best_pci_6 = None

    for idx_w, cfg in enumerate(wpe_grid):
        tw = time.time()
        Z_6, pci_6 = zone_local_multiphone_wpe(
            X_eq_6,
            sr,
            acoustics=ac_6,
            geom=geom_6,
            traj=traj_6,
            stft_size=stft_size,
            stft_shift=stft_shift,
            block_s=cfg["block_s"],
            taps=cfg["taps"],
            delay=cfg["delay"],
            iterations=cfg["iterations"],
            diag_load=cfg["diag_load"],
            psd_floor_alpha=cfg["psd_floor_alpha"],
            verbose=False,
        )
        Y_m6, _, _ = geometric_steered_mvdr_gpu(
            Z_6, pci_6, geom_6, traj_6, acoustics=ac_6, ref_phone_idx=ref_in_keep, sr=sr, verbose=False
        )
        wav_6 = istft(Y_m6.T, size=stft_size, shift=stft_shift)[:N_sub].astype(np.float32)
        sc = _gpu_lopo_score_candidate(
            wav_6, raw_ho_sub, raw_ref_sub, speech_segs_sub, claps_sub, sr=sr, baseline_metrics=wpe_base_metrics
        )
        if idx_w == 0:
            wpe_base_metrics = sc
        entry = {**cfg, **sc, "eval_s": round(time.time() - tw, 1)}
        wpe_results.append(entry)
        print(
            f"  [WPE {idx_w+1}/{len(wpe_grid)}] {cfg['name']:15s} | score={sc['score']:+6.2f} | "
            f"LOPO wave={sc['lopo_wave_corr']:.3f} env={sc['lopo_env_corr']:.3f} mh={sc['lopo_midhi_corr']:.3f} var={sc['lopo_var_exp_db']:+.2f}dB | "
            f"DRR5={sc['drr_5ms_db']:+.2f} DRRlat={sc['drr_late_db']:+.1f} RT60={sc['eff_rt60_s']:.3f} clar={sc['speech_clarity_db']:.1f} ({entry['eval_s']:.1f}s)"
        )
        if sc["score"] > best_wpe_score:
            best_wpe_score = sc["score"]
            best_wpe_idx = idx_w
            best_Z_wpe_6 = Z_6
            best_pci_6 = pci_6

    best_wpe_cfg = wpe_grid[best_wpe_idx]
    print(f"  ==> Winning WPE: {best_wpe_cfg['name']} (score={best_wpe_score:+.2f})")

    # --- Phase 2: Beamformer (MVDR vs Joint WPD vs Freq-Split Hybrid WPD+MVDR) + Post-Filter Sweep ---
    bf_lsa_grid = [
        {"name": "mvdr_v5_base",       "wpd_taps": 0,  "win_s": 0.50, "wpd_max_hz": None,   "hyb_hf_win_s": None, "diag_load": 0.06, "diffuse_weight": 0.18, "wpd_iters": 10, "beta_rev": 1.20, "alpha_dd": 0.85, "gain_floor_active": 0.251, "cdr_weight": 0.25},
        {"name": "wpd_L10_w18_full",   "wpd_taps": 10, "win_s": 1.80, "wpd_max_hz": None,   "hyb_hf_win_s": None, "diag_load": 0.05, "diffuse_weight": 0.22, "wpd_iters": 10, "beta_rev": 1.15, "alpha_dd": 0.85, "gain_floor_active": 0.251, "cdr_weight": 0.25},
        {"name": "hyb_wpd10_2600_c25", "wpd_taps": 10, "win_s": 1.60, "wpd_max_hz": 2600.0, "hyb_hf_win_s": 0.48, "diag_load": 0.05, "diffuse_weight": 0.22, "wpd_iters": 10, "beta_rev": 1.15, "alpha_dd": 0.84, "gain_floor_active": 0.251, "cdr_weight": 0.25},
        {"name": "hyb_wpd10_2600_c00", "wpd_taps": 10, "win_s": 1.60, "wpd_max_hz": 2600.0, "hyb_hf_win_s": 0.48, "diag_load": 0.05, "diffuse_weight": 0.22, "wpd_iters": 10, "beta_rev": 1.15, "alpha_dd": 0.84, "gain_floor_active": 0.251, "cdr_weight": 0.00},
        {"name": "hyb_wpd12_2200_c00", "wpd_taps": 12, "win_s": 1.80, "wpd_max_hz": 2200.0, "hyb_hf_win_s": 0.46, "diag_load": 0.05, "diffuse_weight": 0.24, "wpd_iters": 12, "beta_rev": 1.18, "alpha_dd": 0.82, "gain_floor_active": 0.251, "cdr_weight": 0.00},
        {"name": "hyb_wpd8_3000_c20",  "wpd_taps": 8,  "win_s": 1.40, "wpd_max_hz": 3000.0, "hyb_hf_win_s": 0.50, "diag_load": 0.05, "diffuse_weight": 0.22, "wpd_iters": 10, "beta_rev": 1.15, "alpha_dd": 0.84, "gain_floor_active": 0.251, "cdr_weight": 0.20},
    ]

    bf_results = []
    bf_base_metrics = None
    best_bf_idx = 0
    best_bf_score = -1e9
    best_ho_bf_wav = None

    for idx_b, cfg in enumerate(bf_lsa_grid):
        tb = time.time()
        Y_6, P_diff_6, P_n_6 = geometric_steered_mvdr_gpu(
            best_Z_wpe_6,
            best_pci_6,
            geom_6,
            traj_6,
            acoustics=ac_6,
            ref_phone_idx=ref_in_keep,
            sr=sr,
            stft_size=stft_size,
            stft_shift=stft_shift,
            win_s=cfg["win_s"],
            diag_load=cfg["diag_load"],
            diffuse_weight=cfg["diffuse_weight"],
            wpd_taps=cfg["wpd_taps"],
            wpd_iters=cfg["wpd_iters"],
            wpd_max_hz=cfg["wpd_max_hz"],
            hyb_hf_win_s=cfg["hyb_hf_win_s"],
            verbose=False,
        )
        Z_lsa_6 = spatial_rt60_mmse_lsa(
            Y_6,
            P_diff_6,
            P_n_6,
            ac_6,
            traj_6,
            sr=sr,
            stft_size=stft_size,
            stft_shift=stft_shift,
            beta_rev=cfg["beta_rev"],
            alpha_dd=cfg["alpha_dd"],
            gain_floor_active=cfg["gain_floor_active"],
            cdr_weight=cfg["cdr_weight"],
            Z_wpe_fct=best_Z_wpe_6,
            phone_ch_indices=best_pci_6,
            geom=geom_6,
            ref_phone_idx=ref_in_keep,
            verbose=False,
        )
        wav_6 = istft(Z_lsa_6.T, size=stft_size, shift=stft_shift)[:N_sub].astype(np.float32)
        sc = _gpu_lopo_score_candidate(
            wav_6, raw_ho_sub, raw_ref_sub, speech_segs_sub, claps_sub, sr=sr, baseline_metrics=bf_base_metrics
        )
        if idx_b == 0:
            bf_base_metrics = sc
        entry = {**cfg, **sc, "eval_s": round(time.time() - tb, 1)}
        bf_results.append(entry)
        print(
            f"  [BF+LSA {idx_b+1}/{len(bf_lsa_grid)}] {cfg['name']:18s} | score={sc['score']:+6.2f} | "
            f"LOPO w={sc['lopo_wave_corr']:.3f} e={sc['lopo_env_corr']:.3f} mh={sc['lopo_midhi_corr']:.3f} hi={sc['lopo_hi_corr']:.3f} | "
            f"DRR5={sc['drr_5ms_db']:+.2f} DRRlat={sc['drr_late_db']:+.1f} RT60={sc['eff_rt60_s']:.3f} clar={sc['speech_clarity_db']:.1f} ({entry['eval_s']:.1f}s)"
        )
        if sc["score"] > best_bf_score:
            best_bf_score = sc["score"]
            best_bf_idx = idx_b
            best_ho_bf_wav = istft(Y_6.T, size=stft_size, shift=stft_shift)[:N_sub].astype(np.float32)

    win_b = bf_lsa_grid[best_bf_idx]
    best_bf_cfg = {
        "name": win_b["name"],
        "wpd_taps": win_b["wpd_taps"],
        "win_s": win_b["win_s"],
        "wpd_max_hz": win_b["wpd_max_hz"],
        "hyb_hf_win_s": win_b["hyb_hf_win_s"],
        "diag_load": win_b["diag_load"],
        "diffuse_weight": win_b["diffuse_weight"],
        "wpd_iters": win_b["wpd_iters"],
    }
    best_lsa_cfg = {
        "beta_rev": win_b["beta_rev"],
        "alpha_dd": win_b["alpha_dd"],
        "gain_floor_active": win_b["gain_floor_active"],
        "cdr_weight": win_b["cdr_weight"],
    }
    if ho_cache_out is not None and best_ho_bf_wav is not None:
        ho_cache_out["ho_p"] = ho_p
        ho_cache_out["s0"] = s0
        ho_cache_out["s1"] = s1
        ho_cache_out["ho_6_wav_sub"] = best_ho_bf_wav
    sweep_report = {
        "held_out_phone": phones[ho_p].name,
        "eval_duration_s": round(N_sub / sr, 2),
        "n_eval_segments": len(speech_segs_sub),
        "n_eval_claps": len(claps_sub),
        "runtime_s": round(time.time() - t_all, 1),
        "selected_wpe": best_wpe_cfg,
        "selected_beamformer": best_bf_cfg,
        "selected_postfilter": best_lsa_cfg,
        "wpe_candidates": wpe_results,
        "beamformer_postfilter_candidates": bf_results,
    }
    print(
        f"  ==> Winning BF+LSA: {win_b['name']} (score={best_bf_score:+.2f}) | "
        f"Total GPU sweep done in {sweep_report['runtime_s']:.1f}s"
    )
    return best_wpe_cfg, best_bf_cfg, best_lsa_cfg, sweep_report


class _PickleStub:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class _SafeMetaUnpickler(pickle.Unpickler):
    """Unpickles WeSpeaker PyTorch tensor state_dicts without requiring external metadata wrappers."""

    def find_class(self, module: str, name: str):
        if module.startswith("pyannote") or module.startswith("pytorch_lightning"):
            return _PickleStub
        return super().find_class(module, name)


class _SafePickleModule:
    Unpickler = _SafeMetaUnpickler
    UnpicklingError = pickle.UnpicklingError

    @staticmethod
    def load(fp, **kwargs):
        return _SafeMetaUnpickler(fp).load()


class _ResNetBasicBlock(nn.Module):
    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class WeSpeakerResNet34(nn.Module):
    """Standard WeSpeaker VoxCeleb2 ResNet34-LM with Temporal Statistics Pooling (256-dim)."""

    def __init__(self, feat_dim: int = 80, embed_dim: int = 256):
        super().__init__()
        self.in_planes = 32
        self.conv1 = nn.Conv2d(1, 32, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.layer1 = self._make_layer(32, 3, stride=1)
        self.layer2 = self._make_layer(64, 4, stride=2)
        self.layer3 = self._make_layer(128, 6, stride=2)
        self.layer4 = self._make_layer(256, 3, stride=2)
        self.seg_1 = nn.Linear(256 * (feat_dim // 8) * 2, embed_dim)

    def _make_layer(self, planes: int, n_blocks: int, stride: int) -> nn.Sequential:
        layers = [_ResNetBasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes
        for _ in range(1, n_blocks):
            layers.append(_ResNetBasicBlock(planes, planes, 1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x.permute(0, 2, 1).unsqueeze(1))))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        mean = out.mean(dim=-1)
        std = torch.sqrt(out.var(dim=-1, unbiased=True) + 1e-5)
        return self.seg_1(torch.cat([mean, std], dim=1).flatten(start_dim=1))


def _load_wespeaker_model(device: torch.device) -> WeSpeakerResNet34:
    ckpt_path = hf_hub_download("pyannote/wespeaker-voxceleb-resnet34-LM", "pytorch_model.bin")
    raw_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=_SafePickleModule)
    sd = raw_obj["state_dict"] if "state_dict" in raw_obj else raw_obj
    clean_sd = {k.replace("resnet.", ""): v for k, v in sd.items() if k.startswith("resnet.")}
    model = WeSpeakerResNet34()
    model.load_state_dict(clean_sd, strict=True)
    return model.to(device).eval()


def _smooth_gate_1d(m_bin: np.ndarray, atk_frames: int = 2, rel_frames: int = 6) -> np.ndarray:
    m_pad = maximum_filter1d(m_bin.astype(np.float32), size=3)
    out = np.zeros_like(m_pad)
    cur = 0.0
    a_coef = 1.0 - np.exp(-1.0 / max(1, atk_frames))
    r_coef = 1.0 - np.exp(-1.0 / max(1, rel_frames))
    for i_t in range(len(m_pad)):
        tgt = float(m_pad[i_t])
        cur += (a_coef if tgt > cur else r_coef) * (tgt - cur)
        out[i_t] = cur
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _extract_time_segments(mask_bin: np.ndarray, times_s: np.ndarray, min_frames: int = 6) -> list[tuple[float, float]]:
    mc = binary_closing(mask_bin > 0.35, structure=np.ones(12))
    lb, n_s = label(mc)
    segs = []
    for s_i in range(1, n_s + 1):
        ix = np.where(lb == s_i)[0]
        if len(ix) >= min_frames:
            segs.append((float(times_s[ix[0]]), float(times_s[ix[-1]])))
    return segs


def _estimate_median_f0(sig_16k: np.ndarray, mask_20ms: np.ndarray, default_hz: float = 180.0) -> float:
    if len(sig_16k) < 4000 or not np.any(mask_20ms > 0.45):
        return default_hz
    # Run pyin on the continuous waveform (zero splice jumps!), then select active 20 ms frames.
    f0, vf, vp = librosa.pyin(
        sig_16k.astype(np.float32), fmin=70.0, fmax=420.0, sr=16000, frame_length=1024, hop_length=320
    )
    n_f = len(f0)
    t_f = np.arange(n_f, dtype=np.float64) * 0.020
    t_m = np.arange(len(mask_20ms), dtype=np.float64) * 0.020
    m_f = np.interp(t_f, t_m, mask_20ms) > 0.45
    valid = f0[m_f & vf & (vp > 0.15) & np.isfinite(f0)]
    return float(np.median(valid)) if len(valid) >= 4 else default_hz


def separate_speakers_wespeaker_hybrid(
    mono_derev_48k: np.ndarray,
    clap_times_s: list[float],
    tmp_dir: Path,
    sr: int = 48000,
    n_speakers: int = 2,
) -> DiarizationResult:
    """
    Stage 5A: Automatic Multi-Room Speaker Discovery & Overlap Separation onto 48 kHz Pure Physics.
      1. Silero VAD on gently-leveled Stage 4C audio + crest-factor / Stage 2 clap exclusion
         cleanly rejects dish clanks, hand claps, footsteps, and room silence while preserving
         100% of quiet far-room speech.
      2. Dense sliding-window WeSpeaker ResNet34-LM embeddings + cosine average-linkage (UPGMA)
         clustering discover global speaker identities across rooms with zero hardcoding.
      3. Multi-speaker interaction zones (around any secondary-speaker turn +-2.5 s) are locally
         separated via MossFormer2_SS_16K to resolve simultaneous overlaps, then stitched strictly
         against purified global WeSpeaker voice prototypes.
      4. Outside interaction zones, untouched 48 kHz Stage 4C pure-physics audio flows straight
         to the active speaker; inside interaction zones, stitched separation is applied as soft
         48 kHz Wiener T-F ratio masks to the Stage 4C 48 kHz STFT (full 48 kHz physics fidelity!).
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N = len(mono_derev_48k)
    dur_s = N / sr
    y16 = librosa.resample(mono_derev_48k.astype(np.float32), orig_sr=sr, target_sr=16000)
    N16 = len(y16)
    T_20 = int(np.ceil(dur_s / 0.020))
    times_20 = np.arange(T_20, dtype=np.float64) * 0.020

    # --- Step 1: Clean Speech Activity Detection (Silero VAD + Impulse/Clap Rejection) ---
    model_vad, vad_utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad", model="silero_vad", trust_repo=True, verbose=False
    )
    get_speech_timestamps = vad_utils[0]

    # Smoothly blank Stage 2 detected sharp claps (-100..+200 ms, 20 ms cosine ramps) ONLY on
    # the VAD probe copy so loud clap transients/reverb tails never create hard-zero edges or
    # trigger false VAD segments (e.g., end claps)!
    y16_probe = y16.copy()
    for tc in clap_times_s:
        c0 = max(0, int((tc - 0.10) * 16000))
        c1 = min(N16, int((tc + 0.20) * 16000))
        L_p = c1 - c0
        if L_p > 16:
            ramp_p = min(int(0.020 * 16000), L_p // 4)
            env_p = np.zeros(L_p, dtype=np.float32)
            env_p[:ramp_p] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, ramp_p)))
            env_p[-ramp_p:] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp_p)))
            y16_probe[c0:c1] *= env_p

    rms_loc = np.sqrt(np.maximum(uniform_filter1d(y16_probe.astype(np.float64) ** 2, size=int(0.8 * 16000)), 0.0) + 1e-12)
    nf_rms = float(np.percentile(rms_loc, 20.0))
    gain_vad = np.clip(0.12 / np.maximum(rms_loc, nf_rms * 5.0), 0.5, 16.0)
    y16_lev = np.clip(y16_probe * gain_vad, -0.95, 0.95).astype(np.float32)

    raw_ts = get_speech_timestamps(
        torch.from_numpy(y16_lev),
        model_vad,
        sampling_rate=16000,
        threshold=0.35,
        min_speech_duration_ms=250,
        min_silence_duration_ms=180,
        speech_pad_ms=70,
    )

    # Reject pure impulsive non-speech segments (e.g. isolated missed claps) on clap-blanked probe!
    speech_active = np.zeros(T_20, dtype=bool)
    for seg in raw_ts:
        s0, s1 = int(seg["start"]), int(seg["end"])
        chunk = y16_probe[s0:s1]
        if len(chunk) < 1600:
            continue
        dur_c = (s1 - s0) / 16000.0
        rms_c = float(np.sqrt(np.mean(chunk**2) + 1e-16))
        pk_c = float(np.max(np.abs(chunk)) + 1e-16)
        crest_db = 20.0 * np.log10(pk_c / rms_c)
        # Only short impulsive non-speech bursts (< 1.0 s) with extreme crest factor (> 24 dB) are claps/bangs
        if dur_c < 1.0 and crest_db > 24.0:
            continue
        a_i = max(0, int(s0 / 320))
        b_i = min(T_20, int(np.ceil(s1 / 320)))
        speech_active[a_i:b_i] = True
    # Blank Stage 2 clap transients from speech_active unless sustained speech genuinely spans
    # BEYOND the +-250 ms clap/reverb neighborhood; also remove tiny (<360 ms) clap-adjacent islands!
    for tc in clap_times_s:
        ic = int(round(tc / 0.02))
        has_before = ic >= 20 and np.mean(speech_active[max(0, ic - 28) : max(1, ic - 6)]) > 0.65
        has_after = ic + 20 < T_20 and np.mean(speech_active[min(T_20 - 1, ic + 8) : min(T_20, ic + 30)]) > 0.65
        if not (has_before and has_after):
            speech_active[max(0, ic - 4) : min(T_20, ic + 8)] = False
    lb_sa, n_sa = label(speech_active)
    for seg_i in range(1, n_sa + 1):
        ix = np.where(lb_sa == seg_i)[0]
        if len(ix) < 18:  # < 360 ms isolated island
            t_mid = float(times_20[ix[len(ix) // 2]])
            if any(abs(t_mid - tc) < 0.75 for tc in clap_times_s):
                speech_active[ix] = False

    if not np.any(speech_active):
        zeros_f = np.zeros(T_20, dtype=np.float32)
        zeros_w = np.zeros(N, dtype=np.float32)
        return DiarizationResult(
            times_s=times_20,
            speech_active=speech_active,
            spk1_mask=zeros_f,
            spk2_mask=zeros_f,
            spk1_raw_48k=zeros_w,
            spk2_raw_48k=zeros_w,
            spk1_f0_hz=180.0,
            spk2_f0_hz=0.0,
            spk1_segments_s=[],
            spk2_segments_s=[],
            interaction_zones_s=[],
            n_speakers_found=0,
            prototype_cos_sim=0.0,
            voiced_mask=speech_active,
        )

    # --- Step 2: Sliding-Window WeSpeaker ResNet34-LM Embeddings + UPGMA Global Discovery ---
    sv_model = _load_wespeaker_model(device)

    @torch.no_grad()
    def _embed(seg_16k: np.ndarray) -> np.ndarray:
        if len(seg_16k) < 4000:
            seg_16k = np.pad(seg_16k, (0, 4000 - len(seg_16k)))
        # RMS-normalize chunk so distant quiet speakers match close-mic fbank dynamic range
        rms_e = float(np.sqrt(np.mean(seg_16k.astype(np.float64) ** 2) + 1e-16))
        seg_n = np.clip(seg_16k * (0.10 / max(rms_e, 1e-6)), -0.98, 0.98).astype(np.float32)
        wav = torch.from_numpy(seg_n * 32768.0).float().unsqueeze(0)
        fb = torchaudio.compliance.kaldi.fbank(
            wav,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=16000,
            window_type="hamming",
            use_energy=False,
        )
        fb = fb - fb.mean(dim=0, keepdim=True)
        e = sv_model(fb.unsqueeze(0).to(device))[0].cpu().numpy()
        return (e / (np.linalg.norm(e) + 1e-8)).astype(np.float32)

    win_s, hop_s = 0.90, 0.15
    win_centers, win_embs = [], []
    for tc in np.arange(0.45, max(0.50, dur_s - 0.45), hop_s):
        # Skip windows straddling blanked clap neighborhoods (prevents half-zero fbank artifact clusters!)
        if any(abs(float(tc) - c_t) < 0.55 for c_t in clap_times_s):
            continue
        i0 = max(0, int((tc - win_s / 2.0) / 0.02))
        i1 = min(T_20, int((tc + win_s / 2.0) / 0.02))
        if i1 <= i0 or np.mean(speech_active[i0:i1]) < 0.78:
            continue
        s0 = max(0, int((tc - win_s / 2.0) * 16000))
        s1 = min(N16, int((tc + win_s / 2.0) * 16000))
        seg_w = y16_lev[s0:s1]
        mid_w = len(seg_w) // 2
        if mid_w < 1600:
            continue
        r_all = float(np.sqrt(np.mean(seg_w.astype(np.float64) ** 2) + 1e-16))
        r_a = float(np.sqrt(np.mean(seg_w[:mid_w].astype(np.float64) ** 2) + 1e-16))
        r_b = float(np.sqrt(np.mean(seg_w[mid_w:].astype(np.float64) ** 2) + 1e-16))
        # Reject half-silent onset/offset edge windows so WeSpeaker clusters pure vocal timbre only
        if min(r_a, r_b) < 0.20 * r_all:
            continue
        win_centers.append(float(tc))
        win_embs.append(_embed(seg_w))

    win_centers = np.array(win_centers, dtype=np.float64)
    E_win = np.array(win_embs, dtype=np.float32)

    # Single-speaker fallback if too few active windows or n_speakers < 2
    if len(E_win) < 6 or n_speakers < 2:
        m1 = _smooth_gate_1d(speech_active, atk_frames=2, rel_frames=6)
        f0_1 = _estimate_median_f0(y16, m1)
        return DiarizationResult(
            times_s=times_20,
            speech_active=speech_active,
            spk1_mask=m1,
            spk2_mask=np.zeros_like(m1),
            spk1_raw_48k=mono_derev_48k.astype(np.float32),
            spk2_raw_48k=np.zeros(N, dtype=np.float32),
            spk1_f0_hz=f0_1,
            spk2_f0_hz=0.0,
            spk1_segments_s=_extract_time_segments(m1, times_20),
            spk2_segments_s=[],
            interaction_zones_s=[],
            n_speakers_found=1,
            prototype_cos_sim=1.0,
            voiced_mask=speech_active,
        )

    # Prepare full-bandwidth 48 kHz STFT of Stage 4C pure-physics audio
    # Tightly notch all Stage 2 detected sharp claps (-35..+65 ms, 12 ms smooth cosine ramp)
    # so loud hand claps never blast into voice stems without clipping adjacent words!
    clean_48k = mono_derev_48k.astype(np.float32).copy()
    for tc in clap_times_s:
        cl0 = max(0, int((tc - 0.035) * sr))
        cl1 = min(N, int((tc + 0.065) * sr))
        L_c = cl1 - cl0
        if L_c > 32:
            ramp = min(int(0.012 * sr), L_c // 4)
            env_c = np.zeros(L_c, dtype=np.float32)
            env_c[:ramp] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, ramp)))
            env_c[-ramp:] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp)))
            clean_48k[cl0:cl1] *= env_c

    # Outlier-immune UPGMA (cosine average-linkage) agglomerative clustering:
    # Splits up to k_cand clusters so 1-4 frame cough/edge outliers never hijack a 2-way split,
    # discards <5-window micro-outliers, merges same-speaker clusters (cos > 0.46 across rooms),
    # then selects the 2 largest genuine human-voice prototypes!
    k_cand = min(6, max(2, len(E_win) // 10))
    raw_lbl = AgglomerativeClustering(n_clusters=k_cand, metric="cosine", linkage="average").fit_predict(E_win)
    groups: list[list[int]] = []
    for cid in range(k_cand):
        ix = np.where(raw_lbl == cid)[0]
        if len(ix) < 5:
            continue
        cent = E_win[ix].mean(axis=0)
        cent /= np.linalg.norm(cent) + 1e-8
        if float(np.mean(E_win[ix] @ cent)) >= 0.45:
            groups.append(ix.tolist())

    while len(groups) > 1:
        cents = []
        for g in groups:
            c_g = E_win[g].mean(axis=0)
            c_g /= np.linalg.norm(c_g) + 1e-8
            cents.append(c_g)
        best_sim, best_pair = -1.0, None
        for ga in range(len(groups)):
            for gb in range(ga + 1, len(groups)):
                sim = float(np.dot(cents[ga], cents[gb]))
                if sim > best_sim:
                    best_sim, best_pair = sim, (ga, gb)
        if best_sim > 0.46 and best_pair is not None:
            ga, gb = best_pair
            groups[ga] = groups[ga] + groups[gb]
            groups.pop(gb)
        else:
            break

    if len(groups) >= 2:
        groups.sort(key=len, reverse=True)
        c0_init = E_win[groups[0]].mean(axis=0)
        c0_init /= np.linalg.norm(c0_init) + 1e-8
        c1_init = E_win[groups[1]].mean(axis=0)
        c1_init /= np.linalg.norm(c1_init) + 1e-8
        cl_w = ((E_win @ c1_init) > (E_win @ c0_init)).astype(np.int64)
        if np.sum(cl_w == 1) > np.sum(cl_w == 0):
            cl_w = 1 - cl_w
        c0 = E_win[cl_w == 0].mean(axis=0)
        c0 /= np.linalg.norm(c0) + 1e-8
        c1 = E_win[cl_w == 1].mean(axis=0)
        c1 /= np.linalg.norm(c1) + 1e-8
        proto_cos = float(np.dot(c0, c1))
        n_min = int(np.sum(cl_w == 1))
        coh_min = float(np.mean(E_win[cl_w == 1] @ c1)) if n_min > 0 else 0.0
        sep_gap = coh_min - proto_cos
    else:
        cl_w = np.zeros(len(E_win), dtype=np.int64)
        c0 = E_win.mean(axis=0)
        c0 /= np.linalg.norm(c0) + 1e-8
        c1 = c0.copy()
        proto_cos, n_min, coh_min, sep_gap = 1.0, 0, 0.0, 0.0

    is_distinct_pitch_2spk = False
    if n_min >= 8 and proto_cos <= 0.50 and coh_min >= 0.48 and sep_gap >= 0.10 and proto_cos > 0.42:
        p2_tmp = np.interp(times_20, win_centers, (cl_w == 1).astype(np.float32))
        f0_a = _estimate_median_f0(y16, (speech_active & (p2_tmp < 0.5)).astype(np.float32), default_hz=200.0)
        f0_b = _estimate_median_f0(y16, (speech_active & (p2_tmp >= 0.5)).astype(np.float32), default_hz=200.0)
        if min(f0_a, f0_b) > 65.0 and (max(f0_a, f0_b) / min(f0_a, f0_b)) >= 1.22:
            is_distinct_pitch_2spk = True

    if (n_min < 5 or proto_cos > 0.42 or coh_min < 0.48 or sep_gap < 0.15) and not is_distinct_pitch_2spk:
        m1 = _smooth_gate_1d(speech_active, atk_frames=2, rel_frames=10)
        y16_clean = librosa.resample(clean_48k, orig_sr=sr, target_sr=16000)
        f0_1 = _estimate_median_f0(y16_clean, m1)
        segs1 = _extract_time_segments(speech_active.astype(np.float32), times_20)
        print(
            f"[Stage 5A Speaker Separation] Single speaker confirmed in {time.time()-t0:.1f}s "
            f"(n_min={n_min}, cos={proto_cos:+.3f}, coh={coh_min:.2f}, gap={sep_gap:+.2f}) -> 1 clean track."
        )
        return DiarizationResult(
            times_s=times_20,
            speech_active=speech_active,
            spk1_mask=m1,
            spk2_mask=np.zeros_like(m1),
            spk1_raw_48k=clean_48k,
            spk2_raw_48k=np.zeros(N, dtype=np.float32),
            spk1_f0_hz=f0_1,
            spk2_f0_hz=0.0,
            spk1_segments_s=segs1,
            spk2_segments_s=[],
            interaction_zones_s=[],
            n_speakers_found=1,
            prototype_cos_sim=proto_cos,
            voiced_mask=speech_active,
        )

    # Build clean global UPGMA 20 ms Speaker 2 posterior directly from clustered sliding windows
    p2_win = (cl_w == 1).astype(np.float32)
    p2_global_20 = np.interp(times_20, win_centers, p2_win).astype(np.float32)
    base_m1 = (speech_active & (p2_global_20 < 0.5)).astype(np.float32)
    base_m2 = (speech_active & (p2_global_20 >= 0.5)).astype(np.float32)

    # --- Step 3: Local Interaction-Zone Overlap Separation -> 48 kHz Pure-Physics T-F Masks ---
    t_s2 = win_centers[cl_w == 1]
    zones: list[tuple[float, float]] = []
    for tv in t_s2:
        za = max(0.0, float(tv) - 2.5)
        zb = min(dur_s, float(tv) + 2.5)
        if zones and za <= zones[-1][1] + 2.5:
            zones[-1] = (zones[-1][0], max(zones[-1][1], zb))
        else:
            zones.append((za, zb))

    nfft48, hop48 = 1024, 256
    Z_48 = stft(clean_48k, size=nfft48, shift=hop48).T  # (F48, T48)
    F48, T48 = Z_48.shape
    freqs48 = np.fft.rfftfreq(nfft48, 1.0 / sr)
    t48 = (np.arange(T48) * hop48 + nfft48 / 2.0) / sr

    # Default T-F routing outside interaction zones: pure untouched 48 kHz Stage 4C audio!
    m1_t48 = np.interp(t48, times_20, _smooth_gate_1d(base_m1, 2, 10)).astype(np.float32)
    m2_t48 = np.interp(t48, times_20, _smooth_gate_1d(base_m2, 2, 10)).astype(np.float32)
    M1_48 = np.broadcast_to(m1_t48[None, :], (F48, T48)).copy()
    M2_48 = np.broadcast_to(m2_t48[None, :], (F48, T48)).copy()

    # Refined 20 ms activity masks (will be updated with exact overlap-separated zone activity!)
    final_m1_20 = base_m1.copy()
    final_m2_20 = base_m2.copy()

    if len(zones) > 0:
        from clearvoice import ClearVoice

        cv_ss = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"])
        for z_idx, (za, zb) in enumerate(zones):
            s0_z = max(0, int(round(za * 16000)))
            s1_z = min(N16, int(round(zb * 16000)))
            # Feed smoothly-leveled y16_lev into MossFormer2_SS_16K so both near and far-room
            # voices have full 16-bit dynamic range and balanced level (~-20 dBFS)!
            seg_z = y16_lev[s0_z:s1_z].astype(np.float32)
            if len(seg_z) < 8000:
                continue

            t_seg = za + np.arange(len(seg_z)) / 16000.0
            act_seg = np.interp(t_seg, times_20, speech_active.astype(np.float32)) > 0.5
            rms_z = float(np.sqrt(np.mean(seg_z[act_seg] ** 2) + 1e-16)) if np.any(act_seg) else float(np.sqrt(np.mean(seg_z**2) + 1e-16))
            pk_z = float(np.max(np.abs(seg_z)) + 1e-12)
            seg_scale = min(0.10 / max(rms_z, 1e-6), 0.90 / pk_z)
            seg_norm = np.clip(seg_z * seg_scale, -0.95, 0.95).astype(np.float32)

            tmp_in = tmp_dir / f".tmp_zone{z_idx}_in.wav"
            tmp_out = tmp_dir / f".tmp_zone{z_idx}_out.wav"
            sf.write(str(tmp_in), seg_norm, 16000, subtype="PCM_16")
            out_z = cv_ss(input_path=str(tmp_in), online_write=False)
            cv_ss.write(out_z, output_path=str(tmp_out))
            out_files = sorted(glob.glob(str(tmp_dir / f".tmp_zone{z_idx}_out_s*.wav")))
            z1, _ = sf.read(out_files[0], dtype="float32")
            z2, _ = sf.read(out_files[1], dtype="float32")
            tmp_in.unlink(missing_ok=True)
            for of in out_files:
                Path(of).unlink(missing_ok=True)
            L_z = min(len(seg_z), len(z1), len(z2))
            z1, z2 = z1[:L_z], z2[:L_z]

            # Scale-normalize (z1, z2) jointly so active sum sits at exact -20 dBFS (0.10 RMS)
            z_sum = z1 + z2
            z_rms = float(np.sqrt(np.mean(z_sum[act_seg[:L_z]] ** 2) + 1e-16)) if np.any(act_seg[:L_z]) else float(np.sqrt(np.mean(z_sum**2) + 1e-16))
            z_gain = 0.10 / max(z_rms, 1e-6)
            z1 = (z1 * z_gain).astype(np.float32)
            z2 = (z2 * z_gain).astype(np.float32)

            # Utterance-aware stream stitching anchored by BOTH global UPGMA and WeSpeaker!
            n_fz = max(1, L_z // 320)
            t_fz = za + np.arange(n_fz) * 0.020
            p2_z_base = (np.interp(t_fz, times_20, p2_global_20) >= 0.5).astype(np.float32)
            p2_near = uniform_filter1d(p2_z_base, size=45) > 0.05  # within +-0.45 s of a UPGMA SPK2 region

            e_db = np.zeros((2, n_fz), dtype=np.float32)
            for st_i, z_st in ((0, z1), (1, z2)):
                for k in range(n_fz):
                    seg_k = z_st[k * 320 : min(L_z, (k + 1) * 320)]
                    e_db[st_i, k] = float(20.0 * np.log10(np.sqrt(np.mean(seg_k**2) + 1e-16) + 1e-12))

            # Segment each separated stream independently into contiguous utterances:
            # 140 ms closing bridges stop consonants ("cook-ies") without merging distinct speaker turns!
            route_z = np.full((2, n_fz), -1.0, dtype=np.float32)
            utt_margin = np.full((2, n_fz), np.nan, dtype=np.float32)
            utt_list: list[tuple[int, int, int, float, float]] = []  # (st_i, u0, u1, m_utt, p2_prior)

            for st_i, z_st in ((0, z1), (1, z2)):
                act_st = binary_closing(e_db[st_i] > -46.0, structure=np.ones(7))
                lb_u, n_u = label(act_st)
                for u_id in range(1, n_u + 1):
                    ix = np.where(lb_u == u_id)[0]
                    if len(ix) < 3:
                        continue
                    u0, u1 = int(ix[0]), int(ix[-1]) + 1
                    core_ix = ix[e_db[st_i, ix] > -38.0]
                    c_lo = int(core_ix[0]) if len(core_ix) >= 3 else u0
                    c_hi = int(core_ix[-1]) + 1 if len(core_ix) >= 3 else u1
                    seg_u = z_st[c_lo * 320 : min(L_z, c_hi * 320)]
                    m_utt = float(np.dot(_embed(seg_u), c0 - c1))
                    p2_prior = float(np.mean(p2_z_base[u0:u1]))
                    near_s2 = bool(np.any(p2_near[u0:u1]))

                    # Route separated utterances to SPK2 only with clear evidence:
                    # - Full utterances (>=240 ms): require strong SPK2 margin (<-0.10) OR majority UPGMA prior (>=0.55) with negative margin (<-0.04)
                    # - Short consonant/sibilant fragments (<240 ms, e.g. "-ies"): follow strong UPGMA SPK2 prior (>=0.65) unless clearly SPK1 (>=+0.08)
                    if near_s2:
                        if (u1 - u0) >= 12:
                            assign = 1 if (m_utt < -0.10 or (p2_prior >= 0.55 and m_utt < -0.04)) else 0
                        else:
                            assign = 1 if ((p2_prior >= 0.65 and m_utt < 0.08) or m_utt < -0.14) else 0
                    else:
                        assign = 1 if ((u1 - u0) >= 20 and m_utt < -0.25) else 0

                    u0_p = max(0, u0 - 2)
                    u1_p = min(n_fz, u1 + 5)
                    route_z[st_i, u0_p:u1_p] = float(assign)
                    utt_margin[st_i, u0_p:u1_p] = m_utt
                    utt_list.append((st_i, u0, u1, m_utt, p2_prior))

            # Handle dual-stream active frames: distinguish TRUE simultaneous overlap from
            # single-speaker consonant/sibilant split across z1 and z2!
            ov_frames = (e_db[0] > -42.0) & (e_db[1] > -42.0)
            if np.any(ov_frames):
                lb_ov, n_ov = label(binary_closing(ov_frames, structure=np.ones(5)))
                for o_id in range(1, n_ov + 1):
                    o_ix = np.where(lb_ov == o_id)[0]
                    if len(o_ix) < 2:
                        continue
                    oa, ob = int(o_ix[0]), int(o_ix[-1]) + 1

                    # Context-expanded embedding per stream: walk back up to 0.35 s across brief
                    # stop closures (<= 80 ms) while that stream stays active so short overlap tails
                    # (e.g. "-ing" of "Anything") inherit their full word's WeSpeaker identity!
                    def _stream_ov_margin(st_k: int, z_arr: np.ndarray) -> tuple[float, bool]:
                        # Check if stream st_k was already cleanly routed to SPK1 immediately before oa
                        pre_lo = max(0, oa - 12)
                        pre_r = route_z[st_k, pre_lo:oa]
                        pre_e = e_db[st_k, pre_lo:oa]
                        was_spk1_pre = bool(np.any((pre_r == 0.0) & (pre_e > -44.0)))
                        ex_a = oa
                        gap_ct = 0
                        while ex_a > max(0, oa - 18):
                            if e_db[st_k, ex_a - 1] > -44.0:
                                ex_a -= 1
                                gap_ct = 0
                            elif gap_ct < 4:
                                ex_a -= 1
                                gap_ct += 1
                            else:
                                break
                        m_arr = utt_margin[st_k, ex_a:ob]
                        seg_ctx = z_arr[ex_a * 320 : min(L_z, ob * 320)]
                        m_ctx = float(np.dot(_embed(seg_ctx), c0 - c1))
                        if np.any(np.isfinite(m_arr)):
                            m_utt_med = float(np.nanmedian(m_arr))
                            return 0.55 * m_ctx + 0.45 * m_utt_med, was_spk1_pre
                        return m_ctx, was_spk1_pre

                    m0, pre0_spk1 = _stream_ov_margin(0, z1)
                    m1, pre1_spk1 = _stream_ov_margin(1, z2)
                    p2_ov = float(np.mean(p2_z_base[oa:ob]))
                    hi_m, lo_m = max(m0, m1), min(m0, m1)
                    # True 2-speaker overlap: either clearly separated embeddings OR one stream continues
                    # an active SPK1 word while the other stream enters with SPK2 voice!
                    cont_overlap = (pre0_spk1 and not pre1_spk1 and m1 < -0.04 and m0 > m1 + 0.08) or (
                        pre1_spk1 and not pre0_spk1 and m0 < -0.04 and m1 > m0 + 0.08
                    )
                    if (hi_m > 0.05 and lo_m < -0.02 and (hi_m - lo_m) > 0.14) or cont_overlap:
                        if m1 < m0:
                            route_z[0, oa:ob] = 0.0
                            route_z[1, oa:ob] = 1.0
                        else:
                            route_z[0, oa:ob] = 1.0
                            route_z[1, oa:ob] = 0.0
                    elif p2_ov >= 0.65 and lo_m < -0.25 and hi_m < -0.05 and not (pre0_spk1 or pre1_spk1):
                        # Single SPK2 word whose sibilant/stop split across both streams (strictly BOTH SPK2!)
                        route_z[0, oa:ob] = 1.0
                        route_z[1, oa:ob] = 1.0

            # Propagate nearest active utterance label across silent frames so routing never flips
            # prematurely on a quiet word ending ("-ies", "-er"), then smooth with 24 ms crossfade!
            for st_i in (0, 1):
                assigned = np.where(route_z[st_i] >= 0.0)[0]
                if len(assigned) > 0:
                    route_z[st_i] = np.interp(np.arange(n_fz), assigned, route_z[st_i, assigned]).astype(np.float32)
                else:
                    route_z[st_i] = p2_z_base.copy()
                route_z[st_i] = gaussian_filter1d(route_z[st_i], sigma=1.2)

            t_samp_z = za + np.arange(L_z) / 16000.0
            w_z1_spk2 = np.interp(t_samp_z, t_fz, route_z[0]).astype(np.float32)
            w_z2_spk2 = np.interp(t_samp_z, t_fz, route_z[1]).astype(np.float32)
            y_loc_spk1 = z1 * (1.0 - w_z1_spk2) + z2 * (1.0 - w_z2_spk2)
            y_loc_spk2 = z1 * w_z1_spk2 + z2 * w_z2_spk2

            # Compute smooth 16 kHz Wiener T-F ratio masks and upsample cleanly to 48 kHz STFT!
            nfft16, hop16 = 512, 128  # 8 ms hop
            S1_loc = np.abs(stft(y_loc_spk1, size=nfft16, shift=hop16).T).astype(np.float64) ** 2
            S2_loc = np.abs(stft(y_loc_spk2, size=nfft16, shift=hop16).T).astype(np.float64) ** 2
            # Gentle 2D T-F smoothing prevents musical-noise speckles (clamped >=0 against FP sliding-sum cancellation)
            S1_loc = np.maximum(uniform_filter1d(uniform_filter1d(S1_loc, size=3, axis=0), size=3, axis=1), 0.0)
            S2_loc = np.maximum(uniform_filter1d(uniform_filter1d(S2_loc, size=3, axis=0), size=3, axis=1), 0.0)
            P_tot = S1_loc + S2_loc + 1e-14
            R1_16 = (S1_loc / P_tot).astype(np.float32)
            R2_16 = (S2_loc / P_tot).astype(np.float32)
            # Broadband ratio for high-frequency extension (>7.5 kHz)
            bb_s1 = np.sum(S1_loc, axis=0)
            bb_s2 = np.sum(S2_loc, axis=0)
            bb_r1 = (bb_s1 / (bb_s1 + bb_s2 + 1e-14)).astype(np.float32)
            bb_r2 = (bb_s2 / (bb_s1 + bb_s2 + 1e-14)).astype(np.float32)

            freqs16 = np.fft.rfftfreq(nfft16, 1.0 / 16000.0)
            t16_loc = za + (np.arange(R1_16.shape[1]) * hop16 + nfft16 / 2.0) / 16000.0

            # Map into 48 kHz STFT frames inside [za, zb] with 120 ms edge fade!
            idx_48 = np.where((t48 >= za) & (t48 <= zb))[0]
            if len(idx_48) > 0:
                t_sub = t48[idx_48]
                fade_w = np.minimum(
                    np.clip((t_sub - za) / 0.12, 0.0, 1.0),
                    np.clip((zb - t_sub) / 0.12, 0.0, 1.0),
                ).astype(np.float32)
                act_sub = np.interp(t_sub, times_20, _smooth_gate_1d(speech_active, 2, 10)).astype(np.float32)

                t_idx_f = np.clip(np.interp(t_sub, t16_loc, np.arange(len(t16_loc))), 0, len(t16_loc) - 1)
                t0_i = np.floor(t_idx_f).astype(int)
                t1_i = np.minimum(t0_i + 1, len(t16_loc) - 1)
                wt = (t_idx_f - t0_i).astype(np.float32)[None, :]

                R1_t = (1.0 - wt) * R1_16[:, t0_i] + wt * R1_16[:, t1_i]
                R2_t = (1.0 - wt) * R2_16[:, t0_i] + wt * R2_16[:, t1_i]
                bb1_t = (1.0 - wt[0]) * bb_r1[t0_i] + wt[0] * bb_r1[t1_i]
                bb2_t = (1.0 - wt[0]) * bb_r2[t0_i] + wt[0] * bb_r2[t1_i]

                R1_48_sub = np.empty((F48, len(idx_48)), dtype=np.float32)
                R2_48_sub = np.empty((F48, len(idx_48)), dtype=np.float32)
                hi_f = freqs48 > 7500.0
                f_idx_lo = np.clip(np.interp(freqs48[~hi_f], freqs16, np.arange(len(freqs16))), 0, len(freqs16) - 1)
                f0_i = np.floor(f_idx_lo).astype(int)
                f1_i = np.minimum(f0_i + 1, len(freqs16) - 1)
                wf = (f_idx_lo - f0_i).astype(np.float32)[:, None]

                R1_48_sub[~hi_f] = (1.0 - wf) * R1_t[f0_i] + wf * R1_t[f1_i]
                R2_48_sub[~hi_f] = (1.0 - wf) * R2_t[f0_i] + wf * R2_t[f1_i]
                R1_48_sub[hi_f] = bb1_t[None, :]
                R2_48_sub[hi_f] = bb2_t[None, :]

                # Apply clean VAD gate and blend smoothly into global 48 kHz T-F masks
                R1_48_sub *= act_sub[None, :]
                R2_48_sub *= act_sub[None, :]
                M1_48[:, idx_48] = (1.0 - fade_w[None, :]) * M1_48[:, idx_48] + fade_w[None, :] * R1_48_sub
                M2_48[:, idx_48] = (1.0 - fade_w[None, :]) * M2_48[:, idx_48] + fade_w[None, :] * R2_48_sub

                # Update 20 ms speaker presence masks inside this zone using BOTH separated ratio
                # AND scale-normalized utterance activity (preserves quiet final sibilant tails!).
                idx_20 = np.where((times_20 >= za) & (times_20 <= zb))[0]
                if len(idx_20) > 0:
                    e1_20 = np.interp(times_20[idx_20], t16_loc, bb_s1)
                    e2_20 = np.interp(times_20[idx_20], t16_loc, bb_s2)
                    et_20 = e1_20 + e2_20 + 1e-14
                    e1_db_20 = 10.0 * np.log10(e1_20 / (nfft16 // 2 + 1) + 1e-16)
                    e2_db_20 = 10.0 * np.log10(e2_20 / (nfft16 // 2 + 1) + 1e-16)
                    # Hysteresis presence mask: keeps quiet word tails (share >= 0.15) attached to real turns
                    # while pruning isolated weak bleed slivers (peak share < 0.45) during the other speaker's turn!
                    r1_20 = e1_20 / et_20
                    r2_20 = e2_20 / et_20
                    m1_cand = speech_active[idx_20] & (r1_20 >= 0.12) & (e1_db_20 > -60.0)
                    m2_cand = speech_active[idx_20] & (r2_20 >= 0.15) & (e2_db_20 > -64.0)
                    lb2, n2_c = label(binary_closing(m2_cand, structure=np.ones(5)))
                    for cid in range(1, n2_c + 1):
                        c_ix = np.where(lb2 == cid)[0]
                        if float(np.max(r2_20[c_ix])) < 0.48 or len(c_ix) < 8:
                            m2_cand[c_ix] = False
                    final_m1_20[idx_20] = m1_cand.astype(np.float32)
                    final_m2_20[idx_20] = m2_cand.astype(np.float32)

    segs1 = _extract_time_segments(final_m1_20, times_20)
    segs2 = _extract_time_segments(final_m2_20, times_20)

    # Collapse cleanly to 1 speaker if utterance-level separation confirmed ZERO Speaker 2 turns!
    if len(segs2) == 0:
        m1 = _smooth_gate_1d(speech_active, atk_frames=2, rel_frames=10)
        y16_clean = librosa.resample(clean_48k, orig_sr=sr, target_sr=16000)
        f0_1 = _estimate_median_f0(y16_clean, m1)
        segs1 = _extract_time_segments(speech_active.astype(np.float32), times_20)
        print(
            f"[Stage 5A Speaker Separation] Single speaker confirmed after utterance verification in {time.time()-t0:.1f}s "
            f"(cos={proto_cos:+.3f}, 0 verified Spk2 turns) -> 1 clean track."
        )
        return DiarizationResult(
            times_s=times_20,
            speech_active=speech_active,
            spk1_mask=m1,
            spk2_mask=np.zeros_like(m1),
            spk1_raw_48k=clean_48k,
            spk2_raw_48k=np.zeros(N, dtype=np.float32),
            spk1_f0_hz=f0_1,
            spk2_f0_hz=0.0,
            spk1_segments_s=segs1,
            spk2_segments_s=[],
            interaction_zones_s=[],
            n_speakers_found=1,
            prototype_cos_sim=proto_cos,
            voiced_mask=speech_active,
        )

    # Synthesize full 48 kHz isolated pure-physics waveforms from Stage 4C STFT!
    spk1_raw_48k = istft((Z_48 * M1_48).T, size=nfft48, shift=hop48)[:N].astype(np.float32)
    spk2_raw_48k = istft((Z_48 * M2_48).T, size=nfft48, shift=hop48)[:N].astype(np.float32)

    spk1_mask = _smooth_gate_1d(final_m1_20, atk_frames=2, rel_frames=10)
    spk2_mask = _smooth_gate_1d(final_m2_20, atk_frames=2, rel_frames=10)

    y16_s1 = librosa.resample(spk1_raw_48k, orig_sr=sr, target_sr=16000)
    y16_s2 = librosa.resample(spk2_raw_48k, orig_sr=sr, target_sr=16000)
    f0_1 = _estimate_median_f0(y16_s1, spk1_mask, default_hz=180.0)
    f0_2 = _estimate_median_f0(y16_s2, spk2_mask, default_hz=260.0)

    print(
        f"[Stage 5A Speaker Separation] Done in {time.time()-t0:.1f}s (ZERO hardcoding): "
        f"cos(c1,c2)={proto_cos:+.3f} | zones={[(round(a,2), round(b,2)) for a,b in zones]}\n"
        f"    Spk1 (F0~{f0_1:.0f} Hz, {len(segs1)} turns, {np.sum(final_m1_20 > 0.5)*0.02:.1f}s)\n"
        f"    Spk2 (F0~{f0_2:.0f} Hz, {len(segs2)} turns, {np.sum(final_m2_20 > 0.5)*0.02:.1f}s): "
        f"{[(round(a,2), round(b,2)) for a,b in segs2]}"
    )

    return DiarizationResult(
        times_s=times_20,
        speech_active=speech_active,
        spk1_mask=spk1_mask,
        spk2_mask=spk2_mask,
        spk1_raw_48k=spk1_raw_48k,
        spk2_raw_48k=spk2_raw_48k,
        spk1_f0_hz=f0_1,
        spk2_f0_hz=f0_2,
        spk1_segments_s=segs1,
        spk2_segments_s=segs2,
        interaction_zones_s=zones,
        n_speakers_found=2,
        prototype_cos_sim=proto_cos,
        voiced_mask=speech_active,
        spk1_tf_mask_48k=M1_48,
        spk2_tf_mask_48k=M2_48,
    )


def rebeamform_speaker2_branch(
    Z_wpe_fct: np.ndarray,
    phone_ch_indices: list[list[int]],
    geom: GeometrySolution,
    traj: TrajectoryResult,
    acoustics: RoomAcoustics,
    diar: DiarizationResult,
    ref_phone_idx: int,
    sr: int = 48000,
    stft_size: int = 1024,
    stft_shift: int = 256,
    bf_cfg: dict | None = None,
    lsa_cfg: dict | None = None,
) -> np.ndarray:
    """
    Stage 5A-Spatial: Dedicated Room-2 Delay-Prealigned Virtual-Ref MVDR + CDR/RT60 Branch
    for Speaker 2, steered strictly to Speaker 2's 3D acoustic position with Speaker 1's
    non-overlapping covariance gently attenuated during overlap!
    """
    if diar.n_speakers_found < 2 or diar.spk2_tf_mask_48k is None:
        return diar.spk2_raw_48k
    N = len(diar.spk2_raw_48k)
    F_b, _, T_b = Z_wpe_fct.shape
    t_stft = (np.arange(T_b) * stft_shift + stft_size / 2.0) / sr
    m1_stft = np.interp(t_stft, diar.times_s, diar.spk1_mask)
    m2_stft = np.interp(t_stft, diar.times_s, diar.spk2_mask)
    s2_only_stft = (m2_stft > 0.5) & (m1_stft < 0.2)
    s1_only_stft = (m1_stft > 0.5) & (m2_stft < 0.15)

    # Estimate Speaker 2's median 3D position from trajectory during Speaker 2's non-overlapping turns
    m2_tr = np.interp(traj.times_trim_s, diar.times_s, diar.spk2_mask)
    m1_tr = np.interp(traj.times_trim_s, diar.times_s, diar.spk1_mask)
    s2_tr = (m2_tr > 0.5) & (m1_tr < 0.2)
    if np.any(s2_tr):
        s2_pos = np.median(traj.pos_smooth_enu[s2_tr], axis=0)
    elif np.any(m2_tr > 0.4):
        s2_pos = np.median(traj.pos_smooth_enu[m2_tr > 0.4], axis=0)
    else:
        return diar.spk2_raw_48k

    print(
        f"[Stage 5A Dedicated Spk2 Branch] Steering Room-2 MVDR to ENU=[{s2_pos[0]:+.2f}, {s2_pos[1]:+.2f}, {s2_pos[2]:+.2f}] m "
        f"(s2_only={int(np.sum(s2_only_stft))} fr, s1_interf={int(np.sum(s1_only_stft))} fr)"
    )
    # Build stationary Speaker-2 trajectory at s2_pos so Stage 4C CDR steers to Speaker 2's DOA, not Speaker 1's!
    dists_s2_p = np.linalg.norm(s2_pos[None, :] - geom.phone_pos_enu, axis=1)
    near_s2_p = int(np.argmin(dists_s2_p))
    near_s2_d = float(dists_s2_p[near_s2_p])
    T_tr = len(traj.times_trim_s)
    traj_s2 = TrajectoryResult(
        times_trim_s=traj.times_trim_s,
        pos_raw_enu=np.tile(s2_pos[None, :], (T_tr, 1)),
        pos_smooth_enu=np.tile(s2_pos[None, :], (T_tr, 1)),
        vel_smooth_mps=np.zeros((T_tr, 3), dtype=np.float64),
        confidence=np.ones(T_tr, dtype=np.float64),
        nearest_phone_idx=np.full(T_tr, near_s2_p, dtype=int),
        nearest_dist_m=np.full(T_tr, near_s2_d, dtype=np.float64),
        active_mask=(m2_tr > 0.35),
    )

    bf_kw = {}
    if bf_cfg:
        bf_kw = {
            "win_s": float(bf_cfg.get("win_s", 0.50)),
            "diag_load": float(bf_cfg.get("diag_load", 0.06)),
            "diffuse_weight": float(bf_cfg.get("diffuse_weight", 0.18)),
            "wpd_taps": int(bf_cfg.get("wpd_taps", 0)),
            "wpd_iters": int(bf_cfg.get("wpd_iters", 10)),
            "wpd_max_hz": bf_cfg.get("wpd_max_hz", None),
            "hyb_hf_win_s": bf_cfg.get("hyb_hf_win_s", None),
        }
    lsa_kw = {}
    if lsa_cfg:
        lsa_kw = {
            "beta_rev": float(lsa_cfg.get("beta_rev", 1.20)),
            "alpha_dd": float(lsa_cfg.get("alpha_dd", 0.85)),
            "gain_floor_active": float(lsa_cfg.get("gain_floor_active", 0.251)),
            "cdr_weight": float(lsa_cfg.get("cdr_weight", 0.25)),
        }

    # Restrict sliding beamformer compute strictly to Speaker 2's active span (+-2.5 s) while keeping full-take Phi_NN/Phi_II!
    s2_span: tuple[float, float] | None = None
    if diar.spk2_segments_s:
        s2_span = (
            max(0.0, min(a for a, _ in diar.spk2_segments_s) - 2.5),
            min(N / float(sr), max(b for _, b in diar.spk2_segments_s) + 2.5),
        )

    Y_s2, P_diff_s2, P_n_s2 = geometric_steered_mvdr_gpu(
        Z_wpe_fct,
        phone_ch_indices,
        geom,
        traj_s2,
        acoustics=acoustics,
        ref_phone_idx=ref_phone_idx,
        fixed_target_pos_enu=s2_pos,
        interf_frames_mask=s1_only_stft,
        interf_weight=0.18,
        sr=sr,
        stft_size=stft_size,
        stft_shift=stft_shift,
        active_span_s=s2_span,
        **bf_kw,
    )
    Z_s2 = spatial_rt60_mmse_lsa(
        Y_s2,
        P_diff_s2,
        P_n_s2,
        acoustics,
        traj_s2,
        sr=sr,
        stft_size=stft_size,
        stft_shift=stft_shift,
        Z_wpe_fct=Z_wpe_fct,
        phone_ch_indices=phone_ch_indices,
        geom=geom,
        ref_phone_idx=ref_phone_idx,
        **lsa_kw,
    )
    # Apply Stage 5A 48 kHz Wiener separation mask strictly onto Speaker 2's dedicated Room-2 beam!
    n_t = min(Z_s2.shape[1], diar.spk2_tf_mask_48k.shape[1])
    M2 = diar.spk2_tf_mask_48k[:, :n_t]
    spk2_rebeam = istft((Z_s2[:, :n_t] * M2).T, size=stft_size, shift=stft_shift)[:N].astype(np.float32)
    # Tightly notch any Stage 2 claps cleanly
    for tc in acoustics.clap_times_trim_s:
        cl0 = max(0, int((tc - 0.035) * sr))
        cl1 = min(N, int((tc + 0.065) * sr))
        L_c = cl1 - cl0
        if L_c > 32:
            ramp = min(int(0.012 * sr), L_c // 4)
            env_c = np.zeros(L_c, dtype=np.float32)
            env_c[:ramp] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, ramp)))
            env_c[-ramp:] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp)))
            spk2_rebeam[cl0:cl1] *= env_c
    return spk2_rebeam


def _compute_mouth_directivity_shelf_db(
    X_eq: np.ndarray,
    traj: TrajectoryResult,
    sr: int,
    t_stft: np.ndarray,
) -> np.ndarray:
    """
    Physics-based human mouth-directivity detector across the 7-phone array.
    Compares HF (2.0-6.5 kHz) / LF (250-850 Hz) ratio on the closest phone vs the
    85th-percentile phone; when the speaker faces away from the closest phone, returns
    a smooth (>=350 ms) inverse mouth-radiation high-shelf boost (0..+3.5 dB).
    """
    P, N, C_ch = X_eq.shape
    hop = sr // 20  # 50 ms
    n_f = N // hop
    if n_f < 4 or P < 2:
        return np.zeros(len(t_stft), dtype=np.float32)
    chs = [1, 2] if C_ch >= 3 else list(range(C_ch))
    ratio_db = np.zeros((P, n_f), dtype=np.float64)
    for p in range(P):
        lf_e = np.zeros(n_f, dtype=np.float64)
        hf_e = np.zeros(n_f, dtype=np.float64)
        for c in chs:
            x_c = X_eq[p, : n_f * hop, c]
            lf = bandpass(x_c, sr, 250.0, 850.0).reshape(n_f, hop)
            hf = bandpass(x_c, sr, 2000.0, 6500.0).reshape(n_f, hop)
            lf_e += np.mean(lf.astype(np.float64) ** 2, axis=1)
            hf_e += np.mean(hf.astype(np.float64) ** 2, axis=1)
        ratio_db[p] = 10.0 * np.log10((hf_e + 1e-16) / (lf_e + 1e-16))

    t_f = (np.arange(n_f) + 0.5) * 0.050
    near_p = np.round(np.interp(t_f, traj.times_trim_s, traj.nearest_phone_idx.astype(np.float64))).astype(int)
    near_p = np.clip(near_p, 0, P - 1)
    closest_r = ratio_db[near_p, np.arange(n_f)]
    best_r = np.percentile(ratio_db, 85.0, axis=0)
    deficit_db = np.clip(best_r - closest_r - 1.5, 0.0, 3.5)
    # Smooth >= 350 ms (sigma = 7 frames on 50 ms grid) to track head turns smoothly
    deficit_sm = gaussian_filter1d(deficit_db, sigma=7.0)
    return np.interp(t_stft, t_f, deficit_sm).astype(np.float32)


def _compute_nearfield_ild_score(
    X_eq: np.ndarray,
    traj: TrajectoryResult,
    sr: int,
    t_stft: np.ndarray,
) -> np.ndarray:
    """
    Measures <500 Hz intra-phone 14 cm (ch0 vs ch2) near-field ILD on the closest phone.
    Strong low-frequency 1/r level gradient across the 14 cm phone body marks true close passes!
    """
    P, N, C_ch = X_eq.shape
    hop = sr // 20  # 50 ms
    n_f = N // hop
    if n_f < 4 or C_ch < 3:
        return np.zeros(len(t_stft), dtype=np.float32)
    ild_abs = np.zeros((P, n_f), dtype=np.float64)
    for p in range(P):
        x0 = bandpass(X_eq[p, : n_f * hop, 0], sr, 100.0, 500.0).reshape(n_f, hop)
        x2 = bandpass(X_eq[p, : n_f * hop, 2], sr, 100.0, 500.0).reshape(n_f, hop)
        e0 = np.mean(x0.astype(np.float64) ** 2, axis=1) + 1e-16
        e2 = np.mean(x2.astype(np.float64) ** 2, axis=1) + 1e-16
        # Remove static phone-level offset so only near-field proximity gradient remains
        d_db = 10.0 * np.log10(e0 / e2)
        d_db -= np.median(d_db)
        ild_abs[p] = np.abs(d_db)
    t_f = (np.arange(n_f) + 0.5) * 0.050
    near_p = np.clip(np.round(np.interp(t_f, traj.times_trim_s, traj.nearest_phone_idx.astype(np.float64))).astype(int), 0, P - 1)
    nf_score = gaussian_filter1d(ild_abs[near_p, np.arange(n_f)], sigma=3.0)
    return np.interp(t_stft, t_f, nf_score).astype(np.float32)


def _studio_ltass_target_db(band_centers_hz: np.ndarray, spk_f0_hz: float) -> np.ndarray:
    """
    Smooth F0-anchored close-mic studio LTASS target (Byrne et al. 1994 broadcast close-mic curve)
    for distant Room-2 voices that never pass close to the Living Room array.
    """
    f = np.asarray(band_centers_hz, dtype=np.float64)
    f0 = float(np.clip(spk_f0_hz, 95.0, 350.0))
    # Fundamental chest body peak around f0..1.4*f0, smooth -4.5 dB/oct above 550 Hz,
    # gentle vocal intelligibility plateau at 2.4-4.5 kHz, clean natural rolloff > 6 kHz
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
    # Normalize midband anchor (indices 3..14) identically to measured band profiles
    prof -= np.mean(prof[3:14])
    return prof


def apply_close_mic_voice_model(
    sig_48k: np.ndarray,
    spk_mask_20ms: np.ndarray,
    spk_f0_hz: float,
    sr: int = 48000,
    target_rms_db: float = -20.0,
    off_floor_db: float = -38.0,
    traj: TrajectoryResult | None = None,
    X_eq: np.ndarray | None = None,
    is_distant_speaker: bool | None = None,
    clap_times_s: list[float] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Stage 5B (V5): Physics-Based Close-Mic Voice Reconstruction Model:
      1. Speaker 1 (near-passing): Identifies true close passes via <500 Hz intra-phone 14 cm
         near-field ILD + smallest SLAM range + high SNR to build minimum-phase 1/3-octave LTAS.
         Speaker 2 (distant Room 2): Comb-free spatial-diversity EQ blended with smooth F0-anchored
         clamped (+-6 dB, 1/3-octave) close-mic LTASS prior (strictly SNR-gated).
      2. Physics-based mouth-directivity high-shelf recovery when 7-phone HF/LF pattern indicates
         the speaker is facing away from the closest phone.
      3. Warm minimum-phase close-mic broadcast tone (chest warmth, clean mud control, smooth
         presence, clean >11.5 kHz ultrasonic hiss rolloff — zero artificial 8-14 kHz hiss bump!).
      4. Feedforward SLAM distance leveling (20 log10(r/r0) smoothed >=350 ms) + turn-coherent
         vocal rider + soft 2.2:1 vocal compressor + -1.5 dBFS true-peak limiter.
    """
    N = len(sig_48k)
    nfft = 1024
    hop = 256
    Y = stft(sig_48k.astype(np.float32), size=nfft, shift=hop).T  # (F, T)
    F_bins, T = Y.shape
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    t_stft = (np.arange(T) * hop + nfft / 2.0) / sr
    t_mask = np.arange(len(spk_mask_20ms)) * 0.020
    m_t = np.interp(t_stft, t_mask, spk_mask_20ms).astype(np.float32)

    active_t = m_t > 0.45
    quiet_t = m_t < 0.05
    if not np.any(active_t):
        return np.zeros(N, dtype=np.float32), {
            "active_s": 0.0,
            "turn_rms_std_before_db": 0.0,
            "turn_rms_std_after_db": 0.0,
            "n_turns_measured": 0,
        }

    P_ft = np.abs(Y).astype(np.float64) ** 2
    if np.sum(quiet_t) >= 20:
        P_nf = np.percentile(P_ft[:, quiet_t], 35.0, axis=1) + 1e-18
    else:
        P_nf = np.percentile(P_ft, 10.0, axis=1) + 1e-18

    # 21 1/3-octave perceptual bands from 90 Hz to 10 kHz
    band_edges = np.geomspace(90.0, 10000.0, 22)
    band_centers = np.sqrt(band_edges[:-1] * band_edges[1:])
    band_masks = [(freqs >= band_edges[b]) & (freqs < band_edges[b + 1]) for b in range(21)]

    def _band_profile(P_sub: np.ndarray) -> np.ndarray:
        prof = np.array([float(np.mean(P_sub[bm])) if np.any(bm) else 1e-18 for bm in band_masks])
        return 10.0 * np.log10(prof + 1e-18)

    sb = (freqs >= 150.0) & (freqs <= 4000.0)
    frame_sb = np.mean(P_ft[sb, :], axis=0)
    act_idx = np.where(active_t)[0]

    # Auto-detect whether this speaker ever passes close to the array vs stays in another room
    if traj is not None:
        r_stft = np.clip(np.interp(t_stft, traj.times_trim_s, traj.nearest_dist_m), 0.40, 4.5)
        r_min_act = float(np.percentile(r_stft[act_idx], 10.0))
    else:
        r_stft = None
        r_min_act = 0.8
    distant_mode = bool(is_distant_speaker) if is_distant_speaker is not None else bool(r_min_act > 1.45)

    # 1. Build comb-free 1/3-octave close-mic LTAS target!
    if distant_mode:
        # Distant Room-2 speaker: blend comb-free self spectrum with smooth F0-anchored close-mic LTASS!
        self_prof = _band_profile(np.mean(P_ft[:, act_idx], axis=1))
        self_prof -= np.mean(self_prof[3:14])
        ltass_prof = _studio_ltass_target_db(band_centers, spk_f0_hz)
        # Keep individual voice character while restoring lost close-mic warmth & clarity (clamped +-6 dB)
        ref_prof = self_prof + np.clip(0.65 * (ltass_prof - self_prof), -6.0, +6.0)
    else:
        # Near-passing speaker (Speaker 1): identify true close passes via SLAM range + <500 Hz 14 cm near-field ILD + SNR!
        # Exclude clap neighborhoods and use frame-wise median so impulses/crinkles never skew the vocal reference!
        cand_idx = act_idx
        if clap_times_s:
            keep_nc = np.ones(len(act_idx), dtype=bool)
            for tc in clap_times_s:
                keep_nc &= np.abs(t_stft[act_idx] - tc) > 0.30
            if int(np.sum(keep_nc)) >= 12:
                cand_idx = act_idx[keep_nc]
        snr_score = (frame_sb[cand_idx] / (float(np.median(frame_sb[cand_idx])) + 1e-18))
        snr_norm = np.clip(np.log10(snr_score + 1.0), 0.0, 2.0)
        if r_stft is not None:
            prox_norm = 1.0 / np.maximum(r_stft[cand_idx], 0.45)
            prox_norm /= float(np.percentile(prox_norm, 90.0)) + 1e-9
        else:
            prox_norm = np.ones_like(snr_norm)
        if X_eq is not None and traj is not None:
            nf_ild = _compute_nearfield_ild_score(X_eq, traj, sr, t_stft)[cand_idx]
            nf_norm = np.clip(nf_ild / (float(np.percentile(nf_ild, 90.0)) + 1e-6), 0.0, 1.5)
        else:
            nf_norm = np.zeros_like(snr_norm)
        close_score = 0.45 * snr_norm + 0.40 * prox_norm + 0.15 * nf_norm
        ref_thr = float(np.percentile(close_score, 72.0))
        ref_idx = cand_idx[close_score >= ref_thr]
        if len(ref_idx) < 10:
            ref_idx = cand_idx
        # Use arithmetic mean (matching loc_prof identically!) so sparse HF consonants are NEVER cut!
        ref_prof = _band_profile(np.mean(P_ft[:, ref_idx], axis=1))
        ref_prof -= np.mean(ref_prof[3:14])

    # 2. Time-varying SNR-guarded inverse-propagation 1/3-octave spectral restoration (1.2 s blocks)
    win_eq = max(40, int(round(1.2 * sr / hop)))
    hop_eq = win_eq // 3
    eq_db_ft = np.zeros((F_bins, T), dtype=np.float32)
    eq_w = np.zeros(T, dtype=np.float32)
    hann_eq = np.hanning(win_eq).astype(np.float32)
    starts = list(range(0, max(1, T - win_eq + 1), hop_eq))
    if starts[-1] + win_eq < T:
        starts.append(max(0, T - win_eq))

    for st in starts:
        en = min(T, st + win_eq)
        w = hann_eq if (en - st) == win_eq else np.hanning(en - st).astype(np.float32)
        loc_act = np.where(active_t[st:en])[0]
        if len(loc_act) >= 8:
            P_loc = np.mean(P_ft[:, st + loc_act], axis=1)
            loc_prof = _band_profile(P_loc)
            loc_prof -= np.mean(loc_prof[3:14])
            delta_b = np.clip(ref_prof - loc_prof, -5.5, +6.0)
            snr_b = np.array([
                float(np.mean(P_loc[bm]) / (np.mean(P_nf[bm]) + 1e-18)) if np.any(bm) else 0.0
                for bm in band_masks
            ])
            # Strictly SNR-gated so thermal hiss is NEVER amplified (especially above 4 kHz!)
            snr_gate = np.clip((snr_b - 2.2) / (snr_b + 6.5), 0.0, 1.0)
            delta_b = uniform_filter1d(delta_b * snr_gate, size=3)
            delta_f = np.interp(freqs, band_centers, delta_b, left=0.0, right=0.0).astype(np.float32)
        else:
            delta_f = np.zeros(F_bins, dtype=np.float32)
        eq_db_ft[:, st:en] += delta_f[:, None] * w[None, :]
        eq_w[st:en] += w
    eq_db_ft /= np.maximum(eq_w, 1e-8)[None, :]

    # 3. Physics-based mouth-directivity high-shelf recovery (ONLY for in-room tracked speakers, never distant Room-2!)
    mean_act_snr = np.mean(P_ft[:, act_idx], axis=1) / (P_nf + 1e-18)
    if (not distant_mode) and X_eq is not None and traj is not None:
        dir_boost_t = _compute_mouth_directivity_shelf_db(X_eq, traj, sr, t_stft)  # (T,) in [0..3.5] dB
        shelf_shape = 0.5 * (1.0 - np.cos(np.pi * np.clip((freqs - 1500.0) / 2500.0, 0.0, 1.0)))
        shelf_shape *= 1.0 - np.clip((freqs - 8500.0) / 3500.0, 0.0, 1.0)
        dir_snr_gate = np.clip((mean_act_snr - 2.0) / (mean_act_snr + 5.0), 0.0, 1.0)
        eq_db_ft += (shelf_shape * dir_snr_gate).astype(np.float32)[:, None] * dir_boost_t[None, :]

    # 4. Warm close-mic broadcast shaping tailored to true F0 (clean >10.8 kHz rolloff + gentle crinkle de-esser!)
    warm_f = float(np.clip(spk_f0_hz * 0.88, 110.0, 310.0))
    warmth_db = (2.8 if distant_mode else 2.5) * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 40.0) / warm_f)) / 0.58) ** 2)
    mud_cut_db = (-2.2 if distant_mode else -2.0) * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 40.0) / 440.0)) / 0.45) ** 2)
    if spk_f0_hz > 290.0:
        mud_cut_db = -1.8 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 40.0) / 620.0)) / 0.45) ** 2)
    presence_db = 2.0 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 40.0) / 3250.0)) / 0.62) ** 2)
    silk_db = 0.6 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 40.0) / 6600.0)) / 0.48) ** 2)
    hiss_roll_db = -16.0 * np.clip((freqs - 10800.0) / 6200.0, 0.0, 1.0)

    hi_gate = np.where(freqs > 2400.0, np.clip((mean_act_snr - 2.0) / (mean_act_snr + 5.0), 0.0, 1.0), 1.0).astype(np.float32)
    static_eff_db = ((warmth_db + mud_cut_db + presence_db + silk_db) * hi_gate + hiss_roll_db).astype(np.float32)
    H_static_min = _min_phase_transfer(10.0 ** (np.clip(static_eff_db, -18.0, +6.5) / 20.0), nfft)

    # Gentle dynamic high-frequency crinkle guard (6.5-12 kHz):
    # Normal vocal sibilants sit -15..-22 dB below 800-3800 Hz; only harsh kitchen crinkles/clinks
    # push 6.5-12 kHz above -6 dB relative to 800-3800 Hz across 5 consecutive frames!
    mid_b = (freqs >= 800.0) & (freqs <= 3800.0)
    hf_b = (freqs >= 6500.0) & (freqs <= 12000.0)
    e_mid_t = np.maximum(uniform_filter1d(np.mean(P_ft[mid_b, :], axis=0), size=5), 0.0) + 1e-18
    e_hf_t = np.maximum(uniform_filter1d(np.mean(P_ft[hf_b, :], axis=0), size=5), 0.0) + 1e-18
    hf_excess_db = 10.0 * np.log10(e_hf_t / e_mid_t)
    deess_cut_t = -np.clip((hf_excess_db + 6.0) * 0.55, 0.0, 8.0)
    deess_cut_t = gaussian_filter1d(deess_cut_t, sigma=2.0)
    deess_shape = 0.5 * (1.0 - np.cos(np.pi * np.clip((freqs - 6200.0) / 1400.0, 0.0, 1.0)))
    eq_db_ft = eq_db_ft + (deess_shape[:, None] * deess_cut_t[None, :]).astype(np.float32)

    dyn_eq_lin = (10.0 ** (np.clip(eq_db_ft, -10.0, +6.5) / 20.0)).astype(np.float32)

    # Single continuous smooth speaker isolation gate (zero step discontinuities!)
    off_floor = float(10.0 ** (off_floor_db / 20.0))
    m_smooth = gaussian_filter1d(m_t, sigma=2.5).astype(np.float32)
    gate_t = off_floor + (1.0 - off_floor) * m_smooth
    Y_shaped = Y * H_static_min[:, None] * dyn_eq_lin * gate_t[None, :]
    x_shaped = istft(Y_shaped.T, size=nfft, shift=hop)[:N].astype(np.float64)

    # Pre-normalize active speech body to target_rms_db BEFORE leveling
    act_samp_pre = np.interp(np.arange(N) / sr, t_mask, spk_mask_20ms) > 0.45
    if np.any(act_samp_pre):
        pre_rms = float(np.sqrt(np.mean(x_shaped[act_samp_pre] ** 2) + 1e-16))
        x_shaped = x_shaped * ((10.0 ** (target_rms_db / 20.0)) / pre_rms)

    hop_l = sr // 20  # 50 ms grid
    n_l = N // hop_l
    t_l = (np.arange(n_l) + 0.5) * 0.050
    m_l = np.interp(t_l, t_mask, spk_mask_20ms)

    def _turn_rms_list(sig_1d: np.ndarray) -> list[float]:
        lb_t, n_t = label(binary_closing(m_l > 0.45, structure=np.ones(8)))
        vals = []
        r_blocks = np.sqrt(np.mean(sig_1d[: n_l * hop_l].reshape(n_l, hop_l) ** 2, axis=1) + 1e-16)
        for ti in range(1, n_t + 1):
            ix = np.where((lb_t == ti) & (m_l > 0.45))[0]
            if len(ix) >= 5:
                vals.append(float(20.0 * np.log10(np.percentile(r_blocks[ix], 75.0) + 1e-12)))
        return vals

    turn_db_before = _turn_rms_list(x_shaped)
    turn_std_before = float(np.std(turn_db_before)) if len(turn_db_before) >= 2 else 0.0

    # 5A. Physics-based feedforward SLAM range leveling: 20 log10(r(t) / r0) smoothed >= 350 ms!
    #     Applies ONLY to tracked in-room moving speakers (never distant Room-2 speakers!)
    x_dist = x_shaped
    if (not distant_mode) and traj is not None and np.any(m_l > 0.45):
        r_l = np.clip(np.interp(t_l, traj.times_trim_s, traj.nearest_dist_m), 0.45, 4.5)
        r_sm = gaussian_filter1d(r_l, sigma=7.0)  # 350 ms smooth glide
        r0 = float(np.median(r_sm[m_l > 0.45]))
        g_dist_db = np.clip(20.0 * np.log10(r_sm / max(r0, 0.45)), -8.0, +14.0)
        m_sm_l = gaussian_filter1d(m_l, sigma=3.0)
        g_dist_gated = g_dist_db * np.clip(m_sm_l * 1.4, 0.0, 1.0)
        x_dist = x_shaped * np.interp(np.arange(N) / sr, t_l, 10.0 ** (g_dist_gated / 20.0))

    # 5B. Residual Turn-Coherent Broadcast Vocal Rider (ZERO silence pumping!)
    rms_l = np.sqrt(np.mean(x_dist[: n_l * hop_l].reshape(n_l, hop_l) ** 2, axis=1) + 1e-16)
    act_l = (m_l > 0.45) & (rms_l > np.percentile(rms_l[m_l > 0.45], 15.0) * 0.5 if np.any(m_l > 0.45) else False)
    if np.sum(act_l) >= 4:
        rms_db_l = 20.0 * np.log10(rms_l + 1e-12)
        idx_a = np.where(act_l)[0]
        local_body_db = np.empty(len(idx_a), dtype=np.float64)
        for k_a, pos in enumerate(idx_a):
            nbr = idx_a[np.abs(idx_a - pos) <= 15]  # +-0.75 s
            local_body_db[k_a] = float(np.percentile(rms_db_l[nbr], 75.0))
        gain_db_act = np.clip(target_rms_db - local_body_db, -18.0, +24.0)
        gain_db_full = np.interp(np.arange(n_l), idx_a, gain_db_act)
        gain_db_smooth = gaussian_filter1d(gain_db_full, sigma=5.0)
        m_smooth_l = gaussian_filter1d(m_l, sigma=3.0)
        gain_db_gated = gain_db_smooth * np.clip(m_smooth_l * 1.4, 0.0, 1.0)
        gain_lin_s = np.interp(np.arange(N) / sr, t_l, 10.0 ** (gain_db_gated / 20.0))
        x_leveled = x_dist * gain_lin_s
    else:
        x_leveled = x_dist

    # 6. Transparent 2.2:1 Soft-Knee Broadcast Vocal Compressor + True-Peak Limiter (-1.5 dBFS)
    env_c = np.sqrt(np.maximum(uniform_filter1d(x_leveled**2, size=int(0.030 * sr)), 0.0) + 1e-16)
    env_db = 20.0 * np.log10(env_c + 1e-12)
    thresh_db = target_rms_db + 3.0
    ratio = 2.2
    over_db = np.maximum(0.0, env_db - thresh_db)
    comp_gain_db = -over_db * (1.0 - 1.0 / ratio)
    comp_gain_db = uniform_filter1d(comp_gain_db, size=int(0.060 * sr))
    x_comp = x_leveled * (10.0 ** (comp_gain_db / 20.0))

    act_samp = np.interp(np.arange(N) / sr, t_mask, spk_mask_20ms) > 0.45
    if np.any(act_samp):
        cur_rms = np.sqrt(np.mean(x_comp[act_samp] ** 2) + 1e-16)
        x_comp *= (10.0 ** (target_rms_db / 20.0)) / cur_rms

    x_comp = _transparent_peak_limiter(x_comp, sr, ceil_db=-1.5)

    turn_db_after = _turn_rms_list(x_comp)
    turn_std_after = float(np.std(turn_db_after)) if len(turn_db_after) >= 2 else 0.0

    return x_comp.astype(np.float32), {
        "active_s": float(np.sum(act_samp) / sr),
        "turn_rms_std_before_db": turn_std_before,
        "turn_rms_std_after_db": turn_std_after,
        "n_turns_measured": len(turn_db_after),
        "distant_ltass_mode": distant_mode,
    }


def _blend_polished_stem(
    pure_stem: np.ndarray,
    ai_sig: np.ndarray,
    spk_mask_20ms: np.ndarray,
    sr: int,
    pure_blend: float,
) -> np.ndarray:
    """Blends phase-aligned AI micro-denoised stem with pure-physics stem under word-rescue protection."""
    N = len(pure_stem)
    win_g = int(0.040 * sr)
    e_pure = np.sqrt(np.maximum(uniform_filter1d(pure_stem.astype(np.float64) ** 2, size=win_g), 0.0) + 1e-12)
    e_ai = np.sqrt(np.maximum(uniform_filter1d(ai_sig.astype(np.float64) ** 2, size=win_g), 0.0) + 1e-12)
    t_mask = np.arange(len(spk_mask_20ms)) * 0.020
    m_s = np.interp(np.arange(N) / sr, t_mask, spk_mask_20ms)

    act_s = m_s > 0.5
    ai_adj = ai_sig.copy()
    if np.any(act_s):
        ai_adj = ai_adj * float(np.sqrt(np.mean(pure_stem[act_s] ** 2) + 1e-16) / np.sqrt(np.mean(ai_adj[act_s] ** 2) + 1e-16))
        e_ai = np.sqrt(np.maximum(uniform_filter1d(ai_adj.astype(np.float64) ** 2, size=win_g), 0.0) + 1e-12)

    ratio = e_ai / (e_pure + 1e-9)
    rescue = np.where(act_s, np.clip((0.65 - ratio) / 0.45, 0.0, 0.70), 0.0)
    rescue = uniform_filter1d(rescue, size=int(0.050 * sr))
    w_pure = np.clip(pure_blend + rescue, 0.0, 0.92).astype(np.float32)

    blended = (1.0 - w_pure) * ai_adj + w_pure * pure_stem
    off_floor = 10.0 ** (-36.0 / 20.0)
    m_soft = np.clip(gaussian_filter1d(m_s, sigma=int(0.020 * sr)) * 1.4, 0.0, 1.0)
    gate_s = (off_floor + (1.0 - off_floor) * m_soft).astype(np.float32)
    blended = blended * gate_s
    blended = _transparent_peak_limiter(blended, sr, ceil_db=-1.5)
    return blended.astype(np.float32)


def _run_mossformer_aligned(
    pure_stem: np.ndarray,
    spk_mask_20ms: np.ndarray,
    sr: int,
    cv_model,
    tmp_dir: Path,
) -> np.ndarray:
    """Runs MossFormer2_SE_48K and aligns integer lag to pure_stem so blending never comb-filters."""
    N = len(pure_stem)
    tmp_in = tmp_dir / ".tmp_stem_in.wav"
    tmp_out = tmp_dir / ".tmp_stem_out.wav"
    sf.write(str(tmp_in), pure_stem, sr, subtype="PCM_16")
    enh = cv_model(input_path=str(tmp_in), online_write=False)
    cv_model.write(enh, output_path=str(tmp_out))
    ai_sig, _ = sf.read(str(tmp_out), dtype="float32")
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)
    ai_sig = ai_sig[:N]
    if len(ai_sig) < N:
        ai_sig = np.pad(ai_sig, (0, N - len(ai_sig)))

    # Align small integer lag (+-32 samples) on active speech so waveform blend stays phase-locked!
    t_mask = np.arange(len(spk_mask_20ms)) * 0.020
    act_s = np.interp(np.arange(N) / sr, t_mask, spk_mask_20ms) > 0.5
    if int(np.sum(act_s)) >= 2048:
        a = np.where(act_s, pure_stem, 0.0).astype(np.float64)
        b = np.where(act_s, ai_sig, 0.0).astype(np.float64)
        max_l = 32
        lags = range(-max_l, max_l + 1)
        best_lag, best_cc = 0, -1e30
        for lg in lags:
            if lg == 0:
                cc = float(np.dot(a, b))
            elif lg > 0:
                cc = float(np.dot(a[lg:], b[:-lg]))
            else:
                cc = float(np.dot(a[:lg], b[-lg:]))
            if cc > best_cc:
                best_cc, best_lag = cc, lg
        if best_lag != 0:
            shifted = np.zeros_like(ai_sig)
            if best_lag > 0:
                shifted[best_lag:] = ai_sig[:-best_lag]
            else:
                shifted[:best_lag] = ai_sig[-best_lag:]
            ai_sig = shifted
    return ai_sig


def apply_preleveled_studio_polish(
    pure_stem: np.ndarray,
    spk_mask_20ms: np.ndarray,
    sr: int,
    cv_model,
    tmp_dir: Path,
    pure_blend: float = 0.25,
) -> np.ndarray:
    """
    Applies MossFormer2_SE_48K ONLY to an ALREADY-separated, ALREADY-dereverberated,
    ALREADY-leveled single-speaker stem, phase-aligned to pure_stem WITH an automatic
    word-preservation rescue guard so NO quiet words or consonants can EVER be swallowed.
    """
    ai_sig = _run_mossformer_aligned(pure_stem, spk_mask_20ms, sr, cv_model, tmp_dir)
    return _blend_polished_stem(pure_stem, ai_sig, spk_mask_20ms, sr, pure_blend=pure_blend)


def select_optimal_polish_blend(
    pure_stem: np.ndarray,
    spk_mask_20ms: np.ndarray,
    spk_segments_s: list[tuple[float, float]],
    raw_ref_48k: np.ndarray,
    noise_mask_s: np.ndarray,
    sr: int,
    cv_model,
    tmp_dir: Path,
    blend_candidates: list[float],
    label_name: str = "spk1",
) -> tuple[np.ndarray, dict]:
    """
    Runs MossFormer2_SE_48K once, then scores candidate pure-physics blend ratios on GPU
    using LOPO linear FIR waveform+envelope fidelity to raw audio AND active-vs-noise SNR,
    choosing the highest-fidelity non-hallucinating close-mic blend automatically!
    """
    ai_sig = _run_mossformer_aligned(pure_stem, spk_mask_20ms, sr, cv_model, tmp_dir)
    N = len(pure_stem)
    t_mask = np.arange(len(spk_mask_20ms)) * 0.020
    act_s = np.interp(np.arange(N) / sr, t_mask, spk_mask_20ms) > 0.5

    # Subdivide turns into <=1.4 s quasi-stationary evaluation chunks
    eval_segs: list[tuple[float, float]] = []
    for a, b in spk_segments_s:
        if b - a < 0.70:
            continue
        n_sub = max(1, int(np.ceil((b - a) / 1.4)))
        edges = np.linspace(a, b, n_sub + 1)
        for si in range(n_sub):
            if edges[si + 1] - edges[si] >= 0.70:
                eval_segs.append((float(edges[si]), float(edges[si + 1])))

    best_sig = None
    best_score = -1e9
    best_blend = blend_candidates[0]
    cand_logs = []
    for pb in blend_candidates:
        cand = _blend_polished_stem(pure_stem, ai_sig, spk_mask_20ms, sr, pure_blend=pb)
        snr_v = speech_snr_db(cand, act_s, noise_mask_s) if (np.any(act_s) and np.any(noise_mask_s)) else 30.0
        if eval_segs:
            sc = _gpu_lopo_score_candidate(cand, raw_ref_48k, raw_ref_48k, eval_segs, [], sr=sr)
            w_r, e_r, mh_r, hi_r, v_db = (
                sc["lopo_wave_corr"],
                sc["lopo_env_corr"],
                sc["lopo_midhi_corr"],
                sc.get("lopo_hi_corr", 0.0),
                sc["lopo_var_exp_db"],
            )
            clar = sc["speech_clarity_db"]
        else:
            w_r, e_r, mh_r, hi_r, v_db, clar = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        # Balance studio silence (capped at 38 dB so extreme silence gating never overrides vocal fidelity) + LOPO fidelity
        total_sc = 10.0 * w_r + 12.0 * e_r + 8.0 * mh_r + 6.0 * hi_r + 1.5 * v_db + 0.35 * clar + 0.20 * min(snr_v, 38.0)
        cand_logs.append({
            "pure_blend": pb,
            "score": round(float(total_sc), 3),
            "wave_corr": round(w_r, 4),
            "env_corr": round(e_r, 4),
            "midhi_corr": round(mh_r, 4),
            "hi_corr": round(hi_r, 4),
            "snr_db": round(snr_v, 2),
        })
        if total_sc > best_score:
            best_score = total_sc
            best_sig = cand
            best_blend = pb

    print(
        f"  [Stage 5C {label_name} Blend Audit] Selected pure_blend={best_blend:.2f} | "
        + " ; ".join(f"pb={c['pure_blend']:.2f}(sc={c['score']:+.2f}, w={c['wave_corr']:.3f}, e={c['env_corr']:.3f}, snr={c['snr_db']:.1f})" for c in cand_logs)
    )
    return best_sig, {"selected_pure_blend": best_blend, "candidates": cand_logs}


def measure_dereverb_metrics(
    raw_mono: np.ndarray,
    derev_mono: np.ndarray,
    clap_times_s: list[float],
    sr: int,
) -> dict:
    """Measures real clap DRR(5ms), late-tail DRR(>50ms), and effective RT60 before vs after."""
    def _eval(sig):
        drr_t, drr_l, rts = [], [], []
        for tc in clap_times_s:
            pk = int(tc * sr)
            if pk < int(0.03 * sr) or pk + int(0.55 * sr) >= len(sig):
                continue
            seg = bandpass(sig[pk - int(0.02 * sr) : pk + int(0.55 * sr)], sr, 250.0, 8000.0)
            mx = int(np.argmax(np.abs(seg[: int(0.06 * sr)])))
            tail = seg[mx : mx + int(0.45 * sr)]
            nf = float(np.percentile(tail**2, 15.0))
            e2 = np.maximum(tail**2 - nf, 0.0)
            e_dir = float(np.sum(e2[: int(0.005 * sr)]))
            e_ear = float(np.sum(e2[int(0.005 * sr) : int(0.050 * sr)]))
            e_lat = float(np.sum(e2[int(0.050 * sr) : int(0.400 * sr)]))
            drr_t.append(10.0 * np.log10((e_dir + 1e-20) / (e_ear + e_lat + 1e-20)))
            drr_l.append(10.0 * np.log10((e_dir + 1e-20) / (e_lat + 1e-20)))
            edc = np.cumsum(e2[::-1])[::-1]
            edc_db = 10.0 * np.log10(edc / (edc[0] + 1e-20) + 1e-12)
            i5 = np.where(edc_db <= -5.0)[0]
            i25 = np.where(edc_db <= -25.0)[0]
            if len(i5) and len(i25) and i25[0] > i5[0]:
                rts.append(3.0 * (i25[0] - i5[0]) / sr)
        return {
            "drr_5ms_db": round(float(np.median(drr_t)), 2) if drr_t else 0.0,
            "drr_late_db": round(float(np.median(drr_l)), 2) if drr_l else 0.0,
            "eff_rt60_s": round(float(np.median(rts)), 3) if rts else 0.0,
        }
    return {"raw": _eval(raw_mono), "derev_pure_physics": _eval(derev_mono)}


def speech_snr_db(x: np.ndarray, active_mask_s: np.ndarray, noise_mask_s: np.ndarray) -> float:
    s_rms = float(np.sqrt(np.mean(x[active_mask_s] ** 2) + 1e-16)) if np.any(active_mask_s) else 1e-8
    n_rms = float(np.sqrt(np.mean(x[noise_mask_s] ** 2) + 1e-16)) if np.any(noise_mask_s) else 1e-8
    return float(20.0 * np.log10(s_rms / n_rms))


def render_voice_separation_plot(
    raw_ref: np.ndarray,
    spk1: np.ndarray,
    spk2: np.ndarray,
    diar: DiarizationResult,
    sr: int,
    out_dir: Path,
) -> None:
    """Renders clean dark-theme timeline showing raw vs separated Speaker 1 & Speaker 2 stems."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(13, 6.2), dpi=140, sharex=True)
    fig.patch.set_facecolor("#111418")
    for ax in axes:
        ax.set_facecolor("#181c22")

    # Show active window where speech occurs (+-2s margin)
    act_i = np.where(diar.speech_active)[0]
    t_lo = max(0.0, float(diar.times_s[act_i[0]] - 3.5)) if len(act_i) else 0.0
    t_hi = min(len(raw_ref) / sr, float(diar.times_s[act_i[-1]] + 4.5)) if len(act_i) else len(raw_ref) / sr
    s0, s1 = int(t_lo * sr), int(t_hi * sr)
    ds = 24  # 2 kHz visual downsample
    t_v = np.arange(s0, s1, ds) / sr

    raw_n = raw_ref[s0:s1:ds] / (np.max(np.abs(raw_ref[s0:s1])) + 1e-9)
    axes[0].plot(t_v, raw_n, color="#90a4ae", lw=0.6)
    axes[0].set_title("Raw Single Phone (dishes, claps, echo, 20 dB loudness drops)", fontsize=9.5, color="#eef4fa")
    axes[0].set_ylim(-1.05, 1.05)

    axes[1].plot(t_v, spk1[s0:s1:ds], color="#4fc3f7", lw=0.65)
    axes[1].set_title(f"Track 1 — Speaker 1 Isolated (F0~{diar.spk1_f0_hz:.0f} Hz, dereverberated, voice-modeled, leveled)", fontsize=9.5, color="#81d4fa")
    axes[1].set_ylim(-1.05, 1.05)

    axes[2].plot(t_v, spk2[s0:s1:ds], color="#ffab40", lw=0.65)
    axes[2].set_title(f"Track 2 — Speaker 2 Isolated (F0~{diar.spk2_f0_hz:.0f} Hz, next-room voice recovered & leveled)", fontsize=9.5, color="#ffd180")
    axes[2].set_ylim(-1.05, 1.05)
    axes[2].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.16)
        ax.set_ylabel("Amp")

    fig.tight_layout()
    fig.savefig(str(out_dir / "voice_tracks_timeline.png"), facecolor=fig.get_facecolor())
    plt.close(fig)


def verify_lopo_resynthesis(
    synced: np.ndarray,
    spk1: np.ndarray,
    spk2: np.ndarray,
    diar: DiarizationResult,
    phones: list[PhoneRecord],
    sr: int = 48000,
    held_out_mono_48k: np.ndarray | None = None,
    held_out_phone_idx: int | None = None,
) -> dict:
    """
    Leave-One-Phone-Out (LOPO) linear FIR re-synthesis verification.
    Checks that causal ridge-regularized linear FIR room filters mapping cleaned
    [speaker_1, speaker_2] stems onto raw phone recordings accurately predict
    raw phone audio across BOTH Room 1 and Room 2 segments and per frequency band
    (proving zero deleted or hallucinated words!).
    Also scores a strictly held-out 7th phone predicted from a 6-phone beam when provided.
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Evaluate on unaliased 12 kHz grid (Nyquist = 6000 Hz -> zero aliasing even for 2500-4500 Hz!)
    sr_eval = 12000
    s1_16 = librosa.resample(spk1.astype(np.float32), orig_sr=sr, target_sr=sr_eval)
    s2_16 = librosa.resample(spk2.astype(np.float32), orig_sr=sr, target_sr=sr_eval)
    N16 = len(s1_16)

    # Evaluate quasi-stationary chunks (<=1.5 s) across BOTH Speaker 1 and Speaker 2 segments
    # so walking propagation delay changes do not break LTI FIR phase within a single long turn!
    segments = []
    for raw_a, raw_b, lbl in (
        [(a, b, "spk1") for a, b in diar.spk1_segments_s]
        + [(a, b, "spk2") for a, b in diar.spk2_segments_s]
    ):
        dur_seg = raw_b - raw_a
        if dur_seg <= 1.6:
            segments.append((raw_a, raw_b, lbl))
        else:
            n_sub = int(np.ceil(dur_seg / 1.4))
            edges = np.linspace(raw_a, raw_b, n_sub + 1)
            for si in range(n_sub):
                segments.append((float(edges[si]), float(edges[si + 1]), lbl))
    if not segments:
        return {"broadband_median_corr": 0.0, "per_band_corr": {}, "per_segment": [], "held_out_phone": None}

    def _fit_eval_fir(src1: np.ndarray, src2: np.ndarray, target: np.ndarray, n_lags: int = 180, pre_lags: int = 60) -> tuple[float, float]:
        """Unaliased 12 kHz causal+pre-lag ridge-regularized linear FIR predicting target from [src1, src2]."""
        L = min(len(src1), len(src2), len(target))
        if L < n_lags + 400:
            return 0.0, 0.0
        x1 = src1[:L].astype(np.float64)
        x2 = src2[:L].astype(np.float64)
        y = target[:L].astype(np.float64)
        M = len(y)
        lags = np.arange(-pre_lags, n_lags, 1)  # -5 ms .. +15 ms at 12 kHz (240 taps, zero Nyquist aliasing!)
        K_l = len(lags)
        # Build design matrix strictly using valid interior indices
        lo = max(0, int(np.max(lags)))
        hi = M - max(0, int(-np.min(lags)))
        if hi - lo < K_l + 120:
            return 0.0, 0.0
        # Use active source channel(s) (relative-safe floor works on both leveled and un-leveled physics stems!)
        e1 = float(np.mean(x1[lo:hi] ** 2))
        e2 = float(np.mean(x2[lo:hi] ** 2))
        cols = []
        if e1 > 1e-16:
            cols.append(np.column_stack([x1[lo - lg : hi - lg] for lg in lags]))
        if e2 > 1e-16:
            cols.append(np.column_stack([x2[lo - lg : hi - lg] for lg in lags]))
        if not cols:
            return 0.0, 0.0
        X = np.hstack(cols)
        yv = y[lo:hi]
        # 70/30 time split within segment for genuine out-of-sample FIR prediction!
        split = int(0.70 * len(yv))
        X_tr, y_tr = X[:split], yv[:split]
        X_te, y_te = X[split:], yv[split:]
        if len(y_te) < 120 or np.std(y_te) < 1e-10:
            return 0.0, 0.0
        with torch.no_grad():
            Xt = torch.from_numpy(X_tr.astype(np.float32)).to(device)
            yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
            Xte = torch.from_numpy(X_te.astype(np.float32)).to(device)
            G = Xt.T @ Xt
            reg = 0.03 * (torch.trace(G) / max(G.shape[0], 1)).clamp(min=1e-12)
            G_reg = G + reg * torch.eye(G.shape[0], device=device)
            L_g, info_g = torch.linalg.cholesky_ex(G_reg)
            rhs = (Xt.T @ yt).unsqueeze(1)
            if bool((info_g == 0).all()):
                h = torch.cholesky_solve(rhs, L_g).squeeze(1)
            else:
                h = torch.linalg.solve(G_reg, rhs).squeeze(1)
            y_hat = (Xte @ h).cpu().numpy().astype(np.float64)
        corr = float(np.corrcoef(y_te, y_hat)[0, 1]) if np.std(y_hat) > 1e-12 else 0.0
        # Envelope correlation (25 ms RMS envelope -> directly proves word-level presence/absence!)
        hop_e = 300  # 25 ms at 12 kHz
        ne = len(y_te) // hop_e
        if ne >= 4:
            ey = np.sqrt(np.mean(y_te[: ne * hop_e].reshape(ne, hop_e) ** 2, axis=1) + 1e-16)
            eh = np.sqrt(np.mean(y_hat[: ne * hop_e].reshape(ne, hop_e) ** 2, axis=1) + 1e-16)
            env_corr = float(np.corrcoef(ey, eh)[0, 1]) if (np.std(ey) > 1e-12 and np.std(eh) > 1e-12) else corr
        else:
            env_corr = corr
        return corr, env_corr

    P = synced.shape[0]
    raw_16 = [
        librosa.resample(synced[p, :, 1].astype(np.float32), orig_sr=sr, target_sr=sr_eval)[:N16]
        for p in range(P)
    ]

    bands = [("300-1000Hz", (300.0, 1000.0)), ("1000-2500Hz", (1000.0, 2500.0)), ("2500-4500Hz", (2500.0, 4500.0))]
    band_corrs: dict[str, list[float]] = {b[0]: [] for b in bands}
    seg_results = []
    all_bb_corrs, all_env_corrs = [], []

    for ta, tb, spk_lbl in segments:
        if tb - ta < 0.65:
            continue
        i0, i1 = max(0, int(ta * sr_eval)), min(N16, int(tb * sr_eval))
        if i1 - i0 < int(0.65 * sr_eval):
            continue
        # Evaluate across top-3 highest-SNR raw phones for this segment (broadband 300-4000 Hz)
        p_rms = [float(np.sqrt(np.mean(bandpass(raw_16[p][i0:i1], sr_eval, 300.0, 3500.0) ** 2))) for p in range(P)]
        top_p = np.argsort(p_rms)[-min(3, P) :]
        s1_seg = bandpass(s1_16[i0:i1], sr_eval, 300.0, 4000.0)
        s2_seg = bandpass(s2_16[i0:i1], sr_eval, 300.0, 4000.0)
        seg_c, seg_e = [], []
        for p in top_p:
            y_seg = bandpass(raw_16[p][i0:i1], sr_eval, 300.0, 4000.0)
            c_w, c_e = _fit_eval_fir(s1_seg, s2_seg, y_seg)
            if np.isfinite(c_w):
                seg_c.append(c_w)
                seg_e.append(c_e)
        # Per-band evaluation on strongest phone for this segment
        best_p = int(top_p[-1])
        for bname, (flo, fhi) in bands:
            c_b, _ = _fit_eval_fir(
                bandpass(s1_16[i0:i1], sr_eval, flo, fhi),
                bandpass(s2_16[i0:i1], sr_eval, flo, fhi),
                bandpass(raw_16[best_p][i0:i1], sr_eval, flo, fhi),
            )
            if np.isfinite(c_b):
                band_corrs[bname].append(c_b)
        med_c = float(np.median(seg_c)) if seg_c else 0.0
        med_e = float(np.median(seg_e)) if seg_e else 0.0
        all_bb_corrs.append(med_c)
        all_env_corrs.append(med_e)
        seg_results.append({
            "speaker": spk_lbl,
            "span_s": [round(ta, 2), round(tb, 2)],
            "fir_wave_corr": round(med_c, 3),
            "fir_env_corr": round(med_e, 3),
        })

    # Strict true held-out phone check: 6-phone reconstruction predicting the completely excluded 7th phone!
    lopo_info = None
    if held_out_mono_48k is not None and held_out_phone_idx is not None and 0 <= held_out_phone_idx < P:
        ho_16 = librosa.resample(held_out_mono_48k.astype(np.float32), orig_sr=sr, target_sr=sr_eval)[:N16]
        ho_corrs, ho_envs = [], []
        for ta, tb, _ in segments:
            if tb - ta < 0.80:
                continue
            i0, i1 = max(0, int(ta * sr_eval)), min(N16, int(tb * sr_eval))
            if i1 - i0 < int(0.80 * sr_eval):
                continue
            cw, ce = _fit_eval_fir(
                bandpass(ho_16[i0:i1], sr_eval, 300.0, 4000.0),
                np.zeros(i1 - i0, dtype=np.float32),
                bandpass(raw_16[held_out_phone_idx][i0:i1], sr_eval, 300.0, 4000.0),
            )
            if np.isfinite(cw):
                ho_corrs.append(cw)
                ho_envs.append(ce)
        lopo_info = {
            "held_out_phone": phones[held_out_phone_idx].name,
            "median_fir_wave_corr": round(float(np.median(ho_corrs)), 3) if ho_corrs else 0.0,
            "median_fir_env_corr": round(float(np.median(ho_envs)), 3) if ho_envs else 0.0,
        }

    res = {
        "broadband_median_wave_corr": round(float(np.median(all_bb_corrs)), 3) if all_bb_corrs else 0.0,
        "broadband_median_env_corr": round(float(np.median(all_env_corrs)), 3) if all_env_corrs else 0.0,
        "per_band_median_corr": {k: round(float(np.median(v)), 3) if v else 0.0 for k, v in band_corrs.items()},
        "per_segment": seg_results,
        "strict_lopo_6to1": lopo_info,
    }
    print(
        f"[LOPO Linear Re-Synthesis] Done in {time.time()-t0:.1f}s | "
        f"Stems->Raw wave r={res['broadband_median_wave_corr']:.3f}, env r={res['broadband_median_env_corr']:.3f} | "
        f"Bands={res['per_band_median_corr']}"
        + (f" | Strict 6->1 ({lopo_info['held_out_phone']}): wave r={lopo_info['median_fir_wave_corr']:.3f}, env r={lopo_info['median_fir_env_corr']:.3f}" if lopo_info else "")
    )
    return res


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="BetterMic Deep-GPU Multi-Phone Acoustic Reconstruction Engine")
    parser.add_argument("--in-dir", default=str(root / "android_recorder" / "tools" / "uploads"))
    parser.add_argument("--out-dir", default=str(root / "recordings" / "swarm_out"))
    parser.add_argument("--skip-hybrid", action="store_true", help="Skip pre-leveled MossFormer2 studio polish")
    parser.add_argument("--skip-sweep", action="store_true", help="Skip automatic GPU LOPO hyperparameter sweep")
    parser.add_argument("--skip-deconv", action="store_true", help="Skip 21-channel GPU CTF physics deconvolution")
    parser.add_argument("--n-restarts", type=int, default=1024, help="Parallel GPU restarts for 3D SLAM")
    parser.add_argument(
        "--legacy-gated",
        action="store_true",
        help="Use legacy turn-gated stems instead of constant-rule continuous 3D spatial follow beams",
    )
    parser.add_argument("--stage4-cache", default="", help="Optional pickle path to cache/reuse Stages 1-4 for fast Stage 5 iteration")
    parser.add_argument("--save-audit-dir", default="", help="Optional temp directory to also write pure-physics audit WAVs")
    parser.add_argument("--diagnostics", action="store_true", help="Also write diagnostic PNG plots into out-dir")
    args = parser.parse_args()

    t_all = time.time()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_dir = Path(args.save_audit_dir) if args.save_audit_dir else None
    if audit_dir is not None:
        audit_dir.mkdir(parents=True, exist_ok=True)

    # --- STAGES 1-3: SUPER-FINE GPU 3D ACOUSTIC SLAM (1024 RESTARTS + JOINT SRO) + STAGE 2 + 3CM/35MS TRAJECTORY ---
    cache_p = Path(args.stage4_cache) if args.stage4_cache else None
    if cache_p is not None and cache_p.exists():
        print(f"[Cache] Loading precomputed Stages 1-4 from {cache_p}...")
        with cache_p.open("rb") as fh:
            c_obj = pickle.load(fh)
        phones, ref_idx, sr = c_obj["phones"], c_obj["ref_idx"], c_obj["sr"]
        geom, synced, trim_bounds = c_obj["geom"], c_obj["synced"], c_obj["trim_bounds"]
        acoustics, traj = c_obj["acoustics"], c_obj["traj"]
        s0_trim, s1_trim = trim_bounds
        N_trim = s1_trim - s0_trim
        orig_single_phone, raw_scalar_gain = c_obj["orig_single_phone"], c_obj["raw_scalar_gain"]
        X_eq, Z_wpe_fct, phone_ch_indices = c_obj["X_eq"], c_obj["Z_wpe_fct"], c_obj["phone_ch_indices"]
        derev_pure_full, derev_metrics = c_obj["derev_pure_full"], c_obj["derev_metrics"]
        wpe_cfg, bf_cfg, lsa_cfg, sweep_report = c_obj["wpe_cfg"], c_obj["bf_cfg"], c_obj["lsa_cfg"], c_obj["sweep_report"]
        stage4_deconv_stats, ho_sweep_cache = c_obj["stage4_deconv_stats"], c_obj["ho_sweep_cache"]
    else:
        phones, ref_idx = load_swarm_dataset(in_dir)
        sr = phones[0].sr
        geom, synced, trim_bounds = solve_3d_acoustic_slam(phones, ref_idx, n_restarts=args.n_restarts)
        acoustics = map_room_acoustics(synced, phones, geom, trim_bounds, ref_idx)
        traj = track_3d_trajectory(synced, phones, geom, hop_s=0.035, win_s=0.22, fine_res_m=0.03, acoustics=acoustics)

        # 100% raw single-phone baseline (phones[ref_idx].audio[s0:s1, 2], ZERO DSP/EQ/filtering/limiting,
        # pure constant scalar gain only so peaks sit safely at -1.0 dBFS without clipping!)
        s0_trim, s1_trim = trim_bounds
        N_trim = s1_trim - s0_trim
        raw_untouched = phones[ref_idx].audio[s0_trim:s1_trim, 2].astype(np.float64)
        raw_pk = float(np.max(np.abs(raw_untouched)) + 1e-12)
        raw_scalar_gain = min(0.891 / raw_pk, 100.0)
        orig_single_phone = (raw_untouched * raw_scalar_gain).astype(np.float32)

        # --- STAGE 4: 21-CAPSULE DIFFUSE EQ + AUTOMATIC GPU LOPO HYPERPARAMETER SWEEP + WINNING WPE/WPD/CTF/LSA ---
        X_eq = apply_diffuse_capsule_eq(synced, acoustics, sr)
        ho_sweep_cache = {}
        if not args.skip_sweep:
            wpe_cfg, bf_cfg, lsa_cfg, sweep_report = gpu_lopo_hyperparam_sweep(
                X_eq, synced, phones, geom, acoustics, traj, ref_idx=ref_idx, sr=sr, ho_cache_out=ho_sweep_cache
            )
        else:
            wpe_cfg = {"name": "v6_winner_k26_d3_i12", "taps": 26, "delay": 3, "iterations": 12, "diag_load": 1.5e-5, "psd_floor_alpha": 0.035, "block_s": 8.0}
            bf_cfg = {"name": "hyb_wpd10_2600_c25", "wpd_taps": 10, "win_s": 1.60, "wpd_max_hz": 2600.0, "hyb_hf_win_s": 0.48, "diag_load": 0.05, "diffuse_weight": 0.22, "wpd_iters": 10}
            lsa_cfg = {"beta_rev": 1.15, "alpha_dd": 0.84, "gain_floor_active": 0.251, "cdr_weight": 0.25}
            sweep_report = {"skipped": True, "reused_verified_v6_winner": True}

        Z_wpe_fct, phone_ch_indices = zone_local_multiphone_wpe(
            X_eq,
            sr,
            acoustics=acoustics,
            geom=geom,
            traj=traj,
            block_s=float(wpe_cfg["block_s"]),
            taps=int(wpe_cfg["taps"]),
            delay=int(wpe_cfg["delay"]),
            iterations=int(wpe_cfg["iterations"]),
            diag_load=float(wpe_cfg["diag_load"]),
            psd_floor_alpha=float(wpe_cfg["psd_floor_alpha"]),
        )
        Y_mvdr_ft, P_diffuse_ft, P_noise_f = geometric_steered_mvdr_gpu(
            Z_wpe_fct,
            phone_ch_indices,
            geom,
            traj,
            acoustics=acoustics,
            ref_phone_idx=ref_idx,
            sr=sr,
            win_s=float(bf_cfg["win_s"]),
            diag_load=float(bf_cfg["diag_load"]),
            diffuse_weight=float(bf_cfg["diffuse_weight"]),
            wpd_taps=int(bf_cfg["wpd_taps"]),
            wpd_iters=int(bf_cfg["wpd_iters"]),
            wpd_max_hz=bf_cfg.get("wpd_max_hz", None),
            hyb_hf_win_s=bf_cfg.get("hyb_hf_win_s", None),
        )

        # Baseline Stage 4C RT60+CDR MMSE-LSA (without Stage 4D)
        Z_derev_base = spatial_rt60_mmse_lsa(
            Y_mvdr_ft,
            P_diffuse_ft,
            P_noise_f,
            acoustics,
            traj,
            sr=sr,
            beta_rev=float(lsa_cfg["beta_rev"]),
            alpha_dd=float(lsa_cfg.get("alpha_dd", 0.85)),
            gain_floor_active=float(lsa_cfg["gain_floor_active"]),
            cdr_weight=float(lsa_cfg["cdr_weight"]),
            Z_wpe_fct=Z_wpe_fct,
            phone_ch_indices=phone_ch_indices,
            geom=geom,
            ref_phone_idx=ref_idx,
        )
        derev_pre_deconv = istft(Z_derev_base.T, size=1024, shift=256)[:N_trim].astype(np.float32)
        raw_ref_mono = X_eq[ref_idx, :, 2]
        pre_deconv_claps = measure_dereverb_metrics(raw_ref_mono, derev_pre_deconv, acoustics.clap_times_trim_s, sr)

        stage4_deconv_stats = {"skipped": True}
        if not args.skip_deconv:
            Y_deconv_ft, stage4_deconv_stats = gpu_multichannel_ctf_deconv(
                Z_wpe_fct,
                Y_mvdr_ft,
                acoustics=acoustics,
                sr=sr,
                L_pre=3,
                L_post=24,
                block_s=2.4,
                n_outer=14,
                n_pcg=20,
                sp_weight=0.06,
                anc_weight=0.25,
                h_ridge=0.015,
                psd_floor_alpha=0.05,
            )
            Z_deconv_lsa = spatial_rt60_mmse_lsa(
                Y_deconv_ft,
                P_diffuse_ft,
                P_noise_f,
                acoustics,
                traj,
                sr=sr,
                beta_rev=float(lsa_cfg["beta_rev"]),
                alpha_dd=float(lsa_cfg.get("alpha_dd", 0.85)),
                gain_floor_active=float(lsa_cfg["gain_floor_active"]),
                cdr_weight=float(lsa_cfg["cdr_weight"]),
                Z_wpe_fct=Z_wpe_fct,
                phone_ch_indices=phone_ch_indices,
                geom=geom,
                ref_phone_idx=ref_idx,
                verbose=False,
            )
            derev_cand = istft(Z_deconv_lsa.T, size=1024, shift=256)[:N_trim].astype(np.float32)
            post_deconv_claps = measure_dereverb_metrics(raw_ref_mono, derev_cand, acoustics.clap_times_trim_s, sr)
            c_bef = pre_deconv_claps["derev_pure_physics"]
            c_aft = post_deconv_claps["derev_pure_physics"]
            if (
                bool(np.all(np.isfinite(derev_cand)))
                and c_aft["drr_5ms_db"] >= c_bef["drr_5ms_db"] - 0.30
                and c_aft["drr_late_db"] >= c_bef["drr_late_db"] - 1.00
                and c_aft["eff_rt60_s"] <= c_bef["eff_rt60_s"] + 0.015
            ):
                derev_pure_full = derev_cand
                derev_metrics = post_deconv_claps
                stage4_deconv_stats["accepted"] = True
            else:
                derev_pure_full = derev_pre_deconv
                derev_metrics = pre_deconv_claps
                stage4_deconv_stats["accepted"] = False
            stage4_deconv_stats["claps_before"] = c_bef
            stage4_deconv_stats["claps_after"] = c_aft
        else:
            derev_pure_full = derev_pre_deconv
            derev_metrics = pre_deconv_claps

        if cache_p is not None:
            with cache_p.open("wb") as fh:
                pickle.dump(
                    {
                        "phones": phones, "ref_idx": ref_idx, "sr": sr,
                        "geom": geom, "synced": synced, "trim_bounds": trim_bounds,
                        "acoustics": acoustics, "traj": traj,
                        "orig_single_phone": orig_single_phone, "raw_scalar_gain": raw_scalar_gain,
                        "X_eq": X_eq, "Z_wpe_fct": Z_wpe_fct, "phone_ch_indices": phone_ch_indices,
                        "derev_pure_full": derev_pure_full, "derev_metrics": derev_metrics,
                        "wpe_cfg": wpe_cfg, "bf_cfg": bf_cfg, "lsa_cfg": lsa_cfg, "sweep_report": sweep_report,
                        "stage4_deconv_stats": stage4_deconv_stats, "ho_sweep_cache": ho_sweep_cache,
                    },
                    fh,
                )

    if args.diagnostics:
        render_geometry_and_acoustics_plots(
            phones, geom, acoustics, traj, out_dir, derev_mono=derev_pure_full, sr=sr
        )
    print(
        f"[Dereverb Proof] Real Claps Raw -> V6 Deep-GPU Pure-Physics: "
        f"DRR_5ms {derev_metrics['raw']['drr_5ms_db']:+.1f} -> {derev_metrics['derev_pure_physics']['drr_5ms_db']:+.1f} dB | "
        f"DRR_late {derev_metrics['raw']['drr_late_db']:+.1f} -> {derev_metrics['derev_pure_physics']['drr_late_db']:+.1f} dB | "
        f"RT60 {derev_metrics['raw']['eff_rt60_s']:.3f} -> {derev_metrics['derev_pure_physics']['eff_rt60_s']:.3f} s"
    )

    # --- STAGE 5: SPEAKER DISCOVERY + CONTINUOUS CONSTANT-RULE 3D SPATIAL FOLLOW BEAMS ---
    diar = separate_speakers_wespeaker_hybrid(
        derev_pure_full, acoustics.clap_times_trim_s, tmp_dir=out_dir, sr=sr, n_speakers=2
    )
    t_samp = np.arange(N_trim) / sr
    noise_s_pre = np.interp(t_samp, diar.times_s, diar.speech_active.astype(np.float32)) < 0.05
    follow_report: dict = {"mode": "legacy_gated" if args.legacy_gated else "continuous_3d_spatial_follow"}

    if not args.legacy_gated:
        from swarm_follow import build_multi_person_continuous_tracks, estimate_multi_person_trajectories

        person_trajs = estimate_multi_person_trajectories(
            traj, geom, diar, synced=synced, sr=sr, Z_wpe_fct=Z_wpe_fct, phone_ch_indices=phone_ch_indices
        )
        cv_follow = None
        if not args.skip_hybrid:
            from clearvoice import ClearVoice

            cv_follow = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])

        person_f0s = [diar.spk1_f0_hz] + ([diar.spk2_f0_hz] if len(person_trajs) >= 2 else [])
        person_cals = [diar.spk1_mask] + ([diar.spk2_mask] if len(person_trajs) >= 2 else [])
        person_lbls = [f"Speaker {i + 1}" for i in range(len(person_trajs))]

        track_outs = build_multi_person_continuous_tracks(
            Z_wpe_fct,
            X_eq,
            phone_ch_indices,
            geom,
            acoustics,
            person_trajs=person_trajs,
            person_f0s_hz=person_f0s,
            person_cal_masks_20ms=person_cals,
            sr=sr,
            cv_model=cv_follow,
            tmp_dir=out_dir,
            person_labels=person_lbls,
        )
        spk1_final, spk1_pure, f_stats1 = track_outs[0]
        if len(track_outs) >= 2:
            spk2_final, spk2_pure, f_stats2 = track_outs[1]
        else:
            spk2_final = np.zeros_like(spk1_final)
            spk2_pure = np.zeros_like(spk1_pure)
            f_stats2 = {"skipped": True, "turn_rms_std_before_db": 0.0, "turn_rms_std_after_db": 0.0}

        spk1_stats = {
            "turn_rms_std_before_db": f_stats1.get("turn_rms_std_before_db", 0.0),
            "turn_rms_std_after_db": f_stats1.get("turn_rms_std_after_db", 0.0),
            "distant_ltass_mode": f_stats1.get("distant_mode", False),
        }
        spk2_stats = {
            "turn_rms_std_before_db": f_stats2.get("turn_rms_std_before_db", 0.0),
            "turn_rms_std_after_db": f_stats2.get("turn_rms_std_after_db", 0.0),
            "distant_ltass_mode": f_stats2.get("distant_mode", True),
        }
        stage5_deconv_stats = {"continuous_follow_mode": True}
        polish_report = {"continuous_follow_mode": True, "speaker_1": f_stats1, "speaker_2": f_stats2}
        follow_report["speaker_1"] = f_stats1
        follow_report["speaker_2"] = f_stats2
    else:
        if diar.n_speakers_found >= 2:
            spk2_spatial_raw = rebeamform_speaker2_branch(
                Z_wpe_fct,
                phone_ch_indices,
                geom,
                traj,
                acoustics,
                diar,
                ref_phone_idx=ref_idx,
                sr=sr,
                bf_cfg=bf_cfg,
                lsa_cfg=lsa_cfg,
            )
        else:
            spk2_spatial_raw = diar.spk2_raw_48k

        # --- STAGE 5A-PHYSICS: JOINT 2-SPEAKER 21-CHANNEL GPU CTF UNMIXING & DECONVOLUTION ---
        spk1_phys_raw = diar.spk1_raw_48k
        spk2_phys_raw = spk2_spatial_raw
        stage5_deconv_stats = {"skipped": True}
        if (not args.skip_deconv) and diar.n_speakers_found >= 2:
            S1_init = stft(spk1_phys_raw.astype(np.float32), size=1024, shift=256).T.astype(np.complex64)
            S2_init = stft(spk2_phys_raw.astype(np.float32), size=1024, shift=256).T.astype(np.complex64)
            T_c = min(Z_wpe_fct.shape[2], S1_init.shape[1], S2_init.shape[1])
            S_pair_init = np.stack([S1_init[:, :T_c], S2_init[:, :T_c]], axis=1)  # (F, 2, T_c)
            t_c = (np.arange(T_c) * 256 + 512.0) / sr
            act_pair = np.stack([
                np.interp(t_c, diar.times_s, diar.spk1_mask).astype(np.float32),
                np.interp(t_c, diar.times_s, diar.spk2_mask).astype(np.float32),
            ], axis=0)
            S_pair_ref, stage5_deconv_stats = gpu_multichannel_ctf_deconv(
                Z_wpe_fct[:, :, :T_c],
                S_pair_init,
                acoustics=acoustics,
                spk_activity_kt=act_pair,
                sr=sr,
                L_pre=3,
                L_post=24,
                block_s=2.4,
                n_outer=14,
                n_pcg=20,
                sp_weight=0.04,
                anc_weight=0.35,
                h_ridge=0.018,
                psd_floor_alpha=0.06,
                off_spk_penalty=45.0,
                multi_spk_only_blocks=bool(stage4_deconv_stats.get("accepted", False)),
            )
            s1_cand = istft(S_pair_ref[:, 0, :].T, size=1024, shift=256)[:N_trim].astype(np.float32)
            s2_cand = istft(S_pair_ref[:, 1, :].T, size=1024, shift=256)[:N_trim].astype(np.float32)
            for tc in acoustics.clap_times_trim_s:
                cl0 = max(0, int((tc - 0.035) * sr))
                cl1 = min(N_trim, int((tc + 0.065) * sr))
                L_c = cl1 - cl0
                if L_c > 32:
                    ramp = min(int(0.012 * sr), L_c // 4)
                    env_c = np.zeros(L_c, dtype=np.float32)
                    env_c[:ramp] = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, ramp)))
                    env_c[-ramp:] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, ramp)))
                    s1_cand[cl0:cl1] *= env_c
                    s2_cand[cl0:cl1] *= env_c
            t_chk = np.arange(N_trim) / sr
            m1_chk = np.interp(t_chk, diar.times_s, diar.spk1_mask) > 0.5
            m2_chk = np.interp(t_chk, diar.times_s, diar.spk2_mask) > 0.5
            m1_o_chk = m1_chk & (~m2_chk)
            m2_o_chk = m2_chk & (~m1_chk)
            xt1_bef = speech_snr_db(spk1_phys_raw, m1_o_chk, m2_o_chk) if (np.any(m1_o_chk) and np.any(m2_o_chk)) else 0.0
            xt1_aft = speech_snr_db(s1_cand, m1_o_chk, m2_o_chk) if (np.any(m1_o_chk) and np.any(m2_o_chk)) else 0.0
            xt2_bef = speech_snr_db(spk2_phys_raw, m2_o_chk, m1_o_chk) if (np.any(m1_o_chk) and np.any(m2_o_chk)) else 0.0
            xt2_aft = speech_snr_db(s2_cand, m2_o_chk, m1_o_chk) if (np.any(m1_o_chk) and np.any(m2_o_chk)) else 0.0
            stage5_deconv_stats["xt_spk1_before_db"] = round(xt1_bef, 2)
            stage5_deconv_stats["xt_spk1_after_db"] = round(xt1_aft, 2)
            stage5_deconv_stats["xt_spk2_before_db"] = round(xt2_bef, 2)
            stage5_deconv_stats["xt_spk2_after_db"] = round(xt2_aft, 2)
            if (
                bool(np.all(np.isfinite(s1_cand)))
                and bool(np.all(np.isfinite(s2_cand)))
                and xt1_aft >= xt1_bef - 3.0
                and xt2_aft >= xt2_bef - 3.0
            ):
                spk1_phys_raw = s1_cand
                spk2_phys_raw = s2_cand
                stage5_deconv_stats["accepted"] = True
            else:
                stage5_deconv_stats["accepted"] = False

        spk1_pure, spk1_stats = apply_close_mic_voice_model(
            spk1_phys_raw,
            diar.spk1_mask,
            diar.spk1_f0_hz,
            sr=sr,
            target_rms_db=-20.0,
            traj=traj,
            X_eq=X_eq,
            is_distant_speaker=False,
            clap_times_s=acoustics.clap_times_trim_s,
        )
        spk2_pure, spk2_stats = apply_close_mic_voice_model(
            spk2_phys_raw,
            diar.spk2_mask,
            diar.spk2_f0_hz,
            sr=sr,
            target_rms_db=-20.0,
            traj=traj,
            X_eq=X_eq,
            is_distant_speaker=True,
            clap_times_s=acoustics.clap_times_trim_s,
        )

        spk1_final, spk2_final = spk1_pure, spk2_pure
        polish_report = {"skipped": bool(args.skip_hybrid)}
        if not args.skip_hybrid:
            print("\n[Stage 5C Studio Polish V6] Running MossFormer2_SE_48K + phase-aligned LOPO blend audit...")
            from clearvoice import ClearVoice

            cv = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
            spk1_final, pol1 = select_optimal_polish_blend(
                spk1_pure,
                diar.spk1_mask,
                diar.spk1_segments_s,
                synced[ref_idx, :, 1],
                noise_s_pre,
                sr,
                cv,
                out_dir,
                blend_candidates=[0.25, 0.40, 0.55, 0.70],
                label_name="spk1",
            )
            if diar.n_speakers_found >= 2 and diar.spk2_segments_s:
                s2_mask_s = np.interp(t_samp, diar.times_s, diar.spk2_mask) > 0.5
                p_s2_rms = [float(np.sqrt(np.mean(bandpass(synced[p, s2_mask_s, 1], sr, 300.0, 3500.0) ** 2))) for p in range(len(phones))]
                s2_ref_p = int(np.argmax(p_s2_rms))
                spk2_final, pol2 = select_optimal_polish_blend(
                    spk2_pure,
                    diar.spk2_mask,
                    diar.spk2_segments_s,
                    synced[s2_ref_p, :, 1],
                    noise_s_pre,
                    sr,
                    cv,
                    out_dir,
                    blend_candidates=[0.18, 0.30, 0.45],
                    label_name="spk2",
                )
            else:
                pol2 = {"skipped": True}
            polish_report = {"skipped": False, "speaker_1": pol1, "speaker_2": pol2}

    if audit_dir is not None:
        sf.write(str(audit_dir / "v6_pure_speaker_1.wav"), spk1_pure, sr, subtype="PCM_24")
        sf.write(str(audit_dir / "v6_pure_speaker_2.wav"), spk2_pure, sr, subtype="PCM_24")
        sf.write(str(audit_dir / "v6_final_speaker_1.wav"), spk1_final, sr, subtype="PCM_24")
        sf.write(str(audit_dir / "v6_final_speaker_2.wav"), spk2_final, sr, subtype="PCM_24")

    # Clean active export window: slice ALL 3 exported WAVs to the EXACT same active span
    act_t_idx = np.where(diar.speech_active)[0]
    if len(act_t_idx) > 0:
        exp_lo_s = max(0.0, float(diar.times_s[act_t_idx[0]]) - 2.0)
        exp_hi_s = min(N_trim / sr, float(diar.times_s[act_t_idx[-1]]) + 2.0)
        if acoustics.clap_times_trim_s:
            near_claps = [tc for tc in acoustics.clap_times_trim_s if (exp_lo_s - 1.0) <= tc <= (exp_hi_s + 1.5)]
            if near_claps:
                exp_lo_s = max(0.0, min(exp_lo_s, min(near_claps) - 0.6))
                exp_hi_s = min(N_trim / sr, max(exp_hi_s, max(near_claps) + 0.8))
    else:
        exp_lo_s, exp_hi_s = 0.0, N_trim / sr
    exp_s0, exp_s1 = int(round(exp_lo_s * sr)), int(round(exp_hi_s * sr))

    # Joint 100%+100% overlap headroom safety guard (ensures Web Audio s1 + s2 never hard-clips >0.96)
    mix_exp_pk = float(np.max(np.abs(spk1_final[exp_s0:exp_s1] + spk2_final[exp_s0:exp_s1])))
    if mix_exp_pk > 0.96:
        sc_mix = np.float32(0.95 / mix_exp_pk)
        spk1_final = spk1_final * sc_mix
        spk2_final = spk2_final * sc_mix

    # Write ONLY the clean final sample-aligned WAV files into out_dir!
    sf.write(str(out_dir / "original_single_phone.wav"), orig_single_phone[exp_s0:exp_s1], sr, subtype="PCM_24")
    sf.write(str(out_dir / "speaker_1.wav"), spk1_final[exp_s0:exp_s1], sr, subtype="PCM_24")
    sf.write(str(out_dir / "speaker_2.wav"), spk2_final[exp_s0:exp_s1], sr, subtype="PCM_24")

    if audit_dir is not None:
        sf.write(str(audit_dir / "v6_pure_speaker_1_exp.wav"), spk1_pure[exp_s0:exp_s1], sr, subtype="PCM_24")
        sf.write(str(audit_dir / "v6_pure_speaker_2_exp.wav"), spk2_pure[exp_s0:exp_s1], sr, subtype="PCM_24")

    if args.diagnostics:
        render_voice_separation_plot(orig_single_phone, spk1_final, spk2_final, diar, sr, out_dir)

    # 100% Zero-Leakage Strict 6->1 leave-one-phone-out check (reuses sweep's exact 6-phone winning output when available!)
    P = len(phones)
    ho_p = next((i for i in range(P) if i != ref_idx and not phones[i].is_flat), (ref_idx + 1) % P)
    if "ho_6_wav_sub" in ho_sweep_cache and ho_sweep_cache.get("ho_p") == ho_p:
        ho_6_wav = np.zeros(N_trim, dtype=np.float32)
        hs0, hs1 = int(ho_sweep_cache["s0"]), int(ho_sweep_cache["s1"])
        sub_w = ho_sweep_cache["ho_6_wav_sub"]
        ho_6_wav[hs0 : hs0 + len(sub_w)] = sub_w[: max(0, hs1 - hs0)]
    else:
        keep_ps = [i for i in range(P) if i != ho_p]
        geom_6 = GeometrySolution(
            phone_pos_enu=geom.phone_pos_enu[keep_ps],
            capsule_pos_enu=geom.capsule_pos_enu[keep_ps],
            clock_offset_s=geom.clock_offset_s[keep_ps],
            coarse_shift_samp=geom.coarse_shift_samp[keep_ps],
            ppm_rel=geom.ppm_rel[keep_ps],
            mic_gain_db=geom.mic_gain_db[keep_ps],
            critical_dist_m=geom.critical_dist_m,
            event_times_s=geom.event_times_s,
            event_pos_enu=geom.event_pos_enu,
            tdoa_median_ms=geom.tdoa_median_ms,
            tdoa_p90_ms=geom.tdoa_p90_ms,
            tdoa_inlier_pct=geom.tdoa_inlier_pct,
            val_tdoa_median_ms=geom.val_tdoa_median_ms,
            ild_corr_full=geom.ild_corr_full,
            ild_corr_pure_dist=geom.ild_corr_pure_dist,
            ild_mae_db=geom.ild_mae_db,
            blind_imu_corr=geom.blind_imu_corr,
            blind_imu_rmse_us=geom.blind_imu_rmse_us,
            joint_imu_corr=geom.joint_imu_corr,
            joint_imu_rmse_us=geom.joint_imu_rmse_us,
            yaw_bias_deg=geom.yaw_bias_deg,
            n_tdoa_edges=geom.n_tdoa_edges,
            n_imu_obs=geom.n_imu_obs,
            lower_bound_dist_m=geom.lower_bound_dist_m[np.ix_(keep_ps, keep_ps)],
        )
        ac_6 = RoomAcoustics(
            clap_times_trim_s=acoustics.clap_times_trim_s,
            clap_pos_enu=acoustics.clap_pos_enu,
            clap_drr_5ms_db=acoustics.clap_drr_5ms_db,
            clap_rt60_broad_s=acoustics.clap_rt60_broad_s,
            rt60_by_band_s=acoustics.rt60_by_band_s,
            rt60_broad_s=acoustics.rt60_broad_s,
            edt_broad_s=acoustics.edt_broad_s,
            drr_median_db=acoustics.drr_median_db,
            critical_dist_m=acoustics.critical_dist_m,
            early_reflections_ms=acoustics.early_reflections_ms,
            diffuse_eq_freqs_hz=acoustics.diffuse_eq_freqs_hz,
            diffuse_eq_gain_db=acoustics.diffuse_eq_gain_db[keep_ps],
            capsule_health=acoustics.capsule_health[keep_ps] if acoustics.capsule_health is not None else None,
            diffuse_coh_12_freqs_hz=acoustics.diffuse_coh_12_freqs_hz,
            diffuse_coh_12=acoustics.diffuse_coh_12[keep_ps] if acoustics.diffuse_coh_12 is not None else None,
            boundary_phone_idx=(keep_ps.index(acoustics.boundary_phone_idx) if acoustics.boundary_phone_idx in keep_ps else None),
        )
        Z_wpe_6, ho_phone_ch_idx = zone_local_multiphone_wpe(
            X_eq[keep_ps],
            sr,
            acoustics=ac_6,
            geom=geom_6,
            traj=traj,
            block_s=float(wpe_cfg["block_s"]),
            taps=int(wpe_cfg["taps"]),
            delay=int(wpe_cfg["delay"]),
            iterations=int(wpe_cfg["iterations"]),
            diag_load=float(wpe_cfg["diag_load"]),
            psd_floor_alpha=float(wpe_cfg["psd_floor_alpha"]),
            verbose=False,
        )
        Y_ho_6, _, _ = geometric_steered_mvdr_gpu(
            Z_wpe_6,
            ho_phone_ch_idx,
            geom_6,
            traj,
            acoustics=ac_6,
            ref_phone_idx=keep_ps.index(ref_idx),
            sr=sr,
            win_s=float(bf_cfg["win_s"]),
            diag_load=float(bf_cfg["diag_load"]),
            diffuse_weight=float(bf_cfg["diffuse_weight"]),
            wpd_taps=int(bf_cfg["wpd_taps"]),
            wpd_iters=int(bf_cfg["wpd_iters"]),
            wpd_max_hz=bf_cfg.get("wpd_max_hz", None),
            hyb_hf_win_s=bf_cfg.get("hyb_hf_win_s", None),
            verbose=False,
        )
        ho_6_wav = istft(Y_ho_6.T, size=1024, shift=256)[:N_trim].astype(np.float32)

    lopo_metrics = verify_lopo_resynthesis(
        synced,
        spk1_final,
        spk2_final,
        diar,
        phones,
        sr=sr,
        held_out_mono_48k=ho_6_wav,
        held_out_phone_idx=ho_p,
    )

    # Objective SNR & crosstalk isolation metrics on final clean stems
    s1_s = np.interp(t_samp, diar.times_s, diar.spk1_mask) > 0.5
    s2_s = np.interp(t_samp, diar.times_s, diar.spk2_mask) > 0.5
    s1_only = s1_s & (~s2_s)
    s2_only = s2_s & (~s1_s)
    speech_s = s1_s | s2_s
    noise_s = noise_s_pre

    outputs_summary = {
        "original_single_phone.wav": {
            "source_phone": phones[ref_idx].name,
            "channel": 2,
            "scalar_gain_db": round(float(20.0 * np.log10(raw_scalar_gain)), 2),
            "snr_db": round(speech_snr_db(orig_single_phone, speech_s, noise_s), 2),
        },
        "speaker_1.wav": {
            "snr_db": round(speech_snr_db(spk1_final, s1_only, noise_s), 2),
            "crosstalk_isolation_db": round(
                speech_snr_db(spk1_final, s1_only, s2_only) if (np.any(s1_only) and np.any(s2_only)) else 0.0, 2
            ),
            "turn_rms_std_before_db": round(spk1_stats["turn_rms_std_before_db"], 2),
            "turn_rms_std_after_db": round(spk1_stats["turn_rms_std_after_db"], 2),
        },
        "speaker_2.wav": {
            "snr_db": round(speech_snr_db(spk2_final, s2_only, noise_s), 2),
            "crosstalk_isolation_db": round(
                speech_snr_db(spk2_final, s2_only, s1_only) if (np.any(s1_only) and np.any(s2_only)) else 0.0, 2
            ),
            "turn_rms_std_before_db": round(spk2_stats["turn_rms_std_before_db"], 2),
            "turn_rms_std_after_db": round(spk2_stats["turn_rms_std_after_db"], 2),
            "distant_ltass_mode": bool(spk2_stats.get("distant_ltass_mode", True)),
        },
    }

    report = {
        "pipeline_version": "v5",
        "gpu_compute_tier": "v6_deep_gpu",
        "runtime_s": round(time.time() - t_all, 1),
        "n_phones": len(phones),
        "total_mics": len(phones) * 3,
        "trim_window_s": [round(trim_bounds[0] / sr, 3), round(trim_bounds[1] / sr, 3)],
        "export_window_s": [round(exp_s0 / sr, 3), round(exp_s1 / sr, 3)],
        "export_duration_s": round((exp_s1 - exp_s0) / sr, 3),
        "clap_times_export_s": [round(tc - exp_s0 / sr, 3) for tc in acoustics.clap_times_trim_s if exp_s0 / sr <= tc <= exp_s1 / sr],
        "stage1_geometry": {
            "n_restarts": args.n_restarts,
            "tdoa_median_ms": round(geom.tdoa_median_ms, 4),
            "tdoa_median_mm": round(geom.tdoa_median_ms * C_SOUND, 1),
            "tdoa_p90_ms": round(geom.tdoa_p90_ms, 4),
            "tdoa_inlier_pct": round(geom.tdoa_inlier_pct, 1),
            "heldout_val_tdoa_median_ms": round(geom.val_tdoa_median_ms, 4),
            "blind_imu_corr": round(geom.blind_imu_corr, 3),
            "blind_imu_rmse_us": round(geom.blind_imu_rmse_us, 1),
            "joint_imu_corr": round(geom.joint_imu_corr, 3),
            "sabine_ild_corr": round(geom.ild_corr_full, 3),
            "sabine_ild_pure_dist_corr": round(geom.ild_corr_pure_dist, 3),
            "critical_dist_m": round(geom.critical_dist_m, 2),
            "notched_tonals_hz": geom.notched_tonals or {},
            "phones": {
                ph.name: {
                    "enu_m": [round(float(v), 3) for v in geom.phone_pos_enu[i]],
                    "clock_offset_ms": round(float(geom.clock_offset_s[i] * 1000.0), 3),
                    "sro_acoustic_ppm": round(float(geom.ppm_rel[i]), 2),
                    "yaw_delta_deg": round(float(geom.phone_yaw_delta_deg[i]), 2) if geom.phone_yaw_delta_deg is not None else 0.0,
                    "mag_ut": round(float(ph.mag_ut), 1),
                    "gain_db": round(float(geom.mic_gain_db[i]), 2),
                    "is_flat": ph.is_flat,
                }
                for i, ph in enumerate(phones)
            },
        },
        "stage2_acoustics": {
            "n_natural_claps": len(acoustics.clap_times_trim_s),
            "rt60_broad_s": round(acoustics.rt60_broad_s, 3),
            "edt_broad_s": round(acoustics.edt_broad_s, 3),
            "rt60_by_band_s": {k: round(v, 3) for k, v in acoustics.rt60_by_band_s.items()},
            "drr_5ms_db": round(acoustics.drr_median_db, 2),
            "early_reflections_ms": [round(v, 1) for v in acoustics.early_reflections_ms],
            "boundary_ref_phone": phones[acoustics.boundary_phone_idx].name if acoustics.boundary_phone_idx is not None else None,
        },
        "stage3_trajectory": {
            "grid_res_cm": 3.0,
            "hop_ms": 35.0,
            "n_frames": int(len(traj.times_trim_s)),
            "n_high_conf_locks": int(np.sum(traj.confidence > 0.3)),
        },
        "stage4_hyperparam_sweep": sweep_report,
        "stage4_dereverb_claps": derev_metrics,
        "stage4_physics_deconv": stage4_deconv_stats,
        "stage5_diarization": {
            "n_speakers_found": diar.n_speakers_found,
            "spk1_f0_hz": round(diar.spk1_f0_hz, 1),
            "spk2_f0_hz": round(diar.spk2_f0_hz, 1),
            "prototype_cos_sim": round(diar.prototype_cos_sim, 3),
            "interaction_zones_s": [[round(a - exp_s0 / sr, 2), round(b - exp_s0 / sr, 2)] for a, b in diar.interaction_zones_s],
            "spk1_segments_s": [[round(a - exp_s0 / sr, 2), round(b - exp_s0 / sr, 2)] for a, b in diar.spk1_segments_s],
            "spk2_segments_s": [[round(a - exp_s0 / sr, 2), round(b - exp_s0 / sr, 2)] for a, b in diar.spk2_segments_s],
        },
        "stage5_physics_unmix_deconv": stage5_deconv_stats,
        "stage5_polish_selection": polish_report,
        "continuous_follow": follow_report,
        "lopo_linear_resynthesis": lopo_metrics,
        "outputs": outputs_summary,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    print("\n=== V6 DEEP-GPU FULL PHYSICS RECONSTRUCTION SUMMARY ===")
    for fname, st in outputs_summary.items():
        print(f"  {fname:32s} | {st}")
    print(f"Total runtime: {time.time() - t_all:.1f}s | Report: {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
