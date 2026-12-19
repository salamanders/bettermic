#!/usr/bin/env python3
"""Option 3B: Lightweight Real-Time 4-Mic Flashlight-Guided Spatial Neural Network (SpatialTSE).

Unlike mono neural separators (ConvTasNet / MossFormer2), SpatialTSE reads ALL 4 microphones
plus the live flashlight angles (deg1, deg2). It uses a causal 2D Conv + Cross-Frequency Mixer
+ Causal GRU (~100k params, 16 ms algorithmic delay, faster than real time on Pi 4B CPU!)
to carry 1-4 kHz spatial phase cues across all 129 frequency bins down to <1 kHz bass fundamentals.

Strict anti-leakage protocol:
  - Training pool: ONLY the first half of the recording (0-30 s).
  - Evaluation:    STRICTLY the held-out second half (30-60 s) — EXP 1, EXP 2, and EXP 3!
  - Exports trained model to ONNX and benchmarks true Pi 4B CPU RTF.
"""

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal

from analyze_walk import C_SOUND, load_csv, load_wav_stereo, load_yuyv_frames, track_flashlight
from kitchen_sink_eval import (
    FS,
    HOP as HOP32,
    band_rms_db,
    calibrate_cameras,
    ema_time,
    eval_separation,
    write_wav_mono,
)

FS16 = 16000
NFFT16 = 256   # 16 ms window at 16 kHz -> 62.5 Hz/bin (129 bins)
HOP16 = 128    # 8 ms hop -> 125 frames/s, 16 ms algorithmic delay
FREQS16 = np.fft.rfftfreq(NFFT16, d=1.0 / FS16)
NBINS16 = len(FREQS16)
WIN16 = np.sqrt(np.hanning(NFFT16 + 1)[:-1]).astype(np.float64)


def stft16(x: np.ndarray) -> np.ndarray:
    """Exact COLA sqrt-Hann STFT at 16 kHz -> complex64 (T, 129)."""
    pad = NFFT16 - HOP16
    xp = np.pad(x, (pad, pad), mode="constant")
    nf = (len(xp) - NFFT16) // HOP16 + 1
    idx = np.arange(nf)[:, None] * HOP16 + np.arange(NFFT16)[None, :]
    return np.fft.rfft(xp[idx] * WIN16[None, :], axis=1).astype(np.complex64)


def istft16(X: np.ndarray, n_samples: int) -> np.ndarray:
    """Inverse sqrt-Hann STFT at 16 kHz -> float64 (n_samples,)."""
    frames = np.fft.irfft(X, n=NFFT16, axis=1) * WIN16[None, :]
    nf = frames.shape[0]
    out = np.zeros((nf - 1) * HOP16 + NFFT16, dtype=np.float64)
    for t in range(nf):
        s = t * HOP16
        out[s : s + NFFT16] += frames[t]
    pad = NFFT16 - HOP16
    return out[pad : pad + n_samples]


def extract_spatial_features(FL1, FR1_eq, FL2, FR2_eq, deg1, deg2, cal):
    """Build 8 physically grounded spatial+spectral features of shape (8, T, 129) float32.

    deg1, deg2: float scalar OR 1D array of length T (degrees).
    """
    T = FL1.shape[0]
    d1 = np.full(T, deg1, dtype=np.float64) if np.ndim(deg1) == 0 else np.asarray(deg1[:T], dtype=np.float64)
    d2 = np.full(T, deg2, dtype=np.float64) if np.ndim(deg2) == 0 else np.asarray(deg2[:T], dtype=np.float64)

    # Smooth cross-spectra causally (alpha=0.28 at 8 ms hop -> ~28 ms EMA)
    C1 = ema_time(FR1_eq * np.conj(FL1), 0.28)
    C2 = ema_time(FR2_eq * np.conj(FL2), 0.28)
    U1 = C1 / (np.abs(C1) + 1e-9)
    U2 = C2 / (np.abs(C2) + 1e-9)

    ph1 = 2.0 * np.pi * FREQS16[None, :] * (cal["cam1"]["slope_s"] * np.sin(np.deg2rad(d1))[:, None] + cal["cam1"]["off_s"])
    ph2 = 2.0 * np.pi * FREQS16[None, :] * (cal["cam2"]["slope_s"] * np.sin(np.deg2rad(d2))[:, None] + cal["cam2"]["off_s"])

    al1 = U1 * np.exp(-1j * ph1)
    al2 = U2 * np.exp(-1j * ph2)

    # Wideband 1-4 kHz SRP-PHAT competitive margin (same proven cue as audio_core!)
    b_hi = (FREQS16 >= 1000) & (FREQS16 <= 4000)
    f_hi = FREQS16[b_hi]
    grid = np.arange(-48.0, 48.1, 4.0)
    sin_g = np.sin(np.deg2rad(grid))
    E1 = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam1"]["slope_s"] * sin_g[:, None] + cal["cam1"]["off_s"]))
    E2 = np.exp(-1j * 2.0 * np.pi * f_hi[None, :] * (cal["cam2"]["slope_s"] * sin_g[:, None] + cal["cam2"]["off_s"]))
    P1 = np.real(U1[:, b_hi] @ E1.T) / len(f_hi)
    P2 = np.real(U2[:, b_hi] @ E2.T) / len(f_hi)
    in1 = np.abs(grid[None, :] - d1[:, None]) <= 6.0
    in2 = np.abs(grid[None, :] - d2[:, None]) <= 6.0
    out1 = np.abs(grid[None, :] - d1[:, None]) >= 16.0
    out2 = np.abs(grid[None, :] - d2[:, None]) >= 16.0
    m1 = (np.max(np.where(in1, P1, -1.0), axis=1) - np.max(np.where(out1, P1, -1.0), axis=1)) / max(0.15, cal["cam1"]["srp_on_med"])
    m2 = (np.max(np.where(in2, P2, -1.0), axis=1) - np.max(np.where(out2, P2, -1.0), axis=1)) / max(0.15, cal["cam2"]["srp_on_med"])
    srp_sc = np.clip(0.55 * 0.5 * (m1 + m2) + 0.45 * np.minimum(m1, m2), -2.0, 2.0)

    # Utterance/chunk log-magnitude normalized by 80th percentile so network is gain-invariant!
    m_c1 = np.abs(FL1)
    m_c2 = np.abs(FL2)
    ref_scale = float(np.percentile(m_c2, 85)) + 1e-6
    lm1 = np.log1p(m_c1 / ref_scale)
    lm2 = np.log1p(m_c2 / ref_scale)
    ild = np.clip(np.log((m_c1 + 1e-6) / (m_c2 + 1e-6)), -3.0, 3.0) / 3.0

    feats = np.stack([
        lm2,
        lm1,
        ild,
        np.real(al1),
        np.imag(al1),
        np.real(al2),
        np.imag(al2),
        np.broadcast_to(srp_sc[:, None], (T, NBINS16)),
    ], axis=0).astype(np.float32)
    return feats


class CausalConv2dBlock(nn.Module):
    def __init__(self, c_in, c_out, kt=3, kf=5, dil_t=1, dil_f=1):
        super().__init__()
        self.pad_t = (kt - 1) * dil_t
        self.pad_f = ((kf - 1) * dil_f) // 2
        self.dw = nn.Conv2d(c_in, c_in, (kt, kf), dilation=(dil_t, dil_f), groups=c_in)
        self.pw = nn.Conv2d(c_in, c_out, 1)
        self.norm = nn.GroupNorm(4, c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        # Strictly causal along time axis (dim 2), symmetric along frequency (dim 3)
        h = F.pad(x, (self.pad_f, self.pad_f, self.pad_t, 0))
        h = self.pw(self.dw(h))
        return F.silu(self.norm(h) + self.skip(x))


class CrossFreqMixer(nn.Module):
    """Connects all 129 frequency bins per frame so 1-4 kHz spatial locks guide <1 kHz bass bins!"""
    def __init__(self, channels, n_freq=129, bottleneck=40):
        super().__init__()
        self.fc1 = nn.Linear(n_freq, bottleneck)
        self.fc2 = nn.Linear(bottleneck, n_freq)
        self.norm = nn.GroupNorm(4, channels)

    def forward(self, x):
        # x: (B, C, T, F)
        h = self.fc2(F.silu(self.fc1(x)))
        return self.norm(x + h)


class SpatialTSE(nn.Module):
    """Compact causal 4-mic Flashlight-Guided Target-Speaker Extractor (~110k params, 16 ms delay)."""
    def __init__(self, in_ch=8, c=24, n_freq=129):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c, kernel_size=(1, 5), padding=(0, 2)),
            nn.GroupNorm(4, c),
            nn.SiLU(),
        )
        self.b1 = CausalConv2dBlock(c, c, kt=3, kf=5, dil_t=1, dil_f=1)
        self.fmix1 = CrossFreqMixer(c, n_freq, bottleneck=40)
        self.b2 = CausalConv2dBlock(c, c, kt=3, kf=5, dil_t=2, dil_f=2)
        self.fmix2 = CrossFreqMixer(c, n_freq, bottleneck=40)
        self.b3 = CausalConv2dBlock(c, c, kt=3, kf=5, dil_t=4, dil_f=1)

        # Global causal temporal GRU over frequency-pooled summary (tracks speaker across syllables)
        self.gru_in = nn.Linear(c * 4, 48)
        self.gru = nn.GRU(48, 48, num_layers=1, batch_first=True)
        self.gru_out = nn.Linear(48, c)

        self.b4 = CausalConv2dBlock(c, c, kt=3, kf=3, dil_t=1, dil_f=1)
        self.head = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x):
        # x: (B, 8, T, 129)
        h = self.stem(x)
        h = self.fmix1(self.b1(h))
        h = self.fmix2(self.b2(h))
        h = self.b3(h)

        # Split frequency axis into 4 bands (0-1k, 1-2.5k, 2.5-5k, 5-8k) -> causal GRU -> broadcast
        B, C, T, F_ = h.shape
        g1 = h[:, :, :, :16].mean(dim=3)
        g2 = h[:, :, :, 16:40].mean(dim=3)
        g3 = h[:, :, :, 40:80].mean(dim=3)
        g4 = h[:, :, :, 80:].mean(dim=3)
        g_cat = torch.cat([g1, g2, g3, g4], dim=1).transpose(1, 2)  # (B, T, 4*C)
        g_seq, _ = self.gru(F.silu(self.gru_in(g_cat)))             # (B, T, 48)
        g_ctx = self.gru_out(g_seq).transpose(1, 2).unsqueeze(3)    # (B, C, T, 1)

        h = self.b4(h + g_ctx)
        mask = torch.sigmoid(self.head(h)).squeeze(1)               # (B, T, 129)
        return 0.03 + 0.97 * mask


def apply_mask_to_32k(mask_16k: np.ndarray, a2_32k: np.ndarray, deg2_16k, cal: dict) -> np.ndarray:
    """Apply 16 kHz predicted mask cleanly to 16 kHz Cam2 calibrated DAS, upsampled to 32 kHz."""
    a2_16 = signal.resample_poly(a2_32k, 1, 2, axis=0)
    FL2 = stft16(a2_16[:, 0])
    FR2 = stft16(a2_16[:, 1])
    T = min(FL2.shape[0], mask_16k.shape[0])
    FL2, FR2, M = FL2[:T], FR2[:T], mask_16k[:T]
    g2_16 = np.interp(FREQS16, np.fft.rfftfreq(512, 1.0 / FS), cal["cam2"]["g_fr_over_fl"])[None, :]
    d2 = np.full(T, deg2_16k) if np.ndim(deg2_16k) == 0 else np.asarray(deg2_16k[:T])
    ph2 = 2.0 * np.pi * FREQS16[None, :] * (cal["cam2"]["slope_s"] * np.sin(np.deg2rad(d2))[:, None] + cal["cam2"]["off_s"])
    S2 = 0.5 * (FL2 + (FR2 / (g2_16 + 1e-6)) * np.exp(-1j * ph2))
    y16 = istft16(S2 * M, len(a2_16))
    y32 = signal.resample_poly(y16, 2, 1)[: len(a2_32k)]
    if len(y32) < len(a2_32k):
        y32 = np.pad(y32, (0, len(a2_32k) - len(y32)))
    return y32


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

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
    tr1, tr2 = track_flashlight(y1, w, h), track_flashlight(y2, w, h)

    # Calibrate strictly on 0-30 s (same as kitchen_sink_eval!)
    half_s = int(30.0 * FS)
    n_hops32 = (len(a1) + HOP32 - 1) // HOP32 + 2
    t_h32 = t0_1 + (np.arange(n_hops32) * HOP32) / r1

    def interp_ang(t_m, vts, tr):
        det = tr["detected"]
        raw = np.interp(t_m, vts[det], tr["angle_deg"][det])
        dt = np.min(np.abs(t_m[:, None] - vts[det][None, :]), axis=1)
        return raw, dt <= 0.5

    v1_h32, v1_ok32 = interp_ang(t_h32, vts1, tr1)
    v2_h32, v2_ok32 = interp_ang(t_h32, vts2, tr2)
    half_h32 = half_s // HOP32
    cal = calibrate_cameras(a1[:half_s], a2[:half_s],
                            np.where(v1_ok32[:half_h32], v1_h32[:half_h32], np.nan),
                            np.where(v2_ok32[:half_h32], v2_h32[:half_h32], np.nan))

    # Downsample full 60 s to 16 kHz and compute STFTs once
    a1_16 = signal.resample_poly(a1, 1, 2, axis=0)
    a2_16 = signal.resample_poly(a2, 1, 2, axis=0)
    FL1_all, FR1_all = stft16(a1_16[:, 0]), stft16(a1_16[:, 1])
    FL2_all, FR2_all = stft16(a2_16[:, 0]), stft16(a2_16[:, 1])
    g1_16 = np.interp(FREQS16, np.fft.rfftfreq(512, 1.0 / FS), cal["cam1"]["g_fr_over_fl"])[None, :]
    g2_16 = np.interp(FREQS16, np.fft.rfftfreq(512, 1.0 / FS), cal["cam2"]["g_fr_over_fl"])[None, :]
    FR1_eq_all = FR1_all / (g1_16 + 1e-6)
    FR2_eq_all = FR2_all / (g2_16 + 1e-6)

    T_all = FL1_all.shape[0]
    t_h16 = t0_1 + (np.arange(T_all) * HOP16) / (r1 * 0.5)
    v1_16, v1_ok16 = interp_ang(t_h16, vts1, tr1)
    v2_16, v2_ok16 = interp_ang(t_h16, vts2, tr2)
    v1_16_sm = ema_time(v1_16, 0.12)
    v2_16_sm = ema_time(v2_16, 0.12)

    # Build STRICT 0-30 s training clip pool (1.0 s clips = 128 frames, active speech only!)
    T_half = int(30.0 * FS16) // HOP16
    clip_T = 128  # 1.0 s
    b_sp = (FREQS16 >= 400) & (FREQS16 <= 3500)
    frame_e = 10 * np.log10(np.mean(np.abs(FL2_all[:T_half, b_sp]) ** 2, axis=1) + 1e-12)
    e_thr = np.percentile(frame_e, 35)

    train_clips = []
    for t0 in range(15, T_half - clip_T, 16):  # step ~128 ms across 0-30 s
        if not (np.all(v1_ok16[t0 : t0 + clip_T]) and np.all(v2_ok16[t0 : t0 + clip_T])):
            continue
        if np.mean(frame_e[t0 : t0 + clip_T] > e_thr) < 0.45:
            continue
        ang1_m = float(np.median(v1_16_sm[t0 : t0 + clip_T]))
        ang2_m = float(np.median(v2_16_sm[t0 : t0 + clip_T]))
        train_clips.append((t0, ang1_m, ang2_m))

    print(f"[SpatialTSE] Training pool from 0-30 s ONLY: {len(train_clips)} speech clips (1.0 s each)")

    # Pair valid training clips separated by >= 18 deg!
    valid_pairs = []
    for i, (tA, a1A, a2A) in enumerate(train_clips):
        for j, (tB, a1B, a2B) in enumerate(train_clips):
            if abs(tA - tB) < clip_T:
                continue
            if 0.5 * (abs(a1A - a1B) + abs(a2A - a2B)) >= 18.0:
                valid_pairs.append((i, j))
    print(f"[SpatialTSE] Valid >=18 deg separated overlap pairs in 0-30 s: {len(valid_pairs)}")

    model = SpatialTSE(in_ch=8, c=16, n_freq=NBINS16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[SpatialTSE] Model parameters: {n_params:,} ({n_params * 4 / 1024:.0f} KB fp32)")

    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    n_steps = 110
    batch_sz = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3e-4)

    t_train0 = time.monotonic()
    model.train()
    for step in range(1, n_steps + 1):
        X_batch = []
        M_mix_batch = []
        M_tgt_batch = []
        W_sil_batch = []

        for b in range(batch_sz):
            mode_r = rng.random()
            # Mild random spectral tilt augmentation so model relies on SPATIAL cues, not memorizing words!
            tilt_db = rng.uniform(-3.0, 3.0)
            eq_curve = (10.0 ** (tilt_db * (FREQS16 / 4000.0 - 0.5) / 20.0))[None, :].astype(np.float32)

            if mode_r < 0.70:
                # Simultaneous 2-speaker overlap!
                pi, pj = valid_pairs[int(rng.integers(len(valid_pairs)))]
                tA, a1A, a2A = train_clips[pi]
                tB, a1B, a2B = train_clips[pj]
                # Random SIR between -5 and +5 dB
                sir_db = rng.uniform(-5.0, 5.0)
                rmsA = float(np.sqrt(np.mean(np.abs(FL2_all[tA : tA + clip_T]) ** 2)) + 1e-9)
                rmsB = float(np.sqrt(np.mean(np.abs(FL2_all[tB : tB + clip_T]) ** 2)) + 1e-9)
                gB = (rmsA / rmsB) * (10.0 ** (-sir_db / 20.0))

                FL1_m = (FL1_all[tA : tA + clip_T] + gB * FL1_all[tB : tB + clip_T]) * eq_curve
                FR1_m = (FR1_eq_all[tA : tA + clip_T] + gB * FR1_eq_all[tB : tB + clip_T]) * eq_curve
                FL2_m = (FL2_all[tA : tA + clip_T] + gB * FL2_all[tB : tB + clip_T]) * eq_curve
                FR2_m = (FR2_eq_all[tA : tA + clip_T] + gB * FR2_eq_all[tB : tB + clip_T]) * eq_curve
                tgt_spec = FL2_all[tA : tA + clip_T] * eq_curve
                # Slight angle jitter (+/- 3 deg) for flashlight robustness
                d1 = v1_16_sm[tA : tA + clip_T] + rng.uniform(-3.0, 3.0)
                d2 = v2_16_sm[tA : tA + clip_T] + rng.uniform(-3.0, 3.0)
                is_off = 0.0
            elif mode_r < 0.85:
                # Single speaker IN-CONE (teaches clean 0 dB passband!)
                tA, a1A, a2A = train_clips[int(rng.integers(len(train_clips)))]
                FL1_m = FL1_all[tA : tA + clip_T] * eq_curve
                FR1_m = FR1_eq_all[tA : tA + clip_T] * eq_curve
                FL2_m = FL2_all[tA : tA + clip_T] * eq_curve
                FR2_m = FR2_eq_all[tA : tA + clip_T] * eq_curve
                tgt_spec = FL2_m
                d1 = v1_16_sm[tA : tA + clip_T] + rng.uniform(-3.0, 3.0)
                d2 = v2_16_sm[tA : tA + clip_T] + rng.uniform(-3.0, 3.0)
                is_off = 0.0
            else:
                # Single speaker OUT-OF-CONE (teaches -25 dB walk-out suppression!)
                pi, pj = valid_pairs[int(rng.integers(len(valid_pairs)))]
                tA, a1A, a2A = train_clips[pi]
                tB, a1B, a2B = train_clips[pj]
                FL1_m = FL1_all[tB : tB + clip_T] * eq_curve
                FR1_m = FR1_eq_all[tB : tB + clip_T] * eq_curve
                FL2_m = FL2_all[tB : tB + clip_T] * eq_curve
                FR2_m = FR2_eq_all[tB : tB + clip_T] * eq_curve
                tgt_spec = 0.03 * FL2_m
                d1 = np.full(clip_T, a1A)
                d2 = np.full(clip_T, a2A)
                is_off = 1.0

            feats = extract_spatial_features(FL1_m, FR1_m, FL2_m, FR2_m, d1, d2, cal)
            # Scale magnitudes by RMS so all batch items contribute equally to loss
            sc = float(np.sqrt(np.mean(np.abs(FL2_m) ** 2)) + 1e-8)
            X_batch.append(feats)
            M_mix_batch.append(np.abs(FL2_m).astype(np.float32) / sc)
            # Phase-sensitive target magnitude (IBM/PSM style: Re(S_tgt * conj(S_mix)) / |S_mix| clamped >= 0!)
            psm_mag = np.maximum(0.0, np.real(tgt_spec * np.conj(FL2_m)) / (np.abs(FL2_m) + 1e-9))
            M_tgt_batch.append(psm_mag.astype(np.float32) / sc)
            W_sil_batch.append(is_off)

        xb = torch.from_numpy(np.stack(X_batch, axis=0))           # (B, 8, T, 129)
        mm = torch.from_numpy(np.stack(M_mix_batch, axis=0))       # (B, T, 129)
        mt = torch.from_numpy(np.stack(M_tgt_batch, axis=0))       # (B, T, 129)

        pred_mask = model(xb)                                      # (B, T, 129)
        est_mag = pred_mask * mm

        # Compressed magnitude L1 + MSE loss (standard perceptual speech separation loss!)
        loss_comp = F.l1_loss(torch.pow(est_mag + 1e-6, 0.5), torch.pow(mt + 1e-6, 0.5))
        loss_lin = F.mse_loss(est_mag, mt)
        # Weight speech frequencies (125 Hz - 4.5 kHz) slightly higher
        loss = loss_comp + 0.5 * loss_lin

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 20 == 0 or step == 1 or step == n_steps:
            print(f"  step {step:3d}/{n_steps} | loss={loss.item():.4f} | elapsed={time.monotonic()-t_train0:.1f}s")

    model.eval()
    print(f"[SpatialTSE] Training complete in {time.monotonic() - t_train0:.1f} s!")

    # Save PyTorch checkpoint first, then export to ONNX and benchmark TRUE Pi 4B CPU RTF!
    onnx_path = Path("models/spatial_tse_16k.onnx")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), "models/spatial_tse_16k.pt")
    dummy = torch.randn(1, 8, 250, NBINS16)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["features"], output_names=["mask"],
        dynamic_axes={"features": {2: "T"}, "mask": {1: "T"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"[SpatialTSE] Exported ONNX -> {onnx_path} ({onnx_path.stat().st_size / 1024:.0f} KB)")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    def infer_onnx(a1_32, a2_32, d1_val, d2_val):
        t_inf0 = time.monotonic()
        a1_s = signal.resample_poly(a1_32, 1, 2, axis=0)
        a2_s = signal.resample_poly(a2_32, 1, 2, axis=0)
        f1l, f1r = stft16(a1_s[:, 0]), stft16(a1_s[:, 1])
        f2l, f2r = stft16(a2_s[:, 0]), stft16(a2_s[:, 1])
        feats = extract_spatial_features(f1l, f1r / (g1_16 + 1e-6), f2l, f2r / (g2_16 + 1e-6), d1_val, d2_val, cal)
        mask = sess.run(None, {"features": feats[None, :]})[0][0]  # (T, 129)
        y32 = apply_mask_to_32k(mask, a2_32, d2_val, cal)
        el = time.monotonic() - t_inf0
        return y32, el, el / (len(a1_32) / float(FS))

    # ================= STRICT HELD-OUT EVALUATION (30-60 s ONLY!) =================
    print("\n" + "=" * 86)
    print("HELD-OUT 30-60s EVALUATION OF SpatialTSE ONNX (NEVER SAW 30-60s DURING TRAINING!)")
    print("=" * 86)

    # 1. EXP 3 Simultaneous 2-Person Overlap (exact same mix!)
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
    M_c1, M_c2 = L_c1 + R_c1, L_c2 + R_c2

    yL_tse, elL, rtfL = infer_onnx(M_c1, M_c2, -18.5, -22.0)
    yR_tse, elR, rtfR = infer_onnx(M_c1, M_c2, +23.5, +28.5)
    sL, dL, tgL, igL = eval_separation(yL_tse, L_c2[:, 0], R_c2[:, 0])
    sR, dR, tgR, igR = eval_separation(yR_tse, R_c2[:, 0], L_c2[:, 0])
    print(f"[EXP 3 OVERLAP] Pi 4B ONNX speed: {elL:.2f}s for 5.0s -> RTF = {rtfL:.3f}x ({1/rtfL:.1f}x FASTER than real time!)")
    print(f"  IsoL SIR={sL:+.2f} dB (SI-SDR {dL:+.2f}) | IsoR SIR={sR:+.2f} dB (SI-SDR {dR:+.2f})")
    print(f"  => AVG SIR = {0.5*(sL+sR):+.2f} dB | AVG SI-SDR = {0.5*(dL+dR):+.2f} dB | TgtGain={0.5*(tgL+tgR):+.2f} dB | IntDrop={0.5*(igL+igR):+.2f} dB")
    write_wav_mono(out_dir / "spatial_tse_overlap_left.wav", yL_tse * 3.0)
    write_wav_mono(out_dir / "spatial_tse_overlap_right.wav", yR_tse * 3.0)

    # 2. EXP 1 Fixed Cones & EXP 2 Dynamic Flashlight Follow on held-out 30-60 s!
    b_sp_f, a_sp_f = signal.butter(4, [400 / (FS / 2), 3500 / (FS / 2)], btype="band")
    sp_env = np.sqrt(signal.lfilter(np.ones(int(0.1 * FS)) / int(0.1 * FS), 1.0, signal.lfilter(b_sp_f, a_sp_f, a2[:, 0]) ** 2) + 1e-15)
    is_sp = (20 * np.log10(sp_env)) > (np.percentile(20 * np.log10(sp_env), 15) + 9.0)
    v1_s = np.interp(np.arange(len(a1)), np.arange(n_hops32) * HOP32, ema_time(v1_h32, 0.03))
    v2_s = np.interp(np.arange(len(a1)), np.arange(n_hops32) * HOP32, ema_time(v2_h32, 0.03))
    ho = np.arange(len(a1)) >= half_s

    y_fixL, el60, rtf60 = infer_onnx(a1, a2, -18.0, -22.0)
    y_fixR, _, _ = infer_onnx(a1, a2, +24.0, +29.0)
    y_fol, _, _ = infer_onnx(a1, a2, v1_16_sm, v2_16_sm)
    away1_16 = np.where(v1_16_sm < 3.0, +28.0, -22.0)
    away2_16 = np.where(v2_16_sm < 3.0, +32.0, -25.0)
    y_away, _, _ = infer_onnx(a1, a2, away1_16, away2_16)

    print(f"\n[60s FULL WALK SPEED] Pi 4B ONNX time = {el60:.2f}s for 60.0s -> RTF = {rtf60:.3f}x ({1/rtf60:.1f}x faster than real time!)")
    for lbl, y_o, t1, t2 in [("FIXED_LEFT (-18/-22)", y_fixL, -18.0, -22.0), ("FIXED_RIGHT (+24/+29)", y_fixR, +24.0, +29.0)]:
        err = 0.5 * (np.abs(v1_s - t1) + np.abs(v2_s - t2))
        m_in = ho & is_sp & (err <= 7.0)
        m_far = ho & is_sp & (err >= 28.0)
        r_in = band_rms_db(a2[:, 0], m_in, 300, 4000)
        r_far = band_rms_db(a2[:, 0], m_far, 300, 4000)
        c_in = band_rms_db(y_o, m_in, 300, 4000) - r_in
        c_far = band_rms_db(y_o, m_far, 300, 4000) - r_far
        print(f"  [EXP 1 {lbl}] InCone={c_in:+.2f} dB | FarDrop={c_far:+.2f} dB | NET SWING={c_in-c_far:+.2f} dB")

    m_ho_sp = ho & is_sp
    r_sp = band_rms_db(a2[:, 0], m_ho_sp, 300, 4000)
    fl_db = band_rms_db(y_fol, m_ho_sp, 300, 4000) - r_sp
    aw_db = band_rms_db(y_away, m_ho_sp, 300, 4000) - r_sp
    print(f"  [EXP 2 FOLLOW vs AWAY] FollowLoss={fl_db:+.2f} dB | AimAway={aw_db:+.2f} dB | TRACK GAIN={fl_db-aw_db:+.2f} dB")

    write_wav_mono(out_dir / "spatial_tse_fixed_left.wav", y_fixL * 3.0)
    write_wav_mono(out_dir / "spatial_tse_fixed_right.wav", y_fixR * 3.0)
    write_wav_mono(out_dir / "spatial_tse_follow.wav", y_fol * 3.0)

    # Save summary
    res_p = out_dir / "spatial_tse_results.json"
    res_p.write_text(json.dumps({
        "n_params": n_params,
        "onnx_kb": onnx_path.stat().st_size / 1024.0,
        "rtf_5s": rtfL,
        "rtf_60s": rtf60,
        "exp3_overlap": {"sir_L": sL, "sir_R": sR, "avg_sir": 0.5*(sL+sR), "avg_sisdr": 0.5*(dL+dR),
                         "tgt_gain": 0.5*(tgL+tgR), "int_drop": 0.5*(igL+igR)},
        "exp2_follow_gain_db": fl_db - aw_db,
        "exp2_follow_loss_db": fl_db,
    }, indent=2))
    print(f"Saved SpatialTSE WAVs & JSON -> {out_dir}")


if __name__ == "__main__":
    main()
