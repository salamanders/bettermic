#!/usr/bin/env python3
"""
BetterMic Offline Multi-Phone Processor V2 (swarm_process.py)

Fixes V1 metallic coloration by using:
  1. Consistent physical reference-channel phase anchoring (distortionless MVDR: w^H d = 1)
     so every frequency bin shares the exact natural phase and flat response of the closest mic.
  2. Gentle 14-mic (7 phones x 2 primary matched Bottom+Back mics) WPE dereverberation
     (taps=8, delay=3, iters=3, stronger diagonal loading) so late reverb is stripped
     without touching natural vocal harmonics.
  3. Dynamic top-K closest-phone selection per local window (avoiding noisy/distant mics
     and false GCC-PHAT reverb jumps) with smooth overlap-add crossfading.
  4. Full-precision 48 kHz MossFormer2_SE_48K on GTX 1080 Ti + optional natural studio blend.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from nara_wpe.utils import istft, stft
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from scipy.signal import butter, fftconvolve, sosfiltfilt


def load_phone_audio(phone_dir: Path, expected_sr: int = 48000) -> tuple[np.ndarray, int]:
    chunks = sorted(phone_dir.glob("audio_*.flac")) or sorted(phone_dir.glob("audio_*.wav"))
    if not chunks:
        raise FileNotFoundError(f"No audio_NNN.flac/wav files in {phone_dir}")
    parts = []
    for ch_path in chunks:
        data, sr = sf.read(str(ch_path), dtype="float32", always_2d=True)
        if sr != expected_sr:
            raise ValueError(f"{ch_path}: expected {expected_sr} Hz, got {sr} Hz")
        parts.append(data)
    return np.concatenate(parts, axis=0), expected_sr


def discover_phones(in_dir: Path) -> list[tuple[str, Path]]:
    found = {}
    for audio_file in sorted(in_dir.glob("*/*/audio_000.flac")):
        found[audio_file.parent.name] = audio_file.parent
    if not found:
        for audio_file in sorted(in_dir.glob("*/audio_000.flac")):
            found[audio_file.parent.name] = audio_file.parent
    return sorted(found.items())


def bandpass(x: np.ndarray, sr: int, lo: float = 250.0, hi: float = 4000.0) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x, axis=0).astype(np.float32)


def envelope_200hz(x_1d: np.ndarray, sr: int) -> np.ndarray:
    hop = sr // 200
    n = len(x_1d) // hop
    frames = x_1d[: n * hop].reshape(n, hop)
    return np.sqrt(np.mean(frames * frames, axis=1) + 1e-16).astype(np.float32)


def align_phone_robust(
    ref_bp: np.ndarray,
    tgt_x: np.ndarray,
    tgt_bp: np.ndarray,
    coarse_lag_s: float,
    sr: int,
    win_s: float = 1.0,
    hop_s: float = 0.25,
    max_search_ms: float = 25.0,
) -> tuple[np.ndarray, int, float]:
    """
    Robust sub-sample alignment onto ref timeline with outlier rejection around the
    median lag so reverb reflections never cause 20 ms warp jumps (which cause comb filtering).
    """
    n_ref = len(ref_bp)
    n_tgt, n_ch = tgt_x.shape
    win_n = int(win_s * sr)
    hop_n = int(hop_s * sr)
    hann = np.hanning(win_n).astype(np.float32)
    nfft = 1 << int(np.ceil(np.log2(2 * win_n)))
    max_s = int((max_search_ms / 1000.0) * sr)

    centers, lags_samp = [], []
    for i0 in range(0, n_ref - win_n, hop_n):
        j0 = int(round(i0 - coarse_lag_s * sr))
        if j0 < 0 or j0 + win_n > n_tgt:
            continue
        a = ref_bp[i0 : i0 + win_n]
        b = tgt_bp[j0 : j0 + win_n]
        if np.sqrt(np.mean(a * a)) < 1e-4 or np.sqrt(np.mean(b * b)) < 1e-4:
            continue
        A = np.fft.rfft(a * hann, nfft)
        B = np.fft.rfft(b * hann, nfft)
        R = A * np.conj(B)
        R /= np.abs(R) + 1e-10
        c = np.fft.irfft(R, nfft)
        c_win = np.concatenate([c[-max_s:], c[: max_s + 1]])
        idx = int(np.argmax(c_win))
        snr = float(c_win[idx] / (np.median(np.abs(c_win)) + 1e-12))
        if snr >= 8.0:
            if 0 < idx < len(c_win) - 1:
                y0, y1, y2 = c_win[idx - 1], c_win[idx], c_win[idx + 1]
                denom = y0 - 2.0 * y1 + y2
                delta = float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
            else:
                delta = 0.0
            centers.append(i0 + 0.5 * win_n)
            lags_samp.append(coarse_lag_s * sr + (idx - max_s + delta))

    if len(centers) >= 3:
        centers_arr = np.array(centers, dtype=np.float64)
        lags_arr = np.array(lags_samp, dtype=np.float64)
        # Reject reverb outliers more than 8 ms from median lag (physical walking max in living room)
        med = np.median(lags_arr)
        keep = np.abs(lags_arr - med) <= (0.008 * sr)
        if np.sum(keep) >= 3:
            centers_arr = centers_arr[keep]
            lags_arr = lags_arr[keep]
        if len(lags_arr) >= 5:
            lags_smooth = median_filter(lags_arr, size=5, mode="nearest")
        else:
            lags_smooth = lags_arr
        # Gentle moving average over 5 locks to prevent rapid pitch/Doppler warble
        if len(lags_smooth) >= 5:
            k = np.ones(5) / 5.0
            lags_smooth = np.convolve(np.pad(lags_smooth, (2, 2), mode="edge"), k, mode="valid")
        interp_fn = interp1d(
            centers_arr,
            lags_smooth,
            kind="linear",
            bounds_error=False,
            fill_value=(lags_smooth[0], lags_smooth[-1]),
        )
        t_idx = np.arange(n_ref, dtype=np.float64)
        src_idx = t_idx - interp_fn(t_idx)
        span_ms = float((np.max(lags_smooth) - np.min(lags_smooth)) / sr * 1000.0)
        n_locks = len(lags_smooth)
    else:
        t_idx = np.arange(n_ref, dtype=np.float64)
        src_idx = t_idx - coarse_lag_s * sr
        span_ms = 0.0
        n_locks = 0

    aligned = np.zeros((n_ref, n_ch), dtype=np.float32)
    valid = (src_idx >= 1.0) & (src_idx < n_tgt - 2.0)
    idx_v = src_idx[valid]
    i_floor = np.floor(idx_v).astype(np.int64)
    frac = (idx_v - i_floor).astype(np.float32)
    f2, f3 = frac * frac, frac * frac * frac
    w0 = -0.5 * f3 + f2 - 0.5 * frac
    w1 = 1.5 * f3 - 2.5 * f2 + 1.0
    w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * frac
    w3 = 0.5 * f3 - 0.5 * f2

    for c in range(n_ch):
        col = tgt_x[:, c]
        aligned[valid, c] = (
            w0 * col[i_floor - 1]
            + w1 * col[i_floor]
            + w2 * col[i_floor + 1]
            + w3 * col[i_floor + 2]
        )

    return aligned, n_locks, span_ms


def wpe_gpu(
    Y_fct: np.ndarray,
    taps: int = 8,
    delay: int = 3,
    iterations: int = 3,
    chunk_f: int = 64,
    diag_load: float = 1e-3,
) -> np.ndarray:
    """Gentle multi-channel iterative WPE on CUDA (preserves vocal harmonics)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F_bins, C, T = Y_fct.shape
    CK = C * taps
    Z_out = np.empty_like(Y_fct, dtype=np.complex64)
    eye = torch.eye(CK, device=device, dtype=torch.complex64).unsqueeze(0)

    with torch.no_grad():
        for f0 in range(0, F_bins, chunk_f):
            f1 = min(F_bins, f0 + chunk_f)
            B = f1 - f0
            Y = torch.from_numpy(Y_fct[f0:f1]).to(device=device, dtype=torch.complex64)

            Y_tilde = torch.zeros((B, CK, T), device=device, dtype=torch.complex64)
            for k in range(taps):
                shift = delay + k
                if shift < T:
                    Y_tilde[:, k * C : (k + 1) * C, shift:] = Y[:, :, : T - shift]

            Z = Y.clone()
            for _ in range(iterations):
                power = Z.abs().square().mean(dim=1)
                if T >= 3:
                    p_pad = torch.nn.functional.pad(power.unsqueeze(1), (1, 1), mode="replicate")
                    power = torch.nn.functional.avg_pool1d(p_pad, kernel_size=3, stride=1).squeeze(1)
                eps = (1e-5 * power.mean(dim=1, keepdim=True)).clamp(min=1e-10)
                inv_pow = (1.0 / (power + eps)).to(torch.complex64)

                Yt_w = Y_tilde * inv_pow.unsqueeze(1)
                R = torch.bmm(Yt_w, Y_tilde.conj().transpose(1, 2))
                tr = R.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-10)
                R = R + (diag_load * tr).view(B, 1, 1) * eye
                P = torch.bmm(Yt_w, Y.conj().transpose(1, 2))
                G = torch.linalg.solve(R, P)
                Z = Y - torch.bmm(G.conj().transpose(1, 2), Y_tilde)

            Z_out[f0:f1] = Z.cpu().numpy()
            del Y, Y_tilde, Z, R, P, G, Yt_w
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return Z_out


def distortionless_topk_mvdr_gpu(
    Z_ftc: np.ndarray,
    noise_mask_t: np.ndarray,
    phone_ch_indices: list[list[int]],
    sr: int = 48000,
    stft_size: int = 1024,
    top_k_phones: int = 3,
    win_frames: int = 360,
    hop_frames: int = 90,
    diag_load: float = 0.08,
) -> np.ndarray:
    """
    Distortionless reference-anchored MVDR beamformer on GPU:
      - In each local window, selects the top_k_phones with highest local speech-band SNR.
      - Anchors ALL frequency bins to ONE consistent physical reference mic (the loudest
        mic in the closest phone) using the distortionless MVDR formula:
            w(f) = (Phi_NN^{-1} d(f)) / (d(f)^H Phi_NN^{-1} d(f))
        where d(f) = RTF relative to ref_mic (d[ref_mic] = 1.0 + 0j across ALL bins!).
      - Guarantees 0.0 dB flat frequency response and exact physical phase on target speech
        (eliminating V1's inter-frequency phase scrambling / metallic coloration).
      - Uses strong diagonal loading (0.08) so white-noise gain stays well-behaved and
        silent gaps never pump room noise.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F, T, C = Z_ftc.shape
    Z_t = torch.from_numpy(Z_ftc).to(device=device, dtype=torch.complex64)

    n_idx = np.where(noise_mask_t)[0]
    if len(n_idx) < 20:
        frame_e = np.mean(np.abs(Z_ftc) ** 2, axis=(0, 2))
        n_idx = np.where(frame_e <= np.percentile(frame_e, 15.0))[0]
    Zn = Z_t[:, n_idx, :]  # (F, Tn, C)
    Phi_NN_full = torch.einsum("ftc,ftd->fcd", Zn, Zn.conj()) / max(len(n_idx), 1)

    # Speech-band bin indices (200 Hz to 4000 Hz)
    hz_per_bin = sr / float(stft_size)
    sb_lo = max(1, int(round(200.0 / hz_per_bin)))
    sb_hi = min(F, int(round(4000.0 / hz_per_bin)))
    # Per-channel noise power in speech band
    ch_noise_pow = Phi_NN_full[sb_lo:sb_hi].diagonal(dim1=1, dim2=2).real.mean(dim=0)  # (C,)

    out = torch.zeros((F, T), device=device, dtype=torch.complex64)
    w_sum = torch.zeros(T, device=device, dtype=torch.float32)
    win = torch.hann_window(win_frames, periodic=False, device=device, dtype=torch.float32)

    starts = list(range(0, max(1, T - win_frames + 1), hop_frames))
    if starts[-1] + win_frames < T:
        starts.append(max(0, T - win_frames))

    with torch.no_grad():
        for t0 in starts:
            t1 = min(T, t0 + win_frames)
            L_len = t1 - t0
            seg = Z_t[:, t0:t1, :]  # (F, L, C)
            cur_win = win if L_len == win_frames else torch.hann_window(L_len, periodic=False, device=device)

            # Rank phones by local speech-band SNR
            ch_sig_pow = seg[sb_lo:sb_hi].abs().square().mean(dim=(0, 1))  # (C,)
            ch_snr = ch_sig_pow / (ch_noise_pow + 1e-12)

            phone_scores = []
            for p_idx, chs in enumerate(phone_ch_indices):
                score = float(ch_snr[chs].max().item())
                phone_scores.append((score, p_idx))
            phone_scores.sort(reverse=True)

            # Active speech check: if window is near-silent, just pass the single cleanest phone mic cleanly
            top_snr = phone_scores[0][0]
            sel_phones = [p for _, p in phone_scores[: min(top_k_phones, len(phone_scores))]]
            sel_chs = [c for p in sel_phones for c in phone_ch_indices[p]]
            K = len(sel_chs)

            # Anchor mic = highest-SNR mic inside the #1 closest phone
            best_phone_chs = phone_ch_indices[sel_phones[0]]
            best_local = int(torch.argmax(ch_snr[best_phone_chs]).item())
            ref_global_ch = best_phone_chs[best_local]
            ref_local_idx = sel_chs.index(ref_global_ch)

            seg_k = seg[:, :, sel_chs]  # (F, L, K)

            if top_snr < 1.5:
                # Quiet gap: pass reference mic directly (no beamforming noise pumping!)
                y_seg = seg_k[:, :, ref_local_idx]
            else:
                Phi_XX = torch.einsum("ftc,ftd->fcd", seg_k, seg_k.conj()) / max(L_len, 1)
                Phi_NN = Phi_NN_full[:, sel_chs, :][:, :, sel_chs]
                eye_k = torch.eye(K, device=device, dtype=torch.complex64).unsqueeze(0)

                # Blend Phi_NN with diffuse-isotropic loading so MVDR stays warm and natural
                tr_n = Phi_NN.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-10)
                tr_x = Phi_XX.diagonal(dim1=1, dim2=2).real.mean(dim=1).clamp(min=1e-10)
                Phi_N_reg = Phi_NN + (diag_load * (tr_n + 0.05 * tr_x)).view(F, 1, 1) * eye_k

                # Estimate clean speech covariance Phi_SS = Phi_XX - Phi_NN (Hermitian)
                # Extract Relative Transfer Function (RTF) anchored strictly to ref_local_idx:
                # d(f) = Phi_SS[:, :, ref] / Phi_SS[:, ref, ref]  => d[ref] == 1 + 0j at EVERY bin!
                Phi_SS = Phi_XX - 0.8 * Phi_NN
                d_col = Phi_SS[:, :, ref_local_idx]  # (F, K)
                d_ref = d_col[:, ref_local_idx].real.clamp(min=1e-10)
                d = d_col / d_ref.unsqueeze(1)  # (F, K), d[:, ref] = 1 + 0j!
                # Cap extreme RTF gains on distant/noisy mics to prevent comb notches
                d_mag = d.abs().clamp(min=1e-8)
                d = torch.where(d_mag > 1.5, d * (1.5 / d_mag), d)
                d[:, ref_local_idx] = 1.0 + 0.0j

                # Solve distortionless MVDR: w = Phi_N_reg^{-1} d / (d^H Phi_N_reg^{-1} d)
                Phi_inv_d = torch.linalg.solve(Phi_N_reg, d.unsqueeze(2)).squeeze(2)  # (F, K)
                denom = torch.einsum("fc,fc->f", d.conj(), Phi_inv_d).real.clamp(min=1e-10)
                w = Phi_inv_d / denom.unsqueeze(1)  # (F, K)

                y_seg = torch.einsum("fc,ftc->ft", w.conj(), seg_k)

            out[:, t0:t1] += y_seg * cur_win.unsqueeze(0)
            w_sum[t0:t1] += cur_win

    out /= w_sum.clamp(min=1e-8).unsqueeze(0)
    res = out.cpu().numpy()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def normalize_for_listening(x: np.ndarray, speech_mask: np.ndarray, target_rms_db: float = -20.0) -> np.ndarray:
    x = x.astype(np.float64) - np.mean(x)
    active = x[speech_mask] if np.any(speech_mask) else x
    rms = np.sqrt(np.mean(active * active) + 1e-16)
    y = x * ((10.0 ** (target_rms_db / 20.0)) / rms)
    peak = np.max(np.abs(y))
    max_peak = 10.0 ** (-1.0 / 20.0)
    if peak > max_peak:
        y *= max_peak / peak
    return y.astype(np.float32)


def speech_snr_db(x: np.ndarray, speech_mask: np.ndarray, noise_mask: np.ndarray) -> float:
    s_rms = np.sqrt(np.mean(x[speech_mask] ** 2) + 1e-16)
    n_rms = np.sqrt(np.mean(x[noise_mask] ** 2) + 1e-16)
    return float(20.0 * np.log10(s_rms / n_rms))


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="BetterMic Offline Multi-Phone Processor V2")
    parser.add_argument("--in-dir", default=str(repo_root / "capture" / "android_recorder" / "tools" / "uploads"))
    parser.add_argument("--out-dir", default=str(repo_root / "recordings" / "swarm_out"))
    parser.add_argument("--top-k-phones", type=int, default=3, help="Closest phones combined per window")
    parser.add_argument("--stft-size", type=int, default=1024, help="STFT window size (1024 @ 48kHz = 21 ms)")
    parser.add_argument("--stft-shift", type=int, default=256, help="STFT hop size (256 @ 48kHz = 5.3 ms)")
    parser.add_argument("--wpe-delay", type=int, default=2, help="WPE prediction delay in frames (2 @ 5.3ms = 11ms early reflections)")
    parser.add_argument("--wpe-taps", type=int, default=40, help="WPE filter taps (40 @ 5.3ms = 213 ms reverb tail)")
    parser.add_argument("--wpe-iters", type=int, default=6, help="WPE iterations")
    parser.add_argument("--wpe-diag-load", type=float, default=3e-3, help="WPE diagonal loading")
    parser.add_argument("--use-all-3-mics", action="store_true", help="Include quieter Top mic (default: matched Bottom+Back)")
    parser.add_argument("--out-prefix", default="10_v3_dry", help="Output filename prefix")
    parser.add_argument("--skip-neural", action="store_true")
    args = parser.parse_args()

    t_start_all = time.time()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    phone_list = discover_phones(in_dir)
    sr = 48000
    raw_phones = []
    for name, pdir in phone_list:
        x, sr = load_phone_audio(pdir, expected_sr=sr)
        # Keep ch0+ch1 (Bottom + Back matched pair) unless --use-all-3-mics is passed
        if not args.use_all_3_mics and x.shape[1] >= 2:
            x_use = x[:, :2]
        else:
            x_use = x
        bp = bandpass(x[:, 1], sr)
        env = envelope_200hz(bp, sr)
        rms_db = float(20.0 * np.log10(np.sqrt(np.mean(bp * bp)) + 1e-12))
        raw_phones.append({"name": name, "x": x_use, "bp": bp, "env": env, "rms_db": rms_db})

    ref_idx = int(np.argmax([p["rms_db"] for p in raw_phones]))
    far_idx = int(np.argmin([p["rms_db"] for p in raw_phones]))
    ref, far = raw_phones[ref_idx], raw_phones[far_idx]

    print(f"V2 Distortionless Pipeline: {len(raw_phones)} phones, primary mics/phone={raw_phones[0]['x'].shape[1]}")
    aligned_blocks = []
    phone_ch_indices = []
    ch_cursor = 0
    for idx, p in enumerate(raw_phones):
        if idx == ref_idx:
            aligned, n_locks, span_ms = p["x"].copy(), len(p["x"]) // sr, 0.0
            coarse_lag = 0.0
        else:
            e1 = ref["env"] - ref["env"].mean()
            e2 = p["env"] - p["env"].mean()
            cc = fftconvolve(e1, e2[::-1], mode="full")
            coarse_lag = (int(np.argmax(cc)) - (len(e2) - 1)) / 200.0
            aligned, n_locks, span_ms = align_phone_robust(ref["bp"], p["x"], p["bp"], coarse_lag, sr)
        k = aligned.shape[1]
        phone_ch_indices.append(list(range(ch_cursor, ch_cursor + k)))
        ch_cursor += k
        aligned_blocks.append(aligned)
        print(f"  {p['name']:16s} | coarse={coarse_lag:+7.3f}s | locks={n_locks:3d} | smooth_span={span_ms:4.1f} ms")

    X_all = np.concatenate(aligned_blocks, axis=1)
    N_total, C_total = X_all.shape

    # Same active window as V1 so tracks line up sample-for-sample when A/B comparing!
    ref_ch = phone_ch_indices[ref_idx][1]
    far_ch = phone_ch_indices[far_idx][1]
    win_e = envelope_200hz(bandpass(X_all[:, ref_ch], sr), sr)
    e_db = 20.0 * np.log10(win_e + 1e-12)
    nf_all = float(np.percentile(e_db, 15.0))
    active_idx = np.where(e_db > (nf_all + 12.0))[0]
    t_lo = max(0.0, active_idx[0] / 200.0 - 3.0) if len(active_idx) else 0.0
    t_hi = min(N_total / sr, active_idx[-1] / 200.0 + 3.0) if len(active_idx) else N_total / sr
    s0, s1 = int(t_lo * sr), int(t_hi * sr)

    X_trim = X_all[s0:s1, :]
    N_trim = len(X_trim)
    sos_hp = butter(4, 70.0, btype="highpass", fs=sr, output="sos")
    X_hp = sosfiltfilt(sos_hp, X_trim, axis=0).astype(np.float32)

    ref_mono = X_hp[:, ref_ch]
    env_trim = envelope_200hz(bandpass(ref_mono, sr), sr)
    env_db_trim = 20.0 * np.log10(env_trim + 1e-12)
    nf = float(np.percentile(env_db_trim, 15.0))
    speech_mask_s = np.repeat(env_db_trim > (nf + 15.0), sr // 200)[:N_trim]
    noise_mask_s = np.repeat(env_db_trim < (nf + 5.0), sr // 200)[:N_trim]
    if len(speech_mask_s) < N_trim:
        speech_mask_s = np.pad(speech_mask_s, (0, N_trim - len(speech_mask_s)))
        noise_mask_s = np.pad(noise_mask_s, (0, N_trim - len(noise_mask_s)))

    # 1. Early-reflection GPU WPE across matched primary mics (starts at ~11 ms, clears ~213 ms tail)
    stft_size, stft_shift = args.stft_size, args.stft_shift
    print(
        f"\nRunning {C_total}-ch GPU WPE (STFT={stft_size}/{stft_shift}, "
        f"delay={args.wpe_delay}, taps={args.wpe_taps}, iters={args.wpe_iters})..."
    )
    t0 = time.time()
    Y_tcf = stft(X_hp.T, size=stft_size, shift=stft_shift)
    Y_fct = Y_tcf.transpose(2, 0, 1).astype(np.complex64)
    chunk_f = 16 if (C_total * args.wpe_taps) > 350 else 32
    Z_fct = wpe_gpu(
        Y_fct,
        taps=args.wpe_taps,
        delay=args.wpe_delay,
        iterations=args.wpe_iters,
        chunk_f=chunk_f,
        diag_load=args.wpe_diag_load,
    )
    print(f"  GPU WPE done in {time.time() - t0:.1f}s")

    # 2. Distortionless Reference-Anchored Top-K MVDR on GPU (~1.9s window, 0.48s hop)
    print(f"Running Distortionless Top-{args.top_k_phones}-Phone MVDR on GPU (zero phase scrambling)...")
    t0 = time.time()
    Z_ftc = Z_fct.transpose(0, 2, 1)  # (F, T, C)
    T_stft = Z_ftc.shape[1]
    frame_centers = (np.arange(T_stft) * stft_shift + stft_size // 2).clip(0, N_trim - 1)
    noise_mask_t = noise_mask_s[frame_centers]
    win_frames = max(64, int(round(1.92 * sr / stft_shift)))
    hop_frames = max(16, win_frames // 4)
    Y_mvdr_ft = distortionless_topk_mvdr_gpu(
        Z_ftc,
        noise_mask_t,
        phone_ch_indices,
        sr=sr,
        stft_size=stft_size,
        top_k_phones=args.top_k_phones,
        win_frames=win_frames,
        hop_frames=hop_frames,
        diag_load=0.08,
    )
    mvdr_wav = istft(Y_mvdr_ft.T, size=stft_size, shift=stft_shift)[:N_trim]
    print(f"  Distortionless MVDR done in {time.time() - t0:.1f}s")

    pure_name = f"{args.out_prefix}_wpe_mvdr_pure.wav"
    v2_pure = normalize_for_listening(mvdr_wav, speech_mask_s)
    sf.write(str(out_dir / pure_name), v2_pure, sr, subtype="PCM_24")
    results = {pure_name: v2_pure}

    if not args.skip_neural:
        print("\nRunning MossFormer2_SE_48K on Distortionless Early-WPE MVDR...")
        from clearvoice import ClearVoice

        cv = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
        tmp_in = out_dir / ".tmp_v3_in.wav"
        tmp_out = out_dir / ".tmp_v3_out.wav"
        sf.write(str(tmp_in), v2_pure, sr, subtype="PCM_16")
        enh = cv(input_path=str(tmp_in), online_write=False)
        cv.write(enh, output_path=str(tmp_out))
        enh_sig, _ = sf.read(str(tmp_out), dtype="float32")
        enh_sig = enh_sig[:N_trim]
        if len(enh_sig) < N_trim:
            enh_sig = np.pad(enh_sig, (0, N_trim - len(enh_sig)))
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)

        full_name = f"{args.out_prefix}_wpe_mvdr_mossformer48k.wav"
        v2_full_ai = normalize_for_listening(enh_sig, speech_mask_s)
        sf.write(str(out_dir / full_name), v2_full_ai, sr, subtype="PCM_24")
        results[full_name] = v2_full_ai

    print("\n=== V2 DISTORTIONLESS OBJECTIVE SUMMARY ===")
    for fname, sig in results.items():
        snr = speech_snr_db(sig, speech_mask_s, noise_mask_s)
        print(f"  {fname:44s} | Speech/Noise SNR = {snr:5.1f} dB")
    print(f"Done in {time.time() - t_start_all:.1f}s")


if __name__ == "__main__":
    main()
