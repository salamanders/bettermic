#!/usr/bin/env python3
"""Shared session I/O for BetterMic (supports both MJPG and legacy YUYV takes).

Provides:
  - load_session_meta(session_dir)
  - load_camera_video(session_dir, cam_name, decode_bgr=False)
  - downsample_to_runtime_y(luma_frames, timestamps, out_w=160, out_h=90, out_fps=5.0)
  - load_audio_any(path, target_fs=32000, mono=False)
  - align_phone_by_claps(ref_mono, phone_mono, fs=32000, start_win=(6.0, 18.0), end_win=None)
"""

import csv
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import signal


def _cam_sort_key(name: str) -> tuple[int, str, int, str]:
    m = re.match(r"^([a-zA-Z_-]*?)(\d+)$", name)
    if m:
        return (0, m.group(1), int(m.group(2)), name)
    return (1, name, 0, name)


def load_session_meta(session_dir: Path) -> dict[str, Any]:
    session_dir = Path(session_dir)
    with open(session_dir / "meta.json", "r", encoding="utf-8") as f:
        return json.load(f)


def list_session_cameras(session_dir: Path, meta: dict[str, Any] | None = None) -> list[str]:
    """Return ordered list of camera names in a recording folder (cam1..camN)."""
    session_dir = Path(session_dir)
    if meta is None:
        meta_path = session_dir / "meta.json"
        meta = load_session_meta(session_dir) if meta_path.is_file() else {}
    order = meta.get("camera_order")
    if isinstance(order, list) and order:
        return [str(x) for x in order]
    cams = meta.get("cameras")
    if isinstance(cams, dict) and cams:
        return sorted((str(k) for k in cams.keys()), key=_cam_sort_key)
    found: set[str] = set()
    for p in session_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() == ".wav" and p.stem.startswith("cam"):
            found.add(p.stem)
        elif p.name.endswith("_video.mjpg"):
            found.add(p.name[: -len("_video.mjpg")])
        elif p.name.endswith("_video.yuyv"):
            found.add(p.name[: -len("_video.yuyv")])
    return sorted(found, key=_cam_sort_key)


def has_camera_video(session_dir: Path, cam_name: str, meta: dict[str, Any] | None = None) -> bool:
    session_dir = Path(session_dir)
    mjpg = session_dir / f"{cam_name}_video.mjpg"
    yuyv = session_dir / f"{cam_name}_video.yuyv"
    ts_csv = session_dir / f"{cam_name}_video_ts.csv"
    if not ts_csv.is_file():
        return False
    if meta is not None:
        cmeta = meta.get("cameras", {}).get(cam_name)
        if isinstance(cmeta, dict):
            if cmeta.get("has_video") is False:
                return False
            if "video_frames" in cmeta and int(cmeta.get("video_frames", 0)) <= 0:
                return False
    return (mjpg.is_file() and mjpg.stat().st_size > 0) or (yuyv.is_file() and yuyv.stat().st_size > 0)


def has_camera_audio(session_dir: Path, cam_name: str, meta: dict[str, Any] | None = None) -> bool:
    session_dir = Path(session_dir)
    wav_p = session_dir / f"{cam_name}.wav"
    if not wav_p.is_file() or wav_p.stat().st_size <= 44:
        return False
    if meta is not None:
        cmeta = meta.get("cameras", {}).get(cam_name)
        if isinstance(cmeta, dict) and cmeta.get("has_audio") is False:
            return False
    return True


def load_csv(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_wav_audio(path: Path) -> tuple[int, np.ndarray]:
    """Load 16-bit PCM WAV with 1, 2, or M channels as float64 array of shape (N, nch)."""
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as w:
            fs = w.getframerate()
            nch = w.getnchannels()
            sw = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, nch).astype(np.float64) / 32768.0
            return fs, arr
    except wave.Error:
        pass

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(path), "-c:a", "pcm_s16le", tmp.name],
            check=True,
        )
        with wave.open(tmp.name, "rb") as w:
            fs = w.getframerate()
            nch = w.getnchannels()
            raw = w.readframes(w.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, nch).astype(np.float64) / 32768.0
        return fs, arr


def load_wav_stereo(path: Path) -> tuple[int, np.ndarray]:
    """Backward-compatible alias for load_wav_audio."""
    return load_wav_audio(path)


def load_audio_any(path: Path, target_fs: int = 32000, mono: bool = False) -> tuple[int, np.ndarray]:
    """Load WAV, FLAC, M4A, MP3, or OGG via ffmpeg/wave resampled to target_fs float64."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        fs, arr = load_wav_audio(path)
        if fs == target_fs:
            if mono and arr.ndim == 2:
                return fs, np.mean(arr, axis=1)
            return fs, arr

    ch_args = ["-ac", "1"] if mono else []
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(path),
            "-ar",
            str(target_fs),
            *ch_args,
            "-c:a",
            "pcm_s16le",
            tmp.name,
        ]
        subprocess.run(cmd, check=True)
        fs, arr = load_wav_audio(Path(tmp.name))
        if mono and arr.ndim == 2:
            arr = arr[:, 0]
        return fs, arr


def _scan_mjpg_frames(raw_bytes: bytes) -> list[tuple[int, int]]:
    """Fallback JPEG SOI/EOI scanner if CSV lacks byte_offset/byte_size."""
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(raw_bytes)
    while pos < n:
        soi = raw_bytes.find(b"\xff\xd8", pos)
        if soi < 0:
            break
        eoi = raw_bytes.find(b"\xff\xd9", soi + 2)
        if eoi < 0:
            break
        spans.append((soi, eoi + 2 - soi))
        pos = eoi + 2
    return spans


def load_camera_video(
    session_dir: Path,
    cam_name: str,
    decode_bgr: bool = False,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Load camera video frames (MJPG or legacy YUYV) and monotonic timestamps.

    Returns dict:
      - format: 'MJPG' or 'YUYV'
      - width, height: int
      - timestamps: float64 (N,) CLOCK_MONOTONIC seconds
      - luma: uint8 (N, H, W) Y channel
      - bgr: uint8 (N, H, W, 3) if decode_bgr=True else None
    """
    session_dir = Path(session_dir)
    meta = load_session_meta(session_dir)
    cam_meta = meta.get("cameras", {}).get(cam_name, {})
    fmt = str(cam_meta.get("video_format", meta.get("video_format", "YUYV"))).upper()
    width = int(cam_meta.get("video_width", meta.get("video_width", 160)))
    height = int(cam_meta.get("video_height", meta.get("video_height", 90)))

    ts_rows = load_csv(session_dir / f"{cam_name}_video_ts.csv")
    if max_frames is not None:
        ts_rows = ts_rows[:max_frames]

    mjpg_path = session_dir / f"{cam_name}_video.mjpg"
    yuyv_path = session_dir / f"{cam_name}_video.yuyv"

    if fmt == "MJPG" or (mjpg_path.exists() and not yuyv_path.exists()):
        raw = mjpg_path.read_bytes()
        has_offsets = bool(ts_rows) and "byte_offset" in ts_rows[0] and "byte_size" in ts_rows[0]
        if has_offsets:
            spans = [(int(r["byte_offset"]), int(r["byte_size"])) for r in ts_rows]
            ts_arr = np.array([float(r["t_mono_s"]) for r in ts_rows], dtype=np.float64)
        else:
            spans = _scan_mjpg_frames(raw)
            n = min(len(spans), len(ts_rows))
            spans = spans[:n]
            ts_arr = np.array([float(r["t_mono_s"]) for r in ts_rows[:n]], dtype=np.float64)

        luma_list: list[np.ndarray] = []
        bgr_list: list[np.ndarray] = []
        valid_ts: list[float] = []
        for (off, sz), t in zip(spans, ts_arr):
            buf = np.frombuffer(raw, dtype=np.uint8, count=sz, offset=off)
            if decode_bgr:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is None:
                    continue
                bgr_list.append(img)
                luma_list.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            else:
                gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    continue
                luma_list.append(gray)
            valid_ts.append(float(t))

        if not luma_list:
            raise RuntimeError(f"No valid MJPG frames decoded from {mjpg_path}")

        luma = np.stack(luma_list, axis=0)
        bgr = np.stack(bgr_list, axis=0) if decode_bgr else None
        h_out, w_out = luma.shape[1], luma.shape[2]
        return {
            "format": "MJPG",
            "width": w_out,
            "height": h_out,
            "timestamps": np.array(valid_ts, dtype=np.float64),
            "luma": luma,
            "bgr": bgr,
        }

    # Legacy raw YUYV
    raw_u8 = np.fromfile(yuyv_path, dtype=np.uint8)
    frame_bytes = width * height * 2
    n_avail = len(raw_u8) // frame_bytes
    n = min(n_avail, len(ts_rows)) if ts_rows else n_avail
    if max_frames is not None:
        n = min(n, max_frames)
    yuyv = raw_u8[: n * frame_bytes].reshape(n, height, width, 2)
    luma = yuyv[:, :, :, 0].copy()
    bgr = None
    if decode_bgr:
        bgr = np.stack([cv2.cvtColor(yuyv[i], cv2.COLOR_YUV2BGR_YUYV) for i in range(n)], axis=0)
    ts_arr = np.array([float(r["t_mono_s"]) for r in ts_rows[:n]], dtype=np.float64)
    return {
        "format": "YUYV",
        "width": width,
        "height": height,
        "timestamps": ts_arr,
        "luma": luma,
        "bgr": bgr,
    }


def downsample_to_runtime_y(
    luma: np.ndarray,
    timestamps: np.ndarray,
    out_w: int = 160,
    out_h: int = 90,
    out_fps: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate the ultra-light Pi runtime stream (160x90 @ 5 fps Y channel) from 640x360 @ 10 fps."""
    if len(timestamps) == 0:
        return np.empty((0, out_h, out_w), dtype=np.uint8), np.empty((0,), dtype=np.float64)

    min_dt = (1.0 / out_fps) * 0.85
    keep_idx = [0]
    last_t = timestamps[0]
    for i in range(1, len(timestamps)):
        if timestamps[i] - last_t >= min_dt:
            keep_idx.append(i)
            last_t = timestamps[i]

    out_frames = np.empty((len(keep_idx), out_h, out_w), dtype=np.uint8)
    for k, idx in enumerate(keep_idx):
        frame = luma[idx]
        if frame.shape[1] != out_w or frame.shape[0] != out_h:
            out_frames[k] = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        else:
            out_frames[k] = frame
    return out_frames, timestamps[keep_idx]


def _clap_envelope(x: np.ndarray, fs: int) -> np.ndarray:
    """High-pass envelope (>1 kHz, 2 ms RMS) that emphasizes hand claps over speech/hum."""
    sos = signal.butter(4, 1000.0, btype="highpass", fs=fs, output="sos")
    hp = signal.sosfiltfilt(sos, x.astype(np.float64))
    win = max(1, int(round(0.002 * fs)))
    env = np.sqrt(np.convolve(hp * hp, np.ones(win) / win, mode="same") + 1e-18)
    return env


def align_phone_by_claps(
    ref_mono: np.ndarray,
    phone_mono: np.ndarray,
    fs: int = 32000,
    start_win_s: tuple[float, float] = (5.0, 20.0),
    end_win_s: tuple[float, float] | None = None,
    max_search_lag_s: float = 20.0,
) -> dict[str, Any]:
    """Align a close-mic phone track to cam1 reference using start and end sync claps.

    Compensates both startup offset (seconds) and linear phone clock drift (ppm).
    Returns dict with aligned_phone (same length as ref_mono), offset_s, drift_ppm, and peak correlations.
    """
    ref_env = _clap_envelope(ref_mono, fs)
    ph_env = _clap_envelope(phone_mono, fs)

    def match_window(t0_s: float, t1_s: float, center_lag_s: float | None = None, half_win_s: float = 20.0):
        i0 = max(0, int(round(t0_s * fs)))
        i1 = min(len(ref_env), int(round(t1_s * fs)))
        seg = ref_env[i0:i1]
        seg = seg - np.mean(seg)
        if center_lag_s is None:
            p0 = max(0, i0 - int(round(max_search_lag_s * fs)))
            p1 = min(len(ph_env), i1 + int(round(max_search_lag_s * fs)))
        else:
            c = int(round(center_lag_s * fs))
            hw = int(round(half_win_s * fs))
            p0 = max(0, i0 + c - hw)
            p1 = min(len(ph_env), i1 + c + hw)
        pseg = ph_env[p0:p1]
        pseg = pseg - np.mean(pseg)
        corr = signal.correlate(pseg, seg, mode="valid", method="fft")
        lags = np.arange(len(corr)) + p0 - i0
        best_idx = int(np.argmax(corr))
        lag_samples = int(lags[best_idx])
        # Normalized peak quality
        p_slice = pseg[best_idx : best_idx + len(seg)]
        denom = float(np.linalg.norm(seg) * np.linalg.norm(p_slice) + 1e-12)
        ncc = float(corr[best_idx] / denom)
        return lag_samples, ncc, 0.5 * (i0 + i1) / fs

    lag_start, ncc_start, t_start_mid = match_window(start_win_s[0], start_win_s[1])

    drift_ppm = 0.0
    ncc_end = 0.0
    lag_end = lag_start
    if end_win_s is None:
        dur_s = len(ref_mono) / fs
        if dur_s > 40.0:
            end_win_s = (max(start_win_s[1] + 5.0, dur_s - 15.0), dur_s)

    if end_win_s is not None and end_win_s[1] > end_win_s[0] + 1.0:
        lag_end, ncc_end, t_end_mid = match_window(
            end_win_s[0],
            end_win_s[1],
            center_lag_s=lag_start / fs,
            half_win_s=1.0,
        )
        dt_s = max(1.0, t_end_mid - t_start_mid)
        drift_ppm = ((lag_end - lag_start) / fs) / dt_s * 1e6

    # Resample phone_mono onto ref_mono sample grid using linear time mapping
    n_ref = len(ref_mono)
    t_ref = np.arange(n_ref, dtype=np.float64)
    rate_scale = 1.0 + drift_ppm * 1e-6
    t_start_samples = t_start_mid * fs
    idx_phone = lag_start + t_start_samples + (t_ref - t_start_samples) * rate_scale
    aligned = np.interp(idx_phone, np.arange(len(phone_mono), dtype=np.float64), phone_mono, left=0.0, right=0.0)

    return {
        "aligned_phone": aligned,
        "offset_start_s": lag_start / fs,
        "offset_end_s": lag_end / fs,
        "drift_ppm": drift_ppm,
        "ncc_start": ncc_start,
        "ncc_end": ncc_end,
    }
