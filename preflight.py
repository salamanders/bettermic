#!/usr/bin/env python3
"""Headless SSH preflight check for BetterMic before a 4-minute recording.

Usage:
  # Run a quick 3 s test capture and inspect framing, exposure, and mic headroom:
  python3 preflight.py --exposure 80 --cam-gain 32 --mic-vol 9

  # Inspect an already-recorded folder without opening live cameras:
  python3 preflight.py --dir recordings/preflight_latest
"""

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from session_io import (
    has_camera_audio,
    has_camera_video,
    list_session_cameras,
    load_camera_video,
    load_session_meta,
    load_wav_audio,
)

HFOV_DEG = 70.42


def analyze_audio_channels(wav_path: Path) -> dict:
    fs, arr = load_wav_audio(wav_path)
    n_frames, nch = arr.shape
    rms_ch = [float(10.0 * np.log10(np.mean(arr[:, c] ** 2) + 1e-15)) for c in range(nch)]
    peak_ch = [float(20.0 * np.log10(np.max(np.abs(arr[:, c])) + 1e-15)) for c in range(nch)]
    clipped = int(np.sum(np.abs(arr) >= (32760.0 / 32768.0)))

    info = {
        "fs": int(fs),
        "nch": int(nch),
        "frames": int(n_frames),
        "rms_ch_dbfs": rms_ch,
        "peak_ch_dbfs": peak_ch,
        "rms_max_dbfs": max(rms_ch) if rms_ch else -120.0,
        "peak_max_dbfs": max(peak_ch) if peak_ch else -120.0,
        "clipped_samples": clipped,
        "kind": "mono" if nch == 1 else ("stereo" if nch == 2 else f"{nch}-mic"),
        "corr": None,
        "diff_db": None,
    }

    if nch >= 2 and n_frames > 0:
        c0 = arr[:, 0]
        c1 = arr[:, 1]
        diff = c0 - c1
        e_diff = float(np.mean(diff * diff))
        e_ref = float(np.mean(0.5 * (c0 * c0 + c1 * c1))) + 1e-18
        diff_db = float(10.0 * np.log10((e_diff + 1e-18) / e_ref))
        info["diff_db"] = diff_db

        # Pearson correlation on loudest 20 ms chunks
        blk = max(1, int(round(0.02 * fs)))
        nb = n_frames // blk
        if nb >= 2:
            b0 = c0[: nb * blk].reshape(nb, blk)
            b1 = c1[: nb * blk].reshape(nb, blk)
            pwr = np.mean(0.5 * (b0 * b0 + b1 * b1), axis=1)
            loud = pwr >= np.median(pwr)
            x0 = b0[loud].ravel()
            x1 = b1[loud].ravel()
        else:
            x0, x1 = c0, c1

        s0 = float(np.std(x0))
        s1 = float(np.std(x1))
        if s0 > 1e-9 and s1 > 1e-9:
            info["corr"] = float(np.corrcoef(x0, x1)[0, 1])

        if diff_db < -40.0 and info["peak_max_dbfs"] > -50.0:
            info["kind"] = "duplicated_mono"

    return info


def annotate_panel(bgr: np.ndarray, luma: np.ndarray, cam_label: str, stats: dict) -> np.ndarray:
    img = bgr.copy()
    h, w = img.shape[:2]
    fx = (w / 2.0) / np.tan(np.deg2rad(HFOV_DEG / 2.0))
    cx = (w - 1) / 2.0

    # Draw vertical azimuth ticks (-30, -15, 0, +15, +30 deg)
    for deg in (-30, -15, 0, 15, 30):
        x = int(round(cx + fx * np.tan(np.deg2rad(deg))))
        if 0 <= x < w:
            col = (0, 220, 220) if deg == 0 else (90, 90, 90)
            thick = 2 if deg == 0 else 1
            cv2.line(img, (x, 0), (x, h), col, thick)
            cv2.putText(
                img,
                f"{deg:+d}d",
                (max(2, x - 18), h - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

    # Mark brightest hotspot
    blur = cv2.GaussianBlur(luma.astype(np.float32), (5, 5), 0)
    max_pos = np.unravel_index(int(np.argmax(blur)), blur.shape)
    py, px = int(max_pos[0]), int(max_pos[1])
    peak_val = float(blur[py, px])
    ang = float(np.rad2deg(np.arctan2(px - cx, fx)))
    if peak_val >= 40.0:
        cv2.circle(img, (px, py), 14, (0, 255, 0), 2)
        cv2.putText(
            img,
            f"{ang:+.1f} deg (Y={int(round(peak_val))})",
            (min(w - 170, max(6, px + 16)), max(22, py)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    audio_txt = f"peak={stats['peak_dbfs']:.1f} dBFS" if stats.get("has_audio", True) else "no audio"
    header = (
        f"{cam_label} | avgY={stats['avg_y']:.0f} maxY={stats['max_y']:.0f} "
        f"sat={stats['sat_pct']:.2f}% | {audio_txt}"
    )
    cv2.rectangle(img, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(img, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def boost_for_framing(bgr: np.ndarray) -> np.ndarray:
    """Brighten dim-room frames so room walls, chairs, and speakers are visible for framing checks."""
    f = bgr.astype(np.float32) / 255.0
    lifted = np.clip(np.power(np.clip(f * 3.5, 0.0, 1.0), 0.55) * 255.0, 0, 255).astype(np.uint8)
    return lifted


def _fit_cell(img: np.ndarray, cell_w: int, cell_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(cell_w / max(w, 1), cell_h / max(h, 1))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    canvas = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    x0 = (cell_w - nw) // 2
    y0 = (cell_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def compose_grid(panels: list[np.ndarray], cell_w: int = 640, cell_h: int = 360) -> np.ndarray:
    """Tile arbitrary number of mixed-resolution panels into a clean grid."""
    if not panels:
        return np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    fitted = [_fit_cell(p, cell_w, cell_h) for p in panels]
    if len(fitted) <= 2:
        return np.hstack(fitted)
    rows = []
    for i in range(0, len(fitted), 2):
        left = fitted[i]
        right = fitted[i + 1] if (i + 1) < len(fitted) else np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        rows.append(np.hstack([left, right]))
    return np.vstack(rows)


def inspect_session(session_dir: Path) -> int:
    meta = load_session_meta(session_dir)
    cams_meta = meta.get("cameras", {})
    cam_names = list_session_cameras(session_dir, meta)
    req_fps = float(meta.get("video_fps_requested", 10))

    raw_panels = []
    boost_panels = []
    warnings: list[str] = []

    print(f"\n=== Preflight Report: {session_dir} ({len(cam_names)} camera(s)) ===")
    print(
        f"Format: {meta.get('video_format')} {meta.get('video_width')}x{meta.get('video_height')} "
        f"@ {req_fps:.0f} fps | exp={meta.get('exposure_time_absolute')} "
        f"gain={meta.get('camera_gain')} | mic_vol={meta.get('mic_capture_volume_step')} "
        f"(+{meta.get('mic_capture_gain_db')} dB)"
    )

    for cam_name in cam_names:
        cmeta = cams_meta.get(cam_name, {})
        has_aud = has_camera_audio(session_dir, cam_name, meta)
        has_vid = has_camera_video(session_dir, cam_name, meta)

        nch = 0
        peak_db = -120.0
        audio_desc = "none"
        if has_aud:
            ainfo = analyze_audio_channels(session_dir / f"{cam_name}.wav")
            nch = ainfo["nch"]
            peak_db = ainfo["peak_max_dbfs"]
            xruns = int(cmeta.get("audio_xruns", 0))
            clipped = int(cmeta.get("clipped_samples", ainfo["clipped_samples"]))
            corr_txt = f", corr={ainfo['corr']:+.2f}" if ainfo["corr"] is not None else ""
            audio_desc = (
                f"{nch}ch {ainfo['fs']}Hz [{ainfo['kind']}{corr_txt}], "
                f"peak={peak_db:.1f} dBFS, xruns={xruns}, clipped={clipped}"
            )
            if xruns > 0:
                warnings.append(f"{cam_name}: {xruns} ALSA audio Xruns detected.")
            if clipped > 0 or peak_db > -2.0:
                warnings.append(f"{cam_name}: audio too hot (peak {peak_db:.1f} dBFS, clipped={clipped}). Lower --mic-vol.")
            elif peak_db < -38.0:
                warnings.append(f"{cam_name}: audio very quiet (peak {peak_db:.1f} dBFS). Talk during preflight or raise --mic-vol.")
            if ainfo["kind"] == "duplicated_mono":
                warnings.append(f"{cam_name}: FL == FR; firmware duplicated mono, cannot steer a beam alone.")
        else:
            nch = int(cmeta.get("audio_channels", 0))

        video_desc = "none"
        if has_vid:
            vid = load_camera_video(session_dir, cam_name, decode_bgr=True)
            luma = vid["luma"]
            bgr = vid["bgr"]

            frame_peaks = np.array([float(np.max(cv2.GaussianBlur(luma[i], (5, 5), 0))) for i in range(len(luma))])
            best_i = int(np.argmax(frame_peaks))

            avg_y = float(np.mean(luma))
            max_y = float(np.max(luma))
            sat_pct = float(np.mean(luma[best_i] >= 250) * 100.0)
            err_frames = int(cmeta.get("video_error_frames", 0))
            meas_fps = float(cmeta.get("video_meas_fps", 0.0))

            stats = {
                "avg_y": avg_y,
                "max_y": max_y,
                "sat_pct": sat_pct,
                "peak_dbfs": peak_db,
                "has_audio": has_aud,
            }
            video_desc = (
                f"{len(luma)} frames {vid['width']}x{vid['height']} ({meas_fps:.1f} fps, err={err_frames}), "
                f"avgY={avg_y:.1f}, maxY={max_y:.0f}, sat(>=250)={sat_pct:.2f}%"
            )

            if err_frames > 0:
                warnings.append(f"{cam_name}: {err_frames} V4L2 video error frames.")
            if meas_fps > 0 and meas_fps < req_fps * 0.85:
                warnings.append(f"{cam_name}: low video rate ({meas_fps:.1f} fps vs {req_fps:.0f} requested).")
            if avg_y > 90.0:
                warnings.append(f"{cam_name}: room background too bright (avgY={avg_y:.0f}). Dim room or lower --exposure.")
            if max_y < 140.0:
                warnings.append(f"{cam_name}: light source dim (maxY={max_y:.0f}). Raise --exposure or aim light clearly.")
            if sat_pct > 4.0:
                warnings.append(f"{cam_name}: {sat_pct:.1f}% of pixels saturated (>=250). Lower --exposure so light stays tight.")

            raw_panels.append(annotate_panel(bgr[best_i], luma[best_i], f"{cam_name.upper()} RAW {nch}ch", stats))
            boost_panels.append(annotate_panel(boost_for_framing(bgr[best_i]), luma[best_i], f"{cam_name.upper()} BOOSTED {nch}ch", stats))

        print(f"  [{cam_name}] audio: {audio_desc} | video: {video_desc}")

    if raw_panels:
        raw_grid = compose_grid(raw_panels)
        boost_grid = compose_grid(boost_panels)
        raw_path = session_dir / "preflight_raw.jpg"
        boost_path = session_dir / "preflight_boosted.jpg"
        cv2.imwrite(str(raw_path), raw_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        cv2.imwrite(str(boost_path), boost_grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"\nSaved framing images ({len(raw_panels)} video panel(s)):")
        print(f"  Raw exposure:     {raw_path}")
        print(f"  Brightened view:  {boost_path}")
    else:
        print("\nSaved framing images: none (no video streams in session)")

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")
        return 1

    print("\nSTATUS: PASS — Checks clear, zero Xruns, zero clipping, clean signals.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless preflight check for BetterMic")
    ap.add_argument("--dir", type=Path, default=None, help="Inspect an existing session directory (no live capture)")
    ap.add_argument("--duration", type=int, default=3, help="Preflight capture seconds (default: 3)")
    ap.add_argument("--exposure", type=int, default=80, help="V4L2 manual exposure_time_absolute (default: 80)")
    ap.add_argument("--cam-gain", type=int, default=32, help="V4L2 manual gain (default: 32)")
    ap.add_argument("--mic-vol", type=int, default=9, help="ALSA Mic Capture Volume 0..15 (default: 9)")
    ap.add_argument("--max-cams", type=int, default=None, help="Max cameras to record (default: all detected)")
    ap.add_argument("--max-video", type=int, default=None, help="Max cameras with video (-1=all, 0=audio-only, 2=first 2)")
    args = ap.parse_args()

    if args.dir is not None:
        return inspect_session(args.dir)

    bin_path = Path(__file__).resolve().parent / "record_session"
    if not bin_path.exists():
        print("Error: record_session binary not found. Run 'make' first.", file=sys.stderr)
        return 2

    cmd = [
        str(bin_path),
        "--preflight",
        "--duration",
        str(args.duration),
        "--exposure",
        str(args.exposure),
        "--cam-gain",
        str(args.cam_gain),
        "--mic-vol",
        str(args.mic_vol),
    ]
    if args.max_cams is not None:
        cmd.extend(["--max-cams", str(args.max_cams)])
    if args.max_video is not None:
        cmd.extend(["--max-video", str(args.max_video)])
    subprocess.run(cmd, check=True)
    return inspect_session(Path("recordings/preflight_latest"))


if __name__ == "__main__":
    raise SystemExit(main())
