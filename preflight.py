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

from session_io import load_camera_video, load_session_meta

HFOV_DEG = 70.42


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

    header = (
        f"{cam_label} | avgY={stats['avg_y']:.0f} maxY={stats['max_y']:.0f} "
        f"sat={stats['sat_pct']:.2f}% | peak={stats['peak_dbfs']:.1f} dBFS"
    )
    cv2.rectangle(img, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(img, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def boost_for_framing(bgr: np.ndarray) -> np.ndarray:
    """Brighten dim-room frames so room walls, chairs, and speakers are visible for framing checks."""
    f = bgr.astype(np.float32) / 255.0
    # Gamma + 3.5x gain lift on dark regions without blowing out labels later
    lifted = np.clip(np.power(np.clip(f * 3.5, 0.0, 1.0), 0.55) * 255.0, 0, 255).astype(np.uint8)
    return lifted


def inspect_session(session_dir: Path) -> int:
    meta = load_session_meta(session_dir)
    cams_meta = meta.get("cameras", {})
    req_fps = float(meta.get("video_fps_requested", 10))

    raw_panels = []
    boost_panels = []
    warnings: list[str] = []

    print(f"\n=== Preflight Report: {session_dir} ===")
    print(
        f"Format: {meta.get('video_format')} {meta.get('video_width')}x{meta.get('video_height')} "
        f"@ {req_fps:.0f} fps | exp={meta.get('exposure_time_absolute')} "
        f"gain={meta.get('camera_gain')} | mic_vol={meta.get('mic_capture_volume_step')} "
        f"(+{meta.get('mic_capture_gain_db')} dB)"
    )

    for cam_name in ("cam1", "cam2"):
        cmeta = cams_meta.get(cam_name, {})
        vid = load_camera_video(session_dir, cam_name, decode_bgr=True)
        luma = vid["luma"]
        bgr = vid["bgr"]

        # Pick frame with highest smoothed peak luma (best frame showing the light)
        frame_peaks = np.array([float(np.max(cv2.GaussianBlur(luma[i], (5, 5), 0))) for i in range(len(luma))])
        best_i = int(np.argmax(frame_peaks))

        avg_y = float(np.mean(luma))
        max_y = float(np.max(luma))
        sat_pct = float(np.mean(luma[best_i] >= 250) * 100.0)
        peak_db = max(float(cmeta.get("peak_fl_dbfs", -99.0)), float(cmeta.get("peak_fr_dbfs", -99.0)))
        xruns = int(cmeta.get("audio_xruns", 0))
        clipped = int(cmeta.get("clipped_samples", 0))
        err_frames = int(cmeta.get("video_error_frames", 0))
        meas_fps = float(cmeta.get("video_meas_fps", 0.0))

        stats = {
            "avg_y": avg_y,
            "max_y": max_y,
            "sat_pct": sat_pct,
            "peak_dbfs": peak_db,
        }

        print(
            f"  [{cam_name}] audio: peak={peak_db:.1f} dBFS, xruns={xruns}, clipped={clipped} | "
            f"video: {len(luma)} frames ({meas_fps:.1f} fps, err={err_frames}), "
            f"avgY={avg_y:.1f}, maxY={max_y:.0f}, sat(>=250)={sat_pct:.2f}%"
        )

        if xruns > 0:
            warnings.append(f"{cam_name}: {xruns} ALSA audio Xruns detected.")
        if clipped > 0 or peak_db > -2.0:
            warnings.append(f"{cam_name}: audio too hot (peak {peak_db:.1f} dBFS, clipped={clipped}). Lower --mic-vol.")
        elif peak_db < -38.0:
            warnings.append(f"{cam_name}: audio very quiet (peak {peak_db:.1f} dBFS). Talk during preflight or raise --mic-vol.")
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

        raw_panels.append(annotate_panel(bgr[best_i], luma[best_i], f"{cam_name.upper()} RAW", stats))
        boost_panels.append(annotate_panel(boost_for_framing(bgr[best_i]), luma[best_i], f"{cam_name.upper()} BOOSTED", stats))

    raw_side = np.hstack(raw_panels)
    boost_side = np.hstack(boost_panels)
    raw_path = session_dir / "preflight_raw.jpg"
    boost_path = session_dir / "preflight_boosted.jpg"
    cv2.imwrite(str(raw_path), raw_side, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    cv2.imwrite(str(boost_path), boost_side, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    print(f"\nSaved framing images:")
    print(f"  Raw exposure:     {raw_path}")
    print(f"  Brightened view:  {boost_path}")

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")
        return 1

    print("\nSTATUS: PASS — Framing images ready, zero Xruns, zero clipping, clean exposure.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless preflight check for BetterMic")
    ap.add_argument("--dir", type=Path, default=None, help="Inspect an existing session directory (no live capture)")
    ap.add_argument("--duration", type=int, default=3, help="Preflight capture seconds (default: 3)")
    ap.add_argument("--exposure", type=int, default=80, help="V4L2 manual exposure_time_absolute (default: 80)")
    ap.add_argument("--cam-gain", type=int, default=32, help="V4L2 manual gain (default: 32)")
    ap.add_argument("--mic-vol", type=int, default=9, help="ALSA Mic Capture Volume 0..15 (default: 9)")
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
    subprocess.run(cmd, check=True)
    return inspect_session(Path("recordings/preflight_latest"))


if __name__ == "__main__":
    raise SystemExit(main())
