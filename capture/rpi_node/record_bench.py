#!/usr/bin/env python3
"""
Record synchronized-start dual-webcam audio clips for repeatable offline testing.

Saves each take to recordings/<timestamp>_<label>/:
  - cam1.wav, cam2.wav: raw 32 kHz 16-bit stereo PCM
  - meta.json: monotonic clock rates (ppm), wall-clock offset, Xruns, and RMS levels
  - cam1.jpg, cam2.jpg: optional reference frames when --snap is passed
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import threading
import time
import wave

import numpy as np

from devices import require_dual_audio, require_dual_video

FS = 32000
AUDIO_DEVS = []
VIDEO_DEVS = []
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def capture_audio(duration_s, fs=FS):
    """Capture simultaneous stereo audio from both C925e webcams and measure HW clock rates."""
    results = {}
    barrier = threading.Barrier(len(AUDIO_DEVS))
    chunk_bytes = 1024 * 4  # 32 ms @ 32 kHz, 2 ch S16_LE

    def worker(name, dev):
        cmd = [
            "arecord", "-D", dev, "-f", "S16_LE",
            "-r", str(fs), "-c", "2", "-t", "raw", "-d", str(int(duration_s)),
        ]
        barrier.wait()
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        chunks, ts_list, cf_list = [], [], []
        nbytes = 0
        while True:
            buf = proc.stdout.read(chunk_bytes)
            if not buf:
                break
            ts_list.append(time.monotonic())
            nbytes += len(buf)
            cf_list.append(nbytes // 4)
            chunks.append(buf)
        err = proc.stderr.read().decode("utf-8", errors="replace")
        proc.wait()
        t1 = time.monotonic()

        raw = b"".join(chunks)
        n_frames = len(raw) // 4
        raw = raw[: n_frames * 4]
        arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).astype(np.float64) / 32768.0
        rms_l = float(20.0 * np.log10(np.sqrt(np.mean(arr[:, 0] ** 2)) + 1e-12))
        rms_r = float(20.0 * np.log10(np.sqrt(np.mean(arr[:, 1] ** 2)) + 1e-12))
        xruns = len(re.findall(r"overrun|underrun|xrun", err, re.IGNORECASE))

        ts = np.array(ts_list)
        cf = np.array(cf_list, dtype=np.float64)
        if len(ts) > 60:
            sel = slice(25, len(ts) - 25)
            meas_rate, _ = np.polyfit(ts[sel] - ts[sel][0], cf[sel], 1)
            ppm = float((meas_rate - fs) / fs * 1e6)
            t_first = float(ts[25] - cf[25] / meas_rate)
        else:
            meas_rate, ppm, t_first = float(fs), 0.0, t0

        results[name] = {
            "raw": raw,
            "dev": dev,
            "n_frames": n_frames,
            "elapsed_s": round(t1 - t0, 4),
            "rc": proc.returncode,
            "xruns": xruns,
            "meas_rate_hz": round(float(meas_rate), 4),
            "ppm_vs_pi": round(ppm, 2),
            "t_first_frame": t_first,
            "rms_fl_dbfs": round(rms_l, 2),
            "rms_fr_dbfs": round(rms_r, 2),
        }

    threads = [threading.Thread(target=worker, args=(n, d)) for n, d in AUDIO_DEVS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def write_wav(path, raw_bytes, fs=FS):
    """Write 2-channel S16_LE PCM bytes to a WAV file."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(raw_bytes)


def capture_snapshots(out_dir):
    """Grab one 640x360 MJPG snapshot per camera if requested."""
    import cv2

    saved = []
    for name, dev in VIDEO_DEVS:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_FPS, 10)
        frame = None
        for _ in range(6):
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        if frame is not None:
            out_path = os.path.join(out_dir, f"{name}.jpg")
            cv2.imwrite(out_path, frame)
            saved.append(out_path)
    return saved


def main():
    global AUDIO_DEVS, VIDEO_DEVS
    parser = argparse.ArgumentParser(description="Record dual-C925e audio bench clip.")
    parser.add_argument("--duration", type=int, default=20, help="Recording length in seconds (default: 20)")
    parser.add_argument("--label", type=str, default="tv_show", help="Short label for folder name")
    parser.add_argument("--note", type=str, default="", help="Optional scene note stored in meta.json")
    parser.add_argument("--snap", action="store_true", help="Also save one 640x360 JPEG snapshot per camera")
    parser.add_argument("--cam1", type=str, default="auto", help="Override cam1 ALSA device (default: auto)")
    parser.add_argument("--cam2", type=str, default="auto", help="Override cam2 ALSA device (default: auto)")
    args = parser.parse_args()

    auto_audio = require_dual_audio(prefix="cam") if ("auto" in (args.cam1, args.cam2)) else []
    AUDIO_DEVS = [
        ("cam1", auto_audio[0][1] if args.cam1 == "auto" else args.cam1),
        ("cam2", auto_audio[1][1] if args.cam2 == "auto" else args.cam2),
    ]
    if args.snap:
        VIDEO_DEVS = require_dual_video(prefix="cam")

    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", args.label).strip("_") or "clip"
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(BASE_DIR, "recordings", f"{stamp}_{safe_label}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Using audio devices: {AUDIO_DEVS}")
    print(f"Recording {args.duration}s @ {FS} Hz stereo from both webcams -> {out_dir}")
    res = capture_audio(args.duration, fs=FS)

    meta = {
        "created_local": datetime.datetime.now().isoformat(timespec="seconds"),
        "label": safe_label,
        "note": args.note,
        "sample_rate_hz": FS,
        "duration_requested_s": args.duration,
        "channels_per_cam": 2,
        "rel_sro_ppm_cam1_minus_cam2": round(res["cam1"]["ppm_vs_pi"] - res["cam2"]["ppm_vs_pi"], 2),
        "wall_first_frame_offset_ms_cam1_minus_cam2": round(
            (res["cam1"]["t_first_frame"] - res["cam2"]["t_first_frame"]) * 1000.0, 2
        ),
        "devices": {},
    }

    for name, _ in AUDIO_DEVS:
        wav_path = os.path.join(out_dir, f"{name}.wav")
        write_wav(wav_path, res[name]["raw"], fs=FS)
        info = {k: v for k, v in res[name].items() if k != "raw"}
        info["wav"] = f"{name}.wav"
        meta["devices"][name] = info
        print(
            f"  [{name}] {info['n_frames']} frames ({info['n_frames']/FS:.2f}s) | "
            f"xruns={info['xruns']} | FL={info['rms_fl_dbfs']} dBFS, FR={info['rms_fr_dbfs']} dBFS | "
            f"clock={info['ppm_vs_pi']:+.1f} ppm"
        )

    if args.snap:
        snaps = capture_snapshots(out_dir)
        meta["snapshots"] = [os.path.basename(p) for p in snaps]
        print(f"  Saved {len(snaps)} camera snapshots.")

    meta_path = os.path.join(out_dir, "meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Saved clip to {out_dir}\n"
        f"  Relative HW SRO (cam1 - cam2): {meta['rel_sro_ppm_cam1_minus_cam2']:+.2f} ppm | "
        f"Wall startup offset: {meta['wall_first_frame_offset_ms_cam1_minus_cam2']:+.2f} ms"
    )


if __name__ == "__main__":
    main()
