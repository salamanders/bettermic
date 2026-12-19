#!/usr/bin/env python3
"""
Hardware verification suite for Raspberry Pi 3B + dual Logitech C925e webcams.

Tests performed (all numerical output; no audio/video saved to disk):
  1. Stereo capsule independence, ITD (GCC-PHAT), coherence, and PSD on both C925e mics.
  2. Simultaneous dual-webcam audio capture (20s) to measure inter-camera clock drift (SRO in ppm)
     and startup offset (STO) via windowed cross-camera GCC-PHAT and sample counts.
  3. Simultaneous USB 2.0 bus stress test (15s): 2x MJPG video + 2x 32 kHz stereo audio capture
     + 3.5mm silent playback, measuring FPS, ALSA Xruns, CPU load, and dwc_otg IRQ rate.
  4. V4L2 manual exposure/focus lock test, exposure-change frame lag, and 640x480 vs 640x360
     horizontal FOV crop check.
"""

import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import signal

from pathlib import Path
import sys as _sys

_RPI_NODE_DIR = Path(__file__).resolve().parents[2] / "capture" / "rpi_node"
if str(_RPI_NODE_DIR) not in _sys.path:
    _sys.path.insert(0, str(_RPI_NODE_DIR))
from devices import detect_playback_device, detect_webcams


SAMPLE_RATE = 32000
AUDIO_DEVS = []
VIDEO_DEVS = []
PLAYBACK_DEV = "default"
PLAYBACK_LABEL = "Playback"


def init_devices():
    global AUDIO_DEVS, VIDEO_DEVS, PLAYBACK_DEV, PLAYBACK_LABEL
    cams = detect_webcams()
    if len(cams) < 2:
        raise RuntimeError(f"Expected 2 capture webcams, found {len(cams)}.")
    AUDIO_DEVS = [(f"Cam{i+1} ({c.audio})", c.audio) for i, c in enumerate(cams[:2])]
    VIDEO_DEVS = [(f"Cam{i+1} ({c.video})", c.video) for i, c in enumerate(cams[:2]) if c.video]
    PLAYBACK_DEV, PLAYBACK_LABEL = detect_playback_device()
    print(f"Auto-detected audio: {AUDIO_DEVS}")
    print(f"Auto-detected video: {VIDEO_DEVS}")
    print(f"Auto-detected playback: {PLAYBACK_LABEL}")


def read_cpu_stat():
    with open("/proc/stat", "r") as f:
        line = f.readline().split()
    vals = [int(x) for x in line[1:]]
    idle = vals[3] + vals[4]
    total = sum(vals)
    return idle, total


def read_dwc_irqs():
    total = 0
    with open("/proc/interrupts", "r") as f:
        for line in f:
            if "dwc_otg" in line or "xhci" in line:
                parts = line.split()
                for p in parts[1:5]:
                    if p.isdigit():
                        total += int(p)
    return total


def gcc_phat(sig, refsig, fs=SAMPLE_RATE, max_tau=None, interp=4):
    """Fast GCC-PHAT lag (seconds) with parabolic sub-sample refinement and PSR."""
    n = sig.shape[0] + refsig.shape[0]
    nfft = 1 << (n - 1).bit_length()
    SIG = np.fft.rfft(sig, n=nfft)
    REFSIG = np.fft.rfft(refsig, n=nfft)
    R = SIG * np.conj(REFSIG)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (freqs >= 250.0) & (freqs <= 7000.0)
    R_phat = np.zeros_like(R)
    mag = np.abs(R[band])
    R_phat[band] = R[band] / np.maximum(mag, 1e-12)

    cc = np.fft.irfft(R_phat, n=interp * nfft)
    max_shift = int(interp * nfft / 2)
    if max_tau is not None:
        max_shift = min(int(interp * fs * max_tau), max_shift)

    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    idx = int(np.argmax(cc))
    peak = float(cc[idx])
    # Parabolic interpolation around peak
    delta = 0.0
    if 0 < idx < len(cc) - 1:
        y0, y1, y2 = cc[idx - 1], cc[idx], cc[idx + 1]
        denom = (y0 - 2 * y1 + y2)
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
    mask = np.ones(len(cc), dtype=bool)
    lo = max(0, idx - 2 * interp)
    hi = min(len(cc), idx + 2 * interp + 1)
    mask[lo:hi] = False
    noise_std = float(np.std(cc[mask])) + 1e-12
    psr = peak / noise_std
    shift = (idx + delta) - max_shift
    tau = shift / float(interp * fs)
    return tau, peak, psr


def record_dual_audio(duration_s, fs=SAMPLE_RATE):
    """Launch two synchronized-start arecord processes, track monotonic sample clock rates, and capture raw S16_LE stereo."""
    results = {}
    barrier = threading.Barrier(len(AUDIO_DEVS))
    chunk_frames = 1024  # 32 ms @ 32 kHz
    chunk_bytes = chunk_frames * 4  # 2 ch * 2 bytes

    def worker(label, dev):
        cmd = [
            "arecord",
            "-D", dev,
            "-f", "S16_LE",
            "-r", str(fs),
            "-c", "2",
            "-t", "raw",
            "-d", str(int(duration_s)),
        ]
        barrier.wait()
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        chunks = []
        ts_list = []
        cum_frames = []
        total_bytes = 0
        while True:
            data = proc.stdout.read(chunk_bytes)
            if not data:
                break
            now = time.monotonic()
            chunks.append(data)
            total_bytes += len(data)
            ts_list.append(now)
            cum_frames.append(total_bytes // 4)
        err = proc.stderr.read()
        proc.wait()
        t1 = time.monotonic()
        err_txt = err.decode("utf-8", errors="replace")
        xruns = len(re.findall(r"overrun|underrun|xrun", err_txt, re.IGNORECASE))
        raw = b"".join(chunks)
        samples = np.frombuffer(raw, dtype=np.int16)
        n_frames = len(samples) // 2
        stereo = samples[: n_frames * 2].reshape(-1, 2).astype(np.float64) / 32768.0

        # Estimate hardware sample rate relative to Pi monotonic clock (skip first/last 1s startup/teardown)
        ts_arr = np.array(ts_list)
        cf_arr = np.array(cum_frames, dtype=np.float64)
        if len(ts_arr) > 80:
            sel = slice(35, len(ts_arr) - 35)
            meas_rate, _ = np.polyfit(ts_arr[sel] - ts_arr[sel][0], cf_arr[sel], 1)
            ppm_vs_pi = (meas_rate - fs) / fs * 1e6
            t_first_frame = ts_arr[35] - cf_arr[35] / meas_rate
        else:
            meas_rate, ppm_vs_pi, t_first_frame = float(fs), 0.0, t0

        results[label] = {
            "stereo": stereo,
            "n_frames": n_frames,
            "elapsed": t1 - t0,
            "rc": proc.returncode,
            "xruns": xruns,
            "stderr": err_txt.strip(),
            "meas_rate": meas_rate,
            "ppm_vs_pi": ppm_vs_pi,
            "t_first_frame": t_first_frame,
        }

    threads = [threading.Thread(target=worker, args=(lbl, dev)) for lbl, dev in AUDIO_DEVS]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def test_1_and_2_audio():
    print("=" * 72)
    print("TEST 1 & 2: C925e STEREO INDEPENDENCE, ITD, SPECTRUM & INTER-CAM DRIFT")
    print("=" * 72)
    dur = 20
    print(f"Capturing {dur}s simultaneous 32 kHz stereo from both C925e cameras...")
    res = record_dual_audio(dur, fs=SAMPLE_RATE)

    for label, _ in AUDIO_DEVS:
        r = res[label]
        st = r["stereo"]
        fl, fr = st[:, 0], st[:, 1]
        rms_l = 20 * np.log10(np.sqrt(np.mean(fl**2)) + 1e-12)
        rms_r = 20 * np.log10(np.sqrt(np.mean(fr**2)) + 1e-12)
        diff_rms = 20 * np.log10(np.sqrt(np.mean((fl - fr) ** 2)) + 1e-12)
        sum_rms = 20 * np.log10(np.sqrt(np.mean((fl + fr) ** 2)) + 1e-12)
        exact_equal = np.array_equal(fl, fr)
        corr0 = float(np.corrcoef(fl, fr)[0, 1]) if (np.std(fl) > 0 and np.std(fr) > 0) else 0.0

        # Windowed within-cam GCC-PHAT (1s windows, max lag +/- 1.5 ms)
        win_len = SAMPLE_RATE
        taus, psrs = [], []
        for start in range(SAMPLE_RATE, len(fl) - win_len, win_len):
            tau, _, psr = gcc_phat(fl[start : start + win_len], fr[start : start + win_len],
                                   fs=SAMPLE_RATE, max_tau=0.0015, interp=4)
            if psr > 5.0:
                taus.append(tau * 1e6)  # microseconds
                psrs.append(psr)

        # Loudest vs quietest 0.5s segments to separate TV signal from mic self-noise
        seg_len = SAMPLE_RATE // 2
        n_segs = len(fl) // seg_len
        seg_e = np.array([np.mean(fl[i * seg_len : (i + 1) * seg_len] ** 2) for i in range(n_segs)])
        order = np.argsort(seg_e)
        quiet_idx = order[: max(4, n_segs // 5)]
        loud_idx = order[-max(6, n_segs // 4) :]
        fl_loud = np.concatenate([fl[i * seg_len : (i + 1) * seg_len] for i in loud_idx])
        fr_loud = np.concatenate([fr[i * seg_len : (i + 1) * seg_len] for i in loud_idx])
        fl_quiet = np.concatenate([fl[i * seg_len : (i + 1) * seg_len] for i in quiet_idx])
        fr_quiet = np.concatenate([fr[i * seg_len : (i + 1) * seg_len] for i in quiet_idx])
        loud_rms = 20 * np.log10(np.sqrt(np.mean(fl_loud**2)) + 1e-12)
        quiet_rms = 20 * np.log10(np.sqrt(np.mean(fl_quiet**2)) + 1e-12)
        corr_loud = float(np.corrcoef(fl_loud, fr_loud)[0, 1])
        corr_quiet = float(np.corrcoef(fl_quiet, fr_quiet)[0, 1])

        # Coherence & cross-spectrum phase on LOUD segments (high SNR)
        f_coh, Cxy_loud = signal.coherence(fl_loud, fr_loud, fs=SAMPLE_RATE, nperseg=1024)
        _, Cxy_quiet = signal.coherence(fl_quiet, fr_quiet, fs=SAMPLE_RATE, nperseg=1024)
        _, Pxy_loud = signal.csd(fl_loud, fr_loud, fs=SAMPLE_RATE, nperseg=1024)
        f_psd, Pxx_loud = signal.welch(fl_loud, fs=SAMPLE_RATE, nperseg=1024)
        _, Pxx_quiet = signal.welch(fl_quiet, fs=SAMPLE_RATE, nperseg=1024)
        tau_loud, _, psr_loud = gcc_phat(fl_loud, fr_loud, fs=SAMPLE_RATE, max_tau=0.0015, interp=4)

        def band_mean(f_arr, vals, lo, hi):
            m = (f_arr >= lo) & (f_arr < hi)
            return float(np.mean(vals[m]))

        def band_phase_deg(f_arr, csd, lo, hi):
            m = (f_arr >= lo) & (f_arr < hi)
            return float(np.degrees(np.angle(np.mean(csd[m]))))

        def band_db(f_arr, p, lo, hi):
            return 10 * np.log10(band_mean(f_arr, p, lo, hi) + 1e-20)

        print(f"\n[{label}] rc={r['rc']} frames={r['n_frames']} ({r['n_frames']/SAMPLE_RATE:.3f}s) "
              f"wall={r['elapsed']:.3f}s xruns={r['xruns']}")
        print(f"  Measured USB HW clock: {r['meas_rate']:.3f} Hz ({r['ppm_vs_pi']:+.1f} ppm vs Pi clock)")
        print(f"  RMS(FL)={rms_l:.1f} dBFS | RMS(FR)={rms_r:.1f} dBFS | "
              f"RMS(FL-FR)={diff_rms:.1f} dBFS | RMS(FL+FR)={sum_rms:.1f} dBFS")
        print(f"  Identical FL==FR? {exact_equal} | corr_all={corr0:.4f} | "
              f"corr_LOUD({loud_rms:.1f}dBFS)={corr_loud:.4f} | corr_QUIET({quiet_rms:.1f}dBFS)={corr_quiet:.4f}")
        print(f"  Loud-only GCC-PHAT ITD: {tau_loud*1e6:+.1f} us ({tau_loud*SAMPLE_RATE:+.2f} samp, PSR={psr_loud:.1f}, "
              f"|c*tau|={abs(tau_loud)*343*100:.1f} cm)")
        if taus:
            med_tau = float(np.median(taus))
            std_tau = float(np.std(taus))
            print(f"  Windowed GCC-PHAT ITD (n={len(taus)} wins, PSR med={np.median(psrs):.1f}): "
                  f"median={med_tau:+.1f} us (std={std_tau:.1f} us)")
        print("  LOUD  Coherence |gamma|^2: "
              f"200-500Hz={band_mean(f_coh,Cxy_loud,200,500):.3f}, "
              f"500-1.5kHz={band_mean(f_coh,Cxy_loud,500,1500):.3f}, "
              f"1.5-4kHz={band_mean(f_coh,Cxy_loud,1500,4000):.3f}, "
              f"4-8kHz={band_mean(f_coh,Cxy_loud,4000,8000):.3f}")
        print("  LOUD  Cross-Phase (deg):   "
              f"200-500Hz={band_phase_deg(f_coh,Pxy_loud,200,500):+6.1f}, "
              f"500-1.5kHz={band_phase_deg(f_coh,Pxy_loud,500,1500):+6.1f}, "
              f"1.5-4kHz={band_phase_deg(f_coh,Pxy_loud,1500,4000):+6.1f}, "
              f"4-8kHz={band_phase_deg(f_coh,Pxy_loud,4000,8000):+6.1f}")
        print("  QUIET Coherence |gamma|^2: "
              f"200-500Hz={band_mean(f_coh,Cxy_quiet,200,500):.3f}, "
              f"500-1.5kHz={band_mean(f_coh,Cxy_quiet,500,1500):.3f}, "
              f"1.5-4kHz={band_mean(f_coh,Cxy_quiet,1500,4000):.3f}, "
              f"4-8kHz={band_mean(f_coh,Cxy_quiet,4000,8000):.3f}")
        print("  LOUD vs QUIET PSD (dB/Hz): "
              f"300-1kHz={band_db(f_psd,Pxx_loud,300,1000):.1f}/{band_db(f_psd,Pxx_quiet,300,1000):.1f}, "
              f"1-4kHz={band_db(f_psd,Pxx_loud,1000,4000):.1f}/{band_db(f_psd,Pxx_quiet,1000,4000):.1f}, "
              f"4-8kHz={band_db(f_psd,Pxx_loud,4000,8000):.1f}/{band_db(f_psd,Pxx_quiet,4000,8000):.1f}")

    # Direct hardware clock drift comparison (pure timestamp-based, independent of room audio!)
    r1 = res[AUDIO_DEVS[0][0]]
    r2 = res[AUDIO_DEVS[1][0]]
    rel_ppm_hw = (r1["meas_rate"] - r2["meas_rate"]) / SAMPLE_RATE * 1e6
    sto_wall_ms = (r1["t_first_frame"] - r2["t_first_frame"]) * 1000.0
    print("\n--- Cross-Camera Hardware Clock & Acoustic Sync (Cam1 vs Cam2) ---")
    print(f"  Direct HW-timestamp SRO (Cam1 - Cam2): {rel_ppm_hw:+.2f} ppm "
          f"(Cam1={r1['ppm_vs_pi']:+.1f} ppm, Cam2={r2['ppm_vs_pi']:+.1f} ppm vs Pi clock)")
    print(f"  Wall-clock first-frame offset (Cam1 - Cam2): {sto_wall_ms:+.2f} ms")
    if abs(rel_ppm_hw) > 0.5:
        t180_3k = 1.0 / (2.0 * 3000.0 * abs(rel_ppm_hw) * 1e-6)
        t180_1k = 1.0 / (2.0 * 1000.0 * abs(rel_ppm_hw) * 1e-6)
        print(f"  => Uncompensated time to 180-deg phase null: {t180_3k:.1f}s @ 3 kHz | {t180_1k:.1f}s @ 1 kHz")

    # Acoustic cross-camera lag check
    s1 = r1["stereo"][:, 0]
    s2 = r2["stereo"][:, 0]
    n_min = min(len(s1), len(s2))
    s1, s2 = s1[:n_min], s2[:n_min]
    win = 2 * SAMPLE_RATE
    step = 2 * SAMPLE_RATE
    times_s, lags_us, psrs_x = [], [], []
    for start in range(SAMPLE_RATE, n_min - win, step):
        tau, _, psr = gcc_phat(s1[start : start + win], s2[start : start + win],
                               fs=SAMPLE_RATE, max_tau=0.150, interp=4)
        t_mid = (start + win / 2) / SAMPLE_RATE
        times_s.append(t_mid)
        lags_us.append(tau * 1e6)
        psrs_x.append(psr)
    for t_m, lg, p in zip(times_s, lags_us, psrs_x):
        print(f"  t={t_m:4.1f}s: acoustic cross-cam lag = {lg:+9.1f} us ({lg*1e-6*SAMPLE_RATE:+7.2f} samp) | PSR={p:5.1f}")


def run_stress_config(width, height, fps, duration_s=12):
    print(f"\n--- Stress Config: 2x MJPG {width}x{height}@{fps}fps + 2x 32kHz Stereo Capture + 3.5mm Silent Out ({duration_s}s) ---")
    stop_evt = threading.Event()
    vid_stats = {}
    aud_stats = {}

    def cam_worker(label, dev):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            vid_stats[label] = {"error": "failed to open"}
            return
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)])

        frames = 0
        fails = 0
        dts = []
        t_start = time.monotonic()
        t_prev = t_start
        while not stop_evt.is_set():
            ok, frame = cap.read()
            now = time.monotonic()
            if ok and frame is not None:
                frames += 1
                if frames > 1:
                    dts.append((now - t_prev) * 1000.0)
                t_prev = now
            else:
                fails += 1
                time.sleep(0.01)
        elapsed = time.monotonic() - t_start
        cap.release()
        vid_stats[label] = {
            "actual": f"{actual_w}x{actual_h} {fourcc_str} (req {fps}fps, rep {actual_fps:.1f})",
            "frames": frames,
            "fails": fails,
            "meas_fps": frames / max(elapsed, 1e-6),
            "dt_p50_ms": float(np.median(dts)) if dts else 0.0,
            "dt_p95_ms": float(np.percentile(dts, 95)) if dts else 0.0,
            "dt_max_ms": float(np.max(dts)) if dts else 0.0,
        }

    def audio_cap_worker(label, dev):
        cmd = ["arecord", "-D", dev, "-f", "S16_LE", "-r", str(SAMPLE_RATE),
               "-c", "2", "-t", "raw", "-d", str(duration_s)]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        _, err = proc.communicate()
        txt = err.decode("utf-8", errors="replace")
        xruns = len(re.findall(r"overrun|underrun|xrun", txt, re.IGNORECASE))
        aud_stats[label] = {"rc": proc.returncode, "xruns": xruns, "err": txt.strip()}

    def audio_play_worker():
        # Stream silence to auto-detected non-USB playback output
        cmd = ["aplay", "-D", PLAYBACK_DEV, "-f", "S16_LE", "-r", str(SAMPLE_RATE),
               "-c", "2", "-t", "raw"]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        chunk = bytes(SAMPLE_RATE // 10 * 4)  # 100 ms of stereo 16-bit zeros
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < duration_s and proc.poll() is None:
                proc.stdin.write(chunk)
                proc.stdin.flush()
                time.sleep(0.08)
        except BrokenPipeError:
            pass
        try:
            proc.stdin.close()
        except Exception:
            pass
        err = proc.stderr.read()
        proc.wait(timeout=5)
        txt = err.decode("utf-8", errors="replace")
        xruns = len(re.findall(r"overrun|underrun|xrun", txt, re.IGNORECASE))
        aud_stats[PLAYBACK_LABEL] = {"rc": proc.returncode, "xruns": xruns, "err": txt.strip()}

    idle0, total0 = read_cpu_stat()
    irq0 = read_dwc_irqs()
    t0 = time.monotonic()

    v_threads = [threading.Thread(target=cam_worker, args=(l, d)) for l, d in VIDEO_DEVS]
    a_threads = [threading.Thread(target=audio_cap_worker, args=(l, d)) for l, d in AUDIO_DEVS]
    p_thread = threading.Thread(target=audio_play_worker)

    for t in v_threads + a_threads + [p_thread]:
        t.start()

    time.sleep(duration_s)
    stop_evt.set()

    for t in v_threads + a_threads + [p_thread]:
        t.join()

    dt_wall = time.monotonic() - t0
    idle1, total1 = read_cpu_stat()
    irq1 = read_dwc_irqs()
    cpu_pct = 100.0 * (1.0 - (idle1 - idle0) / max(total1 - total0, 1))
    irq_rate = (irq1 - irq0) / max(dt_wall, 1e-6)

    for l, _ in VIDEO_DEVS:
        s = vid_stats.get(l, {})
        if "error" in s:
            print(f"  [VID {l}] ERROR: {s['error']}")
        else:
            print(f"  [VID {l}] {s['actual']} | got {s['frames']} frames ({s['meas_fps']:.2f} fps), "
                  f"fails={s['fails']} | dt p50={s['dt_p50_ms']:.1f}ms p95={s['dt_p95_ms']:.1f}ms max={s['dt_max_ms']:.1f}ms")
    for l in [AUDIO_DEVS[0][0], AUDIO_DEVS[1][0], PLAYBACK_LABEL]:
        s = aud_stats.get(l, {})
        print(f"  [AUD {l}] rc={s.get('rc')} xruns={s.get('xruns')}")
        if s.get("rc", 0) != 0 or s.get("xruns", 0) > 0:
            print(f"     stderr: {s.get('err')}")
    print(f"  [SYS] Total CPU (all 4 cores): {cpu_pct:.1f}% | USB IRQ rate: {irq_rate:.0f}/s")


def test_3_usb_stress():
    print("\n" + "=" * 72)
    print("TEST 3: SIMULTANEOUS USB 2.0 STRESS TEST (2x VIDEO + 2x AUDIO + PLAYBACK)")
    print("=" * 72)
    run_stress_config(640, 360, 10, duration_s=8)


def v4l2_set(dev, **kwargs):
    args = ["v4l2-ctl", "-d", dev]
    for k, v in kwargs.items():
        args += ["-c", f"{k}={v}"]
    return subprocess.run(args, capture_output=True, text=True)


def v4l2_get(dev, *keys):
    args = ["v4l2-ctl", "-d", dev]
    for k in keys:
        args += ["-C", k]
    p = subprocess.run(args, capture_output=True, text=True)
    return p.stdout.strip()


def test_4_v4l2_and_crop():
    print("\n" + "=" * 72)
    print("TEST 4: V4L2 MANUAL CONTROLS, EXPOSURE LAG & 640x480 vs 640x360 CROP CHECK")
    print("=" * 72)
    if not VIDEO_DEVS:
        print("  No V4L2 video device detected; skipping.")
        return
    dev = VIDEO_DEVS[0][1]

    # Check menu labels for auto_exposure
    menu = subprocess.run(["v4l2-ctl", "-d", dev, "--list-ctrls-menus"], capture_output=True, text=True)
    for line in menu.stdout.splitlines():
        if any(k in line for k in ["auto_exposure", "Manual", "Aperture", "Priority", "focus_"]):
            print(" ", line)

    def grab_gray(w, h):
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame = None
        for _ in range(8):
            ok, f = cap.read()
            if ok:
                frame = f
        cap.release()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame is not None else None

    try:
        # Two-step V4L2 lock: disable auto modes FIRST, then write absolute values
        r1a = v4l2_set(dev, focus_automatic_continuous=0, auto_exposure=1,
                       white_balance_automatic=0, backlight_compensation=0)
        r1b = v4l2_set(dev, focus_absolute=0, exposure_time_absolute=800, gain=128)
        print(f"\nStep 1 (disable auto) rc={r1a.returncode} stderr={r1a.stderr.strip()!r}")
        print(f"Step 2 (set manual)   rc={r1b.returncode} stderr={r1b.stderr.strip()!r}")
        print("Readback:", v4l2_get(dev, "auto_exposure", "exposure_time_absolute", "gain",
                                      "focus_automatic_continuous", "focus_absolute").replace("\n", " | "))

        # Check 640x360 vs 640x480 horizontal crop using bright frames
        g_16_9 = grab_gray(640, 360)
        g_4_3 = grab_gray(640, 480)
        if g_16_9 is not None and g_4_3 is not None:
            print(f"  Frame brightness: 640x360 mean={np.mean(g_16_9):.1f} std={np.std(g_16_9):.1f} | "
                  f"640x480 mean={np.mean(g_4_3):.1f} std={np.std(g_4_3):.1f}")
            patch = g_16_9[90:270, 160:480]  # 180x320 center patch
            best_scale, best_score = 1.0, -1.0
            for scale in [0.95, 1.00, 1.05, 1.15, 1.25, 1.333, 1.40]:
                tw = int(round(patch.shape[1] * scale))
                th = int(round(patch.shape[0] * scale))
                if tw < g_4_3.shape[1] and th < g_4_3.shape[0]:
                    tmpl = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_AREA)
                    res = cv2.matchTemplate(g_4_3, tmpl, cv2.TM_CCOEFF_NORMED)
                    score = float(res.max())
                    print(f"  Crop check scale={scale:.3f}x: max NCC={score:.4f}")
                    if score > best_score:
                        best_score, best_scale = score, scale
            if best_scale > 1.2:
                print(f"  => VERDICT: 640x480 CROPS HORIZONTALLY (~{best_scale:.2f}x zoom -> ~55.8 deg hFOV)! Use 640x360 / 1280x720 for full 70.4 deg hFOV.")
            else:
                print(f"  => VERDICT: 640x480 preserves ~{best_scale:.2f}x horizontal scale (~70.4 deg hFOV).")

        # Measure exposure step lag (frames until brightness changes after v4l2-ctl exposure step)
        v4l2_set(dev, gain=64)
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        v4l2_set(dev, exposure_time_absolute=50)
        for _ in range(10):
            cap.read()
        ok, f0 = cap.read()
        b_low = float(np.mean(f0)) if ok else 0.0
        v4l2_set(dev, exposure_time_absolute=400)
        means = []
        for i in range(10):
            ok, fi = cap.read()
            means.append(float(np.mean(fi)) if ok else 0.0)
        cap.release()
        print(f"\n  Exposure step test (50 -> 400 @ 15fps): baseline mean={b_low:.1f}")
        print("  Frame means [+1..+10]:", [round(m, 1) for m in means])
    finally:
        # Restore defaults cleanly
        v4l2_set(dev, auto_exposure=3, focus_automatic_continuous=1, white_balance_automatic=1)
        print(f"  Restored {dev} controls to auto defaults.")


if __name__ == "__main__":
    init_devices()
    test_1_and_2_audio()
    test_3_usb_stress()
    test_4_v4l2_and_crop()
    print("\nALL HARDWARE TESTS COMPLETE.")
