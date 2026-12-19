#!/usr/bin/env python3
"""
BetterMic Desktop Fleet Capture Orchestrator (fleet_capture.py).

Coordinates scattered Pixel 4 phones (over Wi-Fi or USB ADB) and Raspberry Pi
USB webcam nodes (over LAN HTTP port 47822) under one shared session_id,
collects SHA-256 verified uploads into dropbox_server.py (port 47821), writes
session_manifest.json, and runs Gate 0 integrity & clock-drift checks.

Zero external runtime dependencies for fleet control/upload (optional numpy,
scipy, and soundfile unlock full Gate 0 audio-level & SRO checks).

Examples:
    python3 fleet_capture.py status
    python3 fleet_capture.py capture --duration 240 --label lr4m --video-phones all --run-gate0
    python3 fleet_capture.py start --session 20261217_190000_lr4m --video-phones all
    python3 fleet_capture.py stop --session 20261217_190000_lr4m --wait-upload --run-gate0
    python3 fleet_capture.py sync
    python3 fleet_capture.py gate0 --session-dir ./recordings/uploads/20261217_190000_lr4m
"""

import argparse
import csv
import importlib.util
import json
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "capture" / "android_recorder" / "tools"
CONNECT_SCRIPT = TOOLS_DIR / "connect_fleet.sh"
DEFAULT_HOSTS_FILE = TOOLS_DIR / "fleet_hosts.txt"
DEFAULT_OUT_DIR = REPO_ROOT / "recordings" / "uploads"

APP_PACKAGE = "com.bettermic.recorder"
MAIN_ACTIVITY = f"{APP_PACKAGE}/.MainActivity"
UPLOAD_JOB_ID = 4042
DROPBOX_DEFAULT_PORT = 47821
RPI_DEFAULT_PORT = 47822

_MODEL_CLEAN_RE = re.compile(r"[^a-z0-9]")
_PHONE_SANITIZE_RE = re.compile(r"[^a-z0-9_-]")
_SESSION_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9._-]")


def sanitize_session_id(raw: str, fallback: str = "") -> str:
    cleaned = _SESSION_SANITIZE_RE.sub("-", raw.strip()).strip(".-_")[:96].strip(".-_")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned


def compute_phone_id(android_id: str, model: str) -> str:
    """Matches LanDropboxDiscovery.phoneId() on Android."""
    aid = android_id.strip()
    suffix = aid[-6:] if len(aid) >= 6 else "000000"
    clean_model = _MODEL_CLEAN_RE.sub("", model.lower())[:8] or "p4"
    raw = f"{clean_model}-{suffix}".lower()
    cleaned = _PHONE_SANITIZE_RE.sub("-", raw).strip("-")
    return (cleaned or "pixel4")[:32]


def is_tcp_target(target: str) -> bool:
    return ":" in target


def local_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def parse_adb_devices_output(stdout: str) -> List[Tuple[str, str]]:
    devices: List[Tuple[str, str]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("List of devices attached") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            devices.append((parts[0], parts[1]))
    return devices


def _run_cmd(cmd: Sequence[str], timeout: float = 15.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        timeout=timeout,
        stdin=subprocess.DEVNULL,
    )


def _adb_shell_first_line(adb_bin: str, target: str, shell_args: Sequence[str], timeout: float = 8.0) -> str:
    try:
        res = _run_cmd([adb_bin, "-s", target, "shell", *shell_args], timeout=timeout)
        if res.returncode != 0:
            return ""
        for line in res.stdout.replace("\r", "").splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    except Exception:
        pass
    return ""


def _adb_battery_pct(adb_bin: str, target: str) -> int:
    try:
        res = _run_cmd([adb_bin, "-s", target, "shell", "dumpsys", "battery"], timeout=8.0)
        for line in res.stdout.replace("\r", "").splitlines():
            m = re.search(r"\blevel:\s*(\d+)", line)
            if m:
                return int(m.group(1))
    except Exception:
        pass
    return -1


def _adb_wifi_ip(adb_bin: str, target: str) -> str:
    try:
        res = _run_cmd([adb_bin, "-s", target, "shell", "ip", "-4", "addr", "show", "wlan0"], timeout=8.0)
        m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)/", res.stdout)
        if m:
            return m.group(1)
    except Exception:
        pass
    return ""


def _adb_app_phone_id(adb_bin: str, target: str) -> str:
    """Reads the app-scoped phoneId (SSAID) written by com.bettermic.recorder if available."""
    cmd = (
        "cat /sdcard/Android/data/com.bettermic.recorder/files/phone_id.txt 2>/dev/null "
        "|| grep -h '\"phoneId\"' /sdcard/Android/data/com.bettermic.recorder/files/sessions/*/meta.json "
        "2>/dev/null | tail -n 1"
    )
    line = _adb_shell_first_line(adb_bin, target, ["sh", "-c", cmd], timeout=8.0)
    if not line:
        return ""
    m = re.search(r'"phoneId"\s*:\s*"([^"]+)"', line)
    if m:
        return m.group(1).strip()
    if re.fullmatch(r"[a-z0-9_-]{3,32}", line):
        return line
    return ""


def discover_adb_fleet(
    adb_bin: str = "adb",
    auto_connect: bool = True,
    hosts_file: Path = DEFAULT_HOSTS_FILE,
    prefer_wifi: bool = False,
    target_filters: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    resolved_adb = shutil.which(adb_bin)
    if not resolved_adb:
        return []

    if auto_connect and hosts_file.is_file() and CONNECT_SCRIPT.is_file():
        try:
            _run_cmd([str(CONNECT_SCRIPT), "--hosts", str(hosts_file)], timeout=20.0)
        except Exception:
            pass

    res = _run_cmd([resolved_adb, "devices"], timeout=10.0)
    parsed = parse_adb_devices_output(res.stdout)
    online = [tgt for tgt, state in parsed if state == "device"]
    if prefer_wifi:
        ordered = [t for t in online if is_tcp_target(t)] + [t for t in online if not is_tcp_target(t)]
    else:
        ordered = [t for t in online if not is_tcp_target(t)] + [t for t in online if is_tcp_target(t)]

    def inspect_target(target: str) -> Dict[str, Any]:
        hw = _adb_shell_first_line(resolved_adb, target, ["getprop", "ro.serialno"]) or target
        model = _adb_shell_first_line(resolved_adb, target, ["getprop", "ro.product.model"]) or "Pixel 4"
        app_pid = _adb_app_phone_id(resolved_adb, target)
        if app_pid:
            phone_id = app_pid
            phone_id_exact = True
        else:
            android_id = _adb_shell_first_line(resolved_adb, target, ["settings", "get", "secure", "android_id"])
            phone_id = compute_phone_id(android_id, model)
            phone_id_exact = False
        batt = _adb_battery_pct(resolved_adb, target)
        wifi_ip = _adb_wifi_ip(resolved_adb, target)
        return {
            "adbTarget": target,
            "hwSerial": hw,
            "link": "WIFI" if is_tcp_target(target) else "USB",
            "model": model,
            "phoneId": phone_id,
            "phoneIdExact": phone_id_exact,
            "batteryPct": batt,
            "wifiIp": wifi_ip,
        }

    inspected: List[Dict[str, Any]] = []
    if ordered:
        with ThreadPoolExecutor(max_workers=min(8, len(ordered))) as pool:
            futs = [pool.submit(inspect_target, t) for t in ordered]
            for fut in futs:
                inspected.append(fut.result())

    # Deduplicate by hardware serial preserving preferred link order
    unique: List[Dict[str, Any]] = []
    seen_hw = set()
    wanted = {f.strip().lower() for f in target_filters if f.strip()}
    for item in inspected:
        if item["hwSerial"] in seen_hw:
            continue
        if wanted and not (
            item["adbTarget"].lower() in wanted
            or item["hwSerial"].lower() in wanted
            or item["phoneId"].lower() in wanted
        ):
            continue
        seen_hw.add(item["hwSerial"])
        unique.append(item)
    return unique


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def discover_rpi_fleet(
    explicit_urls: Sequence[str] = (),
    auto_discover: bool = True,
    port: int = RPI_DEFAULT_PORT,
) -> List[Dict[str, Any]]:
    nodes: Dict[str, Dict[str, Any]] = {}
    if auto_discover:
        rpi_mod_path = REPO_ROOT / "capture" / "rpi_node" / "rpi_node_agent.py"
        if rpi_mod_path.is_file():
            rpi_mod = _load_module("_bettermic_rpi_node", rpi_mod_path)
            for item in rpi_mod.discover_rpi_nodes(port=port, timeout=1.2):
                nodes[item["url"].rstrip("/")] = item

    for raw in explicit_urls:
        url = raw.strip().rstrip("/")
        if not url:
            continue
        if not url.startswith("http://") and not url.startswith("https://"):
            url = f"http://{url}"
        if url not in nodes:
            nodes[url] = {"url": url, "nodeId": ""}

    # Query /status on every node so we know nodeId and liveness
    verified: List[Dict[str, Any]] = []
    for url, info in nodes.items():
        try:
            st = http_json("GET", f"{url}/status", timeout=3.0)
            verified.append(
                {
                    "url": url,
                    "nodeId": st.get("nodeId") or info.get("nodeId") or "rpi-node",
                    "state": st.get("state", "unknown"),
                    "ip": st.get("ip") or info.get("ip", ""),
                    "diskFreeGb": st.get("diskFreeGb"),
                }
            )
        except Exception as exc:
            verified.append(
                {
                    "url": url,
                    "nodeId": info.get("nodeId") or "rpi-unreachable",
                    "state": f"unreachable ({exc})",
                    "ip": info.get("ip", ""),
                }
            )
    return verified


def http_json(method: str, url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 15.0) -> Dict[str, Any]:
    data = None
    headers: Dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(data))
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace").strip()
        return json.loads(raw) if raw else {}


def probe_dropbox(url: str, timeout: float = 1.2) -> bool:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200 and "bettermic-dropbox" in resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return False


def ensure_dropbox_server(
    out_dir: Path,
    port: int = DROPBOX_DEFAULT_PORT,
    dropbox_url: str = "",
    auto_start: bool = True,
) -> Tuple[str, str, Optional[ThreadingHTTPServer]]:
    """
    Returns (lan_url_for_devices, local_status_url, embedded_server_or_None).
    Uses an existing dropbox_server.py if healthy, or launches one in-process.
    """
    if dropbox_url:
        cleaned = dropbox_url.rstrip("/")
        return cleaned, cleaned, None

    local_url = f"http://127.0.0.1:{port}"
    lan_url = f"http://{local_lan_ip()}:{port}"
    if probe_dropbox(local_url):
        return lan_url, local_url, None

    if not auto_start:
        return lan_url, local_url, None

    dropbox_mod = _load_module("_bettermic_dropbox_server", TOOLS_DIR / "dropbox_server.py")
    out_dir.mkdir(parents=True, exist_ok=True)
    dropbox_mod.start_udp_responder("0.0.0.0", port)
    server = ThreadingHTTPServer(("0.0.0.0", port), dropbox_mod.make_handler(out_dir))
    thread = threading.Thread(target=server.serve_forever, name="BetterMicEmbeddedDropbox", daemon=True)
    thread.start()
    return lan_url, local_url, server


def should_enable_video(phone: Dict[str, Any], video_spec: str) -> bool:
    spec = video_spec.strip().lower()
    if spec in ("", "none", "false", "0", "off"):
        return False
    if spec in ("all", "true", "1", "on"):
        return True
    wanted = {tok.strip().lower() for tok in spec.split(",") if tok.strip()}
    return (
        phone.get("phoneId", "").lower() in wanted
        or phone.get("hwSerial", "").lower() in wanted
        or phone.get("adbTarget", "").lower() in wanted
    )


def build_start_adb_args(
    adb_bin: str,
    target: str,
    session_id: str,
    record_video: bool,
    dropbox_url: str = "",
    chunk_duration_ms: int = 0,
) -> List[str]:
    am_parts = [
        "am",
        "start",
        "-n",
        MAIN_ACTIVITY,
        "--es",
        "action",
        "start",
        "--ez",
        "record_video",
        "true" if record_video else "false",
        "--es",
        "session_id",
        session_id,
    ]
    if dropbox_url:
        am_parts.extend(["--es", "dropbox_url", dropbox_url])
    if chunk_duration_ms > 0:
        am_parts.extend(["--el", "chunk_duration_ms", str(chunk_duration_ms)])
    # Wake display before delivering intent so Android 17 grants while-in-use mic/camera FGS eligibility
    shell_cmd = (
        "input keyevent 224 >/dev/null 2>&1; "
        "wm dismiss-keyguard >/dev/null 2>&1 || true; "
        + " ".join(am_parts)
    )
    return [adb_bin, "-s", target, "shell", shell_cmd]


def build_stop_adb_args(adb_bin: str, target: str) -> List[str]:
    return [
        adb_bin,
        "-s",
        target,
        "shell",
        "am",
        "start",
        "-n",
        MAIN_ACTIVITY,
        "--es",
        "action",
        "stop",
    ]


def build_sync_adb_args(adb_bin: str, target: str, dropbox_url: str = "") -> List[str]:
    cmd = [
        adb_bin,
        "-s",
        target,
        "shell",
        "am",
        "start",
        "-n",
        MAIN_ACTIVITY,
        "--es",
        "action",
        "sync_now",
    ]
    if dropbox_url:
        cmd.extend(["--es", "dropbox_url", dropbox_url])
    return cmd


def build_force_jobscheduler_args(adb_bin: str, target: str) -> List[str]:
    return [
        adb_bin,
        "-s",
        target,
        "shell",
        "cmd",
        "jobscheduler",
        "run",
        "-f",
        APP_PACKAGE,
        str(UPLOAD_JOB_ID),
    ]


def trigger_phones_parallel(
    phones: Sequence[Dict[str, Any]],
    cmd_builder,
    timeout: float = 15.0,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    if not phones:
        return results

    def run_one(phone: Dict[str, Any]) -> Dict[str, Any]:
        cmd = cmd_builder(phone)
        try:
            res = _run_cmd(cmd, timeout=timeout)
            return {
                "phoneId": phone["phoneId"],
                "hwSerial": phone["hwSerial"],
                "adbTarget": phone["adbTarget"],
                "ok": res.returncode == 0,
                "stdout": res.stdout.strip(),
                "stderr": res.stderr.strip(),
            }
        except Exception as exc:
            return {
                "phoneId": phone["phoneId"],
                "hwSerial": phone["hwSerial"],
                "adbTarget": phone["adbTarget"],
                "ok": False,
                "stderr": str(exc),
            }

    with ThreadPoolExecutor(max_workers=min(8, len(phones))) as pool:
        futs = [pool.submit(run_one, p) for p in phones]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["phoneId"])
    return results


def wait_for_uploads(
    status_url: str,
    session_id: str,
    expected_ids: Sequence[str],
    timeout_s: float = 300.0,
    poll_s: float = 2.0,
    expected_phone_count: Optional[int] = None,
    expected_rpi_ids: Sequence[str] = (),
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    expected = set(expected_ids)
    expected_rpis = set(expected_rpi_ids)
    total_expected = (
        (expected_phone_count + len(expected_rpis))
        if expected_phone_count is not None
        else len(expected)
    )
    checked_in: Dict[str, Dict[str, Any]] = {}
    if total_expected <= 0:
        return checked_in, []

    deadline = time.monotonic() + max(1.0, timeout_s)
    endpoint = f"{status_url.rstrip('/')}/status"
    while True:
        try:
            data = http_json("GET", endpoint, timeout=5.0)
            for row in data.get("phones", []):
                if row.get("sessionId") != session_id:
                    continue
                nid = str(row.get("phoneId", ""))
                if not nid or nid in checked_in:
                    continue
                is_rpi = row.get("nodeType") == "rpi_webcam" or nid in expected_rpis
                accept = (
                    (nid in expected)
                    or (expected_phone_count is not None and not is_rpi)
                    or (nid in expected_rpis)
                )
                if accept:
                    checked_in[nid] = row
                    total_mb = sum(f.get("bytes", 0) for f in row.get("files", [])) / (1024 * 1024)
                    print(
                        f"  [upload] {nid} checked in ({len(row.get('files', []))} files, {total_mb:.1f} MB) "
                        f"[{len(checked_in)}/{total_expected}]",
                        flush=True,
                    )
        except Exception as exc:
            print(f"  [upload] Waiting on dropbox {endpoint}: {exc}", flush=True)

        if expected_phone_count is not None:
            phones_in = sum(
                1
                for k, v in checked_in.items()
                if v.get("nodeType") != "rpi_webcam" and k not in expected_rpis
            )
            missing_rpis = sorted(expected_rpis - set(checked_in.keys()))
            missing_phones = max(0, expected_phone_count - phones_in)
            missing = ([f"<{missing_phones} phone(s)>"] if missing_phones > 0 else []) + missing_rpis
        else:
            missing = sorted(expected - set(checked_in.keys()))

        if not missing or time.monotonic() >= deadline:
            return checked_in, missing
        time.sleep(poll_s)


def build_session_manifest(
    session_id: str,
    phones: Sequence[Dict[str, Any]],
    rpi_nodes: Sequence[Dict[str, Any]],
    video_spec: str,
    room_label: str = "living_room",
    room_dims: Sequence[float] = (5.0, 4.2, 2.6),
    temp_c: float = 21.0,
    notes: str = "",
    checked_in: Optional[Dict[str, Dict[str, Any]]] = None,
    segments_sec: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Any]:
    checked_in = checked_in or {}
    phone_entries = []
    for idx, p in enumerate(phones):
        pid = p["phoneId"]
        uploaded = pid in checked_in
        has_video = (
            bool(checked_in[pid].get("hasVideo"))
            if uploaded
            else should_enable_video(p, video_spec)
        )
        phone_entries.append(
            {
                "phoneId": pid,
                "hwSerial": p.get("hwSerial", ""),
                "adbTarget": p.get("adbTarget", ""),
                "link": p.get("link", ""),
                "role": "perimeter_mic",
                "hasVideo": has_video,
                "mount": f"pos_{idx + 1:02d}",
                "physicalHack": "none",
                "batteryPct": checked_in.get(pid, {}).get("batteryPct", p.get("batteryPct", -1)),
                "uploaded": uploaded,
                "uploadDir": pid,
            }
        )

    rpi_entries = []
    for node in rpi_nodes:
        nid = node.get("nodeId", "rpi-node")
        rpi_entries.append(
            {
                "nodeId": nid,
                "url": node.get("url", ""),
                "uploaded": nid in checked_in,
                "uploadDir": nid,
            }
        )

    return {
        "schemaVersion": 1,
        "sessionId": session_id,
        "capturedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "roomLabel": room_label,
        "roomDimensionsApproxM": [float(v) for v in room_dims],
        "tempC": float(temp_c),
        "phones": phone_entries,
        "rpiNodes": rpi_entries,
        "segmentsSec": segments_sec or {},
        "notes": notes,
    }


def _check_chunk_continuity(chunks: Sequence[Dict[str, Any]]) -> Tuple[bool, int, int]:
    """Returns (gapless, expected_total_frames, gap_count)."""
    if not chunks:
        return True, 0, 0
    expected_start = int(chunks[0].get("startFrame", 0))
    gaps = 0
    total_frames = 0
    for c in chunks:
        st = int(c.get("startFrame", 0))
        fr = int(c.get("frames", 0))
        if st != expected_start:
            gaps += 1
        expected_start = st + fr
        total_frames += fr
    return gaps == 0, total_frames, gaps


def _audit_timestamps_csv(csv_path: Path) -> Dict[str, Any]:
    if not csv_path.is_file():
        return {"exists": False}
    rows = 0
    non_monotonic = 0
    prev_ns: Optional[int] = None
    first_ns: Optional[int] = None
    last_ns: Optional[int] = None
    with open(csv_path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            return {"exists": True, "rows": 0}
        ns_col = 1 if len(header) >= 2 else 0
        for row in reader:
            if len(row) <= ns_col:
                continue
            try:
                val = int(row[ns_col])
            except ValueError:
                continue
            rows += 1
            if first_ns is None:
                first_ns = val
            if prev_ns is not None and val < prev_ns:
                non_monotonic += 1
            prev_ns = val
            last_ns = val
    span_sec = ((last_ns - first_ns) / 1e9) if (first_ns is not None and last_ns is not None) else 0.0
    return {
        "exists": True,
        "rows": rows,
        "nonMonotonic": non_monotonic,
        "spanSec": round(span_sec, 4),
    }


def _load_audio_if_available(node_dir: Path):
    try:
        import numpy as np
        import soundfile as sf
    except ImportError:
        return None

    chunks = sorted(node_dir.glob("audio_*.flac")) or sorted(node_dir.glob("audio_*.wav"))
    if not chunks:
        chunks = sorted(node_dir.glob("*.flac")) or sorted(node_dir.glob("*.wav"))
    if not chunks:
        return None

    parts = []
    sr_out = None
    for p in chunks:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if sr_out is None:
            sr_out = sr
        parts.append(data)
    audio = np.concatenate(parts, axis=0)
    rms = np.sqrt(np.mean(audio ** 2, axis=0) + 1e-15)
    peak = np.max(np.abs(audio), axis=0)
    clipped = np.sum(np.abs(audio) >= 0.999, axis=0)
    rms_db = [round(float(20.0 * np.log10(v)), 2) for v in rms]
    peak_db = [round(float(20.0 * np.log10(max(v, 1e-12))), 2) for v in peak]
    return {
        "sampleRate": int(sr_out or 0),
        "channels": int(audio.shape[1]),
        "frames": int(audio.shape[0]),
        "durationSec": round(float(audio.shape[0]) / float(sr_out or 1), 3),
        "rmsDbfs": rms_db,
        "peakDbfs": peak_db,
        "clippedSamples": [int(c) for c in clipped],
        "monoEnv": audio[:, 0],
    }


def _estimate_pairwise_lag_and_sro(ref_1d, sr_ref: int, cmp_1d, sr_cmp: int) -> Optional[Dict[str, Any]]:
    try:
        import numpy as np
        from scipy.signal import correlate
    except ImportError:
        return None

    if sr_ref != sr_cmp or sr_ref <= 0:
        return None
    hop = max(1, sr_ref // 200)  # 200 Hz envelope (5 ms step)
    n_ref = len(ref_1d) // hop
    n_cmp = len(cmp_1d) // hop
    n = min(n_ref, n_cmp)
    if n < 400:  # need at least 2 seconds
        return None

    env_a = np.mean(np.abs(ref_1d[: n * hop].reshape(n, hop)), axis=1)
    env_b = np.mean(np.abs(cmp_1d[: n * hop].reshape(n, hop)), axis=1)
    env_a = env_a - np.mean(env_a)
    env_b = env_b - np.mean(env_b)
    if np.std(env_a) < 1e-7 or np.std(env_b) < 1e-7:
        return None

    max_lag = min(n // 2, 1000)  # +/- 5 seconds at 200 Hz
    xc = correlate(env_b, env_a, mode="full")
    mid = len(env_a) - 1
    lo = max(0, mid - max_lag)
    hi = min(len(xc), mid + max_lag + 1)
    window = xc[lo:hi]
    best_idx = int(np.argmax(window))
    lag_steps = (lo + best_idx) - mid
    lag_ms = round((lag_steps * hop * 1000.0) / sr_ref, 2)
    norm = float(np.linalg.norm(env_a) * np.linalg.norm(env_b)) + 1e-12
    peak_corr = round(float(window[best_idx] / norm), 4)

    result: Dict[str, Any] = {"coarseLagMs": lag_ms, "envelopeCorr": peak_corr}

    # If recording is >= 30 s, compare first 10 s vs last 10 s for rough SRO ppm
    seg = 2000  # 10 s at 200 Hz
    if n >= 6000:
        def local_lag(a, b) -> float:
            a0 = a - np.mean(a)
            b0 = b - np.mean(b)
            c = correlate(b0, a0, mode="full")
            m0 = len(a0) - 1
            w = c[max(0, m0 - 400) : min(len(c), m0 + 401)]
            idx = int(np.argmax(w))
            return ((max(0, m0 - 400) + idx) - m0) * (hop / float(sr_ref))

        t1 = local_lag(env_a[:seg], env_b[:seg])
        t2 = local_lag(env_a[-seg:], env_b[-seg:])
        span_s = ((n - seg) * hop) / float(sr_ref)
        if span_s > 0:
            result["approxSroPpm"] = round(((t2 - t1) / span_s) * 1e6, 2)
    return result


def run_gate0_audit(session_dir: Path) -> Dict[str, Any]:
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Session directory not found: {session_dir}")

    node_dirs = sorted(
        d
        for d in session_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    nodes_report: Dict[str, Any] = {}
    audio_envelopes: List[Tuple[str, Any, int]] = []
    all_pass = len(node_dirs) > 0

    for d in node_dirs:
        meta_path = d / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        audio_meta = meta.get("audio", {}) if isinstance(meta, dict) else {}
        chunks = audio_meta.get("chunks", []) if isinstance(audio_meta, dict) else []
        gapless, meta_chunk_frames, gap_count = _check_chunk_continuity(chunks)
        ts_audit = _audit_timestamps_csv(d / "timestamps.csv")
        vf_audit = _audit_timestamps_csv(d / "video_frames.csv")

        audio_stats = _load_audio_if_available(d)
        mono_env = None
        if audio_stats is not None:
            mono_env = audio_stats.pop("monoEnv")
            audio_envelopes.append((d.name, mono_env, audio_stats["sampleRate"]))

        frame_match = True
        if audio_stats is not None and meta_chunk_frames > 0:
            frame_match = audio_stats["frames"] == meta_chunk_frames

        node_ok = gapless and frame_match and (ts_audit.get("nonMonotonic", 0) == 0)
        if not node_ok:
            all_pass = False

        nodes_report[d.name] = {
            "ok": node_ok,
            "hasMetaJson": meta_path.is_file(),
            "chunkCount": len(chunks),
            "chunkGapless": gapless,
            "chunkGaps": gap_count,
            "metaTotalFrames": meta_chunk_frames,
            "frameCountMatchesMeta": frame_match,
            "timestampsCsv": ts_audit,
            "videoFramesCsv": vf_audit,
            "audio": audio_stats,
        }

    pairwise: Dict[str, Any] = {}
    if len(audio_envelopes) >= 2:
        ref_id, ref_sig, ref_sr = audio_envelopes[0]
        for cmp_id, cmp_sig, cmp_sr in audio_envelopes[1:]:
            est = _estimate_pairwise_lag_and_sro(ref_sig, ref_sr, cmp_sig, cmp_sr)
            if est is not None:
                pairwise[f"{ref_id}__vs__{cmp_id}"] = est

    report = {
        "schemaVersion": 1,
        "sessionDir": str(session_dir),
        "auditedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nodeCount": len(node_dirs),
        "passGate": all_pass,
        "nodes": nodes_report,
        "pairwiseSync": pairwise,
    }
    (session_dir / "gate0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def cmd_status(args: argparse.Namespace) -> int:
    phones = discover_adb_fleet(
        auto_connect=not args.no_connect,
        hosts_file=Path(args.hosts),
        prefer_wifi=args.prefer_wifi,
        target_filters=args.target,
    )
    rpis = [] if args.no_rpi else discover_rpi_fleet(explicit_urls=args.rpi_url, auto_discover=True)
    dropbox_local = f"http://127.0.0.1:{args.dropbox_port}"
    dropbox_ok = probe_dropbox(args.dropbox_url or dropbox_local)
    summary = {
        "desktopLanIp": local_lan_ip(),
        "dropboxReachable": dropbox_ok,
        "dropboxUrl": args.dropbox_url or f"http://{local_lan_ip()}:{args.dropbox_port}",
        "phones": phones,
        "rpiNodes": rpis,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _start_fleet(
    phones: Sequence[Dict[str, Any]],
    rpis: Sequence[Dict[str, Any]],
    session_id: str,
    duration_s: int,
    video_spec: str,
    dropbox_lan_url: str,
    chunk_duration_ms: int,
    adb_bin: str = "adb",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    phone_res = trigger_phones_parallel(
        phones,
        lambda p: build_start_adb_args(
            adb_bin=adb_bin,
            target=p["adbTarget"],
            session_id=session_id,
            record_video=should_enable_video(p, video_spec),
            dropbox_url=dropbox_lan_url,
            chunk_duration_ms=chunk_duration_ms,
        ),
    )

    rpi_res: List[Dict[str, Any]] = []
    for node in rpis:
        url = node["url"]
        payload = {
            "session_id": session_id,
            "duration_s": max(1, duration_s if duration_s > 0 else 1800),
            "auto_upload": True,
            "dropbox_url": dropbox_lan_url,
        }
        try:
            resp = http_json("POST", f"{url}/start", payload=payload, timeout=10.0)
            rpi_res.append({"nodeId": node["nodeId"], "url": url, "ok": bool(resp.get("ok", True)), "response": resp})
        except Exception as exc:
            rpi_res.append({"nodeId": node["nodeId"], "url": url, "ok": False, "error": str(exc)})
    return phone_res, rpi_res


def _stop_and_sync_fleet(
    phones: Sequence[Dict[str, Any]],
    rpis: Sequence[Dict[str, Any]],
    dropbox_lan_url: str,
    force_sync: bool = True,
    adb_bin: str = "adb",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    phone_stop = trigger_phones_parallel(phones, lambda p: build_stop_adb_args(adb_bin, p["adbTarget"]))
    rpi_stop: List[Dict[str, Any]] = []
    for node in rpis:
        url = node["url"]
        try:
            resp = http_json("POST", f"{url}/stop", payload={}, timeout=25.0)
            rpi_stop.append({"nodeId": node["nodeId"], "url": url, "ok": bool(resp.get("ok", True)), "response": resp})
        except Exception as exc:
            rpi_stop.append({"nodeId": node["nodeId"], "url": url, "ok": False, "error": str(exc)})

    if force_sync and phones:
        time.sleep(1.5)
        trigger_phones_parallel(
            phones,
            lambda p: build_sync_adb_args(adb_bin, p["adbTarget"], dropbox_url=dropbox_lan_url),
        )
        trigger_phones_parallel(phones, lambda p: build_force_jobscheduler_args(adb_bin, p["adbTarget"]))
    return phone_stop, rpi_stop


def cmd_capture(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    phones = discover_adb_fleet(
        auto_connect=not args.no_connect,
        hosts_file=Path(args.hosts),
        prefer_wifi=args.prefer_wifi,
        target_filters=args.target,
    )
    rpis = [] if args.no_rpi else discover_rpi_fleet(explicit_urls=args.rpi_url, auto_discover=True)
    rpis = [r for r in rpis if not str(r.get("state", "")).startswith("unreachable")]

    if not phones and not rpis:
        print("ERROR: No Pixel 4 ADB devices and no reachable Raspberry Pi nodes found.", file=sys.stderr)
        return 1

    label = sanitize_session_id(args.label, fallback="session")
    default_sid = f"{time.strftime('%Y%m%d_%H%M%S')}_{label}"
    session_id = sanitize_session_id(args.session or default_sid, fallback=default_sid)

    dropbox_lan_url, status_url, embedded_server = ensure_dropbox_server(
        out_dir=out_dir,
        port=args.dropbox_port,
        dropbox_url=args.dropbox_url,
        auto_start=not args.no_auto_dropbox,
    )

    print(
        f"Starting session {session_id}: {len(phones)} Pixel 4 phone(s), {len(rpis)} RPi node(s) "
        f"(dropbox={dropbox_lan_url})",
        flush=True,
    )
    try:
        phone_start, rpi_start = _start_fleet(
            phones=phones,
            rpis=rpis,
            session_id=session_id,
            duration_s=args.duration,
            video_spec=args.video_phones,
            dropbox_lan_url=dropbox_lan_url,
            chunk_duration_ms=args.chunk_ms,
        )
        print(json.dumps({"sessionId": session_id, "phones": phone_start, "rpiNodes": rpi_start}, indent=2))

        if args.command == "start":
            return 0

        # Wait for duration or Ctrl+C, then cleanly stop all devices
        interrupted = threading.Event()
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _on_sigint(_sig, _frame):
            print("\nCtrl+C received — stopping fleet cleanly...", flush=True)
            interrupted.set()

        signal.signal(signal.SIGINT, _on_sigint)
        try:
            print(f"Recording for {args.duration}s (press Ctrl+C to stop early)...", flush=True)
            interrupted.wait(timeout=max(1, args.duration))
        finally:
            signal.signal(signal.SIGINT, prev_sigint)

        print("Stopping fleet (phones auto-upload immediately over Wi-Fi)...", flush=True)
        _stop_and_sync_fleet(phones, rpis, dropbox_lan_url, force_sync=False)

        expected_ids = [p["phoneId"] for p in phones] + [r["nodeId"] for r in rpis]
        use_phone_count = None if all(p.get("phoneIdExact", True) for p in phones) else len(phones)
        checked_in: Dict[str, Dict[str, Any]] = {}
        missing: List[str] = [] if args.no_wait_upload else expected_ids
        if not args.no_wait_upload:
            print(f"Waiting for {len(expected_ids)} node(s) to check in at {status_url}/status...", flush=True)
            checked_in, missing = wait_for_uploads(
                status_url=status_url,
                session_id=session_id,
                expected_ids=expected_ids,
                timeout_s=args.upload_timeout,
                expected_phone_count=use_phone_count,
                expected_rpi_ids=[r["nodeId"] for r in rpis],
            )

        session_dir = out_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        manifest = build_session_manifest(
            session_id=session_id,
            phones=phones,
            rpi_nodes=rpis,
            video_spec=args.video_phones,
            room_label=args.room,
            room_dims=args.room_dims,
            temp_c=args.temp_c,
            notes=args.notes,
            checked_in=checked_in,
        )
        manifest_path = session_dir / "session_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest: {manifest_path}", flush=True)

        if missing:
            print(f"WARNING: Timed out waiting for uploads from: {', '.join(missing)}", file=sys.stderr)

        if args.run_gate0:
            report = run_gate0_audit(session_dir)
            print(f"Gate 0 audit passGate={report['passGate']} ({session_dir / 'gate0_report.json'})", flush=True)
        return 0 if not missing else 2
    finally:
        if embedded_server is not None:
            embedded_server.shutdown()
            embedded_server.server_close()


def cmd_stop(args: argparse.Namespace) -> int:
    out_dir = Path(args.out).resolve()
    phones = discover_adb_fleet(
        auto_connect=not args.no_connect,
        hosts_file=Path(args.hosts),
        prefer_wifi=args.prefer_wifi,
        target_filters=args.target,
    )
    rpis = [] if args.no_rpi else discover_rpi_fleet(explicit_urls=args.rpi_url, auto_discover=True)
    rpis = [r for r in rpis if not str(r.get("state", "")).startswith("unreachable")]

    dropbox_lan_url, status_url, embedded_server = ensure_dropbox_server(
        out_dir=out_dir,
        port=args.dropbox_port,
        dropbox_url=args.dropbox_url,
        auto_start=args.wait_upload and not args.no_auto_dropbox,
    )
    try:
        phone_stop, rpi_stop = _stop_and_sync_fleet(phones, rpis, dropbox_lan_url, force_sync=not args.no_sync)
        print(json.dumps({"phones": phone_stop, "rpiNodes": rpi_stop}, indent=2))

        if args.wait_upload and args.session:
            expected_ids = [p["phoneId"] for p in phones] + [r["nodeId"] for r in rpis]
            checked_in, missing = wait_for_uploads(
                status_url=status_url,
                session_id=args.session,
                expected_ids=expected_ids,
                timeout_s=args.upload_timeout,
            )
            session_dir = out_dir / args.session
            session_dir.mkdir(parents=True, exist_ok=True)
            manifest = build_session_manifest(
                session_id=args.session,
                phones=phones,
                rpi_nodes=rpis,
                video_spec="",
                room_label=args.room,
                room_dims=args.room_dims,
                temp_c=args.temp_c,
                notes=args.notes,
                checked_in=checked_in,
            )
            (session_dir / "session_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            if args.run_gate0:
                report = run_gate0_audit(session_dir)
                print(json.dumps(report, indent=2))
            return 0 if not missing else 2
        return 0
    finally:
        if embedded_server is not None:
            embedded_server.shutdown()
            embedded_server.server_close()


def cmd_sync(args: argparse.Namespace) -> int:
    phones = discover_adb_fleet(
        auto_connect=not args.no_connect,
        hosts_file=Path(args.hosts),
        prefer_wifi=args.prefer_wifi,
        target_filters=args.target,
    )
    rpis = [] if args.no_rpi else discover_rpi_fleet(explicit_urls=args.rpi_url, auto_discover=True)
    rpis = [r for r in rpis if not str(r.get("state", "")).startswith("unreachable")]
    dropbox_lan_url = args.dropbox_url or f"http://{local_lan_ip()}:{args.dropbox_port}"

    phone_sync = trigger_phones_parallel(
        phones, lambda p: build_sync_adb_args("adb", p["adbTarget"], dropbox_url=dropbox_lan_url)
    )
    trigger_phones_parallel(phones, lambda p: build_force_jobscheduler_args("adb", p["adbTarget"]))

    rpi_sync = []
    for node in rpis:
        payload: Dict[str, Any] = {"dropbox_url": dropbox_lan_url}
        if args.session:
            payload["session_id"] = args.session
        try:
            resp = http_json("POST", f"{node['url']}/upload", payload=payload, timeout=120.0)
            rpi_sync.append({"nodeId": node["nodeId"], "ok": bool(resp.get("ok", True)), "response": resp})
        except Exception as exc:
            rpi_sync.append({"nodeId": node["nodeId"], "ok": False, "error": str(exc)})

    print(json.dumps({"phones": phone_sync, "rpiNodes": rpi_sync}, indent=2))
    return 0


def cmd_gate0(args: argparse.Namespace) -> int:
    report = run_gate0_audit(Path(args.session_dir).resolve())
    print(json.dumps(report, indent=2))
    return 0 if report["passGate"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="BetterMic Desktop Fleet Capture Orchestrator")
    p.add_argument("--hosts", default=str(DEFAULT_HOSTS_FILE), help="Path to fleet_hosts.txt")
    p.add_argument("--no-connect", action="store_true", help="Skip running connect_fleet.sh first")
    p.add_argument("--prefer-wifi", action="store_true", help="Prefer Wi-Fi ADB handles over USB when both exist")
    p.add_argument("--target", action="append", default=[], help="Restrict to specific adbTarget, hwSerial, or phoneId (repeatable)")
    p.add_argument("--rpi-url", action="append", default=[], help="Explicit RPi agent URL (repeatable)")
    p.add_argument("--no-rpi", action="store_true", help="Skip Raspberry Pi discovery/control")
    p.add_argument("--dropbox-url", default="", help="Override dropbox URL (default: auto LAN :47821)")
    p.add_argument("--dropbox-port", type=int, default=DROPBOX_DEFAULT_PORT)
    p.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="Dropbox output root directory")

    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show connected Pixel 4 fleet, RPi nodes, and dropbox status")

    for name in ("capture", "start"):
        sp = sub.add_parser(
            name,
            help="Run full start->record->stop->upload->manifest flow" if name == "capture" else "Start recording on all nodes and return",
        )
        sp.add_argument("--session", default="", help="Shared session_id (default: YYYYMMDD_HHMMSS_<label>)")
        sp.add_argument("--label", default="lr4m", help="Label suffix when auto-generating session_id")
        sp.add_argument("--duration", type=int, default=240, help="Recording duration in seconds")
        sp.add_argument("--video-phones", default="all", help="all, none, or comma-separated phoneIds/serials")
        sp.add_argument("--chunk-ms", type=int, default=0, help="Optional chunk rotation duration override (ms)")
        sp.add_argument("--room", default="living_room")
        sp.add_argument("--room-dims", nargs=3, type=float, default=[5.0, 4.2, 2.6], metavar=("X", "Y", "Z"))
        sp.add_argument("--temp-c", type=float, default=21.0)
        sp.add_argument("--notes", default="")
        sp.add_argument("--upload-timeout", type=float, default=300.0)
        sp.add_argument("--no-wait-upload", action="store_true")
        sp.add_argument("--no-auto-dropbox", action="store_true")
        sp.add_argument("--run-gate0", action="store_true", help="Run Gate 0 audit after uploads land")

    sp_stop = sub.add_parser("stop", help="Stop recording across all phones and RPi nodes")
    sp_stop.add_argument("--session", default="", help="Session ID to wait on / write manifest for")
    sp_stop.add_argument("--no-sync", action="store_true", help="Do not trigger immediate upload after stop")
    sp_stop.add_argument("--wait-upload", action="store_true", help="Wait for all nodes to upload to dropbox")
    sp_stop.add_argument("--upload-timeout", type=float, default=300.0)
    sp_stop.add_argument("--no-auto-dropbox", action="store_true")
    sp_stop.add_argument("--room", default="living_room")
    sp_stop.add_argument("--room-dims", nargs=3, type=float, default=[5.0, 4.2, 2.6], metavar=("X", "Y", "Z"))
    sp_stop.add_argument("--temp-c", type=float, default=21.0)
    sp_stop.add_argument("--notes", default="")
    sp_stop.add_argument("--run-gate0", action="store_true")

    sp_sync = sub.add_parser("sync", help="Trigger immediate upload on all phones and RPi nodes")
    sp_sync.add_argument("--session", default="", help="Optional RPi session ID to upload")

    sp_g0 = sub.add_parser("gate0", help="Run Gate 0 integrity & clock-drift audit on a session folder")
    sp_g0.add_argument("--session-dir", required=True, help="Path to recordings/uploads/<session_id>")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "status":
        return cmd_status(args)
    if args.command in ("capture", "start"):
        return cmd_capture(args)
    if args.command == "stop":
        return cmd_stop(args)
    if args.command == "sync":
        return cmd_sync(args)
    if args.command == "gate0":
        return cmd_gate0(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
