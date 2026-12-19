#!/usr/bin/env python3
"""
BetterMic Raspberry Pi Remote Webcam Node Agent (zero external dependencies).

Turns a Raspberry Pi with N plugged-in USB webcams into a Wi-Fi-controlled capture
node that speaks the exact same LAN auto-discovery and SHA-256 verified dropbox
upload protocol (port 47821) as the Pixel 4 Android fleet.

Server mode (run on the Raspberry Pi):
    python3 rpi_node/rpi_node_agent.py --port 47822

Client mode (run on the Ubuntu desktop or laptop to control the Pi over LAN):
    python3 rpi_node/rpi_node_agent.py --discover
    python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 status
    python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 devices
    python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 start --session 20261216_test1 --duration 240
    python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 stop
"""

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_AGENT_PORT = 47822
DROPBOX_DEFAULT_PORT = 47821
DROPBOX_UDP_PROBE = b"BETTERMIC_DISCOVER_V1"
DROPBOX_UDP_REPLY_PREFIX = "BETTERMIC_DROPBOX_V1 "
RPI_UDP_PROBE = b"BETTERMIC_RPI_DISCOVER_V1"
RPI_UDP_REPLY_PREFIX = "BETTERMIC_RPI_NODE_V1 "


def sanitize_id(raw: str, fallback: str = "node") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "-", raw.strip()).strip("-")
    return (cleaned or fallback)[:48]


def default_node_id() -> str:
    host = socket.gethostname().split(".")[0]
    return sanitize_id(f"rpi-{host.lower()}", fallback="rpi-node")


def local_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def probe_http_health(base_url: str, marker: str, timeout: float = 0.8) -> bool:
    url = f"{base_url.rstrip('/')}/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            body = resp.read().decode("utf-8", errors="ignore")
            return marker in body
    except Exception:
        return False


def broadcast_targets() -> List[str]:
    targets = ["255.255.255.255"]
    ip = local_lan_ip()
    parts = ip.split(".")
    if len(parts) == 4 and ip != "127.0.0.1":
        bcast = f"{parts[0]}.{parts[1]}.{parts[2]}.255"
        if bcast not in targets:
            targets.append(bcast)
    return targets


def discover_dropbox_url(
    port: int = DROPBOX_DEFAULT_PORT,
    override_url: str = "",
    timeout: float = 1.0,
) -> Optional[str]:
    if override_url:
        cleaned = override_url.strip().rstrip("/")
        if probe_http_health(cleaned, "bettermic-dropbox", timeout=1.5):
            return cleaned
        return cleaned

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(0.25)
            for tgt in broadcast_targets():
                try:
                    sock.sendto(DROPBOX_UDP_PROBE, (tgt, port))
                except OSError:
                    pass
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    data, addr = sock.recvfrom(1024)
                except socket.timeout:
                    continue
                text = data.decode("ascii", errors="ignore").strip()
                if text.startswith(DROPBOX_UDP_REPLY_PREFIX):
                    rport = text[len(DROPBOX_UDP_REPLY_PREFIX) :].strip()
                    if rport.isdigit():
                        candidate = f"http://{addr[0]}:{int(rport)}"
                        if probe_http_health(candidate, "bettermic-dropbox", timeout=1.0):
                            return candidate
    except OSError:
        pass
    return None


def discover_rpi_nodes(port: int = DEFAULT_AGENT_PORT, timeout: float = 1.2) -> List[Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.settimeout(0.25)
            for tgt in broadcast_targets():
                try:
                    sock.sendto(RPI_UDP_PROBE, (tgt, port))
                except OSError:
                    pass
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    data, addr = sock.recvfrom(1024)
                except socket.timeout:
                    continue
                text = data.decode("utf-8", errors="ignore").strip()
                if text.startswith(RPI_UDP_REPLY_PREFIX):
                    parts = text[len(RPI_UDP_REPLY_PREFIX) :].split()
                    if parts and parts[0].isdigit():
                        rport = int(parts[0])
                        nid = parts[1] if len(parts) >= 2 else f"rpi-{addr[0]}"
                        url = f"http://{addr[0]}:{rport}"
                        found[url] = {"url": url, "ip": addr[0], "port": rport, "nodeId": nid}
    except OSError:
        pass
    return list(found.values())


def parse_record_session_devices(stdout: str) -> List[Dict[str, str]]:
    devices: List[Dict[str, str]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line.startswith("cam"):
            continue
        m = re.match(r"^(cam\d+):\s*(.*)$", line)
        if not m:
            continue
        name, rest = m.group(1), m.group(2)
        entry: Dict[str, str] = {"name": name, "raw": rest}
        for key in ("audio", "ch", "video", "usb", "vid:pid", "serial"):
            km = re.search(rf"\b{re.escape(key)}=(\S+)", rest)
            if km:
                entry[key] = km.group(1)
        pm = re.search(r"product='([^']*)'", rest)
        if pm:
            entry["product"] = pm.group(1)
        rm = re.search(r"rates=\[([^\]]*)\]", rest)
        if rm:
            entry["rates"] = rm.group(1)
        devices.append(entry)
    return devices


def maybe_compress_wav_to_flac(wav_path: Path) -> Path:
    flac_path = wav_path.with_suffix(".flac")
    if flac_path.is_file() and flac_path.stat().st_size > 0:
        return flac_path
    flac_bin = shutil.which("flac")
    if not flac_bin:
        return wav_path
    tmp_flac = wav_path.with_name(f".{flac_path.name}.tmp")
    try:
        res = subprocess.run(
            [flac_bin, "-s", "-5", "-f", "-o", str(tmp_flac), str(wav_path)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if res.returncode == 0 and tmp_flac.is_file() and tmp_flac.stat().st_size > 0:
            tmp_flac.replace(flac_path)
            return flac_path
    except Exception:
        pass
    tmp_flac.unlink(missing_ok=True)
    return wav_path


def _stream_put_file(target_url: str, fpath: Path, size: int, sha: str, timeout: float = 300.0) -> None:
    parsed = urllib.parse.urlsplit(target_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"Invalid upload URL: {target_url}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.putrequest("PUT", path)
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(size))
        conn.putheader("X-SHA256", sha)
        conn.endheaders()
        with open(fpath, "rb") as fh:
            while True:
                chunk = fh.read(262_144)
                if not chunk:
                    break
                conn.send(chunk)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="ignore").strip()
        if resp.status != 200:
            raise RuntimeError(f"Upload failed ({resp.status}) for {fpath.name}: {body}")
    finally:
        conn.close()


def upload_session_to_dropbox(
    session_dir: Path,
    session_id: str,
    node_id: str,
    dropbox_url: str,
    use_flac: bool = True,
) -> Dict[str, Any]:
    if not session_dir.is_dir():
        raise FileNotFoundError(f"Session directory not found: {session_dir}")

    base = dropbox_url.rstrip("/")
    files_to_send: List[Path] = []
    wav_stems_seen = set()

    for p in sorted(session_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix.lower() == ".wav":
            wav_stems_seen.add(p.stem)
            if use_flac:
                out = maybe_compress_wav_to_flac(p)
                files_to_send.append(out)
            else:
                files_to_send.append(p)
        elif p.suffix.lower() == ".flac":
            continue  # handled below to avoid duplicate entries
        else:
            files_to_send.append(p)

    # Include any standalone .flac files that had no paired .wav
    for p in sorted(session_dir.glob("*.flac")):
        if p.stem not in wav_stems_seen and p not in files_to_send:
            files_to_send.append(p)

    uploaded_meta: List[Dict[str, Any]] = []
    skipped_count = 0
    sent_count = 0
    has_video = False

    for fpath in files_to_send:
        size = fpath.stat().st_size
        sha = sha256_file(fpath)
        if fpath.suffix.lower() in (".mjpg", ".yuyv", ".mp4"):
            has_video = True

        target_url = f"{base}/upload/{session_id}/{node_id}/{fpath.name}"
        head_req = urllib.request.Request(
            target_url,
            method="HEAD",
            headers={"X-Expected-Bytes": str(size), "X-SHA256": sha},
        )
        already_there = False
        try:
            with urllib.request.urlopen(head_req, timeout=10) as resp:
                if resp.status == 200:
                    already_there = True
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        except Exception:
            pass

        if already_there:
            skipped_count += 1
        else:
            _stream_put_file(target_url, fpath, size, sha, timeout=300.0)
            sent_count += 1

        uploaded_meta.append({"name": fpath.name, "bytes": size, "sha256": sha})

    status_payload = {
        "sessionId": session_id,
        "phoneId": node_id,
        "nodeType": "rpi_webcam",
        "hasVideo": has_video,
        "batteryPct": 100,
        "uploadedAtMs": int(time.time() * 1000),
        "files": uploaded_meta,
    }
    status_bytes = json.dumps(status_payload).encode("utf-8")
    status_req = urllib.request.Request(
        f"{base}/status",
        data=status_bytes,
        method="POST",
        headers={"Content-Type": "application/json", "Content-Length": str(len(status_bytes))},
    )
    with urllib.request.urlopen(status_req, timeout=15) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Status check-in failed ({resp.status})")

    return {
        "ok": True,
        "sessionId": session_id,
        "nodeId": node_id,
        "dropboxUrl": base,
        "filesTotal": len(uploaded_meta),
        "filesSent": sent_count,
        "filesSkipped": skipped_count,
        "totalBytes": sum(f["bytes"] for f in uploaded_meta),
    }


class RpiNodeController:
    def __init__(
        self,
        repo_root: Path,
        record_bin: Path,
        recordings_dir: Path,
        node_id: str,
        dropbox_url: str = "",
        dropbox_port: int = DROPBOX_DEFAULT_PORT,
        use_flac: bool = True,
    ):
        self.repo_root = repo_root
        self.record_bin = record_bin
        self.recordings_dir = recordings_dir
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.node_id = node_id
        self.default_dropbox_url = dropbox_url.strip().rstrip("/")
        self.dropbox_port = dropbox_port
        self.use_flac = use_flac

        self.lock = threading.Lock()
        self.state = "idle"  # idle | scheduled | recording | stopping | uploading
        self.proc: Optional[subprocess.Popen] = None
        self.active_session_id: str = ""
        self.active_out_dir: Optional[Path] = None
        self.started_monotonic: float = 0.0
        self.last_session_id: str = ""
        self.last_out_dir: str = ""
        self.last_returncode: Optional[int] = None
        self.last_error: str = ""
        self.last_upload: Optional[Dict[str, Any]] = None
        self.last_stdout_tail: str = ""
        self.cancel_schedule_evt = threading.Event()

    def list_devices(self) -> Dict[str, Any]:
        if not self.record_bin.is_file():
            return {"ok": False, "error": f"Binary not found: {self.record_bin} (run 'make' first)", "devices": []}
        res = subprocess.run(
            [str(self.record_bin), "--list-devices"],
            cwd=str(self.repo_root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        return {
            "ok": res.returncode == 0,
            "returncode": res.returncode,
            "devices": parse_record_session_devices(res.stdout),
            "raw": res.stdout.strip(),
            "stderr": res.stderr.strip(),
        }

    def get_status(self) -> Dict[str, Any]:
        usage = shutil.disk_usage(self.recordings_dir)
        with self.lock:
            elapsed = (
                round(time.monotonic() - self.started_monotonic, 2)
                if self.state in ("recording", "stopping") and self.started_monotonic > 0
                else 0.0
            )
            return {
                "service": "bettermic-rpi-node",
                "version": 1,
                "nodeId": self.node_id,
                "hostname": socket.gethostname(),
                "ip": local_lan_ip(),
                "state": self.state,
                "activeSessionId": self.active_session_id,
                "elapsedSec": elapsed,
                "lastSessionId": self.last_session_id,
                "lastOutDir": self.last_out_dir,
                "lastReturncode": self.last_returncode,
                "lastError": self.last_error,
                "lastUpload": self.last_upload,
                "recordBinExists": self.record_bin.is_file(),
                "flacAvailable": shutil.which("flac") is not None,
                "diskFreeGb": round(usage.free / (1024 ** 3), 2),
                "defaultDropboxUrl": self.default_dropbox_url,
            }

    def start_capture(self, params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if not self.record_bin.is_file():
            return 500, {"ok": False, "error": f"record_session binary missing at {self.record_bin}; run make first"}

        session_id = sanitize_id(
            str(params.get("session_id") or time.strftime("%Y%m%d_%H%M%S_rpi")),
            fallback=time.strftime("%Y%m%d_%H%M%S_rpi"),
        )
        duration_s = int(params.get("duration_s", 240))
        fmt = str(params.get("format", "mjpg")).lower()
        if fmt not in ("mjpg", "mjpeg", "yuyv"):
            return 400, {"ok": False, "error": f"Unsupported format: {fmt}"}
        width = int(params.get("width", 640 if fmt.startswith("mj") else 160))
        height = int(params.get("height", 360 if fmt.startswith("mj") else 90))
        fps = int(params.get("fps", 10 if fmt.startswith("mj") else 5))
        rate = int(params.get("rate", 32000))
        mic_vol = int(params.get("mic_vol", 9))
        exposure = int(params.get("exposure", 80))
        cam_gain = int(params.get("cam_gain", 32))
        auto_exposure = bool(params.get("auto_exposure", False))
        cams = str(params.get("cams", "all"))
        max_cams = int(params.get("max_cams", 0))
        max_video = int(params.get("max_video", -1))
        note = str(params.get("note", ""))
        auto_upload = bool(params.get("auto_upload", True))
        dropbox_url = str(params.get("dropbox_url", "") or self.default_dropbox_url)
        start_at_epoch_ms = params.get("start_at_epoch_ms")

        out_dir = self.recordings_dir / session_id
        cmd = [
            str(self.record_bin),
            "--out-dir", str(out_dir),
            "--label", session_id,
            "--duration", str(max(1, duration_s)),
            "--countdown", "0",
            "--format", fmt,
            "--width", str(width),
            "--height", str(height),
            "--fps", str(fps),
            "--rate", str(rate),
            "--mic-vol", str(mic_vol),
            "--cams", cams,
            "--max-cams", str(max_cams),
            "--max-video", str(max_video),
        ]
        if auto_exposure:
            cmd.append("--auto-exposure")
        else:
            cmd.extend(["--exposure", str(exposure), "--cam-gain", str(cam_gain)])
        if note:
            cmd.extend(["--note", note])

        with self.lock:
            if self.state != "idle":
                return 409, {"ok": False, "error": f"Node busy (state={self.state}, session={self.active_session_id})"}
            self.state = "scheduled" if start_at_epoch_ms else "recording"
            self.active_session_id = session_id
            self.active_out_dir = out_dir
            self.last_error = ""
            self.last_returncode = None
            self.cancel_schedule_evt.clear()

        t = threading.Thread(
            target=self._run_capture_worker,
            args=(cmd, session_id, out_dir, auto_upload, dropbox_url, start_at_epoch_ms),
            name=f"RpiCapture-{session_id}",
            daemon=True,
        )
        t.start()

        return 200, {
            "ok": True,
            "state": "scheduled" if start_at_epoch_ms else "recording",
            "sessionId": session_id,
            "nodeId": self.node_id,
            "outDir": str(out_dir),
            "cmd": cmd,
        }

    def _run_capture_worker(
        self,
        cmd: List[str],
        session_id: str,
        out_dir: Path,
        auto_upload: bool,
        dropbox_url: str,
        start_at_epoch_ms: Optional[Any],
    ) -> None:
        try:
            if start_at_epoch_ms is not None:
                wait_s = (float(start_at_epoch_ms) / 1000.0) - time.time()
                if wait_s > 0:
                    if self.cancel_schedule_evt.wait(timeout=min(wait_s, 3600.0)):
                        with self.lock:
                            self.state = "idle"
                            self.active_session_id = ""
                            self.active_out_dir = None
                        return

            with self.lock:
                if self.cancel_schedule_evt.is_set():
                    self.state = "idle"
                    self.active_session_id = ""
                    self.active_out_dir = None
                    return
                self.state = "recording"
                self.started_monotonic = time.monotonic()
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                self.proc = proc

            stdout, _ = proc.communicate()
            rc = proc.returncode
            tail = "\n".join((stdout or "").splitlines()[-20:])

            with self.lock:
                self.proc = None
                self.last_session_id = session_id
                self.last_out_dir = str(out_dir)
                self.last_returncode = rc
                self.last_stdout_tail = tail
                if rc != 0:
                    self.last_error = f"record_session exited with code {rc}: {tail}"

            if auto_upload and out_dir.is_dir():
                self._do_upload(session_id, out_dir, dropbox_url)
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)
        finally:
            with self.lock:
                self.proc = None
                self.state = "idle"
                self.active_session_id = ""
                self.active_out_dir = None

    def _do_upload(self, session_id: str, out_dir: Path, dropbox_url: str) -> Dict[str, Any]:
        with self.lock:
            self.state = "uploading"
        try:
            resolved = discover_dropbox_url(port=self.dropbox_port, override_url=dropbox_url)
            if not resolved:
                err = f"No BetterMic dropbox server found on port {self.dropbox_port}"
                with self.lock:
                    self.last_error = err
                    self.last_upload = {"ok": False, "error": err, "sessionId": session_id}
                return {"ok": False, "error": err}
            res = upload_session_to_dropbox(
                session_dir=out_dir,
                session_id=session_id,
                node_id=self.node_id,
                dropbox_url=resolved,
                use_flac=self.use_flac,
            )
            with self.lock:
                self.last_upload = res
            return res
        except Exception as exc:
            err = f"Upload error: {exc}"
            with self.lock:
                self.last_error = err
                self.last_upload = {"ok": False, "error": err, "sessionId": session_id}
            return {"ok": False, "error": err}

    def stop_capture(self, wait_timeout_s: float = 20.0) -> Tuple[int, Dict[str, Any]]:
        with self.lock:
            if self.state == "idle":
                return 200, {"ok": True, "note": "Already idle", "lastSessionId": self.last_session_id}
            if self.state == "scheduled":
                self.cancel_schedule_evt.set()
                return 200, {"ok": True, "note": "Cancelled scheduled capture"}
            proc = self.proc
            sid = self.active_session_id
            if proc is not None and proc.poll() is None:
                self.state = "stopping"
                proc.send_signal(signal.SIGINT)

        deadline = time.monotonic() + wait_timeout_s
        while time.monotonic() < deadline:
            with self.lock:
                if self.proc is None:
                    break
            time.sleep(0.1)

        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()

        st = self.get_status()
        return 200, {
            "ok": True,
            "stoppedSessionId": sid,
            "state": st["state"],
            "lastReturncode": st["lastReturncode"],
            "lastUpload": st["lastUpload"],
        }

    def trigger_upload(self, params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        with self.lock:
            if self.state != "idle":
                return 409, {"ok": False, "error": f"Busy (state={self.state})"}
            sid = sanitize_id(str(params.get("session_id") or self.last_session_id), fallback="")
        if not sid:
            return 400, {"ok": False, "error": "No session_id provided and no previous session recorded"}
        out_dir = self.recordings_dir / sid
        if not out_dir.is_dir():
            return 404, {"ok": False, "error": f"Session directory not found: {out_dir}"}
        dropbox_url = str(params.get("dropbox_url", "") or self.default_dropbox_url)
        try:
            res = self._do_upload(sid, out_dir, dropbox_url)
        finally:
            with self.lock:
                self.state = "idle"
        return (200 if res.get("ok") else 502), res

    def run_preflight(self, params: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        if not self.record_bin.is_file():
            return 500, {"ok": False, "error": f"record_session binary missing at {self.record_bin}"}
        with self.lock:
            if self.state != "idle":
                return 409, {"ok": False, "error": f"Busy (state={self.state})"}
            self.state = "recording"
            self.active_session_id = "preflight_latest"
        try:
            preflight_dir = self.recordings_dir / "preflight_latest"
            cmd = [
                str(self.record_bin),
                "--preflight",
                "--out-dir", str(preflight_dir),
                "--countdown", "0",
                "--mic-vol", str(int(params.get("mic_vol", 9))),
                "--exposure", str(int(params.get("exposure", 80))),
                "--cam-gain", str(int(params.get("cam_gain", 32))),
            ]
            res = subprocess.run(cmd, cwd=str(self.repo_root), capture_output=True, text=True, timeout=30)
            meta_path = preflight_dir / "meta.json"
            meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
            return (200 if res.returncode == 0 else 500), {
                "ok": res.returncode == 0,
                "returncode": res.returncode,
                "meta": meta,
                "stdoutTail": "\n".join(res.stdout.splitlines()[-20:]),
            }
        finally:
            with self.lock:
                self.state = "idle"
                self.active_session_id = ""


def make_handler(ctrl: RpiNodeController):
    class RpiNodeHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8", errors="replace").strip()
            return json.loads(raw) if raw else {}

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(200, {"service": "bettermic-rpi-node", "version": 1, "nodeId": ctrl.node_id})
                return
            if path in ("/", "/status"):
                self._send_json(200, ctrl.get_status())
                return
            if path == "/devices":
                self._send_json(200, ctrl.list_devices())
                return
            self._send_json(404, {"ok": False, "error": f"Unknown path: {path}"})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
            except json.JSONDecodeError as exc:
                self._send_json(400, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            if path == "/start":
                code, res = ctrl.start_capture(body)
                self._send_json(code, res)
                return
            if path == "/stop":
                code, res = ctrl.stop_capture(wait_timeout_s=float(body.get("wait_timeout_s", 20.0)))
                self._send_json(code, res)
                return
            if path == "/upload":
                code, res = ctrl.trigger_upload(body)
                self._send_json(code, res)
                return
            if path == "/preflight":
                code, res = ctrl.run_preflight(body)
                self._send_json(code, res)
                return
            self._send_json(404, {"ok": False, "error": f"Unknown path: {path}"})

        def log_message(self, fmt, *args):
            print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}", flush=True)

    return RpiNodeHandler


def start_rpi_udp_responder(host: str, port: int, node_id: str) -> None:
    def serve():
        reply = f"{RPI_UDP_REPLY_PREFIX}{port} {node_id}".encode("utf-8")
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((host, port))
                while True:
                    data, addr = sock.recvfrom(1024)
                    if data.strip() == RPI_UDP_PROBE:
                        sock.sendto(reply, addr)
        except OSError as exc:
            print(f"Warning: RPi UDP discovery disabled ({exc})", flush=True)

    threading.Thread(target=serve, name="BetterMicRpiUdpDiscovery", daemon=True).start()


def run_client_command(target: str, action: str, args: argparse.Namespace) -> int:
    base = target.rstrip("/")
    if action in ("status", "devices", "health"):
        req = urllib.request.Request(f"{base}/{action}", method="GET")
    elif action == "start":
        payload: Dict[str, Any] = {
            "session_id": args.session or time.strftime("%Y%m%d_%H%M%S_rpi"),
            "duration_s": args.duration,
            "format": args.format,
            "rate": args.rate,
            "mic_vol": args.mic_vol,
            "exposure": args.exposure,
            "cam_gain": args.cam_gain,
            "auto_exposure": args.auto_exposure,
            "cams": args.cams,
            "max_cams": args.max_cams,
            "max_video": args.max_video,
            "auto_upload": not args.no_upload,
            "dropbox_url": args.dropbox_url,
        }
        if args.width is not None:
            payload["width"] = args.width
        if args.height is not None:
            payload["height"] = args.height
        if args.fps is not None:
            payload["fps"] = args.fps
        if args.start_in > 0:
            payload["start_at_epoch_ms"] = int((time.time() + args.start_in) * 1000)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/start",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Content-Length": str(len(data))},
        )
    elif action in ("stop", "upload", "preflight"):
        payload = {}
        if args.session:
            payload["session_id"] = args.session
        if args.dropbox_url:
            payload["dropbox_url"] = args.dropbox_url
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/{action}",
            data=data,
            method="POST",
            headers={"Content-Type": "application/json", "Content-Length": str(len(data))},
        )
    else:
        print(f"Unknown client action: {action}", file=sys.stderr)
        return 2

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            print(resp.read().decode("utf-8").strip())
            return 0
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode('utf-8', errors='ignore').strip()}", file=sys.stderr)
        return 1


def main() -> int:
    node_dir = Path(__file__).resolve().parent
    repo_root = node_dir.parents[1]
    parser = argparse.ArgumentParser(description="BetterMic Raspberry Pi Remote Webcam Node Agent")
    parser.add_argument("--host", default="0.0.0.0", help="Server bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_AGENT_PORT, help="Agent HTTP/UDP port (default: 47822)")
    parser.add_argument("--node-id", default="", help="Override node ID (default: rpi-<hostname>)")
    parser.add_argument("--record-bin", default="", help="Path to compiled record_session binary")
    parser.add_argument("--recordings-dir", default="", help="Local recordings directory on Pi")
    parser.add_argument("--dropbox-url", default="", help="Optional fixed desktop dropbox URL (else UDP auto-discover)")
    parser.add_argument("--dropbox-port", type=int, default=DROPBOX_DEFAULT_PORT, help="Dropbox server port (default: 47821)")
    parser.add_argument("--no-flac", action="store_true", help="Upload raw WAV instead of lossless FLAC")

    # Client mode options
    parser.add_argument("--discover", action="store_true", help="Discover Raspberry Pi nodes on the LAN and exit")
    parser.add_argument("--target", default="", help="Client mode: target RPi URL (e.g. http://192.168.1.50:47822)")
    parser.add_argument("action", nargs="?", default="", help="Client action: status|devices|health|preflight|start|stop|upload")
    parser.add_argument("--session", default="", help="Shared session ID for start/upload")
    parser.add_argument("--duration", type=int, default=240, help="Recording duration in seconds (default: 240)")
    parser.add_argument("--start-in", type=float, default=0.0, help="Schedule capture start N seconds in the future")
    parser.add_argument("--format", default="mjpg", help="Video format: mjpg or yuyv (default: mjpg)")
    parser.add_argument("--width", type=int, default=None, help="Video width (default: 640 mjpg / 160 yuyv)")
    parser.add_argument("--height", type=int, default=None, help="Video height (default: 360 mjpg / 90 yuyv)")
    parser.add_argument("--fps", type=int, default=None, help="Video FPS (default: 10 mjpg / 5 yuyv)")
    parser.add_argument("--rate", type=int, default=32000)
    parser.add_argument("--mic-vol", type=int, default=9)
    parser.add_argument("--exposure", type=int, default=80)
    parser.add_argument("--cam-gain", type=int, default=32)
    parser.add_argument("--auto-exposure", action="store_true")
    parser.add_argument("--cams", default="all")
    parser.add_argument("--max-cams", type=int, default=0)
    parser.add_argument("--max-video", type=int, default=-1)
    parser.add_argument("--no-upload", action="store_true", help="Do not auto-upload to desktop dropbox after stop")
    args = parser.parse_args()

    if args.discover:
        nodes = discover_rpi_nodes(port=args.port)
        print(json.dumps({"nodes": nodes}, indent=2))
        return 0

    if args.target:
        if not args.action:
            print("Client mode requires an action: status|devices|health|preflight|start|stop|upload", file=sys.stderr)
            return 2
        return run_client_command(args.target, args.action, args)

    node_id = sanitize_id(args.node_id, fallback=default_node_id()) if args.node_id else default_node_id()
    record_bin = Path(args.record_bin).resolve() if args.record_bin else (node_dir / "record_session")
    recordings_dir = Path(args.recordings_dir).resolve() if args.recordings_dir else (repo_root / "recordings")

    ctrl = RpiNodeController(
        repo_root=repo_root,
        record_bin=record_bin,
        recordings_dir=recordings_dir,
        node_id=node_id,
        dropbox_url=args.dropbox_url,
        dropbox_port=args.dropbox_port,
        use_flac=not args.no_flac,
    )
    start_rpi_udp_responder(args.host, args.port, node_id)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(ctrl))
    ip = local_lan_ip()
    print(f"BetterMic RPi Node '{node_id}' listening on http://{ip}:{args.port}/ (UDP discovery enabled)", flush=True)
    print(f"Record binary: {record_bin} (exists={record_bin.is_file()})", flush=True)
    print(f"Recordings dir: {recordings_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down RPi node agent.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
