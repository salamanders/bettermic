#!/usr/bin/env python3
"""
BetterMic Home Wi-Fi Dropbox Server (zero external dependencies).

Run on your home laptop when you bring the box of Pixel 4 phones back from the theater:
    python3 tools/dropbox_server.py --out ./uploads

- Listens on port 47821 (HTTP + UDP LAN auto-discovery responder)
- Accepts PUT /upload/<session_id>/<phone_id>/<filename> (verifying X-SHA256 if sent)
- Accepts POST /status with JSON check-in summary
- Serves a live dashboard at http://localhost:47821/ showing every phone that checked in
"""

import argparse
import hashlib
import html
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

DEFAULT_PORT = 47821
UDP_PROBE_MSG = b"BETTERMIC_DISCOVER_V1"
STATUS_LOCK = threading.Lock()
PHONE_STATUS = {}
SHA_CACHE_LOCK = threading.Lock()
FILE_SHA_CACHE = {}


def file_sha256(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    with SHA_CACHE_LOCK:
        cached = FILE_SHA_CACHE.get(key)
    if cached is not None:
        return cached
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    with SHA_CACHE_LOCK:
        FILE_SHA_CACHE[key] = digest
    return digest


def safe_segment(seg: str) -> str:
    cleaned = "".join(c for c in unquote(seg) if c.isalnum() or c in ("-", "_", "."))
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid path segment: {seg!r}")
    return cleaned


def local_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def make_handler(out_root: Path):
    class DropboxHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = b'{"service":"bettermic-dropbox","version":1}\n'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/" or self.path == "/status":
                with STATUS_LOCK:
                    rows = list(PHONE_STATUS.values())
                rows.sort(key=lambda r: r.get("uploadedAtMs", 0), reverse=True)

                if self.path == "/status":
                    body = json.dumps({"phones": rows}, indent=2).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                tr_html = []
                for r in rows:
                    total_mb = sum(f.get("bytes", 0) for f in r.get("files", [])) / (1024 * 1024)
                    video_badge = "VIDEO + AUDIO" if r.get("hasVideo") else "AUDIO ONLY"
                    ts = time.strftime("%H:%M:%S", time.localtime(r.get("uploadedAtMs", 0) / 1000))
                    tr_html.append(
                        f"<tr><td>{html.escape(str(r.get('phoneId', '')))}</td>"
                        f"<td>{html.escape(str(r.get('sessionId', '')))}</td>"
                        f"<td>{video_badge}</td>"
                        f"<td>{total_mb:.1f} MB</td>"
                        f"<td>{r.get('batteryPct', -1)}%</td>"
                        f"<td>{ts}</td></tr>"
                    )
                page = f"""<!doctype html>
<html><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>BetterMic Dropbox ({len(rows)} phones)</title>
<style>
body{{font-family:system-ui,sans-serif;background:#111;color:#eee;padding:24px;}}
table{{border-collapse:collapse;width:100%;max-width:960px;}}
th,td{{border:1px solid #333;padding:8px 12px;text-align:left;}}
th{{background:#1e2a3a;}}
</style></head><body>
<h1>BetterMic Wi-Fi Dropbox &mdash; {len(rows)} Upload(s) Checked In</h1>
<p>Saving to: <code>{html.escape(str(out_root.resolve()))}</code> (auto-refreshes every 5s)</p>
<table><tr><th>Phone</th><th>Session</th><th>Type</th><th>Size</th><th>Battery</th><th>Time</th></tr>
{"".join(tr_html) or '<tr><td colspan="6">Waiting for Pixel 4 phones to join Wi-Fi...</td></tr>'}
</table></body></html>"""
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(page.encode("utf-8"))
                return

            self.send_response(404)
            self.end_headers()

        def do_HEAD(self):
            parts = self.path.strip("/").split("/")
            if len(parts) != 4 or parts[0] != "upload":
                self.send_response(400)
                self.end_headers()
                return

            try:
                session_id = safe_segment(parts[1])
                phone_id = safe_segment(parts[2])
                filename = safe_segment(parts[3])
            except ValueError:
                self.send_response(400)
                self.end_headers()
                return

            final_path = out_root / session_id / phone_id / filename
            if not final_path.is_file():
                self.send_response(404)
                self.end_headers()
                return

            st = final_path.stat()
            expected_bytes_hdr = self.headers.get("X-Expected-Bytes", "").strip()
            if expected_bytes_hdr:
                try:
                    if int(expected_bytes_hdr) != st.st_size:
                        self.send_response(404)
                        self.end_headers()
                        return
                except ValueError:
                    self.send_response(400)
                    self.end_headers()
                    return

            expected_sha = self.headers.get("X-SHA256", "").strip().lower()
            actual_sha = file_sha256(final_path)
            if expected_sha and actual_sha != expected_sha:
                self.send_response(404)
                self.end_headers()
                return

            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.send_header("X-File-Bytes", str(st.st_size))
            self.send_header("X-SHA256", actual_sha)
            self.end_headers()

        def do_PUT(self):
            parts = self.path.strip("/").split("/")
            if len(parts) != 4 or parts[0] != "upload":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Expected /upload/<session>/<phone>/<filename>\n")
                return

            try:
                session_id = safe_segment(parts[1])
                phone_id = safe_segment(parts[2])
                filename = safe_segment(parts[3])
            except ValueError as exc:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(f"{exc}\n".encode("utf-8"))
                return

            length = int(self.headers.get("Content-Length", "0"))
            expected_sha = self.headers.get("X-SHA256", "").strip().lower()

            dest_dir = out_root / session_id / phone_id
            dest_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_dir / f".{filename}.part"
            final_path = dest_dir / filename

            h = hashlib.sha256()
            remaining = length
            with open(tmp_path, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(65_536, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    h.update(chunk)
                    remaining -= len(chunk)

            if remaining != 0:
                tmp_path.unlink(missing_ok=True)
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Truncated upload\n")
                return

            actual_sha = h.hexdigest()
            if expected_sha and actual_sha != expected_sha:
                tmp_path.unlink(missing_ok=True)
                self.send_response(409)
                self.end_headers()
                self.wfile.write(f"SHA-256 mismatch: {actual_sha} != {expected_sha}\n".encode("utf-8"))
                return

            tmp_path.replace(final_path)
            st = final_path.stat()
            with SHA_CACHE_LOCK:
                FILE_SHA_CACHE[(str(final_path), st.st_mtime_ns, st.st_size)] = actual_sha
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True, "bytes": length, "sha256": actual_sha}).encode("utf-8"))

        def do_POST(self):
            if self.path != "/status":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            key = f"{data.get('sessionId', '')}/{data.get('phoneId', '')}"
            with STATUS_LOCK:
                PHONE_STATUS[key] = data
            status_file = out_root / "status_log.json"
            status_file.parent.mkdir(parents=True, exist_ok=True)
            status_file.write_text(json.dumps(PHONE_STATUS, indent=2))

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}\n')

        def log_message(self, fmt, *args):
            print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}")

    return DropboxHandler


def start_udp_responder(host: str, port: int):
    def serve_udp():
        reply = f"BETTERMIC_DROPBOX_V1 {port}".encode("ascii")
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((host, port))
                while True:
                    data, addr = sock.recvfrom(1024)
                    if data.strip() == UDP_PROBE_MSG:
                        sock.sendto(reply, addr)
        except OSError as exc:
            print(f"Warning: UDP LAN discovery responder disabled ({exc}); phones will fall back to TCP scan.")

    t = threading.Thread(target=serve_udp, name="BetterMicUdpDiscovery", daemon=True)
    t.start()


def main():
    parser = argparse.ArgumentParser(description="BetterMic Home Wi-Fi Dropbox Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--out", default="./uploads", help="Directory for received sessions")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    ip = local_lan_ip()

    start_udp_responder(args.host, args.port)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(out_root))
    print(f"BetterMic Dropbox listening on http://{ip}:{args.port}/ (LAN auto-discovery enabled)")
    print(f"Dashboard: http://localhost:{args.port}/")
    print(f"Saving files under: {out_root.resolve()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
