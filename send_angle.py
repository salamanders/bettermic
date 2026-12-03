#!/usr/bin/env python3
"""Send live steering commands to audio_core over UDP (default 127.0.0.1:5005)."""

import socket
import sys


def send_cmd(cmd, host="127.0.0.1", port=5005):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.5)
    sock.sendto((cmd.strip() + "\n").encode("utf-8"), (host, port))
    data, _ = sock.recvfrom(512)
    return data.decode("utf-8", errors="replace").strip()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: send_angle.py <CMD...>")
        print("Examples:")
        print("  send_angle.py DEG -20          # both cams to -20 deg")
        print("  send_angle.py DEG -15 25       # cam1=-15 deg, cam2=+25 deg")
        print("  send_angle.py MODE bloch       # switch mode (srp|bloch|bloch_sep|b2a|b6|bypass)")
        print("  send_angle.py STATUS           # print live telemetry")
        sys.exit(1)
    print(send_cmd(" ".join(sys.argv[1:])))
