#!/usr/bin/env bash
# One-command Raspberry Pi bring-up for BetterMic USB webcams.
# Installs Debian/Raspberry Pi OS build & capture packages, builds record_session,
# verifies plugged-in USB webcams, and optionally installs a systemd boot service.
#
# Usage:
#   ./capture/rpi_node/setup_rpi.sh                      # Install deps, build, list USB webcams
#   ./capture/rpi_node/setup_rpi.sh --no-apt             # Skip apt-get install (build & check only)
#   ./capture/rpi_node/setup_rpi.sh --install-service    # Also install & enable bettermic-rpi-node.service

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DO_APT=1
INSTALL_SERVICE=0
AGENT_PORT=47822
NODE_ID=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --no-apt)           DO_APT=0; shift ;;
    --install-service)  INSTALL_SERVICE=1; shift ;;
    --port)
      [ "$#" -lt 2 ] && { echo "ERROR: --port requires a port number." >&2; exit 2; }
      AGENT_PORT="$2"; shift 2 ;;
    --node-id)
      [ "$#" -lt 2 ] && { echo "ERROR: --node-id requires a value." >&2; exit 2; }
      NODE_ID="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: capture/rpi_node/setup_rpi.sh [OPTIONS]

Sets up a Raspberry Pi as a BetterMic remote USB webcam capture node:
  1. Installs g++, make, libasound2-dev, alsa-utils, v4l-utils, usbutils, flac, python3.
  2. Compiles record_session via make in capture/rpi_node/.
  3. Checks audio/video group permissions and lists all plugged-in USB cameras.
  4. Optionally installs & enables a systemd service for rpi_node_agent.py.

Options:
  --no-apt              Skip sudo apt-get install.
  --install-service     Install & enable /etc/systemd/system/bettermic-rpi-node.service.
  --port <port>         Agent HTTP/UDP port (default: 47822).
  --node-id <id>        Custom node ID (default: rpi-<hostname>).
  -h, --help            Show this help message.
EOF
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

echo "=== BetterMic Raspberry Pi Node Setup ==="
echo "Repo root: $REPO_ROOT"

if [ "$DO_APT" -eq 1 ]; then
  echo ""
  echo "[1/4] Installing required packages..."
  sudo apt-get update
  sudo apt-get install -y \
    g++ make libasound2-dev alsa-utils v4l-utils usbutils flac python3
else
  echo "[1/4] Skipping apt-get (--no-apt)."
fi

echo ""
echo "[2/4] Building C++17 capture binary (record_session)..."
(cd "$SCRIPT_DIR" && make)

echo ""
echo "[3/4] Checking audio/video permissions and USB webcams..."
for grp in audio video; do
  if ! id -nG "$USER" | tr ' ' '\n' | grep -qx "$grp"; then
    echo "  Adding $USER to '$grp' group (takes effect after next login/reboot)..."
    sudo usermod -aG "$grp" "$USER" || true
  fi
done

"$SCRIPT_DIR/record_session" --list-devices || true

if [ "$INSTALL_SERVICE" -eq 1 ]; then
  echo ""
  echo "[4/4] Installing bettermic-rpi-node.service (systemd)..."
  EXTRA_ARGS="--port $AGENT_PORT"
  if [ -n "$NODE_ID" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --node-id $NODE_ID"
  fi
  SERVICE_FILE="/etc/systemd/system/bettermic-rpi-node.service"
  sudo tee "$SERVICE_FILE" >/dev/null <<EOF
[Unit]
Description=BetterMic Raspberry Pi Remote Webcam Node Agent
After=network-online.target sound.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$REPO_ROOT
ExecStart=/usr/bin/python3 $SCRIPT_DIR/rpi_node_agent.py $EXTRA_ARGS
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
  sudo systemctl daemon-reload
  sudo systemctl enable --now bettermic-rpi-node.service
  sudo systemctl --no-pager --full status bettermic-rpi-node.service || true
else
  echo ""
  echo "[4/4] Ready! Start the remote node agent with:"
  echo "  python3 $SCRIPT_DIR/rpi_node_agent.py --port $AGENT_PORT"
  echo ""
  echo "Or install it to auto-start on boot:"
  echo "  ./capture/rpi_node/setup_rpi.sh --no-apt --install-service"
fi
