# BetterMic Raspberry Pi Remote Webcam Node (`rpi_node`)

Turns any Raspberry Pi plugged into USB webcams into a Wi-Fi-controlled recording node that feeds the **same desktop `dropbox_server.py` (port `47821`)** as your 6 Pixel 4 phones.

## 1. Setup on the Raspberry Pi

Plug in your USB webcams, clone or pull this repo, and run:

```bash
git pull
./rpi_node/setup_rpi.sh --install-service
```

This installs build/capture packages (`g++`, `libasound2-dev`, `alsa-utils`, `v4l-utils`, `flac`), compiles `../record_session`, lists every detected USB webcam and its mic channels, and enables `bettermic-rpi-node.service` on boot (port `47822`).

To run manually in the foreground instead of as a service:

```bash
./rpi_node/setup_rpi.sh
python3 rpi_node/rpi_node_agent.py
```

## 2. Control From the Ubuntu Desktop Over LAN

Start the desktop dropbox server once (receives uploads from both the 6 Pixel 4s and the Raspberry Pi into the same session folder):

```bash
python3 android_recorder/tools/dropbox_server.py --out ./recordings/uploads
```

Discover and drive the Raspberry Pi directly from the desktop (zero extra dependencies):

```bash
# Auto-discover Raspberry Pi nodes on home LAN
python3 rpi_node/rpi_node_agent.py --discover

# Inspect plugged-in USB webcams & node status
python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 devices
python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 status

# Run a 3-second preflight check (RMS, clipping, FPS)
python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 preflight

# Start a synchronized recording using the same shared session ID as the Pixel 4s
python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 start \
  --session 20261216_livingroom_v1 --duration 240 --start-in 3

# Stop early (clean SIGINT -> lossless FLAC -> SHA-256 verified auto-upload to desktop :47821)
python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 stop
```

## HTTP API (Port `47822`)

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Liveness check (`bettermic-rpi-node`) |
| `GET /status` | State (`idle`/`scheduled`/`recording`/`uploading`), elapsed time, disk free, last upload |
| `GET /devices` | Live `./record_session --list-devices` scan of plugged-in USB cameras and mics |
| `POST /preflight` | 3-second test capture returning `meta.json` headroom and FPS stats |
| `POST /start` | Start (or schedule via `start_at_epoch_ms`) a capture with shared `session_id` |
| `POST /stop` | Clean `SIGINT` stop, finalize WAV/CSV/`meta.json`, FLAC-compress, and auto-upload to `:47821` |
| `POST /upload` | Upload or resume-verify any completed session to `dropbox_server.py` |
