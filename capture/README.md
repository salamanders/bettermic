# Capture Nodes (`capture/`)

Every device that feeds raw multi-mic audio (and optional video) into the BetterMic async pool lives here.

## Subfolders

- [`android_recorder/`](android_recorder/README.md) — Zero-dependency Kotlin Android app (`UNPROCESSED` 3-channel 48 kHz WAV/FLAC, optional 4 fps `-2 EV` front video, newest-first chunked LAN upload to `tools/dropbox_server.py`, and standalone `WandActivity` optical strobe).
- [`pixel4_lineageos_24/`](pixel4_lineageos_24/README.md) — Bulk OS provisioning and battery lockdown for the owned LineageOS Pixel 4 lab fleet. Expects `android_recorder/` as a sibling folder.
- [`rpi_node/`](rpi_node/README.md) — Self-contained Raspberry Pi USB webcam capture node (`record_session.cpp`, `Makefile`, `devices.py`, `session_io.py`, `preflight.py`, `pack_session.py`, `record_bench.py`, `rpi_node_agent.py`, `setup_rpi.sh`).
- [`fleet/`](fleet/README.md) — Desktop fleet coordinator (`fleet_capture.py`) and hardware/ultrasound characterization bench (`hw_fleet_bench.py`).

## Planned Next Capture Additions
- Minimal iOS App Clip (QR launch, native stereo `AVAudioSession`) for bring-your-own student iPhones.
- Director Action/Cut chirp slate encoding an acoustic Take ID for zero-pairing continuous takes.
