# Fleet Control & Hardware Bench (`capture/fleet/`)

Desktop scripts that coordinate multi-device captures and test hardware quality.

- `fleet_capture.py` — Orchestrates connected Pixel 4 phones (Wi-Fi ADB) and Raspberry Pi webcam nodes (`:47822`) under one shared `session_id`, auto-hosts `capture/android_recorder/tools/dropbox_server.py` (`:47821`), writes `session_manifest.json`, and runs Gate 0 checks.
- `hw_fleet_bench.py` — Synthesizes audible Farina sweeps + Zadoff-Chu probes and strictly inaudible `18.5–22.0 kHz` ultrasound bursts; evaluates mic noise floor, coil whine spurs, THD, `T7` passive tomography, and `1.1–10.6 µs` self-template ultrasound clock lock.

Run tests from repo root:
```bash
python3 -m unittest -v tests/test_fleet_capture.py tests/test_hw_fleet_bench.py
```
