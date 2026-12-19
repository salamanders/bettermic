# Real-Time Pi 4B Beamformer (`experiments/realtime_pi/`, Parked)

Parked when BetterMic pivoted to offline async post-production. Kept intact for future live-PA or monitoring experiments.

- `audio_core.cpp` + `Makefile` — Real-time C++17 N-camera ALSA engine (`512/64/128` asymmetric WOLA STFT, `4.0 ms` delay, `srp`, `bloch`, `bloch_sep`, `b2a`, `b6`, `bypass`, UDP `:5005`).
- `send_angle.py` — Tiny UDP control client for `audio_core`.
- `hw_test.py` — Early Pi + dual-C925e stereo coherence, clock drift, USB bus load, and V4L2 lock checks.
- `tv_bench_test.py` — Arms-reach live TV suppression benchmark.
- `offline_eval.py` — 8-method offline evaluation on `20261129_191807_tv_show`.

Build locally on Linux/Pi with ALSA headers:
```bash
cd experiments/realtime_pi && make
```
