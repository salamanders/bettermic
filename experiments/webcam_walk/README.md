# Dual-Webcam Flashlight Walk (`experiments/webcam_walk/`, Completed)

Completed physics and algorithm benchmarks on the `20261130_151739_flashlight_walk_60s` dual-C925e dataset. Key results fed directly into `PROJECT_STATE.md`.

- `RESEARCH_REPORT.md` — Archival initial deep-research report (equations, pricing, theater PAG/NAG limits, citations).
- `analyze_walk.py`, `deep_physics.py` — Flashlight tracking vs. acoustic ITD (`r = +0.96/+0.97` in `1–4 kHz`, `<1.1 kHz` bass-coupling dead zone).
- `kitchen_sink_eval.py`, `test_overlap_and_drift.py` — 15-method pure-math benchmark and `-20.8 ppm` USB clock-drift sweep.
- `bloch_glrt_eval.py` — Per-frequency 5-term Fourier Stokes/Bloch spatial lookup calibration (`BCAL` binary table for `audio_core`).
- `neural_sep_eval.py`, `train_spatial_tse.py`, `test_neural_two_voices.py` — `MossFormer2`, `ConvTasNet`, and custom `SpatialTSE` ONNX benchmarks.
- `render_plots.py` — Generates diagnostic plots and annotated demo MP4s.
