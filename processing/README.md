# Offline Async Processing (`processing/`)

GPU/CPU post-production toolkit that aligns heterogeneous recordings, removes room reverb, separates overlapping speakers, and restores clean dialogue.

- `t4_separate.py` — Validated multi-phone `T4` toolkit: polarity-safe start/end self-correlated clock alignment (`use_abs=True`, `search_pad_sec=(1.5, 4.0)`), phase-referenced Farina RTF extraction with global peak fallback, 1-scalar air-temperature RIR time-warp, multi-channel FP32 WPE dereverberation, hybrid DAS/LCMV null-steering, N-beam Wiener post-filter with silence gate, hybrid `<1.2 kHz LCMV / >1.5 kHz AuxIVA`, and unhackable `SIR`/`SDR`/`SI-SDR` scoring.
- `swarm_geometry.py`, `swarm_process.py`, `swarm_follow.py`, `swarm_reconstruct.py` — Multi-phone acoustic SLAM/geometry, offline WPE processor, continuous 3D spatial follow engine, and 5-stage reconstruction pipeline.
- [`SWARM_RESEARCH_GUIDE.md`](SWARM_RESEARCH_GUIDE.md) — Shared multi-phone + GTX 1080 Ti R&D playbook, measured hardware guardrails, real-human blind A/B results, and experiment tracker (`Gate 0` through `T11`).

Run unit tests from repo root:
```bash
python3 -m unittest -v tests/test_t4_separate.py
```
