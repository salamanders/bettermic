# BetterMic

Turn any mix of nearby phones, USB webcams, and raw microphones into boom-like dialogue through async post-production.

## North Star ("All-Devouring Amoeba")
Put whatever recording devices you have around the room — personal iPhones, Android phones, LineageOS Pixel 4s, or Raspberry Pi USB webcams. Each device captures the rawest multi-mic audio it supports, rolls continuously with acoustic start/end chirps, and uploads to an offline GPU pipeline. No real-time deadline means we can run our best sync, dereverberation, separation, and denoising offline.

See [docs/student_film_vision.md](docs/student_film_vision.md) for the Student Film ("Pocket Boom") workflow and [PROJECT_STATE.md](PROJECT_STATE.md) for active decisions, verified facts, and history.

## Repository Layout

| Folder | Role | Key Docs |
| :--- | :--- | :--- |
| `capture/` | Everything that records raw audio/video (Android app, Pixel 4 provisioning, RPi USB webcams, fleet CLI) | [capture/README.md](capture/README.md) |
| `processing/` | Offline async GPU/CPU sync, dereverberation, separation, and restoration | [processing/README.md](processing/README.md), [processing/SWARM_RESEARCH_GUIDE.md](processing/SWARM_RESEARCH_GUIDE.md) |
| `experiments/` | Completed and parked R&D phases kept intact with their own docs | [experiments/README.md](experiments/README.md) |
| `docs/` | Cross-cutting product vision docs | [docs/student_film_vision.md](docs/student_film_vision.md) |
| `tests/` | Python unit and integration tests matching the phase layout | — |

Raw recordings (`recordings/`), model weights (`models/`, `checkpoints/`), and local device host lists are gitignored.
