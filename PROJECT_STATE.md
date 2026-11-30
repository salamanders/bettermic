# BetterMic — Project State, Questions, and Anti-Inertia Tracker

> **ANTI-INERTIA RULE (Read First Every Session):**
> **ONLY** Section 1 (**Active Current Plan**) is committed. Everything in Sections 3–5 and all code in this folder are **up for debate**. When our plan changes, update Section 1 and move old ideas down to Section 4 or 5. Do not carry old assumptions forward.

---

## 1. Active Current Plan (Committed Right Now)

* **Home Demo Target:** Two people stand near a wall in a big room. A flashlight shines on one person as a spotlight. Vision finds the lit person, and their voice sounds clearly louder than the unlit person. We can run any setup and calibration before the test.
* **Long-Term Goal (School Theater Device):** Build a microphone system that tracks spotlight(s) during a scene. It isolates and amplifies a speaker inside a ~2-meter bubble on stage.
* **Committed Bench Hardware:**
  * Host machine: moving from Raspberry Pi 3B Rev 1.2 to a new machine (check CPU/RAM/USB and ALSA/V4L2 device numbers on startup; user also owns a Pi 4B).
  * 2× Logitech Webcam C925e (`046d:085b`, dual stereo mics @ 32 kHz `S16_LE` `ASYNC`, `1.83 m` USB cables).
  * Audio playback: prefer non-USB output (3.5 mm jack or HDMI) when running on shared USB hubs.
* **Committed I/O Settings (Locked In After Testing):**
  * **Video:** Capture hardware-compressed `MJPG` at 16:9 **`640×360`** (or `1280×720`) at ~10 fps. Do not use `YUYV` or `640×480`.
  * **Camera Control Lock:** Run two `v4l2-ctl` calls in order. First disable `focus_automatic_continuous=0` and `auto_exposure=1`. Next set fixed `focus_absolute`, `exposure_time_absolute`, and `gain`.
  * **Audio:** Capture native `32 kHz`, 2-channel `S16_LE` on `hw:1,0` and `hw:2,0`.
* **Committed Architecture (Real-Time Audio Core + Decoupled Control):**
  * Run a standalone C++17 binary ([`audio_core`](file:///home/benjamin/bettermic/audio_core.cpp)) that captures all 4 ALSA channels at `256`-sample windows (`8 ms`) / `128`-sample hops (`4 ms`).
  * Send live target angle commands (`DEG <cam1_deg> [cam2_deg]`, `MODE <bypass|b2a|b6>`, `CAL`, `STATUS`) over local UDP (`127.0.0.1:5005`) from Python vision or CLI ([`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py)).
* **Immediate Next Step:** Record and test two real people talking at once standing apart, then connect Python flashlight tracking to `audio_core` over UDP.
* **Not Committed Yet (Open Decisions):**
  * Final steering math inside `audio_core` (`b2a` vs. `b6` vs. ILD + per-frequency RTF — swappable live via `MODE`).
  * Vision and calibration method (3D ArUco stereo vs. direct pixel-to-angle lookup vs. 1-camera wall homography).
  * Demo output mode (live 3.5 mm playback vs. saved WAV and video comparison).
  * Whether Phase 1 stays on the C925e mics or adds a single-clock mic array later.

---

## 2. Verified Facts and Answered Questions

These facts come from direct measurements on this Pi, hardware tests, or acoustic and optical equations. Do not re-debate them unless the hardware changes.

### 2.1 Measured and Tested On-Device ([`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py))

| Question | Status | Verified Result |
| :--- | :--- | :--- |
| What Pi hardware and packages are installed? | **Checked** | RPi 3B Rev 1.2, 4× Cortex-A53 1.2 GHz, Debian kernel `6.12.109+rpt-rpi-v8`, 906 MiB RAM (~575 MiB free). `numpy`, `scipy`, `cv2`, `gcc`, `g++`, and `arecord` are installed. |
| Are C925e `FL` and `FR` true stereo or summed mono? | **Measured** | Both cameras output **true phase-coherent stereo**. Loud correlation measured `0.86–0.88`. Coherence $\|\gamma\|^2$ measured `0.89–0.93` (200–500 Hz) and `0.72–0.76` (500–1.5 kHz). Room TV ITDs measured `+45.8 ± 3.9 µs` (Cam 1) and `-47.3 ± 3.6 µs` (Cam 2) with linear opposite-sign phase slopes. |
| Do `FL` and `FR` have equal gain? | **Measured** | **No.** `FL` and `FR` differed by `2.0–5.7 dB` RMS (capsule tolerance or housing shadowing). Calibrate both amplitude and phase. |
| Can the Pi 3B stream 2× video, 2× audio, and playback together? | **Tested** | **Yes.** Both C925es run `480M` high-speed on video and audio. `2× 640×360 MJPG @ 10 fps + 2× 32 kHz stereo + 3.5 mm playback` ran with **0 dropped frames, 0 ALSA Xruns, and `7.3%` total CPU** (`max dt = 107.4 ms`). `2× 1280×720 @ 10 fps` also ran with **0 drops and 0 Xruns at `31.6%` CPU**. `uvcvideo quirks=0x80` was not needed. |
| How much do the two C925e audio clocks drift? | **Measured** | Hardware timestamps measured Cam 1 at `+11.6 ppm` and Cam 2 at `+21.7 ppm` relative to the Pi clock (**`-10.1 ppm`** relative SRO). Acoustic cross-camera drift over 14 s measured `~-2.6 ppm`. Startup offset (STO) varied per run (`-53.9 ms` and `-141.2 ms`). |
| Does `640×480` crop the C925e FOV? | **Measured** | **Yes.** Scale matching peaked at `1.333×` (`NCC = 0.705` vs. `0.515` at `1.0×`). That crops hFOV to `~55.8°`. Use 16:9 `640×360` or `1280×720` to keep the full `70.42°` hFOV. |
| Can we lock V4L2 focus and exposure? | **Tested** | **Yes, using two calls.** Setting `focus_automatic_continuous=0` and `focus_absolute=0` in one call gave `Permission denied`. Splitting them into two sequential calls succeeded (`rc=0`). Exposure step lag measured **2 frames** at 15 fps. |
| What audio sample rates do the C925e mics support? | **Checked** | `16000`, `24000`, and `32000 Hz` only. They do not support native `48 kHz`. |
| Does C925e firmware pump AGC differently across `FL` and `FR`? | **Measured** | **No** (tested with room TV audio in [`tv_bench_test.py`](file:///home/benjamin/bettermic/tv_bench_test.py)). `FL - FR` gain stayed constant between loud and quiet blocks: `+5.9 vs. +6.0 dB` (Cam 1) and `+2.5 vs. +2.1 dB` (Cam 2). The imbalance is static. |
| How large is the C925e mic spacing? | **Measured (lower bound)** | Measured off-angle TV ITD up to `+160.1 µs` (`5.5 cm` path difference). True capsule spacing $d$ is at least `5.5 cm` (consistent with `7–9 cm` estimate). |
| How much TV rejection do candidate methods achieve at arms-reach spacing? | **Measured** | Held-out 10 s TV test (`0°` vs. `30°`/`45°`/`90°` steer, net separation in `0.3–4 kHz`): 2-mic DAS **`+0.1/+0.2/+0.3 dB`**; 2-mic MVDR **`+1.2/+3.3/+5.8 dB`**; 1-cam IPD mask **`+2.0/+3.6/+6.5 dB`**; dual-cam drift-immune IPD mask **`+3.1/+5.7/+10.1 dB`** (`+9.3/+13.5 dB` in `0.8–2 kHz`); 4-mic coherent MVDR **`+3.3/+4.9/+6.2 dB`**; 4-mic MVDR + dual-cam IPD hybrid **`+7.5/+11.7/+16.0 dB`**. |
| What failed or hurt performance in the room TV bench test? | **Measured** | Three real cons: (1) High-freq coherence collapsed in the room (`2–4 kHz`: `0.08–0.18` within-cam, `0.015` cross-cam), so per-bin IPD masking cut on-target `2–4 kHz` audio by `-9` to `-17 dB` (muffled highs). (2) Cross-cam coherence at arms-reach was low (`0.20` at `250–800 Hz`, `0.07` at `0.8–2 kHz`). (3) Blind acoustic SRO jumped to `+54.9 ppm` on low-SNR stereo TV audio, and short 15 s HW-timestamp SRO shifted by `~18 ppm` across runs. |
| Did band-tied and competitive angle-ratio masks fix those cons offline? | **Measured** | Tested 8 methods in [`offline_eval.py`](file:///home/benjamin/bettermic/offline_eval.py) on saved clip `20261129_191807_tv_show` (6 s cal / 14 s test). (1) **Broadband mask from `0.4–2 kHz` (`B2a`, no SRO):** cut `0°` `2–4 kHz` muffling from `-15.1 dB` down to **`-2.1 dB`**, hit **`+9.0/+14.3/+16.3 dB`** single-source rejection (`30°/45°/90°`), and ran at **`0.02×` real time** (2% of 1 core). (2) **Competitive angle-ratio mask (`B6`, no SRO):** jumped to **`+7.0 dB` (`30°`)** and **`+9.6 dB` (`45°`)** output SIR in a semi-synthetic `0 dB` simultaneous overlap mix (vs. `+0.7 dB` for old `B0` and `+2.9 dB` for `B2a`), at **`0.28×` real time**, with `-4.8 dB` on-target passband loss (tunable). (3) **4-mic coherent MVDR (`B4`):** scored **`-0.6 / -2.1 dB`** SIR in overlap due to low cross-cam coherence (`0.13–0.19`). |
| How repeatable is live TV angle locking on `audio_core`, and how wide is its cone? | **Measured** | Across an 8 s sweep, three 5 s trials, and a 30 s `2°`-step sweep (`b2a`), Cam 1 peaked at **`+18° ± 3°`** (`13–18 dB` swing) and Cam 2 locked at **`-16°`** on all three 10 s windows (`10–17 dB` swing). Each C925e's `-3 dB` cone measured **`~60°` wide (`±30°`)**—narrow enough for a room, too wide for a 10 m stage without sharper masking or a wider synced bar. |

### 2.2 Calculated Physics and Published Bounds (Citations in Research Report)

| Question | Status | Verified Bound |
| :--- | :--- | :--- |
| Does one C925e (~80 mm) give enough linear Delay-and-Sum rejection? | **Calculated** | **No.** For two speakers 2 m apart at 4 m (`28°` separation), 2-mic DAS rejects the off-axis speaker by `0.1 dB` at 500 Hz, `0.6 dB` at 1 kHz, `2.4 dB` at 2 kHz, and `6.3 dB` at 3 kHz. Unregularized 2-mic LCMV boosts noise at low frequencies (`WNG = -16.5 dB` at 300 Hz, `-6.2 dB` at 1 kHz). |
| How fast does USB clock drift break 4-mic coherent beamforming? | **Calculated** | At `10 ppm`, uncompensated phase hits `180°` cancellation at 3 kHz in **16.5 s** (`49 s` at 1 kHz). At `50 ppm`, covariance collapses in ~4 s and MVDR loses >5 dB SNR unless software tracks SRO (such as DWACD). |
| Can one front-of-house (FOH) array make a depth-bounded 2 m bubble? | **Calculated** | **No.** Axial depth-of-field follows $\Delta R \approx 7\lambda(R/L)^2$. A `2.0 m` FOH array at `10 m` still has $\Delta R = 60\text{ m}$ at 1 kHz (a cone, not a bubble). A true 2 m bubble needs **overhead mounting** or **two separated arrays**. |
| Can a distant theater array replace lavaliers or headsets for musicals? | **Calculated** | **No.** In school auditoriums ($D_c \approx 2.1\text{–}3.0\text{ m}$), moving from a lav (`0.2 m`) or headset (`0.05 m`) to `4 m` loses **26–38 dB Gain Before Feedback (PAG)**. Distant arrays fit **recording, livestreaming, assistive listening**, replacing multi-mic boundary arrays (`NOM=4–8 → 1` recovers `+6–9 dB` GBF), and **modest voice lift (`+4–8 dB`)** via delayed rear fills. |
| What latency works for live PA vs. recording or headphones? | **Published** | Live PA requires **<10–15 ms** (hard cap ~20 ms) to avoid comb filtering and echo. Recording, livestreaming, and closed-back headphones tolerate 30–50+ ms. |

---

## 3. Open Questions (Not Yet Answered)

### 3.1 Bench and Hardware Questions (Testable Before Building a Stage)
- [ ] **Exact C925e capsule spacing ($d$):** Lower bound measured at `>= 5.5 cm` (`160.1 µs` off-angle TV ITD). Still need a direct 90° endfire test to measure exact $d$.
- [x] **C925e firmware AGC across `FL`/`FR`:** Tested on TV audio (`0.1–0.4 dB` shift between loud and quiet blocks — static offset, no per-channel AGC pumping observed; still verify under loud claps).
- [x] **Room TV suppression benchmark (arms-reach):** Measured in [`tv_bench_test.py`](file:///home/benjamin/bettermic/tv_bench_test.py) (see Section 2.1).
- [x] **Band-tied / coherence-weighted IPD mask fix:** Measured in [`offline_eval.py`](file:///home/benjamin/bettermic/offline_eval.py). Driving the mask from `0.4–2 kHz` cut `0°` high-frequency loss from `-15.1 dB` to `-2.1 dB` (`B2a`) and `-0.9 dB` (`B2b`). Competitive angle-ratio masking (`B6`) raised simultaneous `30°` overlap SIR from `+0.7 dB` to `+7.0 dB` without SRO sync.
- [ ] **Real two-person simultaneous talker clip:** Record two real people talking at once standing apart (plus optional wider `1.5 m` webcam spacing for ILD!) to verify whether `B6` / `B2a` + ILD hold up on real human voices instead of a semi-synthetic stereo-TV mix.
- [ ] **Flashlight contrast in the test room:** Which manual `exposure_time_absolute` and `gain` values separate the flashlight cleanly from ambient room light without clipping faces?

### 3.2 Home Demo Design Questions
- [ ] **Demo output mode:** Play live on the 3.5 mm jack, save synchronized WAV + video clips, or both?
- [ ] **Overlapping vs. turn-taking speech:** Will both speakers talk at the exact same time (requires T-F masking or spatial nulling), or take turns? Assume simultaneous speech unless we decide otherwise.
- [ ] **Spotlight complexity:** Test one fixed spotlight, one moving spotlight, or two simultaneous spotlights first?
- [ ] **Calibration time budget:** Prefer a 2-minute flashlight-plus-chirp lookup or a 10-minute ArUco 3D stereo calibration?

### 3.3 School Theater Questions (Decide After Home Demo or Early)
- [ ] **Primary product value:** Target (a) **recording, livestreaming, and hearing loops** (no feedback limit), (b) **modest spoken-word voice lift** (replacing floor/choir mics), or (c) **live PA amplification**?
- [ ] **Mounting location:** Can school theaters hang a `1.2–2.0 m` bar overhead on a lighting truss (~4–6 m above stage), or must it sit at the apron or FOH booth?
- [ ] **Target BOM and compute:** Build a `$200–$800` custom array, write software for commercial Dante ceiling tiles, or upgrade compute to Pi 5 / Jetson / laptop?
- [ ] **Low-latency C/C++ audio engine (`<10–15 ms` live PA):** Port steering from Python to C/C++ with smaller `4–8 ms` frames to cut end-to-end delay below `15 ms`.
- [ ] **Hardware-synced I2S/TDM mic array (replace USB):** Move from USB audio (`~30–50 ms` buffered delay, async clocks) to a single-clock I2S/TDM array for live theater PA.

---

## 4. Candidate Paths and Unexplored Alternatives (Non-Binding Menu)

Nothing below is locked in. Pick, combine, test head-to-head, or drop freely.

### 4.1 Audio Separation Paths
* **Path A1 — Per-Webcam Coherent Stereo + Intersected Spatial T-F Masking:**
  * Run coherent stereo IPD/RTF masking inside each C925e (zero internal drift). Multiply the two masks $M_L(k,l) \cdot M_R(k,l)$ across cameras (needs only ~5–10 ms frame alignment, so USB clock drift does not break phase). Pick or weight the closer camera using calibrated ILD.
  * *Pros:* Immune to USB clock drift; triangulates a 3D zone; published SIR of 12–25 dB on speech; fits Pi 3B CPU.
  * *Cons:* Aggressive masks can add artifacts in heavy reverb; each ~80 mm pair has weak phase slope below ~800 Hz.
* **Path A2 — Coherent 4-Mic Wide-Aperture Beamforming (Pre-Measured SRO + DWACD):**
  * Align startup STO with a chirp. Track our measured ~3–10 ppm SRO with DWACD and fractional resampling. This turns both webcams into a `1.5 m` 4-mic nested array (selectivity down to ~500 Hz).
  * *Pros:* True low-frequency directivity; stronger linear LCMV nulls.
  * *Cons:* More complex DSP; sensitive to USB packet slips; grating lobes across the 1.5 m span need nested weighting.
* **Path A3 — Measured Zone-RTF Lookup / Matched Spatial Filter (Unexplored):**
  * Play a 1.5 s log chirp from 6–12 standing spots during setup. Measure each spot's amplitude and phase Relative Transfer Function (RTF), including wall reflections. Steer or mask against the interpolated RTF at runtime.
  * *Pros:* Corrects the measured `2–5.7 dB` C925e `FL`/`FR` gain mismatch, housing diffraction, and wall bounce. Combines cleanly with Path A1 or A2.
  * *Cons:* Breaks if microphones or major room surfaces move after calibration.
* **Path A4 — Proximity / ILD Camera Selection + Wiener Baseline (Unexplored):**
  * Place the two webcams `1.5–2.5 m` apart. Test how much separation simple camera proximity (ILD) plus basic beamforming gives. Use this as a baseline to test whether complex algorithms add real dB gain.
* **Path A5 — Neural Denoising / Target-Speaker Extraction (Pi 4B Owned, or Offload — Unexplored):**
  * **Available hardware on hand:** User owns a **Raspberry Pi 4B** (`~3×` faster Cortex-A72 CPU, dedicated PCIe USB 3.0 controller, more RAM). Unlocks real-time `DeepFilterNet2` (`~0.42×` real time on Pi 4), `OpenCV` face/mouth tracking, and lightweight ONNX/TFLite spatial masks locally without USB 2.0 contention. (Still shares the C925e `ASYNC` audio clocks and `8 cm` spacing.)
  * *Offload variant:* Stream raw dual audio + angle from the Pi to a laptop/Pi 5/Jetson for larger 1.4M-param DOA-guided neural TSE (`+18 dB` published SI-SDRi).
* **Path A6 — Hardware Pivot: Single-Clock Mic Array + C925es for Vision Only (Unexplored):**
  * Add a single-clock USB array (`Seeed ReSpeaker XVF3800` ~$55, `miniDSP UMA-8 v2` ~$105, `miniDSP UMA-16 v2` ~$199 with open PCB schematics for a custom 1.5 m bar, or an off-the-shelf 8-ch USB interface + 8 cheap wired omni mics on a `1.5 m` bar for `~$300–$400`).
  * *Pros:* Removes USB clock drift and capsule mismatch; narrows hardware cone from `60°` down to `~10–15°` on a `1.5 m` bar.
  * *Cons:* Costs extra hardware (not needed before testing the C925e home demo).

### 4.2 Vision and Calibration Paths
* **Path V1 — 3D Stereo (`ChArUco` Intrinsics + 5-Marker `solvePnP` + Wall Depth Gate):**
  * Computes metric `(X, Y, Z)` coordinates with calculated `~1–4 cm` accuracy at 3–5 m. Supports inward toe-in. Separates a person from flashlight spill on the wall behind them using stereo parallax and a pre-measured wall plane.
* **Path V2 — Direct Pixel-to-Audio Lookup Table (Zero 3D Math — Unexplored):**
  * Skip ChArUco boards, intrinsics, and 3D geometry for the home demo. Shine the flashlight at 6–10 spots while playing a chirp at each spot. Record `((u_L, v_L), (u_R, v_R)) → measured RTF/IPD/ILD`. Interpolate audio weights straight from spotlight pixel coordinates at runtime.
  * *Pros:* 2-minute setup; avoids stereo calibration bugs; captures camera, wall, and acoustic geometry in one step.
  * *Cons:* Only covers the calibrated zone (fits the home test well; less flexible for an arbitrary theater).
* **Path V3 — Single-Camera Azimuth + Known Wall Plane (Unexplored):**
  * Stream video from one camera only (cuts vision load in half) and map the 2D spotlight onto the wall plane. Use the second webcam for audio only.
  * *Pros:* Minimal code; no stereo matching.
  * *Cons:* Cannot use parallax to separate a speaker from wall spill behind them.
* **Path V4 — Mouth/Head Refinement Inside Spotlight ROI (Unexplored):**
  * Estimate mouth height from the top of the foreground silhouette (`~15–18 cm` down) or run `OpenCV YuNet` / `BlazeFace` inside a small `160×160` spotlight crop. Aims audio at the mouth instead of torso or wall beam center.
* **Path V5 — Theater Lighting Console Integration (sACN / Art-Net DMX — Unexplored):**
  * Read moving-head or cue positions from the lighting board and fuse them with camera tracking so spotlights stay locked through fog or backlighting.

### 4.3 Theater Deployment Paths (Long-Term)
* **Path T1 — Overhead Truss Nested MEMS Bar (`1.5–2.0 m`, 16–32 mics):** Turns stage `(X, Y)` into beam angles and cuts talker-to-mic distance in half.
* **Path T2 — Recording, Livestreaming, and Hearing-Loop Product First:** Avoids acoustic feedback limits entirely; solves a real budget gap for schools without 20 wireless lavs.
* **Path T3 — Delayed Rear-Fill Voice Lift PA:** Feeding rear or balcony fill speakers adds up to `+18 dB` GBF via speaker-to-mic geometry.
* **Path T4 — Vision-Steering Software for Commercial Dante Ceiling Tiles:** Steer Shure MXA920 or Sennheiser TCC2 zones via API for schools that already own ceiling arrays.

---

## 5. Parked / Rejected Ideas (Revisit Only If Assumptions Change)

| Idea | Why Parked / Rejected | Revisit Condition |
| :--- | :--- | :--- |
| Uncompressed `YUYV` dual video on Pi 3B | Saturates `480M` USB 2.0 bus (`ENOSPC`). `MJPG` tested at `7.3%` CPU with 0 drops. | Never on Pi 3B USB 2.0. |
| `640×480` video capture on C925e | Measured `1.333×` horizontal crop (loses ~15° hFOV). | Only if narrow FOV is wanted. |
| Single-call `v4l2-ctl` focus lock | Observed `Permission denied` error in tests; two-step call works cleanly. | Only after a kernel or firmware change. |
| `zita-a2j` or PipeWire alone for cross-cam coherent beamforming | Prevents buffer Xruns, not sub-sample (<20 µs) phase sync or startup STO. | Only for frame-level or incoherent sync. |
| DeepFilterNet / PyTorch / YOLOv8n locally on Pi 3B | Exceeds Cortex-A53 CPU (RTF > 1.0) and 575 MiB free RAM. | Move to available **Pi 4B** (`DeepFilterNet2` / light ONNX) or Pi 5 / Jetson / laptop offload (Path A5). |
| Unregularized point-MVDR for a 2 m bubble | Self-nulls target speech on 2°–5° movement or pointing error. | Use diagonally-loaded MVDR, derivative-constrained LCMV, or calibrated RTF + soft mask. |
| Single FOH array for a depth-bounded 2 m bubble | Calculated axial depth-of-field is `60 m` at 1 kHz even for a 2 m array. | Mount overhead (Path T1) or triangulate with 2+ arrays. |
| Replacing headsets/lavs for loud musical theater over a pit orchestra | Calculated `26–38 dB` GBF shortfall from inverse-square law. | Physics limit; focus on spoken-word voice lift, recording, or replacing floor/choir mics. |

---

## 6. Workspace Inventory and Decision Log

### Current Files
* [`PROJECT_STATE.md`](file:///home/benjamin/bettermic/PROJECT_STATE.md) — Anti-inertia tracker for active decisions, verified facts, and open paths.
* [`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py) — Hardware test script (stereo independence, clock drift, USB bus stress test, V4L2 lock and crop checks).
* [`tv_bench_test.py`](file:///home/benjamin/bettermic/tv_bench_test.py) — Arms-reach TV directionality benchmark across 5 audio separation algorithms.
* [`record_bench.py`](file:///home/benjamin/bettermic/record_bench.py) — Records synchronized-start dual-C925e WAV clips + `meta.json` into [`recordings/`](file:///home/benjamin/bettermic/recordings).
* [`offline_eval.py`](file:///home/benjamin/bettermic/offline_eval.py) — Runs repeatable 8-method offline benchmarks (single-source, semi-synthetic overlap, Pi 3B RTF speed) and exports WAV outputs.
* [`audio_core.cpp`](file:///home/benjamin/bettermic/audio_core.cpp) + [`Makefile`](file:///home/benjamin/bettermic/Makefile) — Real-time C++17 4-channel ALSA audio steering core (`4 ms` hop, UDP control on `:5005`, offline WAV mode).
* [`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py) — Tiny UDP client to send `DEG`, `MODE`, `CAL`, `FLOOR`, and `STATUS` to `audio_core`.
* [`recordings/20261129_191807_tv_show/`](file:///home/benjamin/bettermic/recordings/20261129_191807_tv_show) — 20 s reusable TV bench clip (`cam1.wav`, `cam2.wav`, `meta.json`, plus `eval_outputs/` WAVs).
* [`RESEARCH_REPORT.md`](file:///home/benjamin/bettermic/RESEARCH_REPORT.md) — Local archival copy of the initial deep-research report (equations, hardware pricing, theater PAG/NAG math, citations; non-binding under the Anti-Inertia Rule).

### Decision Log
* **2026-11-29:** Completed deep research on acoustics, stereo vision, Pi 3B constraints, and theater PA limits.
* **2026-11-29:** Tested RPi 3B + 2× C925e via [`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py). Locked in `MJPG 640×360` (or `1280×720`), two-step `v4l2-ctl` lock, and `32 kHz` native capture. Left all audio separation and vision calibration choices uncommitted pending bench directionality tests.
* **2026-11-29:** Created global Simplified Technical English rule at [`~/.gemini/config/GEMINI.md`](file:///home/benjamin/.gemini/config/GEMINI.md) and updated [`PROJECT_STATE.md`](file:///home/benjamin/bettermic/PROJECT_STATE.md) to match.
* **2026-11-29:** Ran arms-reach TV bench benchmark via [`tv_bench_test.py`](file:///home/benjamin/bettermic/tv_bench_test.py). Measured real pro/con data across linear and masked methods (including high-frequency coherence drop and static `FL`/`FR` gain stability). Kept algorithm choice uncommitted pending band-tied mask test and single-talker check.
* **2026-11-29:** Recorded 20 s reusable clip (`20261129_191807_tv_show`) and ran 8-method offline evaluation via [`offline_eval.py`](file:///home/benjamin/bettermic/offline_eval.py). Drift-immune `B2a` fixed high-frequency muffling (`0.02×` real time); drift-immune competitive angle-ratio mask `B6` jumped to `+7.0 dB` (`30°`) and `+9.6 dB` (`45°`) SIR in semi-synthetic overlap; 4-mic coherent MVDR (`B4`) degraded overlap SIR (`-0.6 / -2.1 dB`). Still waiting for a real two-person clip before locking in an algorithm.
* **2026-11-29:** Built and tested C++17 [`audio_core`](file:///home/benjamin/bettermic/audio_core.cpp) (`256`-pt / `4 ms` hop, UDP `:5005`) + [`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py). Measured `171–228 µs` per `4 ms` hop (`4.3–5.7%` of 1 core), `0` ALSA Xruns live, and `+10.4 dB` offline `30°` rejection (`b2a`). Committed the decoupled C++ core + UDP angle architecture in Section 1 while keeping steering math swappable live.
* **2026-11-30:** Prepared repo for transfer to a new machine: made [`Makefile`](file:///home/benjamin/bettermic/Makefile) architecture-portable, copied research report into [`RESEARCH_REPORT.md`](file:///home/benjamin/bettermic/RESEARCH_REPORT.md), and added Section 7 Handoff Guide.

---

## 7. New-Machine Handoff and Resume Guide

Read this section when starting fresh on a new machine with no conversation history.

### 7.1 User Style and Guardrails (Copy `~/.gemini/config/GEMINI.md` Too)
* **Simplified Technical English:** Write short, direct sentences in active voice with plain technical words. Never use vague words like `empirical` or `empirically` — state exact evidence (`measured`, `tested`, `observed`, or `calculated`/`estimated`).
* **Keep replies very short:** The user prefers brief, direct answers (no walls of text).
* **Anti-Inertia:** Only Section 1 is committed. Do not preserve old ideas or old code out of habit.
* **Privacy:** Ask before activating live microphones or cameras if the user has not requested a live test.
* **Global rule file:** Copy `~/.gemini/config/GEMINI.md` to the new machine (or recreate it from these bullets) so the writing rule persists across chats.

### 7.2 First Setup Commands and Required Packages on the New Machine
1. **Required packages (Debian / Raspberry Pi OS / Ubuntu):**
   * **C++ build + ALSA headers:** `g++`, `make`, `libasound2-dev`
   * **Audio/video/USB CLI tools:** `alsa-utils` (`arecord`, `aplay`, `amixer`), `v4l-utils` (`v4l2-ctl`), `usbutils` (`lsusb`)
   * **Python libraries (used by all `.py` scripts):** `python3`, `python3-numpy`, `python3-scipy`, `python3-opencv` *(or `pip install numpy scipy opencv-python`)*
   * **Optional (only if testing neural models or simulation later on Pi 4B+):** `python3-pip`, `onnxruntime`, `pyroomacoustics`, `libfftw3-dev`

   Install all required packages in one command:
   ```bash
   sudo apt-get update && sudo apt-get install -y \
     g++ make libasound2-dev alsa-utils v4l-utils usbutils \
     python3 python3-numpy python3-scipy python3-opencv
   ```
2. **Ensure device permissions (if `arecord` or `/dev/video*` returns Permission denied):**
   ```bash
   sudo usermod -aG audio,video "$USER"   # log out and back in if changed
   ```
3. **Rebuild `audio_core` for the new CPU:**
   ```bash
   make clean && make
   ```
4. **Check device IDs (card and `/dev/video*` numbers WILL likely differ from Pi 3B):**
   ```bash
   arecord -l && aplay -l && v4l2-ctl --list-devices
   ```
   Update `AUDIO_DEVS` / `VIDEO_DEVS` in [`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py) and [`record_bench.py`](file:///home/benjamin/bettermic/record_bench.py) (or pass `--cam1`, `--cam2`, `--out` flags to `./audio_core`) if device numbers changed.
5. **Verify offline pipeline in 2 seconds (no mics needed):**
   ```bash
   ./audio_core --in-cam1 recordings/20261129_191807_tv_show/cam1.wav --in-cam2 recordings/20261129_191807_tv_show/cam2.wav --mode b2a --deg1 18 --deg2 -16
   ```

### 7.3 What Facts Travel With the Webcams vs. What Changes on a New Host
* **Travels with the two C925e webcams (still valid):**
  * True phase-coherent `FL`/`FR` stereo, native `16/24/32 kHz` only (no 48 kHz), static `2–5.7 dB` `FL`/`FR` gain mismatch (no per-channel AGC pumping observed on TV audio).
  * Independent `ASYNC` internal clocks (`~3–10 ppm` drift + `52–158 ms` random startup offset).
  * `640×480` crops horizontally (`1.333×`); use 16:9 `640×360` or `1280×720`.
  * V4L2 focus lock requires two sequential `v4l2-ctl` calls (`focus_automatic_continuous=0` first, then `focus_absolute`).
  * `~60°` (`±30°`) `-3 dB` single-webcam cone (`b2a`); peak angle lock repeatable within `±2–3°` on a single source.
* **Changes with the new machine (re-evaluate):**
  * CPU headroom, RAM, and USB controller (`Pi 4B` has ~3× faster Cortex-A72 CPU, dedicated PCIe USB 3.0, and 2–8 GB RAM — unlocks `DeepFilterNet2`, lightweight ONNX/TFLite spatial masks, and `OpenCV YuNet` mouth tracking that could not run on Pi 3B).

### 7.4 `audio_core.cpp` Technical Notes and Known Gaps
* **Sign convention:** Matches `gcc_phat(FL, FR)` — positive delay `tau > 0` (`+deg`) means `FR` leads `FL`, so `angle(FR * conj(FL)) = +2*pi*f*tau`.
* **UDP control (`127.0.0.1:5005`):** Commands `DEG <d1> [d2]`, `MODE <bypass|b2a|b6>`, `FLOOR <f>`, `CAL <g1_db> <g2_db> <o1_us> <o2_us>`, `STATUS` (client helper: [`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py)).
* **Known gaps to improve next:**
  1. Uses flat nominal spacing `d = 0.08 m` + `--cal-offset-us` rather than a full per-frequency calibrated RTF.
  2. `b6` scans a fixed 5-angle grid `{-60, -30, 0, 30, 60}` and does not yet use inter-camera loudness ratio (ILD).
  3. Output uses Cam 1 DAS rather than dynamically picking or blending the louder/closer camera.

### 7.5 Recommended Next Steps After Moving
1. Re-verify devices (`arecord -l`, `v4l2-ctl --list-devices`) and run `make clean && make`.
2. **Real two-person test:** Place the two C925e cameras wide apart (`1.5–2.0 m`). Use [`record_bench.py`](file:///home/benjamin/bettermic/record_bench.py) to record three short clips: **Person A alone**, **Person B alone**, and **Person A + Person B talking at the exact same time**.
3. Measure real simultaneous-voice SIR across `b2a`, `b6`, and **angle + ILD fusion** (and test lightweight neural post-filtering/TSE if on Pi 4B or faster).
4. Once real two-person audio separation clearly works, write the Python flashlight tracker (`MJPG 640×360 @ 10 fps`, two-step V4L2 low-exposure lock) sending live `DEG <d1> <d2>` UDP packets to `./audio_core`.
