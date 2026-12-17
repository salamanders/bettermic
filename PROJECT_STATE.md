# BetterMic — Project State, Questions, and Anti-Inertia Tracker

> **ANTI-INERTIA RULE (Read First Every Session):**
> **ONLY** Section 1 (**Active Current Plan**) is committed. Everything in Sections 3–5 and all code in this folder are **up for debate**. When our plan changes, update Section 1 and move old ideas down to Section 4 or 5. Do not carry old assumptions forward.

---

## 1. Active Current Plan (Committed Right Now)

* **V1 Theater Target (Locked In 2026-12-10):** **Post-show offline recording first** (live auditorium PA amplification parked for V1 due to back-wall `45–60 ms` air-travel latency and `~26–38 dB` feedback/proximity gap vs. headsets). Core benchmark: *"Use a camera to dynamically focus what area of the stage we are listening to, to get a recording that is shockingly better than a standard shotgun mic mounted at the back of the theater."*
* **Companion Spec & Hardware Doc (Google Docs):** [`BetterMic Mic Array Doc`](https://docs.google.com/document/d/13U5SRoVzhITHVuG6UM5pdfK26i7-DIFzpUURGumo2kk/edit) — Tab 1 (`t.0`): **DIY Hardware & Shopping Lists** (3D-printed 2D spoke wheel, `~$75` PUI AOM-5024L + Pico 2 hub, `~$145` used UMC1820, `$10–$15` PS3 Eye / Kinect sleepers); Tab 2 (`t.94ji0exwzmg4`): **Pixel 4 Minimal Recorder Spec** (zero-dependency LineageOS app).
* **Active Zero-Dollar Hardware Challenger (`android_recorder/`):** Up to **20 owned Google Pixel 4 phones running LineageOS**. Built and tested a zero-runtime-dependency Kotlin APK (`android_recorder/`, stock Android 10+ `Activity` + built-in `JobScheduler`, pure-Kotlin RFC 9639 lossless 24-bit FLAC encoder, `48 kHz` 24-bit stereo `UNPROCESSED` WAV, click-free `4 fps` front wide fixed-focus camera with `-2 EV` spotlight lock, true hardware screen-off battery mode, plus `tools/deploy_fleet.sh` and `tools/dropbox_server.py`). Next step: run the 4 fast bench checks on 1–2 LineageOS Pixel 4s (Section 7.6).
* **Home Demo Target (Pi 4B / USB Webcams):** Two people stand near a wall in a big room. A flashlight shines on one person as a spotlight. Vision finds the lit person, and their voice sounds clearly louder than the unlit person. We can run any setup and calibration before the test.
* **Committed Bench Hardware (Pi 4B Track):**
  * Host machine: **Raspberry Pi 4 Model B Rev 1.4** (`4× Cortex-A72 @ 1.8 GHz`, `7.6 GiB` RAM, Debian 13 `aarch64`, PCIe `xhci_hcd`).
  * N USB cameras (`0, 1, 2, or M` mics/cam; currently 2× Logitech Webcam C925e `046d:085b`, dual stereo mics @ 32 kHz `S16_LE` `ASYNC`, `1.83 m` USB cables).
  * Audio playback: prefer non-USB output (3.5 mm jack or HDMI) when running on shared USB hubs.
* **Committed I/O Settings (Locked In After Testing & Driver Inspection):**
  * **Video (audio-first runtime + sharp offline dev):** Live Pi 4B runtime targets full-FOV 16:9 **`160×90` `YUYV` @ `5 fps`** (`0.14 MB/s` per camera = `<0.5%` of shared USB 2.0 hub, zero JPEG decode). For closed-loop offline development takes, capture **`640×360` `MJPG` @ `10 fps`** via raw V4L2 `MMAP` (`record_session --preset demo4m`, preserving full `70.42°` hFOV with 0 Xruns) and downsample in software (`session_io.py`) to exact `160×90 @ 5 fps` when simulating runtime.
  * **Camera Control Lock:** Run two `v4l2-ctl` calls in order. First set `focus_automatic_continuous=0`, `auto_exposure=1`, and **`exposure_dynamic_framerate=0`**. Next set fixed `focus_absolute=0`, `zoom_absolute=100`, `exposure_time_absolute`, and `gain`.
  * **Audio:** Capture native `32 kHz`, 2-channel `S16_LE` via runtime auto-detection (`devices.py` and `audio_core --cam1 auto --cam2 auto --out auto`). Lock both cameras' ALSA hardware preamp registers (`Mic Capture Volume`, `0–15` = `+20..+50 dB`, ganged across `FL`/`FR`) to the **same headroom-safe step** on startup (replacing the hot `+42 dB` default `11`) to prevent clipping from breaking linear GSC phase nulls and to preserve inter-camera `ILD`.
* **Committed Architecture (`<25 ms` Pure-Math Real-Time C++ Core + Decoupled UDP Control):**
  * **No neural models in the live path:** Standalone C++17 [`audio_core`](file:///home/benjamin/bettermic/audio_core.cpp) takes `(angle_1, angle_2)` over local UDP (`127.0.0.1:5005`) and runs with **`4.0 ms` algorithmic delay** (`~10–14 ms` total end-to-end with `2 × 64` ALSA buffers).
  * **Demo Output Target:** Optimize strictly for the live `<20 ms` Pi 4B C++ engine (3.5 mm live output) **and** generate offline WAV and annotated MP4 demos from recorded takes.
  * **Closed-Loop Capture Protocol (`demo4m`):** Two speakers + one operator in a dim room (unmistakable bright light source first; wall-spill lighting deferred), two C925es spaced `2–3 m` apart (Pi 4B in the middle, toed slightly inward toward a wall `2.5–4 m` away), plus **one close-mic phone voice memo per speaker** synced by start and end claps for exact overlap scoring (`SI-SDR` / `SIR`). Private recordings transfer via Google Drive (never committed to the public GitHub repo).
  * **Verified DSP engine (implemented & benchmarked in [`audio_core.cpp`](file:///home/benjamin/bettermic/audio_core.cpp)):**
    * **Asymmetric WOLA STFT:** `512`-sample (`16 ms`) causal lookback (`62.5 Hz` bins), `64`-sample (`2 ms`) hop, `128`-sample (`4 ms`) synthesis taper (`-240 dB` bit-exact COLA bypass).
    * **Calibration-free mode (`srp`, `91 µs / 2 ms` = `4.5%` of 1 core):** `1000–4000 Hz` Dual-Cam SRP-PHAT competitive angular gate across 33 angles (`-48°..+48°`), skipping the `<1.1 kHz` C925e bass-coupled dead zone (`+19 to +24 dB` cone swing, `+21 dB` tracking, `~5 dB` 2-person overlap SIR).
    * **Rehearsal-calibrated modes (`bloch` and `bloch_sep`, `156 µs / 2 ms` = `7.8%` of 1 core):** Loads a 733 KB binary calibration table (`--cal-file bloch_cal_0_30s.bin` produced by [`bloch_glrt_eval.py`](file:///home/benjamin/bettermic/bloch_glrt_eval.py)) fitting a 5-term Fourier angle basis (`[1, sin θ, cos θ, sin 2θ, cos 2θ]`) to normalized Stokes/Bloch spatial covariance vectors across every frequency bin (`200–4200 Hz`). Raises held-out flashlight tracking to **`+24 dB`**, fixed-cone swing to **`+22 to +27 dB`**, and non-stop syllable-on-syllable collision separation from `+1.2 dB` to **`+6.6 dB`**.
    * **Real-time option:** `--rt-core 3` pins DSP to Core 3 with `SCHED_FIFO` + `mlockall`; `--periods 2` runs `2 × 64` (`4 ms`) ALSA buffers.
  * **Offline / GPU offload reference ceiling (Option 3):** Pretrained `MossFormer2-SS-16K` (228 MB ONNX in `.venv`) paired with our `1–4 kHz` stereo flashlight auto-picker achieved **`+10 dB` SIR (`+5 dB` SI-SDR)** on simultaneous overlap (`26×` slower than real time on Pi 4B CPU — offline or laptop/GPU only).
* **Not Committed Yet (Open Decisions):**
  * Exact fusion weights between `bloch` spatial likelihoods, wide-baseline (`2–3 m`) closer-camera `ILD` switching/blending, and rehearsal voice templates (guided NMF) — to be decided strictly on the blind hold-out half of the `demo4m` recording.
  * Wall-spill / normal-room-lighting vision tracking (deferred until the clean-light home demo loop is verified).
  * Long-term stage hardware if `>10 dB` live `<15 ms` simultaneous wave-cancellation is needed (8–16 mic single-clock bar via multi-channel USB interface or TDM array).

---

## 2. Verified Facts and Answered Questions

These facts come from direct measurements on this Pi, hardware tests, or acoustic and optical equations. Do not re-debate them unless the hardware changes.

### 2.1 Measured and Tested On-Device ([`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py))

| Question | Status | Verified Result |
| :--- | :--- | :--- |
| What Pi hardware and packages are installed? | **Checked** | Moved from RPi 3B Rev 1.2 (`Cortex-A53`, `906 MiB` RAM) to **RPi 4B Rev 1.4** (`4× Cortex-A72 @ 1.8 GHz`, `7.6 GiB` RAM, Debian 13 `aarch64`, PCIe `xhci_hcd`). C925es have USB serials `3DB6DFDF` and `DFB6DFDF`. |
| How fast are C925e USB audio packets on the wire? | **Inspected** | `/proc/asound/card3/stream0` reports **`Data packet interval: 1000 us` (`1.0 ms`)** at 16/24/32 kHz, and `/sys/module/snd_usb_audio/parameters/lowlatency` is already **`Y`** on Debian 13 (streams packets straight into ALSA without extra driver queueing). Earlier `25–35 ms` latency came from ALSA ring-buffer settings (`4 × 4 ms` + hop queues), not USB hardware. |
| What hardware audio mixer controls do the C925es expose? | **Inspected** | `amixer -c 3/4 contents` exposes `Mic Capture Switch` and a single ganged `Mic Capture Volume` (`min=0, max=15` -> `+20 dB` to `+50 dB` in `2 dB` steps, `values=1`, `chmap-fixed=FL,FR`), defaulting to **`11` (`+42 dB`)** with no per-channel AGC register. Lowering and matching this register across both cameras prevents clipping/limiting (which ruins GSC nulls) and locks `ILD` calibration. |
| What V4L2 modes and USB hub layout matter for keeping video out of audio's way? | **Inspected** | On Pi 4B, all USB 2.0 (`480M`) traffic shares one internal VIA hub (`Bus 001 Dev 002`). C925e natively supports full-FOV 16:9 **`160×90` and `320×180` `YUYV` (`5–30 fps`, zero JPEG decode)** as well as `1280×720 MJPG @ 60 fps` (plus `/dev/video10` hardware MJPG decode). `exposure_dynamic_framerate` defaults to `1` (must set to `0`), and `uvcvideo` runs `clock=CLOCK_MONOTONIC` and `nodrop=1`. |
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
| How repeatable is live TV angle locking on `audio_core`, and how wide is its cone? | **Measured** | Earlier `400–2000 Hz` `b2a` measured a `~60°` (`±30°`) cone. Moving to the discovered `1000–4000 Hz` C925e sweet spot (`srp` mode) shrank the measured held-out cone to **`~24°` wide (`±12°` at `-3 dB`, `-14 dB` cliff by `20°`, `-21.5 dB` by `45°`)**. |
| Does `160×90 @ 5 fps` flashlight tracking match C925e acoustic direction on a real moving human? | **Measured** | **Yes — tightly.** On [`20261130_151739_flashlight_walk_60s`](file:///home/benjamin/bettermic/recordings/20261130_151739_flashlight_walk_60s) (room RT60 `~0.42 s`, `0` Xruns, `0` clips), background-subtracted `160×90 YUYV @ 5 fps` tracked 94–97% of frames. In **`1000–4000 Hz` PHAT**, audio ITD matched video angle with **`r = +0.957` (Cam 1, `d_eff = 8.6 cm`, `3.7°` median error)** and **`r = +0.973` (Cam 2, `d_eff = 6.5–7.0 cm`, `3.5°` median error)**. Below `~1.1 kHz`, C925e internal bass-coupling collapses `d_eff` to `1–2 cm` (`73°` error on Cam 1). |
| How did all 14+ algorithms perform on the held-out 30–60 s real-voice walk and 2-person overlap? | **Measured** | Calibrated on `0–30 s`, tested on held-out `30–60 s`: (1) **Fixed-cone walk-in/out swing:** `SRP_PHAT_DualGate` hit **`+19.3 dB` (Left, `-1.7 dB` in-cone loss)**, **`+23.9 dB` (Right)**, **`+12.7 dB` (Center)** (`audio_core` C++ verified **`+18.8 / +23.8 dB`** at **`91 µs / 2 ms`**). Old `400–2k Hz` `b2a` scored only `+3.9 / +1.2 / -0.8 dB`. (2) **Dynamic flashlight tracking:** **`+21.3 dB`** gain (Follow vs. Aim-Away). (3) **Pure linear beamforming failed on 8 cm pairs in room reverb:** 2-mic DAS (`+0.1 dB`), 2-mic linear GSC (`+0.5 dB`), 4-mic coherent MVDR RAW (`+0.7 dB`) and HW-synced (`+0.8 dB`, cross-cam coherence only `0.15–0.23`). (4) **Simultaneous 2-person `0 dB` real-voice overlap:** `SRP_PHAT_DualGate` reached **`+4.9 to +5.3 dB` output SIR** (clear lift, not full cancellation when both speak at the exact same instant). |
| Does `-20.8 ppm` USB clock drift hurt our winning dual-camera steering? | **Measured** | **No.** Hardware timestamps confirmed `-20.80 ppm` drift (`+1.0 ms` USB frame snap at `t=18 s` = `32` samples/min). Yet `SRP_PHAT_DualGate` and `New_B2a` showed **zero degradation** across `0 ms`, `1.25 ms` (1 min), `5 ms` (4 min), `25 ms` (20 min), and `100 ms` (80 min) of drift (`+5.3 -> +6.7 dB` SIR). |
| Can neural AI (Option 3) beat pure math on simultaneous 2-person overlap from this recording? | **Measured** | **Yes for accuracy, no for live Pi 4B CPU speed.** `MossFormer2` (228 MB ONNX) + our `1–4 kHz` dual-cam flashlight auto-picker selected the correct speaker 100% of the time and doubled simultaneous overlap separation from **`+5 dB`** (pure math) to **`+10 dB` SIR** (`+5 dB` SI-SDR, up 7 dB in clarity)—even on two overlapping copies of the same voice—but ran `26×` slower than real time on Pi 4B CPU (offline or laptop/GPU offload only). Lightweight models on Pi 4B (`ConvTasNet` 20 MB at `1.3×` RTF -> `+1 dB`; custom 187 KB `SpatialTSE` trained on `0–30 s` at `0.11×` RTF -> `+2 dB` overlap / `+15 dB` tracking) did not beat pure math on overlap. |
| Did rehearsal-calibrated per-frequency fast math (`bloch` / `bloch_sep`) beat uncalibrated `srp` on the blind second half? | **Measured** | **Yes on tracking, cones, and hard syllable collisions; hit a `~5–6 dB` physical wall on overall same-voice overlap.** Calibrating per-bin Stokes/Bloch spatial lookup tables on `0–30 s` (`156 µs / 2 ms` in C++) boosted blind `30–60 s` flashlight tracking (`+21.3 -> +24.0 dB`), fixed cones (`+22.0 dB` Left, `+26.7 dB` Right, `-27.9 dB` drop beyond `35°`), and zero-pause syllable-on-syllable collisions (`+1.2 -> +6.6 dB`). Overall 5 s overlap stayed near **`~5 dB` average SIR** (`+6.0 dB` Left / `+3.6 dB` Right) because the two cameras sat only `~0.6 m` apart (nearly zero ILD or angle crossing), both voices were identical, and wall reflections shifted slightly between loops on the right side. |
| Does every person in a group need to walk the room circuit during calibration? | **Calculated & Verified** | **No.** Room acoustics and reflections (`RTF` / Stokes spatial response at `(x, y)`) depend on room geometry, not who stands there. **One** person walking a `30–60 s` circuit with the flashlight maps the whole room; additional talkers only need `10–15 s` standing in one spot if capturing optional voice-print templates. |

### 2.2 Calculated Physics and Published Bounds (Citations in Research Report)

| Question | Status | Verified Bound |
| :--- | :--- | :--- |
| Does one C925e (~80 mm) give enough linear Delay-and-Sum rejection? | **Calculated** | **No.** For two speakers 2 m apart at 4 m (`28°` separation), 2-mic DAS rejects the off-axis speaker by `0.1 dB` at 500 Hz, `0.6 dB` at 1 kHz, `2.4 dB` at 2 kHz, and `6.3 dB` at 3 kHz. Unregularized 2-mic LCMV boosts noise at low frequencies (`WNG = -16.5 dB` at 300 Hz, `-6.2 dB` at 1 kHz). |
| How fast does USB clock drift break 4-mic coherent beamforming? | **Calculated** | At `10 ppm`, uncompensated phase hits `180°` cancellation at 3 kHz in **16.5 s** (`49 s` at 1 kHz). At `50 ppm`, covariance collapses in ~4 s and MVDR loses >5 dB SNR unless software tracks SRO (such as DWACD). |
| Can one front-of-house (FOH) array make a depth-bounded 2 m bubble? | **Calculated** | **No.** Axial depth-of-field follows $\Delta R \approx 7\lambda(R/L)^2$. A `2.0 m` FOH array at `10 m` still has $\Delta R = 60\text{ m}$ at 1 kHz (a cone, not a bubble). A true 2 m bubble needs **overhead mounting** or **two separated arrays**. |
| Can a distant theater array replace lavaliers or headsets for musicals? | **Calculated** | **No.** In school auditoriums ($D_c \approx 2.1\text{–}3.0\text{ m}$), moving from a lav (`0.2 m`) or headset (`0.05 m`) to `4 m` loses **26–38 dB Gain Before Feedback (PAG)**. Distant arrays fit **recording, livestreaming, assistive listening**, replacing multi-mic boundary arrays (`NOM=4–8 → 1` recovers `+6–9 dB` GBF), and **modest voice lift (`+4–8 dB`)** via delayed rear fills. |
| What latency works for live PA vs. recording or headphones? | **Published** | In-ear monitors need `<5–10 ms`. Open-stage live PA targets **`15–20 ms`** with a practical ceiling around **`25–30 ms`** (`10–25 ms` acoustic delay aids Haas localization; `35–50 ms` creates audible echo; `50–200 ms` triggers speech-disrupting Delayed Auditory Feedback). Recording/livestreaming tolerates `50+ ms`. |
| Why does coherent 4-mic phase summing across a `2 m` gap fail even without clock drift? | **Calculated & Measured** | Two `8 cm` pairs separated by an empty `2 m` gap form dozens of narrow spatial-aliasing grating lobes (`~4°` apart at 2 kHz), and room reflections decorrelate phase across `2 m` (measured cross-cam coherence `0.07–0.20`). Wide-spaced cameras should fuse via per-camera GSC + intersected TNR masks + ILD, whereas coherent multi-mic phase summing requires filled spacing (`8–16` mics across `2 m`, or cameras placed side-by-side as one `~18 cm` bar). |

---

## 3. Open Questions (Not Yet Answered)

### 3.1 Bench and Hardware Questions (Testable Before Building a Stage)
- [x] **Effective C925e capsule spacing across frequency ($d_{\text{eff}}(f)$):** Measured on [`20261130_151739_flashlight_walk_60s`](file:///home/benjamin/bettermic/recordings/20261130_151739_flashlight_walk_60s): `<1.1 kHz` is internally bass-coupled (`d_eff ≈ 1–2 cm`), while `1000–4000 Hz` gives clean directional phase (`d_eff = 8.46 cm` Cam 1, `7.03 cm` Cam 2, `r = +0.96/+0.97` vs video).
- [x] **C925e firmware AGC across `FL`/`FR`:** Tested on TV and walk audio + verified in `amixer`: single ganged hardware preamp register (`0–15` = `+20..+50 dB`), static `FL`/`FR` offset (`-4.7 dB` Cam 1, `-2.3 dB` Cam 2), no per-channel AGC pumping.
- [x] **Room TV suppression benchmark (arms-reach):** Measured in [`tv_bench_test.py`](file:///home/benjamin/bettermic/tv_bench_test.py) (see Section 2.1).
- [x] **Band-tied / SRP-PHAT / Bloch-GLRT spatial masking:** Verified on held-out human walk (`+19 to +27 dB` cone swing, `~24°` cone width, `+24 dB` flashlight tracking, `+5 to +6.6 dB` same-voice overlap SIR).
- [x] **Flashlight contrast in the test room:** Verified on `20261130_151739_flashlight_walk_60s`: `160×90 YUYV @ 5 fps` with `exposure_time_absolute=80`, `gain=32`, `zoom_absolute=100`, `exposure_dynamic_framerate=0` kept room background at `avgY=22` and unsaturated flashlight peak at `maxY=235` (`94–97%` tracking).
- [ ] **Real multi-person simultaneous talker clip with wide (`2–3 m`) webcam spacing:** Record one person walking the room circuit + 15 s solo voice turns per family member (rehearsal), followed by 1–2 minutes of everyone talking at once while passing the flashlight, with cameras placed `2–3 m` apart for real 2D ray crossing, proximity ILD, and cast voice templates.

### 3.2 Home Demo Design Questions
- [ ] **Demo output mode:** Play live on the 3.5 mm jack, save synchronized WAV + video clips, or both?
- [ ] **Overlapping vs. turn-taking speech:** Will both speakers talk at the exact same time (requires T-F masking or spatial nulling), or take turns? Assume simultaneous speech unless we decide otherwise.
- [ ] **Spotlight complexity:** Test one fixed spotlight, one moving spotlight, or two simultaneous spotlights first?
- [x] **Calibration time budget:** Verified that **30–60 seconds of one person walking the room talking with the flashlight** (`bloch_glrt_eval.py` -> `bloch_cal_0_30s.bin`) calibrates both cameras and room reflections with zero chirps and zero ArUco boards (`+24 dB` blind tracking).

### 3.3 School Theater Questions (Decide After Home Demo or Early)
- [ ] **Primary product value:** Target (a) **recording, livestreaming, and hearing loops** (no feedback limit), (b) **modest spoken-word voice lift** (replacing floor/choir mics), or (c) **live PA amplification**?
- [ ] **Mounting location:** Can school theaters hang a `1.2–2.0 m` bar overhead on a lighting truss (~4–6 m above stage), or must it sit at the apron or FOH booth?
- [ ] **Target BOM and compute:** Build a `$200–$800` custom array, write software for commercial Dante ceiling tiles, or upgrade compute to Pi 5 / Jetson / laptop?
- [x] **Low-latency `<20 ms` C++ engine upgrade:** Implemented `512/64/128` asymmetric WOLA (`4.0 ms` delay), `srp` (`91 µs/hop`) and rehearsal-calibrated `bloch`/`bloch_sep` (`156 µs/hop`) modes, `2 × 64` sample ALSA periods, and `--rt-core` `SCHED_FIFO` pinning in [`audio_core.cpp`](file:///home/benjamin/bettermic/audio_core.cpp). Still measure live acoustic speaker-to-mic loopback delay when testing live playback.
- [ ] **Single-clock wide mic array (long-term stage option):** Compare an off-the-shelf multi-channel USB interface (`<10–15 ms` over USB) + wired mic bar vs. a custom I2S/TDM bar when scaling beyond the `~24°` (`±12°`) C925e `1–4 kHz` cone.

---

## 4. Candidate Paths and Unexplored Alternatives (Non-Binding Menu)

Nothing below is locked in. Pick, combine, test head-to-head, or drop freely.

### 4.1 Audio Separation Paths
* **Path A1 — Per-Webcam Coherent Stereo + Competitive `1–4 kHz` Spatial Gating (Tested — Live in `srp`):**
  * Run coherent stereo `1000–4000 Hz` SRP-PHAT inside each C925e (zero internal drift, skips `<1.1 kHz` bass-coupled zone) and combine across cameras (`91 µs / 2 ms` in C++).
  * *Verified:* Immune to `-20.8 ppm` USB clock drift even after `80 min`; `~24°` cone (`+19 to +24 dB` swing, `+21 dB` tracking, `~5 dB` 2-person overlap SIR).
* **Path A2 — Coherent 4-Mic Wide-Aperture Beamforming (Tested — Parked for Spaced C925es):**
  * Tested both raw and oracle HW-timestamp-synced 4-mic MVDR on real room voice (`RT60 ~ 0.42 s`). Only scored `+0.7 to +0.8 dB` due to low cross-cam room coherence (`0.15–0.23`) and spatial aliasing across the gap. Keep parked unless cameras sit side-by-side (`~18 cm` bar) or on a filled 8–16 mic bar.
* **Path A3 — Rehearsal-Calibrated Per-Frequency Stokes/Bloch Lookup (Tested — Live in `bloch` / `bloch_sep`):**
  * Fit a 5-term Fourier angle basis to normalized Stokes/Bloch spatial covariance vectors across every frequency bin (`200–4200 Hz`) from a `30–60 s` solo flashlight walk (`156 µs / 2 ms` in C++).
  * *Verified:* Corrects C925e `FL`/`FR` gain mismatch, housing diffraction, and static wall reflections; boosts blind flashlight tracking to `+24 dB`, cones to `+22 to +27 dB`, and non-stop syllable collisions to `+6.6 dB`.
* **Path A4 — Wide-Baseline (`2–3 m`) Proximity / ILD Camera Selection + Spatial Gate (Ready to Test Next):**
  * Place the two webcams `2–3 m` apart instead of `0.6 m`. Combines closer-camera inverse-square loudness advantage (`ILD`) + true 2D ray intersection on top of `srp` / `bloch`.
* **Path A5 — Neural Separation / Target-Speaker Extraction (Tested on Pi 4B — Offline / Offload Reference):**
  * Tested on Pi 4B in [`neural_sep_eval.py`](file:///home/benjamin/bettermic/neural_sep_eval.py): `MossFormer2-SS-16K` (228 MB ONNX) + dual-cam flashlight auto-picker hit **`+10 dB` SIR (`+5 dB` SI-SDR)** on simultaneous overlap (`26×` slower than real time on Pi 4B CPU — offline or laptop/GPU offload only). Small CPU models (`ConvTasNet` `1.3×` RTF, 187 KB `SpatialTSE` `0.11×` RTF) only hit `+1–2 dB` on overlap.
* **Path A6 — Hardware Pivot: Single-Clock Mic Array + C925es for Vision Only (Long-Term Option):**
  * Add a single-clock USB array (`Seeed ReSpeaker XVF3800` ~$55, `miniDSP UMA-8 v2` ~$105, `miniDSP UMA-16 v2` ~$199, or an 8-ch USB interface + 8 wired omni mics on a `1.5 m` bar for `~$300–$400`) when true `<15 ms` multi-person linear wave-nulling (`>10 dB` overlap SIR) is needed.
* **Path A7 — Rehearsal Cast Voice Templates + Spatial Priors (Guided NMF / Spatially-Informed Wiener — Unexplored):**
  * Capture `10–15 s` of solo speech from each family/cast member during rehearsal to learn fast non-negative spectral/harmonic templates (`W_person`), then combine `(angle_1, angle_2)` spatial likelihoods (`bloch`) with spectral template matching during simultaneous multi-person speech.

### 4.2 Vision and Calibration Paths
* **Path V1 — 3D Stereo (`ChArUco` Intrinsics + 5-Marker `solvePnP` + Wall Depth Gate):**
  * Computes metric `(X, Y, Z)` coordinates with calculated `~1–4 cm` accuracy at 3–5 m. Supports inward toe-in. Separates a person from flashlight spill on the wall behind them using stereo parallax and a pre-measured wall plane.
* **Path V2 — Direct Pixel/Angle-to-Audio Walk Calibration (Zero 3D Math — Tested & Adopted):**
  * Skip ChArUco boards, chirps, and 3D geometry. One person walks the room for `30–60 s` talking with the flashlight while `160×90 YUYV @ 5 fps` records `(deg1, deg2)` and `bloch_glrt_eval.py` fits smooth per-frequency Stokes/Bloch lookup tables (`bloch_cal_0_30s.bin`).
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
| High-res uncompressed `YUYV` (`640×480+`) dual video | Saturates shared `480M` USB 2.0 hub (`18.4 MB/s` per cam at `640×480@30`). *(Low-res 16:9 `160×90 YUYV @ 5 fps` uses only `0.14 MB/s` and is adopted.)* | Never at `>=640×360` alongside low-latency USB audio. |
| `640×480` video capture on C925e | Measured `1.333×` horizontal crop (loses ~15° hFOV). | Only if narrow FOV is wanted. |
| Single-call `v4l2-ctl` focus lock | Observed `Permission denied` error in tests; two-step call works cleanly. | Only after a kernel or firmware change. |
| `zita-a2j` or PipeWire alone for cross-cam coherent beamforming | Prevents buffer Xruns, not sub-sample (<20 µs) phase sync or startup STO. | Only for frame-level or incoherent sync. |
| DeepFilterNet / slow neural denoisers in the `<25 ms` live PA path | Adds `30–40 ms` algorithmic lookahead, breaking the `<25 ms` live-PA ceiling. | Only for offline/recording/livestreaming (>50 ms budget). |
| Pure linear 2-mic DAS / linear GSC on C925e pairs alone | Measured `+0.1 to +0.8 dB` walk-in/out swing and `+0.0 to +0.4 dB` overlap SIR on real room voice (`RT60 ~ 0.42 s`, `<1.1 kHz` bass-coupling leaves almost no phase cue). | Only on a wide filled 8–16 mic bar (not `8 cm` webcam pairs). |
| Sub-sample USB clock drift compensation (`DWACD` / fractional resampling) for spaced C925es | Measured zero benefit for `SRP_PHAT_DualGate` even after `100 ms` (`80 min` @ `-20.8 ppm`) of drift, and 4-mic coherent MVDR stayed at `+0.8 to +1.8 dB` even with oracle HW sync due to `0.15` room cross-cam coherence. | Only if cameras sit side-by-side (`~18 cm`) or on a single-clock array. |
| Wide-gap (`1.5–2.5 m`) 4-mic coherent phase summing across two C925es | Empty center gap creates spatial-aliasing grating lobes and room phase decorrelation (`0.15–0.23` measured on real voice), yielding only `+0.8 to +1.8 dB` even with HW sync. | Only if cameras sit side-by-side (`~18 cm` bar) or with an 8–16 mic filled bar. |
| Large ALSA safety buffers (`4 × 4 ms` + mutex hop queues) for live PA | Adds `20+ ms` of avoidable software latency; C925e USB packets arrive every `1.0 ms`. | Use Core 3 `SCHED_FIFO` + `2 × 64` sample periods and crossfade `1 ms` on rare slips. |
| Unregularized point-MVDR for a 2 m bubble | Self-nulls target speech on 2°–5° movement or pointing error. | Use diagonally-loaded MVDR, derivative-constrained LCMV, or calibrated RTF + soft mask. |
| Single FOH array for a depth-bounded 2 m bubble | Calculated axial depth-of-field is `60 m` at 1 kHz even for a 2 m array. | Mount overhead (Path T1) or triangulate with 2+ arrays. |
| Replacing headsets/lavs for loud musical theater over a pit orchestra | Calculated `26–38 dB` GBF shortfall from inverse-square law. | Physics limit; focus on spoken-word voice lift, recording, or replacing floor/choir mics. |

---

## 6. Workspace Inventory and Decision Log

### Current Files
* [`PROJECT_STATE.md`](file:///home/benjamin/bettermic/PROJECT_STATE.md) — Anti-inertia tracker for active decisions, verified facts, guardrails, and open paths.
* [`devices.py`](file:///home/benjamin/bettermic/devices.py) — Runtime ALSA/V4L2 auto-detector that discovers N cameras (including USB video-only 0-mic devices), parses `/proc/asound/cardN/stream0` capture channels and sample rates, pairs each audio card with its `/dev/video*` node by USB port path, and selects non-USB playback first.
* [`audio_core.cpp`](file:///home/benjamin/bettermic/audio_core.cpp) + [`Makefile`](file:///home/benjamin/bettermic/Makefile) — Real-time C++17 N-camera (`1–8` cameras, `1–8` mics/cam) ALSA audio steering core (`512/64/128` asymmetric WOLA `4.0 ms` delay, modes `srp`, `bloch`/`bloch_sep` with `BCAL` v1+v2 `--cal-file`, `b2a`, `b6`, `bypass`; hardware channel probing, mono/ILD gating fallback, click-free primary switching, `--cams`/`--cam`/`--max-cams`/`--primary-cam`/`--mic-pair`/`--ild-weight`, UDP `:5005`).
* [`record_session.cpp`](file:///home/benjamin/bettermic/record_session.cpp) — Synchronized C++17 N-camera raw audio (`1–16` ch per camera at negotiated hardware rate, `plughw` fallback preserving true channel count) + `640×360 MJPG @ 10 fps` / `YUYV` V4L2 `MMAP` recorder (`--max-cams`, `--max-video`, `--cams`, `--rate`, safe per-control `v4l2-ctl` locks, `--preflight`, `--preset demo4m`, `CLOCK_MONOTONIC` CSV timestamps).
* [`session_io.py`](file:///home/benjamin/bettermic/session_io.py) — Shared N-camera session loader (`list_session_cameras`, `has_camera_video`, `has_camera_audio`, `load_wav_audio` for 1/2/M channels, MJPG/YUYV loader, `160×90 @ 5 fps` runtime downsampler, multi-format audio loader, and start/end clap phone alignment).
* [`preflight.py`](file:///home/benjamin/bettermic/preflight.py) — Headless SSH N-camera preflight runner and inspector: inspects mono/stereo/multi-mic WAVs (detecting duplicated mono `FL == FR`), handles audio-only or video-only cameras, tiles mixed-resolution framing panels (`preflight_raw.jpg` + `preflight_boosted.jpg`), and checks Xruns, headroom, FPS, and light contrast.
* [`pack_session.py`](file:///home/benjamin/bettermic/pack_session.py) — Lossless N-camera FLAC + `.tar` session packer/unpacker with per-channel WAV/PCM SHA-256 verification and phone memo bundling for private Google Drive transfer.
* [`bloch_glrt_eval.py`](file:///home/benjamin/bettermic/bloch_glrt_eval.py) — Fits per-frequency 5-term Fourier Stokes/Bloch spatial calibration (`0–30 s` -> `bloch_cal_0_30s.bin`), benchmarks blind `30–60 s` cones/tracking/overlap (`16_Bloch_GLRT_Adaptive`, `17_Bloch_GLRT_FullSep`), and verifies C++ bit/metric parity.
* [`analyze_walk.py`](file:///home/benjamin/bettermic/analyze_walk.py), [`deep_physics.py`](file:///home/benjamin/bettermic/deep_physics.py), [`kitchen_sink_eval.py`](file:///home/benjamin/bettermic/kitchen_sink_eval.py), [`test_overlap_and_drift.py`](file:///home/benjamin/bettermic/test_overlap_and_drift.py), [`render_plots.py`](file:///home/benjamin/bettermic/render_plots.py) — Full offline physics diagnostic (`<1.1 kHz` coupling vs `1–4 kHz` sweet spot), 15-method pure-math benchmark, `-20.8 ppm` drift test, plots, and annotated MP4 demos.
* [`neural_sep_eval.py`](file:///home/benjamin/bettermic/neural_sep_eval.py), [`train_spatial_tse.py`](file:///home/benjamin/bettermic/train_spatial_tse.py), [`test_neural_two_voices.py`](file:///home/benjamin/bettermic/test_neural_two_voices.py) — Option 3 neural separation benchmarks (`MossFormer2-SS-16K` 228 MB ONNX, `ConvTasNet` 20 MB ONNX, custom 42k-param `SpatialTSE` 187 KB ONNX) using local `.venv/` and `models/` (gitignored).
* [`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py) — Tiny UDP client to send `DEG`, `PRIMARY`, `MODE`, `CAL`, `CALCAM`, `FLOOR`, and `STATUS` to `audio_core`.
* [`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py), [`tv_bench_test.py`](file:///home/benjamin/bettermic/tv_bench_test.py), [`record_bench.py`](file:///home/benjamin/bettermic/record_bench.py), [`offline_eval.py`](file:///home/benjamin/bettermic/offline_eval.py) — Earlier hardware verification, audio-only recorder, and TV directionality scripts (all updated to use `devices.py`).
* [`recordings/20261130_151739_flashlight_walk_60s/`](file:///home/benjamin/bettermic/recordings/20261130_151739_flashlight_walk_60s) — 60 s real flashlight-walk dataset (`cam1/cam2.wav`, `cam1/cam2_video.yuyv`, timestamp CSVs, `meta.json`, `bloch_cal_0_30s.bin`, plus `kitchen_sink_outputs/`, `bloch_outputs/`, and `neural_outputs/`). *(Gitignored due to binary size; copy directly when migrating.)*
* [`recordings/20261129_191807_tv_show/`](file:///home/benjamin/bettermic/recordings/20261129_191807_tv_show) — Earlier 20 s TV bench clip (`cam1.wav`, `cam2.wav`, `meta.json`, `eval_outputs/`).
* [`android_recorder/`](file:///home/antigravity/salamanders/bettermic/android_recorder/README.md) — Zero-runtime-dependency Kotlin Android app (`minSdk 29`, `targetSdk 34`) for up to 20 Pixel 4 phones running LineageOS: minimalist 1-checkbox + giant Start button UI ([`MainActivity.kt`](file:///home/antigravity/salamanders/bettermic/android_recorder/app/src/main/java/com/bettermic/recorder/MainActivity.kt)), true hardware screen-off during recording via [`RecorderForegroundService.kt`](file:///home/antigravity/salamanders/bettermic/android_recorder/app/src/main/java/com/bettermic/recorder/RecorderForegroundService.kt), `48 kHz` 24-bit stereo `UNPROCESSED` WAV with 10 s header fsync ([`RawAudioRecorder.kt`](file:///home/antigravity/salamanders/bettermic/android_recorder/app/src/main/java/com/bettermic/recorder/RawAudioRecorder.kt), [`WavWriter.kt`](file:///home/antigravity/salamanders/bettermic/android_recorder/app/src/main/java/com/bettermic/recorder/WavWriter.kt)), `4 fps` front wide fixed-focus H.264 MP4 with `-2 EV` lock and per-frame `SENSOR_TIMESTAMP` ([`FrontWideVideoRecorder.kt`](file:///home/antigravity/salamanders/bettermic/android_recorder/app/src/main/java/com/bettermic/recorder/FrontWideVideoRecorder.kt)), pure-Kotlin RFC 9639 lossless 24-bit FLAC encoder ([`FlacEncoder.kt`](file:///home/antigravity/salamanders/bettermic/android_recorder/app/src/main/java/com/bettermic/recorder/FlacEncoder.kt)), built-in `JobScheduler` Wi-Fi uploader ([`UploadJobService.kt`](file:///home/antigravity/salamanders/bettermic/android_recorder/app/src/main/java/com/bettermic/recorder/UploadJobService.kt)) supporting local laptop dropbox ([`tools/dropbox_server.py`](file:///home/antigravity/salamanders/bettermic/android_recorder/tools/dropbox_server.py)) or Firebase Storage + Firestore REST, and parallel ADB fleet prep ([`tools/deploy_fleet.sh`](file:///home/antigravity/salamanders/bettermic/android_recorder/tools/deploy_fleet.sh)).
* [`RESEARCH_REPORT.md`](file:///home/benjamin/bettermic/RESEARCH_REPORT.md) — Local archival copy of the initial deep-research report (equations, hardware pricing, theater PAG/NAG math, citations; non-binding under the Anti-Inertia Rule).
* [`SWARM_18MIC_RESEARCH_GUIDE.md`](file:///home/antigravity/salamanders/bettermic/SWARM_18MIC_RESEARCH_GUIDE.md) — Shared 6-Pixel-4 (18-mic) + GTX 1080 Ti research playbook and laptop-to-desktop coordination contract (Calibration Wand, VLBI sync, reverse holography, MINT/CLEAN, per-room neural acoustic fields, covariance upsampling, passive tomography, Pascal FP32 CUDA compiler, Uni-ArrayDPS/Flow Matching polish, and physical multipliers; script guidance and lip reading deferred).
* [`rpi_node/`](file:///home/antigravity/salamanders/bettermic/rpi_node/README.md) — Zero-external-dependency Raspberry Pi remote USB webcam node daemon and desktop CLI ([`rpi_node_agent.py`](file:///home/antigravity/salamanders/bettermic/rpi_node/rpi_node_agent.py), port `47822`, wrapping `record_session` with scheduled starts, clean `SIGINT` stops, lossless FLAC compression, and chunked SHA-256 auto-upload to desktop `dropbox_server.py` port `47821`) plus one-command Pi bring-up and systemd installer ([`setup_rpi.sh`](file:///home/antigravity/salamanders/bettermic/rpi_node/setup_rpi.sh)).

### Decision Log
* **2026-11-29:** Completed deep research on acoustics, stereo vision, Pi 3B constraints, and theater PA limits.
* **2026-11-29:** Tested RPi 3B + 2× C925e via [`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py). Locked in `MJPG 640×360` (or `1280×720`), two-step `v4l2-ctl` lock, and `32 kHz` native capture. Left all audio separation and vision calibration choices uncommitted pending bench directionality tests.
* **2026-11-29:** Created global Simplified Technical English rule at `~/.gemini/config/GEMINI.md` and updated [`PROJECT_STATE.md`](file:///home/benjamin/bettermic/PROJECT_STATE.md) to match.
* **2026-11-29:** Ran arms-reach TV bench benchmark via [`tv_bench_test.py`](file:///home/benjamin/bettermic/tv_bench_test.py). Measured real pro/con data across linear and masked methods (including high-frequency coherence drop and static `FL`/`FR` gain stability). Kept algorithm choice uncommitted pending band-tied mask test and single-talker check.
* **2026-11-29:** Recorded 20 s reusable clip (`20261129_191807_tv_show`) and ran 8-method offline evaluation via [`offline_eval.py`](file:///home/benjamin/bettermic/offline_eval.py). Drift-immune `B2a` fixed high-frequency muffling (`0.02×` real time); drift-immune competitive angle-ratio mask `B6` jumped to `+7.0 dB` (`30°`) and `+9.6 dB` (`45°`) SIR in semi-synthetic overlap; 4-mic coherent MVDR (`B4`) degraded overlap SIR (`-0.6 / -2.1 dB`). Still waiting for a real two-person clip before locking in an algorithm.
* **2026-11-29:** Built and tested C++17 [`audio_core`](file:///home/benjamin/bettermic/audio_core.cpp) (`256`-pt / `4 ms` hop, UDP `:5005`) + [`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py). Measured `171–228 µs` per `4 ms` hop (`4.3–5.7%` of 1 core), `0` ALSA Xruns live, and `+10.4 dB` offline `30°` rejection (`b2a`). Committed the decoupled C++ core + UDP angle architecture in Section 1 while keeping steering math swappable live.
* **2026-11-30:** Prepared repo for transfer to a new machine: made [`Makefile`](file:///home/benjamin/bettermic/Makefile) architecture-portable, copied research report into [`RESEARCH_REPORT.md`](file:///home/benjamin/bettermic/RESEARCH_REPORT.md), and added Section 7 Handoff Guide.
* **2026-11-30:** Moved to **Raspberry Pi 4B Rev 1.4** (`7.6 GiB` RAM, Debian 13 `aarch64`), removed hardcoded ALSA/V4L2 device numbers via [`devices.py`](file:///home/benjamin/bettermic/devices.py) and `audio_core --cam1 auto`, inspected C925e `1.0 ms` USB audio packet interval, and committed the `<25 ms` pure-math C++ architecture (`SCHED_FIFO` Core 3, `2 × 64` ALSA buffers, `512/64` asymmetric WOLA STFT, per-cam calibrated GSC + triangulated 2D Target-to-Null Wiener post-filter) in Section 1.
* **2026-11-30:** Inspected `snd_usb_audio` (`lowlatency=Y`), C925e `amixer` registers (`Mic Capture Volume` `0–15` = `+20..+50 dB`, hot `+42 dB` default), `uvcvideo` (`CLOCK_MONOTONIC`, `nodrop=1`, `exposure_dynamic_framerate=1`), and native 16:9 `160×90 YUYV @ 5 fps` (`0.14 MB/s`). Updated Section 1 to lock hardware mic gain and run `160×90 YUYV @ 5 fps` so video stays out of audio's way.
* **2026-11-30:** Recorded 60 s real flashlight walk via [`record_session.cpp`](file:///home/benjamin/bettermic/record_session.cpp) and ran 15-method held-out evaluation. Discovered C925e `<1.1 kHz` bass-coupling vs **`1–4 kHz` sweet spot** (`r = +0.96/+0.97`, `3.5°` audio-video error). Upgraded [`audio_core.cpp`](file:///home/benjamin/bettermic/audio_core.cpp) to `512/64/128` asymmetric WOLA (`4 ms` delay, `91 µs/2 ms` hop) + `1–4 kHz` `srp` gate: measured **`+18.8 / +23.8 dB`** walk-in/out swing, **`~24°`** cone width, **`+21.3 dB`** flashlight tracking gain, **`+4.9–5.3 dB`** simultaneous 2-person overlap SIR, and total immunity to `-20.8 ppm` USB clock drift (up to 80 min). Parked pure linear GSC and cross-cam clock-drift resampling for C925es.
* **2026-11-30:** Tested Option 3 neural separation on the held-out 60 s overlap via [`neural_sep_eval.py`](file:///home/benjamin/bettermic/neural_sep_eval.py), [`train_spatial_tse.py`](file:///home/benjamin/bettermic/train_spatial_tse.py), and [`test_neural_two_voices.py`](file:///home/benjamin/bettermic/test_neural_two_voices.py). `MossFormer2` (228 MB ONNX) + dual-cam flashlight auto-picker doubled simultaneous overlap separation to **`+10 dB` SIR (`+5 dB` SI-SDR)** at `26×` slower than real time on Pi 4B CPU (offline or GPU/laptop offload). Faster models (`ConvTasNet`, custom 187 KB `SpatialTSE`) ran near/faster than real time on Pi 4B but only hit `+1–2 dB` on simultaneous overlap.
* **2026-12-01:** Built rehearsal-calibrated per-frequency Stokes/Bloch-GLRT fast-math modes (`bloch`, `bloch_sep`) in [`bloch_glrt_eval.py`](file:///home/benjamin/bettermic/bloch_glrt_eval.py) and [`audio_core.cpp`](file:///home/benjamin/bettermic/audio_core.cpp) (`~156 µs` per `2 ms` hop = `7.8%` of 1 core, `4 ms` delay, calibrated strictly on `0–30 s`). On held-out `30–60 s`, dynamic flashlight tracking rose from `+21.3` to **`+24.0 dB`**, fixed-cone rejection rose to **`+22.0 dB` (Left)** and **`+26.7 dB` (Right)**, and non-stop syllable-on-syllable overlap jumped from `+1.2` to **`+6.6 dB`**, while overall held-out 5 s overlap stayed near **`~5 dB` average SIR** (`+6.0 dB` Left / `+3.6 dB` Right) due to the `~0.6 m` camera baseline on this take.
* **2026-12-03:** Designed closed-loop `demo4m` capture protocol and set up cloud VM environment (`/home/antigravity/env-setup.sh`). Upgraded [`record_session.cpp`](file:///home/benjamin/bettermic/record_session.cpp) with `640×360 MJPG @ 10 fps`, `--preset demo4m` (245 s guided silent terminal cues logged to `meta.json`), `--preflight`, and `zoom_absolute=100` lock. Added [`session_io.py`](file:///home/benjamin/bettermic/session_io.py) (MJPG/YUYV loader, `160×90 @ 5 fps` runtime downsampler, start+end clap phone alignment), [`preflight.py`](file:///home/benjamin/bettermic/preflight.py) (headless SSH framing/exposure/headroom check), and [`pack_session.py`](file:///home/benjamin/bettermic/pack_session.py) (lossless FLAC + `.tar` packer for private Google Drive transfer).
* **2026-12-08:** Generalized [`devices.py`](file:///home/benjamin/bettermic/devices.py), [`record_session.cpp`](file:///home/benjamin/bettermic/record_session.cpp), [`audio_core.cpp`](file:///home/benjamin/bettermic/audio_core.cpp), [`session_io.py`](file:///home/benjamin/bettermic/session_io.py), [`preflight.py`](file:///home/benjamin/bettermic/preflight.py), [`pack_session.py`](file:///home/benjamin/bettermic/pack_session.py), and [`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py) from 2 stereo cameras to N cameras with unknown mic counts (`0, 1, 2, or M`), heterogeneous sample rates, optional audio-only capture (`--max-video`), `stream0` probing, mono/ILD fallback, `BCAL` v1+v2 loading, click-free primary crossfading, and duplicated-mono/mixed-resolution preflight diagnostics.
* **2026-12-10:** Locked V1 theater mission to **post-show offline recording** (parking live auditorium PA for V1), created companion Google Doc (`13U5SRoVzhITHVuG6UM5pdfK26i7-DIFzpUURGumo2kk`) with Tab 1 (DIY Hardware & Shopping Lists) and Tab 2 (Pixel 4 Minimal Recorder Spec), rejected over-engineered live phone meshes / mid-show ultrasonic chirps / auto camera peeking in favor of a dead-simple Airplane-Mode recorder + offline laptop processing.
* **2026-12-11:** Built and verified zero-dependency Kotlin Android project in `android_recorder/` for the user's box of 20 **LineageOS Pixel 4** phones (zero AndroidX, zero Compose/Material, zero Play Services, `JobScheduler` Wi-Fi upload to `tools/dropbox_server.py` or Firebase Storage + Firestore REST, pure-Kotlin RFC 9639 lossless 24-bit FLAC encoder verified bit-for-bit with `/usr/bin/flac -t` / `-d`, true hardware screen-off during capture, and `tools/deploy_fleet.sh` battery lockdown; 5/5 JUnit tests passing, 2.4 MB debug APK).

---

## 7. Handoff, Guardrails, and Resume Guide

Read this section first when starting a new chat or moving to another machine.

### 7.1 User Communication Rules and Guardrails (CRITICAL — Do Not Regress)
* **NO backticks in chat replies to the user:** Do **not** put backtick formatting in chat messages — the user finds backtick-heavy text hard to read. Write plain words instead.
* **NO false precision in chat replies:** Round numbers cleanly when talking to the user (for example, say "about 24 dB" or "8% of one core" or "5 dB", never "23.984 dB"). Keep exact multi-decimal measurements inside [`PROJECT_STATE.md`](file:///home/benjamin/bettermic/PROJECT_STATE.md) and JSON summaries.
* **Keep chat replies very short and plain:** State only the basics in plain English. Avoid walls of text, and **do not** tack unsolicited next-step menus onto the end of replies.
* **Simplified Technical English:** Use short, direct sentences in active voice. Never use vague words like `empirical` or `empirically` — state exact evidence (`measured`, `tested`, `observed`, or `calculated`/`estimated`).
* **Anti-Inertia & Test Before Assuming Failure:** Only Section 1 is committed. Do **not** assume something is impossible or slow just because literature or an earlier experiment struggled — test clean fast math directly on the real recordings first.
* **Privacy:** Never open live microphones or cameras without asking the user first.

### 7.2 Setup, Build, and Offline Verification Commands
1. **System packages (Debian 13 / Raspberry Pi OS / Ubuntu):**
   ```bash
   sudo apt-get update && sudo apt-get install -y \
     g++ make libasound2-dev alsa-utils v4l-utils usbutils ffmpeg \
     python3 python3-numpy python3-scipy python3-opencv python3-matplotlib python3-venv
   sudo usermod -aG audio,video "$USER"   # only if audio/video permissions fail
   ```
2. **Build both C++17 binaries (`audio_core` and `record_session`):**
   ```bash
   make clean && make
   ```
3. **Inspect auto-detected USB webcams and ALSA devices (no hardcoded IDs anywhere):**
   ```bash
   ./audio_core --list-devices && python3 devices.py
   ```
4. **Verify offline C++ DSP in <3 seconds (no live mics opened):**
   ```bash
   # Calibration-free 1-4 kHz SRP-PHAT gate (~91 us / 2 ms hop = 4.5% of 1 core):
   ./audio_core \
     --in-cam1 recordings/20261130_151739_flashlight_walk_60s/cam1.wav \
     --in-cam2 recordings/20261130_151739_flashlight_walk_60s/cam2.wav \
     --mode srp --d-eff 0.0846 0.0703 --cal-offset-us 21.1 -1.9 \
     --cal-gain-db -4.67 -2.33 --srp-ref 0.273 0.453 --deg1 -18.2 --deg2 -21.7

   # Rehearsal-calibrated Stokes/Bloch-GLRT mode (~156 us / 2 ms hop = 7.8% of 1 core):
   ./audio_core \
     --in-cam1 recordings/20261130_151739_flashlight_walk_60s/cam1.wav \
     --in-cam2 recordings/20261130_151739_flashlight_walk_60s/cam2.wav \
     --mode bloch \
     --cal-file recordings/20261130_151739_flashlight_walk_60s/bloch_cal_0_30s.bin \
     --deg1 -18.2 --deg2 -21.7
   ```
5. **Record a synchronized raw dual-camera audio + `160×90 @ 5 fps` video session *(ask user first)*:**
   ```bash
   ./record_session --duration 60 --mic-vol 9 --exposure 80 --gain 32 --label my_take
   ```
6. **Optional neural benchmark environment (`.venv/` + `models/`, gitignored):**
   ```bash
   python3 -m venv --system-site-packages .venv
   .venv/bin/pip install onnxruntime torch onnx huggingface_hub
   .venv/bin/python neural_sep_eval.py
   ```
   *(Note: `.gitignore` excludes `recordings/`, `models/`, and `.venv/`. Copy `recordings/` via `rsync`/`scp` if moving machines.)*

### 7.3 Hardware & Acoustic Facts That Travel With the Two C925e Webcams
* **Acoustic sweet spot vs. bass dead zone:** Below `~1.1 kHz`, C925e internal bass-coupling shrinks effective capsule spacing to `1–2 cm` (useless for phase steering). Between **`1000–4000 Hz`**, both cameras give clean linear phase (`d_eff = 8.46 cm` on Cam 1 `3DB6DFDF`, `7.03 cm` on Cam 2 `DFB6DFDF`, `3.5°` median error vs video) and a **`~24°` (`±12°`) `-3 dB` cone** (`-23 to -28 dB` rejection beyond `35°`) in `srp` and `bloch` modes.
* **Preamp & gain mismatch:** `amixer` exposes one ganged `Mic Capture Volume` (`0–15` = `+20..+50 dB`, hot `+42 dB` default `11`). Locking both cameras to step `9` (`+38 dB`) prevents clipping and preserves inter-camera `ILD`. Static `FL`/`FR` imbalance (`-4.7 dB` Cam 1, `-2.3 dB` Cam 2) does not pump dynamically.
* **USB packets & clock drift:** Audio packets arrive every **`1.0 ms`** (`lowlatency=Y`). Clocks drift by `~-20.8 ppm` (`1.0 ms` USB frame snap every ~48 s), which breaks cross-cam coherent MVDR (`0.15` room coherence anyway) but has **zero effect** (`0.0 dB` loss up to `100 ms` / `80 min`) on `srp`, `bloch`, and `bloch_sep`.
* **Low-impact video lock:** Native 16:9 `160×90 YUYV @ 5 fps` preserves the full `70.42°` hFOV (`640×480` crops `1.333×`), uses `0.14 MB/s` (`<0.5%` USB 2.0 bandwidth, zero JPEG decode), and requires two sequential `v4l2-ctl` calls (`focus_automatic_continuous=0`, `auto_exposure=1`, `exposure_dynamic_framerate=0` first; then `focus_absolute=0`, `exposure_time_absolute=80`, `gain=32`, `zoom_absolute=100`).

### 7.4 `audio_core.cpp` Technical Reference & Current Physical Limits
* **Sign convention:** Matches `gcc_phat(FL, FR)` — positive delay `tau > 0` (`+deg`) means `FR` leads `FL`, so `angle(FR * conj(FL)) = +2*pi*f*tau`.
* **STFT & latency:** `512`-pt (`16 ms`) asymmetric causal analysis window, `64`-pt (`2 ms`) hop, `128`-pt (`4 ms`) synthesis taper = **`4.0 ms` algorithmic delay** (`~10–14 ms` live end-to-end with `--periods 2`).
* **Modes & `--cal-file`:**
  * `srp` (default): Calibration-free `1–4 kHz` Dual-Cam SRP-PHAT competitive gate (`91 µs / 2 ms`).
  * `bloch` / `bloch_sep`: Loads `BCAL` v1 binary (`750,504` bytes from `bloch_glrt_eval.py`, `257` bins × `61` grid angles × 3D Stokes weights + diffuse debiasing) across `200–4200 Hz` (`156 µs / 2 ms`). `bloch` balances smooth tracking (`+24 dB`) and natural tone; `bloch_sep` sharpens per-bin masking (`beta=2.45`, `floor=0.015`) for harder overlap rejection.
  * `b2a` / `b6` / `bypass`: Retained for A/B regression comparisons and `-240 dB` COLA verification.
* **UDP control (`127.0.0.1:5005`):** `DEG <d1> [d2]`, `MODE <srp|bloch|bloch_sep|b2a|b6|bypass>`, `FLOOR <f>`, `CAL <g1_db> <g2_db> <o1_us> <o2_us>`, `STATUS` (client: [`send_angle.py`](file:///home/benjamin/bettermic/send_angle.py)).
* **Remaining physical limits on the `20261130` recording (why 5 s same-voice overlap averaged `~5 dB` SIR):**
  1. Both cameras sat only `~0.6 m` apart on the desk (`Δθ` nearly parallel, almost zero inverse-square `ILD` between cameras).
  2. The overlap benchmark mixed two copies of the **exact same speaker's voice** (identical pitch and formants in the same harmonics).
  3. `audio_core.cpp` currently renders audio from the cleaner primary camera (`Cam 2` when present) rather than dynamically blending/switching toward whichever camera is physically closer to the lit speaker via calibrated `ILD`.

### 7.5 Next Planned Experiment (Guided 4-Minute Closed-Loop `demo4m` Recording)
1. **Room & camera setup:** Place the Pi 4B in the middle and the two C925es **`2–3 m` apart**, toed slightly inward toward a wall `2.5–4 m` away. Dim room lighting; use a bright light source held/aimed clearly so the spot is unmistakable. Two speakers + one operator.
2. **Pull, build, and run headless SSH preflight on the Pi 4B:**
   ```bash
   git pull && make
   python3 preflight.py --exposure 80 --cam-gain 32 --mic-vol 9
   ```
   Inspect `recordings/preflight_latest/preflight_boosted.jpg` (framing) and `preflight_raw.jpg` (light contrast) and confirm `STATUS: PASS` (zero Xruns, zero clipping, `maxY >= 140`, `avgY < 90`).
3. **Start close-mic voice memos on both speakers' phones**, then run the guided 4-minute take (`245 s`, `640×360 MJPG @ 10 fps`, silent terminal cues):
   ```bash
   ./record_session --preset demo4m --exposure 80 --cam-gain 32 --mic-vol 9
   ```
   Follow the silent cues: quiet room (`0–8 s`), 2 start sync claps (`8–15 s`), 1-person 2D room walk (`15–75 s`), Speaker A solo left/right (`75–100 s`), Speaker B solo left/right (`100–125 s`), stationary overlap (`125–165 s`), close overlap (`165–195 s`), moving/crossing overlap (`195–235 s`), and 2 end sync claps (`235–245 s`).
4. **Bundle with lossless FLAC + phone memos and upload privately to Google Drive:**
   ```bash
   python3 pack_session.py pack recordings/<stamp>_demo4m --phone-a phone_a.m4a --phone-b phone_b.m4a
   ```
5. **Closed-loop evaluation (strict blind hold-out on `125–235 s`, trained only on `15–125 s`):** Align phones via start/end claps (`session_io.py`), downsample video to `160×90 @ 5 fps` for runtime simulation, optimize `<20 ms` C++ `bloch` + wide-baseline `ILD` camera blending + optional voice templates, build live V4L2-to-UDP tracker, and generate annotated MP4/WAV demos.

### 7.6 Pixel 4 LineageOS 24.0 Minimal Recorder Handoff (`android_recorder/` & `pixel4_lineageos_24/`)
* **What is built and verified on `main`:** Zero-runtime-dependency Kotlin APK in `android_recorder/` (zero AndroidX / Compose / Material / WorkManager / GApps — runs cleanly on de-Googled LineageOS / Android 15+), with **3-channel** 48 kHz 24-bit `UNPROCESSED` raw capture (Top + Back + Bottom mics, falling back cleanly to 2-channel stereo), multi-channel lossless RFC 9639 FLAC (`FlacEncoder.kt`, `17/17` JUnit tests passing), zero-gap 30-minute audio/video chunking (`audio_000.wav`/`flac`, `video_000.mp4`), low-power `SessionSensorLogger.kt` (startup gravity + compass heading, ambient light cues, bump/tilt detection to `sensors.csv` + `meta.json`), resumable `HEAD`-checked uploads (`UploadProgressStore.kt`), zero-config LAN auto-discovery (`LanDropboxDiscovery.kt`, port `47821`), true hardware screen-off during capture, and bulk Pixel 4 provisioning in `pixel4_lineageos_24/provision_pixel4s.sh`.
* **Build, deploy, and receive commands:**
  ```bash
  cd android_recorder
  ./gradlew testDebugUnitTest assembleDebug
  ./tools/deploy_fleet.sh --dedicated app/build/outputs/apk/debug/app-debug.apk
  python3 tools/dropbox_server.py --out ./uploads   # dashboard at http://localhost:47821/
  ```
* **4 Fast Bench Checks Before Prepping All 20 Phones:**
  1. **LineageOS Mic Routing — PASSED (with key finding):** Live finger-scratch test + Pixel 4 vendor calibration XML confirmed 2-channel `UNPROCESSED` stereo maps to **Bottom + Back camera-bump** (~14 cm apart, matched flat sensitivity; Top edge pinhole is ~9–10 dB quieter). Enabled and verified **3-channel** `UNPROCESSED` capture (`0x7` index mask — all 3 mics live and independent). Mount audio-only phones screen-toward-wall so both primary mics (Bottom + Back) face openly into the theater; mount front-video phones with Velcro on the lower half so the Back mic is unobstructed.
  2. **LineageOS Screen-Off Front Camera Test — PASSED:** Screen-off front-wide 4 fps `Camera2` capture verified over ~2.5 min on LineageOS with zero dropped frames (`FLAG_KEEP_SCREEN_ON` not needed) and clean preview-to-recording handoff.
  3. **90-Minute Airplane-Mode Clock Curvature Test (Unattended):** Record 90 min of room audio on 2 phones in Airplane Mode with start, mid-run, and end claps at a fixed marked spot (spanning multiple 30-min chunks); verify zero-gap chunk stitching AND measure midpoint thermal crystal drift off linear rate in microseconds.
  4. **2-Hour Battery, `-2 EV` Spotlight & Zero-Config LAN Upload Test:** Record 2 hours aimed at a bright lamp in a dark room, confirm `<50%` battery drop and non-blown spotlight detail, then turn Airplane Mode off and verify both phones auto-discover `tools/dropbox_server.py` on port `47821` and upload cleanly.
* **Notes for Future Agent (Desktop CLI):**
  * Hold a firm engineering line — push back honestly against scope creep instead of validating contradictory pivots, and obey Section 7.1 communication rules strictly (no backticks, no unescaped `$`, short plain English, rounded numbers, no unsolicited next-step menus).
  * Keep `android_recorder/` strictly zero-runtime-dependency (no AndroidX, Compose, Material, WorkManager, or GApps) for de-Googled LineageOS.
  * Do **not** write the offline desktop fusion script (`swarm_process.py`) speculatively before Checks 3–4 produce real multi-phone captures on this desktop; build and tune `swarm_process.py` directly against those real files (stitching sequential `audio_000`/`audio_001` chunks, handling 3-channel WAV/FLAC + confirmed Bottom/Back/Top mic mapping from Check 1, using `sensors.csv`/`meta.json` orientation + light cues, and using Check 3 to measure actual 90-minute thermal crystal curvature — phones do NOT lock their 48 kHz audio crystal to GPS).



