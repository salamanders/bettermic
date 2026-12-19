# Spotlight-Guided Beamforming Microphone: Feasibility, Home Proof-of-Concept, and School Theater Design

**Top-Line Summary:** You can pass the home flashlight test on your current Raspberry Pi 3 Model B and two Logitech C925e webcams by locking manual camera exposure, running empirical pre-test audio-visual calibration, and combining regularized per-webcam beamforming with vision-guided spatial time-frequency (T-F) masking that stays immune to USB clock drift. Scaling to a real school theater requires moving to an overhead-mounted, single-clock 16–32 microphone wide-aperture array (1.2–2.0 m), where physics supports recording, livestreaming, assistive listening, and modest spoken-word voice lift (+4 to +8 dB), but cannot replace close headsets for high-SPL musical theater.

---

## 1. Local Hardware Audit (Measured Directly on Your Raspberry Pi)

Direct inspection of the attached system establishes hard constraints that govern every software and algorithm choice for the home prototype:

| Subsystem | Measured Hardware / OS State | Engineering Impact |
| :--- | :--- | :--- |
| **Compute & RAM** | Raspberry Pi 3 Model B Rev 1.2 — 4× ARM Cortex-A53 @ 1.2 GHz (`aarch64`), Debian kernel `6.12.109+rpt-rpi-v8`, **906 MiB RAM** (575 MiB available) | Real-time C/C++ or lean NumPy STFT DSP + OpenCV threshold/centroid tracking fits comfortably (<50% CPU). PyTorch, YOLOv8n, and DeepFilterNet will OOM or miss real-time deadlines. |
| **USB Bus & IRQs** | Single shared `480M` USB 2.0 root hub (`dwc_otg` + `SMSC9514`); both C925e cameras enumerate **480M high-speed** on video (`uvcvideo`) and audio (`snd-usb-audio`); Ethernet (`smsc95xx`) idle (`0` IRQs) | High-speed audio avoids USB full-speed split-transaction stalls, but uncompressed `YUYV` video on two cameras will still hit `ENOSPC`. Must stream hardware-compressed `MJPG` at low fps. `dwc_otg_sim-fiq` runs simulated 8 kHz USB IRQs (~15–20% of one core). |
| **Webcams (×2)** | Two Logitech Webcam C925e (`046d:085b`), `1.83 m` cables, 1/4"-20 tripod mounts ([Logitech C925e Datasheet](https://www.logitech.com/content/dam/logitech/en/video-collaboration/pdf/c925e-datasheet.pdf)) | 78° dFOV / **70.42° hFOV** / 43.30° vFOV at 16:9 ([Logitech Sync Hub](https://hub.sync.logitech.com/c925e)). Full `v4l2` manual exposure, gain, focus, and zoom controls available. |
| **Webcam Audio (×2)** | `/proc/asound/card{1,2}/stream0`: **2 channels (`FL, FR`)**, `S16_LE`, **16 / 24 / 32 kHz** (no 48 kHz), **`ASYNC` USB endpoints**; shared mono gain (`Mic Capture Volume` 0–15, 20–50 dB) | Up to 4 mic channels total, but **each webcam uses its own independent crystal clock**. Note 32 kHz max native rate (any 48 kHz post-filter such as RNNoise requires resampling). |
| **Audio Output & Software** | Onboard 3.5 mm `bcm2835 Headphones` (`card 0`) and `vc4-hdmi` (`card 3`); Python 3.11.2 with `numpy`, `scipy`, `cv2`, plus `gcc`/`g++` and `arecord` pre-installed | Keeping playback on the 3.5 mm jack or HDMI avoids adding a third isochronous USB audio stream to the shared hub. |

> [!WARNING]
> **Mandatory 5-Minute Hardware Gate Before Coding:** Logitech publishes that the C925e contains *"dual omni-directional mics, optimized to capture audio clearly from up to one meter away"* inside a `126 mm` chassis (estimated ~70–90 mm spacing), but does **not** publish exact capsule spacing or confirm whether Linux `FL`/`FR` channels carry raw uncoupled stereo versus firmware-processed/summed audio ([Logitech C925e Datasheet](https://www.logitech.com/content/dam/logitech/en/video-collaboration/pdf/c925e-datasheet.pdf)). Before building the beamformer, record a test chirp at 90° left, 0° center, and 90° right via `arecord` and verify non-zero Inter-channel Time Difference ($\tau_{\max} \approx 200\text{–}260\ \mu\text{s}$), clean inter-channel phase slope, and absence of destructive AGC pumping.

---

## 2. Core Physics Constraints: Why Naive Beamforming Fails

Three physical laws dictate the design for both the home test and the school theater device.

### 2.1 Asynchronous USB Clock Drift Destroys Cross-Webcam Phase Coherence
Two independent USB microphones exhibit both an arbitrary startup **Sampling Time Offset (STO)** (milliseconds: $1\text{ ms} = 34.3\text{ cm}$ acoustic error) and a **Sampling Rate Offset (SRO)** of typically **$\pm 20\text{ to }\pm 100\text{ ppm}$** (consumer devices span $-500$ to $+400\text{ ppm}$ and drift by several ppm during thermal warm-up; [Gburrek et al., ICASSP 2022](https://arxiv.org/abs/2110.12820)).

Phase error accumulates as $\Delta\phi(f, t) = 2\pi f\,\varepsilon\,t$:

| Relative SRO ($\varepsilon$) | Time Drift | Sample Drift (@32 kHz) | Time to 90° (−3 dB loss) @ 1 kHz / 3 kHz | Time to 180° (full null!) @ 1 kHz / 3 kHz |
| ---: | ---: | ---: | ---: | ---: |
| **10 ppm** | 10 µs/s | 0.32 samp/s | 25.0 s / 8.33 s | 50.0 s / 16.67 s |
| **50 ppm** | 50 µs/s | 1.60 samp/s | **5.00 s / 1.67 s** | **10.00 s / 3.33 s** |
| **100 ppm** | 100 µs/s | 3.20 samp/s | **2.50 s / 0.83 s** | **5.00 s / 1.67 s** |

In a 4-channel MVDR benchmark ($RT_{60}=200\text{ ms}$), [Schmalenstroeer & Haeb-Umbach (ITG 2018)](https://groups.uni-paderborn.de/nt/pubs/2018/ITG_2018_Schmalenstroeer_Paper.pdf) showed that at **$\pm 50\text{ ppm}$**, time-averaged spatial covariance collapses to zero in **~4 seconds** at 5 kHz, cutting MVDR SNR gain from **8.92 dB** down to **3.69 dB** (−5.23 dB loss). Linux audio bridges such as [`zita-a2j`](https://manpages.ubuntu.com/manpages/noble/man1/zita-a2j.1.html) (rate-stable only to *"a few parts per million"*) and [PipeWire adaptive resampling](https://docs.pipewire.org/page_man_pipewire-props_7.html) prevent buffer Xruns, **not** sub-sample (<20 µs) cross-device phase alignment.

### 2.2 Aperture vs. Wavelength and the "2-Meter Bubble" Depth Limit
At $c = 343\text{ m/s}$, speech spans $\lambda = 1.14\text{ m}$ (300 Hz) to $8.6\text{ cm}$ (4 kHz). A 2-meter bubble subtends $\Delta\theta = 2\arctan(1/R)$: **28.1°** at 4 m (home room), **11.4°** at 10 m (theater), and **7.6°** at 15 m.

* **Aperture limit ($\text{HPBW} \approx 0.886\lambda/L$):**
  * **Single C925e (~0.08 m):** Omnidirectional at 500 Hz and 1 kHz; **143.5°** at 2 kHz; **56.7°** at 4 kHz. For two people 2 m apart at 4 m (28° separation), 2-mic Delay-and-Sum (DAS) rejects the off-spotlight speaker by only **0.1 dB** at 500 Hz, **0.6 dB** at 1 kHz, **2.4 dB** at 2 kHz, and **6.3 dB** at 3 kHz.
  * **2-mic LCMV null steering** cancels an anechoic interferer at 28°, but amplifies sensor noise and diffuse reverb severely at low frequencies (**White Noise Gain = −16.5 dB** at 300 Hz, **−12.1 dB** at 500 Hz, **−6.2 dB** at 1 kHz).
  * **To match a 2 m bubble linearly at 10 m (11.4°):** Requires **$L = 1.52\text{ m}$** at 1 kHz (**$0.76\text{ m}$** at 2 kHz), with inner mic spacing $d \le 42\text{ mm}$ to avoid grating lobes below 4.08 kHz.
* **No single front-of-house (FOH) array creates a depth-bounded 2 m bubble:** Near-field axial depth of field is $\Delta R \approx 7\lambda(R/L)^2$. Even a huge **2.0 m** FOH array at $R = 10\text{ m}$ has **$\Delta R = 60\text{ m}$** at 1 kHz (**20 m** at 3 kHz). A single FOH array creates a long 2D angular cone, **not** a 3D bubble.
* **Spatial T-F masking breaks the linear aperture limit:** Because speech is sparse in time and frequency, non-linear spatial T-F masking (IPD/phase-error or GCC-PHAT soft masking) yields far higher speaker-to-speaker SIR than linear beamforming on 2–4 mics (aggregate literature for $RT_{60} \approx 300\text{–}500\text{ ms}$; [BTK20 Beamforming Docs](https://distantspeechrecognition.sourceforge.io/btk20_documentation/user_docs/beamforming.html), [McCowan EPFL](https://infoscience.epfl.ch/entities/publication/7e8521e9-d2c9-4d06-ac0c-5343562ce58b/files)):

| Algorithm Class | 2 Mics (SNR / SIR) | 4 Mics (SNR / SIR) | 8 Mics (SNR / SIR) | Key Trade-off |
| :--- | ---: | ---: | ---: | :--- |
| **Delay-and-Sum (DAS)** | ~2.5 / 3 dB | ~5.0 / 5.5 dB | ~7.5 / 8.5 dB | Robust, zero self-nulling, but poor interferer rejection on 2–4 mics. |
| **Regularized MVDR / LCMV** | ~3.5–4 / 8–9 dB | ~7–7.5 / 15–16 dB | ~10–11 / 22–23 dB | Strong nulls when $N > N_{\text{interf}}$, but unregularized MVDR self-nulls target speech on just 2°–5° steering error ([Vorobyov 2013](https://users.aalto.fi/~vorobys1/SP13.pdf)). |
| **Beamformer + McCowan Post-Filter** | ~8 / 7 dB | ~11 / 10 dB | ~14 / 13 dB | Models diffuse coherence $\text{sinc}(2\pi fd/c)$; adds +3–5 dB diffuse SNR. |
| **Vision-Guided Spatial T-F Mask (IPD / GCC-PHAT)** | **10–15 / 12–18 dB** | **14–20 / 18–25 dB** | **18–25 / 22–30 dB** | **Highest leverage for 2–4 mic PoC.** Requires soft masking + spectral smoothing to prevent musical noise. |

### 2.3 School Theater Live PA Physics: Critical Distance & Gain Before Feedback
In a typical school auditorium or gymnasium ($V \approx 800\text{–}2100\text{ m}^3$, $RT_{60} \approx 1.0\text{–}2.0\text{ s}$), Sabine's critical distance $D_c = 0.057\sqrt{QV/RT_{60}}$ for a human talker ($Q \approx 2$) is only **$2.1\text{–}3.0\text{ m}$**. Beyond $D_c$, diffuse room reverberation exceeds direct sound; an array with directivity factor $Q_m$ extends effective critical distance to $D_c\sqrt{Q_m}$ (3.2–4× $D_c$ for a large 1–2 m array with 10–12 dB DI).

Under Boner / Davis & Patronis free-field Gain Before Feedback equations ([*Sound System Engineering*](https://www.routledge.com/Sound-System-Engineering/Davis-Patronis-Brown/p/book/9780240818467)):
$$\text{PAG} = 20\log_{10}\!\left(\frac{D_0 D_1}{D_s D_2}\right) - 10\log_{10}(\text{NOM}) - 6\text{ dB}, \qquad \text{NAG} = 20\log_{10}\!\left(\frac{D_0}{\text{EAD}}\right)$$

* Moving a mic from a chest lavalier ($D_s = 0.2\text{ m}$) or earset ($0.05\text{ m}$) to a stage array at $D_s = 4\text{ m}$ forfeits **26 dB** or **38 dB** of Gain Before Feedback.
* In a worked auditorium example ($D_s = 4\text{ m}$, PA-to-mic $D_1 = 5\text{ m}$, PA-to-back-row $D_2 = 20\text{ m}$, $\text{EAD} = 3\text{ m}$, $\text{NOM} = 1$), omni $\text{PAG} = -4.1\text{ dB}$ against $\text{NAG} = +16.5\text{ dB}$ — a **20.6 dB deficit**. Combining directional mains (+6–10 dB) with a wide array (+8–12 dB mid/high DI) yields only modest spoken-word **voice lift (+4 to +8 dB)**, unless feeding **delayed rear/balcony fill speakers** (where large $D_1$ and small $D_2$ swing $20\log_{10}(D_1/D_2)$ by up to **+18 dB**).
* **Live PA Latency Ceiling:** Acoustic stage voice + PA sound cause comb filtering unless end-to-end latency stays **<10–15 ms** (hard ceiling ~20 ms; slapback echo hits above 35–50 ms). USB ALSA buffers + STFT + 10 ms neural post-filter typically total ~35–40 ms — fine for **recording, livestreaming, and closed-back headphone monitoring**, but too slow for live close-range PA without switching to I2S/TDM hardware I/O and 64–128 sample frames.

---

## 3. Recommended Home Proof-of-Concept Design (Your Current RPi 3B + 2× C925e)

### 3.1 Physical Geometry & Camera Configuration
* **Baseline $B = 1.5\text{ m}$** (cameras mounted on tripods/clamps facing the wall 3–5 m away, Pi 3B centered between them so both `1.83 m` USB cables reach without extensions).
* **Why $B = 1.5\text{ m}$ wins for BOTH vision and audio:**
  1. **Stereo Vision:** At 16:9 `640×360` ($f_x = 453.5\text{ px}$, retaining the full **70.42° hFOV** — avoid `640×480` which likely crops horizontally to 55.8°), 1 px disparity error yields **1.3 cm** depth accuracy at 3 m and **3.7 cm** at 5 m (at `1280×720`, **0.7–1.8 cm**). Parallel overlap is **2.73 m** at 3 m and **6.97 m** at 6 m.
  2. **Acoustic Diversity:** Camera Left sits closer to a left-side speaker and Camera Right sits closer to a right-side speaker (strong ILD + distinct azimuth angles $\theta_L \ne \theta_R$ for 3D mask intersection).
* **Lock V4L2 Controls Before Calibration & Test:** Disable autofocus (`focus_automatic_continuous=0`, fixed `focus_absolute` — autofocus causes focus breathing that invalidates stereo calibration), lock `zoom_absolute=100`, `white_balance_automatic=0`, `backlight_compensation=0`, and set manual `auto_exposure=1` + low fixed `exposure_time_absolute` / `gain` so ambient room light sits around $V \approx 15\text{–}40/255$ while a flashlight-lit face lands at $V \approx 160\text{–}220/255$ without clipping.
* **Stream MJPEG to Avoid `ENOSPC`:** Capture **`640×360` `MJPG` @ 10 fps** (~2–4 Mbps per camera vs. ~442 Mbps for 720p YUYV). If Linux `uvcvideo` still rejects dual streams due to descriptor over-allocation, reload with `UVC_QUIRK_FIX_BANDWIDTH` (`sudo modprobe -r uvcvideo && sudo modprobe uvcvideo quirks=0x80`). Keep audio playback on the 3.5 mm jack (`card 0`), never USB.

### 3.2 System Architecture: Drift-Immune Dual-Webcam Intersected Spatial Masking

Because the two C925e webcams do not share an audio sample clock, **do not run naive 4-channel cross-webcam coherent beamforming without SRO tracking**. Instead, run **coherent 2-channel processing inside each webcam** (zero internal drift) and **intersect their independent vision-guided T-F masks** across webcams (requiring only ~5–10 ms STFT frame alignment, which takes >100 seconds to drift at 50 ppm and stays locked indefinitely via simple sample-count buffer slip):

```mermaid
flowchart LR
    subgraph Vision["Vision Thread (~10 Hz, Core 3)"]
        CL["Cam L (MJPG 640x360)"] --> BG["Bg Subtract + Hysteresis Blob"]
        CR["Cam R (MJPG 640x360)"] --> BG
        BG --> MATCH["Epipolar Hungarian Match + Wall Depth Gate"]
        MATCH --> ROI["ROI Head/Mouth Refiner (Silhouette + YuNet)"]
        ROI --> KF["3D Kalman Filter (Deadband 5-10 cm)"]
    end

    subgraph AudioL["Cam L Stereo DSP (32 kHz, Internal Sync)"]
        AL["ALSA card 1 (FL, FR)"] --> STFTL["STFT (512 pt / 16 ms)"]
        STFTL --> BFL["Regularized 2-ch LCMV / DAS"]
        STFTL --> ML["IPD + Calibrated RTF Soft Mask M_L(k,l)"]
    end

    subgraph AudioR["Cam R Stereo DSP (32 kHz, Internal Sync)"]
        AR["ALSA card 2 (FL, FR)"] --> STFTR["STFT (512 pt / 16 ms)"]
        STFTR --> BFR["Regularized 2-ch LCMV / DAS"]
        STFTR --> MR["IPD + Calibrated RTF Soft Mask M_R(k,l)"]
    end

    KF -- "3D Target p(t) -> Look Angles + RTF Lookup" --> ML
    KF -- "3D Target p(t) -> Look Angles + RTF Lookup" --> MR
    KF -- "Select Closer / Higher-SNR Cam" --> MUX["SNR-Weighted Source Select"]

    BFL --> MUX
    BFR --> MUX
    ML --> FUSE["Intersect Mask: M_total = (M_L * M_R)^alpha * M_ILD"]
    MR --> FUSE
    MUX --> APPLY["Apply Smoothed Soft Mask + McCowan/Wiener Floor"]
    FUSE --> APPLY
    APPLY --> ISTFT["ISTFT -> 3.5mm Headphones / WAV Recording"]
```

**Why this architecture excels for the home big-room flashlight test:**
1. **Immune to USB Clock Drift:** Each webcam computes its IPD / calibrated-RTF soft mask $M_L(k,l), M_R(k,l) \in [g_{\min}, 1]$ strictly between its own clock-locked `FL`/`FR` capsules.
2. **True Acoustic 3D Triangulation via Mask Intersection:** Multiplying $M_L(k,l) \cdot M_R(k,l)$ intersects two spatial cones separated by $B = 1.5\text{ m}$ directly onto the 3D spotlight zone, while an optional calibrated **Inter-Webcam Level Difference (ILD) prior** $M_{\text{ILD}}(k,l)$ further rejects the person standing closer to the opposite camera.
3. **Protects Against Self-Nulling & Musical Noise:** Using calibrated RTF/DAS (or heavily diagonally loaded LCMV) avoids MVDR target self-nulling ([Vorobyov 2013](https://users.aalto.fi/~vorobys1/SP13.pdf)), while clamping the mask floor at $g_{\min} \approx 0.1\text{–}0.15$ (−16 to −20 dB) with temporal/frequency exponential smoothing suppresses the off-spotlight speaker dramatically without robotic artifacts.
4. **Optional Stage-2 Upgrade (Coherent 4-Mic Mode):** If you want even deeper low-frequency rejection (down to ~500 Hz) during the controlled home demo, add a 2-second pre-test chirp to measure STO + initial SRO and track ongoing drift with **DWACD** ([Gburrek et al., ICASSP 2022](https://arxiv.org/abs/2110.12820), 0.40–0.57 ppm RMSE) + STFT/Overlap-Save resampling before running a 4-channel regularized LCMV beamformer across all 4 mics.
5. **Fallback if C925e `FL`/`FR` Are Firmware-Summed Mono:** If the 5-minute hardware test shows zero ITD within each webcam, immediately switch to (a) DWACD-synchronized 2-mic wide-aperture (`1.5 m`) IPD + ILD T-F masking across the two webcams, or (b) add a **$55–$199 synchronized USB mic array** (Section 5) while keeping both C925e cameras for stereo spotlight vision.

### 3.3 Pre-Test Setup & Calibration Protocol (4 Steps, ~10 Minutes)
Exploit the fact that pre-test setup and calibration are allowed:

1. **Camera Intrinsics + Shared World Frame (`solvePnP`):** Calibrate each C925e once using a rigid flat **ChArUco** board (`cv2.aruco.CharucoDetector`) and freeze intrinsics. Place **5+ large printed ArUco markers** (20–30 cm) around the outer edges of the room/wall at tape-measured 3D coordinates and run `cv2.solvePnPRansac` per camera. Using 5+ outer-FOV markers cuts PnP error sharply ([Hinderer et al., 2025](https://arxiv.org/abs/2509.17345)) and directly supports inward toe-in.
2. **Ambient Baseline & Wall Plane Gate:** Record a 30-frame median empty-room frame $I_{\text{bg}}$ at locked manual exposure (eliminates fixed lamps and static specular reflections). Shine the flashlight at 3–4 points on the empty wall to record the 3D wall plane $Z_{\text{wall}}(u,v)$. At runtime, reject triangulated points within `0.25 m` of the wall plane and take the **foreground disparity mode** inside the spotlight ROI so flashlight spill on the wall behind the actor never pulls the 3D target off the person.
3. **Spotlight-to-Mouth Refinement:** Run fast `V_curr - V_bg` hysteresis blob detection + epipolar Hungarian matching every frame (~10 Hz, <15% of 1 core), estimate head height from the top of the foreground silhouette (`~15–18 cm` down), and optionally run **OpenCV YuNet (`cv2.FaceDetectorYN`)** or **BlazeFace** only inside the cropped `160×160` spotlight ROI (~5–8 Hz) to lock directly onto the mouth landmarks ([YuNet, NTU](https://dr.ntu.edu.sg/entities/publication/72763aa6-8b7a-4dca-acb9-8a9067a8fcfe)). Smooth with a 3D constant-velocity Kalman filter (5–10 cm deadband, 4-of-5 frame spawn hysteresis).
4. **Empirical Audio-Visual Calibration (Strongly Recommended over Tape Measure):** Following [Legg & Bradley (IEEE TIP 2013)](http://mathewlegg.com/wp-content/uploads/2020/04/LeggBradley2013_Calibration.pdf) (3 mm mean accuracy without needing air temperature or physical mic coordinates), hold a phone/Bluetooth speaker attached to an ArUco marker (or illuminated by the flashlight) at **8–12 grid positions** spanning the room—including the two speakers' standing zones—and play a **1.5 s exponential swept-sine chirp (200 Hz–8 kHz)** at each spot.
   * Fit effective mic coordinates, speed of sound, and fixed offsets via Levenberg-Marquardt for continuous interpolation.
   * Store windowed direct+early **empirical Relative Transfer Functions (RTFs)** $\hat{\mathbf{d}}(\mathbf{p}_k, \omega)$ at each grid point (interpolated in 3D space). This automatically absorbs **near-wall acoustic reflections** and **C925e chassis diffraction** that pure free-field geometry ignores.

### 3.4 Pi 3B Compute & Software Stack Budget
* **Core 0:** Linux + `dwc_otg_sim-fiq` USB IRQs (~15–20%).
* **Core 1:** C/C++ (or pre-allocated vectorized NumPy) 32 kHz dual-ALSA capture + 512-pt STFT + dual-webcam spatial mask & ISTFT (~10–25%).
* **Core 2:** Optional diffuse-noise post-filter — McCowan/Wiener spectral post-filter at 32 kHz (<5% CPU) or **RNNoise** (~15% of 1 core, RTF < 0.15, ~10 ms latency; requires 32→48 kHz resample; note RNNoise removes diffuse room noise, *not* competing voices). **Do not run DeepFilterNet** (RTF > 1.0 on Cortex-A53).
* **Core 3:** OpenCV `640×360` MJPEG capture @ 10 fps + background-subtracted spotlight tracker + sparse `cv2.triangulatePoints` + 3D Kalman filter (~15–20%).
* **Offline Prototyping vs. Real-Time Engine:** Use **`pyroomacoustics`** offline to simulate room acoustics and tune mask sharpness/floors; run the live Pi 3B demo in lean C/C++ (or pre-allocated Python + `alsaaudio`/`sounddevice` for initial validation/recording at 30–50 ms buffers). Note that **[ODAS](https://github.com/introlab/odas)** ([Grondin et al., *Frontiers in Robotics and AI* 2022](https://doi.org/10.3389/frobt.2022.854444)) runs headless at ~14% of 1 core on RPi 3B, but expects a single clock-synchronized ALSA array and reads static `.cfg` target vectors unless patched in C (`mod_sst.c`) for live socket steering.

---

## 4. Scaling to a Real School Theater Product

### 4.1 Mount Overhead, Not Front-of-House
A single front-of-house (FOH) array 10–15 m from the stage faces two insurmountable physics penalties: a 60 m axial depth-of-field (no true 2 m depth bubble) and severe Gain Before Feedback loss beyond critical distance.

**Architectural Solution:** Mount the array **overhead on the proscenium electric / lighting catwalk** looking downward onto the stage at **$4\text{–}6\text{ m}$ height**:
1. Cuts talker-to-mic distance $D_s$ in half (+6 dB direct sound and +6 dB GBF).
2. Maps stage floor coordinates $(X, Y)$ directly into angular coordinates $(\theta, \phi)$, turning a 2D angular beam into a **true 2-meter circular bubble on the stage floor**.
3. Keeps the array's back side facing upward away from audience noise and decouples it spatially from FOH PA speakers.

### 4.2 Realistic Theater Positioning (Where It Wins vs. Hard Limits)
* **High-Value Wins:**
  1. **Recording, Livestreaming, Archiving, and Assistive Listening / Hearing Loops:** Zero acoustic feedback loop and tolerant of 30–50 ms latency—enables crisp spotlight-tracked audio plus neural target-speaker extraction (modern 1.4M-parameter DOA-guided neural models deliver **+18.3 dB SI-SDRi** even with 6 overlapping speakers on compact arrays; [Jing et al., INTERSPEECH 2025](https://arxiv.org/abs/2507.20926); edge 2-stage AV-TSE runs at **1.46 ms/frame** on modern ARM; [Li et al., 2025](https://arxiv.org/abs/2505.22229)).
  2. **Replacing 4–8 Open Boundary / Hanging Choir Mics:** Replacing `NOM = 4–8` open mics (like [AKG/Crown PCC-160](https://www.akg.com/microphones/boundary-layer-microphones/PCC160.html) footlight mics) with **1 visually steered beam (`NOM = 1`)** recovers **+6 to +9 dB GBF** and eliminates walking-between-mics comb filtering.
  3. **Modest Spoken-Word "Voice Lift" (+4 to +8 dB):** Achievable for school plays/lectures when using a large synchronized overhead array + low-latency (<10 ms) I2S/TDM DSP, especially feeding **delayed rear/balcony fill speakers**.
  4. **Instant Multi-Spotlight Lock:** Unlike acoustic-only trackers that fail when audience noise or music is louder than a quiet actor, vision locks onto 1–4 spotlights instantaneously before the actor speaks.
* **Hard Physics Limit:** Cannot replace wireless earset/lavalier microphones for high-SPL musical theater over a live pit orchestra (26–38 dB PAG shortfall).

### 4.3 Hardware Upgrade Path (Prototype → Theater Device)

| Stage | Audio Hardware | Channels & Aperture | Clock Sync | Approx. Cost | Best Role & Max Range |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Phase 1 (Now)** | **2× Logitech C925e** + RPi 3B | 2×2 mics (~80 mm each, 1.5 m pair) | Internal per cam only (async between cams) | **$0** (owned) | Big-room home flashlight demo (3–5 m) via intersected spatial T-F masking. |
| **Phase 2A (Cheap Sync PoC)** | **[Seeed ReSpeaker XVF3800](https://www.seeedstudio.com/ReSpeaker-XVF3800-USB-Mic-Array-p-6488.html)** or **[miniDSP UMA-8 v2](https://www.minidsp.com/products/microphone-arrays/uma-8)** + 2× C925e (vision only) | 4–8 MEMS (70–90 mm dia) | Single XMOS hardware clock (USB UAC2) | **$55–$105** | Eliminates USB drift immediately; strong room PoC (3–5 m), but aperture too small for theater low-mids. |
| **Phase 2B (Best R&D Bridge)** | **[miniDSP UMA-16 v2](https://www.minidsp.com/images/documents/Product%20Brief-UMA16%20v2.pdf)** + RPi 5 + 2× C925e | **16× Knowles MEMS** (202×132 mm, 42 mm grid + center camera hole) | Single XMOS xCORE-200 (48 kHz / 24-bit ALSA) | **~$199** (array) | 5–8 m stock; **open 2-layer mic PCB schematics** allow spinning a custom 1.5 m wide-aperture 16-mic bar plugged into the same USB board. |
| **Phase 3 (Theater Product)** | **Custom 1.5–2.0 m Nested MEMS Bar** (XMOS/FPGA + I2S/TDM or AES67) + RPi 5 / Jetson Orin Nano | **16–32 MEMS** (42 mm inner spacing + 1.5–2.0 m total aperture) | Single master clock; sub-10 ms I2S/TDM audio path | **~$400–$800** BOM | True ~10°–15° beam down to 700 Hz, aliasing-free to 4.1 kHz, overhead truss mount (5–10 m). |
| **Commercial Benchmark** | **[Shure MXA920](https://www.shure.com/en-US/newsroom/shure-introduces-mxa920-the-new-standard-in-ceiling-array-microphones)** / **[Sennheiser TCC2](https://www.sennheiser.com/en-us/catalog/products/meeting-and-conference-systems/teamconnect-ceiling-2/teamconnect-ceiling-2-black-509161)** | 28 to >100 capsules (60×60 cm tile) | PoE + **Dante / AES67 (PTP)** | **$3,700–$5,200** / tile | Turnkey overhead coverage (~9×9 m from 3.5–5 m height); supports external camera-tracking API control. |

---

## 5. On-Device Hardware Verification Results ([`hw_test.py`](file:///home/benjamin/bettermic/hw_test.py))

All four hardware unknowns were empirically verified on your Raspberry Pi 3B + dual Logitech C925e setup using ambient room TV audio (no stage calibration yet):

| Verification Check | Measured Result | Engineering Impact |
| :--- | :--- | :--- |
| **1. C925e Stereo Independence & Coherence** | **PASS (True Stereo).** `FL != FR`; loud correlation `0.86–0.88`; coherence $|\gamma|^2 = \mathbf{0.89\text{–}0.93}$ (200–500 Hz) and `0.72–0.76` (500–1.5 kHz); rock-steady TV ITD **`+45.8 ± 3.9 µs`** (Cam 1) and **`-47.3 ± 3.6 µs`** (Cam 2) with clean opposite-sign linear phase slopes (`+4°→+97°` vs `+3°→-93°`). | Both webcams provide genuine phase-coherent internal stereo pairs usable for per-webcam beamforming and IPD spatial masking. Note a **2.0–5.7 dB** `FL`/`FR` RMS mismatch (capsule/housing shadowing), confirming that empirical per-channel RTF gain+phase calibration is required. |
| **2. Simultaneous Dual-C925e USB 2.0 Stress Test** | **PASS (0 Xruns, 0 Drops).** `2× 640×360 MJPG @ 10 fps` + `2× 32 kHz stereo ALSA capture` + `3.5 mm playback` ran with **0 frame fails** (`dt p50=100.0 ms, max=107.4 ms`), **0 ALSA Xruns** on all 3 audio streams, and **only `7.3%` total CPU** (`21.9k` `dwc_otg` IRQs/s). At `2× 1280×720 MJPG @ 10 fps`, still **0 fails / 0 Xruns** at **`31.6%` CPU**. | No `uvcvideo quirks=0x80` or `nrpacks=1` workaround needed. Massive CPU headroom (~90% free at `640×360`) remains for real-time CV + DSP on Pi 3B. |
| **3. V4L2 Manual Lock, Exposure Lag & `640×480` Crop** | **PASS (with 2-step lock quirk).** Setting `focus_automatic_continuous=0` and `focus_absolute=0` in one `v4l2-ctl` call fails (`Permission denied`); splitting into **Step 1 (disable auto)** then **Step 2 (set manual values)** succeeds (`rc=0`). Exposure step lag is **exact 2 frames** at 15 fps. Template scale matching peaked at **`1.333×`** (`NCC = 0.705` vs `0.515` at `1.0×`). | Confirmed `640×480` crops horizontally to ~55.8° hFOV. Always use 16:9 **`640×360`** (or `1280×720`) and two-step `v4l2-ctl` initialization. |
| **4. Relative Clock Drift (SRO) & Startup Offset (STO)** | Hardware timestamp regression: Cam 1 `+11.6 ppm`, Cam 2 `+21.7 ppm` → **relative SRO `-10.1 ppm`** (acoustic cross-cam drift `~-2.6 ppm` over 14 s). Startup STO varied randomly across runs (**`-53.9 ms`** vs **`-141.2 ms`**). | Confirms both (a) startup STO must be aligned per run, and (b) uncompensated cross-cam phase still cancels at 3 kHz within ~17–60 s — validating drift-immune per-webcam coherent + intersected spatial T-F masking as the robust default, while making Stage-2 DWACD 4-mic coherent mode very tractable. |

### Remaining Empirical Measurements (Once You Spread the Webcams / Set Up the Room)
1. **Exact C925e Acoustic Capsule Spacing ($d$):** Play a broadband chirp/speech from 90° endfire (directly to the side of one C925e) to measure $\tau_{\max} = d/c$ directly (expected ~200–260 µs for ~7–9 cm).
2. **Firmware AGC Behavior Under Loud Speech Transients:** Verify during loud speech/claps whether the C925e applies unannounced internal AGC gain compression across `FL`/`FR`.
