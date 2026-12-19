# BetterMic Swarm Research & Coordination Guide (`Pixel 4 Fleet` + `GTX 1080 Ti`)

> **Purpose:** Shared technical playbook and coordination contract for **Laptop Agents (Android fleet control, Calibration Wand, capture ops)** and **Desktop Agents (GTX 1080 Ti GPU, physics solvers, custom CUDA kernels, overnight evolution)**.
>
> **Relationship to `PROJECT_STATE.md`:** `PROJECT_STATE.md` Section 1 holds the committed baseline plan. This guide defines the **active R&D testbed** for turning a variable fleet of LineageOS Pixel 4 phones (3 raw microphones + front wide camera + speaker + IMU per phone) plus an offline GTX 1080 Ti into real acoustic "Zoom and Enhance."

---

## 1. Scope Lock (Read First)

### In Scope (Active Research Track)
1. **Optical-Acoustic Calibration Wand** (5G Zadoff-Chu / perfect periodic sequences + synced OLED light-speed timecode flash + body-shadow spin + multi-wand orthogonal MIMO + closed-loop active probe synthesis).
2. **Acoustic VLBI Clock-Spline Lock & 6-Camera 3D Geometry** (sub-millisecond/microsecond software sync across 6 independent phone crystals + zero-tape-measure 3D phone and room mapping).
3. **Reverse Holography & Optimal 6-Phone Placement Solver** (30-second perimeter sweep -> GPU recommends best 6 phone spots).
4. **Sub-1.5 kHz Room-Mirror Inversion (MINT / Time Reversal) + High-Frequency Triplet/Energy Fusion + Radio-Astronomy Peeling (CLEAN)**.
5. **On-Demand Per-Room 3D Neural Acoustic Field & Audio Gaussian Splatting** (tiny scene-overfitted differentiable room twin, including back-turned and around-the-corner reflection switching).
6. **Virtual Array Super-Resolution** (neural spatial covariance matrix upsampling to kill wide-gap grating lobes).
7. **Passive Ambient-Noise Green's Function Tomography** (silent drift tracking from HVAC/background noise mid-session).
8. **Autonomous Living-Room Acoustic Compiler on GTX 1080 Ti** (overnight LLM coding agent evolving solvers + custom Pascal FP32 CUDA C++ kernels against unhackable physical ground truth).
9. **Zero-Training Physics-Locked Diffusion (`Uni-ArrayDPS` / `MNMF-DPS`) & Cast-Locked Generative Studio Polish** (voice prints inside separation + Flow Matching / Schrödinger Bridge restoration + Best-of-N 18-mic physical verification).
10. **Low-Cost Physical Multipliers** (spread placement, dedicated Noise Shield phone, artificial outer-ear pinna baffles, seismic floor footstep canceller, adult/pet-free 19–22 kHz active sonar).
11. **Unified Acoustic-Spatial Latent Architecture ([WorldLatent](https://worldlatent.github.io)-Inspired)** (single fused time-frequency latent bottleneck avoiding quadratic attention blowup, any-to-full random sensor/modality masking, perpendicular voice-content vs. room-geometry linear subspace decomposition, Plücker ray pose encoding, plus GTX 1080 Ti–sized 3D geometry baselines [VGGT](https://github.com/facebookresearch/vggt), [MASt3R](https://github.com/naver/mast3r), and [DUSt3R](https://github.com/naver/dust3r)).

### Explicitly Out of Scope Right Now (Do NOT Build)
* **Play-script / dialogue text guidance** — deferred.
* **Rear-telephoto lip-reading / visual mouth-motion separation** — deferred.
* **Pixel 4 Soli 60 GHz radar & IR face-unlock sensors** — locked inside Android vendor firmware/TEE; do not chase.
* **Live auditorium PA (<15 ms)** — parked for V1; all experiments in this guide target **offline post-capture processing**.

---

## 2. Hardware Inventory & Machine Roles

| Machine / Hardware | Specs & Constraints | Owned Responsibilities |
| :--- | :--- | :--- |
| **6× Pixel 4 Phones (`flame`)** | LineageOS 24.0 (`android_recorder/`): **18 raw mics total** (`48 kHz`, 24-bit `UNPROCESSED`, 3 ch/phone: `Bottom` + `Back` camera-bump ~14 cm apart matched flat + `Top` pinhole ~9–10 dB quieter); **6 front wide fixed-focus 90° cameras** (`1920×1080 @ 4.0 fps`, `-2.0 EV` lock, per-frame `CLOCK_BOOTTIME` `SENSOR_TIMESTAMP` in `video_frames.csv`); **stereo speakers** (clean above ~250 Hz); **gravity/compass/lux/bump IMU** (`sensors.csv`, `meta.json`). | Capture zero-gap 30-min chunks (`audio_000.wav`/`flac`, `video_000.mp4`, `timestamps.csv`, `video_frames.csv`, `sensors.csv`, `meta.json`) over Wireless ADB port `5555` (home lab) or Airplane Mode (theater). One optional 7th phone (or 6th phone pre-placement) acts as the **Calibration Wand**. |
| **Raspberry Pi + USB Webcams** | Raspberry Pi 4B (`aarch64`, Debian 13) + existing USB webcams (e.g., 2× Logitech C925e `32 kHz` stereo + `640×360 MJPG @ 10 fps` / `160×90 YUYV @ 5 fps`). Existing C++/Python capture stack (`record_session.cpp`, `devices.py`, `preflight.py`, `pack_session.py`) plus remote LAN daemon ([`rpi_node/`](rpi_node/README.md)) on `main`. | Run `./rpi_node/setup_rpi.sh --install-service` once, stay reachable over LAN on port `47822` (`rpi_node_agent.py`), respond to desktop start/stop/preflight triggers, and auto-upload lossless FLAC + video to the desktop `dropbox_server.py` (port `47821`) under the shared session ID. |
| **Ubuntu Desktop Tower (Primary Home Hub + GPU)** | **NVIDIA GTX 1080 Ti** (Pascal GP102, **11 GB VRAM**, **3,584 FP32 cores**, **484 GB/s memory bandwidth**, CUDA compute capability `6.1`, **0 Tensor Cores**), sitting directly on home LAN (no corporate VPN/firewall blocks). | **Primary autonomous controller & compute engine:** Connect to all 6 scattered Pixel 4s over Wireless ADB (`connect_fleet.sh`, port `5555`), build & push fresh APKs (`deploy_fleet.sh --connect`), host `dropbox_server.py` on port `47821`, drive the Raspberry Pi via `rpi_node/rpi_node_agent.py` (port `47822`), merge all captures, and run **FP32** GPU pipelines (VLBI sync, 3D reconstruction, room twins, custom `sm_61` CUDA C++ kernels, overnight LLM evolution, `Uni-ArrayDPS`, generative restoration). |
| **Corp Laptop (Optional Dev / USB Provisioning)** | ADB/USB provisioning (`pixel4_lineageos_24/provision_pixel4s.sh`), Antigravity CLI, Android SDK/Gradle builds. May sit behind corporate VPN/firewall blocking inbound LAN traffic. | Initial USB OS flashing/provisioning, code edits, or driving the Ubuntu Desktop over SSH when corporate VPN restricts direct LAN traffic. Keep `android_recorder/` strictly **zero-runtime-dependency** (no AndroidX, Compose, WorkManager, GApps). |

---

## 3. Multi-Machine Coordination Contract (Desktop ↔ Phones ↔ RPi ↔ Laptop)

### 3.1 What Goes in Git vs. LAN Transfer
* **Committed to Git (`main` or feature branches):** Code, custom CUDA kernels, Calibration Wand generator/app, experiment configs, this guide, and lightweight JSON/Markdown result summaries under `experiments/results/<session_id>/`.
* **NEVER committed to Git (gitignored under `uploads/` and `recordings/`):** Raw WAV/FLAC/MP4 recordings, model weights, local `fleet_hosts.txt` IP lists, or private living-room video. Transfer raw sessions over local LAN (`dropbox_server.py`, `rsync`, or `scp`).

### 3.2 Standardized Multi-Device Session Bundle Layout
Every multi-device test capture must use a single shared session folder name `YYYYMMDD_HHMMSS_<test_id>` containing:

```text
recordings/YYYYMMDD_HHMMSS_<test_id>/
  session_manifest.json          # Phone roles, RPi camera roles, room dims, segment timestamps
  wand_probe/                    # Optional: exact digital WAV + OLED frame schedule played by Wand
    probe_signal.wav             # Exact 48 kHz dry waveform emitted by Calibration Wand
    oled_schedule.csv            # frame_idx, sample_offset, rgb_code, binary_id
    wand_internal_mic.wav        # Optional near-field self-recording for speaker deconvolution
  phones/
    <phone_id_1>/                # Exact dropbox_server.py output per Pixel 4
      meta.json                  # schemaVersion=1, audio/video chunks, gravity/compass
      audio_000.flac             # (or .wav) 48 kHz 24-bit 3-ch UNPROCESSED
      timestamps.csv             # CLOCK_BOOTTIME audio frame timestamps
      video_000.mp4              # Optional 4 fps 1080p front wide (-2 EV)
      video_frames.csv           # Per-frame SENSOR_TIMESTAMP (CLOCK_BOOTTIME ns)
      sensors.csv                # Orientation, lux, bump/tilt logs
    <phone_id_2>/ ...
  rpi_webcams/                   # Optional: pulled from Raspberry Pi record_session output
    meta.json                    # RPi session metadata + camera map
    cam1.wav, cam2.wav ...       # 32 kHz stereo webcam audio + video + timestamp CSVs
```

### 3.3 Required `session_manifest.json` Schema
The Laptop agent generates this JSON alongside each session so the Desktop GPU knows phone roles, hardware hacks, and exact test segments without guessing:

```json
{
  "schemaVersion": 1,
  "sessionId": "20261217_190000_livingroom_wand_v1",
  "roomLabel": "living_room",
  "roomDimensionsApproxM": [5.0, 4.2, 2.6],
  "tempC": 21.0,
  "phones": [
    {"phoneId": "pixel4_01", "role": "perimeter_mic", "hasVideo": true, "mount": "mantel_left", "physicalHack": "none"},
    {"phoneId": "pixel4_02", "role": "perimeter_mic", "hasVideo": true, "mount": "bookshelf_right", "physicalHack": "pinna_foam_v1"},
    {"phoneId": "pixel4_03", "role": "perimeter_mic", "hasVideo": true, "mount": "tv_stand_center", "physicalHack": "none"},
    {"phoneId": "pixel4_04", "role": "close_reference_target", "hasVideo": false, "mount": "couch_endtable", "physicalHack": "none"},
    {"phoneId": "pixel4_05", "role": "noise_shield", "hasVideo": false, "mount": "aimed_at_tv_hvac", "physicalHack": "none"},
    {"phoneId": "pixel4_06", "role": "seismic_floor", "hasVideo": false, "mount": "wood_floor_contact", "physicalHack": "floor_contact"}
  ],
  "segmentsSec": {
    "quiet_room": [0, 10],
    "phone_chirp_handshake": [10, 20],
    "wand_walk_and_spins": [20, 80],
    "solo_human_walk": [80, 140],
    "close_to_ref_phone": [125, 140],
    "rival_sound_solo": [140, 200],
    "live_overlap_chaos": [200, 240]
  },
  "notes": "TV played podcast during rival_sound_solo and live_overlap_chaos; no pets/kids present."
}
```

### 3.4 Desktop → Laptop Feedback Loop
After the Desktop finishes an experiment, it writes `experiments/results/<session_id>/summary.json` (committed to Git) and optionally drops `experiments/probes/<session_id>_probe_spec.json` (parametric probe spec — since `*.wav` is gitignored, the Laptop synthesizes the bit-identical WAV locally from the spec) plus `placement_map.json` to guide phone repositioning.

```mermaid
flowchart LR
    LAP["Laptop (Android Control): Provision Phones + Run Wand + Collect Uploads + Write session_manifest.json"] -- "LAN Sync (Raw 18-Mic + 6-Cam Bundle)" --> DESK["Desktop (GTX 1080 Ti): VLBI Sync + Room Twin + Custom FP32 CUDA + Overnight Evolution + Uni-ArrayDPS"]
    DESK -- "Git Commit (summary.json + Experiment Log)" --> LAP
    DESK -- "Git Commit (probe_spec.json + Optimal 6-Phone Map)" --> LAP
```

---

## 4. Standard Living-Room Capture & Unhackable Scoring Protocol

### 4.1 The 4-Minute Standard Living-Room Test (`LR4M`)
Scatter the 6 phones wide across the room (varying height and distance, avoiding identical symmetrical corners) and run:

1. **0–10 s (`quiet_room`):** Total silence to capture HVAC/fridge noise spatial covariance and per-capsule noise floors.
2. **10–20 s (`phone_chirp_handshake`, optional):** Each phone plays a 1-second sweep sequentially while the other 5 listen (up to 90 phone-to-phone impulse responses).
3. **20–80 s (`wand_walk_and_spins`):** Walk slowly through all zones carrying the Calibration Wand playing repeating 150 ms Zadoff-Chu bursts + synced OLED flash. Pause at 4 spots to hold the wand at mouth height and spin 360° (human head/torso shadow map).
4. **80–140 s (`solo_human_walk`):** Walk the room speaking naturally. Spend the final 15 seconds (`close_to_ref_phone`) speaking 30 cm from one designated phone (`close_reference_target`) to harvest a real close-mic voice print and Leave-One-Phone-Out ground truth.
5. **140–200 s (`rival_sound_solo`):** Remain silent while a loud TV, Bluetooth speaker podcast, or second person talks in the room.
6. **200–240 s (`live_overlap_chaos`):** Walk and talk simultaneously while the TV or second person plays/talks at full volume (including stepping near walls, turning your back, and stepping into a doorway).

### 4.2 Unhackable Physical Metrics (Zero MOS Reward Hacking)
> [!CAUTION]
> **Anti-Reward-Hacking Rule:** Recent December 2026 studies (*On the Pitfalls of Optimizing Predicted Speech Quality Scores*) proved that optimizing directly against neural quality predictors (`DNSMOS`, `UTMOS`, `PESQ`) triggers Goodhart's Law — scores rise while real listening quality degrades. **Never** use a predicted MOS score as an optimization loss or evolutionary fitness target.

Score every solver strictly on **four real physical benchmarks** (plus blind human A/B listening):

1. **Leave-One-Phone-Out Close-Mic Match (`LOPO-SDR` & `LOPO-LSD`):** During `close_to_ref_phone`, hide the close phone completely. Measure how closely the solver running strictly on the **15 distant microphones** reconstructs the actual close-mic waveform recorded 30 cm from the speaker's mouth.
2. **Real-Air Linear Remix Separation (`Remix-SISDR`, `Remix-SIR`, `Remix-WER`):** Because air propagation is linear, sum aligned `solo_human_walk` (18 channels) + `rival_sound_solo` (18 channels) at 0 dB and −5 dB SNR. This yields a 100% real-living-room overlap mixture with exact per-mic ground truth.
3. **18-Channel Forward Physical Residual (`Phys-Res-dB`):** Project the solver's estimated dry voices back through the learned 18-mic room impulse responses and measure unexplained residual energy across all 18 raw channels. Flags both invented generative syllables and over-suppressed speech.
4. **Live Chaos Intelligibility & Leakage (`Chaos-WER`, `Chaos-Leak-dB`):** Run ASR (`Whisper`) + human listening on `live_overlap_chaos` (held-out real simultaneous overlap).

---

## 5. Experimental Roadmap (Theories `Gate 0` through `T10`)

Run in staged order. Do not jump to generative polish (`T9`) before `Gate 0`, `T1`, and `T2` confirm clean time alignment and real 18-mic data quality.

### `Gate 0` — Pixel 4 Fleet Clock Curvature, 3-Mic Mapping & Chunk Stitching
* **Hypothesis:** Six LineageOS Pixel 4 phones capture gapless 30-min 3-channel 48 kHz 24-bit audio (`Bottom`, `Back`, `Top`) whose relative crystal drift follows a smooth low-order curve trackable to <20 µs.
* **Laptop Task:** Run Checks 3 & 4 from `PROJECT_STATE.md` Section 7.6 (90-min Airplane-Mode capture with start/mid/end claps across 2+ phones; verify `audio_000` -> `audio_001` zero-sample drop and `dropbox_server.py` upload).
* **Desktop Task:** Measure exact per-phone SRO (ppm), midpoint thermal curvature (µs off linear), per-capsule `Bottom`/`Back`/`Top` relative gain and phase slope, and verify `video_frames.csv` `SENSOR_TIMESTAMP` alignment against `timestamps.csv`.
* **Pass Gate:** Zero dropped samples across chunk rotation; midpoint clock curvature characterized; clean internal 14 cm `Bottom`-to-`Back` phase coherence confirmed.

### `T1` — Optical-Acoustic Calibration Wand (5G Zadoff-Chu + OLED Timecode + Active Probing)
* **Hypothesis:** Playing repeating 150 ms Zadoff-Chu (CAZAC) sequences (`250 Hz–18 kHz`) paired with a synced 4 Hz high-contrast OLED binary/color flash produces **400+ exact, echo-resolved 3D room impulse responses in 60 seconds** with millimeter time-of-flight and zero tape measures.
* **Laptop Task:**
  * Build a minimal standalone Wand generator/player (HTML/WebAudio or tiny zero-dep Android activity on a 7th phone) emitting:
    * Constant-amplitude **150 ms Zadoff-Chu bursts** (flat spectrum `250 Hz–18 kHz`, zero periodic autocorrelation sidelobes; respects Pixel 4 speaker <250 Hz roll-off; optionally add a portable BT speaker or TV subwoofer sweep for `50–250 Hz`).
    * Full-screen bright **OLED optical timecode** locked to exact audio sample indices (4 Hz Gray-code / RGB tile pattern visible cleanly under the stationary phones' `-2.0 EV` 4 fps exposure lock).
    * Optional near-field self-recording on the Wand's own mic to divide out speaker distortion.
    * **Variant `T1b` (Multi-Wand Orthogonal MIMO):** Two phones playing mutually orthogonal Zadoff-Chu roots simultaneously to map room + two-body scattering in half the time.
* **Desktop Task:**
  * Decode OLED optical timestamps from the 6 cameras (`video_000.mp4` + `video_frames.csv`) to triangulate the Wand's 3D path and extract absolute audio launch timestamps.
  * Cross-correlate all 18 raw audio channels against `probe_signal.wav` to extract 6–7 full 18-channel RIRs per second.
  * **Variant `T1c` (Closed-Loop "Room Talks Back"):** Compute spatial/frequency Fisher-information uncertainty across the room volume, commit a targeted `probe_spec.json` + target room coordinates, and let the Laptop synthesize and play the 15-second follow-up probe.
* **Pass Gate:** Wand-derived 3D mic localization agrees with tape-measured spot checks within 3 cm; direct + first-order wall reflection peaks resolve cleanly above 20 dB SNR while walking at 0.5–1.0 m/s.

### `T2` — Acoustic VLBI Clock-Spline Solver & 6-Camera 3D Self-Calibration
* **Hypothesis:** Solving continuous per-phone clock splines $\tau_i(t)$ jointly from wand timecodes, natural room transients (claps, plosives, footsteps), and triplet closure consistency ($\tau_{AB}+\tau_{BC}+\tau_{CA}=0$) locks all 6 independent phone crystals to sub-50 µs without cables.
* **Laptop Task:** Ensure all 6 phones capture `sensors.csv` (gravity + compass) and enable 4 fps front video on at least 2–4 wide-view phones.
* **Desktop Task:** Implement GPU-accelerated VLBI fringe-fitting (generalized cross-correlation + cubic B-spline drift solver + RANSAC outlier rejection) and multi-view visual/acoustic bundle adjustment for all 18 capsule 3D coordinates. For zero-tape-measure 6-camera room point clouds and camera poses on the GTX 1080 Ti, evaluate the open feed-forward 3D baselines benchmarked by WorldLatent: [VGGT](https://github.com/facebookresearch/vggt), [MASt3R](https://github.com/naver/mast3r), or [DUSt3R](https://github.com/naver/dust3r).
* **Pass Gate:** Residual cross-phone timing jitter <30 µs across a 10-minute session (sufficient for coherent wave-phase processing up to ~1.5 kHz).

### `T3` — Reverse Holography & Optimal 6-Phone Placement Solver
* **Hypothesis:** By acoustic reciprocity, walking 1 recording phone slowly around the room perimeter for 30 seconds while 1 stationary phone plays a Zadoff-Chu probe maps a 300-point acoustic hologram of the room, allowing the GPU to pick 6 phone positions that outperform arbitrary placement.
* **Laptop Task:** Record a 30-second perimeter sweep (`role: "hologram_sweep_mic"` walking along candidate mounting surfaces while `role: "stage_source"` stays stationary).
* **Desktop Task:** Reconstruct room standing-wave nulls and reflection density across candidate perimeter points; run greedy/submodular D-optimal subset selection to output the top 6 phone locations (`placement_map.json`).
* **Pass Gate:** GPU-recommended 6-phone layout beats arbitrary clustered or naive symmetric placement by >=3 dB on `Remix-SISDR` / `LOPO-SDR`.

### `T4` — Sub-1.5 kHz Room-Mirror Inversion (MINT) + High-Freq Triplet/Energy Fusion + CLEAN Peeling
* **Hypothesis:** Below ~1.5 kHz, 18 spaced paths rarely share spectral zeros, so regularized Multi-Channel Inverse Filtering (MINT / time-reversal focusing) turns early wall echoes into constructive gain; above ~1.5 kHz (where 2 cm head motion scrambles cross-meter phase), fusing per-phone 14 cm coherent triplets with cross-phone energy triangulation plus radio-astronomy CLEAN iterative peeling maximizes overlap separation.
* **Desktop Task:**
  * Implement dual-band solver: coherent 18-ch regularized MINT/LCMV + multi-frame WPE below `f_split` (sweep `1.0–1.8 kHz`), switching smoothly to per-phone 3-ch Bloch/SRP + ILD + iterative CLEAN wavefield subtraction above `f_split`.
  * Compare against single-phone best mic, simple 6-phone switching, and `bloch_glrt_eval.py` baseline.
* **Pass Gate:** Beats best single phone AND simple phone switching by >=6 dB `Remix-SIR` and >=4 dB `LOPO-SDR` without musical-noise artifacts.

### `T5` — On-Demand Per-Room 3D Neural Acoustic Field & Audio Gaussian Splatting
* **Hypothesis:** A compact scene-specific neural field or explicit Audio Gaussian Splatting model (1M–5M params, trained in 2–5 minutes on the GTX 1080 Ti exclusively for this room from `T1` wand RIRs + `solo_human_walk`) captures exact room echoes, head/torso shadows, and back-turned reflection paths better than analytic geometry.
* **Desktop Task:**
  * Fit a differentiable per-room acoustic model mapping `(x, y, z, yaw)` -> 18-ch early-reflection transfer signature (regularized by acoustic reciprocity and smooth spatial variation).
  * Test specifically on **back-turned** and **around-the-corner / doorway** segments of `live_overlap_chaos` to measure automatic reflection-path switching.
* **Pass Gate:** Reduces held-out 18-channel RIR prediction error by >=25% vs. free-field geometry and improves back-turned speech clarity by >=3 dB `LOPO-SDR`.

### `T6` — Virtual Array Super-Resolution (Neural Covariance Matrix Upsampling)
* **Hypothesis:** Predicting dense virtual-array spatial covariance statistics from the 6 sparse 3-mic phones suppresses wide-baseline spatial-aliasing grating lobes.
* **Desktop Task:** Train a lightweight 2D time-frequency CNN / frequency-dynamic conv module on simulated + `T1`-measured living-room RIRs to upsample 18-ch SCMs to a virtual 48–64 mic aperture; evaluate spatial heatmap sharpness and `Remix-SIR`.
* **Pass Gate:** Measurable sidelobe/grating-lobe reduction (>3 dB peak-to-sidelobe improvement) and positive `Remix-SISDR` lift over raw 18-ch covariance.

### `T7` — Passive Ambient-Noise Green's Function Tomography
* **Hypothesis:** Cross-correlating diffuse background room noise (`quiet_room` and inter-utterance pauses) across phone pairs recovers inter-phone direct + early reflection delays silently, tracking temperature-driven speed-of-sound shifts over long sessions with zero mid-show chirps.
* **Desktop Task:** Compute whitened (PHAT/one-bit) ambient-noise cross-correlations across 1-min, 5-min, and 15-min windows; compare extracted peak arrival delays against `T1` / `phone_chirp_handshake` ground truth.
* **Pass Gate:** Recovers inter-phone direct-path delay within 0.2 ms passively from normal living-room/auditorium ambient noise alone.

### `T8` — Autonomous Living-Room Acoustic Compiler (Overnight LLM + Custom Pascal FP32 CUDA)
* **Hypothesis:** An autonomous LLM coding loop running overnight on the GTX 1080 Ti — reading a physics autopsy dossier of the room, writing custom **FP32 CUDA C++ kernels** for Pascal (`sm_61`), and evolving DSP + tiny room-overfitted neural architectures over 100+ runs against unhackable physical scores (`LOPO-SDR`, `Remix-SISDR`, `Phys-Res-dB`) — will outperform any hand-tuned general pipeline.
* **Desktop Task:**
  1. Build the **Physics Autopsy Script** producing `room_dossier.json` (measured RT60 per octave band, dominant wall bounce delays in ms, room standing-wave peak Hz, per-phone clock drift ppm, stationary noise peaks, per-mic SNR and clipping headroom).
  2. Build the **Fixed Unhackable Evaluator (`eval_suite.py`)** that the LLM agent is **forbidden to edit** (outputs `LOPO-SDR`, `Remix-SISDR`, `Remix-SIR`, `Phys-Res-dB`, `Chaos-WER`, and runtime seconds).
  3. Build the **Autonomous Evolution Harness**: LLM inspects `room_dossier.json` + previous benchmark diffs -> edits solver code and custom `.cu` FP32 CUDA kernels (e.g., fused 18×18 complex Hermitian Cholesky/MVDR/MINT, batched STFT/WOLA, warp-level reductions) -> compiles with `nvcc -arch=sm_61 -O3 --use_fast_math` -> runs training/inference on GTX 1080 Ti -> keeps commit only if held-out physical score improves.
  4. Build an **Interactive 3D "Zoom and Enhance" Player** (web or desktop UI): click any 3D spot in the living room, drag a focus radius slider (`2.0 m` down to `0.25 m`), and listen to the compiled solver re-focus live or on demand.
* **Pass Gate:** Custom FP32 CUDA kernels achieve >=5× speedup over PyTorch/NumPy baseline on GTX 1080 Ti; overnight evolution beats the best hand-coded `T4`/`T5` baseline by >=2 dB on held-out `LOPO-SDR` and `Remix-SISDR`.

### `T9` — Zero-Training `Uni-ArrayDPS` / `MNMF-DPS` & Cast-Locked Generative Studio Polish
* **Hypothesis:** Combining spatial physics with generative speech priors — using either training-free multi-channel Diffusion Posterior Sampling (`Uni-ArrayDPS` / `MNMF-DPS`) or Conditional Flow Matching / Latent Schrödinger Bridges (`VoiceBridge` / `FlowSE`) anchored by a 15-second close-mic voice print and **Best-of-N 18-mic physical verification** — upgrades distant room speech to close-mic studio quality with zero invented words.
* **Desktop Task:**
  * **Stage A (Voice Prints Inside Separation):** Extract speaker embeddings from `close_to_ref_phone` (or automatically harvested closest-phone solo moments) and fuse with spatial cues to split shoulder-to-shoulder overlap.
  * **Stage B (Zero-Training `Uni-ArrayDPS` / `MNMF-DPS`):** Plug `T1`/`T5` room transfer functions + explicit diffuse noise SCM into a frozen clean-speech diffusion prior on GTX 1080 Ti (FP32).
  * **Stage C (Best-of-N Physically Verified Restoration):** Generate `N = 8..16` Flow Matching / Bridge restoration candidates for hard overlap phrases; project every candidate back through the 18-mic room forward operator; pick the candidate minimizing `Phys-Res-dB` + speaker-embedding drift + ASR divergence.
* **Pass Gate:** Dramatic perceptual clarity jump in blind A/B listening vs. pure spatial output, **with equal or lower `Chaos-WER`** (strictly zero hallucinated words) and low `Phys-Res-dB`.

### `T10` — Low-Cost Physical Multipliers & Specialized Phone Roles
* **Hypothesis:** Simple physical hacks multiply software separation at nearly zero cost.
* **Laptop / Operator Tasks (test one variable at a time against baseline `LR4M`):**
  1. **Spread Perimeter vs. Clustered Placement:** Compare 4 perimeter + 2 wide-elevated phones against 6 phones clustered on one table (expect +10 to +14 dB free SNR).
  2. **Noise Shield Phone (`role: "noise_shield"`):** Point 1 phone directly at the TV/HVAC/audience; Desktop runs multi-channel adaptive noise cancellation using it as a dedicated interference reference.
  3. **\$1 Artificial Outer-Ear (Pinna) Baffles (`physicalHack: "pinna_foam_v1"`):** Attach a small asymmetric foam or 3D-printed wedge next to each phone's capsules to create elevation and front/back HRTF spectral notches; re-run `T1` Wand calibration and measure 3D localization accuracy gain.
  4. **Seismic Floor Phone (`role: "seismic_floor"`):** Place 1 phone directly on a hollow wood floor/stage deck to capture structural footsteps milliseconds ahead of airborne sound; Desktop runs causal/non-causal adaptive cancellation to strip stomps from the other 15 air mics.
  5. **Near-Ultrasound 19–22 kHz Active Sonar (Living Room Only — No Pets/Kids):** Emit silent 19–22 kHz FMCW sonar chirps to track speaker movement in pitch darkness with millimeter range resolution. *(Strictly forbidden in school theaters or around pets/children.)*
* **Pass Gate:** Keep only physical hacks that show a measured >=2 dB improvement on `LOPO-SDR`, `Remix-SIR`, or footstep/interference rejection.

### `T11` — Unified Acoustic-Spatial Latent Model (`WorldLatent`-Inspired)
* **Inspiration & References:** [WorldLatent Project Page (`worldlatent.github.io`)](https://worldlatent.github.io) | [WorldLatent Paper (`arXiv:2611.31209`)](https://arxiv.org/abs/2611.31209) | GTX 1080 Ti–sized 3D geometry baselines: [VGGT](https://github.com/facebookresearch/vggt), [MASt3R](https://github.com/naver/mast3r), [DUSt3R](https://github.com/naver/dust3r). *(Note: Do **not** try to run WorldLatent-14B itself — it is visual-only and too large for 11 GB VRAM; steal its four core architectural ideas below for our lightweight 18-mic solver.)*
* **Hypothesis:** Applying WorldLatent's four architectural tricks to a compact per-room 18-mic acoustic-spatial network on the GTX 1080 Ti unifies localization, fault tolerance, dereverberation, and Leave-One-Phone-Out close-mic synthesis in a single training loop with minimal VRAM overhead:
  1. **Channel-Fused Shared Bottleneck (Zero Token-Count Blowup):** Instead of concatenating 18 audio streams + spatial covariance + 3D room/camera geometry as separate long token sequences (which causes quadratic attention blowup on 11 GB VRAM), project all modalities through lightweight per-modality encoders and fuse them into **one compact shared time-frequency latent grid** (same token count as 1 audio stream, wider channel depth).
  2. **Any-to-Full Random Modality & Phone Masking:** During training on `LR4M` captures, randomly replace subsets of inputs with learnable mask tokens — hiding the close-mic reference phone (`close_reference_target`), hiding 1–2 distant phones, hiding 3D camera coordinates, or hiding the dry speech target — while always training the model to reconstruct the full joint state. One model then handles missing/blocked phones, audio-only localization, and Leave-One-Phone-Out "Zoom and Enhance" simultaneously.
  3. **Perpendicular Content vs. Room-Geometry Linear Subspaces ($z = \Pi_{\text{voice}} z + \Pi_{\text{room}} z$):** Explicitly split the shared latent into two orthogonal linear halves: a **voice-content/timbre subspace** (what is said and who speaks) and a perpendicular **room-geometry/position/echo subspace** (where they stand and how the room bounces sound). Acoustic "Zoom and Enhance" then becomes latent re-rendering: hold the voice subspace fixed while zeroing out or swapping the room subspace from 5 m reverberant distance to 20 cm dry studio proximity.
  4. **Continuous Plücker Ray Pose Encoding:** Encode every microphone capsule pose, phone-pair axis, and 3D camera viewing ray as dense Plücker coordinates $(\mathbf{d}, \mathbf{o} \times \mathbf{d})$ rather than raw Euler angles to eliminate angle-wraparound discontinuities in `T5` neural acoustic fields and `T11` unified latents.
* **Desktop Task:**
  * Prototype a compact FP32 `AcousticLatentVAE` + masked latent denoiser/predictor (`2M–10M` params, fitting comfortably in 11 GB VRAM on GTX 1080 Ti) trained on `T1` wand RIRs + `LR4M` real-air linear remixes.
  * Benchmark (a) fused bottleneck VRAM/speed vs. stacked tokens, (b) graceful degradation with 1–2 phones randomly dropped at test time, and (c) orthogonality / invariance of the voice subspace when re-rendering across different room positions.
* **Pass Gate:** Beats separate stacked-pipeline baselines on `LOPO-SDR` and `Remix-SISDR` while staying within 1 dB when 1 entire phone (3 mics) is dropped at test time, and achieves clean latent voice-vs-room separation without voice distortion.

---

## 6. Hard Hardware & Physics Guardrails

1. **GTX 1080 Ti (`sm_61`) Compute Rules:** Run **FP32**. Pascal has 11 GB VRAM and 484 GB/s memory bandwidth (ideal for FFTs, batched 18×18 complex linear algebra, and custom CUDA C++ kernels) but no Tensor Cores. Pin a Pascal-compatible CUDA/PyTorch environment on the Desktop before running overnight loops.
2. **Above ~1.5–2 kHz Phase Ceiling:** A 2 cm head movement flips cross-meter wave phase by 180°. Do not chase coherent 18-mic wave summing above ~1.5 kHz on moving humans; use coherent per-phone 3-mic triplets + energy/room-kernel/neural/generative fusion in the highs.
3. **Measured Pixel 4 Acoustic Specs (8 Phones / 24 Mics Bench-Tested):**
   * **Frequency response (speaker → mic, relative to `1 kHz`):** Steep bass roll-off below `200 Hz` (`80 Hz: -31.0 dB`, `125 Hz: -30.1 dB`, `200 Hz: -13.4 dB`, `350 Hz: -7.2 dB`), presence peak at `8 kHz` (`+16.6 dB`) and `12 kHz` (`+8.3 dB`), usable near-ultrasound plateau from `18–22 kHz` (`-11.5` to `-15.7 dB`), and a sharp codec anti-aliasing brick wall at `23 kHz` (`-25.6 dB`). Keep audible Wand probes at `250 Hz–16 kHz`, and use a small Bluetooth speaker or room TV for sub-250 Hz room-mode sweeps.
   * **Noise floor & Wi-Fi:** Quiet speech-band floor (`300 Hz–8 kHz`) is `-94.3 dBFS` with Wi-Fi ON vs. `-95.6 dBFS` with Wi-Fi OFF (no meaningful RF whine). The `18.5–22.0 kHz` band sits at `-97` to `-105 dBFS`, roughly `10–20 dB` quieter than speech and sub-bass room hum.
   * **Simultaneous play + record (`T1` Wand self-deconvolution):** Verified on all 8/8 phones at medium volume (`14/25`): `0` clipped samples, `THD = -26.8` to `-34.7 dB`, and no hidden AEC/ducking on `UNPROCESSED`.
4. **Zero-Dependency Android Rule:** Keep `android_recorder/` free of AndroidX, Compose, WorkManager, and Google Play Services so it continues to run reliably on de-Googled LineageOS Pixel 4s.
5. **No Speculative Pipelines Before Real Data:** Always validate each stage directly against real 6-phone living-room captures before stacking the next stage.

### 6.1 Near-Ultrasound (`18.5–22.0 kHz`) Positioning & Silent Clock-Lock Strategy
Bench and real-room tests across our Pixel 4 fleet proved that the `18.5–22.0 kHz` band is clean, quiet (`-97` to `-105 dBFS` floor), and completely inaudible to adults (`-0.02 dB` real-air delta in `100 Hz–16 kHz` on the transmitting phone's own mic when using a 25 ms Hann-tapered, 10th-order high-passed Zadoff-Chu burst). Across a real scattered room, it passed **`42/42` cross-room paths up to `8.6 m`** (`27×` median envelope peak at `5.0–8.6 m`, `70×` under `1.5 m`).

* **Best uses (where ultrasound wins):**
  1. **Continuous silent mid-session clock lock (`T2`):** One phone emits a 400 ms `18.5–22.0 kHz` Zadoff-Chu burst every 5–15 seconds during a live session. Across a 3-minute desk soak (9 chunk rotations/phone), this hit **`0.60–2.57 µs` quadratic RMS**. Across a real scattered **`0.48–4.93 m`** room (`20261218_room_silent_us_2m`, `108/108` bursts, `6×20 s` chunks), **self-template tracking** locked every phone to **`1.10–10.60 µs` quadratic RMS** (`3×–27×` tighter than the `30 µs` `T2` gate).
  2. **Quiet bench QA anytime:** Full 24-mic health, speaker health, and chunk-stitch verification without audible sweeps.
  3. **Short-range line-of-sight (LoS) positioning & tracking (`T1` / `T10`):** Tiny `~1.6 cm` wavelengths give sharp direct-path timing and fine movement tracking in uncluttered LoS geometry without disturbing people in adjacent rooms.
  4. **Zero-lag acoustic thermometry (hypothesis to test):** Because inter-phone time-of-flight scales directly with path-averaged air sound speed (`c ≈ 331.3 + 0.606·T_C` m/s), tracking drift across silent `18.5–22.0 kHz` bursts measures path-averaged air temperature change directly (no Pixel 4 ambient-temp sensor needed).
* **Limits (where audible sweeps remain mandatory):**
  * High frequencies (`18.5–22.0 kHz`) attenuate faster over distance and shadow heavily behind hands, bodies, and furniture. Multipath bounces at `1.6 cm` can beat a blocked direct path by `100–600 µs` (and up to `22.6 ms` on ceiling-facing phones).
  * Keep **audible `250 Hz–16 kHz` sweeps** primary for full-room RIR mapping, occluded/NLOS 3D phone localization, and bass/mid acoustic fields.
* **Mandatory DSP recipe (three pitfalls already solved):**
  1. **Use band-masked GCC-PHAT only:** Zero all FFT bins outside `[18.5, 22.0] kHz` *before* PHAT magnitude normalization. Running full-band PHAT on a time-domain bandpass-filtered signal whitens out-of-band filter-edge transients into fake `300×+` spikes at lag `0` or `N`.
  2. **Use the positive-frequency analytic envelope (`abs(ifft(one_sided_R))`):** A narrow `3.5 kHz` band centered at `20.25 kHz` has a `50 µs` carrier period whose adjacent real-valued peaks are ~95% as tall as the main peak. Taking `argmax(real(irfft(R)))` hops across `±50–200 µs` carrier cycles (`~55 µs` RMS). Using the analytic envelope removes cycle hopping completely and drops residual jitter to **`0.60–2.57 µs` RMS**.
  3. **Track bursts `1..N` with each phone's own burst-`0` template (`--self-template`, default in `hw_fleet_bench.py`):** Across real `3–5 m` multipath rooms, correlating bursts `1..N` against the dry reference hops between discrete wall reflections (`9,866 µs` on ceiling-facing `5LN`, `226 µs` on occluded `13X`). Matching burst `k` against that phone's own multipath-colored burst `0` (+`60 ms` echo tail) cut error **`1,743×`** down to **`1.10–10.60 µs` RMS**.
* **Safety guardrail:** Strictly restrict `18.5–22.0 kHz` active emissions to **adult-only, pet-free** lab and living-room sessions. Never emit ultrasound in school theaters or around children or pets.

### 6.2 Measured Pitfalls & "Do Not Repeat" Engineering Lessons
Keep these hard-won fixes in mind when building capture scripts, sync solvers, or beamformers:

1. **Use `DAS` (not `MVDR` or `LCMV`) below `~300 Hz` to keep human chest bass:** At `100–250 Hz`, wavelengths are `1.4–3.4 m` — wider than typical actor spacing. Hard LCMV nulling stripped `-16 dB` of `100–300 Hz` bass. Switching to **`MVDR` below `300 Hz` barely helped (`+0.9 dB`)** because `R_n` contains strong `76/120 Hz` room hum, so `MVDR` still nulls the bass. Using **`DAS` (matched filter) below `300 Hz`** recovered **`+6 to +7 dB` of bass warmth** (and `-7.9 / -12.8 dB` on the `0.46 m` pair) for `< 2 dB` SIR cost.
2. **Do not judge tonal warmth using Pixel 4 speakers as actors:** Even at `1 cm` close-mic distance, a Pixel 4 speaker drops `100–300 Hz` by `-11.5 dB` and boosts `4–10 kHz` by `+9 dB`. Phone speakers are great for testing separation (`SIR`, `WER`), but use real human speech or a small Bluetooth speaker when judging vocal warmth and bass capture.
3. **Always band-limit AND phase-reference Farina RTF steering vectors:**
   * Un-band-limited Farina inverse filtering amplifies `76 Hz / 120 Hz` room hum by `+30 dB` and scatters peaks by `±100 ms`. Always bandpass-filter the sweep deconvolution to the speaker's live band and anchor the peak search around the flat-spectrum Zadoff-Chu burst (`±40 ms`).
   * Always phase-reference every RTF to the strongest direct-path mic (`H * conj(phase(H[:, ref_mic]))`). Leaving arbitrary room phase in `h(f)` makes `w^H h = 1` smear speech into pre-echoes (fixing this dropped Actor Bravo live-overlap WER from `90.7%` to `7.4%`!).
4. **Never estimate crystal SRO or cross-session alignment from independent max-peak picks:**
   * Picking `t0` and `t1` independently hops between direct paths and wall echoes (`27–66 ppm` fake drift, up to `18.7 ms` cross-session jump at `3–5 m`!), and wide search windows latch onto an adjacent phone's louder self-chirp (`40,000 ppm` error).
   * Lock `t0` on the best channel strictly before the next slot, then compute exact span (`t1 - t0`) by **directly self-correlating each phone's own start burst waveform against its own end burst waveform on the same channel** (`500×–28,494×` peaks; identical room multipath cancels to `< 1 µs`).
5. **Do not run high-tap multi-channel WPE (`K = M * taps`) on short calibration clips:** On a `2–4 s` chirp (`~180` active STFT frames), `15 mics × 10 taps = 150` parameters overfit and cancel the chirp itself. On `20+ s` speech segments, **`WPE taps = 6`** is the sweet spot (`+5.4 to +8.2 dB` free SIR over `taps = 0`; `taps = 10` adds `< 0.7 dB`).
6. **Add a smooth voice-dominance silence gate to dual-beam Wiener post-filters:** If Actor A finishes speaking before Actor B, a fixed `-20 dB` Wiener floor lets a faint whisper of Actor B leak through the silent tail, which ASR amplifies (adding a frame-level dominance gate cut Actor A's live-overlap WER from `34.0%` to `3.8%`).
7. **Never trust `SIR` alone on phone/capsule subsets that omit `ref_mic`:** Projecting an estimate onto a distant `ref_mic` outside the subset produced fake `+45–57 dB` `SIR` readings on weak `1–2` phone subsets with terrible `-8` to `-11 dB` `SDR`! Always pair `SDR` with **`Whisper WER`**.
8. **Keep all 3 Pixel 4 capsules (`ch2` is NOT throwaway):** On sideways LEGO stands, `ch2` (Top pinhole) alone (`5` mics, `7.5% / 7.4%` WER) beat `ch0` alone (`32.1% / 9.3%`) and `ch1` alone (`39.6% / 9.3%`). Adding `ch2` to `ch0+ch1` dropped live-overlap Alpha WER from `11.3%` to **`3.8%`** even with pure linear processing.
9. **Real-room `T7` passive noise sync cannot replace active sync anchors (and do NOT auto-notch in quiet rooms):** In a quiet desk pile (`10–30 cm`), `T7` gave `67×–240×` peaks and `0.04 ms` closure. Across a real `0.46–4.93 m` room (`20261218_room_t7_quiet_4m`, 21 pairs, 35 triangles), a steady `650 Hz` appliance hum (`+11.5 dB` fleet-average excess above local PSD median, `+18–26 dB` peak) plus multipath gave `20.3×` median peak and `7.458 ms` median closure (`6/35 <= 2 ms`). (Our spur detector also caught a **`15,780 Hz` whine (`+9.6 dB` fleet-avg, `+37.3 dB` near a bedside LED clock)**.)
    * **Auto-notch negative result:** Notching tonal spurs (`8 dB` / `6 dB` / `6 dB + mains`) made `T7` **worse** (`20.3× / 7.458 ms` -> `18.9× / 10.854 ms`, `18.4× / 11.688 ms`, `17.8× / 17.917 ms`). Skipping the hum band entirely (`900–8000 Hz` and `1500–8000 Hz`) collapsed to the thermal noise floor (`6.6×`, `190.4–218.8 ms` closure, `0/35 <= 2 ms`).
    * **Why:** In a quiet room, shared acoustic energy lives mostly below `300 Hz`. Sweeping `50–1200 Hz` confirmed **`PHAT 50–300 Hz`** was best (`52.9×` peak, `5.125 ms` closure, `9/35 <= 2 ms`, `3/35 <= 0.5 ms`, `29.33 ms` max) — still smeared by `1.1–6.8 m` standing waves. Keep `T7` strictly for narrow `±1 ms` local tracking after active sync lock; do not auto-notch quiet rooms.
10. **Real-room calibration aging is driven by uniform air-temperature shift (and `battery_temp_c` has the WRONG sign!):** Across `57.5 min` (`20261218_cal_aging_55m`) with `0.01°` untouched phones, same-phone playback (`0.08 m` self-mic) stayed at `+0 µs` (`r = 0.986`), while distant reflections (`1.43–4.86 m`) stretched linearly with arrival delay across all `6/6` phones (`0–5 ms: +0 µs`, `5–15 ms: +62 µs`, `15–30 ms: +104 to +125 µs`, `30–50 ms: +146 to +208 µs`, `50–80 ms: +292 µs` — `~+0.49%`, **`ΔT = -2.8 °C`**).
    * **Why `battery_temp_c` failed:** Internal phone heat warmed `battery_temp_c` by `+0.4` to `+1.3 °C` (fleet median **`+1.10 °C`**) while room air actually **cooled `-2.8 °C`**. Applying `battery_temp_c (+1.1 °C)` degraded every frequency band (`0.870/0.724/0.287/0.325/0.481` -> `0.805/0.569/0.250/0.247/0.320`).
    * **1-scalar air-temp RIR time-warp (`warp_rir_time_axis` in `t4_separate.py`, `alpha = c_old / c_new`):** All `6/6` phones converged independently within `0.1 °C` (`-2.7` to `-2.8 °C`). A single global **`-2.8 °C`** warp jumped direct-IR coherence from **`0.870/0.724/0.287/0.325/0.481` -> `0.936/0.929/0.851/0.720/0.774`** (`0.3–1k, 1–2k, 2–4k, 4–8k, 8–14k Hz`) and boosted 15-mic `4–8 kHz` steering-vector similarity `|h^H h_fresh|` by **`+0.241`** on Actor A (`0.409 -> 0.650`) and **`+0.207`** on Actor B (`0.314 -> 0.521`).
    * **57.5-min aged separation shootout (`20261218_room_two_actor_theater` + full `0..10 s` cross-session lock at `367×–700×` on `5/5` phones):**
      * Fresh linear (`t = 0`): `SIR +27.2 / +19.1 dB`, `WER 3.8% / 7.4%`
      * Aged unwarped linear: `SIR +24.0 / +17.7 dB`, `WER 1.9% / 7.4%`
      * Aged `battery_temp_c (+1.1 °C)` linear: `SIR +20.6 / +17.5 dB` *(`-3.4 dB` worse on A)*, `WER 3.8% / 7.4%`
      * Aged `-2.8 °C` warp linear: **`SIR +42.7 / +19.9 dB`** (`+18.7 / +2.2 dB` over unwarped), `WER 5.7% / 7.4%`
      * Aged `-2.8 °C` warp + Wiener: **`SIR +46.9 / +36.2 dB`**, **`WER 1.9% / 5.6%`** *(beats fresh!)*
      * Aged unwarped + hybrid `< 1.2 kHz LCMV / > 1.5 kHz AuxIVA`: `SIR +22.7 / +31.4 dB`, `WER 1.9% / 7.4%`
      * Aged `-2.8 °C` warp + hybrid AuxIVA: **`SIR +27.8 / +43.4 dB`**, `WER 3.8% / 7.4%`
      * Aged `-2.8 °C` warp + hybrid AuxIVA + Wiener: **`SIR +43.3 / +48.9 dB`**, **`WER 1.9% / 7.4%`** *(highest real-air SIR measured!)*
    * **Alignment bug note:** The earlier `28.3%` aged Alpha WER came from a truncated `7 s` cross-session search window (`16–29×` mislocks on `47Z`/`7NZ`/`13X`). Always search the full `0..10 s` slot (`367×–700×` self-corr lock across all `5/5` phones). Never trust `battery_temp_c` for air-speed warping; estimate `alpha` directly from audio (or silent `18.5–22.0 kHz` bursts in adult rooms).
11. **Standalone blind `OverIVA` is NOT enough in echoey rooms:** Full `15`-mic no-PCA `OverIVA` (zero chirps) reached `49.1% / 77.8%` WER at `1.43 m` (vs `3.8% / 7.4%` calibrated) and collapsed at `0.46 m` (`100% / 70.4%`). Always capture pre-show Farina sweeps when possible; keep `AuxIVA` for post-aging cleanup.
12. **Camera `-2.0 EV` exposure settle time & blackout overlay (`T1` Wand):** Pixel 4 `-2.0 EV` locked video takes **`~12 s` (`~48` frames)** to settle (`152 -> 59/255`), after which baseline noise is ultra-low (`0.05–0.14/255`). Also, `ACTION_VIEW` image viewers do not override BetterMic's recording blackout overlay reliably — use a dedicated bright OLED Wand phone (not running `blackoutOverlay`) for `T1` optical strobes.
13. **Android 17 Wi-Fi ops, upload speed & battery budget:**
    * **Prefer `dropbox_server.py` over sequential `adb pull`:** `dropbox_server.py` auto-uploaded **`258 MB` across `7` scattered phones in `83.4 s`** (`~3.1 MB/s` aggregate, `~3×` faster than `adb pull`). Unplugged phones stall `adb pull` in Doze unless woken (`input keyevent 224`).
    * **Always send `stop` before `start` after mounting phones:** Accidental touchscreen taps while placing phones leave an old session recording and ignore the new shared `session_id`.
    * **Four-part unmute for probe playback:** Android 17 `MediaPlayer` outputs silence (`AudioFlinger G db = -inf`) unless the chirping phone sets ALL FOUR: `cmd notification set_dnd off`, `cmd audio set-ringer-mode NORMAL`, `cmd media_session volume --stream 3 --set <vol>` + `cmd audio set-volume 3 <vol>`, and screen awake (`input keyevent 224` + `wm dismiss-keyguard`). Restore quiet/muted/DND/sleep on exit.
    * **Measured unplugged battery life:** **`~4–7%/hour`** across a `100`-minute marathon (`6` captures including `4 fps` video, chirps, ultrasound, and `258 MB` Wi-Fi uploads) — comfortably `10+ hours` per charge.
14. **Generative `T9` restoration hallucinates badly on imperfect beams (`resemble_enhance` offline A/B):** Tested `resemble_enhance` (`enhancer_stage2`, `356.1 M` params, FP32 on GTX 1080 Ti) across `6` existing `T4` beams vs. dry studio reference (Actor A: `bass -0.1, mid -7.7, harsh -8.8 dB`; Actor B: `bass -1.9, mid -2.7, harsh -13.4 dB`):
    * **Conservative denoiser (`denoise()`):** Improved or matched `WER` on **`6/6` beams with zero hallucination**: `1p43m_A_linear` (`7.5% -> 3.8%`), `1p43m_A_hq` (`3.8% -> 3.8%`), `0p46m_A_das300w` (`9.4% -> 5.7%`), `3src_A_wiener3` (`5.7% -> 3.8%`), `3src_B_wiener3` (`5.6% -> 5.6%`), `aged57m_A_unwarp` (`32.1% -> 20.8%`).
    * **Generative CFM enhancer (`enhance()`, `nfe=32, lambd=0.5, tau=0.5`):** Restored `+12` to `+25 dB` of bass (`100–300 Hz`) and cut harshness (`4–10 kHz`) by `4–9 dB`. Clean Wiener-gated beams stayed accurate (`1p43m_A_hq`: `3.8% -> 5.7%`, `bass -38.3 -> -19.0 dB`; `3src_A_wiener3`: `5.7% -> 5.7%`, `bass -33.2 -> -16.9 dB`). Imperfect or linear beams suffered severe word hallucinations (`1p43m_A_linear`: `7.5% -> 58.5%`; `0p46m_A_das300w`: `9.4% -> 28.3%`; `3src_B_wiener3`: `5.6% -> 16.7%`; `aged57m_A_unwarp`: `32.1% -> 86.8%`).
    * **Rule:** Run `denoise()` safely across `T4` beams. Never run generative `enhance()` blindly — feed it only clean Wiener-gated beams (`<= ~6%` WER) inside Best-of-N physical/ASR gating (`T9` Stage C).
15. **Real-human capture lessons (`20261218_human_speech_v1`, 7 phones, `4 fps` video, `911 MB`):**
    * **Fix polarity & start-jitter sync bugs:** Some Pixel 4 phones captured the audible Zadoff-Chu peak with negative polarity (`91.3×`), causing positive-only `argmax` to latch onto a fake positive spike inside the log sweep `1.04 s` early. Added `use_abs: bool = False` in `hw_fleet_bench.py`, passed `use_abs=True` in `t4_separate.py`, widened `align_fleet_clock` search to `search_pad_sec=(1.5, 4.0)` (handling Android start latency), and added a global Farina impulse peak fallback in `extract_farina_rtf`. Restored `18`-mic `calStart vs calEnd` similarity from `0.237` to **`0.990 / 0.981 / 0.962 / 0.932 / 0.927`** (`0.3–1k` to `8–14k Hz`).
    * **Upload newest sessions first:** `UploadJobService.kt` previously sorted pending dirs oldest-first (`sortedBy`), trapping new captures behind old backlogs. Switched to `sortedByDescending { it.name }` (verified by unit test).
    * **Measured real-human voice vs. Pixel 4 speaker:** Close-mic (`+8.5 dB` auto-detected) carried **`air 10–16 kHz = -10.0 dB`** (vs. `-19.5 dB` in-room Pixel 4 speaker) and `+16.2` to `+19.7 dB` room SNR (rival speaker sat `~9 dB` quieter at `-77.4 dBFS`). Turning away dropped `300 Hz–16 kHz` bands by `3.3–4.2 dB` relative to body (`+0.9..+1.2 dB` raw behind, `-0.5..-1.2 dB` in front).
    * **5.3-hour air-temp drift (`10:04 -> 15:19`):** Room air cooled **`-4.7 °C`** (`alpha = 1.00835`), lifting `5LN` `1–8 kHz` median phase-cosine to `+0.565`, while `battery_temp_c` rose `+0.5` to `+1.4 °C` (wrong sign again).
    * **Moving-human `LOPO` (`closeRef`, 18 distant mics):** Equal-weighted `18`-mic `WPE(6)` + sliding-window TDOA DAS hit **`SI-SDR -8.37 dB` (`0.0%` WER)** — `+3.03 dB` over median distant (`-11.40 dB`), `+3.96 dB` over best distant (`-12.33 dB`), and `+2.74 dB` over best-phone 3-mic WPE+DAS (`-11.11 dB`).
    * **Real-air `-5 dB` human + rival remix (18 aligned mics):** Facing raw `-5.0/-5.0 dB` (`WER 96.7%`) -> blind `GSC+WPE(6)` **`+8.9/+0.9 dB` (`WER 56.7%`)** -> `LCMV+WPE(6)` **`+16.7/-0.3 dB` (`WER 31.7%`)** -> `+Wiener` **`+23.4/-0.9 dB`**. Back-turned raw `-5.0/-5.0 dB` (`WER 98.2%`) -> `LCMV+WPE(6)+Wiener` **`+24.1/-0.3 dB` (`WER 35.1%`)**. (`OverIVA 6ch` hit fake `+51.4 dB` SIR with `88.5%` WER — always pair `SDR` + listening.)
    * **Real-human `T9` check:** Even mild `resemble_enhance` CFM (`lambd=0.2, tau=0.3`) hurt WER on all 3 real-voice clips (`0.0% -> 26.8%` on `LOPO`, `31.7% -> 86.7%` on `-5 dB` facing, `35.1% -> 40.4%` back-turned); `denoise()` kept `LOPO` at `0.0%` and slightly nudged `-5 dB` beams (`31.7% -> 43.3%`, `35.1% -> 36.8%`). Skip `resemble_enhance` CFM without `T9` Stage C gating.
    * **Blind 8-pair human A/B verdict (randomized left/right, same-timestamp toggle):**
      * **Human winners:** `18-mic WPE6+DAS` beat single distant mic; steered `LCMV+WPE6` beat blind `GSC+WPE6`; `LCMV+WPE6+Wiener` beat raw back-turned (`-5 dB`); **`T9 denoise()` won `2/2`** (both `18-mic LOPO` and `-5 dB LCMV`, even where Whisper WER rose `31.7% -> 43.3%`!).
      * **Drop / park:** `T9 CFM 0.2/0.3` lost blind A/B to `18-mic WPE6+DAS`; blind single-mic `GSC+WPE6` **tied** raw `-5 dB` to human ears despite lower WER (`96.7% -> 56.7%`).
      * **Next gap:** Real close-mic (`5LN`) still beat `18-mic WPE6+DAS` — focus next on closing that distant-to-close gap with real steering/tracking + `denoise()`.

---

## 7. Shared Experiment Log (Updated by Laptop & Desktop Agents)

Commit updates to this table as each stage runs so all machines stay synchronized:

| ID | Theory / Gate | Status | Session ID | Laptop Owner Notes | Desktop GTX 1080 Ti Metrics | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Gate 0` | Clock curvature + 3-ch chunk stitching | `PASS (room)` | `20261217_desk_gate0_18mic_60bursts`, `20261218_hw_silent_us_soak_3m`, `20261218_room_silent_us_2m` | 7–8 Pixel 4s on LineageOS 24.0; audible + silent 18.5–22 kHz soaks up to `4.93 m` (`6–10 × 20 s` chunks) | Desk: `0.60–2.57 µs` quad RMS; Room (`0.48–4.93 m`, self-template): **`1.10–10.60 µs` quad RMS**, `108/108` bursts, `-0.02 dB` leak | **PASS (room)**; 90-min Airplane-Mode soak still pending |
| `T1` | Optical-Acoustic Calibration Wand (Zadoff-Chu + OLED) | `PARTIAL (app built)` | `20261218_room_optical_dropbox` | Standalone exported `WandActivity.kt` + `WandProtocol.kt` + `WandProtocolTest.kt` (no `blackoutOverlay`, `12 s` OLED-black AE settle, 8-symbol preamble, Gray-code strobes, optional ZC audio, `CLOCK_BOOTTIME` CSV) | `12 s` (`~48` frames) AE settle (`152 -> 59/255`), `0.05–0.14/255` noise floor; `dropbox_server.py` `258 MB` in `83.4 s`; Gradle unit tests pass (`allWarningsAsErrors = true`) | Ready for live Wand strobe test on 7th phone |
| `T2` | VLBI Clock Spline + 6-Cam 3D Geometry | `TODO` | — | Enable 4 fps video on 2–4 phones | Clock residual (µs), mic pos error (cm) | Pending |
| `T3` | Reverse Holography Optimal Placement | `TODO` | — | 30 s perimeter sweep | `LOPO-SDR` / `Remix-SISDR` delta vs. naive | Pending |
| `T4` | Sub-1.5 kHz MINT/LCMV + WPE + Hybrid AuxIVA + Spatial Wiener | `PASS (stationary + human v1)` | `20261218_room_two_actor_theater`, `20261218_hardmode_0p46m_actors`, `20261218_chaos_3source`, `20261218_cal_aging_55m`, `20261218_human_speech_v1` | Reusable `t4_separate.py` (fixed `use_abs` polarity, wide `search_pad_sec`, Farina fallback); tested `1.43 m`, `0.46 m`, `3`-src, `57.5m` aging, plus real human (`face`, `back`, `close`, `-5 dB` remix) | `1.43 m`: **`+39.7/+36.5 dB` SIR, `3.8%/5.6%` WER**; `57.5m` **`-2.8 °C` warp + hyb AuxIVA + W**: **`+43.3/+48.9 dB` SIR, `1.9%/7.4%` WER**; **Real human `LOPO` (`18m` WPE6+TDOA-DAS):** `-8.37 dB` (`+3.0 dB` vs. med dist, `0.0%` WER); **Human `-5 dB` remix:** `face` `96.7% -> 31.7%` WER (`+16.7 dB` SIR), `back` `98.2% -> 35.1%` WER (`+24.1 dB` SIR) | **PASS (stationary + real human)**; human listening A/B next |
| `T5` | Per-Room 3D Neural Field / AudioGS | `TODO` | — | Include back-turned + doorway walk | Held-out RIR error %, back-turned `LOPO-SDR` | Pending |
| `T6` | Neural Covariance Upsampling | `TODO` | — | — | Sidelobe drop (dB), `Remix-SISDR` | Pending |
| `T7` | Passive Ambient-Noise Tomography | `MIXED (real room)` | `20261218_hw_silent_us_soak_5m`, `20261218_room_t7_quiet_4m` | Desk pile (`10–30 cm`) vs. real room (`0.46–4.93 m`, 4 min quiet); tested auto-notching `650 Hz`/`15.8 kHz` and `50–1200 Hz` sweep | Desk: `67×–240×`, `0.04 ms` closure; Room `200–4k`: `20.3× / 7.46 ms` (auto-notch **worse**: `10.85–17.92 ms`; `>900 Hz` collapsed to `6.6×`); Best **`PHAT 50–300 Hz`**: **`52.9× / 5.13 ms`** (`9/35 <=2 ms`) | **Do NOT auto-notch**; narrow `±1 ms` local tracking only |
| `T8` | Overnight LLM + Pascal FP32 CUDA Compiler | `TODO` | — | — | CUDA speedup (×), overnight `LOPO-SDR` lift | Pending |
| `T9` | `Uni-ArrayDPS` + Voice-Locked Flow Polish | `PARTIAL (offline A/B)` | `20261218_room_two_actor_theater`, `20261218_hardmode_0p46m_actors`, `20261218_chaos_3source` | Offline `resemble_enhance` (`enhancer_stage2`, FP32) A/B on 6 `T4` beams vs. dry studio ref | **`denoise()`**: improved/matched **`6/6` beams** (`0` hallucinations); **`enhance()` CFM**: `+12–25 dB` bass & `-4–9 dB` harshness, clean beams held (`3.8–5.7%` WER), imperfect/aged beams hallucinated (`16.7%–86.8%` WER) | Safe to run `denoise()`; **gate `enhance()`** via Stage C Best-of-N ASR/physics |
| `T10` | Physical Multipliers (Spread, Shield, Pinna, Seismic, Sonar) | `TODO` | — | A/B capture per hack | Per-hack SNR / SIR / footstep drop (dB) | Pending |
| `T11` | Unified Acoustic-Spatial Latent ([WorldLatent](https://worldlatent.github.io)-Inspired) | `TODO` | — | — | Fused VRAM/speed, 1-phone-drop `LOPO-SDR`, subspace invariance | Pending |

---

## 8. Home Lab Bring-Up & Open Infrastructure Gaps (`G1`–`G6`)

This checklist coordinates tonight's transition from "phones tethered to corp laptop via USB" to **autonomous home-LAN iteration** (Ubuntu Desktop Tower + GTX 1080 Ti controlling all 6 scattered Pixel 4s over Wi-Fi ADB port `5555` + Raspberry Pi USB webcams over LAN port `47822`).

### 8.1 Quick Bring-Up Order (Ubuntu Desktop + RPi + 6× Pixel 4)
1. **Router:** Assign static DHCP leases for all 6 Pixel 4 phones and the Raspberry Pi so IPs never shuffle.
2. **Raspberry Pi (USB webcams):** Plug in the old USB webcams, pull the repo, and run the one-command setup + boot service installer:
   ```bash
   git pull
   ./rpi_node/setup_rpi.sh --install-service
   ```
   From the Ubuntu Desktop, verify auto-discovery and webcam detection over LAN:
   ```bash
   python3 rpi_node/rpi_node_agent.py --discover
   python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 devices
   python3 rpi_node/rpi_node_agent.py --target http://<rpi-ip>:47822 preflight
   ```
3. **Ubuntu Desktop (one-time phone trust + Wi-Fi ADB):**
   * Plug each Pixel 4 into the Ubuntu Desktop USB port once (5 seconds) and tap **Always allow** so the desktop's `~/.android/adbkey` is trusted.
   * Verify Screen Lock is set to **None** on dedicated test phones (required for Android 17 remote foreground start from sleep).
   * Run `./android_recorder/tools/connect_fleet.sh --from-usb --try-adb-root` (or `./android_recorder/tools/deploy_fleet.sh --try-adb-root`), unplug all USB cables, spread the 6 phones around the room on wall chargers, and reconnect with `./android_recorder/tools/connect_fleet.sh`.
4. **Ubuntu Desktop (Dropbox server + firewall):**
   ```bash
   sudo ufw allow 47821/tcp && sudo ufw allow 47821/udp   # if UFW is active
   python3 android_recorder/tools/dropbox_server.py --out ./recordings/uploads
   ```

### 8.2 Audited Code & Infrastructure Gaps to Close First

| Gap ID | Status | Component / Files | What Is Missing Today | Concrete Fix |
| :--- | :--- | :--- | :--- | :--- |
| `G1` | `DONE` | `android_recorder/`: `AndroidManifest.xml`, `MainActivity.kt`, `RecorderForegroundService.kt`, `RemoteControl.kt` | Implemented remote `action` (`start` / `stop` / `sync_now`), `record_video`, `session_id`, and `dropbox_url` intent extras + `showWhenLocked`/`turnScreenOn` wake flags + shared `session_id` pass-through. | Deploy updated APK to the 6 Pixel 4s with `deploy_fleet.sh`. |
| `G2` | `DONE` | Ubuntu Desktop + Corp Laptop (`~/.android/`) | All 8 Pixel 4s authorized on Ubuntu Desktop USB, switched to desktop-signed APK, upgraded to LineageOS 24.0 (`2026-12-17`, Android 17), and configured with Wireless ADB `:5555` (`fleet_hosts.txt`). | Connect the 8th phone to home Wi-Fi when ready. |
| `G3` | `DONE` | Ubuntu Desktop UFW + `UploadJobService.kt` | UFW is disabled (`ENABLED=no`) on the desktop so port `47821` is open; `UploadJobService.triggerImmediateUpload()` starts in-process uploads immediately on stop (when off Airplane Mode) and on `sync_now`, with persisted `JobScheduler` (`JOB_ID=4042`) retry fallback. | Verify end-to-end Wi-Fi check-in once Pixel 4s are paired to the desktop. |
| `G4` | `DONE` | `rpi_node/` + new Desktop `fleet_capture.py` | Built `fleet_capture.py` (`status`/`capture`/`start`/`stop`/`sync`/`gate0`) driving deduplicated ADB Pixel 4s + RPi nodes under one shared `session_id`, auto-hosting `dropbox_server.py` (`:47821`), writing `session_manifest.json`, and running Gate 0 chunk/lag audits. | Run live capture test with Pixel 4s and RPi on home LAN. |
| `G5` | `DONE` | Ubuntu Desktop toolchain (`JDK`, Android SDK, Pascal CUDA/PyTorch) | GTX 1080 Ti (`580.196.07`) + `nvcc` + Python 3.11 `.venv` (`torch 2.6.0+cu124` verified on GPU) + Temurin JDK 21 + Android SDK (API 35, `adb`/`fastboot` 37.0.3) + `flac 1.5.0` all installed and verified with `./gradlew testDebugUnitTest assembleDebug`. | Complete. |
| `G6` | `TODO` | Home Router + Physical Wall Chargers | **Dynamic DHCP IPs & potential USB charger hum:** Phone/RPi IPs can rotate across reboots; cheap switching wall bricks can occasionally couple faint coil whine into nearby mic capsules. | Reserve static DHCP IPs for all 6 Pixel 4s and the Raspberry Pi; inspect one 10-second `quiet_room` FFT per phone while plugged in (unplug during 4-minute captures if any charger hum appears). |

