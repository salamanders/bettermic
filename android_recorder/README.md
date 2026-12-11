# BetterMic Minimal Pixel 4 Recorder (`android_recorder`)

Stripped-down Airplane-Mode Android recorder for turning a box of Google Pixel 4 phones into a raw theater microphone array with optional 4 fps front-wide stage video and automatic Wi-Fi upload.

## What the App Does

- **Minimalist OLED-black UI:** One checkbox (`Try to find the stage using the front wide camera (4 fps)`) with a live `-2 EV` spotlight preview when checked, and one giant `START RECORDING` button.
- **Pure-black blackout mode:** Turns the OLED screen `#000000` at minimum brightness while recording. Tapping wakes a dim `HOLD 2 SECONDS TO STOP` button for 4 seconds so accidental wall bumps never stop a recording.
- **48 kHz 24-bit stereo `UNPROCESSED` audio:** Mount each Pixel 4 **horizontally (landscape)** back-first so both the Top pinhole mic and Bottom USB-C mic (14.7 cm apart) stay clear while only the rear mic faces Velcro.
- **Zero-gap 30-minute chunks:** Rotates sequential audio WAV files (`audio_000.wav`, `audio_001.wav`, ...) and keyframe-aligned video MP4 files (`video_000.mp4`, `video_001.mp4`, ...) every 30 minutes without stopping hardware streams or dropping samples, and updates WAV headers + `fsync()` every 10 seconds for crash safety while logging `CLOCK_BOOTTIME` audio timestamps (`timestamps.csv`) and gravity orientation (`meta.json`).
- **Click-free 4 fps front wide video:** Drives Pixel 4's fixed-focus 90-degree front wide lens via `Camera2` + `MediaCodec` + `MediaMuxer` at exact 4.0 fps (`-2.0 EV` exposure lock, zero autofocus motor clicks) and logs every frame's `SENSOR_TIMESTAMP` to `video_frames.csv`.
- **Zero runtime dependencies:** Uses stock Android 15 framework APIs only (no Compose, no Material library, no AndroidX, no WorkManager).
- **Zero-config, resumable Wi-Fi upload:** Once phones come off Airplane Mode on home Wi-Fi, Android's built-in `JobScheduler` (`UploadJobService`) compresses each chunk (`audio_000.wav` -> lossless `audio_000.flac` via pure Kotlin RFC 9639 encoder), auto-discovers the laptop dropbox server on the LAN (port `47821`), verifies already-uploaded files with `HEAD` so interrupted multi-hour uploads resume without re-sending completed chunks, and recovers interrupted sessions automatically.

## Build & Test

```bash
cd android_recorder
./gradlew testDebugUnitTest assembleDebug
```

The debug APK is written to `app/build/outputs/apk/debug/app-debug.apk`.

## Prep & Deploy Across All Pixel 4 Phones

Plug phones into a USB hub and run:
```bash
./tools/deploy_fleet.sh --dedicated app/build/outputs/apk/debug/app-debug.apk
```
This installs the APK with permissions granted, disables Pixel 4's battery-hungry **Soli 60 GHz radar**, **Screen Attention** (front-cam eye polling), Always-On Display, 90 Hz refresh rate, hidden Wi-Fi/Bluetooth scanning, GPS, NFC, and "Hey Google" hotword listening, and sets 15-second screen sleep (so the display and touch digitizer shut completely off during capture). Passing `--dedicated` also disables Pixel's always-on **Now Playing** song recognizer and turns on Android Battery Saver (BetterMic stays whitelisted in ForegroundService).

## Receive Files Over Home Wi-Fi

```bash
python3 tools/dropbox_server.py --out ./uploads
```

Drop the phones on a USB charger, turn Airplane Mode off, and open `http://localhost:47821/` to watch all phones auto-discover the server and check in with SHA-256 verified uploads.
