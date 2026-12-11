# BetterMic Minimal Pixel 4 Recorder (`android_recorder`)

Stripped-down Airplane-Mode Android recorder for turning a box of Google Pixel 4 phones into a raw theater microphone array with optional 4 fps front-wide stage video and automatic Wi-Fi upload.

## What the App Does

- **Minimalist OLED-black UI:** One checkbox (`Try to find the stage using the front wide camera (4 fps)`) with a live `-2 EV` spotlight preview when checked, and one giant `START RECORDING` button.
- **Pure-black blackout mode:** Turns the OLED screen `#000000` at minimum brightness while recording. Tapping wakes a dim `HOLD 2 SECONDS TO STOP` button for 4 seconds so accidental wall bumps never stop a recording.
- **48 kHz 24-bit stereo `UNPROCESSED` audio:** Mount each Pixel 4 **horizontally (landscape)** back-first so both the Top pinhole mic and Bottom USB-C mic (14.7 cm apart) stay clear while only the rear mic faces Velcro.
- **Crash-safe capture:** Updates the WAV header and calls `fsync()` every 10 seconds, and logs `CLOCK_BOOTTIME` hardware audio timestamps (`timestamps.csv`) plus gravity orientation (`meta.json`).
- **Click-free 4 fps front wide video:** Drives Pixel 4's fixed-focus 90-degree front wide lens via `Camera2` + `MediaCodec` + `MediaMuxer` at exact 4.0 fps (`-2.0 EV` exposure lock, zero autofocus motor clicks) and logs every frame's `SENSOR_TIMESTAMP` to `video_frames.csv`.
- **Zero runtime dependencies:** Uses stock Android 10+ framework APIs only (no Compose, no Material library, no AndroidX, no WorkManager).
- **Hands-free Wi-Fi upload:** Once phones come off Airplane Mode on home Wi-Fi, Android's built-in `JobScheduler` (`UploadJobService`) compresses `audio.wav` into lossless `audio.flac` (pure Kotlin RFC 9639 encoder) and uploads to either:
  1. **Local Home Wi-Fi Dropbox** (`tools/dropbox_server.py` — fastest, zero cloud cost), OR
  2. **Firebase Cloud Storage + Firestore** (uploads blobs to Cloud Storage and writes per-phone status rows to `sessions/{sessionId}/nodes/{phoneId}`).

## Build & Test

```bash
cd android_recorder
./gradlew testDebugUnitTest assembleDebug
```

The debug APK is written to `app/build/outputs/apk/debug/app-debug.apk`.

## Prep & Deploy Across All Pixel 4 Phones

1. Create a shared `upload_config.json` (optional — skips typing settings on 20 screens):
   ```json
   {
     "mode": "LOCAL_DROPBOX",
     "localDropboxUrl": "http://192.168.1.50:8080"
   }
   ```
   Or for Firebase Cloud Storage + Firestore:
   ```json
   {
     "mode": "FIREBASE",
     "firebaseBucket": "your-project.firebasestorage.app",
     "firebaseProjectId": "your-project"
   }
   ```
2. Plug phones into a USB hub and run:
   ```bash
   ./tools/deploy_fleet.sh --dedicated app/build/outputs/apk/debug/app-debug.apk upload_config.json
   ```
   This installs the APK with permissions granted, disables Pixel 4's battery-hungry **Soli 60 GHz radar**, **Screen Attention** (front-cam eye polling), Always-On Display, 90 Hz refresh rate, hidden Wi-Fi/Bluetooth scanning, GPS, NFC, and "Hey Google" hotword listening, sets 15-second screen sleep (so the display and touch digitizer shut completely off during capture), and pushes `upload_config.json`. Passing `--dedicated` also disables Pixel's always-on **Now Playing** song recognizer and turns on Android Battery Saver (BetterMic stays whitelisted in ForegroundService).

## Receive Files Over Home Wi-Fi

```bash
python3 tools/dropbox_server.py --port 8080 --out ./uploads
```

Drop the phones on a USB charger, turn Airplane Mode off, and open `http://localhost:8080/` to watch all phones check in with SHA-256 verified uploads.
