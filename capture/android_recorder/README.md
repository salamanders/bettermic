# BetterMic Minimal Pixel 4 Recorder (`android_recorder`)

Stripped-down Airplane-Mode Android recorder for turning a box of Google Pixel 4 phones into a raw theater microphone array with optional 4 fps front-wide stage video and automatic Wi-Fi upload.

## What the App Does

- **Minimalist OLED-black UI:** One checkbox (`Try to find the stage using the front wide camera (4 fps)`) with a live `-2 EV` spotlight preview when checked, and one giant `START RECORDING` button.
- **Pure-black blackout mode:** Turns the OLED screen `#000000` at minimum brightness while recording. Tapping wakes a dim `HOLD 2 SECONDS TO STOP` button for 4 seconds so accidental wall bumps never stop a recording.
- **48 kHz 24-bit multi-channel `UNPROCESSED` audio:** Captures all three internal microphones on Pixel 4 (top, back, and bottom — falling back cleanly to stereo if 3-channel is unavailable). Mount away from flat muffling over the rear bump when audio-only, or back-first when using front video.
- **Zero-gap 30-minute chunks:** Rotates sequential audio WAV files (`audio_000.wav`, `audio_001.wav`, ...) and keyframe-aligned video MP4 files (`video_000.mp4`, `video_001.mp4`, ...) every 30 minutes without stopping hardware streams or dropping samples, and updates WAV headers + `fsync()` every 10 seconds for crash safety while logging `CLOCK_BOOTTIME` audio timestamps (`timestamps.csv`) plus startup gravity/compass orientation, ambient light cues, and bump/tilt events (`sensors.csv`, `meta.json`).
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

Plug phones into a USB hub once and run:
```bash
./tools/deploy_fleet.sh --dedicated app/build/outputs/apk/debug/app-debug.apk
```
This installs the APK with permissions granted, disables Pixel 4's battery-hungry **Soli 60 GHz radar**, **Screen Attention** (front-cam eye polling), Always-On Display, 90 Hz refresh rate, hidden Wi-Fi/Bluetooth scanning, GPS, NFC, and "Hey Google" hotword listening, sets 15-second screen sleep, enables **Wireless ADB on TCP port 5555**, and saves each phone's serial and Wi-Fi IP to gitignored `tools/fleet_hosts.txt`. Passing `--dedicated` also disables Pixel's always-on **Now Playing** song recognizer and turns on Android Battery Saver (BetterMic stays whitelisted in ForegroundService). Pass `--try-adb-root` (with LineageOS Rooted Debugging enabled) to also set `persist.adb.tcp.port=5555` so Wireless ADB survives phone reboots, or `--no-wifi-adb` to skip TCP mode.

Once you unplug USB cables and spread the phones around the room (on wall chargers or battery), manage and redeploy over Wi-Fi:
```bash
./tools/connect_fleet.sh                    # Reconnect all saved phones over Wi-Fi & show status
./tools/deploy_fleet.sh --connect           # Reconnect + push a fresh APK wirelessly in parallel
./tools/connect_fleet.sh --status           # Check deduplicated USB/Wi-Fi links, battery, and IPs
./tools/connect_fleet.sh --from-usb         # Just enable port 5555 & refresh IPs from USB
```

## Receive Files Over Home Wi-Fi

```bash
python3 tools/dropbox_server.py --out ./uploads
```

Drop the phones on a USB charger, turn Airplane Mode off, and open `http://localhost:47821/` to watch all phones auto-discover the server and check in with SHA-256 verified uploads.

## Remote Control Over ADB (Shared Session ID)

Trigger start, stop, or immediate upload across wireless or USB phones (screen wakes automatically when Screen Lock is `None`):

```bash
# Start recording under one shared session_id (with optional 4 fps front video and dropbox URL)
adb -s <target> shell am start -n com.bettermic.recorder/.MainActivity \
  --es action start --ez record_video true --es session_id 20261217_190000_lr4m \
  --es dropbox_url http://<desktop-ip>:47821

# Stop recording (auto-uploads immediately when Airplane Mode is off)
adb -s <target> shell am start -n com.bettermic.recorder/.MainActivity --es action stop

# Force immediate Wi-Fi upload now
adb -s <target> shell am start -n com.bettermic.recorder/.MainActivity --es action sync_now
```

To drive all Pixel 4 phones and Raspberry Pi webcam nodes together from the desktop, use `../fleet_capture.py` (`status`, `capture`, `start`, `stop`, `sync`, `gate0`).
