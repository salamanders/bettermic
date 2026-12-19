# Pixel 4 (`flame`) — Bulk Fixer-Upper & LineageOS 24.0 Provisioner

Single-script bulk fixer-upper for **Google Pixel 4 (`flame`)** phones: upgrades OS to **LineageOS 24.0 (Android 17)** + **MindTheGapps 17.0.0 (arm64)** if needed, downloads & verifies binaries on demand, installs APKs + grants permissions + Doze-whitelists, disables bloat/sounds/DND/radios, optimizes AMOLED/battery, and verifies every device.

## Quick Start

Plug in one or more Pixel 4s over USB and run:

```bash
./provision_pixel4s.sh --dry-run    # Read-only scan, APK check & settings preview
./provision_pixel4s.sh              # Run the full bulk fixer-upper across all Pixel 4s
```

## Full Pipeline Per Device

1. **Download & verify binaries once:** Fetches LineageOS 24.0, partition images (`boot.img`, `dtbo.img`, `vbmeta.img`, `super_empty.img`), and MindTheGapps 17 into `files/` (cached across all phones). Automatically queries LineageOS API v2 + MindTheGapps' latest GitHub release if pinned builds rotate or `--latest` is passed.
2. **Discover & upgrade/install OS (`flame` only):**
   * **Phase 1 — 100% Unattended ("walk away"):** Phones already on target `24.0` go straight to app/system setup; phones on older `24.0` builds (or non-GApps LineageOS phones with `--no-gapps`) update hands-free via `adb reboot sideload-auto-reboot`.
   * **Phase 2 — Guided (one phone at a time, screen woken + bell):** Major LineageOS upgrades with MindTheGapps prompt for the A/B slot reboot (`Yes`) + MindTheGapps signature confirmation (`Yes`); stock Android 13 / non-LineageOS phones (or `--clean-install`) guide fastboot + Format Data + sideload.

### Guided Upgrade Tap Order (LineageOS → 24.0 + MindTheGapps)

No terminal `Enter` presses are needed during Recovery — `provision_pixel4s.sh` prints instructions upfront and auto-detects each `sideload` state and boot:

- **Why `adb sideload` pauses at `~47%`:** LineageOS Recovery keeps the USB sideload socket open even after the ROM finishes flashing until you tap **Yes** on *"Reboot to recovery to install additional packages?"* — the script is not stuck.
1. Wait for ROM flash → tap **Yes** on *"Reboot to recovery?"* → wait ~10s → tap **Apply update → Apply from ADB** *(MindTheGapps 17 auto-starts)*.
2. When *Signature verification failed* appears → tap **Yes**.
3. When install completes → tap **← → Reboot system now** *(auto-configures & verifies once Android 17 boots)*.
3. **Install apps, permissions & Doze whitelist:** Installs any `--apk <path>` flags, `apks/*.apk`, and auto-detected `../android_recorder/app/build/outputs/apk/{release/*.apk,debug/app-debug.apk}`, grants `RECORD_AUDIO`/`CAMERA`/`POST_NOTIFICATIONS`/`ACCESS_LOCAL_NETWORK`, and adds `com.bettermic.recorder` to the Doze whitelist.
4. **Silence & debloat:** Disables all 25 vibration/haptic/UI sound/LED/heads-up/auto-rotate settings, mutes speaker streams 1..5 (`--keep-volumes` to skip), enables DND Total Silence (`--keep-dnd-off` to skip), blocks keyboard `VIBRATE` via AppOps, and disables background bloat for user 0 (`com.google.android.googlequicksearchbox` [removes `-1` screen], `okgoogle`/`xgoogle` hotword listeners, Digital Wellbeing, Android Auto, Feedback, Print Spooler/BIPS — `--keep-bloat` to keep).
5. **Optimize battery & AMOLED:** Night mode + Pure black (`#000000`) overlay, 100% wallpaper dim + auto-generated `pure_black_1080x2280.png`, 60 Hz cap, 60s timeout, AOD/wake/Soli/scanning off, NFC off (`cmd nfc disable-nfc persist`), **Bluetooth OFF** (`--keep-bluetooth` to preserve), **Location OFF** (`--keep-location` to preserve), cellular modem off via Airplane mode when no SIM (Wi-Fi kept on), and 90% Charging Control.
6. **Verify & enable Wireless ADB (port 5555):** Confirms Android 17, security patch, kernel `4.14.*`, 3D Face Unlock, BT Audio AIDL HAL, MindTheGapps, Doze whitelist, Bluetooth/NFC off, and Charging Control, saving `device_snapshot_after_<hw_serial>.txt`. As the final step, enables Wireless ADB on TCP port `5555` (setting `persist.adb.tcp.port=5555` for reboot persistence when `--try-adb-root` is passed) and saves each phone's serial and Wi-Fi IP to `../android_recorder/tools/fleet_hosts.txt` so you can unplug USB cables and reconnect with `../android_recorder/tools/connect_fleet.sh`. Duplicate USB + Wi-Fi ADB handles are automatically deduplicated by hardware serial, and OS flashing stays guarded to USB-only.

## Useful Flags

```bash
./provision_pixel4s.sh --unattended-only -y     # Zero-touch phones only
./provision_pixel4s.sh --verify-only            # Read-only post-upgrade check
./provision_pixel4s.sh --latest                 # Pull newest official 24.0 + GApps
./provision_pixel4s.sh --no-gapps               # Pure LineageOS (no MindTheGapps)
./provision_pixel4s.sh --clean-install          # Force clean wipe/install
./provision_pixel4s.sh --backup                 # Read-only ADB backup before flashing
./provision_pixel4s.sh --apk /path/to/app.apk   # Install extra APK (repeatable)
./provision_pixel4s.sh --skip-apps              # Skip APK install/permissions/Doze
./provision_pixel4s.sh --keep-bluetooth         # Keep Bluetooth on
./provision_pixel4s.sh --keep-location          # Keep Location on
./provision_pixel4s.sh --keep-bloat             # Keep Google Search/-1/Wellbeing/etc.
./provision_pixel4s.sh --keep-dnd-off           # Do not enable Do Not Disturb
./provision_pixel4s.sh --keep-volumes           # Do not mute speaker volumes
./provision_pixel4s.sh --try-adb-root           # Patch keyboard sound_on + persist port 5555 across reboots
./provision_pixel4s.sh --no-wifi-adb            # Skip enabling Wireless ADB on port 5555
./provision_pixel4s.sh --wifi-port 5555         # Custom Wireless ADB TCP port (default: 5555)
./provision_pixel4s.sh -s <serial>              # Target one specific serial or IP:port
```

> **Tracked files:** `.gitignore`, `CHECKSUMS.sha256`, `README.md`, and `provision_pixel4s.sh`. Binaries (`files/`), drop-in APKs (`apks/`), backups (`backups/`), and device snapshots (`device_snapshot_*.txt`) are gitignored.
