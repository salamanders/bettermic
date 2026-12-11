# Pixel 4 (`flame`) — LineageOS 24.0 + MindTheGapps 17 Provisioner

Single-script fleet provisioner for **Google Pixel 4 (`flame`)** phones on official **LineageOS 24.0 (Android 17)** + **MindTheGapps 17.0.0 (arm64)**.

## Quick Start

Plug in one or more Pixel 4s over USB and run:

```bash
./provision_pixel4s.sh --dry-run    # Read-only scan & settings preview
./provision_pixel4s.sh              # Provision & configure all connected Pixel 4s
```

### What Happens Automatically vs. Guided

1. **Downloads & caches once:** Fetches and SHA-256-verifies LineageOS 24.0, partition images (`boot.img`, `dtbo.img`, `vbmeta.img`, `super_empty.img`), and MindTheGapps 17 into `files/` (reused across all phones). Falls back automatically to LineageOS's official API v2 + MindTheGapps' latest GitHub release if pinned builds rotate or `--latest` is passed.
2. **Discovers all USB Pixel 4s (`flame`):** Scans `adb devices` and `fastboot devices`, skips non-`flame` devices safely, and runs two phases:
   * **Phase 1 — 100% Unattended ("walk away"):**
     * Phones already on target `24.0` → configures quiet UI + battery/AMOLED + verifies.
     * Phones on an older `24.0` weekly build → updates via `adb reboot sideload-auto-reboot`, waits for boot, then configures & verifies.
     * Non-GApps LineageOS phones with `--no-gapps` → upgrades hands-free via `sideload-auto-reboot`.
   * **Phase 2 — Guided (one phone at a time, wakes screen + terminal bell):**
     * *Major LineageOS upgrade with MindTheGapps:* Lineage Recovery requires confirming the A/B slot reboot (`Yes`) and tapping `Yes` on MindTheGapps' expected `Signature verification failed` prompt.
     * *Clean install from stock Android 13 / non-LineageOS (or `--clean-install`):* Confirms wipe, flashes `dtbo.img` + `boot.img`, guides Format Data + sideload, then configures & verifies once USB debugging is authorized.
3. **Post-boot configuration & verification:**
   * **Quiet UI:** Silences all 22 Android 17 vibration/haptic/UI sound settings + keyboard AppOps `VIBRATE ignore` (`--try-adb-root` patches Launcher3 `-1` screen & AOSP Keyboard `sound_on`; `--disable-google-app` removes `-1` without root; `--open-settings` opens those screens).
   * **Battery & AMOLED:** Enables Night mode + Pure black (`#000000`) overlay, 100% wallpaper dim + auto-generated `pure_black_1080x2280.png`, 60 Hz refresh cap, 60s screen timeout, AOD/wake/Soli/scanning off, NFC off (`cmd nfc disable-nfc persist`), **Bluetooth OFF by default** (`--keep-bluetooth` to preserve), cellular modem off when SIM is absent (Wi-Fi kept on), and 90% Charging Control.
   * **Verify:** Confirms Android 17 / SDK 37, security patch, kernel `4.14.*`, 3D Face Unlock, BT Audio AIDL HAL, and MindTheGapps (unless `--no-gapps`), saving `device_snapshot_after_<serial>.txt`.

## Common Flags

```bash
./provision_pixel4s.sh --verify-only            # Read-only post-upgrade check
./provision_pixel4s.sh --latest                 # Pull newest official 24.0 + GApps
./provision_pixel4s.sh --no-gapps               # Pure LineageOS (no MindTheGapps)
./provision_pixel4s.sh --clean-install          # Force clean wipe/install
./provision_pixel4s.sh --unattended-only -y     # Zero-touch phones only
./provision_pixel4s.sh --backup                 # Read-only ADB backup before flashing
./provision_pixel4s.sh --keep-bluetooth         # Keep Bluetooth on instead of disabling
./provision_pixel4s.sh --disable-google-app     # Disable Google Search app (-1 screen)
./provision_pixel4s.sh --try-adb-root           # Use Rooted debugging for app prefs
./provision_pixel4s.sh -s <serial>              # Target one specific serial
```

## Recovery Gotchas (`flame`)

* **Blank screen in sideload mode:** The Pixel 4 screen may stay black during `adb reboot sideload`—do not unplug.
* **`47%` pause & exit code:** Sideloading climbs quickly to `47%` and pauses 1–3 minutes while writing/verifying the A/B slot; `adb` may exit non-zero at `47%` even on success.
* **Slot switch before MindTheGapps 17:** Tap **`Yes`** on **"Do you want to reboot to recovery to install additional packages?"** (or **Advanced → Reboot to Recovery**), then **Apply update → Apply from ADB** before sideloading MindTheGapps, and tap **`Yes` / `Continue`** on `Signature verification failed`.
* **First boot:** Takes ~2–5 minutes; do not interrupt.

> **Tracked files:** `.gitignore`, `CHECKSUMS.sha256`, `README.md`, and `provision_pixel4s.sh`. Binaries (`files/`), backups (`backups/`), and device snapshots (`device_snapshot_*.txt`) are gitignored.
