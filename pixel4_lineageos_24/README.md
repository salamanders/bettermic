# Pixel 4 (`flame`) — LineageOS 24.0 + MindTheGapps 17 Provisioning Toolkit

Scripts and checksums to upgrade or clean-install **Google Pixel 4 (`flame`)** phones onto official **LineageOS 24.0 (Android 17)** + **MindTheGapps 17.0.0 (arm64)**, verify the result, silence UI haptics/sounds, and apply AMOLED/battery optimizations.

* **Multi-phone ready:** If a single Pixel 4 is plugged in via USB, all scripts auto-detect its serial. When multiple devices are attached, pass `-s <serial>` (or set `ADB_SERIAL=<serial>`).
* **Auto-downloading & cached:** Large ROM, partition, and GApps binaries live in `files/` (gitignored). `02_upgrade_sideload.sh` and `03_clean_install_fallback.sh` automatically call `00_download_files.sh` to fetch missing files, verify SHA-256 checksums, and reuse cached binaries across phones. If a pinned LineageOS weekly build has rotated off mirrors (or when `--latest` is passed), `00_download_files.sh` queries LineageOS's official API v2 and MindTheGapps' latest GitHub release automatically.
* **No PII committed:** `files/`, `backups/`, and `device_snapshot_*.txt` are excluded by `.gitignore`.

---

## Contents

* `CHECKSUMS.sha256` — Pinned SHA-256 manifest for official LineageOS 24.0 (`flame`) + MindTheGapps 17 (`arm64`)
* `scripts/_common.sh` — Shared device auto-detection, checksum, and artifact helpers
* `scripts/00_download_files.sh` — Downloads & SHA-256 verifies ROM, partition images, and MindTheGapps (`--latest` / `--verify-only`)
* `scripts/00_preflight_readonly.sh` — Read-only host, checksum, bootloader/firmware, and OS check
* `scripts/01_backup_readonly.sh` — Read-only ADB backup into `backups/pre-upgrade-<serial>-<timestamp>/`
* `scripts/02_upgrade_sideload.sh` — Guided official LineageOS → 24.0 + MindTheGapps 17 upgrade (preserves `/data`)
* `scripts/03_clean_install_fallback.sh` — Guided clean install (`dtbo.img`, `boot.img`, format data, ROM + MindTheGapps 17; **wipes `/data`**)
* `scripts/04_post_upgrade_verify.sh` — Read-only verification of LineageOS 24.0, Android 17, 3D Face Unlock, BT Audio AIDL HAL, and MindTheGapps
* `scripts/05_configure_quiet_ui.sh` — Disables OS haptics, vibrations, dial pad/lock/tap/charging/dock sounds, keyboard vibrations, and Google `-1` screen
* `scripts/06_configure_battery.sh` — Applies AMOLED pure-black theme/wallpaper, 60 Hz cap, idle scan/wakeup cleanup, NFC/cellular modem off (when no SIM), and 90% Charging Control

---

## Which Flashing Script to Use?

* **Phone already runs official LineageOS** (e.g., 21 / 22.x / 23.x): use `02_upgrade_sideload.sh` (preserves `/data`).
  *(Note: Jumping 2+ major Android versions without wiping is not formally tested upstream; if you see bootloops or GMS crashes, fall back to `03_clean_install_fallback.sh`.)*
* **Phone runs stock Android 13 (`TP1A.221005.002.B2`) or another ROM:** use `03_clean_install_fallback.sh` (requires an unlocked bootloader and formats `/data`).

---

## Workflow Per Phone

1. **Optional: Pre-download & verify binaries once (otherwise steps 3/4 do it automatically):**
   ```bash
   ./scripts/00_download_files.sh            # or --latest
   ```
2. **Read-only preflight check:**
   ```bash
   ./scripts/00_preflight_readonly.sh        # or -s <serial>
   ```
3. **Optional: Read-only local backup:**
   ```bash
   ./scripts/01_backup_readonly.sh --include-android-data
   ```
   *(Without `--include-android-data`, skips `/sdcard/Android/data`.)*
4. **Flash LineageOS 24.0 + MindTheGapps 17:**
   ```bash
   ./scripts/02_upgrade_sideload.sh          # existing official LineageOS (keeps data)
   # OR:
   ./scripts/03_clean_install_fallback.sh    # stock Android 13 / clean wipe
   ```
5. **Post-boot verification (once Android 17 boots & USB debugging is enabled):**
   ```bash
   ./scripts/04_post_upgrade_verify.sh
   ```
   *(Re-enroll **3D Face Unlock** in **Settings → Security & privacy → Device unlock → Face Unlock**.)*
6. **Optional: Silence all haptics, UI sounds & Google `-1` screen:**
   ```bash
   ./scripts/05_configure_quiet_ui.sh --dry-run
   ./scripts/05_configure_quiet_ui.sh --open-settings
   # Or with Developer Options -> Rooted debugging enabled:
   # ./scripts/05_configure_quiet_ui.sh --try-adb-root
   # Or non-root removal of -1 screen by disabling Google Search app for user 0:
   # ./scripts/05_configure_quiet_ui.sh --disable-google-app
   ```
7. **Optional: Apply AMOLED pure-black & battery optimizations:**
   ```bash
   ./scripts/06_configure_battery.sh --dry-run
   ./scripts/06_configure_battery.sh
   ```
   * Enables Night mode + LineageOS's Pure black (`#000000`) overlay (`org.lineageos.overlay.customization.blacktheme`), dims the wallpaper 100% (`set-dim-amount 1.0`), and auto-generates/pushes `pure_black_1080x2280.png` to `/sdcard/Pictures/` (`--open-wallpaper` opens the picker).
   * Caps display refresh rate at 60 Hz, sets screen timeout to 60s (`--timeout-ms`), disables AOD/lift-to-wake/double-tap-to-wake/Soli radar/background Wi-Fi & BLE scanning, disables NFC (`cmd nfc disable-nfc persist`), powers down the cellular modem via Airplane mode when `gsm.sim.state=ABSENT` while keeping Wi-Fi & Bluetooth on (`--skip-airplane`, `--disable-bluetooth`, `--disable-location`), and enables LineageOS 90% Charging Control (`--charge-limit`).

---

## Critical Recovery Gotchas for `flame`

* **Blank/black screen in sideload mode:** After `adb reboot sideload`, the Pixel 4 screen may stay completely black while waiting for or receiving the sideload zip. This is a known Lineage Recovery quirk on `flame`—do not unplug.
* **`47%` pause & `adb: failed to read command`:** During `adb sideload`, progress climbs quickly to **`47%`** and then **pauses for 1–3 minutes** while the phone writes and verifies the A/B image—wait without unplugging or pressing `Ctrl+C`. `adb` may also exit non-zero at `47%` (`Success` / `No error` / `Undefined error: 0`) even when the flash succeeded.
* **Mandatory slot switch before MindTheGapps 17:** When LineageOS 24.0 finishes flashing, Lineage Recovery typically prompts **"Do you want to reboot to recovery to install additional packages?"** — tap **`Yes`** (if it doesn't prompt, manually tap **Advanced → Reboot to Recovery**). Once back in the new Android 17 slot's recovery, tap **Apply update → Apply from ADB** and sideload MindTheGapps *before* booting into Android for the first time.
* **Expected signature prompt for MindTheGapps:** Sideloading MindTheGapps will pause on the phone with `Signature verification failed`—tap **`Yes` / `Continue`**.
* **First boot timing:** First boot onto Android 17 takes ~2–5 minutes; do not interrupt the boot animation.
