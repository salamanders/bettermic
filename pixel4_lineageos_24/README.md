# Pixel 4 (`flame`) — LineageOS 24.0 + MindTheGapps 17 Provisioning Toolkit

One-command multi-phone provisioning and optimization toolkit for **Google Pixel 4 (`flame`)** devices on official **LineageOS 24.0 (Android 17)** + **MindTheGapps 17.0.0 (arm64)**.

---

## Quick Start (One Command)

Plug in one or more Pixel 4s over USB and run:

```bash
./provision_pixel4s.sh --dry-run    # Read-only preview of every connected Pixel 4
./provision_pixel4s.sh              # Provision & configure all connected Pixel 4s
```

### What `provision_pixel4s.sh` Does Automatically vs. Guided

1. **Downloads & caches once:** Calls `scripts/00_download_files.sh` to fetch and SHA-256-verify LineageOS 24.0 + partition images + MindTheGapps 17 into `files/` (reused across all phones; falls back to official LineageOS API v2 / GitHub latest release if pinned weekly builds rotate or `--latest` is passed).
2. **Auto-discovers every connected Pixel 4 (`flame`):** Checks both `adb devices` and `fastboot devices`, skips non-`flame` devices safely, and classifies each Pixel 4:
   * **100% Unattended ("walk away"):**
     * Phones already on the target LineageOS 24.0 build → applies quiet-UI + battery optimizations + post-upgrade verification directly.
     * Phones on an older `24.0` weekly build → updates via `adb reboot sideload-auto-reboot`, waits for boot, then applies quiet-UI + battery + verification.
     * Non-GApps LineageOS phones when `--no-gapps` is passed → upgrades hands-free via `sideload-auto-reboot`.
   * **Guided (one phone at a time, wakes screen + terminal bell):**
     * *Major LineageOS upgrades with MindTheGapps:* LineageOS Recovery requires confirming the A/B slot reboot (`Yes`) and tapping `Yes` on MindTheGapps' expected `Signature verification failed` prompt; everything before, between, and after boot runs automatically.
     * *Clean installs from stock Android 13 / non-LineageOS:* Prompts to confirm data wipe, flashes `dtbo.img` + `boot.img`, guides Format Data + sideload, then configures & verifies once USB debugging is re-enabled.
     * *(Pass `--unattended-only` to run only zero-touch devices and skip guided phones.)*

Useful flags:
```bash
./provision_pixel4s.sh --latest                 # Pull newest official 24.0 + MindTheGapps
./provision_pixel4s.sh --no-gapps               # Pure LineageOS (no MindTheGapps)
./provision_pixel4s.sh --unattended-only -y     # Hands-free batch only
./provision_pixel4s.sh --backup                 # Run 01_backup_readonly.sh before flashing
./provision_pixel4s.sh --disable-google-app     # Also disable Google Search app (-1 screen)
./provision_pixel4s.sh --try-adb-root           # Use Rooted debugging to patch app prefs
./provision_pixel4s.sh -s <serial>              # Target a single serial
```

---

## Individual Scripts (Power Users)

* `CHECKSUMS.sha256` — Pinned SHA-256 manifest for official LineageOS 24.0 (`flame`) + MindTheGapps 17 (`arm64`)
* `scripts/_common.sh` — Shared device auto-detection, checksum, and artifact helpers
* `scripts/00_download_files.sh` — Downloads & SHA-256 verifies ROM, partition images, and MindTheGapps (`--latest` / `--verify-only`)
* `scripts/00_preflight_readonly.sh` — Read-only host, checksum, bootloader/firmware, and OS check
* `scripts/01_backup_readonly.sh` — Read-only ADB backup into `backups/pre-upgrade-<serial>-<timestamp>/` (`--include-android-data` optional)
* `scripts/02_upgrade_sideload.sh` — Guided official LineageOS → 24.0 + MindTheGapps 17 upgrade (preserves `/data`)
* `scripts/03_clean_install_fallback.sh` — Guided clean install (`dtbo.img`, `boot.img`, format data, ROM + MindTheGapps 17; **wipes `/data`**)
* `scripts/04_post_upgrade_verify.sh` — Read-only verification of LineageOS 24.0, Android 17, 3D Face Unlock, BT Audio AIDL HAL, and MindTheGapps (`--no-gapps` supported)
* `scripts/05_configure_quiet_ui.sh` — Disables OS haptics, vibrations, dial pad/lock/tap/charging/dock sounds, keyboard vibrations, and Google `-1` screen (`--try-adb-root`, `--open-settings`, `--disable-google-app`)
* `scripts/06_configure_battery.sh` — Applies AMOLED pure-black theme/wallpaper (`pure_black_1080x2280.png` auto-generated), 60 Hz cap, idle scan/wakeup cleanup, NFC/cellular modem off (when no SIM), and 90% Charging Control

> **Privacy & Repo Hygiene:** `files/`, `backups/`, and `device_snapshot_*.txt` are gitignored so binaries, device serials, and backups are never committed.

---

## Critical Recovery Gotchas for `flame`

* **Blank/black screen in sideload mode:** After `adb reboot sideload`, the Pixel 4 screen may stay completely black while waiting for or receiving the sideload zip. This is a known Lineage Recovery quirk on `flame`—do not unplug.
* **`47%` pause & `adb: failed to read command`:** During `adb sideload`, progress climbs quickly to **`47%`** and then **pauses for 1–3 minutes** while the phone writes and verifies the A/B image—wait without unplugging or pressing `Ctrl+C`. `adb` may also exit non-zero at `47%` (`Success` / `No error` / `Undefined error: 0`) even when the flash succeeded.
* **Mandatory slot switch before MindTheGapps 17:** When LineageOS 24.0 finishes flashing in guided mode, Lineage Recovery typically prompts **"Do you want to reboot to recovery to install additional packages?"** — tap **`Yes`** (if it doesn't prompt, manually tap **Advanced → Reboot to Recovery**). Once back in the new Android 17 slot's recovery, tap **Apply update → Apply from ADB** and sideload MindTheGapps *before* booting into Android for the first time.
* **Expected signature prompt for MindTheGapps:** Sideloading MindTheGapps will pause on the phone with `Signature verification failed`—tap **`Yes` / `Continue`**.
* **First boot timing:** First boot onto Android 17 takes ~2–5 minutes; do not interrupt the boot animation.
