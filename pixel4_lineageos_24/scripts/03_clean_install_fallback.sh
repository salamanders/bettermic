#!/usr/bin/env bash
set -euo pipefail

# 03_clean_install_fallback.sh
# Guided official clean install for Pixel 4 (flame) per https://wiki.lineageos.org/devices/flame/install/
# Automatically downloads/verifies required binaries on demand.
# WARNING: This formats /data and wipes all user apps & files on the phone!

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
. "$SCRIPT_DIR/_common.sh"

EXPLICIT_SERIAL=""
USE_LATEST=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    -s|--serial)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a serial." >&2; exit 2; }
      EXPLICIT_SERIAL="$2"
      shift 2
      ;;
    --latest)
      USE_LATEST=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: 03_clean_install_fallback.sh [OPTIONS]

Guided official clean install of LineageOS 24.0 + MindTheGapps 17 for Pixel 4 (flame).
Downloads and verifies ROM/image/GApps binaries automatically if not already cached.
WARNING: Formats /data and wipes all user data on the device!

Options:
  -s, --serial <serial>  Target ADB/fastboot device serial (auto-detected if 1 device connected).
  --latest               Download/use the newest official LineageOS 24.0 + MindTheGapps release.
  -h, --help             Show this help message.
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

wait_for_fastboot() {
  echo "Waiting for fastboot device $ADB_SERIAL..."
  local tries=0
  while [ "$tries" -lt 45 ]; do
    if fastboot devices 2>/dev/null | awk '{print $1}' | grep -qx "$ADB_SERIAL"; then
      echo "Fastboot device $ADB_SERIAL detected."
      return 0
    fi
    sleep 1
    tries=$((tries + 1))
  done
  echo "ERROR: Timed out waiting for fastboot device $ADB_SERIAL." >&2
  return 1
}

wait_for_sideload() {
  echo "Waiting for ADB sideload mode on $ADB_SERIAL..."
  local tries=0
  local state=""
  while [ "$tries" -lt 60 ]; do
    state="$(adb -s "$ADB_SERIAL" get-state </dev/null 2>/dev/null || true)"
    if [ "$state" = "sideload" ]; then
      echo "Device $ADB_SERIAL is in 'sideload' state."
      return 0
    fi
    sleep 2
    tries=$((tries + 1))
  done
  printf "Timed out; once phone is in 'Apply update -> Apply from ADB', press Enter to retry: "
  read -r _
  state="$(adb -s "$ADB_SERIAL" get-state </dev/null 2>/dev/null || true)"
  if [ "$state" != "sideload" ]; then
    echo "ERROR: Device state is '${state:-not found}', expected 'sideload'." >&2
    return 1
  fi
}

run_sideload() {
  local pkg_path="$1"
  local label="$2"
  local prompt_after="${3:-confirm}"
  echo ""
  echo "Sideloading $label:"
  echo "  $pkg_path"
  echo "------------------------------------------------------------"
  echo "WHAT TO EXPECT:"
  echo "  - Progress will climb quickly to 47% and then PAUSE for 1-3 minutes"
  echo "    while the phone writes and verifies the image on the inactive A/B slot."
  echo "    Do NOT unplug the USB cable or press Ctrl+C."
  echo "  - 'adb sideload' may finish at 47% with 'Total xfer: 1.00x' or"
  echo "    'adb: failed to read command: Success / No error / Undefined error: 0'."
  echo "    That is normal on Lineage Recovery if the phone reports completion."
  case "$label" in
    MindTheGapps*)
      echo "  - MindTheGapps is not signed with LineageOS's key: sideload will pause"
      echo "    until you tap 'Yes' / 'Continue' on the phone's"
      echo "    'Signature verification failed' prompt."
      ;;
  esac
  echo "------------------------------------------------------------"
  set +e
  adb -s "$ADB_SERIAL" sideload "$pkg_path"
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo ""
    echo "NOTE: 'adb sideload' exited with code $rc."
    echo "On Lineage Recovery for flame, stopping at 47% with 'failed to read command'"
    echo "is expected IF the phone screen shows the installation completed."
  fi
  if [ "$prompt_after" = "confirm" ]; then
    echo ""
    printf "Confirm on the phone screen that %s finished, then press Enter to continue (or Ctrl+C to abort): " "$label"
    read -r _
  fi
}

echo "============================================================"
echo "Pixel 4 (flame) CLEAN INSTALL — WIPES ALL DATA!"
echo "============================================================"
echo ""
echo "Ensuring official binaries are downloaded and verified..."
if [ "$USE_LATEST" -eq 1 ]; then
  "$SCRIPT_DIR/00_download_files.sh" --latest
else
  "$SCRIPT_DIR/00_download_files.sh"
fi

resolve_fastboot_serial "$EXPLICIT_SERIAL"
resolve_active_artifacts

echo ""
echo "Target device: $ADB_SERIAL"
echo "WARNING: This procedure executes 'Format data / factory reset'"
echo "and will ERASE all apps, accounts, and files on $ADB_SERIAL."
printf "Type WIPE-AND-INSTALL to continue: "
read -r CONFIRM
if [ "$CONFIRM" != "WIPE-AND-INSTALL" ]; then
  echo "Aborted by user."
  exit 0
fi

# Enter fastboot if currently booted in ADB
if fastboot devices 2>/dev/null | awk '{print $1}' | grep -qx "$ADB_SERIAL"; then
  echo "Device $ADB_SERIAL is already in fastboot mode."
else
  ADB_STATE="$(adb -s "$ADB_SERIAL" get-state </dev/null 2>/dev/null || true)"
  if [ "$ADB_STATE" = "device" ] || [ "$ADB_STATE" = "recovery" ]; then
    echo "Rebooting $ADB_SERIAL into bootloader..."
    adb -s "$ADB_SERIAL" reboot bootloader
    wait_for_fastboot
  else
    echo "Put the phone into bootloader mode (hold Volume Down + Power), then press Enter."
    read -r _
    wait_for_fastboot
  fi
fi

PRODUCT="$(fastboot -s "$ADB_SERIAL" getvar product 2>&1 | awk -F': ' '/product:/ {print $2; exit}' | tr -d '\r')"
if [ "$PRODUCT" != "flame" ]; then
  echo "ERROR: fastboot product is '$PRODUCT', expected 'flame'." >&2
  exit 1
fi
echo "Verified fastboot product = flame."

echo ""
echo "[1/5] Flashing dtbo.img and rebooting bootloader..."
fastboot -s "$ADB_SERIAL" flash dtbo "$DTBO_IMG"
fastboot -s "$ADB_SERIAL" reboot bootloader
wait_for_fastboot

echo ""
echo "[2/5] Flashing Lineage Recovery (boot.img)..."
fastboot -s "$ADB_SERIAL" flash boot "$BOOT_IMG"

echo ""
echo "[3/5] Enter Lineage Recovery & Format Data"
echo "On the phone bootloader menu:"
echo "  1. Use Volume keys to highlight 'Recovery mode', press Power."
echo "  2. In Lineage Recovery, select 'Factory Reset' -> 'Format data / factory reset'."
echo "  3. Return to the main menu, then select 'Apply update' -> 'Apply from ADB'."
printf "Press Enter once the phone is waiting in 'Apply from ADB': "
read -r _
wait_for_sideload

echo ""
echo "[4/5] Sideloading $(basename "$ROM_ZIP")..."
run_sideload "$ROM_ZIP" "LineageOS 24.0 (flame)" "none"

echo ""
echo "[5/5] Reboot to Recovery on new slot & Sideload MindTheGapps 17"
echo "Check the phone screen for completion:"
echo "  1. Most likely, Lineage Recovery asks:"
echo "       'Do you want to reboot to recovery to install additional packages?'"
echo "     -> Tap 'Yes'! (This confirms the ROM succeeded and switches to the new slot.)"
echo "     If it did NOT prompt and returned to the Recovery main menu,"
echo "     manually tap 'Advanced' -> 'Reboot to Recovery'."
echo "  2. Once back in Lineage Recovery on the new slot, tap:"
echo "       'Apply update' -> 'Apply from ADB'."
printf "Press Enter once the phone has rebooted into Recovery and is waiting in 'Apply from ADB' (or Ctrl+C to abort): "
read -r _
wait_for_sideload

echo ""
echo "REMINDER: During MindTheGapps sideload, the phone will pause and warn:"
echo "  'Signature verification failed' — this is EXPECTED for add-ons."
echo "Tap 'Yes' / 'Continue' on the phone screen to install it."
run_sideload "$GAPPS_ZIP" "MindTheGapps 17.0.0-arm64" "confirm"

echo ""
echo "Clean install finished! On the phone:"
echo "  1. Tap the back arrow in the top-left of Recovery -> 'Reboot system now'."
echo "  2. First boot can take 2-5 minutes; do not interrupt the boot animation."
echo "After initial setup and enabling USB debugging, run:"
echo "  $SCRIPT_DIR/04_post_upgrade_verify.sh -s $ADB_SERIAL"
echo "Optionally silence all haptics/UI sounds & disable Google -1 screen:"
echo "  $SCRIPT_DIR/05_configure_quiet_ui.sh -s $ADB_SERIAL --open-settings"
echo "Optionally apply AMOLED pure-black & battery optimizations:"
echo "  $SCRIPT_DIR/06_configure_battery.sh -s $ADB_SERIAL"
