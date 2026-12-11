#!/usr/bin/env bash
set -euo pipefail

# 02_upgrade_sideload.sh
# Guided official LineageOS -> 24.0 + MindTheGapps 17 sideload upgrade for Pixel 4 (flame).
# Automatically downloads/verifies required binaries on demand and preserves /data.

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
Usage: 02_upgrade_sideload.sh [OPTIONS]

Guided official LineageOS -> 24.0 + MindTheGapps 17 sideload upgrade for Pixel 4 (flame).
Downloads and verifies ROM/GApps binaries automatically if not already cached.

Options:
  -s, --serial <serial>  Target ADB device serial (auto-detected if 1 device connected).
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
  echo ""
  echo "Timed out waiting automatically for sideload state."
  echo "Make sure the phone is on 'Apply update -> Apply from ADB', then press Enter to re-check (or Ctrl+C to abort)."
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
echo "Pixel 4 (flame) Guided Upgrade: LineageOS -> 24.0"
echo "============================================================"
echo ""
echo "Ensuring official binaries are downloaded and verified..."
if [ "$USE_LATEST" -eq 1 ]; then
  "$SCRIPT_DIR/00_download_files.sh" --latest
else
  "$SCRIPT_DIR/00_download_files.sh"
fi

resolve_adb_serial "$EXPLICIT_SERIAL"
resolve_active_artifacts

echo ""
echo "Running read-only preflight..."
"$SCRIPT_DIR/00_preflight_readonly.sh" -s "$ADB_SERIAL"

echo ""
echo "------------------------------------------------------------"
echo "IMPORTANT BEFORE YOU PROCEED:"
echo "  1. Stop any active ADB test/recording sessions on $ADB_SERIAL."
echo "  2. Run ./scripts/01_backup_readonly.sh -s $ADB_SERIAL first if you need a backup."
echo "  3. Skipping an intermediate Android major version preserves /data on"
echo "     official-to-official upgrades, but if you hit boot or GMS issues,"
echo "     use ./scripts/03_clean_install_fallback.sh -s $ADB_SERIAL."
echo "  4. Known flame quirk: 'adb reboot sideload' may show a blank/black"
echo "     screen while sideload mode is active — do not unplug."
echo "------------------------------------------------------------"
printf "Type YES to begin the upgrade on %s: " "$ADB_SERIAL"
read -r CONFIRM
if [ "$CONFIRM" != "YES" ]; then
  echo "Aborted by user."
  exit 0
fi

echo ""
echo "[Step 1/4] Rebooting $ADB_SERIAL into Lineage Recovery sideload mode..."
adb -s "$ADB_SERIAL" reboot sideload
wait_for_sideload

echo ""
echo "[Step 2/4] Sideloading $(basename "$ROM_ZIP")..."
run_sideload "$ROM_ZIP" "LineageOS 24.0 (flame)" "none"

echo ""
echo "[Step 3/4] CRITICAL A/B Slot Switch + MindTheGapps 17 (DO NOT REBOOT TO SYSTEM YET!)"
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
echo "[Step 4/4] Finalize Reboot"
echo "On the phone:"
echo "  1. Tap the back arrow in the top-left of Recovery."
echo "  2. Tap 'Reboot system now'."
echo "  3. First boot can take 2-5 minutes; do not interrupt the boot animation."
echo ""
echo "Once Android 17 finishes booting, unlock the phone, approve/enable USB debugging"
echo "if prompted, and run:"
echo "  $SCRIPT_DIR/04_post_upgrade_verify.sh -s $ADB_SERIAL"
echo "Optionally silence all haptics/UI sounds & disable Google -1 screen:"
echo "  $SCRIPT_DIR/05_configure_quiet_ui.sh -s $ADB_SERIAL --open-settings"
echo "Optionally apply AMOLED pure-black & battery optimizations:"
echo "  $SCRIPT_DIR/06_configure_battery.sh -s $ADB_SERIAL"
