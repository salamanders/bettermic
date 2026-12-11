#!/usr/bin/env bash
set -euo pipefail

# provision_pixel4s.sh
# Single-command multi-phone orchestrator for Pixel 4 (flame) LineageOS 24.0 provisioning.
# Auto-discovers all plugged-in Pixel 4 devices over USB (ADB + fastboot), downloads/caches
# binaries once, runs unattended phases first, guides any unavoidable recovery taps per phone,
# and applies quiet-UI, battery optimizations, and post-upgrade verification.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$ROOT_DIR/scripts"
# shellcheck source=scripts/_common.sh
. "$SCRIPTS_DIR/_common.sh"

DRY_RUN=0
USE_LATEST=0
NO_GAPPS=0
UNATTENDED_ONLY=0
DO_BACKUP=0
DISABLE_GOOGLE_APP=0
TRY_ADB_ROOT=0
CHARGE_LIMIT=90
SKIP_BATTERY=0
SKIP_QUIET_UI=0
FILTER_SERIAL=""
ASSUME_YES=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --latest)
      USE_LATEST=1
      shift
      ;;
    --no-gapps)
      NO_GAPPS=1
      shift
      ;;
    --unattended-only)
      UNATTENDED_ONLY=1
      shift
      ;;
    --backup)
      DO_BACKUP=1
      shift
      ;;
    --disable-google-app)
      DISABLE_GOOGLE_APP=1
      shift
      ;;
    --try-adb-root)
      TRY_ADB_ROOT=1
      shift
      ;;
    --charge-limit)
      [ "$#" -lt 2 ] && { echo "ERROR: --charge-limit requires a value." >&2; exit 2; }
      CHARGE_LIMIT="$2"
      shift 2
      ;;
    --skip-battery)
      SKIP_BATTERY=1
      shift
      ;;
    --skip-quiet-ui)
      SKIP_QUIET_UI=1
      shift
      ;;
    -s|--serial)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a serial." >&2; exit 2; }
      FILTER_SERIAL="$2"
      shift 2
      ;;
    -y|--yes)
      ASSUME_YES=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: provision_pixel4s.sh [OPTIONS]

Discovers all connected USB Pixel 4 (flame) phones, downloads/verifies LineageOS 24.0
(+ MindTheGapps 17 unless --no-gapps), upgrades or clean-installs each device, and
applies quiet-UI + battery settings + post-upgrade verification.

What runs 100% hands-free ("walk away"):
  - Phones already on target LineageOS 24.0 -> configured & verified directly.
  - Phones on an older 24.0 weekly build -> updated via 'adb reboot sideload-auto-reboot'.
  - Non-GApps LineageOS phones with --no-gapps -> upgraded via 'sideload-auto-reboot'.

What guides you through physical taps (one phone at a time, screen woken + terminal bell):
  - Major LineageOS upgrades with MindTheGapps (Lineage Recovery requires confirming the
    A/B slot reboot and tapping Yes on MindTheGapps' unsigned-addon prompt).
  - Clean installs from stock Android 13 / non-LineageOS (fastboot + Format Data + sideload).

Options:
  --dry-run              Scan & classify all Pixel 4s and preview 05/06 changes (read-only).
  --latest               Fetch/use newest LineageOS 24.0 + MindTheGapps release from official APIs.
  --no-gapps             Skip MindTheGapps (enables unattended upgrades on non-GApps LineageOS).
  --unattended-only      Run only zero-touch devices; skip guided phones and list them at end.
  --backup               Run 01_backup_readonly.sh before flashing each phone.
  --disable-google-app   Pass --disable-google-app to 05_configure_quiet_ui.sh.
  --try-adb-root         Pass --try-adb-root to 05_configure_quiet_ui.sh.
  --charge-limit <pct>   Pass --charge-limit <pct> to 06_configure_battery.sh (default: 90).
  --skip-battery         Skip 06_configure_battery.sh.
  --skip-quiet-ui        Skip 05_configure_quiet_ui.sh.
  -s, --serial <serial>  Restrict to a single device serial.
  -y, --yes              Skip initial fleet confirmation prompt.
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

echo "============================================================"
if [ "$DRY_RUN" -eq 1 ]; then
  echo "Pixel 4 (flame) Fleet Provisioner — DRY RUN (Read-Only)"
else
  echo "Pixel 4 (flame) Fleet Provisioner"
fi
echo "============================================================"

# ------------------------------------------------------------
# Step A: Artifact Prep (once per run)
# ------------------------------------------------------------
echo ""
echo "[Step A] Artifact check"
if [ "$DRY_RUN" -eq 1 ]; then
  if "$SCRIPTS_DIR/00_download_files.sh" --verify-only >/dev/null 2>&1; then
    echo "  [OK] Cached binaries verified."
  else
    echo "  [WARN] Binaries not cached or unverified yet (live run will download automatically)."
  fi
else
  if [ "$USE_LATEST" -eq 1 ]; then
    "$SCRIPTS_DIR/00_download_files.sh" --latest
  else
    "$SCRIPTS_DIR/00_download_files.sh"
  fi
fi

resolve_active_artifacts
TARGET_BUILD_DATE="$(basename "$ROM_ZIP" | sed -nE 's/^lineage-24\.0-([0-9]{8})-.*\.zip$/\1/p')"
echo "  Target ROM   : $(basename "$ROM_ZIP") (build date: ${TARGET_BUILD_DATE:-unknown})"
if [ "$NO_GAPPS" -eq 0 ]; then
  echo "  Target GApps : $(basename "$GAPPS_ZIP")"
else
  echo "  Target GApps : skipped (--no-gapps)"
fi

# ------------------------------------------------------------
# Step B: Multi-Device Discovery (ADB + Fastboot, flame only)
# ------------------------------------------------------------
echo ""
echo "[Step B] Discovering connected Pixel 4 (flame) devices..."

# Store records as newline-delimited lines: "serial|mode|os|locked|gapps|action"
FLEET_RECORDS=""
SEEN_SERIALS=""

add_fleet_record() {
  local rec="$1"
  if [ -n "$FLEET_RECORDS" ]; then
    FLEET_RECORDS="${FLEET_RECORDS}"$'\n'"${rec}"
  else
    FLEET_RECORDS="$rec"
  fi
}

mark_seen() {
  local s="$1"
  SEEN_SERIALS="${SEEN_SERIALS} ${s} "
}

is_seen() {
  local s="$1"
  case "$SEEN_SERIALS" in
    *" $s "*) return 0 ;;
    *) return 1 ;;
  esac
}

ADB_LIST="$(adb devices 2>/dev/null | tr -d '\r' || true)"
while IFS= read -r line <&3; do
  [ -z "$line" ] && continue
  case "$line" in
    "List of devices attached"*|\**) continue ;;
  esac
  serial="$(printf "%s\n" "$line" | awk '{print $1}')"
  state="$(printf "%s\n" "$line" | awk '{print $2}')"
  [ -z "$serial" ] && continue
  if [ -n "$FILTER_SERIAL" ] && [ "$serial" != "$FILTER_SERIAL" ]; then
    continue
  fi
  mark_seen "$serial"

  if [ "$state" = "unauthorized" ] || [ "$state" = "offline" ]; then
    add_fleet_record "${serial}|adb:${state}|unknown|unknown|unknown|OFFLINE_OR_UNAUTH"
    continue
  fi

  if [ "$state" != "device" ]; then
    # Could be recovery/sideload already; cannot read getprop reliably in sideload
    add_fleet_record "${serial}|adb:${state}|unknown|unknown|unknown|OFFLINE_OR_UNAUTH"
    continue
  fi

  dev_code="$(adb -s "$serial" shell getprop ro.product.device </dev/null 2>/dev/null | tr -d '\r' || true)"
  if [ "$dev_code" != "flame" ]; then
    echo "  [SKIP] $serial is '${dev_code:-unknown}' (not Pixel 4 'flame')."
    continue
  fi

  locked="$(adb -s "$serial" shell getprop ro.boot.flash.locked </dev/null 2>/dev/null | tr -d '\r' || true)"
  lineage_ver="$(adb -s "$serial" shell getprop ro.lineage.version </dev/null 2>/dev/null | tr -d '\r' || true)"
  android_rel="$(adb -s "$serial" shell getprop ro.build.version.release </dev/null 2>/dev/null | tr -d '\r' || true)"
  if adb -s "$serial" shell test -f /system/addon.d/30-gapps.sh </dev/null 2>/dev/null; then
    has_gapps="yes"
  else
    has_gapps="no"
  fi

  os_label="Android ${android_rel:-?}"
  if [ -n "$lineage_ver" ]; then
    os_label="Lineage ${lineage_ver}"
  fi

  action=""
  if [ "$locked" != "0" ]; then
    action="LOCKED_BOOTLOADER"
  elif [ -z "$lineage_ver" ]; then
    action="CLEAN_INSTALL_GUIDED"
  else
    case "$lineage_ver" in
      24.0-*)
        if [ -n "$TARGET_BUILD_DATE" ] && case "$lineage_ver" in 24.0-${TARGET_BUILD_DATE}*) true ;; *) false ;; esac; then
          if [ "$NO_GAPPS" -eq 1 ] && [ "$has_gapps" = "yes" ]; then
            action="CLEAN_REQUIRED_GAPPS_REMOVAL"
          else
            action="CONFIGURE_ONLY"
          fi
        elif [ "$NO_GAPPS" -eq 1 ] && [ "$has_gapps" = "yes" ]; then
          action="CLEAN_REQUIRED_GAPPS_REMOVAL"
        else
          action="UPDATE_UNATTENDED"
        fi
        ;;
      *)
        if [ "$NO_GAPPS" -eq 1 ]; then
          if [ "$has_gapps" = "yes" ]; then
            action="CLEAN_REQUIRED_GAPPS_REMOVAL"
          else
            action="UPDATE_UNATTENDED"
          fi
        else
          action="UPGRADE_GUIDED"
        fi
        ;;
    esac
  fi

  add_fleet_record "${serial}|adb:device|${os_label}|locked=${locked:-?}|gapps=${has_gapps}|${action}"
done 3<<EOF
$ADB_LIST
EOF

FB_LIST="$(fastboot devices 2>/dev/null | tr -d '\r' || true)"
while IFS= read -r line <&3; do
  [ -z "$line" ] && continue
  serial="$(printf "%s\n" "$line" | awk '{print $1}')"
  [ -z "$serial" ] && continue
  if [ -n "$FILTER_SERIAL" ] && [ "$serial" != "$FILTER_SERIAL" ]; then
    continue
  fi
  if is_seen "$serial"; then
    continue
  fi
  mark_seen "$serial"

  fb_prod="$(fastboot -s "$serial" getvar product 2>&1 | awk -F': ' '/product:/ {print $2; exit}' | tr -d '\r' || true)"
  if [ "$fb_prod" != "flame" ]; then
    echo "  [SKIP] fastboot $serial is '${fb_prod:-unknown}' (not 'flame')."
    continue
  fi
  fb_unlocked="$(fastboot -s "$serial" getvar unlocked 2>&1 | awk -F': ' '/unlocked:/ {print $2; exit}' | tr -d '\r' || true)"
  if [ "$fb_unlocked" != "yes" ]; then
    add_fleet_record "${serial}|fastboot|bootloader|locked=1|gapps=?|LOCKED_BOOTLOADER"
  else
    add_fleet_record "${serial}|fastboot|bootloader|locked=0|gapps=?|CLEAN_INSTALL_GUIDED"
  fi
done 3<<EOF
$FB_LIST
EOF

if [ -z "$FLEET_RECORDS" ]; then
  echo "No Pixel 4 (flame) devices found."
  exit 1
fi

# ------------------------------------------------------------
# Step C: Print Fleet Plan Table
# ------------------------------------------------------------
echo ""
echo "Fleet Plan:"
printf "  %-16s %-13s %-30s %-9s %-9s %s\n" "SERIAL" "STATE" "CURRENT OS" "BOOTLDR" "GAPPS" "ACTION"
printf "  %-16s %-13s %-30s %-9s %-9s %s\n" "----------------" "-------------" "------------------------------" "---------" "---------" "------------------------"

TOTAL_COUNT=0
while IFS='|' read -r s m o l g a <&3; do
  [ -z "$s" ] && continue
  TOTAL_COUNT=$((TOTAL_COUNT + 1))
  printf "  %-16s %-13s %-30s %-9s %-9s %s\n" "$s" "$m" "$o" "$l" "$g" "$a"
done 3<<EOF
$FLEET_RECORDS
EOF

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "[Dry Run] Previewing configuration scripts on online flame devices..."
  while IFS='|' read -r s m o l g a <&3; do
    [ -z "$s" ] && continue
    [ "$m" != "adb:device" ] && continue
    echo ""
    if [ "$SKIP_QUIET_UI" -eq 0 ]; then
      "$SCRIPTS_DIR/05_configure_quiet_ui.sh" -s "$s" --dry-run
    fi
    if [ "$SKIP_BATTERY" -eq 0 ]; then
      "$SCRIPTS_DIR/06_configure_battery.sh" -s "$s" --charge-limit "$CHARGE_LIMIT" --dry-run
    fi
  done 3<<EOF
$FLEET_RECORDS
EOF
  echo ""
  echo "Dry run complete. No devices were modified."
  exit 0
fi

if [ "$ASSUME_YES" -eq 0 ]; then
  echo ""
  printf "Press Enter to process %d Pixel 4 device(s) (or Ctrl+C to abort): " "$TOTAL_COUNT"
  read -r _
fi

# ------------------------------------------------------------
# Step D: Helpers for Boot Wait, Sideload, and Post-Boot Config
# ------------------------------------------------------------
RESULTS=""
ANY_FAILED=0

record_result() {
  local s="$1" act="$2" res="$3" detail="$4"
  local line="${s}|${act}|${res}|${detail}"
  if [ -n "$RESULTS" ]; then
    RESULTS="${RESULTS}"$'\n'"${line}"
  else
    RESULTS="$line"
  fi
}

wait_for_sideload_state() {
  local s="$1"
  local tries=0
  local st=""
  echo "  [$s] Waiting for ADB sideload state..."
  while [ "$tries" -lt 60 ]; do
    st="$(adb -s "$s" get-state </dev/null 2>/dev/null || true)"
    if [ "$st" = "sideload" ]; then
      echo "  [$s] In sideload state."
      return 0
    fi
    sleep 2
    tries=$((tries + 1))
  done
  return 1
}

wait_for_android_boot() {
  local s="$1"
  local tries=0
  local st="" boot_done=""
  echo "  [$s] Waiting up to 10 minutes for Android 17 to finish booting..."
  while [ "$tries" -lt 150 ]; do
    st="$(adb -s "$s" get-state </dev/null 2>/dev/null || true)"
    if [ "$st" = "device" ]; then
      boot_done="$(adb -s "$s" shell getprop sys.boot_completed </dev/null 2>/dev/null | tr -d '\r' || true)"
      if [ "$boot_done" = "1" ]; then
        sleep 5
        echo "  [$s] Boot completed."
        return 0
      fi
    fi
    sleep 4
    tries=$((tries + 1))
  done
  echo "  [$s] ERROR: Timed out waiting for Android boot (or USB debugging re-authorization)." >&2
  return 1
}

sideload_zip_safe() {
  local s="$1" zip_path="$2" label="$3"
  echo "  [$s] Sideloading $label ($(basename "$zip_path"))..."
  echo "  [$s] Note: progress often pauses 1-3 minutes at 47% while writing/verifying A/B slot."
  set +e
  adb -s "$s" sideload "$zip_path" </dev/null
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "  [$s] NOTE: 'adb sideload' exited $rc (common on Lineage Recovery at 47% even on success)."
  fi
}

post_boot_configure() {
  local s="$1"
  if [ "$SKIP_QUIET_UI" -eq 0 ]; then
    local q_args=""
    [ "$TRY_ADB_ROOT" -eq 1 ] && q_args="$q_args --try-adb-root"
    [ "$DISABLE_GOOGLE_APP" -eq 1 ] && q_args="$q_args --disable-google-app"
    # shellcheck disable=SC2086
    "$SCRIPTS_DIR/05_configure_quiet_ui.sh" -s "$s" $q_args
  fi
  if [ "$SKIP_BATTERY" -eq 0 ]; then
    "$SCRIPTS_DIR/06_configure_battery.sh" -s "$s" --charge-limit "$CHARGE_LIMIT"
  fi
  if [ "$NO_GAPPS" -eq 1 ]; then
    "$SCRIPTS_DIR/04_post_upgrade_verify.sh" -s "$s" --no-gapps
  else
    "$SCRIPTS_DIR/04_post_upgrade_verify.sh" -s "$s"
  fi
}

maybe_backup() {
  local s="$1"
  if [ "$DO_BACKUP" -eq 1 ]; then
    echo "  [$s] Running read-only backup..."
    "$SCRIPTS_DIR/01_backup_readonly.sh" -s "$s"
  fi
}

wake_and_alert() {
  local s="$1"
  adb -s "$s" shell input keyevent KEYCODE_WAKEUP </dev/null 2>/dev/null || true
  printf '\a'
}

# ------------------------------------------------------------
# Step E: Phase 1 — Unattended Devices
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo "Phase 1: Unattended Provisioning (Zero Human Taps)"
echo "============================================================"

while IFS='|' read -r s m o l g a <&3; do
  [ -z "$s" ] && continue
  case "$a" in
    CONFIGURE_ONLY)
      echo ""
      echo "--- [$s] Configure & Verify (already on target 24.0) ---"
      if post_boot_configure "$s"; then
        record_result "$s" "$a" "OK" "Configured and verified"
      else
        record_result "$s" "$a" "FAILED" "Configuration/verify failed"
        ANY_FAILED=1
      fi
      ;;
    UPDATE_UNATTENDED)
      echo ""
      echo "--- [$s] Unattended Sideload Update ($o -> 24.0) ---"
      maybe_backup "$s"
      adb -s "$s" reboot sideload-auto-reboot </dev/null
      if ! wait_for_sideload_state "$s"; then
        record_result "$s" "$a" "FAILED" "Never entered sideload mode"
        ANY_FAILED=1
        continue
      fi
      sideload_zip_safe "$s" "$ROM_ZIP" "LineageOS 24.0"
      if wait_for_android_boot "$s" && post_boot_configure "$s"; then
        record_result "$s" "$a" "OK" "Updated unattended and verified"
      else
        record_result "$s" "$a" "FAILED" "Post-update boot or verification failed"
        ANY_FAILED=1
      fi
      ;;
  esac
done 3<<EOF
$FLEET_RECORDS
EOF

# ------------------------------------------------------------
# Step E: Phase 2 — Guided Devices & Remediation
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo "Phase 2: Guided Devices & Status Checks"
echo "============================================================"

while IFS='|' read -r s m o l g a <&3; do
  [ -z "$s" ] && continue
  case "$a" in
    CONFIGURE_ONLY|UPDATE_UNATTENDED)
      continue
      ;;
    UPGRADE_GUIDED)
      if [ "$UNATTENDED_ONLY" -eq 1 ]; then
        record_result "$s" "$a" "SKIPPED" "Requires Recovery taps (--unattended-only)"
        continue
      fi
      echo ""
      echo "--- [$s] Guided Major Upgrade ($o -> 24.0 + MindTheGapps 17) ---"
      wake_and_alert "$s"
      maybe_backup "$s"
      adb -s "$s" reboot sideload </dev/null
      if ! wait_for_sideload_state "$s"; then
        echo "  [$s] Put phone in 'Apply update -> Apply from ADB' and press Enter (or Ctrl+C to skip):"
        read -r _
        if ! wait_for_sideload_state "$s"; then
          record_result "$s" "$a" "FAILED" "Could not enter sideload state"
          ANY_FAILED=1
          continue
        fi
      fi
      sideload_zip_safe "$s" "$ROM_ZIP" "LineageOS 24.0"
      echo ""
      echo "  [$s] ACTION ON THIS PHONE (screen woken):"
      echo "    1. Tap 'Yes' on 'Do you want to reboot to recovery to install additional packages?'"
      echo "       (Or 'Advanced' -> 'Reboot to Recovery' if not prompted.)"
      echo "    2. Tap 'Apply update' -> 'Apply from ADB'."
      printf "  [%s] Press Enter once in 'Apply from ADB' on the new slot: " "$s"
      read -r _
      if ! wait_for_sideload_state "$s"; then
        record_result "$s" "$a" "FAILED" "Did not reach sideload on new slot"
        ANY_FAILED=1
        continue
      fi
      echo "  [$s] REMINDER: Tap 'Yes' / 'Continue' on 'Signature verification failed' for MindTheGapps."
      sideload_zip_safe "$s" "$GAPPS_ZIP" "MindTheGapps 17.0.0-arm64"
      echo ""
      echo "  [$s] Tap the back arrow (top-left) -> 'Reboot system now'."
      if wait_for_android_boot "$s" && post_boot_configure "$s"; then
        record_result "$s" "$a" "OK" "Upgraded, configured, and verified"
      else
        record_result "$s" "$a" "FAILED" "Boot or post-upgrade verify failed"
        ANY_FAILED=1
      fi
      ;;
    CLEAN_INSTALL_GUIDED)
      if [ "$UNATTENDED_ONLY" -eq 1 ]; then
        record_result "$s" "$a" "SKIPPED" "Clean install wipes data (--unattended-only)"
        continue
      fi
      echo ""
      echo "--- [$s] Guided Clean Install (WIPES /data) ---"
      [ "$m" = "adb:device" ] && wake_and_alert "$s"
      echo "  [$s] Handing off to 03_clean_install_fallback.sh..."
      if "$SCRIPTS_DIR/03_clean_install_fallback.sh" -s "$s"; then
        echo "  [$s] Complete Setup Wizard on the phone and enable USB debugging."
        printf "  [%s] Press Enter once USB debugging is authorized on %s: " "$s" "$s"
        read -r _
        if wait_for_android_boot "$s" && post_boot_configure "$s"; then
          record_result "$s" "$a" "OK" "Clean installed, configured, and verified"
        else
          record_result "$s" "$a" "FAILED" "Post-install verify failed"
          ANY_FAILED=1
        fi
      else
        record_result "$s" "$a" "FAILED" "Clean install script failed/aborted"
        ANY_FAILED=1
      fi
      ;;
    LOCKED_BOOTLOADER)
      echo "  [$s] SKIPPED: Bootloader is locked. Enable OEM Unlocking in Developer Options, boot fastboot, and run: fastboot -s $s flashing unlock"
      record_result "$s" "$a" "SKIPPED" "Bootloader locked"
      ;;
    OFFLINE_OR_UNAUTH)
      echo "  [$s] SKIPPED: Device is '$m'. Unlock screen and tap 'Allow USB debugging' (or exit recovery/sideload)."
      record_result "$s" "$a" "SKIPPED" "Device state: $m"
      ;;
    CLEAN_REQUIRED_GAPPS_REMOVAL)
      echo "  [$s] SKIPPED: Has MindTheGapps installed, and --no-gapps cannot dirty-remove GApps. Re-run without --no-gapps, or use ./scripts/03_clean_install_fallback.sh -s $s to wipe."
      record_result "$s" "$a" "SKIPPED" "Clean wipe required to remove GApps"
      ;;
  esac
done 3<<EOF
$FLEET_RECORDS
EOF

# ------------------------------------------------------------
# Step F: Final Fleet Summary
# ------------------------------------------------------------
echo ""
echo "============================================================"
echo "Fleet Summary"
echo "============================================================"
printf "  %-16s %-28s %-8s %s\n" "SERIAL" "PLANNED ACTION" "RESULT" "DETAILS"
printf "  %-16s %-28s %-8s %s\n" "----------------" "----------------------------" "--------" "----------------------------------------"
while IFS='|' read -r s act res detail <&3; do
  [ -z "$s" ] && continue
  printf "  %-16s %-28s %-8s %s\n" "$s" "$act" "$res" "$detail"
done 3<<EOF
$RESULTS
EOF

if [ "$ANY_FAILED" -ne 0 ]; then
  exit 1
fi
exit 0
