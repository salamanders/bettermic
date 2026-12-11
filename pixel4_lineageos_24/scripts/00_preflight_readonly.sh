#!/usr/bin/env bash
set -euo pipefail

# 00_preflight_readonly.sh
# Read-only preflight check for Pixel 4 (flame) LineageOS 24.0 provisioning.
# Never modifies, reboots, or writes to the phone.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
. "$SCRIPT_DIR/_common.sh"

EXPLICIT_SERIAL=""
DO_DOWNLOAD=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    -s|--serial)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a serial." >&2; exit 2; }
      EXPLICIT_SERIAL="$2"
      shift 2
      ;;
    --download)
      DO_DOWNLOAD=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: 00_preflight_readonly.sh [OPTIONS]

Read-only host tool, artifact checksum, and device preflight check for Pixel 4 (flame).

Options:
  -s, --serial <serial>  Target ADB device serial (auto-detected if 1 device connected).
  --download             Download missing artifacts first via 00_download_files.sh.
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

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf "[PASS] %s\n" "$1"
}

warn() {
  WARN_COUNT=$((WARN_COUNT + 1))
  printf "[WARN] %s\n" "$1"
}

fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf "[FAIL] %s\n" "$1"
}

if ! resolve_adb_serial "$EXPLICIT_SERIAL"; then
  exit 1
fi

echo "============================================================"
echo "Pixel 4 (flame) LineageOS 24.0 — Read-Only Preflight"
echo "Staging dir : $ROOT_DIR"
echo "Target ADB  : $ADB_SERIAL"
echo "============================================================"

# 1. Host tools
for tool in adb fastboot curl python3; do
  if command -v "$tool" >/dev/null 2>&1; then
    ver="$("$tool" --version 2>&1 | head -n 1)"
    pass "Tool '$tool' found ($ver)"
  else
    fail "Missing required host tool: $tool"
  fi
done

if sha_bin="$(sha256_tool 2>/dev/null)"; then
  pass "Checksum tool found ($sha_bin)"
else
  fail "Missing checksum tool (need shasum or sha256sum)"
fi

# 2. Artifacts & Checksums
echo ""
echo "--- Artifact Checksums ---"
if [ "$DO_DOWNLOAD" -eq 1 ]; then
  "$SCRIPT_DIR/00_download_files.sh"
fi

resolve_active_artifacts
if [ ! -f "$ACTIVE_CHECKSUMS" ]; then
  fail "Missing checksum manifest: $ACTIVE_CHECKSUMS"
elif sha256_check_file "$ACTIVE_CHECKSUMS"; then
  pass "All 6 files in files/ verified against $(basename "$ACTIVE_CHECKSUMS")"
else
  warn "Artifacts missing or unverified — run ./scripts/00_download_files.sh (02/03 also auto-download)"
fi

# 3. ADB device checks (strictly read-only)
echo ""
echo "--- Connected Device (Read-Only) ---"
ADB_STATE="$(adb -s "$ADB_SERIAL" get-state </dev/null 2>/dev/null || true)"
if [ "$ADB_STATE" != "device" ]; then
  fail "Device '$ADB_SERIAL' not in 'device' state (got: '${ADB_STATE:-not connected}')"
else
  pass "ADB device '$ADB_SERIAL' is online (state=device)"

  DEV_CODE="$(adb -s "$ADB_SERIAL" shell getprop ro.product.device </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$DEV_CODE" = "flame" ]; then
    pass "ro.product.device = flame"
  else
    fail "Unexpected ro.product.device = '$DEV_CODE' (expected 'flame')"
  fi

  FLASH_LOCKED="$(adb -s "$ADB_SERIAL" shell getprop ro.boot.flash.locked </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$FLASH_LOCKED" = "0" ]; then
    pass "Bootloader unlocked (ro.boot.flash.locked = 0)"
  else
    warn "Bootloader appears locked (ro.boot.flash.locked = '$FLASH_LOCKED') — unlock in fastboot before flashing"
  fi

  BATT_LEVEL="$(adb -s "$ADB_SERIAL" shell dumpsys battery </dev/null 2>/dev/null | awk -F': ' '/^[[:space:]]*level:/ {print $2; exit}' | tr -d '\r')"
  if [ -n "$BATT_LEVEL" ]; then
    if [ "$BATT_LEVEL" -ge 50 ] 2>/dev/null; then
      pass "Battery level = ${BATT_LEVEL}% (>= 50%)"
    else
      warn "Battery level = ${BATT_LEVEL}% (< 50%; charge above 50% before flashing)"
    fi
  else
    warn "Could not determine battery level"
  fi

  LINEAGE_VER="$(adb -s "$ADB_SERIAL" shell getprop ro.lineage.version </dev/null 2>/dev/null | tr -d '\r')"
  ANDROID_REL="$(adb -s "$ADB_SERIAL" shell getprop ro.build.version.release </dev/null 2>/dev/null | tr -d '\r')"
  SEC_PATCH="$(adb -s "$ADB_SERIAL" shell getprop ro.build.version.security_patch </dev/null 2>/dev/null | tr -d '\r')"
  KERNEL_REL="$(adb -s "$ADB_SERIAL" shell uname -r </dev/null 2>/dev/null | tr -d '\r')"
  SLOT_SUFFIX="$(adb -s "$ADB_SERIAL" shell getprop ro.boot.slot_suffix </dev/null 2>/dev/null | tr -d '\r')"
  BOOTLOADER="$(adb -s "$ADB_SERIAL" shell getprop ro.bootloader </dev/null 2>/dev/null | tr -d '\r')"
  BASEBAND="$(adb -s "$ADB_SERIAL" shell getprop gsm.version.baseband </dev/null 2>/dev/null | tr -d '\r')"
  VENDOR_PATCH="$(adb -s "$ADB_SERIAL" shell getprop ro.vendor.build.security_patch </dev/null 2>/dev/null | tr -d '\r')"
  DATA_AVAIL="$(adb -s "$ADB_SERIAL" shell df -h /data </dev/null 2>/dev/null | awk 'NR==2 {print $4 " free of " $2 " (" $5 " used)"}' | tr -d '\r')"

  echo "  Android release   : ${ANDROID_REL:-unknown}"
  echo "  LineageOS version : ${LINEAGE_VER:-none (stock or other ROM)}"
  echo "  OS security patch : ${SEC_PATCH:-unknown}"
  echo "  Kernel            : ${KERNEL_REL:-unknown}"
  echo "  Active A/B slot   : ${SLOT_SUFFIX:-unknown}"
  echo "  Bootloader        : ${BOOTLOADER:-unknown}"
  echo "  Baseband          : ${BASEBAND:-unknown}"
  echo "  Vendor patch      : ${VENDOR_PATCH:-unknown}"
  echo "  /data storage     : ${DATA_AVAIL:-unknown}"

  if [ "$BOOTLOADER" = "c2f2-0.5-8906123" ]; then
    pass "Bootloader matches final Android 13 stock firmware (c2f2-0.5-8906123)"
  else
    warn "Bootloader '$BOOTLOADER' differs from final Android 13 TP1A.221005.002.B2 (c2f2-0.5-8906123); update stock firmware to Android 13 first if needed"
  fi

  if [ "$BASEBAND" = "g8150-00123-220708-B-8810441" ]; then
    pass "Baseband matches final Android 13 stock firmware (g8150-00123-220708-B-8810441)"
  else
    warn "Baseband '$BASEBAND' differs from final Android 13 TP1A.221005.002.B2 (g8150-00123-220708-B-8810441)"
  fi

  if [ -n "$LINEAGE_VER" ]; then
    pass "Official LineageOS detected ($LINEAGE_VER) — eligible for dirty upgrade via 02_upgrade_sideload.sh"
  else
    warn "Not currently on LineageOS — use 03_clean_install_fallback.sh (first-time clean install)"
  fi

  if adb -s "$ADB_SERIAL" shell test -f /system/addon.d/30-gapps.sh </dev/null 2>/dev/null; then
    pass "GApps detected (/system/addon.d/30-gapps.sh) — MindTheGapps 17 MUST be sideloaded before first boot"
  else
    echo "  [INFO] No /system/addon.d/30-gapps.sh found (clean install or non-GApps build)"
  fi
fi

echo ""
echo "============================================================"
printf "Preflight Summary: %d PASS, %d WARN, %d FAIL\n" "$PASS_COUNT" "$WARN_COUNT" "$FAIL_COUNT"
echo "============================================================"

if [ "$FAIL_COUNT" -gt 0 ]; then
  exit 1
fi
exit 0
