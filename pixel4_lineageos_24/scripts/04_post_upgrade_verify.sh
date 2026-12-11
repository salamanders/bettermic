#!/usr/bin/env bash
set -euo pipefail

# 04_post_upgrade_verify.sh
# 100% read-only verification after upgrading or clean-installing LineageOS 24.0 on Pixel 4 (flame).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
. "$SCRIPT_DIR/_common.sh"

EXPLICIT_SERIAL=""
NO_GAPPS=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    -s|--serial)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a serial." >&2; exit 2; }
      EXPLICIT_SERIAL="$2"
      shift 2
      ;;
    --no-gapps)
      NO_GAPPS=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: 04_post_upgrade_verify.sh [OPTIONS]

Verifies LineageOS 24.0 (Android 17), Face Unlock, Bluetooth Audio AIDL HAL,
and MindTheGapps 17 on a Pixel 4 (flame) and saves a device_snapshot_after_<serial>.txt.

Options:
  -s, --serial <serial>  Target ADB device serial (auto-detected if 1 device connected).
  --no-gapps             Skip MindTheGapps presence check (for non-GApps builds).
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

resolve_adb_serial "$EXPLICIT_SERIAL"
require_flame_adb

OUT_FILE="$ROOT_DIR/device_snapshot_after_${ADB_SERIAL}.txt"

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

echo "============================================================"
echo "Pixel 4 (flame) Post-Upgrade Verification (Read-Only)"
echo "Device : $ADB_SERIAL"
echo "============================================================"

DEV_CODE="$(adb -s "$ADB_SERIAL" shell getprop ro.product.device </dev/null 2>/dev/null | tr -d '\r')"
LINEAGE_VER="$(adb -s "$ADB_SERIAL" shell getprop ro.lineage.version </dev/null 2>/dev/null | tr -d '\r')"
ANDROID_REL="$(adb -s "$ADB_SERIAL" shell getprop ro.build.version.release </dev/null 2>/dev/null | tr -d '\r')"
ANDROID_SDK="$(adb -s "$ADB_SERIAL" shell getprop ro.build.version.sdk </dev/null 2>/dev/null | tr -d '\r')"
SEC_PATCH="$(adb -s "$ADB_SERIAL" shell getprop ro.build.version.security_patch </dev/null 2>/dev/null | tr -d '\r')"
KERNEL_REL="$(adb -s "$ADB_SERIAL" shell uname -r </dev/null 2>/dev/null | tr -d '\r')"
SLOT_SUFFIX="$(adb -s "$ADB_SERIAL" shell getprop ro.boot.slot_suffix </dev/null 2>/dev/null | tr -d '\r')"
FEATURES="$(adb -s "$ADB_SERIAL" shell pm list features </dev/null 2>/dev/null | tr -d '\r')"
LSHAL_OUT="$(adb -s "$ADB_SERIAL" shell lshal </dev/null 2>/dev/null | tr -d '\r' || true)"
SVC_LIST="$(adb -s "$ADB_SERIAL" shell service list </dev/null 2>/dev/null | tr -d '\r' || true)"
USER_PKGS="$(adb -s "$ADB_SERIAL" shell pm list packages -3 </dev/null 2>/dev/null | tr -d '\r' | sort)"
ALL_PKGS="$(adb -s "$ADB_SERIAL" shell pm list packages </dev/null 2>/dev/null | tr -d '\r')"

[ "$DEV_CODE" = "flame" ] && pass "ro.product.device = flame" || fail "ro.product.device = '$DEV_CODE' (expected flame)"

case "$LINEAGE_VER" in
  24.0-*) pass "ro.lineage.version = $LINEAGE_VER" ;;
  *)      fail "ro.lineage.version = '$LINEAGE_VER' (expected 24.0-*)" ;;
esac

[ "$ANDROID_REL" = "17" ] && pass "Android release = 17" || fail "Android release = '$ANDROID_REL' (expected 17)"
[ "$ANDROID_SDK" = "37" ] && pass "Android SDK = 37" || fail "Android SDK = '$ANDROID_SDK' (expected 37)"

if [ -n "$SEC_PATCH" ] && awk -v p="$SEC_PATCH" 'BEGIN{exit (p >= "2026-12-01") ? 0 : 1}'; then
  pass "Security patch = $SEC_PATCH (>= 2026-12-01)"
else
  warn "Security patch = '${SEC_PATCH:-unknown}' (expected >= 2026-12-01)"
fi

case "$KERNEL_REL" in
  4.14.*) pass "Kernel = $KERNEL_REL" ;;
  *)      fail "Kernel = '$KERNEL_REL' (expected 4.14.*)" ;;
esac

if printf "%s\n" "$FEATURES" | grep -q "android.hardware.biometrics.face"; then
  pass "Feature android.hardware.biometrics.face is present (3D Face Unlock enabled)"
else
  fail "Feature android.hardware.biometrics.face missing"
fi

if printf "%s\n%s\n" "$LSHAL_OUT" "$SVC_LIST" | grep -qiE "android\.hardware\.bluetooth\.audio.*(IBluetoothAudioProviderFactory|aidl)|bluetooth\.audio.*default"; then
  pass "Bluetooth Audio AIDL HAL detected"
else
  warn "Bluetooth Audio AIDL HAL not matched in lshal/service list (check $(basename "$OUT_FILE"))"
fi

if [ "$NO_GAPPS" -eq 1 ]; then
  echo "  [INFO] MindTheGapps check skipped (--no-gapps)"
elif printf "%s\n" "$ALL_PKGS" | grep -qx "package:com.google.android.gms" && \
     printf "%s\n" "$ALL_PKGS" | grep -qx "package:com.android.vending" && \
     adb -s "$ADB_SERIAL" shell test -f /system/addon.d/30-gapps.sh </dev/null 2>/dev/null; then
  pass "MindTheGapps active (GmsCore + Play Store + /system/addon.d/30-gapps.sh)"
else
  fail "MindTheGapps components missing (check GmsCore / Play Store / 30-gapps.sh)"
fi

CHECK_PKGS="${EXPECTED_PACKAGES:-com.bettermic.recorder}"
for pkg in $CHECK_PKGS; do
  if printf "%s\n" "$USER_PKGS" | grep -qx "package:$pkg"; then
    pass "Expected app present: $pkg"
  else
    echo "  [INFO] App not installed yet: $pkg (reinstall if clean-installed)"
  fi
done

{
  echo "=== POST-UPGRADE SNAPSHOT (READ-ONLY) ==="
  echo "Host timestamp: $(date -u '+%Y-%m-%dT%H:%M:%SZ') / local: $(date)"
  echo "ADB serial: $ADB_SERIAL"
  echo "Active slot: $SLOT_SUFFIX"
  echo ""
  echo "=== UNAME ==="
  adb -s "$ADB_SERIAL" shell uname -a </dev/null | tr -d '\r'
  echo ""
  echo "=== KEY GETPROP ==="
  adb -s "$ADB_SERIAL" shell getprop </dev/null | tr -d '\r' | grep -iE "^\[(ro\.lineage\.|ro\.build\.|ro\.bootloader|gsm\.version\.baseband|ro\.vendor\.build\.security_patch|ro\.boot\.slot_suffix|ro\.boot\.flash\.locked|ro\.com\.google\.gmsversion|ro\.product\.device)"
  echo ""
  echo "=== USER PACKAGES ==="
  printf "%s\n" "$USER_PKGS"
  echo ""
  echo "=== /system/addon.d/ ==="
  adb -s "$ADB_SERIAL" shell ls -la /system/addon.d/ </dev/null | tr -d '\r'
  echo ""
  echo "=== BIOMETRIC / AUDIO FEATURES ==="
  printf "%s\n" "$FEATURES" | grep -iE "(biometric|face|audio|bluetooth)"
  echo ""
  echo "=== BLUETOOTH AUDIO HAL CHECK ==="
  printf "%s\n" "$SVC_LIST" | grep -i "bluetooth" || true
  printf "%s\n" "$LSHAL_OUT" | grep -i "bluetooth\.audio" || true
} > "$OUT_FILE"

echo ""
echo "Saved full post-upgrade snapshot: $OUT_FILE"
echo "============================================================"
printf "Post-Upgrade Summary: %d PASS, %d WARN, %d FAIL\n" "$PASS_COUNT" "$WARN_COUNT" "$FAIL_COUNT"
echo "============================================================"

if [ "$FAIL_COUNT" -gt 0 ]; then
  exit 1
fi
exit 0
