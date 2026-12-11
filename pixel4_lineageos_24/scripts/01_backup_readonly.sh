#!/usr/bin/env bash
set -euo pipefail

# 01_backup_readonly.sh
# 100% read-only backup from a Pixel 4 (flame) via ADB into backups/pre-upgrade-<serial>-<timestamp>/.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
. "$SCRIPT_DIR/_common.sh"

EXPLICIT_SERIAL=""
INCLUDE_ANDROID_DATA=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    -s|--serial)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a serial." >&2; exit 2; }
      EXPLICIT_SERIAL="$2"
      shift 2
      ;;
    --include-android-data)
      INCLUDE_ANDROID_DATA=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: 01_backup_readonly.sh [OPTIONS]

Creates a read-only local backup of props, settings, user APKs, and /sdcard media.

Options:
  -s, --serial <serial>    Target ADB device serial (auto-detected if 1 device connected).
  --include-android-data   Also pull /sdcard/Android/data.
  -h, --help               Show this help message.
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

STAMP="$(date '+%Y%m%d-%H%M%S')"
BACKUP_DIR="$ROOT_DIR/backups/pre-upgrade-${ADB_SERIAL}-${STAMP}"
mkdir -p "$BACKUP_DIR/apks" "$BACKUP_DIR/sdcard"

echo "============================================================"
echo "Pixel 4 (flame) Read-Only Backup"
echo "Device : $ADB_SERIAL"
echo "Target : $BACKUP_DIR"
echo "============================================================"

echo "[1/4] Dumping system metadata and settings..."
adb -s "$ADB_SERIAL" shell getprop </dev/null | tr -d '\r' > "$BACKUP_DIR/getprop.txt"
adb -s "$ADB_SERIAL" shell pm list packages -3 -f </dev/null | tr -d '\r' | sort > "$BACKUP_DIR/packages_third_party.txt"
adb -s "$ADB_SERIAL" shell settings list system </dev/null | tr -d '\r' > "$BACKUP_DIR/settings_system.txt"
adb -s "$ADB_SERIAL" shell settings list secure </dev/null | tr -d '\r' > "$BACKUP_DIR/settings_secure.txt"
adb -s "$ADB_SERIAL" shell settings list global </dev/null | tr -d '\r' > "$BACKUP_DIR/settings_global.txt"
adb -s "$ADB_SERIAL" shell ls -laR /sdcard/ </dev/null 2>/dev/null | tr -d '\r' > "$BACKUP_DIR/sdcard_listing.txt" || true

echo "[2/4] Pulling user-installed APKs..."
USER_PKGS="$(adb -s "$ADB_SERIAL" shell pm list packages -3 </dev/null | tr -d '\r' | sort)"
while IFS= read -r line <&3; do
  [ -z "$line" ] && continue
  pkg="${line#package:}"
  [ -z "$pkg" ] && continue
  apk_paths="$(adb -s "$ADB_SERIAL" shell pm path "$pkg" </dev/null 2>/dev/null | tr -d '\r' | sed 's/^package://')"
  if [ -n "$apk_paths" ]; then
    pkg_dir="$BACKUP_DIR/apks/$pkg"
    mkdir -p "$pkg_dir"
    while IFS= read -r apk_path <&4; do
      [ -z "$apk_path" ] && continue
      echo "  pulling $pkg -> $(basename "$apk_path")"
      adb -s "$ADB_SERIAL" pull "$apk_path" "$pkg_dir/" </dev/null >/dev/null
    done 4<<EOF
$apk_paths
EOF
  fi
done 3<<EOF
$USER_PKGS
EOF

echo "[3/4] Pulling non-empty user media folders from /sdcard..."
MEDIA_DIRS="DCIM Documents Download Movies Music Pictures Podcasts Recordings Ringtones"
for d in $MEDIA_DIRS; do
  has_files="$(adb -s "$ADB_SERIAL" shell "ls -A /sdcard/$d 2>/dev/null | head -n 1" </dev/null | tr -d '\r')"
  if [ -n "$has_files" ]; then
    echo "  pulling /sdcard/$d ..."
    adb -s "$ADB_SERIAL" pull "/sdcard/$d" "$BACKUP_DIR/sdcard/" </dev/null
  else
    echo "  skipping /sdcard/$d (empty)"
  fi
done

echo "[4/4] Checking /sdcard/Android/data..."
if [ "$INCLUDE_ANDROID_DATA" -eq 1 ]; then
  echo "  pulling /sdcard/Android/data (--include-android-data specified)..."
  mkdir -p "$BACKUP_DIR/sdcard/Android"
  adb -s "$ADB_SERIAL" pull "/sdcard/Android/data" "$BACKUP_DIR/sdcard/Android/" </dev/null
else
  echo "  skipped /sdcard/Android/data (pass --include-android-data if needed)"
fi

echo ""
echo "Backup complete: $BACKUP_DIR"
du -sh "$BACKUP_DIR"
