#!/usr/bin/env bash
# Shared Bash 3.2-compatible helpers for Pixel 4 (flame) LineageOS 24.0 scripts.

COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$COMMON_DIR"
ROOT_DIR="$(cd "${COMMON_DIR}/.." && pwd)"
FILES_DIR="$ROOT_DIR/files"

sha256_tool() {
  if command -v shasum >/dev/null 2>&1; then
    echo "shasum"
  elif command -v sha256sum >/dev/null 2>&1; then
    echo "sha256sum"
  else
    return 1
  fi
}

sha256_file() {
  local target="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$target" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$target" | awk '{print $1}'
  else
    echo "ERROR: Neither shasum nor sha256sum found." >&2
    return 1
  fi
}

sha256_check_file() {
  local manifest="$1"
  if [ ! -f "$manifest" ]; then
    echo "ERROR: Checksum manifest not found: $manifest" >&2
    return 1
  fi
  if command -v shasum >/dev/null 2>&1; then
    (cd "$ROOT_DIR" && shasum -a 256 -c "$manifest")
  elif command -v sha256sum >/dev/null 2>&1; then
    (cd "$ROOT_DIR" && sha256sum -c "$manifest")
  else
    echo "ERROR: Neither shasum nor sha256sum found." >&2
    return 1
  fi
}

# Resolves ADB_SERIAL from: explicit arg > ADB_SERIAL env > single attached ADB device.
# Sets global ADB_SERIAL.
resolve_adb_serial() {
  local explicit="${1:-}"
  if [ -n "$explicit" ]; then
    ADB_SERIAL="$explicit"
    return 0
  fi
  if [ -n "${ADB_SERIAL:-}" ]; then
    return 0
  fi

  local serials=""
  local count=0
  local line serial state
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    case "$line" in
      "List of devices attached"*) continue ;;
      \**) continue ;;
    esac
    serial="$(printf "%s\n" "$line" | awk '{print $1}')"
    state="$(printf "%s\n" "$line" | awk '{print $2}')"
    case "$state" in
      device|recovery|sideload)
        if [ -n "$serials" ]; then
          serials="${serials}"$'\n'"${serial}"
        else
          serials="$serial"
        fi
        count=$((count + 1))
        ;;
    esac
  done <<EOF
$(adb devices 2>/dev/null | tr -d '\r')
EOF

  if [ "$count" -eq 0 ]; then
    echo "ERROR: No ADB device in device/recovery/sideload state detected." >&2
    echo "Connect a Pixel 4 (flame) with USB debugging enabled, or check 'adb devices -l'." >&2
    return 1
  elif [ "$count" -gt 1 ]; then
    echo "ERROR: Multiple ADB devices detected ($count). Specify one with '-s <serial>' or 'ADB_SERIAL=<serial>':" >&2
    adb devices -l >&2
    return 1
  fi

  ADB_SERIAL="$serials"
  return 0
}

# Resolves fastboot/ADB serial from: explicit arg > ADB_SERIAL env > single fastboot or ADB device.
# Sets global ADB_SERIAL.
resolve_fastboot_serial() {
  local explicit="${1:-}"
  if [ -n "$explicit" ]; then
    ADB_SERIAL="$explicit"
    return 0
  fi
  if [ -n "${ADB_SERIAL:-}" ]; then
    return 0
  fi

  local fb_serials=""
  local fb_count=0
  local line serial
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    serial="$(printf "%s\n" "$line" | awk '{print $1}')"
    [ -z "$serial" ] && continue
    if [ -n "$fb_serials" ]; then
      fb_serials="${fb_serials}"$'\n'"${serial}"
    else
      fb_serials="$serial"
    fi
    fb_count=$((fb_count + 1))
  done <<EOF
$(fastboot devices 2>/dev/null | tr -d '\r')
EOF

  if [ "$fb_count" -eq 1 ]; then
    ADB_SERIAL="$fb_serials"
    return 0
  elif [ "$fb_count" -gt 1 ]; then
    echo "ERROR: Multiple fastboot devices detected ($fb_count). Specify one with '-s <serial>' or 'ADB_SERIAL=<serial>':" >&2
    fastboot devices >&2
    return 1
  fi

  resolve_adb_serial ""
}

require_flame_adb() {
  local state dev_code
  state="$(adb -s "$ADB_SERIAL" get-state </dev/null 2>/dev/null | tr -d '\r' || true)"
  if [ "$state" != "device" ]; then
    echo "ERROR: Device '$ADB_SERIAL' is not online in ADB (state='${state:-none}')." >&2
    return 1
  fi
  dev_code="$(adb -s "$ADB_SERIAL" shell getprop ro.product.device </dev/null 2>/dev/null | tr -d '\r' || true)"
  if [ "$dev_code" != "flame" ]; then
    echo "ERROR: Device '$ADB_SERIAL' has ro.product.device='$dev_code' (expected 'flame')." >&2
    return 1
  fi
  return 0
}

# Resolves active artifact paths and manifest.
# Sets: ACTIVE_CHECKSUMS, ROM_ZIP, GAPPS_ZIP, BOOT_IMG, DTBO_IMG, VBMETA_IMG, SUPER_EMPTY_IMG,
#       LINEAGE_VERSION, OS_PATCH_LEVEL.
resolve_active_artifacts() {
  local env_file="$FILES_DIR/active_artifacts.env"
  local active_manifest="$FILES_DIR/CHECKSUMS.active.sha256"

  if [ -f "$env_file" ] && [ -f "$active_manifest" ]; then
    # shellcheck disable=SC1090
    . "$env_file"
    ACTIVE_CHECKSUMS="$active_manifest"
  else
    ACTIVE_CHECKSUMS="$ROOT_DIR/CHECKSUMS.sha256"
    ROM_ZIP="$FILES_DIR/lineage-24.0-20261210-nightly-flame-signed.zip"
    GAPPS_ZIP="$FILES_DIR/MindTheGapps-17.0.0-arm64-20261127_104311.zip"
    BOOT_IMG="$FILES_DIR/boot.img"
    DTBO_IMG="$FILES_DIR/dtbo.img"
    VBMETA_IMG="$FILES_DIR/vbmeta.img"
    SUPER_EMPTY_IMG="$FILES_DIR/super_empty.img"
    LINEAGE_VERSION="24.0 (2026-12-10)"
    OS_PATCH_LEVEL="2026-12-01"
  fi
}
