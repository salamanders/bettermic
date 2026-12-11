#!/usr/bin/env bash
set -euo pipefail

# 06_configure_battery.sh
# Applies AMOLED pure-black theme/wallpaper, 60 Hz display cap, idle wakelock
# reduction, radio cleanup (NFC off + cellular modem off when SIM absent),
# and LineageOS 90% Charging Control on Pixel 4 (flame) LineageOS 24.0.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
. "$SCRIPT_DIR/_common.sh"

WALLPAPER_LOCAL="$FILES_DIR/pure_black_1080x2280.png"
WALLPAPER_REMOTE="/sdcard/Pictures/pure_black_1080x2280.png"

EXPLICIT_SERIAL=""
DRY_RUN=0
TIMEOUT_MS=60000
CHARGE_LIMIT=90
STAY_AWAKE_USB=0
SKIP_AIRPLANE=0
DISABLE_BLUETOOTH=0
DISABLE_LOCATION=0
OPEN_WALLPAPER=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    -s|--serial)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a serial." >&2; exit 2; }
      EXPLICIT_SERIAL="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --timeout-ms)
      [ "$#" -lt 2 ] && { echo "ERROR: --timeout-ms requires a value." >&2; exit 2; }
      TIMEOUT_MS="$2"
      shift 2
      ;;
    --charge-limit)
      [ "$#" -lt 2 ] && { echo "ERROR: --charge-limit requires a value." >&2; exit 2; }
      CHARGE_LIMIT="$2"
      shift 2
      ;;
    --stay-awake-usb)
      STAY_AWAKE_USB=1
      shift
      ;;
    --skip-airplane)
      SKIP_AIRPLANE=1
      shift
      ;;
    --disable-bluetooth)
      DISABLE_BLUETOOTH=1
      shift
      ;;
    --disable-location)
      DISABLE_LOCATION=1
      shift
      ;;
    --open-wallpaper)
      OPEN_WALLPAPER=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: 06_configure_battery.sh [OPTIONS]

Applies safe, non-root battery and AMOLED optimizations to Pixel 4 (flame).

Options:
  -s, --serial <serial> Target ADB device serial (auto-detected if 1 device connected).
  --dry-run             Read-only preview of current vs target values.
  --timeout-ms <ms>     Screen timeout in milliseconds (default: 60000).
  --charge-limit <pct>  LineageOS Charging Control limit % (default: 90).
  --stay-awake-usb      Keep screen on while plugged into USB/AC (default: off to avoid burn-in).
  --skip-airplane       Do not turn on Airplane Mode (cellular off) even if SIM is absent.
  --disable-bluetooth   Also disable Bluetooth (default: preserve Bluetooth state).
  --disable-location    Also turn Location off (default: preserve Location).
  --open-wallpaper      Open Android Wallpaper & style picker after pushing pure_black_1080x2280.png.
  -h, --help            Show this help message.
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

generate_black_png() {
  mkdir -p "$FILES_DIR"
  python3 - "$WALLPAPER_LOCAL" <<'PY'
import struct, sys, zlib

out = sys.argv[1]
w, h = 1080, 2280
row = b"\x00" + (b"\x00\x00\x00" * w)
idat = zlib.compress(row * h, level=9)

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)

ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
with open(out, "wb") as f:
    f.write(png)
PY
}

resolve_adb_serial "$EXPLICIT_SERIAL"
require_flame_adb

echo "============================================================"
if [ "$DRY_RUN" -eq 1 ]; then
  echo "Pixel 4 (flame) Battery & AMOLED Config — DRY RUN (Read-Only)"
else
  echo "Pixel 4 (flame) Battery & AMOLED Configuration"
fi
echo "Device : $ADB_SERIAL"
echo "============================================================"

# ------------------------------------------------------------
# Section 1: AMOLED Pure Black Theme & Flat Black Background
# ------------------------------------------------------------
echo ""
echo "[1/4] AMOLED Pure Black Theme & Flat Black Background"
BLACK_OVERLAY_LINE="$(adb -s "$ADB_SERIAL" shell cmd overlay list </dev/null 2>/dev/null | grep "org.lineageos.overlay.customization.blacktheme" | head -n 1 | tr -d '\r' || true)"
WALLPAPER_DIM="$(adb -s "$ADB_SERIAL" shell cmd wallpaper get-dim-amount </dev/null 2>/dev/null | tr -d '\r' || true)"
if [ "$DRY_RUN" -eq 1 ]; then
  echo "  [INFO]   Pure black overlay : ${BLACK_OVERLAY_LINE:-not found}"
  echo "  [INFO]   Wallpaper dim      : ${WALLPAPER_DIM:-unknown} (target: 1.0)"
  echo "  [INFO]   Wallpaper PNG      : $WALLPAPER_LOCAL -> $WALLPAPER_REMOTE (auto-generated if absent)"
else
  adb -s "$ADB_SERIAL" shell cmd uimode night yes </dev/null >/dev/null
  adb -s "$ADB_SERIAL" shell cmd overlay enable org.lineageos.overlay.customization.blacktheme </dev/null
  adb -s "$ADB_SERIAL" shell cmd wallpaper set-dim-amount 1.0 </dev/null
  echo "  [SET]    Night mode=yes, Pure black overlay enabled, wallpaper dim=1.0"

  if [ ! -f "$WALLPAPER_LOCAL" ]; then
    echo "  [GEN]    Generating $WALLPAPER_LOCAL (1080x2280 #000000)..."
    generate_black_png
  fi
  adb -s "$ADB_SERIAL" shell mkdir -p /sdcard/Pictures </dev/null >/dev/null
  adb -s "$ADB_SERIAL" push "$WALLPAPER_LOCAL" "$WALLPAPER_REMOTE" </dev/null >/dev/null
  adb -s "$ADB_SERIAL" shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d "file://$WALLPAPER_REMOTE" </dev/null >/dev/null
  echo "  [PUSH]   $WALLPAPER_REMOTE"

  if [ "$OPEN_WALLPAPER" -eq 1 ]; then
    adb -s "$ADB_SERIAL" shell am start -a android.intent.action.SET_WALLPAPER </dev/null >/dev/null 2>&1 || true
    echo "  [OPEN]   Wallpaper picker opened on phone (select Pictures/pure_black_1080x2280.png)"
  fi
fi

# ------------------------------------------------------------
# Section 2: Display, 60 Hz Cap, Wakeups, Scanning & Animations
# ------------------------------------------------------------
STAY_VAL=0
if [ "$STAY_AWAKE_USB" -eq 1 ]; then
  STAY_VAL=3
fi

BATTERY_SETTINGS="
system peak_refresh_rate 60.0 Cap_max_refresh_rate_at_60Hz
system min_refresh_rate 60.0 Cap_min_refresh_rate_at_60Hz
system screen_off_timeout $TIMEOUT_MS Screen_timeout_ms
secure doze_always_on 0 Disable_Always-On_Display
secure doze_pulse_on_pick_up 0 Disable_pulse_on_pickup
secure wake_gesture_enabled 0 Disable_lift-to-wake
secure double_tap_to_wake 0 Disable_double-tap_to_wake
secure aware_enabled 0 Disable_Motion_Sense_radar
secure aware_lock_enabled 0 Disable_Motion_Sense_lock_wake
secure skip_gesture 0 Disable_Soli_skip_gesture
secure silence_gesture 0 Disable_Soli_silence_gesture
global wifi_scan_always_enabled 0 Disable_background_Wi-Fi_scanning
global ble_scan_always_enabled 0 Disable_background_BLE_scanning
global adaptive_battery_management_enabled 1 Enable_Adaptive_Battery
global window_animation_scale 0.5 Window_animation_scale
global transition_animation_scale 0.5 Transition_animation_scale
global animator_duration_scale 0.5 Animator_duration_scale
global stay_on_while_plugged_in $STAY_VAL Stay_awake_while_plugged_in
"

if [ "$DISABLE_LOCATION" -eq 1 ]; then
  BATTERY_SETTINGS="$BATTERY_SETTINGS
secure location_mode 0 Disable_Location
"
fi

echo ""
echo "[2/4] Display, 60 Hz Cap, Wakeups, Scanning & Animations"
while IFS=' ' read -r ns key target desc <&3; do
  [ -z "${ns:-}" ] && continue
  curr="$(adb -s "$ADB_SERIAL" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$DRY_RUN" -eq 1 ]; then
    if [ "$curr" = "$target" ]; then
      printf "  [OK]     %-8s %-36s current=%s target=%s (%s)\n" "$ns" "$key" "$curr" "$target" "$desc"
    else
      printf "  [CHANGE] %-8s %-36s current=%s -> target=%s (%s)\n" "$ns" "$key" "$curr" "$target" "$desc"
    fi
  else
    adb -s "$ADB_SERIAL" shell settings put "$ns" "$key" "$target" </dev/null
    after="$(adb -s "$ADB_SERIAL" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
    printf "  [SET]    %-8s %-36s %s -> %s (%s)\n" "$ns" "$key" "$curr" "$after" "$desc"
  fi
done 3<<EOF
$BATTERY_SETTINGS
EOF

# ------------------------------------------------------------
# Section 3: Radios (NFC off + Cellular Modem off if SIM absent)
# ------------------------------------------------------------
echo ""
echo "[3/4] Radios (NFC & Cellular Modem)"
SIM_STATE="$(adb -s "$ADB_SERIAL" shell getprop gsm.sim.state </dev/null 2>/dev/null | tr -d '\r')"
NFC_STATE="$(adb -s "$ADB_SERIAL" shell dumpsys nfc </dev/null 2>/dev/null | awk -F= '/mState=/ {print $2; exit}' | tr -d '\r' || true)"
AIRPLANE_NOW="$(adb -s "$ADB_SERIAL" shell settings get global airplane_mode_on </dev/null 2>/dev/null | tr -d '\r')"
WIFI_NOW="$(adb -s "$ADB_SERIAL" shell settings get global wifi_on </dev/null 2>/dev/null | tr -d '\r')"
BT_NOW="$(adb -s "$ADB_SERIAL" shell settings get global bluetooth_on </dev/null 2>/dev/null | tr -d '\r')"

if [ "$DRY_RUN" -eq 1 ]; then
  echo "  [INFO]   NFC mState=${NFC_STATE:-unknown} -> target=off"
  echo "  [INFO]   SIM state=${SIM_STATE:-unknown}, airplane_mode_on=${AIRPLANE_NOW:-unknown}, wifi_on=${WIFI_NOW:-unknown}, bluetooth_on=${BT_NOW:-unknown}"
  if [ "$SKIP_AIRPLANE" -eq 0 ] && [ "$SIM_STATE" = "ABSENT" ]; then
    echo "  [CHANGE] Would enable Airplane Mode (cellular off) and keep Wi-Fi on (BT preserved unless --disable-bluetooth)"
  fi
else
  if adb -s "$ADB_SERIAL" shell cmd nfc disable-nfc persist </dev/null >/dev/null 2>&1; then
    echo "  [SET]    NFC disabled (cmd nfc disable-nfc persist)"
  elif adb -s "$ADB_SERIAL" shell svc nfc disable </dev/null >/dev/null 2>&1; then
    echo "  [SET]    NFC disabled (svc nfc disable)"
  else
    echo "  [WARN]   Could not disable NFC via cmd nfc / svc nfc"
  fi

  if [ "$SKIP_AIRPLANE" -eq 0 ] && [ "$SIM_STATE" = "ABSENT" ]; then
    adb -s "$ADB_SERIAL" shell cmd connectivity airplane-mode enable </dev/null >/dev/null
    sleep 2
    if [ "$WIFI_NOW" != "0" ]; then
      adb -s "$ADB_SERIAL" shell svc wifi enable </dev/null >/dev/null
    fi
    if [ "$DISABLE_BLUETOOTH" -eq 1 ]; then
      adb -s "$ADB_SERIAL" shell svc bluetooth disable </dev/null >/dev/null
      echo "  [SET]    Airplane Mode ON (cellular modem off), Wi-Fi kept ON, Bluetooth disabled"
    else
      if [ "$BT_NOW" = "1" ]; then
        adb -s "$ADB_SERIAL" shell svc bluetooth enable </dev/null >/dev/null
      fi
      echo "  [SET]    Airplane Mode ON (cellular modem off), Wi-Fi kept ON, Bluetooth preserved ($BT_NOW)"
    fi
  else
    echo "  [SKIP]   Airplane Mode unchanged (SIM='$SIM_STATE', skip_airplane=$SKIP_AIRPLANE)"
    if [ "$DISABLE_BLUETOOTH" -eq 1 ]; then
      adb -s "$ADB_SERIAL" shell svc bluetooth disable </dev/null >/dev/null
      echo "  [SET]    Bluetooth disabled"
    fi
  fi
fi

# ------------------------------------------------------------
# Section 4: LineageOS Charging Control & Telemetry
# ------------------------------------------------------------
echo ""
echo "[4/4] LineageOS Charging Control (limit=${CHARGE_LIMIT}%) & Telemetry"
if [ "$DRY_RUN" -eq 1 ]; then
  adb -s "$ADB_SERIAL" shell dumpsys lineagehealth </dev/null 2>/dev/null | sed -n '/ChargingControlController Configuration:/,/ChargingControlController State:/p' | tr -d '\r' || true
else
  adb -s "$ADB_SERIAL" shell content call --uri content://lineagesettings/system --method PUT_system --arg charging_control_enabled --extra value:s:1 </dev/null >/dev/null
  adb -s "$ADB_SERIAL" shell content call --uri content://lineagesettings/system --method PUT_system --arg charging_control_mode --extra value:s:3 </dev/null >/dev/null
  adb -s "$ADB_SERIAL" shell content call --uri content://lineagesettings/system --method PUT_system --arg charging_control_charging_limit --extra "value:s:${CHARGE_LIMIT}" </dev/null >/dev/null
  adb -s "$ADB_SERIAL" shell content call --uri content://lineagesettings/secure --method PUT_secure --arg stats_collection --extra value:s:0 </dev/null >/dev/null
  echo "  [SET]    charging_control_enabled=1, mode=3 (Limit), limit=${CHARGE_LIMIT}%, stats_collection=0"
  adb -s "$ADB_SERIAL" shell dumpsys lineagehealth </dev/null 2>/dev/null | sed -n '/ChargingControlController Configuration:/,/ChargingControlController State:/p' | tr -d '\r' || true
fi

echo ""
echo "Battery configuration complete."
echo "Note: $WALLPAPER_REMOTE is saved in Pictures if you also want to set it in Wallpaper & style (dim is already 1.0)."
