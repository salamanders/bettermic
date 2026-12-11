#!/usr/bin/env bash
# Installs the BetterMic APK, applies Pixel 4 battery-saving prep, and optionally pushes a shared
# upload_config.json to every Pixel 4 connected over USB in parallel.
#
# Usage:
#   ./tools/deploy_fleet.sh [--dedicated] [path/to/app-debug.apk] [path/to/upload_config.json]
#
# --dedicated also disables Pixel Ambient Services ("Now Playing" always-on song recognizer)
# and enables Android Battery Saver (BetterMic stays whitelisted in ForegroundService).

set -euo pipefail

DEDICATED=0
if [[ "${1:-}" == "--dedicated" ]]; then
  DEDICATED=1
  shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
APK_PATH="${1:-$ROOT_DIR/app/build/outputs/apk/debug/app-debug.apk}"
CONFIG_PATH="${2:-}"
PKG="com.bettermic.recorder"

if [[ ! -f "$APK_PATH" ]]; then
  echo "APK not found at $APK_PATH — build first with: ./gradlew assembleDebug" >&2
  exit 1
fi

mapfile -t SERIALS < <(adb devices | awk 'NR>1 && $2=="device" {print $1}')
if [[ ${#SERIALS[@]} -eq 0 ]]; then
  echo "No ADB devices found. Enable USB Debugging on your Pixel 4 phones and connect them." >&2
  exit 1
fi

echo "Found ${#SERIALS[@]} device(s): ${SERIALS[*]}"

prep_device() {
  local serial="$1"
  echo "[$serial] Installing APK..."
  adb -s "$serial" install -r -g "$APK_PATH" >/dev/null

  echo "[$serial] Disabling Pixel 4 Soli radar, Screen Attention, AOD, 90Hz, and background scans..."
  # Pixel 4 Soli 60 GHz radar & Motion Sense
  adb -s "$serial" shell settings put secure aware_enabled 0 || true
  adb -s "$serial" shell settings put secure aware_lock_enabled 0 || true
  adb -s "$serial" shell settings put secure skip_gesture 0 || true
  adb -s "$serial" shell settings put secure silence_gesture 0 || true

  # Pixel 4 Screen Attention (front camera eye-tracking) & wake gestures
  adb -s "$serial" shell settings put secure adaptive_sleep 0 || true
  adb -s "$serial" shell settings put secure doze_always_on 0 || true
  adb -s "$serial" shell settings put secure doze_pulse_on_pick_up 0 || true
  adb -s "$serial" shell settings put secure doze_tap_gesture 0 || true
  adb -s "$serial" shell settings put secure wake_gesture_enabled 0 || true

  # Display: 60 Hz, 15s auto-sleep (0 mW panel/digitizer during recording), manual brightness, no haptics
  adb -s "$serial" shell settings put system peak_refresh_rate 60.0 || true
  adb -s "$serial" shell settings put system min_refresh_rate 60.0 || true
  adb -s "$serial" shell settings put system screen_off_timeout 15000 || true
  adb -s "$serial" shell settings put system screen_brightness_mode 0 || true
  adb -s "$serial" shell settings put system haptic_feedback_enabled 0 || true

  # Hidden background radio scanning, GPS, NFC, Bluetooth, and "Hey Google" hotword mic listener
  adb -s "$serial" shell settings put global wifi_scan_always_enabled 0 || true
  adb -s "$serial" shell settings put global ble_scan_always_enabled 0 || true
  adb -s "$serial" shell settings put secure location_mode 0 || true
  adb -s "$serial" shell settings put secure assist_structure_enabled 0 || true
  adb -s "$serial" shell settings put secure voice_interaction_service "" || true
  adb -s "$serial" shell svc nfc disable >/dev/null 2>&1 || true
  adb -s "$serial" shell svc bluetooth disable >/dev/null 2>&1 || true

  # Exempt BetterMic from Doze / App Standby
  adb -s "$serial" shell dumpsys deviceidle whitelist +"$PKG" >/dev/null || true

  if [[ "$DEDICATED" -eq 1 ]]; then
    echo "[$serial] Applying dedicated-recorder mode (disabling Now Playing + enabling Battery Saver)..."
    # Stops Pixel 4's always-on "Now Playing" song recognizer from listening during theater music
    adb -s "$serial" shell pm disable-user --user 0 com.google.intelligence.sense >/dev/null 2>&1 || true
    # Restricts all other background apps while BetterMic runs in ForegroundService (auto-pauses on charger)
    adb -s "$serial" shell settings put global low_power 1 || true
  fi

  if [[ -n "$CONFIG_PATH" && -f "$CONFIG_PATH" ]]; then
    local dest="/sdcard/Android/data/$PKG/files/upload_config.json"
    adb -s "$serial" shell mkdir -p "/sdcard/Android/data/$PKG/files"
    adb -s "$serial" push "$CONFIG_PATH" "$dest" >/dev/null
    echo "[$serial] Pushed upload_config.json"
  fi
  echo "[$serial] READY"
}

for s in "${SERIALS[@]}"; do
  prep_device "$s" &
done
wait
echo "All ${#SERIALS[@]} device(s) configured."
