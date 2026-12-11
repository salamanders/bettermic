#!/usr/bin/env bash
set -euo pipefail

# 05_configure_quiet_ui.sh
# Disables system haptics, vibrations, dial pad tones, lock/tap/click/charging/dock
# sounds, keyboard vibrations/sounds, and Launcher3 Google -1 (Discover) screen
# on Pixel 4 (flame) running LineageOS 24.0 (Android 17).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
. "$SCRIPT_DIR/_common.sh"

EXPLICIT_SERIAL=""
DRY_RUN=0
TRY_ADB_ROOT=0
DISABLE_GOOGLE_APP=0
OPEN_SETTINGS=0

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
    --try-adb-root)
      TRY_ADB_ROOT=1
      shift
      ;;
    --disable-google-app)
      DISABLE_GOOGLE_APP=1
      shift
      ;;
    --open-settings)
      OPEN_SETTINGS=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: 05_configure_quiet_ui.sh [OPTIONS]

Silences all OS haptics/vibrations/UI sounds and disables the Google -1 screen.

Options:
  -s, --serial <serial> Target ADB device serial (auto-detected if 1 device connected).
  --dry-run             Read-only preview of current vs target values (makes no changes).
  --try-adb-root        Attempt 'adb root' (requires Developer Options -> Rooted debugging)
                        to patch app-private SharedPreferences for Launcher3 (-1 screen)
                        and AOSP Keyboard (sound_on / vibrate_on), then 'adb unroot'.
  --disable-google-app  Non-root option to remove Launcher3's Google -1 screen by disabling
                        com.google.android.googlequicksearchbox for user 0 (reversible via
                        'adb shell pm enable com.google.android.googlequicksearchbox').
  --open-settings       If not running as adb root, launch Launcher3 and AOSP Keyboard
                        settings screens on the phone so remaining toggles are one tap away.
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

resolve_adb_serial "$EXPLICIT_SERIAL"
require_flame_adb

echo "============================================================"
if [ "$DRY_RUN" -eq 1 ]; then
  echo "Pixel 4 (flame) Quiet UI Configuration — DRY RUN (Read-Only)"
else
  echo "Pixel 4 (flame) Quiet UI Configuration"
fi
echo "Device : $ADB_SERIAL"
echo "============================================================"

# Table of OS settings: "<namespace> <key> <target_value> <description>"
OS_SETTINGS="
system vibrate_on 0 Master_vibration
system vibrate_input_devices 0 Input_device_vibration
system vibrate_when_ringing 0 Vibrate_for_calls
system haptic_feedback_enabled 0 Touch_haptics_enabled
system haptic_feedback_intensity 0 Touch_haptic_intensity
system hardware_haptic_feedback_intensity 0 Hardware_haptic_intensity
system keyboard_vibration_enabled 0 Keyboard_vibration_enabled
system keyboard_vibration_intensity 0 Keyboard_vibration_intensity
system gesture_input_vibration_intensity 0 Gesture_navigation_vibration_intensity
system alarm_vibration_intensity 0 Alarm_vibration_intensity
system media_vibration_intensity 0 Media_vibration_intensity
system notification_vibration_intensity 0 Notification_vibration_intensity
system ring_vibration_intensity 0 Ring_vibration_intensity
system dtmf_tone 0 Dial_pad_tones
system lockscreen_sounds_enabled 0 Screen_locking_sounds
system sound_effects_enabled 0 Touch_sounds
secure charging_sounds_enabled 0 Charging_sounds
secure charging_vibration_enabled 0 Charging_vibration
global power_sounds_enabled 0 Power/charging_sounds_(global)
global dock_sounds_enabled 0 Dock_sounds
global dock_sounds_enabled_when_accessbility 0 Dock_sounds_(accessibility)
global emergency_tone 0 Emergency_tone
"

echo ""
echo "[1/4] OS Settings (system / secure / global)"
while IFS=' ' read -r ns key target desc <&3; do
  [ -z "${ns:-}" ] && continue
  curr="$(adb -s "$ADB_SERIAL" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$DRY_RUN" -eq 1 ]; then
    if [ "$curr" = "$target" ]; then
      printf "  [OK]     %-8s %-39s current=%s target=%s (%s)\n" "$ns" "$key" "$curr" "$target" "$desc"
    else
      printf "  [CHANGE] %-8s %-39s current=%s -> target=%s (%s)\n" "$ns" "$key" "$curr" "$target" "$desc"
    fi
  else
    adb -s "$ADB_SERIAL" shell settings put "$ns" "$key" "$target" </dev/null
    after="$(adb -s "$ADB_SERIAL" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
    printf "  [SET]    %-8s %-39s %s -> %s (%s)\n" "$ns" "$key" "$curr" "$after" "$desc"
  fi
done 3<<EOF
$OS_SETTINGS
EOF

echo ""
echo "[2/4] Keyboard AppOps VIBRATE policy"
INSTALLED_PKGS="$(adb -s "$ADB_SERIAL" shell pm list packages </dev/null 2>/dev/null | tr -d '\r')"
for kbd_pkg in com.android.inputmethod.latin com.google.android.inputmethod.latin; do
  if printf "%s\n" "$INSTALLED_PKGS" | grep -qx "package:$kbd_pkg"; then
    curr_op="$(adb -s "$ADB_SERIAL" shell cmd appops get "$kbd_pkg" VIBRATE </dev/null 2>/dev/null | tr -d '\r' | head -n 1 || true)"
    if [ "$DRY_RUN" -eq 1 ]; then
      printf "  [INFO]   %-36s current=%s -> target=ignore\n" "$kbd_pkg" "${curr_op:-unknown}"
    else
      adb -s "$ADB_SERIAL" shell cmd appops set "$kbd_pkg" VIBRATE ignore </dev/null
      after_op="$(adb -s "$ADB_SERIAL" shell cmd appops get "$kbd_pkg" VIBRATE </dev/null 2>/dev/null | tr -d '\r' | head -n 1 || true)"
      printf "  [SET]    %-36s %s\n" "$kbd_pkg" "${after_op:-ignore}"
    fi
  fi
done

echo ""
echo "[3/4] App-private prefs: Launcher3 (-1 Google screen) & AOSP Keyboard (sound_on/vibrate_on)"

ELEVATED_ROOT=0
if [ "$DRY_RUN" -eq 1 ]; then
  UID_NOW="$(adb -s "$ADB_SERIAL" shell id -u </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$UID_NOW" = "0" ]; then
    echo "  [INFO]   ADB is currently running as root (uid=0); live run can patch SharedPreferences directly."
  else
    echo "  [INFO]   ADB is non-root (uid=$UID_NOW); SharedPreferences require '--try-adb-root' (with Rooted debugging)."
    if [ "$DISABLE_GOOGLE_APP" -eq 1 ]; then
      echo "  [INFO]   --disable-google-app would run: pm disable-user --user 0 com.google.android.googlequicksearchbox"
    fi
  fi
  exit 0
fi

UID_NOW="$(adb -s "$ADB_SERIAL" shell id -u </dev/null 2>/dev/null | tr -d '\r')"
if [ "$UID_NOW" != "0" ] && [ "$TRY_ADB_ROOT" -eq 1 ]; then
  echo "  Attempting 'adb root'..."
  set +e
  ROOT_MSG="$(adb -s "$ADB_SERIAL" root 2>&1 | tr -d '\r')"
  set -e
  echo "  adb root: ${ROOT_MSG:-done}"
  adb -s "$ADB_SERIAL" wait-for-device
  UID_NOW="$(adb -s "$ADB_SERIAL" shell id -u </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$UID_NOW" = "0" ]; then
    ELEVATED_ROOT=1
  fi
fi

patch_bool_pref_as_root() {
  local pref_file="$1"
  local pref_key="$2"
  local pref_val="$3"
  adb -s "$ADB_SERIAL" shell "
    f='$pref_file'
    k='$pref_key'
    v='$pref_val'
    if [ ! -f \"\$f\" ]; then
      echo 'MISSING'
      exit 0
    fi
    tmp=\"\${f}.tmp.$$\"
    if grep -q \"name=\\\"\$k\\\"\" \"\$f\"; then
      sed -E \"s|<boolean name=\\\"\$k\\\" value=\\\"(true|false)\\\"[[:space:]]*/>|<boolean name=\\\"\$k\\\" value=\\\"\$v\\\" />|g\" \"\$f\" > \"\$tmp\"
    else
      awk -v key=\"\$k\" -v val=\"\$v\" '
        /<\/map>/ { print \"    <boolean name=\\\"\" key \"\\\" value=\\\"\" val \"\\\" />\" }
        { print }
      ' \"\$f\" > \"\$tmp\"
    fi
    if [ -s \"\$tmp\" ]; then
      cat \"\$tmp\" > \"\$f\"
      rm -f \"\$tmp\"
      echo 'PATCHED'
    else
      rm -f \"\$tmp\"
      echo 'ERROR'
      exit 1
    fi
  " </dev/null 2>/dev/null | tr -d '\r'
}

NEED_MANUAL_LAUNCHER=1
NEED_MANUAL_KEYBOARD=1

if [ "$UID_NOW" = "0" ]; then
  L_FILE="/data/data/com.android.launcher3/shared_prefs/com.android.launcher3.prefs.xml"
  L_RES="$(patch_bool_pref_as_root "$L_FILE" "pref_enable_minus_one" "false")"
  if [ "$L_RES" = "PATCHED" ]; then
    adb -s "$ADB_SERIAL" shell am force-stop com.android.launcher3 </dev/null
    echo "  [PATCH]  Launcher3 pref_enable_minus_one=false ($L_FILE)"
    NEED_MANUAL_LAUNCHER=0
  else
    echo "  [WARN]   Launcher3 pref file not found yet ($L_FILE). Open Home settings once or use --open-settings."
  fi

  K_PATCHED=0
  for K_FILE in \
    "/data/user_de/0/com.android.inputmethod.latin/shared_prefs/com.android.inputmethod.latin_preferences.xml" \
    "/data/data/com.android.inputmethod.latin/shared_prefs/com.android.inputmethod.latin_preferences.xml"
  do
    if adb -s "$ADB_SERIAL" shell "test -f '$K_FILE'" </dev/null 2>/dev/null; then
      R1="$(patch_bool_pref_as_root "$K_FILE" "sound_on" "false")"
      R2="$(patch_bool_pref_as_root "$K_FILE" "vibrate_on" "false")"
      if [ "$R1" = "PATCHED" ] && [ "$R2" = "PATCHED" ]; then
        echo "  [PATCH]  AOSP Keyboard sound_on=false, vibrate_on=false ($K_FILE)"
        K_PATCHED=1
      fi
    fi
  done
  if [ "$K_PATCHED" -eq 1 ]; then
    adb -s "$ADB_SERIAL" shell am force-stop com.android.inputmethod.latin </dev/null
    NEED_MANUAL_KEYBOARD=0
  else
    echo "  [WARN]   AOSP Keyboard pref XML not found yet. Open Keyboard settings once or use --open-settings."
  fi

  if [ "$ELEVATED_ROOT" -eq 1 ]; then
    adb -s "$ADB_SERIAL" unroot >/dev/null 2>&1 || true
    adb -s "$ADB_SERIAL" wait-for-device
  fi
else
  if [ "$DISABLE_GOOGLE_APP" -eq 1 ]; then
    if printf "%s\n" "$INSTALLED_PKGS" | grep -qx "package:com.google.android.googlequicksearchbox"; then
      adb -s "$ADB_SERIAL" shell pm disable-user --user 0 com.google.android.googlequicksearchbox </dev/null
      adb -s "$ADB_SERIAL" shell am force-stop com.android.launcher3 </dev/null
      echo "  [SET]    Disabled com.google.android.googlequicksearchbox (removes Launcher3 -1 screen)"
      NEED_MANUAL_LAUNCHER=0
    else
      echo "  [INFO]   com.google.android.googlequicksearchbox not installed."
      NEED_MANUAL_LAUNCHER=0
    fi
  fi
fi

echo ""
echo "[4/4] Remaining App-Private Toggles / Next Steps"
if [ "$NEED_MANUAL_LAUNCHER" -eq 0 ] && [ "$NEED_MANUAL_KEYBOARD" -eq 0 ]; then
  echo "  All OS and app-private quiet-UI settings are applied!"
else
  echo "  Without ADB root, Android protects app-private SharedPreferences."
  if [ "$NEED_MANUAL_LAUNCHER" -eq 1 ]; then
    echo "  - Launcher3 Google -1 screen: Long-press Home screen -> Home settings -> toggle OFF 'Show Google App'"
    echo "    (Or re-run with --try-adb-root [Rooted debugging] or --disable-google-app)"
  fi
  if [ "$NEED_MANUAL_KEYBOARD" -eq 1 ]; then
    echo "  - AOSP Keyboard keypress sound: Settings -> System -> Keyboard -> On-screen keyboard -> Android Keyboard (AOSP) -> Preferences -> toggle OFF 'Sound on keypress'"
    echo "    (Haptic vibration on keypress is already silenced via OS settings + AppOps VIBRATE ignore.)"
  fi
  if [ "$OPEN_SETTINGS" -eq 1 ]; then
    echo ""
    if [ "$NEED_MANUAL_LAUNCHER" -eq 1 ]; then
      echo "Opening Launcher3 Home settings on the phone..."
      adb -s "$ADB_SERIAL" shell am start -a android.intent.action.APPLICATION_PREFERENCES -n com.android.launcher3/.settings.SettingsActivity </dev/null >/dev/null
    fi
    if [ "$NEED_MANUAL_KEYBOARD" -eq 1 ]; then
      if [ "$NEED_MANUAL_LAUNCHER" -eq 1 ]; then
        printf "Toggle OFF 'Show Google App' on the phone, then press Enter to open AOSP Keyboard settings: "
        read -r _
      fi
      echo "Opening AOSP Keyboard settings on the phone..."
      adb -s "$ADB_SERIAL" shell am start -n com.android.inputmethod.latin/.settings.SettingsActivity </dev/null >/dev/null
      echo "Tap 'Preferences' and toggle OFF 'Sound on keypress'."
    fi
  else
    echo "  Tip: Re-run with '--open-settings' to jump directly to those screens on the phone."
  fi
fi
