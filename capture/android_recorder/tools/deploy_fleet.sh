#!/usr/bin/env bash
# Installs the BetterMic APK, applies Pixel 4 battery-saving prep, and enables
# Wireless ADB (TCP port 5555) across every connected Pixel 4 (USB or Wi-Fi) in parallel.
# Bash 3.2+ compatible (macOS & Linux).
#
# Usage:
#   ./tools/deploy_fleet.sh [OPTIONS] [path/to/app-debug.apk]
#
# Options:
#   --dedicated          Disable Pixel Ambient Services ("Now Playing") + enable Battery Saver.
#   --connect            Reconnect saved Wi-Fi phones from fleet_hosts.txt before deploying.
#   --no-wifi-adb        Skip enabling Wireless ADB (TCP port 5555) and saving IPs.
#   --wifi-port <port>   Wireless ADB TCP port (default: 5555).
#   --try-adb-root       Also set persist.adb.tcp.port via 'adb root' so port 5555 survives reboots.
#   --hosts <path>       Fleet hosts file (default: capture/android_recorder/tools/fleet_hosts.txt).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HOSTS_FILE="$SCRIPT_DIR/fleet_hosts.txt"
PKG="com.bettermic.recorder"

DEDICATED=0
AUTO_CONNECT=0
ENABLE_WIFI_ADB=1
WIFI_PORT=5555
TRY_ADB_ROOT=0
APK_PATH=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dedicated)     DEDICATED=1; shift ;;
    --connect)       AUTO_CONNECT=1; shift ;;
    --no-wifi-adb)   ENABLE_WIFI_ADB=0; shift ;;
    --try-adb-root)  TRY_ADB_ROOT=1; shift ;;
    --wifi-port|--port)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a port number." >&2; exit 2; }
      WIFI_PORT="$2"; shift 2 ;;
    --hosts|--fleet-hosts)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a file path." >&2; exit 2; }
      HOSTS_FILE="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: deploy_fleet.sh [OPTIONS] [path/to/app-debug.apk]

Installs the BetterMic APK across all connected Pixel 4 phones (USB or Wi-Fi,
deduplicated by hardware serial so USB+Wi-Fi duplicates are never hit twice),
applies battery-saving settings, and enables Wireless ADB on port 5555.

Options:
  --dedicated          Also disable Pixel "Now Playing" + enable Android Battery Saver.
  --connect            Reconnect saved Wi-Fi phones from fleet_hosts.txt before deploying.
  --no-wifi-adb        Do not enable TCP port 5555 or update fleet_hosts.txt.
  --wifi-port <port>   Wireless ADB TCP port (default: 5555).
  --try-adb-root       Attempt 'adb root' (LineageOS Rooted Debugging) to set
                       persist.adb.tcp.port so Wireless ADB survives reboots.
  --hosts <path>       Fleet hosts file (default: capture/android_recorder/tools/fleet_hosts.txt).
  -h, --help           Show this help message.
EOF
      exit 0 ;;
    -*)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
    *)
      if [ -z "$APK_PATH" ]; then
        APK_PATH="$1"; shift
      else
        echo "Unexpected positional argument: $1" >&2
        exit 2
      fi ;;
  esac
done

case "$WIFI_PORT" in
  ''|*[!0-9]*) echo "ERROR: Invalid port '$WIFI_PORT'." >&2; exit 2 ;;
esac

if [ -z "$APK_PATH" ]; then
  APK_PATH="$ROOT_DIR/app/build/outputs/apk/debug/app-debug.apk"
fi

if [ ! -f "$APK_PATH" ]; then
  echo "APK not found at $APK_PATH — build first with: ./gradlew assembleDebug" >&2
  exit 1
fi

if [ "$AUTO_CONNECT" -eq 1 ] && [ -x "$SCRIPT_DIR/connect_fleet.sh" ]; then
  "$SCRIPT_DIR/connect_fleet.sh" --hosts "$HOSTS_FILE" --port "$WIFI_PORT" || true
fi

is_tcp_target() {
  case "$1" in
    *:*) return 0 ;;
    *)   return 1 ;;
  esac
}

get_hw_serial() {
  local target="$1" hw
  hw="$(adb -s "$target" shell getprop ro.serialno </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
  if [ -n "$hw" ]; then
    printf "%s" "$hw"
  else
    printf "%s" "$target"
  fi
}

get_wifi_ip() {
  local target="$1" ip
  ip="$(adb -s "$target" shell ip -4 addr show wlan0 </dev/null 2>/dev/null \
    | tr -d '\r' \
    | awk '/inet / {sub(/\/.*/, "", $2); print $2; exit}' || true)"
  if [ -z "$ip" ]; then
    ip="$(adb -s "$target" shell ip route </dev/null 2>/dev/null \
      | tr -d '\r' \
      | awk '/wlan0/ {for (i=1; i<=NF; i++) if ($i=="src" && (i+1)<=NF) {print $(i+1); exit}}' || true)"
  fi
  printf "%s" "$ip"
}

upsert_host_entry() {
  local file="$1" hw="$2" ip="$3" port="$4" model="$5"
  local dir tmp
  dir="$(dirname "$file")"
  mkdir -p "$dir"
  tmp="${file}.tmp.$$"
  {
    echo "# BetterMic Pixel 4 Wireless ADB Fleet (auto-updated; gitignored)"
    echo "# Format: <hw_serial> <ip> <port> <device>"
    if [ -f "$file" ]; then
      awk -v hw="$hw" '
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        $1 != hw { print }
      ' "$file"
    fi
    printf "%s %s %s %s\n" "$hw" "$ip" "$port" "${model:-unknown}"
  } > "$tmp"
  mv "$tmp" "$file"
}

# Discover online ADB devices, preferring USB over Wi-Fi when the same hardware serial appears twice.
ADB_RAW="$(adb devices 2>/dev/null | tr -d '\r' || true)"
RAW_USB=()
RAW_TCP=()
while IFS= read -r line; do
  [ -z "$line" ] && continue
  case "$line" in "List of devices attached"*|\**) continue ;; esac
  tgt="$(printf "%s\n" "$line" | awk '{print $1}')"
  st="$(printf "%s\n" "$line" | awk '{print $2}')"
  [ "$st" = "device" ] || continue
  if is_tcp_target "$tgt"; then
    RAW_TCP+=("$tgt")
  else
    RAW_USB+=("$tgt")
  fi
done <<EOF
$ADB_RAW
EOF

TARGETS=()
HW_SERIALS=()
SEEN_HW=" "

add_unique_target() {
  local tgt="$1" hw
  hw="$(get_hw_serial "$tgt")"
  case "$SEEN_HW" in
    *" $hw "*)
      echo "Skipping duplicate ADB handle $tgt (already targeting $hw over USB)"
      return 0 ;;
  esac
  SEEN_HW="${SEEN_HW}${hw} "
  TARGETS+=("$tgt")
  HW_SERIALS+=("$hw")
}

if [ "${#RAW_USB[@]}" -gt 0 ]; then
  for t in "${RAW_USB[@]}"; do
    add_unique_target "$t"
  done
fi
if [ "${#RAW_TCP[@]}" -gt 0 ]; then
  for t in "${RAW_TCP[@]}"; do
    add_unique_target "$t"
  done
fi

if [ "${#TARGETS[@]}" -eq 0 ]; then
  echo "No ADB devices found. Plug phones into USB or run ./tools/connect_fleet.sh first." >&2
  exit 1
fi

echo "Deploying to ${#TARGETS[@]} unique device(s): ${TARGETS[*]}"

prep_device() {
  local target="$1"
  local hw="$2"
  echo "[$hw | $target] Installing APK..."
  adb -s "$target" install -r -g "$APK_PATH" </dev/null >/dev/null

  echo "[$hw | $target] Disabling Pixel 4 Soli radar, Screen Attention, AOD, 90Hz, and background scans..."
  # Pixel 4 Soli 60 GHz radar & Motion Sense
  adb -s "$target" shell settings put secure aware_enabled 0 </dev/null || true
  adb -s "$target" shell settings put secure aware_lock_enabled 0 </dev/null || true
  adb -s "$target" shell settings put secure skip_gesture 0 </dev/null || true
  adb -s "$target" shell settings put secure silence_gesture 0 </dev/null || true

  # Pixel 4 Screen Attention (front camera eye-tracking) & wake gestures
  adb -s "$target" shell settings put secure adaptive_sleep 0 </dev/null || true
  adb -s "$target" shell settings put secure doze_always_on 0 </dev/null || true
  adb -s "$target" shell settings put secure doze_pulse_on_pick_up 0 </dev/null || true
  adb -s "$target" shell settings put secure doze_tap_gesture 0 </dev/null || true
  adb -s "$target" shell settings put secure wake_gesture_enabled 0 </dev/null || true

  # Display: 60 Hz, 15s auto-sleep (0 mW panel/digitizer during recording), manual brightness, no haptics
  adb -s "$target" shell settings put system peak_refresh_rate 60.0 </dev/null || true
  adb -s "$target" shell settings put system min_refresh_rate 60.0 </dev/null || true
  adb -s "$target" shell settings put system screen_off_timeout 15000 </dev/null || true
  adb -s "$target" shell settings put system screen_brightness_mode 0 </dev/null || true
  adb -s "$target" shell settings put system haptic_feedback_enabled 0 </dev/null || true

  # Hidden background radio scanning, GPS, NFC, Bluetooth, and "Hey Google" hotword mic listener
  adb -s "$target" shell settings put global wifi_scan_always_enabled 0 </dev/null || true
  adb -s "$target" shell settings put global ble_scan_always_enabled 0 </dev/null || true
  adb -s "$target" shell settings put secure location_mode 0 </dev/null || true
  adb -s "$target" shell settings put secure assist_structure_enabled 0 </dev/null || true
  adb -s "$target" shell settings put secure voice_interaction_service "" </dev/null || true
  adb -s "$target" shell svc nfc disable </dev/null >/dev/null 2>&1 || true
  adb -s "$target" shell svc bluetooth disable </dev/null >/dev/null 2>&1 || true

  # Exempt BetterMic from Doze / App Standby
  adb -s "$target" shell dumpsys deviceidle whitelist +"$PKG" </dev/null >/dev/null || true

  if [ "$DEDICATED" -eq 1 ]; then
    echo "[$hw | $target] Applying dedicated-recorder mode (disabling Now Playing + enabling Battery Saver)..."
    # Stops Pixel 4's always-on "Now Playing" song recognizer from listening during theater music
    adb -s "$target" shell pm disable-user --user 0 com.google.intelligence.sense </dev/null >/dev/null 2>&1 || true
    # Restricts all other background apps while BetterMic runs in ForegroundService (auto-pauses on charger)
    adb -s "$target" shell settings put global low_power 1 </dev/null || true
  fi

  echo "[$hw | $target] READY"
}

PIDS=()
for i in "${!TARGETS[@]}"; do
  prep_device "${TARGETS[$i]}" "${HW_SERIALS[$i]}" &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done
if [ "$FAIL" -ne 0 ]; then
  echo "ERROR: One or more device deployments failed." >&2
  exit 1
fi

if [ "$ENABLE_WIFI_ADB" -eq 1 ]; then
  echo ""
  echo "Configuring Wireless ADB (TCP port $WIFI_PORT)..."
  for i in "${!TARGETS[@]}"; do
    target="${TARGETS[$i]}"
    hw="${HW_SERIALS[$i]}"
    model="$(adb -s "$target" shell getprop ro.product.device </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
    ip="$(get_wifi_ip "$target")"
    persisted="$(adb -s "$target" shell getprop persist.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"

    if ! is_tcp_target "$target"; then
      if [ "$TRY_ADB_ROOT" -eq 1 ] && [ "$persisted" != "$WIFI_PORT" ]; then
        uid_before="$(adb -s "$target" shell id -u </dev/null 2>/dev/null | tr -d '\r' || true)"
        elevated=0
        if [ "$uid_before" != "0" ]; then
          adb -s "$target" root </dev/null >/dev/null 2>&1 || true
          adb -s "$target" wait-for-device >/dev/null 2>&1 || true
          uid_now="$(adb -s "$target" shell id -u </dev/null 2>/dev/null | tr -d '\r' || true)"
          [ "$uid_now" = "0" ] && elevated=1
        else
          uid_now="0"
        fi
        if [ "$uid_now" = "0" ]; then
          adb -s "$target" shell setprop persist.adb.tcp.port "$WIFI_PORT" </dev/null >/dev/null 2>&1 || true
          persisted="$(adb -s "$target" shell getprop persist.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
          if [ "$elevated" -eq 1 ]; then
            adb -s "$target" unroot </dev/null >/dev/null 2>&1 || true
            adb -s "$target" wait-for-device >/dev/null 2>&1 || true
          fi
        fi
      fi
      adb -s "$target" tcpip "$WIFI_PORT" </dev/null >/dev/null || true
    fi

    persist_label="until reboot"
    [ "$persisted" = "$WIFI_PORT" ] && persist_label="persists across reboot"

    if [ -n "$ip" ]; then
      upsert_host_entry "$HOSTS_FILE" "$hw" "$ip" "$WIFI_PORT" "$model"
      echo "  [$hw] Wireless ADB active at ${ip}:${WIFI_PORT} (${persist_label})"
    else
      echo "  [$hw] TCP :${WIFI_PORT} enabled (${persist_label}), but wlan0 has no IPv4 address"
    fi
  done
  echo "Saved fleet IPs to: $HOSTS_FILE"
  echo "After unplugging USB cables, reconnect all phones with: ./tools/connect_fleet.sh"
fi

echo "All ${#TARGETS[@]} device(s) configured."
