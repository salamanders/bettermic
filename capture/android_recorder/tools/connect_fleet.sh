#!/usr/bin/env bash
# Manages Wireless ADB (TCP port 5555) connections for scattered Pixel 4 phones.
# Bash 3.2+ compatible (macOS & Linux).
#
# Usage:
#   ./tools/connect_fleet.sh                       # Reconnect all saved Wi-Fi phones & show status
#   ./tools/connect_fleet.sh --from-usb            # Enable port 5555 on USB phones & save their IPs
#   ./tools/connect_fleet.sh --from-usb --try-adb-root  # Also set persist.adb.tcp.port (survives reboot)
#   ./tools/connect_fleet.sh --status              # Show deduplicated status of connected phones
#   ./tools/connect_fleet.sh --disconnect          # Disconnect all wireless ADB targets
#   ./tools/connect_fleet.sh --include-usb         # Connect Wi-Fi even if a phone is also on USB

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOSTS_FILE="$SCRIPT_DIR/fleet_hosts.txt"
WIFI_PORT=5555
MODE="connect"
INCLUDE_USB=0
TRY_ADB_ROOT=0
CONNECT_TIMEOUT_SEC=5

while [ "$#" -gt 0 ]; do
  case "$1" in
    --from-usb)      MODE="from_usb"; shift ;;
    --status)        MODE="status"; shift ;;
    --disconnect)    MODE="disconnect"; shift ;;
    --include-usb)   INCLUDE_USB=1; shift ;;
    --try-adb-root)  TRY_ADB_ROOT=1; shift ;;
    --port|--wifi-port)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a port number." >&2; exit 2; }
      WIFI_PORT="$2"; shift 2 ;;
    --hosts|--fleet-hosts)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a file path." >&2; exit 2; }
      HOSTS_FILE="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: connect_fleet.sh [OPTIONS]

Wireless ADB fleet helper for BetterMic Pixel 4 phones (default TCP port 5555).

Modes (default: reconnect saved phones from fleet_hosts.txt):
  --from-usb             Enable TCP port 5555 on all USB-attached phones & save IPs.
  --status               Show deduplicated status table of currently connected phones.
  --disconnect           Disconnect all Wi-Fi ADB connections.

Options:
  --try-adb-root         With --from-usb, attempt 'adb root' to set persist.adb.tcp.port
                         so wireless ADB survives phone reboots (LineageOS Rooted Debugging).
  --include-usb          Also connect Wi-Fi target even when that phone is attached over USB.
  --port <port>          TCP port for wireless ADB (default: 5555).
  --hosts <path>         Fleet hosts file (default: capture/android_recorder/tools/fleet_hosts.txt).
  -h, --help             Show this help message.
EOF
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

case "$WIFI_PORT" in
  ''|*[!0-9]*) echo "ERROR: Invalid port '$WIFI_PORT'." >&2; exit 2 ;;
esac

if ! command -v adb >/dev/null 2>&1; then
  echo "ERROR: 'adb' not found on PATH." >&2
  exit 1
fi

is_tcp_target() {
  case "$1" in
    *:*) return 0 ;;
    *)   return 1 ;;
  esac
}

get_hw_serial() {
  local target="$1"
  local hw
  hw="$(adb -s "$target" shell getprop ro.serialno </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
  if [ -n "$hw" ]; then
    printf "%s" "$hw"
  else
    printf "%s" "$target"
  fi
}

get_wifi_ip() {
  local target="$1"
  local ip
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

run_adb_connect_timeout() {
  local endpoint="$1"
  if command -v timeout >/dev/null 2>&1; then
    timeout "$CONNECT_TIMEOUT_SEC" adb connect "$endpoint" </dev/null 2>&1 || true
  elif command -v gtimeout >/dev/null 2>&1; then
    gtimeout "$CONNECT_TIMEOUT_SEC" adb connect "$endpoint" </dev/null 2>&1 || true
  else
    adb connect "$endpoint" </dev/null 2>&1 || true
  fi
}

print_status_table() {
  local adb_lines line target state hw seen_hw=" " ordered_targets=""
  adb_lines="$(adb devices 2>/dev/null | tr -d '\r' || true)"

  # Process USB targets before Wi-Fi targets so USB is preferred when both exist.
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    case "$line" in "List of devices attached"*|\**) continue ;; esac
    target="$(printf "%s\n" "$line" | awk '{print $1}')"
    state="$(printf "%s\n" "$line" | awk '{print $2}')"
    [ "$state" = "device" ] || continue
    if ! is_tcp_target "$target"; then
      ordered_targets="${ordered_targets}${target}"$'\n'
    fi
  done <<EOF
$adb_lines
EOF
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    case "$line" in "List of devices attached"*|\**) continue ;; esac
    target="$(printf "%s\n" "$line" | awk '{print $1}')"
    state="$(printf "%s\n" "$line" | awk '{print $2}')"
    [ "$state" = "device" ] || continue
    if is_tcp_target "$target"; then
      ordered_targets="${ordered_targets}${target}"$'\n'
    fi
  done <<EOF
$adb_lines
EOF

  printf "  %-16s %-6s %-22s %-6s %-16s %-10s %s\n" \
    "HW_SERIAL" "LINK" "ADB_TARGET" "BATT" "WIFI_IP" "TCP_PORT" "PERSIST"
  printf "  %-16s %-6s %-22s %-6s %-16s %-10s %s\n" \
    "----------------" "------" "----------------------" "------" "----------------" "----------" "-------"

  local count=0 link batt ip tcp_port persist_port
  while IFS= read -r target; do
    [ -z "$target" ] && continue
    hw="$(get_hw_serial "$target")"
    case "$seen_hw" in
      *" $hw "*) continue ;;
    esac
    seen_hw="${seen_hw}${hw} "
    count=$((count + 1))

    if is_tcp_target "$target"; then link="WIFI"; else link="USB"; fi
    batt="$(adb -s "$target" shell dumpsys battery </dev/null 2>/dev/null | tr -d '\r' | awk '/level:/ {print $2 "%"; exit}' || true)"
    ip="$(get_wifi_ip "$target")"
    tcp_port="$(adb -s "$target" shell getprop service.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
    persist_port="$(adb -s "$target" shell getprop persist.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
    printf "  %-16s %-6s %-22s %-6s %-16s %-10s %s\n" \
      "$hw" "$link" "$target" "${batt:-?}" "${ip:-none}" "${tcp_port:-usb}" "${persist_port:-no}"
  done <<EOF
$ordered_targets
EOF

  if [ "$count" -eq 0 ]; then
    echo "  (no online ADB devices)"
  else
    echo ""
    echo "Active unique devices: $count"
  fi
}

case "$MODE" in
  disconnect)
    echo "Disconnecting all wireless ADB targets..."
    adb disconnect
    print_status_table
    exit 0
    ;;

  status)
    print_status_table
    exit 0
    ;;

  from_usb)
    adb_lines="$(adb devices 2>/dev/null | tr -d '\r' || true)"
    usb_count=0
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      case "$line" in "List of devices attached"*|\**) continue ;; esac
      target="$(printf "%s\n" "$line" | awk '{print $1}')"
      state="$(printf "%s\n" "$line" | awk '{print $2}')"
      [ "$state" = "device" ] || continue
      is_tcp_target "$target" && continue
      usb_count=$((usb_count + 1))

      hw="$(get_hw_serial "$target")"
      model="$(adb -s "$target" shell getprop ro.product.device </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
      ip="$(get_wifi_ip "$target")"
      persisted="no"

      if [ "$TRY_ADB_ROOT" -eq 1 ]; then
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
          check_p="$(adb -s "$target" shell getprop persist.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' || true)"
          [ "$check_p" = "$WIFI_PORT" ] && persisted="yes"
          if [ "$elevated" -eq 1 ]; then
            adb -s "$target" unroot </dev/null >/dev/null 2>&1 || true
            adb -s "$target" wait-for-device >/dev/null 2>&1 || true
          fi
        fi
      fi

      adb -s "$target" tcpip "$WIFI_PORT" </dev/null >/dev/null
      if [ -n "$ip" ]; then
        upsert_host_entry "$HOSTS_FILE" "$hw" "$ip" "$WIFI_PORT" "$model"
        echo "[$hw] Enabled TCP :$WIFI_PORT at $ip (persist_across_reboot=$persisted) -> saved to $HOSTS_FILE"
      else
        echo "[$hw] Enabled TCP :$WIFI_PORT (persist_across_reboot=$persisted), but wlan0 has no IPv4 address (turn Wi-Fi on)."
      fi
    done <<EOF
$adb_lines
EOF
    if [ "$usb_count" -eq 0 ]; then
      echo "No USB ADB devices found. Plug in your Pixel 4 phones over USB first." >&2
      exit 1
    fi
    echo ""
    echo "Ready to unplug USB cables. Spread phones around the room, then run:"
    echo "  ./tools/connect_fleet.sh"
    exit 0
    ;;

  connect)
    if [ ! -f "$HOSTS_FILE" ]; then
      echo "Hosts file not found: $HOSTS_FILE" >&2
      echo "Plug phones into USB once and run: ./tools/connect_fleet.sh --from-usb" >&2
      echo "(or run ./tools/deploy_fleet.sh / provision_pixel4s.sh)" >&2
      exit 1
    fi

    # Collect hardware serials already attached over USB so we skip redundant Wi-Fi connects by default.
    usb_hw_seen=" "
    if [ "$INCLUDE_USB" -eq 0 ]; then
      adb_lines="$(adb devices 2>/dev/null | tr -d '\r' || true)"
      while IFS= read -r line; do
        [ -z "$line" ] && continue
        case "$line" in "List of devices attached"*|\**) continue ;; esac
        target="$(printf "%s\n" "$line" | awk '{print $1}')"
        state="$(printf "%s\n" "$line" | awk '{print $2}')"
        [ "$state" = "device" ] || continue
        is_tcp_target "$target" && continue
        usb_hw_seen="${usb_hw_seen}$(get_hw_serial "$target") "
      done <<EOF
$adb_lines
EOF
    fi

    echo "Connecting saved wireless Pixel 4 fleet from $HOSTS_FILE..."
    pids=""
    while read -r hw ip port _rest; do
      [ -z "${hw:-}" ] && continue
      case "$hw" in \#*) continue ;; esac
      [ -z "${ip:-}" ] && continue
      port="${port:-$WIFI_PORT}"
      if [ "$INCLUDE_USB" -eq 0 ]; then
        case "$usb_hw_seen" in
          *" $hw "*)
            echo "  [$hw] Already connected via USB; skipping Wi-Fi $ip:$port (pass --include-usb to force)"
            continue ;;
        esac
      fi
      (
        out="$(run_adb_connect_timeout "${ip}:${port}")"
        echo "  [$hw] ${ip}:${port} -> ${out:-timeout}"
      ) &
      pids="${pids} $!"
    done < "$HOSTS_FILE"

    for pid in $pids; do
      wait "$pid" || true
    done

    echo ""
    print_status_table
    ;;
esac
