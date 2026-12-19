#!/usr/bin/env bash
set -euo pipefail

# provision_pixel4s.sh
# Single-file Pixel 4 (flame) bulk fixer-upper & LineageOS 24.0 fleet provisioner.
# Auto-discovers all USB Pixel 4 devices, downloads/caches ROM + GApps once, upgrades
# or clean-installs, installs APKs + grants permissions + Doze-whitelists, silences
# UI/DND/volumes/bloat, optimizes AMOLED/battery/radios, and verifies each phone.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILES_DIR="$ROOT_DIR/files"
WALLPAPER_LOCAL="$FILES_DIR/pure_black_1080x2280.png"
WALLPAPER_REMOTE="/sdcard/Pictures/pure_black_1080x2280.png"

DRY_RUN=0
VERIFY_ONLY=0
USE_LATEST=0
NO_GAPPS=0
FORCE_CLEAN=0
UNATTENDED_ONLY=0
DO_BACKUP=0
INCLUDE_ANDROID_DATA=0
TRY_ADB_ROOT=0
DISABLE_GOOGLE_APP=0
OPEN_SETTINGS=0
KEEP_BLUETOOTH=0
KEEP_LOCATION=0
KEEP_DND_OFF=0
KEEP_VOLUMES=0
KEEP_BLOAT=0
STAY_AWAKE_USB=0
SKIP_AIRPLANE=0
OPEN_WALLPAPER=0
TIMEOUT_MS=60000
CHARGE_LIMIT=90
SKIP_APPS=0
SKIP_QUIET_UI=0
SKIP_BATTERY=0
SKIP_VERIFY=0
ENABLE_WIFI_ADB=1
WIFI_ADB_PORT=5555
FLEET_HOSTS_FILE=""
EXTRA_APKS=""
FILTER_SERIAL=""
ASSUME_YES=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run)                DRY_RUN=1; shift ;;
    --verify-only)            VERIFY_ONLY=1; shift ;;
    --latest)                 USE_LATEST=1; shift ;;
    --no-gapps)               NO_GAPPS=1; shift ;;
    --clean-install)          FORCE_CLEAN=1; shift ;;
    --unattended-only)        UNATTENDED_ONLY=1; shift ;;
    --backup)                 DO_BACKUP=1; shift ;;
    --include-android-data)   INCLUDE_ANDROID_DATA=1; shift ;;
    --try-adb-root)           TRY_ADB_ROOT=1; shift ;;
    --disable-google-app)     DISABLE_GOOGLE_APP=1; shift ;;
    --open-settings)          OPEN_SETTINGS=1; shift ;;
    --keep-bluetooth)         KEEP_BLUETOOTH=1; shift ;;
    --keep-location)          KEEP_LOCATION=1; shift ;;
    --keep-dnd-off)           KEEP_DND_OFF=1; shift ;;
    --keep-volumes)           KEEP_VOLUMES=1; shift ;;
    --keep-bloat)             KEEP_BLOAT=1; shift ;;
    --keep-awake-usb|--stay-awake-usb) STAY_AWAKE_USB=1; shift ;;
    --skip-airplane)          SKIP_AIRPLANE=1; shift ;;
    --open-wallpaper)         OPEN_WALLPAPER=1; shift ;;
    --no-wifi-adb)            ENABLE_WIFI_ADB=0; shift ;;
    --wifi-port)
      [ "$#" -lt 2 ] && { echo "ERROR: --wifi-port requires a port number." >&2; exit 2; }
      WIFI_ADB_PORT="$2"; shift 2 ;;
    --fleet-hosts)
      [ "$#" -lt 2 ] && { echo "ERROR: --fleet-hosts requires a file path." >&2; exit 2; }
      FLEET_HOSTS_FILE="$2"; shift 2 ;;
    --apk)
      [ "$#" -lt 2 ] && { echo "ERROR: --apk requires a path." >&2; exit 2; }
      if [ -n "$EXTRA_APKS" ]; then
        EXTRA_APKS="${EXTRA_APKS}"$'\n'"$2"
      else
        EXTRA_APKS="$2"
      fi
      shift 2 ;;
    --timeout-ms)
      [ "$#" -lt 2 ] && { echo "ERROR: --timeout-ms requires a value." >&2; exit 2; }
      TIMEOUT_MS="$2"; shift 2 ;;
    --charge-limit)
      [ "$#" -lt 2 ] && { echo "ERROR: --charge-limit requires a value." >&2; exit 2; }
      CHARGE_LIMIT="$2"; shift 2 ;;
    --skip-apps)              SKIP_APPS=1; shift ;;
    --skip-quiet-ui)          SKIP_QUIET_UI=1; shift ;;
    --skip-battery)           SKIP_BATTERY=1; shift ;;
    --skip-verify)            SKIP_VERIFY=1; shift ;;
    -s|--serial)
      [ "$#" -lt 2 ] && { echo "ERROR: $1 requires a serial." >&2; exit 2; }
      FILTER_SERIAL="$2"; shift 2 ;;
    -y|--yes)                 ASSUME_YES=1; shift ;;
    -h|--help)
      cat <<'EOF'
Usage: provision_pixel4s.sh [OPTIONS]

Single-command bulk fixer-upper for all connected Google Pixel 4 (flame) phones:
  1. Downloads & SHA-256 verifies LineageOS 24.0 + MindTheGapps 17 once (reuses files/).
  2. Upgrades or clean-installs each USB Pixel 4 (unattended phase first, then guided).
  3. Installs APKs (apks/*.apk, --apk <path>, and sibling android_recorder APK if built),
     grants runtime permissions, and Doze-whitelists com.bettermic.recorder.
  4. Silences haptics/UI sounds/DND/volumes/heads-up/LED and disables background bloat
     (Google Search/-1 screen, hotword listeners, Wellbeing, Android Auto, etc.).
  5. Applies AMOLED pure-black theme/wallpaper, 60 Hz cap, Bluetooth/Location/NFC off,
     Airplane Mode + Wi-Fi on (when no SIM), and 90% Charging Control.
  6. Runs post-upgrade verification, saves device_snapshot_after_<serial>.txt, and
     enables Wireless ADB on TCP port 5555 (saving IPs to fleet_hosts.txt).

Options:
  --dry-run               Read-only fleet scan, APK check, & settings preview.
  --verify-only           Read-only post-upgrade verification on connected Pixel 4s.
  --latest                Query official LineageOS API v2 + MindTheGapps latest release.
  --no-gapps              Provision without MindTheGapps (enables unattended upgrades).
  --clean-install         Force guided clean install (wipes /data) even on LineageOS.
  --unattended-only       Run only zero-touch devices; skip guided phones.
  --backup                Save read-only ADB backup before flashing each phone.
  --include-android-data  With --backup, also pull /sdcard/Android/data.
  --apk <path>            Extra APK to install on every phone (repeatable).
  --skip-apps             Skip APK installation, permission grant, & Doze whitelist.
  --try-adb-root          Attempt 'adb root' (Rooted debugging) to patch app prefs and
                          set persist.adb.tcp.port so Wireless ADB survives reboots.
  --disable-google-app    Already enabled by bloat cleanup; kept for compatibility.
  --open-settings         If non-root, open Launcher3 & AOSP Keyboard settings on phone.
  --keep-bloat            Do not disable Google Search/-1, hotword, Wellbeing, etc.
  --keep-dnd-off          Do not enable Do Not Disturb (Total Silence).
  --keep-volumes          Do not mute speaker volume streams to 0.
  --keep-bluetooth        Keep Bluetooth ON instead of turning it off.
  --keep-location         Keep Location ON instead of turning it off.
  --keep-awake-usb        Keep screen on while plugged into USB/AC (default: off).
  --skip-airplane         Skip Airplane Mode (cellular off) even when SIM is absent.
  --open-wallpaper        Open Wallpaper picker after pushing pure_black_1080x2280.png.
  --no-wifi-adb           Skip enabling Wireless ADB (TCP port 5555) and saving IPs.
  --wifi-port <port>      Wireless ADB TCP port (default: 5555).
  --fleet-hosts <path>    File to record serial->IP mappings (default: sibling
                          ../android_recorder/tools/fleet_hosts.txt if present).
  --timeout-ms <ms>       Screen timeout in ms (default: 60000).
  --charge-limit <pct>    LineageOS Charging Control cap % (default: 90).
  --skip-quiet-ui         Skip quiet-UI / DND / bloat configuration.
  --skip-battery          Skip AMOLED / battery configuration.
  --skip-verify           Skip final verification & snapshot.
  -s, --serial <serial>   Restrict to one device serial or IP:port target.
  -y, --yes               Skip initial fleet confirmation prompt.
  -h, --help              Show this help message.
EOF
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

case "$WIFI_ADB_PORT" in
  ''|*[!0-9]*) echo "ERROR: Invalid --wifi-port '$WIFI_ADB_PORT'." >&2; exit 2 ;;
esac

if [ -z "$FLEET_HOSTS_FILE" ]; then
  if [ -d "$ROOT_DIR/../android_recorder/tools" ]; then
    FLEET_HOSTS_FILE="$ROOT_DIR/../android_recorder/tools/fleet_hosts.txt"
  else
    FLEET_HOSTS_FILE="$ROOT_DIR/fleet_hosts.txt"
  fi
fi

# ------------------------------------------------------------
# Checksum & Artifact Helpers
# ------------------------------------------------------------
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
  [ -f "$manifest" ] || { echo "ERROR: Checksum manifest not found: $manifest" >&2; return 1; }
  if command -v shasum >/dev/null 2>&1; then
    (cd "$ROOT_DIR" && shasum -a 256 -c "$manifest")
  elif command -v sha256sum >/dev/null 2>&1; then
    (cd "$ROOT_DIR" && sha256sum -c "$manifest")
  else
    echo "ERROR: Neither shasum nor sha256sum found." >&2
    return 1
  fi
}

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

download_pinned() {
  local pinned_manifest="$ROOT_DIR/CHECKSUMS.sha256"
  [ -f "$pinned_manifest" ] || return 1
  local lineage_base="https://mirrorbits.lineageos.org/full/flame/20261210"
  local gapps_url="https://github.com/MindTheGapps/17.0.0-arm64/releases/download/MindTheGapps-17.0.0-arm64-20261127_104311/MindTheGapps-17.0.0-arm64-20261127_104311.zip"

  local line hash relpath dest fname actual url
  while IFS= read -r line <&3; do
    [ -z "$line" ] && continue
    hash="$(printf "%s\n" "$line" | awk '{print $1}')"
    relpath="$(printf "%s\n" "$line" | awk '{print $2}')"
    dest="$ROOT_DIR/$relpath"
    fname="$(basename "$relpath")"

    if [ -f "$dest" ]; then
      actual="$(sha256_file "$dest")"
      if [ "$actual" = "$hash" ]; then
        echo "  [CACHED] $relpath"
        continue
      fi
      echo "  [RETRY]  Checksum mismatch on $relpath; re-downloading..."
      rm -f "$dest"
    fi

    case "$fname" in
      MindTheGapps-*.zip) url="$gapps_url" ;;
      *)                  url="$lineage_base/$fname" ;;
    esac

    echo "  [FETCH]  $url"
    if ! curl -fSL --retry 3 --continue-at - -o "$dest" "$url"; then
      echo "  [WARN]   Failed downloading pinned URL: $url" >&2
      return 1
    fi
  done 3<"$pinned_manifest"

  sha256_check_file "$pinned_manifest" || return 1
  rm -f "$FILES_DIR/active_artifacts.env" "$FILES_DIR/CHECKSUMS.active.sha256"
}

download_latest_from_apis() {
  echo "  Querying official LineageOS API v2 (flame) and MindTheGapps 17.0.0-arm64 latest release..."
  local plan_tsv
  plan_tsv="$(python3 - <<'PY'
import json, urllib.request

def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "flame-lineageos-prep/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get_text(url):
    req = urllib.request.Request(url, headers={"User-Agent": "flame-lineageos-prep/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")

builds = get_json("https://download.lineageos.org/api/v2/devices/flame/builds")
if not builds:
    raise RuntimeError("No builds returned from LineageOS API for flame")
latest = builds[0]
want = {"boot.img", "dtbo.img", "vbmeta.img", "super_empty.img"}
rows = []
rom_name = None
rom_patch = "unknown"
for f in latest.get("files", []):
    fn = f.get("filename", "")
    if fn.endswith(".zip") or fn in want:
        sha = f.get("sha256", "").lower()
        url = f.get("url", "")
        if not sha or not url:
            raise RuntimeError(f"Missing sha256 or url for {fn}")
        rows.append((sha, fn, url))
        if fn.endswith(".zip"):
            rom_name = fn
            rom_patch = f.get("os_patch_level", "unknown")

if not rom_name or len(rows) < 5:
    raise RuntimeError(f"Incomplete LineageOS build files for flame: {[r[1] for r in rows]}")

rel = get_json("https://api.github.com/repos/MindTheGapps/17.0.0-arm64/releases/latest")
gapps_zip = gapps_url = gapps_sha = sha_url = None
for a in rel.get("assets", []):
    name = a.get("name", "")
    if name.endswith(".zip"):
        gapps_zip = name
        gapps_url = a.get("browser_download_url")
        dig = a.get("digest") or ""
        if dig.startswith("sha256:"):
            gapps_sha = dig.split(":", 1)[1].lower()
    elif name.endswith(".zip.sha256sum"):
        sha_url = a.get("browser_download_url")

if not gapps_sha and sha_url:
    txt = get_text(sha_url).strip()
    if txt:
        gapps_sha = txt.split()[0].lower()

if not gapps_zip or not gapps_url or not gapps_sha:
    raise RuntimeError("Could not resolve MindTheGapps 17.0.0-arm64 latest zip/sha256")

rows.append((gapps_sha, gapps_zip, gapps_url))
meta = {
    "version": latest.get("version", "24.0"),
    "date": latest.get("date", "unknown"),
    "patch": rom_patch,
    "rom": rom_name,
    "gapps": gapps_zip,
}
print("META\t" + json.dumps(meta))
for sha, fn, url in rows:
    print(f"FILE\t{sha}\t{fn}\t{url}")
PY
)"

  local active_manifest="$FILES_DIR/CHECKSUMS.active.sha256"
  local env_file="$FILES_DIR/active_artifacts.env"
  : > "$active_manifest"

  local rom_fn="" gapps_fn="" lin_ver="24.0" lin_date="" lin_patch=""
  local kind col1 col2 col3 dest
  while IFS=$'\t' read -r kind col1 col2 col3 <&3; do
    [ -z "$kind" ] && continue
    if [ "$kind" = "META" ]; then
      eval "$(python3 -c '
import json, shlex, sys
m = json.loads(sys.argv[1])
print("lin_ver=" + shlex.quote(str(m["version"])))
print("lin_date=" + shlex.quote(str(m["date"])))
print("lin_patch=" + shlex.quote(str(m["patch"])))
print("rom_fn=" + shlex.quote(str(m["rom"])))
print("gapps_fn=" + shlex.quote(str(m["gapps"])))
' "$col1")"
      continue
    fi
    if [ "$kind" = "FILE" ]; then
      local sha="$col1" fn="$col2" url="$col3"
      dest="$FILES_DIR/$fn"
      if [ -f "$dest" ] && [ "$(sha256_file "$dest")" = "$sha" ]; then
        echo "  [CACHED] files/$fn"
      else
        [ -f "$dest" ] && rm -f "$dest"
        echo "  [FETCH]  $url"
        curl -fSL --retry 3 --continue-at - -o "$dest" "$url"
      fi
      printf "%s  files/%s\n" "$sha" "$fn" >> "$active_manifest"
    fi
  done 3<<EOF
$plan_tsv
EOF

  cat > "$env_file" <<EOF
ROM_ZIP="$FILES_DIR/$rom_fn"
GAPPS_ZIP="$FILES_DIR/$gapps_fn"
BOOT_IMG="$FILES_DIR/boot.img"
DTBO_IMG="$FILES_DIR/dtbo.img"
VBMETA_IMG="$FILES_DIR/vbmeta.img"
SUPER_EMPTY_IMG="$FILES_DIR/super_empty.img"
LINEAGE_VERSION="${lin_ver} (${lin_date})"
OS_PATCH_LEVEL="${lin_patch}"
EOF

  sha256_check_file "$active_manifest"
}

ensure_artifacts() {
  mkdir -p "$FILES_DIR"
  resolve_active_artifacts
  if [ "$USE_LATEST" -eq 0 ]; then
    if [ -f "$ACTIVE_CHECKSUMS" ] && sha256_check_file "$ACTIVE_CHECKSUMS" >/dev/null 2>&1; then
      echo "  [OK] Cached binaries verified ($ACTIVE_CHECKSUMS)."
      return 0
    fi
    if [ "$ACTIVE_CHECKSUMS" != "$ROOT_DIR/CHECKSUMS.sha256" ] && sha256_check_file "$ROOT_DIR/CHECKSUMS.sha256" >/dev/null 2>&1; then
      rm -f "$FILES_DIR/active_artifacts.env" "$FILES_DIR/CHECKSUMS.active.sha256"
      resolve_active_artifacts
      echo "  [OK] Cached pinned binaries verified."
      return 0
    fi
    echo "  Downloading/verifying pinned artifacts from CHECKSUMS.sha256..."
    if download_pinned; then
      resolve_active_artifacts
      return 0
    fi
    echo "  Pinned download failed or rotated off mirror; falling back to latest official builds..."
  fi
  download_latest_from_apis
  resolve_active_artifacts
}

# ------------------------------------------------------------
# APK Resolution & Installation
# ------------------------------------------------------------
APK_LIST=""
resolve_apk_list() {
  APK_LIST=""
  local cand="" f=""
  add_apk() {
    local p="$1"
    [ -f "$p" ] || return 0
    case "$APK_LIST" in
      *"$p"*) return 0 ;;
    esac
    if [ -n "$APK_LIST" ]; then
      APK_LIST="${APK_LIST}"$'\n'"${p}"
    else
      APK_LIST="$p"
    fi
  }

  if [ -n "$EXTRA_APKS" ]; then
    while IFS= read -r f <&3; do
      [ -z "$f" ] && continue
      if [ ! -f "$f" ]; then
        echo "  [WARN] Specified --apk not found: $f" >&2
      else
        add_apk "$f"
      fi
    done 3<<EOF
$EXTRA_APKS
EOF
  fi

  if [ -d "$ROOT_DIR/apks" ]; then
    for f in "$ROOT_DIR/apks/"*.apk; do
      [ -f "$f" ] || continue
      add_apk "$f"
    done
  fi

  local rec_rel="" rec_dbg=""
  for f in "$ROOT_DIR/../android_recorder/app/build/outputs/apk/release/"*.apk; do
    [ -f "$f" ] || continue
    rec_rel="$f"
    break
  done
  rec_dbg="$ROOT_DIR/../android_recorder/app/build/outputs/apk/debug/app-debug.apk"
  if [ -n "$rec_rel" ]; then
    add_apk "$rec_rel"
  elif [ -f "$rec_dbg" ]; then
    add_apk "$rec_dbg"
  fi
}

install_apps() {
  local s="$1" dry="$2"
  resolve_apk_list
  echo "  [$s] Apps, Permissions & Doze Whitelist ($([ "$dry" -eq 1 ] && echo "DRY RUN" || echo "APPLY")):"

  local apk
  if [ -z "$APK_LIST" ]; then
    echo "    [INFO]   No APKs found in --apk, apks/, or ../android_recorder/app/build/outputs/apk/"
  else
    while IFS= read -r apk <&3; do
      [ -z "$apk" ] && continue
      if [ "$dry" -eq 1 ]; then
        echo "    [PLAN]   Would install (-r -g): $apk"
      else
        echo "    [INST]   adb install -r -g $(basename "$apk")"
        adb -s "$s" install -r -g "$apk" </dev/null
      fi
    done 3<<EOF
$APK_LIST
EOF
  fi

  local has_rec=0 wl_status="no" perm
  if adb -s "$s" shell pm list packages com.bettermic.recorder </dev/null 2>/dev/null | tr -d '\r' | grep -qx "package:com.bettermic.recorder"; then
    has_rec=1
  fi

  if [ "$has_rec" -eq 1 ]; then
    if adb -s "$s" shell dumpsys deviceidle whitelist </dev/null 2>/dev/null | tr -d '\r' | grep -qi "com.bettermic.recorder"; then
      wl_status="yes"
    fi
    if [ "$dry" -eq 1 ]; then
      echo "    [INFO]   com.bettermic.recorder installed; Doze whitelist=$wl_status (target: yes)"
    else
      for perm in \
        android.permission.RECORD_AUDIO \
        android.permission.CAMERA \
        android.permission.POST_NOTIFICATIONS \
        android.permission.ACCESS_LOCAL_NETWORK
      do
        adb -s "$s" shell pm grant com.bettermic.recorder "$perm" </dev/null >/dev/null 2>&1 || true
      done
      adb -s "$s" shell dumpsys deviceidle whitelist +com.bettermic.recorder </dev/null >/dev/null
      adb -s "$s" shell cmd appops set com.bettermic.recorder RUN_ANY_IN_BACKGROUND allow </dev/null >/dev/null 2>&1 || true
      echo "    [SET]    com.bettermic.recorder permissions granted + Doze whitelisted"
    fi
  else
    echo "    [INFO]   com.bettermic.recorder not present on device"
  fi
}

# ------------------------------------------------------------
# Device Discovery & Helpers
# ------------------------------------------------------------
FLEET_RECORDS=""
SEEN_SERIALS=""
SEEN_HW_SERIALS=""

add_fleet_record() {
  local rec="$1"
  if [ -n "$FLEET_RECORDS" ]; then
    FLEET_RECORDS="${FLEET_RECORDS}"$'\n'"${rec}"
  else
    FLEET_RECORDS="$rec"
  fi
}

mark_seen() { SEEN_SERIALS="${SEEN_SERIALS} $1 "; }
is_seen() {
  case "$SEEN_SERIALS" in
    *" $1 "*) return 0 ;;
    *) return 1 ;;
  esac
}

mark_hw_seen() { SEEN_HW_SERIALS="${SEEN_HW_SERIALS} $1 "; }
is_hw_seen() {
  case "$SEEN_HW_SERIALS" in
    *" $1 "*) return 0 ;;
    *) return 1 ;;
  esac
}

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

discover_fleet() {
  FLEET_RECORDS=""
  SEEN_SERIALS=""
  SEEN_HW_SERIALS=""
  local adb_list usb_lines="" tcp_lines="" ordered_lines="" fb_list line serial state hw_serial dev_code locked lineage_ver android_rel has_gapps os_label action fb_prod fb_unlocked

  adb_list="$(adb devices 2>/dev/null | tr -d '\r' || true)"
  while IFS= read -r line <&3; do
    [ -z "$line" ] && continue
    case "$line" in
      "List of devices attached"*|\**) continue ;;
    esac
    serial="$(printf "%s\n" "$line" | awk '{print $1}')"
    [ -z "$serial" ] && continue
    if is_tcp_target "$serial"; then
      tcp_lines="${tcp_lines}${line}"$'\n'
    else
      usb_lines="${usb_lines}${line}"$'\n'
    fi
  done 3<<EOF
$adb_list
EOF
  ordered_lines="${usb_lines}${tcp_lines}"

  while IFS= read -r line <&3; do
    [ -z "$line" ] && continue
    serial="$(printf "%s\n" "$line" | awk '{print $1}')"
    state="$(printf "%s\n" "$line" | awk '{print $2}')"
    [ -z "$serial" ] && continue

    if [ "$state" != "device" ]; then
      if [ -n "$FILTER_SERIAL" ] && [ "$serial" != "$FILTER_SERIAL" ]; then
        continue
      fi
      mark_seen "$serial"
      add_fleet_record "${serial}|adb:${state}|unknown|unknown|unknown|OFFLINE_OR_UNAUTH"
      continue
    fi

    hw_serial="$(get_hw_serial "$serial")"
    if [ -n "$FILTER_SERIAL" ] && [ "$serial" != "$FILTER_SERIAL" ] && [ "$hw_serial" != "$FILTER_SERIAL" ]; then
      continue
    fi
    if is_hw_seen "$hw_serial"; then
      echo "  [SKIP] Duplicate ADB handle $serial (already targeting $hw_serial over USB)."
      continue
    fi
    mark_seen "$serial"
    mark_seen "$hw_serial"
    mark_hw_seen "$hw_serial"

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
    [ -n "$lineage_ver" ] && os_label="Lineage ${lineage_ver}"

    if [ "$locked" != "0" ]; then
      action="LOCKED_BOOTLOADER"
    elif [ "$FORCE_CLEAN" -eq 1 ] || [ -z "$lineage_ver" ]; then
      action="CLEAN_INSTALL_GUIDED"
    else
      case "$lineage_ver" in
        24.0-*)
          if [ -n "${TARGET_BUILD_DATE:-}" ] && case "$lineage_ver" in 24.0-${TARGET_BUILD_DATE}*) true ;; *) false ;; esac; then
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

    if is_tcp_target "$serial"; then
      case "$action" in
        UPDATE_UNATTENDED|UPGRADE_GUIDED|CLEAN_INSTALL_GUIDED)
          action="USB_REQUIRED_FOR_FLASH" ;;
      esac
    fi

    add_fleet_record "${serial}|adb:device|${os_label}|locked=${locked:-?}|gapps=${has_gapps}|${action}"
  done 3<<EOF
$ordered_lines
EOF

  fb_list="$(fastboot devices 2>/dev/null | tr -d '\r' || true)"
  while IFS= read -r line <&3; do
    [ -z "$line" ] && continue
    serial="$(printf "%s\n" "$line" | awk '{print $1}')"
    [ -z "$serial" ] && continue
    if [ -n "$FILTER_SERIAL" ] && [ "$serial" != "$FILTER_SERIAL" ]; then
      continue
    fi
    is_seen "$serial" && continue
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
$fb_list
EOF
}

# ------------------------------------------------------------
# Backup, Wait, Sideload & Fastboot Helpers
# ------------------------------------------------------------
backup_device() {
  local s="$1"
  local stamp backup_dir user_pkgs line pkg apk_paths apk_path pkg_dir media_dirs d has_files
  stamp="$(date '+%Y%m%d-%H%M%S')"
  backup_dir="$ROOT_DIR/backups/pre-upgrade-${s}-${stamp}"
  mkdir -p "$backup_dir/apks" "$backup_dir/sdcard"
  echo "  [$s] Backing up to $backup_dir..."

  adb -s "$s" shell getprop </dev/null | tr -d '\r' > "$backup_dir/getprop.txt"
  adb -s "$s" shell pm list packages -3 -f </dev/null | tr -d '\r' | sort > "$backup_dir/packages_third_party.txt"
  adb -s "$s" shell settings list system </dev/null | tr -d '\r' > "$backup_dir/settings_system.txt"
  adb -s "$s" shell settings list secure </dev/null | tr -d '\r' > "$backup_dir/settings_secure.txt"
  adb -s "$s" shell settings list global </dev/null | tr -d '\r' > "$backup_dir/settings_global.txt"
  adb -s "$s" shell ls -laR /sdcard/ </dev/null 2>/dev/null | tr -d '\r' > "$backup_dir/sdcard_listing.txt" || true

  user_pkgs="$(adb -s "$s" shell pm list packages -3 </dev/null | tr -d '\r' | sort)"
  while IFS= read -r line <&3; do
    [ -z "$line" ] && continue
    pkg="${line#package:}"
    [ -z "$pkg" ] && continue
    apk_paths="$(adb -s "$s" shell pm path "$pkg" </dev/null 2>/dev/null | tr -d '\r' | sed 's/^package://')"
    if [ -n "$apk_paths" ]; then
      pkg_dir="$backup_dir/apks/$pkg"
      mkdir -p "$pkg_dir"
      while IFS= read -r apk_path <&4; do
        [ -z "$apk_path" ] && continue
        adb -s "$s" pull "$apk_path" "$pkg_dir/" </dev/null >/dev/null
      done 4<<EOF
$apk_paths
EOF
    fi
  done 3<<EOF
$user_pkgs
EOF

  media_dirs="DCIM Documents Download Movies Music Pictures Podcasts Recordings Ringtones"
  for d in $media_dirs; do
    has_files="$(adb -s "$s" shell "ls -A /sdcard/$d 2>/dev/null | head -n 1" </dev/null | tr -d '\r')"
    if [ -n "$has_files" ]; then
      adb -s "$s" pull "/sdcard/$d" "$backup_dir/sdcard/" </dev/null >/dev/null
    fi
  done

  if [ "$INCLUDE_ANDROID_DATA" -eq 1 ]; then
    mkdir -p "$backup_dir/sdcard/Android"
    adb -s "$s" pull "/sdcard/Android/data" "$backup_dir/sdcard/Android/" </dev/null >/dev/null
  fi
  echo "  [$s] Backup saved ($(du -sh "$backup_dir" | awk '{print $1}'))."
}

wait_for_fastboot_state() {
  local s="$1" tries=0
  echo "  [$s] Waiting for fastboot mode..."
  while [ "$tries" -lt 45 ]; do
    if fastboot devices 2>/dev/null | awk '{print $1}' | grep -qx "$s"; then
      echo "  [$s] In fastboot mode."
      return 0
    fi
    sleep 1
    tries=$((tries + 1))
  done
  echo "  [$s] ERROR: Timed out waiting for fastboot." >&2
  return 1
}

wait_for_sideload_state() {
  local s="$1" max_tries="${2:-60}" tries=0 st=""
  echo "  [$s] Waiting for ADB sideload state..."
  while [ "$tries" -lt "$max_tries" ]; do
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

wait_for_sideload_exit() {
  local s="$1" tries=0 st=""
  while [ "$tries" -lt 15 ]; do
    st="$(adb -s "$s" get-state </dev/null 2>/dev/null || true)"
    [ "$st" != "sideload" ] && return 0
    sleep 1
    tries=$((tries + 1))
  done
}

wait_for_android_boot() {
  local s="$1" tries=0 st="" boot_done=""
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
  echo "  [$s] Note: progress climbs to ~47% while flashing/verifying A/B slot (takes 1-3 min)."
  set +e
  adb -s "$s" sideload "$zip_path" </dev/null
  local rc=$?
  set -e
  if [ "$rc" -ne 0 ]; then
    echo "  [$s] NOTE: 'adb sideload' exited $rc (normal on Lineage Recovery when switching slots)."
  fi
}

wake_and_alert() {
  local s="$1"
  adb -s "$s" shell input keyevent KEYCODE_WAKEUP </dev/null 2>/dev/null || true
  printf '\a'
}

# ------------------------------------------------------------
# Quiet UI, DND, Volume Mute & Bloat Cleanup
# ------------------------------------------------------------
patch_bool_pref_as_root() {
  local s="$1" pref_file="$2" pref_key="$3" pref_val="$4"
  adb -s "$s" shell "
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

configure_quiet_ui() {
  local s="$1" dry="$2"
  local os_settings="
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
system notification_light_pulse 0 Notification_LED_pulse
system accelerometer_rotation 0 Lock_screen_rotation
secure charging_sounds_enabled 0 Charging_sounds
secure charging_vibration_enabled 0 Charging_vibration
global power_sounds_enabled 0 Power/charging_sounds_(global)
global dock_sounds_enabled 0 Dock_sounds
global dock_sounds_enabled_when_accessbility 0 Dock_sounds_(accessibility)
global emergency_tone 0 Emergency_tone
global heads_up_notifications_enabled 0 Heads-up_popups
"
  echo "  [$s] Quiet UI, DND, Volumes & Bloat ($([ "$dry" -eq 1 ] && echo "DRY RUN" || echo "APPLY")):"
  local ns key target desc curr after
  while IFS=' ' read -r ns key target desc <&3; do
    [ -z "${ns:-}" ] && continue
    curr="$(adb -s "$s" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
    if [ "$dry" -eq 1 ]; then
      if [ "$curr" = "$target" ]; then
        printf "    [OK]     %-8s %-39s %s (%s)\n" "$ns" "$key" "$curr" "$desc"
      else
        printf "    [CHANGE] %-8s %-39s %s -> %s (%s)\n" "$ns" "$key" "$curr" "$target" "$desc"
      fi
    else
      adb -s "$s" shell settings put "$ns" "$key" "$target" </dev/null
      after="$(adb -s "$s" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
      printf "    [SET]    %-8s %-39s %s -> %s (%s)\n" "$ns" "$key" "$curr" "$after" "$desc"
    fi
  done 3<<EOF
$os_settings
EOF

  local dnd_now
  dnd_now="$(adb -s "$s" shell settings get global zen_mode </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$KEEP_DND_OFF" -eq 0 ]; then
    if [ "$dry" -eq 1 ]; then
      echo "    [INFO]   DND zen_mode=${dnd_now:-0} -> on (Total Silence)"
    else
      adb -s "$s" shell cmd notification set_dnd on </dev/null >/dev/null
      echo "    [SET]    DND enabled (cmd notification set_dnd on)"
    fi
  else
    echo "    [SKIP]   DND unchanged (--keep-dnd-off, zen_mode=${dnd_now:-0})"
  fi

  if [ "$KEEP_VOLUMES" -eq 0 ]; then
    if [ "$dry" -eq 1 ]; then
      echo "    [INFO]   Speaker volume streams 1..5 -> 0 (system/ring/music/alarm/notification)"
    else
      local st
      for st in 1 2 3 4 5; do
        adb -s "$s" shell cmd media_session volume --stream "$st" --set 0 </dev/null >/dev/null 2>&1 || true
      done
      echo "    [SET]    Speaker volume streams 1..5 muted to 0"
    fi
  else
    echo "    [SKIP]   Speaker volumes unchanged (--keep-volumes)"
  fi

  local installed_pkgs enabled_pkgs kbd_pkg curr_op after_op
  installed_pkgs="$(adb -s "$s" shell pm list packages </dev/null 2>/dev/null | tr -d '\r')"
  enabled_pkgs="$(adb -s "$s" shell pm list packages -e </dev/null 2>/dev/null | tr -d '\r')"
  for kbd_pkg in com.android.inputmethod.latin com.google.android.inputmethod.latin; do
    if printf "%s\n" "$installed_pkgs" | grep -qx "package:$kbd_pkg"; then
      curr_op="$(adb -s "$s" shell cmd appops get "$kbd_pkg" VIBRATE </dev/null 2>/dev/null | tr -d '\r' | head -n 1 || true)"
      if [ "$dry" -eq 1 ]; then
        printf "    [INFO]   %-36s %s -> ignore\n" "$kbd_pkg" "${curr_op:-unknown}"
      else
        adb -s "$s" shell cmd appops set "$kbd_pkg" VIBRATE ignore </dev/null
        after_op="$(adb -s "$s" shell cmd appops get "$kbd_pkg" VIBRATE </dev/null 2>/dev/null | tr -d '\r' | head -n 1 || true)"
        printf "    [SET]    %-36s %s\n" "$kbd_pkg" "${after_op:-ignore}"
      fi
    fi
  done

  local bloat_pkgs="
com.google.android.googlequicksearchbox
com.android.hotwordenrollment.okgoogle
com.android.hotwordenrollment.xgoogle
com.google.android.apps.wellbeing
com.google.android.projection.gearhead
com.google.android.feedback
com.android.printspooler
com.android.bips
"
  local bpkg disabled_google=0
  if [ "$KEEP_BLOAT" -eq 0 ]; then
    for bpkg in $bloat_pkgs; do
      if printf "%s\n" "$enabled_pkgs" | grep -qx "package:$bpkg"; then
        if [ "$dry" -eq 1 ]; then
          echo "    [CHANGE] Disable bloat package: $bpkg"
        else
          adb -s "$s" shell pm disable-user --user 0 "$bpkg" </dev/null >/dev/null 2>&1 || true
          echo "    [SET]    Disabled $bpkg"
          [ "$bpkg" = "com.google.android.googlequicksearchbox" ] && disabled_google=1
        fi
      fi
    done
    [ "$disabled_google" -eq 1 ] && adb -s "$s" shell am force-stop com.android.launcher3 </dev/null >/dev/null 2>&1 || true
  else
    echo "    [SKIP]   Background bloat packages kept (--keep-bloat)"
  fi

  local uid_now elevated_root=0
  uid_now="$(adb -s "$s" shell id -u </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$dry" -eq 1 ]; then
    if [ "$uid_now" = "0" ]; then
      echo "    [INFO]   ADB uid=0: live run can patch Launcher3 (-1) & AOSP Keyboard SharedPreferences."
    else
      echo "    [INFO]   ADB uid=$uid_now: AOSP Keyboard click sound uses --try-adb-root or --open-settings."
    fi
    return 0
  fi

  if [ "$uid_now" != "0" ] && [ "$TRY_ADB_ROOT" -eq 1 ]; then
    set +e
    adb -s "$s" root </dev/null >/dev/null 2>&1
    set -e
    adb -s "$s" wait-for-device
    uid_now="$(adb -s "$s" shell id -u </dev/null 2>/dev/null | tr -d '\r')"
    [ "$uid_now" = "0" ] && elevated_root=1
  fi

  local need_launcher=0 need_keyboard=1 l_file l_res k_patched=0 k_file r1 r2
  if [ "$KEEP_BLOAT" -eq 1 ] && [ "$DISABLE_GOOGLE_APP" -eq 0 ]; then
    need_launcher=1
  fi

  if [ "$uid_now" = "0" ]; then
    if [ "$need_launcher" -eq 1 ]; then
      l_file="/data/data/com.android.launcher3/shared_prefs/com.android.launcher3.prefs.xml"
      l_res="$(patch_bool_pref_as_root "$s" "$l_file" "pref_enable_minus_one" "false")"
      if [ "$l_res" = "PATCHED" ]; then
        adb -s "$s" shell am force-stop com.android.launcher3 </dev/null
        echo "    [PATCH]  Launcher3 pref_enable_minus_one=false"
        need_launcher=0
      fi
    fi
    for k_file in \
      "/data/user_de/0/com.android.inputmethod.latin/shared_prefs/com.android.inputmethod.latin_preferences.xml" \
      "/data/data/com.android.inputmethod.latin/shared_prefs/com.android.inputmethod.latin_preferences.xml"
    do
      if adb -s "$s" shell "test -f '$k_file'" </dev/null 2>/dev/null; then
        r1="$(patch_bool_pref_as_root "$s" "$k_file" "sound_on" "false")"
        r2="$(patch_bool_pref_as_root "$s" "$k_file" "vibrate_on" "false")"
        if [ "$r1" = "PATCHED" ] && [ "$r2" = "PATCHED" ]; then
          echo "    [PATCH]  AOSP Keyboard sound_on=false, vibrate_on=false"
          k_patched=1
        fi
      fi
    done
    if [ "$k_patched" -eq 1 ]; then
      adb -s "$s" shell am force-stop com.android.inputmethod.latin </dev/null
      need_keyboard=0
    fi
    if [ "$elevated_root" -eq 1 ]; then
      adb -s "$s" unroot </dev/null >/dev/null 2>&1 || true
      adb -s "$s" wait-for-device
    fi
  elif [ "$DISABLE_GOOGLE_APP" -eq 1 ] && [ "$need_launcher" -eq 1 ]; then
    if printf "%s\n" "$installed_pkgs" | grep -qx "package:com.google.android.googlequicksearchbox"; then
      adb -s "$s" shell pm disable-user --user 0 com.google.android.googlequicksearchbox </dev/null
      adb -s "$s" shell am force-stop com.android.launcher3 </dev/null
      echo "    [SET]    Disabled com.google.android.googlequicksearchbox"
    fi
    need_launcher=0
  fi

  if [ "$need_launcher" -eq 1 ] || [ "$need_keyboard" -eq 1 ]; then
    [ "$need_launcher" -eq 1 ] && echo "    [NOTE]   Launcher3 -1 screen: Home settings -> Show Google App OFF (or omit --keep-bloat)"
    [ "$need_keyboard" -eq 1 ] && echo "    [NOTE]   AOSP Keyboard click sound: Preferences -> Sound on keypress OFF (or use --try-adb-root)"
    if [ "$OPEN_SETTINGS" -eq 1 ]; then
      if [ "$need_launcher" -eq 1 ]; then
        adb -s "$s" shell am start -a android.intent.action.APPLICATION_PREFERENCES -n com.android.launcher3/.settings.SettingsActivity </dev/null >/dev/null
      fi
      if [ "$need_keyboard" -eq 1 ]; then
        if [ "$need_launcher" -eq 1 ]; then
          printf "  [%s] Toggle OFF 'Show Google App', then press Enter for AOSP Keyboard settings: " "$s"
          read -r _
        fi
        adb -s "$s" shell am start -n com.android.inputmethod.latin/.settings.SettingsActivity </dev/null >/dev/null
      fi
    fi
  fi
}

# ------------------------------------------------------------
# Battery, Radios & AMOLED Configuration
# ------------------------------------------------------------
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

configure_battery() {
  local s="$1" dry="$2"
  echo "  [$s] Battery, Radios & AMOLED ($([ "$dry" -eq 1 ] && echo "DRY RUN" || echo "APPLY")):"

  local black_overlay wallpaper_dim
  black_overlay="$(adb -s "$s" shell cmd overlay list </dev/null 2>/dev/null | grep "org.lineageos.overlay.customization.blacktheme" | head -n 1 | tr -d '\r' || true)"
  wallpaper_dim="$(adb -s "$s" shell cmd wallpaper get-dim-amount </dev/null 2>/dev/null | tr -d '\r' || true)"
  if [ "$dry" -eq 1 ]; then
    echo "    [INFO]   Pure black overlay : ${black_overlay:-not found}"
    echo "    [INFO]   Wallpaper dim      : ${wallpaper_dim:-unknown} -> 1.0"
    echo "    [INFO]   Wallpaper PNG      : $WALLPAPER_REMOTE (auto-generated if absent)"
  else
    adb -s "$s" shell cmd uimode night yes </dev/null >/dev/null
    adb -s "$s" shell cmd overlay enable org.lineageos.overlay.customization.blacktheme </dev/null
    adb -s "$s" shell cmd wallpaper set-dim-amount 1.0 </dev/null >/dev/null
    [ -f "$WALLPAPER_LOCAL" ] || generate_black_png
    adb -s "$s" shell mkdir -p /sdcard/Pictures </dev/null >/dev/null
    adb -s "$s" push "$WALLPAPER_LOCAL" "$WALLPAPER_REMOTE" </dev/null >/dev/null
    adb -s "$s" shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d "file://$WALLPAPER_REMOTE" </dev/null >/dev/null
    echo "    [SET]    Night mode=yes, Pure black overlay enabled, wallpaper dim=1.0, pushed $WALLPAPER_REMOTE"
    if [ "$OPEN_WALLPAPER" -eq 1 ]; then
      adb -s "$s" shell am start -a android.intent.action.SET_WALLPAPER </dev/null >/dev/null 2>&1 || true
    fi
  fi

  local stay_val=0
  [ "$STAY_AWAKE_USB" -eq 1 ] && stay_val=3
  local batt_settings="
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
global stay_on_while_plugged_in $stay_val Stay_awake_while_plugged_in
"
  if [ "$KEEP_LOCATION" -eq 0 ]; then
    batt_settings="${batt_settings}
secure location_mode 0 Disable_Location"
  fi

  local ns key target desc curr after
  while IFS=' ' read -r ns key target desc <&3; do
    [ -z "${ns:-}" ] && continue
    curr="$(adb -s "$s" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
    if [ "$dry" -eq 1 ]; then
      if [ "$curr" = "$target" ]; then
        printf "    [OK]     %-8s %-36s %s (%s)\n" "$ns" "$key" "$curr" "$desc"
      else
        printf "    [CHANGE] %-8s %-36s %s -> %s (%s)\n" "$ns" "$key" "$curr" "$target" "$desc"
      fi
    else
      adb -s "$s" shell settings put "$ns" "$key" "$target" </dev/null
      after="$(adb -s "$s" shell settings get "$ns" "$key" </dev/null 2>/dev/null | tr -d '\r')"
      printf "    [SET]    %-8s %-36s %s -> %s (%s)\n" "$ns" "$key" "$curr" "$after" "$desc"
    fi
  done 3<<EOF
$batt_settings
EOF

  local sim_state nfc_state airplane_now wifi_now bt_now
  sim_state="$(adb -s "$s" shell getprop gsm.sim.state </dev/null 2>/dev/null | tr -d '\r')"
  nfc_state="$(adb -s "$s" shell dumpsys nfc </dev/null 2>/dev/null | awk -F= '/mState=/ {print $2; exit}' | tr -d '\r' || true)"
  airplane_now="$(adb -s "$s" shell settings get global airplane_mode_on </dev/null 2>/dev/null | tr -d '\r')"
  wifi_now="$(adb -s "$s" shell settings get global wifi_on </dev/null 2>/dev/null | tr -d '\r')"
  bt_now="$(adb -s "$s" shell settings get global bluetooth_on </dev/null 2>/dev/null | tr -d '\r')"

  if [ "$dry" -eq 1 ]; then
    echo "    [INFO]   NFC mState=${nfc_state:-unknown} -> off"
    if [ "$KEEP_BLUETOOTH" -eq 1 ]; then
      echo "    [INFO]   Bluetooth=${bt_now:-unknown} (--keep-bluetooth)"
    else
      echo "    [INFO]   Bluetooth=${bt_now:-unknown} -> off (default; pass --keep-bluetooth to preserve)"
    fi
    echo "    [INFO]   SIM=${sim_state:-unknown}, airplane=${airplane_now:-unknown}, wifi=${wifi_now:-unknown}"
    adb -s "$s" shell dumpsys lineagehealth </dev/null 2>/dev/null | sed -n '/ChargingControlController Configuration:/,/ChargingControlController State:/p' | tr -d '\r' | sed 's/^/    /' || true
  else
    if adb -s "$s" shell cmd nfc disable-nfc persist </dev/null >/dev/null 2>&1; then
      echo "    [SET]    NFC disabled (cmd nfc disable-nfc persist)"
    elif adb -s "$s" shell svc nfc disable </dev/null >/dev/null 2>&1; then
      echo "    [SET]    NFC disabled (svc nfc disable)"
    else
      echo "    [WARN]   Could not disable NFC"
    fi

    if [ "$SKIP_AIRPLANE" -eq 0 ] && [ "$sim_state" = "ABSENT" ]; then
      adb -s "$s" shell cmd connectivity airplane-mode enable </dev/null >/dev/null
      sleep 2
      [ "$wifi_now" != "0" ] && adb -s "$s" shell svc wifi enable </dev/null >/dev/null
      if [ "$KEEP_BLUETOOTH" -eq 1 ]; then
        [ "$bt_now" = "1" ] && adb -s "$s" shell svc bluetooth enable </dev/null >/dev/null
        echo "    [SET]    Airplane Mode ON (cellular off), Wi-Fi kept ON, Bluetooth preserved ($bt_now)"
      else
        adb -s "$s" shell svc bluetooth disable </dev/null >/dev/null
        echo "    [SET]    Airplane Mode ON (cellular off), Wi-Fi kept ON, Bluetooth OFF"
      fi
    else
      echo "    [SKIP]   Airplane Mode unchanged (SIM='$sim_state', skip_airplane=$SKIP_AIRPLANE)"
      if [ "$KEEP_BLUETOOTH" -eq 0 ]; then
        adb -s "$s" shell svc bluetooth disable </dev/null >/dev/null
        echo "    [SET]    Bluetooth OFF"
      fi
    fi

    adb -s "$s" shell content call --uri content://lineagesettings/system --method PUT_system --arg charging_control_enabled --extra value:s:1 </dev/null >/dev/null
    adb -s "$s" shell content call --uri content://lineagesettings/system --method PUT_system --arg charging_control_mode --extra value:s:3 </dev/null >/dev/null
    adb -s "$s" shell content call --uri content://lineagesettings/system --method PUT_system --arg charging_control_charging_limit --extra "value:s:${CHARGE_LIMIT}" </dev/null >/dev/null
    adb -s "$s" shell content call --uri content://lineagesettings/secure --method PUT_secure --arg stats_collection --extra value:s:0 </dev/null >/dev/null
    echo "    [SET]    Charging Control enabled (mode=3 Limit, limit=${CHARGE_LIMIT}%), stats_collection=0"
  fi
}

# ------------------------------------------------------------
# Post-Upgrade Verification
# ------------------------------------------------------------
verify_device() {
  local s="$1"
  local hw_serial safe_hw out_file
  hw_serial="$(get_hw_serial "$s")"
  safe_hw="$(printf "%s" "$hw_serial" | tr ':/' '__')"
  out_file="$ROOT_DIR/device_snapshot_after_${safe_hw}.txt"
  local p=0 w=0 f=0
  vpass() { p=$((p + 1)); printf "    [PASS] %s\n" "$1"; }
  vwarn() { w=$((w + 1)); printf "    [WARN] %s\n" "$1"; }
  vfail() { f=$((f + 1)); printf "    [FAIL] %s\n" "$1"; }

  echo "  [$s] Post-Upgrade Verification (Read-Only):"
  local dev_code lineage_ver android_rel android_sdk sec_patch kernel_rel slot_suffix features lshal_out svc_list user_pkgs all_pkgs bt_val nfc_val cc_enabled wifi_ip tcp_port persist_port
  dev_code="$(adb -s "$s" shell getprop ro.product.device </dev/null 2>/dev/null | tr -d '\r')"
  lineage_ver="$(adb -s "$s" shell getprop ro.lineage.version </dev/null 2>/dev/null | tr -d '\r')"
  android_rel="$(adb -s "$s" shell getprop ro.build.version.release </dev/null 2>/dev/null | tr -d '\r')"
  android_sdk="$(adb -s "$s" shell getprop ro.build.version.sdk </dev/null 2>/dev/null | tr -d '\r')"
  sec_patch="$(adb -s "$s" shell getprop ro.build.version.security_patch </dev/null 2>/dev/null | tr -d '\r')"
  kernel_rel="$(adb -s "$s" shell uname -r </dev/null 2>/dev/null | tr -d '\r')"
  slot_suffix="$(adb -s "$s" shell getprop ro.boot.slot_suffix </dev/null 2>/dev/null | tr -d '\r')"
  features="$(adb -s "$s" shell pm list features </dev/null 2>/dev/null | tr -d '\r')"
  lshal_out="$(adb -s "$s" shell lshal </dev/null 2>/dev/null | tr -d '\r' || true)"
  svc_list="$(adb -s "$s" shell service list </dev/null 2>/dev/null | tr -d '\r' || true)"
  user_pkgs="$(adb -s "$s" shell pm list packages -3 </dev/null 2>/dev/null | tr -d '\r' | sort)"
  all_pkgs="$(adb -s "$s" shell pm list packages </dev/null 2>/dev/null | tr -d '\r')"

  [ "$dev_code" = "flame" ] && vpass "ro.product.device = flame" || vfail "ro.product.device = '$dev_code'"
  case "$lineage_ver" in
    24.0-*) vpass "ro.lineage.version = $lineage_ver" ;;
    *)      vfail "ro.lineage.version = '$lineage_ver' (expected 24.0-*)" ;;
  esac
  [ "$android_rel" = "17" ] && vpass "Android release = 17" || vfail "Android release = '$android_rel'"
  [ "$android_sdk" = "37" ] && vpass "Android SDK = 37" || vfail "Android SDK = '$android_sdk'"

  if [ -n "$sec_patch" ] && awk -v sp="$sec_patch" 'BEGIN{exit (sp >= "2026-12-01") ? 0 : 1}'; then
    vpass "Security patch = $sec_patch (>= 2026-12-01)"
  else
    vwarn "Security patch = '${sec_patch:-unknown}'"
  fi

  case "$kernel_rel" in
    4.14.*) vpass "Kernel = $kernel_rel" ;;
    *)      vfail "Kernel = '$kernel_rel' (expected 4.14.*)" ;;
  esac

  if printf "%s\n" "$features" | grep -q "android.hardware.biometrics.face"; then
    vpass "3D Face Unlock enabled (android.hardware.biometrics.face)"
  else
    vfail "Feature android.hardware.biometrics.face missing"
  fi

  if printf "%s\n%s\n" "$lshal_out" "$svc_list" | grep -qiE "android\.hardware\.bluetooth\.audio.*(IBluetoothAudioProviderFactory|aidl)|bluetooth\.audio.*default"; then
    vpass "Bluetooth Audio AIDL HAL detected"
  else
    vwarn "Bluetooth Audio AIDL HAL not matched in lshal/service list"
  fi

  if [ "$NO_GAPPS" -eq 1 ]; then
    echo "    [INFO] MindTheGapps check skipped (--no-gapps)"
  elif printf "%s\n" "$all_pkgs" | grep -qx "package:com.google.android.gms" && \
       printf "%s\n" "$all_pkgs" | grep -qx "package:com.android.vending" && \
       adb -s "$s" shell test -f /system/addon.d/30-gapps.sh </dev/null 2>/dev/null; then
    vpass "MindTheGapps active (GmsCore + Play Store + 30-gapps.sh)"
  else
    vfail "MindTheGapps components missing"
  fi

  if printf "%s\n" "$user_pkgs" | grep -qx "package:com.bettermic.recorder"; then
    if adb -s "$s" shell dumpsys deviceidle whitelist </dev/null 2>/dev/null | tr -d '\r' | grep -qi "com.bettermic.recorder"; then
      vpass "com.bettermic.recorder installed and Doze-whitelisted"
    else
      vwarn "com.bettermic.recorder installed, not in Doze whitelist"
    fi
  else
    echo "    [INFO] com.bettermic.recorder not installed"
  fi

  bt_val="$(adb -s "$s" shell settings get global bluetooth_on </dev/null 2>/dev/null | tr -d '\r')"
  if [ "$KEEP_BLUETOOTH" -eq 0 ]; then
    [ "$bt_val" = "0" ] && vpass "Bluetooth OFF (bluetooth_on=0)" || vwarn "Bluetooth is '$bt_val' (expected 0)"
  fi

  nfc_val="$(adb -s "$s" shell dumpsys nfc </dev/null 2>/dev/null | awk -F= '/mState=/ {print $2; exit}' | tr -d '\r' || true)"
  [ "$nfc_val" = "off" ] && vpass "NFC OFF (mState=off)" || vwarn "NFC state is '${nfc_val:-unknown}'"

  cc_enabled="$(adb -s "$s" shell dumpsys lineagehealth </dev/null 2>/dev/null | awk -F': ' '/Enabled:/ {print $2; exit}' | tr -d '\r' || true)"
  [ "$cc_enabled" = "true" ] && vpass "Charging Control active" || vwarn "Charging Control Enabled='$cc_enabled'"

  wifi_ip="$(get_wifi_ip "$s")"
  tcp_port="$(adb -s "$s" shell getprop service.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
  persist_port="$(adb -s "$s" shell getprop persist.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
  echo "    [INFO] Wi-Fi IP=${wifi_ip:-none}, service.adb.tcp.port=${tcp_port:-unset}, persist.adb.tcp.port=${persist_port:-unset}"

  {
    echo "=== POST-UPGRADE SNAPSHOT (READ-ONLY) ==="
    echo "Host timestamp: $(date -u '+%Y-%m-%dT%H:%M:%SZ') / local: $(date)"
    echo "ADB target: $s"
    echo "Hardware serial: $hw_serial"
    echo "Wi-Fi IP: ${wifi_ip:-none}"
    echo "Active slot: $slot_suffix"
    echo ""
    echo "=== UNAME ==="
    adb -s "$s" shell uname -a </dev/null | tr -d '\r'
    echo ""
    echo "=== KEY GETPROP ==="
    adb -s "$s" shell getprop </dev/null | tr -d '\r' | grep -iE "^\[(ro\.lineage\.|ro\.build\.|ro\.bootloader|gsm\.version\.baseband|ro\.vendor\.build\.security_patch|ro\.boot\.slot_suffix|ro\.boot\.flash\.locked|ro\.com\.google\.gmsversion|ro\.product\.device|service\.adb\.tcp\.port|persist\.adb\.tcp\.port)"
    echo ""
    echo "=== USER PACKAGES ==="
    printf "%s\n" "$user_pkgs"
    echo ""
    echo "=== /system/addon.d/ ==="
    adb -s "$s" shell ls -la /system/addon.d/ </dev/null | tr -d '\r'
    echo ""
    echo "=== BIOMETRIC / AUDIO FEATURES ==="
    printf "%s\n" "$features" | grep -iE "(biometric|face|audio|bluetooth)"
  } > "$out_file"

  echo "    Snapshot saved: $out_file (Summary: $p PASS, $w WARN, $f FAIL)"
  [ "$f" -eq 0 ]
}

# ------------------------------------------------------------
# Wireless ADB (TCP Port 5555) Setup & Host Tracking
# ------------------------------------------------------------
configure_wifi_adb() {
  local s="$1" dry="$2"
  local hw_serial wifi_ip cur_port persist_port uid_before uid_now elevated=0 persist_label

  echo "  [$s] Wireless ADB Setup (TCP port $WIFI_ADB_PORT):"
  hw_serial="$(get_hw_serial "$s")"
  wifi_ip="$(get_wifi_ip "$s")"
  cur_port="$(adb -s "$s" shell getprop service.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
  persist_port="$(adb -s "$s" shell getprop persist.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"

  if [ "$dry" -eq 1 ]; then
    echo "    [INFO]   hw_serial=$hw_serial, wlan0=${wifi_ip:-none}, service.adb.tcp.port=${cur_port:-unset}, persist.adb.tcp.port=${persist_port:-unset}"
    if is_tcp_target "$s"; then
      echo "    [INFO]   Already on Wi-Fi ADB; live run would update $FLEET_HOSTS_FILE (connect via USB with --try-adb-root to persist across reboots)"
    elif [ "$TRY_ADB_ROOT" -eq 1 ]; then
      echo "    [INFO]   Live run would set persist.adb.tcp.port=$WIFI_ADB_PORT (survives reboot), run 'adb tcpip $WIFI_ADB_PORT', and update $FLEET_HOSTS_FILE"
    else
      echo "    [INFO]   Live run would run 'adb tcpip $WIFI_ADB_PORT' (until reboot; pass --try-adb-root to persist across reboots) and update $FLEET_HOSTS_FILE"
    fi
    return 0
  fi

  if ! is_tcp_target "$s"; then
    if [ "$TRY_ADB_ROOT" -eq 1 ] && [ "$persist_port" != "$WIFI_ADB_PORT" ]; then
      uid_before="$(adb -s "$s" shell id -u </dev/null 2>/dev/null | tr -d '\r' || true)"
      if [ "$uid_before" != "0" ]; then
        set +e
        adb -s "$s" root </dev/null >/dev/null 2>&1
        set -e
        adb -s "$s" wait-for-device >/dev/null 2>&1 || true
        uid_now="$(adb -s "$s" shell id -u </dev/null 2>/dev/null | tr -d '\r' || true)"
        [ "$uid_now" = "0" ] && elevated=1
      else
        uid_now="0"
      fi
      if [ "$uid_now" = "0" ]; then
        adb -s "$s" shell setprop persist.adb.tcp.port "$WIFI_ADB_PORT" </dev/null >/dev/null 2>&1 || true
        persist_port="$(adb -s "$s" shell getprop persist.adb.tcp.port </dev/null 2>/dev/null | tr -d '\r' | awk 'NF{print $1; exit}' || true)"
        if [ "$elevated" -eq 1 ]; then
          adb -s "$s" unroot </dev/null >/dev/null 2>&1 || true
          adb -s "$s" wait-for-device >/dev/null 2>&1 || true
        fi
      else
        echo "    [INFO]   ADB root unavailable; enabling non-persistent TCP :$WIFI_ADB_PORT (enable Rooted debugging for reboot persistence)"
      fi
    fi

    adb -s "$s" tcpip "$WIFI_ADB_PORT" </dev/null >/dev/null || true
  fi

  persist_label="until next reboot; pass --try-adb-root to persist"
  [ "$persist_port" = "$WIFI_ADB_PORT" ] && persist_label="persists across reboots"

  if [ -n "$wifi_ip" ]; then
    upsert_host_entry "$FLEET_HOSTS_FILE" "$hw_serial" "$wifi_ip" "$WIFI_ADB_PORT" "flame"
    echo "    [SET]    Wireless ADB active at ${wifi_ip}:${WIFI_ADB_PORT} (${persist_label})"
    echo "    [SAVE]   Updated $FLEET_HOSTS_FILE ($hw_serial -> ${wifi_ip}:${WIFI_ADB_PORT})"
  else
    echo "    [WARN]   TCP :${WIFI_ADB_PORT} enabled (${persist_label}), but wlan0 has no IPv4 address (connect Wi-Fi)"
  fi
}

post_boot_configure() {
  local s="$1"
  local verify_rc=0
  [ "$SKIP_APPS" -eq 0 ] && install_apps "$s" 0
  [ "$SKIP_QUIET_UI" -eq 0 ] && configure_quiet_ui "$s" 0
  [ "$SKIP_BATTERY" -eq 0 ] && configure_battery "$s" 0
  if [ "$SKIP_VERIFY" -eq 0 ]; then
    verify_device "$s" || verify_rc=1
  fi
  if [ "$ENABLE_WIFI_ADB" -eq 1 ]; then
    configure_wifi_adb "$s" 0
  fi
  return "$verify_rc"
}

# ------------------------------------------------------------
# Main Orchestration
# ------------------------------------------------------------
echo "============================================================"
if [ "$VERIFY_ONLY" -eq 1 ]; then
  echo "Pixel 4 (flame) Bulk Fixer-Upper — VERIFY ONLY (Read-Only)"
elif [ "$DRY_RUN" -eq 1 ]; then
  echo "Pixel 4 (flame) Bulk Fixer-Upper — DRY RUN (Read-Only)"
else
  echo "Pixel 4 (flame) Bulk Fixer-Upper"
fi
echo "============================================================"

if [ "$VERIFY_ONLY" -eq 0 ]; then
  echo ""
  echo "[Step 1] Checking binaries..."
  if [ "$DRY_RUN" -eq 1 ]; then
    resolve_active_artifacts
    if [ -f "$ACTIVE_CHECKSUMS" ] && sha256_check_file "$ACTIVE_CHECKSUMS" >/dev/null 2>&1; then
      echo "  [OK] Cached binaries verified ($ACTIVE_CHECKSUMS)."
    else
      echo "  [WARN] Binaries not cached or unverified yet (live run will download automatically)."
    fi
  else
    ensure_artifacts
  fi
  TARGET_BUILD_DATE="$(basename "$ROM_ZIP" | sed -nE 's/^lineage-24\.0-([0-9]{8})-.*\.zip$/\1/p')"
  echo "  Target ROM   : $(basename "$ROM_ZIP") (build date: ${TARGET_BUILD_DATE:-unknown})"
  if [ "$NO_GAPPS" -eq 0 ]; then
    echo "  Target GApps : $(basename "$GAPPS_ZIP")"
  else
    echo "  Target GApps : skipped (--no-gapps)"
  fi
fi

echo ""
echo "[Step 2] Discovering connected Pixel 4 (flame) devices..."
discover_fleet

if [ -z "$FLEET_RECORDS" ]; then
  echo "No Pixel 4 (flame) devices found."
  exit 1
fi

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

if [ "$VERIFY_ONLY" -eq 1 ]; then
  echo ""
  V_FAIL=0
  while IFS='|' read -r s m o l g a <&3; do
    [ -z "$s" ] && continue
    if [ "$m" != "adb:device" ]; then
      echo "  [$s] SKIPPED verification (state: $m)"
      continue
    fi
    verify_device "$s" || V_FAIL=1
  done 3<<EOF
$FLEET_RECORDS
EOF
  exit "$V_FAIL"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "[Dry Run] Previewing apps, quiet-UI, and battery config on online flame devices..."
  while IFS='|' read -r s m o l g a <&3; do
    [ -z "$s" ] && continue
    [ "$m" != "adb:device" ] && continue
    echo ""
    [ "$SKIP_APPS" -eq 0 ] && install_apps "$s" 1
    [ "$SKIP_QUIET_UI" -eq 0 ] && configure_quiet_ui "$s" 1
    [ "$SKIP_BATTERY" -eq 0 ] && configure_battery "$s" 1
    [ "$ENABLE_WIFI_ADB" -eq 1 ] && configure_wifi_adb "$s" 1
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

RESULTS=""
ANY_FAILED=0
record_result() {
  local line="${1}|${2}|${3}|${4}"
  if [ -n "$RESULTS" ]; then
    RESULTS="${RESULTS}"$'\n'"${line}"
  else
    RESULTS="$line"
  fi
}

echo ""
echo "============================================================"
echo "Phase 1: Unattended Provisioning (Zero Human Taps)"
echo "============================================================"
while IFS='|' read -r s m o l g a <&3; do
  [ -z "$s" ] && continue
  case "$a" in
    CONFIGURE_ONLY)
      echo ""
      echo "--- [$s] Install Apps, Configure & Verify (already on target 24.0) ---"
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
      [ "$DO_BACKUP" -eq 1 ] && backup_device "$s"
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
        record_result "$s" "$a" "FAILED" "Post-update boot or verify failed"
        ANY_FAILED=1
      fi
      ;;
  esac
done 3<<EOF
$FLEET_RECORDS
EOF

echo ""
echo "============================================================"
echo "Phase 2: Guided Devices & Status Checks"
echo "============================================================"
while IFS='|' read -r s m o l g a <&3; do
  [ -z "$s" ] && continue
  case "$a" in
    CONFIGURE_ONLY|UPDATE_UNATTENDED)
      continue ;;
    UPGRADE_GUIDED)
      if [ "$UNATTENDED_ONLY" -eq 1 ]; then
        record_result "$s" "$a" "SKIPPED" "Requires Recovery taps (--unattended-only)"
        continue
      fi
      echo ""
      echo "--- [$s] Guided Major Upgrade ($o -> 24.0 + MindTheGapps 17) ---"
      wake_and_alert "$s"
      [ "$DO_BACKUP" -eq 1 ] && backup_device "$s"
      adb -s "$s" reboot sideload </dev/null
      if ! wait_for_sideload_state "$s" 60; then
        echo "  [$s] Put phone in 'Apply update -> Apply from ADB' (auto-detecting, no Enter needed)..."
        if ! wait_for_sideload_state "$s" 300; then
          record_result "$s" "$a" "FAILED" "Could not enter sideload state"
          ANY_FAILED=1
          continue
        fi
      fi
      echo ""
      echo "  [$s] ON PHONE (after LineageOS 24.0 finishes flashing):"
      echo "    NOTE: 'adb sideload' stays at ~47% for 1-3 min AND stays paused even after"
      echo "          flashing finishes until you tap the prompt on screen (not stuck!)."
      echo "    1. When prompted 'Reboot to recovery to install additional packages?' -> tap 'Yes'."
      echo "       (Or 'Advanced' -> 'Reboot to Recovery' if not prompted.)"
      echo "    2. After recovery reboots (~10s) -> tap 'Apply update' -> 'Apply from ADB'."
      echo "       (Script auto-detects sideload and starts MindTheGapps — no Enter needed.)"
      echo ""
      sideload_zip_safe "$s" "$ROM_ZIP" "LineageOS 24.0"
      wait_for_sideload_exit "$s"
      echo "  [$s] Waiting for 'Apply update -> Apply from ADB' on the new slot (auto-detecting)..."
      if ! wait_for_sideload_state "$s" 300; then
        record_result "$s" "$a" "FAILED" "Did not reach sideload on new slot"
        ANY_FAILED=1
        continue
      fi
      printf '\a'
      echo "  [$s] ON PHONE: Tap 'Yes' on 'Signature verification failed' when it appears."
      sideload_zip_safe "$s" "$GAPPS_ZIP" "MindTheGapps 17.0.0-arm64"
      printf '\a'
      echo ""
      echo "  [$s] ON PHONE: Tap back arrow (top-left) -> 'Reboot system now'."
      echo "       (First boot takes 2-5 min; script auto-continues once Android 17 boots.)"
      if wait_for_android_boot "$s" && post_boot_configure "$s"; then
        record_result "$s" "$a" "OK" "Upgraded, configured, and verified"
      else
        record_result "$s" "$a" "FAILED" "Boot or verify failed"
        ANY_FAILED=1
      fi
      ;;
    CLEAN_INSTALL_GUIDED)
      if [ "$UNATTENDED_ONLY" -eq 1 ]; then
        record_result "$s" "$a" "SKIPPED" "Clean install wipes data (--unattended-only)"
        continue
      fi
      echo ""
      echo "--- [$s] Guided Clean Install (WIPES /data on $s) ---"
      [ "$m" = "adb:device" ] && wake_and_alert "$s"
      printf "  [%s] WARNING: Formats /data and WIPES ALL DATA. Type WIPE-AND-INSTALL to continue (anything else skips): " "$s"
      read -r wipe_confirm
      if [ "$wipe_confirm" != "WIPE-AND-INSTALL" ]; then
        record_result "$s" "$a" "SKIPPED" "Clean install not confirmed"
        continue
      fi
      [ "$DO_BACKUP" -eq 1 ] && [ "$m" = "adb:device" ] && backup_device "$s"
      if [ "$m" != "fastboot" ]; then
        adb -s "$s" reboot bootloader </dev/null
        if ! wait_for_fastboot_state "$s"; then
          record_result "$s" "$a" "FAILED" "Did not reach fastboot"
          ANY_FAILED=1
          continue
        fi
      fi
      fastboot -s "$s" flash dtbo "$DTBO_IMG"
      fastboot -s "$s" reboot bootloader
      if ! wait_for_fastboot_state "$s"; then
        record_result "$s" "$a" "FAILED" "Did not return to fastboot after dtbo"
        ANY_FAILED=1
        continue
      fi
      fastboot -s "$s" flash boot "$BOOT_IMG"
      echo ""
      echo "  [$s] ON PHONE (auto-detecting sideload, no Enter needed):"
      echo "    1. Highlight 'Recovery mode' (Volume keys) -> press Power."
      echo "    2. Tap 'Factory Reset' -> 'Format data / factory reset'."
      echo "    3. Return to main menu -> 'Apply update' -> 'Apply from ADB'."
      if ! wait_for_sideload_state "$s" 300; then
        record_result "$s" "$a" "FAILED" "Did not enter sideload"
        ANY_FAILED=1
        continue
      fi
      if [ "$NO_GAPPS" -eq 0 ]; then
        echo ""
        echo "  [$s] ON PHONE (after LineageOS 24.0 finishes flashing):"
        echo "    NOTE: 'adb sideload' stays at ~47% for 1-3 min AND stays paused even after"
        echo "          flashing finishes until you tap the prompt on screen (not stuck!)."
        echo "    1. Tap 'Yes' on 'Reboot to recovery to install additional packages?'."
        echo "       (Or 'Advanced' -> 'Reboot to Recovery'.)"
        echo "    2. After recovery reboots (~10s) -> tap 'Apply update' -> 'Apply from ADB'."
        echo "       (Script auto-detects sideload and starts MindTheGapps — no Enter needed.)"
        echo ""
      fi
      sideload_zip_safe "$s" "$ROM_ZIP" "LineageOS 24.0"
      if [ "$NO_GAPPS" -eq 0 ]; then
        wait_for_sideload_exit "$s"
        echo "  [$s] Waiting for 'Apply update -> Apply from ADB' on the new slot (auto-detecting)..."
        if ! wait_for_sideload_state "$s" 300; then
          record_result "$s" "$a" "FAILED" "Did not reach sideload on new slot"
          ANY_FAILED=1
          continue
        fi
        printf '\a'
        echo "  [$s] ON PHONE: Tap 'Yes' on 'Signature verification failed' when it appears."
        sideload_zip_safe "$s" "$GAPPS_ZIP" "MindTheGapps 17.0.0-arm64"
      fi
      printf '\a'
      echo ""
      echo "  [$s] ON PHONE: Tap back arrow -> 'Reboot system now', complete Setup Wizard, and enable USB debugging."
      echo "       (Script auto-continues once USB debugging is authorized and Android 17 boots.)"
      if wait_for_android_boot "$s" && post_boot_configure "$s"; then
        record_result "$s" "$a" "OK" "Clean installed, configured, and verified"
      else
        record_result "$s" "$a" "FAILED" "Boot or verify failed"
        ANY_FAILED=1
      fi
      ;;
    LOCKED_BOOTLOADER)
      echo "  [$s] SKIPPED: Bootloader locked. Enable OEM Unlocking, enter fastboot, run: fastboot -s $s flashing unlock"
      record_result "$s" "$a" "SKIPPED" "Bootloader locked" ;;
    OFFLINE_OR_UNAUTH)
      echo "  [$s] SKIPPED: State is '$m'. Unlock screen and allow USB debugging (or exit recovery/sideload)."
      record_result "$s" "$a" "SKIPPED" "Device state: $m" ;;
    CLEAN_REQUIRED_GAPPS_REMOVAL)
      echo "  [$s] SKIPPED: Has MindTheGapps installed; --no-gapps cannot dirty-remove GApps (omit --no-gapps or pass --clean-install)."
      record_result "$s" "$a" "SKIPPED" "Clean wipe required to remove GApps" ;;
    USB_REQUIRED_FOR_FLASH)
      echo "  [$s] SKIPPED: Connected over Wi-Fi only; plug in a USB cable to flash/sideload OS ($o -> 24.0)."
      record_result "$s" "$a" "SKIPPED" "USB required for OS flash" ;;
  esac
done 3<<EOF
$FLEET_RECORDS
EOF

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

if [ "$ENABLE_WIFI_ADB" -eq 1 ] && [ -f "$FLEET_HOSTS_FILE" ]; then
  echo ""
  echo "Wireless ADB hosts saved in: $FLEET_HOSTS_FILE"
  echo "After unplugging USB cables, reconnect wirelessly with:"
  echo "  ../android_recorder/tools/connect_fleet.sh"
fi

[ "$ANY_FAILED" -eq 0 ]
