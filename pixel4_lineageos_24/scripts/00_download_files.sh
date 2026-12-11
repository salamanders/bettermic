#!/usr/bin/env bash
set -euo pipefail

# 00_download_files.sh
# Downloads and SHA-256-verifies official LineageOS 24.0 (flame) images and
# MindTheGapps 17.0.0 (arm64) into files/ on demand. Reuses cached files across
# multiple phones; falls back to live LineageOS / GitHub APIs if pinned builds
# rotate off mirrors or when --latest is passed.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=_common.sh
. "$SCRIPT_DIR/_common.sh"

USE_LATEST=0
VERIFY_ONLY=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --latest)
      USE_LATEST=1
      shift
      ;;
    --verify-only)
      VERIFY_ONLY=1
      shift
      ;;
    -h|--help)
      cat <<'EOF'
Usage: 00_download_files.sh [OPTIONS]

Ensures all required LineageOS 24.0 (flame) + MindTheGapps 17 artifacts exist
in files/ and pass SHA-256 verification.

Options:
  --latest       Query official LineageOS API v2 and MindTheGapps GitHub latest
                 release instead of using pinned CHECKSUMS.sha256 first.
  --verify-only  Verify cached files without downloading anything.
  -h, --help     Show this help message.
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$FILES_DIR"

if [ "$VERIFY_ONLY" -eq 1 ]; then
  resolve_active_artifacts
  echo "Verifying cached artifacts using $ACTIVE_CHECKSUMS..."
  sha256_check_file "$ACTIVE_CHECKSUMS"
  echo "All required artifacts verified."
  exit 0
fi

# Fast path: if not explicitly requesting --latest, check if active or pinned cache is already valid.
if [ "$USE_LATEST" -eq 0 ]; then
  resolve_active_artifacts
  if [ -f "$ACTIVE_CHECKSUMS" ] && sha256_check_file "$ACTIVE_CHECKSUMS" >/dev/null 2>&1; then
    echo "All required artifacts already present and verified ($ACTIVE_CHECKSUMS)."
    exit 0
  fi
  if [ "$ACTIVE_CHECKSUMS" != "$ROOT_DIR/CHECKSUMS.sha256" ] && sha256_check_file "$ROOT_DIR/CHECKSUMS.sha256" >/dev/null 2>&1; then
    rm -f "$FILES_DIR/active_artifacts.env" "$FILES_DIR/CHECKSUMS.active.sha256"
    echo "All pinned artifacts already present and verified ($ROOT_DIR/CHECKSUMS.sha256)."
    exit 0
  fi
fi

download_pinned() {
  local pinned_manifest="$ROOT_DIR/CHECKSUMS.sha256"
  if [ ! -f "$pinned_manifest" ]; then
    return 1
  fi

  local lineage_base="https://mirrorbits.lineageos.org/full/flame/20261210"
  local gapps_url="https://github.com/MindTheGapps/17.0.0-arm64/releases/download/MindTheGapps-17.0.0-arm64-20261127_104311/MindTheGapps-17.0.0-arm64-20261127_104311.zip"

  local hash relpath dest fname actual url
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
      MindTheGapps-*.zip)
        url="$gapps_url"
        ;;
      *)
        url="$lineage_base/$fname"
        ;;
    esac

    echo "  [FETCH]  $url"
    if ! curl -fSL --retry 3 --continue-at - -o "$dest" "$url"; then
      echo "  [WARN]   Failed downloading pinned URL: $url" >&2
      return 1
    fi
  done 3<"$pinned_manifest"

  if ! sha256_check_file "$pinned_manifest"; then
    return 1
  fi
  rm -f "$FILES_DIR/active_artifacts.env" "$FILES_DIR/CHECKSUMS.active.sha256"
  return 0
}

download_latest_from_apis() {
  echo "Querying official LineageOS API v2 (flame) and MindTheGapps 17.0.0-arm64 latest release..."
  local plan_tsv
  plan_tsv="$(python3 - <<'PY'
import json
import sys
import urllib.request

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
gapps_zip = None
gapps_url = None
gapps_sha = None
sha_url = None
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
  local kind col1 col2 col3 dest actual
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
      if [ -f "$dest" ]; then
        actual="$(sha256_file "$dest")"
        if [ "$actual" = "$sha" ]; then
          echo "  [CACHED] files/$fn"
        else
          echo "  [RETRY]  Checksum mismatch on files/$fn; re-downloading..."
          rm -f "$dest"
          curl -fSL --retry 3 --continue-at - -o "$dest" "$url"
        fi
      else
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

  echo "Verifying downloaded latest artifacts..."
  sha256_check_file "$active_manifest"
}

if [ "$USE_LATEST" -eq 1 ]; then
  download_latest_from_apis
else
  echo "Downloading/verifying pinned artifacts from CHECKSUMS.sha256..."
  if ! download_pinned; then
    echo "Pinned download failed or rotated off mirror; falling back to latest official builds..."
    download_latest_from_apis
  fi
fi

echo "All artifacts ready and SHA-256 verified."
