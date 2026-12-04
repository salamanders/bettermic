#!/usr/bin/env python3
"""Lossless session packer and unpacker for transferring BetterMic recordings via Google Drive.

Compresses cam1.wav and cam2.wav to lossless FLAC (~55% smaller, bit-exact on unpack),
bundles MJPG/YUYV video, timestamp CSVs, meta.json, and optional phone voice memos into
a single .tar archive with SHA-256 verification.

Usage:
  # On Raspberry Pi 4B (pack for upload to Google Drive):
  python3 pack_session.py pack recordings/20261204_120000_demo4m \
      --phone-a ~/phone_a.m4a --phone-b ~/phone_b.m4a

  # In cloud workspace (unpack and restore bit-exact WAVs):
  python3 pack_session.py unpack 20261204_120000_demo4m.tar --dest recordings
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pack_session(
    session_dir: Path,
    out_tar: Path | None,
    phone_a: Path | None,
    phone_b: Path | None,
    flac_level: int = 5,
) -> Path:
    session_dir = session_dir.resolve()
    if not (session_dir / "meta.json").exists():
        raise FileNotFoundError(f"meta.json not found in {session_dir}")

    name = session_dir.name
    if out_tar is None:
        out_tar = session_dir.parent / f"{name}.tar"
    out_tar = out_tar.resolve()

    with tempfile.TemporaryDirectory(prefix="bettermic_pack_") as tmp:
        stage = Path(tmp) / name
        stage.mkdir(parents=True, exist_ok=True)

        # Convert cam1.wav / cam2.wav to lossless FLAC
        manifest: dict = {"session_name": name, "files": {}, "phones": {}}
        for cam in ("cam1", "cam2"):
            wav_p = session_dir / f"{cam}.wav"
            if wav_p.exists():
                flac_p = stage / f"{cam}.flac"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(wav_p),
                        "-c:a",
                        "flac",
                        "-compression_level",
                        str(flac_level),
                        str(flac_p),
                    ],
                    check=True,
                )
                manifest["files"][flac_p.name] = {
                    "sha256": sha256_file(flac_p),
                    "bytes": flac_p.stat().st_size,
                    "source_wav_sha256": sha256_file(wav_p),
                }

        # Copy metadata, timestamps, video, and preflight images if present
        keep_names = [
            "meta.json",
            "cam1_audio_ts.csv",
            "cam2_audio_ts.csv",
            "cam1_video_ts.csv",
            "cam2_video_ts.csv",
            "cam1_video.mjpg",
            "cam2_video.mjpg",
            "cam1_video.yuyv",
            "cam2_video.yuyv",
            "preflight_raw.jpg",
            "preflight_boosted.jpg",
        ]
        for fname in keep_names:
            src = session_dir / fname
            if src.exists():
                dst = stage / fname
                shutil.copy2(src, dst)
                manifest["files"][fname] = {
                    "sha256": sha256_file(dst),
                    "bytes": dst.stat().st_size,
                }

        # Include optional close-mic phone voice memos
        for key, p in (("phone_a", phone_a), ("phone_b", phone_b)):
            if p is not None:
                p = p.resolve()
                if not p.exists():
                    raise FileNotFoundError(f"{key} file not found: {p}")
                ext = p.suffix.lower() or ".m4a"
                dst = stage / f"{key}{ext}"
                shutil.copy2(p, dst)
                manifest["phones"][key] = dst.name
                manifest["files"][dst.name] = {
                    "sha256": sha256_file(dst),
                    "bytes": dst.stat().st_size,
                }

        manifest_p = stage / "bundle_manifest.json"
        manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        with tarfile.open(out_tar, "w") as tf:
            for item in sorted(stage.iterdir()):
                tf.add(item, arcname=f"{name}/{item.name}")

    mb = out_tar.stat().st_size / (1024 * 1024)
    print(f"Packed: {out_tar} ({mb:.1f} MB)")
    print(f"SHA-256: {sha256_file(out_tar)}")
    return out_tar


def unpack_session(tar_path: Path, dest_root: Path) -> Path:
    tar_path = tar_path.resolve()
    dest_root = dest_root.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        top_dirs = {Path(m.name).parts[0] for m in members if m.name and not Path(m.name).is_absolute()}
        if len(top_dirs) != 1:
            raise ValueError(f"Expected single top-level session folder in tar, found: {sorted(top_dirs)}")
        session_name = next(iter(top_dirs))
        for m in members:
            if Path(m.name).is_absolute() or ".." in Path(m.name).parts:
                raise ValueError(f"Unsafe tar member path: {m.name}")
        try:
            tf.extractall(dest_root, filter="data")
        except TypeError:
            tf.extractall(dest_root)

    out_dir = dest_root / session_name
    manifest_p = out_dir / "bundle_manifest.json"
    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        for fname, info in manifest.get("files", {}).items():
            fp = out_dir / fname
            if not fp.exists():
                raise FileNotFoundError(f"Missing expected file after unpack: {fp}")
            got = sha256_file(fp)
            if got != info["sha256"]:
                raise ValueError(f"Checksum mismatch for {fname}: expected {info['sha256']}, got {got}")

    # Restore bit-exact 16-bit WAVs from FLAC
    for cam in ("cam1", "cam2"):
        flac_p = out_dir / f"{cam}.flac"
        wav_p = out_dir / f"{cam}.wav"
        if flac_p.exists() and not wav_p.exists():
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(flac_p),
                    "-c:a",
                    "pcm_s16le",
                    str(wav_p),
                ],
                check=True,
            )

    print(f"Unpacked and verified: {out_dir}")
    return out_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack or unpack BetterMic recording sessions")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack a recording folder into a lossless .tar archive")
    p_pack.add_argument("session_dir", type=Path, help="Path to recordings/<session>")
    p_pack.add_argument("--phone-a", type=Path, default=None, help="Speaker A close voice memo file")
    p_pack.add_argument("--phone-b", type=Path, default=None, help="Speaker B close voice memo file")
    p_pack.add_argument("--out", type=Path, default=None, help="Output .tar path")
    p_pack.add_argument("--flac-level", type=int, default=5, help="FLAC compression 0..8 (default: 5)")

    p_unpack = sub.add_parser("unpack", help="Unpack a .tar archive and restore cam1/cam2 WAVs")
    p_unpack.add_argument("archive", type=Path, help="Path to .tar archive")
    p_unpack.add_argument("--dest", type=Path, default=Path("recordings"), help="Destination directory")

    args = ap.parse_args()
    if args.cmd == "pack":
        pack_session(args.session_dir, args.out, args.phone_a, args.phone_b, args.flac_level)
    else:
        unpack_session(args.archive, args.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
