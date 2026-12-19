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
import wave
from pathlib import Path

from session_io import _cam_sort_key, list_session_cameras


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _probe_audio_stream(path: Path) -> tuple[int, int]:
    kv_out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,sample_rate",
            "-of",
            "default=noprint_wrappers=1",
            str(path),
        ],
        text=True,
    )
    vals: dict[str, int] = {}
    for line in kv_out.splitlines():
        if "=" in line:
            k, v = line.strip().split("=", 1)
            if v.isdigit():
                vals[k] = int(v)
    return vals.get("channels", 2), vals.get("sample_rate", 32000)


def _wav_pcm_sha256(wav_path: Path) -> tuple[str | None, int, int, bool]:
    """Return (pcm_sha256, channels, sample_rate, is_std_44b_pcm) if readable via wave."""
    try:
        with wave.open(str(wav_path), "rb") as w:
            nch = w.getnchannels()
            fs = w.getframerate()
            sw = w.getsampwidth()
            if sw != 2:
                return None, nch, fs, False
            h = hashlib.sha256()
            nframes = w.getnframes()
            data_bytes = nframes * nch * sw
            while True:
                chunk = w.readframes(262144)
                if not chunk:
                    break
                h.update(chunk)
            is_std_44 = wav_path.stat().st_size == (44 + data_bytes)
            return h.hexdigest(), nch, fs, is_std_44
    except wave.Error:
        nch, fs = _probe_audio_stream(wav_path)
        return None, nch, fs, False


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

    cam_names = list_session_cameras(session_dir)
    wav_paths_by_stem: dict[str, Path] = {}
    for cam in cam_names:
        wp = session_dir / f"{cam}.wav"
        if wp.is_file():
            wav_paths_by_stem[cam] = wp
    for wp in sorted(session_dir.glob("cam*.wav"), key=lambda p: _cam_sort_key(p.stem)):
        wav_paths_by_stem.setdefault(wp.stem, wp)

    with tempfile.TemporaryDirectory(prefix="bettermic_pack_") as tmp:
        stage = Path(tmp) / name
        stage.mkdir(parents=True, exist_ok=True)

        manifest: dict = {
            "session_name": name,
            "cameras": cam_names,
            "files": {},
            "phones": {},
        }
        for stem in sorted(wav_paths_by_stem.keys(), key=_cam_sort_key):
            wav_p = wav_paths_by_stem[stem]
            flac_p = stage / f"{stem}.flac"
            pcm_sha, nch, fs, is_std_44 = _wav_pcm_sha256(wav_p)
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
            entry = {
                "sha256": sha256_file(flac_p),
                "bytes": flac_p.stat().st_size,
                "source_wav_sha256": sha256_file(wav_p),
                "channels": nch,
                "sample_rate": fs,
                "std_44b_header": is_std_44,
            }
            if pcm_sha is not None:
                entry["source_pcm_sha256"] = pcm_sha
            manifest["files"][flac_p.name] = entry

        # Collect metadata, camera timestamp CSVs, camera video files, and preflight images
        keep_paths: list[Path] = []
        for fixed_name in ("meta.json", "preflight_raw.jpg", "preflight_boosted.jpg"):
            p = session_dir / fixed_name
            if p.is_file():
                keep_paths.append(p)

        seen_names = {p.name for p in keep_paths}
        patterns = ("cam*_audio_ts.csv", "cam*_video_ts.csv", "cam*_video.mjpg", "cam*_video.yuyv")
        for pat in patterns:
            for p in sorted(session_dir.glob(pat), key=lambda q: _cam_sort_key(q.name)):
                if p.is_file() and p.name not in seen_names:
                    seen_names.add(p.name)
                    keep_paths.append(p)
        for cam in cam_names:
            for suffix in ("_audio_ts.csv", "_video_ts.csv", "_video.mjpg", "_video.yuyv"):
                p = session_dir / f"{cam}{suffix}"
                if p.is_file() and p.name not in seen_names:
                    seen_names.add(p.name)
                    keep_paths.append(p)

        for src in keep_paths:
            dst = stage / src.name
            shutil.copy2(src, dst)
            manifest["files"][src.name] = {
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
    manifest: dict = {}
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

    # Restore bit-exact 16-bit PCM WAVs from every FLAC file in the session
    files_meta = manifest.get("files", {})
    for flac_p in sorted(out_dir.glob("*.flac"), key=lambda p: _cam_sort_key(p.stem)):
        wav_p = out_dir / f"{flac_p.stem}.wav"
        info = files_meta.get(flac_p.name, {})
        if not wav_p.exists():
            nch = info.get("channels")
            fs = info.get("sample_rate")
            if nch is None or fs is None:
                nch, fs = _probe_audio_stream(flac_p)
            with tempfile.NamedTemporaryFile(suffix=".raw", delete=True) as tmp_raw:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(flac_p),
                        "-f",
                        "s16le",
                        "-c:a",
                        "pcm_s16le",
                        tmp_raw.name,
                    ],
                    check=True,
                )
                pcm_sha = sha256_file(Path(tmp_raw.name))
                exp_pcm_sha = info.get("source_pcm_sha256")
                if exp_pcm_sha and pcm_sha != exp_pcm_sha:
                    raise ValueError(
                        f"PCM checksum mismatch restoring {wav_p.name}: expected {exp_pcm_sha}, got {pcm_sha}"
                    )
                with wave.open(str(wav_p), "wb") as wf:
                    wf.setnchannels(int(nch))
                    wf.setsampwidth(2)
                    wf.setframerate(int(fs))
                    with open(tmp_raw.name, "rb") as rf:
                        while True:
                            chunk = rf.read(1024 * 1024)
                            if not chunk:
                                break
                            wf.writeframes(chunk)

        exp_wav_sha = info.get("source_wav_sha256")
        if exp_wav_sha and info.get("std_44b_header", True):
            got_wav_sha = sha256_file(wav_p)
            if got_wav_sha != exp_wav_sha:
                raise ValueError(
                    f"WAV checksum mismatch for {wav_p.name}: expected {exp_wav_sha}, got {got_wav_sha}"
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

    p_unpack = sub.add_parser("unpack", help="Unpack a .tar archive and restore camera WAVs")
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
