#!/usr/bin/env python3
"""Auto-detect paired USB webcam ALSA/V4L2 devices and ALSA playback output.

Reads only /proc/asound/pcm, /sys/class/sound, and /sys/class/video4linux
(never opens or activates microphones or cameras).
"""

from dataclasses import dataclass
import os
from pathlib import Path
import re


PREF_VID_PID = ("046d", "085b")  # Logitech Webcam C925e


@dataclass
class WebcamDevice:
    name: str
    audio: str
    video: str | None
    card: int
    pcm_dev: int
    card_id: str
    usb_path: str
    vid_pid: str
    product: str
    serial: str


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""


def _find_usb_parent(sys_dev: Path) -> Path | None:
    """Walk up from a sysfs interface path to its USB device directory."""
    try:
        cur = sys_dev.resolve()
    except OSError:
        return None
    for p in (cur, *cur.parents):
        if (p / "idVendor").is_file() and (p / "idProduct").is_file():
            return p
    return None


def _parse_proc_asound_pcm() -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Return (capture_entries, playback_entries) of (card, dev, description)."""
    captures: list[tuple[int, int, str]] = []
    playbacks: list[tuple[int, int, str]] = []
    pcm_path = Path("/proc/asound/pcm")
    if not pcm_path.is_file():
        return captures, playbacks
    for line in _read_text(pcm_path).splitlines():
        m = re.match(r"^\s*(\d+)-(\d+):\s*(.+)$", line)
        if not m:
            continue
        card, dev, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        parts = [p.strip() for p in rest.split(":")]
        desc = parts[0] if parts else rest
        caps = " ".join(parts[2:]).lower() if len(parts) >= 3 else rest.lower()
        if "capture" in caps:
            captures.append((card, dev, desc))
        if "playback" in caps:
            playbacks.append((card, dev, desc))
    return captures, playbacks


def _scan_video_by_usb_parent() -> dict[str, str]:
    """Map resolved USB parent sysfs path -> primary /dev/videoN (index 0)."""
    usb_to_vid: dict[str, tuple[int, str]] = {}
    v4l_root = Path("/sys/class/video4linux")
    if not v4l_root.is_dir():
        return {}
    for entry in sorted(v4l_root.iterdir()):
        if not entry.name.startswith("video"):
            continue
        idx_str = _read_text(entry / "index")
        if idx_str and idx_str != "0":
            continue
        usb_parent = _find_usb_parent(entry / "device")
        if usb_parent is None:
            continue
        key = str(usb_parent)
        try:
            num = int(entry.name[5:])
        except ValueError:
            num = 9999
        dev_node = f"/dev/{entry.name}"
        if key not in usb_to_vid or num < usb_to_vid[key][0]:
            usb_to_vid[key] = (num, dev_node)
    return {k: v[1] for k, v in usb_to_vid.items()}


def detect_webcams(prefer_vid_pid: tuple[str, str] = PREF_VID_PID) -> list[WebcamDevice]:
    """Return capture devices sorted deterministically by USB port path.

    Priority: preferred VID:PID (Logitech C925e) -> other USB capture -> non-USB capture.
    Each camera's ALSA capture device is paired with its matching /dev/videoN via USB parent.
    """
    captures, _ = _parse_proc_asound_pcm()
    usb_videos = _scan_video_by_usb_parent()

    seen_cards: set[int] = set()
    ranked: list[tuple[tuple[int, str, int], WebcamDevice]] = []

    for card, pcm_dev, desc in captures:
        if card in seen_cards:
            continue
        seen_cards.add(card)

        card_dir = Path(f"/sys/class/sound/card{card}")
        card_id = _read_text(card_dir / "id") or f"card{card}"
        usb_parent = _find_usb_parent(card_dir / "device")

        if usb_parent is not None:
            vid = _read_text(usb_parent / "idVendor").lower()
            pid = _read_text(usb_parent / "idProduct").lower()
            vid_pid = f"{vid}:{pid}"
            product = _read_text(usb_parent / "product") or desc
            serial = _read_text(usb_parent / "serial")
            usb_path = usb_parent.name
            video_dev = usb_videos.get(str(usb_parent))
            if (vid, pid) == (prefer_vid_pid[0].lower(), prefer_vid_pid[1].lower()):
                tier = 0
            else:
                tier = 1
        else:
            vid_pid = ""
            product = desc
            serial = ""
            usb_path = ""
            video_dev = None
            tier = 2

        dev = WebcamDevice(
            name="",
            audio=f"hw:{card},{pcm_dev}",
            video=video_dev,
            card=card,
            pcm_dev=pcm_dev,
            card_id=card_id,
            usb_path=usb_path,
            vid_pid=vid_pid,
            product=product,
            serial=serial,
        )
        ranked.append(((tier, usb_path, card), dev))

    ranked.sort(key=lambda item: item[0])
    result: list[WebcamDevice] = []
    for i, (_, dev) in enumerate(ranked, start=1):
        dev.name = f"cam{i}"
        result.append(dev)
    return result


def detect_playback_device() -> tuple[str, str]:
    """Return (alsa_device, label) preferring non-USB analog/headphone output."""
    _, playbacks = _parse_proc_asound_pcm()
    if not playbacks:
        return "default", "ALSA default"

    ranked: list[tuple[tuple[int, int, int], str, str]] = []
    for card, pcm_dev, desc in playbacks:
        card_dir = Path(f"/sys/class/sound/card{card}")
        card_id = _read_text(card_dir / "id") or f"card{card}"
        is_usb = _find_usb_parent(card_dir / "device") is not None
        low = f"{card_id} {desc}".lower()

        if not is_usb and any(k in low for k in ("headphone", "analog", "bcm2835")):
            tier = 0
        elif not is_usb and "hdmi" not in low:
            tier = 1
        elif not is_usb:
            tier = 2
        else:
            tier = 3

        alsa = f"plughw:{card},{pcm_dev}"
        label = f"{card_id} ({alsa})"
        ranked.append(((tier, card, pcm_dev), alsa, label))

    ranked.sort(key=lambda item: item[0])
    _, alsa, label = ranked[0]
    return alsa, label


def require_dual_audio(prefix: str = "cam") -> list[tuple[str, str]]:
    cams = detect_webcams()
    if len(cams) < 2:
        found = ", ".join(f"{c.audio} ({c.product})" for c in cams) or "none"
        raise RuntimeError(f"Expected 2 capture devices, found {len(cams)}: {found}")
    return [(f"{prefix}{i+1}", cams[i].audio) for i in range(2)]


def require_dual_video(prefix: str = "cam") -> list[tuple[str, str]]:
    cams = [c for c in detect_webcams() if c.video]
    if len(cams) < 2:
        found = ", ".join(f"{c.video} ({c.product})" for c in cams) or "none"
        raise RuntimeError(f"Expected 2 video devices, found {len(cams)}: {found}")
    return [(f"{prefix}{i+1}", cams[i].video) for i in range(2)]


if __name__ == "__main__":
    cams = detect_webcams()
    out_dev, out_label = detect_playback_device()
    print(f"Detected capture devices ({len(cams)}):")
    for c in cams:
        print(
            f"  {c.name}: audio={c.audio} (card_id={c.card_id}) "
            f"video={c.video or 'none'} usb={c.usb_path or 'n/a'} "
            f"vid:pid={c.vid_pid or 'n/a'} serial={c.serial or 'n/a'} "
            f"product='{c.product}'"
        )
    print(f"Detected playback device: {out_dev} [{out_label}]")
