#!/usr/bin/env python3
"""Auto-detect paired USB webcam ALSA/V4L2 devices and ALSA playback output.

Reads only /proc/asound/pcm, /sys/class/sound, and /sys/class/video4linux
(never opens or activates microphones or cameras).
"""

from dataclasses import dataclass, field
from pathlib import Path
import re


PREF_VID_PID = ("046d", "085b")  # Logitech Webcam C925e
_STD_RATES = (8000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000)


@dataclass
class WebcamDevice:
    name: str
    audio: str | None
    video: str | None
    card: int | None
    pcm_dev: int | None
    card_id: str
    usb_path: str
    vid_pid: str
    product: str
    serial: str
    channels: int | None = None
    rates: list[int] = field(default_factory=list)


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


def _parse_usb_stream0_capture(
    card: int, stream0_text: str | None = None
) -> tuple[int | None, list[int]]:
    """Parse Capture section of /proc/asound/card{card}/stream0 -> (max_ch, sorted_rates)."""
    if stream0_text is None:
        stream0_path = Path(f"/proc/asound/card{card}/stream0")
        if not stream0_path.is_file():
            return None, []
        stream0_text = _read_text(stream0_path)
    if not stream0_text:
        return None, []

    in_capture = False
    max_ch: int | None = None
    rates: set[int] = set()

    for line in stream0_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "Capture:":
            in_capture = True
            continue
        if not line[0].isspace() and stripped.endswith(":"):
            in_capture = False
            continue
        if not in_capture:
            continue

        m_ch = re.match(r"^Channels:\s*(\d+)\b", stripped)
        if m_ch:
            ch = int(m_ch.group(1))
            max_ch = ch if max_ch is None else max(max_ch, ch)
            continue

        m_rates = re.match(r"^Rates:\s*(.+)$", stripped)
        if m_rates:
            rhs = m_rates.group(1)
            m_rng = re.match(r"^(\d+)\s*-\s*(\d+)\b", rhs)
            if m_rng:
                lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                if lo > hi:
                    lo, hi = hi, lo
                rates.add(lo)
                rates.add(hi)
                for sr in _STD_RATES:
                    if lo <= sr <= hi:
                        rates.add(sr)
            else:
                for tok in re.findall(r"\d+", rhs):
                    rates.add(int(tok))

    return max_ch, sorted(rates)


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


def _scan_video_by_usb_parent() -> dict[str, tuple[str, str]]:
    """Map resolved USB parent sysfs path -> (primary /dev/videoN, v4l2 name)."""
    usb_to_vid: dict[str, tuple[int, str, str]] = {}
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
        vname = _read_text(entry / "name") or entry.name
        if key not in usb_to_vid or num < usb_to_vid[key][0]:
            usb_to_vid[key] = (num, dev_node, vname)
    return {k: (v[1], v[2]) for k, v in usb_to_vid.items()}


def detect_webcams(
    prefer_vid_pid: tuple[str, str] = PREF_VID_PID,
    include_video_only: bool = True,
) -> list[WebcamDevice]:
    """Return camera/capture devices sorted deterministically by USB port path.

    Priority tiers:
      0: preferred VID:PID (Logitech C925e) with audio
      1: other USB device with both video + audio
      2: other USB audio-only capture device
      3: USB video-only camera (0 mics)
      4: non-USB capture device
    Each ALSA capture device is paired with its matching /dev/videoN via USB parent.
    """
    captures, _ = _parse_proc_asound_pcm()
    usb_videos = _scan_video_by_usb_parent()

    seen_cards: set[int] = set()
    matched_usb_keys: set[str] = set()
    ranked: list[tuple[tuple[int, str, int, str], WebcamDevice]] = []

    for card, pcm_dev, desc in captures:
        if card in seen_cards:
            continue
        seen_cards.add(card)

        card_dir = Path(f"/sys/class/sound/card{card}")
        card_id = _read_text(card_dir / "id") or f"card{card}"
        usb_parent = _find_usb_parent(card_dir / "device")
        max_ch, rates = _parse_usb_stream0_capture(card)

        if usb_parent is not None:
            usb_key = str(usb_parent)
            vid = _read_text(usb_parent / "idVendor").lower()
            pid = _read_text(usb_parent / "idProduct").lower()
            vid_pid = f"{vid}:{pid}"
            product = _read_text(usb_parent / "product") or desc
            serial = _read_text(usb_parent / "serial")
            usb_path = usb_parent.name
            vid_info = usb_videos.get(usb_key)
            video_dev = vid_info[0] if vid_info else None
            if video_dev is not None:
                matched_usb_keys.add(usb_key)
            if (vid, pid) == (prefer_vid_pid[0].lower(), prefer_vid_pid[1].lower()):
                tier = 0
            elif video_dev is not None:
                tier = 1
            else:
                tier = 2
        else:
            vid_pid = ""
            product = desc
            serial = ""
            usb_path = ""
            video_dev = None
            tier = 4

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
            channels=max_ch,
            rates=rates,
        )
        ranked.append(((tier, usb_path, card, video_dev or ""), dev))

    if include_video_only:
        for usb_key, (video_dev, v4l_name) in usb_videos.items():
            if usb_key in matched_usb_keys:
                continue
            usb_parent = Path(usb_key)
            vid = _read_text(usb_parent / "idVendor").lower()
            pid = _read_text(usb_parent / "idProduct").lower()
            vid_pid = f"{vid}:{pid}"
            product = _read_text(usb_parent / "product") or v4l_name
            serial = _read_text(usb_parent / "serial")
            usb_path = usb_parent.name
            dev = WebcamDevice(
                name="",
                audio=None,
                video=video_dev,
                card=None,
                pcm_dev=None,
                card_id=Path(video_dev).name,
                usb_path=usb_path,
                vid_pid=vid_pid,
                product=product,
                serial=serial,
                channels=0,
                rates=[],
            )
            ranked.append(((3, usb_path, 9999, video_dev), dev))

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


def require_audio_devices(
    min_count: int = 1, max_count: int | None = None, prefix: str = "cam"
) -> list[tuple[str, str]]:
    cams = [c for c in detect_webcams() if c.audio]
    if len(cams) < min_count:
        found = ", ".join(f"{c.audio} ({c.product})" for c in cams) or "none"
        raise RuntimeError(f"Expected at least {min_count} capture device(s), found {len(cams)}: {found}")
    if max_count is not None:
        cams = cams[:max_count]
    return [(f"{prefix}{i+1}", c.audio) for i, c in enumerate(cams) if c.audio]


def require_video_devices(
    min_count: int = 1, max_count: int | None = None, prefix: str = "cam"
) -> list[tuple[str, str]]:
    cams = [c for c in detect_webcams() if c.video]
    if len(cams) < min_count:
        found = ", ".join(f"{c.video} ({c.product})" for c in cams) or "none"
        raise RuntimeError(f"Expected at least {min_count} video device(s), found {len(cams)}: {found}")
    if max_count is not None:
        cams = cams[:max_count]
    return [(f"{prefix}{i+1}", c.video) for i, c in enumerate(cams) if c.video]


def require_dual_audio(prefix: str = "cam") -> list[tuple[str, str]]:
    return require_audio_devices(min_count=2, max_count=2, prefix=prefix)


def require_dual_video(prefix: str = "cam") -> list[tuple[str, str]]:
    return require_video_devices(min_count=2, max_count=2, prefix=prefix)


if __name__ == "__main__":
    cams = detect_webcams()
    out_dev, out_label = detect_playback_device()
    print(f"Detected devices ({len(cams)}):")
    for c in cams:
        ch_str = str(c.channels) if c.channels is not None else "?"
        rates_str = ",".join(str(r) for r in c.rates) if c.rates else "n/a"
        print(
            f"  {c.name}: audio={c.audio or 'none'} (card_id={c.card_id}, ch={ch_str}, rates=[{rates_str}]) "
            f"video={c.video or 'none'} usb={c.usb_path or 'n/a'} "
            f"vid:pid={c.vid_pid or 'n/a'} serial={c.serial or 'n/a'} "
            f"product='{c.product}'"
        )
    print(f"Detected playback device: {out_dev} [{out_label}]")
