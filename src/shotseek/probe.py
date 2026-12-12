"""Read video metadata with ffprobe (part of ffmpeg).

Works on any folder of videos; no manifest needed. The ffprobe call is kept
separate from the parsing (info_from_ffprobe), so the parsing can be tested
with plain dictionaries and no video files.
"""

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

from shotseek.log import get_logger
from shotseek.media import find_videos, media_key

log = get_logger(__name__)

VFR_TOLERANCE = (
    0.01  # nominal and average fps differing by more than 1% => variable frame rate
)

_ENTRIES = (
    "stream=codec_name,width,height,pix_fmt,r_frame_rate,avg_frame_rate,nb_frames,duration"
    ":stream_side_data=rotation:stream_tags=rotate"
    ":format=duration,size,bit_rate"
)


class ProbeError(RuntimeError):
    """ffprobe is missing, failed, or the file has no usable video stream."""


@dataclass(frozen=True)
class VideoInfo:
    key: str  # path relative to the media folder, '/' separated
    codec: str
    width: int  # as displayed (after rotation)
    height: int
    rotation: int  # 0, 90, 180 or 270
    fps: float  # nominal frame rate
    fps_exact: str  # the same rate as an exact fraction, e.g. "30000/1001"
    avg_fps: float
    vfr: bool  # variable frame rate suspected
    duration_s: float
    frames: int
    frames_estimated: bool  # True when the container had no frame count
    pix_fmt: str
    size_bytes: int
    bit_rate: int

    @property
    def orientation(self) -> str:
        if self.width > self.height:
            return "landscape"
        if self.height > self.width:
            return "portrait"
        return "square"

    def to_row(self) -> dict:
        row = asdict(self)
        row["orientation"] = self.orientation
        return row


def parse_rate(text: str | None) -> Fraction | None:
    """'30000/1001' -> Fraction(30000, 1001); '0/0' or junk -> None."""
    if not text:
        return None
    try:
        num, _, den = text.partition("/")
        rate = Fraction(int(num), int(den or 1))
    except (ValueError, ZeroDivisionError):
        return None
    return rate if rate > 0 else None


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            return round(float(side["rotation"])) % 360
    rotate = stream.get("tags", {}).get("rotate")
    return int(rotate) % 360 if rotate else 0


def info_from_ffprobe(data: dict, key: str) -> VideoInfo:
    """Turn ffprobe's JSON output into a VideoInfo. Raises ProbeError if unusable."""
    streams = data.get("streams") or []
    if not streams:
        raise ProbeError(f"{key}: no video stream")
    s, fmt = streams[0], data.get("format", {})

    rate = parse_rate(s.get("r_frame_rate"))
    avg = parse_rate(s.get("avg_frame_rate")) or rate
    if rate is None:
        raise ProbeError(f"{key}: no frame rate reported")

    duration = _to_float(s.get("duration")) or _to_float(fmt.get("duration"))
    if not duration:
        raise ProbeError(f"{key}: no duration reported")

    nb = s.get("nb_frames")
    frames_estimated = not (nb and str(nb).isdigit() and int(nb) > 0)
    frames = round(duration * float(avg)) if frames_estimated else int(nb)

    rotation = _rotation(s)
    w, h = int(s.get("width", 0)), int(s.get("height", 0))
    if rotation in (90, 270):
        w, h = h, w

    return VideoInfo(
        key=key,
        codec=s.get("codec_name", "?"),
        width=w,
        height=h,
        rotation=rotation,
        fps=round(float(rate), 3),
        fps_exact=f"{rate.numerator}/{rate.denominator}",
        avg_fps=round(float(avg), 3),
        vfr=abs(float(avg) - float(rate)) / float(rate) > VFR_TOLERANCE,
        duration_s=round(duration, 3),
        frames=frames,
        frames_estimated=frames_estimated,
        pix_fmt=s.get("pix_fmt", "?"),
        size_bytes=int(_to_float(fmt.get("size")) or 0),
        bit_rate=int(_to_float(fmt.get("bit_rate")) or 0),
    )


def run_ffprobe(path: Path) -> dict:
    """Run ffprobe on one file and return its parsed JSON.

    The path is passed as an absolute path in an argument list: no shell is
    involved, and a name starting with '-' cannot be mistaken for an option.
    """
    path = path.resolve()
    exe = shutil.which("ffprobe")
    if exe is None:
        raise ProbeError("ffprobe not found on PATH (install ffmpeg)")
    cmd = [
        exe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        _ENTRIES,
        "-of",
        "json",
        str(path),
    ]
    try:
        out = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProbeError(f"{path.name}: ffprobe could not run: {exc}") from exc
    if out.returncode != 0:
        msg = (
            out.stderr.strip().splitlines()[-1]
            if out.stderr.strip()
            else f"exit code {out.returncode}"
        )
        raise ProbeError(f"{path.name}: ffprobe failed: {msg}")
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError as exc:
        raise ProbeError(f"{path.name}: unreadable ffprobe output") from exc


def probe(path: Path, root: Path | None = None) -> VideoInfo:
    """Probe one video. The key is the path relative to root (or the file name)."""
    key = media_key(path, root) if root else path.name
    return info_from_ffprobe(run_ffprobe(path), key)


def probe_folder(root: Path) -> tuple[list[VideoInfo], list[str]]:
    """Probe every video under root. Never stops at a bad file.

    Returns (results, error messages).
    """
    results, errors = [], []
    for path in find_videos(root):
        try:
            results.append(probe(path, root))
        except ProbeError as exc:
            errors.append(str(exc))
            log.debug("probe failed: %s", exc)
    return results, errors
