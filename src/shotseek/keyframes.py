"""Choose and save representative frames (keyframes) for each shot.

A long shot gets several keyframes (one per `every_s` seconds), because one
frame cannot represent a 60-second pan. Around each target position, the
sharpest of a few nearby frames is kept, so motion blur rarely produces a
poor keyframe. Sharpness is the variance of the Laplacian: how much fine edge
detail a frame has (blurred frames have little).

Files are named by clip ID and shot, never by the source file name:
    <keyframes_dir>/<clip_id>/s0003_k01.jpg   (long side up to max_side px)
    <thumbs_dir>/<clip_id>/s0003_k01.jpg      (thumb_width px wide)
"""

import math
import os
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from shotseek.log import get_logger
from shotseek.shots import Shot

log = get_logger(__name__)

SHARPNESS_SIZE = 256  # frames are shrunk to this width before measuring sharpness


@dataclass(frozen=True)
class Keyframe:
    shot_index: int
    k: int  # 1-based within the shot
    frame: int
    time_s: float
    sharpness: float
    path: Path
    thumb_path: Path


def keyframe_targets(shot: Shot, fps: Fraction, every_s: float = 10.0) -> list[int]:
    """Target frames: the centres of n equal parts of the shot, n = ceil(duration / every_s)."""
    n = max(1, math.ceil(shot.frames / float(fps) / every_s))
    part = shot.frames / n
    return [shot.start_frame + int(part * (i + 0.5)) for i in range(n)]


def sharpness(frame_bgr) -> float:
    import cv2

    h, w = frame_bgr.shape[:2]
    if w > SHARPNESS_SIZE:
        frame_bgr = cv2.resize(
            frame_bgr,
            (SHARPNESS_SIZE, round(h * SHARPNESS_SIZE / w)),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# Keyframe size is set by the SHORT edge, the side models resize to (CLIP: 224,
# larger SigLIP variants: 384+), so every aspect ratio gets the same model detail.
# Keyframes are a cache: the source video and exact frame numbers are kept, so a
# larger size later only means re-running ingest. JPEG accepts any width/height;
# if keyframes are ever written as video (4:2:0), round both sides to even numbers.
KEYFRAME_SHORT_SIDE = 480
KEYFRAME_QUALITY = 85
THUMB_WIDTH = 320


def _write_jpeg(path: Path, image, quality: int) -> None:
    """Encode in memory, write a new temporary file, then swap it in (os.replace).

    Every write creates a fresh file: no half-written JPEG after a crash, and no
    disk space inherited from a larger file it replaces (APFS keeps the old
    allocation when a file is overwritten in place with less data).
    """
    import cv2

    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"could not encode {path.name}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data.tobytes())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _resize_short(frame_bgr, short_side: int):
    """Scale so the shorter edge is `short_side`; never enlarge."""
    import cv2

    h, w = frame_bgr.shape[:2]
    scale = short_side / min(h, w)
    if scale >= 1:
        return frame_bgr
    return cv2.resize(
        frame_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )


def extract_keyframes(
    video_path: Path,
    shots: list[Shot],
    fps: Fraction,
    clip_id: str,
    keyframes_dir: Path,
    thumbs_dir: Path,
    every_s: float = 10.0,
    search_s: float = 0.2,
    short_side: int = KEYFRAME_SHORT_SIDE,
    jpeg_quality: int = KEYFRAME_QUALITY,
    thumb_width: int = THUMB_WIDTH,
) -> list[Keyframe]:
    """Pick, save and return the keyframes of one video's shots."""
    import cv2

    cap = cv2.VideoCapture(str(video_path.resolve()))
    if not cap.isOpened():
        raise RuntimeError(f"{video_path.name}: cannot open video")
    kdir, tdir = keyframes_dir / clip_id, thumbs_dir / clip_id
    for folder in (kdir, tdir):
        folder.mkdir(parents=True, exist_ok=True)
        for stale in folder.glob(".*.tmp"):  # left by a hard crash mid-write
            stale.unlink(missing_ok=True)
    radius = max(1, round(search_s * float(fps)))
    step = max(1, radius // 3)
    result = []
    try:
        for shot in shots:
            # Stay a little inside the shot so a transition frame is never chosen.
            lo = min(shot.start_frame + 2, shot.end_frame - 1)
            hi = max(shot.end_frame - 3, lo)
            for k, target in enumerate(keyframe_targets(shot, fps, every_s), start=1):
                first, last = max(lo, target - radius), min(hi, target + radius)
                cap.set(cv2.CAP_PROP_POS_FRAMES, first)
                best = None
                for frame_no in range(first, last + 1):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if (frame_no - first) % step:
                        continue
                    score = sharpness(frame)
                    if best is None or score > best[0]:
                        best = (score, frame_no, frame)
                if best is None:
                    log.warning(
                        "%s: no readable frame for shot %d", video_path.name, shot.index
                    )
                    continue
                score, frame_no, frame = best
                name = f"s{shot.index:04d}_k{k:02d}.jpg"
                big = _resize_short(frame, short_side)
                h, w = big.shape[:2]
                tw = min(thumb_width, w)
                thumb = cv2.resize(
                    big, (tw, round(h * tw / w)), interpolation=cv2.INTER_AREA
                )
                _write_jpeg(kdir / name, big, jpeg_quality)
                _write_jpeg(tdir / name, thumb, jpeg_quality)
                result.append(
                    Keyframe(
                        shot_index=shot.index,
                        k=k,
                        frame=frame_no,
                        time_s=round(float(frame_no / fps), 3),
                        sharpness=round(score, 1),
                        path=kdir / name,
                        thumb_path=tdir / name,
                    )
                )
    finally:
        cap.release()
    return result
