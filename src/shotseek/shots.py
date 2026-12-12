"""Shot detection: split a video into shots at its cuts.

Settings come from the comparison in notebooks/02_shot_detection.ipynb:
AdaptiveDetector (threshold 3.0) had precision 1.00 on the test footage and no
false cuts on 35 single-shot clips. Fade detection (ThresholdDetector) is
optional because dark scenes such as night skies trigger it falsely.

Known limits: dissolves are not detected, and a cut between two very
similar-looking shots can be missed.
"""

import itertools
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from shotseek.log import get_logger
from shotseek.timecode import seconds, timecode

log = get_logger(__name__)


class ShotError(RuntimeError):
    """The video could not be opened or decoded for shot detection."""


@dataclass(frozen=True)
class ShotSettings:
    adaptive_threshold: float = 3.0
    min_shot_s: float = 0.5  # converted to frames per clip, since frame rates vary
    detect_fades: bool = False
    fade_threshold: float = 12.0  # average brightness (0-255) treated as black


@dataclass(frozen=True)
class Shot:
    index: int  # 1-based, in order
    start_frame: int  # first frame of the shot
    end_frame: int  # first frame AFTER the shot (exclusive)
    start_s: float
    end_s: float
    start_tc: str
    end_tc: str

    @property
    def frames(self) -> int:
        return self.end_frame - self.start_frame

    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)


def merge_close(cuts: list[int], min_gap: int) -> list[int]:
    """Drop cuts closer than min_gap frames to the previous kept cut.

    Several detectors can report the same transition a few frames apart
    (for example at both ends of a dip to black); this keeps the first.
    """
    kept: list[int] = []
    for cut in sorted(set(cuts)):
        if not kept or cut - kept[-1] >= min_gap:
            kept.append(cut)
    return kept


def cuts_to_shots(cuts: list[int], total_frames: int, fps: Fraction) -> list[Shot]:
    """Turn cut frames into consecutive shots covering frames 0..total_frames."""
    bounds = [0] + [c for c in cuts if 0 < c < total_frames] + [total_frames]
    result = []
    for i, (start, end) in enumerate(itertools.pairwise(bounds), start=1):
        result.append(
            Shot(
                index=i,
                start_frame=start,
                end_frame=end,
                start_s=round(seconds(start, fps), 3),
                end_s=round(seconds(end, fps), 3),
                start_tc=timecode(start, fps),
                end_tc=timecode(end, fps),
            )
        )
    return result


def detect_shots(
    path: Path, settings: ShotSettings | None = None
) -> tuple[list[Shot], Fraction]:
    """Detect the shots of one video. Returns (shots, exact frame rate)."""
    import scenedetect as sd  # imported here: slow to import, only needed for detection

    settings = settings or ShotSettings()
    try:
        video = sd.open_video(str(path.resolve()))
    except Exception as exc:  # PySceneDetect raises several types for unreadable files
        raise ShotError(f"{path.name}: cannot open video: {exc}") from exc

    fps = Fraction(video.frame_rate).limit_denominator(100000)
    min_frames = max(1, round(settings.min_shot_s * fps))
    manager = sd.SceneManager()
    manager.add_detector(
        sd.AdaptiveDetector(
            adaptive_threshold=settings.adaptive_threshold, min_scene_len=min_frames
        )
    )
    if settings.detect_fades:
        manager.add_detector(
            sd.ThresholdDetector(
                threshold=settings.fade_threshold, min_scene_len=min_frames
            )
        )

    try:
        manager.detect_scenes(video)
    except Exception as exc:
        raise ShotError(f"{path.name}: decoding failed: {exc}") from exc
    scenes = manager.get_scene_list(start_in_scene=True)
    total = scenes[-1][1].frame_num if scenes else video.frame_number
    if total <= 0:
        raise ShotError(f"{path.name}: no frames could be read")
    cuts = merge_close([start.frame_num for start, _ in scenes[1:]], min_frames)
    shots = cuts_to_shots(cuts, total, fps)
    log.debug(
        "%s: %d shot(s) in %d frames at %s fps", path.name, len(shots), total, fps
    )
    return shots, fps
