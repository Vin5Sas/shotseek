"""Shot detection: split a video into shots at its cuts.

Settings come from the comparison in notebooks/02_shot_detection.ipynb:
AdaptiveDetector (threshold 3.0) had precision 1.00 on the test footage and no
false cuts on 35 single-shot clips. Fade detection (ThresholdDetector) is
optional because dark scenes such as night skies trigger it falsely.

Known limits: dissolves are not detected, and a cut between two very
similar-looking shots can be missed.

Checking suspected cuts (M7): the detector reacts to any sudden change of the
picture, so a camera flash, a strobe or beacon, film flicker or a timelapse can
look like cuts. After detection, each cut is checked by comparing a frame a little
before it with one a little after it: their structure (brightness and contrast
removed, so a flash doesn't count) must differ. A lone cut is dropped only when the
two frames are almost identical; inside a burst of very short shots (the pattern
of a timelapse or strobe) a looser bar applies, because real editing rarely cuts
that fast for long, and when it does (a montage), each cut changes the picture
completely. When the frames can't be read or compared, the cut is kept: an extra
shot does less harm than two real shots merged into one.
"""

import itertools
import statistics
from dataclasses import dataclass, field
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
    # checking suspected cuts (see the module docstring)
    verify_cuts: bool = True
    verify_gap_s: float = 0.25  # how far past a cut to look (skips a flash's frames)
    same_scene: float = 0.95  # a lone cut is dropped if the frames are this alike
    far_floor: float = 0.5  # ... and frames a little further out still this alike
    burst_shot_s: float = 1.0  # shots shorter than this ...
    burst_min_shots: int = 3  # ... this many in a row make a burst
    burst_same_scene: float = 0.70  # inside a burst, the bar for "same scene"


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


@dataclass
class CutCheck:
    """What the check decided about one detected cut (for reports and tests)."""

    frame: int
    similarity: float | None  # nearest frames; None: they couldn't be compared
    in_burst: bool
    kept: bool
    far: float | None = None  # frames a little further out


@dataclass
class DetectionReport:
    detected: list[int] = field(default_factory=list)  # cuts before the check
    checks: list[CutCheck] = field(default_factory=list)

    @property
    def dropped(self) -> int:
        return sum(not c.kept for c in self.checks)


SIGNATURE_SIZE = (64, 36)  # small enough to ignore detail and noise
FLAT_FRAME_STD = 3.0  # an almost uniform frame (black, white flash) says nothing


def frame_signature(image) -> "object | None":
    """The frame's structure with brightness and contrast removed: a small, blurred
    grey version scaled to mean 0 and spread 1. None for an almost uniform frame."""
    import cv2
    import numpy as np

    small = cv2.resize(image, SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(small.astype(np.float32), (3, 3), 0).ravel()
    grey -= grey.mean()
    spread = float(grey.std())
    if spread < FLAT_FRAME_STD:
        return None
    return grey / spread


def similarity(a, b) -> float | None:
    """Correlation of two signatures: 1 = same structure, about 0 = unrelated."""
    if a is None or b is None:
        return None
    return float((a * b).mean())


class _Frames:
    """Reads single frames by number, remembering their signatures."""

    def __init__(self, path: Path):
        import cv2

        self._cap = cv2.VideoCapture(str(path))
        self._cache: dict[int, object | None] = {}

    @property
    def ok(self) -> bool:
        return self._cap.isOpened()

    def signature(self, frame: int):
        import cv2

        if frame not in self._cache:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = self._cap.read()
            self._cache[frame] = frame_signature(image) if ok else None
        return self._cache[frame]

    def close(self) -> None:
        self._cap.release()


def check_cuts(
    read_signature, cuts: list[int], total: int, fps: Fraction, settings: ShotSettings
) -> tuple[list[int], list[CutCheck]]:
    """Keep the cuts that change the picture; drop the ones that don't.

    read_signature(frame) returns a frame's signature (or None). Separate from the
    video reading so it can be tested with made-up frames.

    A burst (a run of very short shots) gets the looser bar only if it looks like one
    scene as a whole: its typical (median) cut must pass that bar too. A fast montage
    that happens to cut between two look-alike shots keeps the strict bar."""
    bounds = [0, *cuts, total]
    gap = max(1, round(settings.verify_gap_s * fps))
    short = max(1, round(settings.burst_shot_s * fps))
    lengths = [b - a for a, b in itertools.pairwise(bounds)]
    # which burst (if any) each cut belongs to: runs of >= burst_min_shots short shots
    burst_of: list[int | None] = [None] * len(cuts)
    run_start, burst_id = None, 0
    for i, length in enumerate([*lengths, short]):  # sentinel ends the last run
        if length < short and i < len(lengths):
            run_start = i if run_start is None else run_start
            continue
        if run_start is not None and i - run_start >= settings.burst_min_shots:
            for shot in range(run_start, i):  # the cuts on both sides of each shot
                for cut in (shot - 1, shot):
                    if 0 <= cut < len(cuts) and burst_of[cut] is None:
                        burst_of[cut] = burst_id
            burst_id += 1
        run_start = None
    scores: list[float | None] = []
    far_scores: list[float | None] = []
    for i, cut in enumerate(cuts):
        prev_room = cut - bounds[i]  # frames of the shot before
        next_room = bounds[i + 2] - cut  # frames of the shot after
        # near: the frames just before the cut against each of the next few frames,
        # so a flash (a few bright frames) is skipped and there's little motion
        befores = [cut - k for k in (1, 2) if k <= prev_room]
        afters = [cut + k for k in range(1, min(gap, next_room - 1) + 1)]
        pairs = [
            similarity(read_signature(b), read_signature(a))
            for b in befores
            for a in afters
        ]
        known = [x for x in pairs if x is not None]
        scores.append(max(known) if known else None)
        # far: a little further out, to tell a flash from the middle of a dissolve
        # (inside a dissolve the nearest frames look alike, but not the ones further out)
        far_before = cut - max(1, min(gap, prev_room // 2))
        far_after = cut + min(gap, max(0, next_room // 2))
        far_scores.append(
            similarity(read_signature(far_before), read_signature(far_after))
        )
    one_scene: dict[int, bool] = {}
    for b in {x for x in burst_of if x is not None}:
        known = [
            sc
            for sc, x in zip(scores, burst_of, strict=True)
            if x == b and sc is not None
        ]
        one_scene[b] = (
            bool(known) and statistics.median(known) >= settings.burst_same_scene
        )
    kept, checks = [], []
    for cut, score, far, b in zip(cuts, scores, far_scores, burst_of, strict=True):
        loose = b is not None and one_scene[b]
        bar = settings.burst_same_scene if loose else settings.same_scene
        # both must agree: the nearest frames alike AND the ones a little further out
        # (a real cut hiding behind a flash or inside a burst fails the second)
        keep = score is None or score < bar or far is None or far < settings.far_floor
        checks.append(
            CutCheck(
                cut,
                None if score is None else round(score, 3),
                b is not None,
                keep,
                None if far is None else round(far, 3),
            )
        )
        if keep:
            kept.append(cut)
    return kept, checks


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
    path: Path,
    settings: ShotSettings | None = None,
    report: DetectionReport | None = None,
) -> tuple[list[Shot], Fraction]:
    """Detect the shots of one video. Returns (shots, exact frame rate).
    Pass a DetectionReport to learn which cuts the check dropped."""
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
    detected = list(cuts)
    checks: list[CutCheck] = []
    if settings.verify_cuts and cuts:
        frames = _Frames(path)
        try:
            if frames.ok:
                cuts, checks = check_cuts(frames.signature, cuts, total, fps, settings)
        finally:
            frames.close()
        dropped = len(detected) - len(cuts)
        if dropped:
            log.debug(
                "%s: %d of %d cut(s) dropped: the picture didn't change",
                path.name,
                dropped,
                len(detected),
            )
    if report is not None:
        report.detected = detected
        report.checks = checks
    shots = cuts_to_shots(cuts, total, fps)
    log.debug(
        "%s: %d shot(s) in %d frames at %s fps", path.name, len(shots), total, fps
    )
    return shots, fps
