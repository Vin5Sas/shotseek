"""Shots, keyframes, timecode and file identity.

Pure logic is tested with plain numbers. The end-to-end tests build footage
with known cuts (using the stitching tool) and need ffmpeg, PySceneDetect and
OpenCV; they are skipped where those are missing.
"""

import importlib.util
import shutil
import subprocess
import unicodedata
from fractions import Fraction

import pytest

from shotseek import keyframes, media, probe, shots, synth
from shotseek.timecode import timecode

FPS_2997 = Fraction(30000, 1001)

# ------------------------------------------------------------------ timecode


@pytest.mark.parametrize(
    ("frame", "fps", "drop", "expected"),
    [
        (0, Fraction(25), False, "00:00:00:00"),
        (24, Fraction(25), False, "00:00:00:24"),
        (25, Fraction(25), False, "00:00:01:00"),
        (90061, Fraction(24), False, "01:02:32:13"),
        (1800, FPS_2997, False, "00:01:00:00"),  # non-drop: counts at 30
        (1799, FPS_2997, True, "00:00:59;29"),
        (1800, FPS_2997, True, "00:01:00;02"),  # labels ;00 and ;01 skipped
        (17982, FPS_2997, True, "00:10:00;00"),  # every 10th minute keeps them
        (3600, Fraction(60000, 1001), True, "00:01:00;04"),
    ],
)
def test_timecode(frame, fps, drop, expected):
    assert timecode(frame, fps, drop) == expected


def test_drop_frame_only_for_ntsc_rates():
    with pytest.raises(ValueError, match="drop-frame"):
        timecode(10, Fraction(25), drop_frame=True)


# ------------------------------------------------------------- shots (pure)


def test_merge_close_keeps_first_of_a_cluster():
    assert shots.merge_close([100, 103, 50, 200, 50, 211], min_gap=12) == [50, 100, 200]


def test_cuts_to_shots_covers_the_whole_clip():
    result = shots.cuts_to_shots([50, 125], total_frames=200, fps=Fraction(25))
    assert [(s.start_frame, s.end_frame) for s in result] == [
        (0, 50),
        (50, 125),
        (125, 200),
    ]
    assert result[1].start_s == 2.0 and result[1].duration_s == 3.0
    assert result[1].start_tc == "00:00:02:00"


def test_no_cuts_means_one_shot():
    (only,) = shots.cuts_to_shots([], total_frames=100, fps=Fraction(24))
    assert (only.index, only.start_frame, only.end_frame) == (1, 0, 100)


@pytest.mark.parametrize(
    ("length_s", "expected_count"),
    [(3, 1), (10, 1), (10.5, 2), (68.9, 7)],
)
def test_long_shots_get_more_keyframes(length_s, expected_count):
    fps = Fraction(25)
    shot = shots.cuts_to_shots([], total_frames=round(length_s * 25), fps=fps)[0]
    targets = keyframes.keyframe_targets(shot, fps, every_s=10.0)
    assert len(targets) == expected_count
    assert all(shot.start_frame <= t < shot.end_frame for t in targets)


# --------------------------------------------------------- media identity


def test_clip_id_follows_content_not_name(tmp_path):
    a = tmp_path / "a.mp4"
    a.write_bytes(b"x" * 3_000_000)
    b = tmp_path / "renamed copy.mp4"
    b.write_bytes(a.read_bytes())
    c = tmp_path / "c.mp4"
    c.write_bytes(b"x" * 2_999_999 + b"y")
    assert media.clip_id(a) == media.clip_id(b)
    assert media.clip_id(a) != media.clip_id(c)
    assert len(media.clip_id(a)) == 16


def test_accented_names_compare_equal(tmp_path):
    nfd = unicodedata.normalize("NFD", "\u00e9migr\u00e9.mov")  # e + combining accent
    (tmp_path / nfd).touch()
    (key,) = [media.media_key(p, tmp_path) for p in media.find_videos(tmp_path)]
    assert key == "\u00e9migr\u00e9.mov"  # NFC form


# ------------------------------------------------------- end to end (video)

HAVE_TOOLS = shutil.which("ffmpeg") and all(
    importlib.util.find_spec(m) for m in ("scenedetect", "cv2")
)
needs_tools = pytest.mark.skipif(
    not HAVE_TOOLS, reason="needs ffmpeg, scenedetect and opencv"
)


def _clip(path, source, size="320x180", rate=25, seconds=3):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"{source}=size={size}:rate={rate}",
            "-t",
            str(seconds),
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


@needs_tools
def test_detects_known_cuts_and_saves_keyframes(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    _clip(src / "a.mp4", "testsrc")
    _clip(src / "b.mp4", "mandelbrot")
    _clip(src / "c.mp4", "smptebars")
    spec = synth.parse_spec(
        {
            "output": {"width": 320, "height": 180, "fps": 25},
            "sequence": [
                {
                    "name": "seq",
                    "segments": [
                        {"clip": "a.mp4", "duration": 2.0},
                        {"clip": "b.mp4", "duration": 2.0},
                        {"clip": "c.mp4", "duration": 2.0},
                    ],
                }
            ],
        }
    )
    synth.build(spec, src, tmp_path / "out")
    video = tmp_path / "out" / "seq.mp4"

    found, fps = shots.detect_shots(video)
    assert fps == 25
    assert [s.start_frame for s in found] == [0, 50, 100]
    assert found[-1].end_frame == 150

    cid = media.clip_id(video)
    keys = keyframes.extract_keyframes(
        video, found, fps, cid, tmp_path / "kf", tmp_path / "th"
    )
    assert [k.shot_index for k in keys] == [1, 2, 3]
    for k, shot in zip(keys, found):
        assert (
            shot.start_frame < k.frame < shot.end_frame
        )  # never on a transition frame
        assert k.path.is_file() and k.thumb_path.is_file()
        assert k.path.parent.name == cid  # named by content, not by file name


@needs_tools
def test_awkward_file_names_work(tmp_path):
    folder = tmp_path / "Day 3 (final)"
    folder.mkdir()
    names = [
        "Plate A (v2); final.mov",
        "-take2.mp4",
        unicodedata.normalize("NFD", "\u00e9migr\u00e9.MP4"),
        "it's #1 & best.mp4",
    ]
    for name in names:
        _clip(folder / name, "testsrc", seconds=1)

    found = media.find_videos(tmp_path)
    assert len(found) == len(names)
    for path in found:
        info = probe.probe(path, tmp_path)
        assert info.frames == 25
        (shot,) = shots.detect_shots(path)[0]
        assert shot.frames == 25
    keys = sorted(media.media_key(p, tmp_path) for p in found)
    assert "Day 3 (final)/\u00e9migr\u00e9.MP4" in keys


@needs_tools
@pytest.mark.parametrize(
    ("size", "expected"), [("640x360", (240, 427)), ("360x640", (427, 240))]
)
def test_keyframe_short_edge_sizing(tmp_path, size, expected):
    """The short edge is set, the long one follows, in both orientations; never enlarged."""
    import cv2

    video = tmp_path / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={size}:rate=25",
            "-t",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    found, fps = shots.detect_shots(video)
    keys = keyframes.extract_keyframes(
        video, found, fps, "c", tmp_path / "kf", tmp_path / "th", short_side=240
    )
    assert cv2.imread(str(keys[0].path)).shape[:2] == expected  # (height, width)
    big = keyframes.extract_keyframes(
        video, found, fps, "d", tmp_path / "kf", tmp_path / "th", short_side=4096
    )
    assert min(cv2.imread(str(big[0].path)).shape[:2]) == 360  # source size kept
