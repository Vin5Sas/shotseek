"""Checking suspected cuts (M7): flashes, strobes, flicker and speed-ups must not
become cuts, while real cuts (even between look-alike shots) are kept.

Pure logic is tested with made-up frame signatures; the end-to-end tests build
footage with ffmpeg and need PySceneDetect and OpenCV (skipped where missing).
"""

import importlib.util
import json
import shutil
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from shotseek import config, shotcheck, shots, synth
from shotseek.cli import app

FPS = Fraction(25)
SETTINGS = shots.ShotSettings()


def _vec(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=64 * 36).astype(np.float32)
    v -= v.mean()
    return v / v.std()


def _alike(base: np.ndarray, similarity: float, seed: int) -> np.ndarray:
    """A signature with roughly the given similarity to base."""
    noise = _vec(seed)
    v = similarity * base + np.sqrt(1 - similarity**2) * noise
    v -= v.mean()
    return v / v.std()


def _reader(scene_of):
    """read_signature for a clip whose frame n shows scene_of(n) (a signature or None)."""
    return lambda frame: scene_of(frame)


# ------------------------------------------------------------- signatures


def test_signature_ignores_brightness_and_contrast_but_not_content():
    rng = np.random.default_rng(1)
    image = rng.integers(40, 200, size=(180, 320, 3), dtype=np.uint8)
    image = np.ascontiguousarray(np.repeat(np.repeat(image[::20, ::20], 20, 0), 20, 1))
    flash = np.clip(image.astype(int) * 0.4 + 150, 0, 255).astype(np.uint8)
    other = np.ascontiguousarray(image[:, ::-1])
    sig = shots.frame_signature(image)
    assert shots.similarity(sig, shots.frame_signature(flash)) > 0.99
    assert shots.similarity(sig, shots.frame_signature(other)) < 0.5
    assert shots.frame_signature(np.full((180, 320, 3), 255, np.uint8)) is None
    assert shots.similarity(sig, None) is None


# ------------------------------------------------------------- check_cuts


def test_a_lone_cut_is_dropped_only_when_the_picture_did_not_change():
    a, b = _vec(1), _vec(2)
    # 0-99 scene a, 100-199 scene b (a real cut at 100)
    kept, checks = shots.check_cuts(
        _reader(lambda f: a if f < 100 else b), [100], 200, FPS, SETTINGS
    )
    assert kept == [100] and checks[0].kept
    # a flash at 100: the frames either side are the same scene
    kept, checks = shots.check_cuts(_reader(lambda f: a), [100], 200, FPS, SETTINGS)
    assert kept == [] and not checks[0].kept and checks[0].similarity > 0.99


def test_a_cut_between_look_alike_shots_is_kept():
    a = _vec(1)
    b = _alike(a, 0.85, seed=9)  # like the two bonfire clips (0.79-0.89)
    kept, _ = shots.check_cuts(
        _reader(lambda f: a if f < 100 else b), [100], 200, FPS, SETTINGS
    )
    assert kept == [100]


def test_unreadable_frames_keep_the_cut():
    kept, checks = shots.check_cuts(_reader(lambda f: None), [100], 200, FPS, SETTINGS)
    assert kept == [100] and checks[0].similarity is None


def test_a_burst_in_one_scene_is_merged():
    # a timelapse-like clip: cuts every 12 frames, every frame the same scene with
    # some change (similarity ~0.8, below the lone-cut bar of 0.95)
    base = _vec(1)
    frames = {f: _alike(base, 0.9, seed=100 + f) for f in range(300)}
    cuts = list(range(12, 144, 12))
    kept, checks = shots.check_cuts(_reader(frames.get), cuts, 300, FPS, SETTINGS)
    assert all(c.in_burst for c in checks)
    assert kept == []


def test_a_fast_montage_keeps_every_cut_even_a_look_alike_pair():
    scenes = [_vec(s) for s in range(8)]
    scenes[4] = _alike(scenes[3], 0.8, seed=50)  # one look-alike pair inside
    cuts = [12 * i for i in range(1, 8)]

    def scene(f):
        return scenes[min(f // 12, 7)]

    kept, checks = shots.check_cuts(_reader(scene), cuts, 96, FPS, SETTINGS)
    assert all(c.in_burst for c in checks)
    assert kept == cuts  # its typical cut is unrelated, so the strict bar applies


def test_long_shots_are_not_a_burst():
    a, b, c = _vec(1), _vec(2), _vec(3)
    kept, checks = shots.check_cuts(
        _reader(lambda f: a if f < 100 else b if f < 200 else c),
        [100, 200],
        300,
        FPS,
        SETTINGS,
    )
    assert kept == [100, 200]
    assert not any(ch.in_burst for ch in checks)


def test_frames_are_taken_next_to_the_cut_and_inside_the_neighbouring_shots():
    asked = []

    def read(frame):
        asked.append(frame)
        return _vec(frame)

    shots.check_cuts(read, [10], 16, FPS, SETTINGS)
    # just before the cut (9, 8), the next few frames after it, and never past the
    # neighbouring shots (0-9 before, 10-15 after)
    assert {9, 8, 11} <= set(asked)
    assert min(asked) >= 0 and max(asked) <= 15


def test_a_real_cut_hidden_behind_a_strobe_in_a_burst_is_kept():
    # scene a until frame 100, then scene b with strobe flashes that the detector
    # also took for cuts; the real cut was detected 2 frames late, at 102
    a, b = _vec(1), _vec(2)
    cuts = [102, 114, 128, 142]
    kept, checks = shots.check_cuts(
        _reader(lambda f: a if f < 100 else b), cuts, 400, FPS, SETTINGS
    )
    assert checks[0].in_burst
    assert kept == [102]  # near frames look alike, but the further ones don't


# ------------------------------------------------------------- generated effects


def _seq(*segments):
    return {
        "output": {"width": 320, "height": 180, "fps": 25},
        "sequence": [{"name": "s", "segments": list(segments)}],
    }


def test_effects_are_validated_and_one_segment_needs_an_effect():
    a = {"clip": "a.mp4", "duration": 2.0}
    with pytest.raises(synth.SpecError, match="at least two segments"):
        synth.parse_spec(_seq(a))
    spec = synth.parse_spec(_seq(dict(a, effect="strobe")))
    assert spec.sequences[0].segments[0].effect == "strobe"
    with pytest.raises(synth.SpecError, match="effect must be one of"):
        synth.parse_spec(_seq(a, dict(a, effect="sparkle")))
    with pytest.raises(synth.SpecError, match="speed needs effect"):
        synth.parse_spec(_seq(a, dict(a, speed=2.0)))
    with pytest.raises(synth.SpecError, match="speed must be"):
        synth.parse_spec(_seq(a, dict(a, effect="speedup", speed=99.0)))


def test_effects_add_no_transitions_and_speedup_reads_more_source(tmp_path):
    spec = synth.parse_spec(
        _seq(
            {"clip": "a.mp4", "duration": 2.0, "effect": "flash"},
            {"clip": "b.mp4", "duration": 2.0, "effect": "speedup", "speed": 4.0},
        )
    )
    key = synth.answer_key(spec.sequences[0], 25)
    assert [t["type"] for t in key["transitions"]] == ["cut"]
    assert [s["effect"] for s in key["segments"]] == ["flash", "speedup"]
    if shutil.which("ffmpeg"):
        cmd = synth.ffmpeg_command(
            spec.sequences[0], spec, tmp_path, tmp_path / "o.mp4"
        )
        graph = cmd[cmd.index("-filter_complex") + 1]
        assert "setpts=PTS/4.0" in graph and "tmix" in graph and "eq=" in graph
        assert cmd[cmd.index("-t", cmd.index("-t") + 1) + 1] == "8.0"  # 2 s at 4x


def test_the_repo_spec_has_effect_tests():
    repo_spec = (
        Path(__file__).resolve().parents[1] / "data" / "shot_tests_synth.spec.toml"
    )
    spec = synth.load_spec(repo_spec)
    effects = {s.effect for q in spec.sequences for s in q.segments}
    assert {"flash", "strobe", "flicker", "pulse", "speedup"} <= effects


# ------------------------------------------------------------- end to end (video)

HAVE_TOOLS = shutil.which("ffmpeg") and all(
    importlib.util.find_spec(m) for m in ("scenedetect", "cv2")
)
needs_tools = pytest.mark.skipif(
    not HAVE_TOOLS, reason="needs ffmpeg, scenedetect and opencv"
)


def _clip(path, source, seconds=6):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"{source}=size=320x180:rate=25",
            "-t",
            str(seconds),
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


@pytest.fixture
def footage(tmp_path):
    if not HAVE_TOOLS:
        pytest.skip("needs ffmpeg, scenedetect and opencv")
    src = tmp_path / "src"
    src.mkdir()
    _clip(src / "a.mp4", "testsrc2")
    _clip(src / "b.mp4", "smptehdbars")
    spec = synth.parse_spec(
        {
            "output": {"width": 320, "height": 180, "fps": 25},
            "sequence": [
                {
                    "name": "strobe_then_cut",
                    "segments": [
                        {"clip": "a.mp4", "duration": 4.0, "effect": "strobe"},
                        {"clip": "b.mp4", "duration": 2.0},
                    ],
                },
                {
                    "name": "one_shot_strobe",
                    "segments": [
                        {"clip": "a.mp4", "duration": 4.0, "effect": "strobe"}
                    ],
                },
            ],
        }
    )
    out = tmp_path / "out"
    synth.build(spec, src, out)
    return out


@needs_tools
def test_strobe_is_not_cut_but_the_real_cut_is(footage):
    off = replace(SETTINGS, verify_cuts=False)
    video = footage / "strobe_then_cut.mp4"
    before, _ = shots.detect_shots(video, off)
    report = shots.DetectionReport()
    after, _ = shots.detect_shots(video, SETTINGS, report)
    assert len(before) > 2  # the strobe fooled the detector without the check
    # one cut, at the real one (a strobe flash right before it can pull the detected
    # frame a few frames early: detector timing, as in the 2-frame test tolerance)
    assert len(after) == 2 and abs(after[1].start_frame - 100) <= 4
    assert report.dropped == len(report.detected) - 1
    one, _ = shots.detect_shots(footage / "one_shot_strobe.mp4", SETTINGS)
    assert len(one) == 1


@needs_tools
def test_shot_check_command_reports_a_safe_change(footage, tmp_path, monkeypatch):
    synth_dir = config.SHOT_TESTS_DIR / "synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    for f in footage.iterdir():
        shutil.copy(f, synth_dir / f.name)
    single = tmp_path / "single"
    single.mkdir()
    _clip(single / "calm.mp4", "testsrc2", seconds=3)
    result = CliRunner().invoke(
        app, ["shot-check", "--single", str(single), "--details"]
    )
    assert result.exit_code == 0, result.output
    assert "Verdict: SAFE" in result.output
    assert "generated" in result.output and "one-shot" in result.output


def test_shot_check_without_footage_says_what_to_do(tmp_path):
    result = CliRunner().invoke(app, ["shot-check", "--single", str(tmp_path / "x")])
    assert result.exit_code == 1


# ------------------------------------------------------------- the verdict


def _outcome(name, truth, missed=(), false=()):
    test = shotcheck.Test(name, "synth", config.DATA_DIR / f"{name}.mp4", list(truth))
    return shotcheck.Outcome(
        test, [], len(truth) - len(missed), list(missed), list(false)
    )


def test_match_uses_each_detection_once_and_covers_dissolves():
    truth = [("cut", 50, 50), ("dissolve", 100, 120), ("cut", 200, 200)]
    matched, missed, false = shotcheck.match(truth, [51, 110, 111, 300], tol=2)
    assert matched == 2 and missed == [("cut", 200, 200)]
    assert false == [111, 300]


def test_verdict_flags_a_lost_real_cut():
    t = [("cut", 50, 50)]
    old = [_outcome("a", t, false=[10, 20])]
    new = [_outcome("a", t, missed=t)]
    result = shotcheck.CheckResult(new, old)
    assert shotcheck.lost_cuts(result) == [("a", ("cut", 50, 50))]
    text = "\n".join(shotcheck.report_lines(result))
    assert "NOT SAFE" in text and "frame 50" in text


def test_verdict_safe_when_only_false_cuts_go():
    t = [("cut", 50, 50)]
    result = shotcheck.CheckResult(
        [_outcome("a", t)], [_outcome("a", t, false=[10, 20])]
    )
    text = "\n".join(shotcheck.report_lines(result))
    assert "SAFE. No real cut lost; false cuts 2 -> 0" in text


def test_answer_keys_load_and_bad_ones_are_skipped(tmp_path):
    synth_dir = config.SHOT_TESTS_DIR / "synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    (synth_dir / "good.mp4").write_bytes(b"x")
    (synth_dir / "good.cuts.json").write_text(
        json.dumps(
            {
                "name": "good",
                "video": "good.mp4",
                "transitions": [{"type": "cut", "start_frame": 5, "end_frame": 5}],
            }
        ),
        encoding="utf-8",
    )
    (synth_dir / "bad.cuts.json").write_text("{nope", encoding="utf-8")
    tests = shotcheck.load_tests(single_dirs=[])
    assert [(t.name, t.truth) for t in tests] == [("good", [("cut", 5, 5)])]


def test_details_show_why_a_false_cut_was_kept():
    t = [("cut", 50, 50)]
    new = _outcome("a", t, false=[20])
    new.checks = [shots.CutCheck(20, 0.81, False, True, 0.42)]
    result = shotcheck.CheckResult([new], [_outcome("a", t, false=[20])])
    text = "\n".join(shotcheck.report_lines(result, details=True))
    assert "20 (near 0.81, far 0.42)" in text
