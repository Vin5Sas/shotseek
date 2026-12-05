"""synth.py: spec checks and answer-key arithmetic need no video; one build test
renders solid-colour clips and checks the colours land on the predicted frames."""

import json
import shutil
import subprocess

import pytest

from shotseek import synth


def seq(*segments):
    return {
        "output": {"width": 320, "height": 180, "fps": 25},
        "sequence": [{"name": "t", "segments": list(segments)}],
    }


A = {"clip": "a.mp4", "start": 0.0, "duration": 2.0}


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"output": {}}, "no [[sequence]]"),
        (seq(A), "at least two segments"),
        (seq(A, {"clip": "b.mp4"}), "needs clip and duration"),
        (seq(A, dict(A, transition="wipe")), "transition must be one of"),
        (seq(A, dict(A, transition="dissolve")), "needs transition_duration"),
        (
            seq(A, dict(A, transition="dissolve", transition_duration=2.0)),
            "longer than a neighbouring",
        ),
        (seq(A, dict(A, duration=0)), "duration > 0"),
        ({"output": {"width": 321}, "sequence": seq(A, A)["sequence"]}, "even numbers"),
        (seq(A, dict(A, duration=2.5)), "whole number of frames"),
        (
            seq(A, dict(A, transition="fade", transition_duration=0.52)),
            "even number of frames",
        ),
    ],
)
def test_bad_spec_rejected(data, expected):
    with pytest.raises(
        synth.SpecError, match=expected.replace("[", r"\[").replace("]", r"\]")
    ):
        synth.parse_spec(data)


def test_answer_key_arithmetic():
    spec = synth.parse_spec(
        seq(
            A,
            dict(A, transition="cut"),
            dict(A, transition="dissolve", transition_duration=0.8),
            dict(A, transition="fade", transition_duration=0.96),
        )
    )
    key = synth.answer_key(spec.sequences[0], 25)
    cut, dissolve, fade = key["transitions"]
    assert (cut["type"], cut["frame"]) == ("cut", 50)  # after 2.0 s
    # dissolve: B starts 0.8 s before A ends (4.0 s): overlap 3.2-4.0 s = frames 80-100
    assert (dissolve["start_frame"], dissolve["frame"], dissolve["end_frame"]) == (
        80,
        90,
        100,
    )
    # fade: no overlap; join at 5.2 s = frame 130, 12 frames (0.48 s) either side
    assert (fade["start_frame"], fade["frame"], fade["end_frame"]) == (118, 130, 142)
    assert key["total_frames"] == 180


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_build_puts_transitions_on_predicted_frames(tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    for name, colour, size, rate in [
        ("r.mp4", "red", "1280x720", 30),
        ("g.mov", "green", "720x1280", 24),
        ("b.mp4", "blue", "640x360", 50),
    ]:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={colour}:size={size}:rate={rate}",
                "-t",
                "3",
                "-pix_fmt",
                "yuv420p",
                str(media / name),
            ],
            check=True,
        )
    spec = synth.parse_spec(
        seq(
            {"clip": "r.mp4", "start": 0.5, "duration": 2.0},
            {"clip": "g.mov", "duration": 2.0, "transition": "cut"},
            {
                "clip": "b.mp4",
                "start": 0.5,
                "duration": 2.0,
                "transition": "fade",
                "transition_duration": 0.96,
            },
        )
    )
    (cuts_path,) = synth.build(spec, media, tmp_path / "out")
    key = json.loads(cuts_path.read_text())
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(tmp_path / "out" / key["video"]),
            "-vf",
            "scale=8:8",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    frames = [raw[i : i + 192] for i in range(0, len(raw), 192)]

    def mean(i):
        f = frames[i]
        return [sum(f[c::3]) / 64 for c in range(3)]

    assert len(frames) == key["total_frames"] == 150
    cut, fade = key["transitions"]
    r, g, _ = mean(cut["frame"] - 1)
    assert r > 200 and g < 20  # last red frame
    r, g, _ = mean(cut["frame"])
    assert g > 10 and r < 20  # first green frame (pillarboxed, so dimmer)
    assert max(mean(fade["frame"])) < 15  # black at the middle of the dip
    assert mean(fade["end_frame"] + 2)[2] > 200  # fully blue after the dip


def test_missing_clip_reported(tmp_path):
    spec = synth.parse_spec(seq(A, A))
    with pytest.raises(synth.SpecError, match="clip not found"):
        synth.check_clips(spec.sequences[0], tmp_path)
