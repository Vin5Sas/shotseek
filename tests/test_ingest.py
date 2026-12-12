"""Ingest: tables, incremental re-runs, moved/duplicate/broken/missing files.

Needs ffmpeg, PySceneDetect and OpenCV (skipped where missing), except the
settings test.
"""

import csv
import importlib.util
import shutil
import subprocess

import pytest

from shotseek import ingest, shots

HAVE_TOOLS = shutil.which("ffmpeg") and all(
    importlib.util.find_spec(m) for m in ("scenedetect", "cv2")
)
needs_tools = pytest.mark.skipif(
    not HAVE_TOOLS, reason="needs ffmpeg, scenedetect and opencv"
)


def test_settings_id_changes_with_settings():
    a = ingest.IngestSettings()
    assert a.settings_id() == ingest.IngestSettings().settings_id()
    b = ingest.IngestSettings(detection=shots.ShotSettings(adaptive_threshold=2.5))
    c = ingest.IngestSettings(keyframe_every_s=5.0)
    assert len({a.settings_id(), b.settings_id(), c.settings_id()}) == 3


def _clip(path, source, seconds=2, rate=25):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"{source}=size=320x180:rate={rate}",
            "-t",
            str(seconds),
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def _two_shot_clip(path, tmp):
    """2 s of testsrc then 2 s of mandelbrot, joined with a hard cut at frame 50."""
    a, b = tmp / "_a.mp4", tmp / "_b.mp4"
    _clip(a, "testsrc")
    _clip(b, "mandelbrot")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(a),
            "-i",
            str(b),
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    a.unlink()
    b.unlink()


def _rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def setup(tmp_path):
    media_dir, out_dir, cache = (
        tmp_path / "Footage Folder",
        tmp_path / "out",
        tmp_path / "cache",
    )
    media_dir.mkdir()
    _two_shot_clip(media_dir / "Two Shots.mp4", tmp_path)
    _clip(media_dir / "single.mov", "smptebars")
    return media_dir, out_dir, cache


def _run(media_dir, out_dir, cache, **kw):
    events = []
    report = ingest.ingest(
        media_dir, out_dir, cache, on_clip=lambda s, k, d: events.append((s, k)), **kw
    )
    return report, {k: s for s, k in events}


@needs_tools
def test_first_run_writes_three_tables(setup):
    media_dir, out_dir, cache = setup
    _, status = _run(media_dir, out_dir, cache)
    assert status == {"Two Shots.mp4": "new", "single.mov": "new"}
    clips = {r["path"]: r for r in _rows(out_dir / "clips.csv")}
    assert (
        clips["Two Shots.mp4"]["shots"] == "2" and clips["single.mov"]["shots"] == "1"
    )
    shot_rows = [
        r for r in _rows(out_dir / "shots.csv") if r["path"] == "Two Shots.mp4"
    ]
    assert [r["start_frame"] for r in shot_rows] == ["0", "50"]
    key_rows = _rows(out_dir / "keyframes.csv")
    assert len(key_rows) == 3
    assert all(
        (cache / r["keyframe"]).is_file() and (cache / r["thumb"]).is_file()
        for r in key_rows
    )


@needs_tools
def test_rerun_skips_and_rename_only_updates_path(setup):
    media_dir, out_dir, cache = setup
    _run(media_dir, out_dir, cache)
    keyframe = cache / _rows(out_dir / "keyframes.csv")[0]["keyframe"]
    before = keyframe.stat().st_mtime_ns

    _, status = _run(media_dir, out_dir, cache)
    assert set(status.values()) == {"unchanged"}

    (media_dir / "sub").mkdir()
    (media_dir / "single.mov").rename(media_dir / "sub" / "renamed.mov")
    _, status = _run(media_dir, out_dir, cache)
    assert status["sub/renamed.mov"] == "moved"
    assert keyframe.stat().st_mtime_ns == before  # nothing re-processed
    assert {r["path"] for r in _rows(out_dir / "clips.csv")} == {
        "Two Shots.mp4",
        "sub/renamed.mov",
    }


@needs_tools
def test_new_settings_or_force_reprocess(setup):
    media_dir, out_dir, cache = setup
    _run(media_dir, out_dir, cache)
    _, status = _run(
        media_dir, out_dir, cache, settings=ingest.IngestSettings(keyframe_every_s=1.0)
    )
    assert set(status.values()) == {"updated"}
    assert (
        len(_rows(out_dir / "keyframes.csv")) == 6
    )  # three 2 s shots x 2 keyframes each
    _, status = _run(
        media_dir,
        out_dir,
        cache,
        settings=ingest.IngestSettings(keyframe_every_s=1.0),
        force=True,
    )
    assert set(status.values()) == {"updated"}


@needs_tools
def test_duplicate_broken_and_missing(setup):
    media_dir, out_dir, cache = setup
    _run(media_dir, out_dir, cache)
    shutil.copy(media_dir / "single.mov", media_dir / "copy of single.mov")
    (media_dir / "broken.mp4").write_bytes(b"not a video")
    (media_dir / "Two Shots.mp4").unlink()

    report, status = _run(media_dir, out_dir, cache)
    duplicates = [k for k, s in status.items() if s == "duplicate"]
    assert len(duplicates) == 1
    assert status["broken.mp4"] == "error" and len(report.errors) == 1
    assert report.missing == ["Two Shots.mp4"]
    assert {r["path"] for r in _rows(out_dir / "clips.csv")} == {
        "single.mov"
    }  # tables list only what exists
