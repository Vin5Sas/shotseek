"""Estimates and time left, fingerprint reuse, quieter sync, and uninstall."""

import json

import pytest
from helpers import FakeEmbedder, write_ingest_tables
from typer.testing import CliRunner

from shotseek import cli, config, embed, ingest, library, media, progress
from shotseek.cli import app

runner = CliRunner()


# --- durations, remembered speeds, time left -------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (5, "under a minute"),
        (59, "under a minute"),
        (90, "about 2 min"),
        (59 * 60, "about 59 min"),
        (3600, "about 1 h"),
        (4800, "about 1 h 20 min"),
        (3 * 3600 + 7 * 60, "about 3 h 5 min"),
    ],
)
def test_duration(seconds, text):
    assert progress.duration(seconds) == text


def test_remembered_speed_is_smoothed_and_validated():
    assert progress.remembered("x") is None
    assert "no estimate yet" in progress.estimate("x", 100)
    progress.remember("x", units=100, seconds=10)  # 10 per second
    assert progress.remembered("x") == 10
    progress.remember("x", units=300, seconds=10)  # 30 now: halfway between
    assert progress.remembered("x") == 20
    progress.remember("x", units=5, seconds=0.2)  # too short to trust: ignored
    assert progress.remembered("x") == 20
    assert (
        progress.estimate("x", 1200) == "about 1 min (from this machine's recent speed)"
    )
    (config.CACHE_DIR / "speed.json").write_text('{"x": "fast"}')
    assert progress.remembered("x") is None  # odd content is ignored, never trusted


def test_tracker_time_left(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(progress.time, "perf_counter", lambda: now[0])
    t = progress.Tracker("job", total=100)
    now[0] = 10.0
    assert t.left() == "estimating..."  # no history, nothing done yet
    t.advance(25)  # 25 units in 10 s: 2.5 per second, 75 left = 30 s
    assert t.left() == "under a minute left"
    t.advance(75)
    assert t.left() == "done"


# --- fingerprints of unchanged files are reused ----------------------------------------------


def test_unchanged_files_are_not_read_again(tmp_path, monkeypatch):
    root = tmp_path / "clips"
    root.mkdir()
    (root / "a.mov").write_bytes(b"one")
    (root / "b.mov").write_bytes(b"two")
    reads = []

    def clip_id(path):
        reads.append(path.name)
        return path.read_bytes().hex().ljust(16, "0")[:16]

    def fake_process(path, root, cid, settings, cache_dir):
        return {
            "clip_id": cid,
            "path": media.media_key(path, root),
            "shots": [1],
            "keyframes": [],
            "settings_id": settings.settings_id(),
            "record_version": ingest.RECORD_VERSION,
        }

    monkeypatch.setattr(media, "clip_id", clip_id)
    monkeypatch.setattr(ingest, "process_clip", fake_process)
    monkeypatch.setattr(ingest, "write_tables", lambda out_dir, present=None: {})
    out = tmp_path / "out"
    planned = []
    first = ingest.ingest(root, out, tmp_path / "cache", on_plan=planned.append)
    assert first.fingerprinted == 2 and sorted(reads) == ["a.mov", "b.mov"]
    assert sorted(planned[0]) == [("a.mov", 3), ("b.mov", 3)]

    reads.clear()
    planned.clear()
    second = ingest.ingest(root, out, tmp_path / "cache", on_plan=planned.append)
    assert second.fingerprinted == 0 and reads == []  # size and time unchanged
    assert second.counts == {"unchanged": 2} and planned == [[]]

    (root / "b.mov").write_bytes(b"twox")  # new size: read again
    third = ingest.ingest(root, out, tmp_path / "cache")
    assert reads == ["b.mov"] and third.counts == {"unchanged": 1, "replaced": 1}

    reads.clear()
    ingest.ingest(root, out, tmp_path / "cache", force=True)
    assert sorted(reads) == ["a.mov", "b.mov"]  # --force reads everything


def test_bad_fingerprint_cache_is_ignored(tmp_path):
    (tmp_path / ingest.FINGERPRINTS_FILE).write_text(
        json.dumps(
            {
                "a.mov": [3, 5, "0123456789abcdef"],
                "b.mov": [3, 5, "../../etc/passwd"],
                "c.mov": ["3", 5, "0123456789abcdef"],
                "d.mov": [True, 5, "0123456789abcdef"],
            }
        )
    )
    assert ingest._load_fingerprints(tmp_path) == {"a.mov": [3, 5, "0123456789abcdef"]}
    (tmp_path / ingest.FINGERPRINTS_FILE).write_text("[1, 2]")
    assert ingest._load_fingerprints(tmp_path) == {}


# --- quieter index and sync -----------------------------------------------------------------


@pytest.fixture
def indexed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(tmp_path / "ingest" / "raw", {"a": [2], "b": [1]})
    return tmp_path


def test_index_shows_estimate_and_progress_then_stays_quiet(indexed):
    first = runner.invoke(app, ["index"])
    assert first.exit_code == 0, first.output
    assert "embedding: no estimate yet" in first.output
    assert "embedded 3/3 in" in first.output
    assert cli.index_cmd(collection="raw", quiet=True) is False  # nothing to do
    again = runner.invoke(app, ["index", "--quiet"])
    assert again.output.strip() == ""


def test_sync_summarises_variants_that_were_up_to_date(indexed, monkeypatch):
    runner.invoke(app, ["index"])
    monkeypatch.setattr(cli, "ingest_cmd", lambda **kw: None)
    result = runner.invoke(app, ["sync"])
    assert result.exit_code == 0, result.output
    assert "index 'raw' up to date: clip-b32+multicrop" in result.output
    assert "index ready" not in result.output


# --- uninstall -------------------------------------------------------------------------------


@pytest.fixture
def installed(tmp_path, monkeypatch):
    data = tmp_path / "data"
    paths = {
        "DATA_DIR": data,
        "CACHE_DIR": data / "cache",
        "INDEX_DIR": data / "index",
        "INGEST_DIR": data / "cache" / "ingest",
        "RAW_DIR": data / "raw",
        "LOCKS_DIR": data / "locks",
        "COLLECTIONS_FILE": data / "collections.toml",
        "SHOT_TESTS_DIR": data / "shot_tests",
        "TAGS": data / "tags.toml",
        "CONFIG_FILE": tmp_path / "shotseek.toml",
        "HF_HOME": data / "models",
    }
    for name, value in paths.items():
        monkeypatch.setattr(config, name, value)
    for folder in (
        "cache/keyframes/abc",
        "index/raw",
        "caption_jobs/raw",
        "locks",
        "shot_tests/synth",
        "shot_tests/real",
        "raw",
        "models/hub",
    ):
        (data / folder).mkdir(parents=True)
    (data / "cache" / "keyframes" / "abc" / "1.jpg").write_bytes(b"x" * 2000)
    (data / "raw" / "clip.mov").write_bytes(b"my footage")
    (data / "models" / "hub" / "w.safetensors").write_bytes(b"weights")
    (data / "shot_tests" / "real" / "film.mp4").write_bytes(b"downloaded")
    (data / "tags.toml").write_text("[x]")
    (tmp_path / "shotseek.toml").write_text("")
    (data / "demo_manifest.csv").write_text("committed file")
    return tmp_path


def test_uninstall_shows_then_removes_only_what_shotseek_made(installed):
    data = installed / "data"
    shown = runner.invoke(app, ["uninstall"])
    assert shown.exit_code == 0, shown.output
    assert "nothing deleted" in shown.output and (data / "cache").is_dir()
    assert "model weights" in shown.output and "your clips" in shown.output

    done = runner.invoke(app, ["uninstall", "--yes"])
    assert done.exit_code == 0, done.output
    for gone in (
        "cache",
        "index",
        "caption_jobs",
        "locks",
        "shot_tests/synth",
        "tags.toml",
    ):
        assert not (data / gone).exists(), gone
    assert not (installed / "shotseek.toml").exists()
    # never touched: clips, models, downloaded test films, committed project files
    assert (data / "raw" / "clip.mov").read_bytes() == b"my footage"
    assert (data / "models" / "hub" / "w.safetensors").is_file()
    assert (data / "shot_tests" / "real" / "film.mp4").is_file()
    assert (data / "demo_manifest.csv").is_file()
    assert "delete the project folder" in done.output
    again = runner.invoke(app, ["uninstall"])
    assert "nothing created by shotseek found" in again.output


def test_uninstall_keeps_anything_overlapping_clips_or_models(installed, monkeypatch):
    data = installed / "data"
    clips = data / "cache" / "my_clips"
    clips.mkdir(parents=True)
    (clips / "keep.mov").write_bytes(b"precious")
    # a registry edited by hand to point inside the cache (add itself refuses this)
    config.COLLECTIONS_FILE.write_text(
        f'[collections.mine]\npath = "{clips.as_posix()}"\n', encoding="utf-8"
    )
    assert library.load() == {"mine": clips}
    result = runner.invoke(app, ["uninstall", "--yes"])
    assert "overlaps your clips or models" in result.output
    assert (clips / "keep.mov").read_bytes() == b"precious"


def test_uninstall_removes_a_link_not_its_target(installed, tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "important.txt").write_text("keep me")
    config_link = installed / "shotseek.toml"
    config_link.unlink()
    try:
        config_link.symlink_to(target)
    except OSError:
        pytest.skip("cannot create symbolic links here")
    runner.invoke(app, ["uninstall", "--yes"])
    assert not config_link.is_symlink() and (target / "important.txt").is_file()


def test_uninstall_names_shotseek_environment_variables(installed, monkeypatch):
    monkeypatch.setenv("SHOTSEEK_MODEL", "clip-l14")
    result = runner.invoke(app, ["uninstall"])
    assert "SHOTSEEK_MODEL" in result.output


def test_uninstall_lists_each_kept_folder_once(installed):
    library.add("raw", config.RAW_DIR)  # the default folder, also registered
    result = runner.invoke(app, ["uninstall"])
    assert result.output.count(str(config.RAW_DIR)) == 1
    assert "your clips (default folder); collection 'raw'" in result.output
