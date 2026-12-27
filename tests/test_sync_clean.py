"""sync (incl. the replaced status and locks) and clean."""

import csv
import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from helpers import FakeEmbedder, write_ingest_tables
from typer.testing import CliRunner

from shotseek import cli, config, embed, ingest, library, locks, media, store
from shotseek.cli import app

runner = CliRunner()


# --- locks -----------------------------------------------------------------------------------


def test_lock_is_reentrant_and_blocks_other_processes(tmp_path):
    with locks.collection_lock("raw"):
        with locks.collection_lock("raw"):  # nested in the same process: fine
            pass
        script = textwrap.dedent(f"""
            import os, sys
            from shotseek import locks
            fd = os.open({str(config.LOCKS_DIR / "raw.lock")!r}, os.O_RDWR)
            sys.exit(0 if locks._try_lock(fd) else 3)
        """)
        other = subprocess.run([sys.executable, "-c", script], check=False)
        assert other.returncode == 3  # another process cannot take it
    after = subprocess.run([sys.executable, "-c", script], check=False)
    assert after.returncode == 0  # released when the block ends


def test_locked_collection_refuses_with_a_clear_message(monkeypatch):
    def held(name):
        raise locks.LockedError(f"another shotseek process is updating '{name}'")

    monkeypatch.setattr(locks, "collection_lock", held)
    result = runner.invoke(app, ["index", "--collection", "raw"])
    assert result.exit_code == 1


# --- replaced status -------------------------------------------------------------------------


def test_same_path_new_content_is_replaced(tmp_path, monkeypatch):
    root = tmp_path / "clips"
    root.mkdir()
    clip = root / "a.mov"
    clip.write_bytes(b"first")
    monkeypatch.setattr(media, "clip_id", lambda p: p.read_bytes().hex()[:16])

    def fake_process(path, root, cid, settings, cache_dir):
        return {
            "clip_id": cid,
            "path": media.media_key(path, root),
            "shots": [1],
            "keyframes": [1],
            "settings_id": settings.settings_id(),
            "record_version": ingest.RECORD_VERSION,
        }

    monkeypatch.setattr(ingest, "process_clip", fake_process)
    monkeypatch.setattr(ingest, "write_tables", lambda out_dir, present=None: {})
    out = tmp_path / "out"
    first = ingest.ingest(root, out, tmp_path / "cache")
    assert first.counts == {"new": 1}
    clip.write_bytes(b"second")
    second = ingest.ingest(root, out, tmp_path / "cache")
    assert second.counts == {"replaced": 1}
    assert second.missing == []  # the old record is not reported as missing


# --- sync ------------------------------------------------------------------------------------


def test_ingest_options_are_remembered_and_checked(tmp_path):
    cli._save_ingest_options(tmp_path, {"threshold": 2.5, "keyframe_size": 360})
    assert cli._load_ingest_options(tmp_path) == {
        "threshold": 2.5,
        "keyframe_size": 360,
    }
    (tmp_path / cli.INGEST_OPTIONS_FILE).write_text(
        json.dumps(
            {"threshold": "rm -rf", "jpeg_quality": True, "evil": 1, "every": 5.0}
        )
    )
    assert cli._load_ingest_options(tmp_path) == {"every": 5.0}  # wrong types dropped
    (tmp_path / cli.INGEST_OPTIONS_FILE).write_text("not json")
    assert cli._load_ingest_options(tmp_path) == {}


@pytest.fixture
def calls(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    seen = []
    monkeypatch.setattr(cli, "ingest_cmd", lambda **kw: seen.append(("ingest", kw)))
    monkeypatch.setattr(cli, "index_cmd", lambda **kw: seen.append(("index", kw)))
    return seen


def test_sync_ingests_then_indexes_with_saved_options(calls, tmp_path):
    cli._save_ingest_options(tmp_path / "ingest" / "raw", {"keyframe_size": 360})
    result = runner.invoke(app, ["sync"])
    assert result.exit_code == 0, result.output
    assert calls[0] == ("ingest", {"collection": "raw", "keyframe_size": 360})
    assert calls[1][0] == "index"
    assert calls[1][1]["model"] == embed.DEFAULT_MODEL  # first time: the default model


def test_sync_needs_a_known_folder(calls):
    result = runner.invoke(app, ["sync", "--collection", "elsewhere"])
    assert result.exit_code == 1 and calls == []
    none = runner.invoke(app, ["sync", "--all"])
    assert none.exit_code == 1  # nothing registered


def test_sync_keeps_every_indexed_variant(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(tmp_path / "ingest" / "raw", {"a": [1]})
    runner.invoke(app, ["index", "--model", "clip-l14", "--crop", "center"])
    seen = []
    monkeypatch.setattr(cli, "ingest_cmd", lambda **kw: None)
    real_index = cli.index_cmd
    monkeypatch.setattr(
        cli, "index_cmd", lambda **kw: (seen.append(kw), real_index(**kw))
    )
    assert runner.invoke(app, ["sync"]).exit_code == 0
    assert [(k["model"], k["crop"]) for k in seen] == [("clip-l14", "center")]


def test_sync_model_chooses_the_first_index(calls):
    result = runner.invoke(app, ["sync", "--model", "clip-l14", "--crop", "center"])
    assert result.exit_code == 0, result.output
    index = [kw for kind, kw in calls if kind == "index"]
    assert [(k["model"], k["crop"]) for k in index] == [("clip-l14", "center")]


def test_sync_model_adds_a_model_and_keeps_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(tmp_path / "ingest" / "raw", {"a": [1]})
    runner.invoke(app, ["index", "--model", "clip-b32", "--crop", "center"])
    seen = []
    monkeypatch.setattr(cli, "ingest_cmd", lambda **kw: None)
    real_index = cli.index_cmd
    monkeypatch.setattr(
        cli, "index_cmd", lambda **kw: (seen.append(kw), real_index(**kw))
    )
    args = ["sync", "--model", "clip-l14"]  # crop: the default (multicrop)
    assert runner.invoke(app, args).exit_code == 0
    assert [(k["model"], k["crop"]) for k in seen] == [
        ("clip-b32", "center"),
        ("clip-l14", embed.DEFAULT_CROP),
    ]
    seen.clear()  # asking again for one it now has adds nothing
    assert runner.invoke(app, args).exit_code == 0
    assert len(seen) == 2


def test_sync_refuses_an_unknown_model(calls):
    result = runner.invoke(app, ["sync", "--model", "clip-xyz"])
    assert result.exit_code == 2 and calls == []


def test_signature_notices_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    (tmp_path / "raw").mkdir()
    clip = tmp_path / "raw" / "a.mov"
    clip.write_bytes(b"1")
    before = cli._signature("raw")
    assert before == cli._signature("raw")
    clip.write_bytes(b"12")
    assert cli._signature("raw") != before


# --- clean -----------------------------------------------------------------------------------


@pytest.fixture
def cache(tmp_path, monkeypatch):
    data = tmp_path / "data"
    for name, value in (
        ("DATA_DIR", data),
        ("INGEST_DIR", data / "cache" / "ingest"),
        ("INDEX_DIR", data / "index"),
        ("KEYFRAMES_DIR", data / "cache" / "keyframes"),
        ("THUMBS_DIR", data / "cache" / "thumbs"),
        ("LOCKS_DIR", data / "locks"),
    ):
        monkeypatch.setattr(config, name, value)

    def collection(name, present, gone):
        out = config.INGEST_DIR / name
        (out / "records").mkdir(parents=True)
        for cid in present + gone:
            (out / "records" / f"{cid}.json").write_text("{}")
            for folder in (config.KEYFRAMES_DIR, config.THUMBS_DIR):
                (folder / cid).mkdir(parents=True, exist_ok=True)
                (folder / cid / "001_01.jpg").write_bytes(b"x" * 100)
        with open(out / "clips.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["clip_id", "path"])
            w.writerows([cid, f"{cid}.mov"] for cid in present)

    return collection


def test_clean_shows_then_deletes_only_unused_data(cache):
    cache("raw", present=["a", "b", "c"], gone=["d"])
    cache("other", present=["d2"], gone=[])
    shown = runner.invoke(app, ["clean"])
    assert shown.exit_code == 0, shown.output
    assert "records of clips no longer in it: 1 item(s)" in shown.output
    assert "keyframes of clips no collection uses: 1 item(s)" in shown.output
    assert "nothing deleted" in shown.output
    assert (config.KEYFRAMES_DIR / "d").is_dir()  # a dry run deletes nothing

    done = runner.invoke(app, ["clean", "--yes"])
    assert done.exit_code == 0 and "freed about" in done.output, done.output
    assert not (config.KEYFRAMES_DIR / "d").exists()
    assert not (config.INGEST_DIR / "raw" / "records" / "d.json").exists()
    for cid in ("a", "b", "c", "d2"):
        assert (config.KEYFRAMES_DIR / cid).is_dir() and (
            config.THUMBS_DIR / cid
        ).is_dir()
    assert "nothing to clean" in runner.invoke(app, ["clean"]).output


def test_keyframes_shared_with_another_collection_are_kept(cache):
    cache("raw", present=["a"], gone=["shared"])
    cache("other", present=["shared"], gone=[])
    runner.invoke(app, ["clean", "--yes"])
    assert (config.KEYFRAMES_DIR / "shared").is_dir()  # still used by 'other'


def test_clean_skips_when_most_clips_look_gone(cache):
    cache("raw", present=["a"], gone=["b", "c"])
    shown = runner.invoke(app, ["clean", "--yes"])
    assert "look gone" in shown.output
    assert (config.KEYFRAMES_DIR / "b").is_dir()
    runner.invoke(app, ["clean", "--yes", "--force"])
    assert not (config.KEYFRAMES_DIR / "b").exists()


def test_clean_skips_a_collection_whose_folder_is_missing(cache, tmp_path):
    folder = tmp_path / "drive"
    folder.mkdir()
    library.add("ext", folder)
    cache("ext", present=["a"], gone=["b"])
    folder.rmdir()  # the drive is disconnected
    shown = runner.invoke(app, ["clean", "--yes"])
    assert "not found (drive not connected?)" in shown.output
    assert (config.KEYFRAMES_DIR / "b").is_dir()


def test_purge_needs_the_collection_removed_first(cache, tmp_path):
    folder = tmp_path / "clips"
    folder.mkdir()
    library.add("old", folder)
    cache("old", present=["a"], gone=[])
    assert runner.invoke(app, ["clean", "--purge", "old"]).exit_code == 1
    library.remove("old")
    assert runner.invoke(app, ["clean", "--purge", "old", "--yes"]).exit_code == 0
    assert not (config.INGEST_DIR / "old").exists()
    assert not (config.KEYFRAMES_DIR / "a").exists()  # no longer used by anyone
    assert runner.invoke(app, ["clean", "--purge", "../x"]).exit_code == 1
    assert runner.invoke(app, ["clean", "--purge", "nothing"]).exit_code == 1


def test_nothing_is_deleted_if_any_path_is_outside_the_data_folder(
    cache, tmp_path, monkeypatch
):
    cache("raw", present=["a"], gone=["b"])
    outside = tmp_path / "elsewhere" / "keyframes"
    (outside / "zzz").mkdir(parents=True)  # sorts after everything inside data/
    monkeypatch.setattr(config, "THUMBS_DIR", outside)
    result = runner.invoke(app, ["clean", "--yes"])
    assert result.exit_code == 1
    assert (outside / "zzz").is_dir()
    assert (
        config.KEYFRAMES_DIR / "b"
    ).is_dir()  # inside, but also kept: all or nothing
    assert (config.INGEST_DIR / "raw" / "records" / "b.json").is_file()


def test_never_deletes_outside_the_data_folder(cache, tmp_path):
    assert cli._inside_data(config.DATA_DIR / "cache" / "x")
    assert not cli._inside_data(config.DATA_DIR)
    assert not cli._inside_data(tmp_path / "elsewhere")
    assert not cli._inside_data(config.DATA_DIR / ".." / "elsewhere")


def test_clean_variant_and_stale_matrices(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(tmp_path / "ingest" / "raw", {"a": [2]})
    runner.invoke(app, ["index"])
    runner.invoke(app, ["index", "--crop", "center"])
    index_dir = tmp_path / "index" / "raw"
    stale = index_dir / "clip-b32.g00000000.f32.npy"
    np.save(stale, np.zeros(1))
    shown = runner.invoke(
        app, ["clean", "--variant", "clip-b32", "--collection", "raw"]
    )
    assert "old search-matrix files: 1 item(s)" in shown.output, shown.output
    assert "variant clip-b32: 2 vectors" in shown.output
    assert runner.invoke(app, ["clean", "--variant", "clip-b32"]).exit_code == 1
    done = runner.invoke(
        app, ["clean", "--variant", "clip-b32", "--collection", "raw", "--yes"]
    )
    assert done.exit_code == 0, done.output
    conn = store.connect(index_dir / store.DB_NAME)
    assert store.indexed_models(conn) == ["clip-b32+multicrop"]
    assert not stale.exists() and not list(index_dir.glob("clip-b32.g*"))
    assert (
        runner.invoke(app, ["search", "x"]).exit_code == 0
    )  # the other one still works


def test_watch_syncs_again_only_after_a_change(calls, tmp_path, monkeypatch):
    (tmp_path / "raw").mkdir()
    clip = tmp_path / "raw" / "a.mov"
    clip.write_bytes(b"1")
    naps = iter([None, "change", None, "stop"])

    def sleep(_seconds):
        step = next(naps)
        if step == "change":
            clip.write_bytes(b"12")
        if step == "stop":
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", sleep)
    result = runner.invoke(app, ["sync", "--watch", "5"])
    assert result.exit_code == 0, result.output
    assert "stop: Ctrl+C here" in result.output and "kill " in result.output
    assert "stopped watching" in result.output
    assert result.output.count("changes in 'raw'") == 1
    assert [c[0] for c in calls].count("ingest") == 2  # the first sync + one change
