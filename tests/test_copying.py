"""Clips still being copied into a collection are skipped, never half-indexed."""

import os
import time

import pytest
from typer.testing import CliRunner

from shotseek import ingest, media, probe
from shotseek.cli import app


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Ingest without real video: the clip ID is the content, processing is instant."""
    root = tmp_path / "clips"
    root.mkdir()
    monkeypatch.setattr(
        media, "clip_id", lambda p: p.read_bytes().hex()[:16].ljust(16, "0")
    )
    calls = []

    def process(path, root, cid, settings, cache_dir):
        calls.append(path.name)
        return {
            "clip_id": cid,
            "path": media.media_key(path, root),
            "shots": [1],
            "keyframes": [],
            "settings_id": settings.settings_id(),
            "record_version": ingest.RECORD_VERSION,
        }

    monkeypatch.setattr(ingest, "process_clip", process)
    monkeypatch.setattr(ingest, "write_tables", lambda out_dir, present=None: {})
    return root, tmp_path / "out", tmp_path / "cache", calls


def _age(path, seconds):
    t = time.time() - seconds
    os.utime(path, (t, t))


def test_a_file_written_seconds_ago_waits_for_the_next_sync(fake):
    root, out, cache, calls = fake
    clip = root / "a.mov"
    clip.write_bytes(b"part")
    report = ingest.ingest(root, out, cache, settle_s=60)
    assert report.counts == {"copying": 1}
    assert report.copying == ["a.mov"] and report.errors == []
    assert calls == []  # not even fingerprinted or decoded
    assert not list((out / "records").glob("*.json"))

    _age(clip, 120)  # the copy finished a while ago
    report = ingest.ingest(root, out, cache, settle_s=60)
    assert report.counts == {"new": 1}


def test_a_file_that_changes_while_processed_is_not_kept(fake, monkeypatch):
    root, out, cache, _ = fake
    clip = root / "a.mov"
    clip.write_bytes(b"part")
    _age(clip, 120)  # looks settled (copy tools that keep the old date), but is not
    real = ingest.process_clip

    def grows(path, *args):
        record = real(path, *args)
        with open(path, "ab") as f:
            f.write(b"more")
        return record

    monkeypatch.setattr(ingest, "process_clip", grows)
    report = ingest.ingest(root, out, cache)
    assert report.counts == {"copying": 1}
    assert not list((out / "records").glob("*.json"))
    assert "a.mov" not in (out / ingest.FINGERPRINTS_FILE).read_text()

    monkeypatch.setattr(ingest, "process_clip", real)
    assert ingest.ingest(root, out, cache).counts == {"new": 1}


def test_a_half_written_file_that_fails_to_decode_is_not_an_error(fake, monkeypatch):
    root, out, cache, _ = fake
    clip = root / "a.mov"
    clip.write_bytes(b"part")
    _age(clip, 120)

    def broken(path, *args):
        with open(path, "ab") as f:
            f.write(b"more")
        raise probe.ProbeError("moov atom not found")

    monkeypatch.setattr(ingest, "process_clip", broken)
    report = ingest.ingest(root, out, cache)
    assert report.counts == {"copying": 1} and report.errors == []


def test_a_broken_file_that_is_not_changing_is_still_an_error(fake, monkeypatch):
    root, out, cache, _ = fake
    (root / "a.mov").write_bytes(b"junk")

    def broken(path, *args):
        raise probe.ProbeError("not a video")

    monkeypatch.setattr(ingest, "process_clip", broken)
    report = ingest.ingest(root, out, cache)
    assert report.counts == {"error": 1} and report.copying == []


def test_the_old_version_stays_while_a_new_copy_overwrites_it(fake):
    root, out, cache, _ = fake
    clip = root / "a.mov"
    clip.write_bytes(b"first")
    _age(clip, 120)
    ingest.ingest(root, out, cache, settle_s=60)
    clip.write_bytes(b"second, still arriving")  # modified just now
    report = ingest.ingest(root, out, cache, settle_s=60)
    assert report.counts == {"copying": 1}
    assert report.missing == []  # the first version is kept and stays searchable


def test_the_cli_says_what_to_do(tmp_path, monkeypatch, fake):
    root, *_ = fake
    (root / "a.mov").write_bytes(b"part")
    monkeypatch.setattr(ingest, "SETTLE_S", 60.0)
    result = CliRunner().invoke(app, ["ingest", "--media", str(root)])
    assert result.exit_code == 0, result.output
    assert "copying" in result.output
    assert "still being copied" in result.output
