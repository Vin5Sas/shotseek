"""Rules behind the Search tab and the engine parts it uses (no Qt needed)."""

import json

import pytest
from helpers import build_library

from shotseek import config, ingest, library, media, store
from shotseek.ui import calibrate, searchtext
from shotseek.ui.service import Service

# --- what the search bar turns into chips ----------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "describe", "excluded"),
    [
        ("a bonfire -smoke", "a bonfire", ["smoke"]),
        ('forest -"lens flare" night', "forest night", ["lens flare"]),
        ("beach not: people", "beach", ["people"]),
        ('beach not: "lens flare" sunset', "beach sunset", ["lens flare"]),
        ("Not: boat sea", "sea", ["boat"]),
        ("x-ray of a hand", "x-ray of a hand", []),
        ("merry-go-round at night", "merry-go-round at night", []),
        ("notable people", "notable people", []),
        ("a cannot: thing", "a cannot: thing", []),
        ("-smoke", "", ["smoke"]),
    ],
)
def test_chips_follow_the_cli_rules(typed, describe, excluded):
    assert searchtext.split_query(typed) == (describe, excluded)


def test_weaker_matches_start_after_a_clear_drop():
    assert searchtext.weaker_start([0.35, 0.34, 0.20, 0.19], gap=0.06) == 2
    assert searchtext.weaker_start([0.35, 0.20], gap=0.06) == 1
    assert searchtext.weaker_start([0.35, 0.33, 0.31], gap=0.06) is None
    assert searchtext.weaker_start([0.35], gap=0.06) is None
    assert searchtext.weaker_start([0.35, 0.1], gap=None) is None


def test_show_in_finder_commands_never_use_a_shell(tmp_path):
    clip = tmp_path / "it's a clip; rm -rf.mp4"
    assert searchtext.reveal_command(clip, "darwin") == ["open", "-R", str(clip)]
    assert searchtext.reveal_command(clip, "win32") == ["explorer", f"/select,{clip}"]
    assert searchtext.reveal_command(clip, "linux") is None
    assert searchtext.copy_text(clip, "00:00:01:00", "00:00:02:00").endswith(
        "00:00:01:00 - 00:00:02:00"
    )


def test_copy_path_uses_the_full_path_or_the_collection_path(tmp_path):
    from types import SimpleNamespace

    clip = tmp_path / "a.mp4"
    assert searchtext.path_text(
        SimpleNamespace(file=clip, collection="raw", clip_path="a.mp4")
    ) == str(clip)
    assert (
        searchtext.path_text(
            SimpleNamespace(file=None, collection="raw", clip_path="a.mp4")
        )
        == "raw/a.mp4"
    )


# --- calibration (demo manifest only) --------------------------------------------------------


def test_calibration_table_and_suggestion():
    rows = [(0.35, 0.35, [0.20, 0.19]), (0.30, 0.27, [0.29, 0.10]), (0.40, None, [0.3])]
    table = {g: (k, m) for g, k, m in calibrate.table(rows)}
    # 0.02: q2's right answer (0.27) is below 0.30 - 0.02; 4 of 5 wrong scores fall below
    assert table[0.02] == (0.5, pytest.approx(4 / 5))
    assert table[0.05][0] == 1.0
    assert calibrate.suggest(calibrate.table(rows)) == 0.03


def test_calibration_runs_on_the_demo_manifest(tmp_path, monkeypatch, capsys):
    build_library(tmp_path, monkeypatch)
    assert calibrate.main(["--collection", "raw"]) == 0
    out = capsys.readouterr().out
    assert "demo manifest: 1 queries" in out and "suggested gap" in out


# --- duplicates, shot details, tags ----------------------------------------------------------


def test_ingest_saves_duplicates_for_also_at(tmp_path, monkeypatch):
    root = tmp_path / "clips"
    (root / "backup").mkdir(parents=True)
    (root / "a.mov").write_bytes(b"same")
    (root / "backup" / "a_copy.mov").write_bytes(b"same")
    (root / "b.mov").write_bytes(b"other")
    monkeypatch.setattr(
        media, "clip_id", lambda p: p.read_bytes().hex().ljust(16, "0")[:16]
    )

    def process(path, root, cid, settings, cache_dir):
        return {
            "clip_id": cid,
            "path": media.media_key(path, root),
            "shots": [],
            "keyframes": [],
            "settings_id": settings.settings_id(),
            "record_version": ingest.RECORD_VERSION,
        }

    monkeypatch.setattr(ingest, "process_clip", process)
    monkeypatch.setattr(ingest, "write_tables", lambda out_dir, present=None: {})
    out = tmp_path / "out"
    ingest.ingest(root, out, tmp_path / "cache")
    saved = json.loads((out / ingest.DUPLICATES_FILE).read_text())
    assert saved == {b"same".hex().ljust(16, "0")[:16]: ["backup/a_copy.mov"]}


def test_damaged_duplicates_file_is_ignored(tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    file = config.INGEST_DIR / "raw" / ingest.DUPLICATES_FILE
    for content in ("not json", "[1]", '{"forest": "x", "beach": [1, "ok.mp4"]}'):
        file.write_text(content, encoding="utf-8")
        assert Service().duplicates("raw") in ({}, {"beach": ("ok.mp4",)})


def test_shot_details(tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    folder = tmp_path / "clips"
    folder.mkdir()
    library.add("raw", folder)
    (config.INGEST_DIR / "raw" / ingest.DUPLICATES_FILE).write_text(
        '{"forest": ["backup/forest.mp4"]}', encoding="utf-8"
    )
    info = Service().shot("raw", "forest", 2, "clip-b32+multicrop")
    assert (info.clip_path, info.shot_index, info.shot_count) == ("forest.mp4", 2, 2)
    assert [s[0] for s in info.shots] == [1, 2]
    assert len(info.keyframes) == len(info.thumbs) == 1
    assert info.caption == "Tall trees in a dark forest."
    assert info.tag_source == "captions qwen"  # the only caption set is the default
    assert ("content", "tree") in info.tags
    assert info.also_at == ("backup/forest.mp4",)
    assert info.file == folder / "forest.mp4"
    clip = Service().shot("raw", "forest", 2, "clip-b32+multicrop", tag_source="clip")
    assert clip.tag_source.startswith("CLIP") and clip.caption is not None
    assert Service().shot("raw", "nope", 1) is None
    assert Service().shot("nowhere", "forest", 1) is None


def test_tag_sources_and_groups(tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    service = Service()
    assert service.tag_sources(["raw"]) == ["clip", "qwen"]
    assert service.tag_sources(["stock"]) == ["clip"]
    assert service.default_tag_source(["raw"]) == "qwen"
    assert service.default_tag_source(["stock"]) == "clip"
    caption_groups = dict(service.tag_groups("qwen"))
    assert "night" in caption_groups["time"]
    clip_groups = dict(service.tag_groups("clip"))
    assert clip_groups  # the default vocabulary has groups


def test_new_store_queries(tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    conn = store.connect(config.INDEX_DIR / "raw" / store.DB_NAME)
    try:
        assert store.clip_row(conn, "city")["path"] == "city.mp4"
        assert [r["shot_index"] for r in store.clip_shots(conn, "city")] == [1, 2]
        assert len(store.shot_keyframes(conn, "city", 1)) == 2
        assert store.shot_caption(conn, "qwen", "city", 1) == "A city street with cars."
        assert store.shot_caption(conn, "nope", "city", 1) is None
    finally:
        conn.close()
