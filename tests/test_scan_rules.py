"""Collection rules (include/exclude, .shotseekignore), folder scanning and permissions."""

import os
import sys

import pytest
from typer.testing import CliRunner

from shotseek import config, library, scan
from shotseek.cli import app

runner = CliRunner()

SHOTS = ("sh010", "sh020", "sh030")


@pytest.fixture
def show(tmp_path):
    """A small studio-style tree: SEQ010/<shot>/{plates,proxies,renders}/..."""
    root = tmp_path / "show"
    for sh in SHOTS:
        for sub, names in (
            ("plates", [f"{sh}_bg.mov"]),
            ("proxies", [f"{sh}_bg_proxy.mov"]),
            ("renders", [f"{sh}_v001.mov", f"{sh}_v002.mov"]),
        ):
            folder = root / "SEQ010" / sh / sub
            folder.mkdir(parents=True)
            for name in names:
                (folder / name).write_bytes(b"")
    (root / "SEQ010" / "ref.MP4").write_bytes(b"")
    (root / "SEQ010" / "notes.txt").write_text("not a video")
    (root / ".cache").mkdir()
    (root / ".cache" / "hidden.mov").write_bytes(b"")
    return root


def kept(result):
    return sorted(p.relative_to(result.root).as_posix() for p in result.videos)


@pytest.mark.parametrize(
    ("pattern", "path", "is_dir", "expected"),
    [
        ("proxies", "SEQ010/sh010/proxies", True, True),  # no '/': any depth
        ("proxies", "proxies", True, True),
        ("*_proxy.*", "a/b/x_proxy.mov", False, True),
        ("*_proxy.*", "a/b/x_proxy", False, False),
        ("SEQ010/sh040", "SEQ010/sh040", True, True),  # with '/': anchored
        ("SEQ010/sh040", "X/SEQ010/sh040", True, False),
        ("**/plates/**", "SEQ010/sh010/plates/a.mov", False, True),
        ("**/plates/**", "plates/a.mov", False, True),
        ("**/plates/**", "SEQ010/old_plates/a.mov", False, False),
        ("renders/", "SEQ010/renders", True, True),  # trailing '/': folders only
        ("renders/", "SEQ010/renders", False, False),
        ("sh0?0", "SEQ010/sh010", True, True),
        ("sh0?0", "SEQ010/sh0100", True, False),
        ("*", "a/b", True, True),
        ("a*/b", "abc/b", True, True),
        ("a*/b", "a/x/b", True, False),  # '*' stays within one folder name
        ("[x]", "[x]", True, True),  # regex characters are literal
        ("[x]", "x", True, False),
    ],
)
def test_pattern_matching(pattern, path, is_dir, expected):
    assert scan.compile_rule(pattern, "exclude").matches(path, is_dir) is expected


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("", "empty"),
        ("a/../b", "'..'"),
        ("!keep", "not supported"),
        ("a\x00b", "control"),
        ("x" * 301, "longer"),
    ],
)
def test_bad_patterns(raw, message):
    with pytest.raises(scan.RuleError, match=message):
        scan.normalize(raw)


def test_absolute_paths_become_relative(tmp_path):
    inside = tmp_path / "SEQ010" / "sh040"
    assert scan.normalize(str(inside), tmp_path) == "SEQ010/sh040"
    assert scan.normalize("SEQ010\\sh040") == "SEQ010/sh040"  # Windows separators
    with pytest.raises(scan.RuleError, match="not inside"):
        scan.normalize(str(tmp_path.parent / "elsewhere"), tmp_path)
    with pytest.raises(scan.RuleError, match="whole collection"):
        scan.normalize(str(tmp_path), tmp_path)


def test_scan_without_rules_keeps_every_visible_video(show):
    result = scan.scan(show)
    assert (
        len(result.videos) == 13
    )  # 3 shots x 4 + ref.MP4 (case-insensitive extension)
    assert not any(".cache" in str(p) for p in result.videos)  # hidden folders skipped
    assert result.unreadable == [] and not result.excluded


def test_exclude_include_and_counts(show):
    result = scan.scan(show, exclude=["**/proxies/**", "SEQ010/sh030"])
    assert result.excluded == {"exclude: **/proxies/**": 3, "exclude: SEQ010/sh030": 3}
    assert "SEQ010/sh010/proxies/sh010_bg_proxy.mov" in result.excluded_keys
    assert len(result.videos) == 7 and result.total == 13

    only = scan.scan(show, include=["**/plates/**"], exclude=["SEQ010/sh020"])
    assert kept(only) == [
        "SEQ010/sh010/plates/sh010_bg.mov",
        "SEQ010/sh030/plates/sh030_bg.mov",
    ]
    assert only.excluded["not matched by any include rule"] == 10
    assert only.excluded["exclude: SEQ010/sh020"] == 1


def test_grouped_summary_starts_where_the_tree_branches(show):
    groups = dict(scan.scan(show).grouped())
    assert groups == {
        "SEQ010/": 1,
        "SEQ010/sh010/": 4,
        "SEQ010/sh020/": 4,
        "SEQ010/sh030/": 4,
    }


def test_user_ignore_file_is_read_never_written(show):
    ignore = show / scan.IGNORE_FILE
    ignore.write_text("# comment\n\n*_v001.*\n!oops\n", encoding="utf-8")
    before = ignore.read_bytes()
    result = scan.scan(show)
    assert result.excluded == {".shotseekignore: *_v001.*": 3}
    assert result.problems and "not supported" in result.problems[0]
    assert ignore.read_bytes() == before
    assert scan.scan(show, use_ignore_file=False).excluded == {}


def test_unreadable_folders_are_reported(show, monkeypatch):
    real_walk = os.walk

    def walk(top, onerror=None, followlinks=False):
        err = PermissionError(13, "Permission denied")
        err.filename = str(show / "SEQ010" / "sh020")
        onerror(err)
        yield from real_walk(top, onerror=onerror, followlinks=followlinks)

    monkeypatch.setattr(scan.os, "walk", walk)
    result = scan.scan(show)
    assert result.unreadable == [("SEQ010/sh020", "Permission denied")]


@pytest.mark.skipif(
    sys.platform.startswith("win") or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and a non-root user",
)
def test_real_permission_denied_folder(show):
    locked = show / "SEQ010" / "sh020"
    locked.chmod(0)
    try:
        result = scan.scan(show)
        assert ("SEQ010/sh020", "Permission denied") in result.unreadable
        assert not any("sh020" in str(p) for p in result.videos)
    finally:
        locked.chmod(0o755)


def test_add_refuses_a_folder_it_cannot_open(show, monkeypatch):
    def refuse(path):
        raise PermissionError(1, "Operation not permitted", str(path))

    monkeypatch.setattr(library.os, "scandir", refuse)
    with pytest.raises(
        library.LibraryError, match="cannot open .*Operation not permitted"
    ):
        library.add("show", show)
    assert library.load() == {}


def test_rules_are_stored_per_collection(show):
    library.add("show", show)
    entry = library.change_rules(
        "show", "exclude", ["**/proxies/**", str(show / "SEQ010" / "sh030")]
    )
    assert entry.exclude == ("**/proxies/**", "SEQ010/sh030")
    library.change_rules("show", "exclude", ["**/proxies/**"])  # no duplicates
    library.change_rules("show", "include", ["**/plates/**"])
    assert library.rules_for("show") == (
        ("**/plates/**",),
        ("**/proxies/**", "SEQ010/sh030"),
    )
    library.change_rules("show", "include", ["**/plates/**"], drop=True)
    assert library.rules_for("show")[0] == ()
    with pytest.raises(library.LibraryError, match="has no exclude rule"):
        library.change_rules("show", "exclude", ["nope"], drop=True)
    with pytest.raises(library.LibraryError, match="'..'"):
        library.change_rules("show", "exclude", ["../x"])
    assert library.rules_for("unknown") == ((), ())


def test_registry_rejects_bad_rules_written_by_hand(show):
    config.COLLECTIONS_FILE.write_text(
        f'[collections.show]\npath = "{show.as_posix()}"\nexclude = ["../etc"]\n',
        encoding="utf-8",
    )
    with pytest.raises(library.LibraryError, match="show.exclude"):
        library.load_entries()


def test_collection_commands_and_ingest_dry_run(show, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    added = runner.invoke(app, ["collections", "add", "show", str(show)])
    assert added.exit_code == 0, added.output
    assert "13 clip(s) to use" in added.output and "SEQ010/sh010/ 4" in added.output

    out = runner.invoke(app, ["collections", "exclude", "show", "**/proxies/**"])
    assert out.exit_code == 0 and "3 excluded by rules" in out.output, out.output
    assert runner.invoke(app, ["collections", "exclude", "show", "../x"]).exit_code == 1

    dry = runner.invoke(app, ["ingest", "--collection", "show", "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "10 clip(s) to use, 3 excluded" in dry.output and "dry run" in dry.output
    assert not (tmp_path / "ingest" / "show").exists()  # nothing processed

    rules = runner.invoke(app, ["collections", "rules", "show"])
    assert "exclude: **/proxies/**" in rules.output
    undone = runner.invoke(
        app, ["collections", "exclude", "show", "**/proxies/**", "--remove"]
    )
    assert "exclude: (nothing)" in undone.output


def test_ingest_reports_previously_ingested_clips_as_excluded(tmp_path, monkeypatch):
    from shotseek import ingest

    records = tmp_path / "out" / "records"
    records.mkdir(parents=True)
    (records / "abc.json").write_text(
        '{"path": "SEQ010/a_proxy.mov", "clip_id": "abc"}'
    )
    (records / "def.json").write_text('{"path": "gone.mov", "clip_id": "def"}')
    monkeypatch.setattr(ingest, "write_tables", lambda out_dir, present=None: {})
    report = ingest.ingest(
        tmp_path,
        tmp_path / "out",
        tmp_path / "cache",
        videos=[],
        excluded={"SEQ010/a_proxy.mov"},
    )
    assert report.excluded == ["SEQ010/a_proxy.mov"] and report.missing == ["gone.mov"]
