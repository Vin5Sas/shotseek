"""Settings file (shotseek.toml), `shotseek config`, and the collections registry."""

import importlib
import os

import pytest
from helpers import FakeEmbedder, write_ingest_tables
from typer.testing import CliRunner

from shotseek import cli, config, embed, library
from shotseek.cli import app

runner = CliRunner()

_ENV = [s.env for s in config.SETTINGS] + [
    "SHOTSEEK_CONFIG",
    "SHOTSEEK_ROOT",
    "HF_HOME",
]


@pytest.fixture
def reload_config(monkeypatch):
    """Reload config under a test environment; restore the real one afterwards."""

    def _reload(**env):
        for var in _ENV:
            monkeypatch.delenv(var, raising=False)
        for var, value in env.items():
            monkeypatch.setenv(var, value)
        return importlib.reload(config)

    saved = {v: os.environ.get(v) for v in _ENV}
    yield _reload
    for var, value in saved.items():
        if value is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = value
    importlib.reload(config)


# --- reading the settings file --------------------------------------------------------------


def test_read_file_values_problems_and_warnings(tmp_path):
    path = tmp_path / "shotseek.toml"
    path.write_text(
        '[search]\nmodel = "clip-l14"\ncolour = "blue"\n'
        '[media]\nvideo_extensions = ["mp4", ".MOV"]\n'
        "[compute]\ndevice = 3\n",
        encoding="utf-8",
    )
    values, problems, warnings = config.read_file(path)
    assert values == {
        "search.model": "clip-l14",
        "media.video_extensions": ["mp4", ".MOV"],
    }
    assert problems == ["shotseek.toml: 'compute.device' must be a non-empty string"]
    assert warnings == ["shotseek.toml: unknown setting 'search.colour' (ignored)"]

    path.write_text("[search\nmodel = ", encoding="utf-8")
    assert "not valid TOML" in config.read_file(path)[1][0]
    assert config.read_file(tmp_path / "missing.toml") == ({}, [], [])


def test_oversized_settings_file_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "shotseek.toml"
    path.write_text("# " + "x" * 100, encoding="utf-8")
    monkeypatch.setattr(config, "MAX_CONFIG_BYTES", 50)
    assert "larger than" in config.read_file(path)[1][0]


def test_precedence_environment_over_file_over_default(tmp_path, reload_config):
    path = tmp_path / "shotseek.toml"
    path.write_text(
        '[paths]\ndata = "mydata"\n[search]\nmodel = "clip-l14"\n'
        '[media]\nvideo_extensions = ["mp4"]\n',
        encoding="utf-8",
    )
    cfg = reload_config(SHOTSEEK_CONFIG=str(path))
    assert cfg.MODEL == "clip-l14" and cfg.SOURCES["search.model"][1] == "shotseek.toml"
    assert cfg.DATA_DIR == (tmp_path / "mydata").resolve()  # relative to the file
    assert cfg.RAW_DIR == cfg.DATA_DIR / "raw"  # defaults follow the data folder
    assert cfg.VIDEO_EXTENSIONS == (".mp4",)
    assert cfg.CROP == "" and cfg.SOURCES["search.crop"][1] == "default"

    cfg = reload_config(SHOTSEEK_CONFIG=str(path), SHOTSEEK_MODEL="clip-b32")
    assert (
        cfg.MODEL == "clip-b32" and cfg.SOURCES["search.model"][1] == "$SHOTSEEK_MODEL"
    )


# --- `shotseek config` ---------------------------------------------------------------------


def test_config_init_show_and_problems(tmp_path, monkeypatch):
    path = tmp_path / "shotseek.toml"
    monkeypatch.setattr(config, "CONFIG_FILE", path)
    made = runner.invoke(app, ["config", "--init"])
    assert made.exit_code == 0 and path.is_file(), made.output
    assert "to remove it: rm" in made.output
    assert config.read_file(path) == ({}, [], [])  # the template sets nothing
    again = runner.invoke(app, ["config", "--init"])
    assert again.exit_code == 1  # never overwrites

    shown = runner.invoke(app, ["config"])
    assert shown.exit_code == 0, shown.output
    assert "search.model" in shown.output and "(found)" in shown.output

    sources = dict(config.SOURCES)
    sources["search.crop"] = ("wide", "shotseek.toml")
    monkeypatch.setattr(config, "SOURCES", sources)
    bad = runner.invoke(app, ["config"])
    assert bad.exit_code == 1 and "'wide' (from shotseek.toml)" in bad.output
    blocked = runner.invoke(app, ["collections", "list"])  # other commands stop too
    assert blocked.exit_code == 1


def test_settings_problems_stop_other_commands(monkeypatch):
    monkeypatch.setattr(
        config, "PROBLEMS", ["shotseek.toml: 'search.model' must be ..."]
    )
    result = runner.invoke(app, ["collections", "list"])
    assert result.exit_code == 1
    assert runner.invoke(app, ["config"]).exit_code == 1  # still shows what is wrong


# --- the registry ------------------------------------------------------------------------------


def test_add_list_remove_and_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "data" / "raw")
    # Characters that need escaping in TOML. Windows forbids '"' and uses '\\' as its
    # separator, so there the backslashes come from the path itself (C:\\Users\\...).
    if os.name == "nt":
        odd = tmp_path / "clips [it's] \u00fcn\u00efcode"
    else:
        odd = tmp_path / 'clips "quoted" \\ \u00fcn\u00efcode'
    odd.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    assert library.add("stock", odd) == odd.resolve()
    assert library.load() == {
        "stock": odd.resolve()
    }  # quotes, backslash, accents survive
    library.add("other", other)

    with pytest.raises(library.LibraryError, match="already registered"):
        library.add("stock", other)
    with pytest.raises(library.LibraryError, match="already registered as"):
        library.add("again", other)
    with pytest.raises(library.LibraryError, match="overlaps"):
        library.add("parent", tmp_path)
    with pytest.raises(library.LibraryError, match="invalid collection name"):
        library.add("bad name", other)
    with pytest.raises(library.LibraryError, match="not found"):
        library.add("ghost", tmp_path / "nope")
    (tmp_path / "data" / "cache").mkdir(parents=True)
    with pytest.raises(library.LibraryError, match="shotseek's own data"):
        library.add("cache", tmp_path / "data" / "cache")
    # the generated shot-detection test clips are clips, so that folder may be added
    monkeypatch.setattr(config, "SHOT_TESTS_DIR", tmp_path / "data" / "shot_tests")
    (tmp_path / "data" / "shot_tests" / "synth").mkdir(parents=True)
    assert library.add("shot_tests", tmp_path / "data" / "shot_tests")
    library.remove("shot_tests")

    assert library.remove("other") == other.resolve()
    assert other.is_dir()  # forgetting never deletes
    with pytest.raises(library.LibraryError, match="no registered collection"):
        library.remove("other")
    assert list(config.COLLECTIONS_FILE.parent.glob(".collections.*")) == []  # atomic


def test_broken_registry_is_reported(tmp_path):
    config.COLLECTIONS_FILE.write_text("[collections.x]\npath = 3\n", encoding="utf-8")
    with pytest.raises(library.LibraryError, match="needs a path"):
        library.load()
    config.COLLECTIONS_FILE.write_text("[collections.x\n", encoding="utf-8")
    with pytest.raises(library.LibraryError, match="not valid TOML"):
        library.load()


def test_default_collection_and_name_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    assert library.default_collection() == "raw"
    folder = tmp_path / "stock"
    folder.mkdir()
    library.add("stock", folder)
    assert library.default_collection() == "stock"  # the only registered one
    monkeypatch.setattr(config, "COLLECTION", "projectx")
    assert library.default_collection() == "projectx"  # the setting wins
    for bad in ("../etc", "a/b", "..", " "):
        with pytest.raises(library.LibraryError):
            library.resolve(bad)
    assert library.resolve("My Clips") == "My Clips"  # folder-derived names still work


def test_ingest_target_uses_the_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "raw")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    library.add("stock", a)
    assert cli._ingest_target(None, "stock") == (a.resolve(), "stock")
    assert cli._ingest_target(a, None) == (
        a.resolve(),
        "stock",
    )  # known folder, its name
    assert cli._ingest_target(None, None) == (a.resolve(), "stock")  # the only one
    assert cli._ingest_target(b, None) == (
        b.resolve(),
        "b",
    )  # unregistered: folder name
    with pytest.raises(library.LibraryError, match="registered for"):
        cli._ingest_target(b, "stock")
    with pytest.raises(library.LibraryError, match="use --collection stock"):
        cli._ingest_target(a, "other")


def test_collections_commands(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    folder = tmp_path / "stock"
    folder.mkdir()
    added = runner.invoke(app, ["collections", "add", "stock", str(folder)])
    assert added.exit_code == 0 and "to undo" in added.output, added.output
    listed = runner.invoke(app, ["collections", "list"])
    assert "*stock" in listed.output and "not indexed" in listed.output
    removed = runner.invoke(app, ["collections", "remove", "stock"])
    assert removed.exit_code == 0 and "were not touched" in removed.output
    assert runner.invoke(app, ["collections", "remove", "stock"]).exit_code == 1


# --- searching several collections -------------------------------------------------------------


@pytest.fixture
def two(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(tmp_path / "ingest" / "one", {"bonfire": [1], "beach": [1]})
    write_ingest_tables(tmp_path / "ingest" / "two", {"forest": [1], "beach2": [1]})
    for name in ("one", "two"):
        assert runner.invoke(app, ["index", "--collection", name]).exit_code == 0
    return tmp_path


def test_search_several_collections(two):
    both = runner.invoke(app, ["search", "forest", "--all"])
    assert both.exit_code == 0, both.output
    assert "collections: one, two" in both.output
    assert "two/forest.mp4" in both.output and "one/bonfire.mp4" in both.output
    assert "from 4 keyframes" in both.output
    picked = runner.invoke(
        app, ["search", "forest", "--collection", "one", "--collection", "two"]
    )
    assert picked.exit_code == 0 and "two/forest.mp4" in picked.output
    single = runner.invoke(app, ["search", "forest", "--collection", "two"])
    assert "two/" not in single.output  # one collection: plain paths as before
    clash = runner.invoke(app, ["search", "x", "--all", "--collection", "one"])
    assert clash.exit_code == 1


def test_several_collections_need_the_same_model(two):
    runner.invoke(app, ["index", "--collection", "two", "--model", "clip-l14"])
    result = runner.invoke(app, ["search", "x", "--all", "--model", "clip-l14"])
    assert result.exit_code == 1  # 'one' has no clip-l14 vectors


def test_search_uses_configured_crop_and_model(two, monkeypatch):
    monkeypatch.setattr(config, "MODEL", "clip-l14")
    result = runner.invoke(app, ["search", "forest", "--collection", "one"])
    assert result.exit_code == 1  # 'one' is only indexed with clip-b32
    monkeypatch.setattr(config, "MODEL", "")
    monkeypatch.setattr(config, "CROP", "center")
    result = runner.invoke(app, ["search", "forest", "--collection", "one"])
    assert result.exit_code == 1  # no centre-crop vectors either
    monkeypatch.setattr(config, "CROP", "")
    assert (
        runner.invoke(app, ["search", "forest", "--collection", "one"]).exit_code == 0
    )
