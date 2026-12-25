"""Keep every test independent of the developer's own settings, registry and data."""

import pytest

from shotseek import config, ingest


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path_factory, monkeypatch):
    for name in ("COLLECTION", "MODEL", "CROP", "TAG_SOURCE", "DEVICE"):
        monkeypatch.setattr(config, name, "")
    monkeypatch.setattr(config, "PROBLEMS", [])
    monkeypatch.setattr(config, "WARNINGS", [])
    monkeypatch.setattr(config, "VIDEO_EXTENSIONS", config._DEFAULT_EXTS)
    # Tests create clips and ingest them at once; the "still being copied" wait is
    # switched on only by the tests that check it.
    monkeypatch.setattr(ingest, "SETTLE_S", 0.0)
    registry = tmp_path_factory.mktemp("registry") / "collections.toml"
    monkeypatch.setattr(config, "COLLECTIONS_FILE", registry)
    monkeypatch.setattr(config, "LOCKS_DIR", registry.parent / "locks")
    # No test may ever read or write the real data folder: every data path starts in a
    # throwaway folder (tests that need specific places still patch them afterwards).
    data = tmp_path_factory.mktemp("data")
    for name, value in (
        ("DATA_DIR", data),
        ("CACHE_DIR", data / "cache"),
        ("KEYFRAMES_DIR", data / "cache" / "keyframes"),
        ("THUMBS_DIR", data / "cache" / "thumbs"),
        ("INGEST_DIR", data / "cache" / "ingest"),
        ("INDEX_DIR", data / "index"),
    ):
        monkeypatch.setattr(config, name, value)
