"""Keep every test independent of the developer's own settings and registry."""

import pytest

from shotseek import config


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path_factory, monkeypatch):
    for name in ("COLLECTION", "MODEL", "CROP", "TAG_SOURCE", "DEVICE"):
        monkeypatch.setattr(config, name, "")
    monkeypatch.setattr(config, "PROBLEMS", [])
    monkeypatch.setattr(config, "WARNINGS", [])
    monkeypatch.setattr(config, "VIDEO_EXTENSIONS", config._DEFAULT_EXTS)
    registry = tmp_path_factory.mktemp("registry") / "collections.toml"
    monkeypatch.setattr(config, "COLLECTIONS_FILE", registry)
