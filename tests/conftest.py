"""Keep every test independent of the developer's own settings, registry and data."""

import faulthandler
import os

import pytest

from shotseek import config, ingest

# A test that runs longer than this is stuck: Python's built-in faulthandler prints
# where every thread is (so the log shows the exact line), then ends the run instead
# of letting CI wait for hours. Override with SHOTSEEK_TEST_TIME_LIMIT (seconds).
TEST_TIME_LIMIT_S = int(os.environ.get("SHOTSEEK_TEST_TIME_LIMIT", "180"))


@pytest.fixture(autouse=True)
def _time_limit():
    faulthandler.dump_traceback_later(TEST_TIME_LIMIT_S, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


# The real clip folders, kept for the few read-only checks that compare a manifest
# with the clips on disk (tests/test_manifest.py). Every other test gets throwaway
# folders below.
REAL_CLIP_DIRS = {"RAW_DIR": config.RAW_DIR, "SHOT_TESTS_DIR": config.SHOT_TESTS_DIR}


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
        ("RAW_DIR", data / "raw"),
        ("SHOT_TESTS_DIR", data / "shot_tests"),
    ):
        monkeypatch.setattr(config, name, value)
