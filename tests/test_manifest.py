"""Manifest checks: the real file must be valid, and the validator must catch bad rows."""

import pytest

from shotseek import config, manifest

GOOD_ROW = {
    "filename": "pexels_10896250.mp4",
    "source": "pexels",
    "source_url": "https://www.pexels.com/video/bonfire-at-night-10896250/",
    "author": "Ellen",
    "license": "Pexels License",
    "description": "Bonfire against a dark night sky.",
    "time": "night",
    "location": "ext",
    "shot_size": "ms",
    "camera": "handheld",
    "speed": "rt",
    "subjects": "fire;spark",
    "label_source": "manual",
}


def test_demo_manifest_is_valid():
    errors = manifest.validate(manifest.read_rows(config.MANIFEST))
    assert errors == [], "\n".join(errors)


def test_demo_manifest_loads():
    clips = manifest.load(config.MANIFEST)
    assert clips
    assert all(isinstance(c.subjects, tuple) for c in clips)


def test_files_match_manifest():
    if not any(config.RAW_DIR.glob("*.mp4")):
        pytest.skip("no clips in data/raw (expected on CI)")
    no_file, not_listed = manifest.missing_files(
        manifest.read_rows(config.MANIFEST), config.RAW_DIR
    )
    assert no_file == [], f"in manifest but missing on disk: {no_file}"
    assert not_listed == [], f"on disk but not in manifest: {not_listed}"


def test_good_row_passes():
    assert manifest.validate([dict(GOOD_ROW)]) == []


# Each case: (column, bad value, text expected in the error). These are the real
# mistakes found while building the dataset.
BAD_CASES = [
    ("speed", "slowmofood", "speed 'slowmofood' not allowed"),
    ("time", "dawn", "time 'dawn' not allowed"),
    ("camera", "static;zoom", "camera 'static;zoom' not allowed"),
    ("camera", "CHECK", "camera 'CHECK' not allowed"),
    ("filename", "pexels_14795739_1080_1920_30fps.mp4", "filename must look like"),
    ("filename", "pexels_14795739.mp4", "does not match the id in source_url"),
    (
        "source_url",
        " https://www.pexels.com/video/bonfire-at-night-10896250/",
        "leading or trailing spaces",
    ),
    ("author", "Tran Duc Dzung ", "leading or trailing spaces"),
    ("description", "\u201cBonfire at night.\u201d", "curly quotes"),
    ("subjects", "fire;fire", "duplicates"),
    ("subjects", "Fire;Spark", "lowercase words"),
    ("label_source", "", "label_source is empty"),
]


@pytest.mark.parametrize(("column", "value", "expected"), BAD_CASES)
def test_bad_rows_are_caught(column, value, expected):
    row = dict(GOOD_ROW, **{column: value})
    errors = manifest.validate([row])
    assert any(expected in e for e in errors), errors


def test_duplicate_filename_is_caught():
    errors = manifest.validate([dict(GOOD_ROW), dict(GOOD_ROW)])
    assert any("duplicate of line 2" in e for e in errors), errors


def test_missing_column_is_caught():
    row = dict(GOOD_ROW)
    del row["speed"]
    assert manifest.validate([row]) == ["missing columns: speed"]
