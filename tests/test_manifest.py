"""Manifest validation.

Part 1 tests the generic engine with a made-up schema, proving it holds no
knowledge of the demo dataset. Part 2 checks the shipped demo data, including
the real mistakes found while building it.
"""

import re
import tomllib

import pytest

from shotseek import config, manifest

# ---------------------------------------------------------------- part 1: engine

TOY_SCHEMA = {
    "manifest": {"key": "id"},
    "columns": {
        "id": {"pattern": r"^item\d+$", "hint": "item<number>"},
        "mood": {"kind": "choice", "values": ["calm", "tense"]},
        "keywords": {
            "kind": "tags",
            "separator": "|",
            "values": ["rain", "city", "car"],
            "max_items": 2,
        },
        "link": {"kind": "url"},
        "note": {"required": False, "max_words": 3},
    },
    "cross_checks": [
        {
            "name": "id number does not match link",
            "left": "id",
            "left_pattern": r"(\d+)$",
            "right": "link",
            "right_pattern": r"/(\d+)$",
        }
    ],
}
TOY_ROW = {
    "id": "item7",
    "mood": "calm",
    "keywords": "rain|city",
    "link": "https://x.org/7",
    "note": "",
}


@pytest.fixture
def toy():
    return manifest.parse_schema(TOY_SCHEMA)


def test_toy_good_row_passes(toy):
    assert manifest.validate([dict(TOY_ROW)], toy) == []


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("mood", "happy", "mood 'happy' not allowed"),
        ("keywords", "rain|boat", "outside the vocabulary: boat"),
        ("keywords", "rain|rain", "contain duplicates"),
        ("keywords", "rain|city|car", "more than 2 items"),
        ("link", "x.org/7", "must start with https://"),
        ("id", "thing7", "does not match the expected format (item<number>)"),
        ("link", "https://x.org/8", "id number does not match link"),
        ("note", "far too many words here", "longer than 3 words"),
        ("mood", " calm", "leading or trailing spaces"),
        ("mood", "", "mood is empty"),
    ],
)
def test_toy_bad_values_are_caught(toy, column, value, expected):
    errors = manifest.validate([dict(TOY_ROW, **{column: value})], toy)
    assert any(expected in e for e in errors), errors


def test_optional_column_may_be_empty(toy):
    assert manifest.validate([dict(TOY_ROW, note="")], toy) == []


def test_duplicate_key_is_caught(toy):
    errors = manifest.validate([dict(TOY_ROW), dict(TOY_ROW)], toy)
    assert any("duplicate of line 2" in e for e in errors), errors


def test_missing_column_is_caught(toy):
    row = dict(TOY_ROW)
    del row["mood"]
    assert manifest.validate([row], toy) == ["missing columns: mood"]


@pytest.mark.parametrize(
    ("bad_schema", "expected"),
    [
        ({"manifest": {"key": "id"}}, "no [columns.*]"),
        (
            {"manifest": {"key": "id"}, "columns": {"id": {"kind": "number"}}},
            "unknown kind",
        ),
        (
            {"manifest": {"key": "id"}, "columns": {"id": {"kind": "choice"}}},
            "needs a 'values' list",
        ),
        ({"manifest": {"key": "nope"}, "columns": {"id": {}}}, "key 'nope'"),
        (
            {"manifest": {"key": "id"}, "columns": {"id": {"pattern": "("}}},
            "invalid regex",
        ),
    ],
)
def test_bad_schema_is_rejected(bad_schema, expected):
    with pytest.raises(manifest.SchemaError, match=re.escape(expected)):
        manifest.parse_schema(bad_schema)


def test_tags_become_tuples(toy, tmp_path):
    path = tmp_path / "m.csv"
    path.write_text(
        "id,mood,keywords,link,note\nitem7,calm,rain|city,https://x.org/7,\n",
        encoding="utf-8",
    )
    (record,) = manifest.load(path, toy)
    assert record["keywords"] == ("rain", "city")


def test_missing_files_handles_subfolders_and_extensions(toy, tmp_path):
    (tmp_path / "day1").mkdir()
    (tmp_path / "day1" / "a.mov").touch()
    (tmp_path / "b.MXF").touch()
    (tmp_path / "._a.mov").touch()  # macOS resource file: ignored
    (tmp_path / "notes.txt").touch()  # not a video: ignored
    rows = [{"id": "day1/a.mov"}, {"id": "c.mp4"}]
    no_file, not_listed = manifest.missing_files(rows, toy, tmp_path)
    assert no_file == ["c.mp4"]
    assert not_listed == ["b.MXF"]


# ------------------------------------------------------------- part 2: demo data


@pytest.fixture
def demo_schema():
    return manifest.load_schema(config.MANIFEST_SCHEMA)


def test_demo_manifest_is_valid(demo_schema):
    errors = manifest.validate(manifest.read_rows(config.MANIFEST), demo_schema)
    assert errors == [], "\n".join(errors)


@pytest.fixture
def real_clip_dirs(monkeypatch):
    """Point at your real clip folders. Only for checks that READ them: they compare
    file names with a manifest and never write, move or delete anything."""
    from conftest import REAL_CLIP_DIRS

    for name, value in REAL_CLIP_DIRS.items():
        monkeypatch.setattr(config, name, value)


def test_demo_files_match_manifest(demo_schema, real_clip_dirs):
    if not any(config.RAW_DIR.glob("*.mp4")):
        pytest.skip("no clips in data/raw (expected on CI)")
    rows = manifest.read_rows(config.MANIFEST)
    no_file, not_listed = manifest.missing_files(rows, demo_schema, config.RAW_DIR)
    assert no_file == [], f"in manifest but missing on disk: {no_file}"
    assert not_listed == [], f"on disk but not in manifest: {not_listed}"


DEMO_ROW = {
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

# The real mistakes found while building the demo dataset.
DEMO_MISTAKES = [
    ("speed", "slowmofood", "speed 'slowmofood' not allowed"),
    ("time", "dawn", "time 'dawn' not allowed"),
    ("camera", "static;zoom", "camera 'static;zoom' not allowed"),
    ("camera", "CHECK", "camera 'CHECK' not allowed"),
    (
        "filename",
        "pexels_14795739_1080_1920_30fps.mp4",
        "does not match the expected format",
    ),
    (
        "filename",
        "pexels_14795739.mp4",
        "filename id does not match the id in source_url",
    ),
    ("author", "Tran Duc Dzung ", "leading or trailing spaces"),
    ("description", "\u201cBonfire at night.\u201d", "curly quotes"),
    ("subjects", "Fire;Spark", "do not match the expected format"),
]


@pytest.mark.parametrize(("column", "value", "expected"), DEMO_MISTAKES)
def test_demo_mistakes_are_caught(demo_schema, column, value, expected):
    errors = manifest.validate([dict(DEMO_ROW, **{column: value})], demo_schema)
    assert any(expected in e for e in errors), errors


# ------------------------------------------------- part 3: other shipped schemas

# Real clips may come from any source, so the schema must accept any of them.
REAL_ROW = {
    "filename": "blender_spring_part1.mp4",
    "source": "blender",
    "source_url": "https://studio.blender.org/films/spring/",
    "author": "Blender Studio",
    "license": "CC BY 4.0",
    "cuts_s": "3.2;7.96;12.4",
    "notes": "",
}


@pytest.fixture
def real_schema():
    return manifest.load_schema(config.SHOT_TESTS_REAL_CSV.with_suffix(".schema.toml"))


@pytest.mark.parametrize(
    ("filename", "source", "url"),
    [
        (
            "blender_spring_part1.mp4",
            "blender",
            "https://studio.blender.org/films/spring/",
        ),
        (
            "pexels_123456.mp4",
            "pexels",
            "https://www.pexels.com/video/travel-montage-123456/",
        ),
        (
            "archive_newsreel-1952.mov",
            "archive",
            "https://archive.org/details/newsreel",
        ),
    ],
)
def test_real_clips_schema_accepts_any_source(real_schema, filename, source, url):
    row = dict(REAL_ROW, filename=filename, source=source, source_url=url)
    assert manifest.validate([row], real_schema) == []


def test_real_clips_cut_times_are_optional(real_schema):
    assert manifest.validate([dict(REAL_ROW, cuts_s="")], real_schema) == []


@pytest.mark.parametrize(
    ("column", "value", "expected"),
    [
        ("cuts_s", "3.2;abc", "do not match the expected format"),
        ("cuts_s", "3,2", "do not match the expected format"),
        ("filename", "vimeo_spring.mp4", "filename prefix does not match source"),
        ("filename", "Spring Part 1.mp4", "does not match the expected format"),
        ("filename", "blender_spring.txt", "does not match the expected format"),
    ],
)
def test_real_clips_schema_catches_mistakes(real_schema, column, value, expected):
    errors = manifest.validate([dict(REAL_ROW, **{column: value})], real_schema)
    assert any(expected in e for e in errors), errors


def test_real_clips_csv_is_valid(real_schema):
    rows = manifest.read_rows(config.SHOT_TESTS_REAL_CSV)
    if not rows:
        pytest.skip("no real clips listed yet")
    errors = manifest.validate(rows, real_schema)
    assert errors == [], "\n".join(errors)


def test_real_clips_files_match_csv(real_schema, real_clip_dirs):
    real_dir = config.SHOT_TESTS_DIR / "real"
    rows = manifest.read_rows(config.SHOT_TESTS_REAL_CSV)
    if not rows or not real_dir.is_dir():
        pytest.skip("no real clips present (expected on CI)")
    no_file, not_listed = manifest.missing_files(rows, real_schema, real_dir)
    assert no_file == [], f"listed but missing: {no_file}"
    assert not_listed == [], f"present but not listed: {not_listed}"


def test_real_clips_csv_has_the_schema_columns(real_schema):
    with open(config.SHOT_TESTS_REAL_CSV, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    assert header == list(real_schema.columns)


# ----------------------------------------------------- part 4: schema inference


def test_inferred_schema_validates_its_own_rows():
    rows = [
        {
            "id": f"clip{i}",
            "mood": m,
            "tags": t,
            "link": f"https://x.org/{i}",
            "note": n,
        }
        for i, (m, t, n) in enumerate(
            [
                ("calm", "rain;city", ""),
                ("tense", "car", "dusk"),
                ("calm", "rain", ""),
                ("tense", "city;car", ""),
            ]
        )
    ]
    text = manifest.infer_schema(rows, "toy.csv")
    schema = manifest.parse_schema(tomllib.loads(text))
    assert schema.key == "id"
    kinds = {name: spec.kind for name, spec in schema.columns.items()}
    assert kinds == {
        "id": "text",
        "mood": "choice",
        "tags": "tags",
        "link": "url",
        "note": "text",
    }
    assert schema.columns["mood"].values == frozenset({"calm", "tense"})
    assert schema.columns["note"].required is False
    assert manifest.validate(rows, schema) == []


def test_infer_demo_manifest_round_trips():
    rows = manifest.read_rows(config.MANIFEST)
    schema = manifest.parse_schema(tomllib.loads(manifest.infer_schema(rows)))
    assert manifest.validate(rows, schema) == []


def test_infer_needs_a_unique_column():
    with pytest.raises(ValueError, match="unique"):
        manifest.infer_schema([{"a": "x"}, {"a": "x"}])
