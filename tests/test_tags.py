"""Zero-shot tags: vocabulary parsing, the tagging maths, storage, filters, evaluation."""

import csv

import numpy as np
import pytest
from helpers import FakeEmbedder, write_ingest_tables
from typer.testing import CliRunner

from shotseek import config, embed, evaluate, store, tags
from shotseek.cli import app

runner = CliRunner()

SMALL = """
[groups.time]
exclusive = true
min_confidence = 0.6
day = ["day"]
night = ["night"]
twilight = ["twilight"]

[groups.content]
exclusive = false
threshold = 0.5
background = ["background"]
fire = ["fire"]
"""

# --- vocabulary ----------------------------------------------------------------------------


def test_default_vocabulary_is_valid_and_labels_unique():
    vocab = tags.parse_vocabulary(tags.DEFAULT_VOCABULARY)
    names = [g.name for g in vocab.groups]
    assert names == ["time", "location", "shot_size", "content"]
    assert {"night", "int", "cu", "fire"} <= set(vocab.label_group())


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[groups.a]\nexclusive = true\nx = ['x']\n", "needs 2\\+ labels"),
        ("[groups.a]\nexclusive = false\nx = ['x']\n", "background"),
        (
            "[groups.a]\nx = ['x']\ny = ['y']\n[groups.b]\nx = ['x2']\nz = ['z']\n",
            "more than one",
        ),
        ("[groups.a\n", "not valid TOML"),
        ("title = 'no groups'\n", "no \\[groups"),
    ],
)
def test_vocabulary_errors_are_explained(text, message):
    with pytest.raises(tags.TagError, match=message):
        tags.parse_vocabulary(text)


def test_digest_changes_with_the_vocabulary():
    a = tags.parse_vocabulary(SMALL)
    b = tags.parse_vocabulary(SMALL.replace("0.6", "0.7"))
    assert a.digest != b.digest and a.digest == tags.parse_vocabulary(SMALL).digest


# --- tagging maths -------------------------------------------------------------------------


def _phrases():
    """Each phrase is its own axis: day, night, twilight, fire, background."""
    eye = np.eye(8, dtype=np.float32)
    return {
        "day": eye[0],
        "night": eye[1],
        "twilight": eye[2],
        "fire": eye[3],
        "background": eye[4],
    }


def _unit(rows):
    v = np.asarray(rows, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_exclusive_group_picks_one_label_or_abstains():
    vocab = tags.parse_vocabulary(SMALL)
    keyframes = _unit(
        [
            [0.10, 0.30, 0.10, 0, 0.2, 1, 0, 0],  # clearly night
            [0.20, 0.20, 0.20, 0, 0.2, 1, 0, 0],  # can't tell: all equal
        ]
    )
    out = tags.tag_shots(vocab, _phrases(), keyframes, [("a", 1), ("b", 1)])
    time = {(t.clip_id, t.label): t for t in out if t.group == "time"}
    assert time[("a", "night")].assigned and not time[("a", "day")].assigned
    assert time[("a", "night")].prob > 0.99  # 0.2 apart x 100 -> near certain
    assert not any(
        time[("b", label)].assigned for label in ("day", "night", "twilight")
    )
    assert time[("b", "day")].prob == pytest.approx(1 / 3, abs=1e-4)


def test_independent_label_uses_the_strongest_keyframe():
    vocab = tags.parse_vocabulary(SMALL)
    keyframes = _unit(
        [
            [0, 0, 0, 0.05, 0.30, 1, 0, 0],  # shot x, keyframe 1: no fire
            [0, 0, 0, 0.40, 0.30, 1, 0, 0],  # shot x, keyframe 2: fire beats background
            [0, 0, 0, 0.10, 0.30, 1, 0, 0],  # shot y: no fire
        ]
    )
    out = tags.tag_shots(vocab, _phrases(), keyframes, [("x", 1), ("x", 1), ("y", 1)])
    fire = {t.clip_id: t for t in out if t.label == "fire"}
    assert fire["x"].assigned and not fire["y"].assigned


def test_softmax_is_stable_for_large_values():
    out = tags.softmax(np.array([[1000.0, 1001.0]]))
    assert np.allclose(out, [[1 / (1 + np.e), np.e / (1 + np.e)]])


# --- storage and filtering -----------------------------------------------------------------


def _db(tmp_path):
    conn = store.connect(tmp_path / store.DB_NAME)
    write_ingest_tables(tmp_path / "ingest", {"a": [2], "b": [1]})
    store.sync_tables(conn, tmp_path / "ingest")
    return conn


def test_tag_filter_selects_keyframes_of_matching_shots(tmp_path):
    conn = _db(tmp_path)
    rows = [
        tags.ShotTag("a", 1, "time", "night", 0.9, True),
        tags.ShotTag("a", 1, "content", "fire", 0.8, True),
        tags.ShotTag("b", 1, "time", "night", 0.9, True),
        tags.ShotTag("b", 1, "content", "fire", 0.2, False),
    ]
    store.write_tags(conn, "m", rows, "state-1")
    assert store.tags_state(conn, "m") == "state-1"
    night = store.keyframes_with_tags(conn, "m", ["night"])
    both = store.keyframes_with_tags(conn, "m", ["night", "fire"])
    assert len(night) == 3 and len(both) == 2  # a has 2 keyframes, b has 1

    vectors = _unit(np.random.default_rng(0).normal(size=(3, 4)))
    ids = np.array(sorted(r[0] for r in conn.execute("SELECT id FROM keyframes")))
    index = store.MatrixIndex(vectors, ids)
    _, found = index.search(np.ones(4), 3, allowed=both)
    assert set(found) == set(both)
    _, none = index.search(np.ones(4), 3, allowed=np.array([], dtype=np.int64))
    assert len(none) == 0


# --- evaluation ----------------------------------------------------------------------------


def test_clip_tags_and_reports():
    vocab = tags.parse_vocabulary(SMALL)
    rows = [  # one clip, two shots
        {"path": "a.mp4", "grp": "time", "label": "night", "prob": 0.9},
        {"path": "a.mp4", "grp": "time", "label": "night", "prob": 0.7},
        {"path": "a.mp4", "grp": "time", "label": "day", "prob": 0.1},
        {"path": "a.mp4", "grp": "content", "label": "fire", "prob": 0.3},
        {"path": "a.mp4", "grp": "content", "label": "fire", "prob": 0.8},
        {"path": "b.mp4", "grp": "time", "label": "day", "prob": 0.5},
        {"path": "b.mp4", "grp": "time", "label": "night", "prob": 0.5},
        {"path": "b.mp4", "grp": "content", "label": "fire", "prob": 0.1},
    ]
    predicted = evaluate.clip_tags(rows, vocab)
    assert predicted["a.mp4"] == {"time": "night", "content": {"fire"}}
    assert predicted["b.mp4"]["time"] is None  # 0.5 < min_confidence 0.6
    manifest_rows = [
        {"filename": "a.mp4", "time": "night", "subjects": "fire;spark"},
        {"filename": "b.mp4", "time": "na", "subjects": "fire"},
    ]
    exclusive, labels = evaluate.tag_reports(
        predicted, manifest_rows, vocab, "filename", "subjects", ";"
    )
    (time,) = exclusive
    assert (time.labelled, time.predicted, time.correct) == (1, 1, 1)
    assert (time.other, time.other_abstained) == (1, 1)  # 'na' left untagged
    (fire,) = labels
    assert (fire.tp, fire.fp, fire.fn) == (1, 0, 1)
    assert fire.precision == 1.0 and fire.recall == 0.5

    exclusive_sweep, independent_sweep = evaluate.sweep_tags(
        rows, manifest_rows, vocab, "filename", "subjects", ";"
    )
    points = {v: (cov, acc) for v, cov, acc in exclusive_sweep["time"]}
    assert points[0.8] == (1.0, 1.0)  # a: night 0.8 mean -> still tagged
    assert points[0.9] == (0.0, 0.0)  # above 0.8 -> abstains
    by_threshold = {v: f1 for v, f1, _ in independent_sweep["content"]}
    assert by_threshold[0.9]["fire"] == 0.0  # max 0.8 < 0.9: fire missed everywhere
    assert by_threshold[0.3]["fire"] == pytest.approx(2 / 3)  # a found, b missed


# --- commands ------------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "TAGS", tmp_path / "tags.toml")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(tmp_path / "ingest" / "raw", {"beach": [1], "forest": [2]})
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "description", "time", "location", "subjects"])
        w.writerow(["beach.mp4", "beach", "day", "ext", "water;sky"])
        w.writerow(["forest.mp4", "forest", "na", "ext", "tree"])
    monkeypatch.setattr(config, "MANIFEST", manifest)
    return tmp_path


def test_index_tags_once_and_again_after_vocabulary_edits(project):
    first = runner.invoke(app, ["index"])
    assert "tagged 2 shots" in first.output, first.output
    again = runner.invoke(app, ["index"])
    assert "tagged" not in again.output  # nothing changed: tags kept
    assert runner.invoke(app, ["tags", "--init"]).exit_code == 0
    assert runner.invoke(app, ["tags", "--init"]).exit_code == 1  # no silent overwrite
    config.TAGS.write_text(SMALL, encoding="utf-8")
    edited = runner.invoke(app, ["index"])
    assert "tagged 2 shots" in edited.output


def test_tags_search_filter_and_evaluate_commands(project):
    runner.invoke(app, ["index"])
    shown = runner.invoke(app, ["tags"])
    assert shown.exit_code == 0 and "beach.mp4" in shown.output
    bad = runner.invoke(app, ["search", "beach", "--tag", "moonlight"])
    assert bad.exit_code == 1
    ok = runner.invoke(app, ["search", "beach", "--tag", "ext"])
    assert ok.exit_code == 0 and "tags: ext" in ok.output
    report = runner.invoke(app, ["evaluate", "--tags"])
    assert report.exit_code == 0, report.output
    assert "time" in report.output and "location" in report.output
    assert "min_confidence sweep" in report.output
    assert "threshold sweep" in report.output


def test_keep_example(project):
    runner.invoke(app, ["index"])
    kept = runner.invoke(
        app, ["search", "--like", "beach.mp4", "--keep-example", "--top", "1"]
    )
    assert "beach.mp4" in kept.output.split("result(s)")[1]


def test_evaluate_tags_reports_caption_sets(project):
    import json as _json

    runner.invoke(app, ["index"])
    out = project / "jobs"
    assert runner.invoke(app, ["captions", "export", str(out)]).exit_code == 0
    jobs = [_json.loads(x) for x in (out / "jobs.jsonl").read_text().splitlines()]
    answer = {
        "caption": "A sunny beach with water and sky.",
        "time_of_day": "day",
        "location": "exterior",
        "shot_size": "wide",
        "subjects": ["water", "sky"],
    }
    results = project / "r.jsonl"
    results.write_text(
        "".join(_json.dumps({"key": j["key"], **answer}) + "\n" for j in jobs)
    )
    assert (
        runner.invoke(
            app, ["captions", "import", str(results), "--name", "fake-vlm"]
        ).exit_code
        == 0
    )
    report = runner.invoke(app, ["evaluate", "--tags"])
    assert report.exit_code == 0, report.output
    section = report.output.split("captions: fake-vlm")[1]
    assert "time" in section and "water" in section and "sky" in section


def _import_set(project, name, answers_by_clip, only=None):
    import json as _json

    out = project / f"jobs_{name}"
    runner.invoke(app, ["captions", "export", str(out)])
    jobs = [_json.loads(x) for x in (out / "jobs.jsonl").read_text().splitlines()]
    lines = [
        _json.dumps({"key": j["key"], **answers_by_clip[j["clip"]]})
        for j in jobs
        if only is None or j["clip"] in only
    ]
    results = project / f"{name}.jsonl"
    results.write_text("\n".join(lines) + "\n")
    res = runner.invoke(app, ["captions", "import", str(results), "--name", name])
    assert res.exit_code == 0, res.output


ANSWERS = {
    "beach.mp4": {
        "caption": "A beach at night with a bonfire.",
        "time_of_day": "night",
        "location": "exterior",
        "shot_size": "wide",
        "subjects": ["fire", "sand"],
    },
    "forest.mp4": {
        "caption": "A forest by day.",
        "time_of_day": "day",
        "location": "exterior",
        "shot_size": "wide",
        "subjects": ["tree"],
    },
}


def test_tag_source_defaults_to_the_only_caption_set(project):
    runner.invoke(app, ["index"])
    _import_set(project, "vlm", ANSWERS)
    res = runner.invoke(app, ["search", "anything", "--tag", "night"])
    assert res.exit_code == 0, res.output
    assert "tags: night (from captions vlm)" in res.output
    assert "beach.mp4" in res.output and "forest.mp4" not in res.output

    clip = runner.invoke(
        app, ["search", "anything", "--tag", "ext", "--tag-source", "clip"]
    )
    assert "(from CLIP" in clip.output

    bad = runner.invoke(app, ["search", "x", "--tag", "night", "--tag-source", "nope"])
    assert bad.exit_code == 1 and "choose from: clip, vlm" in bad.output
    vlm_only = runner.invoke(
        app, ["search", "x", "--tag", "flower", "--tag-source", "clip"]
    )
    assert vlm_only.exit_code == 0  # flower is in CLIP's vocabulary too
    unknown = runner.invoke(app, ["search", "x", "--tag", "moonlight"])
    assert unknown.exit_code == 1 and "for captions vlm" in unknown.output


def test_two_caption_sets_fall_back_to_clip_and_gaps_are_reported(project):
    runner.invoke(app, ["index"])
    _import_set(project, "one", ANSWERS)
    _import_set(project, "two", ANSWERS, only={"forest.mp4"})
    both = runner.invoke(app, ["search", "x", "--tag", "ext"])
    assert "(from CLIP" in both.output  # several sets: no guessing
    gap = runner.invoke(app, ["search", "x", "--tag", "day", "--tag-source", "two"])
    assert gap.exit_code == 0, gap.output
    assert "note: 1 shot without 'two' captions" in gap.output


def test_dropping_a_caption_set_removes_its_tags(project):
    from shotseek import store as _store

    runner.invoke(app, ["index"])
    _import_set(project, "vlm", ANSWERS)
    runner.invoke(app, ["search", "x", "--tag", "night"])  # tags computed
    conn = _store.connect(config.INDEX_DIR / "raw" / _store.DB_NAME)
    assert conn.execute(
        "SELECT COUNT(*) FROM tags WHERE model = 'captions:vlm'"
    ).fetchone()[0]
    assert runner.invoke(app, ["captions", "drop", "vlm", "--yes"]).exit_code == 0
    assert not conn.execute(
        "SELECT COUNT(*) FROM tags WHERE model = 'captions:vlm'"
    ).fetchone()[0]


def test_search_with_captions_merges_rankings(project):
    runner.invoke(app, ["index"])
    _import_set(project, "vlm", ANSWERS)
    res = runner.invoke(app, ["search", "bonfire beach", "--with-captions"])
    assert res.exit_code == 0, res.output
    assert "captions: vlm (merged with CLIP by rank, RRF)" in res.output
    assert "[CLIP #" in res.output and "captions #1]" in res.output
    no_words = runner.invoke(app, ["search", "--like", "beach.mp4", "--with-captions"])
    assert no_words.exit_code == 1 and "needs words" in no_words.output


def test_evaluate_holdout(project):
    runner.invoke(app, ["index"])
    _import_set(project, "vlm", ANSWERS)
    holdout = project / "holdout.csv"
    holdout.write_text(
        "query,relevant\n"
        "bonfire at night,beach.mp4\n"
        "pine trees,forest.mp4;missing.mp4\n"
        "a pilot in a plane,\n"
    )
    res = runner.invoke(app, ["evaluate", "--holdout", str(holdout)])
    assert res.exit_code == 0, res.output
    assert "warning: not in 'raw': missing.mp4" in res.output
    assert "2 queries with answers" in res.output
    assert "mAP" in res.output and "merged - CLIP mAP" in res.output
    assert (
        "queries with no right answer" in res.output
        and "a pilot in a plane" in res.output
    )
