"""Caption exchange: export jobs, strict import checks, storage, list and drop."""

import json
import math

import pytest
from helpers import write_ingest_tables
from typer.testing import CliRunner

from shotseek import captions, config, store
from shotseek.cli import app

runner = CliRunner()

GOOD = {
    "caption": "A bonfire at night with sparks.",
    "time_of_day": "night",
    "location": "exterior",
    "shot_size": "wide",
    "subjects": ["fire", "spark"],
}

# --- single-line checks --------------------------------------------------------------------


def line(**changes):
    obj = {"key": "abc123/1/1/10", **GOOD, **changes}
    return {k: v for k, v in obj.items() if v is not None}


def test_valid_line_is_cleaned():
    key, answer, ignored = captions.validate(
        line(subjects=["Fire", "fire", " Spark "], model="qwen")
    )
    assert key == "abc123/1/1/10"
    assert answer["subjects"] == ["fire", "spark"]  # lowercased, trimmed, de-duplicated
    assert ignored == ["model"]  # extra fields are ignored, not stored


@pytest.mark.parametrize(
    ("obj", "reason"),
    [
        (["not", "an", "object"], "not a JSON object"),
        (line(key="../../etc/passwd"), "malformed key"),
        (line(key=None), "malformed key"),
        (line(caption=None), "missing field"),
        (line(caption="   "), "caption is empty"),
        (line(caption="x" * 1001), "longer than 1000"),
        (line(caption="bad\x00byte"), "control character"),
        (line(caption="evil \u202e txt.exe"), "control character"),
        (line(time_of_day="evening"), "time_of_day 'evening' not one of"),
        (line(location="inside"), "location 'inside' not one of"),
        (line(shot_size="big"), "shot_size 'big' not one of"),
        (line(subjects="fire"), "subjects must be a list"),
        (line(subjects=["a"] * 9), "more than 8 subjects"),
        (line(subjects=[42]), "subject must be text"),
    ],
)
def test_invalid_lines_are_rejected_with_a_reason(obj, reason):
    with pytest.raises(captions.InvalidLine, match=reason):
        captions.validate(obj)


def test_names():
    assert captions.check_name("qwen3.5-4b") == "qwen3.5-4b"
    for bad in ["", "Qwen", "-x", "a b", "x" * 41, "../up"]:
        with pytest.raises(captions.CaptionError):
            captions.check_name(bad)
    assert captions.suggest_name("Qwen_3_5_4B_results.jsonl") == "qwen_3_5_4b"
    assert captions.suggest_name("results.jsonl") == "captions"


def test_prompt_digest_is_stable():
    assert captions.prompt_digest() == captions.prompt_digest()
    assert len(captions.prompt_digest()) == 12


# --- whole-file reading --------------------------------------------------------------------


def test_read_results_keeps_valid_lines_and_explains_the_rest(tmp_path):
    known = {"c1/1/1/0", "c1/2/1/0"}
    rows = [
        json.dumps(line(key="c1/1/1/0")),
        "",  # blank lines are skipped
        "{not json",
        json.dumps(line(key="zz/9/9/9")),  # well formed but not in this collection
        json.dumps(line(key="c1/1/1/0", caption="second")),  # duplicate
        json.dumps(line(key="c1/2/1/0", shot_size="huge")),
    ]
    path = tmp_path / "results.jsonl"
    path.write_bytes(("\n".join(rows) + "\n").encode() + b"\xff\xfe not utf-8\n")
    report = captions.read_results(path, known)
    assert list(report.accepted) == ["c1/1/1/0"]
    assert report.accepted["c1/1/1/0"]["caption"] == GOOD["caption"]  # first kept
    reasons = [r["reason"] for r in report.rejects]
    assert any("not valid JSON" in r for r in reasons)
    assert any("unknown key" in r for r in reasons)
    assert any("duplicate" in r for r in reasons)
    assert any("shot_size" in r for r in reasons)
    assert any("UTF-8" in r for r in reasons)
    out = captions.write_rejects(path, report.rejects)
    assert out.name == "results.jsonl.rejects.jsonl"
    assert len(out.read_text().splitlines()) == 5
    assert captions.write_rejects(path, []) is None and not out.exists()


def test_oversized_inputs_are_refused(tmp_path, monkeypatch):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps(line(key="c1/1/1/0", note="x" * 20000)) + "\n")
    report = captions.read_results(path, {"c1/1/1/0"})
    assert "longer than" in report.rejects[0]["reason"]
    monkeypatch.setattr(captions, "MAX_FILE_BYTES", 10)
    with pytest.raises(captions.CaptionError, match="larger than"):
        captions.read_results(path, {"c1/1/1/0"})


# --- commands ------------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "data" / "cache")
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "data" / "cache" / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "data" / "index")
    write_ingest_tables(config.INGEST_DIR / "raw", {"beach": [2], "forest": [1]})
    return tmp_path


def _jobs(folder):
    return [json.loads(x) for x in (folder / "jobs.jsonl").read_text().splitlines()]


def _results(path, jobs, **changes):
    path.write_text(
        "".join(json.dumps({"key": j["key"], **GOOD, **changes}) + "\n" for j in jobs)
    )
    return path


def test_export_import_list_replace_missing_and_drop(project):
    out = project / "jobs"
    res = runner.invoke(app, ["captions", "export", str(out)])
    assert res.exit_code == 0, res.output
    jobs = _jobs(out)
    assert len(jobs) == 3 and {"prompt.txt", "schema.json", "README.txt"} <= {
        p.name for p in out.iterdir()
    }
    assert all(j["image"].endswith(".jpg") and "/" in j["key"] for j in jobs)

    # name is required, with a suggestion taken from the file name
    results = _results(project / "Qwen_4B_results.jsonl", jobs[:2])
    res = runner.invoke(app, ["captions", "import", str(results)])
    assert res.exit_code == 1 and "--name qwen_4b" in res.output

    # dry run stores nothing
    res = runner.invoke(
        app, ["captions", "import", str(results), "--name", "qwen", "--dry-run"]
    )
    assert "2 valid (dry run" in res.output
    conn, _ = store.connect(config.INDEX_DIR / "raw" / store.DB_NAME), None
    assert store.caption_sets(conn) == []

    res = runner.invoke(
        app, ["captions", "import", str(results), "--name", "qwen", "--note", "4-bit"]
    )
    assert res.exit_code == 0, res.output
    assert "2 imported into 'qwen', 0 rejected" in res.output
    assert "1 keyframe still without a 'qwen' caption" in res.output

    # re-import replaces, never duplicates
    _results(results, jobs[:1], caption="A newer caption.")
    runner.invoke(app, ["captions", "import", str(results), "--name", "qwen"])
    rows = conn.execute("SELECT caption FROM captions WHERE name = 'qwen'").fetchall()
    assert sorted(r[0] for r in rows) == sorted(["A newer caption.", GOOD["caption"]])

    # --missing-only exports just the keyframe without a caption
    runner.invoke(
        app, ["captions", "export", str(out), "--missing-only", "--name", "qwen"]
    )
    assert [j["key"] for j in _jobs(out)] == [jobs[2]["key"]]

    listed = runner.invoke(app, ["captions", "list"])
    assert "qwen: 2/3 keyframes" in listed.output and "note: 4-bit" in listed.output

    res = runner.invoke(app, ["captions", "drop", "qwen", "--yes"])
    assert res.exit_code == 0 and "deleted 'qwen' (2 captions)" in res.output
    assert conn.execute("SELECT COUNT(*) FROM captions").fetchone()[0] == 0
    assert runner.invoke(app, ["captions", "drop", "qwen", "--yes"]).exit_code == 1


def test_imported_text_is_stored_as_plain_data(project):
    out = project / "jobs"
    runner.invoke(app, ["captions", "export", str(out)])
    jobs = _jobs(out)
    nasty = "'); DROP TABLE captions; -- <script>alert(1)</script>"
    results = _results(project / "r.jsonl", jobs[:1], caption=nasty)
    res = runner.invoke(app, ["captions", "import", str(results), "--name", "x"])
    assert res.exit_code == 0, res.output
    conn = store.connect(config.INDEX_DIR / "raw" / store.DB_NAME)
    assert conn.execute("SELECT caption FROM captions").fetchone()[0] == nasty
    assert conn.execute("SELECT COUNT(*) FROM keyframes").fetchone()[0] == 3  # intact


def test_missing_only_needs_a_name(project):
    res = runner.invoke(app, ["captions", "export", "--missing-only"])
    assert res.exit_code == 1 and "needs --name" in res.output


# --- captions as tags ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("word", "expected"),
    [("trees", "tree"), ("buses", "bus"), ("berries", "berry"), ("glass", "glass"),
     ("people", "people"), ("sheep", "sheep"), ("gas", "gas"), ("matches", "match")],
)  # fmt: skip
def test_singular(word, expected):
    assert captions.singular(word) == expected


def test_content_labels_from_caption_and_subjects():
    found = captions.content_labels(
        "Two women walk past parked cars under a cloudy sky.", ["pine trees", "dogs"]
    )
    assert found == {"person", "vehicle", "sky", "tree", "animal"}
    assert captions.content_labels("A chef rolls dough.", []) == {"person", "food"}
    assert captions.content_labels("hands holding a seed", ["hand"]) == {"food"}


def _row(path, time="day", location="exterior", shot="wide", caption="x", subjects=()):
    return {
        "path": path,
        "caption": caption,
        "time_of_day": time,
        "location": location,
        "shot_size": shot,
        "subjects": json.dumps(list(subjects)),
    }


def test_keyframes_vote_per_clip():
    rows = [
        _row("a.mp4", time="night", caption="a bonfire"),
        _row("a.mp4", time="night", shot="medium"),
        _row("a.mp4", time="day", shot="medium", subjects=["dog"]),
        _row("b.mp4", time="day"),
        _row("b.mp4", time="night"),  # tie -> no tag
        _row("c.mp4", time="cannot_tell", location="cannot_tell"),
        _row("c.mp4", time="cannot_tell", location="interior"),
    ]
    out = captions.clip_predictions(rows)
    assert out["a.mp4"]["time"] == "night" and out["a.mp4"]["shot_size"] == "ms"
    assert out["a.mp4"]["content"] == {"fire", "animal"}  # any keyframe counts
    assert out["b.mp4"]["time"] is None
    assert out["c.mp4"]["time"] is None  # cannot_tell won: abstain
    assert out["c.mp4"]["location"] is None  # tie between cannot_tell and interior


def test_shot_tags_follow_the_keyframe_vote():
    rows = [
        {
            **_row("a.mp4", time="night", caption="a bonfire"),
            "clip_id": "a",
            "shot_index": 1,
        },
        {**_row("a.mp4", time="night"), "clip_id": "a", "shot_index": 1},
        {
            **_row("a.mp4", time="day", subjects=["dog"]),
            "clip_id": "a",
            "shot_index": 1,
        },
    ]
    got = {(t.group, t.label): t for t in captions.shot_tags(rows)}
    assert got[("time", "night")].assigned and got[("time", "night")].prob == 2 / 3
    assert not got[("time", "day")].assigned
    assert got[("content", "fire")].assigned and got[("content", "animal")].assigned
    assert (
        not got[("content", "person")].assigned and got[("content", "person")].prob == 0
    )
    assert set(captions.TAG_LABELS) >= {"night", "int", "ms", "fire", "person"}


# --- keyword search and rank fusion ------------------------------------------------------


def test_tokenize():
    assert captions.tokenize("The Trees, and two BUSES!") == ["tree", "bus"]
    assert captions.tokenize("a the of") == []


def test_bm25_prefers_rare_words_and_short_documents():
    docs = [
        ["dog", "beach"],
        ["dog", "park"],
        ["dog", "beach", "sand", "sun", "sea", "wave"],
    ]
    bm = captions.BM25(docs)
    assert bm.idf["park"] > bm.idf["dog"]  # 1 of 3 documents vs all 3
    s = bm.scores(["dog", "beach"])
    assert s[0] > s[2]  # same words, shorter document scores higher
    assert s[0] > s[1]  # "beach" matched
    assert bm.scores(["cat"]) == [0.0, 0.0, 0.0]
    # the formula by hand for doc 1 and the word "park": tf=1, len=2, avg=10/3
    k1, b = 1.5, 0.75
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 1 * (k1 + 1) / (1 + k1 * (1 - b + b * 2 / (10 / 3)))
    assert bm.scores(["park"])[1] == pytest.approx(expected)


def test_rank_shots_uses_the_best_keyframe_and_honours_exclusions_and_limits():
    def doc(kid, clip, shot, caption, subjects=()):
        return {
            "keyframe_id": kid,
            "clip_id": clip,
            "shot_index": shot,
            "caption": caption,
            "subjects": json.dumps(list(subjects)),
        }

    rows = [
        doc(1, "a", 1, "a red bus on a street"),
        doc(2, "a", 1, "an empty street"),
        doc(3, "b", 1, "a bus near a fire"),
        doc(4, "c", 1, "a quiet forest"),
    ]
    ranked = captions.rank_shots(rows, "red bus")
    assert [k for k, _ in ranked] == [("a", 1), ("b", 1)]  # c shares no word: left out
    assert [k for k, _ in captions.rank_shots(rows, "bus", exclude=["fire"])] == [
        ("a", 1)
    ]
    assert [k for k, _ in captions.rank_shots(rows, "bus", allowed=[3])] == [("b", 1)]


def test_fuse_by_hand():
    clip = ["x", "y", "z"]
    caps = ["z", "x"]
    fused = dict(captions.fuse(clip, caps))
    assert fused["x"] == pytest.approx(1 / 61 + 1 / 62)  # 1st and 2nd
    assert fused["z"] == pytest.approx(1 / 63 + 1 / 61)  # 3rd and 1st
    assert fused["y"] == pytest.approx(1 / 62)  # only one list
    assert [k for k, _ in captions.fuse(clip, caps)] == ["x", "z", "y"]


def test_an_export_says_which_collection_it_is_from(project):
    out = project / "jobs"
    assert runner.invoke(app, ["captions", "export", str(out)]).exit_code == 0
    assert captions.export_collection(out / "results.jsonl") == "raw"
    # read as data: junk or an odd name is ignored, never trusted
    (out / captions.EXPORT_INFO).write_text('{"collection": "../../etc"}')
    assert captions.export_collection(out / "results.jsonl") is None
    (out / captions.EXPORT_INFO).write_text("not json")
    assert captions.export_collection(out / "results.jsonl") is None


def test_importing_into_the_wrong_collection_names_the_right_one(project):
    write_ingest_tables(config.INGEST_DIR / "stock", {"city": [1]})
    assert runner.invoke(app, ["captions", "export", str(project / "a")]).exit_code == 0
    runner.invoke(app, ["index", "--collection", "stock"])  # an index of its own
    runner.invoke(
        app, ["captions", "export", str(project / "b"), "--collection", "stock"]
    )
    results = _results(project / "r.jsonl", _jobs(project / "a"))  # raw's keyframes
    raw_index = config.INDEX_DIR / "raw"
    before = {p.name: p.stat().st_mtime_ns for p in raw_index.iterdir()}
    res = runner.invoke(
        app,
        [
            "captions",
            "import",
            str(results),
            "--name",
            "q",
            "--collection",
            "stock",
            "--dry-run",
        ],
    )
    assert "0 valid" in res.output
    assert "belong to 'raw', not 'stock': try --collection raw" in res.output
    # raw's index was only read: no file added or changed
    assert {p.name: p.stat().st_mtime_ns for p in raw_index.iterdir()} == before
