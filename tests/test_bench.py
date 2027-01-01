"""The test bench (M7): questions from files, robustness checks, judgments, saved runs.

Runs against the fake library of tests/helpers.py: collections raw (beach, forest,
snow, city) and stock (harbour, desert), and a fake model for which the text "beach"
and an image of the beach clip get the same vector.
"""

import json

import pytest
from helpers import build_library
from PIL import Image
from typer.testing import CliRunner

from shotseek import config, embed, testbench
from shotseek.cli import app

VARIANT = embed.variant_name(embed.DEFAULT_MODEL, embed.DEFAULT_CROP)


@pytest.fixture
def library(tmp_path, monkeypatch):
    return build_library(tmp_path, monkeypatch)


def _keys(corpus):
    """(collection, clip_id, shot, k, frame) of every keyframe."""
    out = []
    for c in corpus.collections:
        for row in c.conn.execute(
            "SELECT clip_id, shot_index, k, frame FROM keyframes ORDER BY 1, 2, 3"
        ):
            out.append((c.name, *row))
    return out


def _settings(**changes):
    base = {
        "collections": ["raw", "stock"],
        "model": embed.DEFAULT_MODEL,
        "crop": embed.DEFAULT_CROP,
        "image_samples": 0,
    }
    base.update(changes)
    return testbench.RunSettings(**base)


def test_clips_are_ranked_once_each_across_collections(library):
    with testbench.open_corpus(["raw", "stock"], VARIANT) as corpus:
        assert corpus.clip_count == 6
        embedder = embed.load_embedder(embed.DEFAULT_MODEL)
        vector = embedder.encode_text(["desert"])[0]
        ranked = testbench.rank_clips(corpus, vector)
    assert ranked[0][0] == ("stock", "desert")
    assert len(ranked) == 6  # city has 3 keyframes in 2 shots, still one entry
    assert len({k for k, _ in ranked}) == 6


def test_missing_index_or_variant_is_explained(library):
    with pytest.raises(testbench.BenchError, match="no index for collection 'nope'"):
        testbench.open_corpus(["nope"], VARIANT)
    with pytest.raises(testbench.BenchError, match="has no clip-l14"):
        testbench.open_corpus(["raw"], "clip-l14")
    with pytest.raises(testbench.BenchError, match="at least one"):
        testbench.open_corpus([], VARIANT)


def test_descriptions_file_one_keyframe_per_shot_and_bad_lines_skipped(
    library, tmp_path
):
    with testbench.open_corpus(["raw", "stock"], VARIANT) as corpus:
        lines = []
        for _, cid, shot, k, frame in _keys(corpus):
            lines.append(
                json.dumps(
                    {
                        "key": f"{cid}/{shot}/{k}/{frame}",
                        "query_short": cid,  # the fake model finds the clip by name
                        "query_specific": "beach" if cid != "beach" else "forest",
                        "description": "x" * (testbench.MAX_QUERY_CHARS + 1),
                    }
                )
            )
        lines += [
            "not json",
            json.dumps({"key": "../../etc", "query_short": "beach"}),
            json.dumps({"key": "zzz/1/1/1", "query_short": "beach"}),
            json.dumps({"key": "beach/1/1/60", "query_short": "be\u202ech"}),
        ]
        path = tmp_path / "desc.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        questions, report = testbench.load_descriptions(path, corpus)

    shots = 8  # beach 1, forest 2, snow 1, city 2, harbour 1, desert 1
    assert report.used == shots
    assert {q.source for q in questions} == {"desc_short", "desc_specific"}
    assert sum(q.source == "desc_short" for q in questions) == shots
    assert report.skipped["not valid JSON"] == 1
    assert report.skipped["missing or malformed key"] == 1
    assert report.skipped["clip not in these collections"] == 1
    # city shot 1 and desert's only shot have two keyframes each: the second ones are
    # skipped, as is the repeated beach key
    assert report.skipped["another keyframe of a shot already used"] == 3
    assert len(report.sha256) == 64


def test_text_with_hidden_or_control_characters_is_not_a_question():
    assert testbench._clean("beach") == "beach"
    assert testbench._clean("  two\n  lines ") == "two lines"
    assert testbench._clean("be\u202ech") is None
    assert testbench._clean("tab\x07bell") is None
    assert testbench._clean("zero\u200bwidth") is None
    assert testbench._clean(42) is None
    assert testbench._clean("") is None


def test_run_scores_each_source_and_lists_misses(library, tmp_path):
    with testbench.open_corpus(["raw", "stock"], VARIANT) as corpus:
        lines = [
            json.dumps(
                {
                    "key": f"{cid}/{shot}/{k}/{frame}",
                    "query_short": cid,
                    "query_specific": "beach",
                }
            )
            for _, cid, shot, k, frame in _keys(corpus)
        ]
    desc = tmp_path / "desc.jsonl"
    desc.write_text("\n".join(lines) + "\n", encoding="utf-8")
    titles = tmp_path / "titles.csv"
    titles.write_text(
        "file,title,credit\nbeach.mp4,beach,a\nharbour.mp4,harbour,b\n"
        "gone.mp4,anything,c\ndesert.mp4,,d\n",
        encoding="utf-8",
    )
    record = testbench.run(_settings(descriptions=desc, titles=titles))

    by_source = {r["source"]: r for r in record["sources"]}
    assert by_source["desc_short"]["recall"]["1"] == 1.0
    assert by_source["desc_short"]["mrr"] == 1.0
    # "beach" is right only for the beach clip's shot: 1 of 8 shots
    assert by_source["desc_specific"]["recall"]["1"] == pytest.approx(1 / 8, abs=1e-3)
    assert len(by_source["desc_specific"]["misses"]) == 7
    assert by_source["titles"]["questions"] == 2
    assert by_source["titles"]["recall"]["1"] == 1.0
    titles_input = next(i for i in record["inputs"] if i["source"] == "titles")
    assert titles_input["skipped"] == {
        "file not in these collections": 1,
        "empty or unusable text": 1,
    }
    assert record["phrasing"]["pairs"] == 8
    assert record["clips"] == 6
    lines = list(testbench.summary_lines(record, misses=3))
    assert any("desc_specific" in x and "R@" not in x for x in lines)
    assert any("not ranked first" in x for x in lines)


def test_manifest_matches_paths_and_reports_missing_columns(library, tmp_path):
    good = tmp_path / "gold.csv"
    good.write_text("filename,description\nsnow.mp4,snow\n", encoding="utf-8")
    record = testbench.run(_settings(manifest=good))
    assert record["sources"][0]["source"] == "manifest"
    assert record["sources"][0]["recall"]["1"] == 1.0
    bad = tmp_path / "bad.csv"
    bad.write_text("file,text\nsnow.mp4,snow\n", encoding="utf-8")
    with pytest.raises(testbench.BenchError, match="no column 'description'"):
        testbench.run(_settings(manifest=bad))


def test_oversized_or_missing_input_files_are_refused(library, tmp_path, monkeypatch):
    with pytest.raises(testbench.BenchError, match="no file"):
        testbench.run(_settings(titles=tmp_path / "missing.csv"))
    big = tmp_path / "big.jsonl"
    big.write_text("x" * 200, encoding="utf-8")
    monkeypatch.setattr(testbench, "MAX_FILE_BYTES", 100)
    with pytest.raises(testbench.BenchError, match="larger than"):
        testbench.run(_settings(descriptions=big))


def test_nothing_to_measure_is_an_error(library):
    with pytest.raises(testbench.BenchError, match="nothing to measure"):
        testbench.run(_settings(use_judgments=False))


def test_edited_keyframes_still_find_their_clip(library, tmp_path):
    with testbench.open_corpus(["raw", "stock"], VARIANT) as corpus:
        for c in corpus.collections:
            for (frame,) in c.conn.execute("SELECT keyframe FROM keyframes"):
                path = config.CACHE_DIR / frame
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 36), (200, 120, 40)).save(path)
    record = testbench.run(_settings(image_samples=5, use_judgments=False))
    images = record["images"]
    assert images["samples"] == 5
    assert set(images["edits"]) == set(testbench.IMAGE_EDITS)
    for result in images["edits"].values():
        assert result["images"] == 5
        assert result["recall_1"] == 1.0
    # the edited copies lived in a temporary folder that is gone again
    assert not any(config.CACHE_DIR.rglob("*darker*"))


def test_judgments_newest_wins_clear_forgets_and_junk_is_ignored(library):
    J = testbench.Judgment
    testbench.add_judgment(J("desert", "stock", "desert", "desert.mp4", "up"))
    testbench.add_judgment(J("desert", "raw", "beach", "beach.mp4", "up"))
    testbench.add_judgment(J("desert", "raw", "beach", "beach.mp4", "down"))
    testbench.add_judgment(J("snow", "raw", "snow", "snow.mp4", "up"))
    testbench.remove_judgment("snow", "raw", "snow")
    with open(testbench.judgments_file(), "a", encoding="utf-8") as fh:
        fh.write("garbage\n[1, 2]\n" + json.dumps({"query": 5}) + "\n")
    verdicts = testbench.load_judgments()
    assert verdicts == {
        ("desert", "stock", "desert"): "up",
        ("desert", "raw", "beach"): "down",
    }
    with pytest.raises(testbench.BenchError, match="verdict"):
        testbench.add_judgment(J("x", "raw", "beach", "beach.mp4", "maybe"))
    with pytest.raises(testbench.BenchError, match="empty"):
        testbench.add_judgment(J("\x00", "raw", "beach", "beach.mp4", "up"))


def test_judged_queries_are_rerun(library, monkeypatch):
    J = testbench.Judgment
    testbench.add_judgment(J("desert", "stock", "desert", "desert.mp4", "up"))
    testbench.add_judgment(J("desert", "raw", "beach", "beach.mp4", "down"))
    monkeypatch.setattr(testbench, "JUDGE_TOP", 1)
    record = testbench.run(_settings())
    judged = dict(record["judgments"])
    assert judged.pop("items") == [
        ["desert|raw|beach|down", 1],  # 1 = as it should be: out of the top 1
        ["desert|stock|desert|up", 1],
    ]
    assert judged == {
        "queries": 1,
        "liked": 1,
        "liked_in_top10": 1.0,
        "disliked": 1,
        "disliked_in_top10": 0.0,
    }
    # judgments about clips outside the chosen collections are left out
    record = testbench.run(_settings(collections=["raw"]))
    assert record["judgments"]["liked"] == 0
    assert record["judgments"]["disliked"] == 1


def test_runs_are_saved_never_overwritten_and_listed(library, tmp_path):
    record = {"settings": {"variant": "Clip B/32"}, "sources": []}
    first = testbench.save_run(record)
    second = testbench.save_run(record)
    assert first != second
    assert first.parent == testbench.runs_dir()
    assert not list(testbench.runs_dir().glob("*.tmp"))
    (testbench.runs_dir() / "notes.txt").write_text("x", encoding="utf-8")
    listed = testbench.list_runs()
    assert set(listed) == {first, second}
    assert testbench.load_run(first)["settings"]["variant"] == "Clip B/32"
    junk = testbench.runs_dir() / "20260101-000000_x.json"
    junk.write_text("[1]", encoding="utf-8")
    with pytest.raises(testbench.BenchError, match="not a run record"):
        testbench.load_run(junk)


def test_bench_commands(library, tmp_path):
    runner = CliRunner()
    titles = tmp_path / "titles.csv"
    titles.write_text("file,title\nbeach.mp4,beach\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "bench",
            "run",
            "--collection",
            "raw",
            "--collection",
            "stock",
            "--titles",
            str(titles),
            "--images",
            "0",
            "--note",
            "first try",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "titles" in result.output and "saved:" in result.output
    listed = runner.invoke(app, ["bench", "runs"])
    assert listed.exit_code == 0 and "first try" in listed.output
    name = testbench.list_runs()[0].name
    shown = runner.invoke(app, ["bench", "show", name])
    assert shown.exit_code == 0 and "titles" in shown.output
    for bad in ("../collections.toml", "nope.json"):
        refused = runner.invoke(app, ["bench", "show", bad])
        assert refused.exit_code == 1
    failed = runner.invoke(
        app, ["bench", "run", "--collection", "raw", "--titles", str(tmp_path / "x")]
    )
    assert failed.exit_code == 1
    unsaved = runner.invoke(
        app,
        ["bench", "run", "--collection", "raw", "--titles", str(titles), "--no-save"],
    )
    assert unsaved.exit_code == 0 and "saved:" not in unsaved.output


def test_group_questions_from_shared_title_words(library, tmp_path):
    titles = tmp_path / "titles.csv"
    titles.write_text(
        "file,title\n"
        "beach.mp4,sunny beach with water\n"
        "harbour.mp4,harbour water and boats\n"
        "snow.mp4,snowy forest\n"
        "forest.mp4,green forests in a close up video\n"
        "desert.mp4,christmas desert\n"
        "city.mp4,christmas city\n",
        encoding="utf-8",
    )
    record = testbench.run(_settings(titles=titles))
    groups = record["groups"]
    by_word = {g["query"]: g["clips"] for g in groups["groups"]}
    # forests -> forest (singular); christmas stays whole; "close", "video" are stop words
    assert by_word == {"water": 2, "forest": 2, "christmas": 2}
    assert groups["questions"] == 3
    assert 0.0 <= groups["map"] <= 1.0 and 0.0 <= groups["top5"] <= 1.0
    assert any("group questions" in line for line in testbench.summary_lines(record))


def test_group_questions_skip_words_naming_too_many_clips():
    qs = [
        testbench.Question(f"red thing {i}", frozenset({("c", str(i))}), "titles")
        for i in range(10)
    ]
    # "red" and "thing" name all 10 of 10 clips: more than the 20% limit
    assert testbench.group_questions(qs, corpus_size=10) == []
    # in a bigger library they're one question: the two words always come together
    assert [q.text for q in testbench.group_questions(qs, corpus_size=100)] == [
        "red thing"
    ]


def test_compare_warns_when_runs_are_not_comparable():
    def record(clips, sha, r1, note):
        return {
            "created": "2026-12-31T10:00:00",
            "settings": {
                "variant": "clip-b32",
                "collections": ["raw"],
                "templates": True,
                "note": note,
            },
            "clips": clips,
            "inputs": [{"source": "titles", "sha256": sha}],
            "sources": [
                {
                    "source": "titles",
                    "recall": {"1": r1, "5": 0.9, "10": 1.0},
                    "mrr": r1,
                }
            ],
            "groups": {"map": 0.5, "top5": 0.6},
            "images": None,
            "judgments": None,
        }

    same = list(
        testbench.compare_lines(record(10, "x", 0.5, "a"), record(10, "x", 0.75, "b"))
    )
    assert not any("!" in line for line in same)
    titles_line = next(line for line in same if line.strip().startswith("titles"))
    assert "+0.25" in titles_line
    assert any("group questions mAP" in line for line in same)
    differ = list(
        testbench.compare_lines(record(10, "x", 0.5, "a"), record(12, "y", 0.5, "b"))
    )
    assert any("different clips" in line for line in differ)
    assert any("different question files" in line for line in differ)


def test_delete_run_only_deletes_run_files_in_the_runs_folder(library):
    path = testbench.save_run({"settings": {"variant": "clip-b32"}, "sources": []})
    for bad in ("../judgments.jsonl", "notes.txt", "x/../../y.json"):
        with pytest.raises(testbench.BenchError, match="not a run file name"):
            testbench.delete_run(bad)
    testbench.delete_run(path.name)
    assert not path.exists()
    with pytest.raises(testbench.BenchError, match="no saved run"):
        testbench.delete_run(path.name)


def test_bench_compare_command(library, tmp_path):
    runner = CliRunner()
    titles = tmp_path / "titles.csv"
    titles.write_text("file,title\nbeach.mp4,beach\n", encoding="utf-8")
    args = ["bench", "run", "--collection", "raw", "--titles", str(titles)]
    assert runner.invoke(app, [*args, "--images", "0"]).exit_code == 0
    assert runner.invoke(app, [*args, "--images", "0", "--no-templates"]).exit_code == 0
    newer, older = (p.name for p in testbench.list_runs()[:2])
    result = runner.invoke(app, ["bench", "compare", older, newer])
    assert result.exit_code == 0, result.output
    assert "templates differ" in result.output and "titles" in result.output
    assert runner.invoke(app, ["bench", "compare", older, "../x.json"]).exit_code == 1


def test_group_questions_use_the_phrase_a_word_always_comes_in():
    def q(text, clip):
        return testbench.Question(text, frozenset({("c", clip)}), "titles")

    titles = [
        q("colorful tibetan prayer flags on hillside", "1"),
        q("colorful prayer flags fluttering", "2"),
        q("cozy cup by the window", "3"),
        q("jewelries on the display window", "4"),
        q("butterfly on flower", "5"),
        q("butterfly in garden", "6"),
    ]
    texts = [g.text for g in testbench.group_questions(titles, corpus_size=100)]
    assert "prayer flag" in texts and "prayer" not in texts and "flag" not in texts
    assert "window" not in texts  # setting, not subject
    assert "butterfly" in texts  # comes in different phrases: the word itself


def test_collection_order_does_not_change_a_run(library, tmp_path):
    titles = tmp_path / "titles.csv"
    titles.write_text("file,title\nbeach.mp4,beach\ndesert.mp4,desert\n", "utf-8")
    one = testbench.run(_settings(collections=["raw", "stock"], titles=titles))
    two = testbench.run(_settings(collections=["stock", "raw"], titles=titles))
    assert one["settings"]["collections"] == two["settings"]["collections"]
    assert one["sources"] == two["sources"]
    assert not any("!" in line for line in testbench.compare_lines(one, two))


def test_a_run_explains_itself_in_words(library, tmp_path):
    titles = tmp_path / "titles.csv"
    titles.write_text(
        "file,title\nbeach.mp4,beach\nharbour.mp4,harbour\nsnow.mp4,forest\n", "utf-8"
    )
    record = testbench.run(_settings(titles=titles))
    lines = list(testbench.summary_lines(record))
    assert lines[0] == "What this run says"
    said = " ".join(testbench.verdict_lines(record))
    assert "Puts the right clip first for" in said
    assert "of 3 questions" in said


def test_paired_change_separates_real_changes_from_noise():
    old = [0.5] * 40
    assert testbench.paired_change(old, [1.0] * 40)["verdict"] == "better"
    assert testbench.paired_change(old, [0.0] * 40)["verdict"] == "worse"
    assert testbench.paired_change(old, old)["verdict"] == "same"
    noisy = [0.5 + (0.3 if i % 2 else -0.3) for i in range(40)]
    assert testbench.paired_change(old, noisy)["verdict"] == "no real difference"
    assert testbench.paired_change(old[:5], old[:5])["verdict"] == "too few to tell"


def _record(ranks, note, seconds=1.0, ap=0.5):
    return {
        "created": "2027-01-01T10:00:00",
        "seconds": seconds,
        "settings": {
            "variant": "clip-b32",
            "collections": ["raw"],
            "templates": True,
            "note": note,
        },
        "clips": 50,
        "inputs": [{"source": "titles", "sha256": "x"}],
        "sources": [
            {
                "source": "titles",
                "questions": len(ranks),
                "recall": {"1": 0.5, "5": 0.9, "10": 1.0},
                "mrr": 0.5,
                "misses": [],
                "items": [[f"row {i}", f"q{i}", r] for i, r in enumerate(ranks)],
            }
        ],
        "groups": {
            "map": ap,
            "top5": 0.5,
            "groups": [{"query": f"g{i}", "ap": ap, "clips": 2} for i in range(12)],
        },
        "images": None,
        "judgments": None,
    }


def test_compare_gives_an_overall_verdict():
    a = _record([2] * 30, "A")
    better = _record([1] * 30, "B", ap=0.8)
    lines = list(testbench.compare_lines(a, better))
    assert any("Overall: B is BETTER" in x for x in lines)
    assert any("titles: B is better" in x for x in lines)
    worse = _record([5] * 30, "B")
    assert any("Overall: B is WORSE" in x for x in testbench.compare_lines(a, worse))
    mixed = _record([1] * 30, "B", ap=0.1)
    assert any("Overall: MIXED" in x for x in testbench.compare_lines(a, mixed))
    same = _record([2] * 30, "B", seconds=0.5)
    text = "\n".join(testbench.compare_lines(a, same))
    assert "NO REAL DIFFERENCE" in text and "B 0.5 s" in text


def test_compare_without_per_question_results_says_so():
    a, b = _record([2] * 30, "A"), _record([1] * 30, "B")
    for r in (a, b):
        del r["sources"][0]["items"]
        r["groups"] = None
    assert "No noise test" in " ".join(testbench.compare_lines(a, b))


def test_compare_names_the_measures_it_could_not_test():
    a, b = _record([2] * 30, "A"), _record([2] * 30, "B")
    del a["sources"][0]["items"]  # A was saved before per-question results
    text = "\n".join(testbench.compare_lines(a, b))
    assert "Based on 1 of 2 measures" in text
    assert (
        "not tested (a run saved before per-question results were kept): titles" in text
    )
