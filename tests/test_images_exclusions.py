"""Safe image loading, image and "like" queries, and the exclusion-rule evaluation."""

import csv

import numpy as np
import pytest
from helpers import FakeEmbedder, write_ingest_tables
from PIL import Image
from typer.testing import CliRunner

from shotseek import config, embed, evaluate, query, store
from shotseek.cli import app

runner = CliRunner()

# --- loading query images ------------------------------------------------------------------


def test_large_image_is_shrunk_on_load(tmp_path):
    path = tmp_path / "big.jpg"
    Image.new("RGB", (4000, 3000), "orange").save(path, quality=80)
    image = embed.load_image(path)
    assert image.size == (640, 480)  # short edge 480, shape kept
    assert image.mode == "RGB"


def test_phone_orientation_tag_is_applied(tmp_path):
    path = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # EXIF Orientation: "rotate 90 degrees to display"
    Image.new("RGB", (800, 600), "blue").save(path, exif=exif)
    assert embed.load_image(path).size == (480, 640)  # upright: now portrait


def test_oversized_image_is_refused_before_decoding(tmp_path, monkeypatch):
    path = tmp_path / "huge.png"
    Image.new("RGB", (300, 300)).save(path)
    monkeypatch.setattr(embed, "MAX_PIXELS", 50_000)
    with pytest.raises(embed.EmbedError, match="too large"):
        embed.load_image(path)


def test_small_image_is_not_enlarged(tmp_path):
    path = tmp_path / "small.png"
    Image.new("RGB", (320, 180)).save(path)
    assert embed.load_image(path).size == (320, 180)


# --- combining query parts -----------------------------------------------------------------


def test_parse_like():
    assert query.parse_like("clip.mp4@3") == ("clip.mp4", 3)
    assert query.parse_like("clip.mp4") == ("clip.mp4", None)
    assert query.parse_like("odd@name.mp4") == ("odd@name.mp4", None)


def test_combine_gives_each_part_an_equal_vote():
    out = query.combine([np.array([2.0, 0, 0]), np.array([0, 5.0, 0])])
    assert np.allclose(out, [2**-0.5, 2**-0.5, 0])
    with pytest.raises(ValueError):
        query.combine([])


# --- exclusion rules -----------------------------------------------------------------------


def test_whole_rule_subtracts_the_full_similarity():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(40, 8)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    q, neg = rng.normal(size=8), rng.normal(size=(2, 8))
    scores, ids = store.MatrixIndex(v, np.arange(40)).search(q, 40, neg, 0.7, "whole")
    neg_unit = neg / np.linalg.norm(neg, axis=1, keepdims=True)
    expected = v @ (q / np.linalg.norm(q)) - 0.7 * (v @ neg_unit.T).max(axis=1)
    assert np.allclose(scores, expected[ids], atol=1e-5)
    with pytest.raises(store.StoreError, match="unknown negative mode"):
        store.MatrixIndex(v, np.arange(40)).search(q, 5, neg, 1.0, "half")


def test_average_precision_arithmetic():
    assert evaluate.average_precision(["a", "x", "b"], {"a", "b"}) == pytest.approx(
        (1 / 1 + 2 / 3) / 2
    )
    assert evaluate.average_precision(["x", "y"], {"a"}) == 0.0


def test_exclusion_queries_need_both_cases():
    tags = {"1": {"forest", "snow"}, "2": {"forest"}, "3": {"snow"}, "4": {"beach"}}
    pairs = {(q.include, q.exclude): q for q in evaluate.exclusion_queries(tags)}
    assert set(pairs) == {("forest", "snow"), ("snow", "forest")}
    assert pairs[("forest", "snow")].relevant == {"2"}
    assert pairs[("forest", "snow")].excluded == {"1", "3"}


# --- the commands ----------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    clips = {"beach": [1], "forest": [1, 1], "snow": [1]}
    write_ingest_tables(tmp_path / "ingest" / "raw", clips)
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "description", "subjects"])
        w.writerow(["beach.mp4", "beach", "beach;water"])
        w.writerow(["forest.mp4", "forest", "forest;tree"])
        w.writerow(["snow.mp4", "snow", "forest;snow;tree"])
    monkeypatch.setattr(config, "MANIFEST", manifest)
    assert runner.invoke(app, ["index"]).exit_code == 0
    return tmp_path


def test_search_with_an_image(project):
    picture = (
        project / "beach" / "reference.jpg"
    )  # the fake model reads the folder name
    result = runner.invoke(app, ["search", "--image", str(picture), "--top", "1"])
    assert result.exit_code == 0, result.output
    assert "like: 1 image(s)" in result.output and "beach.mp4" in result.output


def test_search_like_a_result(project):
    result = runner.invoke(app, ["search", "--like", "forest.mp4@2", "--top", "3"])
    assert result.exit_code == 0, result.output
    shown = [line for line in result.output.splitlines() if ".mp4  shot" in line]
    assert "forest.mp4  shot 1" in shown[0]  # the other shot of the same clip first
    assert not any("forest.mp4  shot 2" in line for line in shown)  # the example itself
    whole = runner.invoke(app, ["search", "--like", "forest.mp4", "--top", "3"])
    assert "forest.mp4" not in whole.output.split("result(s)")[1]  # whole clip left out
    missing = runner.invoke(app, ["search", "--like", "nope.mp4"])
    assert missing.exit_code == 1


def test_search_needs_some_input(project):
    assert runner.invoke(app, ["search"]).exit_code == 1


def test_evaluate_exclusions_compares_rules(project):
    result = runner.invoke(app, ["evaluate", "--exclusions"])
    assert result.exit_code == 0, result.output
    assert "'A, not B' queries" in result.output
    rules = [
        line.split()[0]
        for line in result.output.splitlines()
        if line.strip()[:5] in ("none ", "exces", "whole")
    ]
    assert rules.count("excess") == 3 and rules.count("whole") == 3
