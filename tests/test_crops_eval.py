"""Crop geometry, view averaging, retrieval metrics and the evaluate command.

Pure functions and a fake embedder: no model, torch or GPU needed.
"""

import csv

import numpy as np
import pytest
from helpers import FakeEmbedder, write_ingest_tables
from typer.testing import CliRunner

from shotseek import config, embed, evaluate
from shotseek.cli import app

runner = CliRunner()

# --- crop geometry -------------------------------------------------------------------------


def _covers_every_pixel(boxes, width, height):
    covered = np.zeros((height, width), dtype=bool)
    for left, top, right, bottom in boxes:
        covered[top:bottom, left:right] = True
    return covered.all()


@pytest.mark.parametrize(
    ("size", "count"),
    [
        ((1920, 1080), 3),
        ((1080, 1920), 3),
        ((1920, 804), 4),
        ((4000, 800), 4),
        ((1000, 900), 1),
        ((640, 480), 3),
    ],
)
def test_crop_boxes_are_squares_covering_the_frame(size, count):
    width, height = size
    boxes = embed.crop_boxes(width, height)
    side = min(width, height)
    assert len(boxes) == count
    assert all(r - left == side and b - t == side for left, t, r, b in boxes)
    if count > 1 and max(size) / min(size) <= embed.MAX_CROPS:
        assert _covers_every_pixel(boxes, width, height)  # up to 4:1, nothing missed


def test_crop_boxes_16_9_positions():
    assert embed.crop_boxes(1920, 1080) == [
        (0, 0, 1080, 1080),
        (420, 0, 1500, 1080),
        (840, 0, 1920, 1080),
    ]
    assert embed.crop_boxes(1000, 900) == [(50, 0, 950, 900)]  # near square: centre


def test_pad_geometry_centres_the_frame():
    assert embed.pad_geometry(1920, 1080) == (1920, 0, 420)
    assert embed.pad_geometry(1080, 1920) == (1920, 420, 0)


def test_variant_names_round_trip():
    assert embed.variant_name("clip-b32", "center") == "clip-b32"
    assert embed.variant_name("clip-b32", "multicrop") == "clip-b32+multicrop"
    assert embed.split_variant("clip-l14+pad") == ("clip-l14", "pad")
    assert embed.split_variant("clip-l14") == ("clip-l14", "center")
    with pytest.raises(embed.EmbedError, match="unknown crop"):
        embed.variant_name("clip-b32", "zoom")


def test_average_views_groups_and_renormalises():
    views = np.array([[1, 0], [0, 1], [1, 0]], dtype=np.float32)
    out = embed.average_views(views, owners=[0, 0, 1], n=2)
    assert np.allclose(out[0], [2**-0.5, 2**-0.5])  # mean of two views, length 1
    assert np.allclose(out[1], [1, 0])  # a single view stays as it is


# --- metrics -------------------------------------------------------------------------------


def test_recall_and_mrr_arithmetic():
    ranks = [1, 2, None, 5]  # 4 queries; one never found
    assert evaluate.recall_at_k(ranks, 1) == 0.25
    assert evaluate.recall_at_k(ranks, 5) == 0.75
    assert evaluate.mean_reciprocal_rank(ranks) == pytest.approx(
        (1 + 0.5 + 0 + 0.2) / 4
    )
    assert evaluate.recall_at_k([], 5) == 0.0


def test_load_queries_checks_columns(tmp_path):
    path = tmp_path / "m.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "description"])
        w.writerow(["a.mp4", "a beach"])
        w.writerow(["b.mp4", ""])  # no query: skipped
    assert evaluate.load_queries(path, "description", "filename") == [
        ("a beach", "a.mp4")
    ]
    with pytest.raises(ValueError, match="no column 'caption'"):
        evaluate.load_queries(path, "caption", "filename")


# --- evaluate command ----------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(
        tmp_path / "ingest" / "raw", {"bonfire": [2], "beach": [1], "forest": [1]}
    )
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "description"])
        for name in ("bonfire", "beach", "forest", "missing"):
            w.writerow([f"{name}.mp4", name])  # the fake model matches text X to clip X
    monkeypatch.setattr(config, "MANIFEST", manifest)
    return tmp_path


def test_evaluate_reports_each_variant(project):
    assert runner.invoke(app, ["index"]).exit_code == 0  # default: multicrop
    assert runner.invoke(app, ["index", "--crop", "center"]).exit_code == 0
    result = runner.invoke(app, ["evaluate"])
    assert result.exit_code == 0, result.output
    assert "1 queries skipped" in result.output  # missing.mp4 isn't in the collection
    lines = {
        line.split()[0]: line.split()
        for line in result.output.splitlines()
        if line.startswith("clip-")
    }
    assert set(lines) == {"clip-b32", "clip-b32+multicrop"}
    assert lines["clip-b32"][1:] == ["3", "1.00", "1.00", "1.00", "1.000"]


def test_search_and_crop_selection(project):
    runner.invoke(app, ["index"])  # clip-b32+multicrop (the default)
    runner.invoke(app, ["index", "--crop", "pad"])
    auto = runner.invoke(app, ["search", "beach"])  # two crops: the default is chosen
    assert auto.exit_code == 0, auto.output
    chosen = runner.invoke(app, ["search", "beach", "--crop", "pad"])
    assert chosen.exit_code == 0, chosen.output
    runner.invoke(app, ["index", "--model", "clip-l14"])
    assert runner.invoke(app, ["search", "beach"]).exit_code == 1  # two models: ask
    assert runner.invoke(app, ["index", "--crop", "zoom"]).exit_code == 1


def test_describe_variant_names_the_crop():
    assert embed.describe_variant("clip-l14") == "clip-l14 (center crop)"
    assert embed.describe_variant("clip-b32+multicrop") == "clip-b32 (multicrop)"
