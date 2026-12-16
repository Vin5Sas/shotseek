"""Query parsing, exclusions, prompt templates and scoring with negatives."""

import numpy as np
import pytest
from helpers import FakeEmbedder, write_ingest_tables
from typer.testing import CliRunner

from shotseek import config, embed, query, store
from shotseek.cli import app

runner = CliRunner()

# --- parsing -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "describe", "exclude"),
    [
        ("red and yellow merry-go-round", "red and yellow merry-go-round", []),
        (
            "black and white yin-yang symbol -text",
            "black and white yin-yang symbol",
            ["text"],
        ),
        ('a forest -"snow covered peaks"', "a forest", ["snow covered peaks"]),
        ("temperature -20 degrees", "temperature -20 degrees", []),
        ("a well - lit room", "a well - lit room", []),
        ("forest -snow, -volcano.", "forest", ["snow", "volcano"]),
        ("-snow forest", "forest", ["snow"]),
        (
            "caf\u00e9 -cr\u00e8me",
            "caf\u00e9",
            ["cr\u00e8me"],
        ),  # accented letters count as letters
        ("-snow", "", ["snow"]),
    ],
)
def test_parse_query(typed, describe, exclude):
    parsed = query.parse_query(typed)
    assert parsed.describe == describe
    assert parsed.exclude == exclude


def test_flag_values_split_and_deduplicate():
    parsed = query.parse_query(
        "a lush forest -Snow", ["snow, volcano", "desert", " , "]
    )
    assert parsed.exclude == ["Snow", "volcano", "desert"]  # 'snow' already present
    assert parsed.summary() == (
        'describe: "a lush forest" | exclude: "Snow", "volcano", "desert"'
    )


# --- templates -----------------------------------------------------------------------------


class SpyEmbedder(FakeEmbedder):
    """Records the exact prompts sent to the model."""

    def __init__(self):
        super().__init__("clip-b32")
        self.prompts = []

    def encode_text(self, texts):
        self.prompts += list(texts)
        return super().encode_text(texts)


def test_templates_only_for_short_queries():
    spy = SpyEmbedder()
    long = (
        "a misty pine forest at dawn with sunbeams between the tall trees"  # 12 words
    )
    vectors = query.embed_texts(spy, ["bonfire", long])
    assert spy.prompts == [t.format("bonfire") for t in query.TEMPLATES] + [long]
    assert vectors.shape == (2, 512)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)

    spy.prompts = []
    query.embed_texts(spy, ["bonfire"], templates=False)
    assert spy.prompts == ["bonfire"]
    assert query.embed_texts(spy, []).shape == (0, 512)


# --- scoring with negatives ----------------------------------------------------------------


def _unit(rows):
    v = np.asarray(rows, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _reference(vectors, q, negs, weight):
    """The scoring rule written out plainly, to check the chunked implementation."""
    v = vectors.astype(np.float32)
    pos = v @ (q / np.linalg.norm(q))
    neg = v @ _unit(negs).T
    excess = np.maximum(neg - np.median(neg, axis=0), 0).max(axis=1)
    return pos - weight * excess


def test_negatives_push_matching_shots_down():
    # axis 0 = "forest", axis 1 = "snow", axis 2 = something else
    vectors = _unit([[1.0, 0.6, 0.0], [0.8, 0.0, 0.6]]).astype(np.float16)
    index = store.MatrixIndex(vectors, np.array([10, 20]))
    forest, snow = np.array([1.0, 0, 0]), np.array([[0, 1.0, 0]])
    _, plain = index.search(forest, 2)
    assert list(plain) == [10, 20]  # the snowy forest matches "forest" best
    scores, steered = index.search(forest, 2, snow, 1.0, "excess")
    assert list(steered) == [20, 10]  # excluding snow puts the other forest first
    # snowy forest: 0.857 - 1.0 x (0.514 - median 0.257) = 0.600
    assert scores[1] == pytest.approx(0.857 - (0.514 - 0.257), abs=2e-3)
    _, ignored = index.search(forest, 2, snow, 0.0, "excess")
    assert list(ignored) == [10, 20]  # weight 0: negatives have no effect


def test_only_similarity_above_the_typical_level_is_penalised():
    rng = np.random.default_rng(3)
    vectors = _unit(rng.normal(size=(200, 16))).astype(np.float32)
    q, negs = rng.normal(size=16), rng.normal(size=(1, 16))
    index = store.MatrixIndex(vectors, np.arange(200))
    index.chunk_rows = 32  # many chunks
    scores, ids = index.search(q, 200, negs, 1.0, "excess")
    expected = _reference(vectors, q, negs, 1.0)
    assert np.allclose(scores, expected[ids], atol=1e-5)
    plain = vectors @ (q / np.linalg.norm(q))
    neg = vectors @ _unit(negs)[0]
    below = neg <= np.median(neg)
    assert np.allclose(expected[below], plain[below])  # typical shots lose nothing


def test_strongest_negative_counts_not_the_sum():
    rng = np.random.default_rng(4)
    vectors = _unit(rng.normal(size=(50, 8))).astype(np.float32)
    q, negs = rng.normal(size=8), rng.normal(size=(3, 8))  # three exclusions
    scores, ids = store.MatrixIndex(vectors, np.arange(50)).search(
        q, 50, negs, 1.0, "excess"
    )
    assert np.allclose(scores, _reference(vectors, q, negs, 1.0)[ids], atol=1e-5)


# --- the search command --------------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(tmp_path / "ingest" / "raw", {"beach": [1], "forest": [1]})
    assert runner.invoke(app, ["index"]).exit_code == 0
    return tmp_path


def test_search_shows_what_it_understood(project):
    result = runner.invoke(app, ["search", "beach -forest", "--not", "snow, volcano"])
    assert result.exit_code == 0, result.output
    assert 'describe: "beach" | exclude: "forest", "snow", "volcano"' in result.output


def test_search_needs_something_to_describe(project):
    result = runner.invoke(app, ["search", "--", "-forest"])
    assert result.exit_code == 1
