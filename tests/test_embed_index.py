"""Weight lookup (no downloads), atomic keyframe writes, and the index/search commands.

The commands run with a fake embedder, so no model, torch or GPU is needed.
"""

import importlib.util
import os

import numpy as np
import pytest
from helpers import FakeEmbedder, write_ingest_tables
from typer.testing import CliRunner

from shotseek import config, embed, keyframes
from shotseek.cli import app

runner = CliRunner()

# --- weight lookup -------------------------------------------------------------------------


@pytest.fixture
def hf_home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HF_HOME", tmp_path / "models")
    monkeypatch.setattr(embed, "_from_hf_cache", lambda spec: None)  # empty HF cache
    return tmp_path / "models"


def test_missing_weights_explain_how_to_download(hf_home):
    spec = embed.get_spec("clip-b32")
    with pytest.raises(embed.EmbedError) as err:
        embed.find_weights(spec)
    message = str(err.value)
    assert "does not download" in message
    assert f"hf download {spec.repo} {spec.files[0]}" in message
    assert str(spec.manual_dir) in message


def test_manual_folder_is_found(hf_home):
    spec = embed.get_spec("clip-l14")
    assert spec.manual_dir.name == "clip-vit-l-14-laion2b-s32b-b82k"
    spec.manual_dir.mkdir(parents=True)
    weights = spec.manual_dir / "open_clip_pytorch_model.safetensors"
    weights.write_bytes(b"x")
    assert embed.find_weights(spec) == weights


def test_a_models_path_in_settings_comes_first(hf_home, tmp_path, monkeypatch):
    spec = embed.get_spec("clip-b32")
    spec.manual_dir.mkdir(parents=True)
    (spec.manual_dir / spec.files[0]).write_bytes(b"x")  # also present: not used
    shared = tmp_path / "shared models" / "b32.safetensors"
    shared.parent.mkdir()
    shared.write_bytes(b"x")
    monkeypatch.setitem(config.MODEL_WEIGHTS, "clip-b32", shared)
    monkeypatch.setitem(config.SOURCES, "models.clip-b32", (shared, "shotseek.toml"))
    assert embed.find_weights(spec) == shared
    status = embed.weights_status("clip-b32")
    assert (status.path, status.found_in) == (shared, "shotseek.toml")
    # set but missing: an error that says where it was set, not a silent fallback
    shared.unlink()
    with pytest.raises(embed.EmbedError, match="set in shotseek.toml isn't there"):
        embed.find_weights(spec)
    assert embed.weights_status("clip-b32").path is None


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_a_symlink_in_the_manual_folder_works(hf_home, tmp_path):
    spec = embed.get_spec("clip-b32")
    real = tmp_path / "elsewhere.safetensors"
    real.write_bytes(b"x")
    spec.manual_dir.mkdir(parents=True)
    (spec.manual_dir / spec.files[0]).symlink_to(real)
    assert embed.weights_status("clip-b32").found_in == "manual folder"


def test_weights_status_when_nothing_is_there(hf_home):
    status = embed.weights_status("clip-l14")
    assert status.path is None and "hf download" in status.problem


def test_only_safetensors_are_accepted(hf_home, tmp_path):
    pickled = tmp_path / "model.bin"
    pickled.write_bytes(b"x")
    with pytest.raises(embed.EmbedError, match="only .safetensors"):
        embed.find_weights(embed.get_spec("clip-b32"), pickled)
    with pytest.raises(embed.EmbedError, match="not found"):
        embed.find_weights(embed.get_spec("clip-b32"), tmp_path / "nope.safetensors")


def test_unknown_model_name():
    with pytest.raises(embed.EmbedError, match="known: clip-b32"):
        embed.get_spec("clip-xyz")


# --- atomic keyframe writes ----------------------------------------------------------------


def test_jpeg_rewrite_creates_a_fresh_file(tmp_path):
    pytest.importorskip("cv2")
    big = np.random.default_rng(0).integers(0, 255, (480, 853, 3), dtype=np.uint8)
    path = tmp_path / "s0001_k01.jpg"
    keyframes._write_jpeg(path, big, 85)
    first = os.stat(path)
    keyframes._write_jpeg(path, big[:240, :427], 85)  # smaller image, same name
    second = os.stat(path)
    assert second.st_size < first.st_size
    assert second.st_ino != first.st_ino  # a new file swapped in, not an overwrite
    assert list(tmp_path.glob(".*.tmp")) == []  # no temporary files left behind


# --- index and search commands -------------------------------------------------------------


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(
        tmp_path / "ingest" / "raw", {"bonfire": [2], "beach": [1, 1], "forest": [3]}
    )
    return tmp_path


def test_index_then_search(project):
    first = runner.invoke(app, ["index"])
    assert first.exit_code == 0, first.output
    assert "7 to embed with clip-b32+multicrop" in first.output
    assert "index ready: 7 vectors (float32)" in first.output

    again = runner.invoke(app, ["index"])  # incremental: nothing new to embed
    assert "0 to embed" in again.output

    found = runner.invoke(app, ["search", "beach", "--top", "3"])
    assert found.exit_code == 0, found.output
    lines = [
        line for line in found.output.splitlines() if line.strip()[:2] in ("1.", "2.")
    ]
    assert "beach.mp4" in lines[0] and "beach.mp4" in lines[1]  # both beach shots first


def test_compact_index(project):
    result = runner.invoke(app, ["index", "--compact"])
    assert result.exit_code == 0, result.output
    assert "(float16)" in result.output
    assert runner.invoke(app, ["search", "forest", "--compact"]).exit_code == 0


def test_search_picks_the_indexed_model(project, monkeypatch):
    runner.invoke(app, ["index", "--model", "clip-l14"])
    only = runner.invoke(app, ["search", "beach"])  # no --model: the only indexed one
    assert only.exit_code == 0, only.output

    runner.invoke(app, ["index"])  # now clip-b32 too
    several = runner.invoke(app, ["search", "beach"])
    assert several.exit_code == 1
    chosen = runner.invoke(app, ["search", "beach", "--model", "clip-b32"])
    assert chosen.exit_code == 0, chosen.output

    monkeypatch.setattr(config, "MODEL", "clip-l14")  # as if SHOTSEEK_MODEL=clip-l14
    assert runner.invoke(app, ["search", "beach"]).exit_code == 0


def test_search_before_index_explains(project):
    result = runner.invoke(app, ["search", "anything"])
    assert result.exit_code == 1


# --- the real model (runs only where open_clip and the B/32 weights are present) ------------


def _real_weights():
    if importlib.util.find_spec("open_clip") is None:
        pytest.skip("needs open_clip")
    try:
        return embed.find_weights(embed.get_spec("clip-b32"))
    except embed.EmbedError:
        pytest.skip("no local clip-b32 weights (expected on CI)")


def test_real_clip_matches_colours(tmp_path):
    _real_weights()
    from PIL import Image

    paths = []
    for colour in ("red", "blue"):
        path = tmp_path / f"{colour}.png"
        Image.new("RGB", (320, 240), colour).save(path)
        paths.append(path)
    model = embed.load_embedder("clip-b32")
    images, ok = model.encode_images(paths)
    texts = model.encode_text(["a plain red image", "a plain blue image"])
    assert ok == [0, 1] and images.shape == (2, 512) and images.dtype == np.float32
    assert np.allclose(np.linalg.norm(images, axis=1), 1.0, atol=1e-5)
    similarity = images @ texts.T  # rows: images, columns: texts
    assert similarity[0, 0] > similarity[0, 1] and similarity[1, 1] > similarity[1, 0]
