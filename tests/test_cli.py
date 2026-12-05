"""Command-line behaviour that is easy to get wrong: default paths and overwrites."""

import shutil
import subprocess

import pytest
from typer.testing import CliRunner

from shotseek import config
from shotseek.cli import app

runner = CliRunner()

CSV = "id,mood,link\nitem1,calm,https://x.org/1\nitem2,tense,https://x.org/2\nitem3,calm,https://x.org/3\n"


def test_init_schema_writes_next_to_csv_and_refuses_overwrite(tmp_path):
    csv_path = tmp_path / "clips.csv"
    csv_path.write_text(CSV, encoding="utf-8")
    first = runner.invoke(app, ["init-schema", str(csv_path)])
    assert first.exit_code == 0, first.output
    assert (tmp_path / "clips.schema.toml").is_file()
    second = runner.invoke(app, ["init-schema", str(csv_path)])
    assert second.exit_code == 1
    third = runner.invoke(app, ["init-schema", str(csv_path), "--force"])
    assert third.exit_code == 0


def test_validate_finds_schema_next_to_manifest(tmp_path):
    csv_path = tmp_path / "clips.csv"
    csv_path.write_text(CSV, encoding="utf-8")
    runner.invoke(app, ["init-schema", str(csv_path)])
    result = runner.invoke(
        app,
        ["validate", "--manifest", str(csv_path), "--media", str(tmp_path / "none")],
    )
    assert result.exit_code == 0, result.output


def test_shipped_synth_spec_is_valid():
    from shotseek import synth

    spec = synth.load_spec(config.SHOT_TESTS_SYNTH_SPEC)
    assert spec.sequences


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_probe_save_uses_cache_folder(tmp_path, monkeypatch):
    clips = tmp_path / "my_clips"
    clips.mkdir()
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x36:rate=25",
            "-t",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(clips / "a.mp4"),
        ],
        check=True,
    )
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    result = runner.invoke(app, ["probe", "--media", str(clips), "--save"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "cache" / "probe_my_clips.csv").is_file()
