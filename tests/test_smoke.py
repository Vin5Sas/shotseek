"""M0 smoke tests: the package imports, config resolves, the CLI runs."""

from typer.testing import CliRunner

import shotseek
from shotseek import config
from shotseek.cli import app


def test_version():
    assert shotseek.__version__


def test_paths_resolve():
    assert config.ROOT.is_dir()
    assert config.DATA_DIR.is_absolute()
    assert config.HF_HOME.is_absolute()


def test_pick_device():
    assert config.pick_device() in config.VALID_DEVICES


def test_forced_device(monkeypatch):
    monkeypatch.setenv("SHOTSEEK_DEVICE", "cpu")
    assert config.pick_device() == "cpu"


def test_cli_help():
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "doctor" in result.output


def test_doctor_runs():
    # Exit code 1 is allowed (e.g. ffmpeg missing on CI); it must not crash.
    result = CliRunner().invoke(app, ["doctor"])
    assert result.exit_code in (0, 1), result.output
