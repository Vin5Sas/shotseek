"""Opening a clip at the shot: which program, which arguments, and the fallback."""

import sys
from pathlib import Path

import pytest

from shotseek.ui import player


@pytest.fixture
def only(monkeypatch, tmp_path):
    """Pretend exactly these players are installed (as files in tmp_path)."""

    def install(*keys):
        found = {}
        for key in keys:
            exe = tmp_path / f"{key}-exe"
            exe.write_text("")
            found[key] = exe
        monkeypatch.setattr(player, "find", lambda p: found.get(p.key))
        return found

    return install


def test_vlc_gets_its_start_time_and_an_absolute_path(only, tmp_path):
    exe = only("vlc")["vlc"]
    clip = tmp_path / "-odd name.mp4"  # starts with '-': must not read as an option
    cmd = player.command("vlc", clip, 12.5)
    assert cmd == [str(exe), "--start-time=12.5", str(clip.resolve())]
    assert Path(cmd[-1]).is_absolute()


def test_each_player_has_its_own_option(only, tmp_path):
    only("vlc", "mpv", "iina")
    clip = tmp_path / "a.mp4"
    assert player.command("mpv", clip, 3)[1] == "--start=3"
    assert player.command("iina", clip, 0.04)[-1] == "--mpv-start=0.04"


def test_automatic_picks_the_first_installed_and_system_uses_none(only, tmp_path):
    only("mpv")
    clip = tmp_path / "a.mp4"
    assert player.command(player.AUTO, clip, 1)[1] == "--start=1"
    assert player.command(player.SYSTEM, clip, 1) is None
    assert "mpv (opens at the shot)" in player.describe(player.AUTO)


def test_nothing_installed_falls_back_to_the_default_player(only, tmp_path):
    only()
    assert player.command(player.AUTO, tmp_path / "a.mp4", 5) is None
    assert player.command("vlc", tmp_path / "a.mp4", 5) is None
    assert "default player" in player.describe(player.AUTO)


def test_find_looks_only_in_known_places(monkeypatch, tmp_path):
    monkeypatch.setattr(player.shutil, "which", lambda name: None)
    vlc = player.BY_KEY["vlc"]
    for prefix, places in vlc.places.items():
        if sys.platform.startswith(prefix):  # this system's install places
            assert all(Path(p).is_absolute() for p in places)
    assert player.find(player.Player("x", "X", {}, ("x",), lambda f, s: [])) is None


def test_open_clip_starts_the_player_detached_without_a_shell(
    only, tmp_path, monkeypatch
):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QProcess

    exe = only("vlc")["vlc"]
    started = []
    monkeypatch.setattr(
        QProcess,
        "startDetached",
        lambda prog, args: started.append((prog, args)) or (True, 1),
    )
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"x")
    assert player.open_clip(clip, 7, "vlc") == "player"
    assert started == [(str(exe), ["--start-time=7", str(clip.resolve())])]
