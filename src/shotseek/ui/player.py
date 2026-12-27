"""Open a clip in a video player, at the shot's start where the player allows it.

The system's default player (QuickTime, Films & TV, ...) can only be asked to open a
file, never to start at a time. A few players take a start time on their command
line, so when one is installed shotseek uses it:

    VLC   --start-time=<seconds>     macOS, Windows, Linux
    mpv   --start=<seconds>          macOS, Windows, Linux
    IINA  --mpv-start=<seconds>      macOS

Safety: only these known programs, found in their standard install places or by exact
name on PATH, are ever started; nothing typed by anyone becomes a command. The file
and the time go as separate arguments (no shell), the path is always absolute (so it
can't be read as an option), and the player runs on its own: quitting shotseek
doesn't close it, and closing the player is all that's needed to stop it.
"""

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

AUTO = "auto"
SYSTEM = "system"


@dataclass(frozen=True)
class Player:
    key: str
    label: str
    places: dict  # sys.platform prefix -> install paths to try
    names: tuple  # executable names to look for on PATH
    args: object  # (file: str, seconds: float) -> list[str]


def _seconds(s: float) -> str:
    return f"{max(0.0, s):.3f}".rstrip("0").rstrip(".") or "0"


def _program_files(*parts: str) -> list[str]:
    roots = [os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")]
    return [str(Path(r, *parts)) for r in roots if r]


PLAYERS = (
    Player(
        "iina",
        "IINA",
        {"darwin": ["/Applications/IINA.app/Contents/MacOS/iina-cli"]},
        (),
        lambda f, s: [f, f"--mpv-start={_seconds(s)}"],
    ),
    Player(
        "vlc",
        "VLC",
        {
            "darwin": ["/Applications/VLC.app/Contents/MacOS/VLC"],
            "win": _program_files("VideoLAN", "VLC", "vlc.exe"),
        },
        ("vlc",),
        lambda f, s: [f"--start-time={_seconds(s)}", f],
    ),
    Player(
        "mpv",
        "mpv",
        {"darwin": ["/Applications/mpv.app/Contents/MacOS/mpv"]},
        ("mpv",),
        lambda f, s: [f"--start={_seconds(s)}", f],
    ),
)
BY_KEY = {p.key: p for p in PLAYERS}


def find(player: Player) -> Path | None:
    """Where this player is installed, or None."""
    for prefix, paths in player.places.items():
        if sys.platform.startswith(prefix):
            for place in paths:
                if Path(place).is_file():
                    return Path(place)
    for name in player.names:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def installed() -> list[Player]:
    return [p for p in PLAYERS if find(p) is not None]


def command(choice: str, file: Path, seconds: float) -> list[str] | None:
    """The program and arguments for choice ("auto", "system" or a player key), or
    None to use the system's default player (which opens at the start)."""
    if choice == SYSTEM:
        return None
    candidates = installed() if choice == AUTO else [BY_KEY.get(choice)]
    for player in candidates:
        if player is None:
            continue
        program = find(player)
        if program is not None:
            return [str(program), *player.args(str(Path(file).resolve()), seconds)]
    return None


def describe(choice: str) -> str:
    """What choice will do on this computer, in a few words."""
    if choice == SYSTEM:
        return "your default player (opens at the start of the clip)"
    found = (
        installed() if choice == AUTO else [BY_KEY[choice]] if choice in BY_KEY else []
    )
    found = [p for p in found if find(p) is not None]
    if found:
        return f"{found[0].label} (opens at the shot)"
    return "your default player (opens at the start: no VLC, mpv or IINA found)"


def open_clip(file: Path, seconds: float, choice: str = AUTO) -> str:
    """Open file at seconds; returns which way it went ("player" or "system")."""
    from PySide6.QtCore import QProcess, QUrl
    from PySide6.QtGui import QDesktopServices

    cmd = command(choice, file, seconds)
    if cmd is not None:
        ok, _pid = QProcess.startDetached(cmd[0], cmd[1:])
        if ok:
            return "player"
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(file)))
    return "system"
