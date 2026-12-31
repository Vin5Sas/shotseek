"""The app's own preferences: theme, window layout, recent-search count.

Kept in data/cache/ui.json (readable only by you), not in the system's settings
store, so `shotseek uninstall` removes them with the rest of the data folder and
nothing is left in ~/Library or the Windows registry. Read as data only: a damaged
or unexpected value falls back to its default.
"""

import base64
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from shotseek import config, history

THEMES = ("dark", "light", "system")
THUMB_BUDGETS_MB = (32, 2048)  # allowed range for the thumbnail memory limit
TOP_RANGE = (5, 500)
BENCH_IMAGES_RANGE = (0, 2000)
MAX_PATH_CHARS = 1024
FILE_NAME = "ui.json"
MAX_FILE_BYTES = 64 * 1024
MAX_HISTORY = 20


def path() -> Path:
    return config.CACHE_DIR / FILE_NAME


PLAYER_CHOICES = ("auto", "system", "iina", "vlc", "mpv")


@dataclass
class Prefs:
    theme: str = "dark"
    geometry: bytes = b""  # window size and position (Qt's saveGeometry)
    window_state: bytes = b""  # toolbars and docks (Qt's saveState)
    splitters: dict[str, list[int]] = field(default_factory=dict)  # pane sizes
    tab: int = 0
    history_limit: int = history.LIMIT
    collections: list[str] = field(default_factory=list)  # ticked in the Search sidebar
    top: int = 30  # results per search in the app
    thumb_budget_mb: int = 128  # memory for decoded thumbnails
    group_by_collection: bool = False  # Search: one section per collection
    one_per_clip: bool = False  # Search: show each clip's best shot only
    player: str = "auto"  # "auto", "system" or a player key (ui/player.py)
    dev_mode: bool = False  # Bench tab and 👍/👎 on search results
    bench_descriptions: str = ""  # last files used on the Bench tab
    bench_titles: str = ""
    bench_manifest: str = ""
    bench_images: int = 40
    bench_collections: list[str] = field(default_factory=list)

    @classmethod
    def load(cls) -> "Prefs":
        prefs = cls()
        try:
            file = path()
            if file.stat().st_size > MAX_FILE_BYTES:
                return prefs
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return prefs
        if not isinstance(data, dict):
            return prefs
        if data.get("theme") in THEMES:
            prefs.theme = data["theme"]
        prefs.geometry = _bytes(data.get("geometry"))
        prefs.window_state = _bytes(data.get("window_state"))
        splitters = data.get("splitters")
        if isinstance(splitters, dict):
            prefs.splitters = {
                k: v
                for k, v in splitters.items()
                if isinstance(k, str)
                and len(k) <= 64
                and isinstance(v, list)
                and 0 < len(v) <= 8
                and all(isinstance(n, int) and 0 <= n <= 100_000 for n in v)
            }
        tab = data.get("tab")
        if isinstance(tab, int) and 0 <= tab < 20:
            prefs.tab = tab
        names = data.get("collections")
        if isinstance(names, list) and len(names) <= 100:
            prefs.collections = [
                n for n in names if isinstance(n, str) and 0 < len(n) <= 64
            ]
        prefs.top = _int(data.get("top"), *TOP_RANGE, prefs.top)
        prefs.thumb_budget_mb = _int(
            data.get("thumb_budget_mb"), *THUMB_BUDGETS_MB, prefs.thumb_budget_mb
        )
        if isinstance(data.get("group_by_collection"), bool):
            prefs.group_by_collection = data["group_by_collection"]
        if isinstance(data.get("one_per_clip"), bool):
            prefs.one_per_clip = data["one_per_clip"]
        if data.get("player") in PLAYER_CHOICES:
            prefs.player = data["player"]
        if isinstance(data.get("dev_mode"), bool):
            prefs.dev_mode = data["dev_mode"]
        for key in ("bench_descriptions", "bench_titles", "bench_manifest"):
            value = data.get(key)
            if isinstance(value, str) and len(value) <= MAX_PATH_CHARS:
                setattr(prefs, key, value)
        prefs.bench_images = _int(
            data.get("bench_images"), *BENCH_IMAGES_RANGE, prefs.bench_images
        )
        bench_names = data.get("bench_collections")
        if isinstance(bench_names, list) and len(bench_names) <= 100:
            prefs.bench_collections = [
                n for n in bench_names if isinstance(n, str) and 0 < len(n) <= 64
            ]
        limit = data.get("history_limit")
        if (
            isinstance(limit, int)
            and not isinstance(limit, bool)
            and 0 <= limit <= MAX_HISTORY
        ):
            prefs.history_limit = limit
        return prefs

    def save(self) -> None:
        data = {
            "theme": self.theme,
            "geometry": base64.b64encode(self.geometry).decode("ascii"),
            "window_state": base64.b64encode(self.window_state).decode("ascii"),
            "splitters": self.splitters,
            "tab": self.tab,
            "history_limit": self.history_limit,
            "collections": self.collections,
            "top": self.top,
            "thumb_budget_mb": self.thumb_budget_mb,
            "group_by_collection": self.group_by_collection,
            "one_per_clip": self.one_per_clip,
            "player": self.player,
            "dev_mode": self.dev_mode,
            "bench_descriptions": self.bench_descriptions,
            "bench_titles": self.bench_titles,
            "bench_manifest": self.bench_manifest,
            "bench_images": self.bench_images,
            "bench_collections": self.bench_collections,
        }
        file = path()
        file.parent.mkdir(parents=True, exist_ok=True)
        # mkstemp: created readable by you only; the rename swaps files in one step
        fd, tmp = tempfile.mkstemp(
            dir=file.parent, prefix=f".{file.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, file)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise


def _int(value, low: int, high: int, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and low <= value <= high:
        return value
    return default


def _bytes(value) -> bytes:
    if not isinstance(value, str) or len(value) > 16 * 1024:
        return b""
    try:
        return base64.b64decode(value, validate=True)
    except ValueError:
        return b""
