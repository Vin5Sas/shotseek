"""Estimates before long jobs and progress with time left while they run.

Speeds are remembered per machine in data/cache/speed.json (bytes of video ingested per
second, keyframes embedded per second per model), so the next estimate starts from how
fast *this* computer was last time. The first run of a kind has no history: its estimate
appears after the first item, from the speed measured so far.
"""

import json
import os
import time
from pathlib import Path

from shotseek import config

SMOOTHING = 0.5  # weight of the newest run in the remembered speed


def _speed_file() -> Path:
    return config.CACHE_DIR / "speed.json"


def remembered(kind: str) -> float | None:
    try:
        data = json.loads(_speed_file().read_text(encoding="utf-8"))
        value = data.get(kind)
    except (OSError, ValueError, AttributeError):
        return None
    return float(value) if isinstance(value, (int, float)) and value > 0 else None


def remember(kind: str, units: float, seconds: float) -> None:
    """Fold one run's speed into the remembered one (ignored for tiny runs)."""
    if units <= 0 or seconds < 1:
        return
    path = _speed_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        data = {}
    speed = units / seconds
    old = data.get(kind)
    if isinstance(old, (int, float)) and old > 0:
        speed = SMOOTHING * speed + (1 - SMOOTHING) * old
    data[kind] = speed
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def duration(seconds: float) -> str:
    """Rounded and readable: 'under a minute', 'about 9 min', 'about 1 h 20 min'."""
    if seconds < 60:
        return "under a minute"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min"
    hours, rest = divmod(minutes, 60)
    rest = round(rest / 5) * 5
    return f"about {hours} h" + (f" {rest} min" if rest else "")


def estimate(kind: str, units: float) -> str:
    """'about 9 min (from this machine's recent speed)' or a first-run note."""
    speed = remembered(kind)
    if speed is None:
        return (
            "no estimate yet (first run of this kind: one appears after the first item)"
        )
    return f"{duration(units / speed)} (from this machine's recent speed)"


class Tracker:
    """Time left for a job measured in units (bytes, keyframes...)."""

    def __init__(self, kind: str, total: float):
        self.kind, self.total = kind, total
        self.done = 0.0
        self.start = time.perf_counter()
        self.history = remembered(kind)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def advance(self, units: float) -> None:
        self.done += units

    def speed(self) -> float | None:
        live = self.done / self.elapsed if self.done and self.elapsed > 0.5 else None
        if live and self.history:  # trust the live speed more as the job goes on
            share = min(1.0, self.done / max(self.total, 1) * 4)
            return share * live + (1 - share) * self.history
        return live or self.history

    def left(self) -> str:
        speed = self.speed()
        remaining = max(self.total - self.done, 0)
        if not remaining:
            return "done"
        if not speed:
            return "estimating..."
        return f"{duration(remaining / speed)} left"

    def finish(self) -> None:
        remember(self.kind, self.done, self.elapsed)
