"""Recent searches, for the desktop app's search bar.

Kept in one small JSON file in the data folder (data/cache/history.json), readable
only by you, and never sent anywhere. The newest search comes first; repeating a
search moves it back to the top instead of adding a copy. The file is read as data
only: anything malformed or oversized is ignored, never trusted.

Remove one entry with remove(), all of them with clear() (which deletes the file),
or switch history off by keeping limit=0. `shotseek uninstall` removes the file with
the rest of the data folder.
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from shotseek import config

LIMIT = 5  # searches kept
MAX_FILE_BYTES = 64 * 1024
MAX_TEXT = 500  # characters per text value
MAX_ITEMS = 20  # values per list (exclusions, images, collections)
FILE_NAME = "history.json"


@dataclass(frozen=True)
class Entry:
    """One search: what was typed, what was left out, example images, collections."""

    text: str = ""
    exclude: tuple[str, ...] = field(default_factory=tuple)
    images: tuple[str, ...] = field(default_factory=tuple)
    collections: tuple[str, ...] = field(default_factory=tuple)

    def is_empty(self) -> bool:
        return not (self.text.strip() or self.exclude or self.images)

    def same_search(self, other: "Entry") -> bool:
        """True if both would run the same search (case and order don't matter)."""
        return _key(self) == _key(other)

    def to_json(self) -> dict:
        return {
            "text": self.text,
            "exclude": list(self.exclude),
            "images": list(self.images),
            "collections": list(self.collections),
        }


def _key(e: Entry) -> tuple:
    def norm(values):
        return tuple(sorted(v.strip().casefold() for v in values))

    return (
        " ".join(e.text.split()).casefold(),
        norm(e.exclude),
        tuple(sorted(e.images)),
        norm(e.collections),
    )


def path() -> Path:
    """Where the history is kept (looked up each time, so tests can move it)."""
    return config.CACHE_DIR / FILE_NAME


def _clean_list(value) -> tuple[str, ...] | None:
    if not isinstance(value, list) or len(value) > MAX_ITEMS:
        return None
    if not all(isinstance(v, str) and 0 < len(v) <= MAX_TEXT for v in value):
        return None
    return tuple(value)


def _from_json(item) -> Entry | None:
    """An Entry from one stored item, or None if anything about it looks wrong."""
    if not isinstance(item, dict):
        return None
    text = item.get("text", "")
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        return None
    lists = [_clean_list(item.get(k, [])) for k in ("exclude", "images", "collections")]
    if None in lists:
        return None
    entry = Entry(text, *lists)
    return None if entry.is_empty() else entry


def load(limit: int = LIMIT) -> list[Entry]:
    """The saved searches, newest first. A missing or damaged file means no history."""
    file = path()
    try:
        if file.stat().st_size > MAX_FILE_BYTES:
            return []
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    entries = [e for e in map(_from_json, data) if e is not None]
    return entries[: max(limit, 0)]


def _save(entries: list[Entry]) -> None:
    file = path()
    file.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps([e.to_json() for e in entries], ensure_ascii=False, indent=1)
    # mkstemp creates the file readable and writable by you only (0600); the rename
    # replaces the old file in one step, so a crash never leaves half a file.
    fd, tmp = tempfile.mkstemp(dir=file.parent, prefix=f".{file.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, file)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _fits(entry: Entry) -> Entry | None:
    """The entry if it can be stored as given (too long or too many values: skipped)."""
    return _from_json(entry.to_json())


def add(entry: Entry, limit: int = LIMIT) -> list[Entry]:
    """Put a search at the top of the history; returns the new history.

    limit <= 0 means history is off: nothing is kept and any saved file is deleted.
    """
    if limit <= 0:
        clear()
        return []
    entries = load(limit)
    stored = _fits(entry)
    if stored is None:  # empty, or too long to keep: history unchanged
        return entries
    entries = [stored] + [e for e in entries if not e.same_search(stored)]
    entries = entries[:limit]
    _save(entries)
    return entries


def remove(index: int, limit: int = LIMIT) -> list[Entry]:
    """Forget one search (0 = newest); returns the new history."""
    entries = load(limit)
    if 0 <= index < len(entries):
        del entries[index]
        if entries:
            _save(entries)
        else:
            clear()
    return entries


def clear() -> None:
    """Forget every search: the history file is deleted."""
    path().unlink(missing_ok=True)
