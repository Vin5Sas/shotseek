"""Collections registry: named folders of clips, kept in data/collections.toml.

The registry is a small TOML file that shotseek writes and you may also edit by hand:

    [collections.stock]
    path = "/Volumes/Footage/stock"
    exclude = ["**/proxies/**", "SEQ010/sh040/old_plates"]   # optional
    include = ["**/plates/**"]                                # optional

include/exclude are scan rules (see scan.py).

It is read with tomllib (data only) and written atomically. Registering or removing a
collection never touches the clips themselves, and removing one keeps its cached data.
"""

import json
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

from shotseek import config, scan

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MAX_FILE_BYTES = 1_000_000
HEADER = (
    "# Collections registered with shotseek: a name and the folder of clips it stands for.\n"
    "# Managed by `shotseek collections add|remove`; safe to edit by hand.\n"
    "# Removing an entry never deletes clips or cached data.\n"
)


class LibraryError(Exception):
    """A registry problem the user can fix (bad name, missing folder, overlap...)."""


def check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise LibraryError(
            f"invalid collection name {name!r}: use letters, digits, '.', '_' or '-' "
            "(up to 64 characters, starting with a letter or digit)"
        )
    return name


@dataclass(frozen=True)
class Entry:
    path: Path
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()


def _strings(path: Path, name: str, key: str, value) -> tuple[str, ...]:
    if value is None:
        return ()
    if not (isinstance(value, list) and all(isinstance(v, str) for v in value)):
        raise LibraryError(f"{path}: {name}.{key} must be a list of strings")
    try:
        for v in value:
            scan.compile_rule(v, key)
    except scan.RuleError as exc:
        raise LibraryError(f"{path}: {name}.{key}: {exc}") from None
    return tuple(value)


def load(path: Path | None = None) -> dict[str, Path]:
    """Registered collections, name -> folder."""
    return {name: e.path for name, e in load_entries(path).items()}


def load_entries(path: Path | None = None) -> dict[str, Entry]:
    """Registered collections with their rules. A missing file means none."""
    path = path or config.COLLECTIONS_FILE
    if not path.is_file():
        return {}
    if path.stat().st_size > MAX_FILE_BYTES:
        raise LibraryError(f"{path}: too large to be a collections registry")
    try:
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise LibraryError(f"{path}: not valid TOML: {exc}") from None
    out = {}
    for name, body in (doc.get("collections") or {}).items():
        if not isinstance(body, dict) or not isinstance(body.get("path"), str):
            raise LibraryError(f'{path}: collection {name!r} needs a path = "..." line')
        out[check_name(name)] = Entry(
            Path(body["path"]).expanduser(),
            _strings(path, name, "include", body.get("include")),
            _strings(path, name, "exclude", body.get("exclude")),
        )
    return out


def _toml_string(text: str) -> str:
    # JSON string escapes (\" \\ \n \uXXXX ...) are all valid TOML basic-string escapes.
    return json.dumps(text, ensure_ascii=False)


def save(entries: dict[str, Entry], path: Path | None = None) -> None:
    """Write the registry atomically and check that it reads back identically."""
    path = path or config.COLLECTIONS_FILE
    lines = [HEADER]
    for name in sorted(entries):
        e = entries[name]
        lines.append(f"\n[collections.{check_name(name)}]\n")
        lines.append(f"path = {_toml_string(str(e.path))}\n")
        for key in ("include", "exclude"):
            values = getattr(e, key)
            if values:
                lines.append(
                    f"{key} = [{', '.join(_toml_string(v) for v in values)}]\n"
                )
    text = "".join(lines)
    parsed = tomllib.loads(text).get("collections", {})
    expected = {
        n: (str(e.path), list(e.include), list(e.exclude)) for n, e in entries.items()
    }
    got = {
        n: (b["path"], b.get("include", []), b.get("exclude", []))
        for n, b in parsed.items()
    }
    if got != expected:
        raise LibraryError("internal error: registry did not read back identically")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".collections.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def add(name: str, folder: Path) -> Path:
    """Register a folder under a name; returns the stored absolute path."""
    check_name(name)
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise LibraryError(f"folder not found: {folder}")
    try:  # actually open it: permissions and macOS privacy rules only show up here
        with os.scandir(folder) as it:
            next(it, None)
    except OSError as exc:
        raise LibraryError(
            f"cannot open {folder}: {exc.strerror or exc}. {scan.permission_hint()}"
        ) from None
    data = config.DATA_DIR.resolve()
    # clip folders shotseek itself makes inside data/ are fine: the default clips
    # folder and the generated shot-detection test clips
    own_clips = (config.RAW_DIR.resolve(), config.SHOT_TESTS_DIR.resolve())
    if _inside(folder, data) and not any(_inside(folder, c) for c in own_clips):
        raise LibraryError(f"{folder} is inside shotseek's own data folder ({data})")
    entries = load_entries()
    if name in entries:
        raise LibraryError(
            f"collection {name!r} is already registered ({entries[name].path}); "
            f"remove it first to change its folder"
        )
    for other, entry in entries.items():
        other_path = entry.path.resolve()
        if other_path == folder:
            raise LibraryError(f"{folder} is already registered as {other!r}")
        if _inside(folder, other_path) or _inside(other_path, folder):
            raise LibraryError(
                f"{folder} overlaps collection {other!r} ({other_path}); clips would be "
                "processed twice. Register separate folders, or use one collection"
            )
    entries[name] = Entry(folder)
    save(entries)
    return folder


def remove(name: str) -> Path:
    """Forget a collection; returns the folder it pointed to. Nothing is deleted."""
    entries = load_entries()
    _require(entries, name)
    folder = entries.pop(name).path
    save(entries)
    return folder


def _require(entries: dict[str, Entry], name: str) -> Entry:
    if name not in entries:
        known = ", ".join(sorted(entries)) or "none"
        raise LibraryError(f"no registered collection {name!r} (registered: {known})")
    return entries[name]


def change_rules(
    name: str, kind: str, patterns: list[str], drop: bool = False
) -> Entry:
    """Add (or with drop=True remove) include/exclude patterns of a collection."""
    if kind not in ("include", "exclude"):
        raise ValueError(kind)
    entries = load_entries()
    entry = _require(entries, name)
    current = list(getattr(entry, kind))
    for raw in patterns:
        try:
            pattern = scan.normalize(raw, entry.path)
            scan.compile_rule(pattern, kind)
        except scan.RuleError as exc:
            raise LibraryError(str(exc)) from None
        if drop:
            if pattern not in current:
                raise LibraryError(f"{name} has no {kind} rule {pattern!r}")
            current.remove(pattern)
        elif pattern not in current:
            current.append(pattern)
    entries[name] = Entry(
        entry.path,
        tuple(current) if kind == "include" else entry.include,
        tuple(current) if kind == "exclude" else entry.exclude,
    )
    save(entries)
    return entries[name]


def rules_for(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(include, exclude) of a registered collection; ((), ()) if not registered."""
    entry = load_entries().get(name)
    return (entry.include, entry.exclude) if entry else ((), ())


def indexed() -> list[str]:
    """Collections that have an index on disk, registered or not."""
    if not config.INDEX_DIR.is_dir():
        return []
    return sorted(
        p.name for p in config.INDEX_DIR.iterdir() if (p / "shotseek.db").is_file()
    )


def check_folder_name(name: str) -> str:
    """Any collection name used as a folder under data/: no separators, no '..'."""
    if not name.strip() or name in (".", "..") or any(c in name for c in "/\\\0"):
        raise LibraryError(f"invalid collection name {name!r}")
    return name


def resolve(name: str | None) -> str:
    """The given collection name, or the default; checked to be a plain folder name."""
    return check_folder_name(name or default_collection())


def default_collection() -> str:
    """The collection used when --collection is not given.

    $SHOTSEEK_COLLECTION or the settings file; else the only registered collection;
    else the clips folder's name (`raw` for data/raw).
    """
    if config.COLLECTION:
        return config.COLLECTION
    try:
        entries = load()
    except LibraryError:
        entries = {}
    if len(entries) == 1:
        return next(iter(entries))
    return config.RAW_DIR.name
