"""Change one setting in shotseek.toml without disturbing the rest of the file.

The app's Settings tab writes through here; the CLI keeps reading the same file, so
both always agree. What it guarantees:

- only the one `key = value` line is changed; comments, blank lines, other settings
  and their order stay exactly as they were
- a commented-out template line (`# model = "clip-b32"  # ...`) is reused in place,
  so the explanation next to it stays
- before any change, the current file is copied to
  data/cache/settings_backups/shotseek.toml.<date-time>.bak (the newest 5 are kept;
  data/ is git-ignored, so backups never end up in a commit)
- the new text is checked by the same reader shotseek uses; if it doesn't parse, or the
  setting doesn't come back as written, nothing is changed
- the file is replaced in one step (temporary file + rename), never half-written
- removing a setting comments its line out, so the built-in default applies again

It never executes anything: TOML is data, written here as plain text.
"""

import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from shotseek import config

KEEP_BACKUPS = 5


def backups_dir() -> Path:
    return config.CACHE_DIR / "settings_backups"


class SettingsFileError(RuntimeError):
    pass


def _quote(text: str) -> str:
    """A TOML basic string: backslashes, quotes and control characters escaped."""
    out = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def toml_value(setting: config.Setting, value) -> str:
    if setting.kind == "list":
        items = [str(v).strip() for v in value if str(v).strip()]
        if not items:
            raise SettingsFileError(f"{setting.key}: give at least one value")
        return "[" + ", ".join(_quote(v) for v in items) + "]"
    text = str(value).strip()
    if not text:
        raise SettingsFileError(f"{setting.key}: give a value, or reset it instead")
    return _quote(text)


_SECTION = re.compile(r"^\s*\[([^\[\]]+)\]\s*(#.*)?$")


def _line_for(name: str, active: bool) -> re.Pattern:
    lead = r"^(\s*)" if active else r"^(\s*)#\s*"
    return re.compile(lead + re.escape(name) + r"\s*=\s*(.*)$")


def _split_comment(rest: str) -> tuple[str, str]:
    """value text and its trailing comment, ignoring '#' inside quoted strings."""
    quote = None
    i = 0
    while i < len(rest):
        ch = rest[i]
        if quote:
            if ch == "\\" and quote == '"':
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return rest[:i].rstrip(), rest[i:]
        i += 1
    return rest.rstrip(), ""


def edit_text(text: str, key: str, value_text: str | None) -> str:
    """The file text with `key` set to value_text (TOML), or commented out if None."""
    section, name = key.split(".", 1)
    lines = text.splitlines()
    start = end = None
    for i, line in enumerate(lines):
        m = _SECTION.match(line)
        if m:
            if start is not None:
                end = i
                break
            if m.group(1).strip() == section:
                start = i
    if start is not None and end is None:
        end = len(lines)

    if start is None:  # no such section yet
        if value_text is None:
            return text
        tail = [] if not lines or not lines[-1].strip() else [""]
        new = [*lines, *tail, f"[{section}]", f"{name} = {value_text}"]
        return "\n".join(new) + "\n"

    active, commented = _line_for(name, True), _line_for(name, False)
    hit = next((i for i in range(start + 1, end) if active.match(lines[i])), None)
    if hit is not None:
        indent, rest = active.match(lines[hit]).groups()
        _, comment = _split_comment(rest)
        if value_text is None:
            lines[hit] = f"{indent}# {lines[hit].lstrip()}"
        else:
            lines[hit] = f"{indent}{name} = {value_text}" + (
                f"  {comment}" if comment else ""
            )
        return "\n".join(lines) + "\n"
    if value_text is None:
        return text  # already not set
    template = next(
        (i for i in range(start + 1, end) if commented.match(lines[i])), None
    )
    if template is not None:
        indent, rest = commented.match(lines[template]).groups()
        _, comment = _split_comment(rest)
        lines[template] = f"{indent}{name} = {value_text}" + (
            f"  {comment}" if comment else ""
        )
    else:
        insert = end
        while insert > start + 1 and not lines[insert - 1].strip():
            insert -= 1
        lines.insert(insert, f"{name} = {value_text}")
    return "\n".join(lines) + "\n"


def change(key: str, value, path: Path | None = None) -> Path:
    """Set `key` to value (None: back to the default) in the settings file.

    Returns the backup's path, or None if there was no file to back up yet.
    """
    path = path or config.CONFIG_FILE
    setting = next((s for s in config.SETTINGS if s.key == key), None)
    if setting is None:
        raise SettingsFileError(f"unknown setting '{key}'")
    value_text = None if value is None else toml_value(setting, value)
    if path.is_file():
        if path.stat().st_size > config.MAX_CONFIG_BYTES:
            raise SettingsFileError(f"{path} is too large to be a settings file")
        old = path.read_text(encoding="utf-8")
    else:
        old = config.TEMPLATE
    new = edit_text(old, key, value_text)
    _check(new, key, value, setting, path)
    backup = None
    if path.is_file():
        backup = _backup(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(new)
        if path.is_file():
            shutil.copymode(path, tmp)
        else:
            os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return backup


def _backup(path: Path) -> Path:
    folder = backups_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    backup = folder / f"{path.name}.{stamp}.bak"
    n = 2
    while backup.exists():
        backup = folder / f"{path.name}.{stamp}-{n}.bak"
        n += 1
    shutil.copy2(path, backup)
    old = sorted(folder.glob(f"{path.name}.*.bak"), key=lambda p: p.stat().st_mtime)
    for stale in old[:-KEEP_BACKUPS]:
        stale.unlink(missing_ok=True)
    return backup


def _check(text: str, key: str, value, setting: config.Setting, path: Path) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".check.", suffix=".toml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        values, problems, _ = config.read_file(Path(tmp))
    finally:
        Path(tmp).unlink(missing_ok=True)
    if problems:
        raise SettingsFileError("; ".join(problems))
    if value is None:
        if key in values:
            raise SettingsFileError(f"{key} is still set after removing it")
        return
    got = values.get(key)
    want = (
        [str(v).strip() for v in value if str(v).strip()]
        if setting.kind == "list"
        else str(value).strip()
    )
    if got != want:
        raise SettingsFileError(f"{key} would read back as {got!r}, not {want!r}")
