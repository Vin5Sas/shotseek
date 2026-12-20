"""Finding a collection's videos: include/exclude rules, and honest reporting.

Rules are gitignore-style patterns matched against paths relative to the collection
folder, always written with '/':

    proxies                a file or folder named "proxies", at any depth
    *_proxy.*              any file like a_proxy.mov, at any depth
    SEQ010/sh040/old       that exact folder (a pattern containing '/' is anchored)
    **/plates/**           everything inside any folder named "plates"
    renders/               a trailing '/' matches folders only

`*` matches within one folder name, `**` across folders, `?` one character.
Excluding a folder excludes everything inside it. With include rules, only videos
inside (or matching) at least one of them are kept; exclude rules then remove from
those. Hidden files and folders (names starting with '.') are always skipped.

Rules come from two places:
  * the collection's entry in data/collections.toml (written by shotseek), and
  * an optional .shotseekignore file *you* put in the collection folder (one pattern
    per line, '#' for comments). shotseek reads it but never creates or edits it.

Folders the operating system refuses to open are reported, never silently skipped.
"""

import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from shotseek import config

IGNORE_FILE = ".shotseekignore"
MAX_IGNORE_BYTES = 256_000
MAX_PATTERN_LENGTH = 300


class RuleError(ValueError):
    """A pattern that cannot be used (empty, outside the folder, control characters...)."""


@dataclass(frozen=True)
class Rule:
    pattern: str  # as written (normalised to '/')
    origin: str  # "exclude", "include" or ".shotseekignore"
    regex: re.Pattern
    dirs_only: bool

    def matches(self, rel: str, is_dir: bool) -> bool:
        if self.dirs_only and not is_dir:
            return False
        return bool(self.regex.match(rel))


def normalize(pattern: str, root: Path | None = None) -> str:
    """Check a pattern and write it with '/'; absolute paths inside root become relative."""
    p = pattern.strip().replace("\\", "/")
    if not p:
        raise RuleError("empty pattern")
    if len(p) > MAX_PATTERN_LENGTH:
        raise RuleError(f"pattern longer than {MAX_PATTERN_LENGTH} characters")
    if any(ord(c) < 32 or ord(c) == 127 for c in p):
        raise RuleError(f"pattern {pattern!r} contains control characters")
    if p.startswith("!"):
        raise RuleError(
            f"{pattern!r}: '!' patterns are not supported; use include rules"
        )
    native = Path(pattern.strip())
    if native.is_absolute() or re.match(r"^[A-Za-z]:/", p):
        if root is None:
            raise RuleError(
                f"{pattern!r}: use a path relative to the collection folder"
            )
        try:
            p = native.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            raise RuleError(f"{pattern!r} is not inside {root}") from None
        if p == ".":
            raise RuleError(f"{pattern!r} is the whole collection folder")
    if any(part == ".." for part in p.split("/")):
        raise RuleError(f"{pattern!r}: '..' is not allowed")
    return p


def _translate(body: str) -> str:
    out, i = [], 0
    while i < len(body):
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return "".join(out)


def compile_rule(pattern: str, origin: str) -> Rule:
    p = normalize(pattern)
    dirs_only = p.endswith("/")
    body = p.strip("/")
    if not body:
        raise RuleError(f"{pattern!r} matches nothing")
    anchored = "/" in body  # like .gitignore: a '/' inside ties it to the folder root
    prefix = "^" if anchored else "^(?:.*/)?"
    return Rule(p, origin, re.compile(prefix + _translate(body) + "$"), dirs_only)


def read_ignore_file(root: Path) -> tuple[list[str], list[str]]:
    """Patterns from root/.shotseekignore and any problems found in it."""
    path = root / IGNORE_FILE
    try:
        if not path.is_file():
            return [], []
        if path.stat().st_size > MAX_IGNORE_BYTES:
            return [], [f"{path}: larger than {MAX_IGNORE_BYTES} bytes; ignored"]
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [f"{path}: cannot read ({exc}); ignored"]
    patterns, problems = [], []
    for n, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            patterns.append(normalize(line))
        except RuleError as exc:
            problems.append(f"{path.name} line {n}: {exc}")
    return patterns, problems


@dataclass
class ScanResult:
    root: Path
    videos: list[Path] = field(default_factory=list)  # kept
    excluded: Counter = field(default_factory=Counter)  # rule label -> videos
    excluded_keys: set[str] = field(default_factory=set)
    unreadable: list[tuple[str, str]] = field(default_factory=list)  # (folder, reason)
    by_folder: Counter = field(default_factory=Counter)  # parent folder -> kept videos
    problems: list[str] = field(default_factory=list)  # bad rules in .shotseekignore

    @property
    def total(self) -> int:
        return len(self.videos) + sum(self.excluded.values())

    def grouped(self, max_depth: int = 4) -> list[tuple[str, int]]:
        """Kept videos per folder, at the first depth where the tree branches.

        A show folder holding only SEQ010/ is summarised as SEQ010/sh010/, SEQ010/sh020/...
        rather than as one line for SEQ010/.
        """
        groups: Counter = Counter()
        for depth in range(1, max_depth + 1):
            groups = Counter()
            for folder, n in self.by_folder.items():
                parts = [] if folder == "." else folder.split("/")
                groups["/".join(parts[:depth]) + "/" if parts else "./"] += n
            if len(groups) > 1:
                break
        return sorted(groups.items())


def _ancestors(rel: str) -> list[str]:
    parts = rel.split("/")[:-1]
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def scan(
    root: Path,
    include: list[str] | tuple = (),
    exclude: list[str] | tuple = (),
    extensions: tuple[str, ...] | None = None,
    use_ignore_file: bool = True,
) -> ScanResult:
    """Walk root and sort every video into kept or excluded (by which rule)."""
    exts = tuple(e.lower() for e in (extensions or config.VIDEO_EXTENSIONS))
    result = ScanResult(root=root)
    ignored, result.problems = read_ignore_file(root) if use_ignore_file else ([], [])
    excludes = [compile_rule(p, "exclude") for p in exclude]
    excludes += [compile_rule(p, IGNORE_FILE) for p in ignored]
    includes = [compile_rule(p, "include") for p in include]

    def refused(err: OSError) -> None:
        where = Path(err.filename or root)
        try:
            rel = where.relative_to(root).as_posix()
        except ValueError:
            rel = str(where)
        result.unreadable.append((rel or ".", err.strerror or str(err)))

    # os.walk reports folders it cannot open through onerror (pathlib's rglob would
    # skip them silently); it does not follow links to folders, so no loops.
    root_str = str(root)
    rules = bool(includes or excludes)
    for dirpath, dirnames, filenames in os.walk(
        root, onerror=refused, followlinks=False
    ):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        rel_dir = os.path.relpath(dirpath, root_str).replace(os.sep, "/")
        rel_dir = "" if rel_dir == "." else rel_dir
        for name in filenames:
            if name.startswith(".") or os.path.splitext(name)[1].lower() not in exts:
                continue
            full = os.path.join(dirpath, name)
            if not os.path.isfile(full):  # skips broken links and special files
                continue
            rel = f"{rel_dir}/{name}" if rel_dir else name
            label = _excluded_by(rel, includes, excludes) if rules else None
            if label:
                result.excluded[label] += 1
                result.excluded_keys.add(rel)
            else:
                result.videos.append(Path(full))
                result.by_folder[rel_dir or "."] += 1
    result.videos.sort()
    return result


def _excluded_by(rel: str, includes: list[Rule], excludes: list[Rule]) -> str | None:
    """The label of the rule that excludes this file, or None if it is kept."""
    folders = _ancestors(rel)
    if includes and not any(
        r.matches(rel, False) or any(r.matches(f, True) for f in folders)
        for r in includes
    ):
        return "not matched by any include rule"
    for r in excludes:
        if r.matches(rel, False) or any(r.matches(f, True) for f in folders):
            return f"{r.origin}: {r.pattern}"
    return None


def permission_hint() -> str:
    if sys.platform == "darwin":
        return (
            "macOS may be blocking your terminal: System Settings > Privacy & Security > "
            "Files and Folders (or Full Disk Access) lists what it may open"
        )
    if sys.platform.startswith("win"):
        return (
            "check the folder's Security settings (right-click > Properties > Security)"
        )
    return "check the folder's permissions (ls -ld FOLDER)"
