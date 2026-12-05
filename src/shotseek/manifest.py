"""Schema-driven validation of a clip manifest (CSV).

The engine knows nothing about any particular dataset. A schema file (TOML)
declares the columns, what each may contain, and optional cross-column rules;
the demo dataset's schema is data/demo_manifest.schema.toml. Another studio
can describe its own taxonomy in its own schema and reuse this code unchanged.

Column kinds:
  text    free text; options: pattern, hint, max_words
  choice  exactly one value from `values`
  tags    several values joined by `separator`; options: values (fixed
          vocabulary, optional), pattern, max_items
  url     must start with http:// or https://
Every column also accepts `required` (default true).

validate() never stops at the first problem: it returns every error found,
each pointing at a line and column, so a whole file can be fixed in one pass.
"""

import csv
import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from shotseek.media import find_videos, media_key

KINDS = ("text", "choice", "tags", "url")
SMART_QUOTES = "\u2018\u2019\u201c\u201d"


class SchemaError(ValueError):
    """The schema file itself is invalid."""


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str = "text"
    required: bool = True
    values: frozenset[str] | None = None
    pattern: re.Pattern[str] | None = None
    hint: str = ""
    max_words: int | None = None
    max_items: int | None = None
    separator: str = ";"


@dataclass(frozen=True)
class CrossCheck:
    """Extract a value from two columns with regexes; the two must be equal."""

    name: str
    left: str
    left_pattern: re.Pattern[str]
    right: str
    right_pattern: re.Pattern[str]


@dataclass(frozen=True)
class Schema:
    key: str
    columns: dict[str, ColumnSpec]
    cross_checks: tuple[CrossCheck, ...] = field(default_factory=tuple)
    forbid_smart_quotes: bool = True


def _compile(pattern: str, where: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise SchemaError(f"{where}: invalid regex {pattern!r}: {exc}") from exc


def parse_schema(data: dict) -> Schema:
    """Build a Schema from already-parsed TOML data, checking it as we go."""
    manifest_cfg = data.get("manifest", {})
    cols_cfg = data.get("columns", {})
    if not cols_cfg:
        raise SchemaError("schema defines no [columns.*] sections")

    columns: dict[str, ColumnSpec] = {}
    for name, cfg in cols_cfg.items():
        kind = cfg.get("kind", "text")
        if kind not in KINDS:
            raise SchemaError(
                f"column {name}: unknown kind {kind!r} (use one of {', '.join(KINDS)})"
            )
        values = cfg.get("values")
        if kind == "choice" and not values:
            raise SchemaError(f"column {name}: kind 'choice' needs a 'values' list")
        pattern = cfg.get("pattern")
        columns[name] = ColumnSpec(
            name=name,
            kind=kind,
            required=bool(cfg.get("required", True)),
            values=frozenset(values) if values else None,
            pattern=_compile(pattern, f"column {name}") if pattern else None,
            hint=cfg.get("hint", ""),
            max_words=cfg.get("max_words"),
            max_items=cfg.get("max_items"),
            separator=cfg.get("separator", ";"),
        )

    key = manifest_cfg.get("key", "")
    if key not in columns:
        raise SchemaError(f"[manifest] key {key!r} must name one of the columns")

    checks = []
    for i, cfg in enumerate(data.get("cross_checks", []), start=1):
        try:
            left, right = cfg["left"], cfg["right"]
            checks.append(
                CrossCheck(
                    name=cfg.get("name", f"cross-check {i}"),
                    left=left,
                    left_pattern=_compile(cfg["left_pattern"], f"cross_checks {i}"),
                    right=right,
                    right_pattern=_compile(cfg["right_pattern"], f"cross_checks {i}"),
                )
            )
        except KeyError as exc:
            raise SchemaError(f"cross_checks {i}: missing {exc}") from exc
        for col in (left, right):
            if col not in columns:
                raise SchemaError(f"cross_checks {i}: unknown column {col!r}")

    return Schema(
        key=key,
        columns=columns,
        cross_checks=tuple(checks),
        forbid_smart_quotes=bool(manifest_cfg.get("forbid_smart_quotes", True)),
    )


def load_schema(path: Path) -> Schema:
    """Read and check a TOML schema file."""
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise SchemaError(f"{path.name}: not valid TOML: {exc}") from exc
    return parse_schema(data)


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read the manifest as raw dictionaries (no checks, no cleaning)."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _check_value(spec: ColumnSpec, value: str, where: str) -> list[str]:
    errors = []
    col = spec.name
    if spec.kind == "choice":
        if value not in spec.values:
            allowed = ", ".join(sorted(spec.values))
            errors.append(
                f"{where}: {col} '{value}' not allowed (use one of: {allowed})"
            )
    elif spec.kind == "tags":
        items = value.split(spec.separator)
        if spec.values is not None:
            bad = [t for t in items if t not in spec.values]
            if bad:
                errors.append(
                    f"{where}: {col} has values outside the vocabulary: {', '.join(bad)}"
                )
        if spec.pattern is not None and any(not spec.pattern.match(t) for t in items):
            hint = f" ({spec.hint})" if spec.hint else ""
            errors.append(
                f"{where}: {col} items do not match the expected format{hint}"
            )
        if len(set(items)) != len(items):
            errors.append(f"{where}: {col} contain duplicates")
        if spec.max_items is not None and len(items) > spec.max_items:
            errors.append(f"{where}: {col} has more than {spec.max_items} items")
    elif spec.kind == "url" and not value.startswith(("https://", "http://")):
        errors.append(f"{where}: {col} must start with https:// or http://")

    if (
        spec.kind in ("text", "url")
        and spec.pattern is not None
        and not spec.pattern.match(value)
    ):
        hint = f" ({spec.hint})" if spec.hint else ""
        errors.append(
            f"{where}: {col} '{value}' does not match the expected format{hint}"
        )
    if spec.max_words is not None and len(value.split()) > spec.max_words:
        errors.append(f"{where}: {col} longer than {spec.max_words} words")
    return errors


def validate(rows: list[dict[str, str]], schema: Schema) -> list[str]:
    """Return a list of human-readable problems. An empty list means valid."""
    if not rows:
        return ["manifest has no rows"]
    missing = [col for col in schema.columns if col not in rows[0]]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]

    errors: list[str] = []
    seen: dict[str, int] = {}
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        key_value = (row.get(schema.key) or "").strip()
        where = f"line {line} ({key_value or '?'})"

        for spec in schema.columns.values():
            raw = row[spec.name] or ""
            value = raw.strip()
            if raw != value:
                errors.append(f"{where}: {spec.name} has leading or trailing spaces")
            if schema.forbid_smart_quotes and any(ch in raw for ch in SMART_QUOTES):
                errors.append(f"{where}: {spec.name} contains curly quotes")
            if not value:
                if spec.required:
                    errors.append(f"{where}: {spec.name} is empty")
                continue
            errors += _check_value(spec, value, where)

        if key_value:
            if key_value in seen:
                errors.append(f"{where}: duplicate of line {seen[key_value]}")
            seen.setdefault(key_value, line)

        for check in schema.cross_checks:
            a = check.left_pattern.search((row[check.left] or "").strip())
            b = check.right_pattern.search((row[check.right] or "").strip())
            if not a or not b or a.group(1) != b.group(1):
                errors.append(f"{where}: {check.name}")

    return errors


def missing_files(
    rows: list[dict[str, str]], schema: Schema, media_root: Path
) -> tuple[list[str], list[str]]:
    """Compare the manifest's key column with the videos under media_root.

    Keys are paths relative to media_root, so clips in subfolders work too.
    Returns (in manifest but no file, file on disk but not in manifest).
    """
    listed = {(row.get(schema.key) or "").strip() for row in rows}
    on_disk = {media_key(p, media_root) for p in find_videos(media_root)}
    return sorted(listed - on_disk), sorted(on_disk - listed)


def load(path: Path, schema: Schema) -> list[dict[str, str | tuple[str, ...]]]:
    """Read and validate a manifest. Tag columns become tuples.

    Raises ValueError listing every problem.
    """
    rows = read_rows(path)
    errors = validate(rows, schema)
    if errors:
        raise ValueError("invalid manifest:\n  " + "\n  ".join(errors))
    records = []
    for row in rows:
        record: dict[str, str | tuple[str, ...]] = {}
        for name, value in row.items():
            value = (value or "").strip()
            spec = schema.columns.get(name)
            if spec is not None and spec.kind == "tags":
                record[name] = tuple(value.split(spec.separator)) if value else ()
            else:
                record[name] = value
        records.append(record)
    return records


# ------------------------------------------------------------------ inference

MAX_CHOICES = 12  # at most this many distinct values => suggest a choice list
TAG_SEPARATORS = (";", "|")


def _toml_str(value: str) -> str:
    # A JSON string is also a valid TOML basic string.
    return json.dumps(value, ensure_ascii=False)


def _toml_key(name: str) -> str:
    """Bare key when TOML allows it (letters, digits, _ and -), quoted otherwise."""
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else _toml_str(name)


def infer_schema(rows: list[dict[str, str]], source_name: str = "manifest") -> str:
    """Draft a schema (TOML text) from existing rows, for a person to review.

    Guesses per column: all values are URLs -> url; values joined by ';' or '|'
    -> tags; few distinct values that repeat -> choice; otherwise text. Columns
    with blank cells become optional. The key is the first column whose values
    are all filled in and unique.
    """
    if not rows:
        raise ValueError("cannot infer a schema from a manifest with no rows")
    columns = list(rows[0])
    n = len(rows)
    lines = [
        f"# Schema drafted by `shotseek init-schema` from {source_name} ({n} rows).",
        "# Review every column: the kinds and value lists below are guesses.",
        "# Format reference: src/shotseek/manifest.py",
        "",
    ]

    key = next(
        (
            c
            for c in columns
            if all((r.get(c) or "").strip() for r in rows)
            and len({(r.get(c) or "").strip() for r in rows}) == n
        ),
        None,
    )
    if key is None:
        raise ValueError(
            "no column has a unique, non-empty value in every row (needed as the key)"
        )
    lines += ["[manifest]", f"key = {_toml_str(key)}", "forbid_smart_quotes = true", ""]

    for col in columns:
        values = [(r.get(col) or "").strip() for r in rows]
        filled = [v for v in values if v]
        lines.append(f"[columns.{_toml_key(col)}]")
        if not filled:
            lines += ['kind = "text"', "required = false  # empty in every row", ""]
            continue
        sep = next((s for s in TAG_SEPARATORS if any(s in v for v in filled)), None)
        distinct = sorted(set(filled))
        if all(v.startswith(("http://", "https://")) for v in filled):
            lines.append('kind = "url"')
        elif sep and col != key:
            items = sorted({t for v in filled for t in v.split(sep) if t})
            lines += ['kind = "tags"', f"separator = {_toml_str(sep)}"]
            lines.append(f"max_items = {max(len(v.split(sep)) for v in filled)}")
            lines.append(
                f"# {len(items)} distinct items seen; add `values = [...]` to fix a vocabulary"
            )
        elif (
            col != key and len(distinct) <= MAX_CHOICES and len(filled) > len(distinct)
        ):
            lines += [
                'kind = "choice"',
                "values = [" + ", ".join(_toml_str(v) for v in distinct) + "]",
            ]
        else:
            lines.append('kind = "text"')
        if len(filled) < n:
            lines.append(f"required = false  # blank in {n - len(filled)} of {n} rows")
        lines.append("")
    return "\n".join(lines)
