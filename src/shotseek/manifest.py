"""Load and validate the clip manifest (data/demo_manifest.csv).

The manifest is the ground truth for evaluation and the source of the tag
filters, so every rule in docs/labeling_guide.md is checked here.
validate() never stops at the first problem: it returns every error it
finds, each pointing at a row and column, so a whole file can be fixed in
one pass.
"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

COLUMNS = (
    "filename",
    "source",
    "source_url",
    "author",
    "license",
    "description",
    "time",
    "location",
    "shot_size",
    "camera",
    "speed",
    "subjects",
    "label_source",
)

# Fixed categories: exactly one value from each set.
VOCAB = {
    "time": frozenset({"day", "twilight", "night"}),
    "location": frozenset({"int", "ext"}),
    "shot_size": frozenset({"ecu", "cu", "ms", "ws", "ews"}),
    "camera": frozenset(
        {"static", "handheld", "pan", "tilt", "zoom", "dolly", "tracking", "drone"}
    ),
    "speed": frozenset({"rt", "slowmo", "timelapse"}),
    "label_source": frozenset({"manual", "vlm_reviewed"}),
}

FILENAME_RE = re.compile(r"^(?P<source>[a-z]+)_(?P<id>\d+)\.mp4$")
URL_ID_RE = re.compile(r"(\d+)/?$")  # the number at the very end of the URL
SUBJECT_RE = re.compile(r"^[a-z][a-z0-9-]*$")  # lowercase word, may contain - or digits
MAX_SUBJECTS = 8
MAX_DESCRIPTION_WORDS = 60


@dataclass(frozen=True)
class Clip:
    """One manifest row, with subjects split into a tuple."""

    filename: str
    source: str
    source_url: str
    author: str
    license: str
    description: str
    time: str
    location: str
    shot_size: str
    camera: str
    speed: str
    subjects: tuple[str, ...]
    label_source: str


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read the manifest as raw dictionaries (no checks, no cleaning)."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validate(rows: list[dict[str, str]]) -> list[str]:
    """Return a list of human-readable problems. An empty list means valid."""
    errors: list[str] = []
    if not rows:
        return ["manifest has no rows"]

    missing = [col for col in COLUMNS if col not in rows[0]]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]

    seen: dict[str, int] = {}
    for line, row in enumerate(rows, start=2):  # line 1 is the header
        where = f"line {line} ({row.get('filename', '?')})"

        for col in COLUMNS:
            value = row[col] or ""
            if value != value.strip():
                errors.append(f"{where}: {col} has leading or trailing spaces")
            if not value.strip():
                errors.append(f"{where}: {col} is empty")
            if any(ch in value for ch in "\u2018\u2019\u201c\u201d"):
                errors.append(f"{where}: {col} contains curly quotes")

        name = row["filename"].strip()
        m = FILENAME_RE.match(name)
        if not m:
            errors.append(f"{where}: filename must look like <source>_<id>.mp4")
        else:
            if m["source"] != row["source"].strip():
                errors.append(f"{where}: filename prefix does not match source")
            url_id = URL_ID_RE.search(row["source_url"].strip())
            if not url_id or url_id.group(1) != m["id"]:
                errors.append(
                    f"{where}: filename id does not match the id in source_url"
                )

        if name in seen:
            errors.append(f"{where}: duplicate of line {seen[name]}")
        seen[name] = line

        if not row["source_url"].strip().startswith("https://"):
            errors.append(f"{where}: source_url must start with https://")

        for col, allowed in VOCAB.items():
            value = row[col].strip()
            if value and value not in allowed:
                errors.append(
                    f"{where}: {col} '{value}' not allowed (use one of: {', '.join(sorted(allowed))})"
                )

        subjects = [s for s in row["subjects"].split(";")]
        if any(not SUBJECT_RE.match(s) for s in subjects):
            errors.append(f"{where}: subjects must be lowercase words separated by ';'")
        if len(set(subjects)) != len(subjects):
            errors.append(f"{where}: subjects contain duplicates")
        if len(subjects) > MAX_SUBJECTS:
            errors.append(f"{where}: more than {MAX_SUBJECTS} subjects")

        if len(row["description"].split()) > MAX_DESCRIPTION_WORDS:
            errors.append(
                f"{where}: description longer than {MAX_DESCRIPTION_WORDS} words"
            )

    return errors


def missing_files(
    rows: list[dict[str, str]], raw_dir: Path
) -> tuple[list[str], list[str]]:
    """Compare manifest filenames with the .mp4 files on disk.

    Returns (in manifest but no file, file on disk but not in manifest).
    """
    listed = {row["filename"].strip() for row in rows}
    on_disk = {p.name for p in raw_dir.glob("*.mp4")}
    return sorted(listed - on_disk), sorted(on_disk - listed)


def load(path: Path) -> list[Clip]:
    """Read and validate the manifest. Raises ValueError listing every problem."""
    rows = read_rows(path)
    errors = validate(rows)
    if errors:
        raise ValueError("invalid manifest:\n  " + "\n  ".join(errors))
    clips = []
    for row in rows:
        values = {col: row[col].strip() for col in COLUMNS}
        values["subjects"] = tuple(values["subjects"].split(";"))
        clips.append(Clip(**values))
    return clips
