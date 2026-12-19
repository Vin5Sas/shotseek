"""Captions from any vision-language model, exchanged as files (no model code in shotseek).

shotseek never runs or talks to a captioning model. Instead:

1. ``export_jobs`` writes a folder describing the work: ``jobs.jsonl`` (one keyframe per
   line), ``prompt.txt``, ``schema.json`` and ``README.txt``.
2. The user captions those keyframes with any tool and model, writing ``results.jsonl``.
3. ``read_results`` checks every line strictly; only valid lines are stored, under a
   caption-set name the user chooses.

Imported text is data only: nothing in it is executed, opened or followed, and it is
written to the database with parameterized queries.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

PROMPT_VERSION = 2

TIME = ("day", "night", "twilight", "cannot_tell")
LOCATION = ("interior", "exterior", "cannot_tell")
SHOT_SIZE = ("extreme_close_up", "close_up", "medium", "wide", "extreme_wide")
FIELDS = ("caption", "time_of_day", "location", "shot_size", "subjects")

MAX_FILE_BYTES = 256 * 1024 * 1024  # a results file larger than this is refused
MAX_LINE_BYTES = 16 * 1024
MAX_CAPTION_CHARS = 1000
MAX_SUBJECTS = 8
MAX_SUBJECT_CHARS = 40
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,39}$")
KEY_RE = re.compile(r"^[A-Za-z0-9]{1,64}/\d{1,6}/\d{1,4}/\d{1,10}$")
# Characters that change how text is displayed without being visible ("Trojan Source").
BIDI_CONTROLS = set(
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u200e\u200f"
)

PROMPT = """Describe this video frame for a footage search index. Answer in JSON.
- caption: one or two plain sentences about what is visible: subjects, actions, setting, lighting.
- time_of_day: day, night, twilight or cannot_tell.
  twilight means the sun is near or below the horizon: sunrise, sunset, dawn, dusk, a low sun
  with a warm glow, or the blue hour. Prefer twilight over day whenever the sun is low.
  Use cannot_tell when the frame shows no evidence, such as a studio shot or a windowless
  interior.
- location: interior, exterior or cannot_tell.
- shot_size: extreme_close_up (macro or a small detail), close_up (a face or one object filling
  the frame), medium (a person from the waist up, or a few objects), wide (a whole scene),
  extreme_wide (a vast landscape, or an aerial, drone or top-down view).
  Judge by how much of the scene is shown, not by the frame's shape (portrait or landscape).
- subjects: up to 8 short, concrete, visible nouns, singular and lowercase (e.g. dog, fire, car).
Describe only what is visible. Do not guess places, names or brands."""

SCHEMA = {
    "type": "object",
    "properties": {
        "caption": {"type": "string", "maxLength": MAX_CAPTION_CHARS},
        "time_of_day": {"type": "string", "enum": list(TIME)},
        "location": {"type": "string", "enum": list(LOCATION)},
        "shot_size": {"type": "string", "enum": list(SHOT_SIZE)},
        "subjects": {
            "type": "array",
            "items": {"type": "string", "maxLength": MAX_SUBJECT_CHARS},
            "maxItems": MAX_SUBJECTS,
        },
    },
    "required": list(FIELDS),
    "additionalProperties": False,
}

README = f"""shotseek caption jobs (prompt version {PROMPT_VERSION})

What to do
----------
For every line of jobs.jsonl:
  1. Open the image file named in "image".
  2. Ask your vision-language model to describe it using the instructions in prompt.txt.
     If your tool supports structured output, also give it schema.json: the model's
     answer is then guaranteed to have the right shape.
  3. Write ONE line to your results file: a JSON object with the job's "key" plus the
     model's answer fields.

Results format (one JSON object per line, UTF-8)
------------------------------------------------
{{"key": "<copied from the job>", "caption": "...", "time_of_day": "day",
  "location": "exterior", "shot_size": "wide", "subjects": ["dog", "beach"]}}

  caption      text, 1 to {MAX_CAPTION_CHARS} characters, no line breaks
  time_of_day  one of: {", ".join(TIME)}
  location     one of: {", ".join(LOCATION)}
  shot_size    one of: {", ".join(SHOT_SIZE)}
  subjects     a list of up to {MAX_SUBJECTS} short words (each up to {MAX_SUBJECT_CHARS} characters)

Then import it, giving the caption set a name (e.g. the model you used):
  shotseek captions import results.jsonl --name qwen3.5-4b --collection <collection>

Every line is checked. Invalid lines are not stored; they are listed, with reasons, in
<results file>.rejects.jsonl. Importing again under the same name replaces the caption of
each keyframe it contains. To redo only what is still missing:
  shotseek captions export --missing-only --name qwen3.5-4b --collection <collection>
"""


class CaptionError(Exception):
    """A problem the user can fix (bad name, missing file, file too large)."""


class InvalidLine(Exception):
    """One results line is not acceptable; the message says why."""


def prompt_digest() -> str:
    """Fingerprint of the prompt and schema, stored with every caption set."""
    blob = PROMPT + json.dumps(SCHEMA, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def check_name(name: str) -> str:
    if not NAME_RE.match(name or ""):
        raise CaptionError(
            f"invalid caption-set name {name!r}: use 1-40 lowercase letters, digits, "
            "'.', '_' or '-', starting with a letter or digit (e.g. qwen3.5-4b)"
        )
    return name


def suggest_name(filename: str) -> str:
    """A valid name derived from a results file name, e.g. Qwen_3_5_4B_results.jsonl."""
    stem = Path(filename).name.split(".")[0].lower()
    stem = re.sub(r"[-_]?results?$", "", stem)
    stem = re.sub(r"[^a-z0-9._-]+", "-", stem).strip("-._")
    return stem[:40] or "captions"


def job_key(clip_id: str, shot_index: int, k: int, frame: int) -> str:
    """A keyframe's permanent identity: clip fingerprint, shot, keyframe number, frame."""
    return f"{clip_id}/{shot_index}/{k}/{frame}"


def clean_text(value: object, limit: int, what: str) -> str:
    if not isinstance(value, str):
        raise InvalidLine(f"{what} must be text")
    text = unicodedata.normalize("NFC", value).strip()
    if not text:
        raise InvalidLine(f"{what} is empty")
    if len(text) > limit:
        raise InvalidLine(f"{what} longer than {limit} characters")
    for ch in text:
        if ch in BIDI_CONTROLS or unicodedata.category(ch) == "Cc":
            raise InvalidLine(f"{what} contains a control character (U+{ord(ch):04X})")
    return text


def validate(obj: object) -> tuple[str, dict, list[str]]:
    """Check one parsed results line. Returns (key, clean answer, ignored field names).

    Raises InvalidLine with a human-readable reason when the line is not acceptable.
    """
    if not isinstance(obj, dict):
        raise InvalidLine("line is not a JSON object")
    key = obj.get("key")
    if not isinstance(key, str) or not KEY_RE.match(key):
        raise InvalidLine("missing or malformed key")
    missing = [f for f in FIELDS if f not in obj]
    if missing:
        raise InvalidLine(f"missing field(s): {', '.join(missing)}")
    answer = {"caption": clean_text(obj["caption"], MAX_CAPTION_CHARS, "caption")}
    for name, allowed in (
        ("time_of_day", TIME),
        ("location", LOCATION),
        ("shot_size", SHOT_SIZE),
    ):
        if obj[name] not in allowed:
            raise InvalidLine(
                f"{name} {str(obj[name])[:30]!r} not one of {', '.join(allowed)}"
            )
        answer[name] = obj[name]
    subjects = obj["subjects"]
    if not isinstance(subjects, list):
        raise InvalidLine("subjects must be a list")
    if len(subjects) > MAX_SUBJECTS:
        raise InvalidLine(f"more than {MAX_SUBJECTS} subjects")
    clean = []
    for s in subjects:
        word = clean_text(s, MAX_SUBJECT_CHARS, "subject").lower()
        if word not in clean:
            clean.append(word)
    answer["subjects"] = clean
    ignored = sorted(k for k in obj if k not in FIELDS and k != "key")
    return key, answer, ignored


@dataclass
class ReadReport:
    accepted: dict[str, dict] = field(default_factory=dict)  # key -> answer
    rejects: list[dict] = field(default_factory=list)  # {"line", "reason", "text"}
    ignored_fields: set[str] = field(default_factory=set)
    lines: int = 0


def read_results(path: Path, known_keys: set[str]) -> ReadReport:
    """Read and check a results file. Nothing is stored here."""
    if not path.is_file():
        raise CaptionError(f"no results file at {path}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise CaptionError(
            f"{path.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB; split it"
        )
    report = ReadReport()
    seen: set[str] = set()
    with open(path, "rb") as fh:
        for number, raw in enumerate(fh, start=1):
            report.lines = number
            if not raw.strip():
                continue

            def reject(reason: str, raw: bytes = raw, number: int = number) -> None:
                text = raw[:200].decode("utf-8", "replace").strip()
                report.rejects.append({"line": number, "reason": reason, "text": text})

            if len(raw) > MAX_LINE_BYTES:
                reject(f"line longer than {MAX_LINE_BYTES} bytes")
                continue
            try:
                obj = json.loads(raw.decode("utf-8"))
            except UnicodeDecodeError:
                reject("not valid UTF-8 text")
                continue
            except json.JSONDecodeError as exc:
                reject(f"not valid JSON ({exc.msg})")
                continue
            try:
                key, answer, ignored = validate(obj)
            except InvalidLine as exc:
                reject(str(exc))
                continue
            if key not in known_keys:
                reject("unknown key: not a keyframe of this collection (re-export?)")
                continue
            if key in seen:
                reject("duplicate key (first occurrence kept)")
                continue
            seen.add(key)
            report.accepted[key] = answer
            report.ignored_fields.update(ignored)
    return report


def write_rejects(path: Path, rejects: list[dict]) -> Path | None:
    """Write <results>.rejects.jsonl next to the results file; remove a stale one."""
    out = path.with_name(path.name + ".rejects.jsonl")
    if not rejects:
        out.unlink(missing_ok=True)
        return None
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rejects)
    tmp.replace(out)
    return out


def write_jobs(out_dir: Path, jobs: list[dict]) -> None:
    """Write jobs.jsonl, prompt.txt, schema.json and README.txt (each atomically)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "jobs.jsonl": "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs),
        "prompt.txt": PROMPT + "\n",
        "schema.json": json.dumps(SCHEMA, indent=2) + "\n",
        "README.txt": README,
    }
    for name, text in files.items():
        tmp = out_dir / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out_dir / name)
