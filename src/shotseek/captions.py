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
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from shotseek import tags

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
    unknown_keys: list[str] = field(default_factory=list)  # well-formed, not ours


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
                report.unknown_keys.append(key)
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


EXPORT_INFO = "export.json"  # which collection an export came from
MAX_EXPORT_INFO_BYTES = 4096


def write_jobs(out_dir: Path, jobs: list[dict], collection: str | None = None) -> None:
    """Write jobs.jsonl, prompt.txt, schema.json and README.txt (each atomically),
    and export.json saying which collection the keyframes are from."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "jobs.jsonl": "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs),
        "prompt.txt": PROMPT + "\n",
        "schema.json": json.dumps(SCHEMA, indent=2) + "\n",
        "README.txt": README,
    }
    if collection is not None:
        files[EXPORT_INFO] = (
            json.dumps({"collection": collection, "keyframes": len(jobs)}, indent=2)
            + "\n"
        )
    for name, text in files.items():
        tmp = out_dir / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(out_dir / name)


def export_collection(results: Path) -> str | None:
    """The collection named in export.json beside a results file, if there is a
    sensible one (read as data: small, JSON, a valid collection name)."""
    from shotseek.library import NAME_RE

    info = results.parent / EXPORT_INFO
    try:
        if not info.is_file() or info.stat().st_size > MAX_EXPORT_INFO_BYTES:
            return None
        name = json.loads(info.read_text(encoding="utf-8")).get("collection")
    except (OSError, ValueError, AttributeError):
        return None
    return name if isinstance(name, str) and NAME_RE.match(name) else None


def clip_ids_of(keys: list[str]) -> set[str]:
    """The clip ids at the start of job keys (clip_id/shot/k/frame)."""
    return {k.split("/", 1)[0] for k in keys if "/" in k}


# --- turning caption answers into tags, for evaluation and filtering ----------------------

# Caption values -> the label codes used by tag vocabularies and the manifest.
# cannot_tell maps to None: the model abstained.
EXCLUSIVE_FIELDS = {
    "time": ("time_of_day", {"day": "day", "night": "night", "twilight": "twilight"}),
    "location": ("location", {"interior": "int", "exterior": "ext"}),
    "shot_size": (
        "shot_size",
        {
            "extreme_close_up": "ecu",
            "close_up": "cu",
            "medium": "ms",
            "wide": "ws",
            "extreme_wide": "ews",
        },
    ),
}

# Content labels -> words that count as that label when they appear in a caption or its
# subjects (singular forms; plurals are reduced before matching). Fixed in advance and
# general, not fitted to particular clips.
CONTENT_WORDS = {
    "person": {
        "person", "people", "man", "men", "woman", "women", "child", "kid", "baby",
        "boy", "girl", "chef", "player", "crowd", "visitor", "rider", "pedestrian",
    },
    "animal": {
        "animal", "dog", "husky", "puppy", "cat", "chipmunk", "squirrel", "giraffe",
        "rhino", "sheep", "lamb", "bird", "horse", "cow", "deer", "elephant", "zebra",
    },
    "vehicle": {
        "vehicle", "car", "bus", "truck", "van", "motorbike", "motorcycle", "scooter",
        "bicycle", "bike", "train", "tram", "boat", "ship", "taxi",
    },
    "fire": {"fire", "flame", "bonfire", "campfire", "ember"},
    "water": {"water", "sea", "ocean", "river", "lake", "stream", "wave", "pond"},
    "snow": {"snow", "snowy", "snowfall"},
    "sky": {"sky"},
    "building": {"building", "skyscraper", "temple", "house", "tower", "architecture"},
    "food": {
        "food", "burger", "sandwich", "fruit", "banana", "apple", "orange", "grape",
        "dough", "pasta", "tomato", "egg", "seed", "bread", "vegetable", "meal",
    },
    "tree": {"tree", "pine", "forest"},
    "flower": {"flower", "blossom"},
    "city": {"city", "skyline", "cityscape", "urban"},
}  # fmt: skip

_WORD = re.compile(r"[a-z]+")


def singular(word: str) -> str:
    """A rough singular form, enough for matching ("trees" -> "tree", "buses" -> "bus")."""
    if word in {"people", "men", "women", "children", "sheep"}:
        return word
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes", "uses")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def content_labels(caption: str, subjects: list[str]) -> set[str]:
    """Content labels whose words appear in the caption or the subjects."""
    words = {singular(w) for w in _WORD.findall(" ".join([caption, *subjects]).lower())}
    return {label for label, vocab in CONTENT_WORDS.items() if words & vocab}


def tags_model(name: str) -> str:
    """Where a caption set's tags are stored, next to CLIP's ("captions:qwen3.5-4b")."""
    return f"captions:{name}"


# Every label a caption set can produce, and its group (for validating --tag).
TAG_LABELS = {
    **{
        code: group
        for group, (_, codes) in EXCLUSIVE_FIELDS.items()
        for code in codes.values()
    },
    **dict.fromkeys(CONTENT_WORDS, "content"),
}


def _winner(counter: Counter) -> str | None:
    """Most common answer; None for a tie or when cannot_tell (None) wins."""
    ranked = counter.most_common(2)
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def _votes(rows, key) -> tuple[dict, dict, dict]:
    """Group keyframe answers by `key`: exclusive votes, content counts, keyframe counts."""
    votes: dict = {}
    content: dict = {}
    counts: Counter = Counter()
    for r in rows:
        k = key(r)
        counts[k] += 1
        for group, (column, codes) in EXCLUSIVE_FIELDS.items():
            votes.setdefault(k, {}).setdefault(group, Counter())[
                codes.get(r[column])
            ] += 1
        found = content_labels(r["caption"], json.loads(r["subjects"]))
        content.setdefault(k, Counter()).update(found)
    return votes, content, counts


def clip_predictions(rows) -> dict[str, dict]:
    """Per clip path: exclusive group -> label (or None to abstain), "content" -> labels.

    Keyframes vote: an exclusive group takes the most common answer across the clip's
    keyframes; a tie, or cannot_tell winning, means no tag. A content label counts if
    any keyframe mentions it.
    """
    votes, content, _ = _votes(rows, lambda r: r["path"])
    out: dict[str, dict] = {}
    for path, groups in votes.items():
        out[path] = {"content": set(content[path])}
        for group, counter in groups.items():
            out[path][group] = _winner(counter)
    return out


def shot_tags(rows) -> list[tags.ShotTag]:
    """Per shot tags from its keyframes' answers, in the same form as CLIP's tags.

    prob is the share of the shot's keyframes that gave the answer (or mentioned the
    content label); assigned follows the same vote as clip_predictions.
    """
    votes, content, counts = _votes(rows, lambda r: (r["clip_id"], r["shot_index"]))
    out = []
    for (clip_id, shot), groups in votes.items():
        n = counts[(clip_id, shot)]
        for group, counter in groups.items():
            win = _winner(counter)
            for code in EXCLUSIVE_FIELDS[group][1].values():
                out.append(
                    tags.ShotTag(
                        clip_id, shot, group, code, counter[code] / n, code == win
                    )
                )
        for label in CONTENT_WORDS:
            hits = content[(clip_id, shot)][label]
            out.append(
                tags.ShotTag(clip_id, shot, "content", label, hits / n, hits > 0)
            )
    return out


# --- searching captions by keywords (BM25) and merging with CLIP (RRF) --------------------

# Very common words that say nothing about what is in a frame.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in", "into",
    "is", "it", "its", "of", "on", "or", "that", "the", "their", "there", "this", "to",
    "with", "while", "which", "who", "some", "one", "two", "very", "view", "shot", "scene",
}  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Lowercase words, singular, without stopwords: "The trees!" -> ["tree"]."""
    return [singular(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


class BM25:
    """Okapi BM25 keyword ranking over a fixed list of documents.

    score(doc, query) = sum over query words w of
        idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avg_len))
    tf: how often w occurs in the document. idf(w) = ln(1 + (N - n + 0.5) / (n + 0.5)),
    N documents, n of them containing w: rare words weigh more. k1 limits how much
    repeating a word helps; b corrects for long documents. 1.5 and 0.75 are the usual values.
    """

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in documents]
        self.lengths = [len(d) for d in documents]
        self.avg = (sum(self.lengths) / len(documents)) if documents else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(documents)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for counts, length in zip(self.docs, self.lengths, strict=True):
            total = 0.0
            norm = (
                self.k1 * (1 - self.b + self.b * length / self.avg) if self.avg else 0
            )
            for w in set(query):
                tf = counts.get(w, 0)
                if tf:
                    total += self.idf[w] * tf * (self.k1 + 1) / (tf + norm)
            out.append(total)
        return out


def rank_shots(rows, text: str, exclude: list[str] = (), allowed=None) -> list[tuple]:
    """Shots ranked by their best-matching keyframe caption: [((clip_id, shot), score)].

    Only shots with a positive score are returned. A shot whose caption mentions an
    excluded term is dropped; `allowed` (keyframe IDs) restricts the search like --tag.
    """
    docs = [
        tokenize(r["caption"] + " " + " ".join(json.loads(r["subjects"]))) for r in rows
    ]
    scores = BM25(docs).scores(tokenize(text))
    banned = [set(tokenize(e)) for e in exclude]
    allowed_set = None if allowed is None else {int(i) for i in allowed}
    best: dict[tuple, float] = {}
    for r, doc, score in zip(rows, docs, scores, strict=True):
        if score <= 0 or (
            allowed_set is not None and r["keyframe_id"] not in allowed_set
        ):
            continue
        if any(b and b <= set(doc) for b in banned):
            continue
        key = (r["clip_id"], r["shot_index"])
        best[key] = max(best.get(key, 0.0), score)
    return sorted(best.items(), key=lambda kv: -kv[1])


RRF_K = 60  # the constant from Cormack et al. (2009), the usual default


def fuse(*rankings: list, k: int = RRF_K) -> list[tuple]:
    """Reciprocal Rank Fusion: score = sum over rankings of 1 / (k + rank).

    Each ranking is a list of keys, best first. Returns [(key, score)], best first.
    """
    total: dict = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            total[key] = total.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(total.items(), key=lambda kv: -kv[1])
