"""The test bench: measure search quality on your collections, and keep every run.

Questions come from several independent sources, so no single one decides alone:

  descriptions  a JSON Lines file written by any vision-language model, outside
                shotseek (`shotseek captions export` lists the keyframes; see
                docs/bench.md for the prompt). Each shot gives up to three questions:
                a short query, a specific query and a full description.
  titles        a CSV of human-written titles per file (e.g. the stock site's titles).
  manifest      a CSV of your own descriptions with the right file (the gold set).
  judgments     the 👍/👎 you give results in the app's Search tab (Dev mode).

Every question has one right clip. All clips of the chosen collections compete, so
the other clips are the distractors. Group questions are the exception: a word shared
by several human-written titles ("butterfly") becomes one question whose right
answers are all the clips with that word, scored with average precision (it rewards
putting every right clip near the top, not just one). Results are counted per clip (a clip's best shot
stands for it), like the app's "One result per clip" view:

  Recall@K  share of questions whose right clip is in the first K clips
  MRR       mean of 1/position (1st = 1, 2nd = 0.5 ... never found = 0)

Robustness needs no labels at all:

  images    a keyframe made darker, cropped, or shrunk and re-compressed should still
            find its own clip (the edited copies are temporary and deleted at once)
  phrasing  the short and the specific query for the same shot should agree on
            their top clips (overlap of the two top-10 lists)

Each run is saved as JSON under data/bench/runs/ and never overwritten.
Imported files are data only: sizes, line lengths and text are checked, nothing in
them is ever run.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import os
import random
import re
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from shotseek import __version__, captions, config, embed, evaluate, query, store
from shotseek.log import get_logger

log = get_logger(__name__)

RECALL_AT = (1, 5, 10)
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_LINE_BYTES = 16 * 1024
MAX_QUERY_CHARS = 400
MAX_QUESTIONS = 20_000
AGREE_TOP = 10
JUDGE_TOP = 10
DESCRIPTION_FIELDS = {
    "query_short": "desc_short",
    "query_specific": "desc_specific",
    "description": "desc_full",
}
IMAGE_EDITS = ("darker", "cropped", "low_quality")
GROUP_MIN = 2  # a word must name at least this many clips to make a group question
GROUP_MAX_SHARE = 0.2  # and at most this share of them (else it says too little)
WORD_RE = re.compile(r"[a-z]+")
# words that describe the footage or are too vague to search for on their own
GROUP_STOPWORDS = frozenset(
    """a an and the of on in at by with from to for into over under through near
    off up down out as is are its it this that these those amidst among around
    video videos footage clip shot shots view close closeup background effect
    animation animated loop looping motion art display showcase scene scenes
    beautiful vibrant colorful colourful festive elegant luxurious iconic dynamic
    abstract intricate traditional fresh cozy bright sparkling modern futuristic
    detail details style creative project projects outdoor outdoors indoor nature
    life time lapse aerial drone pov high angle low wide slow day night morning
    s two three one using bustling
    holding floating swaying putting perched pollinating emerging scattered
    sunlight light window ceiling table wall board""".split()  # noqa: SIM905 (easier to read and extend as text)
)
VERDICTS = ("up", "down")
RUN_NAME_RE = re.compile(r"^[0-9]{8}-[0-9]{6}_[a-z0-9._-]{1,60}(_[0-9]{1,3})?\.json$")


class BenchError(Exception):
    """A bench input or setting is not usable; the message says why."""


def bench_dir() -> Path:
    return config.DATA_DIR / "bench"


def runs_dir() -> Path:
    return bench_dir() / "runs"


def judgments_file() -> Path:
    return bench_dir() / "judgments.jsonl"


# --- the clips that compete ------------------------------------------------------------


ClipKey = tuple[str, str]  # (collection, clip_id)


@dataclass
class Collection:
    name: str
    conn: object
    index: object
    owners: dict[int, str]  # keyframe id -> clip_id


@dataclass
class Corpus:
    """The opened collections of one run, searched together with one model variant."""

    variant: str
    collections: list[Collection]
    paths: dict[ClipKey, str]  # clip -> its path inside the collection
    by_id: dict[str, set[ClipKey]]  # clip_id -> clips (the same file may be in two)
    by_name: dict[str, set[ClipKey]]  # lower-case file name -> clips

    @property
    def clip_count(self) -> int:
        return len(self.paths)

    def close(self) -> None:
        for c in self.collections:
            c.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_corpus(names: list[str], variant: str) -> Corpus:
    """Open the collections' indexes for one variant (all must have it)."""
    if not names:
        raise BenchError("choose at least one collection")
    opened: list[Collection] = []
    try:
        paths: dict[ClipKey, str] = {}
        by_id: dict[str, set[ClipKey]] = {}
        by_name: dict[str, set[ClipKey]] = {}
        for name in dict.fromkeys(names):
            db = config.INDEX_DIR / name / store.DB_NAME
            if not db.is_file():
                raise BenchError(f"no index for collection '{name}': sync it first")
            index_dir = config.INDEX_DIR / name
            conn = store.connect(db)
            opened.append(Collection(name, conn, None, {}))
            if variant not in store.indexed_models(conn):
                raise BenchError(
                    f"collection '{name}' has no {variant} index: sync it with that "
                    "model first"
                )
            opened[-1].index = store.open_index(conn, index_dir, variant)
            opened[-1].owners = {
                int(i): cid
                for i, cid in conn.execute("SELECT id, clip_id FROM keyframes")
            }
            for cid, path in conn.execute("SELECT clip_id, path FROM clips"):
                key = (name, cid)
                paths[key] = path
                by_id.setdefault(cid, set()).add(key)
                by_name.setdefault(Path(path).name.lower(), set()).add(key)
        return Corpus(variant, opened, paths, by_id, by_name)
    except BaseException:
        for c in opened:
            c.conn.close()
        raise


def rank_clips(corpus: Corpus, vector: np.ndarray) -> list[tuple[ClipKey, float]]:
    """Every clip of the corpus, best first, scored by its best keyframe."""
    best: dict[ClipKey, float] = {}
    for c in corpus.collections:
        if not c.index.size:
            continue
        scores, ids = c.index.search(vector, c.index.size)
        for score, kid in zip(scores, ids, strict=True):
            cid = c.owners.get(int(kid))
            if cid is None or not np.isfinite(score):
                continue
            key = (c.name, cid)
            if key not in best:  # results arrive best first
                best[key] = float(score)
    return sorted(best.items(), key=lambda kv: -kv[1])


# --- questions ------------------------------------------------------------------------


@dataclass
class Question:
    text: str
    targets: frozenset  # of ClipKey: any of them is a right answer
    source: str  # desc_short, titles, manifest ...
    ref: str = ""  # where it came from: a keyframe key, a file name, a CSV row


@dataclass
class LoadReport:
    source: str
    file: str
    sha256: str
    used: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


def _clean(value: object, limit: int = MAX_QUERY_CHARS) -> str | None:
    """Plain one-line text, or None if it is not usable as a question."""
    if not isinstance(value, str):
        return None
    text = " ".join(unicodedata.normalize("NFC", value).split())
    if not text or len(text) > limit:
        return None
    if any(
        ch in captions.BIDI_CONTROLS or unicodedata.category(ch) in ("Cc", "Cf")
        for ch in text
    ):
        return None
    return text


def clean_query(value: object) -> str | None:
    """The form a query is stored and compared in (None: not usable as a question)."""
    return _clean(value)


def _read_checked(path: Path) -> bytes:
    if not path.is_file():
        raise BenchError(f"no file at {path}")
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise BenchError(
            f"{path.name} is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB"
        )
    return path.read_bytes()


def load_descriptions(path: Path, corpus: Corpus) -> tuple[list[Question], LoadReport]:
    """Questions from a JSON Lines file of {"key", "query_short", "query_specific",
    "description"} (any subset of the three text fields). One keyframe per shot is
    used (the first in the file), so long shots do not count more than short ones."""
    raw = _read_checked(path)
    report = LoadReport("descriptions", path.name, hashlib.sha256(raw).hexdigest())
    questions: list[Question] = []
    seen_shots: set[tuple[str, str]] = set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        if len(line) > MAX_LINE_BYTES:
            report.skip("line too long")
            continue
        try:
            obj = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            report.skip("not valid JSON")
            continue
        key = obj.get("key") if isinstance(obj, dict) else None
        if not isinstance(key, str) or not captions.KEY_RE.match(key):
            report.skip("missing or malformed key")
            continue
        clip_id, shot = key.split("/")[:2]
        targets = corpus.by_id.get(clip_id)
        if not targets:
            report.skip("clip not in these collections")
            continue
        if (clip_id, shot) in seen_shots:
            report.skip("another keyframe of a shot already used")
            continue
        seen_shots.add((clip_id, shot))
        found = False
        for field_name, source in DESCRIPTION_FIELDS.items():
            text = _clean(obj.get(field_name))
            if text:
                questions.append(Question(text, frozenset(targets), source, key))
                found = True
        if found:
            report.used += 1
        else:
            report.skip("no usable text")
    return questions, report


def _csv_rows(raw: bytes, name: str) -> list[dict[str, str]]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise BenchError(f"{name} is not UTF-8 text") from None
    return list(csv.DictReader(io.StringIO(text)))


def _match_file(corpus: Corpus, value: str) -> set[ClipKey]:
    """Clips for a file column value: an exact path inside a collection, else the name."""
    exact = {k for k, p in corpus.paths.items() if p == value}
    return exact or corpus.by_name.get(Path(value).name.lower(), set())


def load_csv_questions(
    path: Path,
    corpus: Corpus,
    source: str,
    query_column: str,
    file_column: str,
) -> tuple[list[Question], LoadReport]:
    """Questions from a CSV: one per row, its text in query_column and its right clip
    named in file_column (a path inside a collection, or just the file name)."""
    raw = _read_checked(path)
    report = LoadReport(source, path.name, hashlib.sha256(raw).hexdigest())
    rows = _csv_rows(raw, path.name)
    if rows:
        for column in (query_column, file_column):
            if column not in rows[0]:
                raise BenchError(f"{path.name}: no column '{column}'")
    questions = []
    for number, row in enumerate(rows, start=2):
        text = _clean(row.get(query_column))
        file_value = (row.get(file_column) or "").strip()
        if not text or not file_value:
            report.skip("empty or unusable text")
            continue
        targets = _match_file(corpus, file_value)
        if not targets:
            report.skip("file not in these collections")
            continue
        if len(targets) > 1 and not any(corpus.paths[t] == file_value for t in targets):
            # the same name in two places: either counts, but say so
            report.skip("name found in several places (all count)")
        questions.append(Question(text, frozenset(targets), source, f"row {number}"))
        report.used += 1
    return questions, report


# --- judgments (👍/👎 from the Search tab) ----------------------------------------------


@dataclass
class Judgment:
    query: str
    collection: str
    clip_id: str
    path: str
    verdict: str  # up / down
    variant: str = ""
    at: str = ""


def add_judgment(j: Judgment) -> None:
    """Append one verdict (the newest verdict for a query and clip wins when read)."""
    text = _clean(j.query)
    if not text:
        raise BenchError("the query is empty or not plain text")
    if j.verdict not in VERDICTS:
        raise BenchError(f"verdict must be one of {', '.join(VERDICTS)}")
    record = asdict(j)
    record["query"] = text
    record["at"] = record["at"] or datetime.now().isoformat(timespec="seconds")
    target = judgments_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def remove_judgment(query_text: str, collection: str, clip_id: str) -> None:
    """Forget a verdict (written as a 'clear' line, so the file only ever grows)."""
    text = _clean(query_text)
    if not text:
        return
    target = judgments_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {"query": text, "collection": collection, "clip_id": clip_id}
    record["verdict"] = "clear"
    record["at"] = datetime.now().isoformat(timespec="seconds")
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_judgments(path: Path | None = None) -> dict[tuple[str, str, str], str]:
    """{(query, collection, clip_id): verdict}, the newest line winning."""
    path = path or judgments_file()
    if not path.is_file():
        return {}
    raw = _read_checked(path)
    verdicts: dict[tuple[str, str, str], str] = {}
    for line in raw.splitlines():
        if not line.strip() or len(line) > MAX_LINE_BYTES:
            continue
        try:
            obj = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(obj, dict):
            continue
        text = _clean(obj.get("query"))
        coll, cid, verdict = (
            obj.get("collection"),
            obj.get("clip_id"),
            obj.get("verdict"),
        )
        if not (text and isinstance(coll, str) and isinstance(cid, str)):
            continue
        key = (text, coll, cid)
        if verdict == "clear":
            verdicts.pop(key, None)
        elif verdict in VERDICTS:
            verdicts[key] = verdict
    return verdicts


# --- measuring ------------------------------------------------------------------------


@dataclass
class SourceResult:
    source: str
    questions: int
    recall: dict[str, float]  # "1", "5", "10" -> share
    mrr: float
    misses: list[dict]  # questions whose right clip was not first
    items: list[list] = field(default_factory=list)  # [ref, query, rank]: pairs runs


def _score(
    source: str, ranks: list[int | None], misses: list[dict], items: list[list]
) -> SourceResult:
    return SourceResult(
        source,
        len(ranks),
        {str(k): round(evaluate.recall_at_k(ranks, k), 4) for k in RECALL_AT},
        round(evaluate.mean_reciprocal_rank(ranks), 4),
        misses,
        items,
    )


def measure_questions(
    corpus: Corpus, questions: list[Question], vectors: np.ndarray
) -> tuple[list[SourceResult], dict[str, list[ClipKey]]]:
    """Recall@K and MRR per source. Also returns each question's top clips (for the
    phrasing check), keyed by the question's ref and source."""
    ranks: dict[str, list[int | None]] = {}
    misses: dict[str, list[dict]] = {}
    items: dict[str, list[list]] = {}
    tops: dict[str, list[ClipKey]] = {}
    for q, vector in zip(questions, vectors, strict=True):
        ranked = rank_clips(corpus, vector)
        rank = next(
            (pos for pos, (key, _) in enumerate(ranked, start=1) if key in q.targets),
            None,
        )
        ranks.setdefault(q.source, []).append(rank)
        items.setdefault(q.source, []).append([q.ref, q.text, rank])
        tops[f"{q.source}|{q.ref}"] = [k for k, _ in ranked[:AGREE_TOP]]
        if rank != 1:
            first = ranked[0][0] if ranked else None
            misses.setdefault(q.source, []).append(
                {
                    "query": q.text,
                    "rank": rank,
                    "right": min(corpus.paths[t] for t in q.targets),
                    "first": corpus.paths[first] if first else "",
                    "ref": q.ref,
                }
            )
    results = [
        _score(source, ranks[source], misses.get(source, []), items[source])
        for source in sorted(ranks)
    ]
    return results, tops


def phrasing_agreement(tops: dict[str, list[ClipKey]]) -> dict | None:
    """How much the short and the specific query of the same shot agree."""
    overlaps, same_first = [], 0
    for key, short_top in tops.items():
        source, ref = key.split("|", 1)
        if source != "desc_short":
            continue
        specific_top = tops.get(f"desc_specific|{ref}")
        if not specific_top or not short_top:
            continue
        a, b = set(short_top), set(specific_top)
        overlaps.append(len(a & b) / len(a | b))
        same_first += short_top[0] == specific_top[0]
    if not overlaps:
        return None
    return {
        "pairs": len(overlaps),
        "top10_overlap": round(float(np.mean(overlaps)), 4),
        "same_first": round(same_first / len(overlaps), 4),
    }


def _edit_image(src: Path, how: str, dst: Path) -> None:
    from PIL import Image, ImageEnhance

    with Image.open(src) as im:
        im = im.convert("RGB")
        if how == "darker":
            out = ImageEnhance.Brightness(im).enhance(0.45)
            out.save(dst, quality=90)
        elif how == "cropped":  # the middle 60% of each side
            w, h = im.size
            box = (int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8))
            im.crop(box).save(dst, quality=90)
        elif how == "low_quality":  # a quarter of the size, heavily compressed
            w, h = im.size
            small = im.resize((max(1, w // 4), max(1, h // 4)))
            small.save(dst, quality=20)
        else:
            raise BenchError(f"unknown image edit '{how}'")


def image_robustness(
    corpus: Corpus, embedder, samples: int, seed: int = 0
) -> dict | None:
    """Edited copies of sampled keyframes should still find their own clip."""
    if samples <= 0:
        return None
    pool: list[tuple[ClipKey, Path]] = []
    for c in corpus.collections:
        for cid, shot, frame in c.conn.execute(
            "SELECT clip_id, shot_index, keyframe FROM keyframes "
            "WHERE k = (SELECT MIN(k) FROM keyframes k2 "
            "WHERE k2.clip_id = keyframes.clip_id AND k2.shot_index = keyframes.shot_index) "
            "ORDER BY clip_id, shot_index"
        ):
            image = config.CACHE_DIR / frame
            if image.is_file():
                pool.append(((c.name, cid), image))
    if not pool:
        return None
    pool.sort(key=lambda item: (item[0], str(item[1])))  # same sample in any order
    chosen = random.Random(seed).sample(pool, min(samples, len(pool)))
    results: dict[str, dict] = {}
    with tempfile.TemporaryDirectory(prefix="shotseek-bench-") as tmp:
        for how in IMAGE_EDITS:
            paths, owners = [], []
            for n, (key, image) in enumerate(chosen):
                folder = Path(tmp) / how / key[1]
                folder.mkdir(parents=True, exist_ok=True)
                dst = folder / f"{n:05d}.jpg"
                try:
                    _edit_image(image, how, dst)
                except (OSError, ValueError):
                    continue
                paths.append(dst)
                owners.append(key)
            if not paths:
                continue
            vectors, ok = embedder.encode_images(paths)
            ranks: list[int | None] = []
            frames: list[str] = []
            for row, i in enumerate(ok):
                frames.append(f"{owners[i][0]}|{owners[i][1]}|{chosen[i][1].name}")
                ranked = rank_clips(corpus, vectors[row])
                ranks.append(
                    next(
                        (p for p, (k, _) in enumerate(ranked, 1) if k == owners[i]),
                        None,
                    )
                )
            results[how] = {
                "images": len(ranks),
                "recall_1": round(evaluate.recall_at_k(ranks, 1), 4),
                "recall_5": round(evaluate.recall_at_k(ranks, 5), 4),
                "items": [[f, r] for f, r in zip(frames, ranks, strict=True)],
            }
    return {"samples": len(chosen), "edits": results} if results else None


def judged_results(
    corpus: Corpus,
    embedder,
    verdicts: dict[tuple[str, str, str], str],
    templates: bool,
) -> dict | None:
    """Re-run every judged query: how many 👍 and 👎 clips are in the top 10 now."""
    names = {c.name for c in corpus.collections}
    by_query: dict[str, dict[ClipKey, str]] = {}
    for (text, coll, cid), verdict in verdicts.items():
        if coll in names and (coll, cid) in corpus.paths:
            by_query.setdefault(text, {})[(coll, cid)] = verdict
    if not by_query:
        return None
    texts = sorted(by_query)
    vectors = query.embed_texts(embedder, texts, templates)
    up_total = up_top = down_total = down_top = 0
    items: list[list] = []
    for text, vector in zip(texts, vectors, strict=True):
        top = {k for k, _ in rank_clips(corpus, vector)[:JUDGE_TOP]}
        for key, verdict in sorted(by_query[text].items()):
            inside = key in top
            if verdict == "up":
                up_total += 1
                up_top += inside
            else:
                down_total += 1
                down_top += inside
            good = inside if verdict == "up" else not inside
            items.append([f"{text}|{key[0]}|{key[1]}|{verdict}", int(good)])
    return {
        "queries": len(texts),
        "liked": up_total,
        "liked_in_top10": round(up_top / up_total, 4) if up_total else None,
        "disliked": down_total,
        "disliked_in_top10": round(down_top / down_total, 4) if down_total else None,
        "items": items,
    }


def _singular(word: str) -> str:
    """captions.singular, but leaving words like christmas, canvas, cactus alone."""
    return word if word.endswith(("as", "is", "us", "ss")) else captions.singular(word)


def group_questions(
    title_questions: list[Question], corpus_size: int
) -> list[Question]:
    """Words shared by several titles, each a question with all those clips right.

    When a word only ever appears as part of the same two-word phrase in those titles
    ("prayer" in "prayer flags"), the phrase is the question: searched alone, the word
    would mean something else. Words describing position, light or a setting rather
    than a subject (window, holding, sunlight...) are left out."""
    clips_by_word: dict[str, set] = {}
    clips_by_pair: dict[str, set] = {}
    for q in title_questions:
        words = [_singular(w) for w in WORD_RE.findall(q.text.lower())]
        usable = [w if len(w) > 2 and w not in GROUP_STOPWORDS else None for w in words]
        for word in {w for w in usable if w}:
            clips_by_word.setdefault(word, set()).update(q.targets)
        for a, b in itertools.pairwise(usable):
            if a and b:
                clips_by_pair.setdefault(f"{a} {b}", set()).update(q.targets)
    limit = max(GROUP_MIN, int(corpus_size * GROUP_MAX_SHARE))
    chosen: dict[str, set] = {}
    for word, clips in sorted(clips_by_word.items()):
        if not GROUP_MIN <= len(clips) <= limit:
            continue
        phrase = next(
            (
                pair
                for pair, pair_clips in sorted(clips_by_pair.items())
                if word in pair.split() and pair_clips == clips
            ),
            word,
        )
        chosen.setdefault(phrase, clips)
    return [
        Question(text, frozenset(clips), "title_groups", f"{len(clips)} clips")
        for text, clips in sorted(chosen.items())
    ]


def measure_groups(
    corpus: Corpus, questions: list[Question], vectors: np.ndarray
) -> dict | None:
    """Mean average precision of group questions, and the share of each group's
    clips that make the top 5 (capped at 5 when a group is bigger)."""
    if not questions:
        return None
    aps, top5, rows = [], [], []
    for q, vector in zip(questions, vectors, strict=True):
        ranked = [k for k, _ in rank_clips(corpus, vector)]
        ap = evaluate.average_precision(ranked, set(q.targets))
        hit5 = len(set(ranked[:5]) & q.targets) / min(5, len(q.targets))
        aps.append(ap)
        top5.append(hit5)
        rows.append(
            {
                "query": q.text,
                "clips": len(q.targets),
                "ap": round(ap, 4),
                "top5": round(hit5, 4),
            }
        )
    rows.sort(key=lambda r: r["ap"])
    return {
        "questions": len(questions),
        "map": round(float(np.mean(aps)), 4),
        "top5": round(float(np.mean(top5)), 4),
        "groups": rows,
    }


def compare_lines(a: dict, b: dict) -> Iterable[str]:
    """Two runs side by side (A = older, B = newer), with a warning when they were not
    asked the same questions on the same clips (then the numbers don't compare)."""
    sa, sb = a["settings"], b["settings"]
    yield f"A  {sa['variant']}  {', '.join(sa['collections'])}  {a.get('created', '')}  {sa.get('note', '')}"
    yield f"B  {sb['variant']}  {', '.join(sb['collections'])}  {b.get('created', '')}  {sb.get('note', '')}"
    files_a = {(i["source"], i["sha256"]) for i in a.get("inputs", [])}
    files_b = {(i["source"], i["sha256"]) for i in b.get("inputs", [])}
    warnings = []
    if a.get("clips") != b.get("clips") or set(sa["collections"]) != set(
        sb["collections"]
    ):
        warnings.append(
            f"different clips ({a.get('clips')} vs {b.get('clips')}): scores don't "
            "compare directly"
        )
    if files_a != files_b:
        warnings.append("different question files: compare only the shared sources")
    if sa.get("templates") != sb.get("templates"):
        warnings.append("prompt templates differ (this may be the point of the test)")
    for w in warnings:
        yield f"  ! {w}"
    yield ""
    yield from compare_verdict(a, b)

    def delta(x, y, digits=2):
        if x is None or y is None:
            return f"{'-' if x is None else f'{x:.{digits}f}':>6} {'-' if y is None else f'{y:.{digits}f}':>6}"
        d = y - x
        sign = "+" if d > 0 else ""
        return f"{x:>6.{digits}f} {y:>6.{digits}f} {sign}{d:.{digits}f}"

    by_a = {r["source"]: r for r in a.get("sources", [])}
    by_b = {r["source"]: r for r in b.get("sources", [])}
    if by_a or by_b:
        yield f"\n  {'questions from':<16}{'R@1  A      B':>22}{'R@5  A      B':>24}{'MRR  A      B':>24}"
        for source in sorted(set(by_a) | set(by_b)):
            ra, rb = by_a.get(source), by_b.get(source)
            parts = []
            for key in ("1", "5"):
                parts.append(delta(ra and ra["recall"][key], rb and rb["recall"][key]))
            parts.append(delta(ra and ra["mrr"], rb and rb["mrr"], 3))
            yield f"  {source:<16}" + "   ".join(f"{p:<21}" for p in parts)
    ga, gb = a.get("groups"), b.get("groups")
    if ga or gb:
        yield (
            "  group questions mAP: "
            + delta(ga and ga["map"], gb and gb["map"])
            + "   top 5: "
            + delta(ga and ga["top5"], gb and gb["top5"])
        )
    ia, ib = a.get("images"), b.get("images")
    if ia or ib:
        for how in IMAGE_EDITS:
            x = ia and ia["edits"].get(how, {}).get("recall_1")
            y = ib and ib["edits"].get(how, {}).get("recall_1")
            yield f"  images {how:<12} R@1 " + delta(x, y)
    ja, jb = a.get("judgments"), b.get("judgments")
    if ja or jb:
        yield "  👍 in top 10:  " + delta(
            ja and ja["liked_in_top10"], jb and jb["liked_in_top10"]
        )
        yield "  👎 in top 10:  " + delta(
            ja and ja["disliked_in_top10"], jb and jb["disliked_in_top10"]
        )


# --- the verdict, in words ---------------------------------------------------------------

DESCRIPTION_SOURCES = {"desc_short", "desc_specific", "desc_full"}
SOURCE_NAMES = {
    "desc_short": "short descriptions",
    "desc_specific": "specific descriptions",
    "desc_full": "full descriptions",
    "titles": "titles",
    "manifest": "your descriptions",
}
RESAMPLES = 2000  # how many reshuffles the noise test makes
MIN_PAIRED = 10  # fewer paired questions than this: too few to tell


def _often(share: float) -> str:
    if share >= 0.97:
        return "almost always"
    if share >= 0.85:
        return "usually"
    if share >= 0.6:
        return "more often than not"
    if share >= 0.4:
        return "about half the time"
    return "rarely"


def _pct(share: float) -> str:
    return f"{share * 100:.0f}%"


HOW_TO_READ = """\
How to read a Bench report

The Bench asks questions whose right answer is known, searches all the clips of the
chosen collections, and notes where the right clip landed. Every other clip is a
distractor, so more clips make each question harder.

Start with "What this run says": the same findings in plain words.

Where the questions come from
  descriptions   written by a vision model from each shot's keyframe (short,
                 specific and full). Easy for search: they describe the very frame
                 it looks at, so expect high scores.
  titles         written by people (e.g. a stock site's titles). Closer to real use.
  your descriptions   your own descriptions of clips (the gold set).
  group questions     a word several titles share ("butterfly"): every clip with it
                 is a right answer. The hardest kind, and the most like real searching.
  your 👍/👎      searches you judged on the Search tab, asked again.

The numbers
  R@1   share of questions whose right clip came first. 0.88 = 88 of 100.
  R@5   ... in the first 5. R@10: in the first 10.
  MRR   average of 1/position: 1st counts 1, 2nd 0.5, 3rd 0.33, not found 0.
        One number that rewards finding the clip early.
  mAP   for group questions: how near the top ALL the right clips are (1 = all of
        them first, before any wrong clip).
  👍 in the first 10   higher is better.   👎 in the first 10   lower is better.
  images   darker, cropped and compressed copies of keyframes should still find
        their own clip: robustness to picture quality.

Comparing two runs (select two in the table)
  Only change one thing between them (a model, a setting), and keep the same
  collections and question files: the report warns when they differ.
  Each measure is labelled better, worse or "no real difference". With 100
  questions, one question is worth 1%, so small differences can be chance. The
  Bench checks that by drawing the same questions at random thousands of times: a
  change counts only if it holds in nearly all of those draws.
  The Overall line sums it up: better (adopt it), worse (keep the old), mixed
  (decide by what matters most to you) or no real difference (keep the faster or
  simpler one).

Fair testing
  Tuning while looking at the same questions makes scores look better than real
  use. Keep some searches you never look at while tuning, and try them once at the
  end.
"""


def verdict_lines(record: dict) -> list[str]:
    """What one run says, in plain words (the top of every report)."""
    lines: list[str] = []
    sources = record.get("sources") or []
    total = sum(r["questions"] for r in sources)
    if total:
        r1 = sum(r["recall"]["1"] * r["questions"] for r in sources) / total
        r5 = sum(r["recall"]["5"] * r["questions"] for r in sources) / total
        lines.append(
            f"Puts the right clip first for {_pct(r1)} of {total} questions, and in the "
            f"first 5 for {_pct(r5)}."
        )
        misses = [m for r in sources for m in r["misses"]]
        if misses:
            near = sum(1 for m in misses if m["rank"] is not None and m["rank"] <= 3)
            deep = sum(1 for m in misses if m["rank"] is None or m["rank"] > 10)
            lines.append(
                f"Of {len(misses)} misses, {near} have the right clip 2nd or 3rd: "
                "often a look-alike won, so search had the subject right."
                + (
                    f" {deep} are beyond 10th: worth a look (they may be wrong "
                    "questions, not wrong search)."
                    if deep
                    else ""
                )
            )
        if {r["source"] for r in sources} & DESCRIPTION_SOURCES:
            lines.append(
                "Caution: model-written descriptions describe the very frames search "
                "looks at, so they score higher than real use. Titles, your own "
                "descriptions and your 👍/👎 are closer to real use."
            )
    g = record.get("groups")
    if g:
        hardest = ", ".join(r["query"] for r in g["groups"][:3])
        lines.append(
            f"Finding every clip of a kind (group questions): {_often(g['top5'])} "
            f"({_pct(g['top5'])} of each group in the first 5, mAP {g['map']:.2f}). "
            f"Hardest: {hardest}."
        )
    j = record.get("judgments")
    if j and j.get("liked"):
        lines.append(
            f"Of the {j['liked']} clips you marked right, {_pct(j['liked_in_top10'])} "
            f"are in the first 10."
            + (
                f" {_pct(j['disliked_in_top10'])} of the {j['disliked']} you marked "
                "wrong are still there (it starts high, since you judged mostly top "
                "results; lower is better when comparing runs)."
                if j.get("disliked")
                else ""
            )
        )
    im = record.get("images")
    if im and im.get("edits"):
        worst_how, worst = min(im["edits"].items(), key=lambda kv: kv[1]["recall_1"])
        best = min(v["recall_1"] for v in im["edits"].values())
        if best >= 0.97:
            lines.append(
                "Edited keyframes (darker, cropped, compressed) still find their own "
                "clip: search is robust to picture quality."
            )
        else:
            lines.append(
                f"Edited keyframes mostly still find their own clip; "
                f"{worst_how.replace('_', ' ')} ones the least ({_pct(worst['recall_1'])})."
            )
    p = record.get("phrasing")
    if p:
        lines.append(
            f"Short and detailed wordings of the same shot agree on the first clip "
            f"{_pct(p['same_first'])} of the time."
        )
    return lines


def paired_change(old: list[float], new: list[float], seed: int = 0) -> dict:
    """Mean change new - old over paired items, with a 95% range from resampling:
    the same questions drawn at random with replacement, RESAMPLES times. A change
    counts as real only if that range doesn't include zero."""
    diffs = np.asarray(new, dtype=float) - np.asarray(old, dtype=float)
    if len(diffs) < MIN_PAIRED:
        return {"n": len(diffs), "verdict": "too few to tell"}
    if not diffs.any():
        return {
            "n": len(diffs),
            "mean": 0.0,
            "low": 0.0,
            "high": 0.0,
            "verdict": "same",
        }
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(RESAMPLES, len(diffs)))].mean(1)
    low, high = (float(x) for x in np.percentile(means, [2.5, 97.5]))
    verdict = "better" if low > 0 else "worse" if high < 0 else "no real difference"
    return {
        "n": len(diffs),
        "mean": round(float(diffs.mean()), 4),
        "low": round(low, 4),
        "high": round(high, 4),
        "verdict": verdict,
    }


def _rr(rank) -> float:
    return 0.0 if rank is None else 1.0 / rank


def compare_measures(a: dict, b: dict) -> list[tuple[str, dict]]:
    """Paired comparisons for every measure both runs share (questions matched by
    their wording and where they came from, so only shared questions count)."""
    out: list[tuple[str, dict]] = []
    by_a = {r["source"]: r for r in a.get("sources", [])}
    by_b = {r["source"]: r for r in b.get("sources", [])}
    for source in sorted(set(by_a) & set(by_b)):
        ia = {(x[0], x[1]): x[2] for x in by_a[source].get("items", [])}
        ib = {(x[0], x[1]): x[2] for x in by_b[source].get("items", [])}
        keys = sorted(set(ia) & set(ib))
        if keys:
            out.append(
                (
                    SOURCE_NAMES.get(source, source),
                    paired_change(
                        [_rr(ia[k]) for k in keys], [_rr(ib[k]) for k in keys]
                    ),
                )
            )
    ga, gb = a.get("groups") or {}, b.get("groups") or {}
    if ga and gb:
        pa = {r["query"]: r["ap"] for r in ga.get("groups", [])}
        pb = {r["query"]: r["ap"] for r in gb.get("groups", [])}
        keys = sorted(set(pa) & set(pb))
        if keys:
            out.append(
                (
                    "group questions",
                    paired_change([pa[k] for k in keys], [pb[k] for k in keys]),
                )
            )
    ja, jb = a.get("judgments") or {}, b.get("judgments") or {}
    if ja.get("items") and jb.get("items"):
        pa, pb = dict(ja["items"]), dict(jb["items"])
        keys = sorted(set(pa) & set(pb))
        if keys:
            out.append(
                (
                    "your 👍/👎",
                    paired_change([pa[k] for k in keys], [pb[k] for k in keys]),
                )
            )
    ea = (a.get("images") or {}).get("edits", {})
    eb = (b.get("images") or {}).get("edits", {})
    for how in IMAGE_EDITS:
        if how in ea and how in eb and ea[how].get("items") and eb[how].get("items"):
            pa = {x[0]: x[1] for x in ea[how]["items"]}
            pb = {x[0]: x[1] for x in eb[how]["items"]}
            keys = sorted(set(pa) & set(pb))
            if keys:
                out.append(
                    (
                        f"{how.replace('_', ' ')} keyframes",
                        paired_change(
                            [_rr(pa[k]) for k in keys], [_rr(pb[k]) for k in keys]
                        ),
                    )
                )
    return out


def untested_measures(a: dict, b: dict) -> list[str]:
    """Measures both runs have but can't be paired (a run saved before per-question
    results were kept): they aren't part of the verdict, and the report says so."""
    names = []
    by_a = {r["source"]: r for r in a.get("sources", [])}
    by_b = {r["source"]: r for r in b.get("sources", [])}
    for source in sorted(set(by_a) & set(by_b)):
        if not (by_a[source].get("items") and by_b[source].get("items")):
            names.append(SOURCE_NAMES.get(source, source))
    if (a.get("groups") and b.get("groups")) and not (
        a["groups"].get("groups") and b["groups"].get("groups")
    ):
        names.append("group questions")
    ja, jb = a.get("judgments") or {}, b.get("judgments") or {}
    if ja and jb and not (ja.get("items") and jb.get("items")):
        names.append("your 👍/👎")
    ea = (a.get("images") or {}).get("edits", {})
    eb = (b.get("images") or {}).get("edits", {})
    for how in IMAGE_EDITS:
        if (
            how in ea
            and how in eb
            and not (ea[how].get("items") and eb[how].get("items"))
        ):
            names.append(f"{how.replace('_', ' ')} keyframes")
    return names


def compare_verdict(a: dict, b: dict) -> list[str]:
    """The comparison in words: each measure better / worse / no real difference,
    then one overall line."""
    measures = compare_measures(a, b)
    untested = untested_measures(a, b)
    if not measures:
        return [
            (
                "No noise test: these runs were saved before per-question results "
                "were kept (or share no questions). Compare the numbers below with care."
            )
        ]
    lines = []
    better = [name for name, m in measures if m["verdict"] == "better"]
    worse = [name for name, m in measures if m["verdict"] == "worse"]
    for name, m in measures:
        if m["verdict"] in ("better", "worse"):
            lines.append(
                f"  {name}: B is {m['verdict']} (average change {m['mean']:+.3f}, "
                f"range {m['low']:+.3f} to {m['high']:+.3f}, {m['n']} questions)"
            )
        else:
            lines.append(f"  {name}: {m['verdict']} ({m['n']} questions)")
    seconds = (a.get("seconds"), b.get("seconds"))
    if worse and better:
        overall = (
            f"Overall: MIXED. B is better on {', '.join(better)} but worse on "
            f"{', '.join(worse)}. Decide by which matters more for your footage."
        )
    elif worse:
        overall = f"Overall: B is WORSE ({', '.join(worse)}). Keep A."
    elif better:
        overall = (
            f"Overall: B is BETTER ({', '.join(better)}) and worse on nothing: worth "
            "adopting."
        )
    else:
        overall = "Overall: NO REAL DIFFERENCE. Keep whichever is faster or simpler" + (
            f" (A took {seconds[0]} s, B {seconds[1]} s)."
            if all(isinstance(x, (int, float)) for x in seconds)
            else "."
        )
    if untested:
        overall += (
            f" Based on {len(measures)} of {len(measures) + len(untested)} measures: "
            "the others couldn't be tested."
        )
        lines.append(
            "  not tested (a run saved before per-question results were kept): "
            + ", ".join(untested)
        )
    return [overall, *lines]


def delete_run(name: str, folder: Path | None = None) -> None:
    """Delete one saved run by its file name (only files named like runs, only here)."""
    folder = folder or runs_dir()
    if not RUN_NAME_RE.match(name):
        raise BenchError(f"{name!r} is not a run file name")
    target = folder / name
    if not target.is_file():
        raise BenchError(f"no saved run named {name!r}")
    target.unlink()


# --- one run --------------------------------------------------------------------------


@dataclass
class RunSettings:
    collections: list[str]
    model: str
    crop: str
    templates: bool = True
    descriptions: Path | None = None
    titles: Path | None = None
    titles_query_column: str = "title"
    titles_file_column: str = "file"
    manifest: Path | None = None
    manifest_query_column: str = "description"
    manifest_file_column: str = "filename"
    image_samples: int = 40
    use_judgments: bool = True
    note: str = ""


EmbedderLoader = Callable[[str, Path | None, str], object]


def run(
    settings: RunSettings,
    load_embedder: EmbedderLoader | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Measure one setting and return the run record (see save_run)."""
    say = on_progress or (lambda _msg: None)
    variant = embed.variant_name(settings.model, settings.crop)
    started = time.perf_counter()
    loader = load_embedder or embed.load_embedder
    names = sorted(dict.fromkeys(settings.collections))  # order never matters
    with open_corpus(names, variant) as corpus:
        questions: list[Question] = []
        loads: list[LoadReport] = []
        if settings.descriptions:
            qs, report = load_descriptions(settings.descriptions, corpus)
            questions += qs
            loads.append(report)
        if settings.titles:
            qs, report = load_csv_questions(
                settings.titles,
                corpus,
                "titles",
                settings.titles_query_column,
                settings.titles_file_column,
            )
            questions += qs
            loads.append(report)
        if settings.manifest:
            qs, report = load_csv_questions(
                settings.manifest,
                corpus,
                "manifest",
                settings.manifest_query_column,
                settings.manifest_file_column,
            )
            questions += qs
            loads.append(report)
        verdicts = load_judgments() if settings.use_judgments else {}
        if not questions and not verdicts and settings.image_samples <= 0:
            raise BenchError(
                "nothing to measure: give a descriptions, titles or manifest file, "
                "judge some results, or allow image checks"
            )
        if len(questions) > MAX_QUESTIONS:
            raise BenchError(f"more than {MAX_QUESTIONS} questions; use fewer files")
        say(f"{corpus.clip_count} clips, {len(questions)} questions; loading the model")
        embedder = loader(settings.model, None, settings.crop)
        say("asking the questions")
        vectors = query.embed_texts(
            embedder, [q.text for q in questions], settings.templates
        )
        results, tops = measure_questions(corpus, questions, vectors)
        groups = group_questions(
            [q for q in questions if q.source == "titles"], corpus.clip_count
        )
        group_result = None
        if groups:
            say(f"asking {len(groups)} group questions")
            group_vectors = query.embed_texts(
                embedder, [q.text for q in groups], settings.templates
            )
            group_result = measure_groups(corpus, groups, group_vectors)
        say("checking robustness")
        images = image_robustness(corpus, embedder, settings.image_samples)
        judged = judged_results(corpus, embedder, verdicts, settings.templates)
        record = {
            "shotseek": __version__,
            "created": datetime.now().isoformat(timespec="seconds"),
            "seconds": 0.0,
            "settings": {
                "collections": names,
                "model": settings.model,
                "crop": settings.crop,
                "variant": variant,
                "templates": settings.templates,
                "note": settings.note[:200],
            },
            "clips": corpus.clip_count,
            "inputs": [asdict(r) for r in loads],
            "sources": [asdict(r) for r in results],
            "groups": group_result,
            "phrasing": phrasing_agreement(tops),
            "images": images,
            "judgments": judged,
        }
    record["seconds"] = round(time.perf_counter() - started, 2)
    return record


def save_run(record: dict, folder: Path | None = None) -> Path:
    """Write a run record as a new file (never overwrites); returns its path."""
    folder = folder or runs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    variant = re.sub(r"[^a-z0-9._-]", "-", record["settings"]["variant"].lower())[:60]
    target = folder / f"{stamp}_{variant}.json"
    n = 1
    while target.exists():
        target = folder / f"{stamp}_{variant}_{n}.json"
        n += 1
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return target


def list_runs(folder: Path | None = None) -> list[Path]:
    """Saved runs, newest first (only files named the way save_run names them)."""
    folder = folder or runs_dir()
    if not folder.is_dir():
        return []
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and RUN_NAME_RE.match(p.name)),
        reverse=True,
    )


def load_run(path: Path) -> dict:
    raw = _read_checked(path)
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BenchError(f"{path.name} is not a run record") from None
    if not isinstance(record, dict) or "settings" not in record:
        raise BenchError(f"{path.name} is not a run record")
    return record


def summary_lines(record: dict, misses: int = 0) -> Iterable[str]:
    """A plain-text report of one run (the CLI prints it; the app shows a table)."""
    s = record["settings"]
    said = verdict_lines(record)
    if said:
        yield "What this run says"
        for line in said:
            yield f"  - {line}"
        yield ""
    yield (
        f"{s['variant']}  |  {', '.join(s['collections'])}  |  {record['clips']} clips"
        f"  |  templates {'on' if s['templates'] else 'off'}  |  {record['seconds']} s"
    )
    for inp in record["inputs"]:
        skipped = ", ".join(f"{n} {why}" for why, n in inp["skipped"].items())
        yield f"  {inp['source']}: {inp['file']} ({inp['used']} used{'; ' + skipped if skipped else ''})"
    if record["sources"]:
        header = "".join(f"  R@{k:<4}" for k in RECALL_AT)
        yield f"\n  {'questions from':<16}{'count':>6}{header}  MRR"
        for r in record["sources"]:
            recalls = "".join(f"  {r['recall'][str(k)]:<6.2f}" for k in RECALL_AT)
            yield f"  {r['source']:<16}{r['questions']:>6}{recalls}  {r['mrr']:.3f}"
    if record.get("groups"):
        g = record["groups"]
        yield (
            f"\n  group questions (words shared by titles): {g['questions']}, "
            f"mAP {g['map']:.2f}, share of each group in the top 5 {g['top5']:.2f}"
        )
        hardest = ", ".join(
            f"{r['query']} ({r['clips']}) {r['ap']:.2f}" for r in g["groups"][:5]
        )
        yield f"    hardest: {hardest}"
    if record.get("phrasing"):
        p = record["phrasing"]
        yield (
            f"\n  phrasing: short vs specific query, {p['pairs']} shots: "
            f"top-10 overlap {p['top10_overlap']:.2f}, same first clip {p['same_first']:.2f}"
        )
    if record.get("images"):
        im = record["images"]
        parts = ", ".join(
            f"{how} {v['recall_1']:.2f}/{v['recall_5']:.2f}"
            for how, v in im["edits"].items()
        )
        yield f"  images: {im['samples']} keyframes edited, own clip R@1/R@5: {parts}"
    if record.get("judgments"):
        j = record["judgments"]
        liked = "-" if j["liked_in_top10"] is None else f"{j['liked_in_top10']:.2f}"
        disliked = (
            "-" if j["disliked_in_top10"] is None else f"{j['disliked_in_top10']:.2f}"
        )
        yield (
            f"  your judgments: {j['queries']} queries; 👍 still in top 10: {liked} "
            f"(of {j['liked']}), 👎 in top 10: {disliked} (of {j['disliked']})"
        )
    if misses:
        for r in record["sources"]:
            if not r["misses"]:
                continue
            yield f"\n  {r['source']}: not ranked first (showing {min(misses, len(r['misses']))})"
            for m in sorted(r["misses"], key=lambda m: m["rank"] or 10**9)[:misses]:
                rank = "-" if m["rank"] is None else m["rank"]
                text = m["query"] if len(m["query"]) <= 60 else m["query"][:57] + "..."
                yield f"    {rank:>4}  {text}  -> right: {Path(m['right']).name}, first: {Path(m['first']).name}"
