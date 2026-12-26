"""Ingest a folder of videos: probe, detect shots, save keyframes, write tables.

Incremental. Each clip gets one JSON record, named by its content fingerprint
(clip ID), in <out_dir>/records/. On a re-run a clip is:
  new        no record yet                      -> processed
  unchanged  record matches, files present      -> skipped
  moved      same content, different path       -> only the path is updated
  updated    settings changed, or --force       -> processed again
  duplicate  same content as another file       -> skipped
  error      could not be read                  -> reported, the rest continue
  copying    still being written (e.g. a copy   -> skipped this run, picked up by the
             in progress)                          next sync; an older version stays
Records whose clip is no longer on disk are reported as missing, never deleted.

The records are then flattened into three tidy tables, linked by clip_id:
  clips.csv      one row per video
  shots.csv      one row per shot
  keyframes.csv  one row per keyframe (paths relative to the cache folder)
"""

import csv
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from shotseek import __version__, keyframes, media, probe, shots
from shotseek.log import get_logger
from shotseek.shots import ShotSettings

log = get_logger(__name__)

RECORD_VERSION = 1  # bump when the record layout or processing logic changes

# A file modified less than this many seconds ago is treated as still being copied and
# left for the next sync. Copy tools (Finder, cp, Explorer) keep updating the
# modification time while they write, so a finished copy goes quiet. Files that look
# settled but still change while being processed are caught by a second check.
SETTLE_S = 10.0
COPYING = "still being copied; will be picked up by the next sync"


@dataclass(frozen=True)
class IngestSettings:
    detection: ShotSettings = field(default_factory=ShotSettings)
    keyframe_every_s: float = 10.0
    keyframe_short_side: int = keyframes.KEYFRAME_SHORT_SIDE
    keyframe_quality: int = keyframes.KEYFRAME_QUALITY

    def settings_id(self) -> str:
        """Short hash of every setting that affects the results."""
        payload = json.dumps({"v": RECORD_VERSION, **asdict(self)}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]


@dataclass
class IngestReport:
    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    fingerprinted: int = 0  # files read to fingerprint (the rest reused size+mtime)
    excluded: list[str] = field(
        default_factory=list
    )  # on record, now excluded by rules
    copying: list[str] = field(default_factory=list)  # skipped: still being written

    def add(self, status: str) -> None:
        self.counts[status] = self.counts.get(status, 0) + 1


def _write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file and rename, so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _load_record(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _files_present(record: dict, cache_dir: Path) -> bool:
    return all(
        (cache_dir / k["keyframe"]).is_file() and (cache_dir / k["thumb"]).is_file()
        for k in record["keyframes"]
    )


def _versions() -> dict[str, str]:
    out = {"shotseek": __version__}
    for pkg in ("scenedetect", "opencv-python"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def process_clip(
    path: Path, root: Path, cid: str, settings: IngestSettings, cache_dir: Path
) -> dict:
    """Probe, detect shots and save keyframes for one video. Returns its record."""
    info = probe.probe(path, root)
    found, fps = shots.detect_shots(path, settings.detection)
    keys = keyframes.extract_keyframes(
        path,
        found,
        fps,
        cid,
        cache_dir / "keyframes",
        cache_dir / "thumbs",
        every_s=settings.keyframe_every_s,
        short_side=settings.keyframe_short_side,
        jpeg_quality=settings.keyframe_quality,
    )
    return {
        "record_version": RECORD_VERSION,
        "clip_id": cid,
        "path": media.media_key(path, root),
        "settings_id": settings.settings_id(),
        "settings": asdict(settings),
        "probe": info.to_row(),
        "fps_exact": f"{fps.numerator}/{fps.denominator}",
        "shots": [
            {
                "shot_index": s.index,
                "start_frame": s.start_frame,
                "end_frame": s.end_frame,
                "start_s": s.start_s,
                "end_s": s.end_s,
                "duration_s": s.duration_s,
                "start_tc": s.start_tc,
                "end_tc": s.end_tc,
            }
            for s in found
        ],
        "keyframes": [
            {
                "shot_index": k.shot_index,
                "k": k.k,
                "frame": k.frame,
                "time_s": k.time_s,
                "sharpness": k.sharpness,
                "keyframe": k.path.relative_to(cache_dir).as_posix(),
                "thumb": k.thumb_path.relative_to(cache_dir).as_posix(),
            }
            for k in keys
        ],
        "versions": _versions(),
        "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def ingest(
    root: Path,
    out_dir: Path,
    cache_dir: Path,
    settings: IngestSettings | None = None,
    force: bool = False,
    on_clip: Callable[[str, str, str], None] | None = None,
    videos: list[Path] | None = None,
    excluded: set[str] | frozenset = frozenset(),
    on_plan: Callable[[list[tuple[str, int]]], None] | None = None,
    settle_s: float | None = None,
) -> IngestReport:
    """Ingest videos under root. on_clip(status, path, detail) reports progress.

    videos: the files to process (default: every video under root); excluded: paths
    (relative, '/') left out by collection rules, so they are not reported as missing.
    on_plan([(path, bytes), ...]) is called once with the clips that will be processed,
    before the slow part starts (for estimates and progress).

    Fingerprints are reused for files whose size and modification time are unchanged
    since the last run (kept in <out_dir>/fingerprints.json), so an unchanged library
    is not re-read; --force fingerprints every file again.

    settle_s: files modified more recently than this are skipped as still being copied
    (default SETTLE_S). A file that changes while it is processed is skipped too, so a
    half-copied clip is never indexed.
    """
    settle = SETTLE_S if settle_s is None else settle_s
    settings = settings or IngestSettings()
    sid = settings.settings_id()
    records_dir = out_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    report = IngestReport()
    seen: dict[str, str] = {}
    # path -> clip ID on record, to tell "replaced" (same path, new content) from "new"
    on_record: dict[str, str] = {}
    for record_path in records_dir.glob("*.json"):
        rec = _load_record(record_path)
        if rec:
            on_record[rec["path"]] = record_path.stem

    def note(status: str, key: str, detail: str = "") -> None:
        report.add(status)
        if on_clip:
            on_clip(status, key, detail)

    def still_copying(key: str) -> None:
        report.copying.append(key)
        note("copying", key, COPYING)

    # Pass 1: fingerprint every file. Identical files share one clip ID; the copy
    # already on record (if any) stays the primary, the others are duplicates.
    known = {} if force else _load_fingerprints(out_dir)
    fingerprints: dict[str, list] = {}
    sizes: dict[str, int] = {}
    groups: dict[str, list[tuple[Path, str]]] = {}
    for path in media.find_videos(root) if videos is None else videos:
        key = media.media_key(path, root)
        try:
            st = path.stat()
            cached = known.get(key)
            if cached and cached[0] == st.st_size and cached[1] == st.st_mtime_ns:
                cid = cached[2]
            elif abs(time.time() - st.st_mtime) < settle:
                # abs(): a network drive whose clock runs slightly ahead counts too
                still_copying(key)
                continue
            else:
                cid = media.clip_id(path)
                report.fingerprinted += 1
        except OSError as exc:
            report.errors.append(f"{key}: cannot read: {exc}")
            note("error", key, str(exc))
            continue
        fingerprints[key] = [st.st_size, st.st_mtime_ns, cid]
        sizes[key] = st.st_size
        groups.setdefault(cid, []).append((path, key))

    # Pass 2: decide what each clip needs, then process (the slow part).
    plan = []
    for cid, members in groups.items():
        record_path = records_dir / f"{cid}.json"
        old = _load_record(record_path)
        members.sort(key=lambda m: (old is None or m[1] != old.get("path"), m[1]))
        reusable = (
            old is not None
            and not force
            and old.get("settings_id") == sid
            and old.get("record_version") == RECORD_VERSION
            and _files_present(old, cache_dir)
        )
        plan.append((cid, members, record_path, old, reusable))
    if on_plan:
        on_plan([(m[0][1], sizes[m[0][1]]) for _, m, _, _, r in plan if not r])

    for cid, members, record_path, old, reusable in plan:
        path, key = members[0]
        seen[cid] = key
        for _, dup_key in members[1:]:
            note("duplicate", dup_key, f"same content as {key}")
        if reusable:
            if old["path"] != key:
                previous = old["path"]
                old["path"] = key
                _write_atomic(record_path, json.dumps(old, indent=1))
                note("moved", key, f"was {previous}")
            else:
                note("unchanged", key)
            continue

        try:
            record = process_clip(path, root, cid, settings, cache_dir)
        except (probe.ProbeError, shots.ShotError, RuntimeError, OSError) as exc:
            if _changed(path, fingerprints[key]):  # a half-written file fails to decode
                del fingerprints[key]
                still_copying(key)
                continue
            report.errors.append(str(exc))
            note("error", key, str(exc))
            continue
        if _changed(
            path, fingerprints[key]
        ):  # grew while we read it: results are stale
            del fingerprints[key]
            still_copying(key)
            continue
        _write_atomic(record_path, json.dumps(record, indent=1))
        detail = (
            f"{len(record['shots'])} shot(s), {len(record['keyframes'])} keyframe(s)"
        )
        previous = on_record.get(key)
        if old:
            note("updated", key, detail)
        elif previous and previous != cid:
            note("replaced", key, f"new content at the same path; {detail}")
        else:
            note("new", key, detail)

    # A clip being overwritten by a new copy keeps its previous version until the copy
    # is finished and indexed, instead of vanishing from search in between.
    for key in report.copying:
        if key in on_record:
            seen.setdefault(on_record[key], key)

    for record_path in sorted(records_dir.glob("*.json")):
        if record_path.stem not in seen:
            rec = _load_record(record_path)
            where = rec["path"] if rec else record_path.name
            if where in seen.values():
                continue  # replaced: the path now holds other content (see above)
            (report.excluded if where in excluded else report.missing).append(where)

    write_tables(out_dir, present=set(seen))
    _write_atomic(out_dir / FINGERPRINTS_FILE, json.dumps(fingerprints))
    # identical copies found this run, for the app's "also at ..." (clip ID -> paths)
    duplicates = {
        cid: [key for _, key in members[1:]]
        for cid, members, _, _, _ in plan
        if len(members) > 1 and cid in seen
    }
    _write_atomic(
        out_dir / DUPLICATES_FILE, json.dumps(duplicates, indent=1, sort_keys=True)
    )
    return report


FINGERPRINTS_FILE = "fingerprints.json"
DUPLICATES_FILE = "duplicates.json"


def _changed(path: Path, before: list) -> bool:
    """True if the file's size or modification time differ from before (or it is gone)."""
    try:
        st = path.stat()
    except OSError:
        return True
    return [st.st_size, st.st_mtime_ns] != before[:2]


def _load_fingerprints(out_dir: Path) -> dict[str, list]:
    """path -> [size, mtime_ns, clip_id] from the last run; anything odd is ignored."""
    try:
        data = json.loads((out_dir / FINGERPRINTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        k: v
        for k, v in data.items()
        if isinstance(v, list)
        and len(v) == 3
        and all(isinstance(x, int) and not isinstance(x, bool) for x in v[:2])
        and isinstance(v[2], str)
        and len(v[2]) == 16
        and all(c in "0123456789abcdef" for c in v[2])
    }


def write_tables(out_dir: Path, present: set[str] | None = None) -> dict[str, int]:
    """Flatten the records into clips.csv, shots.csv and keyframes.csv, sorted by path.

    Only clips in `present` (clip IDs found on disk this run) are included, so
    the tables never list videos that are no longer there.
    """
    clips, shot_rows, key_rows = [], [], []
    for record_path in sorted((out_dir / "records").glob("*.json")):
        rec = _load_record(record_path)
        if rec is None or (present is not None and rec["clip_id"] not in present):
            continue
        p = rec["probe"]
        base = {"clip_id": rec["clip_id"], "path": rec["path"]}
        clips.append(
            {
                **base,
                "duration_s": p["duration_s"],
                "fps": p["fps"],
                "fps_exact": rec["fps_exact"],
                "width": p["width"],
                "height": p["height"],
                "orientation": p["orientation"],
                "codec": p["codec"],
                "shots": len(rec["shots"]),
                "keyframes": len(rec["keyframes"]),
                "settings_id": rec["settings_id"],
                "ingested_at": rec["ingested_at"],
            }
        )
        shot_rows += [{**base, **s} for s in rec["shots"]]
        key_rows += [{**base, **k} for k in rec["keyframes"]]

    clips.sort(key=lambda r: r["path"].casefold())
    shot_rows.sort(key=lambda r: (r["path"].casefold(), r["shot_index"]))
    key_rows.sort(key=lambda r: (r["path"].casefold(), r["shot_index"], r["k"]))
    tables = {"clips.csv": clips, "shots.csv": shot_rows, "keyframes.csv": key_rows}
    for name, rows in tables.items():
        if not rows:
            _write_atomic(out_dir / name, "")
            continue
        with tempfile.SpooledTemporaryFile(
            mode="w+", newline="", encoding="utf-8"
        ) as buf:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            buf.seek(0)
            _write_atomic(out_dir / name, buf.read())
    return {name: len(rows) for name, rows in tables.items()}
