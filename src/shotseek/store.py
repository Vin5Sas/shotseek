"""The search store: SQLite (source of truth) plus a compact search matrix per model.

Layout for one collection, in <index_dir>/<collection>/:
  shotseek.db                     SQLite: clips, shots, keyframes, models, embeddings
  <model>.g<generation>.f32.npy   that model's vectors, one row per keyframe (or .f16.npy)
  <model>.g<generation>.ids.npy   keyframe IDs, row i of the matrix belongs to ids[i]

SQLite keeps every vector at full precision (float32). The .npy pair is a derived
copy for searching, opened memory-mapped so it costs no load time and only the
pages actually read occupy RAM. float32 is the default because it is the fastest
to search; float16 ("compact") halves disk and memory at a speed cost, since every
value must be converted to float32 before multiplying. It is rebuilt whenever the model's
"generation" changes: SQLite triggers bump it on every insert, update or delete of
that model's vectors. Each rebuild gets new file names, because Windows cannot
replace a file another process has open.

Search is exact (every vector is compared), done in chunks so memory stays bounded,
keeping only a running top-k. Anything that offers `size` and `search(query, k)`
can replace MatrixIndex later (e.g. an approximate index for tens of millions).
"""

import csv
import json
import os
import re
import secrets
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from shotseek.log import get_logger

log = get_logger(__name__)

DB_NAME = "shotseek.db"
SCHEMA_VERSION = 1
# How to upgrade a database from version N to N+1, keyed by N. A future change that
# needs new tables or columns adds a step here and bumps SCHEMA_VERSION, so an existing
# library is upgraded in place (after a backup) instead of being rebuilt.
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {}
CHUNK_BYTES = 32 * 1024 * 1024  # float32 working memory per search chunk
MATRIX_DTYPES = {"float32": (np.float32, "f32"), "float16": (np.float16, "f16")}
BUILD_BATCH = 8192
NEGATIVE_MODES = (
    "excess",
    "whole",
)  # rows read from SQLite at a time while building a matrix

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clips (
    clip_id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    duration_s REAL, fps REAL, fps_exact TEXT,
    width INTEGER, height INTEGER, orientation TEXT, codec TEXT
);
CREATE TABLE IF NOT EXISTS shots (
    clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    shot_index INTEGER NOT NULL,
    start_frame INTEGER, end_frame INTEGER,
    start_s REAL, end_s REAL, duration_s REAL,
    start_tc TEXT, end_tc TEXT,
    PRIMARY KEY (clip_id, shot_index)
);
CREATE TABLE IF NOT EXISTS keyframes (
    id INTEGER PRIMARY KEY,
    clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    shot_index INTEGER NOT NULL,
    k INTEGER NOT NULL,
    frame INTEGER NOT NULL,
    time_s REAL, sharpness REAL,
    keyframe TEXT NOT NULL,
    thumb TEXT NOT NULL,
    UNIQUE (clip_id, shot_index, k, frame)
);
CREATE TABLE IF NOT EXISTS models (
    name TEXT PRIMARY KEY,
    arch TEXT NOT NULL,
    pretrained TEXT NOT NULL,
    dim INTEGER NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL REFERENCES models(name) ON DELETE CASCADE,
    keyframe_id INTEGER NOT NULL REFERENCES keyframes(id) ON DELETE CASCADE,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, keyframe_id)
);
CREATE TABLE IF NOT EXISTS tags (
    model TEXT NOT NULL,
    clip_id TEXT NOT NULL REFERENCES clips(clip_id) ON DELETE CASCADE,
    shot_index INTEGER NOT NULL,
    grp TEXT NOT NULL,
    label TEXT NOT NULL,
    prob REAL NOT NULL,
    assigned INTEGER NOT NULL,
    PRIMARY KEY (model, clip_id, shot_index, label)
);
CREATE TABLE IF NOT EXISTS caption_sets (
    name TEXT PRIMARY KEY,
    note TEXT NOT NULL DEFAULT '',
    prompt_digest TEXT NOT NULL,
    source TEXT NOT NULL,
    imported_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS captions (
    name TEXT NOT NULL REFERENCES caption_sets(name) ON DELETE CASCADE,
    keyframe_id INTEGER NOT NULL REFERENCES keyframes(id) ON DELETE CASCADE,
    caption TEXT NOT NULL,
    time_of_day TEXT NOT NULL,
    location TEXT NOT NULL,
    shot_size TEXT NOT NULL,
    subjects TEXT NOT NULL,
    PRIMARY KEY (name, keyframe_id)
);
CREATE TRIGGER IF NOT EXISTS embeddings_insert AFTER INSERT ON embeddings BEGIN
    UPDATE models SET generation = generation + 1 WHERE name = NEW.model;
END;
CREATE TRIGGER IF NOT EXISTS embeddings_update AFTER UPDATE ON embeddings BEGIN
    UPDATE models SET generation = generation + 1 WHERE name = NEW.model;
END;
CREATE TRIGGER IF NOT EXISTS embeddings_delete AFTER DELETE ON embeddings BEGIN
    UPDATE models SET generation = generation + 1 WHERE name = OLD.model;
END;
"""

CLIP_COLS = (
    "clip_id",
    "path",
    "duration_s",
    "fps",
    "fps_exact",
    "width",
    "height",
    "orientation",
    "codec",
)
SHOT_COLS = (
    "clip_id",
    "shot_index",
    "start_frame",
    "end_frame",
    "start_s",
    "end_s",
    "duration_s",
    "start_tc",
    "end_tc",
)
KEY_COLS = (
    "clip_id",
    "shot_index",
    "k",
    "frame",
    "time_s",
    "sharpness",
    "keyframe",
    "thumb",
)


class StoreError(RuntimeError):
    pass


# --- database --------------------------------------------------------------------------------


def connect(db_path: Path) -> sqlite3.Connection:
    """Open (and if needed create or upgrade) the database."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["path"]
    conn.execute(
        "PRAGMA foreign_keys = ON"
    )  # SQLite enforces REFERENCES only when asked
    conn.execute(
        "PRAGMA journal_mode = WAL"
    )  # crash-safe; readers don't block the writer
    try:
        # Check the version before creating anything, so a database made by a newer
        # shotseek is never touched.
        has_meta = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
        ).fetchone()
        if has_meta:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None:
                _upgrade(conn, db_path, int(row["value"]))
        conn.executescript(SCHEMA)
        row = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
            )
            conn.commit()
    except BaseException:
        conn.close()
        raise
    return conn


def _upgrade(conn: sqlite3.Connection, db_path: Path, version: int) -> None:
    """Bring an older database up to SCHEMA_VERSION, one step at a time.

    A copy is made first (index.db.v<N>.bak, next to it). All steps run in one
    transaction: if any fails, the database is left exactly as it was.
    """
    if version == SCHEMA_VERSION:
        return
    if version > SCHEMA_VERSION:
        raise StoreError(
            f"{db_path}: made by a newer shotseek (schema version {version}, this one "
            f"knows up to {SCHEMA_VERSION}); update shotseek. Nothing was changed."
        )
    steps = [MIGRATIONS.get(v) for v in range(version, SCHEMA_VERSION)]
    if None in steps:
        raise StoreError(
            f"{db_path}: schema version {version}, expected {SCHEMA_VERSION}, and no "
            "upgrade exists; delete the index folder and run 'shotseek index' again"
        )
    backup = db_path.with_name(f"{db_path.name}.v{version}.bak")
    copy = sqlite3.connect(backup)
    try:
        conn.backup(copy)
    finally:
        copy.close()
    try:
        conn.execute("BEGIN")
        for step in steps:
            step(conn)
        conn.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'",
            (str(SCHEMA_VERSION),),
        )
        conn.execute("COMMIT")
    except Exception as exc:
        conn.execute("ROLLBACK")
        raise StoreError(
            f"{db_path}: upgrade from schema version {version} failed ({exc}); the "
            f"database was not changed. A copy is at {backup.name}"
        ) from exc
    log.info(
        "upgraded %s to schema version %d (backup: %s)",
        db_path.name,
        SCHEMA_VERSION,
        backup.name,
    )


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _placeholders(n: int) -> str:
    return ", ".join("?" * n)


@dataclass
class SyncReport:
    clips: int = 0
    clips_removed: int = 0
    keyframes_added: int = 0
    keyframes_removed: int = 0


def sync_tables(conn: sqlite3.Connection, ingest_dir: Path) -> SyncReport:
    """Make the database match the ingest tables, keeping IDs of unchanged keyframes.

    A keyframe is identified by (clip_id, shot_index, k, frame). Unchanged keyframes
    keep their ID and their vectors; new ones get new IDs; vanished ones are deleted
    and their vectors go with them (ON DELETE CASCADE).
    """
    clips = _read_csv(ingest_dir / "clips.csv")
    shots = _read_csv(ingest_dir / "shots.csv")
    keys = _read_csv(ingest_dir / "keyframes.csv")
    if not clips:
        raise StoreError(
            f"no ingest tables in {ingest_dir}; run 'shotseek ingest' first"
        )
    report = SyncReport(clips=len(clips))
    with conn:  # one transaction: all of it happens, or none of it
        wanted_clips = {c["clip_id"] for c in clips}
        old_clips = {r[0] for r in conn.execute("SELECT clip_id FROM clips")}
        for cid in sorted(old_clips - wanted_clips):
            report.keyframes_removed += conn.execute(
                "SELECT COUNT(*) FROM keyframes WHERE clip_id = ?", (cid,)
            ).fetchone()[0]
            conn.execute("DELETE FROM clips WHERE clip_id = ?", (cid,))
        report.clips_removed = len(old_clips - wanted_clips)

        updates = ", ".join(f"{c} = excluded.{c}" for c in CLIP_COLS[1:])
        conn.executemany(
            f"INSERT INTO clips ({', '.join(CLIP_COLS)}) VALUES ({_placeholders(len(CLIP_COLS))}) "
            f"ON CONFLICT (clip_id) DO UPDATE SET {updates}",
            [tuple(c[k] for k in CLIP_COLS) for c in clips],
        )
        conn.execute(
            "DELETE FROM shots"
        )  # nothing refers to shots, so replace them all
        conn.executemany(
            f"INSERT INTO shots ({', '.join(SHOT_COLS)}) VALUES ({_placeholders(len(SHOT_COLS))})",
            [tuple(s[k] for k in SHOT_COLS) for s in shots],
        )

        existing = {
            (r["clip_id"], r["shot_index"], r["k"], r["frame"]): r["id"]
            for r in conn.execute(
                "SELECT id, clip_id, shot_index, k, frame FROM keyframes"
            )
        }
        wanted = {
            (k["clip_id"], int(k["shot_index"]), int(k["k"]), int(k["frame"])): k
            for k in keys
        }
        stale = [existing[key] for key in existing.keys() - wanted.keys()]
        conn.executemany("DELETE FROM keyframes WHERE id = ?", [(i,) for i in stale])
        report.keyframes_removed += len(stale)
        new = sorted(wanted.keys() - existing.keys())
        conn.executemany(
            f"INSERT INTO keyframes ({', '.join(KEY_COLS)}) VALUES ({_placeholders(len(KEY_COLS))})",
            [tuple(wanted[key][c] for c in KEY_COLS) for key in new],
        )
        report.keyframes_added = len(new)
    return report


def register_model(
    conn: sqlite3.Connection, name: str, arch: str, pretrained: str, dim: int
) -> None:
    """Record which model produces vectors under `name`; refuse a different one under it."""
    row = conn.execute(
        "SELECT arch, pretrained, dim FROM models WHERE name = ?", (name,)
    ).fetchone()
    if row is None:
        with conn:
            conn.execute(
                "INSERT INTO models (name, arch, pretrained, dim) VALUES (?, ?, ?, ?)",
                (name, arch, pretrained, dim),
            )
    elif (row["arch"], row["pretrained"], row["dim"]) != (arch, pretrained, dim):
        raise StoreError(
            f"model '{name}' was indexed with {row['arch']} / {row['pretrained']} "
            f"({row['dim']}-D); now {arch} / {pretrained} ({dim}-D). Use another "
            "model name, or delete the index folder."
        )


def keyframes_without_vectors(
    conn: sqlite3.Connection, model: str
) -> list[sqlite3.Row]:
    """Keyframes that still need embedding with this model (a LEFT JOIN finds the gaps)."""
    return conn.execute(
        "SELECT k.id, k.keyframe FROM keyframes k "
        "LEFT JOIN embeddings e ON e.keyframe_id = k.id AND e.model = ? "
        "WHERE e.keyframe_id IS NULL ORDER BY k.id",
        (model,),
    ).fetchall()


def add_vectors(
    conn: sqlite3.Connection, model: str, ids: list[int], vectors: np.ndarray
) -> None:
    """Store vectors (normalised here to unit length) for the given keyframe IDs."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or len(ids) != len(vectors):
        raise StoreError("expected one vector per ID")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.ascontiguousarray(vectors / np.maximum(norms, 1e-12))
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO embeddings (model, keyframe_id, vector) VALUES (?, ?, ?)",
            [(model, int(i), v.tobytes()) for i, v in zip(ids, vectors, strict=True)],
        )


def indexed_models(conn: sqlite3.Connection) -> list[str]:
    """Names of the models that have at least one vector in this index."""
    return [
        r[0]
        for r in conn.execute(
            "SELECT name FROM models m WHERE EXISTS "
            "(SELECT 1 FROM embeddings e WHERE e.model = m.name) ORDER BY name"
        )
    ]


def model_info(conn: sqlite3.Connection, model: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM models WHERE name = ?", (model,)).fetchone()
    if row is None:
        raise StoreError(
            f"model '{model}' has no vectors in this index; run 'shotseek index'"
        )
    return row


def shot_vectors(
    conn: sqlite3.Connection, model: str, path: str, shot_index: int | None = None
) -> np.ndarray:
    """Stored vectors of one clip's keyframes (one shot, or all shots), N x dim."""
    sql = (
        "SELECT e.vector FROM embeddings e JOIN keyframes k ON k.id = e.keyframe_id "
        "JOIN clips c USING (clip_id) WHERE e.model = ? AND c.path = ?"
    )
    args: list = [model, path]
    if shot_index is not None:
        sql += " AND k.shot_index = ?"
        args.append(shot_index)
    rows = conn.execute(sql, args).fetchall()
    dim = model_info(conn, model)["dim"]
    return np.frombuffer(b"".join(r[0] for r in rows), dtype=np.float32).reshape(
        -1, dim
    )


# --- search matrix ---------------------------------------------------------------------------


class VectorIndex(Protocol):
    """What search needs from an index. MatrixIndex is exact; others can plug in later."""

    @property
    def size(self) -> int: ...

    def search(
        self,
        query: np.ndarray,
        k: int,
        negatives: np.ndarray | None = None,
        negative_weight: float = 0.0,
        negative_mode: str = "whole",
        allowed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...


class MatrixIndex:
    """Exact cosine search over a float32 or float16 matrix (usually memory-mapped)."""

    def __init__(self, vectors: np.ndarray, ids: np.ndarray):
        if len(vectors) != len(ids):
            raise StoreError("matrix and ID list differ in length")
        self.vectors = vectors
        self.ids = ids
        dim = vectors.shape[1] if vectors.ndim == 2 else 1
        self.chunk_rows = max(1024, CHUNK_BYTES // (4 * dim))

    @property
    def size(self) -> int:
        return len(self.ids)

    def search(
        self,
        query: np.ndarray,
        k: int,
        negatives: np.ndarray | None = None,
        negative_weight: float = 0.0,
        negative_mode: str = "whole",
        allowed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Top-k (scores, keyframe IDs), best first.

        Without negatives: score = similarity to the query.

        allowed: keyframe IDs that may be returned (a tag filter). Applied before
        ranking ("pre-filter"), so the top k always comes from matching shots.

        With negatives, mode "whole" (default) subtracts negative_weight x the
        similarity to the strongest exclusion. Mode "excess" penalises only the
        EXCESS similarity to an exclusion:
            excess_j = max(0, sim(exclusion j) - median of sim(exclusion j) over all)
            score    = sim(query) - negative_weight x max_j excess_j
        Every image is somewhat similar to any word (bright images to "snow", say);
        the median is that typical level for this collection. Shots at or below it
        lose nothing; only shots that clearly show the excluded thing are pushed
        down. The strongest exclusion counts, not their sum, so a long exclude list
        cannot drown out the description. negative_mode="whole" subtracts the full
        similarity instead (no median).

        The matrix is read in chunks, each multiplied by all query vectors at once
        (one matrix x matrix product; float16 is converted to float32 first).
        Without negatives only each chunk's k best rows are kept (argpartition, no
        full sort), so memory stays at about one chunk. With negatives, one score
        per row and exclusion is kept until the medians are known (4 bytes each).
        """
        n = self.size
        k = min(k, n)
        if k <= 0:
            return np.empty(0, np.float32), np.empty(0, np.int64)
        terms = [np.asarray(query, dtype=np.float32).reshape(1, -1)]
        use_negatives = negatives is not None and len(negatives) and negative_weight
        if use_negatives:
            terms.append(
                np.asarray(negatives, dtype=np.float32).reshape(len(negatives), -1)
            )
        q = np.concatenate(terms)
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        mask = None if allowed is None else np.isin(self.ids, allowed)
        if mask is not None:
            k = min(k, int(mask.sum()))
            if k <= 0:
                return np.empty(0, np.float32), np.empty(0, np.int64)
        if use_negatives:
            return self._search_with_negatives(
                q, k, negative_weight, negative_mode, mask
            )
        best_scores = np.empty(0, np.float32)
        best_rows = np.empty(0, np.int64)
        for start, block in self._chunks():
            scores = block @ q[0]
            if mask is not None:
                scores = np.where(mask[start : start + len(scores)], scores, -np.inf)
            if len(scores) > k:
                top = np.argpartition(scores, -k)[-k:]
                scores, rows = scores[top], top + start
            else:
                rows = np.arange(start, start + len(scores))
            best_scores = np.concatenate([best_scores, scores])
            best_rows = np.concatenate([best_rows, rows])
            if len(best_scores) > k:
                keep = np.argpartition(best_scores, -k)[-k:]
                best_scores, best_rows = best_scores[keep], best_rows[keep]
        return self._ranked(best_scores, best_rows)

    def _search_with_negatives(
        self, q: np.ndarray, k: int, weight: float, mode: str, mask=None
    ):
        if mode not in NEGATIVE_MODES:
            raise StoreError(f"unknown negative mode '{mode}'")
        sims = np.empty((self.size, len(q)), dtype=np.float32)
        for start, block in self._chunks():
            sims[start : start + len(block)] = block @ q.T
        if mode == "excess":
            baseline = np.median(sims[:, 1:], axis=0)  # typical level per exclusion
            penalty = np.maximum(sims[:, 1:] - baseline, 0.0).max(axis=1)
        else:
            penalty = sims[:, 1:].max(axis=1)
        scores = sims[:, 0] - weight * penalty
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        top = np.argpartition(scores, -k)[-k:] if k < len(scores) else np.arange(k)
        return self._ranked(scores[top], top)

    def _chunks(self):
        for start in range(0, self.size, self.chunk_rows):
            block = self.vectors[start : start + self.chunk_rows]
            yield start, np.asarray(block, dtype=np.float32)

    def _ranked(self, scores: np.ndarray, rows: np.ndarray):
        order = np.argsort(-scores, kind="stable")
        return scores[order], np.asarray(self.ids[rows[order]], dtype=np.int64)


def _matrix_paths(
    index_dir: Path, model: str, generation: int, dtype: str
) -> tuple[Path, Path]:
    stem = f"{model}.g{generation:08d}"
    return (
        index_dir / f"{stem}.{MATRIX_DTYPES[dtype][1]}.npy",
        index_dir / f"{stem}.ids.npy",
    )


STALE_TMP_S = 3600  # a build's temporary file older than this was left by a crash


def _remove_old_matrices(index_dir: Path, model: str, keep: set[Path]) -> None:
    now = time.time()
    for tmp in index_dir.glob(f".{model}.g*.tmp"):
        try:
            if now - tmp.stat().st_mtime > STALE_TMP_S:
                tmp.unlink()
        except OSError:
            pass
    for path in index_dir.glob(f"{model}.g*.npy"):
        if path not in keep:
            try:
                path.unlink()
            except OSError:  # e.g. still memory-mapped by another process on Windows
                log.debug(
                    "could not remove %s yet; will retry on the next rebuild", path.name
                )


def build_matrix(
    conn: sqlite3.Connection, index_dir: Path, model: str, dtype: str = "float32"
) -> tuple[Path, Path]:
    """Write the model's search matrix and ID list from SQLite, in batches.

    Safe to run while others search or build: files are written under unique
    temporary names and renamed into place, and each generation has its own file
    names, so a reader never sees a half-written matrix.
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    tmp_vec = tmp_ids = None
    try:
        # One transaction = one consistent snapshot of the vectors, even if a writer
        # is busy.
        conn.execute("BEGIN")
        try:
            info = model_info(conn, model)
            dim, generation = info["dim"], info["generation"]
            n = conn.execute(
                "SELECT COUNT(*) FROM embeddings WHERE model = ?", (model,)
            ).fetchone()[0]
            vec_path, ids_path = _matrix_paths(index_dir, model, generation, dtype)
            np_dtype = MATRIX_DTYPES[dtype][0]
            # Unique names: two processes (the UI and a CLI search, say) or threads may
            # build the same matrix at once and must never write into each other's file.
            tag = f"{os.getpid()}.{secrets.token_hex(4)}"
            tmp_vec = vec_path.with_name(f".{vec_path.name}.{tag}.tmp")
            tmp_ids = ids_path.with_name(f".{ids_path.name}.{tag}.tmp")
            ids = np.empty(n, dtype=np.int64)
            matrix = (
                np.lib.format.open_memmap(
                    tmp_vec, mode="w+", dtype=np_dtype, shape=(n, dim)
                )
                if n
                else None
            )
            cursor = conn.execute(
                "SELECT keyframe_id, vector FROM embeddings WHERE model = ? "
                "ORDER BY keyframe_id",
                (model,),
            )
            row = 0
            while batch := cursor.fetchmany(BUILD_BATCH):
                block = np.frombuffer(b"".join(r[1] for r in batch), dtype=np.float32)
                matrix[row : row + len(batch)] = block.reshape(len(batch), dim)
                ids[row : row + len(batch)] = [r[0] for r in batch]
                row += len(batch)
        finally:
            conn.execute("COMMIT")
        if (
            matrix is None
        ):  # no vectors: a valid empty matrix (empty files can't be mapped)
            with open(tmp_vec, "wb") as f:
                np.save(f, np.empty((0, dim), dtype=np_dtype), allow_pickle=False)
        else:
            matrix.flush()
            del matrix
        with open(tmp_ids, "wb") as f:
            np.save(f, ids, allow_pickle=False)
        _move_into_place(tmp_ids, ids_path)
        _move_into_place(tmp_vec, vec_path)
    finally:
        for tmp in (tmp_vec, tmp_ids):  # left only if something failed or was redundant
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
    _remove_old_matrices(index_dir, model, keep={vec_path, ids_path})
    log.debug("built %s: %d x %d %s", vec_path.name, n, dim, dtype)
    return vec_path, ids_path


def _move_into_place(tmp: Path, final: Path) -> None:
    """Rename tmp to final; if another build already put the same file there, keep it.

    Same generation means same content, so either copy is right. On Windows a file
    that another process has memory-mapped cannot be replaced, which is fine here.
    """
    try:
        os.replace(tmp, final)
    except PermissionError:
        if not final.is_file():
            raise


def open_index(
    conn: sqlite3.Connection, index_dir: Path, model: str, dtype: str = "float32"
) -> MatrixIndex:
    """The model's search index, rebuilt first if the vectors changed since the last build.

    dtype: "float32" (fastest) or "float16" (half the disk and memory, slower).
    If a sync replaces the matrix between reading its name and opening it, the newer
    one is opened instead (a few attempts).
    """
    if dtype not in MATRIX_DTYPES:
        raise StoreError(
            f"unknown matrix type {dtype!r}; use one of {', '.join(MATRIX_DTYPES)}"
        )
    for _ in range(OPEN_ATTEMPTS):
        info = model_info(conn, model)
        vec_path, ids_path = _matrix_paths(index_dir, model, info["generation"], dtype)
        try:
            if not (vec_path.is_file() and ids_path.is_file()):
                vec_path, ids_path = build_matrix(conn, index_dir, model, dtype)
            try:
                vectors = np.load(vec_path, mmap_mode="r", allow_pickle=False)
            except (
                ValueError
            ):  # zero rows: nothing to map, load the empty array directly
                vectors = np.load(vec_path, allow_pickle=False)
            ids = np.load(ids_path, allow_pickle=False)
        except FileNotFoundError:
            log.debug(
                "%s was replaced while opening; trying the newer one", vec_path.name
            )
            continue
        if vectors.shape[1:] != (info["dim"],) or len(ids) != len(vectors):
            raise StoreError(f"{vec_path.name}: unexpected shape {vectors.shape}")
        return MatrixIndex(vectors, ids)
    raise StoreError(
        f"the {model} index kept changing while opening it; try the search again"
    )


OPEN_ATTEMPTS = 3


# --- search ----------------------------------------------------------------------------------


def search(
    conn: sqlite3.Connection,
    index: VectorIndex,
    query: np.ndarray,
    top_shots: int = 10,
    fetch_factor: int = 5,
    negatives: np.ndarray | None = None,
    negative_weight: float = 0.0,
    negative_mode: str = "whole",
    allowed: np.ndarray | None = None,
) -> list[dict]:
    """Best shots for one query vector. Each shot appears once, with its best keyframe.

    negatives / negative_weight: vectors to steer away from (see MatrixIndex.search).

    The index returns keyframes, and a long shot has several. So we ask for
    top_shots x fetch_factor keyframes, keep the best per shot, and ask for more only
    in the rare case that too few distinct shots came back.
    """
    k = top_shots * fetch_factor
    while True:
        scores, ids = index.search(
            query, k, negatives, negative_weight, negative_mode, allowed
        )
        rows = _result_rows(conn, [int(i) for i in ids])
        best: dict[tuple[str, int], dict] = {}
        for score, kid in zip(scores, ids, strict=True):
            row = rows.get(int(kid))
            if row is None or not np.isfinite(score):
                continue
            key = (row["clip_id"], row["shot_index"])
            if key not in best:
                best[key] = {**dict(row), "score": float(score)}
            if len(best) == top_shots:
                return list(best.values())
        if k >= index.size:
            return list(best.values())
        k *= 4


def _result_rows(
    conn: sqlite3.Connection, ids: list[int], batch: int = 500
) -> dict[int, sqlite3.Row]:
    """Keyframe, shot and clip details for many keyframe IDs, in a few queries.

    SQLite limits how many ? placeholders one query may have, so IDs go in batches.
    """
    rows = {}
    for start in range(0, len(ids), batch):
        part = ids[start : start + batch]
        for r in conn.execute(
            "SELECT k.id, k.clip_id, k.shot_index, k.time_s, k.keyframe, k.thumb, "
            "c.path, s.start_s, s.end_s, s.start_tc, s.end_tc "
            "FROM keyframes k JOIN clips c USING (clip_id) "
            "JOIN shots s ON s.clip_id = k.clip_id AND s.shot_index = k.shot_index "
            f"WHERE k.id IN ({_placeholders(len(part))})",
            part,
        ):
            rows[r["id"]] = r
    return rows


# --- tags ------------------------------------------------------------------------------------


def tags_state(conn: sqlite3.Connection, model: str) -> str | None:
    row = conn.execute(
        "SELECT value FROM meta WHERE key = ?", (f"tags:{model}",)
    ).fetchone()
    return row[0] if row else None


def write_tags(conn: sqlite3.Connection, model: str, rows, state: str) -> None:
    """Replace a model's shot tags in one transaction and remember what they reflect."""
    with conn:
        conn.execute("DELETE FROM tags WHERE model = ?", (model,))
        conn.executemany(
            "INSERT INTO tags VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    model,
                    r.clip_id,
                    r.shot_index,
                    r.group,
                    r.label,
                    r.prob,
                    int(r.assigned),
                )
                for r in rows
            ],
        )
        conn.execute(
            "INSERT INTO meta VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (f"tags:{model}", state),
        )


def keyframes_with_tags(
    conn: sqlite3.Connection, model: str, labels: list[str]
) -> np.ndarray:
    """IDs of keyframes whose shot carries ALL the given tags."""
    placeholders = _placeholders(len(labels))
    rows = conn.execute(
        "SELECT k.id FROM keyframes k JOIN ("
        "  SELECT clip_id, shot_index FROM tags"
        f"  WHERE model = ? AND assigned = 1 AND label IN ({placeholders})"
        "  GROUP BY clip_id, shot_index HAVING COUNT(DISTINCT label) = ?"
        ") USING (clip_id, shot_index)",
        [model, *labels, len(labels)],
    ).fetchall()
    return np.array([r[0] for r in rows], dtype=np.int64)


def shot_tag_rows(conn: sqlite3.Connection, model: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT c.path, t.clip_id, t.shot_index, t.grp, t.label, t.prob, t.assigned "
        "FROM tags t JOIN clips c USING (clip_id) WHERE t.model = ? "
        "ORDER BY c.path, t.shot_index, t.grp, t.prob DESC",
        (model,),
    ).fetchall()


def vectors_by_shot(conn: sqlite3.Connection, model: str, batch: int = 20_000):
    """Yield (vectors, [(clip_id, shot_index), ...]) in batches that never split a shot.

    Memory stays at about one batch (20,000 x 512 float32 = 40 MB) however large
    the collection is.
    """
    dim = model_info(conn, model)["dim"]
    cursor = conn.execute(
        "SELECT k.clip_id, k.shot_index, e.vector FROM embeddings e "
        "JOIN keyframes k ON k.id = e.keyframe_id WHERE e.model = ? "
        "ORDER BY k.clip_id, k.shot_index, k.id",
        (model,),
    )
    keys, blobs = [], []
    for clip_id, shot_index, blob in cursor:
        key = (clip_id, shot_index)
        if len(keys) >= batch and key != keys[-1]:
            yield np.frombuffer(b"".join(blobs), np.float32).reshape(-1, dim), keys
            keys, blobs = [], []
        keys.append(key)
        blobs.append(blob)
    if keys:
        yield np.frombuffer(b"".join(blobs), np.float32).reshape(-1, dim), keys


# --- captions (imported from files; see captions.py) --------------------------------------


def keyframe_jobs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every keyframe with what an external captioner needs to find and label it."""
    return conn.execute(
        "SELECT k.id, k.clip_id, k.shot_index, k.k, k.frame, k.keyframe, c.path, "
        "c.orientation FROM keyframes k JOIN clips c ON c.clip_id = k.clip_id "
        "ORDER BY c.path, k.shot_index, k.k"
    ).fetchall()


def captioned_ids(conn: sqlite3.Connection, name: str) -> set[int]:
    rows = conn.execute("SELECT keyframe_id FROM captions WHERE name = ?", (name,))
    return {r[0] for r in rows}


def write_captions(
    conn: sqlite3.Connection,
    name: str,
    note: str,
    digest: str,
    source: str,
    answers: dict[int, dict],
) -> None:
    """Store a caption set in one transaction: all of it, or nothing.

    A keyframe already captioned under this name gets the new caption (replace, not add).
    Every value goes in as a query parameter, so text is always stored as plain data.
    """
    from datetime import UTC, datetime

    now = datetime.now(UTC).isoformat(timespec="seconds")
    with conn:
        conn.execute(
            "INSERT INTO caption_sets (name, note, prompt_digest, source, imported_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (name) DO UPDATE SET "
            "note = CASE WHEN excluded.note = '' THEN note ELSE excluded.note END, "
            "prompt_digest = excluded.prompt_digest, source = excluded.source, "
            "imported_at = excluded.imported_at",
            (name, note, digest, source, now),
        )
        conn.executemany(
            "INSERT INTO captions (name, keyframe_id, caption, time_of_day, location, "
            "shot_size, subjects) VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (name, keyframe_id) DO UPDATE SET caption = excluded.caption, "
            "time_of_day = excluded.time_of_day, location = excluded.location, "
            "shot_size = excluded.shot_size, subjects = excluded.subjects",
            [
                (
                    name,
                    kid,
                    a["caption"],
                    a["time_of_day"],
                    a["location"],
                    a["shot_size"],
                    json.dumps(a["subjects"], ensure_ascii=False),
                )
                for kid, a in answers.items()
            ],
        )
        # Its tags no longer match: forget their state so they are recomputed.
        conn.execute("DELETE FROM meta WHERE key = ?", (f"tags:captions:{name}",))


def caption_sets(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT s.name, s.note, s.prompt_digest, s.source, s.imported_at, "
        "COUNT(c.keyframe_id) AS keyframes, "
        "COALESCE(SUM(LENGTH(c.caption) + LENGTH(c.subjects)), 0) AS text_bytes "
        "FROM caption_sets s LEFT JOIN captions c ON c.name = s.name "
        "GROUP BY s.name ORDER BY s.name"
    ).fetchall()


def drop_captions(conn: sqlite3.Connection, name: str) -> int:
    """Delete a caption set, then VACUUM so the file actually shrinks on disk."""
    with conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM captions WHERE name = ?", (name,)
        ).fetchone()[0]
        deleted = conn.execute(
            "DELETE FROM caption_sets WHERE name = ?", (name,)
        ).rowcount
        model = f"captions:{name}"  # its tags (see captions.tags_model) go with it
        conn.execute("DELETE FROM tags WHERE model = ?", (model,))
        conn.execute("DELETE FROM meta WHERE key = ?", (f"tags:{model}",))
    if not deleted:
        raise StoreError(f"no caption set named {name!r}")
    conn.execute("VACUUM")
    return count


def caption_rows(conn: sqlite3.Connection, name: str) -> list[sqlite3.Row]:
    """A caption set's answers, with the clip path of each keyframe."""
    return conn.execute(
        "SELECT c.path, k.shot_index, cap.caption, cap.time_of_day, cap.location, "
        "cap.shot_size, cap.subjects FROM captions cap "
        "JOIN keyframes k ON k.id = cap.keyframe_id JOIN clips c ON c.clip_id = k.clip_id "
        "WHERE cap.name = ? ORDER BY c.path, k.shot_index, k.k",
        (name,),
    ).fetchall()


def caption_shot_rows(conn: sqlite3.Connection, name: str) -> list[sqlite3.Row]:
    """A caption set's answers with the clip and shot of each keyframe."""
    return conn.execute(
        "SELECT k.clip_id, k.shot_index, cap.caption, cap.time_of_day, cap.location, "
        "cap.shot_size, cap.subjects FROM captions cap "
        "JOIN keyframes k ON k.id = cap.keyframe_id WHERE cap.name = ?",
        (name,),
    ).fetchall()


def shots_without_captions(conn: sqlite3.Connection, name: str) -> int:
    """Shots none of whose keyframes has a caption in this set."""
    return conn.execute(
        "SELECT COUNT(*) FROM shots s WHERE NOT EXISTS ("
        "  SELECT 1 FROM captions cap JOIN keyframes k ON k.id = cap.keyframe_id"
        "  WHERE cap.name = ? AND k.clip_id = s.clip_id AND k.shot_index = s.shot_index)",
        (name,),
    ).fetchone()[0]


def caption_docs(conn: sqlite3.Connection, name: str) -> list[sqlite3.Row]:
    """Each captioned keyframe of a set, for keyword search."""
    return conn.execute(
        "SELECT cap.keyframe_id, k.clip_id, k.shot_index, cap.caption, cap.subjects "
        "FROM captions cap JOIN keyframes k ON k.id = cap.keyframe_id WHERE cap.name = ?",
        (name,),
    ).fetchall()


# --- one shot in detail (read-only; used by the desktop app) ---------------------------------


def clip_row(conn: sqlite3.Connection, clip_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM clips WHERE clip_id = ?", (clip_id,)).fetchone()


def clip_shots(conn: sqlite3.Connection, clip_id: str) -> list[sqlite3.Row]:
    """Every shot of a clip, in order (for the timeline strip)."""
    return conn.execute(
        "SELECT shot_index, start_s, end_s, start_tc, end_tc FROM shots "
        "WHERE clip_id = ? ORDER BY shot_index",
        (clip_id,),
    ).fetchall()


def shot_keyframes(
    conn: sqlite3.Connection, clip_id: str, shot_index: int
) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT id, k, frame, time_s, keyframe, thumb FROM keyframes "
        "WHERE clip_id = ? AND shot_index = ? ORDER BY k, frame",
        (clip_id, shot_index),
    ).fetchall()


def shot_tags(
    conn: sqlite3.Connection, model: str, clip_id: str, shot_index: int
) -> list[sqlite3.Row]:
    """The tags assigned to one shot by a tag source (CLIP variant or caption set)."""
    return conn.execute(
        "SELECT grp, label, prob FROM tags WHERE model = ? AND clip_id = ? "
        "AND shot_index = ? AND assigned = 1 ORDER BY grp, prob DESC",
        (model, clip_id, shot_index),
    ).fetchall()


def shot_caption(
    conn: sqlite3.Connection, name: str, clip_id: str, shot_index: int
) -> str | None:
    """The caption of a shot's first captioned keyframe in a set, if any."""
    row = conn.execute(
        "SELECT cap.caption FROM captions cap JOIN keyframes k ON k.id = cap.keyframe_id "
        "WHERE cap.name = ? AND k.clip_id = ? AND k.shot_index = ? ORDER BY k.k, k.frame "
        "LIMIT 1",
        (name, clip_id, shot_index),
    ).fetchone()
    return row[0] if row else None


# --- every shot at once (read-only; the app's Browse table) ---------------------------------


def shots_overview(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Every shot with its clip path, timecodes and first keyframe's thumbnail."""
    return conn.execute(
        "SELECT s.clip_id, c.path, s.shot_index, s.start_tc, s.end_tc, "
        "(SELECT k.thumb FROM keyframes k WHERE k.clip_id = s.clip_id "
        " AND k.shot_index = s.shot_index ORDER BY k.k, k.frame LIMIT 1) AS thumb "
        "FROM shots s JOIN clips c USING (clip_id) ORDER BY c.path, s.shot_index"
    ).fetchall()


def assigned_tags(conn: sqlite3.Connection, model: str) -> list[sqlite3.Row]:
    """Every tag a source assigned, for all shots at once."""
    return conn.execute(
        "SELECT clip_id, shot_index, grp, label FROM tags WHERE model = ? AND assigned = 1 "
        "ORDER BY clip_id, shot_index, grp, prob DESC",
        (model,),
    ).fetchall()


def first_captions(conn: sqlite3.Connection, name: str) -> dict[tuple[str, int], str]:
    """Each shot's first captioned keyframe's caption in a set."""
    rows = conn.execute(
        "SELECT k.clip_id, k.shot_index, cap.caption FROM captions cap "
        "JOIN keyframes k ON k.id = cap.keyframe_id WHERE cap.name = ? "
        "ORDER BY k.clip_id, k.shot_index, k.k, k.frame",
        (name,),
    ).fetchall()
    out: dict[tuple[str, int], str] = {}
    for r in rows:
        out.setdefault((r[0], r[1]), r[2])
    return out


def shot_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM shots").fetchone()[0]


_MATRIX_FILE = re.compile(r"^(?P<model>.+)\.g(?P<gen>\d{8})\.(?:f32|f16|ids)\.npy$")


def stale_matrices(conn: sqlite3.Connection, index_dir: Path) -> list[Path]:
    """Search-matrix files no longer used: old generations, or models that are gone."""
    current = {
        r["name"]: r["generation"]
        for r in conn.execute("SELECT name, generation FROM models")
    }
    stale = []
    for path in sorted(index_dir.glob("*.npy")):
        m = _MATRIX_FILE.match(path.name)
        if m and current.get(m["model"]) != int(m["gen"]):
            stale.append(path)
    return stale


def variant_size(conn: sqlite3.Connection, model: str) -> int:
    """Number of stored vectors of a model variant."""
    return conn.execute(
        "SELECT COUNT(*) FROM embeddings WHERE model = ?", (model,)
    ).fetchone()[0]


def drop_variant(conn: sqlite3.Connection, index_dir: Path, model: str) -> int:
    """Delete a model variant: its vectors, tags and search matrices. Returns vectors."""
    count = variant_size(conn, model)
    with conn:
        deleted = conn.execute("DELETE FROM models WHERE name = ?", (model,)).rowcount
        conn.execute("DELETE FROM embeddings WHERE model = ?", (model,))
        conn.execute("DELETE FROM tags WHERE model = ?", (model,))
        conn.execute("DELETE FROM meta WHERE key = ?", (f"tags:{model}",))
    if not deleted:
        raise StoreError(f"no model variant named {model!r} in this collection")
    conn.execute("VACUUM")
    _remove_old_matrices(index_dir, model, keep=set())
    return count
