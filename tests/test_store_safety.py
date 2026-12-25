"""The index stays readable while it is rebuilt, and old databases upgrade safely.

Covers what the desktop app adds: a search running while a sync rebuilds the matrix,
two builds of the same matrix at once, and schema upgrades with a backup.
"""

import hashlib
import sqlite3
import threading

import numpy as np
import pytest
from helpers import write_ingest_tables

from shotseek import store

DIM = 4


def _with_vectors(path, tmp, clips, seed=0):
    conn = store.connect(path)
    write_ingest_tables(tmp / "ingest", clips)
    store.sync_tables(conn, tmp / "ingest")
    store.register_model(conn, "fake", "toy", "none", DIM)
    todo = store.keyframes_without_vectors(conn, "fake")
    rng = np.random.default_rng(seed)
    store.add_vectors(
        conn, "fake", [r["id"] for r in todo], rng.normal(size=(len(todo), DIM))
    )
    return conn


@pytest.fixture
def indexed(tmp_path):
    db = tmp_path / "index" / store.DB_NAME
    conn = _with_vectors(db, tmp_path, {"aaa": [2, 1], "bbb": [3]})
    yield conn, db, tmp_path / "index"
    conn.close()


def _leftovers(index_dir):
    return sorted(p.name for p in index_dir.glob(".*.tmp"))


# --- matrix builds and reads ---------------------------------------------------------------


def test_many_simultaneous_opens_build_one_good_matrix(indexed):
    _, db, index_dir = indexed
    results, errors = [], []

    def worker():
        conn = sqlite3.connect(db, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            results.append(store.open_index(conn, index_dir, "fake").size)
        except Exception as exc:  # noqa: BLE001 - collected, then asserted below
            errors.append(exc)
        finally:
            conn.close()

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert results == [6] * 6
    assert _leftovers(index_dir) == []
    assert len(list(index_dir.glob("fake.g*.f32.npy"))) == 1


def test_a_matrix_replaced_while_opening_is_retried(indexed, monkeypatch):
    conn, _, index_dir = indexed
    store.open_index(conn, index_dir, "fake")
    real = np.load
    calls = {"n": 0}

    def vanishes_once(path, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FileNotFoundError(path)  # a sync removed it in between
        return real(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", vanishes_once)
    assert store.open_index(conn, index_dir, "fake").size == 6


def test_a_matrix_that_keeps_vanishing_gives_a_clear_error(indexed, monkeypatch):
    conn, _, index_dir = indexed

    def gone(path, *args, **kwargs):
        raise FileNotFoundError(path)

    monkeypatch.setattr(np, "load", gone)
    with pytest.raises(store.StoreError, match="kept changing"):
        store.open_index(conn, index_dir, "fake")


def test_a_failed_build_leaves_no_temporary_files(indexed, monkeypatch):
    conn, _, index_dir = indexed

    def disk_full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(np, "save", disk_full)
    with pytest.raises(OSError, match="No space"):
        store.build_matrix(conn, index_dir, "fake")
    assert _leftovers(index_dir) == []
    assert not list(index_dir.glob("fake.g*.npy"))


def test_a_build_that_finds_its_file_already_there_keeps_it(indexed, monkeypatch):
    conn, _, index_dir = indexed
    vec, ids = store.build_matrix(conn, index_dir, "fake")
    real_replace = store.os.replace

    def mapped_elsewhere(
        src, dst
    ):  # Windows: a file another process maps can't be replaced
        if dst.exists():
            raise PermissionError(13, "in use", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(store.os, "replace", mapped_elsewhere)
    assert store.build_matrix(conn, index_dir, "fake") == (vec, ids)
    assert _leftovers(index_dir) == []
    assert store.open_index(conn, index_dir, "fake").size == 6


def test_temporary_files_left_by_a_crash_are_cleared_later(indexed):
    conn, _, index_dir = indexed
    index_dir.mkdir(parents=True, exist_ok=True)
    old = index_dir / ".fake.g00000001.f32.npy.999.deadbeef.tmp"
    fresh = index_dir / ".fake.g00000001.f32.npy.998.cafebabe.tmp"
    old.write_bytes(b"x")
    fresh.write_bytes(b"x")
    long_ago = old.stat().st_mtime - 2 * store.STALE_TMP_S
    store.os.utime(old, (long_ago, long_ago))
    store.build_matrix(conn, index_dir, "fake")
    assert not old.exists()
    assert fresh.exists()  # could belong to a build still running elsewhere


def test_search_reads_a_consistent_index_while_vectors_change(indexed):
    conn, db, index_dir = indexed
    before = store.open_index(conn, index_dir, "fake")
    writer = _with_vectors(
        db, db.parent.parent, {"aaa": [2, 1], "bbb": [3], "ccc": [1]}
    )
    writer.close()
    after = store.open_index(conn, index_dir, "fake")
    assert (before.size, after.size) == (6, 7)
    # the matrix opened first still works: its file was not changed underneath it
    q = np.ones(DIM, dtype=np.float32) / 2
    assert len(before.search(q, 3)[0]) == 3


# --- schema upgrades -----------------------------------------------------------------------


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _db_at(path, version):
    store.connect(path).close()
    conn = sqlite3.connect(path)
    with conn:
        conn.execute(
            "UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(version),)
        )
    conn.close()


def test_an_older_database_is_upgraded_after_a_backup(tmp_path, monkeypatch):
    db = tmp_path / store.DB_NAME
    current = store.SCHEMA_VERSION
    _db_at(db, current)
    ran = []

    def add_notes(conn):
        ran.append(True)
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")

    monkeypatch.setattr(store, "SCHEMA_VERSION", current + 1)
    monkeypatch.setattr(store, "MIGRATIONS", {current: add_notes})
    conn = store.connect(db)
    version = conn.execute(
        "SELECT value FROM meta WHERE key='schema_version'"
    ).fetchone()
    assert version["value"] == str(current + 1)
    assert conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0] == 0
    conn.close()
    assert ran == [True]
    backup = tmp_path / f"{store.DB_NAME}.v{current}.bak"
    assert backup.is_file()
    store.connect(db).close()  # second open: already current, no second upgrade
    assert ran == [True]


def test_a_failed_upgrade_changes_nothing(tmp_path, monkeypatch):
    db = tmp_path / store.DB_NAME
    current = store.SCHEMA_VERSION
    _db_at(db, current)

    def half_done(conn):
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY)")
        raise RuntimeError("bad step")

    monkeypatch.setattr(store, "SCHEMA_VERSION", current + 1)
    monkeypatch.setattr(store, "MIGRATIONS", {current: half_done})
    with pytest.raises(store.StoreError, match="was not changed"):
        store.connect(db)
    raw = sqlite3.connect(db)
    assert raw.execute("SELECT value FROM meta").fetchone()[0] == str(current)
    assert not raw.execute("SELECT 1 FROM sqlite_master WHERE name='notes'").fetchone()
    raw.close()


def test_a_database_from_a_newer_shotseek_is_never_touched(tmp_path):
    db = tmp_path / store.DB_NAME
    _db_at(db, store.SCHEMA_VERSION + 5)
    before = _digest(db)
    with pytest.raises(store.StoreError, match="newer shotseek"):
        store.connect(db)
    assert _digest(db) == before
    assert not list(tmp_path.glob("*.bak"))


def test_an_older_database_without_an_upgrade_step_explains(tmp_path, monkeypatch):
    db = tmp_path / store.DB_NAME
    _db_at(db, store.SCHEMA_VERSION)
    monkeypatch.setattr(store, "SCHEMA_VERSION", store.SCHEMA_VERSION + 1)
    monkeypatch.setattr(store, "MIGRATIONS", {})
    with pytest.raises(store.StoreError, match="no upgrade exists"):
        store.connect(db)
