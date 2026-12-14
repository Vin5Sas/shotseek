"""SQLite store and numpy search matrix: sync, vectors, rebuilds, exact top-k, search.

Uses small hand-made tables and vectors, so no video, model or GPU is needed.
"""

import csv
import importlib.util

import numpy as np
import pytest

from shotseek import store

DIM = 4


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _tables(folder, clips):
    """clips: {clip_id: [keyframe count per shot, ...]} -> writes clips/shots/keyframes.csv."""
    folder.mkdir(parents=True, exist_ok=True)
    c_rows, s_rows, k_rows = [], [], []
    for cid, shots in clips.items():
        c_rows.append(
            {
                "clip_id": cid,
                "path": f"{cid}.mp4",
                "duration_s": 10.0 * len(shots),
                "fps": 24,
                "fps_exact": "24/1",
                "width": 1920,
                "height": 1080,
                "orientation": "landscape",
                "codec": "h264",
                "shots": len(shots),
                "keyframes": sum(shots),
                "settings_id": "x",
                "ingested_at": "now",
            }
        )
        for si, n_keys in enumerate(shots, start=1):
            start = (si - 1) * 240
            s_rows.append(
                {
                    "clip_id": cid,
                    "path": f"{cid}.mp4",
                    "shot_index": si,
                    "start_frame": start,
                    "end_frame": start + 240,
                    "start_s": start / 24,
                    "end_s": (start + 240) / 24,
                    "duration_s": 10.0,
                    "start_tc": "00:00:00:00",
                    "end_tc": "00:00:10:00",
                }
            )
            for k in range(1, n_keys + 1):
                k_rows.append(
                    {
                        "clip_id": cid,
                        "path": f"{cid}.mp4",
                        "shot_index": si,
                        "k": k,
                        "frame": start + 60 * k,
                        "time_s": (start + 60 * k) / 24,
                        "sharpness": 100.0,
                        "keyframe": f"keyframes/{cid}/s{si:04d}_k{k:02d}.jpg",
                        "thumb": f"thumbs/{cid}/s{si:04d}_k{k:02d}.jpg",
                    }
                )
    _write(folder / "clips.csv", c_rows)
    _write(folder / "shots.csv", s_rows)
    _write(folder / "keyframes.csv", k_rows)


def _ids(conn):
    return {
        (r["clip_id"], r["shot_index"], r["k"]): r["id"]
        for r in conn.execute("SELECT id, clip_id, shot_index, k FROM keyframes")
    }


def _unit(rows):
    v = np.asarray(rows, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def db(tmp_path):
    conn = store.connect(tmp_path / "index" / store.DB_NAME)
    yield conn, tmp_path
    conn.close()


def _with_vectors(conn, tmp, clips):
    """Sync the given tables and give every keyframe a random vector."""
    _tables(tmp / "ingest", clips)
    store.sync_tables(conn, tmp / "ingest")
    store.register_model(conn, "fake", "toy", "none", DIM)
    todo = store.keyframes_without_vectors(conn, "fake")
    rng = np.random.default_rng(0)
    store.add_vectors(
        conn, "fake", [r["id"] for r in todo], rng.normal(size=(len(todo), DIM))
    )


# --- database ------------------------------------------------------------------------------


def test_sync_is_incremental_and_keeps_ids(db):
    conn, tmp = db
    _tables(tmp / "ingest", {"aaa": [1, 2], "bbb": [1]})
    r = store.sync_tables(conn, tmp / "ingest")
    assert (r.clips, r.keyframes_added, r.keyframes_removed) == (2, 4, 0)
    before = _ids(conn)

    r = store.sync_tables(conn, tmp / "ingest")
    assert (r.keyframes_added, r.keyframes_removed) == (0, 0)
    assert _ids(conn) == before

    _tables(tmp / "ingest", {"aaa": [1, 3]})  # bbb gone; aaa shot 2 gained a keyframe
    r = store.sync_tables(conn, tmp / "ingest")
    assert (r.keyframes_added, r.keyframes_removed, r.clips_removed) == (1, 1, 1)
    after = _ids(conn)
    assert all(
        after[key] == before[key] for key in after if key in before
    )  # survivors keep IDs


def test_vectors_are_normalised_and_follow_keyframes(db):
    conn, tmp = db
    _with_vectors(conn, tmp, {"aaa": [2], "bbb": [1]})
    assert store.keyframes_without_vectors(conn, "fake") == []
    blobs = [r[0] for r in conn.execute("SELECT vector FROM embeddings")]
    vecs = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(
        3, DIM
    )  # full precision
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)

    _tables(tmp / "ingest", {"aaa": [2]})  # removing a clip removes its vectors too
    store.sync_tables(conn, tmp / "ingest")
    assert conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 2


def test_generation_counts_every_vector_change(db):
    conn, tmp = db
    _with_vectors(conn, tmp, {"aaa": [2], "bbb": [1]})
    g1 = store.model_info(conn, "fake")["generation"]
    assert g1 > 0
    _tables(tmp / "ingest", {"aaa": [2]})
    store.sync_tables(conn, tmp / "ingest")  # cascaded deletes fire the trigger too
    assert store.model_info(conn, "fake")["generation"] > g1


def test_model_identity_is_enforced(db):
    conn, _ = db
    store.register_model(conn, "clip-b32", "ViT-B-32", "laion2b", 512)
    store.register_model(
        conn, "clip-b32", "ViT-B-32", "laion2b", 512
    )  # same model: fine
    with pytest.raises(store.StoreError, match="was indexed with"):
        store.register_model(conn, "clip-b32", "ViT-L-14", "laion2b", 768)


def test_schema_version_is_checked(tmp_path):
    path = tmp_path / store.DB_NAME
    store.connect(path).close()
    conn = store.connect(path)
    with conn:
        conn.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
    conn.close()
    with pytest.raises(store.StoreError, match="schema version"):
        store.connect(path)


def test_sync_without_tables_explains(db):
    conn, tmp = db
    with pytest.raises(store.StoreError, match="run 'shotseek ingest' first"):
        store.sync_tables(conn, tmp / "nothing_here")


# --- search matrix -------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 7, 50, 300])
def test_matrix_search_is_exact_across_chunks(k):
    rng = np.random.default_rng(1)
    vecs = _unit(rng.normal(size=(250, 16))).astype(np.float16)
    ids = np.arange(1000, 1250, dtype=np.int64)
    index = store.MatrixIndex(vecs, ids)
    index.chunk_rows = 32  # force many chunks, including a short last one
    query = rng.normal(size=16).astype(np.float32)

    scores, found = index.search(query, k)
    brute = vecs.astype(np.float32) @ (query / np.linalg.norm(query))
    order = np.argsort(-brute, kind="stable")[: min(k, 250)]
    assert list(found) == list(ids[order])
    assert np.allclose(scores, brute[order], atol=1e-6)
    assert np.all(np.diff(scores) <= 0)  # best first


def test_empty_matrix_search():
    index = store.MatrixIndex(np.empty((0, DIM), np.float16), np.empty(0, np.int64))
    scores, ids = index.search(np.ones(DIM), 10)
    assert len(scores) == len(ids) == 0


def test_matrix_is_memory_mapped_and_rebuilt_on_change(db):
    conn, tmp = db
    index_dir = tmp / "index"
    _with_vectors(conn, tmp, {"aaa": [1], "bbb": [1]})
    index = store.open_index(conn, index_dir, "fake")
    assert index.size == 2
    assert index.vectors.dtype == np.float32 and isinstance(index.vectors, np.memmap)
    first = sorted(p.name for p in index_dir.glob("fake.g*.npy"))
    assert len(first) == 2  # one matrix + one ID list

    again = store.open_index(
        conn, index_dir, "fake"
    )  # nothing changed: same files, no rebuild
    assert sorted(p.name for p in index_dir.glob("fake.g*.npy")) == first
    del index, again

    _tables(tmp / "ingest", {"aaa": [1], "bbb": [1], "ccc": [1]})
    store.sync_tables(conn, tmp / "ingest")
    todo = store.keyframes_without_vectors(conn, "fake")
    store.add_vectors(conn, "fake", [todo[0]["id"]], _unit([[0, 0, 0, 1]]))
    index = store.open_index(conn, index_dir, "fake")
    assert index.size == 3
    now = sorted(p.name for p in index_dir.glob("fake.g*.npy"))
    assert len(now) == 2 and now != first  # new generation, old files cleaned up


def test_empty_model_builds_and_searches(db):
    conn, tmp = db
    _tables(tmp / "ingest", {"aaa": [1]})
    store.sync_tables(conn, tmp / "ingest")
    store.register_model(conn, "fake", "toy", "none", DIM)
    index = store.open_index(conn, tmp / "index", "fake")
    assert index.size == 0
    assert store.search(conn, index, np.ones(DIM)) == []


def test_search_returns_best_keyframe_per_shot(db):
    conn, tmp = db
    _tables(
        tmp / "ingest", {"aaa": [3], "bbb": [1, 1]}
    )  # aaa: one shot with 3 keyframes
    store.sync_tables(conn, tmp / "ingest")
    store.register_model(conn, "fake", "toy", "none", DIM)
    ids = _ids(conn)
    order = [("aaa", 1, 1), ("aaa", 1, 2), ("aaa", 1, 3), ("bbb", 1, 1), ("bbb", 2, 1)]
    vecs = [
        [1, 0, 0, 0],
        [0.9, 0.1, 0, 0],
        [0.8, 0.2, 0, 0],
        [0, 1, 0, 0],
        [0.7, 0, 0.7, 0],
    ]
    store.add_vectors(conn, "fake", [ids[o] for o in order], vecs)

    index = store.open_index(conn, tmp / "index", "fake")
    hits = store.search(
        conn, index, np.array([1, 0, 0, 0]), top_shots=3, fetch_factor=1
    )
    assert [(h["clip_id"], h["shot_index"]) for h in hits] == [
        ("aaa", 1),
        ("bbb", 2),
        ("bbb", 1),
    ]
    assert hits[0]["id"] == ids[("aaa", 1, 1)] and hits[0]["score"] == pytest.approx(
        1.0, abs=1e-3
    )
    assert hits[0]["path"] == "aaa.mp4" and hits[0]["thumb"].startswith("thumbs/aaa/")


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="needs torch")
def test_search_works_with_torch_loaded(db):
    """Guards against native-library clashes with torch (as FAISS had on macOS)."""
    import torch

    conn, tmp = db
    _with_vectors(conn, tmp, {"aaa": [2], "bbb": [1]})
    index = store.open_index(conn, tmp / "index", "fake")
    query = torch.ones(DIM).numpy()
    assert len(store.search(conn, index, query, top_shots=2)) == 2


def test_compact_float16_matrix_gives_same_ranking(db):
    conn, tmp = db
    _with_vectors(conn, tmp, {"aaa": [3], "bbb": [2, 2], "ccc": [1]})
    query = np.array([1.0, 0.5, -0.2, 0.1])
    full = store.open_index(conn, tmp / "index", "fake")
    compact = store.open_index(conn, tmp / "index", "fake", dtype="float16")
    assert compact.vectors.dtype == np.float16
    assert compact.vectors.nbytes * 2 == full.vectors.nbytes
    assert list(compact.search(query, 8)[1]) == list(full.search(query, 8)[1])
    with pytest.raises(store.StoreError, match="unknown matrix type"):
        store.open_index(conn, tmp / "index", "fake", dtype="int4")
