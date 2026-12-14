"""Search benchmark on random vectors: speed, memory and float16 precision.

    uv run python -m shotseek.bench                 # 10k, 100k and 1M vectors, 512-D
    uv run python -m shotseek.bench --sizes 10000 100000 --dim 768

Downloads nothing. Each test matrix is written to a temporary folder and deleted
right after (largest: 1M x 512 float32 = 2 GB of temporary disk).
"""

import argparse
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from shotseek.store import MATRIX_DTYPES, MatrixIndex

KEEP_ORIGINALS_UP_TO = 200_000  # float32 originals kept in RAM for the precision check


def _make_matrix(path: Path, n: int, dim: int, dtype, seed: int = 0):
    """Random unit vectors written as a .npy file in chunks (bounded memory).

    Returns the memory-mapped matrix and, for small sizes, the float32 originals.
    """
    rng = np.random.default_rng(seed)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(n, dim))
    originals = [] if n <= KEEP_ORIGINALS_UP_TO else None
    for start in range(0, n, 65536):
        block = rng.standard_normal((min(65536, n - start), dim), dtype=np.float32)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        out[start : start + len(block)] = block
        if originals is not None:
            originals.append(block)
    out.flush()
    del out
    full = np.concatenate(originals) if originals is not None else None
    return np.load(path, mmap_mode="r"), full


def _measure(index: MatrixIndex, queries: np.ndarray, k: int):
    index.search(queries[0], k)  # warm-up: the OS reads the file into its cache
    times = []
    for q in queries:
        t0 = time.perf_counter()
        index.search(q, k)
        times.append((time.perf_counter() - t0) * 1000)
    tracemalloc.start()
    index.search(queries[0], k)
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    p95 = sorted(times)[int(0.95 * (len(times) - 1))]
    return statistics.median(times), p95, peak


def _agreement(index, originals, queries, k) -> str:
    """Share of the true top-k (from float32 originals) that the index returns."""
    if originals is None:
        return "(skipped)"
    shares = []
    for q in queries:
        _, got = index.search(q, k)
        exact = originals @ (q / np.linalg.norm(q))
        shares.append(len(set(got) & set(np.argpartition(exact, -k)[-k:])) / k)
    return f"{statistics.mean(shares):.1%}"


def run(sizes: list[int], dim: int, n_queries: int, k: int) -> None:
    rng = np.random.default_rng(1)
    queries = rng.standard_normal((n_queries, dim), dtype=np.float32)
    header = (
        "vectors",
        "matrix",
        "file MB",
        "median ms",
        "p95 ms",
        "peak MB",
        "top-k kept",
    )
    print("{:>10} {:>8} {:>8} {:>10} {:>8} {:>8} {:>11}".format(*header))
    for n in sizes:
        for name, (dtype, _) in MATRIX_DTYPES.items():
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "matrix.npy"
                vectors, originals = _make_matrix(path, n, dim, dtype)
                index = MatrixIndex(vectors, np.arange(n, dtype=np.int64))
                median, p95, peak = _measure(index, queries, k)
                kept = _agreement(index, originals, queries, k)
                size_mb = path.stat().st_size / 1e6
                print(
                    f"{n:>10,} {name:>8} {size_mb:>8.0f} {median:>10.1f} "
                    f"{p95:>8.1f} {peak:>8.0f} {kept:>11}"
                )
                del vectors, index, originals
    print(f"top-k kept: share of the exact float32 top-{k} returned. Random vectors")
    print(
        "are a worst case (scores packed close together); real embeddings come later."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark shotseek's vector search.")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000]
    )
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("-k", type=int, default=50)
    args = parser.parse_args()
    run(args.sizes, args.dim, args.queries, args.k)


if __name__ == "__main__":
    main()
