"""Retrieval evaluation: do text descriptions find the clips they describe?

Each manifest row is one query: its description is the query text, and the clip in
its file column is the one right answer. For every query we rank all shots, find the
position of the first shot from the right clip, and summarise:

  Recall@K  share of queries whose right clip appears in the top K results
  MRR       mean reciprocal rank: the average of 1/position (1st = 1, 2nd = 0.5,
            3rd = 0.33 ...; never found = 0). One number that rewards finding the
            right clip early, not just somewhere in the top K.

Nothing here is specific to one dataset: the query and file columns are parameters.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from shotseek import manifest, store

RECALL_AT = (1, 5, 10)


@dataclass
class EvalResult:
    variant: str
    ranks: list[int | None] = field(default_factory=list)  # None: never found
    queries: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    top_hits: list[str] = field(default_factory=list)  # path ranked first

    def recall(self, k: int) -> float:
        return recall_at_k(self.ranks, k)

    @property
    def mrr(self) -> float:
        return mean_reciprocal_rank(self.ranks)


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of queries with the right answer at position 1..k."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1/rank, counting 'never found' as 0."""
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def load_queries(
    manifest_path: Path, query_column: str, file_column: str
) -> list[tuple[str, str]]:
    """(query text, file path) pairs from a CSV; rows without a query are skipped."""
    rows = manifest.read_rows(manifest_path)
    if not rows:
        raise ValueError(f"{manifest_path}: no rows")
    for column in (query_column, file_column):
        if column not in rows[0]:
            raise ValueError(f"{manifest_path}: no column '{column}'")
    return [
        (r[query_column].strip(), r[file_column].strip())
        for r in rows
        if r[query_column].strip() and r[file_column].strip()
    ]


def rank_of(hits: list[dict], target: str) -> int | None:
    """1-based position of the first hit from the target file, or None."""
    for position, hit in enumerate(hits, start=1):
        if hit["path"] == target:
            return position
    return None


def evaluate(
    conn, index, variant: str, queries: list[tuple[str, str]], query_vectors: np.ndarray
) -> EvalResult:
    """Rank every shot for every query and record where the right clip lands."""
    total_shots = conn.execute("SELECT COUNT(*) FROM shots").fetchone()[0]
    result = EvalResult(variant)
    for (text, target), vector in zip(queries, query_vectors, strict=True):
        hits = store.search(conn, index, vector, top_shots=max(total_shots, 1))
        result.ranks.append(rank_of(hits, target))
        result.queries.append(text)
        result.targets.append(target)
        result.top_hits.append(hits[0]["path"] if hits else "")
    return result
