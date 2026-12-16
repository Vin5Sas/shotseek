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
EXCLUSION_WEIGHTS = (0.5, 1.0, 1.5)
LEAK_AT = 5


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


# --- exclusion queries ("A, not B") with several right answers -----------------------------
#
# Built from a tags column (e.g. subjects = "snow;tree;forest"): for tags A and B where
# some clips have A with B and others A without B, the query is "A, excluding B" and
# the right answers are the clips tagged A but not B. Scored with average precision,
# which handles several right answers:
#
#   AP = mean, over the right answers, of the precision at the position each is found
#   e.g. right answers found at positions 1 and 3: (1/1 + 2/3) / 2 = 0.833
#   mAP = the mean of AP over all queries.


@dataclass
class ExclusionQuery:
    include: str
    exclude: str
    relevant: set[str]
    excluded: set[str]  # clips tagged with the excluded thing


def average_precision(ranked: list[str], relevant: set[str]) -> float:
    """AP of a ranked list of unique clip paths against a set of right answers."""
    if not relevant:
        return 0.0
    found, total = 0, 0.0
    for position, path in enumerate(ranked, start=1):
        if path in relevant:
            found += 1
            total += found / position
    return total / len(relevant)


def load_tags(
    manifest_path: Path, file_column: str, tags_column: str, separator: str = ";"
) -> dict[str, set[str]]:
    rows = manifest.read_rows(manifest_path)
    if rows and tags_column not in rows[0]:
        raise ValueError(f"{manifest_path}: no column '{tags_column}'")
    return {
        r[file_column].strip(): {
            t.strip().lower() for t in r[tags_column].split(separator) if t.strip()
        }
        for r in rows
        if r[file_column].strip()
    }


def exclusion_queries(tags: dict[str, set[str]]) -> list[ExclusionQuery]:
    """Every (A, B) where at least one clip has A with B and one has A without B."""
    every = sorted({t for ts in tags.values() for t in ts})
    queries = []
    for a in every:
        with_a = {p for p, ts in tags.items() if a in ts}
        for b in every:
            if a == b:
                continue
            without_b = {p for p in with_a if b not in tags[p]}
            if without_b and with_a - without_b:
                excluded = {p for p, ts in tags.items() if b in ts}
                queries.append(ExclusionQuery(a, b, without_b, excluded))
    return queries


@dataclass
class ExclusionScore:
    rule: str
    weight: float
    ap: list[float] = field(default_factory=list)
    leak: list[float] = field(default_factory=list)  # share of top-5 showing B

    @property
    def mean_ap(self) -> float:
        return sum(self.ap) / len(self.ap) if self.ap else 0.0

    @property
    def mean_leak(self) -> float:
        return sum(self.leak) / len(self.leak) if self.leak else 0.0


def unique_clips(hits: list[dict]) -> list[str]:
    seen: dict[str, None] = {}
    for hit in hits:
        seen.setdefault(hit["path"], None)
    return list(seen)


def evaluate_exclusions(
    conn, index, queries: list[ExclusionQuery], vectors: dict[str, np.ndarray]
) -> list[ExclusionScore]:
    """Baseline (no exclusion), then both penalty rules at each weight."""
    total_shots = max(conn.execute("SELECT COUNT(*) FROM shots").fetchone()[0], 1)
    settings = [("none", 0.0)] + [
        (rule, w) for rule in store.NEGATIVE_MODES for w in EXCLUSION_WEIGHTS
    ]
    scores = [ExclusionScore(rule, w) for rule, w in settings]
    for q in queries:
        negatives = vectors[q.exclude].reshape(1, -1)
        for score in scores:
            hits = store.search(
                conn,
                index,
                vectors[q.include],
                top_shots=total_shots,
                negatives=negatives,
                negative_weight=score.weight,
                negative_mode=score.rule if score.rule != "none" else "excess",
            )
            ranked = unique_clips(hits)
            score.ap.append(average_precision(ranked, q.relevant))
            top = ranked[:LEAK_AT]
            score.leak.append(sum(p in q.excluded for p in top) / max(len(top), 1))
    return scores
