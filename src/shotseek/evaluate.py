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

from dataclasses import dataclass, field, replace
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


# --- auto-tags against manifest labels -------------------------------------------------------


@dataclass
class ExclusiveReport:
    group: str
    labelled: int = 0  # clips whose manifest value is one of the group's labels
    predicted: int = 0  # ... of which shotseek assigned a label
    correct: int = 0
    other: int = 0  # clips labelled with something else (e.g. "na")
    other_abstained: int = 0  # ... where shotseek also assigned nothing

    @property
    def coverage(self) -> float:
        return self.predicted / self.labelled if self.labelled else 0.0

    @property
    def accuracy(self) -> float:
        return self.correct / self.predicted if self.predicted else 0.0


@dataclass
class LabelReport:
    label: str
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def clip_tags(rows, vocab) -> dict[str, dict[str, str | set[str] | None]]:
    """Per clip path: exclusive group -> label (or None), independent group -> labels.

    Shots are combined like keyframes: exclusive probabilities are averaged,
    independent ones take the maximum.
    """
    groups = {g.name: g for g in vocab.groups}
    probs: dict[str, dict[str, dict[str, list[float]]]] = {}
    for r in rows:
        probs.setdefault(r["path"], {}).setdefault(r["grp"], {}).setdefault(
            r["label"], []
        ).append(r["prob"])
    out: dict[str, dict] = {}
    for path, by_group in probs.items():
        out[path] = {}
        for name, labels in by_group.items():
            g = groups.get(name)
            if g is None:
                continue
            if g.exclusive:
                mean = {lab: sum(v) / len(v) for lab, v in labels.items()}
                best = max(mean, key=mean.get)
                out[path][name] = best if mean[best] >= g.min_confidence else None
            else:
                out[path][name] = {
                    lab for lab, v in labels.items() if max(v) >= g.threshold
                }
    return out


def tag_reports(predicted, manifest_rows, vocab, file_column, tags_column, separator):
    """Compare clip tags with the manifest: exclusive groups by column, labels by tags."""
    exclusive, labels = [], {}
    for g in vocab.groups:
        if g.exclusive:
            if not manifest_rows or g.name not in manifest_rows[0]:
                continue
            report = ExclusiveReport(g.name)
            for row in manifest_rows:
                path = row[file_column].strip()
                if path not in predicted:
                    continue
                truth = row[g.name].strip().lower()
                guess = predicted[path].get(g.name)
                if truth in g.labels:
                    report.labelled += 1
                    report.predicted += guess is not None
                    report.correct += guess == truth
                elif truth:
                    report.other += 1
                    report.other_abstained += guess is None
            exclusive.append(report)
        elif manifest_rows and tags_column in manifest_rows[0]:
            for label in g.labels:
                rep = labels.setdefault(label, LabelReport(label))
                for row in manifest_rows:
                    path = row[file_column].strip()
                    if path not in predicted:
                        continue
                    truth = label in {
                        t.strip().lower() for t in row[tags_column].split(separator)
                    }
                    guess = label in (predicted[path].get(g.name) or set())
                    rep.tp += truth and guess
                    rep.fp += guess and not truth
                    rep.fn += truth and not guess
    return exclusive, [r for r in labels.values() if r.tp + r.fn > 0]


CONFIDENCE_SWEEP = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
THRESHOLD_SWEEP = (0.3, 0.5, 0.7, 0.9)


def _with_group(vocab, name, **changes):
    """A copy of the vocabulary with one group's settings changed."""
    groups = [replace(g, **changes) if g.name == name else g for g in vocab.groups]
    return replace(vocab, groups=groups)


def sweep_tags(rows, manifest_rows, vocab, file_column, tags_column, separator):
    """Re-score stored tag probabilities at other cut-offs, without re-indexing.

    Returns {exclusive group: [(min_confidence, coverage, accuracy)]} and
    {independent group: [(threshold, {label: f1}, mean f1)]}.
    """
    exclusive, independent = {}, {}
    for g in vocab.groups:
        values = CONFIDENCE_SWEEP if g.exclusive else THRESHOLD_SWEEP
        for value in values:
            setting = {"min_confidence": value} if g.exclusive else {"threshold": value}
            trial = _with_group(vocab, g.name, **setting)
            ex, labels = tag_reports(
                clip_tags(rows, trial),
                manifest_rows,
                trial,
                file_column,
                tags_column,
                separator,
            )
            if g.exclusive:
                for r in ex:
                    if r.group == g.name and r.labelled:
                        exclusive.setdefault(g.name, []).append(
                            (value, r.coverage, r.accuracy)
                        )
            else:
                mine = [r for r in labels if r.label in g.labels]
                if mine:
                    f1 = {r.label: r.f1 for r in mine}
                    independent.setdefault(g.name, []).append(
                        (value, f1, sum(f1.values()) / len(f1))
                    )
    return exclusive, independent
