"""Measure the "weaker matches below" rule on the demo manifest.

    uv run python -m shotseek.ui.calibrate [--collection raw] [--model clip-b32]

For every description in the demo manifest (config.MANIFEST, columns filename and
description) it searches the collection and notes the best score, the score of the
right clip and the scores of the wrong ones in the top 30. For each candidate gap it
then reports:

  right kept   share of queries whose right clip stays ABOVE the divider
  wrong moved  share of wrong results that fall BELOW it (dimmed)

A good gap keeps nearly every right answer above the line and moves as many wrong
ones as possible below. The 18 held-out queries are never read, so they stay a fair
test.
"""

import argparse
import csv
import sys
from pathlib import Path

from shotseek import config, library
from shotseek.searching import SearchRequest, execute, prepare

GAPS = [round(0.01 * i, 2) for i in range(2, 16)]
TOP = 30


def measure(
    collection: str, model: str | None, manifest: Path
) -> list[tuple[float, float | None, list[float]]]:
    """Per query: (best score, right clip's score or None, wrong scores)."""
    rows = []
    with open(manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text, wanted = (
                (row.get("description") or "").strip(),
                (row.get("filename") or "").strip(),
            )
            if not text or not wanted:
                continue
            request = SearchRequest([collection], text=text, top=TOP, model=model)
            with prepare(request) as plan:
                hits = execute(plan).hits
            if not hits:
                continue
            right = [h["score"] for h in hits if Path(h["path"]).name == wanted]
            wrong = [h["score"] for h in hits if Path(h["path"]).name != wanted]
            rows.append((hits[0]["score"], right[0] if right else None, wrong))
    return rows


def table(rows) -> list[tuple[float, float, float]]:
    """(gap, right kept, wrong moved) for each candidate gap."""
    out = []
    found = [r for r in rows if r[1] is not None]
    for gap in GAPS:
        kept = sum(1 for top, right, _ in found if right >= top - gap) / max(
            len(found), 1
        )
        wrong = [(top, w) for top, _, ws in rows for w in ws]
        moved = sum(1 for top, w in wrong if w < top - gap) / max(len(wrong), 1)
        out.append((gap, kept, moved))
    return out


def suggest(results, keep: float = 0.95) -> float:
    """The smallest gap that keeps at least `keep` of the right answers above the line."""
    for gap, kept, _ in results:
        if kept >= keep:
            return gap
    return results[-1][0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--collection", default=None, help="default: your default collection"
    )
    parser.add_argument(
        "--model", default=None, help="e.g. clip-b32 (default: as search)"
    )
    args = parser.parse_args(argv)
    collection = library.resolve(args.collection)
    manifest = config.MANIFEST
    if not manifest.is_file():
        print(f"no demo manifest at {manifest}", file=sys.stderr)
        return 1
    rows = measure(collection, args.model, manifest)
    found = sum(1 for r in rows if r[1] is not None)
    print(
        f"demo manifest: {len(rows)} queries, right clip in the top {TOP} for {found}"
    )
    print("  gap   right kept   wrong moved below")
    results = table(rows)
    for gap, kept, moved in results:
        print(f"  {gap:.2f}     {kept:6.0%}        {moved:6.0%}")
    print(
        f"suggested gap (keeps >= 95% of right answers above): {suggest(results):.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
