"""Small rules behind the Search tab, in plain Python (no Qt), so they are easy to test.

- split_query: what the search bar turns into chips. It uses the CLI's own parser
  (query.parse_query), so "-smoke" and '-"lens flare"' mean exactly what they mean
  in `shotseek search`; the app also accepts "not: smoke" and 'not: "lens flare"'.
  A hyphen inside a word ("x-ray", "merry-go-round") is never an exclusion.
- weaker_start: where the "weaker matches below" divider goes.
- reveal_command / copy_text: Show in Finder and Copy path + timecode.
"""

import re
import sys
from pathlib import Path

from shotseek import query

_NOT = re.compile(r'(?:^|(?<=\s))not:\s*(?:"([^"]*)"|(\S+))', re.IGNORECASE)


def split_query(text: str) -> tuple[str, list[str]]:
    """(text to describe, exclusions) for what was typed."""
    extra = []
    for match in _NOT.finditer(text):
        phrase = (
            match.group(1) if match.group(1) is not None else match.group(2)
        ).strip()
        if phrase:
            extra.append(phrase)
    text = _NOT.sub(" ", text)
    parsed = query.parse_query(text, extra)
    return parsed.describe, parsed.exclude


# "Weaker matches below": once a result scores this far below the best one, the rest
# are drawn dimmer behind a divider. Measured on the demo manifest with
# `python -m shotseek.ui.calibrate` (35 queries; the held-out queries were never used):
# every gap from 0.02 to 0.15 kept 100% of the right clips above the line; 0.05 still
# moves 99% of wrong results below it, and leaves room for queries with several right
# answers (which the demo manifest, one right clip per query, can't measure).
WEAKER_GAP = 0.05


def weaker_start(scores: list[float], gap: float | None = WEAKER_GAP) -> int | None:
    """Index of the first weaker result, or None (no divider).

    No divider for fewer than 2 results, when gap is None, or when every result is
    weaker but the first (a lone strong match still gets its divider).
    """
    if gap is None or len(scores) < 2:
        return None
    line = scores[0] - gap
    for i, score in enumerate(scores[1:], start=1):
        if score < line:
            return i
    return None


def reveal_command(path: Path, platform: str = sys.platform) -> list[str] | None:
    """The command that shows a file selected in the system's file browser.

    None on Linux, where there is no standard one: the app opens the folder instead.
    Arguments are passed as a list (never through a shell), so any file name is safe.
    """
    if platform == "darwin":
        return ["open", "-R", str(path)]
    if platform.startswith("win"):
        return ["explorer", f"/select,{path}"]
    return None


def copy_text(path: Path | str, start_tc: str, end_tc: str) -> str:
    """What 'Copy path + timecode' puts on the clipboard."""
    return f"{path}  {start_tc} - {end_tc}"


def path_text(hit) -> str:
    """What 'Copy path' puts on the clipboard: the clip's full path if known."""
    return (
        str(hit.file) if hit.file is not None else f"{hit.collection}/{hit.clip_path}"
    )


def one_per_clip(hits: list) -> tuple[list, dict]:
    """Each clip's best shot only (hits are best first), and how many more shots of
    that clip were found: {(collection, clip_id): count}. Display only: the order and
    the scores of the shots kept don't change."""
    kept, more = [], {}
    for hit in hits:
        key = (hit.collection, hit.clip_id)
        if key in more:
            more[key] += 1
        else:
            more[key] = 0
            kept.append(hit)
    return kept, {k: n for k, n in more.items() if n}


def clip_label(path: str, shot: int) -> str:
    """'clip.mp4 · s3', the caption under a thumbnail."""
    return f"{Path(path).name} · s{shot}"
