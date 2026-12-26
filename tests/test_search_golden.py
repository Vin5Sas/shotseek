"""Search output must not change by accident.

Runs a fixed set of `shotseek search` commands, covering every option and the main
errors, against a small fake library (two collections, a caption set, tags) and
compares the exact output with tests/golden/search_cli.txt. Timings and temporary
paths are masked, and results with exactly the same score may come in any order
(that order depends on the computer's maths library); everything else, ranks and
scores included, must match.

When a change to search output is intended, regenerate the file and review the diff:
    SHOTSEEK_UPDATE_GOLDEN=1 uv run pytest tests/test_search_golden.py
"""

import io
import logging
import os
import re
from pathlib import Path

import pytest
from helpers import build_library
from typer.testing import CliRunner

from shotseek.cli import app

GOLDEN = Path(__file__).parent / "golden" / "search_cli.txt"
runner = CliRunner()

COMMANDS = [
    ["search", "beach"],
    ["search", "forest", "--top", "3"],
    ["search", "forest -snow"],
    ["search", 'forest -"snow"'],
    ["search", "forest", "--not", "snow,city"],
    ["search", "forest", "--not", "snow", "--not-weight", "1.5"],
    ["search", "merry-go-round"],
    ["search", "beach", "--no-templates"],
    ["search", "--like", "forest.mp4@2", "--top", "3"],
    ["search", "--like", "forest.mp4", "--top", "3"],
    ["search", "--like", "forest.mp4@2", "--keep-example", "--top", "3"],
    ["search", "--image", "<TMP>/beach/ref.jpg", "--top", "2"],
    ["search", "city", "--image", "<TMP>/beach/ref.jpg", "--top", "3"],
    ["search", "beach", "--tag", "ext"],
    ["search", "beach", "--tag", "night", "--tag-source", "clip"],
    ["search", "beach", "--tag", "ext", "--tag-source", "qwen"],
    ["search", "beach", "--tag", "moonlight"],
    ["search", "forest", "--with-captions"],
    ["search", "trees", "--with-captions", "--caption-set", "qwen", "--top", "4"],
    ["search", "--like", "beach.mp4", "--with-captions"],
    ["search", "harbour", "--collection", "stock"],
    ["search", "harbour", "--collection", "raw", "--collection", "stock"],
    ["search", "desert", "--all", "--top", "4"],
    ["search", "beach", "--all", "--collection", "raw"],
    ["search", "beach", "--collection", "nowhere"],
    ["search", "beach", "--model", "clip-l14"],
    ["search", "beach", "--compact"],
    ["search", "beach", "--crop", "center"],
    ["search"],
    ["search", "--", "-snow"],
    ["search", "--like", "nope.mp4"],
    ["search", "--image", "<TMP>/missing/none.jpg"],
]


@pytest.fixture
def library(tmp_path, monkeypatch):
    return build_library(tmp_path, monkeypatch)


def _invoke(args):
    """Run one command; return (exit code, printed output + log messages)."""
    logger = logging.getLogger("shotseek")
    saved = logger.handlers[:]
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(logging.Formatter("[log] %(levelname)s %(message)s"))
    logger.handlers = [handler]
    try:
        result = runner.invoke(app, args)
    finally:
        logger.handlers = saved
    return result.exit_code, result.output + buffer.getvalue()


_RESULT = re.compile(r"^(\s*\d+\. )(-?\d+\.\d+)(  .*)$")


def _ties_in_any_order(text: str) -> str:
    """Sort results that print the same score among themselves.

    Exactly tied scores have no meaningful order: which comes first depends on the
    last bits of floating-point maths, which differ between CPUs and maths libraries
    (macOS, Linux, Windows). Ranks, scores and everything else still must match.
    """
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        m = _RESULT.match(lines[i])
        if not m:
            i += 1
            continue
        j = i
        while (
            j + 1 < len(lines) and (n := _RESULT.match(lines[j + 1])) and n[2] == m[2]
        ):
            j += 1
        if j > i:
            group = [_RESULT.match(x) for x in lines[i : j + 1]]
            rests = sorted(g[3] for g in group)
            lines[i : j + 1] = [
                g[1] + g[2] + r for g, r in zip(group, rests, strict=True)
            ]
        i = j + 1
    return "\n".join(lines)


def _run_all(tmp_path) -> str:
    out = []
    for args in COMMANDS:
        real = [a.replace("<TMP>", str(tmp_path)) for a in args]
        code, text = _invoke(real)
        for form in {
            str(tmp_path.resolve()),
            str(tmp_path),
        }:  # macOS: /var -> /private/var
            text = text.replace(form, "<TMP>")
        text = _ties_in_any_order(text)
        text = re.sub(r"in \d+ ms", "in <N> ms", text)
        out.append(f"$ shotseek {' '.join(args[1:])}\n[exit {code}]\n{text}")
    return "\n".join(out)


def test_search_output_is_unchanged(library):
    actual = _run_all(library)
    if os.environ.get("SHOTSEEK_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(actual, encoding="utf-8", newline="\n")
        pytest.skip("golden file regenerated; review the diff before committing")
    expected = GOLDEN.read_text(encoding="utf-8")
    assert actual == expected
