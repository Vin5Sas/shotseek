"""Check shot detection against footage with known answers, before and after a change.

Three kinds of test footage, all optional:

  synth    data/shot_tests/synth/*.mp4 with exact answer keys (*.cuts.json), built by
           `shotseek make-shot-tests`: hard cuts, dissolves, fades, and segments with
           flashes, strobes, flicker or speed-up that must NOT produce cuts
  real     data/shot_tests/real/ with cut times in data/shot_tests_real.csv
  single   folders of clips that are one continuous shot each, so every cut found is
           a false one (default: data/shot_tests/single/ and the raw clips folder)

The same footage is run with the current settings and, for comparison, with the cut
check off (how shotseek detected before M7). The verdict says whether any real cut was
lost and how many false cuts went away.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

from shotseek import config, media, shots
from shotseek.log import get_logger

log = get_logger(__name__)

SYNTH_TOL_FRAMES = 2  # synthetic keys are exact; allow 2 frames for detector timing
REAL_TOL_S = 0.25  # cut times set by eye: allow a quarter of a second


@dataclass
class Test:
    name: str
    kind: str  # synth / real / single
    path: Path
    truth: list[tuple[str, int, int]]  # (type, first frame, last frame)
    tol_s: float | None = None  # real: tolerance in seconds (frames depend on fps)


@dataclass
class Outcome:
    test: Test
    found: list[int]  # cut frames detected
    matched: int  # true transitions found
    missed: list[tuple[str, int, int]]
    false: list[int]  # detected cuts matching nothing
    checks: list[shots.CutCheck] = field(default_factory=list)
    error: str = ""

    @property
    def hard_cuts(self) -> int:
        return sum(t[0] == "cut" for t in self.test.truth)


def load_tests(single_dirs: list[Path] | None = None) -> list[Test]:
    tests: list[Test] = []
    synth = config.SHOT_TESTS_DIR / "synth"
    for key_path in sorted(synth.glob("*.cuts.json")) if synth.is_dir() else []:
        try:
            key = json.loads(key_path.read_text(encoding="utf-8"))
            video = synth / key.get(
                "video", key_path.name.replace(".cuts.json", ".mp4")
            )
            truth = [
                (t["type"], int(t["start_frame"]), int(t["end_frame"]))
                for t in key["transitions"]
            ]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("skipping %s: %s", key_path.name, exc)
            continue
        if video.is_file():
            tests.append(Test(key.get("name", key_path.stem), "synth", video, truth))
    real = config.SHOT_TESTS_DIR / "real"
    if config.SHOT_TESTS_REAL_CSV.is_file() and real.is_dir():
        with open(config.SHOT_TESTS_REAL_CSV, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                path = real / (row.get("filename") or "")
                times = (row.get("cuts_s") or "").strip()
                if not times or not path.is_file():
                    continue
                try:
                    seconds = [float(t) for t in times.split(";") if t.strip()]
                except ValueError:
                    log.warning("skipping %s: unreadable cut times", path.name)
                    continue
                # frames need the clip's rate: stored as seconds*1000 until run
                truth = [("cut", round(t * 1000), round(t * 1000)) for t in seconds]
                tests.append(Test(path.stem, "real", path, truth, REAL_TOL_S))
    if single_dirs is None:
        single_dirs = [config.SHOT_TESTS_DIR / "single", config.RAW_DIR]
    seen: set[Path] = set()
    for folder in single_dirs:
        if not folder.is_dir():
            continue
        for path in media.find_videos(folder):
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            tests.append(Test(path.name, "single", path, []))
    return tests


def match(
    truth: list[tuple[str, int, int]], found: list[int], tol: int
) -> tuple[int, list, list[int]]:
    """Pair detections with true transitions (each used once). A dissolve or fade is
    found by a detection anywhere inside it, plus the tolerance."""
    unused = sorted(found)
    missed = []
    for t in truth:
        _, a, b = t
        hit = next((d for d in unused if a - tol <= d <= b + tol), None)
        if hit is None:
            missed.append(t)
        else:
            unused.remove(hit)
    return len(truth) - len(missed), missed, unused


def run_test(test: Test, settings: shots.ShotSettings) -> Outcome:
    report = shots.DetectionReport()
    try:
        found_shots, fps = shots.detect_shots(test.path, settings, report)
    except shots.ShotError as exc:
        return Outcome(test, [], 0, list(test.truth), [], error=str(exc))
    found = [s.start_frame for s in found_shots[1:]]
    truth, tol = test.truth, SYNTH_TOL_FRAMES
    if test.kind == "real":
        truth = [
            (k, round(Fraction(a, 1000) * fps), round(Fraction(b, 1000) * fps))
            for k, a, b in test.truth
        ]
        tol = round(REAL_TOL_S * fps)
    matched, missed, false = match(truth, found, tol)
    outcome = Outcome(test, found, matched, missed, false, report.checks)
    outcome.test = replace(test, truth=truth)
    return outcome


@dataclass
class CheckResult:
    new: list[Outcome]
    old: list[Outcome] | None  # None when not compared


def run_check(
    tests: list[Test],
    settings: shots.ShotSettings | None = None,
    compare: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> CheckResult:
    settings = settings or shots.ShotSettings()
    say = on_progress or (lambda _m: None)
    new, old = [], [] if compare else None
    for i, test in enumerate(tests, start=1):
        say(f"[{i}/{len(tests)}] {test.kind} {test.name}")
        new.append(run_test(test, settings))
        if old is not None:
            old.append(run_test(test, replace(settings, verify_cuts=False)))
    return CheckResult(new, old)


def _totals(outcomes: list[Outcome], kind: str) -> dict:
    sel = [o for o in outcomes if o.test.kind == kind]
    return {
        "tests": len(sel),
        "truth": sum(len(o.test.truth) for o in sel),
        "found": sum(o.matched for o in sel),
        "false": sum(len(o.false) for o in sel),
        "clips_with_false": sum(bool(o.false) for o in sel),
        "errors": sum(bool(o.error) for o in sel),
    }


def lost_cuts(result: CheckResult) -> list[tuple[str, tuple]]:
    """Real transitions the old way found but the new way misses."""
    if result.old is None:
        return []
    lost = []
    for n, o in zip(result.new, result.old, strict=True):
        newly = [t for t in n.missed if t not in o.missed]
        lost += [(n.test.name, t) for t in newly]
    return lost


def _explain(check: shots.CutCheck | None, frame: int) -> str:
    """A false cut with the check's two scores, to see why it was kept."""
    if check is None or check.similarity is None:
        return str(frame)
    far = "-" if check.far is None else f"{check.far:.2f}"
    return f"{frame} (near {check.similarity:.2f}, far {far})"


def report_lines(result: CheckResult, details: bool = False) -> Iterable[str]:
    compare = result.old is not None
    head = "old / new" if compare else "found"
    yield (
        "Shot detection check"
        + (
            " (old = cut check off, as before M7; new = current settings)"
            if compare
            else ""
        )
    )
    yield f"\n  {'footage':<10}{'tests':>6}{'real cuts':>11}   {'found ' + head:<18}{'false cuts ' + head}"
    for kind, label in (
        ("synth", "generated"),
        ("real", "real"),
        ("single", "one-shot"),
    ):
        t_new = _totals(result.new, kind)
        if not t_new["tests"]:
            continue
        if compare:
            t_old = _totals(result.old, kind)
            found = f"{t_old['found']} / {t_new['found']}"
            false = f"{t_old['false']} / {t_new['false']}"
        else:
            found, false = str(t_new["found"]), str(t_new["false"])
        truth = "-" if kind == "single" else str(t_new["truth"])
        yield f"  {label:<10}{t_new['tests']:>6}{truth:>11}   {found:<18}{false}"
    errors = [o for o in result.new if o.error]
    for o in errors:
        yield f"  ! couldn't read {o.test.path.name}: {o.error}"

    if details or not compare:
        yield ""
        for o in result.new:
            if not (o.missed or o.false or o.checks):
                continue
            dropped = [c for c in o.checks if not c.kept]
            line = f"  {o.test.kind:<6} {o.test.name}: {len(o.found)} cut(s) found"
            if o.missed:
                line += (
                    f", missed {len(o.missed)} at frame(s) {[t[1] for t in o.missed]}"
                )
            if o.false:
                why = {c.frame: c for c in o.checks}
                line += ", false at " + ", ".join(
                    _explain(why.get(f), f) for f in o.false[:10]
                )
            if dropped:
                line += f"; check dropped {len(dropped)} (similarity {min(c.similarity for c in dropped):.2f}-{max(c.similarity for c in dropped):.2f})"
            yield line

    # the verdict, in words
    yield ""
    if not compare:
        t = [_totals(result.new, k) for k in ("synth", "real", "single")]
        yield (
            f"Found {sum(x['found'] for x in t)} of {sum(x['truth'] for x in t)} real "
            f"transitions, with {sum(x['false'] for x in t)} false cut(s)."
        )
        return
    lost = lost_cuts(result)
    gained = sum(
        len([t for t in o.missed if t not in n.missed])
        for n, o in zip(result.new, result.old, strict=True)
    )
    false_old = sum(len(o.false) for o in result.old)
    false_new = sum(len(o.false) for o in result.new)
    if lost:
        yield f"Verdict: NOT SAFE. {len(lost)} real cut(s) found before are now missed:"
        for name, (kind, a, _) in lost[:20]:
            yield f"  {name}: {kind} at frame {a}"
        yield "Keep the old way (or adjust the check) until this is fixed."
    elif false_new < false_old:
        yield (
            f"Verdict: SAFE. No real cut lost; false cuts {false_old} -> {false_new}"
            + (f"; {gained} more real cut(s) found" if gained else "")
            + "."
        )
    elif false_new == false_old:
        yield "Verdict: NO CHANGE. Same real cuts found, same false cuts."
    else:
        yield (
            f"Verdict: CAREFUL. No real cut lost, but false cuts went up "
            f"({false_old} -> {false_new})."
        )
