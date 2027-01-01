"""shotseek command-line interface (Typer)."""

import contextlib
import csv
import json
import os
import platform
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Annotated

import typer

from shotseek import (
    __version__,
    captions,
    config,
    embed,
    evaluate,
    ingest,
    keyframes,
    library,
    locks,
    manifest,
    media,
    probe,
    progress,
    query,
    scan,
    searching,
    shotcheck,
    shots,
    store,
    synth,
    tags,
    testbench,
)
from shotseek.log import get_logger, setup_logging

app = typer.Typer(add_completion=False, help="Semantic search over video footage.")
log = get_logger(__name__)

# Packages reported by `doctor`. True = required for shotseek to work.
_PACKAGES = {
    "torch": True,
    "torchvision": True,
    "open-clip-torch": True,
    "scenedetect": True,
    "opencv-python": True,
    "numpy": True,
    "pillow": True,
    "typer": True,
    "gradio": False,
}


@app.callback()
def _root(
    ctx: typer.Context,
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
) -> None:
    setup_logging(verbose)
    if ctx.invoked_subcommand == "config":
        return  # `config` reports warnings and problems itself
    for warning in config.WARNINGS:
        log.warning("%s", warning)
    problems = [*config.PROBLEMS, *_setting_problems()]
    if problems:
        for problem in problems:
            log.error("%s", problem)
        log.error("fix the settings file, or check it with 'shotseek config'")
        raise typer.Exit(code=1)


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _ffmpeg_version() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "-version"], check=False, capture_output=True, text=True, timeout=10
        )
        words = out.stdout.split()
        ver = words[2] if len(words) > 2 else "unknown"
        return f"{ver}  ({exe})"
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("ffmpeg check failed: %s", exc)
        return None


def _row(label: str, value: str, ok: bool = True) -> None:
    mark = "ok " if ok else "!! "
    typer.echo(f"  {mark}{label:<16} {value}")


@app.command()
def doctor() -> None:
    """Check Python, packages, device, ffmpeg and paths."""
    problems = 0

    typer.echo("System")
    _row("shotseek", __version__)
    _row("python", f"{platform.python_version()}  ({sys.executable})")
    _row("platform", f"{platform.system()} {platform.machine()}")

    typer.echo("Packages")
    for name, required in _PACKAGES.items():
        ver = _pkg_version(name)
        if ver is None:
            _row(
                name,
                "MISSING" if required else "not installed (optional)",
                ok=not required,
            )
            problems += int(required)
        else:
            _row(name, ver)

    typer.echo("Device")
    device = config.pick_device()
    _row("selected", device)
    try:
        import torch

        _row("mps available", str(torch.backends.mps.is_available()))
    except ImportError:
        _row("mps available", "unknown (torch not importable)", ok=False)

    typer.echo("Tools")
    ff = _ffmpeg_version()
    _row("ffmpeg", ff or "NOT FOUND on PATH", ok=ff is not None)
    problems += int(ff is None)

    typer.echo("Paths")
    for label, path in (
        ("root", config.ROOT),
        ("settings file", config.CONFIG_FILE),
        ("data", config.DATA_DIR),
        ("raw clips", config.RAW_DIR),
        ("HF_HOME", config.HF_HOME),
        ("manifest", config.MANIFEST),
    ):
        exists = path.exists()
        absent = "  (none; optional)" if label == "settings file" else "  (missing)"
        _row(
            label,
            f"{path}" + ("" if exists else absent),
            ok=exists or label != "root",
        )

    if problems:
        log.error("%d problem(s) found", problems)
        raise typer.Exit(code=1)
    log.info("all checks passed")


@app.command()
def validate(
    manifest_path: Annotated[
        Path | None,
        typer.Option("--manifest", help="Manifest CSV (default: SHOTSEEK_MANIFEST)."),
    ] = None,
    schema_path: Annotated[
        Path | None,
        typer.Option(
            "--schema",
            help="Schema TOML (default: <manifest>.schema.toml next to --manifest, "
            "else SHOTSEEK_SCHEMA).",
        ),
    ] = None,
    media_dir: Annotated[
        Path | None,
        typer.Option("--media", help="Clips folder (default: SHOTSEEK_RAW)."),
    ] = None,
) -> None:
    """Check a manifest against its schema and the clips on disk."""
    if schema_path is None:
        schema_path = (
            manifest_path.with_suffix(".schema.toml")
            if manifest_path
            else config.MANIFEST_SCHEMA
        )
    manifest_path = manifest_path or config.MANIFEST
    media_dir = media_dir or config.RAW_DIR
    try:
        schema = manifest.load_schema(schema_path)
        rows = manifest.read_rows(manifest_path)
    except (OSError, manifest.SchemaError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from exc

    problems = manifest.validate(rows, schema)
    if media_dir.is_dir():
        no_file, not_listed = manifest.missing_files(rows, schema, media_dir)
        problems += [
            f"{name}: listed in manifest but not found in {media_dir}"
            for name in no_file
        ]
        problems += [
            f"{name}: video in {media_dir} but not in manifest" for name in not_listed
        ]
    else:
        log.warning("clips folder not found, skipping file check: %s", media_dir)

    for problem in problems:
        typer.echo(f"  !! {problem}")
    if problems:
        log.error("%d problem(s) in %s", len(problems), manifest_path.name)
        raise typer.Exit(code=1)
    log.info(
        "manifest OK: %d rows, schema %s, all files present",
        len(rows),
        schema_path.name,
    )


@app.command(name="probe")
def probe_cmd(
    media_dir: Annotated[
        Path | None,
        typer.Option("--media", help="Clips folder (default: SHOTSEEK_RAW)."),
    ] = None,
    save: Annotated[
        bool,
        typer.Option(
            "--save", help="Save the table to <data>/cache/probe_<folder name>.csv."
        ),
    ] = False,
    csv_path: Annotated[
        Path | None,
        typer.Option("--csv", help="Save the table to this CSV file instead."),
    ] = None,
) -> None:
    """Show resolution, frame rate, duration and orientation of every video."""
    media_dir = media_dir or config.RAW_DIR
    if save and csv_path is None:
        csv_path = config.CACHE_DIR / f"probe_{media_dir.resolve().name}.csv"
    if not media_dir.is_dir():
        log.error("clips folder not found: %s", media_dir)
        raise typer.Exit(code=1)

    results, errors = probe.probe_folder(media_dir)
    if not results and not errors:
        log.warning("no videos found in %s", media_dir)
        return

    width = max((len(r.key) for r in results), default=4)
    typer.echo(
        f"{'file':<{width}}  {'size':>9}  {'orient':<9} {'fps':>6}  {'dur s':>6}  {'frames':>6}  codec  notes"
    )
    for r in results:
        notes = []
        if r.frames_estimated:
            notes.append("frames estimated")
        if r.vfr:
            notes.append(f"VFR (avg {r.avg_fps})")
        if r.rotation:
            notes.append(f"rotated {r.rotation}")
        size = f"{r.width}x{r.height}"
        typer.echo(
            f"{r.key:<{width}}  {size:>9}  {r.orientation:<9} {r.fps:>6g}  {r.duration_s:>6.1f}"
            f"  {r.frames:>6}  {r.codec:<5}  {', '.join(notes)}"
        )
    for err in errors:
        typer.echo(f"  !! {err}")

    total = sum(r.duration_s for r in results)
    orient = Counter(r.orientation for r in results)
    rates = Counter(f"{r.fps:g}" for r in results)
    typer.echo(
        f"\n{len(results)} videos, {total / 60:.1f} min total; "
        + ", ".join(f"{n} {o}" for o, n in orient.most_common())
        + "; fps: "
        + ", ".join(f"{fps} x{n}" for fps, n in sorted(rates.items()))
    )

    if csv_path and results:
        rows = [r.to_row() for r in results]
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        log.info("saved %s", csv_path)
    if errors:
        log.error("%d file(s) could not be read", len(errors))
        raise typer.Exit(code=1)


@app.command(name="make-shot-tests")
def make_shot_tests(
    spec_path: Annotated[
        Path | None,
        typer.Option(
            "--spec",
            help="Sequence spec TOML (default: <data>/shot_tests_synth.spec.toml).",
        ),
    ] = None,
    media_dir: Annotated[
        Path | None,
        typer.Option("--media", help="Clips folder (default: SHOTSEEK_RAW)."),
    ] = None,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out", help="Output folder (default: <data>/shot_tests/synth)."),
    ] = None,
) -> None:
    """Build test sequences with known cuts, dissolves and fades (for shot detection)."""
    spec_path = spec_path or config.SHOT_TESTS_SYNTH_SPEC
    media_dir = media_dir or config.RAW_DIR
    out_dir = out_dir or config.SHOT_TESTS_DIR / "synth"
    try:
        spec = synth.load_spec(spec_path)
        written = synth.build(spec, media_dir, out_dir)
    except (OSError, synth.SpecError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from exc
    log.info("wrote %d sequence(s) to %s", len(written), out_dir)


@app.command(name="init-schema")
def init_schema(
    manifest_path: Annotated[Path, typer.Argument(help="An existing manifest CSV.")],
    out_path: Annotated[
        Path | None,
        typer.Option("--out", help="Where to write (default: <manifest>.schema.toml)."),
    ] = None,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite an existing file.")
    ] = False,
) -> None:
    """Draft a schema from an existing CSV, for you to review and adjust."""
    out_path = out_path or manifest_path.with_suffix(".schema.toml")
    if out_path.exists() and not force:
        log.error("%s already exists (use --force to overwrite)", out_path)
        raise typer.Exit(code=1)
    try:
        rows = manifest.read_rows(manifest_path)
        text = manifest.infer_schema(rows, manifest_path.name)
    except (OSError, ValueError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from exc
    out_path.write_text(text, encoding="utf-8")
    log.info(
        "wrote %s: review the inferred kinds and values, then run validate", out_path
    )


@app.command(name="shot-check")
def shot_check_cmd(
    single: Annotated[
        list[Path] | None,
        typer.Option(
            "--single",
            help="Folder of one-shot clips (repeatable; every cut found there is false). "
            "Default: <data>/shot_tests/single and the raw clips folder.",
        ),
    ] = None,
    compare: Annotated[
        bool,
        typer.Option(
            "--compare/--no-compare",
            help="Also run with the cut check off (as before M7) and compare.",
        ),
    ] = True,
    details: Annotated[
        bool, typer.Option("--details", help="List every test with misses or drops.")
    ] = False,
) -> None:
    """Check shot detection on footage with known answers: real cuts must be found,
    and flashes, flicker or timelapses must not become cuts."""
    tests = shotcheck.load_tests(single)
    if not tests:
        log.error(
            "no test footage: run 'shotseek make-shot-tests', or pass --single FOLDER"
        )
        raise typer.Exit(code=1)
    result = shotcheck.run_check(
        tests, compare=compare, on_progress=lambda m: typer.echo(m, err=True)
    )
    for line in shotcheck.report_lines(result, details):
        typer.echo(line)
    if shotcheck.lost_cuts(result):
        raise typer.Exit(code=2)


@app.command(name="shots")
def shots_cmd(
    media_dir: Annotated[
        Path | None,
        typer.Option("--media", help="Clips folder (default: SHOTSEEK_RAW)."),
    ] = None,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold", help="AdaptiveDetector threshold (lower finds more cuts)."
        ),
    ] = 3.0,
    min_shot: Annotated[
        float, typer.Option("--min-shot", help="Shortest allowed shot, in seconds.")
    ] = 0.5,
    detect_fades: Annotated[
        bool,
        typer.Option(
            "--detect-fades",
            help="Also detect dips to black (false cuts in dark scenes).",
        ),
    ] = False,
    no_cut_check: Annotated[
        bool,
        typer.Option(
            "--no-cut-check",
            help="Keep every detected cut (skip the flash/flicker/timelapse check).",
        ),
    ] = False,
    save_keyframes: Annotated[
        bool,
        typer.Option(
            "--keyframes", help="Also save keyframes and thumbnails to <data>/cache."
        ),
    ] = False,
    keyframe_size: Annotated[
        int,
        typer.Option(
            "--keyframe-size",
            min=224,
            max=4096,
            help="Keyframe short edge in pixels (smaller saves disk; 224 is CLIP's input).",
        ),
    ] = keyframes.KEYFRAME_SHORT_SIDE,
    jpeg_quality: Annotated[
        int,
        typer.Option(
            "--jpeg-quality",
            min=50,
            max=100,
            help="Keyframe JPEG quality (lower saves disk).",
        ),
    ] = keyframes.KEYFRAME_QUALITY,
) -> None:
    """Detect the shots in every video (and optionally save keyframes)."""
    media_dir = media_dir or config.RAW_DIR
    videos = media.find_videos(media_dir)
    if not videos:
        log.warning("no videos found in %s", media_dir)
        return
    settings = shots.ShotSettings(
        adaptive_threshold=threshold,
        min_shot_s=min_shot,
        detect_fades=detect_fades,
        verify_cuts=not no_cut_check,
    )
    t0 = time.time()
    n_shots = n_keys = 0
    errors = []
    multi = []
    for path in videos:
        key = media.media_key(path, media_dir)
        try:
            found, fps = shots.detect_shots(path, settings)
        except shots.ShotError as exc:
            errors.append(str(exc))
            continue
        n_shots += len(found)
        cid = media.clip_id(path)
        starts = ", ".join(f"{s.start_s:g}" for s in found[1:8]) + (
            " ..." if len(found) > 8 else ""
        )
        note = f"cuts at {starts} s" if len(found) > 1 else ""
        if len(found) > 1:
            multi.append(key)
        if save_keyframes:
            keys = keyframes.extract_keyframes(
                path,
                found,
                fps,
                cid,
                config.KEYFRAMES_DIR,
                config.THUMBS_DIR,
                short_side=keyframe_size,
                jpeg_quality=jpeg_quality,
            )
            n_keys += len(keys)
            note = (note + f"  [{len(keys)} keyframes]").strip()
        typer.echo(f"  {key:<40} {cid}  {len(found):>3} shot(s)  {note}")
    for err in errors:
        typer.echo(f"  !! {err}")
    summary = f"\n{len(videos) - len(errors)} videos, {n_shots} shots, {len(multi)} with cuts, {time.time() - t0:.0f} s"
    if save_keyframes:
        summary += f"; {n_keys} keyframes in {config.KEYFRAMES_DIR}"
    typer.echo(summary)
    if errors:
        raise typer.Exit(code=1)


def _elapsed(seconds: float) -> str:
    return "<1 s" if seconds < 1 else f"{seconds:.0f} s"


@app.command(name="ingest")
def ingest_cmd(
    media_dir: Annotated[
        Path | None,
        typer.Option("--media", help="Clips folder (default: SHOTSEEK_RAW)."),
    ] = None,
    collection: Annotated[
        str | None,
        typer.Option(
            "--collection",
            help="Collection name. A registered collection uses its folder; otherwise "
            "the name for this set of clips (default: the folder name).",
        ),
    ] = None,
    threshold: Annotated[
        float,
        typer.Option(
            "--threshold", help="AdaptiveDetector threshold (lower finds more cuts)."
        ),
    ] = 3.0,
    min_shot: Annotated[
        float, typer.Option("--min-shot", help="Shortest allowed shot, in seconds.")
    ] = 0.5,
    detect_fades: Annotated[
        bool,
        typer.Option(
            "--detect-fades",
            help="Also detect dips to black (false cuts in dark scenes).",
        ),
    ] = False,
    no_cut_check: Annotated[
        bool,
        typer.Option(
            "--no-cut-check",
            help="Keep every detected cut (skip the flash/flicker/timelapse check).",
        ),
    ] = False,
    every: Annotated[
        float,
        typer.Option(
            "--keyframe-every", help="One keyframe per this many seconds of shot."
        ),
    ] = 10.0,
    keyframe_size: Annotated[
        int,
        typer.Option(
            "--keyframe-size",
            min=224,
            max=4096,
            help="Keyframe short edge in pixels (smaller saves disk; 224 is CLIP's input).",
        ),
    ] = keyframes.KEYFRAME_SHORT_SIDE,
    jpeg_quality: Annotated[
        int,
        typer.Option(
            "--jpeg-quality",
            min=50,
            max=100,
            help="Keyframe JPEG quality (lower saves disk).",
        ),
    ] = keyframes.KEYFRAME_QUALITY,
    force: Annotated[
        bool, typer.Option("--force", help="Re-process every clip.")
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Only list what would be processed and skipped (rules, permissions).",
        ),
    ] = False,
) -> None:
    """Probe, detect shots and save keyframes for a folder; write the shot tables. Incremental."""
    try:
        media_dir, name = _ingest_target(media_dir, collection)
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    if not media_dir.is_dir():
        log.error("clips folder not found: %s", media_dir)
        raise typer.Exit(code=1)
    out_dir = config.INGEST_DIR / name
    settings = ingest.IngestSettings(
        detection=shots.ShotSettings(
            adaptive_threshold=threshold,
            min_shot_s=min_shot,
            detect_fades=detect_fades,
            verify_cuts=not no_cut_check,
        ),
        keyframe_every_s=every,
        keyframe_short_side=keyframe_size,
        keyframe_quality=jpeg_quality,
    )

    include, exclude = library.rules_for(name)
    found = scan.scan(media_dir, include, exclude)
    _print_scan(found, name)
    if dry_run:
        typer.echo("\ndry run: nothing was processed")
        return
    keys = [media.media_key(p, media_dir) for p in found.videos]
    width = max((len(k) for k in keys), default=0)
    job: dict = {}  # filled by plan(): the clips to process and a time tracker

    def plan(todo: list[tuple[str, int]]) -> None:
        if not todo:
            return
        total = sum(size for _, size in todo)
        job["sizes"] = dict(todo)
        job["n"], job["i"] = len(todo), 0
        job["tracker"] = progress.Tracker("ingest_bytes_per_s", total)
        typer.echo(
            f"  {len(todo)} clip(s) to process ({_human(total)}): "
            f"{progress.estimate('ingest_bytes_per_s', total)}"
        )

    def show(status: str, key: str, detail: str) -> None:
        if status == "unchanged":
            return
        line = f"  {status:<9} {key:<{width}}  {detail}".rstrip()
        if key in job.get("sizes", {}) and status in (
            "new",
            "updated",
            "replaced",
            "error",
            "copying",
        ):
            job["i"] += 1
            job["tracker"].advance(job["sizes"][key])
            line += f"  [{job['i']}/{job['n']}, {job['tracker'].left()}]"
        typer.echo(line)

    t0 = time.time()
    with _locked(name):
        report = ingest.ingest(
            media_dir,
            out_dir,
            config.CACHE_DIR,
            settings,
            force=force,
            on_clip=show,
            videos=found.videos,
            excluded=found.excluded_keys,
            on_plan=plan,
        )
        if "tracker" in job:
            job["tracker"].finish()
        _save_ingest_options(
            out_dir,
            {
                "threshold": threshold,
                "min_shot": min_shot,
                "detect_fades": detect_fades,
                "every": every,
                "keyframe_size": keyframe_size,
                "jpeg_quality": jpeg_quality,
            },
        )
    for path in report.missing:
        typer.echo(f"  missing   {path}  (record kept; clip not found on disk)")
    if report.excluded:
        typer.echo(
            f"  {len(report.excluded)} clip(s) ingested before are now excluded by rules "
            "(records kept; left out of the tables)"
        )
    if report.copying:
        typer.echo(
            f"  {len(report.copying)} clip(s) still being copied: run 'shotseek sync' "
            "again when the copy is done (or use 'sync --watch')"
        )
    counts = ", ".join(f"{n} {s}" for s, n in sorted(report.counts.items()))
    typer.echo(
        f"\ncollection '{name}': {counts or 'no videos'} in {_elapsed(time.time() - t0)}"
    )
    typer.echo(f"tables: {out_dir}/clips.csv, shots.csv, keyframes.csv")
    if report.errors:
        raise typer.Exit(code=1)


INGEST_OPTIONS_FILE = "ingest_options.json"


def _save_ingest_options(out_dir: Path, options: dict) -> None:
    """Remember a collection's ingest options, so `sync` reuses them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{INGEST_OPTIONS_FILE}.tmp"
    tmp.write_text(json.dumps(options, indent=1), encoding="utf-8")
    os.replace(tmp, out_dir / INGEST_OPTIONS_FILE)


def _load_ingest_options(out_dir: Path) -> dict:
    """The options last used for a collection (empty: shotseek's defaults)."""
    allowed = {
        "threshold": float,
        "min_shot": float,
        "detect_fades": bool,
        "every": float,
        "keyframe_size": int,
        "jpeg_quality": int,
    }
    try:
        data = json.loads((out_dir / INGEST_OPTIONS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        k: v
        for k, v in data.items()
        if k in allowed
        and isinstance(v, allowed[k])
        and not (allowed[k] is not bool and isinstance(v, bool))
    }


@contextlib.contextmanager
def _locked(name: str):
    try:
        with locks.collection_lock(name):
            yield
    except locks.LockedError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None


def _print_scan(found: scan.ScanResult, name: str, folders: int = 15) -> None:
    """What a scan found: kept and excluded clips, by folder and rule; what was refused."""
    excluded = sum(found.excluded.values())
    typer.echo(
        f"'{name}': {len(found.videos)} clip(s) to use"
        + (f", {excluded} excluded by rules" if excluded else "")
        + f" in {found.root}"
    )
    items = found.grouped()
    if len(items) > 1:
        shown = ", ".join(f"{folder} {n}" for folder, n in items[:folders])
        more = f", ... and {len(items) - folders} more" if len(items) > folders else ""
        typer.echo(f"  by folder: {shown}{more}")
    for label, n in found.excluded.most_common():
        typer.echo(f"  excluded  {n:>5}  {label}")
    for problem in found.problems:
        typer.echo(f"  warning: {problem}")
    if found.unreadable:
        typer.echo(
            f"  {len(found.unreadable)} folder(s) could not be opened (skipped):"
        )
        for folder, reason in found.unreadable[:20]:
            typer.echo(f"    {folder}: {reason}")
        if len(found.unreadable) > 20:
            typer.echo(f"    ... and {len(found.unreadable) - 20} more")
        typer.echo(f"  {scan.permission_hint()}")


def _collection(name: str | None) -> str:
    try:
        return library.resolve(name)
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None


def _ingest_target(media_dir: Path | None, collection: str | None) -> tuple[Path, str]:
    """Folder and collection name for ingest, using the registry when it applies."""
    entries = library.load()
    if collection:
        library.check_folder_name(collection)
    if collection and collection in entries:
        registered = entries[collection].resolve()
        if media_dir and media_dir.resolve() != registered:
            raise library.LibraryError(
                f"collection {collection!r} is registered for {registered}, "
                f"not {media_dir.resolve()}"
            )
        return registered, collection
    if media_dir is None and collection is None:
        default = library.default_collection()
        if default in entries:
            return entries[default].resolve(), default
    folder = (media_dir or config.RAW_DIR).resolve()
    for name, path in entries.items():
        if path.resolve() == folder:
            if collection and collection != name:
                raise library.LibraryError(
                    f"{folder} is registered as {name!r}; use --collection {name}"
                )
            return folder, name
    return folder, collection or folder.name


_COLLECTION = typer.Option(
    "--collection",
    help="Collection to use. Default: $SHOTSEEK_COLLECTION or the settings file, else "
    "the only registered collection, else raw (data/raw).",
)
_MODEL = typer.Option(
    "--model",
    help=f"Model: {', '.join(embed.MODELS)}. Default: $SHOTSEEK_MODEL, else "
    f"{embed.DEFAULT_MODEL} (index) or the model the collection was indexed with (search).",
)
_WEIGHTS = typer.Option(
    "--weights", help="Use this .safetensors file instead of looking it up."
)
_CROP = typer.Option(
    "--crop",
    help=f"How keyframes are shown to the model: {', '.join(embed.CROPS)}.",
)
_NO_TEMPLATES = typer.Option(
    "--no-templates",
    help="Embed text as typed, without the caption-style prompt templates.",
)
_COMPACT = typer.Option(
    "--compact", help="float16 search matrix: half the disk and memory, a bit slower."
)


# Shared with the desktop app (see searching.py); the names stay for the commands here.
_open_db = searching.open_db


@app.command(name="index")
def index_cmd(
    collection: Annotated[str | None, _COLLECTION] = None,
    model: Annotated[str | None, _MODEL] = None,
    weights: Annotated[Path | None, _WEIGHTS] = None,
    batch: Annotated[
        int, typer.Option("--batch", min=1, max=512, help="Images per model call.")
    ] = 32,
    crop: Annotated[str | None, _CROP] = None,
    compact: Annotated[bool, _COMPACT] = False,
    quiet: Annotated[bool, typer.Option("--quiet", hidden=True)] = False,
) -> bool:
    """Embed a collection's keyframes and build its search index. Incremental."""
    collection = _collection(collection)
    with _locked(collection):
        t0 = time.time()
        model = model or config.MODEL or embed.DEFAULT_MODEL
        crop = crop or config.CROP or embed.DEFAULT_CROP
        try:
            spec = embed.get_spec(model)
            variant = embed.variant_name(model, crop)
            conn, index_dir = _open_db(collection)
            report = store.sync_tables(conn, config.INGEST_DIR / collection)
            store.register_model(conn, variant, spec.arch, spec.tag, spec.dim)
            todo = store.keyframes_without_vectors(conn, variant)
            changed = bool(todo or report.keyframes_added or report.keyframes_removed)
            if changed or not quiet:
                typer.echo(
                    f"collection '{collection}': {report.clips} clips; keyframes "
                    f"+{report.keyframes_added} -{report.keyframes_removed}; "
                    f"{len(todo)} to embed with {variant}"
                )
            if todo:
                kind = f"embed_per_s:{variant}"
                typer.echo(f"  embedding: {progress.estimate(kind, len(todo))}")
                embedder = embed.load_embedder(model, weights, crop=crop)
                tracker = progress.Tracker(kind, len(todo))
                done = 0
                for start in range(0, len(todo), batch):
                    part = todo[start : start + batch]
                    paths = [config.CACHE_DIR / r["keyframe"] for r in part]
                    vectors, ok = embedder.encode_images(paths)
                    store.add_vectors(
                        conn, variant, [part[i]["id"] for i in ok], vectors
                    )
                    done += len(ok)
                    tracker.advance(len(part))
                    typer.echo(
                        f"\r  embedded {done}/{len(todo)}, {tracker.left()}    ",
                        nl=False,
                    )
                tracker.finish()
                typer.echo(
                    f"\r  embedded {done}/{len(todo)} in {_elapsed(tracker.elapsed)}    "
                )
            index = store.open_index(
                conn, index_dir, variant, "float16" if compact else "float32"
            )
            loaded = {}

            def get_embedder():
                if "e" not in loaded:
                    loaded["e"] = (
                        embedder
                        if todo
                        else embed.load_embedder(model, weights, crop=crop)
                    )
                return loaded["e"]

            retagged, shots_tagged = _update_tags(conn, variant, get_embedder)
            if retagged:
                changed = True
                typer.echo(f"  tagged {shots_tagged} shots")
        except (store.StoreError, embed.EmbedError, tags.TagError) as exc:
            log.error("%s", exc)
            raise typer.Exit(code=1) from None
        if changed or not quiet:
            typer.echo(
                f"index ready: {index.size} vectors ({index.vectors.dtype}) "
                f"in {_elapsed(time.time() - t0)}; {index_dir}"
            )
        return changed


def _update_tags(conn, variant: str, embedder_factory) -> tuple[bool, int]:
    """Recompute a variant's shot tags if its vectors or the vocabulary changed.

    Returns (recomputed?, number of shots tagged). Needs the text side of the model
    for the vocabulary phrases; `embedder_factory` loads it only when needed.
    """
    vocab = tags.load_vocabulary(config.TAGS)
    state = f"{vocab.digest}:{store.model_info(conn, variant)['generation']}"
    if store.tags_state(conn, variant) == state:
        return False, 0
    phrases = tags.phrase_list(vocab)
    vectors = query.embed_texts(embedder_factory(), phrases)
    phrase_vectors = dict(zip(phrases, vectors, strict=True))
    rows = []
    for keyframe_vectors, keys in store.vectors_by_shot(conn, variant):
        rows += tags.tag_shots(vocab, phrase_vectors, keyframe_vectors, keys)
    store.write_tags(conn, variant, rows, state)
    return True, len({(r.clip_id, r.shot_index) for r in rows})


_ensure_caption_tags = searching.ensure_caption_tags
_tag_source = searching.tag_source
_caption_set = searching.caption_set
_fuse_with_captions = searching.fuse_with_captions
_search_model = searching.search_model
_is_liked = searching.is_liked


@app.command(name="search")
def search_cmd(
    text: Annotated[
        str,
        typer.Argument(
            help='What to look for, in plain words. "-word" or -"a phrase" excludes.'
        ),
    ] = "",
    collections: Annotated[
        list[str] | None,
        typer.Option(
            "--collection",
            help="Collection(s) to search (repeatable). Default: as for other commands.",
        ),
    ] = None,
    all_collections: Annotated[
        bool, typer.Option("--all", help="Search every indexed collection.")
    ] = False,
    model: Annotated[str | None, _MODEL] = None,
    weights: Annotated[Path | None, _WEIGHTS] = None,
    top: Annotated[
        int, typer.Option("--top", "-n", min=1, max=500, help="Shots to show.")
    ] = 10,
    exclude: Annotated[
        list[str] | None,
        typer.Option(
            "--not", help="Things that must not appear (comma-separated, repeatable)."
        ),
    ] = None,
    not_weight: Annotated[
        float,
        typer.Option(
            "--not-weight", min=0.0, max=2.0, help="How strongly exclusions count."
        ),
    ] = query.DEFAULT_NEGATIVE_WEIGHT,
    images: Annotated[
        list[Path] | None,
        typer.Option("--image", help="Find shots like this picture (repeatable)."),
    ] = None,
    likes: Annotated[
        list[str] | None,
        typer.Option(
            "--like", help="Find shots like a result: clip.mp4 or clip.mp4@SHOT."
        ),
    ] = None,
    tag_filter: Annotated[
        list[str] | None,
        typer.Option(
            "--tag", help="Only shots with this tag (repeatable: all must match)."
        ),
    ] = None,
    keep_example: Annotated[
        bool,
        typer.Option("--keep-example", help="Keep the --like examples in the results."),
    ] = False,
    with_captions: Annotated[
        bool,
        typer.Option(
            "--with-captions",
            help="Also search caption text (keywords) and merge both rankings (RRF).",
        ),
    ] = False,
    caption_set: Annotated[
        str | None,
        typer.Option(
            "--caption-set",
            help="Caption set for --with-captions (default: the only one).",
        ),
    ] = None,
    tag_source: Annotated[
        str | None,
        typer.Option(
            "--tag-source",
            help="Where --tag looks: 'clip' or a caption set name "
            "(default: the collection's only caption set, else clip).",
        ),
    ] = None,
    not_mode: Annotated[
        str, typer.Option("--not-mode", hidden=True)
    ] = query.DEFAULT_NEGATIVE_MODE,
    crop: Annotated[str | None, _CROP] = None,
    no_templates: Annotated[bool, _NO_TEMPLATES] = False,
    compact: Annotated[bool, _COMPACT] = False,
) -> None:
    """Find shots by description, example images and/or similar results."""
    if all_collections and collections:
        log.error("use --all or --collection, not both")
        raise typer.Exit(code=1)
    names = (
        library.indexed()
        if all_collections
        else [_collection(c) for c in dict.fromkeys(collections or [None])]
    )
    request = searching.SearchRequest(
        collections=names,
        text=text,
        exclude=exclude or [],
        images=images or [],
        likes=likes or [],
        tags=tag_filter or [],
        tag_source=tag_source,
        top=top,
        not_weight=not_weight,
        not_mode=not_mode,
        keep_example=keep_example,
        with_captions=with_captions,
        caption_set=caption_set,
        model=model,
        crop=crop,
        weights=weights,
        templates=not no_templates,
        compact=compact,
    )
    try:
        with searching.prepare(request, on_note=typer.echo) as plan:
            typer.echo(plan.summary)
            result = searching.execute(plan)
            if result.fused_sets:
                typer.echo(
                    f"captions: {', '.join(dict.fromkeys(result.fused_sets))} "
                    "(merged with CLIP by rank, RRF)"
                )
    except (
        store.StoreError,
        embed.EmbedError,
        tags.TagError,
        library.LibraryError,
    ) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    hits = result.hits
    if not hits:
        typer.echo("no results (empty collection, or no shot has all the tags)")
        return
    several = result.several
    label = {
        id(h): (f"{h['collection']}/" if several else "") + h["path"] for h in hits
    }
    width = max(len(v) for v in label.values())
    for rank, h in enumerate(hits, start=1):
        line = (
            f"{rank:>3}. {h['score']:.3f}  {label[id(h)]:<{width}}  "
            f"shot {h['shot_index']:<3} {h['start_tc']} - {h['end_tc']}"
        )
        if "clip_rank" in h:  # merged: show where each method placed it
            ranks = (
                f"CLIP #{h['clip_rank'] or '-'}, captions #{h['caption_rank'] or '-'}"
            )
            line = (
                line.replace(f"{h['score']:.3f}", f"{h['score']:.4f}", 1)
                + f"  [{ranks}]"
            )
        typer.echo(line)
    typer.echo(
        f"\n{len(hits)} shots from {result.keyframes_total} keyframes "
        f"in {result.elapsed_ms:.0f} ms"
    )


@app.command(name="evaluate")
def evaluate_cmd(
    collection: Annotated[str | None, _COLLECTION] = None,
    models: Annotated[
        list[str] | None,
        typer.Option(
            "--model", help="Model(s) to evaluate (repeatable). Default: all."
        ),
    ] = None,
    crops: Annotated[
        list[str] | None,
        typer.Option("--crop", help="Crop method(s) to evaluate (repeatable)."),
    ] = None,
    manifest_path: Annotated[
        Path | None, typer.Option("--manifest", help="CSV with queries and files.")
    ] = None,
    query_column: Annotated[
        str, typer.Option("--query-column", help="Column holding the query text.")
    ] = "description",
    file_column: Annotated[
        str, typer.Option("--file-column", help="Column naming the right clip.")
    ] = "filename",
    no_templates: Annotated[bool, _NO_TEMPLATES] = False,
    exclusions: Annotated[
        bool,
        typer.Option(
            "--exclusions",
            help='Score "A, not B" queries built from a tags column (mAP).',
        ),
    ] = False,
    tag_check: Annotated[
        bool,
        typer.Option("--tags", help="Compare auto-tags with the manifest's columns."),
    ] = False,
    tags_column: Annotated[
        str,
        typer.Option(
            "--tags-column", help="Column with tags (used by --exclusions and --tags)."
        ),
    ] = "subjects",
    tags_separator: Annotated[
        str, typer.Option("--tags-separator", help="Separator inside the tags column.")
    ] = ";",
    misses: Annotated[
        bool, typer.Option("--misses", help="List queries not ranked first.")
    ] = False,
    holdout: Annotated[
        Path | None,
        typer.Option(
            "--holdout",
            help="CSV of queries with their relevant clips (columns: query, relevant): "
            "compare CLIP, captions and both merged.",
        ),
    ] = None,
    caption_set: Annotated[
        str | None,
        typer.Option(
            "--caption-set", help="Caption set for --holdout (default: the only one)."
        ),
    ] = None,
) -> None:
    """Measure how well descriptions find their clips (Recall@K, MRR) per variant."""
    collection = _collection(collection)
    try:
        if not (config.INDEX_DIR / collection / store.DB_NAME).is_file():
            raise store.StoreError(
                f"no index for collection '{collection}'; run 'shotseek index' first"
            )
        conn, index_dir = _open_db(collection)
        known = {r[0] for r in conn.execute("SELECT path FROM clips")}
        if holdout:
            _evaluate_holdout(
                conn,
                index_dir,
                collection,
                models[0] if models else None,
                crops[0] if crops else None,
                holdout,
                caption_set,
                known,
                not no_templates,
            )
            return
        if tag_check:
            _evaluate_tags(
                conn,
                models,
                crops,
                manifest_path or config.MANIFEST,
                file_column,
                tags_column,
                tags_separator,
            )
            return
        if exclusions:
            _evaluate_exclusions(
                conn,
                index_dir,
                collection,
                models,
                crops,
                known,
                manifest_path or config.MANIFEST,
                file_column,
                tags_column,
                tags_separator,
                not no_templates,
            )
            return
        queries = evaluate.load_queries(
            manifest_path or config.MANIFEST, query_column, file_column
        )
        usable = [q for q in queries if q[1] in known]
        if len(usable) < len(queries):
            typer.echo(
                f"{len(queries) - len(usable)} queries skipped: clip not in "
                f"collection '{collection}'"
            )
        if not usable:
            raise store.StoreError("no usable queries")
        variants = [
            v
            for v in store.indexed_models(conn)
            if (not models or embed.split_variant(v)[0] in models)
            and (not crops or embed.split_variant(v)[1] in crops)
        ]
        if not variants:
            raise store.StoreError("no indexed variant matches --model/--crop")
        results = []
        for model in sorted({embed.split_variant(v)[0] for v in variants}):
            embedder = embed.load_embedder(model)
            vectors = query.embed_texts(
                embedder, [q[0] for q in usable], templates=not no_templates
            )
            for variant in sorted(v for v in variants if v.startswith(model)):
                if embed.split_variant(variant)[0] != model:
                    continue
                index = store.open_index(conn, index_dir, variant)
                results.append(evaluate.evaluate(conn, index, variant, usable, vectors))
    except (store.StoreError, embed.EmbedError, ValueError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None

    width = max(len(r.variant) for r in results)
    header = "".join(f"  R@{k:<4}" for k in evaluate.RECALL_AT)
    typer.echo(f"\n{'variant':<{width}}  queries{header}  MRR")
    for r in results:
        recalls = "".join(f"  {r.recall(k):<6.2f}" for k in evaluate.RECALL_AT)
        typer.echo(f"{r.variant:<{width}}  {len(r.ranks):>7}{recalls}  {r.mrr:.3f}")
    if misses:
        for r in results:
            typer.echo(f"\n{r.variant}: queries not ranked first")
            for text, target, rank, top in zip(
                r.queries, r.targets, r.ranks, r.top_hits, strict=True
            ):
                if rank != 1:
                    shown = text if len(text) <= 60 else text[:57] + "..."
                    typer.echo(f"  rank {rank or '-':>3}  {target}  (first: {top})")
                    typer.echo(f'            "{shown}"')


def _evaluate_exclusions(
    conn,
    index_dir,
    collection,
    models,
    crops,
    known,
    manifest_path,
    file_column,
    tags_column,
    separator,
    templates,
):
    """Compare exclusion rules on "A, not B" queries built from manifest tags."""
    tags = evaluate.load_tags(manifest_path, file_column, tags_column, separator)
    tags = {p: t for p, t in tags.items() if p in known}
    queries = evaluate.exclusion_queries(tags)
    if not queries:
        raise store.StoreError(f"no 'A, not B' pairs in column '{tags_column}'")
    variants = [
        v
        for v in store.indexed_models(conn)
        if (not models or embed.split_variant(v)[0] in models)
        and (not crops or embed.split_variant(v)[1] in crops)
    ]
    words = sorted({q.include for q in queries} | {q.exclude for q in queries})
    typer.echo(
        f"{len(queries)} 'A, not B' queries from {len(words)} tags "
        f"({len(tags)} clips in '{collection}')"
    )
    for model in sorted({embed.split_variant(v)[0] for v in variants}):
        embedder = embed.load_embedder(model)
        vectors = dict(
            zip(words, query.embed_texts(embedder, words, templates), strict=True)
        )
        for variant in sorted(
            v for v in variants if embed.split_variant(v)[0] == model
        ):
            index = store.open_index(conn, index_dir, variant)
            results = evaluate.evaluate_exclusions(conn, index, queries, vectors)
            typer.echo(f"\n{variant}")
            typer.echo(
                f"  {'rule':<8} {'weight':>6}  {'mAP':>6}  "
                f"{'B in top-' + str(evaluate.LEAK_AT):>10}"
            )
            for r in results:
                typer.echo(
                    f"  {r.rule:<8} {r.weight:>6.1f}  {r.mean_ap:>6.3f}  "
                    f"{r.mean_leak:>10.0%}"
                )


def _evaluate_tags(conn, models, crops, manifest_path, file_column, tags_column, sep):
    """Auto-tags vs manifest labels, per indexed variant."""
    vocab = tags.load_vocabulary(config.TAGS)
    rows = manifest.read_rows(manifest_path)
    variants = [
        v
        for v in store.indexed_models(conn)
        if (not models or embed.split_variant(v)[0] in models)
        and (not crops or embed.split_variant(v)[1] in crops)
    ]
    untagged = [v for v in variants if not store.shot_tag_rows(conn, v)]
    for variant in variants:
        tag_rows = store.shot_tag_rows(conn, variant)
        if not tag_rows:
            continue
        predicted = evaluate.clip_tags(tag_rows, vocab)
        _print_tag_report(
            variant, predicted, rows, vocab, file_column, tags_column, sep
        )
        _print_sweep(tag_rows, rows, vocab, file_column, tags_column, sep)
    for cset in store.caption_sets(conn):
        predicted = captions.clip_predictions(store.caption_rows(conn, cset["name"]))
        for clip in predicted.values():  # content labels go to every independent group
            for g in vocab.groups:
                if not g.exclusive:
                    clip[g.name] = clip["content"]
        _print_tag_report(
            f"captions: {cset['name']} (keyframes vote; no probabilities, so no sweep)",
            predicted,
            rows,
            vocab,
            file_column,
            tags_column,
            sep,
        )
    if untagged:
        typer.echo(
            "\nnot tagged, so not evaluated: "
            f"{', '.join(embed.describe_variant(v) for v in untagged)} "
            "(index that model and crop to include it)"
        )


def _print_tag_report(title, predicted, rows, vocab, file_column, tags_column, sep):
    exclusive, labels = evaluate.tag_reports(
        predicted, rows, vocab, file_column, tags_column, sep
    )
    typer.echo(f"\n{title}")
    typer.echo(
        f"  {'group':<10} {'clips':>5} {'tagged':>7} {'accuracy':>9}  "
        "other values (e.g. na): left untagged"
    )
    for r in exclusive:
        other = f"{r.other_abstained}/{r.other}" if r.other else "-"
        typer.echo(
            f"  {r.group:<10} {r.labelled:>5} {r.coverage:>7.0%} "
            f"{r.accuracy:>9.0%}  {other}"
        )
    if labels:
        typer.echo(
            f"  {'label':<10} {'precision':>9} {'recall':>7} {'F1':>5}  "
            f"(vs '{tags_column}')"
        )
        for r in sorted(labels, key=lambda r: -r.f1):
            typer.echo(
                f"  {r.label:<10} {r.precision:>9.2f} {r.recall:>7.2f} {r.f1:>5.2f}"
            )
        macro = sum(r.f1 for r in labels) / len(labels)
        typer.echo(f"  {'mean F1':<10} {'':>9} {'':>7} {macro:>5.2f}")


def _print_sweep(tag_rows, rows, vocab, file_column, tags_column, sep):
    """Other cut-offs from the same stored probabilities (no re-index needed)."""
    exclusive, independent = evaluate.sweep_tags(
        tag_rows, rows, vocab, file_column, tags_column, sep
    )
    current = {g.name: g for g in vocab.groups}
    typer.echo("  min_confidence sweep: tagged / accuracy  (* = current setting)")
    for name, points in exclusive.items():
        cells = [
            f"{v:.1f}{'*' if abs(v - current[name].min_confidence) < 1e-9 else ' '}"
            f" {cov:>4.0%}/{acc:<4.0%}"
            for v, cov, acc in points
        ]
        typer.echo(f"  {name:<10} " + "  ".join(cells))
    for name, points in independent.items():
        typer.echo(f"  {name} threshold sweep: F1 per label (* = current setting)")
        labels = sorted(points[0][1])
        head = "".join(
            f"{v:>6.1f}{'*' if abs(v - current[name].threshold) < 1e-9 else ' '}"
            for v, _, _ in points
        )
        typer.echo(f"  {'':<10}{head}")
        for label in labels:
            typer.echo(
                f"  {label:<10}" + "".join(f"{f1[label]:>6.2f} " for _, f1, _ in points)
            )
        typer.echo(f"  {'mean F1':<10}" + "".join(f"{m:>6.2f} " for _, _, m in points))


@app.command(name="tags")
def tags_cmd(
    collection: Annotated[str | None, _COLLECTION] = None,
    model: Annotated[str | None, _MODEL] = None,
    crop: Annotated[str | None, _CROP] = None,
    init: Annotated[
        bool,
        typer.Option(
            "--init", help="Write the default vocabulary to edit (SHOTSEEK_TAGS)."
        ),
    ] = False,
    force: Annotated[
        bool, typer.Option("--force", help="Overwrite with --init.")
    ] = False,
) -> None:
    """Show each shot's auto-tags, or write an editable tag vocabulary (--init)."""
    collection = _collection(collection)
    if init:
        path = config.TAGS
        if path.exists() and not force:
            log.error("%s exists; use --force to overwrite", path)
            raise typer.Exit(code=1)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(tags.DEFAULT_VOCABULARY, encoding="utf-8")
        typer.echo(f"wrote {path}; edit it, then run 'shotseek index' to re-tag")
        return
    try:
        if not (config.INDEX_DIR / collection / store.DB_NAME).is_file():
            raise store.StoreError(f"no index for '{collection}'; run 'shotseek index'")
        conn, _ = _open_db(collection)
        variant = _search_model(conn, collection, model, crop)
        rows = store.shot_tag_rows(conn, variant)
        if not rows:
            raise store.StoreError("no tags yet; run 'shotseek index'")
    except (store.StoreError, embed.EmbedError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    shots: dict[tuple[str, int], list[str]] = {}
    for r in rows:
        key = (r["path"], r["shot_index"])
        shots.setdefault(key, [])
        if r["assigned"]:
            shots[key].append(f"{r['label']} {r['prob']:.2f}")
    width = max(len(p) for p, _ in shots)
    typer.echo(f"{variant}: tags per shot (probability)")
    for (path, shot), assigned in shots.items():
        typer.echo(f"  {path:<{width}}  shot {shot:<3} {', '.join(assigned) or '-'}")


# --- captions: exchanged as files with any external captioning tool -----------------------

captions_app = typer.Typer(
    help="Captions from any vision-language model, exchanged as files.",
    no_args_is_help=True,
)
app.add_typer(captions_app, name="captions")


def _synced_db(collection: str):
    """Open the collection's database, brought up to date with its ingest tables."""
    conn, _ = _open_db(collection)
    store.sync_tables(conn, config.INGEST_DIR / collection)
    return conn


@captions_app.command(name="export")
def captions_export(
    out: Annotated[
        Path | None,
        typer.Argument(
            help="Folder to write (default: data/caption_jobs/<collection>)."
        ),
    ] = None,
    collection: Annotated[str | None, _COLLECTION] = None,
    missing_only: Annotated[
        bool,
        typer.Option(
            "--missing-only", help="Only keyframes without a caption in --name."
        ),
    ] = False,
    name: Annotated[
        str | None, typer.Option("--name", help="Caption set (for --missing-only).")
    ] = None,
) -> None:
    """Write the keyframes to caption, with the prompt, schema and instructions."""
    collection = _collection(collection)
    try:
        if missing_only and not name:
            raise captions.CaptionError(
                "--missing-only needs --name (which caption set?)"
            )
        conn = _synced_db(collection)
        skip = (
            store.captioned_ids(conn, captions.check_name(name))
            if missing_only
            else set()
        )
        rows = store.keyframe_jobs(conn)
    except (store.StoreError, captions.CaptionError) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    jobs = [
        {
            "key": captions.job_key(r["clip_id"], r["shot_index"], r["k"], r["frame"]),
            "image": str((config.CACHE_DIR / r["keyframe"]).resolve()),
            "clip": r["path"],
            "shot": r["shot_index"],
            "orientation": r["orientation"],
        }
        for r in rows
        if r["id"] not in skip
    ]
    folder = out or config.DATA_DIR / "caption_jobs" / collection
    captions.write_jobs(folder, jobs, collection)
    what = f"{len(jobs)} keyframes" + (
        f" without a '{name}' caption" if missing_only else ""
    )
    typer.echo(f"wrote {what} to {folder}")
    typer.echo(
        "  jobs.jsonl, prompt.txt, schema.json, README.txt (read README.txt first),\n"
        f"  export.json (notes that these are from '{collection}')"
    )


def _collections_with_clips(clip_ids: set[str], skip: str) -> list[str]:
    """Indexed collections holding any of these clips, most matches first.

    Opened read-only and immutable: nothing is created, locked or upgraded beside
    another collection's index.
    """
    if not clip_ids:
        return []
    wanted = sorted(clip_ids)[:500]
    found = []
    for db in sorted(config.INDEX_DIR.glob(f"*/{store.DB_NAME}")):
        name = db.parent.name
        if name == skip:
            continue
        try:
            # immutable: no lock or -shm/-wal files are made beside it; at worst a
            # clip added this very moment is missed, and this is only a hint
            conn = sqlite3.connect(
                f"{db.resolve().as_uri()}?mode=ro&immutable=1", uri=True
            )
            try:
                marks = ",".join("?" * len(wanted))
                (n,) = conn.execute(
                    f"SELECT COUNT(*) FROM clips WHERE clip_id IN ({marks})", wanted
                ).fetchone()
            finally:
                conn.close()
        except sqlite3.Error:
            continue
        if n:
            found.append((n, name))
    return [name for _, name in sorted(found, key=lambda t: (-t[0], t[1]))]


@captions_app.command(name="import")
def captions_import(
    results: Annotated[Path, typer.Argument(help="Results file (JSON Lines).")],
    name: Annotated[
        str | None,
        typer.Option("--name", help="Name for this caption set, e.g. qwen3.5-4b."),
    ] = None,
    collection: Annotated[str | None, _COLLECTION] = None,
    note: Annotated[
        str,
        typer.Option("--note", help="Optional description, e.g. model and settings."),
    ] = "",
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Check the file only; store nothing.")
    ] = False,
) -> None:
    """Check a results file line by line and store the valid captions."""
    collection = _collection(collection)
    try:
        if not name:
            raise captions.CaptionError(
                "--name is required: name this caption set, e.g. "
                f"--name {captions.suggest_name(results.name)}"
            )
        captions.check_name(name)
        note = captions.clean_text(note, 200, "note") if note.strip() else ""
        conn = _synced_db(collection)
        ids = {
            captions.job_key(r["clip_id"], r["shot_index"], r["k"], r["frame"]): r["id"]
            for r in store.keyframe_jobs(conn)
        }
        report = captions.read_results(results, set(ids))
        rejects_file = captions.write_rejects(results, report.rejects)
        if report.accepted and not dry_run:
            store.write_captions(
                conn,
                name,
                note,
                captions.prompt_digest(),
                results.name,
                {ids[k]: a for k, a in report.accepted.items()},
            )
            _ensure_caption_tags(conn, name)
    except (store.StoreError, captions.CaptionError, captions.InvalidLine) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    verb = "valid (dry run, nothing stored)" if dry_run else f"imported into '{name}'"
    typer.echo(f"{len(report.accepted)} {verb}, {len(report.rejects)} rejected")
    if report.ignored_fields:
        typer.echo(
            f"  ignored extra fields: {', '.join(sorted(report.ignored_fields))}"
        )
    if not report.accepted and report.unknown_keys:
        owners = _collections_with_clips(
            captions.clip_ids_of(report.unknown_keys), skip=collection
        )
        if owners:
            best = owners[0]
            typer.echo(
                f"  these keyframes belong to '{best}', not '{collection}': "
                f"try --collection {best}"
            )
    if rejects_file:
        typer.echo(f"  rejected lines and reasons: {rejects_file}")
        for r in report.rejects[:5]:
            typer.echo(f"    line {r['line']}: {r['reason']}")
        if len(report.rejects) > 5:
            typer.echo(f"    ... and {len(report.rejects) - 5} more")
    missing = len(ids) - len(store.captioned_ids(conn, name)) if not dry_run else None
    if missing:
        typer.echo(
            f"  {missing} keyframe{'s' if missing != 1 else ''} still without a '{name}' "
            "caption; to redo them: "
            f"shotseek captions export --missing-only --name {name} --collection {collection}"
        )


@captions_app.command(name="list")
def captions_list(collection: Annotated[str | None, _COLLECTION] = None) -> None:
    """Show the caption sets stored for a collection."""
    collection = _collection(collection)
    try:
        conn = _synced_db(collection)
        sets = store.caption_sets(conn)
        total = len(store.keyframe_jobs(conn))
    except store.StoreError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    if not sets:
        typer.echo("no caption sets yet (see 'shotseek captions export --help')")
        return
    for s in sets:
        kb = s["text_bytes"] / 1024
        typer.echo(
            f"{s['name']}: {s['keyframes']}/{total} keyframes, {kb:.0f} KB of text, "
            f"prompt {s['prompt_digest']}, from {s['source']} at {s['imported_at']}"
        )
        if s["note"]:
            typer.echo(f"  note: {s['note']}")


@captions_app.command(name="drop")
def captions_drop(
    name: Annotated[str, typer.Argument(help="Caption set to delete.")],
    collection: Annotated[str | None, _COLLECTION] = None,
    yes: Annotated[
        bool, typer.Option("--yes", help="Do not ask for confirmation.")
    ] = False,
) -> None:
    """Delete a caption set and give its space back to the disk."""
    collection = _collection(collection)
    if not yes and not typer.confirm(
        f"Delete caption set '{name}' from '{collection}'?"
    ):
        raise typer.Exit(code=1)
    try:
        conn, _ = _open_db(collection)
        count = store.drop_captions(conn, name)
    except store.StoreError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    typer.echo(f"deleted '{name}' ({count} captions); database compacted")


def _evaluate_holdout(
    conn, index_dir, collection, model, crop, path, caption_set, known, templates
):
    """CLIP only vs captions only vs both merged, on hand-made queries (mAP, Recall@5)."""
    rows = manifest.read_rows(path)
    if not rows or "query" not in rows[0] or "relevant" not in rows[0]:
        raise store.StoreError(f"{path}: needs columns 'query' and 'relevant'")
    queries = []
    for r in rows:
        relevant = {x.strip() for x in (r["relevant"] or "").split(";") if x.strip()}
        unknown = relevant - known
        if unknown:
            typer.echo(f"warning: not in '{collection}': {', '.join(sorted(unknown))}")
        queries.append((r["query"].strip(), relevant & known))
    name = _caption_set(conn, caption_set)
    variant = _search_model(conn, collection, model, crop)
    mname, mcrop = embed.split_variant(variant)
    embedder = embed.load_embedder(mname, None, crop=mcrop)
    index = store.open_index(conn, index_dir, variant)
    vectors = query.embed_texts(embedder, [q for q, _ in queries], templates)
    docs = store.caption_docs(conn, name)
    paths = {r[0]: r[1] for r in conn.execute("SELECT clip_id, path FROM clips")}
    total = store.shot_count(conn)

    def clips_in_order(keys):
        seen = []
        for clip_id, _ in keys:
            p = paths[clip_id]
            if p not in seen:
                seen.append(p)
        return seen

    results = []
    for (text, relevant), vec in zip(queries, vectors, strict=True):
        hits = store.search(conn, index, vec, top_shots=total)
        clip_keys = [(h["clip_id"], h["shot_index"]) for h in hits]
        cap = captions.rank_shots(docs, text)
        cap_keys = [k for k, _ in cap]
        fused_keys = [k for k, _ in captions.fuse(clip_keys, cap_keys)]
        ranked = {
            "CLIP": clips_in_order(clip_keys),
            "captions": clips_in_order(cap_keys),
            "merged": clips_in_order(fused_keys),
        }
        results.append(
            {
                "query": text,
                "relevant": relevant,
                "ranked": ranked,
                "top_clip": hits[0]["score"] if hits else 0.0,
                "top_caption": cap[0][1] if cap else 0.0,
            }
        )

    modes = ["CLIP", "captions", "merged"]
    scored = [r for r in results if r["relevant"]]
    typer.echo(f"\n{variant} vs captions '{name}': {len(scored)} queries with answers")
    typer.echo(f"  {'query':<40} {'AP: CLIP':>9} {'captions':>9} {'merged':>8}")
    sums = {m: [0.0, 0.0] for m in modes}
    for r in scored:
        aps = []
        for m in modes:
            ap = evaluate.average_precision(r["ranked"][m], r["relevant"])
            top5 = set(r["ranked"][m][:5])
            sums[m][0] += ap
            sums[m][1] += len(top5 & r["relevant"]) / len(r["relevant"])
            aps.append(ap)
        typer.echo(
            f"  {r['query'][:40]:<40} {aps[0]:>9.2f} {aps[1]:>9.2f} {aps[2]:>8.2f}"
        )
    if scored:
        n = len(scored)
        typer.echo(
            f"  {'mAP':<40} "
            + " ".join(
                f"{sums[m][0] / n:>{w}.3f}"
                for m, w in zip(modes, (9, 9, 8), strict=True)
            )
        )
        typer.echo(
            f"  {'Recall@5':<40} "
            + " ".join(
                f"{sums[m][1] / n:>{w}.2f}"
                for m, w in zip(modes, (9, 9, 8), strict=True)
            )
        )
        gain = (sums["merged"][0] - sums["CLIP"][0]) / n
        typer.echo(
            f"  merged - CLIP mAP: {gain:+.3f} (rule: +0.05 or more to make merging the default)"
        )
    empty = [r for r in results if not r["relevant"]]
    if empty:
        typer.echo("\n  queries with no right answer: the best scores they still got")
        typer.echo(f"  {'query':<40} {'CLIP':>9} {'captions':>9}  top clip (CLIP)")
        for r in empty:
            top = r["ranked"]["CLIP"][0] if r["ranked"]["CLIP"] else "-"
            typer.echo(
                f"  {r['query'][:40]:<40} {r['top_clip']:>9.3f} {r['top_caption']:>9.2f}  {top}"
            )
        typer.echo(
            "  (captions: BM25 score, 0 = no caption shares a word with the query)"
        )


# --- settings ----------------------------------------------------------------------------


def _shown(value) -> str:
    if value in ("", None):
        return "(auto)"
    if isinstance(value, tuple):
        return ", ".join(value)
    return str(value)


def _setting_problems() -> list[str]:
    """Values that parse but are not valid choices."""
    problems = []
    checks = (
        ("search.model", embed.MODELS),
        ("search.crop", embed.CROPS),
        ("compute.device", config.VALID_DEVICES),
    )
    for key, choices in checks:
        value, source = config.SOURCES[key]
        if value and value not in choices:
            problems.append(
                f"{key} = {value!r} (from {source}) is not one of: {', '.join(choices)}"
            )
    return problems


@app.command(name="config")
def config_cmd(
    init: Annotated[
        bool, typer.Option("--init", help="Write a commented settings file template.")
    ] = False,
) -> None:
    """Show every setting, its value and where it came from."""
    path = config.CONFIG_FILE
    if init:
        if path.exists():
            log.error("%s already exists; edit it, or delete it to start over", path)
            raise typer.Exit(code=1)
        path.write_text(config.TEMPLATE, encoding="utf-8")
        typer.echo(
            f"wrote {path}: every line is commented out; uncomment what you need"
        )
        typer.echo(f"to remove it: rm {shlex.quote(str(path))}")
        return
    state = (
        "found" if path.is_file() else "not found; 'shotseek config --init' makes one"
    )
    typer.echo(f"settings file: {path} ({state})")
    typer.echo(
        "precedence: command-line option > environment variable > settings file > default\n"
    )
    rows = [(s.key, *config.SOURCES[s.key]) for s in config.SETTINGS]
    rows.append(("HF_HOME", *config.SOURCES["HF_HOME"]))
    width = max(len(r[0]) for r in rows)
    swidth = max(len(r[2]) for r in rows)
    for key, value, source in rows:
        typer.echo(f"  {key:<{width}}  {source:<{swidth}}  {_shown(value)}")
    typer.echo(
        "\n(auto): decided per collection, e.g. the only model it is indexed with"
    )
    problems = [*config.PROBLEMS, *_setting_problems()]
    for warning in config.WARNINGS:
        typer.echo(f"warning: {warning}")
    for problem in problems:
        typer.echo(f"problem: {problem}")
    if problems:
        raise typer.Exit(code=1)


# --- collections ---------------------------------------------------------------------------

collections_app = typer.Typer(
    help="Name folders of clips once, then use the names everywhere (registry in data/).",
    no_args_is_help=True,
)
app.add_typer(collections_app, name="collections")


@collections_app.command(name="add")
def collections_add(
    name: Annotated[str, typer.Argument(help="Short name, e.g. stock or projectx.")],
    folder: Annotated[Path, typer.Argument(help="Folder of clips (read only).")],
) -> None:
    """Register a folder of clips under a name. Nothing is read or copied yet."""
    try:
        stored = library.add(name, folder)
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    typer.echo(f"registered {name!r} -> {stored}")
    _print_scan(scan.scan(stored), name)
    typer.echo(
        f"leave folders out: shotseek collections exclude {name} PATTERN "
        "(e.g. '**/proxies/**')"
    )
    typer.echo(
        f"next: shotseek ingest --collection {name} && shotseek index --collection {name}"
    )
    typer.echo(f"to undo: shotseek collections remove {name}")


@collections_app.command(name="list")
def collections_list() -> None:
    """Registered and indexed collections, with their size and models."""
    try:
        entries = library.load()
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    names = sorted(set(entries) | set(library.indexed()))
    if not names:
        typer.echo("no collections yet: shotseek collections add NAME FOLDER")
        return
    default = library.default_collection()
    rows = []
    for name in names:
        clips = shots_n = "-"
        models = "not indexed"
        if (config.INDEX_DIR / name / store.DB_NAME).is_file():
            conn, _ = _open_db(name)
            clips = str(conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0])
            shots_n = str(store.shot_count(conn))
            models = ", ".join(store.indexed_models(conn)) or "no vectors yet"
            conn.close()
        if name in entries:
            folder = str(entries[name])
            if not entries[name].is_dir():
                folder += "  (FOLDER NOT FOUND)"
        else:
            folder = "(not registered)"
        mark = "*" if name == default else " "
        rows.append((mark + name, clips, shots_n, models, folder))
    widths = [
        max(len(r[i]) for r in [(" name", "clips", "shots", "models", ""), *rows])
        for i in range(4)
    ]
    head = (" name", "clips", "shots", "models", "folder")
    for r in [head, *rows]:
        typer.echo(
            f"{r[0]:<{widths[0]}}  {r[1]:>{widths[1]}}  {r[2]:>{widths[2]}}  "
            f"{r[3]:<{widths[3]}}  {r[4]}"
        )
    typer.echo("\n* default collection (used when --collection is not given)")


def _change_rules(name: str, kind: str, patterns: list[str], drop: bool) -> None:
    try:
        entry = library.change_rules(name, kind, patterns, drop=drop)
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    _show_rules(name, entry)


def _show_rules(name: str, entry: library.Entry) -> None:
    typer.echo(f"include: {', '.join(entry.include) or '(everything)'}")
    typer.echo(f"exclude: {', '.join(entry.exclude) or '(nothing)'}")
    ignore = entry.path / scan.IGNORE_FILE
    if ignore.is_file():
        typer.echo(f"also read: {ignore} (your file; shotseek never edits it)")
    _print_scan(scan.scan(entry.path, entry.include, entry.exclude), name)


_PATTERNS = typer.Argument(
    help="Folder or file patterns relative to the collection folder, e.g. "
    "'**/proxies/**', '*_proxy.*', 'SEQ010/sh040/old_plates'. Quote them in the shell."
)
_DROP = typer.Option("--remove", help="Remove these patterns instead of adding them.")


@collections_app.command(name="exclude")
def collections_exclude(
    name: Annotated[str, typer.Argument(help="Registered collection.")],
    patterns: Annotated[list[str], _PATTERNS],
    remove: Annotated[bool, _DROP] = False,
) -> None:
    """Leave matching folders or files out of a collection (or --remove a rule)."""
    _change_rules(name, "exclude", patterns, remove)


@collections_app.command(name="include")
def collections_include(
    name: Annotated[str, typer.Argument(help="Registered collection.")],
    patterns: Annotated[list[str], _PATTERNS],
    remove: Annotated[bool, _DROP] = False,
) -> None:
    """Use only matching folders or files of a collection (or --remove a rule)."""
    _change_rules(name, "include", patterns, remove)


@collections_app.command(name="rules")
def collections_rules(
    name: Annotated[str, typer.Argument(help="Registered collection.")],
) -> None:
    """Show a collection's rules and what they keep and leave out."""
    try:
        entry = library.load_entries().get(name)
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    if entry is None:
        log.error("no registered collection %r", name)
        raise typer.Exit(code=1)
    _show_rules(name, entry)


@collections_app.command(name="remove")
def collections_remove(
    name: Annotated[str, typer.Argument(help="Registered collection to forget.")],
) -> None:
    """Forget a collection's name. Clips and cached data are not deleted."""
    try:
        folder = library.remove(name)
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    typer.echo(
        f"removed {name!r} from the registry; {folder} and its files were not touched"
    )
    leftovers = [
        p for p in (config.INGEST_DIR / name, config.INDEX_DIR / name) if p.exists()
    ]
    if leftovers:
        typer.echo("its cached data is kept (searchable as before, re-add to reuse):")
        for p in leftovers:
            typer.echo(f"  {p}")


# --- sync ------------------------------------------------------------------------------------


def _sync_names(collections: list[str] | None, all_collections: bool) -> list[str]:
    if all_collections and collections:
        raise library.LibraryError("use --all or --collection, not both")
    if all_collections:
        names = sorted(library.load())
        if not names:
            raise library.LibraryError(
                "no registered collections; add one: shotseek collections add NAME FOLDER"
            )
        return names
    return [library.resolve(c) for c in dict.fromkeys(collections or [None])]


def _sync_one(name: str, add: str | None = None) -> bool:
    """Ingest then index one collection, keeping every model it is indexed with.

    add: a model variant (e.g. "clip-l14+multicrop") to index with as well, if the
    collection doesn't have it yet; for a first index, the one to use.
    """
    out_dir = config.INGEST_DIR / name
    if name not in library.load() and name != config.RAW_DIR.name:
        log.error(
            "'%s' is not registered, so its folder is unknown: "
            "shotseek collections add %s FOLDER",
            name,
            name,
        )
        return False
    try:
        with _locked(name):
            ingest_cmd(collection=name, **_load_ingest_options(out_dir))
            db = config.INDEX_DIR / name / store.DB_NAME
            variants, compact = [], {}
            if db.is_file():
                conn, index_dir = _open_db(name)
                variants = store.indexed_models(conn)
                compact = {v: any(index_dir.glob(f"{v}.g*.f16.npy")) for v in variants}
                conn.close()
            if add is not None and add not in variants:
                variants = [*variants, add]
                compact[add] = False
            if not variants:  # first time: the default model
                model = config.MODEL or embed.DEFAULT_MODEL
                variants = [
                    embed.variant_name(model, config.CROP or embed.DEFAULT_CROP)
                ]
                compact = {variants[0]: False}
            quiet = []
            for variant in variants:
                model, crop = embed.split_variant(variant)
                changed = index_cmd(
                    collection=name,
                    model=model,
                    crop=crop,
                    compact=compact[variant],
                    quiet=True,
                )
                if not changed:
                    quiet.append(variant)
            if quiet:
                typer.echo(f"index '{name}' up to date: {', '.join(quiet)}")
    except typer.Exit as exc:
        return exc.exit_code == 0
    return True


def _signature(name: str) -> frozenset:
    """Paths, sizes and modification times of a collection's videos: cheap to compare."""
    entry = library.load_entries().get(name)
    folder = entry.path if entry else config.RAW_DIR
    found = scan.scan(folder, *(library.rules_for(name)))
    sig = set()
    for path in found.videos:
        try:
            st = path.stat()
        except OSError:
            continue
        sig.add((str(path), st.st_size, st.st_mtime_ns))
    return frozenset(sig | {("unreadable", r[0], 0) for r in found.unreadable})


@app.command(name="sync")
def sync_cmd(
    collections: Annotated[
        list[str] | None,
        typer.Option("--collection", help="Collection(s) to update (repeatable)."),
    ] = None,
    all_collections: Annotated[
        bool, typer.Option("--all", help="Every registered collection.")
    ] = False,
    watch: Annotated[
        float | None,
        typer.Option(
            "--watch",
            min=5,
            help="Keep running: check for changed files every this many seconds.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            help="Also index with this model, adding it if a collection doesn't have "
            f"it yet (for a first index: the model to use). {', '.join(embed.MODELS)}.",
        ),
    ] = None,
    crop: Annotated[
        str | None,
        typer.Option("--crop", help=f"With --model: {', '.join(embed.CROPS)}."),
    ] = None,
) -> None:
    """Bring collections up to date: ingest new or changed clips, then index them."""
    try:
        names = _sync_names(collections, all_collections)
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    add = None
    if model is not None or crop is not None:
        model = model or config.MODEL or embed.DEFAULT_MODEL
        crop = crop or config.CROP or embed.DEFAULT_CROP
        if model not in embed.MODELS or crop not in embed.CROPS:
            log.error(
                "unknown model or crop: %s, %s (models: %s; crops: %s)",
                model,
                crop,
                ", ".join(embed.MODELS),
                ", ".join(embed.CROPS),
            )
            raise typer.Exit(code=2)
        add = embed.variant_name(model, crop)
    failed = [n for n in names if not _sync_one(n, add)]
    if watch is None:
        if failed:
            log.error("not up to date: %s", ", ".join(failed))
            raise typer.Exit(code=1)
        return
    pid = os.getpid()
    typer.echo(
        f"\nwatching {', '.join(names)}: checking every {watch:g} s (process {pid})\n"
        f"stop: Ctrl+C here. If it does not respond: kill {pid} "
        f"(force: kill -9 {pid}; on Windows: taskkill /PID {pid} /F)"
    )
    seen = {n: _signature(n) for n in names}
    try:
        while True:
            time.sleep(watch)
            for name in names:
                now = _signature(name)
                if now != seen[name]:
                    typer.echo(f"\n[{time.strftime('%H:%M:%S')}] changes in '{name}'")
                    _sync_one(name, add)
                    seen[name] = _signature(name)
    except KeyboardInterrupt:
        typer.echo("\nstopped watching")


# --- clean -----------------------------------------------------------------------------------


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _inside_data(path: Path) -> bool:
    data = config.DATA_DIR.resolve()
    target = path.resolve()
    return target != data and data in target.parents


def _clip_ids_in_tables(out_dir: Path) -> set[str]:
    path = out_dir / "clips.csv"
    if not path.is_file():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {row["clip_id"] for row in csv.DictReader(f)}


@app.command(name="clean")
def clean_cmd(
    purge: Annotated[
        str | None,
        typer.Option(
            "--purge",
            help="Delete ALL cached data of a collection removed from the registry.",
        ),
    ] = None,
    variant: Annotated[
        str | None,
        typer.Option(
            "--variant",
            help="Delete one model variant's vectors, e.g. clip-b32 (centre crop). "
            "Needs --collection.",
        ),
    ] = None,
    collection: Annotated[
        str | None,
        typer.Option("--collection", help="Collection for --variant."),
    ] = None,
    yes: Annotated[
        bool, typer.Option("--yes", help="Really delete (default: only show).")
    ] = False,
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Also clean collections where most clips look gone (drive not connected?).",
        ),
    ] = False,
) -> None:
    """Free disk space: data of clips that are gone, unused files, dropped variants.

    Only files under shotseek's data folder are ever deleted; your clips never are.
    Without --yes nothing is deleted: you see what would go and how much space it frees.
    """
    try:
        entries = library.load_entries()
    except library.LibraryError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    ingest_names = (
        sorted(p.name for p in config.INGEST_DIR.iterdir() if (p / "records").is_dir())
        if config.INGEST_DIR.is_dir()
        else []
    )
    names = sorted(set(ingest_names) | set(library.indexed()))
    if purge:
        library.check_folder_name(purge)
        if purge in entries:
            log.error(
                "'%s' is still registered: shotseek collections remove %s", purge, purge
            )
            raise typer.Exit(code=1)
        if (
            purge not in names
            and not (config.DATA_DIR / "caption_jobs" / purge).exists()
        ):
            log.error("no data for a collection named '%s'", purge)
            raise typer.Exit(code=1)
    if variant and not collection:
        log.error("--variant needs --collection NAME")
        raise typer.Exit(code=1)

    plan: list[tuple[str, Path, int]] = []  # (what, path, bytes)
    notes: list[str] = []
    live: set[str] = set()  # clip IDs whose keyframes are still needed
    with contextlib.ExitStack() as stack:
        for name in names:  # no collection may change while we decide
            stack.enter_context(_locked(name))
        for name in ingest_names:
            out_dir = config.INGEST_DIR / name
            records = sorted((out_dir / "records").glob("*.json"))
            if name == purge:
                continue
            present = _clip_ids_in_tables(out_dir)
            orphans = [r for r in records if r.stem not in present]
            entry = entries.get(name)
            if entry and not entry.path.is_dir():
                notes.append(
                    f"'{name}': folder {entry.path} not found (drive not connected?); "
                    "skipped"
                )
                live |= {r.stem for r in records}
                continue
            if records and len(orphans) > len(records) / 2 and not force:
                notes.append(
                    f"'{name}': {len(orphans)} of {len(records)} clips look gone; "
                    "skipped in case a drive is not connected (--force to clean anyway)"
                )
                live |= {r.stem for r in records}
                continue
            live |= {r.stem for r in records if r.stem in present}
            for r in orphans:
                plan.append(
                    (f"'{name}': records of clips no longer in it", r, _size(r))
                )
        if purge:
            for path in (
                config.INGEST_DIR / purge,
                config.INDEX_DIR / purge,
                config.DATA_DIR / "caption_jobs" / purge,
            ):
                if path.exists():
                    plan.append((f"'{purge}': all its data (purge)", path, _size(path)))
        for folder, what in (
            (config.KEYFRAMES_DIR, "keyframes"),
            (config.THUMBS_DIR, "thumbnails"),
        ):
            if folder.is_dir():
                for d in sorted(folder.iterdir()):
                    if d.is_dir() and d.name not in live:
                        plan.append(
                            (f"{what} of clips no collection uses", d, _size(d))
                        )
        for name in library.indexed():
            if name == purge:
                continue
            conn, index_dir = _open_db(name)
            for path in store.stale_matrices(conn, index_dir):
                plan.append((f"'{name}': old search-matrix files", path, _size(path)))
            if variant and name == collection:
                if variant not in store.indexed_models(conn):
                    log.error(
                        "'%s' has no variant %s (it has: %s)",
                        name,
                        variant,
                        ", ".join(store.indexed_models(conn)) or "none",
                    )
                    raise typer.Exit(code=1)
                n = store.variant_size(conn, variant)
                notes.append(f"'{name}': variant {variant}: {n} vectors and its tags")
            conn.close()

        groups: dict[str, list[int]] = {}
        for what, _, size in plan:
            groups.setdefault(what, [0, 0])
            groups[what][0] += 1
            groups[what][1] += size
        for what, (count, size) in groups.items():
            typer.echo(f"  {what}: {count} item(s), {_human(size)}")
        for note in notes:
            typer.echo(f"  {note}")
        total = sum(size for _, _, size in plan)
        if not plan and not variant:
            typer.echo("nothing to clean")
            return
        if not yes:
            typer.echo(
                f"\nwould free about {_human(total)}; nothing deleted (add --yes)"
            )
            return
        outside = [path for _, path, _ in plan if not _inside_data(path)]
        if outside:  # checked for ALL paths before deleting ANY: never outside data/
            for path in outside[:5]:
                log.error("refusing to delete %s: outside %s", path, config.DATA_DIR)
            log.error("nothing was deleted")
            raise typer.Exit(code=1)
        for _, path, _ in plan:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        if variant:
            conn, index_dir = _open_db(collection)
            store.drop_variant(conn, index_dir, variant)
            conn.close()
        typer.echo(f"\nfreed about {_human(total)}")


# --- uninstall -------------------------------------------------------------------------------


def _created_by_shotseek() -> list[tuple[str, Path]]:
    """Everything shotseek itself creates, wherever the settings put it."""
    data = config.DATA_DIR
    items = [
        ("caches: keyframes, thumbnails, ingest records and tables", config.CACHE_DIR),
        ("search indexes (SQLite + matrices)", config.INDEX_DIR),
        ("exported caption jobs", data / "caption_jobs"),
        ("collections registry", config.COLLECTIONS_FILE),
        ("lock files", config.LOCKS_DIR),
        ("generated shot-detection test clips", config.SHOT_TESTS_DIR / "synth"),
        ("your edited tag vocabulary", config.TAGS),
        ("your settings file", config.CONFIG_FILE),
    ]
    return [(what, path) for what, path in items if path.exists() or path.is_symlink()]


def _never_deleted() -> list[tuple[str, Path]]:
    keep = [("your clips (default folder)", config.RAW_DIR)]
    keep += [(f"collection '{n}'", p) for n, p in library.load().items()]
    if config.HF_HOME.exists():
        keep.append(("model weights (may be shared with other tools)", config.HF_HOME))
    return keep


@app.command(name="uninstall")
def uninstall_cmd(
    yes: Annotated[
        bool, typer.Option("--yes", help="Really delete (default: only show).")
    ] = False,
) -> None:
    """Remove everything shotseek created, and show what is left to do by hand.

    Your clips and model weights are never deleted. Without --yes nothing is deleted.
    """
    try:
        keep = _never_deleted()
    except library.LibraryError:
        keep = [("your clips (default folder)", config.RAW_DIR)]
    items = _created_by_shotseek()
    protected = [p.resolve() for _, p in keep if p.exists()]

    def overlaps(path: Path) -> bool:
        target = path.resolve()
        return any(
            target == k or k in target.parents or target in k.parents for k in protected
        )

    blocked = [(w, p) for w, p in items if overlaps(p)]
    items = [(w, p) for w, p in items if not overlaps(p)]
    total = 0
    typer.echo("created by shotseek:" if items else "nothing created by shotseek found")
    for what, path in items:
        size = 0 if path.is_symlink() else _size(path)
        total += size
        typer.echo(f"  {_human(size):>9}  {path}  - {what}")
    for what, path in blocked:
        typer.echo(f"  kept: {path}  - {what}; it overlaps your clips or models")
    typer.echo("never deleted:")
    merged: dict[Path, list[str]] = {}  # one line per folder, however many roles
    for what, path in keep:
        merged.setdefault(path, []).append(what)
    for path, roles in merged.items():
        typer.echo(f"  {path}  - {'; '.join(roles)}")

    if yes and items:
        names = sorted(set(library.indexed()))
        with contextlib.ExitStack() as stack:
            for name in names:  # not while a sync or index is running
                stack.enter_context(_locked(name))
            for _, path in items:
                if path.is_symlink() or path.is_file():
                    path.unlink()  # a link is removed, never what it points to
                else:
                    shutil.rmtree(path)
        typer.echo(f"\ndeleted about {_human(total)}")
    elif items:
        typer.echo(f"\nwould free about {_human(total)}; nothing deleted (add --yes)")

    typer.echo("\nleft for you to do (shotseek cannot remove itself):")
    venv = Path(sys.prefix)
    typer.echo(f"  - delete the project folder, or just its environment: {venv}")
    env = sorted(v for v in os.environ if v.startswith("SHOTSEEK_"))
    if env:
        typer.echo(
            f"  - remove these from your shell profile (e.g. ~/.zshenv): {', '.join(env)}"
        )
    typer.echo(
        "  - optional: 'uv cache prune' frees uv's cache of packages no project uses "
        "(the cache is shared by all your uv projects)"
    )
    typer.echo(
        "  - developers only: 'uv run pre-commit uninstall' (git hook) and "
        "~/.cache/pre-commit (hook tools)"
    )


# --- bench: measure search quality (M7) --------------------------------------------------

bench_app = typer.Typer(
    help="Measure search quality on your collections and keep every run (Dev mode).",
    no_args_is_help=True,
)
app.add_typer(bench_app, name="bench")


@bench_app.command(name="run")
def bench_run(
    collections: Annotated[
        list[str] | None,
        typer.Option(
            "--collection",
            help="Collection(s) to search together (repeatable). Default: the usual one.",
        ),
    ] = None,
    model: Annotated[str | None, _MODEL] = None,
    crop: Annotated[str | None, _CROP] = None,
    descriptions: Annotated[
        Path | None,
        typer.Option(
            "--descriptions",
            help="JSON Lines of model-written descriptions per keyframe (docs/bench.md).",
        ),
    ] = None,
    titles: Annotated[
        Path | None,
        typer.Option("--titles", help="CSV of human-written titles per file."),
    ] = None,
    titles_query_column: Annotated[
        str, typer.Option("--titles-query-column", help="Column with the title.")
    ] = "title",
    titles_file_column: Annotated[
        str, typer.Option("--titles-file-column", help="Column naming the file.")
    ] = "file",
    manifest_path: Annotated[
        Path | None,
        typer.Option("--manifest", help="CSV of your own descriptions (gold set)."),
    ] = None,
    query_column: Annotated[
        str, typer.Option("--query-column", help="Manifest column with the query.")
    ] = "description",
    file_column: Annotated[
        str, typer.Option("--file-column", help="Manifest column naming the clip.")
    ] = "filename",
    images: Annotated[
        int,
        typer.Option(
            "--images",
            min=0,
            max=2000,
            help="Keyframes to edit (darker, cropped, low quality) for the robustness "
            "check; 0 = skip.",
        ),
    ] = 40,
    no_judgments: Annotated[
        bool, typer.Option("--no-judgments", help="Leave out your 👍/👎 judgments.")
    ] = False,
    no_templates: Annotated[bool, _NO_TEMPLATES] = False,
    note: Annotated[
        str, typer.Option("--note", help="A few words saved with the run.")
    ] = "",
    misses: Annotated[
        int, typer.Option("--misses", min=0, help="List up to N misses per source.")
    ] = 0,
    no_save: Annotated[
        bool, typer.Option("--no-save", help="Print only; do not keep the run.")
    ] = False,
) -> None:
    """Ask every question, check robustness, print the scores and save the run."""
    try:
        names = searching.resolve_collections(collections, False)
        if model is None or crop is None:
            conn, _ = _open_db(names[0])
            try:
                variant = searching.search_model(conn, names[0], model, crop)
            finally:
                conn.close()
            model, crop = embed.split_variant(variant)
        settings = testbench.RunSettings(
            collections=names,
            model=model,
            crop=crop,
            templates=not no_templates,
            descriptions=descriptions,
            titles=titles,
            titles_query_column=titles_query_column,
            titles_file_column=titles_file_column,
            manifest=manifest_path,
            manifest_query_column=query_column,
            manifest_file_column=file_column,
            image_samples=images,
            use_judgments=not no_judgments,
            note=note,
        )
        record = testbench.run(settings, on_progress=lambda m: typer.echo(m))
    except (
        testbench.BenchError,
        store.StoreError,
        embed.EmbedError,
        library.LibraryError,
    ) as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    typer.echo("")
    for line in testbench.summary_lines(record, misses):
        typer.echo(line)
    if not no_save:
        path = testbench.save_run(record)
        typer.echo(f"\nsaved: {path}")
        typer.echo(f"to remove it: delete that file (all runs: {testbench.runs_dir()})")


@bench_app.command(name="runs")
def bench_runs(
    limit: Annotated[
        int, typer.Option("--limit", min=1, help="Show the newest N.")
    ] = 20,
) -> None:
    """List saved runs, newest first."""
    runs = testbench.list_runs()
    if not runs:
        typer.echo("no saved runs yet: shotseek bench run ...")
        return
    for path in runs[:limit]:
        try:
            record = testbench.load_run(path)
        except testbench.BenchError as exc:
            typer.echo(f"{path.name}  (unreadable: {exc})")
            continue
        best = max((r["recall"]["5"] for r in record["sources"]), default=None)
        shown = "-" if best is None else f"{best:.2f}"
        s = record["settings"]
        typer.echo(
            f"{path.name}  {', '.join(s['collections'])}  best R@5 {shown}"
            + (f"  ({s['note']})" if s.get("note") else "")
        )


@bench_app.command(name="compare")
def bench_compare(
    older: Annotated[str, typer.Argument(help="Run A (file name from 'bench runs').")],
    newer: Annotated[str, typer.Argument(help="Run B, compared with A.")],
) -> None:
    """Two saved runs side by side, with a warning if they don't compare fairly."""
    records = []
    for name in (older, newer):
        path = testbench.runs_dir() / name
        if not testbench.RUN_NAME_RE.match(name) or not path.is_file():
            log.error("no saved run named %r (see 'shotseek bench runs')", name)
            raise typer.Exit(code=1)
        try:
            records.append(testbench.load_run(path))
        except testbench.BenchError as exc:
            log.error("%s", exc)
            raise typer.Exit(code=1) from None
    for line in testbench.compare_lines(*records):
        typer.echo(line)


@bench_app.command(name="show")
def bench_show(
    run_name: Annotated[
        str, typer.Argument(help="File name from 'shotseek bench runs'.")
    ],
    misses: Annotated[
        int, typer.Option("--misses", min=0, help="List up to N misses per source.")
    ] = 10,
) -> None:
    """Print a saved run again, with its misses."""
    path = testbench.runs_dir() / run_name
    if not testbench.RUN_NAME_RE.match(run_name) or not path.is_file():
        log.error("no saved run named %r (see 'shotseek bench runs')", run_name)
        raise typer.Exit(code=1)
    try:
        record = testbench.load_run(path)
    except testbench.BenchError as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    for line in testbench.summary_lines(record, misses):
        typer.echo(line)


@app.command(name="ui")
def ui_cmd(
    quit_after: Annotated[
        int | None,
        typer.Option("--quit-after", hidden=True, help="Tests: close after N ms."),
    ] = None,
    self_test: Annotated[
        bool,
        typer.Option("--self-test", hidden=True, help="Tests: report what was loaded."),
    ] = False,
) -> None:
    """Open the desktop app (needs the 'ui' extra: uv sync --extra ui).

    Stop it by closing the window, Cmd+Q / Ctrl+Q, or Ctrl+C here. If it ever stops
    responding: force-quit it (Activity Monitor, or pkill -f "shotseek ui").
    """
    from shotseek.ui import app as ui_app

    try:
        code = ui_app.main(quit_after_ms=quit_after, self_test=self_test)
    except ui_app.QtMissing as exc:
        log.error("%s", exc)
        raise typer.Exit(code=1) from None
    raise typer.Exit(code=code)


if __name__ == "__main__":
    app()
