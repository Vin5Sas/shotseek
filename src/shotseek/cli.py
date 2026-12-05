"""shotseek command-line interface (Typer)."""

import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Annotated

import typer

from shotseek import __version__, config, manifest
from shotseek.log import get_logger, setup_logging

app = typer.Typer(add_completion=False, help="Semantic search over video footage.")
log = get_logger(__name__)

# Packages reported by `doctor`. True = required for shotseek to work.
_PACKAGES = {
    "torch": True,
    "torchvision": True,
    "open-clip-torch": True,
    "faiss-cpu": True,
    "scenedetect": True,
    "opencv-python": True,
    "numpy": True,
    "pillow": True,
    "typer": True,
    "gradio": False,
}


@app.callback()
def _root(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging."),
) -> None:
    setup_logging(verbose)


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
        ("data", config.DATA_DIR),
        ("raw clips", config.RAW_DIR),
        ("HF_HOME", config.HF_HOME),
        ("manifest", config.MANIFEST),
    ):
        exists = path.exists()
        _row(
            label,
            f"{path}" + ("" if exists else "  (missing)"),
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
        typer.Option("--schema", help="Schema TOML (default: SHOTSEEK_SCHEMA)."),
    ] = None,
    media_dir: Annotated[
        Path | None,
        typer.Option("--media", help="Clips folder (default: SHOTSEEK_RAW)."),
    ] = None,
) -> None:
    """Check a manifest against its schema and the clips on disk."""
    manifest_path = manifest_path or config.MANIFEST
    schema_path = schema_path or config.MANIFEST_SCHEMA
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


if __name__ == "__main__":
    app()
