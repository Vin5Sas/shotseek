"""Find video files on disk. Shared by validation, probing and ingest."""

from pathlib import Path

from shotseek import config


def find_videos(root: Path, extensions: tuple[str, ...] | None = None) -> list[Path]:
    """Return every video file under root (subfolders included), sorted.

    Hidden files and folders (names starting with '.') are skipped, which also
    skips macOS resource files such as '._clip.mov'.
    """
    exts = tuple(e.lower() for e in (extensions or config.VIDEO_EXTENSIONS))
    if not root.is_dir():
        return []
    found = []
    for path in root.rglob("*"):
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.is_file() and path.suffix.lower() in exts:
            found.append(path)
    return sorted(found)


def media_key(path: Path, root: Path) -> str:
    """The name a manifest uses for a file: its path relative to root, with '/'."""
    return path.relative_to(root).as_posix()
