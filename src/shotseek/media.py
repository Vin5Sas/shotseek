"""Find video files on disk and identify them. Shared by validation, probing and ingest.

shotseek never renames, moves or modifies source media. Any file name works:
clips are shown by their real path, while everything shotseek creates is
named by a content fingerprint (see clip_id).
"""

import hashlib
import unicodedata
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


def normalize_name(name: str) -> str:
    """Unicode NFC form, so an accented name compares equal however the disk stored it.

    macOS may store "e with accent" as one character (NFC) or as "e" plus a
    combining accent (NFD); both look identical but differ byte for byte.
    """
    return unicodedata.normalize("NFC", name)


def media_key(path: Path, root: Path) -> str:
    """The name a manifest uses for a file: its path relative to root, with '/'."""
    return normalize_name(path.relative_to(root).as_posix())


FINGERPRINT_CHUNK = 1024 * 1024  # bytes read from each end of the file


def clip_id(path: Path) -> str:
    """A short, stable ID from the file's content (size + first and last MiB).

    Fast even for large files, unchanged when a file is renamed or moved, and
    safe to use in file names (16 hex characters).
    """
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        digest.update(f.read(FINGERPRINT_CHUNK))
        if size > FINGERPRINT_CHUNK:
            f.seek(max(size - FINGERPRINT_CHUNK, FINGERPRINT_CHUNK))
            digest.update(f.read(FINGERPRINT_CHUNK))
    return digest.hexdigest()[:16]
