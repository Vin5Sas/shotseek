"""Paths and device selection.

Every path can be overridden with an environment variable, so the same code
runs on the Mac, on Colab and later inside a ComfyUI node.

  SHOTSEEK_ROOT      project root        (default: repo root)
  SHOTSEEK_DATA      working data folder (default: <root>/data)
  SHOTSEEK_RAW       source clips        (default: <data>/raw)
  SHOTSEEK_MANIFEST  clip manifest CSV   (default: <data>/demo_manifest.csv)
  SHOTSEEK_SCHEMA    manifest schema     (default: <manifest>.schema.toml)
  SHOTSEEK_VIDEO_EXTS  comma-separated video extensions (default: see below)
  SHOTSEEK_DEVICE    force a device      (mps | cuda | cpu)
  SHOTSEEK_MODEL     default model for index/search (default: clip-b32)
  SHOTSEEK_TAGS      tag vocabulary TOML (default: <data>/tags.toml, else built-in)
  HF_HOME            model cache         (default if unset: <data>/models)
"""

import os
from pathlib import Path

# src/shotseek/config.py -> parents[2] is the repo root (editable install).
_DEFAULT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var, "").strip()
    return Path(value).expanduser().resolve() if value else default


ROOT = _env_path("SHOTSEEK_ROOT", _DEFAULT_ROOT)
DATA_DIR = _env_path("SHOTSEEK_DATA", ROOT / "data")
RAW_DIR = _env_path("SHOTSEEK_RAW", DATA_DIR / "raw")
CACHE_DIR = DATA_DIR / "cache"  # generated files: probe tables, keyframes, thumbnails
KEYFRAMES_DIR = CACHE_DIR / "keyframes"  # <clip_id>/<shot>_<k>.jpg
THUMBS_DIR = CACHE_DIR / "thumbs"  # same names, small
# <collection>/records/*.json + clips.csv, shots.csv, keyframes.csv
INGEST_DIR = CACHE_DIR / "ingest"
# <collection>/shotseek.db (SQLite) + per-model search matrices; rebuildable from ingest
INDEX_DIR = DATA_DIR / "index"
# Shot-detection test footage: real/ (downloaded) and synth/ (generated).
SHOT_TESTS_DIR = DATA_DIR / "shot_tests"
# Committed descriptions of that footage, kept at data/ level.
SHOT_TESTS_SYNTH_SPEC = DATA_DIR / "shot_tests_synth.spec.toml"
SHOT_TESTS_REAL_CSV = DATA_DIR / "shot_tests_real.csv"
MANIFEST = _env_path("SHOTSEEK_MANIFEST", DATA_DIR / "demo_manifest.csv")
MANIFEST_SCHEMA = _env_path("SHOTSEEK_SCHEMA", MANIFEST.with_suffix(".schema.toml"))

_DEFAULT_EXTS = ".mp4,.mov,.m4v,.mkv,.mxf,.avi,.webm"
VIDEO_EXTENSIONS = tuple(
    ext.strip().lower() if ext.strip().startswith(".") else "." + ext.strip().lower()
    for ext in os.environ.get("SHOTSEEK_VIDEO_EXTS", _DEFAULT_EXTS).split(",")
    if ext.strip()
)

# Must be set before any Hugging Face library is imported. A shared HF_HOME
# from the shell (e.g. ~/.zshenv) always wins; this is only the fallback.
os.environ.setdefault("HF_HOME", str(DATA_DIR / "models"))
HF_HOME = Path(os.environ["HF_HOME"])

VALID_DEVICES = ("mps", "cuda", "cpu")

# Default model name for `index` and `search`; empty means shotseek's own default.
MODEL = os.environ.get("SHOTSEEK_MODEL", "").strip()

# Tag vocabulary: used if the file exists, otherwise shotseek's built-in default.
TAGS = _env_path("SHOTSEEK_TAGS", DATA_DIR / "tags.toml")


def ensure_dirs() -> None:
    """Create the working folders if they do not exist."""
    for path in (DATA_DIR, RAW_DIR, CACHE_DIR, INDEX_DIR):
        path.mkdir(parents=True, exist_ok=True)


def pick_device() -> str:
    """Return the best available torch device: mps > cuda > cpu."""
    forced = os.environ.get("SHOTSEEK_DEVICE", "").strip().lower()
    if forced in VALID_DEVICES:
        return forced
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
