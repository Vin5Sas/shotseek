"""Settings: paths, defaults and device selection.

Each setting is resolved in this order (the first one found wins):

  1. a command-line option (handled by the CLI)
  2. an environment variable          e.g. SHOTSEEK_MODEL=clip-l14
  3. the settings file shotseek.toml  e.g. [search] model = "clip-l14"
  4. shotseek's built-in default

The settings file sits in the project root (or wherever $SHOTSEEK_CONFIG points).
It is only ever *read*, with Python's tomllib, which parses data and cannot run code.
`shotseek config` shows every value and where it came from; `shotseek config --init`
writes a commented template.

  SHOTSEEK_ROOT        project root (default: repo root); not settable in the file
  SHOTSEEK_CONFIG      settings file (default: <root>/shotseek.toml)
  HF_HOME              model cache (default if unset: <data>/models); environment only,
                       because other tools share it
"""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

# src/shotseek/config.py -> parents[2] is the repo root (editable install).
_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
MAX_CONFIG_BYTES = (
    1_000_000  # a settings file is a few hundred bytes; refuse anything huge
)

VALID_DEVICES = ("mps", "cuda", "cpu")
_DEFAULT_EXTS = (".mp4", ".mov", ".m4v", ".mkv", ".mxf", ".avi", ".webm")


@dataclass(frozen=True)
class Setting:
    key: str  # "section.name" in shotseek.toml
    env: str  # environment variable
    kind: str  # "path", "text" or "list"
    help: str


SETTINGS = (
    Setting("paths.data", "SHOTSEEK_DATA", "path", "caches, indexes, caption jobs"),
    Setting("paths.raw", "SHOTSEEK_RAW", "path", "default clips folder"),
    Setting(
        "paths.manifest", "SHOTSEEK_MANIFEST", "path", "labelled manifest (evaluation)"
    ),
    Setting("paths.schema", "SHOTSEEK_SCHEMA", "path", "manifest schema"),
    Setting("paths.tags", "SHOTSEEK_TAGS", "path", "edited tag vocabulary"),
    Setting("search.collection", "SHOTSEEK_COLLECTION", "text", "default collection"),
    Setting("search.model", "SHOTSEEK_MODEL", "text", "default model"),
    Setting("search.crop", "SHOTSEEK_CROP", "text", "default crop method"),
    Setting(
        "search.tag_source", "SHOTSEEK_TAG_SOURCE", "text", "'clip' or a caption set"
    ),
    Setting("compute.device", "SHOTSEEK_DEVICE", "text", "mps, cuda or cpu"),
    Setting(
        "media.video_extensions", "SHOTSEEK_VIDEO_EXTS", "list", "video file types"
    ),
    # Where each model's .safetensors file is, if not in the Hugging Face cache.
    # The names must match embed.MODELS (a test checks).
    Setting(
        "models.clip-b32", "SHOTSEEK_WEIGHTS_CLIP_B32", "path", "clip-b32 weights file"
    ),
    Setting(
        "models.clip-l14", "SHOTSEEK_WEIGHTS_CLIP_L14", "path", "clip-l14 weights file"
    ),
)
MODEL_SETTINGS = {
    s.key.split(".", 1)[1]: s for s in SETTINGS if s.key.startswith("models.")
}
_BY_KEY = {s.key: s for s in SETTINGS}


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var, "").strip()
    return Path(value).expanduser().resolve() if value else default


def read_file(path: Path) -> tuple[dict, list[str], list[str]]:
    """Parse a settings file: (values by "section.key", problems, warnings).

    Problems stop shotseek (a typo in a value must not be silently ignored);
    warnings are unknown keys, reported but harmless.
    """
    if not path.is_file():
        return {}, [], []
    if path.stat().st_size > MAX_CONFIG_BYTES:
        return (
            {},
            [f"{path}: larger than {MAX_CONFIG_BYTES} bytes; not a settings file?"],
            [],
        )
    try:
        with open(path, "rb") as f:
            doc = tomllib.load(f)
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        return {}, [f"{path}: not valid TOML: {exc}"], []
    values, problems, warnings = {}, [], []
    for section, body in doc.items():
        if not isinstance(body, dict):
            warnings.append(f"{path.name}: unknown setting '{section}' (ignored)")
            continue
        for name, value in body.items():
            key = f"{section}.{name}"
            setting = _BY_KEY.get(key)
            if setting is None:
                warnings.append(f"{path.name}: unknown setting '{key}' (ignored)")
            elif setting.kind == "list":
                if not (
                    isinstance(value, list) and all(isinstance(v, str) for v in value)
                ):
                    problems.append(f"{path.name}: '{key}' must be a list of strings")
                else:
                    values[key] = value
            elif not isinstance(value, str) or not value.strip():
                problems.append(f"{path.name}: '{key}' must be a non-empty string")
            else:
                values[key] = value.strip()
    return values, problems, warnings


def _extensions(items) -> tuple[str, ...]:
    out = []
    for ext in items:
        ext = ext.strip().lower()
        if ext:
            out.append(ext if ext.startswith(".") else "." + ext)
    return tuple(out)


ROOT = _env_path("SHOTSEEK_ROOT", _DEFAULT_ROOT)
CONFIG_FILE = _env_path("SHOTSEEK_CONFIG", ROOT / "shotseek.toml")
_FILE, PROBLEMS, WARNINGS = read_file(CONFIG_FILE)

# key -> (value, where it came from); filled by _get and shown by `shotseek config`
SOURCES: dict[str, tuple[object, str]] = {}


def _absolute(path: Path, key: str) -> Path:
    """An absolute path. Model files keep the name they were given: the Hugging
    Face cache stores them as links (snapshots/.../x.safetensors -> blobs/<hash>),
    and resolving the link would lose the .safetensors name that is checked."""
    if key.startswith("models."):
        return Path(os.path.abspath(path))
    return path.resolve()


def _get(key: str, default):
    """Environment variable, else settings file, else default; records the source."""
    setting = _BY_KEY[key]
    raw = os.environ.get(setting.env, "").strip()
    if raw:
        source = f"${setting.env}"
        if setting.kind == "path":
            value = _absolute(Path(raw).expanduser(), key)
        elif setting.kind == "list":
            value = _extensions(raw.split(","))
        else:
            value = raw
    elif key in _FILE:
        found = _FILE[key]
        source = CONFIG_FILE.name
        if setting.kind == "path":  # relative paths: relative to the settings file
            value = _absolute(CONFIG_FILE.parent / Path(found).expanduser(), key)
        elif setting.kind == "list":
            value = _extensions(found)
        else:
            value = found
    else:
        value, source = default, "default"
    SOURCES[key] = (value, source)
    return value


DATA_DIR = _get("paths.data", ROOT / "data")
RAW_DIR = _get("paths.raw", DATA_DIR / "raw")
CACHE_DIR = DATA_DIR / "cache"  # generated files: probe tables, keyframes, thumbnails
KEYFRAMES_DIR = CACHE_DIR / "keyframes"  # <clip_id>/<shot>_<k>.jpg
THUMBS_DIR = CACHE_DIR / "thumbs"  # same names, small
# <collection>/records/*.json + clips.csv, shots.csv, keyframes.csv
INGEST_DIR = CACHE_DIR / "ingest"
# <collection>/shotseek.db (SQLite) + per-model search matrices; rebuildable from ingest
INDEX_DIR = DATA_DIR / "index"
# Registered collections (name -> folder); maintained by `shotseek collections`
COLLECTIONS_FILE = DATA_DIR / "collections.toml"
# One lock file per collection being updated (see locks.py)
LOCKS_DIR = DATA_DIR / "locks"
# Shot-detection test footage: real/ (downloaded) and synth/ (generated).
SHOT_TESTS_DIR = DATA_DIR / "shot_tests"
# Committed descriptions of that footage, kept at data/ level.
SHOT_TESTS_SYNTH_SPEC = DATA_DIR / "shot_tests_synth.spec.toml"
SHOT_TESTS_REAL_CSV = DATA_DIR / "shot_tests_real.csv"
MANIFEST = _get("paths.manifest", DATA_DIR / "demo_manifest.csv")
MANIFEST_SCHEMA = _get("paths.schema", MANIFEST.with_suffix(".schema.toml"))
# Tag vocabulary: used if the file exists, otherwise shotseek's built-in default.
TAGS = _get("paths.tags", DATA_DIR / "tags.toml")

VIDEO_EXTENSIONS = _get("media.video_extensions", _DEFAULT_EXTS)

# Defaults for commands; empty means "decide from what the collection holds".
COLLECTION = _get("search.collection", "")
MODEL = _get("search.model", "")
CROP = _get("search.crop", "")
TAG_SOURCE = _get("search.tag_source", "")
DEVICE = _get("compute.device", "")

# model name -> its weights file, if set ([models] in shotseek.toml or the environment)
MODEL_WEIGHTS: dict[str, Path | None] = {
    name: _get(setting.key, None) for name, setting in MODEL_SETTINGS.items()
}

# Must be set before any Hugging Face library is imported. A shared HF_HOME
# from the shell (e.g. ~/.zshenv) always wins; this is only the fallback.
_HF_FROM_ENV = bool(os.environ.get("HF_HOME", "").strip())
os.environ.setdefault("HF_HOME", str(DATA_DIR / "models"))
HF_HOME = Path(os.environ["HF_HOME"])
SOURCES["HF_HOME"] = (HF_HOME, "$HF_HOME" if _HF_FROM_ENV else "default")

TEMPLATE = """\
# shotseek settings. Every line is optional: remove the "#" to use a setting.
# Precedence: command-line option > environment variable > this file > built-in default.
# Relative paths are relative to this file's folder. `shotseek config` shows the result.
# This file is read as data only (TOML); it is never executed.

[paths]
# data = "data"                         # $SHOTSEEK_DATA: caches, indexes, caption jobs
# raw = "data/raw"                      # $SHOTSEEK_RAW: default clips folder
# manifest = "data/demo_manifest.csv"   # $SHOTSEEK_MANIFEST: labelled manifest (evaluation)
# schema = "data/demo_manifest.schema.toml"  # $SHOTSEEK_SCHEMA
# tags = "data/tags.toml"               # $SHOTSEEK_TAGS: edited tag vocabulary

[search]
# collection = "raw"      # $SHOTSEEK_COLLECTION: used when --collection is not given
# model = "clip-b32"      # $SHOTSEEK_MODEL: clip-b32 or clip-l14
# crop = "multicrop"      # $SHOTSEEK_CROP: center, pad or multicrop
# tag_source = "clip"     # $SHOTSEEK_TAG_SOURCE: clip, or a caption set name

[compute]
# device = "mps"          # $SHOTSEEK_DEVICE: mps, cuda or cpu

[media]
# video_extensions = [".mp4", ".mov", ".m4v", ".mkv", ".mxf", ".avi", ".webm"]

[models]
# Where a model's weights file is, if it isn't in the Hugging Face cache (HF_HOME).
# Only .safetensors files are used; shotseek never downloads a model.
# clip-b32 = "/path/to/open_clip_model.safetensors"   # $SHOTSEEK_WEIGHTS_CLIP_B32
# clip-l14 = "/path/to/open_clip_model.safetensors"   # $SHOTSEEK_WEIGHTS_CLIP_L14
"""


def ensure_dirs() -> None:
    """Create the working folders if they do not exist."""
    for path in (DATA_DIR, RAW_DIR, CACHE_DIR, INDEX_DIR):
        path.mkdir(parents=True, exist_ok=True)


def pick_device() -> str:
    """Return the device to use: the configured one, else mps > cuda > cpu."""
    forced = (os.environ.get("SHOTSEEK_DEVICE", "").strip() or DEVICE).lower()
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
