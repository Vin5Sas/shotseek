# Changelog

All notable changes to shotseek are recorded here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions will
follow [Semantic Versioning](https://semver.org/) from the first release.

## [Unreleased]

### M3: index and text search

#### Added
- `shotseek index`: syncs a collection's ingest tables into SQLite (`data/index/<collection>/
  shotseek.db`), embeds only keyframes without vectors (saved after every batch, so an
  interrupted run resumes), and builds the search matrix. `--compact` for float16.
- `shotseek search "TEXT"`: exact cosine search over all keyframes, best keyframe per shot,
  ranked shots with path, shot number and timecode range.
- `store.py`: SQLite schema (clips, shots, keyframes, models, embeddings), incremental sync that
  keeps IDs and vectors of unchanged keyframes, per-model generation counter kept by triggers,
  memory-mapped search matrix rebuilt under a new name when vectors change, chunked top-k, and a
  `VectorIndex` interface for future approximate backends.
- `embed.py`: CLIP ViT-B/32 and ViT-L/14 from local `.safetensors` files only (explicit path,
  Hugging Face cache, or `$HF_HOME/manual/`); a missing file produces the download command
  instead of a download.
- Model choice: `--model`, then `$SHOTSEEK_MODEL`, then the collection's only indexed model.
- `python -m shotseek.bench`: search benchmark on random vectors (speed, memory, float16
  precision).
- Keyframe size and quality options: `--keyframe-size`, `--jpeg-quality` on `ingest` and `shots`.

#### Changed
- Keyframes are sized by their short edge (480 px) at JPEG quality 85 instead of a 960 px long
  edge at 90: about 40% less disk, and the same model detail for every aspect ratio.
- Keyframes and thumbnails are written atomically (temporary file, then rename).

#### Removed
- `faiss-cpu`: its bundled OpenMP runtime clashes with torch's on macOS and aborts the process;
  exact numpy search replaces it (about 20 ms per million vectors on an M5 Pro).

### M2: ingest

#### Added
- `shotseek ingest`: incremental ingest with one JSON record per clip and three tables
  (`clips.csv`, `shots.csv`, `keyframes.csv`); statuses new / unchanged / moved / updated /
  duplicate / error; missing clips reported, never deleted; atomic writes.
- Shot detection (`shotseek shots`) with AdaptiveDetector, threshold 3.0, minimum shot 0.5 s
  converted per clip frame rate; optional dip-to-black detection (`--detect-fades`).
- Keyframes per shot (about one per 10 s, sharpest nearby frame) and thumbnails.
- SMPTE timecode, including drop-frame for 29.97 and 59.94 fps.
- Content fingerprints (`clip_id`) and handling of any file name (Unicode NFC, no shell).
- `shotseek probe`: exact frame rates, rotation, orientation, variable-frame-rate flag.
- Shot-detection test data: synthetic sequences with frame-exact answer keys
  (`shotseek make-shot-tests`) and verified cut times for two Blender open-film excerpts.
- Notebook `02_shot_detection.ipynb` comparing five detectors.
- Schema-driven manifest validation (`shotseek validate`, `shotseek init-schema`).
- Pre-commit hooks (ruff check, ruff format, nbstripout) and GitHub Actions CI.

#### Changed
- Configuration made dataset-agnostic: every path overridable by environment variables.

### M1: CLIP exploration
- Notebook `01_clip_embeddings.ipynb`: CLIP ViT-B/32 and ViT-L/14 embeddings, text and image
  queries, Recall@K on the demo manifest.

### M0: skeleton
- Project layout with uv, Typer CLI (`shotseek doctor`), pytest and ruff.
