# Changelog

All notable changes to shotseek are recorded here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions will
follow [Semantic Versioning](https://semver.org/) from the first release.

## [Unreleased]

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
