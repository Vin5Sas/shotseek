# Changelog

All notable changes to shotseek are recorded here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions will
follow [Semantic Versioning](https://semver.org/) from the first release.

## [Unreleased]

### M4: smarter queries

#### Added
- Crop methods for wide frames (`index --crop center|pad|multicrop`): `multicrop` covers a
  frame with overlapping squares (three for 16:9, at most four) and averages their vectors.
  Vectors are stored per variant (`clip-b32+multicrop`), so crops can be compared side by side.
- `shotseek evaluate`: Recall@1/5/10 and MRR of the manifest descriptions per model and crop;
  `--exclusions` scores "A, not B" queries built from the subjects column (mAP and how often
  B still appears in the top 5); `--tags` compares automatic tags with the manifest columns
  (accuracy and coverage per group, precision/recall/F1 per label) and shows every cut-off
  from the stored probabilities; `--misses` lists queries not ranked first.
- Exclusions: `-word` or `-"a phrase"` in the description, or `--not "a, b"` (repeatable);
  a hyphen inside a word (`close-up`) is left alone. Score = match - weight x best exclusion
  match (`--not-weight`, default 0.5).
- `search --image` (one or more pictures, averaged) and `search --like clip.mp4@SHOT` (a
  previous result, from its stored vectors); the example is left out of the results unless
  `--keep-example` is given.
- Safe image loading: size checked from the header before decoding (100 megapixel limit),
  EXIF rotation applied, shrunk to a 480-pixel short edge while decoding.
- Prompt templates ("a photo of ...", "a film still of ...") averaged for descriptions of
  8 words or fewer; `--no-templates` turns them off.
- Zero-shot tags (`tags.py`): `index` tags every shot for time of day, interior/exterior,
  shot size and twelve content labels from a vocabulary of phrases, stored with their
  probabilities and recomputed only when the vectors or the vocabulary change.
- `search --tag LABEL` (repeatable, all must match): a pre-filter applied before ranking,
  so matching shots are never pushed out of the top results.
- `shotseek tags`: each shot's tags; `--init` writes the vocabulary to `data/tags.toml`
  (`SHOTSEEK_TAGS`) for editing.
- Manifest: `time = na` for shots with no visible time of day, with labelling rules.

#### Changed
- Default crop is `multicrop` (tied with `center` at Recall@1 0.97 / MRR 0.986 on the demo
  set; `pad` 0.94 / 0.967); `search` prefers the default crop when a collection has several.
- Search combines all query parts with equal weight (mean of unit vectors).

#### Decided by measurement
- Exclusion rule and weight: subtract 0.5 x the best exclusion match (mAP 0.710 for
  ViT-B/32 and 0.720 for ViT-L/14, vs 0.673 / 0.643 without exclusions; B in the top 5
  dropped from 20% to 12%). Weights 1.0 and 1.5 and a median-baseline rule scored lower.
- Tag cut-offs kept at 0.6 (time, location), 0.4 (shot size) and 0.5 (content): other
  values changed accuracy or F1 by a clip or less. Shot size stays below 70% at every
  cut-off and is documented as unreliable.
- Adding more `person` phrases ("a man", "a woman", "a group of people") was tried and
  reverted: averaging different subjects moved the label towards the generic background
  phrase and lowered F1 from 0.42 to 0.13.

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
