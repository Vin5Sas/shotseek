# Changelog

All notable changes to shotseek are recorded here, newest first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions will
follow [Semantic Versioning](https://semver.org/) from the first release.

## [Unreleased]

### M6: desktop app

#### Added
- `shotseek ui`: an optional native desktop app (Qt for Python, PySide6-Essentials 6.12.1,
  LGPL), installed with `uv sync --extra ui`. Tabs: Search, Browse, Library, Captions,
  Settings (Bench arrives with M7). Dark by default, with light and system appearances.
- **Search tab:** words, exclusions (`-smoke`, `not:`, quoted phrases), example images by
  file or drag and drop, tag filters with their source (CLIP or a caption set), the last 5
  searches, a "weaker matches below" line (score gap 0.05, chosen from a calibration of 35
  queries), "Show N more", results grouped by collection (foldable) and one result per clip
  with a strip of the clip's other matching shots. Collections that can't be searched with
  the chosen model are skipped with a note naming the models they do have.
- **Details pane:** keyframes, the clip's shot timeline, tags with their source, caption,
  Show in Finder / Explorer / folder, Open in player, Copy path, Find similar.
- **Open at the shot:** VLC, mpv or IINA, when installed, start at the shot's first frame;
  otherwise the system's default player opens the clip. Choice in Settings.
- **Browse tab:** every shot of a collection with tags from captions and from CLIP side by
  side, the tag groups where they disagree, a filter (`tag:night`) and CSV export (a folder
  you pick, a descriptive file name, never overwriting, formula-safe cells).
- **Library tab:** add and remove collections, a folder tree where unticking a folder adds a
  rule, "leave out folders named this", rules list, folders that can't be read; Sync now,
  Watch, Review and clean (preview first); the model for a first index or another model to
  add; collections indexed without a registered folder are listed and can be registered.
- **Captions tab:** caption sets, export (with `--missing-only`), check and import, drop
  (always asks); choosing a results file selects the collection it was exported from.
- **Settings tab:** every setting with its source; edits are written to `shotseek.toml`
  line by line (comments kept, the result checked before writing, the previous file kept in
  `data/cache/settings_backups/`, newest 5), Revert all to defaults, model file locations,
  appearance, video player, and where shotseek keeps things.
- `[models]` in `shotseek.toml` (or `$SHOTSEEK_WEIGHTS_CLIP_B32` / `_L14`): where a model's
  weights are, looked at before the Hugging Face cache. A path set but missing is an error.
- `sync --model M [--crop C]`: add a model to a collection, or choose a first index's model.
- `captions export` writes `export.json` (which collection the keyframes are from);
  `captions import` names the right collection when every key belongs to another one.
- Tooltips on every tab, control and column heading.

#### Changed
- Search runs through one shared module (`searching.py`) for the command line and the app.
  A golden test of 32 commands proved the output unchanged, and the held-out evaluation gave
  identical numbers before and after (mAP 0.915 / 0.690 / 0.896 with B/32).
- Ingest skips files still being copied (size or time changed in the last 10 s) and
  re-checks each file after processing; the old version of a file being overwritten is kept.
- Index and table writes use unique temporary names and tolerate a reader holding the old
  file (Windows); index opens are retried; temporary files older than an hour are cleaned.
- Database upgrades run in one transaction after a backup (`index.db.v<N>.bak`); an index
  from a newer shotseek is never touched.

#### Fixed (found while building the app)
- A button's hidden `checked=False` argument reached real parameters: CSV export wrote to
  standard input ("Bad file descriptor") and Drop deleted a caption set without asking.
  A test now scans every UI file for this pattern.
- Model files linked from the Hugging Face cache (`snapshots/.../x.safetensors` ->
  `blobs/<hash>`) were resolved to the extension-less blob and refused; links are now kept.

#### Security
- No network connections and no local server: one app at a time is ensured with a lock file
  and a small note file, not a socket. Verified by tracing system calls during the tests.
- Qt plugin paths from the environment are ignored; plugins load only from Qt's own folder.
- Long jobs run the `shotseek` command itself in separate processes, with argument lists
  (no shell); Cancel stops them, and quitting ends them (force-stopped after 5 s).
- Unexpected errors are shown in a dialog and logged to `data/cache/logs/ui.log` (rotated,
  1 MB x 3); the app's choices are kept in `data/cache/ui.json`, validated on load.
- Model files chosen in the app must be `.safetensors` and start like one (a 9-byte check).

#### Decided
- Qt over Gradio and Tkinter after audits: a native app opens no browser page or port.
- `pad` is no longer offered in the app (it scored below `center` and `multicrop`); it stays
  available on the command line for comparisons.
- Unchanged: caption keyword merging stays opt-in; no defaults changed for search quality.
  Exclusion modes, a "no strong match" threshold and flash-proof shot detection go to M7.

### M5: library management

#### Added
- `shotseek.toml` settings file (paths, default collection, model, crop, tag source, device,
  video types), read with `tomllib`; precedence: option > environment variable > file >
  default. `shotseek config` shows each value and its source; `--init` writes a commented
  template. Invalid values stop every command with a clear message; unknown keys warn.
- Collections registry in `data/collections.toml`: `shotseek collections add|list|remove`.
  `add` refuses missing, unreadable, duplicate and overlapping folders and folders inside
  shotseek's data folder; writes are atomic and verified by reading back.
- Default collection: option, setting, the only registered collection, else `raw`.
  Collection names that could leave the data folder are refused.
- `search --collection a --collection b` and `--all`, merged by score; refused when the
  collections use different model variants.
- Include/exclude rules per collection (`collections exclude|include|rules`), gitignore-style
  patterns; a user-placed `.shotseekignore` is read but never written. `ingest --dry-run`.
- Folders the system cannot open are reported (with a per-system hint) instead of skipped
  silently; `collections add` checks that a folder can be opened.
- `shotseek sync [--all] [--watch SECONDS]`: ingest then index every model variant in use,
  reusing each collection's last ingest options; `--watch` polls for changed files.
- `replaced` status (same path, new content) and `excluded` (on record, now left out by rules).
- Per-collection OS file locks for `ingest`, `index`, `sync` and `clean`.
- `shotseek clean`: data of clips that are gone, keyframes no collection uses, stale search
  matrices; `--variant`, `--purge`; dry run by default, all-or-nothing path check, skips
  collections whose folder is missing or whose clips mostly look gone (`--force`).
- Estimates before long ingest and embedding runs (remembered per machine in
  `data/cache/speed.json`) and time left while they run.
- `shotseek uninstall`: lists and (with `--yes`) removes everything shotseek created; never
  clips, collection folders, model weights or downloaded test films; prints the manual steps.
- `doctor` shows the settings file.

#### Changed
- Unchanged files (same size and modification time) are no longer re-read to fingerprint
  them (`data/cache/ingest/<name>/fingerprints.json`); `--force` reads everything again.
- `sync` and `--watch` print one line per collection when the index needed no work.
- Folder walking uses `os.walk` with error reporting instead of `Path.rglob` (which skips
  unreadable folders silently); about as fast on an 18,000-file tree.

#### Fixed
- Tests could reach the developer's real data folder when a test forgot to move one path;
  every data path now starts in a temporary folder for every test.

#### Decided by measurement
- Search results and speed unchanged: the held-out evaluation gave identical numbers after
  each step (mAP 0.915 / 0.690 / 0.896) and search stayed at about 86 ms on the demo set.
- Packed thumbnails deferred to M6: nothing reads thumbnails before the UI, and one file per
  thumbnail is fine at tens of thousands of clips.

### M4.5: optional VLM captions

#### Added
- `shotseek captions export`: writes caption jobs for a collection's keyframes
  (`jobs.jsonl`, `prompt.txt`, `schema.json`, `README.txt`) to `data/caption_jobs/<collection>/`;
  `--missing-only --name SET` exports only keyframes a set lacks. shotseek never runs a model.
- `shotseek captions import RESULTS --name SET`: strict, line-by-line validation (known
  keyframe keys, allowed values, size and length caps, NFC text without control or
  bidirectional characters); bad lines go to `<file>.rejects.jsonl` with the reason;
  `--dry-run` checks without storing. Re-importing a name updates it.
- `shotseek captions list` and `captions drop NAME` (also removes the set's tags).
- Prompt v2 with a fingerprint (first 12 hex characters of its SHA-256) stored per set.
- Tags from captions: majority vote across a shot's keyframes for time, location and shot
  size (abstains on ties and "cannot tell"); content labels from caption words and subjects.
  Stored as tag model `captions:SET`, recomputed when the set changes.
- `search --tag-source clip|SET`; with one caption set in a collection its tags are the default,
  and the summary notes shots without captions.
- `search --with-captions [--caption-set SET]`: BM25 keyword ranking over captions (k1 1.5,
  b 0.75, best keyframe per shot) merged with CLIP's ranking by Reciprocal Rank Fusion (k 60);
  each result shows its rank in both lists.
- `evaluate --tags` also scores each caption set; `evaluate --holdout CSV` compares CLIP only,
  captions only and merged (mAP, Recall@5, best scores on queries with no answer).
- `data/queries_holdout.csv`: 18 queries written separately from the manifest (4 with no
  matching clip).
- README sections on captions and security.

#### Decided by measurement
- Caption tags (Qwen3.5-4B, 4-bit, thinking off) beat CLIP ViT-B/32 tags in every group on the
  demo set: time of day 100% vs 94%, interior/exterior 100% vs 91%, shot size 81% vs 67%,
  content mean F1 0.80 vs 0.72 (rule: 5 points or 0.05 F1). Prompt v2 was refined on the same
  clips, so these are optimistic.
- Thinking mode off: 1.2 s instead of 12.9 s per keyframe on 20 keyframes, with no overall
  accuracy gain.
- Merged caption search is **not** the default: on the held-out queries it scored mAP 0.896 vs
  0.915 for CLIP alone with ViT-B/32 (0.876 vs 0.894 with ViT-L/14); the rule required +0.05.
  The held-out queries will not be used for further tuning.

#### Changed
- Demo manifest corrections found while checking caption answers: one clip's hair colour,
  shot size and subjects, and the time of day of several clips (including two set to `na`).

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
