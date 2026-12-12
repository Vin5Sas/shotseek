# shotseek

Semantic search over video footage: describe a shot in plain words ("a bonfire at night",
"handheld street at dusk") or show an example image, and find the matching shots in a folder
of clips.

shotseek splits each clip into shots, saves representative keyframes, embeds them with
CLIP-family models, and searches the embeddings with FAISS.

> **Status: in development.** Ingest (shot detection and keyframes) works. Indexing, search,
> the Gradio UI and evaluation are next. See [Roadmap](#roadmap).

## What works today

- **Any folder of video, any file names.** Spaces, brackets, accents and nested folders are fine.
  shotseek never renames, moves or modifies your media; everything it creates goes under
  `data/cache/` and is named by a content fingerprint.
- **Shot detection** with PySceneDetect's AdaptiveDetector (threshold 3.0, minimum shot 0.5 s),
  chosen by measuring several detectors against frame-exact answer keys
  (`notebooks/02_shot_detection.ipynb`).
- **Keyframes per shot:** about one per 10 s of shot, the sharpest frame near each target,
  plus small thumbnails.
- **Incremental ingest:** re-runs skip unchanged clips, notice renamed or moved files, and
  re-process clips when settings change.
- **Tidy output tables:** `clips.csv`, `shots.csv`, `keyframes.csv`, linked by `clip_id`,
  with exact frame numbers, seconds and SMPTE timecode (drop-frame aware).

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) and FFmpeg (`brew install ffmpeg` on macOS).

```bash
git clone <repo-url> shotseek && cd shotseek
uv sync                                   # creates .venv with the locked dependencies
uv run shotseek doctor                    # checks Python, packages, device, ffmpeg and paths
uv run shotseek ingest --media /path/to/your/clips
```

Results land in `data/cache/ingest/<folder name>/`. Run the same command again and only new or
changed clips are processed.

## Commands

| Command | What it does |
|---|---|
| `shotseek doctor` | Check the environment: Python, packages, compute device, ffmpeg, paths |
| `shotseek probe --media DIR [--save]` | Resolution, frame rate, duration, orientation of every video |
| `shotseek shots --media DIR [--keyframes]` | Detect shots (quick check; nothing saved unless `--keyframes`) |
| `shotseek ingest --media DIR` | Full incremental ingest: probe, shots, keyframes, tables |
| `shotseek validate` | Check a manifest CSV against its schema and the clips on disk |
| `shotseek init-schema CSV` | Draft a schema from an existing CSV, for you to review |
| `shotseek make-shot-tests` | Build test sequences with known cuts, dissolves and fades |

Add `--help` to any command for its options. Paths default to the project's `data/` folder and
can be overridden with environment variables (`SHOTSEEK_ROOT`, `SHOTSEEK_RAW`,
`SHOTSEEK_MANIFEST`, ...).

## Project layout

```
shotseek/
  src/shotseek/        the package
    cli.py             command-line interface (Typer)
    config.py          paths and settings, overridable by environment variables
    media.py           finding videos, file-name normalisation, content fingerprints (clip_id)
    probe.py           ffprobe wrapper: exact frame rate, rotation, orientation, VFR
    shots.py           shot detection (PySceneDetect)
    keyframes.py       keyframe selection (sharpness) and thumbnails (OpenCV)
    timecode.py        frames <-> seconds <-> SMPTE timecode, incl. drop-frame
    ingest.py          incremental ingest: per-clip records and the three tables
    manifest.py        schema-driven CSV validation
    synth.py           synthetic test sequences with known transitions
  tests/               pytest suite (generates its own test video with FFmpeg)
  notebooks/           exploration: 01 CLIP embeddings, 02 shot-detection comparison
  docs/                labelling guide
  data/                small committed files: demo manifest, schemas, shot-test answer keys
    raw/               your clips (not committed)
    cache/             everything shotseek generates (not committed, safe to delete)
```

## Data and licences

The demo set uses clips under the Pexels licence and excerpts from Blender Foundation open
films (*Spring*, CC BY 4.0; *Tears of Steel*, CC BY 3.0), credited in
`data/shot_tests_real.csv`. Media files are not committed; the repository holds only
descriptions, schemas and answer keys. Clips with unknown licences are never included.

## Known limits

- **Dissolves** are not detected (each frame changes too little). A dedicated model such as
  TransNetV2 is a possible future option.
- **Cuts between very similar shots** (e.g. one bonfire to another) can be missed.
- **Dips to black** are off by default, because night skies and fireworks cause false cuts;
  enable with `--detect-fades`.
- **Clip fingerprints** read the file size plus the first and last MiB, so two files of identical
  size and identical ends but different middles would share an ID. This is very unlikely for
  camera footage.

## Development

```bash
uv sync                        # install, including dev tools
uv run pre-commit install      # run ruff and nbstripout automatically on each commit
uv run pytest -q               # tests
uv run ruff check . && uv run ruff format --check .
```

CI (GitHub Actions) runs the same pre-commit checks and the test suite on every push.
Commit messages: `M<n>: ...` for milestone work, `chore: ...` for housekeeping.
See [CHANGELOG.md](CHANGELOG.md) for progress by milestone.

## Roadmap

- [x] M0 project skeleton
- [x] M1 CLIP embeddings exploration
- [x] M2 ingest: shot detection, keyframes, incremental tables
- [ ] M3 index: embeddings in FAISS, metadata in SQLite, incremental
- [ ] M4 smarter queries: image queries, negative terms, zero-shot tags
- [ ] M5 CLI search and Gradio UI
- [ ] M6 evaluation: Recall@K / mAP across CLIP and SigLIP models
- [ ] M7 release: demo, docs, Colab notebook
