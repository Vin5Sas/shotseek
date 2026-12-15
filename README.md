# shotseek

[![CI](https://github.com/Vin5Sas/shotseek/actions/workflows/ci.yml/badge.svg)](https://github.com/Vin5Sas/shotseek/actions/workflows/ci.yml)

Semantic search over video footage: describe a shot in plain words ("a bonfire at night",
"a snowy forest") and find the matching shots in a folder of clips, with file names and
timecodes.

shotseek splits each clip into shots, saves representative keyframes, embeds them with
CLIP-family models, stores everything in SQLite, and searches the embeddings exactly with numpy.

> **Status: in development.** Ingest, indexing and text search work from the command line.
> Image queries, a Gradio UI and evaluation are next. See [Roadmap](#roadmap).

## What works today

- **Any folder of video, any file names.** Spaces, brackets, accents and nested folders are fine.
  shotseek never renames, moves or modifies your media; everything it creates goes under
  `data/cache/` and `data/index/`, named by content fingerprints.
- **Shot detection** with PySceneDetect's AdaptiveDetector (threshold 3.0, minimum shot 0.5 s),
  chosen by measuring several detectors against frame-exact answer keys
  (`notebooks/02_shot_detection.ipynb`).
- **Keyframes per shot:** about one per 10 s of shot, the sharpest frame near each target, stored
  with a 480-pixel short edge at JPEG quality 85 (both adjustable), plus small thumbnails.
- **Incremental ingest and indexing:** re-runs skip unchanged clips, notice renamed or moved
  files, re-process clips when settings change, and embed only keyframes without vectors.
- **Exact text search:** a query is embedded by CLIP and compared with every keyframe; results
  are ranked shots with timecodes. About 20 ms per million keyframes on an Apple M5 Pro.
- **Local models only:** weights are loaded from files already on disk (`.safetensors` only);
  shotseek never downloads a model.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), FFmpeg (`brew install ffmpeg` on macOS), and the
CLIP ViT-B/32 weights (see [Models](#models)).

```bash
git clone https://github.com/Vin5Sas/shotseek.git && cd shotseek
uv sync                                          # creates .venv with the locked dependencies
uv run shotseek doctor                           # checks Python, packages, device, ffmpeg, paths
uv run shotseek ingest --media /path/to/clips    # shots, keyframes and tables
uv run shotseek index --collection clips         # embeds keyframes, builds the search index
uv run shotseek search "a bonfire at night" --collection clips
```

A **collection** is one ingested folder, named after the folder by default (`clips` above).
Each collection has its own index in `data/index/<collection>/`. Re-running any command only
processes what changed.

## Commands

| Command | What it does |
|---|---|
| `shotseek doctor` | Check the environment: Python, packages, compute device, ffmpeg, paths |
| `shotseek probe --media DIR [--save]` | Resolution, frame rate, duration, orientation of every video |
| `shotseek shots --media DIR [--keyframes]` | Detect shots (quick check; nothing saved unless `--keyframes`) |
| `shotseek ingest --media DIR` | Incremental ingest: probe, shots, keyframes, tables |
| `shotseek index [--collection NAME] [--model NAME]` | Embed new keyframes and build the search index |
| `shotseek search "TEXT" [--collection NAME] [--top N]` | Ranked shots matching a description |
| `shotseek validate` | Check a manifest CSV against its schema and the clips on disk |
| `shotseek init-schema CSV` | Draft a schema from an existing CSV, for you to review |
| `shotseek make-shot-tests` | Build test sequences with known cuts, dissolves and fades |

Add `--help` to any command for its options. Useful ones:

- `ingest --keyframe-size 480 --jpeg-quality 85`: keyframe short edge and quality (smaller
  values save disk; changing them re-processes clips automatically).
- `index --compact` / `search --compact`: a float16 search matrix, half the disk and memory,
  a little slower.

Paths default to the project's `data/` folder and can be overridden with environment variables
(`SHOTSEEK_ROOT`, `SHOTSEEK_RAW`, `SHOTSEEK_MANIFEST`, `SHOTSEEK_MODEL`, ...).

## Models

| Name | Model | Vector size | Weights repository |
|---|---|---|---|
| `clip-b32` (default) | OpenCLIP ViT-B/32, LAION-2B | 512 | `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` |
| `clip-l14` | OpenCLIP ViT-L/14, LAION-2B | 768 | `laion/CLIP-ViT-L-14-laion2B-s32B-b82K` |

shotseek looks for weights in this order: a file given with `--weights PATH`; the Hugging Face
cache (`HF_HOME`); `$HF_HOME/manual/<repository name in lower case>/`. If the file is missing,
the error message prints the exact download command. Downloading is always your decision:

```bash
HF_HUB_OFFLINE=0 uv run hf download laion/CLIP-ViT-B-32-laion2B-s34B-b79K open_clip_model.safetensors
```

`search` uses the model given with `--model`, else `$SHOTSEEK_MODEL`, else the only model the
collection was indexed with. A collection can hold vectors from several models side by side.

## Project layout

```
shotseek/
  src/shotseek/        the package
    cli.py             command-line interface (Typer)
    config.py          paths and settings, overridable by environment variables
    media.py           finding videos, file-name normalisation, content fingerprints (clip_id)
    probe.py           ffprobe wrapper: exact frame rate, rotation, orientation, VFR
    shots.py           shot detection (PySceneDetect)
    keyframes.py       keyframe selection (sharpness), thumbnails, atomic JPEG writes (OpenCV)
    timecode.py        frames <-> seconds <-> SMPTE timecode, incl. drop-frame
    ingest.py          incremental ingest: per-clip records and the three tables
    embed.py           CLIP image/text embeddings from local .safetensors weights
    store.py           SQLite store, search matrix (exact numpy search), result lookup
    bench.py           search benchmark on random vectors (python -m shotseek.bench)
    manifest.py        schema-driven CSV validation
    synth.py           synthetic test sequences with known transitions
  tests/               pytest suite (generates its own test video; uses a fake model)
  notebooks/           exploration: 01 CLIP embeddings, 02 shot-detection comparison
  docs/                labelling guide
  data/                small committed files: demo manifest, schemas, shot-test answer keys
    raw/               your clips (not committed)
    cache/             keyframes, thumbnails, ingest records and tables (not committed)
    index/             per collection: shotseek.db (SQLite) + search matrices (not committed)
```

Everything under `cache/` and `index/` can be deleted and rebuilt from your videos.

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
- **CLIP sees the centre of wide frames only:** its preprocessing centre-crops a square, so
  about a fifth of each side of a 16:9 frame is ignored. Better handling is planned.
- **Clip fingerprints** read the file size plus the first and last MiB, so two files of identical
  size and identical ends but different middles would share an ID. This is very unlikely for
  camera footage.

## Development

```bash
uv sync                        # install, including dev tools
uv run pre-commit install      # run ruff and nbstripout automatically on each commit
uv run pytest -q               # tests (a real-model test runs only where the weights exist)
uv run ruff check . && uv run ruff format --check .
uv run python -m shotseek.bench   # search speed on random vectors; no downloads
```

To look inside an index: `sqlite3 data/index/<collection>/shotseek.db ".schema"`.

CI (GitHub Actions) runs the same pre-commit checks and the test suite on every push.
Commit messages: `M<n>: ...` for milestone work, `chore: ...` for housekeeping.
See [CHANGELOG.md](CHANGELOG.md) for progress by milestone.

## Roadmap

- [x] M0 project skeleton
- [x] M1 CLIP embeddings exploration
- [x] M2 ingest: shot detection, keyframes, incremental tables
- [x] M3 index and text search: SQLite, exact numpy search, local models
- [ ] M4 smarter queries: image queries, negative terms, zero-shot tags
- [ ] M5 Gradio UI and search across collections
- [ ] M6 evaluation: Recall@K / mAP across CLIP and SigLIP models
- [ ] M7 release: demo, docs, Colab notebook

## Licence

MIT, see [LICENSE](LICENSE). The demo footage keeps its own licences (see Data and licences).