# shotseek

[![CI](https://github.com/Vin5Sas/shotseek/actions/workflows/ci.yml/badge.svg)](https://github.com/Vin5Sas/shotseek/actions/workflows/ci.yml)

Semantic search over video footage: describe a shot in plain words ("a bonfire at night",
"a snowy forest") and find the matching shots in a folder of clips, with file names and
timecodes.

shotseek splits each clip into shots, saves representative keyframes, embeds them with
CLIP-family models, stores everything in SQLite, and searches the embeddings exactly with numpy.

> **Status: in development.** Ingest, indexing, text and image search, exclusions,
> automatic tags and optional captions from a vision-language model work from the command
> line. Library management, a Gradio UI and a larger
> evaluation are next. See [Roadmap](#roadmap).

## What works today

- **Any folder of video, any file names.** Spaces, brackets, accents and nested folders are fine.
  shotseek never renames, moves or modifies your media; everything it creates goes under
  `data/cache/` and `data/index/`, named by content fingerprints.
- **Shot detection** with PySceneDetect's AdaptiveDetector (threshold 3.0, minimum shot 0.5 s),
  chosen by measuring several detectors against frame-exact answer keys
  (`notebooks/02_shot_detection.ipynb`).
- **Keyframes per shot:** about one per 10 s of shot, the sharpest frame near each target, stored
  with a 480-pixel short edge at JPEG quality 85 (both adjustable), plus small thumbnails.
- **The whole frame is seen:** CLIP models take square images, so wide frames are covered by
  overlapping squares (three for 16:9) whose vectors are averaged (`multicrop`, the default).
- **Incremental ingest and indexing:** re-runs skip unchanged clips, notice renamed or moved
  files, re-process clips when settings change, and embed only keyframes without vectors.
- **Exact search:** a query is compared with every keyframe; results are ranked shots with
  timecodes. About 20 ms per million keyframes on an Apple M5 Pro.
- **Queries in plain words, pictures or examples:** a description, things to exclude
  (`-word` or `--not`), one or more example images (`--image`), or a previous result
  (`--like`), in any combination.
- **Automatic tags:** every shot is tagged for time of day, interior/exterior, shot size and
  common content (fire, water, vehicle, ...) without training, and searches can be limited to
  tags (`--tag night`). The vocabulary is a plain text file you can edit.
- **Optional captions from any vision-language model:** export caption jobs, caption the
  keyframes with a tool of your choice, import the answers. shotseek never runs the model
  itself; captions improve the tags and can be searched by keyword (see [Captions](#captions-optional)).
- **No labelling required:** tags come from CLIP or from captions; the hand-labelled manifest
  is only for measuring quality.
- **Measured defaults:** `shotseek evaluate` scores search and tags against a labelled
  manifest; settings such as the crop method and the exclusion weight were chosen this way.
- **Local models only:** weights are loaded from files already on disk (`.safetensors` only);
  shotseek never downloads a model and makes no network connections (see [Security](#security)).

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/), FFmpeg (`brew install ffmpeg` on macOS), and the
CLIP ViT-B/32 weights (see [Models](#models)).

```bash
git clone https://github.com/Vin5Sas/shotseek.git && cd shotseek
uv sync                                          # creates .venv with the locked dependencies
uv run shotseek doctor                           # checks Python, packages, device, ffmpeg, paths
uv run shotseek ingest --media /path/to/clips    # shots, keyframes and tables
uv run shotseek index --collection clips         # embeds keyframes, tags shots, builds the index
uv run shotseek search "a bonfire at night" --collection clips
```

A **collection** is one ingested folder, named after the folder by default (`clips` above).
Each collection has its own index in `data/index/<collection>/`. Re-running any command only
processes what changed.

## Searching

```bash
shotseek search "a dog on a beach"                      # a description
shotseek search "city at night -fire -\"street light\""  # exclude words or quoted phrases
shotseek search "a city skyline" --not "fire, smoke"     # the same, as a separate field
shotseek search --image ref.jpg --image ref2.png         # shots like these pictures
shotseek search --like clip.mp4@3                        # shots like shot 3 of a result
shotseek search "city lights" --tag night --tag ext      # only shots tagged night AND ext
```

- All parts of a query count equally: the description, the images (averaged) and the
  `--like` examples. Exclusions lower the score of shots that match them
  (score = match - 0.5 x best exclusion match; `--not-weight` changes the 0.5).
- A `-` only excludes at the start of a word, so `close-up` and `sci-fi` are left alone.
- Short descriptions (8 words or fewer) are also embedded as caption-style sentences
  ("a photo of ...") and averaged; `--no-templates` turns this off.
- `--like` uses the stored vectors of that shot (no model needed) and leaves the example
  out of the results; `--keep-example` keeps it.
- Images are checked before decoding (100 megapixel limit), rotated by their EXIF
  orientation and shrunk to a 480-pixel short edge, so large photos are safe to use.

## Automatic tags

`shotseek index` tags every shot with the model it indexes. Labels are described by short
phrases, and CLIP compares each keyframe with them, so no training is involved:

| Group | Labels | Rule |
|---|---|---|
| `time` | `day`, `night`, `twilight` | one label, or none if the best is below 60% |
| `location` | `int`, `ext` | one label, or none if the best is below 60% |
| `shot_size` | `ecu`, `cu`, `ms`, `ws`, `ews` | one label, or none if the best is below 40% |
| `content` | `person`, `animal`, `vehicle`, `fire`, `water`, `snow`, `sky`, `building`, `food`, `tree`, `flower`, `city` | any number; each must beat a generic "a photo" phrase |

```bash
shotseek tags --model clip-b32        # each shot's tags with their probabilities
shotseek tags --init                  # write the vocabulary to data/tags.toml to edit
shotseek index                        # after an edit: re-tags in seconds, no re-embedding
```

Tags are stored with their probabilities, so `shotseek evaluate --tags` can also show how
accuracy changes at other cut-offs without re-indexing. On the 35-clip demo set
(ViT-B/32): time of day 94% correct, interior/exterior 91%, content labels mean F1 0.72,
shot size 67% (after the M4.5 label corrections). Captions from a vision-language model do
better on every group (next section). See [Known limits](#known-limits).

## Captions (optional)

A vision-language model (VLM) can look at each keyframe and answer a few fixed questions:
a one-sentence caption, time of day, interior/exterior, shot size and the main subjects.
shotseek does **not** run the model. It exchanges plain files with whatever tool you use:

```bash
shotseek captions export                          # jobs.jsonl, prompt.txt, schema.json, README.txt
                                                  # in data/caption_jobs/<collection>/
# ...caption the jobs with any tool, one JSON answer per line (see the exported README.txt)...
shotseek captions import results.jsonl --name qwen3.5-4b --dry-run   # check only
shotseek captions import results.jsonl --name qwen3.5-4b             # store as a named set
shotseek captions list                            # caption sets in this collection
shotseek captions drop qwen3.5-4b                 # remove a set and its tags
```

- **Strict import:** every line is checked (known keyframe, allowed values, length limits, no
  control or hidden direction characters). Bad lines go to `<file>.rejects.jsonl` with the
  reason; the rest are stored. Caption text is stored and shown as text, never executed.
- **Named sets:** several captioners (or prompt versions) can coexist and be compared;
  `export --missing-only --name SET` exports only what a set lacks.
- **Tags from captions:** answers are combined per shot by majority vote (abstaining on ties
  and on "cannot tell"). With one caption set in a collection, `--tag` uses its tags;
  `--tag-source clip|SET` chooses explicitly.
- **Keyword search:** `search "TEXT" --with-captions` also ranks shots by caption keywords
  (BM25) and merges both rankings by rank (Reciprocal Rank Fusion). It is **off by default**
  because it did not beat CLIP alone (below).

Measured on the 35-clip demo set with Qwen3.5-4B (4-bit, run locally with mlx-vlm on an M5 Pro,
about 1.3 s per keyframe), prompt v2:

| Tags | CLIP ViT-B/32 | Qwen3.5-4B captions |
|---|---|---|
| Time of day | 94% (97% of shots tagged) | 100% (91% tagged) |
| Interior/exterior | 91% | 100% (97% tagged) |
| Shot size | 67% | 81% (91% tagged) |
| Content labels, mean F1 | 0.72 | 0.80 |

Search on 18 held-out queries written separately (`shotseek evaluate --holdout
data/queries_holdout.csv`), mAP over the 14 with answers:

| | CLIP only | Captions only | Merged |
|---|---|---|---|
| ViT-B/32 | **0.915** | 0.690 | 0.896 |
| ViT-L/14 | **0.894** | 0.690 | 0.876 |

The rule, fixed before the test, was to make merging the default only if it beat CLIP alone
by 0.05 mAP. It didn't: keywords miss synonyms ("animal" vs "giraffe") and match unhelpful
shared words. So captions are used where they help, as filters, and CLIP does the ranking.
The prompt was refined on these same 35 clips, so the tag numbers are somewhat optimistic;
the M7 evaluation re-tests on new clips.

## Commands

| Command | What it does |
|---|---|
| `shotseek doctor` | Check the environment: Python, packages, compute device, ffmpeg, paths |
| `shotseek probe --media DIR [--save]` | Resolution, frame rate, duration, orientation of every video |
| `shotseek shots --media DIR [--keyframes]` | Detect shots (quick check; nothing saved unless `--keyframes`) |
| `shotseek ingest --media DIR` | Incremental ingest: probe, shots, keyframes, tables |
| `shotseek index [--collection NAME] [--model NAME]` | Embed new keyframes, tag shots, build the search index |
| `shotseek search ["TEXT"] [--image P] [--like C] [--tag T] [--with-captions]` | Ranked shots matching a query (see [Searching](#searching)) |
| `shotseek tags [--init]` | Show each shot's tags, or write an editable vocabulary |
| `shotseek evaluate [--exclusions] [--tags] [--holdout CSV]` | Score search (Recall@K, MRR), exclusions (mAP), tags, or CLIP vs captions on held-out queries |
| `shotseek captions export\|import\|list\|drop` | Exchange caption files with a VLM tool of your choice (see [Captions](#captions-optional)) |
| `shotseek validate` | Check a manifest CSV against its schema and the clips on disk |
| `shotseek init-schema CSV` | Draft a schema from an existing CSV, for you to review |
| `shotseek make-shot-tests` | Build test sequences with known cuts, dissolves and fades |

Add `--help` to any command for its options. Useful ones:

- `ingest --keyframe-size 480 --jpeg-quality 85`: keyframe short edge and quality (smaller
  values save disk; changing them re-processes clips automatically).
- `index --crop center|pad|multicrop`: how keyframes are shown to the model (default
  `multicrop`).
- `index --compact` / `search --compact`: a float16 search matrix, half the disk and memory,
  a little slower.

Paths default to the project's `data/` folder and can be overridden with environment variables
(`SHOTSEEK_ROOT`, `SHOTSEEK_RAW`, `SHOTSEEK_MANIFEST`, `SHOTSEEK_MODEL`, `SHOTSEEK_TAGS`, ...).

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

A collection can hold vectors from several models and crop methods side by side, stored as
**variants** named `<model>+<crop>` (`clip-b32+multicrop`; a plain `clip-b32` is the centre
crop). `search` uses `--model` (and `--crop`), else `$SHOTSEEK_MODEL`, else the collection's
only model, preferring the default crop; when several remain it asks you to choose.

How the default crop was chosen (`shotseek evaluate`, 35 descriptions, ViT-B/32):
`multicrop` and `center` tie at Recall@1 0.97 / MRR 0.986, `pad` scores 0.94 / 0.967.
`multicrop` is the default because it sees the edges of wide frames; this small set is
nearly saturated, so the comparison will be repeated on harder queries.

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
    embed.py           CLIP embeddings from local .safetensors weights, crop methods, safe image loading
    query.py           query parsing (-word exclusions), prompt templates, combining query parts
    tags.py            zero-shot tag vocabulary and tagging
    captions.py        caption job export, strict result import, tags from captions, BM25, RRF
    store.py           SQLite store, tags, search matrix (exact numpy search), result lookup
    evaluate.py        Recall@K, MRR, mAP, exclusion and tag evaluation
    bench.py           search benchmark on random vectors (python -m shotseek.bench)
    manifest.py        schema-driven CSV validation
    synth.py           synthetic test sequences with known transitions
  tests/               pytest suite (generates its own test video; uses a fake model)
  notebooks/           exploration: 01 CLIP embeddings, 02 shot-detection comparison
  docs/                labelling guide
  data/                small committed files: demo manifest, held-out queries, schemas, shot-test answer keys
    raw/               your clips (not committed)
    cache/             keyframes, thumbnails, ingest records and tables (not committed)
    index/             per collection: shotseek.db (SQLite) + search matrices (not committed)
    caption_jobs/      exported caption jobs (not committed: they hold absolute paths)
    tags.toml          your edited tag vocabulary, if any (not committed)
```

Everything under `cache/` and `index/` can be deleted and rebuilt from your videos.

## Security

shotseek is meant to be safe to point at any folder and to run on a studio machine.

- **Offline:** shotseek makes no network connections. Models are read from local
  `.safetensors` files only (no pickled code); downloads are always commands you run yourself.
- **Your media is read-only:** files are never renamed, moved or modified, and file names
  are never passed through a shell.
- **Imported files are data:** caption results, manifests and images are size-limited and
  validated before use; nothing in them is ever executed.
- **If you run a captioning server** for `captions export`: bind it to this machine only
  (`--host 127.0.0.1`, many servers default to all networks), require an API key (browser
  pages can otherwise reach local servers), keep it in its own project environment, and stop
  it when you are done. Verify downloaded weights against the published SHA-256.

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
- **Exclusions lower scores, they don't filter:** a shot that matches the description very
  well can still appear with a little of the excluded thing in it. Use `--tag` for hard
  limits on time of day or location.
- **CLIP shot-size tags are unreliable** (about 60% correct): CLIP learned from image captions,
  which rarely name the framing. No cut-off reaches 80% while still tagging most shots.
  Caption tags do better (81%).
- **CLIP always guesses time of day:** for studio or windowless shots with no visible time of
  day, it still picks day, night or twilight, often confidently. Caption tags can answer
  "cannot tell" and abstain.
- **Caption keyword search matches words, not meaning:** "animal" does not find a caption
  that says "giraffe", and a common shared word can lift a wrong shot. Hence it is opt-in.
- **Some content labels are weak:** `person` finds about a third of the shots with people
  (small or partial figures are missed); `flower` has only one example in the demo set, so
  it is not measured yet.
- **Small evaluation set:** 35 clips. Differences of one or two clips (for example between
  ViT-B/32 and ViT-L/14) are not meaningful; a larger set is planned.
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
Commit messages: `feat: ...` for features, `fix: ...` for corrections, `chore: ...` for
housekeeping. See [CHANGELOG.md](CHANGELOG.md) for progress by milestone.

## Roadmap

- [x] M0 project skeleton
- [x] M1 CLIP embeddings exploration
- [x] M2 ingest: shot detection, keyframes, incremental tables
- [x] M3 index and text search: SQLite, exact numpy search, local models
- [x] M4 smarter queries: whole-frame crops, exclusions, image and example queries, automatic tags
- [x] M4.5 optional captions from any vision-language model: file exchange, strict import,
  caption tags, keyword search (measured; opt-in)
- [ ] M5 library management: several folders searched together, ignore rules, sync, a
  `shotseek.toml` settings file (default model, tag sources)
- [ ] M6 Gradio UI (local only)
- [ ] M7 evaluation and a calibration bench: harder queries, compare models, crops and caption
  sets on your own sample and apply the winners; CLIP vs SigLIP 2; caption text embeddings
- [ ] M8 release: demo, docs, Colab notebook

After the first release: live captioning from a local server, video-clip queries, and search
by spoken dialogue.

## Licence

MIT, see [LICENSE](LICENSE). The demo footage keeps its own licences (see Data and licences).
