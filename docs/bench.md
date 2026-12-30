# Test bench (M7)

`shotseek bench` measures how well search finds the right clip, on your own
collections, and keeps every run so settings can be compared fairly. It is a tool for
whoever sets shotseek up: end users never have to describe or tag anything.

## Where the questions come from

Each question has one right clip; every other clip of the chosen collections is a
distractor. Several independent sources are used, so no single one decides alone.

| Source | File | Written by |
|---|---|---|
| `desc_short`, `desc_specific`, `desc_full` | JSON Lines, one line per keyframe | a vision-language model, outside shotseek |
| `titles` | CSV with a title and a file name per row | people (e.g. the stock site's titles) |
| `manifest` | CSV with a description and a file name per row | you (the gold set) |
| judgments | `data/bench/judgments.jsonl` | your 👍/👎 in the app's Search tab (Dev mode) |

### Descriptions file

1. `shotseek captions export --collection NAME` lists the keyframes
   (`data/caption_jobs/NAME/jobs.jsonl`).
2. Describe each keyframe with any model. The prompt used during development:

   > Describe this video frame so a test can later check whether a search tool finds
   > it. Answer in JSON.
   > - description: one or two plain sentences about what is visible: main subject,
   >   action, setting, lighting. Mention what makes this shot different from similar
   >   shots.
   > - query_short: 2 to 4 words a person might type to find this shot.
   > - query_specific: one short phrase that names the most distinctive visible
   >   details, so it points to this shot rather than any similar one.
   >
   > Describe only what is visible. Do not guess places, names or brands. Do not
   > mention text, logos or watermarks.

3. Write one line per keyframe, keeping the job's `key`:

   ```json
   {"key": "<from jobs.jsonl>", "query_short": "dog on beach", "query_specific": "brown dog running into waves at sunset", "description": "..."}
   ```

Do **not** import this file with `shotseek captions import`: the bench reads it
directly. Imported as search captions, it would let the test read its own answers.

One keyframe per shot is used (the first in the file), so long shots do not count
more than short ones.

## Scores

Results are counted per clip (a clip's best shot stands for it), like the app's
"One result per clip" view.

- **Recall@K**: share of questions whose right clip is among the first K clips.
- **MRR** (mean reciprocal rank): the average of 1/position: 1st = 1, 2nd = 0.5,
  3rd = 0.33, never found = 0. One number that rewards finding the clip early.
- **phrasing**: for each shot, the short and the specific query should agree. Top-10
  overlap is the share of clips the two top-10 lists have in common; "same first
  clip" is how often both put the same clip first.
- **images**: sampled keyframes are made darker, cropped to the middle 60%, or shrunk
  to a quarter and compressed hard. Each edited copy should still find its own clip.
  The copies live in a temporary folder and are deleted straight away.
- **your judgments**: every query you judged is run again: how many of your 👍 clips
  are still in the top 10, and how many 👎 clips are.

## Commands

```bash
uv run shotseek bench run --collection raw --collection pexels_mixed \
    --descriptions PATH/bench_descriptions.jsonl --titles PATH/titles.csv
uv run shotseek bench runs              # saved runs, newest first
uv run shotseek bench show RUN_FILE     # one run again, with its misses
```

Options: `--model` / `--crop` (default: what the first collection was indexed with),
`--manifest FILE` with `--query-column` / `--file-column`, `--images N` (0 skips the
image check), `--no-judgments`, `--no-templates`, `--misses N`, `--note TEXT`,
`--no-save`.

Every collection of a run must be indexed with the same model and crop.

## Saved runs

Each run is a JSON file in `data/bench/runs/` (named by date, time and model), never
overwritten. It records the settings, which input files were used (name and SHA-256,
so a changed file is noticed), the scores and every miss. To remove runs, delete the
files; to remove everything the bench wrote, delete `data/bench/`.

## Safety

Input files are data only. Sizes (20 MB per file), line lengths and text are checked;
text with control or invisible direction characters is skipped; nothing in a file is
ever run. The bench reads your clips' index and keyframes and writes only under
`data/bench/` (plus the temporary folder for edited images).

## Fair testing

Tuning settings while looking at the same questions makes scores look better than
real use. Keep a final set of questions you never look at while tuning, and run it
once at the end.
