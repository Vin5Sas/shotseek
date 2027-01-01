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
- **group questions**: words shared by several titles ("butterfly", "jewelry") become
  questions with several right answers: every clip whose title has the word. When a
  word only ever appears in the same two-word phrase ("prayer flags"), the phrase is
  the question; words naming a setting rather than a subject (window, sunlight,
  holding...) are left out. Scored
  with **mAP** (mean average precision): for each group, the precision at the
  position of every right clip, averaged. It rewards putting *all* the right clips
  near the top, which single-answer questions can't measure. Vague words (video,
  close, beautiful...) and words naming more than 20% of the clips are left out.
- **phrasing**: for each shot, the short and the specific query should agree. Top-10
  overlap is the share of clips the two top-10 lists have in common; "same first
  clip" is how often both put the same clip first.
- **images**: sampled keyframes are made darker, cropped to the middle 60%, or shrunk
  to a quarter and compressed hard. Each edited copy should still find its own clip.
  The copies live in a temporary folder and are deleted straight away.
- **your judgments**: every query you judged is run again: how many of your 👍 clips
  are still in the top 10, and how many 👎 clips are.

## The verdict

Every report starts with **What this run says**: the findings in plain words (how
often the right clip comes first, what kind of misses they are, how well whole
groups are found, your 👍/👎, robustness), with a caution where a source flatters
the scores. The app's **How to read this** button explains every number.

When two runs are compared, each measure gets a label:

- **better** or **worse**: the change holds when the same questions are drawn at
  random, with replacement, 2000 times (a *paired bootstrap*): the middle 95% of
  those averages lies entirely on one side of zero;
- **no real difference**: it could be chance (with 100 questions, one question is
  worth 1%);
- **too few to tell**: under 10 shared questions.

Questions are paired by their wording and where they came from, so only questions
both runs asked count. The **Overall** line sums up: BETTER (adopt it), WORSE (keep
the old), MIXED (decide by what matters most for your footage) or NO REAL
DIFFERENCE (keep the faster or simpler setting). Runs saved before per-question
results were kept are compared without the noise test, and the report says so.

## Commands

```bash
uv run shotseek bench run --collection raw --collection pexels_mixed \
    --descriptions PATH/bench_descriptions.jsonl --titles PATH/titles.csv
uv run shotseek bench runs              # saved runs, newest first
uv run shotseek bench show RUN_FILE     # one run again, with its misses
uv run shotseek bench compare OLD NEW   # two runs side by side
```

`compare` warns when two runs were not asked the same questions on the same clips
(different collections, or a question file that changed): their numbers don't
compare directly.

## In the app (Dev mode)

Settings → Developer → **Dev mode** shows the **Bench** tab and adds 👍/👎 to the
result details on the Search tab. Off by default; everyday searching never needs it.

- **👍/👎**: after a search with words only (no exclusions, images or Find similar),
  mark whether the selected result is a right answer for those words. Click again to
  take it back. Each click is one line in `data/bench/judgments.jsonl`.
- **Bench tab**: tick collections, pick the question files, Run test (the same
  `shotseek bench run`, in its own process, with Cancel). Saved runs are listed
  newest first; select one for its report, two to compare, Delete to remove.

Options: `--model` / `--crop` (default: what the first collection was indexed with),
`--manifest FILE` with `--query-column` / `--file-column`, `--images N` (0 skips the
image check), `--no-judgments`, `--no-templates`, `--misses N`, `--note TEXT`,
`--no-save`.

Every collection of a run must be indexed with the same model and crop. The order
collections are given in doesn't matter.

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
