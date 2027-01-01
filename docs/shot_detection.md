# Shot detection and the cut check

shotseek splits each clip into shots with PySceneDetect's AdaptiveDetector (threshold
3.0, shots at least 0.5 s), chosen in `notebooks/02_shot_detection.ipynb`.

## The cut check (M7)

The detector reacts to any sudden change of the picture, so camera flashes, strobes,
beacons and lighthouses, disco lights, old-film flicker or a timelapse can look like
cuts: one 13-second timelapse came out as 26 shots. Real cuts change *what is in the
frame*; those effects mostly change *brightness or motion* in the same scene.

So after detection each cut is checked by comparing frames on both sides of it. Each
frame is shrunk to 64x36, blurred, and scaled to remove brightness and contrast;
their correlation (1 = same structure, about 0 = unrelated) is the score. Two
comparisons must both say "same scene" before a cut is dropped:

- **near**: the frames just before the cut against each of the next few frames (up
  to 0.25 s), taking the best match. Skipping a few frames steps over a flash, and
  comparing close frames keeps camera motion from lowering the score.
- **far**: a frame a little further out on each side (up to 0.25 s, never past the
  neighbouring cuts) must still be alike (0.5 or more). This protects a real cut that
  the detector marked a frame or two late, behind a flash or strobe, and the middle of
  a dissolve, where the nearest frames look alike but the further ones don't.

The bars for the near score:

- **A lone cut** is dropped only when the frames are almost identical (0.95 or more).
  A flash or flicker scores about 0.99; two look-alike shots (a bonfire cut to another
  bonfire) score about 0.7-0.9 and are kept.
- **A burst**, three or more shots under a second in a row (the pattern of a timelapse
  or strobe), gets a looser bar (0.70) if it looks like one scene as a whole: its
  typical cut must pass that bar too. A fast montage cuts between unrelated pictures,
  so it keeps the strict bar, even where two of its shots look alike.
- **When frames can't be read or compared** (a frame that is all black or white), the
  cut is kept. An extra shot does less harm than two real shots merged into one.

`--no-cut-check` on `shotseek shots` and `shotseek ingest` keeps every detected cut.

After updating shotseek, the next sync detects shots again for every clip (the
detection settings changed). Clips whose shots don't change keep their keyframes.

## Checking that nothing got worse

```bash
uv run shotseek make-shot-tests          # build the generated test sequences
uv run shotseek shot-check               # run old (no check) and new side by side
uv run shotseek shot-check --details     # also list every test with misses or drops
```

Footage it uses (each part optional):

| Kind | Where | Right answer |
|---|---|---|
| generated | `data/shot_tests/synth/` | exact frames in each `*.cuts.json` |
| real | `data/shot_tests/real/` | cut times in `data/shot_tests_real.csv` |
| one-shot | `data/shot_tests/single/` and the raw clips | no cuts at all |

The generated sequences include segments with effects that must **not** become cuts
(`effect = "flash" | "strobe" | "flicker" | "pulse" | "speedup"` in
`data/shot_tests_synth.spec.toml`; see `src/shotseek/synth.py`). To test your own
tricky clips (a timelapse, a disco, a lighthouse), copy them into
`data/shot_tests/single/`: no labelling needed, the right answer is "one shot".

The verdict: **SAFE** (no real cut lost, fewer false cuts), **NOT SAFE** (lists every
real cut that is now missed; the command exits with code 2), **NO CHANGE** or
**CAREFUL** (no cut lost, but more false cuts).
