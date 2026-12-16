# Labeling guide

How clips in `data/demo_manifest.csv` are described and labelled. These labels are
the ground truth for evaluation (M7) and the filters stored in the index (M3/M4),
so they must be consistent.

## Columns

| Column | Content |
|---|---|
| `filename` | `<source>_<id>.mp4`, id taken from the source page URL |
| `source` | `pexels` |
| `source_url` | page URL of the clip |
| `author` | exactly as shown on the source page |
| `license` | `Pexels License` |
| `description` | 1-3 sentences, under ~50 words, most important first |
| `time` | one value, see below |
| `location` | one value |
| `shot_size` | one value |
| `camera` | one value |
| `speed` | one value |
| `subjects` | 2-6 values, `;`-separated |
| `label_source` | `manual` or `vlm_reviewed` |

## Fixed categories (exactly one value each)

| Column | Values |
|---|---|
| `time` | `day`, `twilight` (dawn or dusk, low sun or blue hour), `night`, `na` (no visible evidence) |
| `location` | `int`, `ext` |
| `shot_size` | `ecu` (extreme close-up / macro), `cu`, `ms`, `ws`, `ews` (extreme wide / aerial) |
| `camera` | `static`, `handheld`, `pan`, `tilt`, `zoom`, `dolly`, `tracking`, `drone` |
| `speed` | `rt` (real time), `slowmo`, `timelapse` |

Time rules:

- Label `day`, `twilight` or `night` only when the frame shows evidence: daylight or sky,
  a window (also in reflections, e.g. catchlights in eyes), or a dark exterior behind glass.
- `na`: no visible evidence of time of day (e.g. a studio macro shot or a windowless interior).

Camera rules:

- Pick the dominant move.
- `zoom` = focal length changes, no parallax. `dolly` = camera moves toward or away,
  foreground and background shift relative to each other (parallax).
- Direction (in / out / left / right) goes in the description.

## Subjects

- Lowercase, singular, concrete and visible in the frames: `dog`, `fire`, `building`.
- Specific plus general where useful: `sheep;animal`, `motorbike;vehicle`.
- No moods, abstractions, colours or seasons (`nature`, `season`, `blue`, `technology`).

## Descriptions

- Describe what a frame shows: subjects, actions, colours, lighting, framing, background.
- No mood or marketing words (`serene`, `stunning`), no information only the source page knows.
- Keep under ~50 words: CLIP's text encoder reads about 77 tokens and silently truncates the rest.

## Computed later by script (do not fill by hand)

Resolution, fps, duration, orientation, number of shots, colour vs monochrome, sharpness.

## Machine-readable version

These rules are enforced by `uv run shotseek validate`, which reads them from
`data/demo_manifest.schema.toml`. The validator itself is generic: another
dataset can use its own columns and vocabulary by writing its own schema file
and pointing `SHOTSEEK_SCHEMA` (or `--schema`) at it. When a rule here changes,
change the schema in the same commit.
