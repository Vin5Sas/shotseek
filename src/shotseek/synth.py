"""Build synthetic test sequences with known cut points (for shot detection).

A spec file (TOML) lists sequences; each sequence joins segments of existing
videos with hard cuts, dissolves or fades. ffmpeg scales every segment to one
frame size and frame rate (letterboxing or pillarboxing to keep the picture
whole), joins them, and this module writes the answer key next to each video:
the exact frame of every transition.

Spec format:

    [output]
    width = 1280
    height = 720
    fps = 25

    [[sequence]]
    name = "hard_cuts"
    segments = [
      { clip = "a.mp4", start = 1.0, duration = 2.5 },
      { clip = "b.mp4", start = 0.0, duration = 3.0, transition = "cut" },
      { clip = "c.mov", start = 2.0, duration = 3.0, transition = "dissolve", transition_duration = 1.0 },
    ]

`transition` describes how a segment begins:
  cut       the default; one frame is A, the next is B
  dissolve  A and B overlap and cross-fade for transition_duration seconds
  fade      dip to black: A fades out over the first half of
            transition_duration, B fades in over the second half (no overlap)
The first segment's transition is ignored. Clip paths are relative to the
media folder.

`effect` (optional) changes a segment's look without adding any cut, so the answer
key stays the same: a good detector must NOT find cuts inside it.
  flash     three short bursts of white light, like camera flashes
  strobe    two bright frames in every eight
  flicker   uneven brightness every frame, like old film
  pulse     sharp periodic light pulses, like a beacon or lighthouse
  speedup   played `speed` times faster (e.g. speed = 4), with a little motion
            blur, like a timelapse; the source must be duration x speed long
"""

import json
import shutil
import subprocess
import tomllib
from dataclasses import dataclass
from pathlib import Path

from shotseek.log import get_logger
from shotseek.probe import ProbeError, probe

log = get_logger(__name__)

TRANSITIONS = ("cut", "dissolve", "fade")
EFFECTS = ("none", "flash", "strobe", "flicker", "pulse", "speedup")
EFFECT_FILTERS = {  # applied after trimming, so t and n count from the segment start
    "flash": "eq=brightness=0.6:enable='between(t,0.8,0.88)+between(t,1.6,1.64)"
    "+between(t,2.2,2.28)'",
    "strobe": "eq=brightness=0.55:enable='lt(mod(n,8),2)'",
    "flicker": "eq=brightness='0.10*sin(2*PI*t*9)+0.12*(random(1)-0.5)':eval=frame",
    "pulse": "eq=brightness='0.5*pow(abs(sin(PI*t*0.9)),14)':eval=frame",
}


class SpecError(ValueError):
    """The spec file is invalid or refers to clips that cannot be used."""


@dataclass(frozen=True)
class Segment:
    clip: str
    start: float
    duration: float
    transition: str = "cut"
    transition_duration: float = 0.0
    effect: str = "none"
    speed: float = 1.0  # speedup only: how many times faster

    @property
    def source_duration(self) -> float:
        return self.duration * self.speed


@dataclass(frozen=True)
class Sequence:
    name: str
    segments: tuple[Segment, ...]


@dataclass(frozen=True)
class Spec:
    width: int
    height: int
    fps: int
    sequences: tuple[Sequence, ...]


def _whole_frames(seconds: float, fps: int) -> bool:
    frames = seconds * fps
    return abs(frames - round(frames)) < 1e-6


def parse_spec(data: dict) -> Spec:
    out = data.get("output", {})
    width, height, fps = (
        int(out.get("width", 1280)),
        int(out.get("height", 720)),
        int(out.get("fps", 25)),
    )
    if width % 2 or height % 2:
        raise SpecError("output width and height must be even numbers")
    sequences = []
    for i, seq in enumerate(data.get("sequence", []), start=1):
        name = seq.get("name") or f"sequence_{i}"
        raw = seq.get("segments", [])
        if len(raw) < 2 and not any(s.get("effect") for s in raw):
            raise SpecError(f"{name}: needs at least two segments (or an effect)")
        segments = []
        for j, s in enumerate(raw, start=1):
            try:
                seg = Segment(
                    clip=str(s["clip"]),
                    start=float(s.get("start", 0.0)),
                    duration=float(s["duration"]),
                    transition=str(s.get("transition", "cut")) if j > 1 else "cut",
                    transition_duration=float(s.get("transition_duration", 0.0))
                    if j > 1
                    else 0.0,
                    effect=str(s.get("effect", "none")),
                    speed=float(s.get("speed", 1.0)),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise SpecError(
                    f"{name} segment {j}: needs clip and duration ({exc})"
                ) from exc
            if seg.transition not in TRANSITIONS:
                raise SpecError(
                    f"{name} segment {j}: transition must be one of {', '.join(TRANSITIONS)}"
                )
            if seg.effect not in EFFECTS:
                raise SpecError(
                    f"{name} segment {j}: effect must be one of {', '.join(EFFECTS)}"
                )
            if not 1.0 <= seg.speed <= 32.0:
                raise SpecError(f"{name} segment {j}: speed must be 1 to 32")
            if seg.speed != 1.0 and seg.effect != "speedup":
                raise SpecError(f'{name} segment {j}: speed needs effect = "speedup"')
            if seg.duration <= 0 or seg.start < 0:
                raise SpecError(
                    f"{name} segment {j}: start must be >= 0 and duration > 0"
                )
            # Whole frames keep the answer key exact (no rounding guesses).
            if not _whole_frames(seg.duration, fps):
                raise SpecError(
                    f"{name} segment {j}: duration must be a whole number of frames at {fps} fps"
                )
            if not _whole_frames(seg.transition_duration, fps):
                raise SpecError(
                    f"{name} segment {j}: transition_duration must be whole frames at {fps} fps"
                )
            if seg.transition == "fade" and round(seg.transition_duration * fps) % 2:
                raise SpecError(
                    f"{name} segment {j}: a fade needs an even number of frames (half out, half in)"
                )
            if seg.transition != "cut":
                if seg.transition_duration <= 0:
                    raise SpecError(
                        f"{name} segment {j}: {seg.transition} needs transition_duration > 0"
                    )
                prev = segments[-1].duration
                if seg.transition_duration >= min(prev, seg.duration):
                    raise SpecError(
                        f"{name} segment {j}: transition longer than a neighbouring segment"
                    )
            segments.append(seg)
        sequences.append(Sequence(name=name, segments=tuple(segments)))
    if not sequences:
        raise SpecError("spec has no [[sequence]] entries")
    return Spec(width=width, height=height, fps=fps, sequences=tuple(sequences))


def load_spec(path: Path) -> Spec:
    try:
        with open(path, "rb") as f:
            return parse_spec(tomllib.load(f))
    except tomllib.TOMLDecodeError as exc:
        raise SpecError(f"{path.name}: not valid TOML: {exc}") from exc


def answer_key(seq: Sequence, fps: int) -> dict:
    """Frame positions of every segment and transition, in output frames.

    Times are rounded to whole frames at the output rate. A dissolve or fade
    occupies a range of frames; its 'frame' is the middle of that range.
    """
    segments, transitions = [], []
    end = 0.0  # running length of the output, in seconds
    for k, seg in enumerate(seq.segments):
        if k == 0:
            start = 0.0
        elif seg.transition == "cut":
            start = end
            transitions.append(
                {
                    "type": "cut",
                    "frame": round(start * fps),
                    "start_frame": round(start * fps),
                    "end_frame": round(start * fps),
                    "time_s": round(start, 3),
                }
            )
        elif seg.transition == "fade":
            start, half = end, seg.transition_duration / 2
            transitions.append(
                {
                    "type": "fade",
                    "frame": round(start * fps),
                    "start_frame": round((start - half) * fps),
                    "end_frame": round((start + half) * fps),
                    "time_s": round(start, 3),
                }
            )
        else:
            start = end - seg.transition_duration
            a, b = round(start * fps), round(end * fps)
            transitions.append(
                {
                    "type": seg.transition,
                    "frame": round((a + b) / 2),
                    "start_frame": a,
                    "end_frame": b,
                    "time_s": round((start + end) / 2, 3),
                }
            )
        end = start + seg.duration
        segments.append(
            {
                "clip": seg.clip,
                "clip_start_s": seg.start,
                "duration_s": seg.duration,
                "effect": seg.effect,
                "start_frame": round(start * fps),
                "end_frame": round(end * fps),
            }
        )
    return {
        "name": seq.name,
        "fps": fps,
        "total_frames": round(end * fps),
        "duration_s": round(end, 3),
        "segments": segments,
        "transitions": transitions,
    }


def ffmpeg_command(seq: Sequence, spec: Spec, media: Path, out: Path) -> list[str]:
    """Build one ffmpeg call: trim + normalise each segment, then join them."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise SpecError("ffmpeg not found on PATH")
    w, h, fps = spec.width, spec.height, spec.fps
    cmd = [exe, "-v", "error", "-y"]
    for seg in seq.segments:
        cmd += [
            "-ss",
            f"{seg.start}",
            "-t",
            f"{seg.source_duration}",
            "-i",
            str((media / seg.clip).resolve()),
        ]
    parts = []
    for i, seg in enumerate(seq.segments):
        faster = f"setpts=PTS/{seg.speed}," if seg.effect == "speedup" else ""
        blur = ",tmix=frames=3" if seg.effect == "speedup" else ""
        look = f",{EFFECT_FILTERS[seg.effect]}" if seg.effect in EFFECT_FILTERS else ""
        parts.append(
            f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,setsar=1,{faster}fps={fps},"
            f"format=yuv420p{blur},"
            f"trim=duration={seg.duration},setpts=PTS-STARTPTS{look},settb=1/{fps}[s{i}]"
        )
    current, length = "[s0]", seq.segments[0].duration
    for i, seg in enumerate(seq.segments[1:], start=1):
        label = f"[j{i}]"
        if seg.transition == "cut":
            parts.append(f"{current}[s{i}]concat=n=2:v=1:a=0,settb=1/{fps}{label}")
            length += seg.duration
        elif seg.transition == "fade":
            half = seg.transition_duration / 2
            parts.append(
                f"{current}fade=t=out:st={length - half:.6f}:d={half:.6f}[o{i}]"
            )
            parts.append(f"[s{i}]fade=t=in:st=0:d={half:.6f}[n{i}]")
            parts.append(f"[o{i}][n{i}]concat=n=2:v=1:a=0,settb=1/{fps}{label}")
            length += seg.duration
        else:
            offset = length - seg.transition_duration
            parts.append(
                f"{current}[s{i}]xfade=transition=fade"
                f":duration={seg.transition_duration}:offset={offset:.6f},settb=1/{fps}{label}"
            )
            length = offset + seg.duration
        current = label
    cmd += [
        "-filter_complex",
        ";".join(parts),
        "-map",
        current,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-r",
        str(fps),
        str(out),
    ]
    return cmd


def check_clips(seq: Sequence, media: Path) -> None:
    """Every segment must fit inside its source clip."""
    for j, seg in enumerate(seq.segments, start=1):
        path = media / seg.clip
        if not path.is_file():
            raise SpecError(f"{seq.name} segment {j}: clip not found: {path}")
        try:
            info = probe(path)
        except ProbeError as exc:
            raise SpecError(f"{seq.name} segment {j}: {exc}") from exc
        if seg.start + seg.source_duration > info.duration_s + 1e-3:
            raise SpecError(
                f"{seq.name} segment {j}: {seg.clip} is {info.duration_s:.2f} s long; "
                f"start {seg.start} + {seg.source_duration:g} s goes past the end"
            )


def build(spec: Spec, media: Path, out_dir: Path) -> list[Path]:
    """Render every sequence and write <name>.mp4 + <name>.cuts.json. Returns the JSON paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for seq in spec.sequences:
        check_clips(seq, media)
        video = out_dir / f"{seq.name}.mp4"
        result = subprocess.run(
            ffmpeg_command(seq, spec, media, video),
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SpecError(
                f"{seq.name}: ffmpeg failed: {result.stderr.strip()[-400:]}"
            )
        key = answer_key(seq, spec.fps)
        key["video"] = video.name
        key["size"] = [spec.width, spec.height]
        cuts = out_dir / f"{seq.name}.cuts.json"
        cuts.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")
        log.info(
            "%s: %d segments, %d transitions, %.1f s",
            video.name,
            len(seq.segments),
            len(key["transitions"]),
            key["duration_s"],
        )
        written.append(cuts)
    return written
