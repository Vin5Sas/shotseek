"""Zero-shot auto-tags: CLIP labels every shot from a vocabulary of plain phrases.

No training: each label is described in words ("a close-up shot"), the words are
embedded, and every keyframe is compared with them. Two kinds of groups:

  exclusive    exactly one label fits (time of day, interior/exterior, shot size).
               Similarities become probabilities with a softmax, and the top label
               is assigned if its probability reaches min_confidence, otherwise
               none ("can't tell": e.g. time of day in a macro shot).
  independent  any number of labels can fit (people AND fire). Each label is
               compared with a neutral "background" description; it is assigned
               when it beats the background clearly enough (threshold).

A shot's tags come from its keyframes: exclusive groups average the keyframe
probabilities, independent labels take the highest keyframe (fire in any part of
the shot counts).

The vocabulary is plain TOML, so any user can edit or replace it; shotseek ships a
general default (`shotseek tags --init` writes a copy to edit).
"""

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# CLIP scales similarities by about 100 before its own softmax (its learned
# "temperature"). Similarities differ by a few hundredths between labels; x100
# turns those small gaps into clear probabilities (0.03 apart -> e^3 = 20x).
LOGIT_SCALE = 100.0

DEFAULT_VOCABULARY = """\
# shotseek tag vocabulary. Edit freely: labels are matched by these phrases.
# exclusive = true   one label per shot (or none below min_confidence)
# exclusive = false  any number of labels per shot, each above its threshold
# Label names must be unique across groups; they are what `--tag` uses.

[groups.time]
exclusive = true
min_confidence = 0.6
day = ["daytime", "a scene in bright daylight"]
night = ["night time", "a scene at night in the dark"]
twilight = ["dusk or dawn", "a sunset or sunrise", "twilight"]

[groups.location]
exclusive = true
min_confidence = 0.6
int = ["an indoor scene", "the interior of a room or building"]
ext = ["an outdoor scene", "outside in the open air"]

[groups.shot_size]
exclusive = true
min_confidence = 0.4
ecu = ["an extreme close-up", "a macro shot of a tiny detail"]
cu = ["a close-up shot", "a close-up of a face or object"]
ms = ["a medium shot", "a person seen from the waist up"]
ws = ["a wide shot", "a full view of a scene"]
ews = ["an extreme wide shot", "an aerial view from high above"]

[groups.content]
exclusive = false
threshold = 0.5
background = ["a photo", "a scene", "a picture of something"]
person = ["a person", "people"]
animal = ["an animal"]
vehicle = ["a vehicle", "cars or motorbikes"]
fire = ["fire", "flames"]
water = ["water", "the sea, a lake or a river"]
snow = ["snow"]
sky = ["the sky"]
building = ["a building", "buildings"]
food = ["food"]
tree = ["trees", "a forest"]
flower = ["flowers"]
city = ["a city"]
"""


class TagError(ValueError):
    pass


@dataclass
class Group:
    name: str
    exclusive: bool
    labels: dict[str, list[str]]
    min_confidence: float = 0.5
    threshold: float = 0.5
    background: list[str] = field(default_factory=list)


@dataclass
class Vocabulary:
    groups: list[Group]
    digest: str  # changes whenever the vocabulary changes -> tags are recomputed

    def label_group(self) -> dict[str, Group]:
        return {label: g for g in self.groups for label in g.labels}


def parse_vocabulary(text: str) -> Vocabulary:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise TagError(f"tag vocabulary is not valid TOML: {exc}") from None
    groups, seen = [], set()
    for name, spec in (data.get("groups") or {}).items():
        spec = dict(spec)
        exclusive = bool(spec.pop("exclusive", True))
        min_confidence = float(spec.pop("min_confidence", 0.5))
        threshold = float(spec.pop("threshold", 0.5))
        background = list(spec.pop("background", []))
        labels = {}
        for label, phrases in spec.items():
            if isinstance(phrases, str):
                phrases = [phrases]
            if not phrases or not all(isinstance(p, str) and p for p in phrases):
                raise TagError(f"[groups.{name}] {label}: needs one or more phrases")
            if label in seen:
                raise TagError(f"label '{label}' is used in more than one group")
            seen.add(label)
            labels[label] = list(phrases)
        if exclusive and len(labels) < 2:
            raise TagError(f"[groups.{name}] an exclusive group needs 2+ labels")
        if not exclusive and not background:
            raise TagError(f"[groups.{name}] needs a 'background' list")
        groups.append(
            Group(name, exclusive, labels, min_confidence, threshold, background)
        )
    if not groups:
        raise TagError("tag vocabulary has no [groups.*] sections")
    digest = hashlib.sha256(
        json.dumps([g.__dict__ for g in groups], sort_keys=True).encode()
    ).hexdigest()[:12]
    return Vocabulary(groups, digest)


def load_vocabulary(path: Path | None) -> Vocabulary:
    """The vocabulary at `path` if it exists, else shotseek's default."""
    if path is not None and Path(path).is_file():
        return parse_vocabulary(Path(path).read_text(encoding="utf-8"))
    return parse_vocabulary(DEFAULT_VOCABULARY)


def phrase_list(vocab: Vocabulary) -> list[str]:
    """Every phrase to embed, each once."""
    phrases = []
    for g in vocab.groups:
        for p in [*g.background, *(p for ps in g.labels.values() for p in ps)]:
            if p not in phrases:
                phrases.append(p)
    return phrases


def _mean_unit(vectors: np.ndarray) -> np.ndarray:
    """A label described by several phrases: the average of their vectors, length 1."""
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - x.max(axis=axis, keepdims=True)  # subtracting the max avoids overflow
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


@dataclass
class ShotTag:
    clip_id: str
    shot_index: int
    group: str
    label: str
    prob: float
    assigned: bool


def tag_shots(
    vocab: Vocabulary,
    phrase_vectors: dict[str, np.ndarray],
    keyframe_vectors: np.ndarray,
    shot_keys: list[tuple[str, int]],
) -> list[ShotTag]:
    """Tags for every shot, from its keyframes' vectors (rows aligned with shot_keys)."""
    out = []
    order: dict[tuple[str, int], list[int]] = {}
    for row, key in enumerate(shot_keys):
        order.setdefault(key, []).append(row)
    for g in vocab.groups:
        names = list(g.labels)
        labels = np.stack(
            [
                _mean_unit(np.stack([phrase_vectors[p] for p in g.labels[n]]))
                for n in names
            ]
        )
        sims = keyframe_vectors @ labels.T  # keyframes x labels
        if g.exclusive:
            probs = softmax(LOGIT_SCALE * sims, axis=1)
        else:
            bg = _mean_unit(np.stack([phrase_vectors[p] for p in g.background]))
            margin = sims - (keyframe_vectors @ bg)[:, None]
            probs = 1.0 / (1.0 + np.exp(-LOGIT_SCALE * margin))  # label vs background
        for (clip_id, shot_index), rows in order.items():
            if g.exclusive:
                shot = probs[rows].mean(axis=0)
                best = int(shot.argmax())
                for i, name in enumerate(names):
                    out.append(
                        ShotTag(
                            clip_id,
                            shot_index,
                            g.name,
                            name,
                            float(shot[i]),
                            i == best and shot[i] >= g.min_confidence,
                        )
                    )
            else:
                shot = probs[rows].max(axis=0)
                for i, name in enumerate(names):
                    out.append(
                        ShotTag(
                            clip_id,
                            shot_index,
                            g.name,
                            name,
                            float(shot[i]),
                            bool(shot[i] >= g.threshold),
                        )
                    )
    return out
