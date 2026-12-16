"""Turning what a user types into vectors to search with.

A query has a description (what to find) and optional exclusions (what must not be
there). Exclusions come from --not values ("snow, volcano") and from a search-engine
style shortcut inside the description: a word starting with "-" ("forest -snow") or
a quoted phrase after "-" ('forest -"snow covered peaks"').

The shortcut only applies where a word starts: after a space or at the beginning,
and when a letter or a quote follows the "-". So hyphens inside words stay
("merry-go-round", "yin-yang"), as do numbers ("-20 degrees") and a lone "-".

CLIP reads text as a bag of concepts and does not understand "without": "a forest
without snow" matches snow. Exclusions are therefore scored separately and
subtracted (see store.search), never left to the model.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

# Prompt templates: CLIP was trained on captions, so a query phrased like a caption
# tends to match better. Each text is embedded in every template and the vectors are
# averaged ("prompt ensembling"). "{}" keeps the text exactly as typed.
TEMPLATES = (
    "{}",
    "a photo of {}.",
    "a still from a video of {}.",
    "a film still of {}.",
)

# The exclusion shortcut: start of text or whitespace, "-", then a quoted phrase or a
# word beginning with a letter ([^\W\d_] = any letter, accented letters included).
_EXCLUDE = re.compile(r'(?:^|(?<=\s))-(?:"([^"]+)"|([^\W\d_]\S*))')
_TRAILING = ".,;:!?"

# How exclusions are scored, chosen by `shotseek evaluate --exclusions` on the demo
# set (175 "A, not B" queries from manifest tags, rule fixed before the run: best
# mAP, ties within 0.01 broken by fewer excluded shots in the top 5):
#   no exclusion   mAP 0.673 (B32) / 0.643 (L14), excluded thing in top 5: 20% / 22%
#   whole, 0.5     mAP 0.710 / 0.720, 12% / 13%   <- chosen
#   excess, 0.5    mAP 0.706 / 0.715, 13% / 14%
#   either, 1.0+   lower mAP: strong penalties also push down right answers
# "whole" subtracts the full similarity to the strongest exclusion; "excess" only
# the part above the collection median. Both stay available (--not-mode, hidden).
DEFAULT_NEGATIVE_WEIGHT = 0.5
DEFAULT_NEGATIVE_MODE = "whole"

# Templates help short queries ("bonfire") look like captions. Long descriptions
# already read like captions, and the extra words use up part of CLIP's 77-token
# limit: on the demo set they made centre-crop results slightly worse.
TEMPLATE_MAX_WORDS = 8


@dataclass
class ParsedQuery:
    describe: str
    exclude: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """What shotseek understood, shown to the user before the results."""
        text = f'describe: "{self.describe}"' if self.describe else "describe: (none)"
        if self.exclude:
            text += " | exclude: " + ", ".join(f'"{e}"' for e in self.exclude)
        return text


def split_terms(values: Sequence[str]) -> list[str]:
    """Comma-separated values from one or more flags, trimmed, de-duplicated."""
    terms: list[str] = []
    for value in values:
        for part in value.split(","):
            term = part.strip()
            if term and term.lower() not in {t.lower() for t in terms}:
                terms.append(term)
    return terms


def parse_query(text: str, extra_excludes: Sequence[str] = ()) -> ParsedQuery:
    """Split typed text into a description and exclusions (shortcut and --not)."""
    found = []
    for match in _EXCLUDE.finditer(text):
        phrase = match.group(1) or match.group(2).rstrip(_TRAILING)
        if phrase:
            found.append(phrase)
    describe = " ".join(_EXCLUDE.sub(" ", text).split())
    return ParsedQuery(describe, split_terms([*found, *extra_excludes]))


def uses_templates(text: str) -> bool:
    return len(text.split()) <= TEMPLATE_MAX_WORDS


def embed_texts(embedder, texts: Sequence[str], templates: bool = True) -> np.ndarray:
    """One unit vector per text.

    Short texts (up to TEMPLATE_MAX_WORDS words) are embedded in every template and
    the vectors averaged; longer texts, or all texts with templates=False, as typed.
    """
    if not texts:
        return np.empty((0, embedder.spec.dim), dtype=np.float32)
    variants = [
        [t.format(text) for t in TEMPLATES]
        if templates and uses_templates(text)
        else [text]
        for text in texts
    ]
    prompts = [p for group in variants for p in group]
    owners = [i for i, group in enumerate(variants) for _ in group]
    vectors = embedder.encode_text(prompts)
    sums = np.zeros((len(texts), vectors.shape[1]), dtype=np.float32)
    np.add.at(sums, np.asarray(owners), vectors)
    return sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)


def combine(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """One query vector from several parts (text, images, liked results).

    Each part is a unit vector and gets an equal vote: their mean, rescaled to
    length 1, points "between" them. An image query matches other images much
    more strongly (0.6-0.9) than text does (about 0.3), so image parts tend to
    dominate the ranking; add more words, or fewer images, to shift the balance.
    """
    parts = [np.asarray(v, dtype=np.float32).reshape(-1) for v in vectors]
    if not parts:
        raise ValueError("nothing to search for")
    mean = np.mean([p / max(float(np.linalg.norm(p)), 1e-12) for p in parts], axis=0)
    return mean / max(float(np.linalg.norm(mean)), 1e-12)


def parse_like(value: str) -> tuple[str, int | None]:
    """'clip.mp4@3' -> ('clip.mp4', 3); 'clip.mp4' -> ('clip.mp4', None): all shots."""
    path, sep, shot = value.rpartition("@")
    if sep and shot.isdigit() and path:
        return path, int(shot)
    return value, None
