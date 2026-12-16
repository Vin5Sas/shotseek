"""Shared test helpers (imported by test modules; pytest does not collect this file)."""

import csv
import zlib

import numpy as np

from shotseek import embed, query


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_ingest_tables(folder, clips):
    """clips: {clip_id: [keyframe count per shot, ...]} -> writes clips/shots/keyframes.csv."""
    folder.mkdir(parents=True, exist_ok=True)
    c_rows, s_rows, k_rows = [], [], []
    for cid, shots in clips.items():
        c_rows.append(
            {
                "clip_id": cid,
                "path": f"{cid}.mp4",
                "duration_s": 10.0 * len(shots),
                "fps": 24,
                "fps_exact": "24/1",
                "width": 1920,
                "height": 1080,
                "orientation": "landscape",
                "codec": "h264",
                "shots": len(shots),
                "keyframes": sum(shots),
                "settings_id": "x",
                "ingested_at": "now",
            }
        )
        for si, n_keys in enumerate(shots, start=1):
            start = (si - 1) * 240
            s_rows.append(
                {
                    "clip_id": cid,
                    "path": f"{cid}.mp4",
                    "shot_index": si,
                    "start_frame": start,
                    "end_frame": start + 240,
                    "start_s": start / 24,
                    "end_s": (start + 240) / 24,
                    "duration_s": 10.0,
                    "start_tc": "00:00:00:00",
                    "end_tc": "00:00:10:00",
                }
            )
            for k in range(1, n_keys + 1):
                k_rows.append(
                    {
                        "clip_id": cid,
                        "path": f"{cid}.mp4",
                        "shot_index": si,
                        "k": k,
                        "frame": start + 60 * k,
                        "time_s": (start + 60 * k) / 24,
                        "sharpness": 100.0,
                        "keyframe": f"keyframes/{cid}/s{si:04d}_k{k:02d}.jpg",
                        "thumb": f"thumbs/{cid}/s{si:04d}_k{k:02d}.jpg",
                    }
                )
    _write(folder / "clips.csv", c_rows)
    _write(folder / "shots.csv", s_rows)
    _write(folder / "keyframes.csv", k_rows)


class FakeEmbedder:
    """Stands in for CLIP: an image of clip X and the text 'X' get the same vector."""

    def __init__(self, name, weights=None, crop="center"):
        self.spec = embed.get_spec(name)
        self.crop = crop

    def _vec(self, word: str) -> np.ndarray:
        v = np.random.default_rng(zlib.crc32(word.encode())).normal(size=self.spec.dim)
        return (v / np.linalg.norm(v)).astype(np.float32)

    def encode_images(self, paths):
        # keyframes/<clip_id>/... -> the clip_id is the "content" of the image
        return np.stack([self._vec(p.parent.name) for p in paths]), list(
            range(len(paths))
        )

    def encode_text(self, texts):
        return np.stack([self._vec(_untemplate(t)) for t in texts])


def _untemplate(text: str) -> str:
    """'a photo of beach.' -> 'beach', so every prompt template maps to one concept."""
    for template in query.TEMPLATES[1:]:
        prefix, suffix = template.split("{}")
        if text.startswith(prefix) and text.endswith(suffix):
            return text[len(prefix) : len(text) - len(suffix)]
    return text
