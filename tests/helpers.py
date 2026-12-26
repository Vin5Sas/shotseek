"""Shared test helpers (imported by test modules; pytest does not collect this file)."""

import csv
import json
import zlib

import numpy as np
from typer.testing import CliRunner

from shotseek import config, embed, query
from shotseek.cli import app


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


# --- a small indexed library ----------------------------------------------------------

CAPTIONS = {  # clip -> (caption, time, location, size, subjects)
    "beach": ("Waves roll onto a sandy beach.", "day", "exterior", "wide", ["water"]),
    "forest": ("Tall trees in a dark forest.", "night", "exterior", "medium", ["tree"]),
    "snow": ("Snow covers forest trees.", "day", "exterior", "wide", ["snow", "tree"]),
    "city": ("A city street with cars.", "night", "exterior", "wide", ["vehicle"]),
}


def build_library(tmp_path, monkeypatch):
    """Two indexed collections (raw, stock), tags and a caption set 'qwen', with the
    fake model: what the search golden test and the app service tests run against."""
    monkeypatch.setattr(config, "INGEST_DIR", tmp_path / "ingest")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "TAGS", tmp_path / "tags.toml")
    monkeypatch.setattr(embed, "load_embedder", FakeEmbedder)
    write_ingest_tables(
        tmp_path / "ingest" / "raw",
        {"beach": [1], "forest": [1, 1], "snow": [1], "city": [2, 1]},
    )
    write_ingest_tables(tmp_path / "ingest" / "stock", {"harbour": [1], "desert": [2]})
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "description", "time", "location", "subjects"])
        w.writerow(["beach.mp4", "beach", "day", "ext", "water"])
    monkeypatch.setattr(config, "MANIFEST", manifest)
    runner = CliRunner()
    for args in (["index"], ["index", "--collection", "stock"]):
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    # a caption set for --with-captions and --tag-source
    jobs_dir = tmp_path / "jobs"
    assert runner.invoke(app, ["captions", "export", str(jobs_dir)]).exit_code == 0
    lines = []
    for job in (
        json.loads(x) for x in (jobs_dir / "jobs.jsonl").read_text().splitlines()
    ):
        clip = job["key"].split("/")[0]
        caption, time_of_day, location, size, subjects = CAPTIONS[clip]
        lines.append(
            json.dumps(
                {
                    "key": job["key"],
                    "caption": caption,
                    "time_of_day": time_of_day,
                    "location": location,
                    "shot_size": size,
                    "subjects": subjects,
                }
            )
        )
    results = tmp_path / "results.jsonl"
    results.write_text("\n".join(lines) + "\n", encoding="utf-8")
    imported = runner.invoke(
        app, ["captions", "import", str(results), "--name", "qwen"]
    )
    assert imported.exit_code == 0, imported.output
    return tmp_path
