# shotseek

Search a folder of video footage in plain English or with a reference image.

Pipeline: shot detection -> keyframes -> CLIP / SigLIP embeddings -> FAISS + SQLite index -> CLI and Gradio UI.

Status: M0 (project skeleton). Full documentation comes with the first release.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
uv sync
uv run shotseek doctor
```
