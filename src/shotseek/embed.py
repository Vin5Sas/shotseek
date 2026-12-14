"""Image and text embeddings with CLIP-family models, from local weight files only.

shotseek never downloads a model. Weights are looked for, in order:
  1. a file given explicitly (--weights PATH)
  2. the Hugging Face cache (HF_HOME), as left by `hf download <repo> <file>`
  3. $HF_HOME/manual/<repo name, lower case>/<file>, for files downloaded with --local-dir
If none exists, the error says which file is needed and the command that would fetch it,
so downloading stays the user's decision. Only .safetensors files are accepted: unlike
pickle-based .bin/.pt files, they hold plain numbers and cannot run code when loaded.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shotseek import config
from shotseek.log import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    arch: str  # open_clip architecture name
    tag: str  # the pretrained weights' name, recorded in the index
    repo: str  # Hugging Face repository the weights come from
    files: tuple[str, ...]  # accepted weight file names in that repository
    dim: int  # length of the embedding vectors

    @property
    def manual_dir(self) -> Path:
        return config.HF_HOME / "manual" / self.repo.split("/")[-1].lower()


MODELS = {
    "clip-b32": ModelSpec(
        "ViT-B-32",
        "laion2b_s34b_b79k",
        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        ("open_clip_model.safetensors", "open_clip_pytorch_model.safetensors"),
        512,
    ),
    "clip-l14": ModelSpec(
        "ViT-L-14",
        "laion2b_s32b_b82k",
        "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
        ("open_clip_model.safetensors", "open_clip_pytorch_model.safetensors"),
        768,
    ),
}
DEFAULT_MODEL = "clip-b32"


class EmbedError(RuntimeError):
    pass


def get_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise EmbedError(
            f"unknown model '{name}'; known: {', '.join(MODELS)}"
        ) from None


def _from_hf_cache(spec: ModelSpec) -> Path | None:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    for name in spec.files:
        found = try_to_load_from_cache(
            spec.repo, name
        )  # reads the cache, never the network
        if isinstance(found, str):
            return Path(found)
    return None


def find_weights(spec: ModelSpec, weights: Path | None = None) -> Path:
    """Path of the model's .safetensors file on this machine, or an explanatory error."""
    if weights is not None:
        path = Path(weights).expanduser()
        if not path.is_file():
            raise EmbedError(f"weights file not found: {path}")
    else:
        candidates = [spec.manual_dir / name for name in spec.files]
        path = _from_hf_cache(spec) or next(
            (p for p in candidates if p.is_file()), None
        )
        if path is None:
            raise EmbedError(
                f"no local weights for {spec.repo}.\n"
                f"  Looked in the Hugging Face cache ({config.HF_HOME}) and {spec.manual_dir}.\n"
                f"  shotseek does not download models. To fetch the file yourself:\n"
                f"    HF_HUB_OFFLINE=0 uv run hf download {spec.repo} {spec.files[0]} "
                f'--local-dir "{spec.manual_dir}"\n'
                f"  or pass an existing file with --weights PATH."
            )
    if path.suffix != ".safetensors":
        raise EmbedError(
            f"{path.name}: only .safetensors weights are loaded (no pickle files)"
        )
    return path


class ClipEmbedder:
    """An open_clip model ready to embed images and text into one shared vector space."""

    def __init__(
        self,
        name: str = DEFAULT_MODEL,
        weights: Path | None = None,
        device: str | None = None,
    ):
        import open_clip
        import torch

        self.name = name
        self.spec = get_spec(name)
        self.weights = find_weights(self.spec, weights)
        self.device = device or config.pick_device()
        log.info("loading %s from %s on %s", name, self.weights, self.device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.spec.arch, pretrained=str(self.weights), device=self.device
        )
        self.model = model.eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(self.spec.arch)
        self._torch = torch

    def _finish(self, features) -> np.ndarray:
        features = features / features.norm(dim=-1, keepdim=True)
        return features.float().cpu().numpy()

    def encode_images(self, paths: Sequence[Path]) -> tuple[np.ndarray, list[int]]:
        """Embed images; returns (vectors, positions in `paths` that succeeded)."""
        from PIL import Image

        tensors, ok = [], []
        for i, path in enumerate(paths):
            try:
                with Image.open(path) as im:
                    tensors.append(self.preprocess(im.convert("RGB")))
                ok.append(i)
            except OSError as exc:
                log.warning("skipping unreadable image %s: %s", path, exc)
        if not tensors:
            return np.empty((0, self.spec.dim), np.float32), []
        batch = self._torch.stack(tensors).to(self.device)
        with self._torch.inference_mode():
            return self._finish(self.model.encode_image(batch)), ok

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        tokens = self.tokenizer(list(texts)).to(self.device)
        with self._torch.inference_mode():
            return self._finish(self.model.encode_text(tokens))


def load_embedder(
    name: str = DEFAULT_MODEL, weights: Path | None = None
) -> ClipEmbedder:
    """Factory used by the CLI (tests replace it with a small fake)."""
    return ClipEmbedder(name, weights)
