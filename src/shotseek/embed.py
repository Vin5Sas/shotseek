"""Image and text embeddings with CLIP-family models, from local weight files only.

shotseek never downloads a model. Weights are looked for, in order:
  1. a file given explicitly (--weights PATH)
  2. the file set for that model under [models] in shotseek.toml (or its environment
     variable, e.g. $SHOTSEEK_WEIGHTS_CLIP_B32): a shared models folder, say
  3. the Hugging Face cache (HF_HOME), as left by `hf download <repo> <file>`
  4. $HF_HOME/manual/<repo name, lower case>/<file>, for files downloaded with --local-dir
     (a symlink there to a file elsewhere works too)
If none exists, the error says which file is needed and the command that would fetch it,
so downloading stays the user's decision. Only .safetensors files are accepted: unlike
pickle-based .bin/.pt files, they hold plain numbers and cannot run code when loaded.
"""

import math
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


MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # the format's own limit for its header


def looks_like_safetensors(path: Path) -> bool:
    """True if the file starts the way every .safetensors file does: an 8-byte
    little-endian header length (sane, and within the file), then a JSON object.
    Reads 9 bytes, never the weights; a renamed pickle or anything else fails."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(9)
    except OSError:
        return False
    if len(head) < 9:
        return False
    length = int.from_bytes(head[:8], "little")
    return 2 <= length <= min(MAX_SAFETENSORS_HEADER, size - 8) and head[8:9] == b"{"


def _name_of(spec: ModelSpec) -> str | None:
    return next((n for n, s in MODELS.items() if s == spec), None)


def download_command(spec: ModelSpec) -> str:
    """The command that would fetch the weights: shown, never run by shotseek."""
    return (
        f"HF_HUB_OFFLINE=0 uv run hf download {spec.repo} {spec.files[0]} "
        f'--local-dir "{spec.manual_dir}"'
    )


@dataclass(frozen=True)
class WeightsStatus:
    path: Path | None  # the file that would be used, or None
    found_in: str  # where: "shotseek.toml", "$SHOTSEEK_...", "Hugging Face cache", ...
    problem: str  # why it can't be used, if path is None


def weights_status(name: str) -> WeightsStatus:
    """Which file a model would load and from where, without loading anything."""
    try:
        path = find_weights(get_spec(name))
    except EmbedError as exc:
        return WeightsStatus(None, "", str(exc))
    configured = config.MODEL_WEIGHTS.get(name)
    if configured is not None and path == configured:
        source = config.SOURCES.get(config.MODEL_SETTINGS[name].key, (None, ""))[1]
        return WeightsStatus(path, source, "")
    spec = get_spec(name)
    if path.parent == spec.manual_dir:
        return WeightsStatus(path, "manual folder", "")
    return WeightsStatus(path, "Hugging Face cache", "")


def find_weights(spec: ModelSpec, weights: Path | None = None) -> Path:
    """Path of the model's .safetensors file on this machine, or an explanatory error."""
    name = _name_of(spec)
    configured = config.MODEL_WEIGHTS.get(name) if name else None
    if weights is not None:
        path = Path(weights).expanduser()
        if not path.is_file():
            raise EmbedError(f"weights file not found: {path}")
    elif configured is not None:
        # set on purpose, so a wrong path is an error, not a silent fallback
        path = configured
        if not path.is_file():
            source = config.SOURCES.get(config.MODEL_SETTINGS[name].key, (None, "?"))[1]
            raise EmbedError(
                f"{name}: the weights file set in {source} isn't there: {path}\n"
                f"  Fix or remove models.{name} (Settings tab, or shotseek.toml)."
            )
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
                f"    {download_command(spec)}\n"
                f"  or set its path under [models] in shotseek.toml (Settings tab),\n"
                f"  or pass an existing file with --weights PATH."
            )
    if path.suffix != ".safetensors":
        raise EmbedError(
            f"{path.name}: only .safetensors weights are loaded (no pickle files)"
        )
    return path


# --- how a keyframe is shown to the model ------------------------------------------------
#
# CLIP sees a 224x224 square. Its standard preprocessing ("center") shrinks the short
# edge to 224 and cuts the middle square, so a 16:9 frame loses about a fifth on each
# side. "pad" puts the whole frame on a square of neutral colour first (all of it seen,
# at lower detail). "multicrop" embeds overlapping squares across the frame and
# averages their vectors (all of it seen, full detail, one vector per keyframe).

CROPS = ("center", "pad", "multicrop")
# multicrop: tied with center on the demo set (both R@1 0.97, MRR 0.986; pad was worse),
# sees the whole frame, and costs nothing at search time. Revisit with harder queries (M7).
DEFAULT_CROP = "multicrop"
MAX_CROPS = 4
SQUARE_ENOUGH = 1.15  # frames closer to square than this get a single crop


def variant_name(model: str, crop: str) -> str:
    """Storage name for a model + crop method: 'clip-b32' or 'clip-b32+multicrop'."""
    if crop not in CROPS:
        raise EmbedError(f"unknown crop '{crop}'; known: {', '.join(CROPS)}")
    return model if crop == "center" else f"{model}+{crop}"


def split_variant(name: str) -> tuple[str, str]:
    """Inverse of variant_name: 'clip-b32+pad' -> ('clip-b32', 'pad')."""
    model, _, crop = name.partition("+")
    return model, crop or "center"


def describe_variant(name: str) -> str:
    """Readable variant name for messages: 'clip-l14' -> 'clip-l14 (center crop)'."""
    model, crop = split_variant(name)
    return f"{model} ({crop} crop)" if crop == "center" else f"{model} ({crop})"


def crop_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Square boxes (left, top, right, bottom) evenly spread along the long side.

    Count: 1 for near-square frames, else ceil(long / short) + 1, at most MAX_CROPS.
    16:9 -> 3 (left, middle, right), 2.39:1 -> 4. The first and last squares touch
    the frame edges and neighbours overlap, so every pixel is seen for frames up to
    4:1; wider panoramas are sampled by 4 evenly spaced squares with gaps between.
    """
    side = min(width, height)
    long_side = max(width, height)
    ratio = long_side / side
    n = 1 if ratio < SQUARE_ENOUGH else min(MAX_CROPS, math.ceil(ratio) + 1)
    if n == 1:
        offsets = [(long_side - side) // 2]
    else:
        offsets = [round(i * (long_side - side) / (n - 1)) for i in range(n)]
    if width >= height:
        return [(x, 0, x + side, side) for x in offsets]
    return [(0, y, side, y + side) for y in offsets]


def pad_geometry(width: int, height: int) -> tuple[int, int, int]:
    """Square side and the (x, y) offset that centres the frame on it."""
    side = max(width, height)
    return side, (side - width) // 2, (side - height) // 2


class ClipEmbedder:
    """An open_clip model ready to embed images and text into one shared vector space."""

    def __init__(
        self,
        name: str = DEFAULT_MODEL,
        weights: Path | None = None,
        device: str | None = None,
        crop: str = DEFAULT_CROP,
    ):
        import open_clip
        import torch

        self.name = name
        self.crop = crop
        variant_name(name, crop)  # validates the crop name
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
        self.pad_colour = _normalize_mean_rgb(preprocess)

    def _finish(self, features) -> np.ndarray:
        features = features / features.norm(dim=-1, keepdim=True)
        return features.float().cpu().numpy()

    def _views(self, image) -> list:
        """The square image(s) the model sees for one keyframe, per crop method."""
        from PIL import Image

        if self.crop == "center":
            return [image]
        if self.crop == "pad":
            side, x, y = pad_geometry(*image.size)
            canvas = Image.new("RGB", (side, side), self.pad_colour)
            canvas.paste(image, (x, y))
            return [canvas]
        return [image.crop(box) for box in crop_boxes(*image.size)]

    def encode_images(self, paths: Sequence[Path]) -> tuple[np.ndarray, list[int]]:
        """Embed images; returns (vectors, positions in `paths` that succeeded).

        With several views per image (multicrop), all views go through the model in
        one batch, then each image's view vectors are averaged into one vector.
        """
        from PIL import Image

        tensors, owners, ok = [], [], []
        for i, path in enumerate(paths):
            try:
                views = self._views(load_image(path))
            except (OSError, EmbedError, Image.DecompressionBombError) as exc:
                log.warning("skipping image %s: %s", path, exc)
                continue
            tensors += [self.preprocess(v) for v in views]
            owners += [len(ok)] * len(views)
            ok.append(i)
        if not tensors:
            return np.empty((0, self.spec.dim), np.float32), []
        batch = self._torch.stack(tensors).to(self.device)
        with self._torch.inference_mode():
            views = self._finish(self.model.encode_image(batch))
        return average_views(views, owners, len(ok)), ok

    def encode_text(self, texts: Sequence[str]) -> np.ndarray:
        tokens = self.tokenizer(list(texts)).to(self.device)
        with self._torch.inference_mode():
            return self._finish(self.model.encode_text(tokens))


# Query images can be anything a user drops in: an 8K still, a phone photo stored
# sideways with an orientation tag, a huge PNG. The model only ever sees 224 px, so
# every image is shrunk on load to the keyframe size; the original is never kept.
LOAD_SHORT_SIDE = 480
MAX_PIXELS = 100_000_000  # refuse anything larger (e.g. 12000 x 8400) before decoding


def load_image(path: Path, short_side: int = LOAD_SHORT_SIDE):
    """Open an image safely as RGB, upright, with its short edge at most short_side.

    - The size is checked from the file header, before any pixels are decoded, so a
      giant or malicious file ("decompression bomb") is refused cheaply.
    - JPEGs are decoded directly at a reduced scale (draft), which makes even 8K
      photos fast and light on memory.
    - EXIF orientation is applied, so phone photos are upright.
    """
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        width, height = im.size
        if width * height > MAX_PIXELS:
            raise EmbedError(
                f"{Path(path).name}: {width}x{height} is too large "
                f"(limit {MAX_PIXELS // 1_000_000} megapixels)"
            )
        scale = short_side / min(width, height)
        if scale < 1 and im.format == "JPEG":
            im.draft("RGB", (round(width * scale), round(height * scale)))
        image = ImageOps.exif_transpose(im).convert("RGB")
    scale = short_side / min(image.size)
    if scale < 1:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def average_views(views: np.ndarray, owners: list[int], n: int) -> np.ndarray:
    """Average the unit vectors of each image's views and renormalise to length 1."""
    sums = np.zeros((n, views.shape[1]), dtype=np.float32)
    np.add.at(sums, np.asarray(owners), views)
    return sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)


def _normalize_mean_rgb(preprocess) -> tuple[int, int, int]:
    """The colour the model's normalisation maps to zero: a neutral padding colour."""
    for step in getattr(preprocess, "transforms", []):
        mean = getattr(step, "mean", None)
        if mean is not None and len(mean) == 3:
            return tuple(round(float(m) * 255) for m in mean)
    return (124, 116, 104)  # CLIP's usual mean, if the pipeline doesn't say


def load_embedder(
    name: str = DEFAULT_MODEL, weights: Path | None = None, crop: str = DEFAULT_CROP
) -> ClipEmbedder:
    """Factory used by the CLI (tests replace it with a small fake)."""
    return ClipEmbedder(name, weights, crop=crop)
