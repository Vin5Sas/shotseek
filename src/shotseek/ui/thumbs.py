"""Thumbnails for the results grid and detail pane: loaded in the background, kept
within a fixed memory budget.

Images are decoded with Pillow (already used by shotseek for keyframes), at the size
they are shown, then handed to Qt as plain pixels; Qt's own image plugins never read
a file. The cache keeps the most recently used images and drops the oldest once the
budget is reached, so scrolling through 10,000 results never grows memory without
bound. A file that can't be read gets a grey placeholder, once (no retry loop).
"""

from collections import OrderedDict
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, QSize, Signal
from PySide6.QtGui import QImage

MAX_FILE_BYTES = 40 * 1024 * 1024  # a keyframe is a few hundred KB; refuse oddities


def decode(path: Path, size: QSize | tuple[int, int]) -> QImage | None:
    """Read an image file and scale it to fit size (keeping its shape); None if unreadable."""
    w, h = (size.width(), size.height()) if isinstance(size, QSize) else size
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        with Image.open(path) as im:
            im.draft("RGB", (w, h))  # JPEG: decode at reduced size directly (fast)
            im = im.convert("RGB")
            im.thumbnail((w, h), Image.Resampling.BILINEAR)
            data = im.tobytes()
            image = QImage(
                data, im.width, im.height, im.width * 3, QImage.Format.Format_RGB888
            )
            return image.copy()  # own the pixels (data is a temporary buffer)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


class ThumbCache(QObject):
    """Decoded images by (path, size), loaded by the app's workers."""

    loaded = Signal(str)  # str(path) of an image that just became available

    def __init__(self, workers, budget_bytes: int, parent=None):
        super().__init__(parent)
        self.workers = workers
        self.budget = budget_bytes
        self.used = 0
        self._images: OrderedDict[tuple[str, int, int], QImage | None] = OrderedDict()
        self._pending: set[tuple[str, int, int]] = set()

    def get(self, path: Path, size: QSize) -> QImage | None:
        """The image if ready (None: not yet, or unreadable); starts loading if needed."""
        key = (str(path), size.width(), size.height())
        if key in self._images:
            self._images.move_to_end(key)
            return self._images[key]
        if key not in self._pending:
            self._pending.add(key)
            job = self.workers.start(lambda token, p=path, s=size: decode(p, s))
            job.done.connect(lambda image, k=key: self._store(k, image))
            job.failed.connect(lambda *_, k=key: self._store(k, None))
        return None

    def failed(self, path: Path, size: QSize) -> bool:
        """True if this image was tried and could not be read."""
        key = (str(path), size.width(), size.height())
        return key in self._images and self._images[key] is None

    def _store(self, key, image: QImage | None) -> None:
        self._pending.discard(key)
        self._images[key] = image
        if image is not None:
            self.used += image.sizeInBytes()
        while self.used > self.budget and len(self._images) > 1:
            _, old = self._images.popitem(last=False)
            if old is not None:
                self.used -= old.sizeInBytes()
        self.loaded.emit(key[0])

    def clear(self) -> None:
        self._images.clear()
        self.used = 0
