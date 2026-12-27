"""The Browse tab: every shot of a collection in a table, with tags from a caption set
and from CLIP side by side, the caption, and where the two tag sources disagree.

Read-only (corrections are an after-MVP idea). Sort by clicking a column header;
filter with words, or tag:night to match a tag from either source. Only the rows on
screen are drawn, so big collections stay fast. Export CSV writes what is shown.
Double-click a row to find similar shots on the Search tab.
"""

import csv
import io
import os
import tempfile
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QRect,
    QSize,
    QSortFilterProxyModel,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QStyledItemDelegate,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from shotseek.log import get_logger
from shotseek.ui.detail import reveal, reveal_label
from shotseek.ui.thumbs import ThumbCache
from shotseek.ui.workers import Workers

log = get_logger(__name__)

COLUMNS = (
    "",
    "Clip · shot",
    "Time",
    "Tags (captions)",
    "Tags (CLIP)",
    "Disagree on",
    "Caption",
)
THUMB = QSize(96, 54)
ROW = Qt.ItemDataRole.UserRole + 1
WARNING = QColor("#E3A06A")


def tags_text(groups: dict[str, tuple[str, ...]]) -> str:
    return "  ".join(label for g in sorted(groups) for label in groups[g])


def csv_safe(value: str) -> str:
    """Spreadsheets run cells starting with = + - @ as formulas; quote those."""
    return "'" + value if value[:1] in ("=", "+", "-", "@") else value


HEADER_TIPS = {
    "Disagree on": "Tag groups where the captions' tags and CLIP's tags differ "
    "(e.g. content: the caption saw a person, CLIP didn't). Empty when they agree, "
    "or when there are no captions to compare.",
    "Tags (captions)": "Tags taken from the selected caption set: the vision model's "
    "time, location and shot size answers, plus content words from its caption. "
    "Not hand labels (those live in your manifest, for evaluation).",
    "Tags (CLIP)": "Tags CLIP chose from the tag vocabulary for the selected model. "
    "Time and location need 60% confidence, otherwise no tag (can't tell).",
    "": "The shot's keyframe",
    "Clip · shot": "The clip's file name and the shot number within it. "
    "Double-click a row to find similar shots.",
    "Time": "Where the shot starts and ends in the clip (hours:minutes:seconds:frames)",
    "Caption": "The first keyframe's caption from the selected caption set",
}


def csv_name(collection: str, filtered: bool, when: datetime | None = None) -> str:
    """A descriptive file name: which collection, filtered or not, and when."""
    stamp = (when or datetime.now()).strftime("%Y-%m-%d_%H%M")
    return f"{collection}_shots{'_filtered' if filtered else ''}_{stamp}.csv"


def free_path(folder: Path, name: str) -> Path:
    """name in folder, or name-2, name-3... if taken: an export never overwrites."""
    path = folder / name
    n = 2
    while path.exists():
        path = folder / f"{Path(name).stem}-{n}{Path(name).suffix}"
        n += 1
    return path


def write_csv(path: Path, rows) -> int:
    """Write rows as CSV (UTF-8); returns how many were written.

    The text is built in memory, written to a temporary file next to the target and
    then renamed into place, as shotseek writes all its files: a failure never leaves
    half a file, and nothing is overwritten.
    """
    buffer = io.StringIO(newline="")
    count = _write_rows(buffer, rows)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(buffer.getvalue())
        os.chmod(tmp, 0o644)  # an ordinary readable document, like any saved file
        if path.exists():
            raise FileExistsError(f"{path} already exists")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return count


def _write_rows(f, rows) -> int:
    rows = list(rows)
    w = csv.writer(f)
    w.writerow(
        [
            "clip",
            "shot",
            "start",
            "end",
            "tags_captions",
            "tags_clip",
            "disagree_on",
            "caption",
        ]
    )
    for r in rows:
        w.writerow(
            [
                csv_safe(r.clip_path),
                r.shot_index,
                r.start_tc,
                r.end_tc,
                csv_safe(tags_text(r.caption_tags)),
                csv_safe(tags_text(r.clip_tags)),
                " ".join(r.disagreements()),
                csv_safe(r.caption or ""),
            ]
        )
    return len(rows)


class BrowseModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list = []

    def set_rows(self, rows) -> None:
        self.beginResetModel()
        self.rows = list(rows)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):  # noqa: B008 - Qt's signature
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):  # noqa: B008
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation != Qt.Orientation.Horizontal:
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return COLUMNS[section]
        if role == Qt.ItemDataRole.ToolTipRole:
            return HEADER_TIPS.get(COLUMNS[section])
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        r = self.rows[index.row()]
        col = index.column()
        if role == ROW:
            return r
        if role == Qt.ItemDataRole.DisplayRole:
            return (
                "",
                f"{Path(r.clip_path).name} · s{r.shot_index}",
                f"{r.start_tc} - {r.end_tc}",
                tags_text(r.caption_tags),
                tags_text(r.clip_tags),
                " ".join(r.disagreements()),
                r.caption or "",
            )[col]
        if role == Qt.ItemDataRole.ToolTipRole:
            if col == 1:
                return r.clip_path
            if col == 6 and r.caption:
                return r.caption
            if col == 5 and r.disagreements():
                g = r.disagreements()
                return "\n".join(
                    f"{x}: captions {', '.join(r.caption_tags[x])} / CLIP {', '.join(r.clip_tags[x])}"
                    for x in g
                )
        if role == Qt.ItemDataRole.ForegroundRole and col == 5 and r.disagreements():
            return WARNING
        return None


class BrowseFilter(QSortFilterProxyModel):
    """Words match the clip, tags or caption; tag:night matches either tag source."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.terms: list[str] = []

    def set_text(self, text: str) -> None:
        self.beginFilterChange()  # Qt 6.9+: announce, change, then refilter the rows
        self.terms = [t.casefold() for t in text.split()]
        self.endFilterChange(QSortFilterProxyModel.Direction.Rows)

    def filterAcceptsRow(self, source_row, source_parent):
        r = self.sourceModel().rows[source_row]
        if not self.terms:
            return True
        tags = {
            x.casefold()
            for g in (r.caption_tags, r.clip_tags)
            for v in g.values()
            for x in v
        }
        hay = " ".join([r.clip_path, r.caption or "", *tags]).casefold()
        for term in self.terms:
            if term.startswith("tag:"):
                if term[4:] not in tags:
                    return False
            elif term not in hay:
                return False
        return True


class ThumbDelegate(QStyledItemDelegate):
    def __init__(self, thumbs, parent=None):
        super().__init__(parent)
        self.thumbs = thumbs

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        r = index.data(ROW)
        if r is None or r.thumb is None:
            return
        image = self.thumbs.get(r.thumb, THUMB)
        if image is not None:
            size = image.size().scaled(THUMB, Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, size.width(), size.height())
            target.moveCenter(option.rect.center())
            painter.drawImage(target, image)

    def sizeHint(self, option, index):
        return THUMB + QSize(8, 6)


class BrowseTab(QWidget):
    open_in_search = Signal(str, str, int)  # collection, clip path, shot

    def __init__(self, service, thumb_budget_bytes: int, parent=None):
        super().__init__(parent)
        self.service = service
        self.workers = Workers(max_threads=1, parent=self)
        self.thumb_workers = Workers(max_threads=2, parent=self)
        self.thumbs = ThumbCache(self.thumb_workers, thumb_budget_bytes, self)
        self._serial = 0
        self.collection = QComboBox()
        self.collection.setToolTip("Which collection to list")
        self.caption_set = QComboBox()
        self.caption_set.setToolTip("Which caption set's captions and tags to show")
        self.variant = QComboBox()
        self.variant.setToolTip("Which model's CLIP tags to show")
        for combo, tip in (
            (self.collection, "Collection to browse"),
            (self.caption_set, "Caption set whose tags and captions are shown"),
            (self.variant, "CLIP model and crop whose tags are shown"),
        ):
            combo.setToolTip(tip)
            combo.setMinimumWidth(150)
        self.collection.currentIndexChanged.connect(self._collection_changed)
        self.caption_set.currentIndexChanged.connect(self.load)
        self.variant.currentIndexChanged.connect(self.load)
        self.filter = QLineEdit()
        self.filter.setToolTip(
            "Show only rows containing these words; tag:night shows rows with that tag (from either source)"
        )
        self.filter.setPlaceholderText("Filter: words, or tag:night")
        self.export_button = QPushButton("Export CSV…")
        self.export_button.setToolTip(
            "Save the rows you can see (after filtering) as a CSV file in a folder you choose; it never overwrites"
        )
        self.export_button.clicked.connect(lambda: self.export_csv())
        self.model = BrowseModel(self)
        self.proxy = BrowseFilter(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.filter.textChanged.connect(self._filtered)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(THUMB.height() + 8)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(True)
        for col, width in enumerate((THUMB.width() + 10, 200, 190, 220, 220, 90)):
            self.table.setColumnWidth(col, width)
        self.table.setItemDelegateForColumn(0, ThumbDelegate(self.thumbs, self.table))
        self.table.doubleClicked.connect(self._open)
        self.thumbs.loaded.connect(lambda _: self.table.viewport().update())
        self.count = QLabel()
        self.count.setProperty("muted", True)
        self.saved = QLabel()
        self.saved.setProperty("muted", True)
        self.saved.setTextFormat(Qt.TextFormat.RichText)
        self.saved.linkActivated.connect(self._reveal_saved)
        self.saved.hide()
        self._saved_path: Path | None = None
        self._export_dir = Path.home() / "Desktop"
        if not self._export_dir.is_dir():
            self._export_dir = Path.home()
        tools = QHBoxLayout()
        tools.setSpacing(8)
        for label, widget in (
            ("Collection", self.collection),
            ("Captions", self.caption_set),
            ("CLIP tags", self.variant),
        ):
            text = QLabel(label)
            text.setProperty("muted", True)
            tools.addWidget(text)
            tools.addWidget(widget)
        tools.addWidget(self.filter, 1)
        tools.addWidget(self.export_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 8)
        layout.addLayout(tools)
        layout.addWidget(self.table, 1)
        status = QHBoxLayout()
        status.addWidget(self.count, 1)
        status.addWidget(self.saved)
        layout.addLayout(status)
        self.reload_collections()

    def reload_collections(self) -> None:
        current = self.collection.currentText()
        infos = [c for c in self.service.collections() if c.indexed]
        self._models = {c.name: list(c.models) for c in infos}
        self.collection.blockSignals(True)
        self.collection.clear()
        self.collection.addItems([c.name for c in infos])
        if current in self._models:
            self.collection.setCurrentText(current)
        self.collection.blockSignals(False)
        self._collection_changed()

    def _collection_changed(self) -> None:
        name = self.collection.currentText()
        for combo in (self.caption_set, self.variant):
            combo.blockSignals(True)
            combo.clear()
        sets = [s["name"] for s in self.service.caption_sets(name)] if name else []
        self.caption_set.addItem("(none)", None)
        for s in sets:
            self.caption_set.addItem(s, s)
        if sets:
            self.caption_set.setCurrentIndex(1)
        self.variant.addItem("(none)", None)
        for v in self._models.get(name, []):
            self.variant.addItem(v, v)
        if self._models.get(name):
            self.variant.setCurrentIndex(1)
        for combo in (self.caption_set, self.variant):
            combo.blockSignals(False)
        self.load()

    def load(self) -> None:
        name = self.collection.currentText()
        if not name:
            self.model.set_rows([])
            self.count.setText("No indexed collections yet.")
            return
        self._serial += 1
        serial = self._serial
        caption_set, variant = (
            self.caption_set.currentData(),
            self.variant.currentData(),
        )
        self.count.setText("Loading…")
        job = self.workers.start(
            lambda token: self.service.browse(name, caption_set, variant)
        )
        job.done.connect(lambda rows: serial == self._serial and self._loaded(rows))
        job.failed.connect(lambda exc, tb: self.count.setText(f"Couldn't load: {exc}"))

    def _loaded(self, rows) -> None:
        self.model.set_rows(rows)
        self._filtered()

    def _filtered(self) -> None:
        self.proxy.set_text(self.filter.text())
        shown = self.proxy.rowCount()
        differ = sum(
            1 for i in range(shown) if self.proxy.index(i, 0).data(ROW).disagreements()
        )
        self.count.setText(
            f"{shown} of {self.model.rowCount()} shots · {differ} where the tag sources disagree"
        )

    def shown_rows(self) -> list:
        return [self.proxy.index(i, 0).data(ROW) for i in range(self.proxy.rowCount())]

    def export_csv(self, folder: Path | None = None) -> Path | None:
        """Save the rows you can see as CSV in a folder you pick; returns the file.

        A folder picker rather than a save dialog: the macOS save panel misbehaved
        here (it didn't open, or the write after it failed), while the folder picker
        works everywhere. The file gets a descriptive name and never overwrites.
        """
        if folder is None:
            chosen = QFileDialog.getExistingDirectory(
                self, "Choose a folder for the CSV", str(self._export_dir)
            )
            if not chosen:
                return None
            folder = Path(chosen)
        rows = self.shown_rows()
        name = csv_name(self.collection.currentText(), bool(self.filter.text().strip()))
        try:
            path = free_path(folder, name)
            count = write_csv(path, rows)
        except OSError as exc:
            log.warning("CSV export to %s failed", folder, exc_info=True)
            QMessageBox.warning(
                self,
                "Couldn't write the CSV",
                f"{exc.strerror or exc}\n\nFolder: {folder}\n\nThe details are in "
                "the log (Settings, or data/cache/logs/ui.log).",
            )
            return None
        self._export_dir = folder
        self.saved.setText(
            f"Saved {count} row{'s' if count != 1 else ''} to {path.name} · "
            f'<a href="reveal">{reveal_label()}</a>'
        )
        self.saved.setToolTip(str(path))
        self._saved_path = path
        self.saved.show()
        return path

    def _reveal_saved(self, _link: str) -> None:
        if self._saved_path is not None:
            reveal(self._saved_path)

    def _open(self, index) -> None:
        r = index.data(ROW) or self.proxy.index(index.row(), 0).data(ROW)
        if r is not None:
            self.open_in_search.emit(
                self.collection.currentText(), r.clip_path, r.shot_index
            )

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        ok = self.workers.shutdown(timeout_ms)
        return self.thumb_workers.shutdown(timeout_ms) and ok
