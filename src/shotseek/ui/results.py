"""The results grid: thumbnails with file, shot and score, best first.

Only the cells on screen are drawn, and thumbnails load in the background, so a
search with thousands of results scrolls as smoothly as one with ten. After the
"weaker matches below" divider, results are drawn dimmer. Shots can be dragged out
to Finder, an editor or ComfyUI as file links; the drag only ever offers to *copy*,
so dropping it can never move your original clip.
"""

from dataclasses import dataclass

from PySide6.QtCore import (
    QAbstractListModel,
    QMimeData,
    QRect,
    QSize,
    Qt,
    QUrl,
)
from PySide6.QtGui import QColor, QDrag, QFont, QFontDatabase, QPainter, QPalette, QPen
from PySide6.QtWidgets import QAbstractItemView, QListView, QStyle, QStyledItemDelegate

from shotseek.ui import searchtext

HIT = Qt.ItemDataRole.UserRole + 1
KIND = Qt.ItemDataRole.UserRole + 2
WEAK = Qt.ItemDataRole.UserRole + 3

CELL = QSize(212, 156)  # thumbnail 16:9 at 200 px wide, plus a caption line
THUMB = QSize(200, 112)


@dataclass(frozen=True)
class Divider:
    text: str = "weaker matches below"
    note: bool = False  # a message row (e.g. a collection that wasn't searched)


class ResultsModel(QAbstractListModel):
    """Hits, with a Divider row where the weaker matches begin."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list = []
        self.weak_from: int | None = None  # row index of the divider
        self.digits = 3

    def set_hits(self, hits, weaker_at: int | None, digits: int = 3, notes=()) -> None:
        self.beginResetModel()
        self.digits = digits
        rows = list(hits)
        if weaker_at is not None:
            rows.insert(weaker_at, Divider())
        rows += [Divider(text=n, note=True) for n in notes]
        self.weak_from = weaker_at
        self.rows = rows
        self.endResetModel()

    def hits(self) -> list:
        return [r for r in self.rows if not isinstance(r, Divider)]

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = self.rows[index.row()]
        if role == KIND:
            return "divider" if isinstance(row, Divider) else "hit"
        if isinstance(row, Divider):
            return row.text if role == Qt.ItemDataRole.DisplayRole else None
        if role == HIT:
            return row
        if role == WEAK:
            return self.weak_from is not None and index.row() > self.weak_from
        if role == Qt.ItemDataRole.DisplayRole:
            return searchtext.clip_label(row.clip_path, row.shot_index)
        if role == Qt.ItemDataRole.ToolTipRole:
            extra = f"\nalso at: {', '.join(row.also_at)}" if row.also_at else ""
            return (
                f"{row.collection}/{row.clip_path}\nshot {row.shot_index}  "
                f"{row.start_tc} - {row.end_tc}\nscore {row.score:.{self.digits}f}{extra}"
            )
        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        if isinstance(self.rows[index.row()], Divider):
            return Qt.ItemFlag.ItemIsEnabled
        return (
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsDragEnabled
        )

    def mimeTypes(self):
        return ["text/uri-list", "text/plain"]

    def mimeData(self, indexes):
        hits = [
            self.rows[i.row()]
            for i in indexes
            if not isinstance(self.rows[i.row()], Divider)
        ]
        data = QMimeData()
        files = [h.file for h in hits if h.file is not None and h.file.is_file()]
        data.setUrls([QUrl.fromLocalFile(str(f)) for f in files])
        data.setText(
            "\n".join(
                searchtext.copy_text(
                    h.file or f"{h.collection}/{h.clip_path}", h.start_tc, h.end_tc
                )
                for h in hits
            )
        )
        return data

    def supportedDragActions(self):
        return Qt.DropAction.CopyAction


class ResultDelegate(QStyledItemDelegate):
    """Draws one result cell (or the divider line)."""

    def __init__(self, view, thumbs, parent=None):
        super().__init__(parent)
        self.view = view
        self.thumbs = thumbs
        self.accent = QColor("#F0A23C")
        self.warning = QColor("#E3A06A")
        self.mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)

    def sizeHint(self, option, index):
        if index.data(KIND) == "divider":
            return QSize(max(self.view.viewport().width() - 24, CELL.width()), 34)
        return CELL

    def paint(self, painter: QPainter, option, index):
        pal = option.palette
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = option.rect
        if index.data(KIND) == "divider":
            painter.setPen(QPen(pal.color(QPalette.ColorRole.Mid), 1))
            mid = r.center().y()
            text = index.data()
            small = QFont(option.font)
            small.setPointSizeF(max(option.font.pointSizeF() - 1.5, 8))
            painter.setFont(small)
            tw = painter.fontMetrics().horizontalAdvance(text) + 24
            painter.drawLine(r.left() + 4, mid, r.center().x() - tw // 2, mid)
            painter.drawLine(r.center().x() + tw // 2, mid, r.right() - 4, mid)
            row = index.model().rows[index.row()]
            colour = (
                self.warning
                if getattr(row, "note", False)
                else pal.color(QPalette.ColorRole.PlaceholderText)
            )
            painter.setPen(colour)
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, text)
            painter.restore()
            return
        hit = index.data(HIT)
        if index.data(WEAK):
            painter.setOpacity(0.62)
        thumb_rect = QRect(r.left() + 6, r.top() + 6, THUMB.width(), THUMB.height())
        image = self.thumbs.get(hit.thumb, THUMB)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(pal.color(QPalette.ColorRole.AlternateBase))
        painter.drawRoundedRect(thumb_rect, 5, 5)
        if image is not None:
            img = image.size().scaled(THUMB, Qt.AspectRatioMode.KeepAspectRatio)
            target = QRect(0, 0, img.width(), img.height())
            target.moveCenter(thumb_rect.center())
            painter.drawImage(target, image)
        elif self.thumbs.failed(hit.thumb, THUMB):
            painter.setPen(pal.color(QPalette.ColorRole.PlaceholderText))
            painter.drawText(thumb_rect, Qt.AlignmentFlag.AlignCenter, "no preview")
        if option.state & QStyle.StateFlag.State_Selected:
            painter.setOpacity(1.0)
            painter.setPen(QPen(self.accent, 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(thumb_rect.adjusted(-3, -3, 3, 3), 7, 7)
        # caption line: "clip.mp4 · s1  +1 copy"           score
        text_rect = QRect(r.left() + 6, thumb_rect.bottom() + 6, THUMB.width(), 20)
        painter.setFont(self.mono)
        score = f"{hit.score:.{index.model().digits}f}"
        sw = painter.fontMetrics().horizontalAdvance(score)
        painter.setPen(pal.color(QPalette.ColorRole.Text))
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            score,
        )
        painter.setFont(option.font)
        label_rect = text_rect.adjusted(0, 0, -(sw + 8), 0)
        label = index.data()
        copies = (
            f"  +{len(hit.also_at)} cop{'y' if len(hit.also_at) == 1 else 'ies'}"
            if hit.also_at
            else ""
        )
        fm = painter.fontMetrics()
        cw = fm.horizontalAdvance(copies)
        painter.setPen(pal.color(QPalette.ColorRole.PlaceholderText))
        painter.drawText(
            label_rect.adjusted(0, 0, -cw, 0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            fm.elidedText(label, Qt.TextElideMode.ElideMiddle, label_rect.width() - cw),
        )
        if copies:
            painter.setPen(self.accent)
            x = label_rect.left() + min(
                fm.horizontalAdvance(label), label_rect.width() - cw
            )
            painter.drawText(
                QRect(x, label_rect.top(), cw, label_rect.height()),
                Qt.AlignmentFlag.AlignVCenter,
                copies,
            )
        painter.restore()


class ResultsView(QListView):
    """A grid that never rearranges items and only drags copies out."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)  # items can't be moved around
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(200)
        self.setSpacing(6)
        self.setUniformItemSizes(False)  # the divider is a full-width row
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setDragEnabled(True)
        self.setDefaultDropAction(Qt.DropAction.CopyAction)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setMouseTracking(True)
        self.setAccessibleName("Search results")

    def startDrag(self, supported):
        indexes = [i for i in self.selectedIndexes() if i.data(KIND) == "hit"]
        if not indexes:
            return
        drag = QDrag(self)
        drag.setMimeData(self.model().mimeData(indexes))
        drag.exec(Qt.DropAction.CopyAction)  # copy only: the original is never moved

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.scheduleDelayedItemsLayout()  # the divider follows the new width
