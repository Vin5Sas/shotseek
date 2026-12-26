"""Small building blocks: chips, a wrapping layout, and the clip timeline strip."""

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPalette
from PySide6.QtWidgets import QLayout, QSizePolicy, QToolButton, QWidget


class Chip(QToolButton):
    """A rounded label; kind ("exclude", "image", "like", "tag") sets its colour.

    removable chips show a × and emit removed; checkable chips (tags) toggle.
    """

    removed = Signal()

    def __init__(
        self, text: str, kind: str = "tag", removable: bool = False, parent=None
    ):
        super().__init__(parent)
        self.value = text
        self.setProperty("chip", kind)
        self.setText(f"{text}  ×" if removable else text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"Remove '{text}'" if removable else text)
        if removable:
            self.clicked.connect(lambda _checked=False: self.removed.emit())
        else:
            self.setCheckable(kind == "tag")


class FlowLayout(QLayout):
    """Lays widgets out left to right and wraps onto new lines (for chips)."""

    def __init__(self, parent=None, spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._place(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def clear(self) -> None:
        while self._items:
            item = self._items.pop()
            if item.widget():
                item.widget().deleteLater()

    def _place(self, rect: QRect, move: bool) -> int:
        x, y, line = rect.x(), rect.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            if x + hint.width() > rect.right() + 1 and line > 0:
                x, y, line = rect.x(), y + line + self._spacing, 0
            if move:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + self._spacing
            line = max(line, hint.height())
        return y + line - rect.y()


class TimelineStrip(QWidget):
    """The whole clip as a bar: one segment per detected shot, the current one lit."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.shots: tuple[tuple[int, float, float], ...] = ()
        self.current: int | None = None
        self.accent = QColor("#F0A23C")
        self.setMinimumHeight(18)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Clip timeline")

    def set_shots(self, shots, current: int | None) -> None:
        self.shots, self.current = tuple(shots), current
        n = len(self.shots)
        self.setToolTip(
            f"Shot {current} of {n} in this clip"
            if current is not None
            else f"{n} shots"
        )
        self.update()

    def sizeHint(self):
        return QSize(200, 18)

    def paintEvent(self, event):
        if not self.shots:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        start = self.shots[0][1]
        total = max(self.shots[-1][2] - start, 1e-6)
        width, gap = self.width(), 2
        idle = self.palette().color(QPalette.ColorRole.Mid)
        for index, s, e in self.shots:
            x0 = (s - start) / total * width
            x1 = (e - start) / total * width
            r = QRect(int(x0), 0, max(int(x1 - x0) - gap, 2), self.height())
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(self.accent if index == self.current else idle)
            p.drawRoundedRect(r, 3, 3)
        p.end()
