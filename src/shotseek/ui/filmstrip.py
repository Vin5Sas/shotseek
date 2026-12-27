"""All the matching shots of one clip, in a strip that scrolls sideways.

With "One result per clip" on, the grid shows each clip's best shot and a "+2" for
the others. This window shows them all, best first, each with its score. It uses the
same model, painting and thumbnails as the grid, so it behaves the same way:
click shows the shot in the details pane, double-click opens it in the player, and
right-click gives the same menu. Thumbnails load only as they scroll into view.
"""

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QDialog, QLabel, QListView, QVBoxLayout

from shotseek.ui import searchtext
from shotseek.ui.results import (
    CELL,
    HIT,
    KIND,
    ResultDelegate,
    ResultsModel,
    ResultsView,
)


class FilmStrip(QDialog):
    chosen = Signal(object)  # a hit was clicked
    opened = Signal(object)  # a hit was double-clicked
    menu_requested = Signal(object, list, object)  # hit, selected hits, global pos

    def __init__(self, hits: list, thumbs, digits: int = 3, parent=None):
        super().__init__(parent)
        first = hits[0]
        name = searchtext.clip_label(first.clip_path, first.shot_index).split(" · ")[0]
        self.setWindowTitle(f"{name}: {len(hits)} matching shots")
        self.setWindowFlag(Qt.WindowType.Tool, True)  # floats over the main window
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.model = ResultsModel(self)
        self.model.set_hits(hits, None, digits=digits)
        self.view = ResultsView()
        self.view.setWrapping(False)  # one row, scrolled sideways
        self.view.setFlow(QListView.Flow.LeftToRight)
        self.view.setHorizontalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setModel(self.model)
        self.view.setItemDelegate(ResultDelegate(self.view, thumbs, self.view))
        self.view.setAccessibleName("Matching shots of this clip")
        self.view.clicked.connect(lambda i: self._emit(self.chosen, i))
        self.view.doubleClicked.connect(lambda i: self._emit(self.opened, i))
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._menu)
        # the thumbnail cache outlives this window: connect a method (Qt drops the
        # connection when the window is deleted) and disconnect on close as well
        self._thumbs = thumbs
        thumbs.loaded.connect(self._thumb_loaded)
        note = QLabel(
            "Best first. Click: show it · double-click: open in player · "
            "right-click: more"
        )
        note.setProperty("muted", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(note)
        layout.addWidget(self.view)
        height = CELL.height() + 30  # one row of results and a scroll bar
        self.view.setMinimumHeight(height)
        width = min(5, len(hits)) * (CELL.width() + 14) + 30
        self.resize(QSize(max(420, width), height + 60))

    def _thumb_loaded(self, _path: str) -> None:
        self.view.viewport().update()

    def closeEvent(self, event) -> None:
        try:
            self._thumbs.loaded.disconnect(self._thumb_loaded)
        except (RuntimeError, TypeError):
            pass  # already gone
        super().closeEvent(event)

    def hits(self) -> list:
        return self.model.hits()

    def _emit(self, signal, index) -> None:
        if index.isValid() and index.data(KIND) == "hit":
            signal.emit(index.data(HIT))

    def _menu(self, pos) -> None:
        index = self.view.indexAt(pos)
        if not index.isValid() or index.data(KIND) != "hit":
            return
        if not self.view.selectionModel().isSelected(index):
            self.view.setCurrentIndex(index)
        rows = sorted({i.row() for i in self.view.selectedIndexes()})
        selected = [self.model.rows[r] for r in rows]
        self.menu_requested.emit(
            index.data(HIT), selected, self.view.viewport().mapToGlobal(pos)
        )
