"""The Search tab: search bar, collections and tags on the left, results in the
middle, the selected shot on the right. Panes are split by draggable dividers.

Searches run in the background (the window never freezes) through the service
layer, so they give exactly the CLI's results. A new search replaces one still
running. While another process (say `shotseek sync`) updates a ticked collection, a
banner says so; results then come from the index as it was before the update.
"""

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from shotseek import embed, history, library, query, store, tags, testbench
from shotseek.searching import SearchRequest
from shotseek.ui import searchtext
from shotseek.ui.detail import DetailPane, open_hit, reveal
from shotseek.ui.filmstrip import FilmStrip
from shotseek.ui.results import HIT, KIND, ResultDelegate, ResultsModel, ResultsView
from shotseek.ui.service import Hit
from shotseek.ui.thumbs import ThumbCache
from shotseek.ui.widgets import Chip, FlowLayout
from shotseek.ui.workers import Workers

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
MAX_IMAGES = 10
# errors a user can fix (shown in the results area, not as a crash dialog)
EXPECTED = (store.StoreError, embed.EmbedError, tags.TagError, library.LibraryError)
AUTO = "Automatic"
MAX_TOP = 5000  # Show more stops here


def _panel_toggle(tip: str) -> QToolButton:
    button = QToolButton()
    button.setCheckable(True)
    button.setToolTip(tip)
    button.setAccessibleName(tip)
    button.setProperty("panel_toggle", True)
    return button


def _muted(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setProperty("muted", True)
    label.setWordWrap(True)
    return label


# --- search bar ------------------------------------------------------------------------------


class HistoryPopup(QFrame):
    """Recent searches under the search bar: click to run again, × to forget one."""

    chosen = Signal(object)  # history.Entry
    removed = Signal(int)
    cleared = Signal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("popup")
        self.entries: list[history.Entry] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        head = QHBoxLayout()
        title = _muted("RECENT SEARCHES")
        title.setProperty("heading", True)
        self.clear_button = QPushButton("Clear all")
        self.clear_button.setToolTip("Forget all recent searches")
        self.clear_button.setProperty("link", True)
        self.clear_button.clicked.connect(self._clear)
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self.clear_button)
        layout.addLayout(head)
        self.list = QListWidget()
        self.list.setObjectName("history")
        self.list.itemActivated.connect(self._activate)
        self.list.itemClicked.connect(self._activate)
        layout.addWidget(self.list)
        tip = _muted(
            'To leave something out, type -smoke or not: smoke. Quotes for phrases: -"lens flare".'
        )
        layout.addWidget(tip)

    def show_entries(self, entries: list[history.Entry], anchor: QWidget) -> None:
        self.entries = list(entries)
        self.list.clear()
        for i, e in enumerate(self.entries):
            item = QListWidgetItem()
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(6, 2, 2, 2)
            text = e.text or (f"image: {Path(e.images[0]).name}" if e.images else "")
            label = QLabel(text)
            label.setTextFormat(Qt.TextFormat.PlainText)
            line.addWidget(label, 1)
            for ex in e.exclude[:3]:
                line.addWidget(Chip(f"not: {ex}", "exclude"))
            if e.collections:
                line.addWidget(_muted(", ".join(e.collections)))
            forget = QToolButton()
            forget.setText("×")
            forget.setAutoRaise(True)
            forget.setToolTip("Remove from recent searches")
            forget.clicked.connect(lambda _=False, i=i: self.removed.emit(i))
            line.addWidget(forget)
            item.setSizeHint(row.sizeHint())
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
        self.list.setFixedHeight(min(len(self.entries), 5) * 34 + 6)
        self.clear_button.setEnabled(bool(self.entries))
        self.setFixedWidth(max(anchor.width(), 420))
        self.move(anchor.mapToGlobal(QPoint(0, anchor.height() + 4)))
        if self.entries:
            self.show()

    def _activate(self, item) -> None:
        i = self.list.row(item)
        if 0 <= i < len(self.entries):
            self.hide()
            self.chosen.emit(self.entries[i])

    def _clear(self) -> None:
        self.hide()
        self.cleared.emit()


class SearchBar(QFrame):
    """Words, exclusion chips, example-image chips and a 'like' chip."""

    submitted = Signal()
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("searchbar")
        self.setAcceptDrops(True)
        self.exclusions: list[str] = []
        self.images: list[Path] = []
        self.likes: list[tuple[str, str]] = []  # (value "clip@shot", label)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 6, 4)
        layout.setSpacing(6)
        icon = QLabel("⌕")
        icon.setProperty("muted", True)
        layout.addWidget(icon)
        self.edit = QLineEdit()
        self.edit.setToolTip(
            "Describe the shot. Leave things out with -smoke or not: smoke; keep phrases together with quotes. Drop images here to search by example."
        )
        self.edit.setObjectName("query")
        self.edit.setPlaceholderText(
            "Describe the shot, e.g. a bonfire at night -smoke"
        )
        self.edit.setClearButtonEnabled(True)
        for action in self.edit.findChildren(QAction):  # the built-in × button
            action.setToolTip("Clear the search box")
        self.edit.textEdited.connect(self._edited)
        self.edit.returnPressed.connect(self._submit)
        self.edit.installEventFilter(self)
        layout.addWidget(self.edit, 1)
        self.chips_box = QWidget()
        self.chips = QHBoxLayout(self.chips_box)
        self.chips.setContentsMargins(0, 0, 0, 0)
        self.chips.setSpacing(4)
        layout.addWidget(self.chips_box)
        self.history = HistoryPopup(self)

    # --- typing -------------------------------------------------------------------------

    def _edited(self, text: str) -> None:
        if text.endswith(" ") and text.count('"') % 2 == 0:
            self._take_exclusions()
        self.changed.emit()

    def _take_exclusions(self) -> None:
        text = self.edit.text()
        describe, excluded = searchtext.split_query(text)
        if not excluded:
            return
        for e in excluded:
            self.add_exclusion(e)
        self.edit.setText(describe + (" " if describe and text.endswith(" ") else ""))

    def _submit(self) -> None:
        if self.edit.text().count('"') % 2 == 0:
            self._take_exclusions()
        self.history.hide()
        self.submitted.emit()

    def eventFilter(self, obj, event):
        if (
            obj is self.edit
            and event.type() == QEvent.Type.MouseButtonPress
            and self.is_empty()
        ):
            QTimer.singleShot(0, self.show_history)
        return super().eventFilter(obj, event)

    def show_history(self) -> None:
        self.history.show_entries(self.parent_tab().recent_searches(), self)

    def parent_tab(self):
        w = self.parent()
        while w is not None and not hasattr(w, "recent_searches"):
            w = w.parent()
        return w

    # --- chips --------------------------------------------------------------------------

    def _add_chip(self, chip: Chip, on_remove) -> None:
        chip.removed.connect(
            lambda: (on_remove(), chip.deleteLater(), self.changed.emit())
        )
        self.chips.addWidget(chip)

    def add_exclusion(self, term: str) -> None:
        term = term.strip()
        if not term or term.casefold() in (e.casefold() for e in self.exclusions):
            return
        self.exclusions.append(term)
        self._add_chip(
            Chip(f"not: {term}", "exclude", removable=True),
            lambda: self.exclusions.remove(term),
        )

    def add_image(self, path: Path) -> bool:
        path = Path(path)
        if (
            len(self.images) >= MAX_IMAGES
            or path.suffix.lower() not in IMAGE_TYPES
            or not path.is_file()
            or path in self.images
        ):
            return False
        self.images.append(path)
        self._add_chip(
            Chip(path.name, "image", removable=True), lambda: self.images.remove(path)
        )
        self.changed.emit()
        return True

    def set_like(self, value: str, label: str) -> None:
        self.clear_chips(kind="like")
        self.likes = [(value, label)]
        self._add_chip(
            Chip(f"like: {label}", "like", removable=True), lambda: self.likes.clear()
        )

    def clear_chips(self, kind: str | None = None) -> None:
        for i in reversed(range(self.chips.count())):
            w = self.chips.itemAt(i).widget()
            if isinstance(w, Chip) and (kind is None or w.property("chip") == kind):
                w.deleteLater()
                self.chips.takeAt(i)
        if kind in (None, "exclude"):
            self.exclusions = []
        if kind in (None, "image"):
            self.images = []
        if kind in (None, "like"):
            self.likes = []

    def is_empty(self) -> bool:
        return not (
            self.edit.text().strip() or self.exclusions or self.images or self.likes
        )

    # --- dropping images ----------------------------------------------------------------

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if urls and all(
            u.isLocalFile() and Path(u.toLocalFile()).suffix.lower() in IMAGE_TYPES
            for u in urls
        ):
            event.acceptProposedAction()

    def dropEvent(self, event):
        for url in event.mimeData().urls()[:MAX_IMAGES]:
            self.add_image(Path(url.toLocalFile()))
        event.acceptProposedAction()


# --- left sidebar ----------------------------------------------------------------------------


class Sidebar(QScrollArea):
    collections_changed = Signal()
    tags_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        # never scroll sideways: chips wrap onto new lines instead
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("sidebar")
        self.layout_ = QVBoxLayout(body)
        self.layout_.setContentsMargins(14, 14, 14, 14)
        self.layout_.setSpacing(8)
        heading = _muted("COLLECTIONS")
        heading.setProperty("heading", True)
        self.layout_.addWidget(heading)
        self.collections_box = QVBoxLayout()
        self.layout_.addLayout(self.collections_box)
        self.collection_checks: dict[str, QCheckBox] = {}
        self.tags_box = QVBoxLayout()
        self.layout_.addSpacing(8)
        self.layout_.addLayout(self.tags_box)
        self.tag_chips: dict[str, Chip] = {}
        self.layout_.addStretch(1)
        source_label = _muted("TAGS FROM")
        source_label.setProperty("heading", True)
        self.tag_source = QComboBox()
        self.tag_source.setToolTip(
            "Where the tag filters come from: CLIP or a caption set. Ranking is "
            "always CLIP; this only decides which shots the tag chips keep."
        )
        # don't let a long caption-set name force the sidebar wider
        self.tag_source.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.tag_source.setMinimumContentsLength(6)
        self.layout_.addWidget(source_label)
        self.layout_.addWidget(self.tag_source)
        self.setWidget(body)

    def set_collections(self, infos, ticked: list[str]) -> None:
        # remove every row (tick box, count and any "no collections" note), not just
        # the tick boxes: leftover rows piled up as blank lines with only a count
        while self.collections_box.count():
            item = self.collections_box.takeAt(0)
            if item.widget() is not None:
                item.widget().setParent(None)
                item.widget().deleteLater()
        self.collection_checks = {}
        for info in infos:
            check = QCheckBox(info.name)
            check.setChecked(info.name in ticked)
            check.setToolTip(f"{info.clips} clips, {info.shots} shots")
            count = _muted(str(info.shots))
            line = QHBoxLayout()
            line.addWidget(check, 1)
            line.addWidget(count)
            holder = QWidget()
            holder.setLayout(line)
            line.setContentsMargins(0, 0, 0, 0)
            self.collections_box.addWidget(holder)
            check.toggled.connect(lambda _on: self.collections_changed.emit())
            self.collection_checks[info.name] = check
            check.holder = holder
        if not infos:
            self.collections_box.addWidget(
                _muted("No indexed collections yet. Add one on the Library tab.")
            )

    def ticked(self) -> list[str]:
        return [n for n, c in self.collection_checks.items() if c.isChecked()]

    def set_tag_groups(self, groups) -> None:
        while self.tags_box.count():
            item = self.tags_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.tag_chips = {}
        for name, labels in groups:
            heading = _muted(name.replace("_", " ").upper())
            heading.setProperty("heading", True)
            self.tags_box.addWidget(heading)
            box = QWidget()
            flow = FlowLayout(box)
            for label in labels:
                chip = Chip(label, "tag")
                chip.toggled.connect(lambda _on: self.tags_changed.emit())
                flow.addWidget(chip)
                self.tag_chips[label] = chip
            self.tags_box.addWidget(box)

    def wanted_tags(self) -> list[str]:
        return [label for label, chip in self.tag_chips.items() if chip.isChecked()]


# --- advanced options ------------------------------------------------------------------------


def _reset_button(tip: str) -> QToolButton:
    button = QToolButton()
    button.setText("↺")
    button.setToolTip(tip)
    button.setAccessibleName(tip)
    button.setProperty("reset", True)
    return button


class Advanced(QFrame):
    """Options most searches never need, in two compact rows."""

    def __init__(self, top: int, parent=None):
        super().__init__(parent)
        self.setObjectName("advanced")
        self.model = QComboBox()
        self.model.setToolTip(
            "Which model and crop to search with. Automatic: what the first ticked collection is indexed with. Collections without it are skipped, with a note."
        )
        self.model.setMinimumWidth(200)
        self.top = QSpinBox()
        self.top.setRange(5, 500)
        self.top.setValue(top)
        self.weight = QDoubleSpinBox()
        self.weight.setRange(0.0, 3.0)
        self.weight.setSingleStep(0.1)
        self.weight.setValue(query.DEFAULT_NEGATIVE_WEIGHT)
        self.templates = QCheckBox("Use prompt templates for short queries")
        self.templates.setToolTip(
            "Short queries like 'forest' are also tried as 'a photo of a forest' and similar phrasings, then averaged. On by default."
        )
        self.templates.setChecked(True)
        self.merge = QCheckBox(
            "Merge caption keywords (opt-in; it didn't beat plain CLIP)"
        )
        self.merge.setToolTip(
            "Also match the query against caption keywords. Off by default: in the "
            "tests it didn't beat plain CLIP."
        )
        self.caption_set = QComboBox()
        self.caption_set.setToolTip(
            "Which caption set's keywords to merge in, when merging is on"
        )
        self.caption_set.setEnabled(False)
        self.merge.toggled.connect(self.caption_set.setEnabled)
        self.caption_set.setMinimumWidth(160)
        self.default_top = top
        self.reset_top = _reset_button("Back to the default number of results")
        self.reset_top.clicked.connect(lambda: self.top.setValue(self.default_top))
        self.reset_weight = _reset_button(
            f"Back to the default ({query.DEFAULT_NEGATIVE_WEIGHT:g}, as in the CLI)"
        )
        self.reset_weight.clicked.connect(
            lambda: self.weight.setValue(query.DEFAULT_NEGATIVE_WEIGHT)
        )
        self.top.setToolTip("How many shots to show (Show more adds the next ones)")
        self.weight.setToolTip(
            "How strongly 'not:' terms push results down (CLI: --not-weight)"
        )
        row1 = QHBoxLayout()
        row2 = QHBoxLayout()
        for row, items in (
            (
                row1,
                (
                    ("Model and crop", self.model),
                    ("Results", self.top),
                    (None, self.reset_top),
                    ("Exclusion weight", self.weight),
                    (None, self.reset_weight),
                ),
            ),
            (
                row2,
                (
                    (None, self.templates),
                    (None, self.merge),
                    ("Caption set", self.caption_set),
                ),
            ),
        ):
            row.setSpacing(8)
            for label, widget in items:
                if label:
                    row.addWidget(_muted(label))
                row.addWidget(widget)
                row.addSpacing(4 if widget in (self.top, self.weight) else 14)
            row.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 10)
        layout.setSpacing(8)
        layout.addLayout(row1)
        layout.addLayout(row2)

    def set_variants(self, variants: list[str]) -> None:
        current = self.model.currentText()
        self.model.clear()
        self.model.addItem(AUTO)
        self.model.addItems(variants)
        if current in variants:
            self.model.setCurrentText(current)

    def set_caption_sets(self, sets: list[str]) -> None:
        self.caption_set.clear()
        self.caption_set.addItem(AUTO)
        self.caption_set.addItems(sets)


# --- the tab ---------------------------------------------------------------------------------


class SearchTab(QWidget):
    status = Signal(str)  # text for the window's status bar

    def __init__(self, service, prefs, reporter=None, parent=None):
        super().__init__(parent)
        self.service, self.prefs, self.reporter = service, prefs, reporter
        self.workers = Workers(max_threads=1, parent=self)  # one search at a time
        self.thumb_workers = Workers(max_threads=2, parent=self)
        self.thumbs = ThumbCache(
            self.thumb_workers, prefs.thumb_budget_mb * 1024 * 1024, self
        )
        self._job = None
        self._serial = 0
        self.last_outcome = None
        self.last_request: SearchRequest | None = None
        self._was_busy: set[str] = set()
        self._keep_view = None  # (scroll position, selected shot) kept across Show more
        self._collapsed: set[str] = set()  # folded collections in the grouped view
        self.dev_mode = prefs.dev_mode  # 👍/👎 in the detail pane
        self._verdicts: dict | None = None  # judgments, read when first needed

        # search bar row
        self.bar = SearchBar()
        self.bar.submitted.connect(self.run_search)
        self.image_button = QPushButton("Image…")
        self.image_button.setToolTip(
            "Search with example images (or drop them on the search bar)"
        )
        self.image_button.clicked.connect(self._pick_images)
        self.advanced_button = QPushButton("Advanced")
        self.advanced_button.setToolTip(
            "Model, number of results, how strongly 'not:' words count, and other options"
        )
        self.advanced_button.setCheckable(True)
        self.search_button = QPushButton("Search")
        self.search_button.setToolTip(
            "Search the ticked collections (Enter does the same)"
        )
        self.search_button.setProperty("primary", True)
        self.search_button.clicked.connect(lambda: self.run_search())
        top = QHBoxLayout()
        top.setContentsMargins(14, 12, 14, 6)
        top.setSpacing(10)
        top.addWidget(self.bar, 1)
        for b in (self.image_button, self.advanced_button, self.search_button):
            top.addWidget(b)
        top_box = QFrame()
        top_box.setObjectName("toolbar")
        top_outer = QVBoxLayout(top_box)
        top_outer.setContentsMargins(0, 0, 0, 8)
        top_outer.setSpacing(0)
        top_outer.addLayout(top)
        self.hint = _muted(
            'Leave things out with -smoke or not: smoke · phrases in quotes: -"lens flare"'
            " · drop images on the bar to search by example"
        )
        self.hint.setContentsMargins(16, 0, 14, 0)
        top_outer.addWidget(self.hint)
        self.advanced = Advanced(prefs.top)
        self.advanced.hide()
        self.advanced_button.toggled.connect(self.advanced.setVisible)

        # busy banner
        self.banner = QFrame()
        self.banner.setObjectName("banner")
        banner_line = QHBoxLayout(self.banner)
        banner_line.setContentsMargins(14, 6, 14, 6)
        self.banner_text = QLabel()
        self.banner_text.setTextFormat(Qt.TextFormat.PlainText)
        self.banner_text.setWordWrap(True)
        self.refresh_button = QPushButton("Refresh results")
        self.refresh_button.setToolTip(
            "Run the last search again, e.g. after a sync added clips"
        )
        self.refresh_button.setProperty("link", True)
        self.refresh_button.clicked.connect(self.refresh)
        banner_line.addWidget(self.banner_text, 1)
        banner_line.addWidget(self.refresh_button)
        self.banner.hide()

        # panes
        self.sidebar = Sidebar()
        self.sidebar.collections_changed.connect(self._collections_toggled)
        self.sidebar.tags_changed.connect(self._rerun)
        self.sidebar.tag_source.currentIndexChanged.connect(self._tag_source_changed)
        self.model = ResultsModel(self)
        self.view = ResultsView()
        self.view.setModel(self.model)
        self.view.setItemDelegate(ResultDelegate(self.view, self.thumbs, self.view))
        self._clip_shots: dict = {}  # (collection, clip_id) -> its matching shots
        self._strip = None
        self.view.selectionModel().currentChanged.connect(self._selected)
        self.view.clicked.connect(self._row_clicked)
        self.view.doubleClicked.connect(
            lambda i: self.detail.hit and self.detail._open()
        )
        self.thumbs.loaded.connect(lambda _: self.view.viewport().update())
        self.summary = _muted()
        self.message = _muted("Type a description and press Return.")
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.setProperty("message", True)
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(10, 8, 10, 6)
        self.left_toggle = _panel_toggle(
            "Hide or show the filters (collections and tags)"
        )
        self.right_toggle = _panel_toggle("Hide or show the shot details")
        self.left_toggle.clicked.connect(lambda: self.toggle_panel(0))
        self.right_toggle.clicked.connect(lambda: self.toggle_panel(2))
        header = QHBoxLayout()
        header.setSpacing(6)
        header.addWidget(self.left_toggle)
        header.addWidget(self.summary, 1)
        self.group_check = QCheckBox("Group by collection")
        self.group_check.setToolTip(
            "Show each collection's own best results in its own section (click a "
            "section's name to fold it). Off: the best results of all collections together."
        )
        self.group_check.setChecked(prefs.group_by_collection)
        self.group_check.toggled.connect(self._group_toggled)
        self.one_check = QCheckBox("One result per clip")
        self.one_check.setToolTip(
            "Show only each clip's best-matching shot; '+2' on it means two more shots "
            "of that clip matched. Display only: scores and order don't change."
        )
        self.one_check.setChecked(prefs.one_per_clip)
        self.one_check.toggled.connect(self._one_toggled)
        header.addWidget(self.one_check)
        header.addWidget(self.group_check)
        header.addWidget(self.right_toggle)
        center_layout.addLayout(header)
        self.notice = QLabel()
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setWordWrap(True)
        self.notice.setProperty("warning", True)
        self.notice.hide()
        center_layout.addWidget(self.notice)
        center_layout.addWidget(self.message)
        center_layout.addWidget(self.view, 1)
        self.more_button = QPushButton("Show more")
        self.more_button.setToolTip(
            "Add the next results below (same search, more of it)"
        )
        self.more_button.clicked.connect(self.show_more)
        self.more_button.hide()
        more_line = QHBoxLayout()
        more_line.addStretch(1)
        more_line.addWidget(self.more_button)
        more_line.addStretch(1)
        center_layout.addLayout(more_line)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._context_menu)
        drag_hint = _muted(
            "Drag shots into Finder, an editor or ComfyUI (always as a copy) · double-click opens your player"
        )
        center_layout.addWidget(drag_hint)
        self.detail = DetailPane(self.thumbs)
        self.detail.find_similar.connect(self.find_similar)
        self.detail.player_choice = lambda: self.prefs.player
        self.detail.judged.connect(self._judged)
        self.detail.more_clicked.connect(
            lambda: self.detail.hit is not None and self.show_strip(self.detail.hit)
        )
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("search_split")
        self.splitter.setChildrenCollapsible(
            True
        )  # drag a side pane past its minimum to stow it
        for w in (self.sidebar, center, self.detail):
            self.splitter.addWidget(w)
        self.splitter.setCollapsible(1, False)  # the results never disappear
        self.splitter.setStretchFactor(1, 1)
        saved = prefs.splitters.get("search")
        self.splitter.setSizes(saved if saved and len(saved) == 3 else [230, 700, 340])
        self._restore_sizes = {0: 230, 2: 340}
        self.splitter.splitterMoved.connect(lambda *_: self._update_toggles())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top_box)
        layout.addWidget(self.advanced)
        layout.addWidget(self.banner)
        layout.addWidget(self.splitter, 1)

        QShortcut(QKeySequence.StandardKey.Find, self, activated=self.bar.edit.setFocus)
        QShortcut(QKeySequence.StandardKey.Copy, self.view, activated=self.copy_paths)
        self.bar.history.chosen.connect(self.use_history)
        self.bar.history.removed.connect(self._forget)
        self.bar.history.cleared.connect(self._forget_all)

        self.busy_timer = QTimer(self)
        self.busy_timer.setInterval(3000)
        self.busy_timer.timeout.connect(self.check_busy)
        self.reload_collections()
        self._update_toggles()

    # --- side panes: dynamic minimum, stow and restore ----------------------------------

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # side panes keep a minimum in proportion to the window; dragging one below
        # it stows the pane (the toggle buttons bring it back at its old size)
        width = max(self.width(), 600)
        self.sidebar.setMinimumWidth(max(170, int(width * 0.13)))
        self.detail.setMinimumWidth(max(250, int(width * 0.19)))
        self._update_toggles()

    def toggle_panel(self, index: int) -> None:
        sizes = self.splitter.sizes()
        if sizes[index] > 0:
            self._restore_sizes[index] = sizes[index]
            sizes[1] += sizes[index]
            sizes[index] = 0
        else:
            want = max(
                self._restore_sizes.get(index, 0),
                self.splitter.widget(index).minimumWidth(),
            )
            sizes[index] = want
            sizes[1] = max(sizes[1] - want, 200)
        self.splitter.setSizes(sizes)
        self._update_toggles()

    def panel_open(self, index: int) -> bool:
        return self.splitter.sizes()[index] > 0

    def _update_toggles(self) -> None:
        left, right = self.panel_open(0), self.panel_open(2)
        self.left_toggle.setText("⟨" if left else "⟩")
        self.right_toggle.setText("⟩" if right else "⟨")
        self.left_toggle.setChecked(not left)
        self.right_toggle.setChecked(not right)

    # --- collections, tags, options -------------------------------------------------------

    def reload_collections(self) -> None:
        infos = [c for c in self.service.collections() if c.indexed]
        names = [c.name for c in infos]
        ticked = [n for n in self.prefs.collections if n in names]
        if not ticked:
            default = next((c.name for c in infos if c.is_default), None)
            ticked = [default] if default else names
        self.sidebar.set_collections(infos, ticked)
        self._infos = {c.name: c for c in infos}
        self._sidebar_changed()

    def _collections_toggled(self) -> None:
        self._sidebar_changed()
        self._rerun()

    def _rerun(self) -> None:
        """Filters apply as you click: re-run the current search, if there is one."""
        if self.last_request is not None and self.sidebar.ticked():
            self.run_search()

    def _sidebar_changed(self) -> None:
        names = self.sidebar.ticked()
        self.prefs.collections = names
        variants = sorted(
            {v for n in names for v in self._infos.get(n).models} if names else set()
        )
        self.advanced.set_variants(variants)
        sets = self.service.tag_sources(names)[1:] if names else []
        self.advanced.set_caption_sets(sets)
        combo = self.sidebar.tag_source
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        auto = self.service.default_tag_source(names) if names else "clip"
        combo.addItem(f"{AUTO} ({'CLIP' if auto == 'clip' else auto})", None)
        combo.addItem("CLIP", "clip")
        for s in sets:
            combo.addItem(f"captions {s}", s)
        index = combo.findData(current) if current else 0
        combo.setCurrentIndex(max(index, 0))
        combo.blockSignals(False)
        self._tag_source_changed()
        self.check_busy()

    def tag_source(self) -> str | None:
        return self.sidebar.tag_source.currentData()

    def _tag_source_changed(self) -> None:
        names = self.sidebar.ticked()
        source = self.tag_source() or (
            self.service.default_tag_source(names) if names else "clip"
        )
        wanted = set(self.sidebar.wanted_tags())
        self.sidebar.set_tag_groups(self.service.tag_groups(source))
        for label in wanted & set(self.sidebar.tag_chips):
            self.sidebar.tag_chips[label].setChecked(True)

    # --- building and running a search ----------------------------------------------------

    def build_request(self) -> SearchRequest:
        text = self.bar.edit.text()
        variant = self.advanced.model.currentText()
        model = crop = None
        if variant and variant != AUTO:
            model, crop = embed.split_variant(variant)
        caption_set = self.advanced.caption_set.currentText()
        return SearchRequest(
            collections=self.sidebar.ticked(),
            text=text,
            exclude=list(self.bar.exclusions),
            images=list(self.bar.images),
            likes=[v for v, _ in self.bar.likes],
            tags=self.sidebar.wanted_tags(),
            tag_source=self.tag_source(),
            top=self.advanced.top.value(),
            not_weight=self.advanced.weight.value(),
            with_captions=self.advanced.merge.isChecked(),
            caption_set=None if caption_set in ("", AUTO) else caption_set,
            model=model,
            crop=crop,
            templates=self.advanced.templates.isChecked(),
        )

    def run_search(
        self, request: SearchRequest | None = None, page: bool = False
    ) -> None:
        request = (
            request if isinstance(request, SearchRequest) else self.build_request()
        )
        if not page:
            self._keep_view = None
        if not request.collections:
            self._show_message("Tick at least one collection on the left.")
            return
        if not (request.text.strip() or request.images or request.likes):
            # exclusions alone are nothing to search for (as in the CLI)
            self._show_message(
                "Type a description, add an image, or pick Find similar."
            )
            return
        if self._job is not None:
            self._job.cancel()  # its result will be ignored
        self._serial += 1
        serial = self._serial
        self.last_request = request
        self.prefs.top = request.top
        loading = not self.service.loaded_models() and (
            request.text.strip() or request.images
        )
        self.status.emit(
            "Loading the model (first search only)…" if loading else "Searching…"
        )
        self.search_button.setEnabled(False)
        job = self.workers.start(lambda token: self.service.search(request))
        job.done.connect(lambda outcome: self._finished(serial, request, outcome))
        job.failed.connect(lambda exc, tb: self._failed(serial, exc, tb))
        job.finished.connect(
            lambda: serial == self._serial and self.search_button.setEnabled(True)
        )
        self._job = job

    def _finished(self, serial: int, request: SearchRequest, outcome) -> None:
        if serial != self._serial:
            return  # a newer search replaced this one
        self._job = None
        self.last_outcome = outcome
        keep = self._keep_view
        self._keep_view = None
        self.last_request = request
        notes = self._render(outcome)
        self.more_button.setVisible(
            bool(outcome.hits)
            and len(outcome.hits) >= request.top
            and request.top < MAX_TOP
        )
        self.more_button.setText(f"Show {self._page_size()} more")
        self.summary.setText(
            outcome.summary
            + (" · " + " · ".join(outcome.notes) if outcome.notes else "")
        )
        self.detail.clear()
        if outcome.hits:
            self.message.hide()
            row = 0
            if keep:
                _, selected = keep
                row = next(
                    (
                        i
                        for i, r in enumerate(self.model.rows)
                        if isinstance(r, Hit)
                        and (r.collection, r.clip_id, r.shot_index) == selected
                    ),
                    0,
                )
            self.view.setCurrentIndex(self.model.index(row, 0))
            if keep:
                QTimer.singleShot(
                    0, lambda v=keep[0]: self.view.verticalScrollBar().setValue(v)
                )
        elif notes:
            self._show_message("Nothing to show: " + " · ".join(notes))
        else:
            self._show_message(
                "No results (an empty collection, or no shot has all the ticked tags)."
            )
        self.status.emit(
            f"{len(outcome.hits)} shots from {outcome.keyframes_total:,} keyframes in "
            f"{outcome.elapsed_ms:.0f} ms · {outcome.variant}"
        )
        self._remember(request)

    def _failed(self, serial: int, exc, details: str) -> None:
        if serial != self._serial:
            return
        self._job = None
        self.model.set_hits([], None)
        self.detail.clear()
        if isinstance(exc, EXPECTED):
            self._show_message(str(exc))
            self.status.emit("Search didn't run")
        else:
            self._show_message(
                "Something went wrong while searching; the details are in the log."
            )
            self.status.emit("Search failed")
            if self.reporter is not None:
                self.reporter.report(exc, details)

    def _render(self, outcome) -> list[str]:
        """Fill the grid: pooled (best first) or grouped by collection."""
        fused = bool(outcome.fused_sets)
        digits = 4 if fused else 3
        hits, groups_in = outcome.hits, outcome.groups
        self._clip_shots = {}
        everything = [*outcome.hits, *(h for g in outcome.groups.values() for h in g)]
        for h in sorted(everything, key=lambda h: -h.score):
            shots = self._clip_shots.setdefault((h.collection, h.clip_id), [])
            if all(h.shot_index != o.shot_index for o in shots):
                shots.append(h)
        more: dict = {}
        if self.one_check.isChecked():
            hits, more = searchtext.one_per_clip(hits)
            groups_in = {}
            for name, group in outcome.groups.items():
                groups_in[name], extra = searchtext.one_per_clip(group)
                more.update(extra)
        self.model.more = more
        scores = [h.score for h in hits]
        notes = [
            f"'{name}' wasn't searched: {reason}" for name, reason in outcome.skipped
        ]
        grouped = (
            self.group_check.isChecked() and len(groups_in) + len(outcome.skipped) > 1
        )
        if grouped:
            line = None
            if not fused and scores and searchtext.WEAKER_GAP is not None:
                line = scores[0] - searchtext.WEAKER_GAP
            groups = sorted(
                groups_in.items(),
                key=lambda kv: (-(kv[1][0].score if kv[1] else float("-inf")), kv[0]),
            )
            self.model.set_groups(
                groups, line, outcome.skipped, self._collapsed, digits
            )
            self.notice.hide()
        else:
            weaker = None if fused else searchtext.weaker_start(scores)
            self.model.set_hits(hits, weaker, digits=digits)
            self.notice.setText(" · ".join(notes))
            self.notice.setVisible(bool(notes) and bool(hits))
        return notes

    def _one_toggled(self, on: bool) -> None:
        self.prefs.one_per_clip = on
        self._group_toggled(self.group_check.isChecked())

    def _group_toggled(self, on: bool) -> None:
        self.prefs.group_by_collection = on
        if self.last_outcome is not None:
            self._render(self.last_outcome)
            first = next(
                (i for i, r in enumerate(self.model.rows) if isinstance(r, Hit)), None
            )
            if first is not None:
                self.view.setCurrentIndex(self.model.index(first, 0))

    def _row_clicked(self, index) -> None:
        if index.data(KIND) != "section":
            return
        section = index.data(HIT)
        if section.note:
            return
        self._collapsed ^= {section.name}
        if self.last_outcome is not None:
            self._render(self.last_outcome)

    def _page_size(self) -> int:
        return self.advanced.top.value()

    def show_more(self) -> None:
        """The same search with the next page of results added below."""
        if self.last_request is None:
            return
        current = self.view.currentIndex().data(HIT)
        key = (
            (current.collection, current.clip_id, current.shot_index)
            if current
            else None
        )
        self._keep_view = (self.view.verticalScrollBar().value(), key)
        bigger = replace(
            self.last_request,
            top=min(self.last_request.top + self._page_size(), MAX_TOP),
        )
        self.run_search(bigger, page=True)

    def _selected_hits(self) -> list:
        rows = sorted({i.row() for i in self.view.selectedIndexes()})
        return [h for r in rows if isinstance(h := self.model.rows[r], Hit)]

    def copy_paths(self) -> None:
        hits = self._selected_hits()
        if hits:
            QApplication.clipboard().setText(
                "\n".join(searchtext.path_text(h) for h in hits)
            )

    def _context_menu(self, pos) -> None:
        index = self.view.indexAt(pos)
        if not index.isValid() or index.data(KIND) != "hit":
            return
        if not self.view.selectionModel().isSelected(index):
            self.view.setCurrentIndex(index)
        menu = self._hit_menu(index.data(HIT), self._selected_hits())
        menu.exec(self.view.viewport().mapToGlobal(pos))

    def _hit_menu(self, hit, hits: list) -> QMenu:
        """The right-click menu for a result (the grid's and the film strip's)."""
        hits = hits or [hit]
        menu = QMenu(self)
        clip = QApplication.clipboard()
        menu.addAction(
            "Copy path",
            lambda: clip.setText("\n".join(searchtext.path_text(h) for h in hits)),
        )
        menu.addAction(
            "Copy path + timecode",
            lambda: clip.setText(
                "\n".join(
                    searchtext.copy_text(searchtext.path_text(h), h.start_tc, h.end_tc)
                    for h in hits
                )
            ),
        )
        menu.addAction(
            "Copy timecode", lambda: clip.setText(f"{hit.start_tc} - {hit.end_tc}")
        )
        menu.addSeparator()
        found = hit.file is not None and hit.file.is_file()
        reveal_action = menu.addAction(
            self.detail.reveal_button.text(), lambda: reveal(hit.file)
        )
        play = menu.addAction(
            "Open in player", lambda: open_hit(hit, self.prefs.player)
        )
        reveal_action.setEnabled(found)
        play.setEnabled(found)
        menu.addAction("Find similar", lambda: self.find_similar(hit))
        shots = self._clip_shots.get((hit.collection, hit.clip_id), [])
        if len(shots) > 1:
            menu.addSeparator()
            menu.addAction(
                f"Show all {len(shots)} matching shots of this clip…",
                lambda: self.show_strip(hit),
            )
        return menu

    def show_strip(self, hit) -> None:
        """A floating strip with every matching shot of hit's clip, best first."""
        shots = self._clip_shots.get((hit.collection, hit.clip_id), [])
        if len(shots) < 2:
            return
        if self._strip is not None:
            self._strip.close()
        strip = FilmStrip(shots, self.thumbs, self.model.digits, self)
        strip.chosen.connect(self._show_hit)
        strip.opened.connect(lambda h: open_hit(h, self.prefs.player))
        strip.menu_requested.connect(
            lambda h, chosen, pos: self._hit_menu(h, chosen).exec(pos)
        )
        strip.destroyed.connect(lambda *_: setattr(self, "_strip", None))
        self._strip = strip
        strip.show()

    def _show_message(self, text: str) -> None:
        self.message.setText(text)
        self.message.show()

    def refresh(self) -> None:
        if self.last_request is not None:
            self.run_search(self.last_request)
        self.banner.hide()

    # --- selection and Find similar -------------------------------------------------------

    def _selected(self, current, _previous=None) -> None:
        if not current.isValid() or current.data(KIND) != "hit":
            return
        self._show_hit(current.data(HIT))

    def _show_hit(self, hit) -> None:
        variant = self.last_outcome.variant if self.last_outcome else None
        info = self.service.shot(
            hit.collection, hit.clip_id, hit.shot_index, variant, self.tag_source()
        )
        self.detail.show_shot(hit, info)
        shots = len(self._clip_shots.get((hit.collection, hit.clip_id), []))
        self.detail.set_more(shots if self.one_check.isChecked() else 0)
        self._show_judging(hit)

    # --- judging results (Dev mode) -------------------------------------------------------

    def set_dev_mode(self, on: bool) -> None:
        self.dev_mode = on
        self._verdicts = None  # read again: the file may have changed meanwhile
        if self.detail.hit is not None:
            self._show_judging(self.detail.hit)
        else:
            self.detail.show_judging(False)

    def judge_query(self) -> tuple[str, str]:
        """(the words of the last search, '') if its results can be judged, else
        ('', why not). Judging needs words alone: exclusions, images and Find similar
        change what a right answer means."""
        r = self.last_request
        if r is None or not r.text.strip():
            return "", "Search with words to judge the results."
        if r.exclude or r.images or r.likes:
            return "", (
                "Judging works for searches with words only (no exclusions, images "
                "or Find similar)."
            )
        text = testbench.clean_query(r.text)
        if not text:
            return "", "These words can't be stored as a test question."
        return text, ""

    def _verdict_map(self) -> dict:
        if self._verdicts is None:
            try:
                self._verdicts = testbench.load_judgments()
            except testbench.BenchError:
                self._verdicts = {}
        return self._verdicts

    def _show_judging(self, hit) -> None:
        if not self.dev_mode:
            self.detail.show_judging(False)
            return
        text, why = self.judge_query()
        verdict = (
            self._verdict_map().get((text, hit.collection, hit.clip_id))
            if text
            else None
        )
        self.detail.show_judging(True, text, verdict, why)

    def _judged(self, hit, verdict: str) -> None:
        text, why = self.judge_query()
        if not text:
            self.status.emit(why)
            return
        key = (text, hit.collection, hit.clip_id)
        try:
            if verdict == "clear":
                testbench.remove_judgment(text, hit.collection, hit.clip_id)
                self._verdict_map().pop(key, None)
                self.status.emit(f"Judgment removed for “{text}”")
            else:
                variant = self.last_outcome.variant if self.last_outcome else ""
                testbench.add_judgment(
                    testbench.Judgment(
                        text,
                        hit.collection,
                        hit.clip_id,
                        hit.clip_path,
                        verdict,
                        variant,
                    )
                )
                self._verdict_map()[key] = verdict
                mark = "👍" if verdict == "up" else "👎"
                self.status.emit(
                    f"Saved {mark} for “{text}”: {Path(hit.clip_path).name}"
                )
        except (OSError, testbench.BenchError) as exc:
            self.status.emit(f"Couldn't save the judgment: {exc}")
            self._show_judging(hit)

    def find_similar(self, hit) -> None:
        self.bar.edit.clear()
        self.bar.clear_chips()
        self.bar.set_like(
            f"{hit.clip_path}@{hit.shot_index}",
            searchtext.clip_label(hit.clip_path, hit.shot_index),
        )
        self.run_search()

    def search_like(self, collection: str, clip_path: str, shot: int) -> None:
        """Find shots similar to one shot of a collection (from the Browse tab)."""
        check = self.sidebar.collection_checks.get(collection)
        if check is not None and not check.isChecked():
            check.setChecked(True)
        self.bar.edit.clear()
        self.bar.clear_chips()
        self.bar.set_like(f"{clip_path}@{shot}", searchtext.clip_label(clip_path, shot))
        self.run_search()

    def _pick_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Example images",
            "",
            f"Images ({' '.join('*' + t for t in IMAGE_TYPES)})",
        )
        for f in files:
            self.bar.add_image(Path(f))

    # --- recent searches ------------------------------------------------------------------

    def recent_searches(self) -> list[history.Entry]:
        return self.service.recent_searches(self.prefs.history_limit)

    def _remember(self, request: SearchRequest) -> None:
        if self.prefs.history_limit <= 0 or request.likes:
            return
        entry = history.Entry(
            text=" ".join(request.text.split()),
            exclude=tuple(request.exclude),
            images=tuple(str(p) for p in request.images),
            collections=tuple(request.collections),
        )
        try:
            self.service.remember_search(entry, self.prefs.history_limit)
        except OSError:
            pass  # history is a convenience; never let it break a search

    def use_history(self, entry: history.Entry) -> None:
        self.bar.clear_chips()
        self.bar.edit.setText(entry.text)
        for e in entry.exclude:
            self.bar.add_exclusion(e)
        for p in entry.images:
            self.bar.add_image(Path(p))
        if entry.collections:
            for name, check in self.sidebar.collection_checks.items():
                check.setChecked(name in entry.collections)
        self.run_search()

    def _forget(self, index: int) -> None:
        self.service.forget_search(index)
        self.bar.show_history()

    def _forget_all(self) -> None:
        self.service.forget_all_searches()

    # --- "being updated" banner -----------------------------------------------------------

    def check_busy(self) -> None:
        busy = {n: who for n in self.sidebar.ticked() if (who := self.service.busy(n))}
        if busy:
            names = ", ".join(f"'{n}'" for n in busy)
            self.banner_text.setText(
                f"{names} {'is' if len(busy) == 1 else 'are'} being updated by another shotseek "
                "process. Results come from the index as it was before the update."
            )
            self.refresh_button.setText("Refresh when done")
            self.refresh_button.setEnabled(False)
            self.banner.show()
        elif self._was_busy:
            self.banner_text.setText(
                "The update finished. Refresh to include any new clips."
            )
            self.refresh_button.setText("Refresh results")
            self.refresh_button.setEnabled(True)
            self.banner.show()
        self._was_busy = set(busy)

    def showEvent(self, event):
        super().showEvent(event)
        self.busy_timer.start()

    def hideEvent(self, event):
        super().hideEvent(event)
        self.busy_timer.stop()

    # --- shutting down --------------------------------------------------------------------

    def remember_layout(self) -> None:
        self.prefs.splitters["search"] = self.splitter.sizes()

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        self.busy_timer.stop()
        ok = self.workers.shutdown(timeout_ms)
        return self.thumb_workers.shutdown(timeout_ms) and ok
