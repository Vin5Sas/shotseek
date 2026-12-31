"""The main window: six tabs, a theme switch, a status bar.

The Bench tab is for whoever sets shotseek up: it is hidden unless Dev mode is on
(Settings).
"""

from PySide6.QtCore import QByteArray, Qt, Signal, qVersion
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QStackedWidget,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from shotseek import __version__
from shotseek.ui import prefs as prefs_mod
from shotseek.ui.bench_tab import BenchTab
from shotseek.ui.browse_tab import BrowseTab
from shotseek.ui.captions_tab import CaptionsTab
from shotseek.ui.library_tab import LibraryTab
from shotseek.ui.search_tab import SearchTab
from shotseek.ui.settings_tab import THEME_LABELS, SettingsTab

TABS = (  # name, placeholder text (empty: the tab is built)
    ("Search", ""),
    ("Browse", ""),
    ("Library", ""),
    ("Captions", ""),
    ("Bench", ""),
    ("Settings", ""),
)
TAB_TIPS = {
    "Search": "Find shots by describing them, by example images, or by tags",
    "Browse": "Every shot of a collection in a table, with its tags and caption",
    "Library": "Add folders of clips, choose what's included, sync and clean",
    "Captions": "Export keyframes for a vision model, import its captions",
    "Bench": "Measure search quality and compare settings (Dev mode)",
    "Settings": "Appearance, shotseek's settings, model files, where things are",
}


def _placeholder(text: str) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setWordWrap(True)
    label.setEnabled(False)  # drawn in the muted text colour
    layout.addWidget(label)
    return page


class PageTabs(QWidget):
    """Tabs in a header bar (with room for the theme switch) above the pages.

    Drawn as one bar, so the theme switch sits in the same strip as the tabs
    instead of a separate box. Offers the few QTabWidget calls the window uses.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.header = QFrame()
        self.header.setObjectName("header")
        self.bar = QTabBar()
        self.bar.setDrawBase(False)
        self.bar.setExpanding(False)
        self.bar.setDocumentMode(True)
        self.stack = QStackedWidget()
        self.bar.currentChanged.connect(self.stack.setCurrentIndex)
        self.header_layout = QHBoxLayout(self.header)
        self.header_layout.setContentsMargins(8, 0, 10, 0)
        self.header_layout.setSpacing(0)
        self.header_layout.addWidget(self.bar)
        self.header_layout.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.stack, 1)

    def addTab(self, page: QWidget, name: str, tip: str = "") -> int:
        self.stack.addWidget(page)
        index = self.bar.addTab(name)
        self.bar.setTabToolTip(index, tip)
        return index

    def tab_text(self, index: int) -> str:
        return self.bar.tabText(index)

    def tab_tooltip(self, index: int) -> str:
        return self.bar.tabToolTip(index)

    def set_tab_visible(self, index: int, visible: bool) -> None:
        if self.bar.isTabVisible(index) == visible:
            return  # re-showing a shown tab makes Qt shrink the bar (Qt 6.12)
        self.bar.setTabVisible(index, visible)
        # Qt keeps the bar's old size otherwise, and squeezes it behind scroll arrows
        self.bar.updateGeometry()
        self.header_layout.invalidate()

    def is_tab_visible(self, index: int) -> bool:
        return self.bar.isTabVisible(index)

    def set_corner(self, widget: QWidget) -> None:
        self.header_layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignVCenter)

    def count(self) -> int:
        return self.bar.count()

    def tabText(self, index: int) -> str:
        return self.bar.tabText(index)

    def currentIndex(self) -> int:
        return self.bar.currentIndex()

    def setCurrentIndex(self, index: int) -> None:
        self.bar.setCurrentIndex(index)

    def widget(self, index: int) -> QWidget:
        return self.stack.widget(index)


class MainWindow(QMainWindow):
    theme_chosen = Signal(str)  # "dark", "light" or "system"

    def __init__(
        self, service, prefs: prefs_mod.Prefs, workers, reporter=None, parent=None
    ):
        super().__init__(parent)
        self.service, self.prefs, self.workers = service, prefs, workers
        self.setWindowTitle("shotseek")
        self.setMinimumSize(900, 560)
        self.resize(1280, 800)

        self.tabs = PageTabs()
        self.search = SearchTab(service, prefs, reporter)
        self.search.status.connect(self.statusBar().showMessage)
        self.browse = BrowseTab(service, prefs.thumb_budget_mb * 1024 * 1024)
        self.library = LibraryTab(service)
        self.captions = CaptionsTab(service)
        self.settings = SettingsTab(service)
        self.bench = BenchTab(service, prefs)
        self.settings.theme_chosen.connect(self.theme_chosen.emit)
        self.settings.show_dev_mode(prefs.dev_mode)
        self.settings.dev_mode_chosen.connect(self.set_dev_mode)
        self.settings.show_player(prefs.player)
        self.settings.player_chosen.connect(
            lambda choice: setattr(prefs, "player", choice)
        )
        self.settings.models_changed.connect(self.library.reload)
        self.library.changed.connect(self._library_changed)
        self.captions.changed.connect(self._library_changed)
        self.browse.open_in_search.connect(self._open_in_search)
        pages = {
            "Search": self.search,
            "Browse": self.browse,
            "Library": self.library,
            "Captions": self.captions,
            "Bench": self.bench,
            "Settings": self.settings,
        }
        for name, text in TABS:
            if name in pages:
                page = pages[name]
            else:
                page = _placeholder(text)
            page.setObjectName(f"tab_{name.lower()}")
            self.tabs.addTab(page, name, TAB_TIPS.get(name, ""))
        self.setCentralWidget(self.tabs)
        self.bench_index = [n for n, _ in TABS].index("Bench")
        self.tabs.set_tab_visible(self.bench_index, prefs.dev_mode)

        self.theme_button = QToolButton()
        self.theme_button.setObjectName("theme")
        self.theme_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.theme_button.setToolTip("Theme: dark, light, or follow the system")
        menu = QMenu(self.theme_button)
        group = QActionGroup(self)
        self.theme_actions: dict[str, QAction] = {}
        for key, label in THEME_LABELS.items():
            action = QAction(label, self, checkable=True)
            action.triggered.connect(lambda _=False, k=key: self.theme_chosen.emit(k))
            group.addAction(action)
            menu.addAction(action)
            self.theme_actions[key] = action
        self.theme_button.setMenu(menu)
        self.tabs.set_corner(self.theme_button)
        self.show_theme(prefs.theme)

        self.statusBar().showMessage(f"shotseek {__version__} · Qt {qVersion()}")

        QShortcut(QKeySequence.StandardKey.Quit, self, activated=self.close)
        QShortcut(QKeySequence.StandardKey.Close, self, activated=self.close)
        for i in range(self.tabs.count()):  # Ctrl+1..6 (Cmd on macOS)
            QShortcut(
                QKeySequence(f"Ctrl+{i + 1}"),
                self,
                activated=lambda i=i: self.go_to_tab(i),
            )

    def go_to_tab(self, index: int) -> None:
        """Switch tabs (a hidden tab, i.e. Bench without Dev mode, is skipped)."""
        if self.tabs.is_tab_visible(index):
            self.tabs.setCurrentIndex(index)

    def set_dev_mode(self, on: bool) -> None:
        """Show or hide the Bench tab and the 👍/👎 buttons; remembered in prefs."""
        self.prefs.dev_mode = on
        if not on and self.tabs.currentIndex() == self.bench_index:
            self.tabs.setCurrentIndex(0)
        self.tabs.set_tab_visible(self.bench_index, on)
        self.search.set_dev_mode(on)
        self.settings.show_dev_mode(on)
        if on:
            self.bench.reload_runs()

    def show_theme(self, mode: str) -> None:
        """Tick the current theme in the menu and on the Settings tab."""
        self.theme_actions[mode].setChecked(True)
        self.theme_button.setText(f"{THEME_LABELS[mode]}  ▾")
        self.settings.show_theme(mode)

    # --- layout memory -------------------------------------------------------------

    def restore_layout(self) -> None:
        if self.prefs.geometry:
            self.restoreGeometry(QByteArray(self.prefs.geometry))
        if self.prefs.window_state:
            self.restoreState(QByteArray(self.prefs.window_state))
        if 0 <= self.prefs.tab < self.tabs.count() and self.tabs.is_tab_visible(
            self.prefs.tab
        ):
            self.tabs.setCurrentIndex(self.prefs.tab)

    def remember_layout(self) -> None:
        self.prefs.geometry = bytes(self.saveGeometry().data())
        self.prefs.window_state = bytes(self.saveState().data())
        self.prefs.tab = self.tabs.currentIndex()
        self.search.remember_layout()

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        """Stop every tab's background work and jobs; True if all stopped in time."""
        results = [
            tab.shutdown(timeout_ms)
            for tab in (
                self.library,
                self.captions,
                self.browse,
                self.search,
                self.bench,
            )
        ]
        return all(results)

    def _library_changed(self) -> None:
        """A sync, clean, caption import or collection change: refresh the other tabs."""
        self.search.reload_collections()
        self.browse.reload_collections()
        self.captions.reload_collections()
        self.bench.reload_collections()

    def _open_in_search(self, collection: str, clip_path: str, shot: int) -> None:
        self.tabs.setCurrentIndex(0)
        self.search.search_like(collection, clip_path, shot)

    def bring_to_front(self) -> None:
        if self.isMinimized():
            self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event):
        self.remember_layout()
        super().closeEvent(event)
