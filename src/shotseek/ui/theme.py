"""Dark and light themes, the same on macOS, Windows and Linux.

Qt's "Fusion" style draws widgets identically everywhere; the colours come from our
own palettes rather than each system's, so the app looks the same on every machine.
"system" follows the computer's light/dark setting, live; if the system doesn't say
(some Linux desktops), it falls back to dark.
"""

from string import Template

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QGuiApplication, QPalette

ACCENT = "#F0A23C"

_ROLES = QPalette.ColorRole
_GROUP = QPalette.ColorGroup

PALETTES = {
    "dark": {
        _ROLES.Window: "#1B1C1F",
        _ROLES.WindowText: "#E7E7EA",
        _ROLES.Base: "#26272C",  # inputs a step lighter than the window, so they stand out
        _ROLES.AlternateBase: "#2C2D32",
        _ROLES.Text: "#E7E7EA",
        _ROLES.PlaceholderText: "#8C8F96",
        _ROLES.Button: "#2C2E33",
        _ROLES.ButtonText: "#E7E7EA",
        _ROLES.BrightText: "#FFFFFF",
        _ROLES.ToolTipBase: "#2A2B30",
        _ROLES.ToolTipText: "#E7E7EA",
        _ROLES.Highlight: ACCENT,
        _ROLES.HighlightedText: "#1B1C1F",
        _ROLES.Link: ACCENT,
        _ROLES.Mid: "#4A4D54",
        _ROLES.Dark: "#101113",
        _ROLES.Light: "#5A5D64",
    },
    "light": {
        _ROLES.Window: "#F4F4F5",
        _ROLES.WindowText: "#1B1C1F",
        _ROLES.Base: "#FFFFFF",
        _ROLES.AlternateBase: "#ECECEE",
        _ROLES.Text: "#1B1C1F",
        _ROLES.PlaceholderText: "#6B6E75",
        _ROLES.Button: "#E6E6E9",
        _ROLES.ButtonText: "#1B1C1F",
        _ROLES.BrightText: "#000000",
        _ROLES.ToolTipBase: "#FFFFFF",
        _ROLES.ToolTipText: "#1B1C1F",
        _ROLES.Highlight: "#B86E10",  # darker amber: white text on it stays readable
        _ROLES.HighlightedText: "#FFFFFF",
        _ROLES.Link: "#9A5A0A",
        _ROLES.Mid: "#C9CBD0",
        _ROLES.Dark: "#9A9DA4",
        _ROLES.Light: "#FFFFFF",
    },
}
DISABLED_TEXT = {"dark": "#6B6E75", "light": "#9A9DA4"}

# The look from the mockups, as a Qt style sheet (Qt's CSS). Colours per theme come
# from COLOURS below; sizes use the system font, so text matches the rest of the OS.
_STYLE = Template("""
QMainWindow, QDialog { background: $window; }
QFrame#header { background: $panel; border-bottom: 1px solid $line; }
QFrame#header QTabBar { background: transparent; }
QTabBar::tab {
    background: transparent; color: $muted; padding: 10px 14px 9px 14px;
    border: none; border-bottom: 2px solid transparent; margin: 0;
}
QTabBar::tab:selected { color: $text; border-bottom: 2px solid $accent; }
QTabBar::tab:hover:!selected { color: $text; }
QToolButton#theme {
    background: transparent; border: none; color: $muted; padding: 6px 10px;
    border-radius: 6px;
}
QToolButton#theme:hover { color: $text; background: $line; }
QToolButton#theme::menu-indicator { image: none; width: 0; }
QToolButton[panel_toggle="true"], QToolButton[reset="true"] {
    background: transparent; border: 1px solid transparent; border-radius: 5px;
    color: $muted; padding: 0 6px; min-width: 18px; font-size: 14px;
}
QToolButton[panel_toggle="true"]:hover, QToolButton[reset="true"]:hover {
    color: $text; border-color: $border;
}
QToolButton[panel_toggle="true"]:checked { color: $accent; border-color: $accent; }
QPushButton {
    background: $button; color: $text; border: 1px solid $border; border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover { border-color: $muted; }
QPushButton:pressed { background: $line; }
QPushButton:disabled { color: $disabled; border-color: $line; }
QPushButton:checked { border-color: $accent; color: $accent; }
QPushButton[primary="true"] {
    background: $accent; color: $on_accent; border-color: $accent; font-weight: 600;
    padding: 6px 16px;
}
QPushButton[primary="true"]:disabled { background: $line; color: $disabled; border-color: $line; }
QPushButton[link="true"] {
    background: transparent; border: none; color: $accent; padding: 2px 4px;
    text-decoration: underline;
}
QPushButton[thumb="true"] { padding: 0; border: 2px solid transparent; border-radius: 4px; }
QPushButton[thumb="true"]:checked { border-color: $text; }
QFrame#toolbar { background: $panel; border-bottom: 1px solid $line; }
QFrame#advanced { background: $panel; border-bottom: 1px solid $line; }
QFrame#banner { background: $banner; border-bottom: 1px solid $banner_line; }
QFrame#card { background: $panel; border: 1px solid $line; border-radius: 8px; }
QTreeWidget, QTableView, QTableWidget, QListWidget#collections {
    background: $field; border: 1px solid $line; border-radius: 6px;
    alternate-background-color: $panel; selection-background-color: $line;
    selection-color: $text;
}
QListWidget#collections::item { padding: 8px 6px; border-bottom: 1px solid $line; }
QListWidget#collections::item:selected {
    background: $line; color: $text; border-left: 3px solid $accent; padding-left: 3px;
}
QListWidget#collections::item:hover:!selected { background: $button; }
QHeaderView::section {
    background: $panel; color: $muted; border: none; border-bottom: 1px solid $line;
    padding: 4px 8px;
}
QPlainTextEdit { background: $field; color: $text; border: 1px solid $line; border-radius: 6px; }
QProgressBar { background: $line; border: none; border-radius: 3px; }
QProgressBar::chunk { background: $accent; border-radius: 3px; }
QFrame#banner QLabel { color: $banner_text; }
QFrame#searchbar { background: $field; border: 1px solid $border_strong; border-radius: 8px; }
QFrame#searchbar:focus-within { border-color: $accent; }
QLineEdit#query { background: transparent; border: none; padding: 6px 2px; font-size: 14px; }
QLineEdit {
    background: $field; color: $text; border: 1px solid $border; border-radius: 6px;
    padding: 4px 8px; selection-background-color: $accent; selection-color: $on_accent;
}
QWidget#sidebar, QWidget#detail { background: $panel; }
QScrollArea { background: $panel; border: none; }
QListView { background: $window; border: none; outline: none; }
QListWidget#history { background: transparent; border: none; }
QListWidget#history::item:selected, QListWidget#history::item:hover { background: $line; }
QFrame#popup { background: $popup; border: 1px solid $border_strong; border-radius: 8px; }
QToolButton[chip] {
    border: 1px solid $border; border-radius: 6px; padding: 2px 8px; color: $chip_text;
    background: transparent;
}
QToolButton[chip]:hover { border-color: $muted; }
QToolButton[chip]:checked { border-color: $accent; color: $accent; }
QToolButton[chip="exclude"] { border-color: $exclude_line; color: $exclude_text; }
QToolButton[chip="like"] { border-color: $accent; color: $accent; }
QLabel[muted="true"] { color: $muted; }
QLabel[heading="true"] { color: $muted; font-size: 11px; letter-spacing: 1px; }
QLabel[title="true"] { font-weight: 600; font-size: 15px; }
QLabel[warning="true"] { color: $warning; }
QLabel[frame="true"] { background: $field; border-radius: 6px; }
QLabel[message="true"] { padding: 24px; font-size: 13px; }
QSplitter::handle { background: $window; }
QSplitter::handle:horizontal { width: 5px; }
QSplitter::handle:hover { background: $line; }
QStatusBar { background: $deep; color: $muted; border-top: 1px solid $line; }
QStatusBar QLabel { color: $muted; }
QGroupBox { border: 1px solid $line; border-radius: 8px; margin-top: 18px; padding: 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; color: $muted; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle { background: $border; border-radius: 4px; min-height: 30px; min-width: 30px; }
QScrollBar::handle:hover { background: $muted; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: none; }
QToolTip { background: $popup; color: $text; border: 1px solid $border; padding: 4px 6px; }
QMenu { background: $popup; border: 1px solid $border; padding: 4px; }
QMenu::item { padding: 5px 18px; border-radius: 4px; }
QMenu::item:selected { background: $line; }
QRadioButton::indicator, QCheckBox::indicator {
    width: 13px; height: 13px; border: 1px solid $indicator; background: $field;
}
QRadioButton::indicator { border-radius: 7px; }
QCheckBox::indicator { border-radius: 3px; }
QRadioButton::indicator:checked {
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0 $accent, stop:0.45 $accent, stop:0.55 $field, stop:1 $field);
    border-color: $accent;
}
QCheckBox::indicator:checked { background: $accent; border-color: $accent; }
QRadioButton::indicator:disabled, QCheckBox::indicator:disabled { border-color: $line; }
QTreeView::indicator {
    width: 11px; height: 11px; border: 1px solid $indicator; background: $field;
    border-radius: 3px;
}
QTreeView::indicator:checked { background: $accent; border-color: $accent; }
QTreeView::indicator:indeterminate {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 $field, stop:0.35 $field,
        stop:0.36 $accent, stop:0.64 $accent, stop:0.65 $field, stop:1 $field);
    border-color: $accent;
}
QTreeView::indicator:disabled { border-color: $line; }
""")

COLOURS = {
    "dark": {
        "window": "#1B1C1F",
        "panel": "#202125",
        "deep": "#141517",
        "field": "#141517",
        "popup": "#2A2B30",
        "button": "#2C2E33",
        "line": "#2E3035",
        "border": "#3A3C42",
        "border_strong": "#44474E",
        "text": "#E7E7EA",
        "muted": "#9A9DA4",
        "chip_text": "#B4B7BE",
        "disabled": "#5E6168",
        "accent": ACCENT,
        "on_accent": "#1B1C1F",
        "indicator": "#8C8F96",
        "warning": "#E3A06A",
        "banner": "#2A2618",
        "banner_line": "#4A4128",
        "banner_text": "#E8D3A2",
        "exclude_line": "#6A4545",
        "exclude_text": "#E3A9A9",
    },
    "light": {
        "window": "#F4F4F5",
        "panel": "#FAFAFA",
        "deep": "#ECECEE",
        "field": "#FFFFFF",
        "popup": "#FFFFFF",
        "button": "#FFFFFF",
        "line": "#E2E3E6",
        "border": "#C9CBD0",
        "border_strong": "#B4B7BE",
        "text": "#1B1C1F",
        "muted": "#5F626A",
        "chip_text": "#3F4249",
        "disabled": "#A3A6AD",
        "accent": "#B86E10",
        "on_accent": "#FFFFFF",
        "indicator": "#6B6E75",
        "warning": "#9A4F12",
        "banner": "#FBF1DC",
        "banner_line": "#E8D3A2",
        "banner_text": "#6B4A0E",
        "exclude_line": "#D9A6A6",
        "exclude_text": "#9A2F2F",
    },
}


def stylesheet(name: str) -> str:
    return _STYLE.substitute(COLOURS[name])


def resolve(mode: str) -> str:
    """'dark' or 'light' for a theme setting ('system' asks the computer)."""
    if mode in PALETTES:
        return mode
    scheme = QGuiApplication.styleHints().colorScheme()
    return "light" if scheme == Qt.ColorScheme.Light else "dark"


def palette(name: str) -> QPalette:
    pal = QPalette()
    for role, colour in PALETTES[name].items():
        pal.setColor(role, QColor(colour))
    for role in (_ROLES.Text, _ROLES.WindowText, _ROLES.ButtonText):
        pal.setColor(_GROUP.Disabled, role, QColor(DISABLED_TEXT[name]))
    return pal


def apply(app, mode: str) -> str:
    """Apply a theme setting to the app; returns 'dark' or 'light' as applied."""
    if app.property("shotseek_style") != "fusion":  # once: style sheets wrap the style
        app.setStyle("Fusion")
        app.setProperty("shotseek_style", "fusion")
    name = resolve(mode)
    app.setPalette(palette(name))
    app.setStyleSheet(stylesheet(name))
    return name
