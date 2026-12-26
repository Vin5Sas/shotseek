"""Dark and light themes, the same on macOS, Windows and Linux.

Qt's "Fusion" style draws widgets identically everywhere; the colours come from our
own palettes rather than each system's, so the app looks the same on every machine.
"system" follows the computer's light/dark setting, live; if the system doesn't say
(some Linux desktops), it falls back to dark.
"""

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

# Fusion draws radio and check boxes with an outline only a shade off the window
# colour, which nearly disappears in the dark theme; these rules give them a clear
# border in both themes, and room for the theme button's menu arrow.
_STYLE = """
QRadioButton::indicator, QCheckBox::indicator {{
    width: 13px; height: 13px; border: 1px solid {border}; background: {base};
}}
QRadioButton::indicator {{ border-radius: 7px; }}
QCheckBox::indicator {{ border-radius: 3px; }}
QRadioButton::indicator:checked {{
    background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0 {accent}, stop:0.45 {accent}, stop:0.55 {base}, stop:1 {base});
    border-color: {accent};
}}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
QRadioButton::indicator:disabled, QCheckBox::indicator:disabled {{ border-color: {disabled}; }}
QToolButton[popupMode="2"] {{ padding: 3px 20px 3px 10px; }}
"""
_STYLE_COLOURS = {
    "dark": {
        "border": "#8C8F96",
        "base": "#26272C",
        "accent": ACCENT,
        "disabled": "#4A4D54",
    },
    "light": {
        "border": "#6B6E75",
        "base": "#FFFFFF",
        "accent": "#B86E10",
        "disabled": "#C9CBD0",
    },
}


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
    app.setStyleSheet(_STYLE.format(**_STYLE_COLOURS[name]))
    return name
