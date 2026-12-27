"""Every control explains itself on hover: tabs, buttons, tick boxes, lists, fields."""

import os
import sys

import pytest

pytest.importorskip("PySide6", reason="the desktop app needs the 'ui' extra")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import build_library
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
)

from shotseek.ui import qt_safety
from shotseek.ui.prefs import Prefs
from shotseek.ui.service import Service
from shotseek.ui.window import MainWindow
from shotseek.ui.workers import Workers

CONTROLS = (QAbstractButton, QComboBox, QAbstractSpinBox, QLineEdit)


@pytest.fixture(scope="session")
def qapp():
    qt_safety.restrict_plugin_paths()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_safety.restrict_after_start(app)
    return app


def _explained(widget) -> bool:
    """Its own tooltip, or (for the line edit inside a spin box or combo) its parent's."""
    if widget.toolTip().strip():
        return True
    parent = widget.parent()
    return isinstance(parent, (QAbstractSpinBox, QComboBox)) and bool(
        parent.toolTip().strip()
    )


def test_every_tab_and_control_has_a_tooltip(qapp, tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    window = MainWindow(Service(), Prefs(collections=["raw"]), Workers())
    missing = [
        f"tab '{window.tabs.tab_text(i)}'"
        for i in range(window.tabs.count())
        if not window.tabs.tab_tooltip(i)
    ]
    for i in range(window.tabs.count()):
        page = window.tabs.widget(i)
        widgets = [w for kind in CONTROLS for w in page.findChildren(kind)]
        for widget in dict.fromkeys(widgets):
            if widget.objectName().startswith("qt_"):
                continue  # Qt's own inner parts (scroll buttons and the like)
            if not _explained(widget):
                text = getattr(widget, "text", lambda: "")() or widget.objectName()
                missing.append(
                    f"{window.tabs.tab_text(i)}: {type(widget).__name__} '{text}'"
                )
    window.close()
    assert window.shutdown(5000)
    window.deleteLater()
    assert missing == [], "add a tooltip:\n" + "\n".join(missing)


def test_every_column_heading_explains_itself(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt

    build_library(tmp_path, monkeypatch)
    window = MainWindow(Service(), Prefs(collections=["raw"]), Workers())
    browse = window.browse.model
    tips = [
        browse.headerData(i, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
        for i in range(browse.columnCount())
    ]
    tree = window.library.tree.headerItem()
    tips += [tree.toolTip(i) for i in range(tree.columnCount())]
    sets = window.captions.sets
    tips += [sets.horizontalHeaderItem(i).toolTip() for i in range(sets.columnCount())]
    window.close()
    assert window.shutdown(5000)
    window.deleteLater()
    assert all(tip for tip in tips), tips
