"""Unexpected errors: logged, shown in a dialog, and the app keeps running.

Any exception that would otherwise vanish (in a button handler, a timer, a
background thread) ends up here. It is written to data/cache/logs/ui.log, which is
capped (1 MB, plus 2 older files) and never leaves your computer, and a dialog
says what happened. Qt's own warnings go to the same log.
"""

import logging
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QtMsgType, QUrl, Signal, qInstallMessageHandler
from PySide6.QtGui import QDesktopServices, QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from shotseek import config

log = logging.getLogger("shotseek.ui")

LOG_NAME = "ui.log"
MAX_BYTES = 1_000_000
BACKUPS = 2  # ui.log, ui.log.1, ui.log.2


def logs_dir() -> Path:
    return config.CACHE_DIR / "logs"


def setup_logging() -> Path:
    """Write the app's log messages (and shotseek's) to the capped log file."""
    folder = logs_dir()
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / LOG_NAME
    root = logging.getLogger("shotseek")
    for h in list(root.handlers):
        if getattr(h, "_shotseek_ui", False):
            root.removeHandler(h)
            h.close()
    handler = RotatingFileHandler(
        file, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    handler._shotseek_ui = True
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    return file


def remove_logging() -> None:
    root = logging.getLogger("shotseek")
    for h in list(root.handlers):
        if getattr(h, "_shotseek_ui", False):
            root.removeHandler(h)
            h.close()


_QT_LEVELS = {
    QtMsgType.QtDebugMsg: logging.DEBUG,
    QtMsgType.QtInfoMsg: logging.INFO,
    QtMsgType.QtWarningMsg: logging.WARNING,
    QtMsgType.QtCriticalMsg: logging.ERROR,
    QtMsgType.QtFatalMsg: logging.CRITICAL,
}


def _qt_message(kind, context, message) -> None:
    log.log(_QT_LEVELS.get(kind, logging.WARNING), "Qt: %s", message)


class ErrorReporter(QObject):
    """Catches unexpected errors anywhere in the app and shows them one at a time."""

    _report = Signal(str, str)  # summary, details; queued to the main thread

    def __init__(self, parent=None):
        super().__init__(parent)
        self._report.connect(self._show, Qt.ConnectionType.QueuedConnection)
        self.dialog: ErrorDialog | None = None
        self.count = 0  # errors since the dialog opened
        self.shown: list[str] = []  # summaries, for tests
        self._old_hooks = None
        self.on_interrupt = None  # Ctrl+C in a handler: quit instead of a dialog
        self.window = None  # the main window, so the dialog opens over it

    def install(self) -> None:
        self._old_hooks = (sys.excepthook, threading.excepthook)
        sys.excepthook = self._excepthook
        threading.excepthook = self._thread_hook
        qInstallMessageHandler(_qt_message)

    def uninstall(self) -> None:
        if self._old_hooks:
            sys.excepthook, threading.excepthook = self._old_hooks
            self._old_hooks = None
        qInstallMessageHandler(None)

    def _excepthook(self, kind, value, tb) -> None:
        if issubclass(kind, KeyboardInterrupt):
            if self.on_interrupt:
                self.on_interrupt()
            return
        self.report(value, "".join(traceback.format_exception(kind, value, tb)))

    def _thread_hook(self, args) -> None:
        if args.exc_type is SystemExit:
            return
        details = "".join(
            traceback.format_exception(
                args.exc_type, args.exc_value, args.exc_traceback
            )
        )
        self.report(args.exc_value, details)

    def report(self, error: BaseException | str, details: str = "") -> None:
        """Log an error and show it; safe to call from any thread."""
        summary = str(error) or type(error).__name__
        if isinstance(error, BaseException):
            summary = f"{type(error).__name__}: {summary}"
        log.error("%s\n%s", summary, details)
        self._report.emit(summary, details)

    def _show(self, summary: str, details: str) -> None:
        self.shown.append(summary)
        if self.dialog is not None and self.dialog.isVisible():
            self.count += 1
            self.dialog.more.setText(
                f"{self.count} more error(s) since then; all of them are in the log."
            )
            self.dialog.more.show()
            return
        self.count = 0
        self.dialog = ErrorDialog(summary, details, self.window)
        self.dialog.finished.connect(self._closed)
        self.dialog.show()

    def _closed(self, *_):
        self.dialog = None


class ErrorDialog(QDialog):
    """What went wrong, in plain text, with the details for a bug report."""

    def __init__(self, summary: str, details: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("shotseek: something went wrong")
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setMinimumWidth(460)
        text = QLabel(summary[:500])
        text.setTextFormat(Qt.TextFormat.PlainText)  # never interpret it as HTML
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        font = text.font()
        font.setBold(True)
        text.setFont(font)
        note = QLabel(
            "The app is still running. The details are in the log, which stays on "
            "your computer."
        )
        note.setWordWrap(True)
        self.more = QLabel()
        self.more.setWordWrap(True)
        self.more.hide()
        self.details = QPlainTextEdit(details[-8000:])
        self.details.setReadOnly(True)
        self.details.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        self.details.setMinimumHeight(160)
        self.details.hide()
        toggle = QPushButton("Show details")
        toggle.setCheckable(True)
        toggle.toggled.connect(self.details.setVisible)
        toggle.toggled.connect(
            lambda on: toggle.setText("Hide details" if on else "Show details")
        )
        buttons = QDialogButtonBox()
        copy = buttons.addButton("Copy details", QDialogButtonBox.ButtonRole.ActionRole)
        folder = buttons.addButton(
            "Open log folder", QDialogButtonBox.ButtonRole.ActionRole
        )
        ok = buttons.addButton(QDialogButtonBox.StandardButton.Ok)
        copy.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(f"{summary}\n\n{details}")
        )
        folder.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir())))
        )
        ok.clicked.connect(self.accept)
        ok.setDefault(True)
        self._ok = ok
        layout = QVBoxLayout(self)
        for w in (text, note, self.more, toggle, self.details, buttons):
            layout.addWidget(w)

    def showEvent(self, event):
        super().showEvent(event)
        self._ok.setFocus()  # Return closes it; details stay one click away
