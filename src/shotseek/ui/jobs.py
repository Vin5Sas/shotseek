"""Long tasks (sync, clean, captions) run the real `shotseek` command in its own process.

Why a separate process rather than calling the code in the window's process:
  - it is exactly the CLI's code path, so the app and the terminal can never behave
    differently, and the CLI's own safety checks, locks and messages all apply;
  - a crash or a huge memory spike there can't take the window down;
  - the model's memory is given back the moment the task ends.

The command's output is shown live. Arguments are passed as a list straight to
Python (never through a shell), so a folder or file name can't run as a command.
Cancel sends Ctrl+C (SIGINT) on macOS/Linux, so the command stops at a safe point
and releases its locks; on Windows, and if Ctrl+C isn't enough after a few seconds,
the process is ended (shotseek writes its files atomically, so nothing is left
half-written either way).
"""

import os
import re
import signal
import sys

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QTimer, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

# terminal escape sequences (colours, cursor moves): never shown in the log window
_ESCAPES = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"  # colours and cursor moves: ESC [ ... letter
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # links and titles: ESC ] ... BEL or ESC \
    r"|\x1b[@-_]"  # any other two-character sequence
)


def plain(line: str) -> str:
    """The text of a line without terminal escape sequences."""
    return _ESCAPES.sub("", line)


LAUNCH = "import sys; from shotseek.cli import app; sys.argv[0] = 'shotseek'; app()"
KILL_AFTER_MS = 5000


class CliJob(QObject):
    """One `shotseek ...` run in a child process."""

    output = Signal(str)  # a line of output (progress lines replace each other)
    finished = Signal(int)  # exit code (-1 if it crashed or was killed)

    def __init__(self, args: list[str], parent=None):
        super().__init__(parent)
        self.args = list(args)
        self.code: int | None = None
        self.cancelled = False
        self.lines: list[str] = []
        self._partial = ""
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")  # lines arrive as they are printed
        # plain text: the log window isn't a terminal. FORCE_COLOR, PY_COLORS or
        # GITHUB_ACTIONS make the CLI library colour its output even into a pipe
        for name in ("FORCE_COLOR", "PY_COLORS", "CLICOLOR_FORCE"):
            env.remove(name)
        env.insert("NO_COLOR", "1")
        env.insert("_TYPER_FORCE_DISABLE_TERMINAL", "1")
        env.insert("COLUMNS", "120")
        self.proc.setProcessEnvironment(env)
        self.proc.readyReadStandardOutput.connect(self._read)
        self.proc.finished.connect(self._done)
        self.proc.errorOccurred.connect(self._error)

    @property
    def running(self) -> bool:
        return self.proc.state() != QProcess.ProcessState.NotRunning

    def start(self) -> None:
        self.proc.start(sys.executable, ["-c", LAUNCH, *self.args])

    def cancel(self) -> None:
        """Ask the command to stop (Ctrl+C); end it if it hasn't after a few seconds."""
        if not self.running:
            return
        self.cancelled = True
        pid = self.proc.processId()
        if os.name != "nt" and pid:
            try:
                os.kill(pid, signal.SIGINT)
            except OSError:
                self.proc.kill()
            QTimer.singleShot(KILL_AFTER_MS, lambda: self.running and self.proc.kill())
        else:
            self.proc.kill()

    def wait(self, timeout_ms: int = 10_000) -> bool:
        """Block until the command has ended (used when the app quits).

        This blocks the event loop, so cancel()'s timer can't fire meanwhile: a
        cancelled job that hasn't stopped after the grace period is ended here
        instead. That also covers a Ctrl+C that never arrived, e.g. one sent in the
        instant between the child starting and Python taking over its signals.
        """
        if not self.running:
            return True
        if not self.cancelled:
            return self.proc.waitForFinished(timeout_ms)
        grace = min(KILL_AFTER_MS, timeout_ms)
        if self.proc.waitForFinished(grace):
            return True
        self.proc.kill()
        return self.proc.waitForFinished(max(timeout_ms - grace, 1000))

    def _read(self) -> None:
        text = self._partial + bytes(self.proc.readAllStandardOutput().data()).decode(
            "utf-8", "replace"
        )
        text = text.replace("\r\n", "\n")
        *complete, self._partial = text.split("\n")
        for line in complete:
            # a progress line rewritten with \r: keep the last version
            shown = plain(line.split("\r")[-1])
            self.lines.append(shown)
            self.output.emit(shown)

    def _done(self, code: int, status) -> None:
        if self._partial:
            shown = plain(self._partial.split("\r")[-1])
            self.lines.append(shown)
            self.output.emit(shown)
            self._partial = ""
        crashed = status == QProcess.ExitStatus.CrashExit
        self.code = -1 if crashed else code
        self.finished.emit(self.code)

    def _error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.output.emit("could not start shotseek")
            self.code = -1
            self.finished.emit(-1)


class JobDialog(QDialog):
    """Shows a running command's output; Cancel while it runs, Close when done.

    An optional follow-up button (e.g. "Free 41 MB" after a clean preview) appears
    when the command succeeds.
    """

    def __init__(
        self, title: str, job: CliJob, follow_up: str | None = None, parent=None
    ):
        super().__init__(parent)
        self.job = job
        self.follow_up_clicked = False
        self.setWindowTitle(title)
        self.setModal(False)
        self.setMinimumSize(620, 380)
        self.status = QLabel("Running…")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.bar = QProgressBar()
        self.bar.setRange(
            0, 0
        )  # busy: the command prints its own estimate and time left
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(6)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)
        self.follow_button = QPushButton(follow_up or "")
        self.follow_button.setProperty("primary", True)
        self.follow_button.hide()
        self.follow_button.clicked.connect(self._follow)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.accept)
        self.close_button.hide()
        self._follow_up = follow_up
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        for b in (self.cancel_button, self.follow_button, self.close_button):
            buttons.addWidget(b)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.bar)
        layout.addWidget(self.log, 1)
        layout.addLayout(buttons)
        self.log.appendPlainText("$ shotseek " + " ".join(job.args))
        job.output.connect(self.log.appendPlainText)
        job.finished.connect(self._finished)

    def _cancel(self) -> None:
        self.status.setText("Stopping at a safe point…")
        self.cancel_button.setEnabled(False)
        self.job.cancel()

    def _finished(self, code: int) -> None:
        self.bar.setRange(0, 1)
        self.bar.setValue(1)
        if self.job.cancelled:
            self.status.setText(
                "Stopped. Finished work is kept; the next run picks up the rest."
            )
        elif code == 0:
            self.status.setText("Done.")
        else:
            self.status.setText(
                f"Finished with errors (exit code {code}); see the output above."
            )
        self.cancel_button.hide()
        self.close_button.show()
        if self._follow_up and code == 0 and not self.job.cancelled:
            self.follow_button.show()

    def _follow(self) -> None:
        self.follow_up_clicked = True
        self.accept()

    def reject(self) -> None:  # Esc or the window's close button
        if self.job.running:
            self._cancel()
            return
        super().reject()


class JobRunner(QObject):
    """Starts CLI jobs for a tab, shows their dialogs, and stops them all on quit."""

    job_finished = Signal(object, int)  # the CliJob, its exit code

    def __init__(self, parent_widget):
        super().__init__(parent_widget)
        self.parent_widget = parent_widget
        self.jobs: set[CliJob] = set()
        self.dialogs: list[JobDialog] = []

    def run(self, title: str, args: list[str], follow_up=None, show=True):
        """Start `shotseek <args>`; returns (job, dialog or None)."""
        job = CliJob(args, self)
        self.jobs.add(job)

        def finished(code):
            self.jobs.discard(job)
            self.job_finished.emit(job, code)

        job.finished.connect(finished)
        dialog = None
        if show:
            dialog = JobDialog(title, job, follow_up, self.parent_widget)
            self.dialogs.append(dialog)
            dialog.finished.connect(
                lambda *_: dialog in self.dialogs and self.dialogs.remove(dialog)
            )
            dialog.show()
        job.start()
        return job, dialog

    def running_for(self, word: str) -> CliJob | None:
        """A running job whose arguments include this word (e.g. a collection)."""
        return next((j for j in self.jobs if j.running and word in j.args), None)

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        jobs = list(self.jobs)
        for job in jobs:
            job.cancel()
        return all(job.wait(timeout_ms) for job in jobs)
