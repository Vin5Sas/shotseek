"""Only one shotseek window at a time.

The first app holds a lock file (data/locks/shotseek-ui.qlock). A second start sees
it, leaves a small "bring to front" note (shotseek-ui.raise) and exits; the first
app notices the note within half a second and raises its window. No network or
local server is used. If the app crashed, the lock is stale (its process is gone)
and the next start takes it over.
"""

import os
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, QTimer

LOCK_NAME = "shotseek-ui.qlock"
RAISE_NAME = "shotseek-ui.raise"


class SingleInstance(QObject):
    def __init__(self, folder: Path, parent=None):
        super().__init__(parent)
        self.folder = folder
        self.lock = QLockFile(str(folder / LOCK_NAME))
        self.lock.setStaleLockTime(0)  # stale only when the owning process is gone
        self._timer: QTimer | None = None

    def acquire(self) -> bool:
        self.folder.mkdir(parents=True, exist_ok=True)
        if self.lock.tryLock(200):
            (self.folder / RAISE_NAME).unlink(missing_ok=True)  # old note from a crash
            return True
        return False

    def request_raise(self) -> None:
        """Ask the running app to bring its window to the front."""
        note = self.folder / RAISE_NAME
        tmp = note.with_name(f".{RAISE_NAME}.{os.getpid()}")
        tmp.write_text(str(os.getpid()), encoding="utf-8")
        os.replace(tmp, note)

    def watch(self, callback) -> None:
        """Call callback() whenever a second start asks to raise the window."""
        self._timer = QTimer(self)
        self._timer.setInterval(500)

        def check():
            note = self.folder / RAISE_NAME
            if note.exists():
                note.unlink(missing_ok=True)
                callback()

        self._timer.timeout.connect(check)
        self._timer.start()

    def release(self) -> None:
        if self._timer is not None:
            self._timer.stop()
        if self.lock.isLocked():
            self.lock.unlock()
