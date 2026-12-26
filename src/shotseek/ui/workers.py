"""Background work, so the window never freezes.

Every slow task (searching, syncing, loading thumbnails) runs in a worker thread.
A task is a plain function taking a cancel token as its first argument; it checks
token.is_set() at safe points (between clips, say) and stops early when asked.
Results and errors come back to the window as Qt signals, on the main thread.

Quitting cancels everything and waits for running tasks to reach a safe point, so
files are never left half-written and collection locks are released.
"""

import threading
import traceback

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class Cancelled(Exception):
    """Raise from a task to stop quietly after its token was set."""


class _Signals(QObject):
    done = Signal(object)  # the task's return value
    failed = Signal(object, str)  # the exception, its traceback
    finished = Signal()  # always, after done/failed or a cancel


class Job(QRunnable):
    def __init__(self, fn, args, kwargs):
        super().__init__()
        self.setAutoDelete(False)  # Python keeps it until finished
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.token = threading.Event()
        self.signals = _Signals()
        self.done = self.signals.done
        self.failed = self.signals.failed
        self.finished = self.signals.finished

    def cancel(self) -> None:
        self.token.set()

    def run(self) -> None:
        try:
            result = self.fn(self.token, *self.args, **self.kwargs)
            if not self.token.is_set():
                self.signals.done.emit(result)
        except Cancelled:
            pass
        except Exception as exc:  # noqa: BLE001 - reported to the window, never lost
            self.signals.failed.emit(exc, traceback.format_exc())
        finally:
            self.signals.finished.emit()


class Workers(QObject):
    """Runs tasks in a private thread pool and tracks them until they finish."""

    def __init__(self, max_threads: int = 4, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(max_threads)
        self._jobs: set[Job] = set()

    def start(self, fn, *args, **kwargs) -> Job:
        job = Job(fn, args, kwargs)
        self._jobs.add(job)
        job.finished.connect(lambda: self._jobs.discard(job))
        self.pool.start(job)
        return job

    @property
    def running(self) -> int:
        return len(self._jobs)

    def cancel_all(self) -> None:
        for job in list(self._jobs):
            job.cancel()

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        """Cancel everything, drop tasks not yet started, wait for the rest.

        Returns False if some task was still running after timeout_ms.
        """
        self.cancel_all()
        self.pool.clear()
        return self.pool.waitForDone(timeout_ms)
