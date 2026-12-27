"""One writer per collection: a lock file that the operating system releases itself.

`shotseek sync --watch` may run for hours next to a manual `ingest` or `index`. Two
processes updating the same collection would do the same work twice and could race on
its files, so every command that writes a collection takes its lock first.

The lock is an OS file lock (flock on macOS/Linux, msvcrt on Windows) on
data/locks/<collection>.lock (config.LOCKS_DIR). It is released when the process ends for any reason,
including a crash or `kill -9`, so a stale lock can never block you.
"""

import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime

from shotseek import config

_held: dict[
    str, int
] = {}  # collection -> open file descriptor (re-entrant per process)


WAIT_S = 1.0  # how long to keep trying before reporting the collection as busy
_STEP_S = 0.05


class LockedError(RuntimeError):
    """Another process is updating this collection."""


def _try_lock(fd: int) -> bool:
    if sys.platform.startswith("win"):
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    if sys.platform.startswith("win"):
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextmanager
def collection_lock(name: str):
    """Hold the collection's lock for the duration of the block."""
    if name in _held:  # already ours (e.g. sync -> ingest -> index)
        yield
        return
    folder = config.LOCKS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    # Retry briefly: the app's busy check (holder() below) holds the lock for an
    # instant, and must never make a command fail by bad timing.
    deadline = time.monotonic() + WAIT_S
    while not (got := _try_lock(fd)) and time.monotonic() < deadline:
        time.sleep(_STEP_S)
    if not got:
        try:
            holder = os.read(fd, 200).decode("utf-8", "replace").strip()
        except OSError:
            holder = ""
        os.close(fd)
        raise LockedError(
            f"another shotseek process is updating '{name}'"
            + (f" ({holder})" if holder else "")
            + "; wait for it to finish, or stop it (Ctrl+C in its terminal)"
        )
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, f"pid {os.getpid()}, since {datetime.now():%Y-%m-%d %H:%M}".encode())
    _held[name] = fd
    try:
        yield
    finally:
        del _held[name]
        try:
            _unlock(fd)
        finally:
            os.close(fd)


def holder(name: str) -> str | None:
    """Who is updating the collection, if another process is; else None.

    Never waits and never creates anything: no lock file means nobody ever updated
    it. On Windows locks are enforced, so the locked first byte (and the PID written
    there) can't be read by another process: the answer is then just "another
    shotseek process". Checking takes the lock for an instant if it is free (collection_lock above
    retries, so that can't make a command fail).
    """
    if name in _held:  # this process holds it: not "another" process
        return None
    path = config.LOCKS_DIR / f"{name}.lock"
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return None
    try:
        if _try_lock(fd):
            _unlock(fd)
            return None
        try:
            text = os.read(fd, 200).decode("utf-8", "replace").strip()
        except OSError:
            text = ""
        return text or "another shotseek process"
    finally:
        os.close(fd)
