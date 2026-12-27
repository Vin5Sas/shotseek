"""Start and stop the desktop app (`shotseek ui`).

Start-up order matters for safety: the environment is cleaned before Qt is
imported, Qt may load plugins only from PySide6's own folder, and it is given only
the program name, never other command-line arguments.

Stopping: close the window, press Cmd+Q (Ctrl+Q), or Ctrl+C in the terminal that
started it (SIGTERM works too). Each of these cancels background work, waits for it
to reach a safe point, saves the window layout and releases every lock. If the app
ever stops responding, force-quit it (Activity Monitor, or `pkill -f "shotseek ui"`);
nothing is left locked, because the operating system releases the locks itself.
"""

import json
import logging
import signal
import sys

from shotseek.ui import qt_safety

log = logging.getLogger("shotseek.ui")

MISSING_QT = (
    "the desktop app needs the optional 'ui' extra (PySide6-Essentials); "
    "install it with: uv sync --extra ui"
)


class QtMissing(RuntimeError):
    pass


def main(quit_after_ms: int | None = None, self_test: bool = False) -> int:
    """Run the app until it is closed; returns the exit code."""
    removed = qt_safety.harden_environment()
    try:
        from PySide6.QtCore import QTimer, qVersion
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise QtMissing(MISSING_QT) from exc

    from shotseek import __version__, config
    from shotseek.ui import errors, theme
    from shotseek.ui.instance import SingleInstance
    from shotseek.ui.prefs import Prefs
    from shotseek.ui.service import Service
    from shotseek.ui.window import MainWindow
    from shotseek.ui.workers import Workers

    # Ctrl+C / SIGTERM, from the very start: a stop that arrives while the app is
    # still starting (slow machines take a while to build the window) is remembered
    # and carried out as soon as the event loop runs, so the same clean shutdown
    # always happens. Python only sees signals while it runs; a light timer below
    # gives it a moment every 200 ms even while Qt waits for events.
    window = None
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True
        log.info("stop requested (signal)")
        if QApplication.instance() is not None:
            QTimer.singleShot(0, lambda: window is not None and window.close())

    old_handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            old_handlers[sig] = signal.signal(sig, stop)
        except (ValueError, OSError):  # not the main thread / not supported here
            pass

    def restore_handlers() -> None:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)

    log_file = errors.setup_logging()
    log.info("starting shotseek %s (Qt %s)", __version__, qVersion())
    if removed:
        log.info("ignored environment variables: %s", ", ".join(removed))
    try:
        qt_safety.restrict_plugin_paths()
    except qt_safety.QtSafetyError as exc:  # a clear message instead of Qt failing
        log.error("%s", exc)
        errors.remove_logging()
        restore_handlers()
        raise QtMissing(str(exc)) from None
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_safety.restrict_after_start(app)
    app.setApplicationName("shotseek")
    app.setApplicationDisplayName("shotseek")

    instance = SingleInstance(config.LOCKS_DIR)
    if not instance.acquire():
        instance.request_raise()
        print("shotseek is already open: bringing its window to the front")
        errors.remove_logging()
        restore_handlers()
        return 0

    prefs = Prefs.load()
    theme.apply(app, prefs.theme)
    reporter = errors.ErrorReporter()
    reporter.install()
    service = Service()
    workers = Workers()
    window = MainWindow(service, prefs, workers, reporter)
    reporter.window = window

    def choose_theme(mode: str) -> None:
        prefs.theme = mode
        theme.apply(app, mode)
        window.show_theme(mode)
        prefs.save()

    window.theme_chosen.connect(choose_theme)
    app.styleHints().colorSchemeChanged.connect(
        lambda *_: prefs.theme == "system" and theme.apply(app, "system")
    )
    window.restore_layout()
    window.show()

    def raise_window() -> None:
        log.info("another start asked for this window: bringing it to the front")
        window.bring_to_front()

    instance.watch(raise_window)

    reporter.on_interrupt = stop
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(200)

    cleaned = False

    def clean_up() -> None:
        nonlocal cleaned
        if cleaned:
            return
        cleaned = True
        heartbeat.stop()
        tabs_done = window.shutdown()  # both always run, even if one times out
        finished = workers.shutdown() and tabs_done
        if not finished:
            log.warning("some background work was still running at exit")
        window.remember_layout()
        try:
            prefs.save()
        except OSError as exc:
            log.warning("could not save the window layout: %s", exc)
        service.unload_models()
        instance.release()
        reporter.uninstall()
        restore_handlers()
        log.info("stopped cleanly")

    app.aboutToQuit.connect(clean_up)
    if quit_after_ms is not None:
        QTimer.singleShot(quit_after_ms, window.close)

    def ready() -> None:
        log.info("ready: window open, event loop running")
        if stop_requested:  # asked to stop while starting: do it now
            window.close()

    QTimer.singleShot(0, ready)
    code = app.exec()
    clean_up()
    if self_test:
        qt_modules = sorted(m for m in sys.modules if m.startswith("PySide6.Qt"))
        print(
            json.dumps(
                {
                    "exit": code,
                    "qt_modules": qt_modules,
                    "library_paths": app.libraryPaths(),
                    "lock_held": instance.lock.isLocked(),
                    "log": str(log_file),
                }
            )
        )
    errors.remove_logging()
    return code
