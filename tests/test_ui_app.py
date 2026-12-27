"""The desktop app's shell: safe start-up, theme, layout memory, errors, workers,
one window at a time, and clean stops (window close, Ctrl+C, SIGTERM, kill -9).

Skipped when PySide6 isn't installed (the 'ui' extra). Runs without a screen
(Qt's offscreen platform); app runs happen in separate processes with their own
temporary data folder, so nothing touches your real data.
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="the desktop app needs the 'ui' extra")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from shotseek import config
from shotseek.ui import errors, prefs, qt_safety, theme
from shotseek.ui.prefs import Prefs
from shotseek.ui.service import Service
from shotseek.ui.window import MainWindow
from shotseek.ui.workers import Cancelled, Workers

ALLOWED_QT = {"PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets"}


@pytest.fixture(scope="session")
def qapp():
    qt_safety.restrict_plugin_paths()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_safety.restrict_after_start(app)
    return app


def wait_for(condition, timeout=5.0):
    """Let Qt process events until condition() is true (or fail after timeout)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


# --- start-up safety -------------------------------------------------------------------------


def test_risky_qt_variables_are_removed():
    env = {
        "QT_PLUGIN_PATH": "/tmp/evil",
        "QT_STYLE_OVERRIDE": "x",
        "QML2_IMPORT_PATH": "/tmp/evil",
        "QT_QPA_PLATFORM": "offscreen",
        "PATH": "/usr/bin",
    }
    removed = qt_safety.harden_environment(env)
    assert set(removed) == {"QT_PLUGIN_PATH", "QT_STYLE_OVERRIDE", "QML2_IMPORT_PATH"}
    assert env == {"QT_QPA_PLATFORM": "offscreen", "PATH": "/usr/bin"}


def test_a_platform_with_extra_options_is_dropped():
    env = {"QT_QPA_PLATFORM": "xcb:plugin-arg=/tmp/x.so"}
    assert qt_safety.harden_environment(env) == ["QT_QPA_PLATFORM"]
    assert env == {}


def test_plugins_load_only_from_pyside6(qapp):
    assert qapp.libraryPaths() == [str(qt_safety.pyside_plugins_dir())]


# --- preferences -----------------------------------------------------------------------------


def test_prefs_default_save_and_load():
    assert Prefs.load() == Prefs()
    p = Prefs(
        theme="light", geometry=b"\x01\x02", splitters={"search": [200, 700]}, tab=2
    )
    p.save()
    assert Prefs.load() == p
    if os.name != "nt":
        assert (prefs.path().stat().st_mode & 0o777) == 0o600


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[1, 2]",
        json.dumps({"theme": "neon", "tab": -3, "history_limit": 99, "geometry": "!!"}),
        json.dumps(
            {"splitters": {"a": [1, "x"], "b": list(range(20))}, "history_limit": True}
        ),
    ],
)
def test_damaged_prefs_fall_back_to_defaults(content):
    prefs.path().parent.mkdir(parents=True, exist_ok=True)
    prefs.path().write_text(content, encoding="utf-8")
    assert Prefs.load() == Prefs()


# --- theme -----------------------------------------------------------------------------------


def test_themes_change_the_palette(qapp):
    from PySide6.QtGui import QPalette

    assert theme.apply(qapp, "dark") == "dark"
    assert qapp.property("shotseek_style") == "fusion"
    dark = qapp.palette().color(QPalette.ColorRole.Window).name()
    assert theme.apply(qapp, "light") == "light"
    light = qapp.palette().color(QPalette.ColorRole.Window).name()
    assert (dark, light) == ("#1b1c1f", "#f4f4f5")
    assert theme.apply(qapp, "system") in ("dark", "light")
    theme.apply(qapp, "dark")


# --- the window ------------------------------------------------------------------------------


@pytest.fixture
def window(qapp):
    w = MainWindow(Service(), Prefs(), Workers())
    w.show()
    yield w
    w.close()
    w.workers.shutdown()
    w.deleteLater()
    QCoreApplication.processEvents()


def test_the_window_has_six_tabs_and_a_theme_switch(window):
    names = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert names == ["Search", "Browse", "Library", "Captions", "Bench", "Settings"]
    # the theme switch sits in the same header bar as the tabs
    assert window.theme_button.parent() is window.tabs.header
    chosen = []
    window.theme_chosen.connect(chosen.append)
    window.theme_actions["light"].trigger()
    window.show_theme("light")
    assert chosen == ["light"]
    assert window.theme_button.text().startswith("Light")
    assert [b.isChecked() for b in window.settings.theme_radios.buttons()] == [
        False,
        True,
        False,
    ]


def test_the_layout_is_remembered(window):
    window.tabs.setCurrentIndex(3)
    window.resize(1000, 640)
    window.remember_layout()
    window.prefs.save()
    restored = MainWindow(Service(), Prefs.load(), Workers())
    restored.restore_layout()
    assert restored.tabs.currentIndex() == 3
    assert restored.prefs.geometry == window.prefs.geometry
    restored.deleteLater()


def test_the_window_imports_no_other_qt_modules(window):
    loaded = {m for m in sys.modules if m.startswith("PySide6.Qt")}
    assert loaded <= ALLOWED_QT


# --- background work -------------------------------------------------------------------------


def test_work_runs_off_the_main_thread_and_reports_back(qapp):
    workers = Workers()
    main = threading.get_ident()
    seen, results = [], []

    def task(token, x):
        seen.append(threading.get_ident())
        return x * 2

    job = workers.start(task, 21)
    job.done.connect(results.append)
    assert wait_for(lambda: results == [42])
    assert seen and seen[0] != main
    assert wait_for(lambda: workers.running == 0)


def test_errors_in_work_come_back_as_failures(qapp):
    workers = Workers()
    failures = []

    def task(token):
        raise ValueError("bad clip")

    job = workers.start(task)
    job.failed.connect(lambda exc, tb: failures.append((str(exc), "ValueError" in tb)))
    assert wait_for(lambda: failures == [("bad clip", True)])


def test_cancelled_work_stops_quietly_and_shutdown_waits(qapp):
    workers = Workers()
    results, started = [], threading.Event()

    def slow(token):
        started.set()
        while not token.is_set():
            time.sleep(0.01)
        raise Cancelled

    job = workers.start(slow)
    job.done.connect(results.append)
    assert started.wait(2)
    t0 = time.monotonic()
    assert workers.shutdown(timeout_ms=3000) is True
    assert time.monotonic() - t0 < 2
    QCoreApplication.processEvents()
    assert results == []


def test_shutdown_reports_work_that_does_not_stop(qapp):
    workers = Workers()

    def stubborn(token):
        time.sleep(0.6)  # ignores the token

    workers.start(stubborn)
    time.sleep(0.05)
    assert workers.shutdown(timeout_ms=100) is False
    assert workers.pool.waitForDone(3000)


# --- errors ----------------------------------------------------------------------------------


def test_errors_from_any_thread_show_one_dialog_and_are_logged(qapp):
    log_file = errors.setup_logging()
    reporter = errors.ErrorReporter()
    reporter.install()
    try:
        t = threading.Thread(target=lambda: 1 / 0)
        t.start()
        t.join()
        assert wait_for(
            lambda: reporter.shown == ["ZeroDivisionError: division by zero"]
        )
        assert reporter.dialog is not None and reporter.dialog.isVisible()
        reporter.report(RuntimeError("<b>second</b>"))
        assert wait_for(lambda: reporter.count == 1)
        assert "1 more error" in reporter.dialog.more.text()
        reporter.dialog.accept()
        assert wait_for(lambda: reporter.dialog is None)
    finally:
        reporter.uninstall()
        errors.remove_logging()
    text = log_file.read_text(encoding="utf-8")
    assert "ZeroDivisionError" in text and "Traceback" in text


def test_error_text_is_never_read_as_html(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    dialog = errors.ErrorDialog("<img src=x> <b>bold</b>", "details")
    label = dialog.findChildren(QLabel)[0]
    assert label.textFormat() == Qt.TextFormat.PlainText
    assert label.text() == "<img src=x> <b>bold</b>"
    dialog.deleteLater()


def test_ctrl_c_inside_a_handler_quits_instead_of_a_dialog(qapp):
    reporter = errors.ErrorReporter()
    stops = []
    reporter.on_interrupt = lambda: stops.append(True)
    reporter._excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    QCoreApplication.processEvents()
    assert stops == [True] and reporter.shown == []


def test_the_log_is_capped():
    file = errors.setup_logging()
    try:
        handler = next(
            h
            for h in errors.logging.getLogger("shotseek").handlers
            if getattr(h, "_shotseek_ui", False)
        )
        assert (handler.maxBytes, handler.backupCount) == (1_000_000, 2)
        assert file.parent == config.CACHE_DIR / "logs"
    finally:
        errors.remove_logging()


# --- whole-app runs, in separate processes ---------------------------------------------------

_LAUNCH = "import sys; from shotseek.cli import app; sys.argv[0] = 'shotseek'; app()"


def _env(tmp_path, **extra):
    env = dict(os.environ)
    env.update(
        QT_QPA_PLATFORM="offscreen",
        SHOTSEEK_ROOT=str(tmp_path),
        SHOTSEEK_DATA=str(tmp_path / "data"),
        HF_HUB_OFFLINE="1",
    )
    env.update(extra)
    return env


# The app runs as its own process here. Its output goes to a file, never a pipe: on
# Windows the venv's python.exe is a small launcher that starts the real Python as a
# child, and a child left holding a pipe would make the test wait on it forever.


def _out_file(tmp_path) -> Path:
    return tmp_path / f"app-output-{time.monotonic_ns()}.txt"


def _start(tmp_path, *args, **extra):
    out = _out_file(tmp_path)
    with out.open("w", encoding="utf-8") as handle:  # the child keeps its own copy
        proc = subprocess.Popen(
            [sys.executable, "-c", _LAUNCH, "ui", *args],
            env=_env(tmp_path, **extra),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    proc.output_file = out
    return proc


def _stop(proc, timeout=20) -> None:
    """End the app and anything it started (on Windows: the launcher's child too)."""
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=30,
                check=False,
            )
        else:
            proc.kill()
    proc.wait(timeout=timeout)


def _run(tmp_path, *args, timeout=60, **extra):
    """Run the app to the end; like subprocess.run, but it can never hang on a pipe."""
    proc = _start(tmp_path, *args, **extra)
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _stop(proc)
        raise
    text = proc.output_file.read_text(encoding="utf-8", errors="replace")
    return subprocess.CompletedProcess(proc.args, code, text, "")


def _report(out: str) -> dict:
    return json.loads(next(line for line in out.splitlines() if line.startswith("{")))


def _log(tmp_path) -> str:
    file = tmp_path / "data" / "cache" / "logs" / "ui.log"
    return file.read_text(encoding="utf-8") if file.exists() else ""


def _wait_running(tmp_path, proc, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if "ready: window open, event loop running" in _log(tmp_path):
            return  # the app logs this once its event loop runs (no fixed delay)
        if proc.poll() is not None:
            output = proc.output_file.read_text(encoding="utf-8", errors="replace")
            pytest.fail(f"the app exited early: {output}")
        time.sleep(0.05)
    pytest.fail("the app did not start")


def test_the_app_starts_and_stops_cleanly(tmp_path):
    result = _run(tmp_path, "--quit-after", "300", "--self-test")
    assert result.returncode == 0, result.stdout + result.stderr
    report = _report(result.stdout)
    assert set(report["qt_modules"]) <= ALLOWED_QT
    assert report["library_paths"] == [str(qt_safety.pyside_plugins_dir())]
    assert report["lock_held"] is False
    assert (tmp_path / "data" / "cache" / "ui.json").is_file()
    assert "stopped cleanly" in _log(tmp_path)


def test_planted_plugins_and_variables_are_ignored(tmp_path):
    evil = tmp_path / "evil"
    (evil / "platforms").mkdir(parents=True)
    (evil / "platforms" / "libqoffscreen.so").write_bytes(b"not a real plugin")
    (evil / "platforms" / "qoffscreen.dll").write_bytes(b"not a real plugin")
    (evil / "platforms" / "libqoffscreen.dylib").write_bytes(b"not a real plugin")
    result = _run(
        tmp_path,
        "--quit-after",
        "300",
        "--self-test",
        QT_PLUGIN_PATH=str(evil),
        QT_QPA_PLATFORM_PLUGIN_PATH=str(evil / "platforms"),
        QT_STYLE_OVERRIDE="windows",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert str(evil) not in json.dumps(_report(result.stdout))
    assert "ignored environment variables: QT_PLUGIN_PATH" in _log(tmp_path)


def test_a_second_start_raises_the_first_window(tmp_path):
    first = _start(tmp_path, "--quit-after", "15000")
    try:
        _wait_running(tmp_path, first)
        t0 = time.monotonic()
        second = _run(tmp_path, timeout=30)
        assert second.returncode == 0
        assert "already open" in second.stdout
        assert time.monotonic() - t0 < 20
        end = time.monotonic() + 5
        while (
            "bringing it to the front" not in _log(tmp_path) and time.monotonic() < end
        ):
            time.sleep(0.1)
        assert "bringing it to the front" in _log(tmp_path)
    finally:
        _stop(first)


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_a_stop_signal_closes_cleanly(tmp_path, sig):
    proc = _start(tmp_path, "--quit-after", "30000")
    _wait_running(tmp_path, proc)
    proc.send_signal(sig)
    assert proc.wait(timeout=15) == 0
    assert "stopped cleanly" in _log(tmp_path)
    again = _run(tmp_path, "--quit-after", "200", "--self-test")
    assert again.returncode == 0 and "already open" not in again.stdout


def test_after_a_hard_kill_the_next_start_works(tmp_path):
    proc = _start(tmp_path, "--quit-after", "30000")
    _wait_running(tmp_path, proc)
    _stop(proc)  # a hard kill: kill -9 on macOS/Linux, taskkill /F /T on Windows
    again = _run(tmp_path, "--quit-after", "200", "--self-test")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "already open" not in again.stdout
    assert _report(again.stdout)["lock_held"] is False


def test_without_pyside6_the_cli_explains(monkeypatch):
    from typer.testing import CliRunner

    from shotseek.cli import app

    saved = dict(os.environ)
    monkeypatch.setitem(sys.modules, "PySide6", None)  # import PySide6 now fails
    monkeypatch.setitem(sys.modules, "PySide6.QtCore", None)
    monkeypatch.setitem(sys.modules, "PySide6.QtWidgets", None)
    try:
        result = CliRunner().invoke(app, ["ui"])
    finally:
        os.environ.clear()
        os.environ.update(saved)
    assert result.exit_code == 1
    assert not Path(config.LOCKS_DIR / "shotseek-ui.qlock").exists()


# --- where Qt's plugins are, on each system ---------------------------------------------------


def test_plugins_are_found_in_either_pyside6_layout(tmp_path, monkeypatch):
    import PySide6

    def fake_package(*parts):
        package = tmp_path / "-".join(parts) / "PySide6"
        (package.joinpath(*parts) / "platforms").mkdir(parents=True)
        monkeypatch.setattr(PySide6, "__file__", str(package / "__init__.py"))
        return package

    windows = fake_package("plugins")  # Windows wheels: PySide6/plugins
    assert qt_safety.pyside_plugins_dir() == windows.resolve() / "plugins"
    unix = fake_package("Qt", "plugins")  # macOS and Linux: PySide6/Qt/plugins
    assert qt_safety.pyside_plugins_dir() == unix.resolve() / "Qt" / "plugins"


def test_missing_plugins_stop_with_a_message_not_a_hang(tmp_path, monkeypatch):
    import PySide6

    empty = tmp_path / "PySide6"
    empty.mkdir()
    monkeypatch.setattr(PySide6, "__file__", str(empty / "__init__.py"))
    with pytest.raises(qt_safety.QtSafetyError, match="uv sync --extra ui"):
        qt_safety.pyside_plugins_dir()


def test_the_real_plugin_folder_holds_the_platform_in_use():
    import PySide6

    folder = qt_safety.pyside_plugins_dir()
    assert folder.is_relative_to(Path(PySide6.__file__).resolve().parent)  # its own
    names = [p.name.lower() for p in (folder / "platforms").iterdir()]
    assert any("offscreen" in n for n in names)  # what the tests (and CI) draw with


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_stop_during_start_up_still_closes_cleanly(tmp_path):
    # a slow machine (CI's virtual Macs) may still be building the window when the
    # signal arrives: it must be remembered, not kill the app or be lost
    proc = _start(tmp_path, "--quit-after", "30000")
    end = time.monotonic() + 30
    while "starting shotseek" not in _log(tmp_path) and time.monotonic() < end:
        time.sleep(0.01)
    time.sleep(0.05)  # inside start-up, before the window is ready
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=20) == 0
    assert "stopped cleanly" in _log(tmp_path)
