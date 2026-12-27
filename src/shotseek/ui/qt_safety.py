"""Start Qt without letting the environment load extra code into the app.

Qt can load plugins (platform, style, image format, input method) from folders
named in environment variables and command-line options. A plugin is native code
that runs inside the app, so shotseek:

  - removes the variables that add plugin folders, themes or styles before Qt is
    imported (harden_environment),
  - lets Qt look for plugins only in PySide6's own folder (restrict_plugin_paths),
  - passes Qt only the program name, never other command-line arguments (app.py).

QT_QPA_PLATFORM is kept only when it names one of Qt's own platforms, so tests can
still run without a screen (offscreen).
"""

import os
from collections.abc import MutableMapping
from pathlib import Path

# Variables that make Qt load code or configuration from elsewhere.
REMOVED = (
    "QT_PLUGIN_PATH",
    "QT_QPA_PLATFORM_PLUGIN_PATH",
    "QT_QPA_GENERIC_PLUGINS",
    "QT_QPA_PLATFORMTHEME",
    "QT_STYLE_OVERRIDE",
    "QT_IM_MODULE",
    "QML_IMPORT_PATH",
    "QML2_IMPORT_PATH",
    "QT_QUICK_BACKEND",
    "QT_SCREEN_SCALE_FACTORS",
)
PLATFORMS = {"cocoa", "windows", "xcb", "wayland", "offscreen", "minimal"}


def harden_environment(environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Remove the risky Qt variables; returns the names that were removed."""
    env = os.environ if environ is None else environ
    removed = [name for name in REMOVED if name in env]
    for name in removed:
        del env[name]
    platform = env.get("QT_QPA_PLATFORM")
    if platform is not None and platform not in PLATFORMS:
        del env["QT_QPA_PLATFORM"]  # also drops options like "xcb:plugin-arg=..."
        removed.append("QT_QPA_PLATFORM")
    return removed


class QtSafetyError(RuntimeError):
    pass


# Where PySide6 keeps Qt's plugins, inside its own package folder:
#   macOS and Linux: PySide6/Qt/plugins      Windows: PySide6/plugins
PLUGIN_FOLDERS = (("Qt", "plugins"), ("plugins",))


def pyside_plugins_dir() -> Path:
    """PySide6's own plugin folder (inside the installed package).

    Only these two places inside PySide6's folder are ever used. If neither holds a
    platforms folder, this stops with a clear message: left to itself, Qt would fail
    to start and, on Windows, show a message box waiting for a click.
    """
    import PySide6

    package = Path(PySide6.__file__).resolve().parent
    for parts in PLUGIN_FOLDERS:
        folder = package.joinpath(*parts)
        if (folder / "platforms").is_dir():
            return folder
    raise QtSafetyError(
        f"Qt's plugins weren't found in {package} (looked in "
        f"{', '.join('/'.join(p) for p in PLUGIN_FOLDERS)}). Reinstall the app's "
        "extra: uv sync --extra ui"
    )


def restrict_plugin_paths() -> list[str]:
    """Let Qt load plugins only from PySide6's folder. Call before QApplication.

    The platform plugin (the part that talks to the window system) is loaded while
    QApplication starts; pointing Qt straight at PySide6's platforms folder makes it
    load from there rather than search elsewhere first.
    """
    from PySide6.QtCore import QCoreApplication

    plugins = pyside_plugins_dir()
    os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugins / "platforms")
    QCoreApplication.setLibraryPaths([str(plugins)])
    return [str(plugins)]


def restrict_after_start(app) -> list[str]:
    """Qt adds the program's own folder to the plugin paths while starting; undo it."""
    paths = [str(pyside_plugins_dir())]
    app.setLibraryPaths(paths)
    return paths
