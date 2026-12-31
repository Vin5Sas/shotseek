"""The Settings tab: appearance, shotseek's settings, model files, and where things are.

Settings are shotseek.toml, the same file the command line reads, so the app and the
CLI always agree. Saving changes only the lines that changed (settings_file.py keeps
comments, makes a backup and checks the result before writing). Values set by an
environment variable win over the file, so those are shown but not editable here.

The running app read its settings when it started: a saved change applies the next
time shotseek starts. Jobs started from the app (Sync, Clean, captions) are fresh
processes, so they use it straight away. Model file paths also apply at once.
"""

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from shotseek import config, embed, settings_file
from shotseek.ui import errors, player
from shotseek.ui import prefs as prefs_mod
from shotseek.ui.detail import reveal, reveal_label

THEME_LABELS = {"dark": "Dark", "light": "Light", "system": "System"}
AUTO = "(auto)"

# settings shown with a fixed list of choices ("" = not set: decided automatically).
# "pad" stays available on the command line (for M7's comparisons) but isn't offered
# here: it scored below center and multicrop on the test set.
UI_CROPS = tuple(c for c in embed.CROPS if c != "pad")
CHOICES = {
    "search.model": ("", *embed.MODELS),
    "search.crop": ("", *UI_CROPS),
    "compute.device": ("", *config.VALID_DEVICES),
}
LABELS = {  # what each setting is called on screen (the file keeps its own names)
    "paths.data": "Data folder",
    "paths.raw": "Clips folder ('raw')",
    "paths.manifest": "Manifest file",
    "paths.schema": "Manifest schema",
    "paths.tags": "Tag vocabulary",
    "search.collection": "Default collection",
    "search.model": "Default model",
    "search.crop": "Default crop",
    "search.tag_source": "Tag source",
    "compute.device": "Compute device",
    "media.video_extensions": "Video extensions",
}
PLAYER_LABELS = {
    player.AUTO: "Automatic",
    player.SYSTEM: "Default player",
    **{p.key: p.label for p in player.PLAYERS},
}
FOLDERS = {"paths.data", "paths.raw"}
WHAT_IT_DOES = {
    "paths.data": "Where shotseek keeps caches, indexes and caption jobs. "
    "Changing it doesn't move anything: the new folder starts empty.",
    "paths.raw": "The built-in 'raw' collection's folder of clips.",
    "paths.manifest": "Your labelled clip list, used to measure search quality.",
    "paths.schema": "Which columns and values the manifest may have.",
    "paths.tags": "Your edited tag vocabulary ('shotseek tags --init' writes one). "
    "The next Sync re-tags from stored embeddings: no re-indexing.",
    "search.collection": "Which collection commands use when none is given.",
    "search.model": "Default model for searching, and for a new collection's first "
    "index. (auto): what the collection is indexed with.",
    "search.crop": "Default crop for searching and first indexes. multicrop shows "
    "the model the whole frame.",
    "search.tag_source": "Where tags come from: 'clip', or a caption set's name. "
    "(auto): the caption set if a collection has exactly one, else CLIP.",
    "compute.device": "What runs the model: mps (Apple GPU), cuda (NVIDIA) or cpu. "
    "(auto): the fastest one available.",
    "media.video_extensions": "Which file types count as video, comma separated.",
}


def _muted(text: str = "", heading: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setProperty("muted", True)
    if heading:
        label.setProperty("heading", True)
    return label


def _shown(value) -> str:
    if value in (None, ""):
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    return str(value)


class SettingEditor:
    """One setting's row: its editor, where its value comes from, and a reset."""

    def __init__(self, setting: config.Setting, file_value, source: str, parent):
        self.setting = setting
        self.from_env = source.startswith("$")
        self.saved = _shown(file_value)
        if setting.key in CHOICES:
            self.widget = QComboBox(parent)
            for choice in CHOICES[setting.key]:
                self.widget.addItem(choice or AUTO, choice)
            index = self.widget.findData(self.saved)
            self.widget.setCurrentIndex(max(index, 0))
            self.widget.currentIndexChanged.connect(lambda _i: parent.mark_changed())
        else:
            self.widget = QLineEdit(parent)
            self.widget.setText(self.saved)
            default = _shown(config.SOURCES.get(setting.key, ("", ""))[0])
            if source == "default" and default:
                self.widget.setPlaceholderText(default)
            elif source == "default":
                self.widget.setPlaceholderText(AUTO)
            self.widget.textChanged.connect(lambda _t: parent.mark_changed())
        self.choose = None
        if setting.kind == "path":
            self.choose = QPushButton("Choose…", parent)
            self.choose.setToolTip(
                "Pick a folder" if setting.key in FOLDERS else "Pick a file"
            )
            self.choose.clicked.connect(lambda: self._choose(parent))
        self.reset = QToolButton(parent)
        self.reset.setText("↺")
        self.reset.setToolTip("Back to the built-in default (removes it from the file)")
        self.reset.clicked.connect(lambda: self.set_value(""))
        self.source = _muted(self._source_text(source))
        tip = WHAT_IT_DOES.get(setting.key, setting.help)
        if self.from_env:
            # show the value in use (read-only); saving never touches it
            in_use = _shown(config.SOURCES.get(setting.key, ("", ""))[0])
            if isinstance(self.widget, QComboBox):
                found = self.widget.findData(in_use)
                if found < 0:
                    self.widget.addItem(in_use, in_use)
                    found = self.widget.count() - 1
                self.widget.setCurrentIndex(found)
            else:
                self.widget.setText(in_use)
            self.saved = self.value()
            tip += f"\n\nSet by {source} in your environment, which wins over the file."
            for w in (self.widget, self.reset, self.choose):
                if w is not None:
                    w.setEnabled(False)
        section, name = setting.key.split(".", 1)
        tip += f"\n\nIn {config.CONFIG_FILE.name}: {name} under [{section}]"
        self.widget.setToolTip(tip)
        self.label = QLabel(LABELS.get(setting.key, setting.key))
        self.label.setToolTip(tip)

    @staticmethod
    def _source_text(source: str) -> str:
        if source.startswith("$"):
            return f"from {source} (change it there)"
        if source == "default":
            return "built-in default"
        return f"from {source}"

    def value(self) -> str:
        if isinstance(self.widget, QComboBox):
            return self.widget.currentData() or ""
        return self.widget.text().strip()

    def set_value(self, text: str) -> None:
        if isinstance(self.widget, QComboBox):
            self.widget.setCurrentIndex(max(self.widget.findData(text), 0))
        else:
            self.widget.setText(text)

    def changed(self) -> bool:
        return not self.from_env and self.value() != self.saved

    def _choose(self, parent) -> None:
        start = self.value() or str(config.ROOT)
        if self.setting.key in FOLDERS:
            chosen = QFileDialog.getExistingDirectory(parent, self.setting.key, start)
        else:
            chosen, _ = QFileDialog.getOpenFileName(parent, self.setting.key, start)
        if chosen:
            self.set_value(chosen)


class SettingsTab(QWidget):
    theme_chosen = Signal(str)
    player_chosen = Signal(str)
    dev_mode_chosen = Signal(bool)
    models_changed = Signal()

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        body = QWidget()
        body.setObjectName("detail")
        self.body = QVBoxLayout(body)
        self.body.setContentsMargins(18, 16, 18, 16)
        self.body.setSpacing(14)

        self._build_appearance()
        self._build_developer()
        self._build_settings()
        self._build_models()
        self._build_files()
        self.body.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    def _card(self, title: str, note: str = "") -> QVBoxLayout:
        card = QFrame()
        card.setObjectName("card")
        inner = QVBoxLayout(card)
        inner.setSpacing(8)
        inner.addWidget(_muted(title, heading=True))
        if note:
            inner.addWidget(_muted(note))
        self.body.addWidget(card)
        return inner

    # --- appearance ------------------------------------------------------------------------

    def _build_appearance(self) -> None:
        inner = self._card("APPEARANCE")
        row = QHBoxLayout()
        self.theme_radios = QButtonGroup(self)
        for key, label in THEME_LABELS.items():
            radio = QRadioButton(label)
            radio.setProperty("theme", key)
            radio.setToolTip(
                "Follow your computer's light or dark setting"
                if key == "system"
                else f"Always {label.lower()}"
            )
            self.theme_radios.addButton(radio)
            row.addWidget(radio)
        row.addStretch(1)
        self.theme_radios.buttonClicked.connect(
            lambda b: self.theme_chosen.emit(b.property("theme"))
        )
        inner.addLayout(row)
        line = QHBoxLayout()
        line.addWidget(QLabel("Video player"))
        self.player_choice = QComboBox()
        for key, label in PLAYER_LABELS.items():
            self.player_choice.addItem(label, key)
        self.player_choice.setToolTip(
            "What Open in player (and double-click) uses. VLC, mpv and IINA can start "
            "at the shot; your computer's default player always starts at the "
            "beginning. Automatic: the first of IINA, VLC or mpv that's installed, "
            "else the default player."
        )
        self.player_choice.currentIndexChanged.connect(
            lambda _i: self._player_changed()
        )
        self.player_note = _muted()
        line.addWidget(self.player_choice)
        line.addWidget(self.player_note, 1)
        inner.addLayout(line)

    def _build_developer(self) -> None:
        inner = self._card(
            "DEVELOPER",
            "For whoever sets shotseek up: measuring search quality. Everyday searching "
            "never needs it.",
        )
        self.dev_mode = QCheckBox(
            "Dev mode: show the Bench tab, and 👍/👎 on search results"
        )
        self.dev_mode.setToolTip(
            "Bench measures how well search finds the right clips and keeps every run. "
            "👍/👎 on a result records whether it's a right answer for your words; the "
            "Bench re-asks those searches to see if a change helped. Off by default."
        )
        self.dev_mode.toggled.connect(lambda on: self.dev_mode_chosen.emit(on))
        inner.addWidget(self.dev_mode)

    def show_dev_mode(self, on: bool) -> None:
        self.dev_mode.blockSignals(True)
        self.dev_mode.setChecked(on)
        self.dev_mode.blockSignals(False)

    def show_player(self, choice: str) -> None:
        self.player_choice.blockSignals(True)
        self.player_choice.setCurrentIndex(max(self.player_choice.findData(choice), 0))
        self.player_choice.blockSignals(False)
        self.player_note.setText("Opens with " + player.describe(choice))

    def _player_changed(self) -> None:
        choice = self.player_choice.currentData()
        self.player_note.setText("Opens with " + player.describe(choice))
        self.player_chosen.emit(choice)

    def show_theme(self, mode: str) -> None:
        for b in self.theme_radios.buttons():
            b.setChecked(b.property("theme") == mode)

    # --- settings --------------------------------------------------------------------------

    def _file_values(self) -> dict:
        return config.read_file(config.CONFIG_FILE)[0]

    def _build_settings(self) -> None:
        inner = self._card(
            "SETTINGS",
            f"Saved in {config.CONFIG_FILE.name}, the file the command line reads too. "
            "Hover over a name to see what it does.",
        )
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setColumnStretch(1, 1)
        self.editors: dict[str, SettingEditor] = {}
        values = self._file_values()
        for row, setting in enumerate(
            s for s in config.SETTINGS if not s.key.startswith("models.")
        ):
            source = config.SOURCES.get(setting.key, ("", "default"))[1]
            editor = SettingEditor(setting, values.get(setting.key), source, self)
            self.editors[setting.key] = editor
            grid.addWidget(editor.label, row, 0)
            grid.addWidget(editor.widget, row, 1)
            if editor.choose is not None:
                grid.addWidget(editor.choose, row, 2)
            grid.addWidget(editor.reset, row, 3)
            grid.addWidget(editor.source, row, 4)
        inner.addLayout(grid)
        self.save_button = QPushButton("Save changes")
        self.save_button.setProperty("primary", True)
        self.save_button.setToolTip(
            f"Write the changed settings to {config.CONFIG_FILE.name}; the previous "
            "file is backed up first"
        )
        self.save_button.clicked.connect(lambda: self.save())
        self.revert_button = QPushButton("Revert all to defaults")
        self.revert_button.setToolTip(
            "Put every setting above back to its built-in default and save (asks "
            "first). Model files and settings from your environment aren't touched."
        )
        self.revert_button.clicked.connect(lambda: self.revert_all())
        self.undo_button = QPushButton("Discard changes")
        self.undo_button.setToolTip("Put back what the file says now")
        self.undo_button.clicked.connect(lambda: self.discard())
        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.undo_button)
        buttons.addStretch(1)
        buttons.addWidget(self.revert_button)
        inner.addLayout(buttons)
        self.saved_note = _muted()
        inner.addWidget(self.saved_note)
        self.mark_changed()

    def mark_changed(self) -> None:
        if not hasattr(self, "save_button"):
            return
        dirty = any(e.changed() for e in self.editors.values())
        self.save_button.setEnabled(dirty)
        self.undo_button.setEnabled(dirty)

    def discard(self) -> None:
        for editor in self.editors.values():
            editor.set_value(editor.saved)

    def revert_all(self, ask: bool = True) -> int:
        """Every editable setting back to its default, saved; returns how many."""
        targets = [e for e in self.editors.values() if not e.from_env and e.saved]
        if not targets:
            self.saved_note.setText("Every setting is already at its default.")
            return 0
        if ask:
            names = ", ".join(LABELS.get(e.setting.key, e.setting.key) for e in targets)
            answer = QMessageBox.question(
                self,
                "Revert all settings?",
                f"These go back to their defaults: {names}.\n\nThe current file is "
                "backed up first, so nothing is lost.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return 0
        for editor in self.editors.values():
            if not editor.from_env:
                editor.set_value("")
        return self.save(ask=False)

    def save(self, ask: bool = True) -> int:
        """Write every changed setting; returns how many were written."""
        changed = [e for e in self.editors.values() if e.changed()]
        if not changed:
            return 0
        data = self.editors.get("paths.data")
        if ask and data in changed:
            answer = QMessageBox.question(
                self,
                "Change the data folder?",
                "shotseek will use the new folder from its next start. Nothing is "
                "moved: collections, indexes and captions stay in the old folder "
                "until you move them yourself.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return 0
        written, backup = [], None
        for editor in changed:
            key, value = editor.setting.key, editor.value()
            if editor.setting.kind == "list" and value:
                value = [v.strip() for v in value.split(",")]
            try:
                made = settings_file.change(key, value or None)
            except (settings_file.SettingsFileError, OSError) as exc:
                QMessageBox.warning(self, "Not saved", f"{key}: {exc}")
                break
            backup = backup or made
            editor.saved = editor.value()
            written.append(key)
        self.mark_changed()
        self.refresh_files()
        if written:
            where = f" Previous version: {backup}." if backup else ""
            self.saved_note.setText(
                f"Saved {', '.join(written)} to {config.CONFIG_FILE.name}.{where} "
                "They apply when shotseek starts again; Sync, Clean and caption jobs "
                "started from here use them straight away."
            )
        return len(written)

    # --- models ----------------------------------------------------------------------------

    def _build_models(self) -> None:
        inner = self._card(
            "MODELS",
            "shotseek never downloads a model. It looks for each model's .safetensors "
            "file in this order: the file set here, the Hugging Face cache "
            f"({config.HF_HOME}), then its manual folder (a symlink there works too).",
        )
        self.model_rows: dict[
            str, tuple[QLabel, QPushButton, QPushButton, QPushButton]
        ] = {}
        for name in embed.MODELS:
            status = QLabel()
            status.setWordWrap(True)
            status.setTextFormat(Qt.TextFormat.PlainText)
            status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            use = QPushButton("Use a file…")
            use.setToolTip(
                f"Point shotseek at a {name} .safetensors file, e.g. in a "
                "shared models folder (saved as [models] in the settings file)"
            )
            use.clicked.connect(lambda _=False, n=name: self.use_weights(n))
            clear = QPushButton("Clear")
            clear.setToolTip("Forget the file set here; look in the usual places again")
            clear.clicked.connect(lambda _=False, n=name: self.set_weights(n, None))
            copy = QPushButton("Copy download command")
            copy.setToolTip(
                "Copy the command that fetches the file, to run yourself in Terminal "
                "if you choose to. shotseek never runs it."
            )
            copy.clicked.connect(lambda _=False, n=name: self.copy_command(n))
            line = QHBoxLayout()
            title = QLabel(name)
            title.setMinimumWidth(80)
            line.addWidget(title)
            line.addWidget(status, 1)
            for b in (use, clear, copy):
                line.addWidget(b)
            inner.addLayout(line)
            self.model_rows[name] = (status, use, clear, copy)
        self.refresh_models()

    def refresh_models(self) -> None:
        for name, (status, use, clear, copy) in self.model_rows.items():
            found = embed.weights_status(name)
            if found.path is not None:
                status.setText(f"found ({found.found_in}): {found.path}")
            else:
                first = found.problem.splitlines()[0] if found.problem else "not found"
                status.setText(f"not found: {first}")
            status.setToolTip(found.problem or str(found.path))
            key = config.MODEL_SETTINGS[name].key
            source = config.SOURCES.get(key, (None, "default"))[1]
            env = source.startswith("$")
            use.setEnabled(not env)
            clear.setEnabled(not env and config.MODEL_WEIGHTS.get(name) is not None)
            copy.setEnabled(found.path is None)

    def use_weights(self, name: str) -> None:
        start = str(config.MODEL_WEIGHTS.get(name) or Path.home())
        # no file-type filter, and links kept as links: the macOS picker judges a
        # filter by a link's target, and the Hugging Face cache's files are links to
        # names without an extension, so they'd be greyed out. Checked after picking.
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            f"{name} weights (.safetensors)",
            start,
            "",
            options=QFileDialog.Option.DontResolveSymlinks,
        )
        if chosen:
            self.set_weights(name, Path(chosen))

    def set_weights(self, name: str, path: Path | None) -> bool:
        """Save (or clear, with None) a model's file; applies straight away."""
        key = config.MODEL_SETTINGS[name].key
        if path is not None:
            path = Path(os.path.abspath(path))  # absolute, links kept as they are
            if path.suffix != ".safetensors" or not path.is_file():
                QMessageBox.warning(
                    self,
                    "Not a weights file",
                    f"Choose an existing .safetensors file.\n{path}",
                )
                return False
            if not embed.looks_like_safetensors(path):
                QMessageBox.warning(
                    self,
                    "Not a weights file",
                    "This file is named .safetensors but isn't in that format "
                    f"(its first bytes don't match).\n{path}",
                )
                return False
        try:
            settings_file.change(key, str(path) if path else None)
        except (settings_file.SettingsFileError, OSError) as exc:
            QMessageBox.warning(self, "Not saved", str(exc))
            return False
        # model paths are read when a model loads, so this one applies at once
        config.MODEL_WEIGHTS[name] = path
        config.SOURCES[key] = (
            config.MODEL_WEIGHTS[name],
            config.CONFIG_FILE.name if path else "default",
        )
        self.refresh_models()
        self.refresh_files()
        self.models_changed.emit()
        return True

    def copy_command(self, name: str) -> None:
        QGuiApplication.clipboard().setText(
            embed.download_command(embed.get_spec(name))
        )

    # --- files -----------------------------------------------------------------------------

    def _build_files(self) -> None:
        inner = self._card(
            "WHERE SHOTSEEK KEEPS THINGS",
            "To remove everything shotseek made: quit, then run "
            "'uv run shotseek uninstall' to see what would go (add --yes to delete). "
            "Your clips and model files are never deleted.",
        )
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        rows = (
            ("Settings file", config.CONFIG_FILE),
            ("Settings backups", settings_file.backups_dir()),
            ("Data folder", config.DATA_DIR),
            ("App log", errors.logs_dir() / errors.LOG_NAME),
            ("App preferences", prefs_mod.path()),
            ("Model cache (HF_HOME)", config.HF_HOME),
        )
        self.file_buttons = {}
        for row, (label, path) in enumerate(rows):
            text = QLabel(str(path))
            text.setTextFormat(Qt.TextFormat.PlainText)
            text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            text.setWordWrap(True)
            button = QPushButton(reveal_label())
            button.setToolTip(f"Show {path.name} in your file browser")
            button.setEnabled(path.exists())
            button.clicked.connect(lambda _=False, p=path: reveal(p))
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(text, row, 1)
            grid.addWidget(button, row, 2)
            self.file_buttons[label] = (button, path)
        inner.addLayout(grid)

    def refresh_files(self) -> None:
        """Enable a Show button once its folder or file exists (e.g. the backups
        folder, made by the first save)."""
        for button, path in self.file_buttons.values():
            button.setEnabled(path.exists())

    def shutdown(self, timeout_ms: int = 0) -> bool:
        return True
