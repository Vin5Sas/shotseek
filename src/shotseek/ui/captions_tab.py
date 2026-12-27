"""The Captions tab: export keyframes for captioning, import the results, manage sets.

Captions are written by any tool you like, outside shotseek; shotseek only reads
the results file as plain text (nothing in it is ever run). Export, import and drop
run the real CLI commands in a separate process, so their checks and messages
(rejected lines and why) are exactly the CLI's.
"""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shotseek import captions
from shotseek.ui.jobs import JobRunner


def export_args(
    collection: str, folder: Path, missing_only: bool = False, name: str | None = None
) -> list[str]:
    args = ["captions", "export", str(folder), "--collection", collection]
    if missing_only and name:
        args += ["--missing-only", "--name", name]
    return args


def import_args(
    collection: str, results: Path, name: str, note: str = "", check_only: bool = False
) -> list[str]:
    args = [
        "captions",
        "import",
        str(results),
        "--name",
        name,
        "--collection",
        collection,
    ]
    if note:
        args += ["--note", note]
    if check_only:
        args.append("--dry-run")
    return args


def drop_args(collection: str, name: str) -> list[str]:
    return ["captions", "drop", name, "--collection", collection, "--yes"]


def _muted(text: str, heading: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setProperty("muted", True)
    if heading:
        label.setProperty("heading", True)
    return label


class CaptionsTab(QWidget):
    changed = Signal()  # caption sets changed (Search and Browse should reload)

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self.runner = JobRunner(self)
        self.runner.job_finished.connect(
            lambda job, code: (self.reload_sets(), self.changed.emit())
        )
        self.collection = QComboBox()
        self.collection.setToolTip("Which collection's keyframes and captions")
        self.collection.setMinimumWidth(160)
        self.collection.currentIndexChanged.connect(self.reload_sets)
        self.sets = QTableWidget(0, 4)
        self.sets.setHorizontalHeaderLabels(["Name", "Keyframes", "Imported", "Note"])
        for column, tip in enumerate(
            (
                "The caption set's name (e.g. the model that wrote it)",
                "How many keyframes have a caption in this set",
                "When the set was last imported",
                "The note given at import",
            )
        ):
            self.sets.horizontalHeaderItem(column).setToolTip(tip)
        self.sets.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.sets.verticalHeader().setVisible(False)
        self.sets.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.sets.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.sets.setMaximumHeight(200)
        self.drop_button = QPushButton("Drop selected set…")
        self.drop_button.setToolTip(
            "Delete the selected caption set from the index (asks first). Keyframes and clips stay."
        )
        self.drop_button.clicked.connect(lambda: self.drop())

        # export
        self.export_folder = QLineEdit()
        self.export_folder.setToolTip(
            "Folder for the exported keyframe list and instructions"
        )
        self.export_folder.setPlaceholderText(
            "Folder to write the keyframes and prompt into"
        )
        choose_out = QPushButton("Choose…")
        choose_out.setToolTip(
            "Pick the folder to write the keyframes and instructions to"
        )
        choose_out.clicked.connect(lambda: self._choose_folder(self.export_folder))
        self.missing_only = QCheckBox("Only keyframes without a caption in")
        self.missing_only.setToolTip(
            "Export only the keyframes that the chosen set has no caption for, e.g. to redo rejected ones"
        )
        self.missing_set = QComboBox()
        self.missing_set.setToolTip("The caption set to compare against")
        self.missing_set.setEnabled(False)
        self.missing_only.toggled.connect(self.missing_set.setEnabled)
        self.export_button = QPushButton("Export keyframes")
        self.export_button.setToolTip(
            "Write jobs.jsonl, the prompt, the schema and a README to the folder (copies nothing else)"
        )
        self.export_button.clicked.connect(self.export)
        export_box = self._card(
            "1 · EXPORT KEYFRAMES",
            "One keyframe per shot plus the prompt and instructions, ready for your captioning tool.",
            [
                self._line(self.export_folder, choose_out),
                self._line(self.missing_only, self.missing_set),
                self.export_button,
            ],
        )

        # import
        self.results_file = QLineEdit()
        self.results_file.setToolTip(
            "Results file (JSON Lines) from your captioning tool; read as text only"
        )
        self.results_file.setPlaceholderText(
            "Results file (JSON Lines) from your captioning tool"
        )
        choose_in = QPushButton("Choose…")
        choose_in.setToolTip("Pick the results file your captioning tool wrote")
        choose_in.clicked.connect(self._choose_results)
        self.source_note = QLabel()
        self.source_note.setProperty("muted", True)
        self.source_note.setWordWrap(True)
        self.set_name = QLineEdit()
        self.set_name.setToolTip(
            "A name for this caption set, e.g. the model: qwen3.5-4b"
        )
        self.set_name.setPlaceholderText("Name for this caption set, e.g. qwen3.5-4b")
        self.note = QLineEdit()
        self.note.setToolTip(
            "Optional: model, settings, anything you want to remember about this set"
        )
        self.note.setPlaceholderText("Optional note, e.g. model and settings")
        self.check_button = QPushButton("Check only")
        self.check_button.setToolTip(
            "Read the file and list problems; store nothing (--dry-run)"
        )
        self.check_button.clicked.connect(lambda: self.import_results(check_only=True))
        self.import_button = QPushButton("Import")
        self.import_button.setToolTip(
            "Store the valid captions under this name (a set with the same name is updated)"
        )
        self.import_button.setProperty("primary", True)
        self.import_button.clicked.connect(
            lambda: self.import_results(check_only=False)
        )
        import_box = self._card(
            "2 · IMPORT CAPTIONS",
            "Read as plain text only; nothing in the file is ever run. Rejected lines are listed with the reason.",
            [
                self._line(self.results_file, choose_in),
                self.source_note,
                self.set_name,
                self.note,
                self._line(self.check_button, self.import_button),
            ],
        )

        self.clear_button = QPushButton("Clear all inputs")
        self.clear_button.setToolTip(
            "Empty every field of Export and Import (the collection stays). Changes "
            "no files."
        )
        self.clear_button.clicked.connect(lambda: self.clear_inputs())
        top = QHBoxLayout()
        top.addWidget(_muted("Collection"))
        top.addWidget(self.collection)
        top.addStretch(1)
        top.addWidget(self.clear_button)
        cards = QGridLayout()
        cards.setSpacing(14)
        cards.addWidget(export_box, 0, 0)
        cards.addWidget(import_box, 0, 1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        layout.addLayout(top)
        layout.addWidget(_muted("CAPTION SETS", heading=True))
        layout.addWidget(self.sets)
        layout.addWidget(self.drop_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addLayout(cards)
        layout.addWidget(
            _muted(
                "Merging captions into search stays an Advanced option on the Search tab (it didn't beat plain CLIP on the held-out queries)."
            )
        )
        layout.addStretch(1)
        self.reload_collections()

    @staticmethod
    def _line(*widgets) -> QWidget:
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        for i, w in enumerate(widgets):
            line.addWidget(w, 1 if i == 0 else 0)
        return box

    @staticmethod
    def _card(title: str, text: str, widgets) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        inner = QVBoxLayout(card)
        inner.addWidget(_muted(title, heading=True))
        inner.addWidget(_muted(text))
        for w in widgets:
            inner.addWidget(w)
        return card

    def reload_collections(self) -> None:
        current = self.collection.currentText()
        names = [c.name for c in self.service.collections() if c.indexed]
        self.collection.blockSignals(True)
        self.collection.clear()
        self.collection.addItems(names)
        if current in names:
            self.collection.setCurrentText(current)
        self.collection.blockSignals(False)
        self.reload_sets()

    def reload_sets(self) -> None:
        name = self.collection.currentText()
        sets = self.service.caption_sets(name) if name else []
        self.sets.setRowCount(len(sets))
        for row, s in enumerate(sets):
            values = (
                s.get("name"),
                s.get("keyframes"),
                str(s.get("imported_at", ""))[:16],
                s.get("note") or "",
            )
            for col, value in enumerate(values):
                self.sets.setItem(
                    row, col, QTableWidgetItem("" if value is None else str(value))
                )
        self.missing_set.clear()
        self.missing_set.addItems([s["name"] for s in sets])
        self.drop_button.setEnabled(bool(sets))

    def _choose_folder(self, target: QLineEdit) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder")
        if folder:
            target.setText(folder)

    def _choose_results(self) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, "Results file", "", "JSON Lines (*.jsonl *.json);;All files (*)"
        )
        if name:
            self.use_results(Path(name))

    def use_results(self, path: Path) -> None:
        """Take a results file; if its export folder says which collection the
        keyframes came from, select that collection (and say so)."""
        self.results_file.setText(str(path))
        if not self.set_name.text():
            self.set_name.setText(path.stem)
        source = captions.export_collection(path)
        self.source_note.setText("")
        if source is None:
            return
        if self.collection.findText(source) < 0:
            self.source_note.setText(
                f"Exported from '{source}', which isn't one of your collections now."
            )
        elif source != self.collection.currentText():
            self.collection.setCurrentText(source)
            self.source_note.setText(
                f"Switched to '{source}': these keyframes were exported from it."
            )

    def export(self) -> None:
        name, folder = self.collection.currentText(), self.export_folder.text().strip()
        if not name or not folder:
            QMessageBox.information(
                self, "Export", "Choose a collection and a folder first."
            )
            return
        args = export_args(
            name,
            Path(folder),
            self.missing_only.isChecked(),
            self.missing_set.currentText() or None,
        )
        self.runner.run(f"Export keyframes of '{name}'", args)

    def clear_inputs(self) -> None:
        for field in (self.export_folder, self.results_file, self.set_name, self.note):
            field.clear()
        self.missing_only.setChecked(False)
        self.source_note.setText("")

    def import_results(self, check_only: bool) -> None:
        name = self.collection.currentText()
        results, set_name = (
            self.results_file.text().strip(),
            self.set_name.text().strip(),
        )
        if not name or not results or not set_name:
            QMessageBox.information(
                self, "Import", "Choose a collection, a results file and a name."
            )
            return
        args = import_args(
            name, Path(results), set_name, self.note.text().strip(), check_only
        )
        title = f"{'Check' if check_only else 'Import'} captions for '{name}'"
        self.runner.run(title, args)

    def drop(self, ask: bool = True) -> None:
        name = self.collection.currentText()
        row = self.sets.currentRow()
        if not name or row < 0:
            QMessageBox.information(
                self, "Drop", "Select a caption set in the table first."
            )
            return
        set_name = self.sets.item(row, 0).text()
        if (
            ask
            and QMessageBox.question(
                self,
                "Drop caption set",
                f"Delete the caption set '{set_name}' from '{name}'?\n\n"
                "Its captions and tags are removed from shotseek; your results file is not touched.",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.runner.run(f"Drop '{set_name}'", drop_args(name, set_name))

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        return self.runner.shutdown(timeout_ms)
