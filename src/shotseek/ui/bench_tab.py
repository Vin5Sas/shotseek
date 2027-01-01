"""The Bench tab (Dev mode): measure search quality, keep every run, compare two.

A run is the real `shotseek bench run` command in its own process (like sync and
captions), so the app and the terminal measure exactly the same way. Saved runs are
read from data/bench/runs/ as data only.
"""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shotseek import embed, testbench
from shotseek.ui.detail import reveal
from shotseek.ui.jobs import JobRunner
from shotseek.ui.prefs import BENCH_IMAGES_RANGE

AUTO = "Automatic"
COLUMNS = (
    ("When", "When the run finished"),
    ("Model", "Model and crop the clips were searched with"),
    ("Collections", "The collections searched together (all their clips compete)"),
    ("Clips", "How many clips competed"),
    ("Questions", "Questions with one right clip (descriptions, titles, your own)"),
    ("R@1", "Share of questions whose right clip came first (all sources together)"),
    ("R@5", "Share of questions whose right clip was in the first 5"),
    ("Groups mAP", "Group questions (words shared by titles): mean average precision"),
    ("Note", "The note saved with the run"),
)


def run_args(
    collections: list[str],
    variant: str | None,
    descriptions: str = "",
    titles: str = "",
    manifest: str = "",
    images: int = 40,
    use_judgments: bool = True,
    note: str = "",
) -> list[str]:
    """The `shotseek bench run` arguments for the tab's choices."""
    args = ["bench", "run"]
    for name in collections:
        args += ["--collection", name]
    if variant:
        model, crop = embed.split_variant(variant)
        args += ["--model", model, "--crop", crop]
    for flag, value in (
        ("--descriptions", descriptions),
        ("--titles", titles),
        ("--manifest", manifest),
    ):
        if value.strip():
            args += [flag, value.strip()]
    args += ["--images", str(images)]
    if not use_judgments:
        args.append("--no-judgments")
    if note.strip():
        args += ["--note", note.strip()[:200]]
    return args


def overall(record: dict) -> tuple[int, float | None, float | None]:
    """(questions, R@1, R@5) over all one-right-answer sources, weighted by count."""
    sources = record.get("sources") or []
    total = sum(r["questions"] for r in sources)
    if not total:
        return 0, None, None
    r1 = sum(r["recall"]["1"] * r["questions"] for r in sources) / total
    r5 = sum(r["recall"]["5"] * r["questions"] for r in sources) / total
    return total, r1, r5


def _muted(text: str, heading: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setProperty("muted", True)
    if heading:
        label.setProperty("heading", True)
    return label


class BenchTab(QWidget):
    def __init__(self, service, prefs, parent=None):
        super().__init__(parent)
        self.service, self.prefs = service, prefs
        self.runner = JobRunner(self)
        self.runner.job_finished.connect(self._run_finished)
        self._records: dict[str, dict] = {}

        # --- what to run ---------------------------------------------------------------
        self.collections = QListWidget()
        self.collections.setToolTip(
            "Collections searched together in the test: all their clips compete, so "
            "the more clips, the harder each question"
        )
        self.collections.setMaximumHeight(120)
        self.collections.itemChanged.connect(lambda _item: self._refresh_models())
        self.model = QComboBox()
        self.model.setToolTip(
            "Model and crop to test. Automatic: what the first collection was indexed "
            "with. Only models every ticked collection is indexed with are listed."
        )
        self.descriptions = self._file_field(
            "Descriptions (JSON Lines) written by a vision model, per keyframe",
            prefs.bench_descriptions,
        )
        self.titles = self._file_field(
            "Titles (CSV with file and title columns), e.g. the stock site's titles",
            prefs.bench_titles,
        )
        self.manifest = self._file_field(
            "Your own descriptions (CSV with filename and description columns)",
            prefs.bench_manifest,
        )
        self.images = QSpinBox()
        self.images.setRange(*BENCH_IMAGES_RANGE)
        self.images.setValue(prefs.bench_images)
        self.images.setToolTip(
            "Keyframes to edit (darker, cropped, low quality) for the robustness check: "
            "each copy should still find its own clip. 0 skips it."
        )
        self.use_judgments = QCheckBox("Use my 👍/👎")
        self.use_judgments.setChecked(True)
        self.use_judgments.setToolTip(
            "Re-ask every search you judged on the Search tab: are your 👍 clips still "
            "in the top 10, and your 👎 clips out of it?"
        )
        self.note = QLineEdit()
        self.note.setPlaceholderText(
            "Note for this run, e.g. baseline or templates off"
        )
        self.note.setToolTip("A few words saved with the run, shown in the table")
        self.run_button = QPushButton("Run test")
        self.run_button.setProperty("primary", True)
        self.run_button.setToolTip(
            "Ask every question, check robustness, save the run (runs "
            "'shotseek bench run' in its own process; Cancel stops it)"
        )
        self.run_button.clicked.connect(lambda: self.run())

        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)
        rows = (
            ("Collections", self.collections),
            ("Model", self.model),
            ("Descriptions", self.descriptions["box"]),
            ("Titles", self.titles["box"]),
            ("Your descriptions", self.manifest["box"]),
        )
        for r, (label, widget) in enumerate(rows):
            form.addWidget(_muted(label), r, 0, Qt.AlignmentFlag.AlignTop)
            form.addWidget(widget, r, 1)
        options = QHBoxLayout()
        options.addWidget(_muted("Image checks"))
        options.addWidget(self.images)
        options.addSpacing(16)
        options.addWidget(self.use_judgments)
        self.judgment_count = _muted("")
        options.addWidget(self.judgment_count, 1)
        run_card = self._card(
            "RUN A TEST",
            "Every question has one right clip; all other clips are distractors. "
            "Files are read as data only.",
        )
        run_card.layout().addLayout(form)
        run_card.layout().addLayout(options)
        line = QHBoxLayout()
        line.addWidget(self.note, 1)
        line.addWidget(self.run_button)
        run_card.layout().addLayout(line)

        # --- saved runs ----------------------------------------------------------------
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels([c for c, _ in COLUMNS])
        for i, (_, tip) in enumerate(COLUMNS):
            self.table.horizontalHeaderItem(i).setToolTip(tip)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setToolTip(
            "Saved runs, newest first. Select one to see it; select two to compare."
        )
        self.table.itemSelectionChanged.connect(lambda: self._selection_changed())
        self.compare_button = QPushButton("Compare the two selected")
        self.compare_button.setToolTip(
            "Show two runs side by side (older = A). Warns if they weren't asked the "
            "same questions on the same clips."
        )
        self.compare_button.clicked.connect(lambda: self.compare())
        self.delete_button = QPushButton("Delete selected…")
        self.delete_button.setToolTip("Delete the selected saved runs (asks first)")
        self.delete_button.clicked.connect(lambda: self.delete_selected())
        self.help_button = QPushButton("How to read this")
        self.help_button.setToolTip(
            "What each number means, and how to compare two runs fairly"
        )
        self.help_button.clicked.connect(lambda: self.show_help())
        self.folder_button = QPushButton("Show runs folder")
        self.folder_button.setToolTip("Open data/bench/runs in your file browser")
        self.folder_button.clicked.connect(lambda: self._show_folder())
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        self.report.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.report.setToolTip("The selected run's report, or two runs compared")
        self.report.setPlaceholderText("Select a run to see its report here.")

        runs_card = self._card("SAVED RUNS")
        buttons = QHBoxLayout()
        for b in (self.compare_button, self.delete_button, self.folder_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(self.help_button)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(self.report)
        split.setSizes([180, 320])
        runs_card.layout().addLayout(buttons)
        runs_card.layout().addWidget(split, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)
        layout.addWidget(run_card)
        layout.addWidget(runs_card, 1)
        self.reload_collections()
        self.reload_runs()

    # --- building blocks -------------------------------------------------------------------

    @staticmethod
    def _card(title: str, text: str = "") -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        inner = QVBoxLayout(card)
        inner.setSpacing(8)
        inner.addWidget(_muted(title, heading=True))
        if text:
            inner.addWidget(_muted(text))
        return card

    def _file_field(self, tip: str, value: str) -> dict:
        edit = QLineEdit(value)
        edit.setToolTip(tip + ". Optional; leave empty to skip.")
        edit.setPlaceholderText("Optional")
        choose = QPushButton("Choose…")
        choose.setToolTip("Pick the file")
        clear = QPushButton("Clear")
        clear.setToolTip("Leave this source out")
        clear.clicked.connect(lambda: edit.clear())
        choose.clicked.connect(lambda: self._choose(edit))
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        line.addWidget(edit, 1)
        line.addWidget(choose)
        line.addWidget(clear)
        return {"edit": edit, "box": box}

    def _choose(self, edit: QLineEdit) -> None:
        start = str(Path(edit.text()).parent) if edit.text() else ""
        name, _ = QFileDialog.getOpenFileName(
            self,
            "Choose a file",
            start,
            "Question files (*.jsonl *.json *.csv);;All files (*)",
        )
        if name:
            edit.setText(name)

    # --- collections and models ------------------------------------------------------------

    def reload_collections(self) -> None:
        wanted = set(self.ticked() or self.prefs.bench_collections)
        infos = [c for c in self.service.collections() if c.indexed]
        self._models = {c.name: set(c.models) for c in infos}
        self.collections.blockSignals(True)
        self.collections.clear()
        for c in infos:
            item = QListWidgetItem(f"{c.name}  ({c.clips} clips)")
            item.setData(Qt.ItemDataRole.UserRole, c.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked
                if c.name in wanted or (not wanted and c.is_default)
                else Qt.CheckState.Unchecked
            )
            self.collections.addItem(item)
        self.collections.blockSignals(False)
        self._refresh_models()
        self._count_judgments()

    def ticked(self) -> list[str]:
        if not hasattr(self, "collections"):
            return []
        return [
            self.collections.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.collections.count())
            if self.collections.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _refresh_models(self) -> None:
        names = self.ticked()
        current = self.model.currentText()
        common = (
            set.intersection(*(self._models.get(n, set()) for n in names))
            if names
            else set()
        )
        self.model.blockSignals(True)
        self.model.clear()
        self.model.addItem(AUTO)
        self.model.addItems(sorted(common))
        if current and self.model.findText(current) >= 0:
            self.model.setCurrentText(current)
        self.model.blockSignals(False)

    def showEvent(self, event) -> None:
        # judgments are made on the Search tab: count them afresh whenever Bench opens
        self._count_judgments()
        super().showEvent(event)

    def _count_judgments(self) -> None:
        try:
            n = len(testbench.load_judgments())
        except testbench.BenchError:
            n = 0
        self.judgment_count.setText(f"{n} judged result(s) saved")

    # --- running ---------------------------------------------------------------------------

    def run(self) -> None:
        names = self.ticked()
        if not names:
            QMessageBox.information(self, "Bench", "Tick at least one collection.")
            return
        variant = self.model.currentText()
        files = {
            key: field["edit"].text().strip()
            for key, field in (
                ("descriptions", self.descriptions),
                ("titles", self.titles),
                ("manifest", self.manifest),
            )
        }
        for key, value in files.items():
            if value and not Path(value).is_file():
                QMessageBox.information(
                    self, "Bench", f"The {key} file isn't there:\n{value}"
                )
                return
        self.prefs.bench_collections = names
        self.prefs.bench_descriptions = files["descriptions"]
        self.prefs.bench_titles = files["titles"]
        self.prefs.bench_manifest = files["manifest"]
        self.prefs.bench_images = self.images.value()
        args = run_args(
            names,
            None if variant in ("", AUTO) else variant,
            files["descriptions"],
            files["titles"],
            files["manifest"],
            self.images.value(),
            self.use_judgments.isChecked(),
            self.note.text(),
        )
        self.run_button.setEnabled(False)
        self.runner.run("Bench run", args)

    def _run_finished(self, _job, code: int) -> None:
        self.run_button.setEnabled(True)
        self.reload_runs()
        if code == 0 and self.table.rowCount():
            self.table.selectRow(0)

    # --- saved runs ------------------------------------------------------------------------

    def reload_runs(self) -> None:
        self._records = {}
        rows = []
        for path in testbench.list_runs():
            try:
                record = testbench.load_run(path)
            except testbench.BenchError:
                continue
            self._records[path.name] = record
            rows.append((path.name, record))
        self.table.setRowCount(len(rows))
        for r, (name, record) in enumerate(rows):
            s = record.get("settings", {})
            questions, r1, r5 = overall(record)
            groups = record.get("groups") or {}
            values = (
                str(record.get("created", ""))[:16].replace("T", " "),
                s.get("variant", ""),
                ", ".join(s.get("collections", [])),
                str(record.get("clips", "")),
                str(questions),
                "-" if r1 is None else f"{r1:.2f}",
                "-" if r5 is None else f"{r5:.2f}",
                "-" if not groups else f"{groups['map']:.2f}",
                s.get("note", ""),
            )
            for c, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, name)
                item.setToolTip(name)
                self.table.setItem(r, c, item)
        self._count_judgments()
        self._selection_changed()

    def selected_runs(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [
            self.table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            for r in rows
            if self.table.item(r, 0) is not None
        ]

    def _selection_changed(self) -> None:
        names = self.selected_runs()
        self.compare_button.setEnabled(len(names) == 2)
        self.delete_button.setEnabled(bool(names))
        if len(names) == 1 and names[0] in self._records:
            self.report.setPlainText(
                "\n".join(testbench.summary_lines(self._records[names[0]], misses=10))
            )
        elif len(names) == 2:
            self.compare()
        elif not names:
            self.report.clear()

    def compare(self) -> None:
        names = self.selected_runs()
        if len(names) != 2:
            return
        newer, older = sorted(names, reverse=True)  # names start with date and time
        self.report.setPlainText(
            "\n".join(
                testbench.compare_lines(self._records[older], self._records[newer])
            )
        )

    def delete_selected(self, ask: bool = True) -> None:
        names = self.selected_runs()
        if not names:
            return
        if (
            ask
            and QMessageBox.question(
                self,
                "Delete runs",
                f"Delete {len(names)} saved run(s)?\n\n"
                + "\n".join(names[:8])
                + ("\n…" if len(names) > 8 else ""),
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        for name in names:
            try:
                testbench.delete_run(name)
            except (OSError, testbench.BenchError) as exc:
                QMessageBox.warning(self, "Delete runs", str(exc))
                break
        self.reload_runs()

    def show_help(self) -> QDialog:
        dialog = QDialog(self)
        dialog.setWindowTitle("How to read a Bench report")
        text = QPlainTextEdit(testbench.HOW_TO_READ)
        text.setReadOnly(True)
        text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        text.setToolTip("The Bench guide (also in docs/bench.md)")
        close = QPushButton("Close")
        close.setToolTip("Close the guide")
        close.clicked.connect(lambda: dialog.accept())
        layout = QVBoxLayout(dialog)
        layout.addWidget(text, 1)
        layout.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        dialog.resize(720, 640)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()
        return dialog

    def _show_folder(self) -> None:
        folder = testbench.runs_dir()
        folder.mkdir(parents=True, exist_ok=True)
        reveal(folder)

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        return self.runner.shutdown(timeout_ms)
