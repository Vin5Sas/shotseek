"""The Library tab: collections, their folders (tick to keep, untick to leave out),
rules, and the jobs that keep the index up to date (sync, clean).

Folder ticks write the same include/exclude rules as `shotseek collections exclude`;
your own .shotseekignore is shown but never edited. Sync and clean run the real CLI
in a separate process (see jobs.py) with their output shown live.
"""

import re
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from shotseek import config, embed, library, scan
from shotseek.ui.jobs import CliJob, JobRunner
from shotseek.ui.workers import Workers

FOLDER = Qt.ItemDataRole.UserRole + 1


def _muted(text: str = "", heading: bool = False) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setProperty("heading" if heading else "muted", True)
    if heading:
        label.setProperty("muted", True)
    return label


def suggested_name(folder: Path) -> str:
    """A collection name from a folder name: lower case, letters, digits, - and _."""
    name = re.sub(r"[^a-z0-9_-]+", "_", folder.name.lower()).strip("_-")
    return name or "clips"


def sync_args(
    name: str, watch: int | None = None, variant: str | None = None
) -> list[str]:
    """variant (e.g. "clip-l14+multicrop"): index with it too, or first, if new."""
    args = ["sync", "--collection", name]
    if variant:
        model, crop = embed.split_variant(variant)
        args += ["--model", model, "--crop", crop]
    return [*args, "--watch", str(watch)] if watch else args


def model_choices() -> list[tuple[str, str]]:
    """(label, variant) for every model with center and multicrop, the default first.

    pad isn't offered: it scored below both on the test set. It stays available on
    the command line, for comparisons (M7).
    """
    default = embed.variant_name(
        config.MODEL or embed.DEFAULT_MODEL, config.CROP or embed.DEFAULT_CROP
    )
    out = []
    for model in embed.MODELS:
        for crop in embed.CROPS:
            if crop == "pad":  # scored lowest; still there on the command line
                continue
            variant = embed.variant_name(model, crop)
            label = f"{model} · {crop}" + ("  (default)" if variant == default else "")
            out.append((label, variant))
    out.sort(key=lambda t: t[1] != default)
    return out


def purge_args(name: str, really: bool) -> list[str]:
    """Delete every cached file of a collection that has no registered folder."""
    return ["clean", "--purge", name] + (["--yes"] if really else [])


def clean_args(really: bool) -> list[str]:
    return ["clean", "--yes"] if really else ["clean"]


class LibraryTab(QWidget):
    changed = Signal()  # collections or their indexes changed (Search should reload)

    def __init__(self, service, parent=None):
        super().__init__(parent)
        self.service = service
        self.workers = Workers(max_threads=1, parent=self)
        self.runner = JobRunner(self)
        self.runner.job_finished.connect(self._job_done)
        self.tree_info = None
        self._watch_job: CliJob | None = None
        self._updating = False

        # left: collections
        self.collections = QListWidget()
        self.collections.setObjectName("collections")
        self.collections.currentItemChanged.connect(lambda *_: self.show_collection())
        add = QPushButton("+ Add folder…")
        add.setToolTip(
            "Add a folder of clips as a new collection; nothing is copied or moved"
        )
        add.clicked.connect(lambda: self.add_collection())
        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip(
            "Forget the name only: clips and cached data are kept"
        )
        self.remove_button.clicked.connect(self._remove_clicked)
        left = QWidget()
        left.setObjectName("sidebar")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(14, 14, 14, 14)
        head = QHBoxLayout()
        head.addWidget(_muted("COLLECTIONS", heading=True), 1)
        head.addWidget(add)
        lv.addLayout(head)
        lv.addWidget(self.collections, 1)
        lv.addWidget(self.remove_button)
        lv.addWidget(
            _muted(
                "Removing a collection forgets its name only. Clips and cached data stay."
            )
        )

        # centre: folders and rules
        self.title = QLabel("Folders")
        self.title.setProperty("title", True)
        self.filter = QLineEdit()
        self.filter.setToolTip(
            "Show only folders whose name contains this; then 'Leave out folders named this' can exclude them all"
        )
        self.filter.setPlaceholderText("Find folders, e.g. proxies")
        self.filter.textChanged.connect(self._filter_tree)
        self.leave_out = QPushButton("Leave out folders named this")
        self.leave_out.setToolTip(
            "Adds one rule: every folder with this exact name, at any depth"
        )
        self.leave_out.clicked.connect(lambda: self._named(True))
        self.keep_again = QPushButton("Keep them again")
        self.keep_again.setToolTip(
            "Remove the rule that leaves out folders with the name in the filter box"
        )
        self.keep_again.clicked.connect(lambda: self._named(False))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Folder", "Videos", "Note"])
        for column, tip in enumerate(
            (
                (
                    "Untick a folder to leave it out of this collection (adds a rule); "
                    "tick it to bring it back"
                ),
                "Videos kept from this folder and the folders inside it",
                "Why a folder is left out, or a problem reading it",
            )
        ):
            self.tree.headerItem().setToolTip(column, tip)
        self.tree.setColumnWidth(0, 320)
        self.tree.itemChanged.connect(self._ticked)
        self.summary = _muted()
        self.summary.setWordWrap(True)
        self.register_button = QPushButton("Register its folder…")
        self.register_button.setToolTip(
            "Tell shotseek where this collection's clips are, so it can show its "
            "folders, use rules and sync it"
        )
        self.register_button.clicked.connect(self.register_folder)
        self.register_button.hide()
        self.problems = QLabel()
        self.problems.setTextFormat(Qt.TextFormat.PlainText)
        self.problems.setWordWrap(True)
        self.problems.setProperty("warning", True)
        self.problems.hide()
        self.rules = QListWidget()
        self.rules.setMaximumHeight(130)
        centre = QWidget()
        cv = QVBoxLayout(centre)
        cv.setContentsMargins(14, 14, 14, 10)
        cv.addWidget(self.title)
        tools = QHBoxLayout()
        tools.addWidget(self.filter, 1)
        tools.addWidget(self.leave_out)
        tools.addWidget(self.keep_again)
        cv.addLayout(tools)
        cv.addWidget(self.tree, 1)
        cv.addWidget(self.summary)
        cv.addWidget(self.register_button, 0, Qt.AlignmentFlag.AlignLeft)
        cv.addWidget(self.problems)
        cv.addWidget(
            _muted("RULES (unticking a folder adds one; × removes it)", heading=True)
        )
        cv.addWidget(self.rules)

        # right: jobs
        self.sync_button = QPushButton("Sync now")
        self.sync_button.setProperty("primary", True)
        self.sync_button.setToolTip(
            "Read new and changed clips, then update the index (shotseek sync)"
        )
        self.sync_button.clicked.connect(self.sync)
        self.watch = QCheckBox("Watch for changes every")
        self.watch.setToolTip(
            "Keep checking the folder and sync when clips are added, changed or removed, until you untick this or quit"
        )
        self.watch_every = QSpinBox()
        self.watch_every.setToolTip("How often to check for changes")
        self.watch_every.setRange(10, 3600)
        self.watch_every.setValue(60)
        self.watch_every.setSuffix(" s")
        self.watch.toggled.connect(self._watch_toggled)
        self.watch_status = _muted()
        self.clean_button = QPushButton("Review and clean…")
        self.clean_button.setToolTip(
            "See what can be freed first; nothing is deleted until you confirm"
        )
        self.clean_button.clicked.connect(self.clean)
        self.models = _muted()
        self.model_label = _muted()
        self.model_choice = QComboBox()
        for label, variant in model_choices():
            self.model_choice.addItem(label, variant)
        self.model_choice.setToolTip(
            "Which CLIP model and crop to index with. B/32 is fast; L/14 is larger and "
            "slower. multicrop shows the model the whole frame (the default)."
        )
        self.model_choice.currentIndexChanged.connect(lambda _i: self._model_changed())
        self.add_model_button = QPushButton("Add this model")
        self.add_model_button.setToolTip(
            "Index this collection with the chosen model as well (its keyframes are "
            "reused; only the embeddings are computed). Later syncs keep every model."
        )
        self.add_model_button.clicked.connect(lambda: self.add_model())
        self.model_note = _muted()
        self.model_note.setWordWrap(True)
        right_body = QWidget()
        right_body.setObjectName("detail")
        rv = QVBoxLayout(right_body)
        rv.setContentsMargins(14, 14, 14, 14)
        rv.setSpacing(10)
        for title, widgets in (
            (
                "KEEP UP TO DATE",
                [
                    self.sync_button,
                    self._row(self.watch, self.watch_every),
                    self.watch_status,
                ],
            ),
            (
                "FREE UP SPACE",
                [
                    _muted(
                        "Data of clips no longer on disk, keyframes nobody uses, old index files. Your clips are never touched."
                    ),
                    self.clean_button,
                ],
            ),
            (
                "MODELS IN THIS COLLECTION",
                [
                    self.models,
                    self.model_label,
                    self.model_choice,
                    self.add_model_button,
                    self.model_note,
                ],
            ),
        ):
            card = QFrame()
            card.setObjectName("card")
            inner = QVBoxLayout(card)
            inner.addWidget(_muted(title, heading=True))
            for w in widgets:
                inner.addWidget(w)
            rv.addWidget(card)
        rv.addStretch(1)
        right = QScrollArea()
        right.setWidgetResizable(True)
        right.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right.setWidget(right_body)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        for w in (left, centre, right):
            self.splitter.addWidget(w)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([280, 640, 300])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.splitter)
        self.reload()

    @staticmethod
    def _row(*widgets) -> QWidget:
        box = QWidget()
        line = QHBoxLayout(box)
        line.setContentsMargins(0, 0, 0, 0)
        for w in widgets:
            line.addWidget(w)
        line.addStretch(1)
        return box

    # --- collections -----------------------------------------------------------------------

    def current(self) -> str | None:
        item = self.collections.currentItem()
        return item.data(FOLDER) if item else None

    def reload(self, select: str | None = None) -> None:
        select = select or self.current()
        self.collections.blockSignals(True)
        self.collections.clear()
        for info in self.service.collections():
            lines = [info.name + ("  (default)" if info.is_default else "")]
            lines.append(
                f"{info.clips} clips · {info.shots} shots"
                if info.indexed
                else "not indexed yet"
            )
            if info.folder is None:
                lines.append(
                    "built-in folder (data/raw)"
                    if info.name == config.RAW_DIR.name
                    else "no folder registered"
                )
            elif not info.folder_found:
                lines.append("Folder not found: drive not connected?")
            if info.busy:
                lines.append("being updated…")
            item = QListWidgetItem("\n".join(lines))
            item.setData(FOLDER, info.name)
            item.setToolTip(str(info.folder) if info.folder else "")
            self.collections.addItem(item)
            if info.name == select:
                self.collections.setCurrentItem(item)
        if self.collections.currentItem() is None and self.collections.count():
            self.collections.setCurrentRow(0)
        self.collections.blockSignals(False)
        self.show_collection()

    def add_collection(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Folder of clips to add")
        if not folder:
            return
        name, ok = QInputDialog.getText(
            self,
            "Name this collection",
            "Collection name:",
            text=suggested_name(Path(folder)),
        )
        if not ok or not name.strip():
            return
        self.add_named(name.strip(), Path(folder))

    def register_folder(self) -> None:
        """Give an indexed-only collection its folder, so it can be managed and synced."""
        name = self.current()
        if not name:
            return
        folder = QFileDialog.getExistingDirectory(
            self, f"Folder of clips for '{name}'", str(self.register_start(name))
        )
        if folder:
            self.add_named(name, Path(folder))

    def register_start(self, name: str) -> Path:
        """Where the folder picker opens. shotseek doesn't record where an unregistered
        collection's clips came from, so: a folder of that name in shotseek's data
        folder (e.g. data/shot_tests), else next to the newest registered folder,
        else your home folder."""
        own = config.DATA_DIR / name
        if own.is_dir():
            return own
        entries = list(library.load().values())
        for folder in reversed(entries):
            if folder.parent.is_dir():
                return folder.parent
        return Path.home()

    def add_named(self, name: str, folder: Path) -> bool:
        try:
            self.service.add_collection(name, folder)
        except library.LibraryError as exc:
            QMessageBox.warning(self, "Couldn't add the folder", str(exc))
            return False
        self.reload(select=name)
        self.changed.emit()
        return True

    def _remove_clicked(self) -> None:
        name = self.current()
        info = self._info(name)
        if info is not None and info.folder is None:
            self.purge_collection()
        else:
            self.remove_collection()

    def _info(self, name: str | None):
        return next((c for c in self.service.collections() if c.name == name), None)

    def purge_collection(self) -> None:
        """A collection with no registered folder: show what deleting it frees, then
        delete only if confirmed (clips are never touched; only shotseek's data)."""
        name = self.current()
        if not name or name == config.RAW_DIR.name:
            return

        def after_preview(dialog):
            if dialog.follow_up_clicked:
                self.run_job(f"Delete the index of '{name}'", purge_args(name, True))

        _, dialog = self.run_job(
            f"Delete the index of '{name}': what would go",
            purge_args(name, False),
            follow_up="Delete these files",
        )
        dialog.accepted.connect(lambda: after_preview(dialog))

    def remove_collection(self, ask: bool = True) -> None:
        name = self.current()
        if not name:
            return
        if (
            ask
            and QMessageBox.question(
                self,
                "Remove collection",
                f"Forget the collection '{name}'?\n\nYour clips and shotseek's cached data "
                "are not deleted; adding the folder again reuses them.",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        try:
            self.service.remove_collection(name)
        except library.LibraryError as exc:
            QMessageBox.warning(self, "Couldn't remove it", str(exc))
            return
        self.reload()
        self.changed.emit()

    # --- folder tree -----------------------------------------------------------------------

    def show_collection(self) -> None:
        name = self.current()
        info = self._info(name)
        registered = bool(info and info.folder is not None)
        builtin = name == config.RAW_DIR.name
        if builtin:
            self.remove_button.setText("Remove")
            self.remove_button.setEnabled(False)
            self.remove_button.setToolTip(
                "raw is shotseek's built-in collection, so it stays. "
                "Review and clean frees the space of clips you've deleted."
            )
        elif info is not None and not registered:
            self.remove_button.setText("Delete its index…")
            self.remove_button.setEnabled(True)
            self.remove_button.setToolTip(
                "Shows what would be deleted first. Only shotseek's own data goes; "
                "your clips are never touched."
            )
        else:
            self.remove_button.setText("Remove")
            self.remove_button.setEnabled(registered)
            self.remove_button.setToolTip(
                "Forget the name only: clips and cached data are kept"
            )
        # the built-in raw folder syncs without being registered, as in the CLI
        can_sync = registered or name == config.RAW_DIR.name
        self.sync_button.setEnabled(bool(name) and can_sync and not self._job_for(name))
        self.register_button.setVisible(bool(name) and not registered)
        for widget in (
            self.filter,
            self.leave_out,
            self.keep_again,
            self.tree,
            self.rules,
        ):
            widget.setEnabled(registered)
        self.models.setText(
            "\n".join(info.models)
            if info and info.models
            else "Not indexed yet: Sync now indexes it with the model below."
        )
        self.model_label.setText(
            "Add another model:"
            if info and info.models
            else "Model for the first index:"
        )
        self._model_changed()
        self.title.setText(
            f"Folders in '{name}'" if name else "Add a folder of clips to start"
        )
        self.tree.clear()
        self.rules.clear()
        if not name:
            return
        if not registered:
            self.tree_info = None
            self.summary.setText(
                f"'{name}' uses shotseek's built-in data/raw folder: Sync works, and "
                "registering a folder adds folder rules."
                if name == config.RAW_DIR.name
                else f"'{name}' was indexed without a registered folder, so its folders "
                "and rules can't be shown. Search still works. Register its folder to "
                "manage it here."
            )
            return
        self.summary.setText("Reading the folder…")
        job = self.workers.start(lambda token: self.service.folder_tree(name))
        job.done.connect(lambda tree, n=name: n == self.current() and self._fill(tree))
        job.failed.connect(lambda exc, tb: self.summary.setText(str(exc)))

    def _fill(self, tree) -> None:
        self.tree_info = tree
        self._updating = True
        self.tree.clear()
        items: dict[str, QTreeWidgetItem] = {}
        folders = sorted((set(tree.kept) | set(tree.excluded)) - {""})
        for folder in folders:
            parent_key = folder.rsplit("/", 1)[0] if "/" in folder else ""
            parent = items.get(parent_key)
            item = QTreeWidgetItem(parent) if parent else QTreeWidgetItem(self.tree)
            kept, out = tree.kept.get(folder, 0), tree.excluded.get(folder, 0)
            item.setText(0, folder.rsplit("/", 1)[-1])
            item.setData(0, FOLDER, folder)
            item.setText(1, str(kept))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            if kept and not out:
                state, note = Qt.CheckState.Checked, ""
            elif not kept:
                state = Qt.CheckState.Unchecked
                note = "left out" if folder in tree.own_rule else "left out by a rule"
            else:
                state, note = Qt.CheckState.PartiallyChecked, f"{out} left out inside"
            item.setCheckState(0, state)
            item.setText(2, note)
            items[folder] = item
        for folder, reason in tree.unreadable:
            item = QTreeWidgetItem(self.tree)
            item.setText(0, folder)
            item.setText(2, f"can't open: {reason}")
        self.tree.expandToDepth(1)
        self._updating = False
        self.summary.setText(
            f"Keeping {tree.total_kept} clips · leaving out {tree.total_excluded}"
            + (
                f" · {len(tree.unreadable)} folder(s) couldn't be opened"
                if tree.unreadable
                else ""
            )
        )
        notes = [*tree.problems]
        if tree.unreadable and tree.hint:
            notes.append(tree.hint)
        self.problems.setText("\n".join(notes))
        self.problems.setVisible(bool(notes))
        self._fill_rules(tree)
        self._filter_tree(self.filter.text())

    def _fill_rules(self, tree) -> None:
        self.rules.clear()
        rows = [("exclude", p, True) for p in tree.exclude] + [
            ("include", p, True) for p in tree.include
        ]
        rows += [(".shotseekignore", p, False) for p in tree.ignore_file]
        for kind, pattern, removable in rows:
            item = QListWidgetItem()
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(6, 0, 2, 0)
            text = QLabel(f"{kind}: {pattern}")
            text.setTextFormat(Qt.TextFormat.PlainText)
            line.addWidget(text, 1)
            if removable:
                drop = QToolButton()
                drop.setText("×")
                drop.setAutoRaise(True)
                drop.setToolTip("Remove this rule")
                drop.clicked.connect(
                    lambda _=False, k=kind, p=pattern: self._drop_rule(k, p)
                )
                line.addWidget(drop)
            else:
                line.addWidget(_muted("edit the file to change"))
            item.setSizeHint(row.sizeHint())
            self.rules.addItem(item)
            self.rules.setItemWidget(item, row)
        if not rows:
            self.rules.addItem("No rules: every video in the folder is kept.")

    def _ticked(self, item, column) -> None:
        if self._updating or column != 0:
            return
        folder = item.data(0, FOLDER)
        name = self.current()
        if not folder or not name or self.tree_info is None:
            return
        keep = item.checkState(0) != Qt.CheckState.Unchecked
        info = self.tree_info
        if keep and info.kept.get(folder, 0) == 0 and folder not in info.own_rule:
            QMessageBox.information(
                self,
                "Left out by a rule",
                f"'{folder}' is left out by a broader rule or your .shotseekignore. "
                "Remove that rule in the list below to keep it.",
            )
            self.show_collection()
            return
        try:
            self.service.set_folder_kept(name, folder, keep)
        except library.LibraryError as exc:
            QMessageBox.warning(self, "Couldn't change the rule", str(exc))
        self.show_collection()

    def _named(self, leave_out: bool) -> None:
        name, text = self.current(), self.filter.text().strip().strip("/")
        if not name or not text or "/" in text:
            QMessageBox.information(
                self, "Folder name", "Type one folder name in the box, e.g. proxies."
            )
            return
        try:
            self.service.leave_out_named(name, text, leave_out)
        except (library.LibraryError, scan.RuleError) as exc:
            QMessageBox.warning(self, "Couldn't change the rule", str(exc))
        self.show_collection()

    def _drop_rule(self, kind: str, pattern: str) -> None:
        name = self.current()
        if not name:
            return
        try:
            self.service.drop_rule(name, kind, pattern)
        except library.LibraryError as exc:
            QMessageBox.warning(self, "Couldn't remove the rule", str(exc))
        self.show_collection()

    def _filter_tree(self, text: str) -> None:
        text = text.strip().casefold()

        def visit(item) -> bool:
            # visit every child (no short-cut): each one's visibility must be set
            matches = [visit(item.child(i)) for i in range(item.childCount())]
            child_match = any(matches)
            match = not text or text in item.text(0).casefold() or child_match
            item.setHidden(not match)
            return match

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))

    # --- jobs ------------------------------------------------------------------------------

    def _job_for(self, name: str) -> CliJob | None:
        return self.runner.running_for(name)

    def run_job(self, title: str, args: list[str], follow_up=None, show=True):
        job, dialog = self.runner.run(title, args, follow_up, show)
        self.sync_button.setEnabled(False)
        return job, dialog

    def _job_done(self, job, code) -> None:
        self.reload()
        self.changed.emit()

    def _has_models(self) -> tuple[str, ...]:
        info = self._info(self.current())
        return tuple(info.models) if info else ()

    def _model_changed(self) -> None:
        name = self.current()
        variant = self.model_choice.currentData()
        has = self._has_models()
        status = (
            embed.weights_status(embed.split_variant(variant)[0]) if variant else None
        )
        self.add_model_button.setVisible(bool(has))
        self.add_model_button.setEnabled(
            bool(name and variant and variant not in has and not self._job_for(name))
        )
        if variant in has:
            self.model_note.setText("Already indexed with this one.")
        elif status is not None and status.path is None:
            self.model_note.setText(
                "Its weights file isn't on this computer, so it can't be used yet. "
                "Settings → Models shows how to get it or where to point shotseek."
            )
        else:
            self.model_note.setText("")

    def _weights_ready(self, variant: str) -> bool:
        """True if the model's weights are on disk; otherwise say how to get them."""
        status = embed.weights_status(embed.split_variant(variant)[0])
        if status.path is not None:
            return True
        QMessageBox.warning(self, "Model weights not found", status.problem)
        return False

    def sync(self) -> None:
        name = self.current()
        if not name or self._job_for(name):
            return
        variant = None if self._has_models() else self.model_choice.currentData()
        if variant and not self._weights_ready(variant):
            return
        self.run_job(f"Sync '{name}'", sync_args(name, variant=variant))

    def add_model(self) -> None:
        name = self.current()
        variant = self.model_choice.currentData()
        if not name or not variant or variant in self._has_models():
            return
        if self._job_for(name) or not self._weights_ready(variant):
            return
        self.run_job(f"Add {variant} to '{name}'", sync_args(name, variant=variant))

    def clean(self) -> None:
        def after_preview(dialog):
            if dialog.follow_up_clicked:
                self.run_job("Clean", clean_args(True))

        _, dialog = self.run_job(
            "Clean: what would be freed",
            clean_args(False),
            follow_up="Delete these files",
        )
        dialog.accepted.connect(lambda: after_preview(dialog))

    def _watch_toggled(self, on: bool) -> None:
        name = self.current()
        if on and name:
            job, _ = self.run_job(
                f"Watch '{name}'", sync_args(name, self.watch_every.value()), show=False
            )
            job.output.connect(
                lambda line: (
                    line.strip() and self.watch_status.setText(line.strip()[:200])
                )
            )
            job.finished.connect(
                lambda code: (
                    self.watch.setChecked(False),
                    self.watch_status.setText("Stopped watching."),
                )
            )
            self._watch_job = job
            self.watch_status.setText(f"Watching '{name}'…")
        elif not on and self._watch_job is not None:
            self._watch_job.cancel()
            self._watch_job = None

    def shutdown(self, timeout_ms: int = 10_000) -> bool:
        """Stop the jobs and the folder reader; True if everything stopped in time."""
        jobs_done = self.runner.shutdown(timeout_ms)
        return self.workers.shutdown(timeout_ms) and jobs_done
