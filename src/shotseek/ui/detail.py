"""The detail pane: the selected shot's keyframes, its place in the clip, tags,
caption, and actions (Show in Finder, Open in player, Copy path,
Find similar). In Dev mode it also offers 👍/👎: is this a right answer for the words
searched? (The Bench re-asks those searches later.)
"""

import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QGridLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from shotseek.ui import player, searchtext
from shotseek.ui.widgets import Chip, FlowLayout, TimelineStrip

BIG = QSize(480, 270)
SMALL = QSize(96, 54)


def _label(text: str = "", muted: bool = False, wrap: bool = True) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)  # file names and captions are data
    label.setWordWrap(wrap)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    if muted:
        label.setProperty("muted", True)
    return label


def reveal(path: Path) -> None:
    """Show the file selected in Finder / Explorer (Linux: open its folder)."""
    command = searchtext.reveal_command(path)
    if command:
        subprocess.Popen(command)
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))


class DetailPane(QScrollArea):
    """Shows one shot; empty until a result is selected."""

    find_similar = Signal(object)  # the Hit
    more_clicked = Signal()  # "All N matching shots" pressed
    judged = Signal(object, str)  # the Hit, "up", "down" or "clear"

    def __init__(self, thumbs, parent=None):
        super().__init__(parent)
        self.thumbs = thumbs
        self.hit = None
        self.player_choice = lambda: player.AUTO  # the search tab hands in the pref
        self.info = None
        self._frame = 0
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        # never scroll sideways: the image rescales, long names shorten, chips wrap
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._pixmap: QPixmap | None = None
        body = QWidget()
        body.setObjectName("detail")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumHeight(140)
        # Ignored: the image follows the pane's width instead of forcing it wider
        self.image.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.image.setProperty("frame", True)
        self.strip_box = QWidget()
        self.strip = FlowLayout(self.strip_box, spacing=5)
        self.title = ElidedLabel()
        self.title.setProperty("title", True)
        self.subtitle = _label(muted=True)
        self.timeline = TimelineStrip()
        self.times = _label(wrap=False)
        self.times.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.times.setProperty("muted", True)
        self.tags_box = QWidget()
        self.tags = FlowLayout(self.tags_box)
        self.tag_source = _label(muted=True)
        self.caption = _label()
        self.also = _label(muted=True)
        self.missing = _label()
        self.missing.setProperty("warning", True)

        self.reveal_button = QPushButton(reveal_label())
        self.reveal_button.setToolTip("Show this clip's file in your file browser")
        self.open_button = QPushButton("Open in player")
        self.open_button.setToolTip(
            "Open the clip in your default video player (double-click a result does the same)"
        )
        self.copy_button = QPushButton("Copy path")
        self.copy_button.setToolTip(
            "Copy the clip's full path. Right-click a result for path + timecode."
        )
        self.similar_button = QPushButton("Find similar")
        self.similar_button.setToolTip("Search for shots that look like this one")
        self.more_button = QPushButton()
        self.more_button.setToolTip(
            "One result per clip shows this clip's best shot; this opens a strip with "
            "all its matching shots and their scores"
        )
        self.more_button.clicked.connect(lambda: self.more_clicked.emit())
        self.more_button.hide()
        self.reveal_button.clicked.connect(self._reveal)
        self.open_button.clicked.connect(self._open)
        self.copy_button.clicked.connect(self._copy)
        self.similar_button.clicked.connect(
            lambda: self.hit and self.find_similar.emit(self.hit)
        )
        # Dev mode: judge the result for the words searched
        self.judge_box = QWidget()
        judge = QGridLayout(self.judge_box)
        judge.setContentsMargins(0, 4, 0, 0)
        judge.setSpacing(8)
        self.judge_note = _label(muted=True)
        self.up_button = QPushButton("👍 Right answer")
        self.up_button.setCheckable(True)
        self.up_button.setToolTip(
            "This clip is a right answer for the words you searched. Saved for the "
            "Bench (click again to take it back)."
        )
        self.down_button = QPushButton("👎 Wrong answer")
        self.down_button.setCheckable(True)
        self.down_button.setToolTip(
            "This clip should not be among the results for these words. Saved for "
            "the Bench (click again to take it back)."
        )
        self.up_button.clicked.connect(self._judge_up)
        self.down_button.clicked.connect(self._judge_down)
        judge.addWidget(self.judge_note, 0, 0, 1, 2)
        judge.addWidget(self.up_button, 1, 0)
        judge.addWidget(self.down_button, 1, 1)
        self.judge_box.hide()

        buttons = QGridLayout()
        buttons.setSpacing(8)
        for i, b in enumerate(
            (
                self.reveal_button,
                self.open_button,
                self.copy_button,
                self.similar_button,
            )
        ):
            buttons.addWidget(b, i // 2, i % 2)

        self.empty = _label("Select a result to see its shot here.", muted=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty)
        self.parts = QWidget()
        inner = QVBoxLayout(self.parts)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(10)
        inner.addWidget(self.image)
        inner.addWidget(self.strip_box)
        for w in (self.title, self.subtitle):
            inner.addWidget(w)
        heading = _label("CLIP TIMELINE", muted=True)
        heading.setProperty("heading", True)
        inner.addWidget(heading)
        inner.addWidget(self.timeline)
        inner.addWidget(self.times)
        inner.addWidget(self.tags_box)
        inner.addWidget(self.tag_source)
        inner.addWidget(self.caption)
        inner.addWidget(self.also)
        inner.addWidget(self.missing)
        inner.addLayout(buttons)
        inner.addWidget(self.more_button)
        inner.addWidget(self.judge_box)
        layout.addWidget(self.parts)
        layout.addStretch(1)
        self.parts.hide()
        self.setWidget(body)
        thumbs.loaded.connect(self._image_ready)

    # --- showing a shot ------------------------------------------------------------------

    def clear(self) -> None:
        self.hit = self.info = None
        self.parts.hide()
        self.empty.show()

    def show_shot(self, hit, info) -> None:
        """Fill the pane for a hit; info is the service's ShotInfo (None: shot gone)."""
        self.hit, self.info, self._frame = hit, info, 0
        self.empty.hide()
        self.parts.show()
        self.title.setText(Path(hit.clip_path).name)
        if info is None:
            self.subtitle.setText(
                f"{hit.collection} · shot {hit.shot_index} (no longer indexed)"
            )
            for w in (
                self.timeline,
                self.times,
                self.tags_box,
                self.tag_source,
                self.caption,
            ):
                w.hide()
        else:
            dims = (
                f" · {info.width}×{info.height}" if info.width and info.height else ""
            )
            fps = f" · {info.fps:g} fps" if info.fps else ""
            self.subtitle.setText(
                f"{hit.collection} · shot {hit.shot_index} of {info.shot_count}{dims}{fps}"
            )
            self.timeline.set_shots(info.shots, hit.shot_index)
            self.times.setText(f"{info.start_tc}  –  {info.end_tc}")
            self.tags.clear()
            for _, label in info.tags:
                chip = Chip(label, "tag")
                chip.setCheckable(False)
                self.tags.addWidget(chip)
            self.tag_source.setText(f"Tags from {info.tag_source}" if info.tags else "")
            self.caption.setText(f"“{info.caption}”" if info.caption else "")
            for w in (self.timeline, self.times, self.tags_box):
                w.show()
            self.tag_source.setVisible(bool(info.tags))
            self.caption.setVisible(bool(info.caption))
        also = info.also_at if info else hit.also_at
        self.also.setText("Also at: " + ", ".join(also) if also else "")
        self.also.setVisible(bool(also))
        found = hit.file is not None and hit.file.is_file()
        self.missing.setText(
            ""
            if found
            else (
                "This collection isn't registered here, so the clip's folder is unknown."
                if hit.file is None
                else "The clip isn't on disk right now (drive not connected?)."
            )
        )
        self.missing.setVisible(not found)
        self.reveal_button.setEnabled(found)
        self.open_button.setEnabled(found)
        self._fill_strip()
        self._show_frame()

    # --- judging (Dev mode) ------------------------------------------------------------------

    def show_judging(
        self, visible: bool, query: str = "", verdict: str | None = None, why: str = ""
    ) -> None:
        """Offer 👍/👎 for the shown result. query: the words searched (empty: judging
        isn't possible for this search, and why says so)."""
        self.judge_box.setVisible(visible)
        if not visible:
            return
        can = bool(query)
        self.up_button.setEnabled(can)
        self.down_button.setEnabled(can)
        self.up_button.setChecked(can and verdict == "up")
        self.down_button.setChecked(can and verdict == "down")
        shown = query if len(query) <= 60 else query[:57] + "…"
        self.judge_note.setText(
            f"For “{shown}”, is this clip a right answer?" if can else why
        )

    def _judge_up(self) -> None:
        self._judge("up", self.up_button)

    def _judge_down(self) -> None:
        self._judge("down", self.down_button)

    def _judge(self, verdict: str, button: QPushButton) -> None:
        if self.hit is None:
            return
        other = self.down_button if button is self.up_button else self.up_button
        if button.isChecked():
            other.setChecked(False)
            self.judged.emit(self.hit, verdict)
        else:  # clicked again: take it back
            self.judged.emit(self.hit, "clear")

    def _frames(self) -> tuple[tuple[Path, Path], ...]:
        if self.info and self.info.keyframes:
            return tuple(zip(self.info.keyframes, self.info.thumbs, strict=False))
        return ((self.hit.keyframe, self.hit.thumb),) if self.hit else ()

    def _fill_strip(self) -> None:
        self.strip.clear()
        frames = self._frames()
        self.strip_box.setVisible(len(frames) >= 2)
        if len(frames) < 2:
            return
        for i, (_, thumb) in enumerate(frames[:8]):
            button = QPushButton()
            button.setProperty("thumb", True)
            button.setCheckable(True)
            button.setChecked(i == self._frame)
            button.setFixedSize(SMALL + QSize(4, 4))
            button.setIconSize(SMALL)
            button.setToolTip(f"Keyframe {i + 1}")
            button.clicked.connect(lambda _=False, i=i: self._pick(i))
            button.setProperty("path", str(thumb))
            self.strip.addWidget(button)
        self._paint_strip()

    def _strip_buttons(self) -> list[QPushButton]:
        return [
            self.strip.itemAt(i).widget()
            for i in range(self.strip.count())
            if isinstance(self.strip.itemAt(i).widget(), QPushButton)
        ]

    def _paint_strip(self) -> None:
        for i, w in enumerate(self._strip_buttons()):
            image = self.thumbs.get(Path(w.property("path")), SMALL)
            if image is not None:
                w.setIcon(QPixmap.fromImage(image))
            w.setChecked(i == self._frame)

    def _pick(self, i: int) -> None:
        self._frame = i
        self._paint_strip()
        self._show_frame()

    def _show_frame(self) -> None:
        frames = self._frames()
        if not frames:
            self.image.clear()
            return
        path = frames[min(self._frame, len(frames) - 1)][0]
        image = self.thumbs.get(path, BIG)
        if image is not None:
            self._pixmap = QPixmap.fromImage(image)
            self._fit_image()
        elif self.thumbs.failed(path, BIG):
            self._pixmap = None
            self.image.setText("no preview")

    def _fit_image(self) -> None:
        """Scale the shown keyframe to the pane's current width."""
        if self._pixmap is None:
            return
        width = max(self.viewport().width() - 28, 80)  # minus the side margins
        self.image.setPixmap(
            self._pixmap.scaledToWidth(
                min(width, self._pixmap.width()),
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_image()

    def _image_ready(self, _path: str) -> None:
        if self.hit is not None:
            self._show_frame()
            self._paint_strip()

    # --- actions -------------------------------------------------------------------------

    def set_more(self, shots: int) -> None:
        """Offer the strip of this clip's matching shots, if it has more than one."""
        self.more_button.setText(f"All {shots} matching shots of this clip ▸")
        self.more_button.setVisible(shots > 1)

    def _reveal(self) -> None:
        if self.hit and self.hit.file and self.hit.file.is_file():
            reveal(self.hit.file)

    def _open(self) -> None:
        if self.hit is not None:
            open_hit(self.hit, self.player_choice())

    def _copy(self) -> None:
        if self.hit:
            QGuiApplication.clipboard().setText(searchtext.path_text(self.hit))


def open_hit(hit, choice: str = player.AUTO) -> str | None:
    """Open a result's clip at its shot's start (where the player allows it)."""
    if hit.file is None or not hit.file.is_file():
        return None
    return player.open_clip(hit.file, hit.start_s, choice)


def reveal_label() -> str:
    """The button's name in each system's own words."""
    if sys.platform == "darwin":
        return "Show in Finder"
    if sys.platform.startswith("win"):
        return "Show in Explorer"
    return "Show in folder"


class ElidedLabel(QLabel):
    """One line that shortens with '…' when narrow; the full text is in the tooltip."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full = text
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        width = max(self.width(), 40)
        shown = self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideMiddle, width
        )
        super().setText(shown)
