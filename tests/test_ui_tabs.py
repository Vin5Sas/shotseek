"""Library, Browse and Captions tabs, and the job runner behind them.

Skipped without PySide6 (the 'ui' extra). Child processes get their own temporary
data folder, so nothing touches your real data.
"""

import csv
import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="the desktop app needs the 'ui' extra")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import build_library
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from shotseek import config, library
from shotseek.ui import jobs, qt_safety
from shotseek.ui.browse_tab import BrowseTab, csv_safe
from shotseek.ui.captions_tab import CaptionsTab, drop_args, export_args, import_args
from shotseek.ui.library_tab import LibraryTab, clean_args, suggested_name, sync_args
from shotseek.ui.prefs import Prefs
from shotseek.ui.service import Service, folder_rule, named_rule
from shotseek.ui.window import MainWindow
from shotseek.ui.workers import Workers


@pytest.fixture(scope="session")
def qapp():
    qt_safety.restrict_plugin_paths()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_safety.restrict_after_start(app)
    return app


def wait_for(condition, timeout=15.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def child_env(tmp_path, monkeypatch):
    """Child processes started by jobs use a temporary data folder."""
    monkeypatch.setenv("SHOTSEEK_ROOT", str(tmp_path / "child"))
    monkeypatch.setenv("SHOTSEEK_DATA", str(tmp_path / "child" / "data"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


# --- jobs ------------------------------------------------------------------------------------


def test_a_job_runs_the_real_cli_and_streams_its_output(qapp, child_env):
    job = jobs.CliJob(["sync", "--help"])
    seen = []
    job.output.connect(seen.append)
    job.start()
    assert wait_for(lambda: job.code is not None)
    assert job.code == 0 and any("--watch" in line for line in seen)


def test_job_output_is_plain_text_even_when_colour_is_forced(
    qapp, child_env, monkeypatch
):
    # GitHub Actions, FORCE_COLOR or PY_COLORS make the CLI library colour its output
    # even into a pipe; the log window must still get plain text
    for name in ("GITHUB_ACTIONS", "FORCE_COLOR", "PY_COLORS"):
        monkeypatch.setenv(name, "1")
    job = jobs.CliJob(["sync", "--help"])
    job.start()
    assert wait_for(lambda: job.code is not None)
    assert job.code == 0 and any("--watch" in line for line in job.lines)
    assert not any("\x1b" in line for line in job.lines)


def test_escape_sequences_are_stripped_from_lines():
    coloured = "\x1b[1;36m-\x1b[0m\x1b[1;36m-watch\x1b[0m"
    link = "\x1b]8;id=1;file:///x\x1b\\shown\x1b]8;;\x1b\\"
    assert jobs.plain(coloured) == "--watch"
    assert jobs.plain(link) == "shown"
    assert jobs.plain("plain [1;36m text") == "plain [1;36m text"  # no ESC: untouched


def test_arguments_reach_the_command_untouched(qapp, child_env, monkeypatch):
    monkeypatch.setattr(
        jobs, "LAUNCH", "import sys, json; print(json.dumps(sys.argv[1:]))"
    )
    odd = "it's a; rm -rf $HOME `x` folder"
    job = jobs.CliJob(["captions", "export", odd])
    job.start()
    assert wait_for(lambda: job.code is not None)
    assert job.lines[-1] == '["captions", "export", "it\'s a; rm -rf $HOME `x` folder"]'


def test_cancel_stops_a_running_job(qapp, child_env, monkeypatch):
    monkeypatch.setattr(
        jobs, "LAUNCH", "import time; print('ready', flush=True); time.sleep(60)"
    )
    job = jobs.CliJob([])
    job.start()
    assert wait_for(lambda: "ready" in job.lines)
    t0 = time.monotonic()
    job.cancel()
    assert wait_for(lambda: job.code is not None, timeout=10)
    assert job.cancelled and time.monotonic() - t0 < 8


def test_the_dialog_offers_the_follow_up_only_after_success(
    qapp, child_env, monkeypatch
):
    monkeypatch.setattr(jobs, "LAUNCH", "print('would free 41 MB')")
    job = jobs.CliJob([])
    dialog = jobs.JobDialog("Clean", job, follow_up="Delete these files")
    dialog.show()
    job.start()
    assert wait_for(lambda: job.code == 0)
    assert dialog.follow_button.isVisible() and dialog.close_button.isVisible()
    assert "would free 41 MB" in dialog.log.toPlainText()
    dialog.follow_button.click()
    assert dialog.follow_up_clicked
    dialog.deleteLater()


def test_runner_stops_everything_on_quit(qapp, child_env, monkeypatch):
    monkeypatch.setattr(jobs, "LAUNCH", "import time; time.sleep(60)")
    from PySide6.QtWidgets import QWidget

    holder = QWidget()
    runner = jobs.JobRunner(holder)
    job, _ = runner.run("long", ["x"], show=False)
    assert wait_for(lambda: job.running)
    assert runner.shutdown(10_000) and not job.running
    holder.deleteLater()


def test_quitting_ends_a_job_that_ignores_ctrl_c(qapp, child_env, monkeypatch):
    # stands in for a Ctrl+C that got lost: quitting must still end the job
    monkeypatch.setattr(jobs, "KILL_AFTER_MS", 500)
    monkeypatch.setattr(
        jobs,
        "LAUNCH",
        "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); "
        "print('ready', flush=True); time.sleep(60)",
    )
    from PySide6.QtWidgets import QWidget

    holder = QWidget()
    runner = jobs.JobRunner(holder)
    job, _ = runner.run("stubborn", ["x"], show=False)
    assert wait_for(lambda: "ready" in job.lines)
    t0 = time.monotonic()
    assert runner.shutdown(10_000) and not job.running
    assert time.monotonic() - t0 < 5
    holder.deleteLater()


# --- library: folders, rules, collections ----------------------------------------------------


@pytest.fixture
def clips(tmp_path):
    root = tmp_path / "show"
    for rel in (
        "SEQ010/sh010/plates/a.mov",
        "SEQ010/sh010/proxies/a_proxy.mov",
        "SEQ010/sh020/plates/b.mov",
        "SEQ020/sh010/proxies/c_proxy.mov",
        "refs/r.mp4",
    ):
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    return root


@pytest.fixture
def lib_tab(qapp, clips, monkeypatch):
    infos = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a[2]))
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: infos.append(a[2]))
    tab = LibraryTab(Service())
    tab.infos = infos
    tab.show()
    assert tab.add_named("show", clips)
    assert wait_for(lambda: tab.tree.topLevelItemCount() > 0)
    yield tab
    tab.hide()
    assert tab.shutdown(5000)
    tab.deleteLater()


def _item(tab, folder):
    def find(item):
        if item.data(0, Qt.ItemDataRole.UserRole + 1) == folder:
            return item
        for i in range(item.childCount()):
            if (hit := find(item.child(i))) is not None:
                return hit
        return None

    for i in range(tab.tree.topLevelItemCount()):
        if (hit := find(tab.tree.topLevelItem(i))) is not None:
            return hit
    raise AssertionError(folder)


def _refilled(tab):
    before = tab.tree_info
    assert wait_for(lambda: tab.tree_info is not before)


def test_the_tree_shows_folders_with_their_counts(lib_tab):
    tree = lib_tab.tree_info
    assert tree.total_kept == 5 and tree.kept["SEQ010"] == 3 and tree.kept["refs"] == 1
    assert _item(lib_tab, "SEQ010/sh010/proxies").checkState(0) == Qt.CheckState.Checked


def test_unticking_a_folder_writes_its_rule_and_ticking_removes_it(lib_tab):
    _item(lib_tab, "SEQ010/sh010/proxies").setCheckState(0, Qt.CheckState.Unchecked)
    _refilled(lib_tab)
    assert library.rules_for("show")[1] == ("SEQ010/sh010/proxies/",)
    assert lib_tab.tree_info.total_kept == 4
    item = _item(lib_tab, "SEQ010/sh010/proxies")
    assert item.checkState(0) == Qt.CheckState.Unchecked and item.text(2) == "left out"
    assert _item(lib_tab, "SEQ010").checkState(0) == Qt.CheckState.PartiallyChecked
    item.setCheckState(0, Qt.CheckState.Checked)
    _refilled(lib_tab)
    assert library.rules_for("show")[1] == ()
    assert lib_tab.tree_info.total_kept == 5


def test_a_top_level_folder_gets_an_anchored_rule(lib_tab):
    assert folder_rule("refs") == "refs/**" and folder_rule("a/b") == "a/b/"
    _item(lib_tab, "refs").setCheckState(0, Qt.CheckState.Unchecked)
    _refilled(lib_tab)
    assert library.rules_for("show")[1] == ("refs/**",)
    assert lib_tab.tree_info.kept.get("SEQ010") == 3  # nothing else affected


def test_leave_out_every_folder_with_a_name_then_keep_them(lib_tab):
    lib_tab.filter.setText("proxies")
    lib_tab._named(True)
    _refilled(lib_tab)
    assert library.rules_for("show")[1] == (named_rule("proxies"),) == ("**/proxies/",)
    assert lib_tab.tree_info.total_kept == 3
    # ticking one of them can't override the broader rule: it says so instead
    _item(lib_tab, "SEQ020/sh010/proxies").setCheckState(0, Qt.CheckState.Checked)
    assert any("broader rule" in m for m in lib_tab.infos)
    lib_tab._named(False)
    _refilled(lib_tab)
    assert library.rules_for("show")[1] == ()


def test_the_filter_hides_folders_that_do_not_match(lib_tab):
    lib_tab.filter.setText("plates")
    assert not _item(lib_tab, "SEQ010/sh010/plates").isHidden()
    assert _item(lib_tab, "refs").isHidden()
    assert not _item(lib_tab, "SEQ010").isHidden()  # parents of matches stay visible


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions"
)
def test_unreadable_folders_are_listed_with_a_hint(lib_tab, clips):
    locked = clips / "SEQ030"
    locked.mkdir()
    locked.chmod(0)
    try:
        lib_tab.show_collection()
        _refilled(lib_tab)
        assert lib_tab.tree_info.unreadable and lib_tab.problems.isVisible()
    finally:
        locked.chmod(0o755)


def test_removing_a_collection_keeps_the_clips(lib_tab, clips):
    lib_tab.remove_collection(ask=False)
    assert "show" not in library.load()
    assert (clips / "refs" / "r.mp4").is_file()


def test_job_arguments():
    assert sync_args("raw") == ["sync", "--collection", "raw"]
    assert sync_args("raw", 60) == ["sync", "--collection", "raw", "--watch", "60"]
    assert clean_args(False) == ["clean"] and clean_args(True) == ["clean", "--yes"]
    assert suggested_name(config.ROOT / "My Show (2026)") == "my_show_2026"
    folder = config.ROOT / "out dir"
    assert export_args("raw", folder) == [
        "captions",
        "export",
        str(folder),
        "--collection",
        "raw",
    ]
    assert export_args("raw", folder, True, "qwen")[-3:] == [
        "--missing-only",
        "--name",
        "qwen",
    ]
    assert import_args("raw", folder, "qwen", "4b", check_only=True) == [
        "captions",
        "import",
        str(folder),
        "--name",
        "qwen",
        "--collection",
        "raw",
        "--note",
        "4b",
        "--dry-run",
    ]
    assert drop_args("raw", "qwen") == [
        "captions",
        "drop",
        "qwen",
        "--collection",
        "raw",
        "--yes",
    ]


# --- browse ----------------------------------------------------------------------------------


@pytest.fixture
def browse(qapp, tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    tab = BrowseTab(Service(), 16 * 1024 * 1024)
    tab.show()
    assert wait_for(lambda: tab.model.rowCount() > 0)
    yield tab
    tab.hide()
    assert tab.shutdown(5000)
    tab.deleteLater()


def test_browse_lists_every_shot_with_both_tag_sources(browse):
    assert browse.collection.currentText() == "raw"
    assert browse.model.rowCount() == 6  # beach 1, forest 2, snow 1, city 2
    forest = next(r for r in browse.model.rows if r.clip_path == "forest.mp4")
    assert forest.caption == "Tall trees in a dark forest."
    assert "tree" in forest.caption_tags.get("content", ())
    assert forest.clip_tags  # CLIP tags shown alongside


def test_browse_filters_by_word_and_by_tag(browse):
    browse.filter.setText("tag:night")
    shown = browse.shown_rows()
    assert shown and all(
        "night"
        in {x for g in (r.caption_tags, r.clip_tags) for v in g.values() for x in v}
        for r in shown
    )
    browse.filter.setText("snow")
    assert {r.clip_path for r in browse.shown_rows()} >= {"snow.mp4"}
    browse.filter.setText("")
    assert len(browse.shown_rows()) == 6


def test_browse_marks_disagreements(browse):
    differing = [r for r in browse.model.rows if r.disagreements()]
    for r in differing:
        for g in r.disagreements():
            assert set(r.caption_tags[g]) != set(r.clip_tags[g])
    assert "where the tag sources disagree" in browse.count.text()


def test_csv_export_writes_what_is_shown_and_defuses_formulas(browse, tmp_path):
    # "forest" alone would also match the snow clip's caption
    browse.filter.setText("forest.mp4")
    path = browse.export_csv(tmp_path)
    assert path.parent == tmp_path and path.name.startswith("raw_shots_filtered_")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) - 1 == len(browse.shown_rows()) > 0
    assert rows[0][:2] == ["clip", "shot"] and all(
        r[0] == "forest.mp4" for r in rows[1:]
    )
    assert (
        csv_safe("=HYPERLINK(1)") == "'=HYPERLINK(1)" and csv_safe("beach") == "beach"
    )
    assert "Saved" in browse.saved.text() and browse.saved.isVisibleTo(browse)
    assert oct(path.stat().st_mode & 0o777) == oct(0o644) or os.name == "nt"


def test_a_second_export_never_overwrites_the_first(browse, tmp_path):
    first = browse.export_csv(tmp_path)
    second = browse.export_csv(tmp_path)
    assert first != second and first.is_file() and second.is_file()
    assert second.stem.endswith("-2")
    assert [
        p for p in tmp_path.iterdir() if p.name.startswith(".")
    ] == []  # no tmp left


def test_a_failed_export_says_where_and_writes_nothing(browse, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    assert browse.export_csv(tmp_path / "missing folder") is None
    assert warnings and "missing folder" in warnings[0]


def test_disagree_column_explains_itself(browse):
    from PySide6.QtCore import Qt as _Qt

    col = [
        browse.model.headerData(i, _Qt.Orientation.Horizontal)
        for i in range(browse.model.columnCount())
    ]
    i = col.index("Disagree on")
    tip = browse.model.headerData(
        i, _Qt.Orientation.Horizontal, _Qt.ItemDataRole.ToolTipRole
    )
    assert "differ" in tip


# --- captions --------------------------------------------------------------------------------


def test_captions_tab_lists_sets_and_runs_the_cli(qapp, tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    tab = CaptionsTab(Service())
    assert tab.sets.rowCount() == 1 and tab.sets.item(0, 0).text() == "qwen"
    started = []
    monkeypatch.setattr(
        tab.runner, "run", lambda title, args, *a, **k: started.append(args)
    )
    tab.export_folder.setText(str(tmp_path / "jobs out"))
    tab.export()
    tab.results_file.setText(str(tmp_path / "results.jsonl"))
    tab.set_name.setText("qwen2")
    tab.import_results(check_only=True)
    tab.sets.selectRow(0)
    tab.drop(ask=False)
    assert started == [
        ["captions", "export", str(tmp_path / "jobs out"), "--collection", "raw"],
        [
            "captions",
            "import",
            str(tmp_path / "results.jsonl"),
            "--name",
            "qwen2",
            "--collection",
            "raw",
            "--dry-run",
        ],
        ["captions", "drop", "qwen", "--collection", "raw", "--yes"],
    ]
    tab.deleteLater()


# --- the window ties them together ------------------------------------------------------------


def test_browse_double_click_finds_similar_on_the_search_tab(
    qapp, tmp_path, monkeypatch
):
    build_library(tmp_path, monkeypatch)
    window = MainWindow(Service(), Prefs(collections=["raw"]), Workers())
    window.show()
    assert wait_for(lambda: window.browse.model.rowCount() > 0)
    window.browse._open(window.browse.proxy.index(0, 1))
    assert window.tabs.currentIndex() == 0
    search = window.search
    assert wait_for(lambda: search._job is None and search.last_outcome is not None)
    assert search.last_request.likes and search.model.hits()
    window.close()
    assert window.shutdown(5000)
    window.deleteLater()


class _Dialog:
    class accepted:
        @staticmethod
        def connect(_slot):
            pass


def test_collections_indexed_without_a_folder_are_listed_and_can_be_registered(
    qapp, tmp_path, monkeypatch
):
    build_library(tmp_path, monkeypatch)  # indexes raw and stock, registers neither
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    tab = LibraryTab(Service())
    tab.show()
    names = [
        tab.collections.item(i).data(Qt.ItemDataRole.UserRole + 1)
        for i in range(tab.collections.count())
    ]
    assert names == ["raw", "stock"]
    assert "no folder registered" in tab.collections.item(1).text()
    tab.collections.setCurrentRow(1)
    assert tab.register_button.isVisible() and not tab.sync_button.isEnabled()
    assert "without a registered" in tab.summary.text()
    # nothing to forget, so Remove becomes "delete its index" (with a preview first)
    assert tab.remove_button.text() == "Delete its index…"
    assert tab.remove_button.isEnabled()
    started = []

    def fake_run(title, args, *a, **k):
        started.append(args)
        return None, _Dialog()

    monkeypatch.setattr(tab, "run_job", fake_run)
    tab.remove_button.click()
    assert started == [["clean", "--purge", "stock"]]  # a preview: no --yes
    tab.collections.setCurrentRow(0)  # the built-in raw folder syncs like in the CLI
    assert tab.sync_button.isEnabled()
    assert (
        not tab.remove_button.isEnabled()
    )  # raw is built in: cleanable, not removable
    folder = tmp_path / "stock_clips"
    folder.mkdir()
    tab.collections.setCurrentRow(1)
    assert tab.add_named("stock", folder)
    assert library.load()["stock"] == folder.resolve()
    assert not tab.register_button.isVisible() and tab.remove_button.isEnabled()
    assert tab.shutdown(5000)
    tab.deleteLater()


def test_the_register_picker_opens_somewhere_useful(qapp, tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    tab = LibraryTab(Service())
    (config.DATA_DIR / "stock").mkdir(parents=True, exist_ok=True)
    assert tab.register_start("stock") == config.DATA_DIR / "stock"
    assert tab.register_start("elsewhere") == Path.home()  # nothing registered yet
    clips = tmp_path / "Footage" / "show"
    clips.mkdir(parents=True)
    library.add("show", clips)
    assert tab.register_start("elsewhere") == clips.resolve().parent
    tab.deleteLater()


def test_the_selected_collection_is_highlighted():
    from shotseek.ui import theme

    for mode in ("dark", "light"):
        assert "QListWidget#collections::item:selected" in theme.stylesheet(mode)


def test_pressing_export_csv_asks_for_a_folder_and_saves_there(
    browse, tmp_path, monkeypatch
):
    # the real button, not the method: a button sends checked=False along
    asked = []

    def pick(*a, **k):
        asked.append(a)
        return str(tmp_path)

    monkeypatch.setattr("shotseek.ui.browse_tab.QFileDialog.getExistingDirectory", pick)
    browse.export_button.click()
    assert asked and len(list(tmp_path.glob("raw_shots_*.csv"))) == 1


def test_pressing_drop_always_asks_first(qapp, tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    asked, started = [], []
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *a, **k: asked.append(a) or QMessageBox.StandardButton.No,
    )
    tab = CaptionsTab(Service())
    monkeypatch.setattr(tab.runner, "run", lambda *a, **k: started.append(a))
    tab.sets.selectRow(0)
    tab.drop_button.click()
    assert asked and started == []  # asked, and "No" dropped nothing
    tab.deleteLater()


# --- choosing models -------------------------------------------------------------------------


def _weights(found: bool):
    from shotseek import embed

    return lambda name: embed.WeightsStatus(
        Path("/m.safetensors") if found else None,
        "Hugging Face cache" if found else "",
        "" if found else "no local weights for x.\n    hf download x",
    )


def test_a_new_collection_is_first_indexed_with_the_chosen_model(lib_tab, monkeypatch):
    from shotseek import embed

    monkeypatch.setattr(embed, "weights_status", _weights(True))
    started = []
    monkeypatch.setattr(
        lib_tab, "run_job", lambda t, args, *a, **k: started.append(args)
    )
    lib_tab.model_choice.setCurrentIndex(
        lib_tab.model_choice.findData(embed.variant_name("clip-l14", "center"))
    )
    assert "first index" in lib_tab.model_label.text()
    assert not lib_tab.add_model_button.isVisible()
    lib_tab.sync_button.click()
    assert started == [
        ["sync", "--collection", "show", "--model", "clip-l14", "--crop", "center"]
    ]


def test_an_indexed_collection_can_add_a_model(qapp, tmp_path, monkeypatch):
    from shotseek import embed

    build_library(tmp_path, monkeypatch)
    monkeypatch.setattr(embed, "weights_status", _weights(True))
    folder = tmp_path / "raw_clips"
    folder.mkdir()
    library.add("raw", folder)
    tab = LibraryTab(Service())
    tab.show()
    started = []
    monkeypatch.setattr(tab, "run_job", lambda t, args, *a, **k: started.append(args))
    has = tab._has_models()
    assert has and "Add another model" in tab.model_label.text()
    tab.model_choice.setCurrentIndex(tab.model_choice.findData(has[0]))
    assert not tab.add_model_button.isEnabled()  # already there
    tab.model_choice.setCurrentIndex(
        tab.model_choice.findData(embed.variant_name("clip-l14", "multicrop"))
    )
    assert tab.add_model_button.isEnabled()
    tab.add_model_button.click()
    tab.sync_button.click()  # a plain sync of an indexed collection: no --model
    assert started == [
        ["sync", "--collection", "raw", "--model", "clip-l14", "--crop", "multicrop"],
        ["sync", "--collection", "raw"],
    ]
    assert tab.shutdown(5000)
    tab.deleteLater()


def test_missing_weights_explain_instead_of_starting(lib_tab, monkeypatch):
    from shotseek import embed

    monkeypatch.setattr(embed, "weights_status", _weights(False))
    shown, started = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    monkeypatch.setattr(lib_tab, "run_job", lambda *a, **k: started.append(a))
    lib_tab._model_changed()
    assert "isn't on this computer" in lib_tab.model_note.text()
    lib_tab.sync_button.click()
    assert started == [] and "hf download" in shown[-1]


def test_choosing_a_results_file_selects_the_collection_it_came_from(
    qapp, tmp_path, monkeypatch
):
    import json as _json

    build_library(tmp_path, monkeypatch)
    tab = CaptionsTab(Service())
    tab.collection.setCurrentText("stock")
    folder = tmp_path / "export"
    folder.mkdir()
    (folder / "export.json").write_text(_json.dumps({"collection": "raw"}))
    tab.use_results(folder / "results.jsonl")
    assert (
        tab.collection.currentText() == "raw"
        and "Switched to 'raw'" in tab.source_note.text()
    )
    (folder / "export.json").write_text(_json.dumps({"collection": "gone"}))
    tab.use_results(folder / "results.jsonl")
    assert (
        tab.collection.currentText() == "raw"
        and "isn't one of" in tab.source_note.text()
    )
    (folder / "export.json").unlink()  # older exports have none: nothing changes
    tab.use_results(folder / "results.jsonl")
    assert tab.source_note.text() == ""
    tab.deleteLater()


# --- step 8 follow-ups -----------------------------------------------------------------------


def test_pad_is_not_offered_in_the_app():
    from shotseek.ui.library_tab import model_choices
    from shotseek.ui.settings_tab import CHOICES

    assert not any(v.endswith("+pad") for _, v in model_choices())
    assert "pad" not in CHOICES["search.crop"]


def test_clear_all_inputs_empties_the_captions_fields(qapp, tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    tab = CaptionsTab(Service())
    tab.export_folder.setText("/a")
    tab.results_file.setText("/b.jsonl")
    tab.set_name.setText("q")
    tab.note.setText("n")
    tab.missing_only.setChecked(True)
    tab.collection.setCurrentText("stock")
    tab.clear_button.click()
    fields = (tab.export_folder, tab.results_file, tab.set_name, tab.note)
    assert all(f.text() == "" for f in fields) and not tab.missing_only.isChecked()
    assert tab.collection.currentText() == "stock"  # the collection stays
    tab.deleteLater()
