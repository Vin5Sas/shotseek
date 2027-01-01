"""Dev mode: the Bench tab, 👍/👎 on search results, and their preferences.

Skipped without PySide6 (the 'ui' extra). Everything runs in throwaway folders.
"""

import json
import os
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6", reason="the desktop app needs the 'ui' extra")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import build_library
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtWidgets import QApplication

from shotseek import testbench
from shotseek.searching import SearchRequest
from shotseek.ui import prefs as prefs_mod
from shotseek.ui import qt_safety
from shotseek.ui.bench_tab import AUTO, BenchTab, overall, run_args
from shotseek.ui.prefs import Prefs
from shotseek.ui.service import Service
from shotseek.ui.window import MainWindow
from shotseek.ui.workers import Workers


@pytest.fixture(scope="session")
def qapp():
    qt_safety.restrict_plugin_paths()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_safety.restrict_after_start(app)
    return app


@pytest.fixture
def library(tmp_path, monkeypatch):
    return build_library(tmp_path, monkeypatch)


def _close(window):
    window.close()
    assert window.shutdown(5000)
    window.workers.shutdown()
    window.deleteLater()
    QCoreApplication.processEvents()


def test_run_args_pass_only_what_was_chosen():
    assert run_args(["raw"], None) == [
        "bench",
        "run",
        "--collection",
        "raw",
        "--images",
        "40",
    ]
    args = run_args(
        ["raw", "stock"],
        "clip-l14+multicrop",
        descriptions=" /d/desc.jsonl ",
        titles="",
        manifest="/m.csv",
        images=0,
        use_judgments=False,
        note="  try  ",
    )
    assert args == [
        "bench",
        "run",
        "--collection",
        "raw",
        "--collection",
        "stock",
        "--model",
        "clip-l14",
        "--crop",
        "multicrop",
        "--descriptions",
        "/d/desc.jsonl",
        "--manifest",
        "/m.csv",
        "--images",
        "0",
        "--no-judgments",
        "--note",
        "try",
    ]
    assert run_args(["raw"], "clip-b32")[4:8] == [
        "--model",
        "clip-b32",
        "--crop",
        "center",
    ]


def test_overall_weights_sources_by_their_question_count():
    record = {
        "sources": [
            {"questions": 30, "recall": {"1": 1.0, "5": 1.0}},
            {"questions": 10, "recall": {"1": 0.0, "5": 0.5}},
        ]
    }
    assert overall(record) == (40, 0.75, 0.875)
    assert overall({"sources": []}) == (0, None, None)


def test_bench_tab_is_hidden_until_dev_mode(qapp, library):
    prefs = Prefs(collections=["raw"])
    window = MainWindow(Service(), prefs, Workers())
    try:
        bench = window.bench_index
        assert not window.tabs.is_tab_visible(bench)
        window.go_to_tab(bench)  # Ctrl+5 does nothing while hidden
        assert window.tabs.currentIndex() != bench
        window.set_dev_mode(True)
        assert prefs.dev_mode and window.tabs.is_tab_visible(bench)
        assert window.settings.dev_mode.isChecked()
        window.go_to_tab(bench)
        assert window.tabs.currentIndex() == bench
        window.settings.dev_mode.setChecked(False)  # the Settings switch
        assert not prefs.dev_mode
        assert not window.tabs.is_tab_visible(bench)
        assert window.tabs.currentIndex() == 0  # moved off the hidden tab
    finally:
        _close(window)


def test_a_remembered_bench_tab_opens_search_without_dev_mode(qapp, library):
    window = MainWindow(Service(), Prefs(tab=4, dev_mode=False), Workers())
    try:
        window.restore_layout()
        assert window.tabs.currentIndex() == 0
    finally:
        _close(window)


def test_judging_needs_plain_words_and_saves_verdicts(qapp, library):
    window = MainWindow(Service(), Prefs(collections=["raw"], dev_mode=True), Workers())
    search = window.search
    hit = SimpleNamespace(collection="raw", clip_id="beach", clip_path="beach.mp4")
    try:
        assert search.judge_query()[0] == ""
        search.last_request = SearchRequest(["raw"], text="beach", exclude=["snow"])
        text, why = search.judge_query()
        assert text == "" and "words only" in why
        search.last_request = SearchRequest(["raw"], text="  sunny   beach ")
        assert search.judge_query() == ("sunny beach", "")
        messages = []
        search.status.connect(messages.append)
        search._judged(hit, "up")
        assert testbench.load_judgments() == {("sunny beach", "raw", "beach"): "up"}
        assert "👍" in messages[-1]
        search._judged(hit, "down")
        assert testbench.load_judgments() == {("sunny beach", "raw", "beach"): "down"}
        search._judged(hit, "clear")
        assert testbench.load_judgments() == {}
        # nothing is saved for a search that can't be judged
        search.last_request = SearchRequest(["raw"], text="", likes=["beach.mp4"])
        search._judged(hit, "up")
        assert testbench.load_judgments() == {}
    finally:
        _close(window)


def test_detail_pane_judge_buttons(qapp, library):
    window = MainWindow(Service(), Prefs(collections=["raw"]), Workers())
    detail = window.search.detail
    got = []
    detail.judged.connect(lambda hit, verdict: got.append(verdict))
    try:
        detail.hit = SimpleNamespace(collection="raw", clip_id="beach")
        detail.show_judging(False)
        assert detail.judge_box.isHidden()
        detail.show_judging(True, "", None, "Search with words to judge the results.")
        assert not detail.up_button.isEnabled()
        assert "Search with words" in detail.judge_note.text()
        detail.show_judging(True, "beach", "down")
        assert detail.down_button.isChecked() and not detail.up_button.isChecked()
        detail.up_button.click()  # 👍 replaces 👎
        assert detail.up_button.isChecked() and not detail.down_button.isChecked()
        detail.up_button.click()  # clicked again: taken back
        assert got == ["up", "clear"]
    finally:
        _close(window)


def test_bench_tab_lists_shows_compares_and_deletes_runs(qapp, library):
    def record(note, r1):
        return {
            "created": "2026-12-31T10:00:00",
            "settings": {
                "variant": "clip-b32",
                "collections": ["raw"],
                "templates": True,
                "note": note,
            },
            "clips": 4,
            "inputs": [],
            "sources": [
                {
                    "source": "titles",
                    "questions": 4,
                    "recall": {"1": r1, "5": 1.0, "10": 1.0},
                    "mrr": r1,
                    "misses": [],
                }
            ],
            "groups": None,
            "phrasing": None,
            "images": None,
            "judgments": None,
            "seconds": 1.0,
        }

    first = testbench.save_run(record("baseline", 0.5))
    second = testbench.save_run(record("better", 0.75))
    tab = BenchTab(Service(), Prefs())
    try:
        assert tab.table.rowCount() == 2
        assert tab.table.item(0, 8).text() == "better"  # newest first
        assert tab.table.item(0, 5).text() == "0.75"
        tab.table.selectRow(0)
        assert "titles" in tab.report.toPlainText()
        assert not tab.compare_button.isEnabled()
        tab.table.selectAll()
        assert tab.compare_button.isEnabled()
        report = tab.report.toPlainText()
        assert "baseline" in report.splitlines()[0]  # older run is A
        assert "+0.25" in report
        tab.table.clearSelection()
        tab.table.selectRow(1)
        tab.delete_selected(ask=False)
        assert not first.exists() and second.exists()
        assert tab.table.rowCount() == 1
    finally:
        tab.shutdown(2000)
        tab.deleteLater()


def test_bench_tab_offers_only_models_every_ticked_collection_has(qapp, library):
    tab = BenchTab(Service(), Prefs(bench_collections=["raw", "stock"]))
    try:
        assert set(tab.ticked()) == {"raw", "stock"}
        models = [tab.model.itemText(i) for i in range(tab.model.count())]
        assert models[0] == AUTO and len(models) == 2  # both have the same variant
        for i in range(tab.collections.count()):
            tab.collections.item(i).setCheckState(Qt.CheckState.Unchecked)
        assert [tab.model.itemText(i) for i in range(tab.model.count())] == [AUTO]
    finally:
        tab.shutdown(2000)
        tab.deleteLater()


def test_dev_mode_and_bench_choices_are_remembered(tmp_path):
    p = Prefs(
        dev_mode=True,
        bench_descriptions="/a/desc.jsonl",
        bench_titles="/a/titles.csv",
        bench_images=0,
        bench_collections=["raw", "pexels_mixed"],
    )
    p.save()
    back = Prefs.load()
    assert back.dev_mode is True
    assert back.bench_descriptions == "/a/desc.jsonl"
    assert back.bench_images == 0
    assert back.bench_collections == ["raw", "pexels_mixed"]
    data = json.loads(prefs_mod.path().read_text(encoding="utf-8"))
    data.update(
        dev_mode="yes", bench_titles="x" * 5000, bench_images=99999, bench_collections=7
    )
    prefs_mod.path().write_text(json.dumps(data), encoding="utf-8")
    bad = Prefs.load()
    assert bad.dev_mode is False and bad.bench_titles == ""
    assert bad.bench_images == 40 and bad.bench_collections == []


@pytest.mark.parametrize("dev", [False, True])
def test_the_tab_bar_keeps_its_full_width_when_bench_is_shown_or_hidden(
    qapp, library, dev
):
    window = MainWindow(Service(), Prefs(dev_mode=dev), Workers())
    window.resize(1280, 800)
    window.show()
    try:
        for on in (dev, not dev, dev):
            window.set_dev_mode(on)
            QCoreApplication.processEvents()
            bar = window.tabs.bar
            assert bar.width() >= bar.sizeHint().width()  # no scroll arrows
    finally:
        _close(window)


def test_judgment_count_refreshes_when_the_bench_tab_opens(qapp, library):
    window = MainWindow(Service(), Prefs(dev_mode=True), Workers())
    window.show()
    try:
        window.go_to_tab(window.bench_index)
        assert window.bench.judgment_count.text().startswith("0 ")
        window.go_to_tab(0)  # judge on the Search tab meanwhile
        testbench.add_judgment(
            testbench.Judgment("beach", "raw", "beach", "beach.mp4", "up")
        )
        window.go_to_tab(window.bench_index)
        QCoreApplication.processEvents()
        assert window.bench.judgment_count.text().startswith("1 ")
    finally:
        _close(window)


def test_how_to_read_opens_the_guide(qapp, library):
    tab = BenchTab(Service(), Prefs())
    try:
        dialog = tab.show_help()
        texts = [w for w in dialog.findChildren(type(tab.report))]
        assert texts and "R@1" in texts[0].toPlainText()
        dialog.close()
    finally:
        tab.shutdown(2000)
        tab.deleteLater()
