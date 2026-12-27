"""The Search tab, driven like a user would (without a screen).

Uses the same fake library as the search golden test, with small real JPEG
keyframes so thumbnails load. Skipped without PySide6 (the 'ui' extra).
"""

import os
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="the desktop app needs the 'ui' extra")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from helpers import build_library
from PIL import Image
from PySide6.QtCore import QCoreApplication, QSize, Qt
from PySide6.QtWidgets import QApplication, QListView

from shotseek import config, history, ingest, library, store
from shotseek.searching import SearchRequest
from shotseek.ui import qt_safety
from shotseek.ui.prefs import Prefs
from shotseek.ui.results import KIND, Divider
from shotseek.ui.search_tab import SearchTab
from shotseek.ui.service import Hit, Service
from shotseek.ui.thumbs import ThumbCache, decode
from shotseek.ui.workers import Workers


@pytest.fixture(scope="session")
def qapp():
    qt_safety.restrict_plugin_paths()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_safety.restrict_after_start(app)
    return app


def wait_for(condition, timeout=8.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def lib(tmp_path, monkeypatch):
    build_library(tmp_path, monkeypatch)
    folder = tmp_path / "clips"
    folder.mkdir()
    for name in ("raw", "stock"):
        conn = store.connect(config.INDEX_DIR / name / store.DB_NAME)
        for row in conn.execute(
            "SELECT k.keyframe, k.thumb, c.path FROM keyframes k JOIN clips c USING (clip_id)"
        ):
            for rel, size in ((row["keyframe"], (64, 36)), (row["thumb"], (32, 18))):
                p = config.CACHE_DIR / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", size, (90, 120, 60)).save(p)
            if name == "raw":
                (folder / row["path"]).write_bytes(b"fake video")
        conn.close()
    library.add("raw", folder)
    (config.INGEST_DIR / "raw" / ingest.DUPLICATES_FILE).write_text(
        '{"forest": ["backup/forest.mp4"]}', encoding="utf-8"
    )
    return folder


class Reporter:
    def __init__(self):
        self.reports = []

    def report(self, exc, details=""):
        self.reports.append(exc)


@pytest.fixture
def tab(qapp, lib):
    reporter = Reporter()
    t = SearchTab(Service(), Prefs(collections=["raw"]), reporter)
    t.reporter_stub = reporter
    t.resize(1200, 760)
    t.show()
    yield t
    t.hide()
    t.bar.history.hide()
    assert t.shutdown(5000)
    t.deleteLater()
    QCoreApplication.processEvents()


def search(tab, text="", **chips):
    tab.bar.clear_chips()
    tab.bar.edit.setText(text)
    for e in chips.get("exclude", []):
        tab.bar.add_exclusion(e)
    tab.run_search()
    assert wait_for(lambda: tab._job is None and tab.workers.running == 0)
    return tab.last_outcome


# --- results ---------------------------------------------------------------------------------


def test_the_tab_gives_the_service_results_in_order(tab):
    outcome = search(tab, "forest")
    direct = Service().search(SearchRequest(["raw"], "forest", top=tab.prefs.top))
    assert [(h.clip_path, h.shot_index, h.score) for h in outcome.hits] == [
        (h.clip_path, h.shot_index, h.score) for h in direct.hits
    ]
    assert [h.clip_path for h in tab.model.hits()] == [
        h.clip_path for h in outcome.hits
    ]
    assert outcome.summary == 'describe: "forest"'


def test_typed_exclusions_become_chips_and_reach_the_search(tab):
    tab.bar.edit.setText("forest -snow ")
    tab.bar._edited(tab.bar.edit.text())
    assert tab.bar.exclusions == ["snow"]
    assert tab.bar.edit.text() == "forest "
    tab.bar.edit.setText("x-ray ")
    tab.bar._edited("x-ray ")
    assert tab.bar.exclusions == ["snow"]  # a hyphen inside a word is just a word
    request = tab.build_request()
    assert (request.text.strip(), request.exclude) == ("x-ray", ["snow"])


def test_the_weaker_divider_and_dimmed_rows(tab):
    search(tab, "forest")
    kinds = [tab.model.index(i, 0).data(KIND) for i in range(tab.model.rowCount())]
    assert kinds.count("divider") == 1
    d = kinds.index("divider")
    assert d >= 1 and isinstance(tab.model.rows[d], Divider)
    assert tab.model.index(d + 1, 0).data(Qt.ItemDataRole.UserRole + 3) is True


def test_selecting_a_result_fills_the_detail_pane(tab, lib):
    search(tab, "forest")
    hit = tab.model.hits()[0]
    assert tab.detail.hit == hit  # the first result is selected automatically
    info = tab.detail.info
    assert info.clip_path == "forest.mp4" and info.shot_count == 2
    assert tab.detail.timeline.shots and tab.detail.timeline.current == hit.shot_index
    assert info.also_at == ("backup/forest.mp4",)
    assert tab.detail.reveal_button.isEnabled() and tab.detail.open_button.isEnabled()
    assert hit.also_at == ("backup/forest.mp4",)


def test_copy_path_copies_just_the_path(tab, lib):
    search(tab, "forest")
    tab.detail._copy()
    assert QApplication.clipboard().text() == str(lib / "forest.mp4")
    tab.view.selectAll()
    tab.copy_paths()  # Cmd+C on the grid: one path per selected result
    lines = QApplication.clipboard().text().splitlines()
    assert len(lines) == len(tab.model.hits()) and str(lib / "forest.mp4") in lines


def test_find_similar_searches_by_that_shot(tab):
    search(tab, "forest")
    hit = tab.model.hits()[0]
    before = tab.last_outcome
    tab.find_similar(hit)
    assert wait_for(lambda: tab.last_outcome is not before)
    assert tab.last_request.likes == [f"{hit.clip_path}@{hit.shot_index}"]
    assert all(
        (h.clip_path, h.shot_index) != (hit.clip_path, hit.shot_index)
        for h in tab.model.hits()
    )
    assert tab.bar.likes and tab.bar.edit.text() == ""


def test_a_new_search_replaces_one_still_running(tab, monkeypatch):
    real = tab.service.search

    def slow_first(request):
        if request.text == "beach":
            time.sleep(0.5)
        return real(request)

    monkeypatch.setattr(tab.service, "search", slow_first)
    tab.bar.edit.setText("beach")
    tab.run_search()
    tab.bar.edit.setText("city")
    tab.run_search()
    assert wait_for(lambda: tab.last_outcome is not None and tab.workers.running == 0)
    time.sleep(0.6)
    QCoreApplication.processEvents()
    assert tab.last_outcome.summary.startswith('describe: "city"')
    assert tab.last_request.text == "city"


def test_problems_a_user_can_fix_are_shown_inline(tab):
    for check in tab.sidebar.collection_checks.values():
        check.setChecked(False)
    tab.bar.edit.setText("beach")
    tab.run_search()
    assert tab.message.isVisible() and "Tick at least one" in tab.message.text()
    tab.sidebar.collection_checks["raw"].setChecked(True)
    tab.bar.edit.setText("")
    tab.bar.add_exclusion("snow")
    tab.run_search()
    assert "Type a description" in tab.message.text()
    assert tab.reporter_stub.reports == []


def test_index_errors_are_inline_and_crashes_are_reported(tab, monkeypatch):
    def broken_index(request):
        raise store.StoreError(
            "no index for collection 'raw'; run 'shotseek index' first"
        )

    monkeypatch.setattr(tab.service, "search", broken_index)
    tab.bar.edit.setText("beach")
    tab.run_search()
    assert wait_for(lambda: "no index" in tab.message.text())
    assert tab.reporter_stub.reports == []

    def crash(request):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(tab.service, "search", crash)
    tab.run_search()
    assert wait_for(lambda: len(tab.reporter_stub.reports) == 1)
    assert "went wrong" in tab.message.text()


# --- recent searches -------------------------------------------------------------------------


def test_recent_searches_are_saved_shown_and_forgotten(tab):
    search(tab, "forest", exclude=["snow"])
    search(tab, "beach")
    entries = tab.recent_searches()
    assert [e.text for e in entries] == ["beach", "forest"]
    assert entries[1].exclude == ("snow",) and entries[1].collections == ("raw",)
    tab.bar.show_history()
    assert tab.bar.history.list.count() == 2
    tab._forget(0)
    assert [e.text for e in tab.recent_searches()] == ["forest"]
    before = tab.last_outcome
    tab.use_history(history.Entry("forest", exclude=("snow",), collections=("raw",)))
    assert wait_for(lambda: tab.last_outcome is not before)
    assert tab.bar.exclusions == ["snow"]
    tab._forget_all()
    assert tab.recent_searches() == []


def test_history_off_keeps_nothing(tab):
    tab.prefs.history_limit = 0
    search(tab, "forest")
    assert tab.recent_searches() == []


# --- busy banner -----------------------------------------------------------------------------


def test_the_banner_shows_while_another_process_updates(tab, monkeypatch):
    monkeypatch.setattr(tab.service, "busy", lambda name: "pid 123, since 10:00")
    tab.check_busy()
    assert tab.banner.isVisible() and "being updated" in tab.banner_text.text()
    assert not tab.refresh_button.isEnabled()
    monkeypatch.setattr(tab.service, "busy", lambda name: None)
    tab.check_busy()
    assert "finished" in tab.banner_text.text() and tab.refresh_button.isEnabled()


# --- dragging out, big result sets, thumbnails -----------------------------------------------


def test_dragging_out_only_ever_copies(tab, lib):
    search(tab, "forest")
    view = tab.view
    assert view.movement() == QListView.Movement.Static
    assert view.dragDropMode() == QListView.DragDropMode.DragOnly
    assert tab.model.supportedDragActions() == Qt.DropAction.CopyAction
    data = tab.model.mimeData([tab.model.index(0, 0)])
    # compared as paths: Qt writes file links with / even on Windows
    assert [Path(u.toLocalFile()) for u in data.urls()] == [lib / "forest.mp4"]
    assert "forest.mp4" in data.text()


def _fake_hits(n):
    return [
        Hit(
            rank=i + 1,
            score=0.4 - i * 1e-5,
            collection="raw",
            clip_id=f"c{i}",
            clip_path=f"clip_{i}.mp4",
            shot_index=1,
            start_tc="00:00:00:00",
            end_tc="00:00:01:00",
            start_s=0.0,
            end_s=1.0,
            time_s=0.5,
            keyframe=Path("/nonexistent/k.jpg"),
            thumb=Path("/nonexistent/t.jpg"),
            file=None,
        )
        for i in range(n)
    ]


def test_ten_thousand_results_stay_fast_and_draw_only_what_is_visible(tab):
    hits = _fake_hits(10_000)
    t0 = time.perf_counter()
    tab.model.set_hits(hits, weaker_at=5000)
    QCoreApplication.processEvents()
    assert time.perf_counter() - t0 < 2.0
    assert tab.model.rowCount() == 10_001
    delegate = tab.view.itemDelegate()
    painted = []
    real = delegate.paint
    delegate.paint = lambda p, o, i: (painted.append(i.row()), real(p, o, i))
    tab.view.viewport().repaint()
    assert 0 < len(painted) < 200


def test_thumbnails_respect_the_memory_budget(qapp, tmp_path):
    files = []
    for i in range(30):
        f = tmp_path / f"t{i}.jpg"
        Image.new("RGB", (200, 112), (i * 8, 50, 90)).save(f)
        files.append(f)
    one = decode(files[0], QSize(200, 112)).sizeInBytes()
    workers = Workers(max_threads=2)
    cache = ThumbCache(workers, budget_bytes=one * 5)
    for f in files:
        cache.get(f, QSize(200, 112))
    assert wait_for(lambda: not cache._pending)
    assert cache.used <= one * 5
    assert cache.get(files[-1], QSize(200, 112)) is not None  # newest kept
    assert workers.shutdown(3000)


def test_unreadable_thumbnails_get_a_placeholder_once(qapp, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert decode(bad, QSize(50, 50)) is None
    assert decode(tmp_path / "missing.jpg", QSize(50, 50)) is None
    workers = Workers(max_threads=1)
    cache = ThumbCache(workers, budget_bytes=1_000_000)
    cache.get(bad, QSize(50, 50))
    assert wait_for(lambda: cache.failed(bad, QSize(50, 50)))
    cache.get(bad, QSize(50, 50))
    QCoreApplication.processEvents()
    assert not cache._pending  # no second attempt
    assert workers.shutdown(3000)


# --- images, layout, safety ------------------------------------------------------------------


def test_example_images_are_checked_before_use(tab, tmp_path):
    good = tmp_path / "ref.jpg"
    Image.new("RGB", (8, 8)).save(good)
    text = tmp_path / "notes.txt"
    text.write_text("x")
    assert tab.bar.add_image(good) is True
    assert tab.bar.add_image(good) is False  # already added
    assert tab.bar.add_image(text) is False
    assert tab.bar.add_image(tmp_path / "missing.jpg") is False
    assert tab.build_request().images == [good]


def test_ticked_collections_and_pane_sizes_are_remembered(tab):
    tab.sidebar.collection_checks["stock"].setChecked(True)
    assert tab.prefs.collections == ["raw", "stock"]
    tab.splitter.setSizes([200, 700, 300])
    tab.remember_layout()
    assert len(tab.prefs.splitters["search"]) == 3


def test_searching_loads_no_other_qt_modules(tab):
    search(tab, "forest")
    loaded = {m for m in sys.modules if m.startswith("PySide6.Qt")}
    assert loaded <= {"PySide6.QtCore", "PySide6.QtGui", "PySide6.QtWidgets"}


def test_tag_chips_filter_as_you_click(tab):
    search(tab, "beach")
    unfiltered = len(tab.model.hits())
    chip = tab.sidebar.tag_chips["night"]
    chip.setChecked(True)  # re-runs the search with the tag
    assert wait_for(lambda: tab._job is None and tab.workers.running == 0)
    assert tab.last_request.tags == ["night"]
    assert 0 < len(tab.model.hits()) < unfiltered
    assert set(tab.sidebar.tag_chips) and tab.sidebar.tag_chips["night"].isChecked()


def test_ticking_a_collection_searches_it_too(tab):
    search(tab, "harbour")
    assert {h.collection for h in tab.model.hits()} == {"raw"}
    tab.sidebar.collection_checks["stock"].setChecked(True)
    assert wait_for(lambda: tab._job is None and tab.workers.running == 0)
    assert "stock" in {h.collection for h in tab.model.hits()}


# --- review fixes (step 5 feedback) ----------------------------------------------------------


def test_a_collection_that_cannot_be_searched_is_noted_not_fatal(tab):
    request = SearchRequest(["raw", "nowhere"], "forest", top=10)
    tab.run_search(request)
    assert wait_for(lambda: tab._job is None and tab.workers.running == 0)
    assert tab.model.hits() and {h.collection for h in tab.model.hits()} == {"raw"}
    # pooled view: the note sits above the results, not after the weaker matches
    assert tab.notice.isVisible() and "'nowhere' wasn't searched" in tab.notice.text()
    assert tab.last_outcome.skipped[0][0] == "nowhere"


def test_grouped_view_has_a_section_per_collection_that_folds(tab):
    from shotseek.ui.results import Section

    tab.sidebar.collection_checks["stock"].setChecked(True)
    request = SearchRequest(["raw", "stock", "nowhere"], "harbour", top=10)
    tab.run_search(request)
    assert wait_for(lambda: tab._job is None and tab.workers.running == 0)
    tab.group_check.setChecked(True)
    sections = [r for r in tab.model.rows if isinstance(r, Section)]
    assert [s.name for s in sections][:2] == ["stock", "raw"]  # best collection first
    assert sections[-1].name == "nowhere" and "wasn't searched" not in sections[-1].name
    assert sections[-1].note and not tab.notice.isVisible()
    stock_hits = [h for h in tab.model.hits() if h.collection == "stock"]
    assert stock_hits == tab.last_outcome.groups["stock"]
    row = tab.model.rows.index(sections[0])
    tab._row_clicked(tab.model.index(row, 0))  # fold "stock"
    assert not [h for h in tab.model.hits() if h.collection == "stock"]
    folded = next(
        r for r in tab.model.rows if isinstance(r, Section) and r.name == "stock"
    )
    assert (
        folded.collapsed
        and "▸" in tab.model.index(tab.model.rows.index(folded), 0).data()
    )
    tab._row_clicked(tab.model.index(tab.model.rows.index(folded), 0))  # unfold
    assert [h for h in tab.model.hits() if h.collection == "stock"]
    assert tab.prefs.group_by_collection is True
    tab.group_check.setChecked(False)
    assert not any(isinstance(r, Section) for r in tab.model.rows)


def test_each_collection_keeps_its_own_best_when_grouped(lib):
    outcome = Service().search(SearchRequest(["raw", "stock"], "desert", top=2))
    assert len(outcome.hits) == 2  # pooled: the best two overall
    assert {len(v) for v in outcome.groups.values()} == {2}  # grouped: two from each


def test_service_skips_unsearchable_collections_but_one_alone_still_errors(lib):
    service = Service()
    outcome = service.search(SearchRequest(["raw", "nowhere"], "forest"))
    assert [name for name, _ in outcome.skipped] == ["nowhere"]
    only = service.search(SearchRequest(["raw"], "forest"))
    assert [h.clip_path for h in outcome.hits] == [h.clip_path for h in only.hits]
    with pytest.raises(store.StoreError):
        service.search(SearchRequest(["nowhere"], "forest"))


def test_a_skipped_collection_names_the_models_it_has(lib):
    service = Service()
    raw_models = service._models_of("raw")
    assert raw_models  # the test library is indexed
    # ask for a crop nobody has, so raw is searchable only with what it has
    outcome = service.search(SearchRequest(["stock", "nowhere"], "forest"))
    assert [n for n, _ in outcome.skipped] == ["nowhere"]
    # no index at all: no model list, and nothing created on the way
    assert service._models_of("nowhere") == []
    assert not (config.INDEX_DIR / "nowhere").exists()


def test_the_skip_note_says_which_model_would_include_it(lib, monkeypatch):
    from shotseek.ui import service as service_module

    real = service_module._variant_of

    def only_raw(name, model, crop):
        if name == "stock":
            raise store.StoreError("not indexed with clip-b32+multicrop")
        return real(name, model, crop)

    monkeypatch.setattr(service_module, "_variant_of", only_raw)
    service = Service()
    monkeypatch.setattr(service, "_models_of", lambda name: ["clip-b32"])
    outcome = service.search(SearchRequest(["raw", "stock"], "forest"))
    ((name, why),) = outcome.skipped
    assert (
        name == "stock" and "choose a model it has in Model and crop: clip-b32" in why
    )


def test_show_more_adds_the_next_page_and_keeps_your_place(tab):
    tab.advanced.top.setValue(5)
    search(tab, "forest")
    assert len(tab.model.hits()) == 5 and tab.more_button.isVisible()
    chosen = tab.model.hits()[2]  # the third shot (rows also hold the divider)
    tab.view.setCurrentIndex(tab.model.index(tab.model.rows.index(chosen), 0))
    tab.show_more()
    assert wait_for(lambda: tab._job is None and tab.workers.running == 0)
    assert tab.last_request.top == 10
    assert len(tab.model.hits()) > 5
    now = tab.view.currentIndex().data(Qt.ItemDataRole.UserRole + 1)
    assert (now.clip_id, now.shot_index) == (chosen.clip_id, chosen.shot_index)


def test_side_panes_stow_and_come_back(tab):
    before = tab.splitter.sizes()
    tab.toggle_panel(0)
    assert tab.splitter.sizes()[0] == 0 and tab.left_toggle.isChecked()
    tab.toggle_panel(0)
    assert tab.splitter.sizes()[0] > 0 and not tab.left_toggle.isChecked()
    tab.toggle_panel(2)
    assert tab.splitter.sizes()[2] == 0
    tab.toggle_panel(2)
    assert tab.splitter.sizes()[2] >= tab.detail.minimumWidth()
    assert len(before) == 3


def test_side_pane_minimums_follow_the_window_size(tab):
    tab.resize(1600, 900)
    QCoreApplication.processEvents()
    assert tab.sidebar.minimumWidth() == int(1600 * 0.13)
    assert tab.detail.minimumWidth() == int(1600 * 0.19)
    assert (
        tab.sidebar.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )
    assert (
        tab.detail.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    )


def test_narrow_detail_pane_never_clips_the_image(tab):
    search(tab, "forest")
    sizes = tab.splitter.sizes()
    tab.splitter.setSizes(
        [
            sizes[0],
            sizes[1] + sizes[2] - tab.detail.minimumWidth(),
            tab.detail.minimumWidth(),
        ]
    )
    QCoreApplication.processEvents()
    tab.detail._fit_image()
    pix = tab.detail.image.pixmap()
    assert pix is None or pix.width() <= tab.detail.viewport().width()


def test_reset_buttons_restore_defaults(tab):
    from shotseek import query

    tab.advanced.weight.setValue(1.7)
    tab.advanced.reset_weight.click()
    assert tab.advanced.weight.value() == pytest.approx(query.DEFAULT_NEGATIVE_WEIGHT)
    tab.advanced.top.setValue(99)
    tab.advanced.reset_top.click()
    assert tab.advanced.top.value() == tab.prefs.top


def test_the_exclusion_hint_is_always_visible(tab):
    assert (
        tab.hint.isVisible()
        and "-smoke" in tab.hint.text()
        and "not: smoke" in tab.hint.text()
    )


def test_a_collection_with_only_weaker_matches_says_so_without_a_divider(qapp):
    from dataclasses import fields

    from shotseek.ui.results import Divider, ResultsModel, Section
    from shotseek.ui.service import Hit

    def hit(score):
        values = {f.name: None for f in fields(Hit)}
        return Hit(**{**values, "rank": 1, "score": score})

    model = ResultsModel()
    model.set_groups([("raw", [hit(0.9), hit(0.1)]), ("stock", [hit(0.2)])], line=0.5)
    kinds = [type(r).__name__ for r in model.rows]
    assert kinds == ["Section", "Hit", "Divider", "Hit", "Section", "Hit"]
    stock = model.rows[4]
    assert isinstance(stock, Section) and stock.weak_only
    assert "weaker matches only" in model.data(model.index(4, 0))
    assert 5 in model.weak_rows and not any(
        isinstance(r, Divider) for r in model.rows[4:]
    )


def test_refreshing_collections_never_leaves_blank_rows(tab):
    from PySide6.QtWidgets import QCheckBox, QLabel

    def rows():
        box = tab.sidebar.collections_box
        return [box.itemAt(i).widget() for i in range(box.count())]

    first = len(rows())
    for _ in range(4):  # e.g. after several syncs
        tab.reload_collections()
        QCoreApplication.processEvents()
    assert len(rows()) == first == len(tab.sidebar.collection_checks)
    for row in rows():  # every row is a tick box with its count, nothing else
        assert len(row.findChildren(QCheckBox)) == 1
        assert len(row.findChildren(QLabel)) == 1
    assert tab.sidebar.ticked() == ["raw"]  # the user's ticks survive a refresh


def test_one_per_clip_keeps_each_clips_best_shot_in_order():
    from types import SimpleNamespace as H

    from shotseek.ui import searchtext

    hits = [
        H(collection="raw", clip_id="a", score=0.9),
        H(collection="raw", clip_id="b", score=0.8),
        H(collection="raw", clip_id="a", score=0.7),
        H(collection="stock", clip_id="a", score=0.6),  # same id, other collection
        H(collection="raw", clip_id="a", score=0.5),
    ]
    kept, more = searchtext.one_per_clip(hits)
    assert [h.score for h in kept] == [0.9, 0.8, 0.6]
    assert more == {("raw", "a"): 2}


def test_one_result_per_clip_in_the_grid(tab):
    search(tab, "forest")
    clips = [(h.collection, h.clip_id) for h in tab.model.hits()]
    assert len(clips) > len(set(clips))  # forest.mp4 has two shots
    tab.one_check.setChecked(True)
    kept = [(h.collection, h.clip_id) for h in tab.model.hits()]
    assert len(kept) == len(set(kept)) == len(set(clips))
    labels = [
        tab.model.data(tab.model.index(i, 0)) for i in range(tab.model.rowCount())
    ]
    assert any(str(label).endswith("+1") for label in labels)
    assert tab.prefs.one_per_clip
    tab.one_check.setChecked(False)
    assert len(tab.model.hits()) == len(clips)  # nothing was lost


def test_the_film_strip_shows_every_matching_shot_and_acts_like_the_grid(
    tab, monkeypatch
):
    from shotseek.ui import search_tab as st

    tab.one_check.setChecked(True)
    search(tab, "forest")
    forest = next(h for h in tab.model.hits() if h.clip_path == "forest.mp4")
    shots = tab._clip_shots[(forest.collection, forest.clip_id)]
    assert len(shots) == 2 and shots[0].score >= shots[1].score
    tab._show_hit(forest)
    assert tab.detail.more_button.isVisibleTo(tab.detail)
    assert "All 2 matching shots" in tab.detail.more_button.text()
    opened = []
    monkeypatch.setattr(st, "open_hit", lambda h, choice: opened.append((h, choice)))
    tab.detail.more_button.click()
    strip = tab._strip
    assert strip is not None and [h.shot_index for h in strip.hits()] == [
        h.shot_index for h in shots
    ]
    strip.view.doubleClicked.emit(strip.model.index(1, 0))
    assert opened == [(shots[1], tab.prefs.player)]
    strip.view.clicked.emit(strip.model.index(1, 0))  # shows it in the details pane
    assert tab.detail.hit.shot_index == shots[1].shot_index
    menu = tab._hit_menu(shots[1], [shots[1]])
    assert "Show all 2 matching shots of this clip…" in [
        a.text() for a in menu.actions()
    ]
    strip.close()
    tab.one_check.setChecked(False)
    tab._show_hit(forest)
    assert not tab.detail.more_button.isVisibleTo(tab.detail)


def test_a_closed_film_strip_ignores_later_thumbnails(tab, monkeypatch):
    # closing deleted the strip but left it listening to the shared thumbnail cache,
    # so the next thumbnail (e.g. after "Show 30 more") hit a deleted widget
    import sys

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *exc: errors.append(exc))
    tab.one_check.setChecked(True)
    search(tab, "forest")
    forest = next(h for h in tab.model.hits() if h.clip_path == "forest.mp4")
    tab.show_strip(forest)
    tab._strip.close()
    for _ in range(3):  # let Qt delete it
        QCoreApplication.processEvents()
        QCoreApplication.sendPostedEvents(None, 0)
    tab.thumbs.loaded.emit("/some/thumb.jpg")
    QCoreApplication.processEvents()
    assert errors == [] and tab._strip is None
    tab.show_strip(forest)  # and it opens again afterwards
    assert tab._strip is not None
    tab._strip.close()
