"""The app's service layer: same results as the CLI, model kept loaded, no Qt.

Runs against the same fake library as the search golden test.
"""

import os
import re
import subprocess
import sys
import textwrap
import threading
import time

import pytest
from helpers import FakeEmbedder, build_library
from typer.testing import CliRunner

from shotseek import config, embed, history, library, locks
from shotseek.cli import app
from shotseek.searching import SearchRequest
from shotseek.ui.service import Service

runner = CliRunner()


@pytest.fixture
def lib(tmp_path, monkeypatch):
    root = build_library(tmp_path, monkeypatch)
    loads = []

    def counting(name, weights=None, crop="center"):
        loads.append((name, crop))
        return FakeEmbedder(name, weights, crop)

    monkeypatch.setattr(embed, "load_embedder", counting)
    return root, loads


def _cli_ranking(args):
    """(collection-or-empty, clip, shot, score text) per result line of the CLI."""
    out = runner.invoke(app, ["search", *args]).output
    rows = []
    for line in out.splitlines():
        m = re.match(r"\s*\d+\. (-?\d+\.\d+)\s+(\S+)\s+shot (\d+)", line)
        if m:
            score, label, shot = m.groups()
            coll, _, clip = label.rpartition("/")
            rows.append((coll, clip, int(shot), score))
    return rows


def _service_ranking(outcome, several, digits):
    return [
        (
            h.collection if several else "",
            h.clip_path,
            h.shot_index,
            f"{h.score:.{digits}f}",
        )
        for h in outcome.hits
    ]


@pytest.mark.parametrize(
    ("args", "request_kwargs", "digits"),
    [
        (["beach"], {"text": "beach"}, 3),
        (["forest -snow", "--top", "4"], {"text": "forest -snow", "top": 4}, 3),
        (
            ["forest", "--not", "snow,city"],
            {"text": "forest", "exclude": ["snow,city"]},
            3,
        ),
        (
            ["--like", "forest.mp4@2", "--top", "3"],
            {"likes": ["forest.mp4@2"], "top": 3},
            3,
        ),
        (["beach", "--tag", "ext"], {"text": "beach", "tags": ["ext"]}, 3),
        (["forest", "--with-captions"], {"text": "forest", "with_captions": True}, 4),
    ],
)
def test_service_gives_exactly_the_cli_results(lib, args, request_kwargs, digits):
    expected = _cli_ranking(args)
    assert expected  # the CLI found something to compare with
    outcome = Service().search(SearchRequest(collections=["raw"], **request_kwargs))
    assert _service_ranking(outcome, False, digits) == expected


def test_multi_collection_results_match_too(lib):
    expected = _cli_ranking(["harbour", "--all", "--top", "5"])
    outcome = Service().search(
        SearchRequest(collections=library.indexed(), text="harbour", top=5)
    )
    assert _service_ranking(outcome, True, 3) == expected
    assert outcome.summary == 'describe: "harbour" | collections: raw, stock'


def test_the_model_loads_once_and_like_alone_needs_none(lib):
    _, loads = lib
    service = Service()
    service.search(SearchRequest(collections=["raw"], likes=["forest.mp4"]))
    assert loads == []  # stored vectors only
    for word in ("beach", "forest", "snow"):
        service.search(SearchRequest(collections=["raw"], text=word))
    assert len(loads) == 1
    assert service.loaded_models() == ["clip-b32+multicrop"]
    service.unload_models()
    assert service.loaded_models() == []
    service.search(SearchRequest(collections=["raw"], text="city"))
    assert len(loads) == 2


def test_searches_from_several_threads_agree(lib):
    service = Service()
    want = [h.clip_path for h in service.search(SearchRequest(["raw"], "forest")).hits]
    got, errors = [], []

    def worker():
        try:
            got.append(
                [
                    h.clip_path
                    for h in service.search(SearchRequest(["raw"], "forest")).hits
                ]
            )
        except Exception as exc:  # noqa: BLE001 - collected, then asserted
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and got == [want] * 5


def test_hits_carry_the_paths_the_app_needs(lib, tmp_path):
    folder = tmp_path / "clips_raw"
    folder.mkdir()
    library.add("raw", folder)
    hit = Service().search(SearchRequest(["raw", "stock"], "beach", top=10)).hits[0]
    assert hit.clip_path == "beach.mp4" and hit.collection == "raw"
    assert hit.thumb == config.CACHE_DIR / "thumbs" / "beach" / "s0001_k01.jpg"
    assert hit.keyframe.parent.parent == config.CACHE_DIR / "keyframes"
    assert hit.file == folder / "beach.mp4"
    stock = [h for h in Service().search(SearchRequest(["stock"], "harbour")).hits]
    assert stock[0].file is None  # 'stock' is indexed but not registered


def test_a_tampered_path_never_points_outside_the_folder(lib, tmp_path):
    from shotseek.ui import service as svc

    folder = tmp_path / "clips"
    folder.mkdir()
    assert svc._inside(folder, "sub/a.mp4") == folder / "sub" / "a.mp4"
    assert svc._inside(folder, "../../etc/passwd") is None
    assert svc._inside(None, "a.mp4") is None


def test_errors_are_the_cli_errors(lib):
    service = Service()
    with pytest.raises(Exception, match="nothing to search for"):
        service.search(SearchRequest(["raw"]))
    with pytest.raises(Exception, match="no index for collection 'nowhere'"):
        service.search(SearchRequest(["nowhere"], "beach"))


def test_collections_overview(lib, tmp_path):
    folder = tmp_path / "clips_raw"
    folder.mkdir()
    library.add("raw", folder)
    info = {c.name: c for c in Service().collections()}
    assert set(info) == {"raw", "stock"}
    raw, stock = info["raw"], info["stock"]
    assert (raw.clips, raw.shots, raw.folder_found, raw.is_default) == (
        4,
        6,
        True,
        True,
    )
    assert raw.models == ("clip-b32+multicrop",)
    assert (stock.folder, stock.folder_found, stock.indexed) == (None, False, True)
    assert raw.busy is None


def test_caption_sets_and_settings(lib):
    service = Service()
    sets = service.caption_sets("raw")
    assert [s["name"] for s in sets] == ["qwen"]
    assert service.caption_sets("nowhere") == []
    keys = {s.key for s in service.settings()}
    assert keys == {s.key for s in config.SETTINGS}


def test_recent_searches_pass_through(lib):
    service = Service()
    service.remember_search(history.Entry("beach", exclude=("people",)))
    service.remember_search(history.Entry("forest"))
    assert [e.text for e in service.recent_searches()] == ["forest", "beach"]
    service.forget_search(0)
    assert [e.text for e in service.recent_searches()] == ["beach"]
    service.forget_all_searches()
    assert service.recent_searches() == []


# --- the busy check --------------------------------------------------------------------------

_HOLD = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from shotseek import config, locks
    config.LOCKS_DIR = Path(sys.argv[1])
    with locks.collection_lock("raw"):
        print("held", flush=True)
        time.sleep(float(sys.argv[2]))
    """
)


def _hold_in_another_process(seconds):
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(config.LOCKS_DIR), str(seconds)],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline().strip() == "held"
    return proc


def test_holder_reports_another_process_without_waiting():
    assert locks.holder("raw") is None
    assert not (config.LOCKS_DIR / "raw.lock").exists()  # checking creates nothing
    proc = _hold_in_another_process(5)
    try:
        t0 = time.monotonic()
        who = locks.holder("raw")
        assert time.monotonic() - t0 < 0.5
        if os.name == "nt":
            # Windows locks are enforced: the locked first byte can't be read by
            # another process, so the holder is named without its PID
            assert who == "another shotseek process"
        else:
            assert who and who.startswith("pid ")
        assert Service().busy("raw") == who
    finally:
        proc.kill()
        proc.wait()
    assert locks.holder("raw") is None  # the OS released it with the process
    with locks.collection_lock("raw"):
        assert locks.holder("raw") is None  # our own lock is not "another process"


def test_a_command_waits_briefly_instead_of_failing():
    proc = _hold_in_another_process(0.3)
    try:
        with locks.collection_lock("raw"):  # retries until the other one lets go
            pass
    finally:
        proc.wait()


def test_a_command_still_refuses_when_the_collection_stays_busy(monkeypatch):
    monkeypatch.setattr(locks, "WAIT_S", 0.2)
    proc = _hold_in_another_process(5)
    try:
        with (
            pytest.raises(locks.LockedError, match="another shotseek process"),
            locks.collection_lock("raw"),
        ):
            pass
    finally:
        proc.kill()
        proc.wait()


def test_the_service_imports_no_qt():
    code = (
        "import sys, shotseek.ui.service; "
        "bad = [m for m in sys.modules if m.split('.')[0] in ('PySide6', 'shiboken6')]; "
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
