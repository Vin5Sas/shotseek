"""Recent searches: newest first, no duplicates, limited, private, robust to bad files."""

import json
import os
import stat

import pytest

from shotseek import config, history
from shotseek.history import Entry


def test_the_history_lives_in_the_isolated_data_folder():
    assert history.path() == config.CACHE_DIR / "history.json"
    assert history.load() == []


def test_newest_first_and_repeats_move_to_the_top():
    history.add(Entry("giraffe"))
    history.add(Entry("a bonfire at night", exclude=("smoke",)))
    history.add(Entry("Giraffe  "))  # the same search, typed differently
    texts = [e.text for e in history.load()]
    assert texts == ["Giraffe  ", "a bonfire at night"]


def test_exclusions_images_and_collections_make_a_search_different():
    history.add(Entry("beach"))
    history.add(Entry("beach", exclude=("people",)))
    history.add(Entry("beach", collections=("stock",)))
    history.add(Entry("", images=("/clips/ref.jpg",)))
    assert len(history.load()) == 4
    history.add(Entry("beach", exclude=("PEOPLE",)))  # case doesn't matter
    assert len(history.load()) == 4


def test_only_the_last_few_are_kept():
    for i in range(8):
        history.add(Entry(f"query {i}"))
    assert [e.text for e in history.load()] == [f"query {i}" for i in (7, 6, 5, 4, 3)]


def test_remove_one_and_clear_all():
    for word in ("a", "b", "c"):
        history.add(Entry(word))
    assert [e.text for e in history.remove(1)] == ["c", "a"]
    assert [e.text for e in history.load()] == ["c", "a"]
    history.remove(7)  # out of range: nothing happens
    assert len(history.load()) == 2
    history.clear()
    assert not history.path().exists()
    assert history.load() == []


def test_removing_the_last_entry_deletes_the_file():
    history.add(Entry("only"))
    history.remove(0)
    assert not history.path().exists()


def test_limit_zero_means_off_and_deletes_what_was_saved():
    history.add(Entry("kept"))
    assert history.add(Entry("not kept"), limit=0) == []
    assert not history.path().exists()


def test_empty_or_oversized_searches_are_not_stored():
    history.add(Entry("   "))
    history.add(Entry("x" * (history.MAX_TEXT + 1)))
    history.add(Entry("y", exclude=tuple(str(i) for i in range(history.MAX_ITEMS + 1))))
    assert history.load() == []


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"text": "a dict, not a list"}',
        json.dumps([{"text": 5}, {"text": "ok"}, {"text": "bad", "exclude": "smoke"}]),
        json.dumps(["just a string", None, {"text": "ok"}]),
    ],
)
def test_a_damaged_file_is_ignored_not_trusted(content):
    history.path().parent.mkdir(parents=True, exist_ok=True)
    history.path().write_text(content, encoding="utf-8")
    loaded = history.load()
    assert all(isinstance(e, Entry) for e in loaded)
    assert [e.text for e in loaded] in ([], ["ok"])


def test_an_oversized_file_is_ignored():
    history.path().parent.mkdir(parents=True, exist_ok=True)
    history.path().write_text(
        json.dumps([{"text": "a"}]) + " " * history.MAX_FILE_BYTES, encoding="utf-8"
    )
    assert history.load() == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix permission bits")
def test_the_file_is_private_to_you():
    history.add(Entry("secret project"))
    mode = stat.S_IMODE(history.path().stat().st_mode)
    assert mode == 0o600
    assert not list(history.path().parent.glob(".history.json.*.tmp"))
