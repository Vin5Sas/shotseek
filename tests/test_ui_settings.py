"""The Settings tab: editing shotseek.toml, model files, appearance."""

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6", reason="the desktop app needs the 'ui' extra")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication, QMessageBox

from shotseek import config, embed
from shotseek.ui import qt_safety
from shotseek.ui.service import Service
from shotseek.ui.settings_tab import SettingsTab

# the smallest valid .safetensors file: header length, a JSON header, no tensors
SAFETENSORS = (2).to_bytes(8, "little") + b"{}"


@pytest.fixture(scope="session")
def qapp():
    qt_safety.restrict_plugin_paths()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    qt_safety.restrict_after_start(app)
    return app


@pytest.fixture
def tab(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "shotseek.toml")
    monkeypatch.setattr(config, "SOURCES", dict(config.SOURCES))
    monkeypatch.setattr(config, "MODEL_WEIGHTS", dict(config.MODEL_WEIGHTS))
    for key in list(config.SOURCES):  # as if nothing were set anywhere
        if key.startswith(("search.", "compute.", "models.")):
            config.SOURCES[key] = (config.SOURCES[key][0], "default")
    monkeypatch.setattr(embed, "_from_hf_cache", lambda spec: None)
    monkeypatch.setattr(config, "HF_HOME", tmp_path / "models")
    t = SettingsTab(Service())
    yield t
    t.deleteLater()


def test_saving_writes_only_what_changed(tab):
    assert not tab.save_button.isEnabled()
    model = tab.editors["search.model"]
    model.set_value("clip-l14")
    assert tab.save_button.isEnabled()
    assert tab.save(ask=False) == 1
    values, problems, _ = config.read_file(config.CONFIG_FILE)
    assert values == {"search.model": "clip-l14"} and problems == []
    assert not tab.save_button.isEnabled() and "apply when shotseek starts" in (
        tab.saved_note.text()
    )
    model.set_value("")  # reset: back to the default, line commented out
    tab.save(ask=False)
    assert config.read_file(config.CONFIG_FILE)[0] == {}


def test_lists_and_discard(tab):
    exts = tab.editors["media.video_extensions"]
    exts.set_value(".mp4, .mov")
    tab.editors["compute.device"].set_value("cpu")
    tab.discard()
    assert not tab.save_button.isEnabled()
    exts.set_value(".mp4, .mov")
    tab.save(ask=False)
    assert config.read_file(config.CONFIG_FILE)[0]["media.video_extensions"] == [
        ".mp4",
        ".mov",
    ]


def test_a_setting_from_the_environment_is_shown_but_locked(qapp, tab, monkeypatch):
    config.SOURCES["search.model"] = ("clip-b32", "$SHOTSEEK_MODEL")
    locked = SettingsTab(Service())
    editor = locked.editors["search.model"]
    assert not editor.widget.isEnabled() and "SHOTSEEK_MODEL" in editor.source.text()
    assert editor.value() == "clip-b32"  # the value in use is shown
    assert not editor.changed()
    locked.deleteLater()


def test_changing_the_data_folder_asks_first(tab, monkeypatch, tmp_path):
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.No
    )
    tab.editors["paths.data"].set_value(str(tmp_path / "elsewhere"))
    assert tab.save() == 0 and not config.CONFIG_FILE.exists()


def test_a_model_file_applies_at_once_and_can_be_cleared(tab, tmp_path):
    weights = tmp_path / "shared" / "b32.safetensors"
    weights.parent.mkdir()
    weights.write_bytes(SAFETENSORS)
    status, _use, clear, copy = tab.model_rows["clip-b32"]
    assert status.text().startswith("not found") and copy.isEnabled()
    assert tab.set_weights("clip-b32", weights)
    assert embed.weights_status("clip-b32").path == weights
    assert status.text().startswith("found") and clear.isEnabled()
    assert not copy.isEnabled()
    assert config.read_file(config.CONFIG_FILE)[0]["models.clip-b32"] == str(weights)
    assert tab.set_weights("clip-b32", None)
    assert "models.clip-b32" not in config.read_file(config.CONFIG_FILE)[0]
    assert status.text().startswith("not found")


def test_only_real_safetensors_files_are_accepted(tab, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    pickle = tmp_path / "model.bin"
    pickle.write_bytes(b"x")
    assert not tab.set_weights("clip-b32", pickle)
    assert not tab.set_weights("clip-b32", tmp_path / "missing.safetensors")
    assert len(shown) == 2 and not config.CONFIG_FILE.exists()


def test_copy_command_only_copies(tab, qapp):
    tab.copy_command("clip-l14")
    text = QApplication.clipboard().text()
    assert "hf download laion/CLIP-ViT-L-14" in text
    assert not Path(config.HF_HOME).exists()  # nothing was run or fetched


def test_theme_radios_report_the_choice(tab):
    chosen = []
    tab.theme_chosen.connect(chosen.append)
    tab.show_theme("light")
    radios = {b.property("theme"): b for b in tab.theme_radios.buttons()}
    assert radios["light"].isChecked()
    radios["system"].click()
    assert chosen == ["system"]


def test_labels_read_as_words_and_the_tooltip_keeps_the_file_name(tab):
    editor = tab.editors["media.video_extensions"]
    assert editor.label.text() == "Video extensions"
    assert "video_extensions under [media]" in editor.label.toolTip()
    assert all(
        "." not in e.label.text() or "'" in e.label.text() for e in tab.editors.values()
    )


def test_revert_all_puts_every_setting_back_and_saves(tab, monkeypatch):
    tab.editors["search.model"].set_value("clip-l14")
    tab.editors["compute.device"].set_value("cpu")
    tab.save(ask=False)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes
    )
    assert tab.revert_all() == 2
    assert config.read_file(config.CONFIG_FILE)[0] == {}
    assert tab.revert_all() == 0 and "already at its default" in tab.saved_note.text()


def test_the_player_choice_is_reported(tab):
    from shotseek.ui import player

    chosen = []
    tab.player_chosen.connect(chosen.append)
    tab.show_player("system")
    assert chosen == [] and "default player" in tab.player_note.text()
    tab.player_choice.setCurrentIndex(tab.player_choice.findData(player.AUTO))
    assert chosen == [player.AUTO]


def test_a_hugging_face_cache_file_can_be_chosen(tab, tmp_path):
    # the cache keeps snapshots/<rev>/<name>.safetensors as a link to blobs/<hash>
    if os.name == "nt":
        pytest.skip("symlinks need extra rights on Windows")
    blob = tmp_path / "hub" / "blobs" / "1f0c9e7a"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(SAFETENSORS)
    link = tmp_path / "hub" / "snapshots" / "abc" / "open_clip_model.safetensors"
    link.parent.mkdir(parents=True)
    link.symlink_to(os.path.relpath(blob, link.parent))
    assert tab.set_weights("clip-b32", link)
    assert config.MODEL_WEIGHTS["clip-b32"] == link  # the link's name is kept
    assert embed.find_weights(embed.get_spec("clip-b32")) == link
    # and as read back from the file at the next start: the link stays a link
    assert config._absolute(link, "models.clip-b32") == link
    assert config._absolute(link, "paths.raw") == blob.resolve()  # others as before


def test_a_file_that_only_looks_like_safetensors_is_refused(tab, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    fake = tmp_path / "renamed.safetensors"
    fake.write_bytes(b"\x80\x04\x95 pickle data")  # e.g. a renamed pickle
    assert not tab.set_weights("clip-b32", fake)
    assert "isn't in that format" in shown[-1] and not config.CONFIG_FILE.exists()


def test_the_format_check_reads_only_the_header(tmp_path):
    good = tmp_path / "a.safetensors"
    good.write_bytes(SAFETENSORS)
    assert embed.looks_like_safetensors(good)
    too_long = tmp_path / "b.safetensors"
    too_long.write_bytes((10**6).to_bytes(8, "little") + b"{}")  # header past the end
    assert not embed.looks_like_safetensors(too_long)
    assert not embed.looks_like_safetensors(tmp_path / "missing.safetensors")


def test_show_buttons_wake_up_when_their_folder_appears(tab, monkeypatch, tmp_path):
    from shotseek import settings_file

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    button, _folder = tab.file_buttons["Settings backups"]
    tab.file_buttons["Settings backups"] = (button, settings_file.backups_dir())
    config.CONFIG_FILE.write_text("[search]\n", encoding="utf-8")  # a file to back up
    tab.refresh_files()
    assert not button.isEnabled()
    tab.editors["compute.device"].set_value("cpu")
    tab.save(ask=False)  # the first save makes the backups folder
    assert button.isEnabled()
