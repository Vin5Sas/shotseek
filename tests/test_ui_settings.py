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
    weights.write_bytes(b"x")
    status, _use, clear, copy = tab.model_rows["clip-b32"]
    assert status.text().startswith("not found") and copy.isEnabled()
    assert tab.set_weights("clip-b32", weights)
    assert embed.weights_status("clip-b32").path == weights.resolve()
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
