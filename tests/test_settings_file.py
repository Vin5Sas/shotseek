"""Writing one setting into shotseek.toml: everything else stays as it was."""

import pytest

from shotseek import config, settings_file

FILE = """\
# my notes at the top
[search]
# model = "clip-b32"      # $SHOTSEEK_MODEL: clip-b32 or clip-l14
crop = "center"   # I like center

[compute]
# device = "mps"
"""


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "data" / "cache")
    p = tmp_path / "shotseek.toml"
    p.write_text(FILE, encoding="utf-8")
    return p


def test_a_template_line_is_used_in_place_and_keeps_its_comment(path):
    settings_file.change("search.model", "clip-l14", path)
    text = path.read_text(encoding="utf-8")
    assert 'model = "clip-l14"  # $SHOTSEEK_MODEL: clip-b32 or clip-l14' in text
    assert (
        text.replace(
            'model = "clip-l14"  # $SHOTSEEK_MODEL: clip-b32 or clip-l14',
            '# model = "clip-b32"      # $SHOTSEEK_MODEL: clip-b32 or clip-l14',
        )
        == FILE
    )  # nothing else changed
    assert config.read_file(path)[0]["search.model"] == "clip-l14"


def test_an_active_line_changes_value_only_and_a_backup_is_kept(path):
    backup = settings_file.change("search.crop", "multicrop", path)
    assert 'crop = "multicrop"  # I like center' in path.read_text(encoding="utf-8")
    assert backup.read_text(encoding="utf-8") == FILE


def test_reset_comments_the_line_out_so_the_default_applies(path):
    settings_file.change("search.crop", None, path)
    assert '# crop = "center"   # I like center' in path.read_text(encoding="utf-8")
    assert "search.crop" not in config.read_file(path)[0]


def test_a_missing_section_is_added_at_the_end(path):
    settings_file.change(
        "models.clip-b32", "/Volumes/Models/b32 file.safetensors", path
    )
    text = path.read_text(encoding="utf-8")
    assert text.startswith(FILE)
    assert text.endswith(
        '[models]\nclip-b32 = "/Volumes/Models/b32 file.safetensors"\n'
    )


def test_values_are_quoted_safely(path):
    odd = 'a "quoted" \\ path\nwith a newline'
    settings_file.change("paths.tags", odd, path)
    assert config.read_file(path)[0]["paths.tags"] == odd.strip()
    settings_file.change("media.video_extensions", [".mp4", " .MOV ", ""], path)
    assert config.read_file(path)[0]["media.video_extensions"] == [".mp4", ".MOV"]


def test_bad_input_changes_nothing(path):
    with pytest.raises(settings_file.SettingsFileError):
        settings_file.change("search.colour", "blue", path)
    with pytest.raises(settings_file.SettingsFileError):
        settings_file.change("search.model", "   ", path)
    assert path.read_text(encoding="utf-8") == FILE
    assert not settings_file.backups_dir().exists()  # nothing written at all


def test_only_the_newest_backups_are_kept(path):
    for device in ("cpu", "mps", "cuda", "cpu", "mps", "cuda", "cpu"):
        settings_file.change("compute.device", device, path)
    backups = list(settings_file.backups_dir().glob("shotseek.toml.*.bak"))
    assert len(backups) == settings_file.KEEP_BACKUPS
    assert all(b.parent.parts[-2:] == ("cache", "settings_backups") for b in backups)


def test_no_file_yet_starts_from_the_commented_template(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    path = tmp_path / "shotseek.toml"
    assert settings_file.change("compute.device", "cpu", path) is None  # no backup
    values, problems, _ = config.read_file(path)
    assert values == {"compute.device": "cpu"} and problems == []
    assert "# raw = " in path.read_text(
        encoding="utf-8"
    )  # the template's notes are there


def test_model_settings_match_the_known_models():
    from shotseek import embed

    assert set(config.MODEL_SETTINGS) == set(embed.MODELS)
