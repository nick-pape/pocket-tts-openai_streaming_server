"""Tests for app.config constants."""

from pathlib import Path

import pytest

from app.config import Config


def test_supported_languages_match_installed_pocket_tts_configs():
    """Exactly the language YAMLs the installed pocket-tts ships (catches upgrades)."""
    pocket_tts = pytest.importorskip('pocket_tts')
    configs = Path(pocket_tts.__file__).parent / 'config'
    assert set(Config.SUPPORTED_LANGUAGES) == {p.stem for p in configs.glob('*.yaml')}


def test_legacy_aliases_canonicalize_english():
    """Since pocket-tts 4.0, english is english_2026-10. english_2026-01 is a model
    of its own (other weights), so it is no alias."""
    assert Config.LEGACY_MODEL_ALIASES == {'english': 'english_2026-10'}


def test_english_alias_matches_installed_pocket_tts():
    """An alias loads the same weights (HF revision) as its target."""
    pocket_tts = pytest.importorskip('pocket_tts')
    configs = Path(pocket_tts.__file__).parent / 'config'

    def revision(name):
        text = (configs / f'{name}.yaml').read_text()
        line = next(ln for ln in text.splitlines() if ln.startswith('weights_path:'))
        return line.rsplit('@', 1)[-1]

    for alias, target in Config.LEGACY_MODEL_ALIASES.items():
        assert revision(alias) == revision(target)


def test_alias_targets_are_supported_languages():
    """Every alias target must itself be a valid supported language."""
    for target in Config.LEGACY_MODEL_ALIASES.values():
        assert target in Config.SUPPORTED_LANGUAGES


def test_voice_cache_dir_defaults_to_base_path_subdir():
    """Default cache dir sits under BASE_PATH."""
    cache_dir = Path(Config.VOICE_CACHE_DIR)
    assert cache_dir.name == 'voice_cache'
