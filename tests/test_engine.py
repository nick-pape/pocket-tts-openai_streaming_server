"""Tests for TTSEngine (the model, in the worker process): load_model and voice states."""

from unittest.mock import patch

import pytest

from app.services.engine import TTSEngine


@pytest.fixture
def service():
    return TTSEngine()


def test_engine_starts_unloaded(service):
    assert service.model is None and not service.is_loaded
    assert service._active is None and service._device == 'cpu'


@patch('app.services.engine._ensure_pocket_tts')
def test_warm_up_loads_voices_and_generates_once(_ensure, service, mock_tts_model):
    def state_for(voice, **_kwargs):
        if voice == 'broken':
            raise RuntimeError('bad audio')
        return {'voice': voice}

    mock_tts_model.get_state_for_audio_prompt.side_effect = state_for
    mock_tts_model.generate_audio_stream.return_value = iter([])
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english')

    assert service.warm_up(['broken', 'alba', 'marius']) == 'alba'
    assert set(service.voice_cache) == {'alba', 'marius'}
    (call,) = mock_tts_model.generate_audio_stream.call_args_list
    assert call.args[0] == {'voice': 'alba'}


@patch('app.services.engine._ensure_pocket_tts')
def test_load_model_with_language_populates_active(_ensure, service, mock_tts_model):
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='german_24l', quantize=True)

    assert service._active == {
        'source': 'language',
        'value': 'german_24l',
        'quantize': True,
    }
    MockModel.load_model.assert_called_once_with(language='german_24l', quantize=True)


@patch('app.services.engine._ensure_pocket_tts')
def test_load_model_with_model_path_sets_source(_ensure, service, mock_tts_model):
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(model_path='/custom/path.yaml', quantize=False)

    assert service._active['source'] == 'model_path'
    assert service._active['value'] == '/custom/path.yaml'


@patch('app.services.engine._ensure_pocket_tts')
def test_load_model_default_has_default_source(_ensure, service, mock_tts_model):
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(quantize=False)

    assert service._active['source'] == 'default'
    assert service._active['value'] is None


def test_service_cache_dir_mkdir_on_first_save(tmp_path, monkeypatch):
    cache = tmp_path / 'voice_cache'  # does not exist yet
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))
    service = TTSEngine()
    service._ensure_cache_dir()
    assert cache.is_dir()


@patch('app.services.engine._ensure_pocket_tts')
def test_resolve_voice_path_uses_active_model(_ensure, tmp_path, monkeypatch, mock_tts_model):
    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (cache / 'emma.german_24l.safetensors').write_bytes(b'x')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='german_24l', quantize=False)

    resolved = service._resolve_voice_path('emma')
    assert resolved == str(cache / 'emma.german_24l.safetensors')


@patch('app.services.engine._ensure_pocket_tts')
def test_resolve_voice_path_accepts_filename_with_extension(
    _ensure, tmp_path, monkeypatch, mock_tts_model
):
    """Backwards-compat: passing 'emma.wav' (with extension) should resolve to
    the existing file, not get joined with another extension."""
    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (voices / 'emma.wav').write_bytes(b'fake-audio')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english', quantize=False)

    resolved = service._resolve_voice_path('emma.wav')
    assert resolved == str(voices / 'emma.wav')


@patch('app.services.engine._ensure_pocket_tts')
def test_get_voice_state_saves_clone_to_cache(_ensure, tmp_path, monkeypatch, mock_tts_model):
    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    (voices / 'emma.wav').write_bytes(b'fake-audio')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    mock_tts_model.get_state_for_audio_prompt.return_value = {'fake': 'state'}
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english', quantize=False)

    with patch('app.services.engine.save_voice_state') as mock_export:
        state = service.get_voice_state('emma')

    assert state == {'fake': 'state'}
    mock_export.assert_called_once()
    # Called with state and expected cache path
    args = mock_export.call_args.args
    assert args[0] == {'fake': 'state'}
    assert str(args[1]).endswith('emma.english_2026-10.safetensors')
    assert mock_export.call_args.kwargs['source'] == voices / 'emma.wav'
    assert (cache).is_dir()


@patch('app.services.engine._ensure_pocket_tts')
def test_get_voice_state_saves_clone_under_custom_model_path(
    _ensure, tmp_path, monkeypatch, mock_tts_model
):
    """Issue #13: when started with --model-path "<full file path>", the cache
    filename must not include the raw path. Otherwise safetensors raises a
    serialization I/O error on Windows because `:` and `\\` are illegal in
    filenames. The cache filename must be safe and the call must succeed."""
    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    (voices / 'Aadi.wav').write_bytes(b'fake-audio')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    mock_tts_model.get_state_for_audio_prompt.return_value = {'fake': 'state'}
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        # Simulate the user starting the server with --model-path on Windows.
        service.load_model(
            model_path=r'C:\PocketTTS-Server\model\languages\english\english.yaml',
            quantize=False,
        )

    with patch('app.services.engine.save_voice_state') as mock_export:
        state = service.get_voice_state('Aadi')

    assert state == {'fake': 'state'}
    mock_export.assert_called_once()
    target_path = mock_export.call_args.args[1]
    name = target_path.name if hasattr(target_path, 'name') else str(target_path).rsplit('/', 1)[-1]
    # The filename must contain no characters disallowed in Windows filenames.
    assert not any(c in name for c in r'\/:*?"<>|'), (
        f'cache filename {name!r} contains path-illegal chars'
    )
    # Stem prefix preserved; suffix is .safetensors.
    assert name.startswith('Aadi.')
    assert name.endswith('.safetensors')


@patch('app.services.engine._ensure_pocket_tts')
def test_get_voice_state_tolerates_safetensor_serialize_error(
    _ensure, tmp_path, monkeypatch, mock_tts_model
):
    """Issue #13: SafetensorError does not inherit from OSError, so a serialize
    failure used to bubble up and break voice loading entirely. Cache writes
    are best-effort: any failure must be logged and the voice must still load."""
    from safetensors import SafetensorError

    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    (voices / 'emma.wav').write_bytes(b'fake-audio')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    mock_tts_model.get_state_for_audio_prompt.return_value = {'fake': 'state'}
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english', quantize=False)

    with patch('app.services.engine.save_voice_state') as mock_export:
        mock_export.side_effect = SafetensorError('I/O error: simulated failure')
        # Must NOT raise — caching is best-effort.
        state = service.get_voice_state('emma')

    assert state == {'fake': 'state'}


@patch('app.services.engine._ensure_pocket_tts')
def test_save_cloned_state_failure_logs_traceback(
    _ensure, tmp_path, monkeypatch, mock_tts_model, caplog
):
    """Cache write failures must include the traceback in logs (via exc_info)
    so the underlying cause stays diagnosable even though the warning is swallowed."""
    import logging

    from safetensors import SafetensorError

    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    (voices / 'emma.wav').write_bytes(b'fake-audio')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    mock_tts_model.get_state_for_audio_prompt.return_value = {'fake': 'state'}
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english', quantize=False)

    with patch('app.services.engine.save_voice_state') as mock_export:
        mock_export.side_effect = SafetensorError('I/O error: simulated failure')
        with caplog.at_level(logging.WARNING, logger='PocketTTS.engine'):
            service.get_voice_state('emma')

    cache_warnings = [r for r in caplog.records if 'Could not save voice cache' in r.message]
    assert cache_warnings, 'expected a warning about the failed cache save'
    # exc_info must be set so the traceback is captured.
    assert cache_warnings[0].exc_info is not None


@patch('app.services.engine._ensure_pocket_tts')
def test_get_voice_state_regenerates_when_source_changed(
    _ensure, tmp_path, monkeypatch, mock_tts_model
):
    import torch

    from app.services.voice_cache import save_voice_state

    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (voices / 'emma.wav').write_bytes(b'old-audio')
    save_voice_state(
        {'m': {'x': torch.zeros(1)}},
        cache / 'emma.english_2026-10.safetensors',
        source=voices / 'emma.wav',
    )
    (voices / 'emma.wav').write_bytes(b'new-audio')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    mock_tts_model.get_state_for_audio_prompt.return_value = {'fresh': 'state'}
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english', quantize=False)

    with patch('app.services.engine.save_voice_state') as mock_export:
        state = service.get_voice_state('emma')

    assert state == {'fresh': 'state'}
    # Should have called get_state_for_audio_prompt with the .wav file, not the stale cache
    call_arg = mock_tts_model.get_state_for_audio_prompt.call_args.args[0]
    assert str(call_arg).endswith('emma.wav')
    mock_export.assert_called_once()


@patch('app.services.engine._ensure_pocket_tts')
def test_get_voice_state_stem_with_dot_regenerates_correctly(
    _ensure, tmp_path, monkeypatch, mock_tts_model
):
    """A voice stem containing dots (e.g. 'John.Doe') must be parsed via the
    known_model_tags helper so the staleness check finds the right source
    file. Naive split('.', 1)[0] would yield 'John' and miss 'John.Doe.wav'."""
    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (cache / 'John.Doe.english_2026-10.safetensors').write_bytes(b'old')  # unstamped: stale
    (voices / 'John.Doe.wav').write_bytes(b'new-audio')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    mock_tts_model.get_state_for_audio_prompt.return_value = {'fresh': 'state'}
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english', quantize=False)

    with patch('app.services.engine.save_voice_state'):
        service.get_voice_state('John.Doe')

    call_arg = mock_tts_model.get_state_for_audio_prompt.call_args.args[0]
    assert str(call_arg).endswith('John.Doe.wav')


@patch('app.services.engine._ensure_pocket_tts')
def test_get_voice_state_reencodes_unstamped_cache(
    _ensure, tmp_path, monkeypatch, mock_tts_model, caplog
):
    """A 3.x cache is unstamped: it must be re-encoded from its audio, and one without
    audio must still be served as cached, with a warning."""
    import logging

    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (voices / 'emma.wav').write_bytes(b'audio')
    (cache / 'emma.english_2026-04.safetensors').write_bytes(b'3.x state')
    (cache / 'orphan.english_2026-04.safetensors').write_bytes(b'3.x state')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    mock_tts_model.get_state_for_audio_prompt.return_value = {'fresh': 'state'}
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english_2026-04', quantize=False)

    with patch('app.services.engine.save_voice_state') as mock_save:
        service.get_voice_state('emma')
        assert str(mock_tts_model.get_state_for_audio_prompt.call_args.args[0]).endswith('emma.wav')
        assert str(mock_save.call_args.args[1]).endswith('emma.english_2026-04.safetensors')

        mock_save.reset_mock()
        with caplog.at_level(logging.WARNING, logger='PocketTTS.engine'):
            service.get_voice_state('orphan')
        assert str(mock_tts_model.get_state_for_audio_prompt.call_args.args[0]).endswith(
            'orphan.english_2026-04.safetensors'
        )
        mock_save.assert_not_called()
    assert any('no source audio' in r.message for r in caplog.records)


@patch('app.services.engine._ensure_pocket_tts')
def test_get_voice_state_keeps_cache_of_unchanged_audio(
    _ensure, tmp_path, monkeypatch, mock_tts_model, caplog
):
    """Same audio, fresh mtime (an image rebuild): served from the cache, no re-encode."""
    import logging
    import os
    import time

    import torch

    from app.services.voice_cache import save_voice_state

    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (voices / 'emma.wav').write_bytes(b'audio')
    cached = cache / 'emma.english_2026-04.safetensors'
    save_voice_state({'m': {'x': torch.zeros(1)}}, cached, source=voices / 'emma.wav')
    os.utime(cached, (time.time() - 100, time.time() - 100))
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english_2026-04', quantize=False)

    with (
        patch('app.services.engine.save_voice_state') as mock_save,
        caplog.at_level(logging.WARNING),
    ):
        service.get_voice_state('emma')
    mock_tts_model.get_state_for_audio_prompt.assert_called_once_with(str(cached))
    mock_save.assert_not_called()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@patch('app.services.engine._ensure_pocket_tts')
def test_list_voices_collapses_per_stem(_ensure, tmp_path, monkeypatch, mock_tts_model):
    voices = tmp_path / 'voices'
    voices.mkdir()
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (voices / 'emma.wav').write_bytes(b'a')
    (voices / 'emma.safetensors').write_bytes(b'a')
    (cache / 'emma.english_2026-10.safetensors').write_bytes(b'a')
    (cache / 'emma.german_24l.safetensors').write_bytes(b'a')
    (voices / 'morgan.mp3').write_bytes(b'a')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))

    service = TTSEngine()
    service.set_voices_dir(str(voices))
    with patch('app.services.engine.TTSModel') as MockModel:
        MockModel.load_model.return_value = mock_tts_model
        service.load_model(language='english', quantize=False)

    voices_list = service.list_voices()
    custom_ids = [v['id'] for v in voices_list if v['type'] == 'custom']
    assert custom_ids == ['emma', 'morgan']
