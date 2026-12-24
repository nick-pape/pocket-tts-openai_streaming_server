"""Tests for /v1/model routes."""

from unittest.mock import MagicMock

import pytest

from app import create_app
from app.config import Config


@pytest.fixture
def app():
    return create_app()


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def mock_tts_service():
    """Install a mock TTSService for route tests."""
    import app.services.tts as tts_module

    service = MagicMock()
    service.is_loaded = True
    service.sample_rate = 24000
    service.device = 'cpu'
    service.voices_dir = None
    service._active = {'source': 'language', 'value': 'english', 'quantize': False}
    service._boot_active = {'source': 'language', 'value': 'english', 'quantize': False}
    service._loading = False
    service._last_reload_error = None
    service._loading_target = None
    service.validate_voice.return_value = (True, 'ok')
    tts_module._tts_service = service
    yield service
    tts_module._tts_service = None


def test_get_model_returns_active_state(client, mock_tts_service):
    resp = client.get('/v1/model')
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['active'] == {'source': 'language', 'value': 'english', 'quantize': False}
    assert body['boot'] == {'source': 'language', 'value': 'english', 'quantize': False}
    assert body['differs_from_boot'] is False
    assert body['loading'] is False
    assert body['model_path_locked'] is False
    assert 'english' in body['available_languages']
    assert body['available_languages'] == list(Config.SUPPORTED_LANGUAGES)
    assert 'server_version' in body
    assert 'pocket_tts_version' in body


def test_get_model_reports_differs_from_boot(client, mock_tts_service):
    mock_tts_service._active = {'source': 'language', 'value': 'german_24l', 'quantize': True}
    resp = client.get('/v1/model')
    assert resp.get_json()['differs_from_boot'] is True


def test_get_model_reports_model_path_locked(client, mock_tts_service):
    mock_tts_service._boot_active = {'source': 'model_path', 'value': '/x.yaml', 'quantize': False}
    mock_tts_service._active = mock_tts_service._boot_active
    resp = client.get('/v1/model')
    assert resp.get_json()['model_path_locked'] is True


def test_post_model_returns_202_and_starts_load(client, mock_tts_service):
    resp = client.post('/v1/model', json={'language': 'german_24l', 'quantize': True})
    assert resp.status_code == 202
    body = resp.get_json()
    assert body['loading_target'] == {'value': 'german_24l', 'quantize': True}
    mock_tts_service.reload_model_async.assert_called_once_with(
        language='german_24l',
        quantize=True,
    )


def test_post_model_rejects_unknown_language(client, mock_tts_service):
    resp = client.post('/v1/model', json={'language': 'klingon', 'quantize': False})
    assert resp.status_code == 400
    assert 'klingon' in resp.get_json()['error']


def test_post_model_409_when_already_loading(client, mock_tts_service):
    """Route relies on reload_model_async's atomic claim returning False
    when a reload is already in progress, not on its own pre-check."""
    mock_tts_service.reload_model_async.return_value = False
    resp = client.post('/v1/model', json={'language': 'german_24l', 'quantize': False})
    assert resp.status_code == 409


def test_post_model_403_when_model_path_locked(client, mock_tts_service):
    mock_tts_service._boot_active = {'source': 'model_path', 'value': '/x', 'quantize': False}
    resp = client.post('/v1/model', json={'language': 'german_24l', 'quantize': False})
    assert resp.status_code == 403


def test_post_model_400_on_missing_language(client, mock_tts_service):
    resp = client.post('/v1/model', json={'quantize': True})
    assert resp.status_code == 400


def test_post_model_400_on_empty_body(client, mock_tts_service):
    resp = client.post('/v1/model', json={})
    assert resp.status_code == 400


def test_post_model_400_on_non_dict_body(client, mock_tts_service):
    """A JSON value that isn't an object (e.g. a number, string, list) must be
    rejected without raising AttributeError on .get()."""
    resp = client.post('/v1/model', data='42', content_type='application/json')
    assert resp.status_code == 400
    assert 'object' in resp.get_json()['error'].lower()


def test_speech_400_on_non_dict_body(client, mock_tts_service):
    resp = client.post('/v1/audio/speech', data='"hello"', content_type='application/json')
    assert resp.status_code == 400
    assert 'object' in resp.get_json()['error'].lower()


def test_post_model_400_on_non_bool_quantize(client, mock_tts_service):
    """JSON booleans only — string 'false' would be truthy under bool() coercion."""
    resp = client.post('/v1/model', json={'language': 'german_24l', 'quantize': 'false'})
    assert resp.status_code == 400
    assert 'boolean' in resp.get_json()['error'].lower()


def test_post_model_accepts_omitted_quantize(client, mock_tts_service):
    """Omitted quantize defaults to False without triggering the type check."""
    resp = client.post('/v1/model', json={'language': 'german_24l'})
    assert resp.status_code == 202
    mock_tts_service.reload_model_async.assert_called_once_with(
        language='german_24l', quantize=False
    )


def test_speech_returns_503_while_the_worker_restarts(client, mock_tts_service):
    from app.services.worker import WorkerUnavailable

    mock_tts_service.get_voice_state.side_effect = WorkerUnavailable(
        'The TTS worker is restarting; retry shortly.'
    )
    resp = client.post('/v1/audio/speech', json={'input': 'hi', 'voice': 'alba'})
    assert resp.status_code == 503
    assert resp.headers['Retry-After'] == '2'
    assert 'restarting' in resp.get_json()['error'].lower()


def test_speech_is_served_during_a_reload(client, mock_tts_service, monkeypatch):
    """The old worker serves requests until the new model's worker is ready."""
    import io

    import app.routes as routes_module

    mock_tts_service._loading = True
    mock_tts_service.get_voice_state.return_value = 'alba'
    mock_tts_service.generate_audio.return_value = MagicMock()
    monkeypatch.setattr(routes_module, 'convert_audio', lambda *a, **k: io.BytesIO(b'\x00' * 16))
    resp = client.post('/v1/audio/speech', json={'input': 'hi', 'voice': 'alba'})
    assert resp.status_code == 200


def test_speech_voice_load_error_is_400(client, mock_tts_service):
    mock_tts_service.get_voice_state.side_effect = ValueError('Voice could not be loaded: nope')
    resp = client.post('/v1/audio/speech', json={'input': 'hi', 'voice': 'emma'})
    assert resp.status_code == 400
    assert resp.get_json()['error'] == 'Voice could not be loaded: nope'


@pytest.mark.parametrize(
    ('stream', 'default', 'streams'),
    [(None, True, True), (None, False, False), (False, True, False), (True, False, True)],
)
def test_explicit_stream_overrides_stream_default(
    client, mock_tts_service, monkeypatch, stream, default, streams
):
    import app.routes as routes_module

    client.application.config['STREAM_DEFAULT'] = default
    calls = []
    monkeypatch.setattr(
        routes_module, '_stream_audio', lambda *a, **k: calls.append('stream') or 'x'
    )
    monkeypatch.setattr(
        routes_module, '_generate_file', lambda *a, **k: calls.append('file') or 'x'
    )
    body = {'input': 'hi', 'voice': 'alba', 'response_format': 'pcm'}
    if stream is not None:
        body['stream'] = stream
    client.post('/v1/audio/speech', json=body)
    assert calls == ['stream' if streams else 'file']


def test_health_includes_active_model(client, mock_tts_service):
    resp = client.get('/health')
    body = resp.get_json()
    assert body['active_model'] == {
        'source': 'language',
        'value': 'english',
        'quantize': False,
    }


def test_home_passes_versions_to_template(client, mock_tts_service):
    resp = client.get('/')
    assert resp.status_code == 200
    html = resp.data.decode()
    assert 'data-server-version=' in html


# ── /v1/audio/speech `speed` parameter ─────────────────────────────────────


def test_speech_rejects_non_numeric_speed(client, mock_tts_service):
    resp = client.post(
        '/v1/audio/speech',
        json={'input': 'hi', 'voice': 'alba', 'speed': 'fast'},
    )
    assert resp.status_code == 400
    assert 'speed' in resp.get_json()['error'].lower()


def test_speech_rejects_speed_below_min(client, mock_tts_service):
    resp = client.post(
        '/v1/audio/speech',
        json={'input': 'hi', 'voice': 'alba', 'speed': 0.1},
    )
    assert resp.status_code == 400
    assert 'between' in resp.get_json()['error'].lower()


def test_speech_rejects_speed_above_max(client, mock_tts_service):
    resp = client.post(
        '/v1/audio/speech',
        json={'input': 'hi', 'voice': 'alba', 'speed': 10},
    )
    assert resp.status_code == 400
    assert 'between' in resp.get_json()['error'].lower()


def test_speech_default_speed_does_not_invoke_atempo(client, mock_tts_service, monkeypatch):
    """Sanity check: the default code path (speed omitted, or speed=1.0) must
    not call into the new ffmpeg helper. Guards against perf regressions on
    the hot path."""
    import app.routes as routes_module
    import app.services.audio as audio_module

    called = []

    def boom(*args, **kwargs):
        called.append(True)
        raise AssertionError('apply_atempo_buffer must not run when speed=1.0')

    monkeypatch.setattr(audio_module, 'apply_atempo_buffer', boom)
    monkeypatch.setattr(routes_module, 'apply_atempo_buffer', boom)

    # Stub generate_audio + convert_audio so the request completes without
    # touching pocket-tts or torchaudio.
    import io

    mock_tts_service.get_voice_state.return_value = {}
    mock_tts_service.generate_audio.return_value = MagicMock()
    monkeypatch.setattr(routes_module, 'convert_audio', lambda *a, **k: io.BytesIO(b'\x00' * 16))

    # speed omitted
    resp = client.post('/v1/audio/speech', json={'input': 'hi', 'voice': 'alba'})
    assert resp.status_code == 200
    # speed explicitly 1.0
    resp = client.post('/v1/audio/speech', json={'input': 'hi', 'voice': 'alba', 'speed': 1.0})
    assert resp.status_code == 200

    assert called == []


def test_speech_ignores_speed_when_ffmpeg_missing(client, mock_tts_service, monkeypatch):
    """When ffmpeg is unavailable, a non-default `speed` degrades gracefully:
    serve normal-speed audio (HTTP 200, atempo never invoked) and emit a
    server-side warning, rather than failing the request."""
    import io

    import app.routes as routes_module
    import app.services.audio as audio_module

    monkeypatch.setattr(routes_module, 'ffmpeg_available', lambda: False)

    def boom(*args, **kwargs):
        raise AssertionError('atempo must not run when ffmpeg is missing')

    monkeypatch.setattr(routes_module, 'apply_atempo_buffer', boom)
    monkeypatch.setattr(audio_module, 'apply_atempo_buffer', boom)

    warnings = []
    monkeypatch.setattr(routes_module.logger, 'warning', lambda *a, **k: warnings.append(a))

    mock_tts_service.get_voice_state.return_value = {}
    mock_tts_service.generate_audio.return_value = MagicMock()
    monkeypatch.setattr(routes_module, 'convert_audio', lambda *a, **k: io.BytesIO(b'\x00' * 16))

    resp = client.post('/v1/audio/speech', json={'input': 'hi', 'voice': 'alba', 'speed': 2.0})
    assert resp.status_code == 200
    assert warnings, 'expected a server-side warning when ffmpeg is missing'
    assert 'ffmpeg' in warnings[0][0].lower()
