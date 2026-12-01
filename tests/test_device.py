"""Tests for running on CUDA and switching device by restart."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from app import create_app
from app.config import Config
from app.services.tts import TTSService, _to_device


@pytest.fixture
def device_file(tmp_path, monkeypatch):
    f = tmp_path / 'device'
    monkeypatch.setattr(Config, 'DEVICE_FILE', str(f))
    monkeypatch.setattr(Config, 'DEVICE', 'cpu')
    return f


def test_requested_device_prefers_file_over_env(device_file, monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE', 'cuda')
    assert Config.requested_device() == 'cuda'
    device_file.write_text('cpu\n')
    assert Config.requested_device() == 'cpu'
    device_file.write_text('tpu\n')  # invalid values are ignored
    assert Config.requested_device() == 'cuda'


def test_requested_device_rejects_unknown_env(monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE_FILE', None)
    monkeypatch.setattr(Config, 'DEVICE', 'metal')
    assert Config.requested_device() == 'cpu'


@patch('app.services.tts._ensure_pocket_tts')
def test_cuda_load_moves_model_and_drops_int8(_ensure, device_file, mock_tts_model):
    device_file.write_text('cuda\n')
    mock_tts_model.to.return_value = mock_tts_model
    with (
        patch('app.services.tts.TTSModel') as MockModel,
        patch('torch.cuda.is_available', return_value=True),
    ):
        MockModel.load_model.return_value = mock_tts_model
        service = TTSService()
        service.load_model(language='english', quantize=True)
    MockModel.load_model.assert_called_once_with(language='english', quantize=False)
    mock_tts_model.to.assert_called_once_with('cuda')
    assert service._device == 'cuda'


@patch('app.services.tts._ensure_pocket_tts')
def test_cuda_without_gpu_falls_back_to_cpu(_ensure, device_file, mock_tts_model, monkeypatch):
    device_file.write_text('cuda\n')
    monkeypatch.setattr(Config, 'CPU_THREADS', 3)
    with (
        patch('app.services.tts.TTSModel') as MockModel,
        patch('torch.cuda.is_available', return_value=False),
        patch('torch.set_num_threads') as set_threads,
    ):
        MockModel.load_model.return_value = mock_tts_model
        service = TTSService()
        service.load_model(language='english', quantize=True)
    MockModel.load_model.assert_called_once_with(language='english', quantize=True)
    mock_tts_model.to.assert_not_called()
    set_threads.assert_called_once_with(3)
    assert service._device == 'cpu'


def test_to_device_walks_nested_state():
    state = {'a': {'k': torch.zeros(2)}, 'b': [torch.ones(1), 3], 'c': 'x'}
    out = _to_device(state, 'cpu')
    assert torch.equal(out['a']['k'], torch.zeros(2)) and out['b'][1] == 3 and out['c'] == 'x'


def test_switch_writes_file_and_restarts(device_file):
    service = TTSService()
    service._device = 'cpu'
    with patch('torch.cuda.is_available', return_value=True), patch('threading.Timer') as timer:
        assert service.request_device('cuda') == 'switching'
    assert device_file.read_text().strip() == 'cuda'
    assert service._loading is True
    timer.return_value.start.assert_called_once()
    # The restart waits for the generation lock, then re-execs.
    restart = timer.call_args[0][1]
    with patch('os.execv') as execv:
        restart()
    execv.assert_called_once()


def test_switch_to_current_device_is_a_noop(device_file):
    service = TTSService()
    service._device = 'cpu'
    with patch('threading.Timer') as timer:
        assert service.request_device('cpu') == 'unchanged'
    timer.assert_not_called()
    assert service._loading is False


def test_switch_to_unusable_cuda_does_not_loop(device_file):
    service = TTSService()
    service._device = 'cpu'
    with patch('torch.cuda.is_available', return_value=False), patch('threading.Timer') as timer:
        assert service.request_device('cuda') == 'unchanged'
    timer.assert_not_called()


def test_switch_disabled_without_device_file(monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE_FILE', None)
    with pytest.raises(RuntimeError):
        TTSService().request_device('cuda')


def test_switch_refused_while_reloading(device_file):
    service = TTSService()
    service._loading = True
    assert service.request_device('cuda') == 'busy'


@pytest.fixture
def client():
    return create_app().test_client()


@pytest.fixture
def svc():
    import app.services.tts as tts_module

    service = MagicMock()
    service.is_loaded = True
    service._device = 'cpu'
    service._loading = False
    tts_module._tts_service = service
    yield service
    tts_module._tts_service = None


def test_get_device(client, svc, device_file):
    device_file.write_text('cuda\n')
    body = client.get('/v1/device').get_json()
    assert body == {'device': 'cpu', 'requested': 'cuda', 'switching': False, 'switchable': True}


@pytest.mark.parametrize('result,code', [('switching', 202), ('unchanged', 200), ('busy', 409)])
def test_post_device_codes(client, svc, result, code):
    svc.request_device.return_value = result
    assert client.post('/v1/device', json={'device': 'cuda'}).status_code == code


def test_post_device_validates(client, svc):
    assert client.post('/v1/device', json={'device': 'gpu'}).status_code == 400
    svc.request_device.side_effect = RuntimeError('disabled')
    assert client.post('/v1/device', json={'device': 'cpu'}).status_code == 403
