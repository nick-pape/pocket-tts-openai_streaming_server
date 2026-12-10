"""Tests for running on CUDA and switching device at runtime."""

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


def test_switch_moves_model_and_voices_in_process(device_file):
    service = TTSService()
    service._device = 'cpu'
    service.model = MagicMock()
    service.model.to.return_value = service.model
    service.voice_cache['v'] = {'k': torch.zeros(2)}
    with patch('torch.cuda.is_available', return_value=True), patch('threading.Thread') as thread:
        assert service.request_device('cuda') == 'switching'
    assert device_file.read_text().strip() == 'cuda'
    assert service._switching is True and service._loading is False
    target = thread.call_args.kwargs['target']
    with patch('app.services.tts._to_device', side_effect=lambda s, d, *a: ('moved', d)):
        target(*thread.call_args.kwargs['args'])
    service.model.to.assert_called_once_with('cuda')
    assert service.voice_cache['v'] == ('moved', 'cuda')
    assert service._device == 'cuda' and service._switching is False


def test_switch_to_cpu_frees_cuda_cache_and_sets_threads(device_file, monkeypatch):
    monkeypatch.setattr(Config, 'CPU_THREADS', 4)
    service = TTSService()
    service._device = 'cuda'
    service.model = MagicMock()
    service.model.to.return_value = service.model
    with (
        patch('torch.cuda.is_initialized', return_value=True),
        patch('torch.cuda.empty_cache') as empty,
        patch('torch.set_num_threads') as threads,
    ):
        service._move_to('cpu')
    empty.assert_called_once()
    threads.assert_called_once_with(4)
    assert service._device == 'cpu'


def test_failed_switch_stays_on_previous_device(device_file):
    service = TTSService()
    service._device = 'cpu'
    service.model = MagicMock()
    service.model.to.side_effect = [RuntimeError('CUDA out of memory'), service.model]
    service._move_to('cuda')
    assert [c.args[0] for c in service.model.to.call_args_list] == ['cuda', 'cpu']
    assert service._device == 'cpu' and service._switching is False


def test_switch_refused_while_switching(device_file):
    service = TTSService()
    service._switching = True
    assert service.request_device('cuda') == 'busy'


def test_quantized_model_cannot_move_to_the_gpu(device_file):
    service = TTSService()
    service._device = 'cpu'
    service._active = {'source': 'language', 'value': 'english', 'quantize': True}
    with patch('torch.cuda.is_available', return_value=True):
        with pytest.raises(RuntimeError, match='int8'):
            service.request_device('cuda')
        assert service.request_device('cpu') == 'unchanged'
    assert service._switching is False
    assert device_file.read_text() == 'cpu\n'


def test_generation_moves_a_stale_voice_state(device_file):
    service = TTSService()
    service._device = 'cpu'
    service._model_loaded = True
    service.model = MagicMock()
    with patch('app.services.tts._to_device', side_effect=lambda s, d, *a: ('moved', d)):
        service.generate_audio({'k': 1}, 'hi')
    service.model.generate_audio.assert_called_once_with(('moved', 'cpu'), 'hi')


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
    service._switching = False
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


class _Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = torch.nn.Linear(4, 4)
        self.out_proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.out_proj(self.in_proj(x))


def test_set_precision_casts_layers_and_keeps_float32_around_them():
    from app.services.tts import _set_precision

    model = torch.nn.Sequential(_Attn(), torch.nn.LayerNorm(4), torch.nn.Linear(4, 2))
    _set_precision(model, torch.bfloat16)
    assert model[0].in_proj.weight.dtype == torch.bfloat16
    assert model[2].weight.dtype == torch.bfloat16
    assert model[1].weight.dtype == torch.float32  # norms stay float32
    # attention q/k/v (in_proj output) stay in bf16, every other layer hands float32 on
    assert model[0].in_proj(torch.ones(1, 4)).dtype == torch.bfloat16
    assert model(torch.ones(1, 4)).dtype == torch.float32
    _set_precision(model, torch.float32)  # back, hooks are not stacked twice
    assert model[2].weight.dtype == torch.float32
    assert len(model[2]._forward_pre_hooks) == 1


@pytest.mark.parametrize(
    'value,expected',
    [
        ('bfloat16', torch.bfloat16),
        ('fp16', torch.float16),
        ('float32', torch.float32),
        ('nonsense', torch.float32),
    ],
)
def test_gpu_dtype(monkeypatch, value, expected):
    from app.services.tts import _gpu_dtype

    monkeypatch.setattr(Config, 'GPU_DTYPE', value)
    assert _gpu_dtype() == expected


def test_to_device_casts_only_floating_tensors():
    out = _to_device(
        {'k': torch.zeros(2), 'pos': torch.zeros(2, dtype=torch.long)}, 'cpu', torch.bfloat16
    )
    assert out['k'].dtype == torch.bfloat16 and out['pos'].dtype == torch.long
