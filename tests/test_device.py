"""Tests for device names, running on CUDA, and the /v1/device routes."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from app import create_app
from app.config import Config, parse_gpus
from app.services.engine import TTSEngine, _to_device

UUID_2000 = 'GPU-042734d0-f43c-04fc-33c3-01f12bbfdc7a'
UUID_4500 = 'GPU-cf52f0f6-9d48-3947-90af-8790c6b0c1bd'


@pytest.fixture
def device_file(tmp_path, monkeypatch):
    f = tmp_path / 'device'
    monkeypatch.setattr(Config, 'DEVICE_FILE', str(f))
    monkeypatch.setattr(Config, 'DEVICE', 'cpu')
    monkeypatch.setattr(Config, 'GPUS', '')
    return f


@pytest.fixture
def gpus(monkeypatch):
    monkeypatch.setattr(Config, 'GPUS', f'Pro2000={UUID_2000}, pro4500={UUID_4500}')


# ── device names ───────────────────────────────────────────────────────────────


def test_parse_gpus_keeps_order_and_lowercases_names():
    assert parse_gpus(f'Pro2000={UUID_2000}, pro4500={UUID_4500},') == {
        'pro2000': UUID_2000,
        'pro4500': UUID_4500,
    }
    assert parse_gpus('') == {}


@pytest.mark.parametrize(
    'spec', ['pro2000', 'pro2000=', '=GPU-x', 'cpu=GPU-x', 'cuda=GPU-x', 'a=GPU-x,A=GPU-y']
)
def test_parse_gpus_rejects_malformed_entries(spec):
    with pytest.raises(ValueError):
        parse_gpus(spec)


def test_device_names_with_gpus(gpus):
    assert Config.device_names() == ['cpu', 'cuda', 'pro2000', 'pro4500']
    assert Config.canonical_device('cuda') == 'pro2000'  # the first listed
    assert Config.canonical_device(' PRO4500\n') == 'pro4500'
    assert Config.canonical_device('cpu') == 'cpu'
    assert Config.canonical_device('pro6000') is None
    assert Config.canonical_device(None) is None
    assert Config.visible_devices('cpu') == ''
    assert Config.visible_devices('pro4500') == UUID_4500


def test_device_names_without_gpus_are_the_old_ones(device_file):
    assert Config.device_names() == ['cpu', 'cuda']
    assert Config.canonical_device('cuda') == 'cuda'
    assert Config.canonical_device('pro2000') is None
    assert Config.visible_devices('cuda') is None  # CUDA_VISIBLE_DEVICES left alone
    assert Config.visible_devices('cpu') == ''


def test_requested_device_prefers_file_over_env(device_file, monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE', 'cuda')
    assert Config.requested_device() == 'cuda'
    device_file.write_text('cpu\n')
    assert Config.requested_device() == 'cpu'
    device_file.write_text('tpu\n')  # invalid values are ignored
    assert Config.requested_device() == 'cuda'


def test_requested_device_names(device_file, gpus, monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE', 'pro4500')
    assert Config.requested_device() == 'pro4500'
    device_file.write_text('cuda\n')
    assert Config.requested_device() == 'pro2000'
    device_file.write_text('pro6000\n')  # no longer listed
    assert Config.requested_device() == 'pro4500'


def test_requested_device_rejects_unknown_env(monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE_FILE', None)
    monkeypatch.setattr(Config, 'DEVICE', 'metal')
    assert Config.requested_device() == 'cpu'


# ── the engine on CUDA (in the worker) ─────────────────────────────────────────


@patch('app.services.engine._ensure_pocket_tts')
def test_cuda_load_moves_model_and_drops_int8(_ensure, mock_tts_model):
    mock_tts_model.to.return_value = mock_tts_model
    with (
        patch('app.services.engine.TTSModel') as MockModel,
        patch('torch.cuda.is_available', return_value=True),
    ):
        MockModel.load_model.return_value = mock_tts_model
        engine = TTSEngine()
        engine.load_model(language='english', quantize=True, device='cuda')
    MockModel.load_model.assert_called_once_with(language='english', quantize=False)
    mock_tts_model.to.assert_called_once_with('cuda')
    assert engine._device == 'cuda'
    assert engine._active['quantize'] is False


@patch('app.services.engine._ensure_pocket_tts')
def test_cuda_without_gpu_falls_back_to_cpu(_ensure, mock_tts_model, monkeypatch):
    monkeypatch.setattr(Config, 'CPU_THREADS', 3)
    with (
        patch('app.services.engine.TTSModel') as MockModel,
        patch('torch.cuda.is_available', return_value=False),
        patch('torch.set_num_threads') as set_threads,
    ):
        MockModel.load_model.return_value = mock_tts_model
        engine = TTSEngine()
        engine.load_model(language='english', quantize=True, device='cuda')
    MockModel.load_model.assert_called_once_with(language='english', quantize=True)
    mock_tts_model.to.assert_not_called()
    set_threads.assert_called_once_with(3)
    assert engine._device == 'cpu'


@patch('app.services.engine._ensure_pocket_tts')
def test_cpu_load_never_asks_for_cuda(_ensure, mock_tts_model):
    with (
        patch('app.services.engine.TTSModel') as MockModel,
        patch('torch.cuda.is_available') as available,
    ):
        MockModel.load_model.return_value = mock_tts_model
        TTSEngine().load_model(language='english')
    available.assert_not_called()


def test_to_device_walks_nested_state():
    state = {'a': {'k': torch.zeros(2)}, 'b': [torch.ones(1), 3], 'c': 'x'}
    out = _to_device(state, 'cpu')
    assert torch.equal(out['a']['k'], torch.zeros(2)) and out['b'][1] == 3 and out['c'] == 'x'


def test_to_device_casts_only_floating_tensors():
    out = _to_device(
        {'k': torch.zeros(2), 'pos': torch.zeros(2, dtype=torch.long)}, 'cpu', torch.bfloat16
    )
    assert out['k'].dtype == torch.bfloat16 and out['pos'].dtype == torch.long


class _Attn(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = torch.nn.Linear(4, 4)
        self.out_proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.out_proj(self.in_proj(x))


def test_set_precision_casts_layers_and_keeps_float32_around_them():
    from app.services.engine import _set_precision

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
    from app.services.engine import _gpu_dtype

    monkeypatch.setattr(Config, 'GPU_DTYPE', value)
    assert _gpu_dtype() == expected


# ── /v1/device ─────────────────────────────────────────────────────────────────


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
    service._restarting = False
    tts_module._tts_service = service
    yield service
    tts_module._tts_service = None


def test_get_device(client, svc, device_file):
    device_file.write_text('cuda\n')
    body = client.get('/v1/device').get_json()
    assert body == {'device': 'cpu', 'requested': 'cuda', 'switching': False, 'switchable': True}


def test_get_device_names(client, svc, device_file, gpus):
    svc._device = 'pro4500'
    svc._restarting = True
    device_file.write_text('cuda\n')
    body = client.get('/v1/device').get_json()
    assert body == {
        'device': 'pro4500',
        'requested': 'pro2000',
        'switching': True,
        'switchable': True,
    }


@pytest.mark.parametrize('result,code', [('switching', 202), ('unchanged', 200), ('busy', 409)])
def test_post_device_codes(client, svc, device_file, result, code):
    svc.request_device.return_value = result
    assert client.post('/v1/device', json={'device': 'cuda'}).status_code == code


def test_post_device_resolves_names(client, svc, device_file, gpus):
    svc.request_device.return_value = 'switching'
    resp = client.post('/v1/device', json={'device': 'CUDA'})
    assert resp.status_code == 202 and resp.get_json()['device'] == 'pro2000'
    svc.request_device.assert_called_once_with('pro2000')


def test_post_device_validates(client, svc, device_file, gpus):
    resp = client.post('/v1/device', json={'device': 'gpu'})
    assert resp.status_code == 400
    assert resp.get_json()['available'] == ['cpu', 'cuda', 'pro2000', 'pro4500']
    assert client.post('/v1/device', json={'device': 7}).status_code == 400
    assert client.post('/v1/device', json=['cpu']).status_code == 400
    svc.request_device.side_effect = RuntimeError('disabled')
    assert client.post('/v1/device', json={'device': 'cpu'}).status_code == 403


def test_post_device_names_need_gpus(client, svc, device_file):
    assert client.post('/v1/device', json={'device': 'pro2000'}).status_code == 400
