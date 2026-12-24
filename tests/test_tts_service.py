"""Tests for TTSService: routing to the worker, device switches, reloads and restarts.

Workers are fakes here (no process); tests/test_worker.py runs real worker processes.
"""

import itertools
import threading
import time

import numpy as np
import pytest

import app.services.tts as tts_module
from app.config import Config
from app.services.tts import TTSService
from app.services.worker import Retired, WorkerUnavailable

UUID = 'GPU-042734d0-f43c-04fc-33c3-01f12bbfdc7a'
_pids = itertools.count(1000)


class FakeWorker:
    """Stands in for WorkerHandle; appends what happens to it to a shared log."""

    def __init__(self, log, service, device, visible, config, fail=None, cuda=True):
        self.log, self.service = log, service
        self.device, self.visible_devices, self.config = device, visible, config
        self.fail, self.cuda = fail, cuda
        self.pid = next(_pids)
        self.exitcode = None
        self.info = {}
        self.calls = []
        self.stopped = False
        self.drain_seen = None  # the service's current worker when drain() ran

    def start(self):
        self.log.append(('start', self.device))

    def wait_ready(self, timeout):
        if self.fail:
            raise RuntimeError(self.fail)
        language, model_path = self.config.get('language'), self.config.get('model_path')
        source = 'model_path' if model_path else 'language' if language else 'default'
        gpu = self.device != 'cpu' and self.cuda
        self.info = {
            'cuda': gpu,
            'torch_device': 'cuda:0' if gpu else 'cpu',
            'sample_rate': 24000,
            'active': {
                'source': source,
                'value': model_path or language,
                'quantize': self.config.get('quantize', False) and not gpu,
            },
            'active_model': language or 'english_2026-10',
        }
        self.log.append(('ready', self.device))
        return self.info

    def drain(self, timeout):
        self.drain_seen = self.service._worker
        self.log.append(('drain', self.device))
        return True

    def stop(self):
        self.stopped = True
        self.log.append(('stop', self.device))

    def call(self, kind, payload):
        self.calls.append((kind, payload))
        if kind == 'voice' and payload['voice'] == 'missing':
            raise ValueError("Voice 'missing' could not be loaded: nope")
        if kind == 'generate':
            return np.zeros(4, dtype=np.float32)
        return None

    def stream(self, payload, stop):
        self.calls.append(('stream', payload))
        return (np.zeros(2, dtype=np.float32) for _ in range(3))


@pytest.fixture
def device_file(tmp_path, monkeypatch):
    f = tmp_path / 'device'
    monkeypatch.setattr(Config, 'DEVICE_FILE', str(f))
    monkeypatch.setattr(Config, 'DEVICE', 'cpu')
    monkeypatch.setattr(Config, 'GPUS', f'pro2000={UUID},pro4500=GPU-other')
    return f


class Workers(list):
    """The workers a TTSService started, in order, plus knobs for the next ones."""

    def __init__(self):
        super().__init__()
        self.log = []
        self.fail = []  # error messages for the next starts, in order
        self.cuda = True


@pytest.fixture
def workers(monkeypatch):
    made = Workers()

    def new_worker(self, device, config):
        fail = made.fail.pop(0) if made.fail else None
        visible = Config.visible_devices(device)
        worker = FakeWorker(made.log, self, device, visible, config, fail=fail, cuda=made.cuda)
        made.append(worker)
        return worker

    monkeypatch.setattr(TTSService, '_new_worker', new_worker)
    monkeypatch.setattr(tts_module, '_RESTART_FIRST_DELAY', 0.0)
    return made


@pytest.fixture
def service(device_file, workers):
    service = TTSService()
    service.load_model(language='english_2026-04')
    workers.log.clear()
    return service


def wait_for(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.005)


# ── boot ───────────────────────────────────────────────────────────────────────


def test_boot_starts_a_worker_on_the_requested_device(device_file, workers):
    device_file.write_text('pro2000\n')
    service = TTSService()
    service.load_model(language='english_2026-04', quantize=True)
    (worker,) = workers
    assert worker.device == 'pro2000' and worker.visible_devices == UUID
    assert worker.config['quantize'] is True  # the engine skips int8 on a GPU
    assert worker.config['allow_cpu_fallback'] is True
    assert service._device == 'pro2000' and service.is_loaded
    assert service.device == 'cuda:0'
    assert service._boot_active == service._active
    assert service._active == {'source': 'language', 'value': 'english_2026-04', 'quantize': False}


def test_boot_on_cpu_hides_every_gpu(device_file, workers):
    TTSService().load_model()
    assert workers[0].device == 'cpu' and workers[0].visible_devices == ''


def test_boot_without_gpu_names_leaves_cuda_visible_devices_alone(
    device_file, workers, monkeypatch
):
    """Backwards compatible: without POCKET_TTS_GPUS, 'cuda' is the old 'cuda'."""
    monkeypatch.setattr(Config, 'GPUS', '')
    device_file.write_text('cuda\n')
    service = TTSService()
    service.load_model()
    assert workers[0].device == 'cuda' and workers[0].visible_devices is None
    assert service._device == 'cuda'


def test_boot_falls_back_to_the_cpu_without_a_usable_gpu(device_file, workers):
    device_file.write_text('pro2000\n')
    workers.cuda = False
    service = TTSService()
    service.load_model()
    assert service._device == 'cpu' and workers[0].device == 'cpu'


def test_boot_failure_raises_and_ends_the_worker(device_file, workers):
    workers.fail.append('weights corrupted')
    with pytest.raises(RuntimeError, match='weights corrupted'):
        TTSService().load_model()
    assert workers[0].stopped


# ── requests ───────────────────────────────────────────────────────────────────


def test_requests_go_to_the_worker(service, workers):
    assert service.get_voice_state('alba') == 'alba'
    audio = service.generate_audio('alba', 'hi')
    assert audio.dtype.is_floating_point and audio.shape == (4,)
    chunks = list(service.generate_audio_stream('alba', 'hi'))
    assert len(chunks) == 3
    assert [c[0] for c in workers[0].calls] == ['voice', 'generate', 'stream']
    assert workers[0].calls[1][1] == {'voice': 'alba', 'text': 'hi'}


def test_voice_errors_stay_value_errors(service):
    with pytest.raises(ValueError, match='could not be loaded'):
        service.get_voice_state('missing')


def test_recent_voices_are_warmed_up_by_the_next_worker(service, workers):
    for voice in ('emma', 'bob', 'alba', 'zoe', 'emma'):
        service.get_voice_state(voice)
    assert service.request_device('pro2000') == 'switching'
    wait_for(lambda: not service._switching)
    assert workers[-1].config['warm_voices'] == ['emma', 'zoe', 'alba']


def test_a_request_retried_on_the_new_worker_after_a_switch_retired_the_old(service, workers):
    old = workers[0]

    def retired(kind, payload):
        service._worker = new  # what the switch did meanwhile
        raise Retired()

    new = FakeWorker(workers.log, service, 'pro2000', UUID, {})
    old.call = retired
    service.get_voice_state('alba')
    assert new.calls == [('voice', {'voice': 'alba'})]


def test_no_worker_means_unavailable(service):
    service._worker = None
    with pytest.raises(WorkerUnavailable):
        service.get_voice_state('alba')
    with pytest.raises(WorkerUnavailable):
        next(service.generate_audio_stream('alba', 'hi'))


# ── device switch ──────────────────────────────────────────────────────────────


def test_switch_starts_the_new_worker_before_ending_the_old(service, workers, device_file):
    old = workers[0]
    assert service.request_device('pro2000') == 'switching'
    assert device_file.read_text() == 'pro2000\n'
    wait_for(lambda: not service._switching)
    new = workers[1]
    assert workers.log == [
        ('start', 'pro2000'),
        ('ready', 'pro2000'),
        ('drain', 'cpu'),
        ('stop', 'cpu'),
    ]
    assert old.drain_seen is new  # new requests already went to the new worker
    assert new.visible_devices == UUID and new.config['allow_cpu_fallback'] is False
    assert service._worker is new and service._device == 'pro2000'
    assert old.stopped and not new.stopped


def test_switching_stays_true_until_the_old_worker_is_gone(service, workers):
    release = threading.Event()
    seen = []

    def slow_stop():
        seen.append(service._switching)
        release.wait(5)
        workers[0].stopped = True

    workers[0].stop = slow_stop
    service.request_device('pro2000')
    wait_for(lambda: seen)
    assert service._switching is True and service._device == 'pro2000'
    assert service.request_device('cpu') == 'busy'
    release.set()
    wait_for(lambda: not service._switching)


def test_cuda_means_the_first_listed_gpu(service, workers, device_file):
    assert service.request_device('cuda') == 'switching'
    wait_for(lambda: not service._switching)
    assert workers[1].device == 'pro2000' and workers[1].visible_devices == UUID
    assert device_file.read_text() == 'pro2000\n'
    assert service.request_device('PRO2000') == 'unchanged'


def test_switch_to_the_current_device_is_a_noop(service, workers):
    assert service.request_device('cpu') == 'unchanged'
    assert len(workers) == 1 and service._switching is False


def test_failed_switch_keeps_the_old_worker(service, workers):
    old = workers[0]
    workers.fail.append('CUDA out of memory')
    assert service.request_device('pro2000') == 'switching'
    wait_for(lambda: not service._switching)
    assert service._worker is old and service._device == 'cpu'
    assert not old.stopped and workers[1].stopped


def test_switch_refused_while_switching_or_reloading(service):
    service._switching = True
    assert service.request_device('pro2000') == 'busy'
    service._switching = False
    service._loading = True
    assert service.request_device('pro2000') == 'busy'


def test_switch_rejects_unknown_devices(service):
    with pytest.raises(ValueError, match='tpu'):
        service.request_device('tpu')


def test_switch_disabled_without_device_file(service, monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE_FILE', None)
    with pytest.raises(RuntimeError, match='DEVICE_FILE'):
        service.request_device('pro2000')


def test_an_int8_model_runs_full_precision_on_a_gpu_and_int8_back_on_the_cpu(device_file, workers):
    service = TTSService()
    service.load_model(language='english_2026-04', quantize=True)
    assert service._active['quantize'] is True
    service.request_device('pro2000')
    wait_for(lambda: not service._switching)
    assert service._active['quantize'] is False
    service.request_device('cpu')
    wait_for(lambda: not service._switching)
    assert service._active['quantize'] is True
    assert all(w.config['quantize'] for w in workers)


# ── worker died ────────────────────────────────────────────────────────────────


def test_a_worker_that_died_is_restarted_on_its_device(service, workers):
    service.request_device('pro2000')
    wait_for(lambda: not service._switching)
    dead = workers[-1]
    service._on_worker_exit(dead)
    wait_for(lambda: service.is_loaded)
    assert workers[-1] is not dead and workers[-1].device == 'pro2000'
    assert service._restarting is False and service._device == 'pro2000'
    service.get_voice_state('alba')


def test_requests_get_unavailable_until_the_restart(service, workers):
    workers.fail.extend(['CUDA error', 'CUDA error'])
    service._on_worker_exit(workers[0])
    with pytest.raises(WorkerUnavailable):
        service.get_voice_state('alba')
    wait_for(lambda: service.is_loaded)
    assert [w.stopped for w in workers[1:]] == [True, True, False]  # two failed tries


def test_a_restart_goes_to_the_device_chosen_meanwhile(service, workers):
    gate = threading.Event()
    real_new_worker = TTSService._new_worker

    def gated(self, device, config):
        gate.wait(5)
        return real_new_worker(self, device, config)

    service._new_worker = gated.__get__(service)
    service._on_worker_exit(workers[0])
    wait_for(lambda: service._restarting)
    assert service.request_device('pro2000') == 'switching'
    gate.set()
    wait_for(lambda: service.is_loaded)
    assert service._device == 'pro2000' and service._worker.device == 'pro2000'
    assert workers[1].device == 'cpu' and workers[1].stopped  # started before the request


def test_a_replaced_worker_exiting_is_no_crash(service, workers):
    service.request_device('pro2000')
    wait_for(lambda: not service._switching)
    service._on_worker_exit(workers[0])  # the old one, ended on purpose
    assert service._worker is workers[1] and not service._restarting


def test_the_old_worker_dying_mid_switch_is_replaced_by_the_new_one(service, workers):
    started = threading.Event()
    go = threading.Event()
    real_new_worker = TTSService._new_worker

    def gated(self, device, config):
        started.set()
        go.wait(5)
        return real_new_worker(self, device, config)

    service._new_worker = gated.__get__(service)
    service.request_device('pro2000')
    started.wait(5)
    service._on_worker_exit(workers[0])  # no restart: the switch brings a worker
    assert service._worker is None and not service._restarting
    go.set()
    wait_for(lambda: not service._switching)
    assert service._worker is workers[1] and service._device == 'pro2000'
    assert not service._restarting


def test_shutdown_ends_the_worker_without_a_restart(service, workers):
    service.shutdown()
    assert workers[0].stopped
    service._on_worker_exit(workers[0])
    assert not service._restarting and service._worker is None


# ── model reload ───────────────────────────────────────────────────────────────


def test_reload_replaces_the_worker_on_the_same_device(service, workers):
    service.reload_model(language='german_24l', quantize=True)
    assert workers.log == [('start', 'cpu'), ('ready', 'cpu'), ('drain', 'cpu'), ('stop', 'cpu')]
    assert workers[1].config['language'] == 'german_24l' and workers[1].config['quantize']
    assert service._active['value'] == 'german_24l'
    assert service._boot_active['value'] == 'english_2026-04'  # unchanged
    assert service._settings['language'] == 'german_24l'
    assert service._loading is False


def test_reload_failure_keeps_the_old_worker(service, workers):
    workers.fail.append('weights corrupted')
    with pytest.raises(RuntimeError, match='weights corrupted'):
        service.reload_model(language='german_24l', quantize=False)
    assert service._worker is workers[0] and not workers[0].stopped
    assert service._active['value'] == 'english_2026-04'
    assert service._loading is False


def test_reload_async_records_the_error(service, workers):
    workers.fail.append('weights corrupted')
    assert service.reload_model_async(language='german_24l', quantize=False) is True
    wait_for(lambda: not service._loading)
    assert 'weights corrupted' in service._last_reload_error


def test_reload_rejects_if_boot_used_model_path(device_file, workers):
    service = TTSService()
    service.load_model(model_path='/custom/x.yaml')
    with pytest.raises(RuntimeError, match='model_path'):
        service.reload_model(language='german_24l', quantize=False)


def test_reload_rejects_unknown_language(service):
    with pytest.raises(ValueError, match='klingon'):
        service.reload_model(language='klingon', quantize=False)
    with pytest.raises(ValueError, match='klingon'):
        service.reload_model_async(language='klingon', quantize=False)


@pytest.mark.parametrize('flag', ['_loading', '_switching', '_restarting'])
def test_reload_refused_while_busy(service, flag):
    setattr(service, flag, True)
    with pytest.raises(RuntimeError, match='already loading'):
        service.reload_model(language='german_24l', quantize=False)
    assert service.reload_model_async(language='german_24l', quantize=False) is False


# ── voices in the HTTP process ─────────────────────────────────────────────────


def test_service_initializes_cache_dir(tmp_path, monkeypatch):
    cache = tmp_path / 'voice_cache'
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))
    assert TTSService().cache_dir == cache


def test_service_cache_dir_read_only_is_tolerated(tmp_path, monkeypatch):
    """If mkdir raises (read-only FS), log and disable caching."""
    import os

    ro_parent = tmp_path / 'ro'
    ro_parent.mkdir()
    os.chmod(ro_parent, 0o500)  # r-x, not writable
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(ro_parent / 'voice_cache'))
    service = TTSService()
    service._ensure_cache_dir()
    assert service.cache_dir is None
    os.chmod(ro_parent, 0o700)  # restore for cleanup


def test_service_resolves_voices_for_the_workers_model(tmp_path, monkeypatch, device_file, workers):
    cache = tmp_path / 'voice_cache'
    cache.mkdir()
    (cache / 'emma.german_24l.safetensors').write_bytes(b'x')
    monkeypatch.setattr('app.config.Config.VOICE_CACHE_DIR', str(cache))
    service = TTSService()
    service.load_model(language='german_24l')
    assert service._resolve_voice_path('emma') == str(cache / 'emma.german_24l.safetensors')
    assert service.validate_voice('emma')[0] is True
    assert workers[0].config['cache_dir'] == str(cache)
