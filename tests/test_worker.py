"""Real worker processes (spawned), running tests/fake_engine.py instead of the model."""

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from app import create_app
from app.config import Config
from app.services import audio
from app.services.tts import TTSService
from app.services.worker import WorkerUnavailable

FAKE = 'tests.fake_engine:FakeEngine'


def wait_for(condition, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'timed out'
        time.sleep(0.01)


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE_FILE', str(tmp_path / 'device'))
    monkeypatch.setattr(Config, 'DEVICE', 'cpu')
    monkeypatch.setattr(Config, 'GPUS', 'fake=GPU-fake,gone=GPU-missing')
    service = TTSService()
    service.engine = FAKE
    service.cache_dir = None
    service.load_model(language='english_2026-04')
    yield service
    service.shutdown()


def alive(worker):
    return worker._process.is_alive()


def test_worker_streams_and_generates(service):
    worker = service._worker
    assert worker.info['visible_devices'] == ''  # CPU: no GPU visible at all
    assert worker.info['active'] == {
        'source': 'language',
        'value': 'english_2026-04',
        'quantize': False,
    }
    assert service.get_voice_state('alba') == 'alba'
    chunks = list(service.generate_audio_stream('alba', 'hello'))
    assert [c.shape[0] for c in chunks] == [1920] * 3
    assert service.generate_audio('alba', 'hello').shape[0] == 2400
    with pytest.raises(ValueError, match='could not be loaded'):
        service.get_voice_state('missing')
    assert worker.running == 0


def test_closing_a_stream_cancels_it_in_the_worker(service):
    stream = service.generate_audio_stream('alba', 'long')  # ~20 s if not cancelled
    next(stream)
    next(stream)
    t0 = time.monotonic()
    stream.close()
    service.generate_audio('alba', 'next')  # the worker runs one request at a time
    assert time.monotonic() - t0 < 2
    assert service._worker.running == 0


def test_setting_stop_cancels_a_stream(service):
    stop = threading.Event()
    stream = service.generate_audio_stream('alba', 'long', stop=stop)
    next(stream)
    stop.set()
    t0 = time.monotonic()
    rest = list(stream)  # ends within a poll, without close()
    assert len(rest) < 500
    service.generate_audio('alba', 'next')
    assert time.monotonic() - t0 < 2


def test_switch_runs_the_model_in_a_new_process_and_ends_the_old(service):
    old = service._worker
    # A stream in flight on the old worker (~4 s) must finish there.
    stream = service.generate_audio_stream('alba', 'long:2000')
    first = next(stream)
    assert service.request_device('fake') == 'switching'
    answered = []
    while service._switching:  # requests during the switch are answered
        service.generate_audio('alba', 'during')
        answered.append(service._worker.device)
    new = service._worker
    assert new is not old and new.device == 'fake' and service._device == 'fake'
    assert new.info['visible_devices'] == 'GPU-fake' and new.info['torch_device'] == 'cuda:0'
    assert new.pid != old.pid
    assert len([first, *stream]) == 2000  # the old worker finished the stream...
    assert not alive(old)  # ...then exited
    assert answered and answered[-1] == 'fake'

    assert service.request_device('cpu') == 'switching'
    wait_for(lambda: not service._switching)
    assert service._worker.info['visible_devices'] == '' and not alive(new)


def test_switch_to_an_unusable_gpu_keeps_the_old_worker(service):
    old = service._worker
    assert service.request_device('gone') == 'switching'
    wait_for(lambda: not service._switching)
    assert service._worker is old and service._device == 'cpu' and alive(old)


def test_a_crashed_worker_is_restarted_on_its_device(service, monkeypatch):
    service.request_device('fake')
    wait_for(lambda: not service._switching)
    dead = service._worker
    with pytest.raises(WorkerUnavailable):
        service.generate_audio('alba', 'crash')
    wait_for(lambda: dead.exitcode is not None)
    assert dead.exitcode == 3
    wait_for(lambda: service.is_loaded)
    assert service._worker is not dead and service._device == 'fake'
    assert service._worker.info['visible_devices'] == 'GPU-fake'
    assert service.generate_audio('alba', 'hello').shape[0] == 2400


def test_a_crash_mid_stream_ends_the_stream(service):
    stream = service.generate_audio_stream('alba', 'crash')
    with pytest.raises(WorkerUnavailable):
        list(stream)
    wait_for(lambda: service.is_loaded)


def test_reload_restarts_the_worker_with_the_new_model(service):
    old = service._worker
    service.reload_model(language='german_24l', quantize=True)
    assert service._active == {'source': 'language', 'value': 'german_24l', 'quantize': True}
    assert service._worker is not old and not alive(old)


def test_without_gpu_names_cuda_leaves_cuda_visible_devices_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, 'DEVICE_FILE', str(tmp_path / 'device'))
    monkeypatch.setattr(Config, 'GPUS', '')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-inherited')
    (tmp_path / 'device').write_text('cuda\n')
    service = TTSService()
    service.engine = FAKE
    service.load_model()
    try:
        assert service._device == 'cuda'
        assert service._worker.info['visible_devices'] == 'GPU-inherited'
    finally:
        service.shutdown()


def _running(pid: int) -> bool:
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except FileNotFoundError:
        return False
    return stat.rsplit(')', 1)[1].split()[0] != 'Z'  # a zombie has exited


@pytest.mark.skipif(not Path('/proc/self/stat').exists(), reason='needs /proc')
def test_a_worker_exits_with_the_http_process():
    """The HTTP process killed (no cleanup at all) means its worker exits too: no orphan
    holding a GPU."""
    code = (
        'import os\n'
        'from app.services.worker import WorkerHandle\n'
        f"w = WorkerHandle('cpu', '', {{'engine': {FAKE!r}, 'warm_voices': []}})\n"
        'w.start()\n'
        'w.wait_ready(20)\n'
        "print('pid', w.pid, flush=True)\n"
        'os._exit(0)\n'  # like SIGKILL: no atexit, nothing closed by hand
    )
    root = Path(__file__).parent.parent
    proc = subprocess.Popen(
        [sys.executable, '-c', code], cwd=root, stdout=subprocess.PIPE, text=True
    )
    pid = next(int(line.split()[1]) for line in proc.stdout if line.startswith('pid '))
    proc.wait(20)
    wait_for(lambda: not _running(pid), timeout=10)
    proc.stdout.close()


# ── barge-in over HTTP ─────────────────────────────────────────────────────────

# Stands in for ffmpeg: copies stdin to stdout.
_CAT = [
    sys.executable,
    '-c',
    'import shutil, sys; shutil.copyfileobj(sys.stdin.buffer, sys.stdout.buffer)',
]


@pytest.mark.parametrize('speed', [1.0, 0.9])
def test_client_disconnect_stops_generation_promptly(service, speed, monkeypatch):
    import app.services.tts as tts_module

    real_popen = subprocess.Popen
    monkeypatch.setattr(audio.subprocess, 'Popen', lambda _cmd, **kw: real_popen(_CAT, **kw))
    monkeypatch.setattr('app.routes.ffmpeg_available', lambda: True)
    monkeypatch.setattr(tts_module, '_tts_service', service)
    client = create_app().test_client()

    resp = client.post(
        '/v1/audio/speech',
        json={
            'input': 'long',
            'voice': 'alba',
            'response_format': 'pcm',
            'stream': True,
            'speed': speed,
        },
        buffered=False,
    )
    body = iter(resp.response)
    next(body)
    next(body)
    time.sleep(0.3)
    t0 = time.monotonic()
    resp.close()  # what the WSGI server does when the client goes away
    service.generate_audio('alba', 'next')  # runs once the worker dropped the stream
    assert time.monotonic() - t0 < 2
    wait_for(lambda: service._worker.running == 0, timeout=2)
