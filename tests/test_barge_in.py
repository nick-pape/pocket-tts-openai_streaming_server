"""A client that goes away mid-stream (barge-in) must stop generation and free the TTS lock."""

import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock

import pytest
import torch

import app.services.tts as tts_module
from app import create_app
from app.services import audio
from app.services.tts import TTSService

# Stands in for ffmpeg: copies stdin to stdout, so its pipes fill up like ffmpeg's do
# when nobody reads its output.
_CAT = [
    sys.executable,
    '-c',
    'import shutil, sys; shutil.copyfileobj(sys.stdin.buffer, sys.stdout.buffer)',
]


class FakeModel:
    """pocket-tts's streaming contract: frames until `stop` is set (or the text ends),
    then it winds down its threads before the generator returns."""

    sample_rate = 24000
    device = 'cpu'

    def __init__(self, frames=10_000):
        self.frames = frames
        self.stops = []
        self.wound_down = threading.Event()

    def generate_audio_stream(self, voice_state, text, stop):
        self.stops.append(stop)
        for _ in range(self.frames):
            if stop.is_set():
                break
            time.sleep(0.001)
            yield torch.zeros(1920)  # 80 ms at 24 kHz
        self.wound_down.set()


@pytest.fixture
def service():
    service = TTSService()
    service.model = FakeModel()
    service._model_loaded = True
    return service


def test_closing_a_stream_sets_stop_and_releases_the_lock(service):
    stream = service.generate_audio_stream({}, 'a long text')
    next(stream)
    next(stream)
    assert service._lock.locked()
    stream.close()
    (stop,) = service.model.stops
    assert stop.is_set()
    assert service.model.wound_down.is_set()  # drained before the lock was released
    assert not service._lock.locked()


def test_a_finished_stream_leaves_stop_unset(service):
    service.model.frames = 3
    assert len(list(service.generate_audio_stream({}, 'short'))) == 3
    assert not service.model.stops[0].is_set()
    assert not service._lock.locked()


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    real_popen = subprocess.Popen
    monkeypatch.setattr(audio.subprocess, 'Popen', lambda _cmd, **kw: real_popen(_CAT, **kw))


def test_atempo_stream_cleanup_does_not_wait_for_the_feeder(fake_ffmpeg):
    closed = threading.Event()

    def endless():
        try:
            while True:
                yield b'\x00' * 3840
        finally:
            closed.set()

    out = audio.apply_atempo_to_pcm_stream(endless(), 24000, 0.9)
    next(out)
    time.sleep(0.3)  # the feeder fills both pipes and blocks writing
    t0 = time.monotonic()
    out.close()
    assert time.monotonic() - t0 < 1  # was 5 s: join(timeout=5) before killing ffmpeg
    assert closed.wait(1)  # the source was closed, not just abandoned


@pytest.mark.parametrize('speed', [1.0, 0.9])
def test_client_disconnect_frees_the_lock_promptly(service, fake_ffmpeg, speed, monkeypatch):
    service.get_voice_state = MagicMock(return_value={})
    service.validate_voice = MagicMock(return_value=(True, 'ok'))
    monkeypatch.setattr(tts_module, '_tts_service', service)
    monkeypatch.setattr('app.routes.ffmpeg_available', lambda: True)
    client = create_app().test_client()

    resp = client.post(
        '/v1/audio/speech',
        json={
            'input': 'a long text',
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
    assert service._lock.acquire(timeout=1)
    assert time.monotonic() - t0 < 1
    service._lock.release()
    assert service.model.stops[0].is_set()
    assert service.model.wound_down.wait(1)
