"""A client that goes away mid-stream (barge-in) must stop generation at once.

The HTTP side (a disconnect cancels the request in a real worker process) is in
test_worker.py; here, the engine and the atempo stream.
"""

import subprocess
import sys
import threading
import time

import pytest
import torch

from app.services import audio
from app.services.engine import TTSEngine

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
def engine():
    engine = TTSEngine()
    engine.model = FakeModel()
    return engine


def test_closing_a_stream_sets_stop_and_winds_generation_down(engine):
    stream = engine.generate_audio_stream({}, 'a long text')
    next(stream)
    next(stream)
    stream.close()
    (stop,) = engine.model.stops
    assert stop.is_set()
    assert engine.model.wound_down.is_set()  # drained before close() returned


def test_setting_stop_ends_the_stream(engine):
    stop = threading.Event()
    stream = engine.generate_audio_stream({}, 'a long text', stop)
    next(stream)
    stop.set()
    assert len(list(stream)) <= 1
    assert engine.model.wound_down.is_set()


def test_a_finished_stream_leaves_stop_unset(engine):
    engine.model.frames = 3
    assert len(list(engine.generate_audio_stream({}, 'short'))) == 3
    assert not engine.model.stops[0].is_set()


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
