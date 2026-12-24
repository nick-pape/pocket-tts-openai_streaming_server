"""A stand-in for TTSEngine that runs in a real worker process: no model, no torch.

The text says what to do: 'long' streams 10 000 chunks (~20 s), 'long:N' streams N,
'crash' kills the worker; anything else gives 3 chunks. The voice 'missing' fails to load.
"""

import os
import threading
import time

import numpy as np


class FakeEngine:
    sample_rate = 24000

    def __init__(self):
        self.voices_dir = None
        self.cache_dir = None
        self._device = 'cpu'
        self._active = None

    @property
    def device(self) -> str:
        return 'cuda:0' if self._device == 'cuda' else 'cpu'

    def load_model(self, model_path=None, language=None, quantize=False, device='cpu'):
        if language == 'klingon_broken':
            raise RuntimeError('weights corrupted')
        # A GPU that isn't there: what torch.cuda.is_available() would say.
        usable = os.environ.get('CUDA_VISIBLE_DEVICES') != 'GPU-missing'
        self._device = device if usable else 'cpu'
        if self._device == 'cuda':
            quantize = False
        source = 'model_path' if model_path else 'language' if language else 'default'
        self._active = {'source': source, 'value': model_path or language, 'quantize': quantize}

    def _active_model(self) -> str:
        return self._active['value'] or 'english_2026-10'

    def warm_up(self, voices):
        return voices[0] if voices else None

    def get_voice_state(self, voice):
        if voice == 'missing':
            raise ValueError(f"Voice '{voice}' could not be loaded: no such voice")
        return {'voice': voice}

    def generate_audio(self, state, text):
        if text == 'crash':
            os._exit(3)
        return np.zeros(2400, dtype=np.float32)

    def generate_audio_stream(self, state, text, stop: threading.Event):
        if text == 'crash':
            os._exit(3)
        count = 3
        if text.startswith('long'):
            count = int(text.split(':')[1]) if ':' in text else 10_000
        for i in range(count):
            if stop.is_set():
                break
            time.sleep(0.002)
            yield np.full(1920, i / 10_000, dtype=np.float32)
