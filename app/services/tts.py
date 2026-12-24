"""
TTS Service - the HTTP process's front end to the model.

The model, its voice states and generation live in one worker subprocess
(app/services/worker.py, app/services/engine.py) on one device; this process never
initialises CUDA. Moving to another device, or reloading another model, starts a new worker,
sends new requests to it once its model and voices are loaded and warm, and then ends the old
worker after the requests it is running: its exit frees its CUDA context, so a GPU we leave
holds nothing of ours.
"""

import logging
import threading
import time
from collections import OrderedDict
from pathlib import Path

from app.config import Config
from app.logging_config import get_logger
from app.services.voice_cache import VoiceLookup
from app.services.worker import DEFAULT_ENGINE, Retired, WorkerHandle, WorkerUnavailable

logger = get_logger('tts')

# A new worker loads these voices, the most recently used first, and warms up on the first.
_DEFAULT_VOICE = 'alba'
_RECENT_VOICES = 3
# Seconds a worker may take to load and warm up (a first run downloads the model).
_READY_TIMEOUT = 600.0
# Seconds the old worker's requests in flight may run on after a switch before it is ended.
_DRAIN_TIMEOUT = 300.0
# A worker that died is restarted at once; if that fails, again after 1 s, 2 s, ... 30 s.
_RESTART_FIRST_DELAY = 1.0
_RESTART_MAX_DELAY = 30.0


class TTSService(VoiceLookup):
    """
    Routes requests to the worker, and replaces the worker to change device
    (request_device), to change model (reload_model*), or when it died.
    """

    # What the workers run ('module:Class'); tests use a fake.
    engine = DEFAULT_ENGINE

    def __init__(self):
        self.voices_dir: str | None = None
        self.cache_dir: Path | None = Path(Config.VOICE_CACHE_DIR)

        # Guards the state below. Held only briefly, never while a worker starts or ends.
        self._state_lock = threading.Lock()
        self._worker: WorkerHandle | None = None  # where requests go; None while restarting
        self._device = 'cpu'  # canonical name of its device (Config.canonical_device)
        self._settings = {'model_path': None, 'language': None, 'quantize': False}
        self._active: dict | None = None  # what the worker loaded
        self._boot_active: dict | None = None
        self._model_name: str | None = None  # the worker's model, pocket-tts's default resolved
        self._loading = False  # a model reload is running
        self._loading_target: dict | None = None
        self._last_reload_error: str | None = None
        self._switching = False  # a device switch is running, until the old worker is gone
        self._restarting = False  # the worker died; a new one is starting
        self._shutdown = False
        self._recent_voices: OrderedDict = OrderedDict()

    @property
    def is_loaded(self) -> bool:
        """A worker is ready for requests."""
        return self._worker is not None

    @property
    def sample_rate(self) -> int:
        """Get the model's sample rate."""
        worker = self._worker
        return worker.info.get('sample_rate', 24000) if worker else 24000

    @property
    def device(self) -> str:
        """The worker's torch device ('cpu', 'cuda:0')."""
        worker = self._worker
        return worker.info.get('torch_device', 'unknown') if worker else 'unknown'

    def _active_model(self) -> str:
        return self._model_name or super()._active_model()

    def load_model(
        self,
        model_path: str | None = None,
        language: str | None = None,
        quantize: bool = False,
    ) -> None:
        """
        Start the worker on Config.requested_device() and wait until its model is loaded.

        Args:
            model_path: Optional path to model config file (.yaml)
            language: Optional language identifier (e.g., english, french_24l).
                      Incompatible with model_path.
            quantize: If True, apply dynamic int8 quantization to reduce memory (CPU only).
        """
        settings = {'model_path': model_path, 'language': language, 'quantize': quantize}
        device = Config.requested_device()
        logger.info(f'Starting the TTS worker on {device}...')
        # At boot a GPU that isn't usable falls back to the CPU, as it always did.
        worker = self._start_worker(device, settings, allow_cpu_fallback=True)
        with self._state_lock:
            self._settings = settings
            self._install(worker)
            self._boot_active = dict(self._active)

    def _start_worker(
        self, device: str, settings: dict, allow_cpu_fallback: bool = False
    ) -> WorkerHandle:
        """Start a worker on `device` and wait until it is ready. Raises if it fails (and
        then ends it)."""
        with self._state_lock:
            recent = list(reversed(self._recent_voices))
        config = {
            **settings,
            'voices_dir': self.voices_dir,
            'cache_dir': str(self.cache_dir) if self.cache_dir else None,
            'warm_voices': list(dict.fromkeys([*recent, _DEFAULT_VOICE])),
            'allow_cpu_fallback': allow_cpu_fallback,
            'log_level': logging.getLevelName(get_logger().getEffectiveLevel()),
            'engine': self.engine,
        }
        worker = self._new_worker(device, config)
        t0 = time.monotonic()
        try:
            worker.start()
            worker.wait_ready(_READY_TIMEOUT)
        except Exception:
            worker.stop()
            raise
        logger.info(f'Worker on {device} (pid {worker.pid}) ready in {time.monotonic() - t0:.2f}s')
        return worker

    def _new_worker(self, device: str, config: dict) -> WorkerHandle:
        return WorkerHandle(
            device, Config.visible_devices(device), config, on_exit=self._on_worker_exit
        )

    def _install(self, worker: WorkerHandle) -> WorkerHandle | None:
        """Send new requests to `worker`; returns the worker it replaces. Caller holds
        _state_lock."""
        if worker.device != 'cpu' and not worker.info.get('cuda'):
            logger.warning(f'No usable GPU for {worker.device}; running on the CPU')
            worker.device = 'cpu'
        old, self._worker = self._worker, worker
        self._device = worker.device
        self._active = dict(worker.info['active'])
        self._model_name = worker.info.get('active_model')
        return old

    def _replace_worker(self, device: str, settings: dict) -> None:
        """Start a worker for (device, settings); once it is warm, send new requests to it and
        end the old one after the requests it is running. Raises if the new one fails to
        start: the old one then stays."""
        t0 = time.monotonic()
        worker = self._start_worker(device, settings)
        with self._state_lock:
            if self._shutdown:
                old = worker
            else:
                self._settings = settings
                old = self._install(worker)
        ready = time.monotonic() - t0
        if old is not None:
            if not old.drain(_DRAIN_TIMEOUT):
                logger.warning(
                    f'Requests still running on the {old.device} worker after '
                    f'{_DRAIN_TIMEOUT:.0f}s; ending it anyway'
                )
            old.stop()
        logger.info(
            f'Now on {device}: new requests went there after {ready:.2f}s, '
            f'the old worker was gone after {time.monotonic() - t0:.2f}s'
        )

    def _validate_reload(self, language: str) -> None:
        """Pre-flight checks shared by sync and async reload paths."""
        if self._boot_active and self._boot_active['source'] == 'model_path':
            raise RuntimeError(
                'Cannot switch language: server was started with a custom model_path.'
            )
        if language not in Config.SUPPORTED_LANGUAGES:
            raise ValueError(f'Unsupported language: {language!r}')

    def _claim_loading(self, language: str, quantize: bool) -> bool:
        """Atomically check-and-set the loading flag.

        Returns True if this caller owns the reload slot, False if a reload, a device
        switch or a restart is already running.
        """
        with self._state_lock:
            if self._loading or self._switching or self._restarting:
                return False
            self._loading = True
            self._loading_target = {'value': language, 'quantize': quantize}
            self._last_reload_error = None
        return True

    def _release_loading(self) -> None:
        with self._state_lock:
            self._loading = False
            self._loading_target = None
        self._restart_if_needed()

    def _do_reload(self, language: str, quantize: bool) -> None:
        """Replace the worker with one running the new model, on the same device. Caller must
        already hold the loading slot via `_claim_loading`. On failure the old worker stays."""
        settings = {'model_path': None, 'language': language, 'quantize': quantize}
        self._replace_worker(self._device, settings)

    def reload_model(self, language: str, quantize: bool) -> None:
        """Reload the model synchronously. The current worker serves requests meanwhile.

        Raises:
            ValueError: unknown language.
            RuntimeError: model_path locked, already loading, or load failure.
        """
        self._validate_reload(language)
        if not self._claim_loading(language, quantize):
            raise RuntimeError('already loading')
        try:
            self._do_reload(language, quantize)
        finally:
            self._release_loading()

    def reload_model_async(self, language: str, quantize: bool) -> bool:
        """Atomically claim the reload slot and start a worker thread.

        Returns True if the claim succeeded (worker started), False if a
        reload was already in progress. Validation errors are still raised
        synchronously so the caller can surface them as 400/403.
        """
        self._validate_reload(language)
        if not self._claim_loading(language, quantize):
            return False

        def _worker():
            try:
                self._do_reload(language, quantize)
            except Exception as e:
                with self._state_lock:
                    self._last_reload_error = f'{type(e).__name__}: {e}'
                logger.error(f'Reload failed: {self._last_reload_error}')
            finally:
                self._release_loading()

        threading.Thread(target=_worker, daemon=True, name='tts-reload').start()
        return True

    def request_device(self, device: str) -> str:
        """Move the model to `device` ('cpu', 'cuda' or a POCKET_TTS_GPUS name).

        A new worker starts there while the current one keeps serving. Once the new one has
        loaded the model and voices and warmed up, new requests go to it; the old one finishes
        the requests it is running and exits, which frees its CUDA context. GET /v1/device
        reports switching until then. If the new worker fails to start, the old one stays.
        An int8 model runs in full precision on a GPU, and int8 again back on the CPU.
        Returns 'unchanged', 'switching', or 'busy' (a reload or switch is already running).
        """
        name = Config.canonical_device(device)
        if name is None:
            raise ValueError(f'Unknown device {device!r}; one of {Config.device_names()}')
        if not Config.DEVICE_FILE:
            raise RuntimeError('POCKET_TTS_DEVICE_FILE is not set; device switching is disabled')
        with self._state_lock:
            if self._loading or self._switching:
                return 'busy'
            # Persist the choice so a restart (process or container) comes back on it.
            Path(Config.DEVICE_FILE).write_text(name + '\n')
            if name == self._device:
                return 'unchanged'
            if self._restarting:
                self._device = name  # the restart starts its next worker there
                return 'switching'
            self._switching = True
        threading.Thread(target=self._switch, args=(name,), daemon=True, name='tts-switch').start()
        return 'switching'

    def _switch(self, device: str) -> None:
        try:
            self._replace_worker(device, self._settings)
        except Exception as e:
            logger.error(f'Switching to {device} failed; staying on {self._device}: {e}')
        finally:
            with self._state_lock:
                self._switching = False
            self._restart_if_needed()

    def _on_worker_exit(self, worker: WorkerHandle) -> None:
        """A worker's process ended. If it was serving requests, start another on its device."""
        with self._state_lock:
            if worker is not self._worker or self._shutdown:
                return  # ended on purpose: replaced, or it never started
            self._worker = None
        logger.error(
            f'The {worker.device} worker (pid {worker.pid}) exited unexpectedly '
            f'(code {worker.exitcode}); starting a new one'
        )
        self._restart_if_needed()

    def _restart_if_needed(self) -> None:
        """Start a new worker if there is none and nothing else is starting one."""
        with self._state_lock:
            if (
                self._worker is not None
                or self._shutdown
                or self._restarting
                or self._switching
                or self._loading
            ):
                return
            self._restarting = True
        threading.Thread(target=self._restart, daemon=True, name='tts-restart').start()

    def _restart(self) -> None:
        """Start workers on self._device until one is ready. Requests get 503 meanwhile."""
        delay = _RESTART_FIRST_DELAY
        while True:
            with self._state_lock:
                if self._shutdown:
                    self._restarting = False
                    return
                device, settings = self._device, self._settings
            try:
                worker = self._start_worker(device, settings)
            except Exception as e:
                logger.error(
                    f'Restarting the worker on {device} failed: {e}; again in {delay:.0f}s'
                )
                time.sleep(delay)
                delay = min(delay * 2, _RESTART_MAX_DELAY)
                continue
            with self._state_lock:
                if device == self._device and not self._shutdown:
                    self._install(worker)
                    self._restarting = False
                    logger.info(f'Worker restarted on {device} (pid {worker.pid})')
                    return
            worker.stop()  # POST /v1/device chose another device meanwhile

    def shutdown(self) -> None:
        """End the worker for good (at exit)."""
        with self._state_lock:
            self._shutdown = True
            worker, self._worker = self._worker, None
        if worker is not None:
            worker.stop()

    def _current(self) -> WorkerHandle:
        worker = self._worker
        if worker is None:
            raise WorkerUnavailable('The TTS worker is restarting; retry shortly.')
        return worker

    def _dispatch(self, send):
        """send(worker) to the current worker; to the new one if a switch just retired it."""
        for _ in range(3):
            try:
                return send(self._current())
            except Retired:
                time.sleep(0.01)
        raise WorkerUnavailable('The TTS worker is restarting; retry shortly.')

    def get_voice_state(self, voice_id_or_path: str) -> str:
        """Load a voice in the worker, cloning (and caching) raw audio as needed.

        Returns the key to pass to generate_audio / generate_audio_stream. The states stay in
        the worker. Raises ValueError if the voice can't be loaded.
        """
        self._dispatch(lambda worker: worker.call('voice', {'voice': voice_id_or_path}))
        with self._state_lock:
            self._recent_voices[voice_id_or_path] = None
            self._recent_voices.move_to_end(voice_id_or_path)
            while len(self._recent_voices) > _RECENT_VOICES:
                self._recent_voices.popitem(last=False)
        return voice_id_or_path

    def generate_audio(self, voice: str, text: str):
        """Generate complete audio for given text (a float32 tensor)."""
        import torch

        t0 = time.time()
        audio = self._dispatch(lambda w: w.call('generate', {'voice': voice, 'text': text}))
        logger.info(f'Generated {len(text)} chars in {time.time() - t0:.2f}s')
        return torch.from_numpy(audio)

    def generate_audio_stream(self, voice: str, text: str, stop: threading.Event | None = None):
        """Generate audio in streaming chunks (float32 tensors).

        Closing the generator (the client went away) or setting `stop` cancels the request in
        the worker at once: pocket-tts generates no further frames, and the worker winds it
        down before it starts its next request.
        """
        import torch

        stop = stop or threading.Event()
        logger.info(f'Starting streaming generation for {len(text)} chars')
        chunks = self._dispatch(lambda w: w.stream({'voice': voice, 'text': text}, stop))
        try:
            # Not `yield from`: closing this generator must close `chunks` (the cancel).
            for chunk in chunks:  # noqa: UP028
                yield torch.from_numpy(chunk)
        finally:
            chunks.close()


# Global service instance
_tts_service: TTSService | None = None


def get_tts_service() -> TTSService:
    """Get the global TTS service instance."""
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service
