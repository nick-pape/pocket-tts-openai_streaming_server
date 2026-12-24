"""
TTS worker - the process the model runs in (app/services/engine.py), one per device.

The HTTP process never initialises CUDA. It starts a worker (multiprocessing, spawn) with
CUDA_VISIBLE_DEVICES set for the worker's device: '' on the CPU, the GPU's UUID for a
POCKET_TTS_GPUS name, untouched for a plain 'cuda'. The worker's exit is what frees its CUDA
context, so moving to another device means a new worker and the end of the old one (see
TTSService in tts.py).

Both ends talk over one duplex Pipe; every message is a tuple (kind, request id, payload):

    to the worker    ('voice', id, {'voice'})             load a voice (clone, cache)
                     ('generate', id, {'voice', 'text'})  the whole clip
                     ('stream', id, {'voice', 'text'})    chunks as they are made
                     ('cancel', id, None)                 stop that request now
                     ('exit', None, None)                 stop everything and exit
    from the worker  ('ready', None, info) or ('failed', None, message), once, at start
                     ('chunk', id, float32 ndarray)       any number, for 'stream'
                     ('done', id, result) or ('error', id, {'type', 'message'}), once each

The worker runs requests one at a time, in order (pocket-tts is not thread-safe); a second
thread reads the pipe, so a 'cancel' reaches a running stream at once (pocket-tts's `stop`
event). It exits as soon as the pipe closes: a worker never outlives the HTTP process.
"""

import importlib
import itertools
import multiprocessing
import os
import queue
import threading
import time

from app.logging_config import get_logger

logger = get_logger('worker')

# What a worker runs: 'module:Class' with TTSEngine's interface (tests use a fake).
DEFAULT_ENGINE = 'app.services.engine:TTSEngine'
# How often a stream waiting for its next chunk looks at its stop event.
_POLL = 0.02


class WorkerUnavailable(RuntimeError):
    """No worker can take the request: it exited and a new one is starting (HTTP 503)."""


class Retired(Exception):
    """This worker takes no new requests (it is being ended); ask the current one."""


# ── Worker process ─────────────────────────────────────────────────────────────


def worker_main(conn, visible_devices: str | None, config: dict) -> None:
    """The worker process's entry point (WorkerHandle.start spawns it)."""
    if visible_devices is not None:
        # Before anything initialises CUDA, which reads it once.
        os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices
    from app.logging_config import setup_logging

    setup_logging(config.get('log_level'), log_file=False, tag=f'{config["device"]} worker')
    try:
        engine, info = _start_engine(config)
    except Exception as e:
        logger.exception('The worker could not start')
        _send(conn, ('failed', None, f'{type(e).__name__}: {e}'))
        os._exit(1)
    if not _send(conn, ('ready', None, info)):
        os._exit(0)

    jobs: queue.Queue = queue.Queue()
    stops: dict[int, threading.Event] = {}
    threading.Thread(
        target=_read_requests, args=(conn, jobs, stops), daemon=True, name='tts-worker-reader'
    ).start()
    while (job := jobs.get()) is not None:
        kind, rid, payload = job
        replied = _serve(engine, conn, kind, rid, payload, stops[rid])
        stops.pop(rid, None)
        if not replied:
            break
    os._exit(0)  # no interpreter teardown: the process's exit frees its CUDA context


def _start_engine(config: dict):
    """Load the model on the worker's device, then its voices, and warm up. -> (engine, info)"""
    module, _, name = config.get('engine', DEFAULT_ENGINE).partition(':')
    engine = getattr(importlib.import_module(module), name)()
    engine.voices_dir = config.get('voices_dir')
    engine.cache_dir = _path(config.get('cache_dir'))

    device = config['device']
    t0 = time.monotonic()
    engine.load_model(
        model_path=config.get('model_path'),
        language=config.get('language'),
        quantize=config.get('quantize', False),
        device='cpu' if device == 'cpu' else 'cuda',
    )
    loaded = time.monotonic()
    if device != 'cpu' and engine._device != 'cuda' and not config.get('allow_cpu_fallback'):
        raise RuntimeError(
            f'no usable GPU for {device!r} '
            f'(CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r})'
        )
    voice = engine.warm_up(config.get('warm_voices') or [])
    warmed = time.monotonic()
    logger.info(
        f'Ready on {engine.device} (pid {os.getpid()}): model {loaded - t0:.2f}s, '
        f'voices and warm-up {warmed - loaded:.2f}s'
    )
    return engine, {
        'pid': os.getpid(),
        'cuda': engine._device == 'cuda',
        'torch_device': engine.device,
        'sample_rate': engine.sample_rate,
        'active': engine._active,
        'active_model': engine._active_model(),
        'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'warm_voice': voice,
        'load_seconds': round(loaded - t0, 3),
        'warm_seconds': round(warmed - loaded, 3),
    }


def _path(value):
    from pathlib import Path

    return Path(value) if value else None


def _read_requests(conn, jobs: queue.Queue, stops: dict) -> None:
    """The worker's pipe reader: queues requests, and sets the stop event of a cancelled one."""
    while True:
        try:
            kind, rid, payload = conn.recv()
        except (EOFError, OSError):
            os._exit(0)  # the HTTP process is gone: never outlive it holding a GPU
        if kind == 'cancel':
            stop = stops.get(rid)
            if stop is not None:
                stop.set()
        elif kind == 'exit':
            for stop in list(stops.values()):
                stop.set()
            jobs.put(None)
            return
        else:
            stops[rid] = threading.Event()
            jobs.put((kind, rid, payload))


def _serve(engine, conn, kind: str, rid: int, payload: dict, stop: threading.Event) -> bool:
    """Run one request and reply. False once the HTTP process is gone."""
    try:
        result = None
        if stop.is_set():
            pass  # cancelled while it waited
        elif kind == 'voice':
            engine.get_voice_state(payload['voice'])
        elif kind == 'generate':
            state = engine.get_voice_state(payload['voice'])
            result = _to_array(engine.generate_audio(state, payload['text']))
        elif kind == 'stream':
            state = engine.get_voice_state(payload['voice'])
            for chunk in engine.generate_audio_stream(state, payload['text'], stop):
                # After a cancel, pocket-tts winds down; nobody reads what it still makes.
                if not stop.is_set() and not _send(conn, ('chunk', rid, _to_array(chunk))):
                    stop.set()
        else:
            raise ValueError(f'unknown request {kind!r}')
        reply = ('done', rid, result)
    except Exception as e:
        reply = ('error', rid, {'type': type(e).__name__, 'message': str(e)})
    return _send(conn, reply)


def _to_array(audio):
    """A float32 numpy array on the CPU: it pickles as plain bytes (no torch shared memory)."""
    if hasattr(audio, 'detach'):
        import torch

        audio = audio.detach().to('cpu', torch.float32).numpy()
    return audio


def _send(conn, message) -> bool:
    try:
        conn.send(message)
        return True
    except (OSError, ValueError):
        return False


# ── HTTP process side ───────────────────────────────────────────────────────────


def _error(kind: str, data) -> Exception:
    """The exception for a failed request: the worker's ValueError stays one (HTTP 400)."""
    if kind == 'exited':
        return WorkerUnavailable('The TTS worker exited; retry shortly.')
    if data['type'] == 'ValueError':
        return ValueError(data['message'])
    return RuntimeError(f'{data["type"]}: {data["message"]}')


class WorkerHandle:
    """The HTTP process's end of one worker: starts it, sends it requests, ends it.

    Thread-safe: request threads call `call` and `stream` concurrently; the worker runs
    them in the order they arrive.
    """

    def __init__(self, device: str, visible_devices: str | None, config: dict, on_exit=None):
        self.device = device  # canonical device name (Config.canonical_device)
        self.visible_devices = visible_devices
        self.info: dict = {}  # the worker's 'ready' info
        self.exitcode: int | None = None
        self._config = dict(config, device=device)
        self._on_exit = on_exit  # called with this handle once the process has ended
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)  # notified when _running empties
        self._send_lock = threading.Lock()
        self._calls: dict[int, queue.Queue] = {}  # request id -> its replies
        self._running: set[int] = set()  # sent, and not finished by the worker yet
        self._ids = itertools.count(1)
        self._closed = False  # takes no new requests
        self._started: queue.Queue = queue.Queue()  # ('ready', info) or ('failed', message)
        self._exited = threading.Event()
        self._process = None
        self._conn = None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def running(self) -> int:
        """Requests the worker has not finished yet."""
        with self._lock:
            return len(self._running)

    def start(self) -> None:
        """Spawn the worker process; wait_ready() then waits for its model."""
        ctx = multiprocessing.get_context('spawn')
        self._conn, child = ctx.Pipe()
        self._process = ctx.Process(
            target=worker_main,
            args=(child, self.visible_devices, self._config),
            name=f'tts-worker-{self.device}',
            daemon=True,
        )
        self._process.start()
        child.close()  # so this end sees EOF when the worker exits
        threading.Thread(
            target=self._read, daemon=True, name=f'tts-worker-{self.device}-pipe'
        ).start()

    def wait_ready(self, timeout: float) -> dict:
        """Wait until the worker has loaded and warmed up; raises RuntimeError if it failed."""
        try:
            kind, payload = self._started.get(timeout=timeout)
        except queue.Empty:
            raise RuntimeError(f'the {self.device} worker was not ready after {timeout:.0f}s')
        if kind != 'ready':
            raise RuntimeError(payload)
        self.info = payload
        return payload

    def call(self, kind: str, payload: dict):
        """Send a request and wait for its result."""
        rid, replies = self._submit(kind, payload)
        try:
            kind, data = replies.get()
        finally:
            self._forget(rid)
        if kind == 'done':
            return data
        raise _error(kind, data)

    def stream(self, payload: dict, stop: threading.Event):
        """Send a 'stream' request now; returns a generator of its chunks.

        Closing the generator, or setting `stop`, cancels the request in the worker.
        Raises Retired (before anything is sent) when this worker takes no new requests.
        """
        rid, replies = self._submit('stream', payload)
        return self._chunks(rid, replies, stop)

    def _chunks(self, rid: int, replies: queue.Queue, stop: threading.Event):
        finished = False
        try:
            while not stop.is_set():
                try:
                    kind, data = replies.get(timeout=_POLL)
                except queue.Empty:
                    continue
                if kind == 'chunk':
                    yield data
                    continue
                finished = True
                if kind == 'done':
                    return
                raise _error(kind, data)
        finally:
            if not finished:
                self._send(('cancel', rid, None))
                logger.info('Streaming generation stopped: the client went away')
            self._forget(rid)

    def drain(self, timeout: float) -> bool:
        """Take no new requests, and wait up to `timeout` s for the running ones to finish.
        Returns False if some are still running."""
        with self._lock:
            self._closed = True
            return self._idle.wait_for(lambda: not self._running, timeout)

    def stop(self, timeout: float = 5.0) -> None:
        """End the worker: ask it to exit, then terminate it, then kill it. Returns once its
        process is gone (which frees its CUDA context)."""
        with self._lock:
            self._closed = True
        if self._process is None:
            return
        self._send(('exit', None, None))
        for escalate in (None, self._process.terminate, self._process.kill):
            if escalate is not None:
                logger.warning(
                    f'The {self.device} worker (pid {self.pid}) is still running; '
                    f'{escalate.__name__}'
                )
                escalate()
            if self._exited.wait(timeout):
                return

    def _submit(self, kind: str, payload: dict) -> tuple[int, queue.Queue]:
        replies: queue.Queue = queue.Queue()
        with self._lock:
            if self._closed:
                raise Retired()
            rid = next(self._ids)
            self._calls[rid] = replies
            self._running.add(rid)
        if not self._send((kind, rid, payload)):
            with self._lock:
                self._closed = True  # it is exiting; _read will report it
                self._calls.pop(rid, None)
                self._finished(rid)
            raise Retired()
        return rid, replies

    def _forget(self, rid: int) -> None:
        with self._lock:
            self._calls.pop(rid, None)

    def _finished(self, rid: int) -> None:
        """The worker is done with `rid`. Caller holds _lock."""
        self._running.discard(rid)
        if not self._running:
            self._idle.notify_all()

    def _send(self, message) -> bool:
        try:
            with self._send_lock:
                self._conn.send(message)
            return True
        except (OSError, ValueError, AttributeError):
            return False

    def _read(self) -> None:
        """This end's pipe reader: hands each reply to its request, until the worker exits."""
        while True:
            try:
                kind, rid, payload = self._conn.recv()
            except (EOFError, OSError):
                break
            if rid is None:
                self._started.put((kind, payload))
                continue
            with self._lock:
                replies = self._calls.get(rid)
                if kind in ('done', 'error'):
                    self._finished(rid)
            if replies is not None:
                replies.put((kind, payload))

        # The worker's end closed: it has exited (or is about to).
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
        self.exitcode = self._process.exitcode
        self._conn.close()
        with self._lock:
            self._closed = True
            pending = list(self._calls.values())
            self._running.clear()
            self._idle.notify_all()
        for replies in pending:
            replies.put(('exited', None))
        self._started.put(('failed', f'the {self.device} worker exited (code {self.exitcode})'))
        self._exited.set()
        if self._on_exit is not None:
            self._on_exit(self)
