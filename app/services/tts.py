"""
TTS Service - handles model loading, voice management, and audio generation.
"""

import os
import threading
import time
from pathlib import Path

from app.config import Config
from app.logging_config import get_logger
from app.services.voice_cache import save_voice_state

logger = get_logger('tts')

# Lazy import pocket_tts to allow for better error handling
TTSModel = None


def _ensure_pocket_tts():
    """Ensure pocket-tts is imported."""
    global TTSModel
    if TTSModel is None:
        try:
            from pocket_tts import TTSModel as _TTSModel

            TTSModel = _TTSModel
        except ImportError as exc:
            raise ImportError('pocket-tts not found. Install with: pip install pocket-tts') from exc


def _to_device(obj, device: str, dtype=None):
    """Move every tensor in a (nested) voice state to `device`; floating ones also to `dtype`."""
    import torch

    if isinstance(obj, torch.Tensor):
        if dtype is not None and obj.is_floating_point():
            return obj.to(device, dtype)
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device, dtype) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device, dtype) for v in obj)
    return obj


def _gpu_dtype():
    """The torch dtype for CUDA weights (Config.GPU_DTYPE); float32 for anything unknown."""
    import torch

    dtype = {
        'bfloat16': torch.bfloat16,
        'bf16': torch.bfloat16,
        'float16': torch.float16,
        'fp16': torch.float16,
    }.get(Config.GPU_DTYPE)
    if dtype is None and Config.GPU_DTYPE not in ('float32', 'fp32', ''):
        logger.warning('Unknown POCKET_TTS_GPU_DTYPE %r; using float32', Config.GPU_DTYPE)
    return dtype or torch.float32


def _cast_in(module, args):
    return tuple(
        a.to(module.weight.dtype)
        if hasattr(a, 'is_floating_point') and a.is_floating_point()
        else a
        for a in args
    )


def _float_out(module, args, out):
    return out.float() if hasattr(out, 'is_floating_point') and out.is_floating_point() else out


def _set_precision(model, dtype) -> None:
    """Hold the Linear/Conv weights in `dtype` and keep everything else in float32.

    pocket-tts runs in float32 throughout, so each such layer casts its input to its own
    dtype and its output back to float32 (hooks, added once; no-ops in float32). The
    attention input projections keep their output in `dtype`: the KV cache takes the
    projection's dtype, so q, k and v must all be in it.
    """
    import torch

    if not getattr(model, '_precision_hooks', False):
        keep = {
            id(m.in_proj)
            for m in model.modules()
            if hasattr(m, 'in_proj') and hasattr(m, 'out_proj')
        }
        for m in model.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
                m.register_forward_pre_hook(_cast_in)
                if id(m) not in keep:
                    m.register_forward_hook(_float_out)
        model._precision_hooks = True
    model.float()
    if dtype != torch.float32:
        for m in model.modules():
            if isinstance(m, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.ConvTranspose1d)):
                m.to(dtype)


def _usable_device(requested: str) -> str:
    """'cuda' only when a GPU is actually usable; anything else runs on CPU."""
    if requested != 'cuda':
        return 'cpu'
    import torch

    if torch.cuda.is_available():
        return 'cuda'
    logger.warning(
        'POCKET_TTS_DEVICE=cuda but no usable GPU (torch %s); using CPU', torch.__version__
    )
    return 'cpu'


class TTSService:
    """
    Service class for Text-to-Speech operations.
    Manages model loading, voice caching, and audio generation.
    """

    def __init__(self):
        from collections import OrderedDict

        self.model = None
        self.voice_cache: OrderedDict = OrderedDict()
        self.voices_dir: str | None = None
        self._model_loaded = False

        # Concurrency + reload state.
        # _lock is held for the duration of model operations (load, generate);
        # _state_lock is held only briefly to mutate the loading flag and
        # related state, so concurrent reload claims are atomic without
        # waiting for in-flight generation to finish.
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._loading = False  # fast-path flag; read without lock, written under _state_lock
        self._active: dict | None = None
        self._boot_active: dict | None = None
        self._loading_target: dict | None = None
        self._last_reload_error: str | None = None

        self.cache_dir: Path | None = Path(Config.VOICE_CACHE_DIR)
        # Resolved in load_model (needs torch); 'cpu' or 'cuda'.
        self._device = 'cpu'
        self._switching = False  # an in-process device move is running (request_device)

    def _ensure_cache_dir(self) -> None:
        """Create the voice cache directory on first need. Tolerate read-only FS."""
        if self.cache_dir is None:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.warning(
                f'Voice cache dir {self.cache_dir} is not writable ({e}); '
                f'cache persistence disabled.'
            )
            self.cache_dir = None

    def _save_cloned_state(self, state: dict, audio_path) -> None:
        """Persist a freshly-cloned state as <stem>.<active_tag>.safetensors."""

        from app.services.voice_cache import active_model_tag

        self._ensure_cache_dir()
        if self.cache_dir is None:
            return

        audio_path = Path(audio_path)
        target = (
            self.cache_dir
            / f'{audio_path.stem}.{active_model_tag(self._active_model())}.safetensors'
        )
        # Caching is best-effort: swallow any failure so a broken cache write
        # never blocks voice loading. safetensors raises SafetensorError (not
        # OSError) on serialization I/O failures, so we catch broadly. Keep
        # exc_info=True so unexpected failures stay diagnosable.
        try:
            import torch

            save_voice_state(_to_device(state, 'cpu', torch.float32), target, source=audio_path)
            logger.info(f'Saved cloned voice state to {target}')
        except Exception:
            logger.warning(f'Could not save voice cache to {target}', exc_info=True)

    def _active_model(self) -> str:
        """The language or config path the model was loaded from (pocket-tts's default if none)."""
        value = (self._active or {}).get('value')
        if value:
            return value
        from pocket_tts.default_parameters import DEFAULT_LANGUAGE

        return DEFAULT_LANGUAGE

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model_loaded and self.model is not None

    @property
    def sample_rate(self) -> int:
        """Get the model's sample rate."""
        if self.model:
            return self.model.sample_rate
        return 24000  # Default pocket-tts sample rate

    @property
    def device(self) -> str:
        """Get the model's device."""
        if self.model:
            return str(self.model.device)
        return 'unknown'

    def load_model(
        self,
        model_path: str | None = None,
        language: str | None = None,
        quantize: bool = False,
        _is_boot: bool = True,
    ) -> None:
        """
        Load the TTS model.

        Args:
            model_path: Optional path to model config file (.yaml)
            language: Optional language identifier (e.g., english, french_24l).
                      Incompatible with model_path.
            quantize: If True, apply dynamic int8 quantization to reduce memory.
            _is_boot: Internal; True only for the first boot-time load. Controls
                      whether _boot_active is initialized.
        """
        _ensure_pocket_tts()

        logger.info('Loading Pocket TTS model...')
        t0 = time.time()

        effective_path = model_path

        device = _usable_device(Config.requested_device())
        if device == 'cuda' and quantize:
            logger.warning('int8 quantization is CPU-only; loading full precision on CUDA')
            quantize = False

        try:
            if effective_path:
                logger.info(f'Loading model from: {effective_path}')
                self.model = TTSModel.load_model(config=effective_path, quantize=quantize)
                active = {'source': 'model_path', 'value': effective_path, 'quantize': quantize}
            elif language:
                logger.info(f'Loading model with language: {language}')
                self.model = TTSModel.load_model(language=language, quantize=quantize)
                active = {'source': 'language', 'value': language, 'quantize': quantize}
            else:
                logger.info('Loading default model from HuggingFace...')
                self.model = TTSModel.load_model(quantize=quantize)
                active = {'source': 'default', 'value': None, 'quantize': quantize}

            if device == 'cuda':
                import torch

                if _gpu_dtype() != torch.float32:  # cast first: no float32 copy on the GPU
                    _set_precision(self.model, _gpu_dtype())
                self.model = self.model.to('cuda')
            elif Config.CPU_THREADS > 0:
                import torch

                # pocket-tts pins torch to 1 thread on import; this runs after it.
                torch.set_num_threads(Config.CPU_THREADS)
            self._device = device
            self._model_loaded = True
            self._active = active
            if _is_boot:
                self._boot_active = dict(active)

            load_time = time.time() - t0
            logger.info(
                f'Model loaded in {load_time:.2f}s. '
                f'Device: {self.device}, Sample Rate: {self.sample_rate}'
            )

        except Exception as e:
            logger.error(f'Failed to load model: {e}')
            raise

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

        Returns True if this caller owns the reload slot, False if another
        reload is already in progress. Held briefly under _state_lock so
        concurrent claims race-free without waiting on the long-held _lock.
        """
        with self._state_lock:
            if self._loading:
                return False
            self._loading = True
            self._loading_target = {'value': language, 'quantize': quantize}
            self._last_reload_error = None
        return True

    def _release_loading(self) -> None:
        with self._state_lock:
            self._loading = False
            self._loading_target = None

    def _do_reload(self, language: str, quantize: bool) -> None:
        """Perform the actual model swap. Caller must already hold the loading
        slot via `_claim_loading`. Restores the previous model on failure."""
        with self._lock:
            previous_model = self.model
            previous_active = self._active
            try:
                self.load_model(language=language, quantize=quantize, _is_boot=False)
                self.voice_cache.clear()
            except Exception:
                # Restore previous state on failure so the server remains usable.
                self.model = previous_model
                self._active = previous_active
                raise

    def reload_model(self, language: str, quantize: bool) -> None:
        """Reload the model synchronously.

        Validates, atomically claims the reload slot, then performs the swap
        while holding the model lock. pocket-tts's `TTSModel` is not
        thread-safe so generation is serialized via the same lock.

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

    def set_voices_dir(self, voices_dir: str | None) -> None:
        """
        Set the directory for custom voice files.

        Args:
            voices_dir: Path to directory containing voice files
        """
        if voices_dir and os.path.isdir(voices_dir):
            self.voices_dir = voices_dir
            logger.info(f'Voices directory set to: {voices_dir}')
        elif voices_dir:
            logger.warning(f'Voices directory not found: {voices_dir}')
            self.voices_dir = None
        else:
            self.voices_dir = None

    def get_voice_state(self, voice_id_or_path: str) -> dict:
        """Resolve a voice ID to a cached model state.

        When the resolved path is raw audio, encode it against the active model
        and persist the result as <stem>.<active_tag>.safetensors in cache_dir.
        If a cache exists but was encoded from other audio than its source file now
        holds, or by another pocket-tts version, regenerate (see voice_cache.cache_is_stale).

        pocket-tts's `TTSModel` is not thread-safe, so model invocations are
        serialized under `self._lock` (the same lock that protects generation
        and reload).
        """

        from app.services.versions import get_versions
        from app.services.voice_cache import (
            AUDIO_EXTENSIONS,
            cache_encoder,
            cache_is_stale,
            known_model_tags,
            parse_safetensors_name,
        )

        if self._loading:
            raise RuntimeError('model reloading')
        if not self.is_loaded:
            raise RuntimeError('Model not loaded. Call load_model() first.')

        resolved_key = self._resolve_voice_path(voice_id_or_path)

        # Cache hit fast path. The dict can be cleared concurrently by
        # `reload_model`, so guard against a KeyError between `in` and access.
        if resolved_key in self.voice_cache:
            try:
                self.voice_cache.move_to_end(resolved_key)
                logger.debug(f'Using in-memory voice state for: {resolved_key}')
                return self.voice_cache[resolved_key]
            except KeyError:
                pass  # raced with cache clear; fall through and re-encode

        # If resolved to a tagged cache, check staleness against raw-audio source.
        # Treat any existing filesystem path as local — relative paths from a
        # configured `voices_dir` (common in local dev) must still get the
        # truncate=True clone path and disk caching.
        resolved_path = (
            Path(resolved_key)
            if os.path.isabs(resolved_key) or os.path.exists(resolved_key)
            else None
        )
        regenerate_from_source: Path | None = None

        if resolved_path and resolved_path.suffix == '.safetensors':
            # Use the same parser the cache module uses so stems containing
            # dots (e.g. "John.Doe.english_2026-04.safetensors" → "John.Doe")
            # are extracted correctly.
            stem, _tag = parse_safetensors_name(resolved_path.name, known_model_tags())
            sources = (
                [Path(self.voices_dir) / f'{stem}{ext}' for ext in AUDIO_EXTENSIONS]
                if self.voices_dir
                else []
            )
            source = next((p for p in sources if p.exists()), None)
            if source is not None:
                if cache_is_stale(cache_path=resolved_path, source_path=source):
                    regenerate_from_source = source
            elif (encoder := cache_encoder(resolved_path)) != get_versions()['pocket_tts']:
                logger.warning(
                    f'{resolved_path.name} was encoded by pocket-tts {encoder or "(unknown)"}, '
                    f'not {get_versions()["pocket_tts"]}, and has no source audio to re-encode '
                    f'from: it may sound off'
                )

        logger.info(f'Loading voice: {resolved_key}')
        t0 = time.time()

        try:
            with self._lock:
                if regenerate_from_source:
                    logger.info(f'Regenerating stale cache from {regenerate_from_source}')
                    state = self.model.get_state_for_audio_prompt(
                        regenerate_from_source, truncate=True
                    )
                    self._save_cloned_state(state, regenerate_from_source)
                elif resolved_path and resolved_path.suffix.lower() in AUDIO_EXTENSIONS:
                    state = self.model.get_state_for_audio_prompt(resolved_path, truncate=True)
                    self._save_cloned_state(state, resolved_path)
                else:
                    # Pre-made .safetensors OR built-in OR hf:// — let pocket-tts handle it.
                    state = self.model.get_state_for_audio_prompt(resolved_key)

                # States come back in float32; the attention (KV cache included) runs in
                # _state_dtype, bf16 with POCKET_TTS_GPU_DTYPE=bfloat16.
                state = _to_device(state, self._device, self._state_dtype())
                if self._device == 'cuda':
                    import torch

                    # Cloning runs the audio encoder over the whole clip; without this
                    # the allocator keeps that working memory (~900 MiB) reserved.
                    torch.cuda.empty_cache()

                # LRU insert (under the lock for consistency with the dict mutation
                # in `reload_model.voice_cache.clear()`).
                self.voice_cache[resolved_key] = state
                if len(self.voice_cache) > 32:
                    self.voice_cache.popitem(last=False)

            load_time = time.time() - t0
            logger.info(f'Voice loaded in {load_time:.2f}s: {resolved_key}')
            return state

        except Exception as e:
            logger.error(f"Failed to load voice '{voice_id_or_path}': {e}")
            raise ValueError(f"Voice '{voice_id_or_path}' could not be loaded: {e}") from e

    def _resolve_voice_path(self, voice_id_or_path: str) -> str:
        """Resolve a voice identifier using per-model cache preference.

        Raises ValueError on unsafe URL schemes (retained from previous behavior).
        """

        from app.services.voice_cache import resolve_voice_path

        # Retain SSRF protection.
        if voice_id_or_path.startswith(('http://', 'https://')):
            raise ValueError(
                f'URL scheme not allowed for security reasons: {voice_id_or_path[:50]}. '
                "Use 'hf://' for HuggingFace models or provide a local file path."
            )

        if voice_id_or_path.startswith('hf://'):
            return voice_id_or_path

        # Built-in names pass through untouched (pocket-tts handles resolution).
        if voice_id_or_path.lower() in Config.BUILTIN_VOICES:
            return voice_id_or_path.lower()

        # Absolute path hit.
        if os.path.isabs(voice_id_or_path) and os.path.exists(voice_id_or_path):
            return voice_id_or_path

        voices_path = Path(self.voices_dir) if self.voices_dir else None

        # Backwards-compat: accept full filenames (e.g. `emma.wav`) by checking
        # for an exact match in cache_dir / voices_dir before falling through
        # to stem-based resolution. Without this, `voice_id_or_path` containing
        # an extension would never match anything and pocket-tts would receive
        # the raw string.
        for directory in (self.cache_dir, voices_path):
            if directory:
                exact = directory / voice_id_or_path
                if exact.exists():
                    return str(exact)

        resolved = resolve_voice_path(
            voice_id=voice_id_or_path,
            active_model=self._active_model(),
            voices_dir=voices_path,
            cache_dir=self.cache_dir,
        )
        return str(resolved) if isinstance(resolved, Path) else resolved

    def validate_voice(self, voice_id_or_path: str) -> tuple[bool, str]:
        """
        Validate if a voice can be loaded (fast check without full loading).

        Args:
            voice_id_or_path: Voice identifier

        Returns:
            Tuple of (is_valid, message)
        """
        # Block unsafe URL schemes first
        if voice_id_or_path.startswith(('http://', 'https://')):
            return (
                False,
                'HTTP/HTTPS URLs are not allowed for security reasons. Use hf:// for HuggingFace models.',
            )

        try:
            resolved = self._resolve_voice_path(voice_id_or_path)
        except ValueError as e:
            return False, str(e)

        # Built-in voices are always valid
        if resolved.lower() in Config.BUILTIN_VOICES:
            return True, f'Built-in voice: {resolved}'

        # HuggingFace URLs - assume valid
        if resolved.startswith('hf://'):
            return True, f'HuggingFace voice: {resolved}'

        # Local file - check existence
        if os.path.exists(resolved):
            return True, f'Local voice file: {resolved}'

        return False, f'Voice not found: {voice_id_or_path}'

    def generate_audio(self, voice_state: dict, text: str):
        """Generate complete audio for given text."""
        import torch  # noqa: F401 — kept for return-type doc

        if self._loading:
            raise RuntimeError('model reloading')
        if not self.is_loaded:
            raise RuntimeError('Model not loaded')

        with self._lock:
            t0 = time.time()
            # A device switch may have run since the caller fetched this state.
            voice_state = _to_device(voice_state, self._device, self._state_dtype())
            audio = self.model.generate_audio(voice_state, text)
            gen_time = time.time() - t0

        logger.info(f'Generated {len(text)} chars in {gen_time:.2f}s')
        return audio

    def generate_audio_stream(
        self, voice_state: dict, text: str, stop: threading.Event | None = None
    ):
        """Generate audio in streaming chunks. Holds the lock for the entire stream.

        Closing the generator (the client went away) or setting `stop` ends the stream:
        pocket-tts then generates no further frames, and its generation and decoder threads
        wind down before the lock is released, so the next request starts on an idle model.
        """
        if self._loading:
            raise RuntimeError('model reloading')
        if not self.is_loaded:
            raise RuntimeError('Model not loaded')

        stop = stop or threading.Event()
        logger.info(f'Starting streaming generation for {len(text)} chars')
        with self._lock:
            # See generate_audio.
            voice_state = _to_device(voice_state, self._device, self._state_dtype())
            chunks = self.model.generate_audio_stream(voice_state, text, stop=stop)
            try:
                # Not `yield from`: on close it would close `chunks` mid-sentence, undrained.
                for chunk in chunks:  # noqa: UP028
                    yield chunk
            except GeneratorExit:
                stop.set()
                # Drain what is already queued; pocket-tts then joins its decoder thread.
                try:
                    for _ in chunks:
                        pass
                except Exception:
                    logger.debug('Error while stopping a stream', exc_info=True)
                logger.info('Streaming generation stopped: the client went away')
                raise

    def request_device(self, device: str) -> str:
        """Move the model and its cached voice states to `device` ('cpu' or 'cuda'), in this process.

        Measured on an RTX Pro 4500: ~70 ms to the GPU, ~250 ms back. Requests that arrive meanwhile
        wait for it (they need _lock) instead of getting 503; a stream in flight finishes first.
        On the CPU only the CUDA context (~300 MiB) stays on the GPU. The CPU path makes no CUDA
        calls, so a GPU arbiter can free that as well by suspending this process with NVIDIA's
        cuda-checkpoint (and must resume it before asking for 'cuda' again).
        An int8-quantized model can't move to the GPU: switching it raises RuntimeError.
        Returns 'unchanged', 'switching', or 'busy' (a reload or switch is already running).
        """
        if device not in ('cpu', 'cuda'):
            raise ValueError(f"device must be 'cpu' or 'cuda', not {device!r}")
        if not Config.DEVICE_FILE:
            raise RuntimeError('POCKET_TTS_DEVICE_FILE is not set; device switching is disabled')
        with self._state_lock:
            if self._loading or self._switching:
                return 'busy'
            # 'cuda' without a usable GPU would stay on CPU anyway.
            target = _usable_device(device)
            if target != self._device and (self._active or {}).get('quantize'):
                raise RuntimeError('An int8-quantized model cannot move to the GPU')
            # Persist the choice so a restart (process or container) comes back on it.
            Path(Config.DEVICE_FILE).write_text(device + '\n')
            if target == self._device:
                return 'unchanged'
            self._switching = True
        threading.Thread(target=self._move_to, args=(target,), daemon=True).start()
        return 'switching'

    def _move_to(self, device: str) -> None:
        """The in-process switch (see request_device). Puts everything back if it fails."""
        previous = self._device
        try:
            with self._lock:
                t0 = time.time()
                try:
                    self._place(device)
                except Exception:
                    logger.exception(f'Moving the model to {device} failed; staying on {previous}')
                    self._place(previous)
                    return
                logger.info(f'Moved to {device} (was {previous}) in {time.time() - t0:.2f}s')
        finally:
            with self._state_lock:
                self._switching = False

    def _state_dtype(self):
        """Voice states follow the attention dtype: Config.GPU_DTYPE on CUDA, else float32."""
        import torch

        return _gpu_dtype() if self._device == 'cuda' else torch.float32

    def _place(self, device: str) -> None:
        import torch

        # Cast on the CPU side of the move, so no float32 copy lands on the GPU.
        if device == 'cuda' and _gpu_dtype() != torch.float32:
            _set_precision(self.model, _gpu_dtype())
            self.model = self.model.to(device)
        else:
            self.model = self.model.to(device)
            if getattr(self.model, '_precision_hooks', False):
                self.model.float()
        self._device = device
        for key, state in list(self.voice_cache.items()):
            self.voice_cache[key] = _to_device(state, device, self._state_dtype())
        if device == 'cpu':
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()  # hand the freed weights back to the driver
            if Config.CPU_THREADS > 0:
                torch.set_num_threads(Config.CPU_THREADS)

    def list_voices(self) -> list[dict]:
        """List built-in voices and custom voices (one entry per stem)."""

        from app.services.voice_cache import list_voice_stems

        voices: list[dict] = []

        # Built-in voices (sorted).
        for name in sorted(Config.BUILTIN_VOICES):
            voices.append({'id': name, 'name': name.capitalize(), 'type': 'builtin'})

        voices_path = Path(self.voices_dir) if self.voices_dir else None
        stems = list_voice_stems(voices_dir=voices_path, cache_dir=self.cache_dir)

        for stem in stems:
            # Format name: "bobby_mcfern" -> "Bobby Mcfern"
            clean_name = stem.replace('_', ' ').replace('-', ' ').title()
            voices.append({'id': stem, 'name': clean_name, 'type': 'custom'})

        return voices


# Global service instance
_tts_service: TTSService | None = None


def get_tts_service() -> TTSService:
    """Get the global TTS service instance."""
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service
