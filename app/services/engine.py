"""
TTS engine - the pocket-tts model, its voice states, and generation.

It runs in the TTS worker process (app/services/worker.py), on one device for that process's
whole life; the HTTP process never loads it. pocket-tts's `TTSModel` is not thread-safe: the
worker makes every call from one thread, one request at a time.
"""

import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

from app.config import Config
from app.logging_config import get_logger
from app.services.voice_cache import VoiceLookup, save_voice_state

logger = get_logger('engine')

# Lazy import pocket_tts to allow for better error handling
TTSModel = None

# One tiny generation at start-up, so the first request pays no one-time setup (CUDA kernels).
_WARM_UP_TEXT = 'Hi.'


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
        'No usable GPU (CUDA_VISIBLE_DEVICES=%r, torch %s); using CPU',
        os.environ.get('CUDA_VISIBLE_DEVICES'),
        torch.__version__,
    )
    return 'cpu'


class TTSEngine(VoiceLookup):
    """
    The model on one device, its voice-state cache, and audio generation.
    """

    def __init__(self):
        self.model = None
        self.voice_cache: OrderedDict = OrderedDict()
        self.voices_dir: str | None = None
        self.cache_dir: Path | None = Path(Config.VOICE_CACHE_DIR)
        self._active: dict | None = None
        # Resolved in load_model (needs torch); 'cpu' or 'cuda'.
        self._device = 'cpu'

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

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self.model is not None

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
        device: str = 'cpu',
    ) -> None:
        """
        Load the TTS model.

        Args:
            model_path: Optional path to model config file (.yaml)
            language: Optional language identifier (e.g., english, french_24l).
                      Incompatible with model_path.
            quantize: If True, apply dynamic int8 quantization to reduce memory.
                      CPU-only: ignored on CUDA.
            device: 'cpu' or 'cuda' ('cuda' falls back to the CPU when no GPU is usable).
        """
        _ensure_pocket_tts()

        logger.info('Loading Pocket TTS model...')
        t0 = time.time()

        effective_path = model_path

        device = _usable_device(device)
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
            self._active = active

            load_time = time.time() - t0
            logger.info(
                f'Model loaded in {load_time:.2f}s. '
                f'Device: {self.device}, Sample Rate: {self.sample_rate}'
            )

        except Exception as e:
            logger.error(f'Failed to load model: {e}')
            raise

    def warm_up(self, voices: list[str]) -> str | None:
        """Load `voices` (one that fails is skipped) and run one tiny generation with the first
        that loads, so the first request pays no one-time setup. Returns that voice."""
        first = None
        for voice in voices:
            try:
                state = self.get_voice_state(voice)
            except ValueError as e:
                logger.warning(f'Warm-up: {e}')
                continue
            if first is None:
                first = (voice, state)
        if first is None:
            return None
        for _ in self.generate_audio_stream(first[1], _WARM_UP_TEXT):
            pass
        return first[0]

    def get_voice_state(self, voice_id_or_path: str) -> dict:
        """Resolve a voice ID to a cached model state.

        When the resolved path is raw audio, encode it against the active model
        and persist the result as <stem>.<active_tag>.safetensors in cache_dir.
        If a cache exists but was encoded from other audio than its source file now
        holds, or by another pocket-tts version, regenerate (see voice_cache.cache_is_stale).
        """

        from app.services.versions import get_versions
        from app.services.voice_cache import (
            AUDIO_EXTENSIONS,
            cache_encoder,
            cache_is_stale,
            known_model_tags,
            parse_safetensors_name,
        )

        if not self.is_loaded:
            raise RuntimeError('Model not loaded. Call load_model() first.')

        resolved_key = self._resolve_voice_path(voice_id_or_path)

        # Cache hit fast path.
        if resolved_key in self.voice_cache:
            self.voice_cache.move_to_end(resolved_key)
            logger.debug(f'Using in-memory voice state for: {resolved_key}')
            return self.voice_cache[resolved_key]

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
            if regenerate_from_source:
                logger.info(f'Regenerating stale cache from {regenerate_from_source}')
                state = self.model.get_state_for_audio_prompt(regenerate_from_source, truncate=True)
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

            # LRU insert
            self.voice_cache[resolved_key] = state
            if len(self.voice_cache) > 32:
                self.voice_cache.popitem(last=False)

            load_time = time.time() - t0
            logger.info(f'Voice loaded in {load_time:.2f}s: {resolved_key}')
            return state

        except Exception as e:
            logger.error(f"Failed to load voice '{voice_id_or_path}': {e}")
            raise ValueError(f"Voice '{voice_id_or_path}' could not be loaded: {e}") from e

    def generate_audio(self, voice_state: dict, text: str):
        """Generate complete audio for given text."""
        if not self.is_loaded:
            raise RuntimeError('Model not loaded')
        return self.model.generate_audio(voice_state, text)

    def generate_audio_stream(
        self, voice_state: dict, text: str, stop: threading.Event | None = None
    ):
        """Generate audio in streaming chunks.

        Setting `stop` (or closing the generator) ends the stream: pocket-tts then generates
        no further frames, and its generation and decoder threads wind down before the
        generator returns, so the next request starts on an idle model.
        """
        if not self.is_loaded:
            raise RuntimeError('Model not loaded')

        stop = stop or threading.Event()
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
            raise

    def _state_dtype(self):
        """Voice states follow the attention dtype: Config.GPU_DTYPE on CUDA, else float32."""
        import torch

        return _gpu_dtype() if self._device == 'cuda' else torch.float32
