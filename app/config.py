"""
Configuration management for PocketTTS OpenAI Server.
Loads settings from environment variables with sensible defaults.
"""

import os
import sys
from pathlib import Path


def get_base_path() -> Path:
    """Get the base path for the application, handling PyInstaller frozen state."""
    if getattr(sys, 'frozen', False):
        if hasattr(sys, '_MEIPASS'):
            # One-file mode
            return Path(sys._MEIPASS)
        else:
            # One-dir mode
            return Path(sys.executable).parent
    return Path(__file__).parent.parent


class Config:
    """Application configuration loaded from environment variables."""

    # Base paths
    BASE_PATH = get_base_path()
    IS_FROZEN = getattr(sys, 'frozen', False)

    # Server settings
    HOST = os.environ.get('POCKET_TTS_HOST', '0.0.0.0')
    PORT = int(os.environ.get('POCKET_TTS_PORT', '49112'))

    # Model settings
    MODEL_PATH = os.environ.get('POCKET_TTS_MODEL_PATH', None)
    LANGUAGE = os.environ.get('POCKET_TTS_LANGUAGE', None)
    QUANTIZE = os.environ.get('POCKET_TTS_QUANTIZE', 'false').lower() == 'true'

    # Device: 'cpu' (default) or 'cuda'. 'cuda' falls back to CPU when no GPU is
    # usable. int8 quantization is CPU-only, so QUANTIZE is ignored on CUDA.
    DEVICE = os.environ.get('POCKET_TTS_DEVICE', 'cpu').strip().lower()
    # Torch intra-op threads on CPU. 0 keeps pocket-tts's own default (1).
    CPU_THREADS = int(os.environ.get('POCKET_TTS_CPU_THREADS', '0'))
    # Weight precision on CUDA: float32 (default) or bfloat16 / float16. Half precision
    # holds the Linear/Conv weights and attention (KV cache included) in that dtype and
    # the rest in float32: ~260 MiB less VRAM for ~20 % less speed (RTX Pro 4500). The
    # CPU always runs float32.
    GPU_DTYPE = os.environ.get('POCKET_TTS_GPU_DTYPE', 'float32').strip().lower()
    # Optional file that overrides DEVICE. POST /v1/device writes it, so the device
    # chosen there survives a restart (process or container, when the file lives on a
    # volume).
    DEVICE_FILE = os.environ.get('POCKET_TTS_DEVICE_FILE', None)

    # Supported languages: the predefined model YAMLs of pocket-tts 4.0.1
    SUPPORTED_LANGUAGES = [
        'dutch',
        'dutch_24l',
        'english',  # alias for english_2026-10 (the default since pocket-tts 4.0)
        'english_18m_2026-10',
        'english_18m_refl_2026-10',
        'english_2026-01',
        'english_2026-04',
        'english_2026-04_24l',
        'english_2026-09',
        'english_2026-09_2',
        'english_2026-09_24l',
        'english_2026-10',
        'english_2m_2026-10',
        'english_2m_refl_2026-10',
        'english_7m_2026-10',
        'english_7m_refl_2026-10',
        'english_drifting_26-09',
        'french',
        'french_24l',
        'german',
        'german_24l',
        'italian',
        'italian_24l',
        'portuguese',
        'portuguese_24l',
        'spanish',
        'spanish_24l',
    ]

    # Canonicalize equivalent model IDs so tagged caches dedupe. Only true aliases
    # (same weights) belong here: a cached voice state only fits the model that made it.
    LEGACY_MODEL_ALIASES = {
        'english': 'english_2026-10',
    }

    # Writable voice cache dir for tagged .safetensors clones.
    VOICE_CACHE_DIR = os.environ.get(
        'POCKET_TTS_VOICE_CACHE_DIR',
        str(BASE_PATH / 'voice_cache'),
    )

    DEFAULT_VOICE = os.environ.get(
        'POCKET_TTS_DEFAULT_VOICE', 'hf://kyutai/tts-voices/alba-mackenna/casual.wav'
    )

    # Voice directory
    VOICES_DIR = os.environ.get('POCKET_TTS_VOICES_DIR', None)

    # Streaming default
    STREAM_DEFAULT = os.environ.get('POCKET_TTS_STREAM_DEFAULT', 'false').lower() == 'true'

    # Text preprocessing default
    TEXT_PREPROCESS_DEFAULT = (
        os.environ.get('POCKET_TTS_TEXT_PREPROCESS_DEFAULT', 'false').lower() == 'true'
    )

    # Docker detection
    @staticmethod
    def _is_docker() -> bool:
        """Detect if running in a Docker container."""
        # Check for .dockerenv file (most reliable)
        if os.path.exists('/.dockerenv'):
            return True
        # Check cgroup for docker/containerd references
        try:
            with open('/proc/1/cgroup') as f:
                return any('docker' in line or 'containerd' in line for line in f)
        except (FileNotFoundError, PermissionError):
            return False

    IS_DOCKER = _is_docker.__func__()

    # Logging
    LOG_LEVEL = os.environ.get('POCKET_TTS_LOG_LEVEL', 'INFO')
    LOG_DIR = os.environ.get('POCKET_TTS_LOG_DIR', str(BASE_PATH / 'logs'))
    LOG_FILE = os.environ.get('POCKET_TTS_LOG_FILE', 'pocket_tts.log')
    LOG_MAX_BYTES = int(os.environ.get('POCKET_TTS_LOG_MAX_BYTES', str(10 * 1024 * 1024)))  # 10MB
    LOG_BACKUP_COUNT = int(os.environ.get('POCKET_TTS_LOG_BACKUP_COUNT', '5'))

    # Built-in voice mappings (these are resolved by pocket-tts internally)
    BUILTIN_VOICES = ['alba', 'marius', 'javert', 'jean', 'fantine', 'cosette', 'eponine', 'azelma']

    # Supported audio extensions for custom voices
    VOICE_EXTENSIONS = ('.wav', '.mp3', '.flac', '.safetensors')

    @classmethod
    def get_bundle_paths(cls) -> tuple:
        """Get bundled paths for frozen executables."""
        if cls.IS_FROZEN:
            voices_dir = cls.BASE_PATH / 'voices'
            model_path = cls.BASE_PATH / 'model' / 'b6369a24.yaml'
            return (
                str(voices_dir) if voices_dir.is_dir() else None,
                str(model_path) if model_path.is_file() else None,
            )
        return None, None

    @classmethod
    def get_template_folder(cls) -> str:
        """Get the templates folder path."""
        return str(cls.BASE_PATH / 'templates')

    @classmethod
    def get_static_folder(cls) -> str:
        """Get the static files folder path."""
        return str(cls.BASE_PATH / 'static')

    @classmethod
    def requested_device(cls) -> str:
        """The device to run on: DEVICE_FILE's value if set and valid, else DEVICE."""
        if cls.DEVICE_FILE:
            try:
                value = Path(cls.DEVICE_FILE).read_text().strip().lower()
                if value in ('cpu', 'cuda'):
                    return value
            except OSError:
                pass
        return cls.DEVICE if cls.DEVICE in ('cpu', 'cuda') else 'cpu'
