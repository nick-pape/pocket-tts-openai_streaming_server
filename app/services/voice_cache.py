"""Pure filename and path logic for per-model cached voice states, and VoiceLookup, the
voice resolution both the HTTP process and the TTS worker use.

Kept separate from tts.py so it can be exercised without loading pocket-tts.
"""

import hashlib
import os
import re
from pathlib import Path

from app.config import Config
from app.logging_config import get_logger

logger = get_logger('voices')

# Substituted away when sanitizing path-derived tags. Includes filesystem-illegal
# characters AND `.`, since `parse_safetensors_name` uses `.` to delimit
# <stem>.<tag>.safetensors — a tag containing a dot would mis-parse.
_TAG_ILLEGAL_CHARS = re.compile(r'[\\/:*?"<>|.]')
_CONFIG_EXTENSIONS = ('.yaml', '.yml', '.json')


def active_model_tag(raw_model: str) -> str:
    """Normalize a language identifier for use as a filename tag.

    Handles three input shapes:
      - plain language identifier (e.g. 'english_2026-04') → unchanged
      - aliased identifier (e.g. 'english') → canonical alias target
      - custom --model-path value (e.g. r'C:\\models\\english.yaml') →
        reduced to the file stem ('english'), since path separators and
        Windows drive colons are illegal in filenames and would crash
        safetensors serialization (issue #13).
    """
    canonical = Config.LEGACY_MODEL_ALIASES.get(raw_model, raw_model)

    # If the value looks like a file path (separators present, or it ends in
    # a known config extension), reduce it to a filesystem-safe stem.
    if '/' in canonical or '\\' in canonical or canonical.lower().endswith(_CONFIG_EXTENSIONS):
        last = canonical.replace('\\', '/').rsplit('/', 1)[-1]
        for ext in _CONFIG_EXTENSIONS:
            if last.lower().endswith(ext):
                last = last[: -len(ext)]
                break
        canonical = _TAG_ILLEGAL_CHARS.sub('_', last)

    return canonical


def known_model_tags() -> set[str]:
    """Filename tags we treat as model identifiers during parsing.

    Includes both the raw supported languages and the alias-target canonicals.
    """
    return set(Config.SUPPORTED_LANGUAGES) | set(Config.LEGACY_MODEL_ALIASES.values())


def parse_safetensors_name(filename: str, tags: set[str]) -> tuple[str, str | None]:
    """Split `stem.model_tag.safetensors` into (stem, tag).

    Returns (stem, None) when the filename is unlabeled or the final segment
    is not a recognized tag.
    """
    base = Path(filename).stem  # strips .safetensors
    if '.' in base:
        stem, tag = base.rsplit('.', 1)
        if tag in tags:
            return stem, tag
    return base, None


def resolve_voice_path(
    voice_id: str,
    active_model: str,
    voices_dir: Path | None,
    cache_dir: Path | None,
) -> Path | str:
    """Resolve a voice identifier to its on-disk source, in this order:
      1. cache_dir/<voice_id>.<canonical_tag>.safetensors
      2. voices_dir/<voice_id>.<canonical_tag>.safetensors
      3. voices_dir/<voice_id>.{wav,mp3,flac}
      4. voices_dir/<voice_id>.safetensors  (legacy unlabeled)
      5. The bare voice_id string — pocket-tts will resolve (e.g. built-ins).

    Only the canonical tag counts: an alias's meaning changes between pocket-tts
    versions (`english` was english_2026-04 in 3.x), so `<voice>.english.safetensors`
    may hold a state for another model.
    """
    name = f'{voice_id}.{active_model_tag(active_model)}.safetensors'
    for directory in (cache_dir, voices_dir):
        if directory and (directory / name).exists():
            return directory / name

    if voices_dir:
        for ext in ('.wav', '.mp3', '.flac'):
            p = voices_dir / f'{voice_id}{ext}'
            if p.exists():
                return p

        p = voices_dir / f'{voice_id}.safetensors'
        if p.exists():
            return p

    return voice_id


AUDIO_EXTENSIONS = ('.wav', '.mp3', '.flac')


def list_voice_stems(
    voices_dir: Path | None,
    cache_dir: Path | None,
) -> list[str]:
    """Return the unique voice stems present across voices_dir and cache_dir."""
    stems: set[str] = set()
    tags = known_model_tags()

    for directory in (voices_dir, cache_dir):
        if not directory or not directory.is_dir():
            continue
        for ext in AUDIO_EXTENSIONS:
            for f in directory.glob(f'*{ext}'):
                stems.add(f.stem)
        for f in directory.glob('*.safetensors'):
            stem, _tag = parse_safetensors_name(f.name, tags)
            stems.add(stem)

    return sorted(stems)


# Header keys of a cached state: the pocket-tts version that encoded it, and the SHA-256
# of the audio it was encoded from. pocket-tts loads a cached state verbatim, so a state
# encoded by another version misses that version's prompt handling (4.0 makes every
# prompt end on a pause). A hash, not mtimes: an image rebuild gives every bundled voice
# a fresh mtime without changing it.
ENCODER_KEY = 'pocket_tts'
SOURCE_KEY = 'source_sha256'


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_voice_state(state: dict, target: Path, source: Path | None = None) -> None:
    """Write a voice state like pocket-tts's export_model_state, stamped with ENCODER_KEY
    and, when it was encoded from `source` audio, that file's SOURCE_KEY hash."""
    from safetensors.torch import save_file

    from app.services.versions import get_versions

    metadata = {ENCODER_KEY: get_versions()['pocket_tts']}
    if source is not None:
        metadata[SOURCE_KEY] = file_sha256(source)
    flat = {f'{module}/{key}': t for module, ts in state.items() for key, t in ts.items()}
    save_file(flat, str(target), metadata=metadata)


def cache_metadata(cache_path: Path) -> dict:
    """A cached state's header metadata; empty if it has none or is unreadable."""
    from safetensors import safe_open

    try:
        with safe_open(str(cache_path), framework='numpy') as f:
            return f.metadata() or {}
    except Exception:
        return {}


def cache_encoder(cache_path: Path) -> str | None:
    """The pocket-tts version stamped in a cached state; None if unstamped or unreadable."""
    return cache_metadata(cache_path).get(ENCODER_KEY)


def cache_is_stale(cache_path: Path, source_path: Path) -> bool:
    """True when `source_path` exists and the cache was not encoded from exactly that
    audio by the running pocket-tts version. Without source audio it never is."""
    if not source_path.exists() or not cache_path.exists():
        return False
    from app.services.versions import get_versions

    metadata = cache_metadata(cache_path)
    if metadata.get(ENCODER_KEY) != get_versions()['pocket_tts']:
        return True
    return metadata.get(SOURCE_KEY) != file_sha256(source_path)


class VoiceLookup:
    """Voice resolution over the voices dir and the cache dir. It needs no model, so both
    the HTTP process (validate_voice, list_voices) and the worker's engine
    (get_voice_state) use it.

    Subclasses set voices_dir, cache_dir and _active (the loaded model's settings).
    """

    voices_dir: str | None = None
    cache_dir: Path | None = None
    _active: dict | None = None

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

    def _active_model(self) -> str:
        """The language or config path the model was loaded from (pocket-tts's default if none)."""
        value = (self._active or {}).get('value')
        if value:
            return value
        from pocket_tts.default_parameters import DEFAULT_LANGUAGE

        return DEFAULT_LANGUAGE

    def _resolve_voice_path(self, voice_id_or_path: str) -> str:
        """Resolve a voice identifier using per-model cache preference.

        Raises ValueError on unsafe URL schemes (retained from previous behavior).
        """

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

    def list_voices(self) -> list[dict]:
        """List built-in voices and custom voices (one entry per stem)."""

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
