"""
Flask routes for the OpenAI-compatible TTS API.
"""

import threading

from flask import (
    Blueprint,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
    stream_with_context,
)

from app.config import Config
from app.logging_config import get_logger
from app.services.audio import (
    SPEED_MAX,
    SPEED_MIN,
    apply_atempo_buffer,
    apply_atempo_to_pcm_stream,
    convert_audio,
    ffmpeg_available,
    get_mime_type,
    tensor_to_pcm_bytes,
    validate_format,
    write_wav_header,
)
from app.services.preprocess import TextPreprocessor
from app.services.tts import get_tts_service
from app.services.versions import get_versions
from app.services.worker import WorkerUnavailable

logger = get_logger('routes')

# Create blueprint
api = Blueprint('api', __name__)

# Create text preprocessor instance, some options changed from defaults
text_preprocessor = TextPreprocessor(
    remove_urls=False,
    remove_emails=False,
    remove_html=True,
    remove_hashtags=True,
    remove_mentions=False,
    remove_punctuation=False,
    remove_stopwords=False,
    remove_extra_whitespace=False,
)


@api.route('/')
def home():
    """Serve the web interface."""
    from app.config import Config

    return render_template(
        'index.html',
        is_docker=Config.IS_DOCKER,
        versions=get_versions(),
    )


@api.route('/health', methods=['GET'])
def health():
    """
    Health check endpoint for container orchestration.

    Returns service status and basic model info.
    """
    tts = get_tts_service()

    # Validate a built-in voice quickly
    voice_valid, voice_msg = tts.validate_voice('alba')

    return jsonify(
        {
            'status': 'healthy' if tts.is_loaded else 'unhealthy',
            'model_loaded': tts.is_loaded,
            'device': tts.device if tts.is_loaded else None,
            'sample_rate': tts.sample_rate if tts.is_loaded else None,
            'voices_dir': tts.voices_dir,
            'voice_check': {'valid': voice_valid, 'message': voice_msg},
            'active_model': tts._active,
        }
    ), 200 if tts.is_loaded else 503


@api.route('/v1/voices', methods=['GET'])
def list_voices():
    """
    List available voices.

    Returns OpenAI-compatible voice list format.
    """
    tts = get_tts_service()
    voices = tts.list_voices()

    return jsonify(
        {
            'object': 'list',
            'data': [
                {
                    'id': v['id'],
                    'name': v['name'],
                    'object': 'voice',
                    'type': v.get('type', 'builtin'),
                }
                for v in voices
            ],
        }
    )


@api.route('/v1/model', methods=['GET'])
def get_model():
    """Return the active model state, boot snapshot, and supported languages."""
    tts = get_tts_service()

    active = tts._active or {'source': 'default', 'value': None, 'quantize': False}
    boot = tts._boot_active or active
    differs = active != boot
    model_path_locked = boot.get('source') == 'model_path'
    versions = get_versions()

    return jsonify(
        {
            'active': active,
            'boot': boot,
            'differs_from_boot': differs,
            'loading': tts._loading,
            'loading_target': getattr(tts, '_loading_target', None),
            'last_error': getattr(tts, '_last_reload_error', None),
            'model_path_locked': model_path_locked,
            'available_languages': list(Config.SUPPORTED_LANGUAGES),
            'server_version': versions['server'],
            'pocket_tts_version': versions['pocket_tts'],
        }
    )


@api.route('/v1/model', methods=['POST'])
def post_model():
    """Request a runtime model switch. Returns 202; UI polls GET for completion."""
    data = request.json
    if not isinstance(data, dict):
        return jsonify({'error': 'Request body must be a JSON object'}), 400

    language = data.get('language')

    # Reject non-bool `quantize` rather than coercing — `bool('false')` is True,
    # which would silently enable quantization for any client sending a string.
    quantize = False
    if 'quantize' in data:
        if not isinstance(data['quantize'], bool):
            return jsonify({'error': "Field 'quantize' must be a boolean"}), 400
        quantize = data['quantize']

    if not language:
        return jsonify({'error': "Missing required field 'language'"}), 400

    if language not in Config.SUPPORTED_LANGUAGES:
        return jsonify(
            {
                'error': f"Unknown language: '{language}'",
                'available': list(Config.SUPPORTED_LANGUAGES),
            }
        ), 400

    tts = get_tts_service()

    if tts._boot_active and tts._boot_active.get('source') == 'model_path':
        return jsonify(
            {
                'error': 'Language switching disabled: server started with --model-path.',
            }
        ), 403

    # `reload_model_async` does the atomic check-and-claim, so the 409 race
    # window between `if tts._loading` and `start()` is gone.
    started = tts.reload_model_async(language=language, quantize=quantize)
    if not started:
        return jsonify({'error': 'A model reload is already in progress.'}), 409

    return jsonify(
        {
            'status': 'accepted',
            'loading_target': {'value': language, 'quantize': quantize},
        }
    ), 202


@api.route('/v1/device', methods=['GET'])
def get_device():
    """The device the model's worker runs on, and the one requested (env or POST /v1/device).
    `switching` stays true until a worker that was replaced has exited."""
    tts = get_tts_service()
    return jsonify(
        {
            'device': tts._device if tts.is_loaded else None,
            'requested': Config.requested_device(),
            'switching': bool(tts._loading or tts._switching or tts._restarting),
            'switchable': bool(Config.DEVICE_FILE),
        }
    )


@api.route('/v1/device', methods=['POST'])
def post_device():
    """Move the model to 'cpu', 'cuda' or a POCKET_TTS_GPUS name: a new worker process starts
    there, takes new requests once it is warm, and the old one exits after its streams in
    flight (freeing its GPU). 202 while switching, 200 if already there, 409 while a switch
    or reload runs, 400 for an unknown name, 403 without POCKET_TTS_DEVICE_FILE."""
    data = request.json
    device = Config.canonical_device(data.get('device') if isinstance(data, dict) else None)
    if device is None:
        names = Config.device_names()
        return jsonify(
            {'error': f"Field 'device' must be one of: {', '.join(names)}", 'available': names}
        ), 400
    tts = get_tts_service()
    try:
        result = tts.request_device(device)
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 403
    if result == 'busy':
        return jsonify({'error': 'A device switch or model reload is already in progress.'}), 409
    if result == 'unchanged':
        return jsonify({'status': 'unchanged', 'device': tts._device}), 200
    return jsonify({'status': 'switching', 'device': device}), 202


@api.route('/v1/audio/speech', methods=['POST'])
def generate_speech():
    """
    OpenAI-compatible speech generation endpoint.

    Request body:
        model: string (ignored, for compatibility)
        input: string (required) - Text to synthesize
        voice: string (optional) - Voice ID or path
        response_format: string (optional) - Audio format
        stream: boolean (optional) - Enable streaming
        speed: float (optional) - Playback speed multiplier in
            [0.25, 4.0], default 1.0. When omitted or equal to 1.0 the
            default code path is unchanged. Other values run the audio
            through ffmpeg's `atempo` filter (preserves pitch).

    Returns:
        Audio file or streaming audio response
    """
    from flask import current_app

    data = request.json

    if not isinstance(data, dict):
        return jsonify({'error': 'Request body must be a JSON object'}), 400

    text = data.get('input')
    if not text:
        return jsonify({'error': "Missing 'input' text"}), 400

    voice = data.get('voice', 'alba')
    stream_request = data.get('stream')

    response_format = data.get('response_format', 'mp3')
    target_format = validate_format(response_format)

    # `speed` is intentionally only validated when present — clients that
    # never send the field hit the same code path as before.
    speed = 1.0
    if 'speed' in data:
        try:
            speed = float(data['speed'])
        except (TypeError, ValueError):
            return jsonify({'error': "'speed' must be a number"}), 400
        if not (SPEED_MIN <= speed <= SPEED_MAX):
            return jsonify(
                {
                    'error': (f"'speed' must be between {SPEED_MIN} and {SPEED_MAX}"),
                    'received': speed,
                }
            ), 400

    # atempo needs ffmpeg. When it's missing, degrade gracefully rather than
    # failing the request: serve normal-speed audio and warn so the operator
    # knows why `speed` had no effect.
    if speed != 1.0 and not ffmpeg_available():
        logger.warning(
            "Ignoring 'speed=%s': ffmpeg not found on PATH. Install ffmpeg to "
            'enable the speed parameter.',
            speed,
        )
        speed = 1.0

    tts = get_tts_service()

    # Validate voice first
    is_valid, msg = tts.validate_voice(voice)
    if not is_valid:
        available = [v['id'] for v in tts.list_voices()]
        return jsonify(
            {
                'error': f"Voice '{voice}' not found",
                'available_voices': available[:10],  # Limit to first 10
                'hint': 'Use /v1/voices to see all available voices',
            }
        ), 400

    try:
        # Loads the voice in the worker; the key names it in the generate calls.
        voice_key = tts.get_voice_state(voice)

        # An explicit `stream` wins; STREAM_DEFAULT applies only when it is omitted.
        if stream_request is None:
            use_streaming = current_app.config.get('STREAM_DEFAULT', False)
        else:
            use_streaming = bool(stream_request)

        # Streaming supports only PCM/WAV today; fall back to file for other formats.
        if use_streaming and target_format not in ('pcm', 'wav'):
            logger.warning(
                "Streaming format '%s' is not supported; returning full file instead.",
                target_format,
            )
            use_streaming = False
        # Check if text preprocessing should be used
        use_text_preprocess = current_app.config.get('TEXT_PREPROCESS_DEFAULT', False)
        # Preprocess text
        if use_text_preprocess:
            # logger.info(f'Preprocessing text: {text}')
            text = text_preprocessor.process(text)
            # logger.info(f'Preprocessed text: {text}')
        if use_streaming:
            return _stream_audio(tts, voice_key, text, target_format, speed=speed)
        return _generate_file(tts, voice_key, text, target_format, speed=speed)

    except WorkerUnavailable as e:
        # The worker died and a new one is starting (a few seconds): retry.
        return jsonify({'error': str(e)}), 503, {'Retry-After': '2'}
    except ValueError as e:
        logger.warning(f'Voice loading failed: {e}')
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        logger.exception('Generation failed')
        return jsonify({'error': str(e)}), 500


def _generate_file(tts, voice_key, text: str, fmt: str, speed: float = 1.0):
    """Generate complete audio and return as file."""
    audio_tensor = tts.generate_audio(voice_key, text)  # logs the generation time
    audio_buffer = convert_audio(audio_tensor, tts.sample_rate, fmt)
    if speed != 1.0:
        audio_buffer = apply_atempo_buffer(audio_buffer, fmt, speed)
    mimetype = get_mime_type(fmt)

    return send_file(
        audio_buffer, mimetype=mimetype, as_attachment=True, download_name=f'speech.{fmt}'
    )


def _stream_audio(tts, voice_key, text: str, fmt: str, speed: float = 1.0):
    """Stream PCM chunks, in a WAV container when `fmt` is 'wav' (the caller allows only these)."""
    # Set when the client goes away, so generation stops even while the atempo feeder
    # thread is the one waiting on it.
    stop = threading.Event()

    def pcm_chunks():
        stream = tts.generate_audio_stream(voice_key, text, stop=stop)
        try:
            for chunk_tensor in stream:
                yield tensor_to_pcm_bytes(chunk_tensor)
        finally:
            stream.close()  # cancels generation in the worker if it is still running

    def stream_with_header():
        if fmt == 'wav':
            yield write_wav_header(tts.sample_rate, num_channels=1, bits_per_sample=16)
        chunks = pcm_chunks()
        if speed != 1.0:
            chunks = apply_atempo_to_pcm_stream(chunks, tts.sample_rate, speed)
        try:
            # Not `yield from`: stop must be set before `chunks` is closed.
            for chunk in chunks:  # noqa: UP028
                yield chunk
        finally:
            stop.set()
            chunks.close()

    return Response(stream_with_context(stream_with_header()), mimetype=get_mime_type(fmt))
