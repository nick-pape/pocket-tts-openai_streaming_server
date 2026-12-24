# Project Overview

**PocketTTS OpenAI-Compatible Server** wraps [pocket-tts](https://github.com/kyutai-labs/pocket-tts) to provide OpenAI-compatible TTS endpoints. Any OpenAI TTS client can use this for local, CPU-based text-to-speech.

## Why This Exists

The official `pocket-tts` has a FastAPI server with `/tts` endpoint, but it's **not OpenAI API compatible**. This project adds:

- `/v1/audio/speech` matching OpenAI's schema
- `/v1/voices` for voice listing
- Docker deployment with voice mounting
- Windows executable distribution

## Architecture

```
server.py                    # Entry point, CLI, starts Waitress
    └── app/__init__.py      # Flask app factory
        ├── app/routes.py    # API endpoints
        ├── app/config.py    # Environment config
        └── app/services/
            ├── tts.py       # TTSService: routes requests to the worker; device switch, reload, restart
            ├── worker.py    # The worker process (spawned) and the pipe protocol to it
            ├── engine.py    # TTSEngine: the model, voice states, generation (runs in the worker)
            ├── voice_cache.py # VoiceLookup (voice resolution) and the cloned-voice cache
            └── audio.py     # Format conversion, streaming
```

### The model worker

The model runs in ONE worker subprocess (`multiprocessing`, spawn) per device; the HTTP
process never initialises CUDA (no `torch.cuda` calls in `tts.py`, `routes.py`, `audio.py`).
A worker is started with `CUDA_VISIBLE_DEVICES` = `''` (cpu), the UUID of a `POCKET_TTS_GPUS`
name, or untouched (plain `cuda` without `POCKET_TTS_GPUS`). Ending the worker process is the
only way to free its CUDA context, so:

- A device switch (`POST /v1/device`) or model reload (`POST /v1/model`) starts a new worker,
  waits until its model and voices are loaded and warm, routes new requests to it, lets the
  old worker finish its streams in flight (`WorkerHandle.drain`), then ends it.
- A worker that dies unexpectedly is restarted on the same device; speech gets 503
  (`WorkerUnavailable`) meanwhile.
- Barge-in: closing the stream generator (or setting `stop`) sends `cancel`; the worker sets
  pocket-tts's `stop` event at once and winds the stream down before its next request.
- Voice states stay in the worker. `TTSService.get_voice_state` loads a voice there and
  returns its key for `generate_audio*`. `validate_voice` / `list_voices` need no model and
  stay in the HTTP process (`VoiceLookup`).
- Tests: `tests/fake_engine.py` runs in real worker processes (`tests/test_worker.py`);
  `tests/test_tts_service.py` uses fake worker handles.

## Key Files

| File                  | Purpose                                                          |
| --------------------- | ---------------------------------------------------------------- |
| `server.py`           | Entry point, CLI args, Waitress server                           |
| `app/routes.py`       | HTTP endpoints: `/`, `/health`, `/v1/voices`, `/v1/audio/speech` |
| `app/services/tts.py` | TTSService: requests to the worker, device switch, reload        |
| `app/services/worker.py` | The worker process and its protocol                           |
| `app/services/engine.py` | Model loading, voice caching, generation (in the worker)      |
| `app/config.py`       | Environment variables, path resolution                           |

## API Endpoints

| Endpoint           | Method | Purpose                             |
| ------------------ | ------ | ----------------------------------- |
| `/`                | GET    | Web UI                              |
| `/health`          | GET    | Health check for containers         |
| `/v1/voices`       | GET    | List voices                         |
| `/v1/audio/speech` | POST   | Generate speech (OpenAI-compatible) |
| `/v1/model`        | GET/POST | Active model; reload another language (202) |
| `/v1/device`       | GET/POST | Device; move the model (202 switching, 200 unchanged, 409 busy, 400 unknown name, 403 no device file) |

### Speech Request

```json
{
	"model": "tts-1",
	"input": "Text to speak",
	"voice": "alba",
	"response_format": "mp3",
	"stream": false
}
```

## CLI Arguments

| Argument               | Env Variable               | Default | Purpose                                         |
| ---------------------  | --------------------------- | ------- | ------------------                              |
| `--host`               | `POCKET_TTS_HOST`          | `0.0.0.0` | Bind address                                    |
| `--port`               | `POCKET_TTS_PORT`          | `49112`   | Port                                            |
| `--model-path`         | `POCKET_TTS_MODEL_PATH`    | None    | Path to model config file (.yaml) or variant     |
| `--language`           | `POCKET_TTS_LANGUAGE`      | None    | Model language (english, french_24l, etc.)       |
| `--quantize`           | `POCKET_TTS_QUANTIZE`      | `false` | Enable int8 quantization for lower memory usage  |
| `--voices-dir`         | `POCKET_TTS_VOICES_DIR`    | None    | Custom voices directory                          |
| `--stream`             | `POCKET_TTS_STREAM_DEFAULT`| `false` | Enable streaming by default                      |
| `--text-preprocess`    | `POCKET_TTS_TEXT_PREPROCESS_DEFAULT` | `false` | Enable text preprocessing by default |
| `--log-level`          | `POCKET_TTS_LOG_LEVEL`     | `INFO`  | Log verbosity                                    |
|                        | `POCKET_TTS_DEVICE`        | `cpu`   | `cpu`, `cuda` or a `POCKET_TTS_GPUS` name         |
|                        | `POCKET_TTS_GPUS`          | None    | `pro2000=GPU-<uuid>,pro4500=GPU-<uuid>`; `cuda` = the first |
|                        | `POCKET_TTS_DEVICE_FILE`   | None    | Enables `POST /v1/device`; stores the chosen name |
|                        | `POCKET_TTS_GPU_DTYPE`     | `float32` | CUDA weights: `float32`, `bfloat16`, `float16`  |
|                        | `POCKET_TTS_CPU_THREADS`   | `0`     | Torch threads on the CPU (0 = pocket-tts's 1)     |

**Note**: `--language` and `--model-path` are mutually exclusive. Use `--language` to select one of the models in `Config.SUPPORTED_LANGUAGES` (the predefined configs of the pinned pocket-tts).

## Voice Resolution Order

1. Built-in names (`alba`, `marius`, etc.) → pass to pocket-tts
2. HuggingFace models (`hf://` URLs) → pass to pocket-tts
3. Files in `POCKET_TTS_VOICES_DIR`
4. Absolute paths
5. Fallback to pocket-tts

**Security Note**: HTTP/HTTPS URLs are blocked to prevent SSRF attacks. Only `hf://` URLs are allowed for remote models.

## Development

```bash
# Install
pip install -r requirements.txt

# Run with defaults (English model)
python server.py --log-level DEBUG

# Run with French model and quantization
python server.py --language french_24l --quantize --log-level DEBUG

# Test
curl http://localhost:49112/health
curl -X POST http://localhost:49112/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello", "voice": "alba"}' -o test.mp3
```

## Code Style

- Linter/formatter: `ruff` (config in `pyproject.toml`)
- Line length: 100
- Single quotes

## Deployment

- **Python**: `python server.py`
- **Docker**: `docker compose up -d`
- **Windows EXE**: Built via GitHub Actions on release tags
