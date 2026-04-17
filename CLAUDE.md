# CLAUDE.md — meetinghearer

AI assistant instructions for this project. Read this before touching any file.

---

## Project purpose

Real-time audio transcription CLI (`ja-JP`, extensible to other languages).
Streams microphone or file audio through a pluggable transcription engine
and writes timestamped transcripts to `data/`.

---

## Repository layout

```
meetinghearer/
├── CLAUDE.md              ← you are here
├── config.py              ← AppConfig (pydantic-settings); single source of truth for all settings
├── interfaces.py          ← AudioSource + TranscriptionEngine ABCs; imports models.py
├── models.py              ← TranscriptResult dataclass; no project imports (safe to import anywhere)
├── main.py                ← CLI entry point; factory functions + async orchestrator only
├── transcribe.py          ← original sync prototype; frozen, do not extend
├── sources/
│   ├── __init__.py        ←   re-exports MicrophoneAudioSource, FileAudioSource
│   ├── microphone.py      ←   MicrophoneAudioSource, MicrophoneError, list_input_devices()
│   └── file_source.py     ←   FileAudioSource, AudioFormatError
├── engines/
│   ├── __init__.py
│   ├── gcp.py             ←   GcpTranscriptionEngine
│   └── local.py           ←   LocalTranscriptionEngine (stub — not yet implemented)
├── data/                  ← transcript output; gitignored except .gitkeep
├── docs/                  ← prompt history and design notes
├── requirements.txt
├── .env                   ← secrets; gitignored
└── README.md
```

---

## Architecture rules

### 1. Dependency direction
```
main.py → config.py, interfaces.py, models.py
main.py → sources/*.py   (import only inside factory functions)
main.py → engines/*.py   (import only inside factory functions)
interfaces.py → models.py, config.py (TYPE_CHECKING only)
sources/*.py  → interfaces.py, config.py
engines/*.py  → interfaces.py, config.py, models.py
models.py     → (no project imports)
```
`interfaces.py` and `config.py` must never import from `sources/` or `engines/`.
`models.py` must never import from any other project module.

### 2. Adding a new source
1. Create `sources/<name>.py`, subclass `AudioSource` from `interfaces.py`
2. Accept only `AppConfig` in `__init__`; open resources in `__aenter__`
3. Implement `stream_audio()` as `async def` with `yield` (true async generator)
4. Implement `close()` to push sentinel into the internal queue (SIGINT pattern)
5. Export from `sources/__init__.py`
6. Add `case SourceType.X:` in `build_audio_source()` in `main.py`
7. Add `SourceType.X = "x"` to `config.py`

### 3. Adding a new engine
1. Create `engines/<name>.py`, subclass `TranscriptionEngine` from `interfaces.py`
2. Accept only `AppConfig` in `__init__`; build the API client in `__init__` (not `__aenter__`)
3. Implement `transcribe_stream()` as `async def` with `yield TranscriptResult(...)`
4. Yield results as they arrive — never buffer the full session before yielding
5. Export from `engines/__init__.py`
6. Add `case EngineType.X:` in `build_engine()` in `main.py`
7. Add `EngineType.X = "x"` to `config.py`

### 4. Async conventions
- All I/O is `async`; blocking calls (PyAudio, file reads, gRPC) go in threads
- Blocking → async bridge: `asyncio.to_thread()` for one-shot calls; `asyncio.Queue` + `loop.call_soon_threadsafe` for streaming results
- Async → blocking bridge: `asyncio.run_coroutine_threadsafe(queue.get(), loop).result()` inside threads
- Shutdown: `source.close()` pushes a sentinel `b""` into the queue — do NOT use `threading.Event`
- Signal handling: `loop.add_signal_handler`, not `signal.signal`

### 5. Configuration
- All tuneable values live in `AppConfig` — never hardcode constants outside `config.py`
- CLI args override env vars; env vars override field defaults (pydantic-settings priority)
- `.env` is loaded automatically — do NOT call `load_dotenv()` anywhere
- Required credential checks are in `@model_validator` in `AppConfig`, not in constructors
- GCP client credentials are loaded explicitly in `GcpTranscriptionEngine.__init__` via `service_account.Credentials.from_service_account_file`; ADC is the fallback

---

## Key data type: `TranscriptResult`

```python
@dataclass(frozen=True)
class TranscriptResult:
    text: str
    is_final: bool
    confidence: float = 0.0       # 0.0 for interim; populated for finals
    language_code: str = ""       # e.g. "ja-JP"; empty if engine doesn't report it
```

- Engines yield `TranscriptResult`; `handle_output` in `main.py` consumes it
- `is_final=False` → overwrite current terminal line
- `is_final=True` → print + append `[HH:MM:SS] [conf%] text` to transcript file
- Never use `\r` prefix strings as interim markers — use `is_final` flag

---

## GCP constraints (hard-won)

| Constraint | Detail |
|---|---|
| Speaker diarization | **Not supported in V2 streaming.** Batch only (`LongRunningRecognize`). |
| Model for streaming | Use `long`. `latest_short` rejects diarization config with HTTP 400. |
| Session limit | ~5 minutes. `GcpTranscriptionEngine` auto-reconnects via queue swap. |
| Recognizer | `projects/{project}/locations/global/recognizers/_` (default) |
| Auth | Explicit `service_account.Credentials` from config path; ADC fallback |

### GCP reconnect pattern
When the gRPC response iterator ends (session expired), `transcribe_stream` swaps `queue_ref[0]` to a fresh `asyncio.Queue`, puts `None` in the old queue to unblock the stuck `_request_iter` thread, and starts a new `_start_session_thread`. Audio produced during the swap is buffered in the new queue and consumed by the next session.

---

## Code standards

- **Python 3.11+** — use `match`, `StrEnum`, `X | Y` unions, `from __future__ import annotations`
- **Type hints** — all public functions and methods; `collections.abc` for generics
- **Docstrings** — all public classes and methods; NumPy style for parameters/returns
- **No bare `except`** — catch specific exceptions; re-raise or log with context
- **No `print` in library code** — use `engine.log()` (stderr) or raise; `print` only in `main.py`

---

## Output & files

- Transcripts: `data/meeting_transcript_YYYYMMDD.txt` — one per calendar day, append-only
- Format: `[HH:MM:SS] [confidence%] text`  (confidence omitted when 0)
- Never write output to project root
- `data/` is gitignored except `.gitkeep`

---

## What NOT to do

- Do not extend `transcribe.py` — it is a frozen prototype
- Do not add `diarization_config` to any streaming request — GCP will reject it
- Do not commit `.venv/`, `.env`, `.claude/`, or `data/*.txt`
- Do not import concrete source/engine classes at module level in `main.py`
- Do not call `load_dotenv()` — `pydantic-settings` handles `.env` automatically
- Do not buffer gRPC results in a list and return all at once — yield as they arrive
- Do not use `\r` string prefixes as interim markers — use `TranscriptResult.is_final`
- Do not initialize the GCP client in `__aenter__` — do it in `__init__`
