# meetinghearer

Real-time audio transcription CLI using GCP Cloud Speech-to-Text V2.
Supports microphone and file sources, configurable language and model, and pluggable transcription engines.

## What it does

- Streams microphone or audio file input to the GCP Speech-to-Text V2 API via gRPC
- Yields interim (live) and final transcriptions to the console in real time
- Appends final results with timestamps and confidence scores to a daily transcript file: `data/meeting_transcript_YYYYMMDD.txt`
- Automatically reconnects when the GCP 5-minute streaming session expires

> **Note on speaker diarization:** The V2 streaming API does not support speaker diarization. Diarization is only available in V2 batch (`LongRunningRecognize`) mode.

---

## Requirements

- Python 3.11+
- A GCP project with the **Cloud Speech-to-Text API** enabled
- A GCP Service Account with the `Cloud Speech Client` role, and its JSON key downloaded

---

## Setup

### 1. Install system dependencies

**macOS:**
```bash
brew install portaudio
```

**Ubuntu/Debian:**
```bash
sudo apt-get install portaudio19-dev
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure credentials

Create a `.env` file in the project root:

```ini
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json
GCP_PROJECT_ID=my-gcp-project
```

Settings are loaded automatically by `pydantic-settings` — no manual `export` needed.

---

## Usage

```bash
# Microphone → GCP (default)
.venv/bin/python main.py

# Audio file → GCP
.venv/bin/python main.py --source file --audio-file recording.wav

# Suppress interim results (print finals only)
.venv/bin/python main.py --no-interim

# Simulate real-time playback speed from a file
.venv/bin/python main.py --source file --audio-file recording.wav --simulate-realtime

# Different language / model
.venv/bin/python main.py --language en-US --model long
```

Press **Ctrl+C** to stop gracefully.

### All options

```
--source {mic,file}         Audio input source (default: mic)
--audio-file PATH           Path to .wav file (required when --source=file)
--engine {gcp,local}        Transcription backend (default: gcp)
--model NAME                Model name for the selected engine (default: long)
--language CODE             BCP-47 language code (default: ja-JP)
--gcp-project-id ID         GCP project ID (overrides .env)
--output-dir PATH           Transcript output directory (default: data/)
--simulate-realtime         Throttle file playback to real-time speed
--no-interim                Suppress interim results; show finals only
```

### Example console output

```
Source  : mic
Engine  : gcp  (long)
Language: ja-JP
Output  : data/meeting_transcript_20260417.txt
Press Ctrl+C to stop.

本日はお忙しい中お集まりいただき、          ← interim (overwritten in place)
本日はお忙しい中お集まりいただき、ありがとうございます。   ← final
こちらこそ、よろしくお願いします。
```

### Example transcript file (`data/meeting_transcript_20260417.txt`)

```
[09:01:32] [97%] 本日はお忙しい中お集まりいただき、ありがとうございます。
[09:01:38] [95%] こちらこそ、よろしくお願いします。
```

---

## Architecture

```
main.py
  build_audio_source(config)          build_engine(config)
         │                                    │
         ▼                                    ▼
  AudioSource (ABC)             TranscriptionEngine (ABC)
  sources/microphone.py         engines/gcp.py
  sources/file_source.py        engines/local.py  (stub)

         │ async for bytes               │ async for TranscriptResult
         └──────────────────────────────►│
                                         │
                              ┌──────────┴──────────┐
                              │   Two-queue bridge   │
                              │                      │
                              │  audio_queue         │  (async → thread)
                              │  asyncio.Queue       │
                              │       │              │
                              │  gRPC thread         │
                              │  streaming_recognize │
                              │       │              │
                              │  result_queue        │  (thread → async)
                              │  asyncio.Queue       │
                              └──────────┬───────────┘
                                         │ TranscriptResult
                                         ▼
                                   handle_output()
                                  ├── interim → overwrite terminal line
                                  └── final   → print + append to file
```

**Key data type:** `TranscriptResult(text, is_final, confidence, language_code)` — a frozen dataclass passed from engine to output handler. Replaces the fragile `\r`-prefix string convention.

**Reconnect:** When the GCP 5-minute streaming limit is reached, `transcribe_stream` swaps the audio queue and starts a new gRPC session transparently.

---

## File layout

```
meetinghearer/
├── main.py               CLI entry point + DI orchestrator
├── config.py             AppConfig (pydantic-settings)
├── interfaces.py         AudioSource + TranscriptionEngine ABCs
├── models.py             TranscriptResult dataclass
├── sources/
│   ├── microphone.py     MicrophoneAudioSource
│   └── file_source.py    FileAudioSource
├── engines/
│   ├── gcp.py            GcpTranscriptionEngine
│   └── local.py          LocalTranscriptionEngine (stub)
├── transcribe.py         Original sync prototype (frozen reference)
├── data/                 Transcript output (gitignored except .gitkeep)
├── docs/                 Prompt history
├── requirements.txt
└── .env                  Secrets (gitignored)
```

---

## API / config reference

| Setting | Config field | CLI flag | Default |
|---|---|---|---|
| Audio source | `source_type` | `--source` | `mic` |
| Audio file path | `audio_file` | `--audio-file` | — |
| Engine | `engine_type` | `--engine` | `gcp` |
| Model | `model_name` | `--model` | `long` |
| Language | `language_code` | `--language` | `ja-JP` |
| GCP project | `gcp_project_id` | `--gcp-project-id` | `$GCP_PROJECT_ID` |
| Output dir | `output_dir` | `--output-dir` | `data/` |
| Interim results | `interim_results` | `--no-interim` | `True` |
| Real-time sim | `simulate_realtime` | `--simulate-realtime` | `False` |
| Sample rate | `sample_rate` | — | `16000` Hz |
| Channels | `channels` | — | `1` (mono) |
| Chunk duration | `chunk_ms` | — | `100` ms |

**GCP constraints:**

| Constraint | Detail |
|---|---|
| Speaker diarization | Not supported in V2 streaming (batch only) |
| Model | Use `long`; `latest_short` rejects diarization config |
| Session limit | ~5 minutes; auto-reconnect is handled internally |
| Recognizer | `projects/{project}/locations/global/recognizers/_` |

---

## Custom vocabulary

Edit `custom_phrases` in `config.py` or override in a subclass of `AppConfig`:

```python
CUSTOM_PHRASES = [
    "山崎さん",
    "Antigravity",
    "VLESS",
]
```

---

## Troubleshooting

**`MicrophoneError: Failed to open microphone`**
— List available devices:
```bash
.venv/bin/python -m sources.microphone
```

**`google.api_core.exceptions.PermissionDenied`**
— The service account lacks the Speech-to-Text API permission, or the API is not enabled in the project.

**`FileNotFoundError: GCP credentials file not found`**
— Check `GOOGLE_APPLICATION_CREDENTIALS` path in `.env`.

**`AudioFormatError: WAV file format mismatch`**
— Re-encode with ffmpeg:
```bash
ffmpeg -i input.wav -ar 16000 -ac 1 -sample_fmt s16 output.wav
```

**`400 Config contains unsupported fields: diarization_config`**
— Speaker diarization is not supported by the V2 streaming API.
