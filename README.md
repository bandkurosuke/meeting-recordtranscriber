# meetinghearer

Real-time Japanese audio transcription CLI using GCP Cloud Speech-to-Text V2.

## What it does

- Captures microphone input and streams it to the GCP Speech-to-Text V2 API via gRPC
- Outputs interim (live) and final transcriptions to the console in real time
- Appends all final results with timestamps to a daily transcript file: `data/meeting_transcript_YYYYMMDD.txt`

> **Note on speaker diarization:** The V2 streaming API does not support speaker diarization. Diarization is only available in V2 batch (`LongRunningRecognize`) mode.

## Requirements

- Python 3.11+
- A GCP project with the **Cloud Speech-to-Text API** enabled
- A GCP Service Account with the `Cloud Speech Client` role, and its JSON key file downloaded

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

## Configuration

Create a `.env` file in the project root (or export the variables directly):

```ini
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json
GCP_PROJECT_ID=my-gcp-project
```

The app loads `.env` automatically via `python-dotenv`.

### Custom vocabulary

To boost recognition of domain-specific terms (names, product names, technical jargon), edit the `CUSTOM_PHRASES` list near the top of `transcribe.py`:

```python
CUSTOM_PHRASES = [
    "山崎さん",
    "Antigravity",
    "VLESS",
    # add your terms here
]
```

## Usage

```bash
.venv/bin/python transcribe.py
```

Press **Ctrl+C** to stop. The transcript file is written to the `data/` folder.

### Example console output

```
Transcribing to: data/meeting_transcript_20260417.txt
Press Ctrl+C to stop.

本日はお忙しい中お集まりいただき、ありがとうございます。
こちらこそ、よろしくお願いします。
```

### Example transcript file (`data/meeting_transcript_20260417.txt`)

```
[09:01:32] 本日はお忙しい中お集まりいただき、ありがとうございます。
[09:01:38] こちらこそ、よろしくお願いします。
```

## Architecture

```
Microphone (PyAudio)
      │  16kHz / 16-bit PCM / mono
      ▼
MicrophoneStream.generator()   ← memory-efficient generator; drains internal queue
      │  raw bytes
      ▼
build_requests()               ← wraps bytes in StreamingRecognizeRequest protos
      │  first msg = config, subsequent = audio
      ▼
SpeechClient.streaming_recognize()   ← bidirectional gRPC stream (V2 API)
      │  StreamingRecognizeResponse
      ▼
handle_responses()
  ├── interim result → overwrite current terminal line
  └── final result   → print + append to transcript file
```

## API details

| Setting | Value |
|---|---|
| API version | V2 (`google-cloud-speech` ≥ 2.21) |
| Recognizer | `projects/{project}/locations/global/recognizers/_` (default) |
| Language | `ja-JP` |
| Model | `long` |
| Encoding | `LINEAR16` |
| Sample rate | 16000 Hz |
| Speaker diarization | not supported in streaming mode |
| Interim results | enabled |
| Automatic punctuation | enabled |

## Troubleshooting

**`OSError: [Errno -9996] Invalid input device`**
— No microphone found or wrong device index. List devices with:
```bash
.venv/bin/python -c "import pyaudio; p = pyaudio.PyAudio(); [print(p.get_device_info_by_index(i)) for i in range(p.get_device_count())]"
```

**`google.api_core.exceptions.PermissionDenied`**
— The service account does not have the Speech-to-Text API permission, or the API is not enabled in the project.

**`400 Config contains unsupported fields: diarization_config`**
— Speaker diarization is not supported by the V2 streaming API. It has been removed from the config.
