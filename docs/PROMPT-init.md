Init
---

You are an expert Cloud Architect and Python Developer. Your task is to scaffold a real-time audio transcription tool using Google Cloud Platform (GCP).

**Core Objective:**
Build a Python-based CLI application that captures local microphone audio and streams it to the GCP Cloud Speech-to-Text V2 API via gRPC, outputting real-time Japanese text with rolling speaker diarization.

**Technical Stack & Requirements:**
1.  **Language/Environment:** Python 3.11+, using `google-cloud-speech` (V2 API explicitly, avoid V1).
2.  **Audio Capture:** Use `pyaudio` to capture local microphone input at 16000Hz, 16-bit, mono.
3.  **Streaming Protocol:** Implement a bidirectional gRPC stream (`streaming_recognize`).
4.  **Model Configuration:**
    * Language Code: `ja-JP`
    * Model: `latest_short` (optimized for streaming) or `chirp` if available for streaming in the current region.
    * Features: Enable speaker diarization (`min_speaker_count=2`, `max_speaker_count=6`).
    * Speech Adaptation: Implement a placeholder `PhraseSet` for custom dictionary injection (e.g., passing "山崎さん", "Antigravity", "VLESS").
5.  **Output Handling:**
    * Parse the streaming responses and print intermediate (is_final=False) and final (is_final=True) results to the console.
    * Format the final output to standard stdout as: `[Speaker X]: Transcribed text...`
    * Append all final results to a local `meeting_transcript_YYYYMMDD.txt` file.

**Implementation Constraints:**
* Implement robust exception handling for gRPC stream disconnections or audio buffer overflows.
* Use a generator pattern for the audio stream to ensure memory efficiency.
* Assume the GCP Service Account credentials are provided via the `GOOGLE_APPLICATION_CREDENTIALS` environment variable. Do not hardcode auth.
* Provide a `requirements.txt` file.

Please output the complete, executable Python script and the requirements file.




# error
[ERROR] gRPC / API error: 400 Config contains unsupported fields. See `error_details_ext` extension for details. [field_violations {
  field: "config.features.diarization_config"
  description: "Recognizer does not support feature: speaker_diarization"
}


the program cannot be stopped by ctrlc -> it says [INFO] Stopping...

adjust: create an data folder, and move any output files there.
create an appropriate .gitignore for this project



V2 modularization
---

To transition this codebase from a "vibed" prototype to a production-grade, scalable application, we must abandon procedural scripting and adopt a modular architecture. 

For your specific requirements (switching between local M3/remote GCP, and file/real-time streams), the optimal approach is the **Strategy Pattern** combined with **Dependency Injection**. We will define abstract base classes (or Protocols) for `AudioSource` and `Transcriber`, allowing you to swap implementations at runtime via a configuration file or CLI arguments.

Furthermore, for the local M3 execution, standard OpenAI Whisper is inefficient. The prompt must explicitly direct the AI to use **Apple MLX** (`mlx-whisper`) or **Faster-Whisper** to properly utilize the Apple Silicon GPU, and it must implement chunked buffering for local real-time streaming, as local models do not natively support gRPC-style continuous streams.

Here is the sequence of highly structured prompts to feed into Claude Code or your AI assistant. Execute these sequentially.

### Prompt 1: Core Architecture, Interfaces, and Configuration
This prompt establishes the DRY, scalable skeleton of the application.

```text
You are an expert Python Architect. We are refactoring a prototype transcription script into a production-grade CLI application. The system must support switching between local/remote AI models and file/real-time audio sources.

1. Create a `config.py` using `pydantic` (or `dataclasses` with `argparse`) to handle application settings (e.g., source type, engine type, model name, GCP credentials path).
2. Create an `interfaces.py` file using Python `abc.ABC` or `typing.Protocol`.
3. Define an `AudioSource` interface with an async generator method `stream_audio() -> AsyncGenerator[bytes, None]`.
4. Define a `TranscriptionEngine` interface with an async method `transcribe_stream(audio_stream: AsyncGenerator[bytes, None]) -> AsyncGenerator[str, None]`.
5. Ensure strict type hinting and docstrings throughout. Do not implement the concrete classes yet; just build the interfaces, configuration models, and a basic `main.py` orchestrator that injects these dependencies based on CLI arguments.
```

Save important informations in documents for later reference. Save an CLAUDE.md you see fit. Guarentee efficiency, code maintainability, resuability, configurationable, scalable, token reduction cost


### Prompt 2: Audio Source Implementations (File vs. Mic)
This prompt builds the ingestion layer, handling both static files and live buffers.

```text
Build the concrete implementations for the `AudioSource` interface defined previously. Create a `sources.py` file.

1. Implement `FileAudioSource(AudioSource)`: It should take a file path, read a `.wav` file, and yield raw PCM audio chunks (e.g., 1024 frames at a time) to simulate a stream. Include a simulated real-time delay (sleep) if a `--simulate-realtime` flag is passed.
2. Implement `MicrophoneAudioSource(AudioSource)`: Use `pyaudio` to capture the default system microphone. It must run the blocking PyAudio stream in a separate thread or use `asyncio` to yield non-blocking chunks into an `asyncio.Queue`, ensuring the main event loop is not blocked. Capture at 16kHz, 16-bit Mono.
3. Add robust error handling for missing files and microphone permission/device allocation failures.
```

### Prompt 3: The GCP Remote Transcriber
This adapts your existing demo into the new architectural pattern.

```text
Build the `GcpTranscriptionEngine(TranscriptionEngine)` implementation in an `engines/gcp.py` file.

1. It must consume the `AsyncGenerator[bytes, None]` from the `AudioSource`.
2. Use the `google-cloud-speech` V2 library.
3. Map the incoming byte chunks to GCP's `StreamingRecognizeRequest` and yield the transcribed text back to the orchestrator.
4. Keep the initialization of the GCP client in the class `__init__`, loading credentials securely from the environment or config.
5. Ensure it yields only `is_final=True` results, or optionally yields intermediate results with a specific dataclass/flag to differentiate them for the UI/console output.
```


enhance: let custom phase to be configurable by external config file.


~~~
The current `GcpTranscriptionEngine` is crashing with 'Max duration of 5 minutes reached for stream.' This is a known GCP quota limit. 

Please refactor the `GcpTranscriptionEngine` to implement the "Infinite Streaming" pattern.

**Requirements:**
1. **Time Tracking:** Implement a timer inside the transcription loop to track the age of the current gRPC stream.
2. **Graceful Restart:** When the stream duration reaches 290 seconds (just before the 300-second limit), initiate a stream restart.
3. **Buffer Management:** You must not drop audio from the `AudioSource` while the new stream is connecting. Maintain a local audio buffer or queue. 
4. **Result Bridging:** When the stream restarts, the first few seconds of the new stream might overlap with the final audio of the old stream (to preserve context). Handle the logic to ensure that final text outputs are concatenated cleanly and that overlapping audio doesn't result in heavily duplicated text printed to the console.
5. Ensure that the `is_final=True` flags are properly parsed and flushed to the output `.txt` file before closing the old stream.

Keep the implementation within the existing Strategy Pattern architecture we established.
~~~


### Prompt 4: The Local M3 Transcriber (Apple Silicon Optimized)
This is the most complex step. Local models are batch-oriented, so we must build a sliding window or Voice Activity Detection (VAD) buffer to simulate streaming.

```text
Build the `LocalM3TranscriptionEngine(TranscriptionEngine)` in an `engines/local_m3.py` file. 

1. Environment constraint: This will run on an Apple M3 chip. Use `mlx-whisper` (Apple's MLX framework) or `faster-whisper` configured for the `coreml` / `auto` execution provider to ensure GPU acceleration.
2. Streaming workaround: Local Whisper models do not stream natively. You must implement a buffer mechanism.
   - Accumulate the raw bytes from the `AudioSource` stream.
   - Use a basic Voice Activity Detection (VAD) library (like `webrtcvad` or `silero-vad`) OR a simple silence-threshold energy calculation to detect when a speaker pauses.
   - When a pause is detected, flush the accumulated buffer to the local Whisper model for transcription, yield the text, and clear the buffer.
3. Add a fallback timeout: If no silence is detected for X seconds (configurable, e.g., 5 seconds), force-flush the buffer to prevent infinite latency.
4. Ensure the heavy ML inference runs in a `ThreadPoolExecutor` or `ProcessPoolExecutor` so it does not block the async event loop receiving the audio chunks.
```

[INFO] Received SIGINT, shutting down...


### Architectural Notes for Your Review
* **Latency:** The local M3 implementation (Prompt 4) will inherently have higher latency than GCP's gRPC stream. You are chunking audio based on silence and processing it in micro-batches.
* **Dependency Management:** Segregate your dependencies. GCP requires `google-cloud-speech`. Local M3 requires `mlx-whisper` or `faster-whisper`, plus `pyaudio` and potentially a VAD library. Use optional dependency groups in your `pyproject.toml` or `requirements.txt` (e.g., `pip install .[gcp,local]`) so the tool remains lightweight if deployed in an environment that only needs one backend.



- [ ] postprocess: review errors, diaryzation
- [ ] problem: local model accuracy bad

