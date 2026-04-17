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
