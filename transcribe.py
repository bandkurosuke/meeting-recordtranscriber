#!/usr/bin/env python3
"""
Real-time Japanese audio transcription with speaker diarization.
Streams microphone input to GCP Cloud Speech-to-Text V2 API via gRPC.

Usage:
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json
    export GCP_PROJECT_ID=your-project-id
    python transcribe.py
"""

import os
import queue
import signal
import sys
import threading
from datetime import datetime

from dotenv import load_dotenv
load_dotenv()

import pyaudio
from google.api_core.exceptions import GoogleAPICallError
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech as cloud_speech_types

# ---------------------------------------------------------------------------
# Audio configuration
# ---------------------------------------------------------------------------
RATE = 16000          # Hz
CHUNK = int(RATE / 10)  # 100ms frames
CHANNELS = 1
FORMAT = pyaudio.paInt16

# ---------------------------------------------------------------------------
# GCP configuration
# ---------------------------------------------------------------------------
PROJECT_ID = os.environ.get("GCP_PROJECT_ID", "")
RECOGNIZER = "projects/{project}/locations/global/recognizers/_"

# Custom phrase set – add domain-specific terms here
CUSTOM_PHRASES = [
    "山崎さん",
    "Antigravity",
    "VLESS",
]

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TRANSCRIPT_FILE = os.path.join(DATA_DIR, f"meeting_transcript_{datetime.now().strftime('%Y%m%d')}.txt")


# ---------------------------------------------------------------------------
# Microphone audio generator
# ---------------------------------------------------------------------------
class MicrophoneStream:
    """Opens a recording stream and yields audio chunks via a generator."""

    def __init__(self, rate: int = RATE, chunk: int = CHUNK):
        self._rate = rate
        self._chunk = chunk
        self._buffer: queue.Queue[bytes | None] = queue.Queue()
        self._audio_interface: pyaudio.PyAudio | None = None
        self._stream: pyaudio.Stream | None = None
        self.closed = True

    def __enter__(self):
        self._audio_interface = pyaudio.PyAudio()
        self._stream = self._audio_interface.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=self._rate,
            input=True,
            frames_per_buffer=self._chunk,
            stream_callback=self._fill_buffer,
        )
        self.closed = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.closed = True
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._audio_interface:
            self._audio_interface.terminate()
        self._buffer.put(None)  # sentinel to unblock generator

    def _fill_buffer(self, in_data, frame_count, time_info, status_flags):
        if status_flags:
            print(f"[WARN] PyAudio status: {status_flags}", file=sys.stderr)
        self._buffer.put(in_data)
        return None, pyaudio.paContinue

    def generator(self):
        while not self.closed:
            chunk = self._buffer.get()
            if chunk is None:
                return
            data = [chunk]
            # Drain any additional buffered chunks without blocking
            while True:
                try:
                    more = self._buffer.get(block=False)
                    if more is None:
                        return
                    data.append(more)
                except queue.Empty:
                    break
            yield b"".join(data)


# ---------------------------------------------------------------------------
# Request generator
# ---------------------------------------------------------------------------
def build_requests(audio_generator):
    """Yield StreamingRecognizeRequest objects from raw audio bytes."""
    # First message must be the config
    recognition_config = cloud_speech_types.RecognitionConfig(
        explicit_decoding_config=cloud_speech_types.ExplicitDecodingConfig(
            encoding=cloud_speech_types.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=RATE,
            audio_channel_count=CHANNELS,
        ),
        language_codes=["ja-JP"],
        model="long",
        features=cloud_speech_types.RecognitionFeatures(
            enable_word_time_offsets=False,
            enable_automatic_punctuation=True,
            # NOTE: Speaker diarization is not supported in V2 streaming mode.
            # It is only available in V2 batch (LongRunningRecognize) requests.
        ),
        adaptation=cloud_speech_types.SpeechAdaptation(
            phrase_sets=[
                cloud_speech_types.SpeechAdaptation.AdaptationPhraseSet(
                    inline_phrase_set=cloud_speech_types.PhraseSet(
                        phrases=[
                            cloud_speech_types.PhraseSet.Phrase(value=p, boost=10.0)
                            for p in CUSTOM_PHRASES
                        ]
                    )
                )
            ]
        ),
    )

    streaming_config = cloud_speech_types.StreamingRecognitionConfig(
        config=recognition_config,
        streaming_features=cloud_speech_types.StreamingRecognitionFeatures(
            interim_results=True,
        ),
    )

    config_request = cloud_speech_types.StreamingRecognizeRequest(
        recognizer=RECOGNIZER.format(project=PROJECT_ID),
        streaming_config=streaming_config,
    )
    yield config_request

    for chunk in audio_generator:
        yield cloud_speech_types.StreamingRecognizeRequest(audio=chunk)


# ---------------------------------------------------------------------------
# Response handler
# ---------------------------------------------------------------------------
def handle_responses(responses, transcript_file: str):
    """Print interim/final results and persist finals to file."""
    num_chars_printed = 0

    for response in responses:
        if not response.results:
            continue

        result = response.results[0]
        if not result.alternatives:
            continue

        transcript = result.alternatives[0].transcript

        if not result.is_final:
            # Overwrite current line with interim result
            overwrite = " " * num_chars_printed
            interim_line = f"\r{overwrite}\r{transcript}"
            sys.stdout.write(interim_line)
            sys.stdout.flush()
            num_chars_printed = len(interim_line)
        else:
            # Final result – print on new line and persist
            print(f"\r{transcript}" + " " * max(0, num_chars_printed - len(transcript)))
            num_chars_printed = 0

            with open(transcript_file, "a", encoding="utf-8") as f:
                timestamp = datetime.now().strftime("%H:%M:%S")
                f.write(f"[{timestamp}] {transcript}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if not PROJECT_ID:
        print(
            "ERROR: GCP_PROJECT_ID environment variable is not set.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        print(
            "ERROR: GOOGLE_APPLICATION_CREDENTIALS environment variable is not set.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Transcribing to: {TRANSCRIPT_FILE}")
    print("Press Ctrl+C to stop.\n")

    client = SpeechClient()

    # Mutable ref so the signal handler can reach the stream after it's opened
    stream_ref: list[MicrophoneStream | None] = [None]

    def _sigint_handler(sig, frame):
        print("\n[INFO] Stopping...", file=sys.stderr)
        if stream_ref[0] is not None:
            # Closing the stream sends a sentinel through the buffer, which
            # unblocks the audio generator → gRPC request stream ends →
            # streaming_recognize returns → handle_responses exits cleanly.
            stream_ref[0].closed = True
            stream_ref[0]._buffer.put(None)

    signal.signal(signal.SIGINT, _sigint_handler)

    with MicrophoneStream(RATE, CHUNK) as stream:
        stream_ref[0] = stream
        audio_gen = stream.generator()
        requests = build_requests(audio_gen)

        try:
            responses = client.streaming_recognize(requests=requests)
            handle_responses(responses, TRANSCRIPT_FILE)
        except GoogleAPICallError as e:
            print(f"\n[ERROR] gRPC / API error: {e}", file=sys.stderr)
            sys.exit(1)
        except OSError as e:
            print(f"\n[ERROR] Audio device error: {e}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
