"""
Local transcription engine for Apple M3 using mlx-whisper.

Architecture
------------
Audio chunks arrive as raw PCM bytes from the AudioSource.  Because Whisper is
not a streaming model, we must accumulate audio until a natural speech boundary
is detected and then transcribe the whole segment in one shot.

  AudioSource
      │  bytes (PCM s16le / f32le)
      ▼
  _AudioVADBuffer              ← accumulate + VAD
      │  numpy f32 array when flush triggered
      ▼
  ThreadPoolExecutor           ← mlx-whisper (blocks; must NOT run on event loop)
      │  TranscriptResult
      ▼
  async generator → caller

Flush is triggered by either:
  1. Silence detected: ``vad_silence_duration_s`` consecutive seconds of audio
     whose RMS falls below ``vad_silence_db`` AND the buffer already contains at
     least ``vad_min_speech_s`` of audio.
  2. Force-flush timeout: ``force_flush_s`` elapsed since last flush.

Custom phrases are joined and passed as Whisper's ``initial_prompt`` to bias the
model toward domain-specific vocabulary.
"""

from __future__ import annotations

import asyncio
import logging
import math
import struct
import time
from collections.abc import AsyncGenerator
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from interfaces import TranscriptionEngine
from models import TranscriptResult

if TYPE_CHECKING:
    from config import AppConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_INT16_MAX = 32768.0  # divisor for int16 → float32 normalisation


def _pcm_to_f32(raw: bytes) -> np.ndarray:
    """
    Convert raw PCM bytes (signed 16-bit little-endian) to float32 in [-1, 1].

    Parameters
    ----------
    raw:
        Raw PCM bytes from the audio source.

    Returns
    -------
    numpy.ndarray
        1-D float32 array.
    """
    count = len(raw) // 2  # 2 bytes per int16 sample
    samples = struct.unpack_from(f"<{count}h", raw)
    return np.array(samples, dtype=np.float32) / _INT16_MAX


def _rms_db(samples: np.ndarray) -> float:
    """
    Compute RMS energy of *samples* in dBFS.

    Returns ``-inf`` for an empty or all-zero array to avoid ``log10(0)``.

    Parameters
    ----------
    samples:
        Float32 audio samples in [-1, 1].

    Returns
    -------
    float
        RMS level in dBFS (≤ 0).
    """
    if samples.size == 0:
        return -math.inf
    rms = math.sqrt(float(np.mean(samples ** 2)))
    if rms == 0.0:
        return -math.inf
    return 20.0 * math.log10(rms)


# ---------------------------------------------------------------------------
# VAD buffer
# ---------------------------------------------------------------------------


class _AudioVADBuffer:
    """
    Accumulates PCM audio and decides when to flush to Whisper.

    Parameters
    ----------
    sample_rate:
        Audio sample rate in Hz.
    silence_db:
        dBFS threshold below which a frame is considered silent.
    silence_duration_s:
        Consecutive seconds of silence needed to trigger a flush.
    min_speech_s:
        Minimum speech duration in buffer before a silence flush is allowed.
    """

    def __init__(
        self,
        sample_rate: int,
        silence_db: float,
        silence_duration_s: float,
        min_speech_s: float,
    ) -> None:
        self._sample_rate = sample_rate
        self._silence_db = silence_db
        self._silence_frames_needed = int(silence_duration_s * sample_rate)
        self._min_speech_frames = int(min_speech_s * sample_rate)

        self._buf: list[np.ndarray] = []
        self._total_frames: int = 0
        self._consecutive_silence_frames: int = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def duration_s(self) -> float:
        """Seconds of audio currently in the buffer."""
        return self._total_frames / self._sample_rate

    @property
    def should_flush_on_silence(self) -> bool:
        """
        ``True`` when both silence duration and minimum speech conditions are met.
        """
        return (
            self._consecutive_silence_frames >= self._silence_frames_needed
            and self._total_frames >= self._min_speech_frames
        )

    def push(self, samples: np.ndarray) -> None:
        """
        Append *samples* to the buffer and update silence tracking.

        Parameters
        ----------
        samples:
            Float32 PCM samples for one audio chunk.
        """
        self._buf.append(samples)
        self._total_frames += len(samples)

        if _rms_db(samples) < self._silence_db:
            self._consecutive_silence_frames += len(samples)
        else:
            self._consecutive_silence_frames = 0

    def flush(self) -> np.ndarray:
        """
        Return buffered audio as a single contiguous float32 array and reset.

        Returns
        -------
        numpy.ndarray
            Concatenated audio samples, or an empty array if the buffer is empty.
        """
        if not self._buf:
            return np.array([], dtype=np.float32)
        audio = np.concatenate(self._buf)
        self._buf = []
        self._total_frames = 0
        self._consecutive_silence_frames = 0
        return audio

    def trim_trailing_silence(self, audio: np.ndarray, chunk_size: int = 512) -> np.ndarray:
        """
        Remove trailing silent frames from *audio* before passing to Whisper.

        Trimming trailing silence reduces hallucination on quiet segments.

        Parameters
        ----------
        audio:
            Float32 audio array to trim.
        chunk_size:
            Frame window for silence scanning (from the end).

        Returns
        -------
        numpy.ndarray
            Trimmed float32 audio.
        """
        if audio.size == 0:
            return audio

        # Walk backwards in chunk_size windows, removing silent tail frames.
        end = len(audio)
        while end >= chunk_size:
            window = audio[end - chunk_size : end]
            if _rms_db(window) >= self._silence_db:
                break
            end -= chunk_size

        return audio[:end] if end > 0 else audio


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class LocalM3TranscriptionEngine(TranscriptionEngine):
    """
    Transcription engine that runs mlx-whisper locally on Apple M3.

    The heavy ML inference is offloaded to a ``ThreadPoolExecutor`` with a
    single worker to serialise calls and avoid blocking the asyncio event loop.

    Parameters
    ----------
    config:
        Application configuration.  Relevant fields:
        ``local_model_repo``, ``language_code``, ``custom_phrases``,
        ``force_flush_s``, ``vad_silence_db``, ``vad_silence_duration_s``,
        ``vad_min_speech_s``, ``sample_rate``, ``interim_results``.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._executor: ThreadPoolExecutor | None = None
        # Build initial_prompt from custom phrases (joined, comma-separated).
        self._initial_prompt: str = ", ".join(config.custom_phrases) if config.custom_phrases else ""

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "LocalM3TranscriptionEngine":
        """Import mlx-whisper lazily and warm up the model."""
        try:
            import mlx_whisper  # noqa: F401  — verify import succeeds
        except ImportError as exc:
            raise ImportError(
                "mlx-whisper is required for engine_type='local_m3'. "
                "Install it with: pip install mlx-whisper"
            ) from exc

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx_whisper")
        logger.info(
            "LocalM3TranscriptionEngine: loading model '%s'…", self._config.local_model_repo
        )
        # Warm up: load weights into memory on the ML thread.
        await asyncio.get_event_loop().run_in_executor(self._executor, self._warm_up)
        logger.info("LocalM3TranscriptionEngine: model ready.")
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    # ------------------------------------------------------------------
    # TranscriptionEngine interface
    # ------------------------------------------------------------------

    async def transcribe_stream(
        self,
        audio_stream: AsyncGenerator[bytes, None],
    ) -> AsyncGenerator[TranscriptResult, None]:
        """
        Consume raw PCM chunks and yield :class:`~models.TranscriptResult`.

        Interim results are never yielded by this engine because Whisper
        operates on complete segments; ``is_final`` is always ``True``.

        Parameters
        ----------
        audio_stream:
            Async generator of raw PCM bytes from the audio source.
        """
        assert self._executor is not None, "__aenter__ must be called first"

        vad = _AudioVADBuffer(
            sample_rate=self._config.sample_rate,
            silence_db=self._config.vad_silence_db,
            silence_duration_s=self._config.vad_silence_duration_s,
            min_speech_s=self._config.vad_min_speech_s,
        )
        last_flush_time = time.monotonic()

        async for raw in audio_stream:
            samples = _pcm_to_f32(raw)
            vad.push(samples)

            elapsed_since_flush = time.monotonic() - last_flush_time
            force = elapsed_since_flush >= self._config.force_flush_s

            if vad.should_flush_on_silence or force:
                audio = vad.flush()
                last_flush_time = time.monotonic()

                if audio.size == 0:
                    continue

                audio = vad.trim_trailing_silence(audio)
                if audio.size == 0:
                    continue

                result = await self._run_inference(audio)
                if result is not None:
                    yield result

        # Drain any remaining audio at end-of-stream.
        audio = vad.flush()
        if audio.size > 0:
            audio = vad.trim_trailing_silence(audio)
            if audio.size > 0:
                result = await self._run_inference(audio)
                if result is not None:
                    yield result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _warm_up(self) -> None:
        """
        Load the Whisper model weights on the ML thread.

        Called once during ``__aenter__`` so the first real transcription
        call is not slowed by model loading.
        """
        import mlx_whisper

        # Transcribe one second of silence to force weight loading.
        silence = np.zeros(self._config.sample_rate, dtype=np.float32)
        mlx_whisper.transcribe(
            silence,
            path_or_hf_repo=self._config.local_model_repo,
            language=self._config.language_code.split("-")[0],  # "ja-JP" → "ja"
        )

    def _transcribe_sync(self, audio: np.ndarray) -> dict:
        """
        Run Whisper inference synchronously on the ML thread.

        Parameters
        ----------
        audio:
            Float32 audio samples in [-1, 1] at the configured sample rate.

        Returns
        -------
        dict
            Raw mlx-whisper result dict (``{"text": ..., "segments": [...], ...}``).
        """
        import mlx_whisper

        kwargs: dict = {
            "path_or_hf_repo": self._config.local_model_repo,
            "language": self._config.language_code.split("-")[0],
            "fp16": True,
        }
        if self._initial_prompt:
            kwargs["initial_prompt"] = self._initial_prompt

        return mlx_whisper.transcribe(audio, **kwargs)

    async def _run_inference(self, audio: np.ndarray) -> TranscriptResult | None:
        """
        Offload ``_transcribe_sync`` to the executor and build a result.

        Returns ``None`` if the transcription is empty or whitespace-only.

        Parameters
        ----------
        audio:
            Float32 audio ready for Whisper.
        """
        loop = asyncio.get_event_loop()
        raw = await loop.run_in_executor(self._executor, self._transcribe_sync, audio)

        text: str = raw.get("text", "").strip()
        if not text:
            return None

        # Whisper does not expose per-result confidence scores; use 0.0.
        return TranscriptResult(
            text=text,
            is_final=True,
            confidence=0.0,
            language_code=self._config.language_code,
        )
