"""
Abstract interfaces for audio sources and transcription engines.

Concrete implementations must subclass ``AudioSource`` and
``TranscriptionEngine`` and override every abstract method.

Design notes
------------
* Both interfaces use async generators so the orchestrator can consume
  audio and text with a single ``async for`` loop without buffering the
  entire stream in memory.
* Context-manager protocol (``__aenter__`` / ``__aexit__``) is part of
  the contract so implementations can manage resources (device handles,
  network connections, thread pools) in a predictable lifecycle.
* ``AudioSource.stream_audio`` returns raw PCM bytes whose encoding is
  determined by ``AppConfig`` (sample_rate, channels, LINEAR16).
  Engines must not assume a specific encoding beyond what the config
  promises.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator
from types import TracebackType
from typing import TYPE_CHECKING

from models import TranscriptResult

if TYPE_CHECKING:
    from config import AppConfig


# ---------------------------------------------------------------------------
# Audio source interface
# ---------------------------------------------------------------------------


class AudioSource(ABC):
    """
    Interface for audio input sources.

    An ``AudioSource`` encapsulates everything needed to produce a stream
    of raw PCM audio chunks.  Concrete examples would be:

    * ``MicrophoneSource``  — wraps PyAudio microphone capture
    * ``FileAudioSource``   — reads and re-chunks a WAV / FLAC / RAW file

    Lifecycle
    ---------
    Resources (device handles, file descriptors) must be acquired in
    ``__aenter__`` and released in ``__aexit__``.  The orchestrator
    always uses the source as an async context manager::

        async with source:
            async for chunk in source.stream_audio():
                ...

    Parameters
    ----------
    config:
        The application configuration instance.  Implementations must
        respect ``config.sample_rate``, ``config.channels``, and
        ``config.chunk_frames``.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    @abstractmethod
    async def __aenter__(self) -> AudioSource:
        """Acquire hardware / file resources."""
        ...

    @abstractmethod
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Release hardware / file resources.

        Must not suppress exceptions (return ``None`` or ``False``).
        """
        ...

    # ------------------------------------------------------------------
    # Core method
    # ------------------------------------------------------------------

    @abstractmethod
    def stream_audio(self) -> AsyncGenerator[bytes, None]:
        """
        Yield raw PCM audio chunks until the source is exhausted or closed.

        Yields
        ------
        bytes
            A single chunk of raw PCM audio.  The chunk size is determined
            by ``config.chunk_frames`` but may vary (e.g. on the final
            chunk of a file).  Each chunk is always a complete number of
            frames (``len(chunk) % (channels * bytes_per_sample) == 0``).

        Notes
        -----
        Implementations should be declared as ``async def stream_audio(self)``
        using ``yield`` so they are true async generators.  Example::

            async def stream_audio(self) -> AsyncGenerator[bytes, None]:
                while not self._closed:
                    chunk = await self._read_chunk()
                    yield chunk
        """
        ...

    # ------------------------------------------------------------------
    # Optional: graceful shutdown hook
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """
        Signal the source to stop producing audio and release resources.

        The default implementation is a no-op.  Implementations that run
        background threads or tasks should override this to unblock their
        internal queues / event loops cleanly (e.g. send a sentinel value).

        The orchestrator calls this method when a shutdown signal is received
        *before* the ``async with`` block exits normally.
        """


# ---------------------------------------------------------------------------
# Transcription engine interface
# ---------------------------------------------------------------------------


class TranscriptionEngine(ABC):
    """
    Interface for transcription backends.

    A ``TranscriptionEngine`` consumes a stream of raw PCM audio bytes and
    produces a stream of transcribed text strings.  Concrete examples:

    * ``GcpTranscriptionEngine``   — uses GCP Speech-to-Text V2 gRPC streaming
    * ``LocalTranscriptionEngine`` — uses a local Whisper / Vosk model

    Lifecycle
    ---------
    Same async context-manager contract as ``AudioSource``.  The orchestrator
    opens the engine once and may call ``transcribe_stream`` multiple times
    (e.g. after a gRPC stream timeout / reconnect)::

        async with engine:
            async for result in engine.transcribe_stream(source.stream_audio()):
                if result.is_final:
                    print(result.text)

    Parameters
    ----------
    config:
        Application configuration.  Engines must respect ``config.model_name``,
        ``config.language_code``, ``config.sample_rate``, and
        ``config.custom_phrases``.
    """

    def __init__(self, config: AppConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Context manager protocol
    # ------------------------------------------------------------------

    @abstractmethod
    async def __aenter__(self) -> TranscriptionEngine:
        """Initialise API clients, load local models, etc."""
        ...

    @abstractmethod
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Flush buffers, close connections, unload models, etc."""
        ...

    # ------------------------------------------------------------------
    # Core method
    # ------------------------------------------------------------------

    @abstractmethod
    def transcribe_stream(
        self,
        audio_stream: AsyncGenerator[bytes, None],
    ) -> AsyncGenerator[TranscriptResult, None]:
        """
        Consume *audio_stream* and yield :class:`~models.TranscriptResult` objects.

        The method must yield results as soon as they are available —
        do not buffer the full session before yielding.  Both interim
        (``is_final=False``) and final (``is_final=True``) results may be
        yielded; the orchestrator decides what to display and persist.

        Parameters
        ----------
        audio_stream:
            An async generator of raw PCM bytes, as produced by
            ``AudioSource.stream_audio()``.

        Yields
        ------
        TranscriptResult
            A transcribed segment with ``is_final``, ``confidence``, and
            ``language_code`` metadata.

        Notes
        -----
        Implementations should be declared as ``async def transcribe_stream``
        using ``yield``::

            async def transcribe_stream(
                self, audio_stream: AsyncGenerator[bytes, None]
            ) -> AsyncGenerator[TranscriptResult, None]:
                async for chunk in audio_stream:
                    result = await self._api.send(chunk)
                    if result:
                        yield TranscriptResult(text=result.text, is_final=result.final)
        """
        ...

    # ------------------------------------------------------------------
    # Optional: metadata
    # ------------------------------------------------------------------

    @property
    def engine_name(self) -> str:
        """Human-readable name of the engine (used in log output)."""
        return self.__class__.__name__

    def log(self, message: str) -> None:
        """Emit a labelled message to stderr."""
        print(f"[{self.engine_name}] {message}", file=sys.stderr)
