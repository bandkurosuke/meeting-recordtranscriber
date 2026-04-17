"""
File-based audio source.

Reads a ``.wav`` file and yields raw PCM chunks to simulate a live audio
stream.  Optionally inserts per-chunk sleep delays to match real-time
playback speed (``config.simulate_realtime``).
"""

from __future__ import annotations

import asyncio
import wave
from collections.abc import AsyncGenerator
from pathlib import Path
from types import TracebackType

from config import AppConfig
from interfaces import AudioSource


class FileAudioSource(AudioSource):
    """
    ``AudioSource`` implementation that streams audio from a ``.wav`` file.

    Validates that the file's sample rate, channel count, and sample width
    match the application configuration before streaming begins.

    Parameters
    ----------
    config:
        Application configuration.  Consumed fields: ``audio_file``,
        ``sample_rate``, ``channels``, ``chunk_frames``,
        ``simulate_realtime``.

    Raises
    ------
    ValueError
        Raised in ``__aenter__`` if ``config.audio_file`` is ``None``.
    FileNotFoundError
        Raised in ``__aenter__`` if the audio file does not exist.
    wave.Error
        Raised in ``__aenter__`` if the file is not a valid WAV file.
    AudioFormatError
        Raised in ``__aenter__`` if the WAV format does not match the
        configuration (sample rate, channels, bit depth).
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._wav: wave.Wave_read | None = None
        self._chunk_duration_s: float = 0.0

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> FileAudioSource:
        """
        Open and validate the WAV file.

        Raises
        ------
        ValueError
            If ``config.audio_file`` is ``None``.
        FileNotFoundError
            If the file does not exist on disk.
        wave.Error
            If the file cannot be parsed as a WAV container.
        AudioFormatError
            If the WAV format parameters do not match the configuration.
        """
        if self._config.audio_file is None:
            raise ValueError(
                "FileAudioSource requires config.audio_file to be set. "
                "Pass --audio-file <path> or set source_type='file' with a path."
            )

        path: Path = self._config.audio_file
        if not path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {path}\n"
                "Check the --audio-file path and try again."
            )
        if not path.is_file():
            raise FileNotFoundError(f"Path is not a regular file: {path}")

        try:
            self._wav = wave.open(str(path), "rb")
        except wave.Error as exc:
            raise wave.Error(
                f"Cannot open '{path}' as a WAV file: {exc}"
            ) from exc

        self._validate_format(path)

        frames = self._config.chunk_frames
        self._chunk_duration_s = frames / self._config.sample_rate
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the WAV file handle."""
        if self._wav is not None:
            self._wav.close()
            self._wav = None

    # ------------------------------------------------------------------
    # AudioSource interface
    # ------------------------------------------------------------------

    async def stream_audio(self) -> AsyncGenerator[bytes, None]:  # type: ignore[override]
        """
        Yield raw LINEAR16 PCM chunks from the WAV file.

        Each chunk contains ``config.chunk_frames`` frames of raw PCM
        bytes.  The final chunk may be shorter.

        If ``config.simulate_realtime`` is ``True``, an
        ``asyncio.sleep`` equal to the chunk's playback duration is
        inserted after each yield, throttling the stream to real-time
        speed.

        Yields
        ------
        bytes
            Raw PCM audio data matching the WAV file's format.

        Raises
        ------
        RuntimeError
            If called before the source is opened via ``async with``.
        """
        if self._wav is None:
            raise RuntimeError(
                "FileAudioSource must be used as an async context manager."
            )

        chunk_frames = self._config.chunk_frames

        while True:
            # readframes is fast/synchronous; no thread needed for file I/O
            # at this chunk size. For very slow storage, wrap in to_thread.
            raw = await asyncio.to_thread(self._wav.readframes, chunk_frames)
            if not raw:
                return

            yield raw

            if self._config.simulate_realtime:
                # Compute actual duration of this chunk (last chunk may be shorter)
                bytes_per_frame = self._config.channels * self._wav.getsampwidth()
                actual_frames = len(raw) // bytes_per_frame
                await asyncio.sleep(actual_frames / self._config.sample_rate)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_format(self, path: Path) -> None:
        """
        Assert that the WAV file parameters match the application config.

        Parameters
        ----------
        path:
            File path — used only for error message context.

        Raises
        ------
        AudioFormatError
            On any mismatch between WAV header and ``AppConfig``.
        """
        assert self._wav is not None
        errors: list[str] = []

        file_rate = self._wav.getframerate()
        if file_rate != self._config.sample_rate:
            errors.append(
                f"sample_rate: file={file_rate} Hz, expected={self._config.sample_rate} Hz"
            )

        file_channels = self._wav.getnchannels()
        if file_channels != self._config.channels:
            errors.append(
                f"channels: file={file_channels}, expected={self._config.channels}"
            )

        file_width = self._wav.getsampwidth()  # bytes per sample
        expected_width = 2  # 16-bit = 2 bytes
        if file_width != expected_width:
            errors.append(
                f"sample_width: file={file_width * 8}-bit, expected=16-bit (LINEAR16)"
            )

        if errors:
            raise AudioFormatError(
                f"WAV file '{path}' format mismatch:\n"
                + "\n".join(f"  • {e}" for e in errors)
                + "\nRe-encode the file with: "
                "ffmpeg -i input.wav -ar 16000 -ac 1 -sample_fmt s16 output.wav"
            )


class AudioFormatError(ValueError):
    """Raised when a WAV file's format does not match the expected configuration."""
