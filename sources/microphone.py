"""
Microphone audio source.

Captures system microphone input via PyAudio and exposes it as an async
generator of raw LINEAR16 PCM chunks.

PyAudio's callback runs in an internal C thread, so audio data is put into a
``queue.Queue`` (thread-safe).  The async generator bridges that queue to the
event loop via ``asyncio.to_thread``, yielding control between chunks so the
rest of the async pipeline is never blocked.
"""

from __future__ import annotations

import asyncio
import queue
import sys
from collections.abc import AsyncGenerator
from types import TracebackType

import pyaudio

from config import AppConfig
from interfaces import AudioSource

# Sentinel pushed into the buffer to signal end-of-stream.
_STOP: bytes = b""


class MicrophoneAudioSource(AudioSource):
    """
    ``AudioSource`` implementation backed by a live microphone.

    Wraps PyAudio in callback mode.  Audio arrives in the callback thread
    and is forwarded through an internal ``queue.Queue`` to the async
    generator without ever blocking the event loop.

    Parameters
    ----------
    config:
        Application configuration.  Consumed fields: ``sample_rate``,
        ``channels``, ``chunk_frames``.

    Raises
    ------
    MicrophoneError
        Raised in ``__aenter__`` if no input device is available or if
        the OS denies microphone access.
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._buffer: queue.Queue[bytes] = queue.Queue()
        self._pa: pyaudio.PyAudio | None = None
        self._stream: pyaudio.Stream | None = None
        self._closed: bool = True

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> MicrophoneAudioSource:
        """
        Open the PyAudio interface and start the capture stream.

        Raises
        ------
        MicrophoneError
            If PyAudio cannot open an input stream — typically because no
            microphone is connected, the device index is wrong, or the OS
            (macOS/Linux) has denied microphone permission.
        """
        try:
            self._pa = pyaudio.PyAudio()
            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=self._config.channels,
                rate=self._config.sample_rate,
                input=True,
                frames_per_buffer=self._config.chunk_frames,
                stream_callback=self._callback,
            )
        except OSError as exc:
            self._cleanup()
            raise MicrophoneError(
                f"Failed to open microphone: {exc}\n"
                "Troubleshooting:\n"
                "  • Check that a microphone is connected and not in use by another app.\n"
                "  • On macOS: System Settings → Privacy & Security → Microphone.\n"
                "  • On Linux: ensure the user is in the 'audio' group.\n"
                "  • List available devices with: python -m sources.microphone --list-devices"
            ) from exc

        self._closed = False
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop the capture stream and release PyAudio resources."""
        self._closed = True
        self._cleanup()
        self._buffer.put(_STOP)  # Unblock any pending get() in stream_audio.

    # ------------------------------------------------------------------
    # AudioSource interface
    # ------------------------------------------------------------------

    async def stream_audio(self) -> AsyncGenerator[bytes, None]:  # type: ignore[override]
        """
        Yield raw LINEAR16 PCM chunks from the microphone.

        Each chunk is approximately ``config.chunk_frames`` frames.
        Multiple queued chunks are drained into a single yield to absorb
        back-pressure when the consumer is slower than capture rate.

        Yields
        ------
        bytes
            Raw PCM audio (LINEAR16, ``config.channels`` ch,
            ``config.sample_rate`` Hz).

        Raises
        ------
        RuntimeError
            If called before the source is opened via ``async with``.
        """
        if self._closed:
            raise RuntimeError(
                "MicrophoneAudioSource must be used as an async context manager."
            )

        while not self._closed:
            chunk = await asyncio.to_thread(self._buffer.get)
            if chunk is _STOP:
                return

            data = bytearray(chunk)
            while True:
                try:
                    more = self._buffer.get_nowait()
                    if more is _STOP:
                        yield bytes(data)
                        return
                    data.extend(more)
                except queue.Empty:
                    break

            yield bytes(data)

    # ------------------------------------------------------------------
    # Graceful shutdown
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """
        Signal the stream to stop producing audio.

        Sends the stop sentinel through the buffer so ``stream_audio``
        unblocks and returns on the next iteration.  Called by the SIGINT
        handler in ``main.py`` before the ``async with`` block exits.
        """
        if not self._closed:
            self._closed = True
            self._buffer.put(_STOP)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _cleanup(self) -> None:
        """Release PyAudio stream and interface handles."""
        if self._stream is not None:
            try:
                self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    def _callback(
        self,
        in_data: bytes | None,
        frame_count: int,
        time_info: dict,
        status_flags: int,
    ) -> tuple[None, int]:
        """
        PyAudio stream callback (runs in a C thread, not the event loop).

        Parameters
        ----------
        in_data:
            Raw captured audio bytes.
        frame_count:
            Number of frames in *in_data*.
        time_info:
            Timing info dict provided by PortAudio.
        status_flags:
            Non-zero indicates a buffer xrun (overflow or underflow).
        """
        if status_flags:
            print(f"[WARN] PyAudio xrun (status={status_flags})", file=sys.stderr)
        if in_data:
            self._buffer.put(in_data)
        return None, pyaudio.paContinue


# ---------------------------------------------------------------------------
# Device listing utility
# ---------------------------------------------------------------------------

def list_input_devices() -> None:
    """Print all available PyAudio input devices to stdout."""
    pa = pyaudio.PyAudio()
    try:
        count = pa.get_device_count()
        print(f"{'Index':<6} {'Name':<45} {'Rate':>8} {'Ch':>4}")
        print("-" * 68)
        for i in range(count):
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                print(
                    f"{i:<6} {str(info['name']):<45} "
                    f"{int(info['defaultSampleRate']):>8} "
                    f"{int(info['maxInputChannels']):>4}"
                )
    finally:
        pa.terminate()


class MicrophoneError(OSError):
    """Raised when the microphone cannot be opened or accessed."""


if __name__ == "__main__":
    list_input_devices()
