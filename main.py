#!/usr/bin/env python3
"""
meetinghearer — real-time audio transcription CLI.

Entry point and dependency-injection orchestrator.

Usage
-----
    python main.py [options]

    # Microphone → GCP (default)
    python main.py --source mic --engine gcp

    # Audio file → GCP
    python main.py --source file --audio-file recording.wav --engine gcp

    # Microphone → local model
    python main.py --source mic --engine local --model-name base

Run ``python main.py --help`` for the full option list.
"""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from collections.abc import AsyncGenerator
from datetime import datetime
from pathlib import Path
from typing import Any

from config import AppConfig, EngineType, SourceType
from interfaces import AudioSource, TranscriptionEngine
from models import TranscriptResult


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def build_audio_source(config: AppConfig) -> AudioSource:
    """
    Instantiate the ``AudioSource`` implementation specified by *config*.

    Parameters
    ----------
    config:
        Fully validated application configuration.

    Returns
    -------
    AudioSource
        A concrete source instance ready to be opened via ``async with``.

    Raises
    ------
    NotImplementedError
        If the requested source type has no concrete implementation yet.
    ValueError
        If *config.source_type* is not a recognised ``SourceType``.
    """
    match config.source_type:
        case SourceType.MIC:
            from sources import MicrophoneAudioSource
            return MicrophoneAudioSource(config)
        case SourceType.FILE:
            from sources import FileAudioSource
            return FileAudioSource(config)
        case _:
            raise ValueError(f"Unknown source type: {config.source_type!r}")


def build_engine(config: AppConfig) -> TranscriptionEngine:
    """
    Instantiate the ``TranscriptionEngine`` implementation specified by *config*.

    Parameters
    ----------
    config:
        Fully validated application configuration.

    Returns
    -------
    TranscriptionEngine
        A concrete engine instance ready to be opened via ``async with``.

    Raises
    ------
    NotImplementedError
        If the requested engine type has no concrete implementation yet.
    ValueError
        If *config.engine_type* is not a recognised ``EngineType``.
    """
    match config.engine_type:
        case EngineType.GCP:
            from engines.gcp import GcpTranscriptionEngine
            return GcpTranscriptionEngine(config)
        case EngineType.LOCAL:
            raise NotImplementedError(
                "LocalTranscriptionEngine is not yet implemented. "
                "See engines/local.py (to be created)."
            )
        case EngineType.LOCAL_M3:
            from engines.local_m3 import LocalM3TranscriptionEngine
            return LocalM3TranscriptionEngine(config)
        case _:
            raise ValueError(f"Unknown engine type: {config.engine_type!r}")


# ---------------------------------------------------------------------------
# Output handler
# ---------------------------------------------------------------------------


async def handle_output(
    result_stream: AsyncGenerator[TranscriptResult, None],
    transcript_path: Path,
) -> None:
    """
    Consume :class:`~models.TranscriptResult` objects and write finals to disk.

    Interim results (``is_final=False``) overwrite the current terminal line.
    Final results (``is_final=True``) are printed on a new line and appended
    to *transcript_path* with an ``HH:MM:SS`` timestamp.

    Parameters
    ----------
    result_stream:
        Async generator of :class:`~models.TranscriptResult` from a
        ``TranscriptionEngine``.
    transcript_path:
        Destination file for final transcript lines.
    """
    num_chars_printed = 0

    async for result in result_stream:
        text = result.text

        if not result.is_final:
            pad = " " * max(0, num_chars_printed - len(text))
            sys.stdout.write(f"\r{text}{pad}")
            sys.stdout.flush()
            num_chars_printed = len(text)
        else:
            pad = " " * max(0, num_chars_printed - len(text))
            print(f"\r{text}{pad}")
            num_chars_printed = 0

            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            with transcript_path.open("a", encoding="utf-8") as fh:
                timestamp = datetime.now().strftime("%H:%M:%S")
                confidence = f" [{result.confidence:.0%}]" if result.confidence else ""
                fh.write(f"[{timestamp}]{confidence} {text}\n")


# ---------------------------------------------------------------------------
# Core async runner
# ---------------------------------------------------------------------------


async def run(config: AppConfig) -> None:
    """
    Open the audio source and engine, wire them together, and run until done.

    Parameters
    ----------
    config:
        Validated application configuration.
    """
    transcript_path = config.output_dir / f"meeting_transcript_{datetime.now().strftime('%Y%m%d')}.txt"

    source: AudioSource = build_audio_source(config)
    engine: TranscriptionEngine = build_engine(config)

    # Expose source and current task to the shutdown handler.
    _shutdown_registry["source"] = source
    _shutdown_registry["task"] = asyncio.current_task()

    print(f"Source  : {config.source_type.value}")
    print(f"Engine  : {config.engine_type.value}  ({config.model_name})")
    print(f"Language: {config.language_code}")
    print(f"Output  : {transcript_path}")
    print("Press Ctrl+C to stop.\n")

    async with source, engine:
        audio_stream: AsyncGenerator[bytes, None] = source.stream_audio()
        result_stream: AsyncGenerator[TranscriptResult, None] = engine.transcribe_stream(audio_stream)
        await handle_output(result_stream, transcript_path)


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------

# Mutable registry so the SIGINT handler can reach live objects.
_shutdown_registry: dict[str, Any] = {}


def _install_signal_handlers(loop: asyncio.AbstractEventLoop) -> None:
    """Register SIGINT / SIGTERM handlers that close the audio source."""

    def _handler(sig: signal.Signals) -> None:
        print(f"\n[INFO] Received {sig.name}, shutting down...", file=sys.stderr)
        source: AudioSource | None = _shutdown_registry.get("source")
        if source is not None:
            loop.create_task(source.close())
        # Cancel the main task to unblock any pending await (e.g. run_in_executor
        # during Whisper inference) that won't notice the source closing.
        task: asyncio.Task | None = _shutdown_registry.get("task")
        if task is not None:
            task.cancel()

    loop.add_signal_handler(signal.SIGINT, _handler, signal.SIGINT)
    loop.add_signal_handler(signal.SIGTERM, _handler, signal.SIGTERM)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------


def _parse_args() -> dict[str, Any]:
    """
    Parse CLI arguments and return a dict of non-None values suitable for
    passing as keyword overrides to ``AppConfig``.

    Returns
    -------
    dict[str, Any]
        Only keys whose values were explicitly supplied by the user are
        included (``None`` values are filtered out).
    """
    parser = argparse.ArgumentParser(
        prog="meetinghearer",
        description="Real-time audio transcription with selectable source and engine.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--source",
        dest="source_type",
        type=SourceType,
        choices=list(SourceType),
        default=None,
        help="Audio input source.",
    )
    parser.add_argument(
        "--audio-file",
        dest="audio_file",
        type=Path,
        default=None,
        help="Path to audio file (required when --source=file).",
    )
    parser.add_argument(
        "--engine",
        dest="engine_type",
        type=EngineType,
        choices=list(EngineType),
        default=None,
        help="Transcription backend.",
    )
    parser.add_argument(
        "--model",
        dest="model_name",
        type=str,
        default=None,
        help="Model name / identifier for the selected engine.",
    )
    parser.add_argument(
        "--language",
        dest="language_code",
        type=str,
        default=None,
        help="BCP-47 language code (e.g. ja-JP, en-US).",
    )
    parser.add_argument(
        "--gcp-project-id",
        dest="gcp_project_id",
        type=str,
        default=None,
        help="GCP project ID (overrides GCP_PROJECT_ID env var).",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        type=Path,
        default=None,
        help="Directory for transcript output files.",
    )
    parser.add_argument(
        "--simulate-realtime",
        dest="simulate_realtime",
        action="store_true",
        default=None,
        help="(file source only) Sleep between chunks to simulate real-time playback speed.",
    )
    parser.add_argument(
        "--no-interim",
        dest="interim_results",
        action="store_false",
        default=None,
        help="Suppress interim results; print only final committed transcriptions.",
    )
    parser.add_argument(
        "--phrases-file",
        dest="custom_phrases_file",
        type=Path,
        default=None,
        help=(
            "Path to a .txt or .json file of custom phrases to boost during recognition. "
            "Merged with built-in custom_phrases (file phrases listed first)."
        ),
    )

    namespace = parser.parse_args()
    # Filter out args the user did not supply so AppConfig falls back to
    # env vars / defaults rather than being overridden with None.
    return {k: v for k, v in vars(namespace).items() if v is not None}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI args, build config, and run the async pipeline."""
    cli_overrides = _parse_args()

    try:
        config = AppConfig(**cli_overrides)
    except Exception as exc:  # pydantic.ValidationError
        print(f"[ERROR] Configuration error: {exc}", file=sys.stderr)
        sys.exit(1)

    loop = asyncio.new_event_loop()
    _install_signal_handlers(loop)

    try:
        loop.run_until_complete(run(config))
    except NotImplementedError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(2)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        loop.close()


if __name__ == "__main__":
    main()
