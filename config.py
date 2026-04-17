"""
Application configuration.

Settings are loaded in priority order (highest → lowest):
  1. CLI arguments (parsed in main.py, passed as constructor kwargs)
  2. Environment variables / .env file
  3. Field defaults defined here

Example .env:
    GCP_PROJECT_ID=my-project
    GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json

Custom phrases file
-------------------
Set ``custom_phrases_file`` (or ``--phrases-file`` CLI flag) to load
domain-specific vocabulary from an external file.  Two formats are supported:

    # phrases.txt  — one phrase per line; lines starting with # are comments
    山崎さん
    Antigravity
    # technical terms
    VLESS

    // phrases.json — JSON list or {"phrases": [...]}
    ["山崎さん", "Antigravity", "VLESS"]

Phrases from the file are merged with any inline ``custom_phrases`` entries
(duplicates removed, file phrases listed first).
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Phrases file loaders
# ---------------------------------------------------------------------------


def _load_phrases_txt(path: Path) -> list[str]:
    """
    Load phrases from a plain-text file.

    Rules:
    - One phrase per line.
    - Lines starting with ``#`` (after stripping) are treated as comments and skipped.
    - Blank lines are skipped.

    Parameters
    ----------
    path:
        Path to the ``.txt`` file.

    Returns
    -------
    list[str]
        Ordered list of non-empty, non-comment phrases.
    """
    phrases: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            phrases.append(line)
    return phrases


def _load_phrases_json(path: Path) -> list[str]:
    """
    Load phrases from a JSON file.

    Accepted structures:

    .. code-block:: json

        ["phrase1", "phrase2"]

    .. code-block:: json

        {"phrases": ["phrase1", "phrase2"]}

    Parameters
    ----------
    path:
        Path to the ``.json`` file.

    Returns
    -------
    list[str]
        Ordered list of phrases.

    Raises
    ------
    ValueError
        If the JSON structure is not a list or a ``{"phrases": [...]}`` object,
        or if any element is not a string.
    json.JSONDecodeError
        If the file is not valid JSON.
    """
    data = json.loads(path.read_text(encoding="utf-8"))

    if isinstance(data, list):
        phrases = data
    elif isinstance(data, dict) and "phrases" in data:
        phrases = data["phrases"]
    else:
        raise ValueError(
            f"Unsupported JSON structure in '{path}'. "
            'Expected a list ["p1","p2"] or an object {"phrases": ["p1","p2"]}.'
        )

    if not all(isinstance(p, str) for p in phrases):
        raise ValueError(
            f"All entries in '{path}' must be strings. "
            "Found non-string values in the phrases list."
        )
    return phrases


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SourceType(StrEnum):
    """Where audio originates."""

    MIC = "mic"
    FILE = "file"


class EngineType(StrEnum):
    """Which transcription backend to use."""

    GCP = "gcp"
    LOCAL = "local"
    LOCAL_M3 = "local_m3"


class AppConfig(BaseSettings):
    """
    Central configuration model for meetinghearer.

    Loaded from environment variables and the project-root `.env` file.
    CLI overrides are merged in by ``main.py`` before constructing this object.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # ------------------------------------------------------------------
    # Audio source
    # ------------------------------------------------------------------
    source_type: SourceType = Field(
        default=SourceType.MIC,
        description="Audio input source: 'mic' for microphone, 'file' for audio file.",
    )
    audio_file: Path | None = Field(
        default=None,
        description="Path to an audio file. Required when source_type='file'.",
    )

    # ------------------------------------------------------------------
    # Transcription engine
    # ------------------------------------------------------------------
    engine_type: EngineType = Field(
        default=EngineType.GCP,
        description="Transcription backend: 'gcp' or 'local'.",
    )
    model_name: str = Field(
        default="long",
        description="Model identifier passed to the transcription engine.",
    )
    language_code: str = Field(
        default="ja-JP",
        description="BCP-47 language code for recognition.",
    )
    custom_phrases: list[str] = Field(
        default=["山崎さん", "Antigravity", "VLESS"],
        description=(
            "Domain-specific terms boosted during recognition. "
            "Merged with phrases loaded from custom_phrases_file (file first, then inline)."
        ),
    )
    custom_phrases_file: Path | None = Field(
        default=None,
        description=(
            "Path to a .txt or .json file containing custom phrases. "
            "Loaded and merged with custom_phrases at startup. "
            "Supported formats: one phrase per line (.txt, # comments allowed); "
            'JSON list ["p1","p2"] or object {"phrases":["p1","p2"]} (.json).'
        ),
    )

    # ------------------------------------------------------------------
    # GCP credentials (read from env vars by default)
    # ------------------------------------------------------------------
    gcp_project_id: str = Field(
        default="",
        alias="GCP_PROJECT_ID",
        description="GCP project ID. Maps to the GCP_PROJECT_ID env var.",
    )
    google_application_credentials: Path | None = Field(
        default=None,
        alias="GOOGLE_APPLICATION_CREDENTIALS",
        description="Path to GCP service account JSON. Maps to GOOGLE_APPLICATION_CREDENTIALS.",
    )

    # ------------------------------------------------------------------
    # Audio capture parameters
    # ------------------------------------------------------------------
    sample_rate: int = Field(
        default=16_000,
        ge=8_000,
        le=48_000,
        description="Audio sample rate in Hz.",
    )
    channels: int = Field(
        default=1,
        ge=1,
        le=2,
        description="Number of audio channels (1=mono, 2=stereo).",
    )
    chunk_ms: int = Field(
        default=100,
        ge=10,
        le=1_000,
        description="Audio buffer chunk duration in milliseconds.",
    )

    # ------------------------------------------------------------------
    # Playback / simulation
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # GCP streaming — infinite stream settings
    # ------------------------------------------------------------------
    stream_restart_s: int = Field(
        default=290,
        ge=60,
        le=299,
        description=(
            "Seconds elapsed before proactively restarting the GCP gRPC stream. "
            "GCP hard-limits streams to 300 s; default 290 s leaves a 10 s safety margin."
        ),
    )
    bridge_audio_s: float = Field(
        default=2.0,
        ge=0.0,
        le=10.0,
        description=(
            "Seconds of audio to replay into the new stream at restart for context. "
            "Replayed chunks overlap with the old stream; duplicates are filtered by "
            "the dedup window."
        ),
    )

    # ------------------------------------------------------------------
    # Playback / simulation
    # ------------------------------------------------------------------
    simulate_realtime: bool = Field(
        default=False,
        description=(
            "When source_type='file', insert per-chunk sleep delays to "
            "simulate real-time audio playback speed."
        ),
    )
    interim_results: bool = Field(
        default=True,
        description=(
            "Yield interim (is_final=False) transcript results to the console. "
            "Set to False to show only committed final results."
        ),
    )

    # ------------------------------------------------------------------
    # Local M3 engine (mlx-whisper)
    # ------------------------------------------------------------------
    local_model_repo: str = Field(
        default="mlx-community/whisper-large-v3-turbo",
        description="Hugging Face model repo for mlx-whisper (engine_type='local_m3').",
    )
    force_flush_s: float = Field(
        default=5.0,
        ge=1.0,
        le=60.0,
        description=(
            "Seconds of accumulated audio before a force-flush to Whisper, "
            "regardless of VAD state. Prevents unbounded latency."
        ),
    )
    vad_silence_db: float = Field(
        default=-40.0,
        le=0.0,
        description=(
            "RMS energy threshold in dBFS below which a chunk is considered silent. "
            "Typical speech is -20 to -30 dBFS; background noise is -50 to -60 dBFS."
        ),
    )
    vad_silence_duration_s: float = Field(
        default=0.8,
        ge=0.1,
        le=5.0,
        description=(
            "Consecutive seconds of silence required to trigger a flush. "
            "Lower values flush more eagerly; higher values merge shorter pauses."
        ),
    )
    vad_min_speech_s: float = Field(
        default=0.5,
        ge=0.1,
        le=10.0,
        description=(
            "Minimum seconds of accumulated audio before a silence-triggered flush. "
            "Prevents flushing tiny fragments that produce hallucinations."
        ),
    )

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    output_dir: Path = Field(
        default=Path("data"),
        description="Directory where transcript files are written.",
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator(
        "audio_file", "google_application_credentials", "custom_phrases_file",
        mode="before",
    )
    @classmethod
    def _coerce_path(cls, v: str | Path | None) -> Path | None:
        """Accept string paths from env vars and coerce to ``Path``."""
        return Path(v) if v else None

    @model_validator(mode="after")
    def _load_custom_phrases_file(self) -> "AppConfig":
        """
        Load phrases from ``custom_phrases_file`` and merge with ``custom_phrases``.

        File phrases are prepended so they take precedence in GCP boost ordering.
        Duplicates are removed while preserving order (file phrases → inline phrases).

        Raises
        ------
        FileNotFoundError
            If ``custom_phrases_file`` is set but does not exist on disk.
        ValueError
            If the file extension is not ``.txt`` or ``.json``, or if the
            JSON structure is not a list or ``{"phrases": [...]}`` object.
        """
        if self.custom_phrases_file is None:
            return self

        path = self.custom_phrases_file
        if not path.exists():
            raise FileNotFoundError(
                f"custom_phrases_file not found: {path}\n"
                "Check the --phrases-file path and try again."
            )

        suffix = path.suffix.lower()
        if suffix in (".txt", ".text"):
            file_phrases = _load_phrases_txt(path)
        elif suffix == ".json":
            file_phrases = _load_phrases_json(path)
        else:
            raise ValueError(
                f"Unsupported phrases file format: '{suffix}'. "
                "Use .txt (one phrase per line) or .json (list or {\"phrases\": [...]})."
            )

        # Merge: file phrases first, then inline; deduplicate preserving order.
        seen: set[str] = set()
        merged: list[str] = []
        for phrase in file_phrases + self.custom_phrases:
            if phrase and phrase not in seen:
                seen.add(phrase)
                merged.append(phrase)

        # Pydantic frozen models require object.__setattr__ for post-init mutation.
        object.__setattr__(self, "custom_phrases", merged)
        return self

    @model_validator(mode="after")
    def _require_audio_file_for_file_source(self) -> "AppConfig":
        """Ensure ``audio_file`` is provided when ``source_type`` is FILE."""
        if self.source_type == SourceType.FILE and self.audio_file is None:
            raise ValueError(
                "audio_file must be set when source_type='file'. "
                "Pass --audio-file <path> or set AUDIO_FILE in .env."
            )
        return self

    @model_validator(mode="after")
    def _require_gcp_credentials_for_gcp_engine(self) -> "AppConfig":
        """Ensure GCP credentials are present when the GCP engine is selected."""
        if self.engine_type == EngineType.GCP:
            if not self.gcp_project_id:
                raise ValueError(
                    "gcp_project_id is required for engine_type='gcp'. "
                    "Set GCP_PROJECT_ID in .env or pass --gcp-project-id."
                )
            if self.google_application_credentials is None:
                raise ValueError(
                    "google_application_credentials is required for engine_type='gcp'. "
                    "Set GOOGLE_APPLICATION_CREDENTIALS in .env."
                )
        return self

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    @property
    def chunk_frames(self) -> int:
        """Number of PCM frames per audio chunk."""
        return int(self.sample_rate * self.chunk_ms / 1_000)
