"""
Application configuration.

Settings are loaded in priority order (highest → lowest):
  1. CLI arguments (parsed in main.py, passed as constructor kwargs)
  2. Environment variables / .env file
  3. Field defaults defined here

Example .env:
    GCP_PROJECT_ID=my-project
    GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SourceType(StrEnum):
    """Where audio originates."""

    MIC = "mic"
    FILE = "file"


class EngineType(StrEnum):
    """Which transcription backend to use."""

    GCP = "gcp"
    LOCAL = "local"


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
        description="Domain-specific terms boosted during recognition.",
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
    # Output
    # ------------------------------------------------------------------
    output_dir: Path = Field(
        default=Path("data"),
        description="Directory where transcript files are written.",
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("audio_file", "google_application_credentials", mode="before")
    @classmethod
    def _coerce_path(cls, v: str | Path | None) -> Path | None:
        """Accept string paths from env vars and coerce to ``Path``."""
        return Path(v) if v else None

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
