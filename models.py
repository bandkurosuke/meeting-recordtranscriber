"""
Shared data models for the meetinghearer pipeline.

Kept in a separate module so both ``interfaces.py`` and ``main.py`` can
import them without creating circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TranscriptResult:
    """
    A single transcription result from any engine.

    Attributes
    ----------
    text:
        The transcribed text segment.
    is_final:
        ``True`` when the engine has committed to this segment and will
        not revise it.  ``False`` for speculative / interim results that
        may change as more audio arrives.
    confidence:
        Engine confidence in *text*, in the range ``[0.0, 1.0]``.
        Only meaningful for final results; ``0.0`` for interim results.
    language_code:
        BCP-47 code of the detected language, if reported by the engine
        (e.g. ``"ja-JP"``).  Empty string when not available.
    """

    text: str
    is_final: bool
    confidence: float = field(default=0.0)
    language_code: str = field(default="")

    def __str__(self) -> str:
        return self.text
