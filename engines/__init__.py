"""
Transcription engine implementations.

Imports are intentionally lazy (done inside ``match`` blocks in ``main.py``)
so that optional platform-specific dependencies (mlx-whisper, etc.) are only
required when the corresponding engine is actually selected.
"""
