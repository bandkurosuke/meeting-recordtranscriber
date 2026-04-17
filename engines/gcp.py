"""
GCP Cloud Speech-to-Text V2 transcription engine — Infinite Streaming.

Architecture overview
---------------------
The GCP client library exposes a **synchronous** bidirectional gRPC stream
capped at 300 seconds.  This module implements the "Infinite Streaming" pattern
to produce a continuous transcript without gaps or crashes.

Two-queue async/sync bridge
~~~~~~~~~~~~~~~~~~~~~~~~~~~
::

    ┌──────────────────── event loop ──────────────────────┐
    │                                                        │
    │  audio_stream (AsyncGenerator[bytes])                  │
    │       │  await queue_ref[0].put(chunk)                 │
    │       ▼                                                │
    │  audio_queue (asyncio.Queue[bytes|None])  ◄── swap()  │
    │       │  also appends to bridge_buffer                 │
    └───────┼────────────────────────────────────────────────┘
            │ run_coroutine_threadsafe().result()   (blocking in thread)
    ┌───────┴──────────── gRPC thread ───────────────────────┐
    │  _request_iter()  ──►  streaming_recognize()            │
    │                              │  responses               │
    │                    call_soon_threadsafe(result_queue)   │
    └──────────────────────────────┼─────────────────────────┘
                                   │
    ┌──────────────────── event loop ────────────────────────┐
    │  result_queue (asyncio.Queue[TranscriptResult|…|None]) │
    │       │  await wait_for(get(), timeout=0.1)            │
    │       ▼                                                 │
    │  transcribe_stream() yields TranscriptResult           │
    └────────────────────────────────────────────────────────┘

Infinite streaming — session lifecycle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
::

    t=0s          t=290s        t=292s (last final flushed)
    ───────────────────┬──────────────────┬─────────────────►
    Session A active   │  Bridge window   │  Session A done
                       │                  │
                       ├─ bridge_buffer   │
                       │  replayed to B   │
                       │                  │
                       └──── Session B starts ──────────────►
                             (bridge audio first, then live)

At t=290 s the engine:
  1. Captures ``bridge_buffer`` (last ``bridge_audio_s`` of chunks).
  2. Creates a new ``audio_queue_B``; feeds bridge audio then live chunks.
  3. Starts gRPC session B thread.
  4. Sends ``None`` sentinel to ``audio_queue_A`` so session A drains cleanly.
  5. Continues yielding session A's remaining ``is_final=True`` results.
  6. After session A sends its sentinel, switches to consuming session B.
  7. Skips session B results whose text was already yielded by session A
     (deduplication window covers the bridge audio duration).

Known GCP V2 streaming constraints
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* Speaker diarization: not supported in streaming (batch only).
* ``latest_short`` model rejects diarization config — use ``long``.
* Hard stream limit: 300 s per session.
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import AsyncGenerator, Iterator
from dataclasses import dataclass, field
from types import TracebackType

from google.api_core.exceptions import GoogleAPICallError
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech as speech
from google.oauth2 import service_account

from config import AppConfig
from interfaces import TranscriptionEngine
from models import TranscriptResult

_RECOGNIZER_TEMPLATE = "projects/{project}/locations/global/recognizers/_"

# Type alias for the result queue payload.
_QueueItem = TranscriptResult | GoogleAPICallError | None


# ---------------------------------------------------------------------------
# Private session-state container
# ---------------------------------------------------------------------------


@dataclass
class _SessionCtx:
    """
    Tracks per-session state for one GCP streaming session.

    Attributes
    ----------
    audio_queue:
        The ``asyncio.Queue`` that feeds audio into this session's gRPC thread.
    result_queue:
        The ``asyncio.Queue`` that receives ``TranscriptResult`` objects,
        errors, and the terminal ``None`` sentinel from the gRPC thread.
    start_time:
        ``loop.time()`` when the session was started; used to detect when
        ``stream_restart_s`` is exceeded.
    recent_finals:
        Final transcript texts yielded by this session, kept for dedup by the
        next session.
    dedup_set:
        Set of text strings from the *previous* session to check against.
        Results whose text is in this set are suppressed.
    dedup_budget:
        Number of ``is_final`` results still subject to dedup checking.
        Decremented on each final; dedup is disabled when it reaches zero.
        Prevents stale dedup from suppressing legitimate new content.
    """

    audio_queue: asyncio.Queue[bytes | None]
    result_queue: asyncio.Queue[_QueueItem]
    start_time: float
    recent_finals: list[str] = field(default_factory=list)
    dedup_set: frozenset[str] = field(default_factory=frozenset)
    dedup_budget: int = 0

    def is_duplicate(self, text: str) -> bool:
        """
        Return ``True`` if *text* should be suppressed as a bridge duplicate.

        Decrements ``dedup_budget`` unconditionally so the window closes after
        the expected number of bridge re-transcriptions regardless of matches.

        Parameters
        ----------
        text:
            Candidate final transcript text from the new session.
        """
        if self.dedup_budget <= 0:
            return False
        self.dedup_budget -= 1
        return text in self.dedup_set


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class GcpTranscriptionEngine(TranscriptionEngine):
    """
    ``TranscriptionEngine`` backed by GCP Speech-to-Text V2 with Infinite Streaming.

    Proactively restarts the gRPC session at ``config.stream_restart_s`` (default
    290 s) to avoid the hard 300-second server limit.  The last
    ``config.bridge_audio_s`` of audio is replayed into the new session for
    transcription context; re-transcribed bridge results are deduplicated.

    The GCP client is initialised eagerly in ``__init__`` using an explicit
    service-account credential file (``config.google_application_credentials``)
    or Application Default Credentials as a fallback.

    Parameters
    ----------
    config:
        Application configuration.  Consumed fields: ``gcp_project_id``,
        ``google_application_credentials``, ``model_name``, ``language_code``,
        ``custom_phrases``, ``sample_rate``, ``channels``, ``interim_results``,
        ``stream_restart_s``, ``bridge_audio_s``.
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._recognizer = _RECOGNIZER_TEMPLATE.format(project=config.gcp_project_id)
        self._client: SpeechClient = self._build_client(config)

        # Number of audio chunks to buffer for bridge replay.
        # chunk_frames / sample_rate = chunk_duration_s
        chunk_duration_s = config.chunk_frames / config.sample_rate
        self._bridge_chunk_count = max(1, round(config.bridge_audio_s / chunk_duration_s))

    # ------------------------------------------------------------------
    # Context manager  (client is already open; nothing to do here)
    # ------------------------------------------------------------------

    async def __aenter__(self) -> GcpTranscriptionEngine:
        """No-op: client is initialised in ``__init__``."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """No persistent transport to close for the V2 gRPC client."""

    # ------------------------------------------------------------------
    # TranscriptionEngine interface
    # ------------------------------------------------------------------

    async def transcribe_stream(
        self,
        audio_stream: AsyncGenerator[bytes, None],
    ) -> AsyncGenerator[TranscriptResult, None]:  # type: ignore[override]
        """
        Consume *audio_stream* and yield :class:`~models.TranscriptResult` objects.

        Implements the Infinite Streaming pattern: proactively restarts the
        gRPC session at ``config.stream_restart_s`` with audio bridge and
        deduplication so the caller receives a seamless, continuous transcript.

        Session transitions are transparent to the caller — results flow without
        interruption and duplicated bridge re-transcriptions are suppressed.

        Parameters
        ----------
        audio_stream:
            Async generator of raw LINEAR16 PCM bytes from an ``AudioSource``.

        Yields
        ------
        TranscriptResult
            Transcribed segment.  ``is_final=True`` results are persisted by
            ``handle_output``; interim results are yielded when
            ``config.interim_results`` is ``True``.

        Raises
        ------
        GoogleAPICallError
            On unrecoverable API errors (auth failure, quota exceeded, etc.).
        """
        loop = asyncio.get_running_loop()

        # ---- Shared state ------------------------------------------------
        # bridge_buffer: rolling window of recent audio chunks, replayed into
        # the new session at restart for transcription context.
        bridge_buffer: deque[bytes] = deque(maxlen=self._bridge_chunk_count)

        # queue_ref[0] is the CURRENT destination for live audio chunks.
        # _feed_audio always writes to queue_ref[0]; swapping queue_ref[0]
        # redirects future chunks to the new session without touching the closure.
        first_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        queue_ref: list[asyncio.Queue[bytes | None]] = [first_queue]
        audio_done = asyncio.Event()

        async def _feed_audio() -> None:
            """
            Drain audio_stream into queue_ref[0] and maintain bridge_buffer.

            Runs as an asyncio Task for the lifetime of transcribe_stream.
            """
            async for chunk in audio_stream:
                bridge_buffer.append(chunk)
                await queue_ref[0].put(chunk)
            audio_done.set()
            await queue_ref[0].put(None)

        feed_task = asyncio.create_task(_feed_audio(), name="feed-audio")

        try:
            # next_ctx: a session that was pre-started during the bridge window
            # of the previous iteration and is ready to receive results.
            next_ctx: _SessionCtx | None = None

            while not audio_done.is_set():
                ctx = self._make_session(loop, queue_ref, next_ctx)
                next_ctx = None

                async for result in self._drain_session(loop, ctx, queue_ref, bridge_buffer, audio_done):
                    if result is None:
                        # Sentinel: session ended, next_ctx was set inside _drain_session.
                        break
                    if isinstance(result, _SessionCtx):
                        # Bridge started: store pre-started next session.
                        next_ctx = result
                    else:
                        yield result

                # If the session ended without a bridge (unexpected passive end)
                # and audio is still flowing, prepare a fresh queue for the next
                # outer-loop iteration.
                if next_ctx is None and not audio_done.is_set():
                    self.log("Session ended unexpectedly before restart threshold. Reconnecting...")
                    new_q: asyncio.Queue[bytes | None] = asyncio.Queue()
                    old_q = queue_ref[0]
                    queue_ref[0] = new_q
                    await old_q.put(None)

        finally:
            feed_task.cancel()
            await queue_ref[0].put(None)  # unblock any lingering _request_iter

    # ------------------------------------------------------------------
    # Internal — session lifecycle
    # ------------------------------------------------------------------

    def _make_session(
        self,
        loop: asyncio.AbstractEventLoop,
        queue_ref: list[asyncio.Queue[bytes | None]],
        from_bridge: _SessionCtx | None,
    ) -> _SessionCtx:
        """
        Create and start a new gRPC streaming session.

        If *from_bridge* is provided, that pre-started context is reused
        directly (the thread was already launched during the bridge window).
        Otherwise a fresh context is created using the current ``queue_ref[0]``.

        Parameters
        ----------
        loop:
            Running event loop.
        queue_ref:
            Mutable reference to the current audio queue.
        from_bridge:
            Pre-started session context from a previous bridge, or ``None``.

        Returns
        -------
        _SessionCtx
            Ready-to-drain session context.
        """
        if from_bridge is not None:
            return from_bridge

        audio_queue = queue_ref[0]
        result_queue: asyncio.Queue[_QueueItem] = asyncio.Queue()
        self._start_session_thread(loop, audio_queue, result_queue)
        return _SessionCtx(
            audio_queue=audio_queue,
            result_queue=result_queue,
            start_time=loop.time(),
        )

    async def _drain_session(
        self,
        loop: asyncio.AbstractEventLoop,
        ctx: _SessionCtx,
        queue_ref: list[asyncio.Queue[bytes | None]],
        bridge_buffer: deque[bytes],
        audio_done: asyncio.Event,
    ) -> AsyncGenerator[TranscriptResult | _SessionCtx | None, None]:
        """
        Async generator that drains one gRPC session and manages the bridge.

        Yields :class:`~models.TranscriptResult` objects to the caller as they
        arrive.  When the restart threshold is reached, also yields a
        :class:`_SessionCtx` sentinel (the pre-started bridge session) so
        the outer loop can store it.  Yields ``None`` when the session is fully
        drained.

        Parameters
        ----------
        loop:
            Running event loop.
        ctx:
            Session context to drain.
        queue_ref:
            Mutable reference to the current live audio queue.
        bridge_buffer:
            Rolling buffer of recent audio chunks for bridge replay.
        audio_done:
            Set by ``_feed_audio`` when the audio source is exhausted.
        """
        bridge_ctx: _SessionCtx | None = None

        while True:
            elapsed = loop.time() - ctx.start_time

            # ---- Proactive restart ----------------------------------------
            if (
                elapsed >= self._config.stream_restart_s
                and bridge_ctx is None
                and not audio_done.is_set()
            ):
                bridge_ctx = await self._start_bridge(loop, ctx, queue_ref, bridge_buffer)
                self.log(
                    f"Bridge started at {elapsed:.0f}s "
                    f"({self._bridge_chunk_count} chunks replayed, "
                    f"dedup_budget={bridge_ctx.dedup_budget})."
                )
                yield bridge_ctx  # pass pre-started session to outer loop

            # ---- Poll result queue with timeout for timer responsiveness ----
            try:
                item = await asyncio.wait_for(ctx.result_queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

            # ---- Session sentinel ------------------------------------------
            if item is None:
                break

            # ---- Error propagation -----------------------------------------
            if isinstance(item, GoogleAPICallError):
                raise item

            # ---- Result routing --------------------------------------------
            if item.is_final:
                # Dedup check: suppress bridge re-transcriptions.
                if ctx.is_duplicate(item.text):
                    self.log(f"[dedup] Suppressed duplicate final: {item.text!r}")
                    continue
                ctx.recent_finals.append(item.text)
                yield item
            elif self._config.interim_results:
                yield item

        # Session fully drained — yield the drain-complete sentinel.
        yield None  # type: ignore[misc]

    async def _start_bridge(
        self,
        loop: asyncio.AbstractEventLoop,
        old_ctx: _SessionCtx,
        queue_ref: list[asyncio.Queue[bytes | None]],
        bridge_buffer: deque[bytes],
    ) -> _SessionCtx:
        """
        Pre-start the next gRPC session during the bridge window.

        Steps:
          1. Create ``new_audio_queue``.
          2. Prepend bridge audio (last ``bridge_chunk_count`` chunks) so the
             new session has context for any utterance in progress.
          3. Redirect ``queue_ref[0]`` → ``new_audio_queue`` so live audio flows
             to the new session immediately.
          4. Send ``None`` to the old audio queue, signalling the old session's
             ``_request_iter`` to terminate after draining its current buffer.
          5. Start the new gRPC thread.
          6. Build a ``_SessionCtx`` with a dedup set derived from the old
             session's recent finals.

        Parameters
        ----------
        loop:
            Running event loop.
        old_ctx:
            The session being retired.
        queue_ref:
            Mutable reference to the current live audio queue.
        bridge_buffer:
            Snapshot of recent audio chunks to replay for context.

        Returns
        -------
        _SessionCtx
            Pre-started session ready to be drained after old session ends.
        """
        new_audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()

        # Replay bridge audio into new session BEFORE live audio.
        for chunk in list(bridge_buffer):
            await new_audio_queue.put(chunk)

        # Switch live audio to the new queue.
        old_audio_queue = queue_ref[0]
        queue_ref[0] = new_audio_queue

        # Signal the old session to finish cleanly.
        await old_audio_queue.put(None)

        # Dedup: the new session may re-transcribe up to bridge_chunk_count finals.
        # Use the last few finals from the old session as the suppression set.
        dedup_set = frozenset(old_ctx.recent_finals[-10:])

        new_result_queue: asyncio.Queue[_QueueItem] = asyncio.Queue()
        self._start_session_thread(loop, new_audio_queue, new_result_queue)

        return _SessionCtx(
            audio_queue=new_audio_queue,
            result_queue=new_result_queue,
            start_time=loop.time(),
            dedup_set=dedup_set,
            # Budget = number of bridge chunks ÷ ~avg words per chunk.
            # Conservative: allow up to bridge_chunk_count dedup checks.
            dedup_budget=self._bridge_chunk_count,
        )

    # ------------------------------------------------------------------
    # Internal — gRPC thread
    # ------------------------------------------------------------------

    def _start_session_thread(
        self,
        loop: asyncio.AbstractEventLoop,
        active_queue: asyncio.Queue[bytes | None],
        result_queue: asyncio.Queue[_QueueItem],
    ) -> threading.Thread:
        """
        Spawn a daemon thread that drives one GCP streaming session.

        Pushes each :class:`~models.TranscriptResult` (or an exception) into
        *result_queue* via ``loop.call_soon_threadsafe``.  A ``None`` sentinel
        is always pushed last so the async consumer knows the session is over.

        Parameters
        ----------
        loop:
            The running event loop.
        active_queue:
            Per-session audio queue consumed by the sync request iterator.
        result_queue:
            Destination queue for results, errors, and the terminal sentinel.
        """
        streaming_config = self._build_streaming_config()

        def _request_iter() -> Iterator[speech.StreamingRecognizeRequest]:
            """Sync iterator consumed by gRPC (runs inside the daemon thread)."""
            yield speech.StreamingRecognizeRequest(
                recognizer=self._recognizer,
                streaming_config=streaming_config,
            )
            while True:
                future = asyncio.run_coroutine_threadsafe(active_queue.get(), loop)
                chunk = future.result()  # blocking — safe inside thread
                if chunk is None:
                    return
                yield speech.StreamingRecognizeRequest(audio=chunk)

        def _target() -> None:
            """Drive the gRPC response iterator; forward results thread-safely."""
            try:
                for response in self._client.streaming_recognize(
                    requests=_request_iter()
                ):
                    for result in response.results:
                        if not result.alternatives:
                            continue
                        alt = result.alternatives[0]
                        tr = TranscriptResult(
                            text=alt.transcript,
                            is_final=result.is_final,
                            confidence=float(alt.confidence) if result.is_final else 0.0,
                            language_code=getattr(result, "language_code", ""),
                        )
                        loop.call_soon_threadsafe(result_queue.put_nowait, tr)
            except GoogleAPICallError as exc:
                loop.call_soon_threadsafe(result_queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(result_queue.put_nowait, None)

        thread = threading.Thread(
            target=_target,
            daemon=True,
            name=f"gcp-session-{id(active_queue):x}",
        )
        thread.start()
        return thread

    # ------------------------------------------------------------------
    # Internal — helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_client(config: AppConfig) -> SpeechClient:
        """
        Construct a :class:`~google.cloud.speech_v2.SpeechClient`.

        Uses explicit service-account credentials when
        ``config.google_application_credentials`` is set; falls back to ADC.

        Raises
        ------
        FileNotFoundError
            If the credentials path is set but does not exist.
        google.auth.exceptions.DefaultCredentialsError
            If ADC finds no credentials in the environment.
        """
        if config.google_application_credentials is not None:
            creds_path = config.google_application_credentials
            if not creds_path.exists():
                raise FileNotFoundError(
                    f"GCP credentials file not found: {creds_path}\n"
                    "Check GOOGLE_APPLICATION_CREDENTIALS in your .env file."
                )
            credentials = service_account.Credentials.from_service_account_file(
                str(creds_path),
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
            return SpeechClient(credentials=credentials)
        return SpeechClient()

    def _build_streaming_config(self) -> speech.StreamingRecognitionConfig:
        """Build the ``StreamingRecognitionConfig`` proto from ``AppConfig``."""
        recognition_config = speech.RecognitionConfig(
            explicit_decoding_config=speech.ExplicitDecodingConfig(
                encoding=speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=self._config.sample_rate,
                audio_channel_count=self._config.channels,
            ),
            language_codes=[self._config.language_code],
            model=self._config.model_name,
            features=speech.RecognitionFeatures(
                enable_automatic_punctuation=True,
                # NOTE: diarization_config intentionally omitted.
                # GCP V2 streaming rejects it with HTTP 400.
            ),
            adaptation=speech.SpeechAdaptation(
                phrase_sets=[
                    speech.SpeechAdaptation.AdaptationPhraseSet(
                        inline_phrase_set=speech.PhraseSet(
                            phrases=[
                                speech.PhraseSet.Phrase(value=p, boost=10.0)
                                for p in self._config.custom_phrases
                            ]
                        )
                    )
                ]
            ),
        )
        return speech.StreamingRecognitionConfig(
            config=recognition_config,
            streaming_features=speech.StreamingRecognitionFeatures(
                interim_results=self._config.interim_results,
            ),
        )
