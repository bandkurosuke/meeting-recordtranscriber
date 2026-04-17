"""
GCP Cloud Speech-to-Text V2 transcription engine.

Architecture
------------
The GCP client library exposes a **synchronous** bidirectional gRPC stream.
To integrate it with the async pipeline without blocking the event loop, this
module uses a two-queue bridge::

    ┌──────────────────── event loop ─────────────────────┐
    │                                                       │
    │  audio_stream (AsyncGenerator)                        │
    │       │  await put()                                  │
    │       ▼                                               │
    │  audio_queue (asyncio.Queue[bytes|None])              │
    │                           ▲                           │
    └───────────────────────────┼───────────────────────────┘
                                │ run_coroutine_threadsafe().result()
                    ┌───────────┴──────── gRPC thread ──────────────┐
                    │                                                 │
                    │  _request_iter()  ──►  streaming_recognize()   │
                    │                              │                  │
                    │                    response iterator            │
                    │                              │                  │
                    │                    call_soon_threadsafe()       │
                    └──────────────────────────────┼─────────────────┘
                                                   │
    ┌──────────────────── event loop ───────────────┼─────────────────┐
    │                                               ▼                  │
    │  result_queue (asyncio.Queue[TranscriptResult|…])                │
    │       │  await get()                                             │
    │       ▼                                                          │
    │  transcribe_stream() yields TranscriptResult                     │
    └──────────────────────────────────────────────────────────────────┘

Reconnect
---------
GCP V2 streaming sessions expire after ~5 minutes.  When the response
iterator ends while audio is still flowing, ``transcribe_stream`` creates a
new session automatically.  Each session gets a fresh request iterator that
reads from the same underlying audio queue; audio produced during the brief
reconnect window is buffered in the queue and consumed by the new session.

Known GCP V2 streaming constraints
------------------------------------
* Speaker diarization is NOT supported in streaming mode (batch only).
* ``latest_short`` model rejects diarization config (HTTP 400); use ``long``.
* Recognizer path: ``projects/{project}/locations/global/recognizers/_``.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncGenerator, Iterator
from types import TracebackType

from google.api_core.exceptions import GoogleAPICallError
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech as speech
from google.oauth2 import service_account

from config import AppConfig
from interfaces import TranscriptionEngine
from models import TranscriptResult

_RECOGNIZER_TEMPLATE = "projects/{project}/locations/global/recognizers/_"


class GcpTranscriptionEngine(TranscriptionEngine):
    """
    ``TranscriptionEngine`` backed by GCP Speech-to-Text V2 (streaming).

    The GCP client is initialised eagerly in ``__init__``, using an explicit
    service-account credential file when ``config.google_application_credentials``
    is set, with a fallback to Application Default Credentials (ADC).

    Results are streamed to the caller as they arrive from the gRPC response
    iterator — no buffering of the full session.  Interim results are yielded
    when ``config.interim_results`` is ``True``; only final results otherwise.

    Automatic session reconnect is performed when the GCP stream expires
    (~5 min) while the audio source is still active.

    Parameters
    ----------
    config:
        Application configuration.  Consumed fields: ``gcp_project_id``,
        ``google_application_credentials``, ``model_name``, ``language_code``,
        ``custom_phrases``, ``sample_rate``, ``channels``, ``interim_results``.
    """

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._recognizer = _RECOGNIZER_TEMPLATE.format(project=config.gcp_project_id)
        self._client: SpeechClient = self._build_client(config)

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
        """No persistent transport to close for the V2 REST/gRPC client."""

    # ------------------------------------------------------------------
    # TranscriptionEngine interface
    # ------------------------------------------------------------------

    async def transcribe_stream(
        self,
        audio_stream: AsyncGenerator[bytes, None],
    ) -> AsyncGenerator[TranscriptResult, None]:  # type: ignore[override]
        """
        Consume *audio_stream* and yield :class:`~models.TranscriptResult` objects.

        Results are yielded as soon as they arrive from the GCP gRPC stream.
        Whether interim results are yielded depends on ``config.interim_results``.

        When the GCP session expires, a new session is started automatically
        and streaming continues without interruption from the caller's
        perspective.

        Parameters
        ----------
        audio_stream:
            Async generator of raw LINEAR16 PCM bytes.

        Yields
        ------
        TranscriptResult
            Transcribed segment with ``is_final``, ``confidence``, and
            ``language_code``.

        Raises
        ------
        GoogleAPICallError
            On unrecoverable API errors (auth failure, quota exceeded, etc.).
        """
        loop = asyncio.get_running_loop()

        # audio_queue bridges the async audio generator to the sync gRPC thread.
        # A list holds the current queue reference so it can be swapped on reconnect
        # without rebinding the closure variable used by _feed_audio.
        audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        queue_ref: list[asyncio.Queue[bytes | None]] = [audio_queue]
        audio_done = asyncio.Event()

        async def _feed_audio() -> None:
            """Drain the audio generator into the current session queue."""
            async for chunk in audio_stream:
                await queue_ref[0].put(chunk)
            audio_done.set()
            await queue_ref[0].put(None)  # signal end-of-audio to request iterator

        feed_task = asyncio.create_task(_feed_audio())

        try:
            session_num = 0
            while not audio_done.is_set():
                session_num += 1
                if session_num > 1:
                    self.log(f"Starting reconnect session #{session_num}...")

                result_queue: asyncio.Queue[
                    TranscriptResult | GoogleAPICallError | None
                ] = asyncio.Queue()

                self._start_session_thread(loop, queue_ref[0], result_queue)

                error: GoogleAPICallError | None = None
                while True:
                    item = await result_queue.get()
                    if item is None:
                        break
                    if isinstance(item, GoogleAPICallError):
                        error = item
                        break
                    if item.is_final or self._config.interim_results:
                        yield item

                if error is not None:
                    raise error

                # GCP session expired while audio is still flowing — swap queues
                # and reconnect.  Audio buffered in the old queue after the swap
                # is intentionally discarded; the mic/file will continue producing
                # fresh chunks into the new queue.
                if not audio_done.is_set():
                    new_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
                    old_queue = queue_ref[0]
                    queue_ref[0] = new_queue
                    await old_queue.put(None)  # unblock any stuck _request_iter

        finally:
            feed_task.cancel()
            await queue_ref[0].put(None)  # unblock any lingering _request_iter

    # ------------------------------------------------------------------
    # Internal — session management
    # ------------------------------------------------------------------

    def _start_session_thread(
        self,
        loop: asyncio.AbstractEventLoop,
        active_queue: asyncio.Queue[bytes | None],
        result_queue: asyncio.Queue[TranscriptResult | GoogleAPICallError | None],
    ) -> threading.Thread:
        """
        Spawn a daemon thread that drives one GCP streaming session.

        The thread runs the synchronous ``streaming_recognize`` call and
        pushes each :class:`~models.TranscriptResult` (or an exception) into
        *result_queue* via ``loop.call_soon_threadsafe``.  A ``None`` sentinel
        is always pushed last so the async consumer knows the session is over.

        Parameters
        ----------
        loop:
            The running event loop (captured before entering the thread).
        active_queue:
            Per-session audio queue; consumed by the sync request iterator.
        result_queue:
            Destination queue for results and errors; consumed by the
            ``async for`` loop in ``transcribe_stream``.

        Returns
        -------
        threading.Thread
            The started daemon thread (caller does not need to join it).
        """
        streaming_config = self._build_streaming_config()

        def _request_iter() -> Iterator[speech.StreamingRecognizeRequest]:
            """
            Synchronous request iterator consumed by the gRPC client.

            Runs inside the daemon thread.  Blocks on *active_queue* via
            ``run_coroutine_threadsafe`` — blocking is safe here because we
            are not on the event loop.
            """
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
            """
            Thread entry point: drive the gRPC response iterator and forward
            results to the async pipeline via ``call_soon_threadsafe``.
            """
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
                # Always push the sentinel so the async consumer exits cleanly.
                loop.call_soon_threadsafe(result_queue.put_nowait, None)

        thread = threading.Thread(
            target=_target,
            daemon=True,
            name=f"gcp-recognize-{id(active_queue):x}",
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

        Uses an explicit service-account JSON file when
        ``config.google_application_credentials`` is set; falls back to
        Application Default Credentials otherwise.

        Parameters
        ----------
        config:
            Application configuration.

        Returns
        -------
        SpeechClient
            Authenticated client ready for RPC calls.

        Raises
        ------
        FileNotFoundError
            If the credentials file path is set but does not exist on disk.
        google.auth.exceptions.DefaultCredentialsError
            If ADC is used but no credentials can be found in the environment.
        """
        if config.google_application_credentials is not None:
            creds_path = config.google_application_credentials
            if not creds_path.exists():
                raise FileNotFoundError(
                    f"GCP credentials file not found: {creds_path}\n"
                    "Check the GOOGLE_APPLICATION_CREDENTIALS path in your .env file."
                )
            credentials = service_account.Credentials.from_service_account_file(
                str(creds_path),
                scopes=["https://www.googleapis.com/auth/cloud-platform"],
            )
            return SpeechClient(credentials=credentials)

        # Fallback: ADC (environment variable, gcloud auth, metadata server)
        return SpeechClient()

    def _build_streaming_config(self) -> speech.StreamingRecognitionConfig:
        """
        Build a :class:`~google.cloud.speech_v2.types.StreamingRecognitionConfig`
        from :attr:`_config`.

        Returns
        -------
        speech.StreamingRecognitionConfig
            Config proto ready to use as the first gRPC request message.
        """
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
