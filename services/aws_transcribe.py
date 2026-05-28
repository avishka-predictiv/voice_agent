"""
services/aws_transcribe.py

Custom AWS Transcribe Streaming STT (Speech-to-Text) service for Pipecat.

Why custom? Pipecat does not ship a built-in AWS Transcribe STT processor,
so we implement one here that:
  1. Receives AudioRawFrame from the upstream pipeline processor (microphone)
  2. Streams the raw PCM audio chunks to AWS Transcribe via the
     amazon-transcribe SDK (which uses awscrt WebSocket transport)
  3. Receives partial and final transcript events from AWS
  4. Emits InterimTranscriptionFrame (partial) and TranscriptionFrame (final)
     downstream into the Pipecat pipeline

Audio format requirements for AWS Transcribe:
  - Encoding: PCM (LINEAR16)
  - Sample rate: 16,000 Hz (must match LocalAudioTransport input sample rate)
  - Channels: mono
  - Bit depth: 16-bit signed little-endian
"""

import asyncio
import logging
from typing import AsyncGenerator

from amazon_transcribe.client import TranscribeStreamingClient
from amazon_transcribe.handlers import TranscriptResultStreamHandler
from amazon_transcribe.model import TranscriptEvent

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

import config

logger = logging.getLogger(__name__)


class AWSTranscribeSTTService(FrameProcessor):
    """
    Pipecat FrameProcessor that streams audio to AWS Transcribe and emits
    TranscriptionFrame / InterimTranscriptionFrame downstream.

    Usage in pipeline:
        Pipeline([
            transport.input(),
            AWSTranscribeSTTService(sample_rate=16000, language_code="en-US"),
            context_aggregator.user(),
            llm,
            ...
        ])
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        language_code: str = "en-US",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._sample_rate = sample_rate
        self._language_code = language_code

        # Queue: the pipeline pushes audio bytes here; the transcription task reads from it.
        # None acts as a sentinel to signal end of stream.
        self._audio_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=500)

        # Background asyncio task running the Transcribe streaming session
        self._transcribe_task: asyncio.Task | None = None

        # Flag to prevent double-stopping
        self._stopped: bool = False

    # ─── Pipecat lifecycle ────────────────────────────────────────────────────

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            # Pipeline has started — launch the background transcription session
            await self.push_frame(frame, direction)
            self._transcribe_task = asyncio.create_task(
                self._run_transcription_session(),
                name="aws-transcribe-session",
            )

        elif isinstance(frame, (EndFrame, CancelFrame)):
            # Pipeline is ending — drain and close the Transcribe stream gracefully
            await self._stop_session()
            await self.push_frame(frame, direction)

        elif isinstance(frame, InputAudioRawFrame):
            # Feed PCM audio bytes into the queue for streaming to AWS Transcribe
            try:
                self._audio_queue.put_nowait(frame.audio)
            except asyncio.QueueFull:
                # If the queue is full (network slow), drop the oldest frame
                try:
                    self._audio_queue.get_nowait()
                    self._audio_queue.put_nowait(frame.audio)
                except asyncio.QueueEmpty:
                    pass

        else:
            # Pass all other frame types through unchanged
            await self.push_frame(frame, direction)

    # ─── Transcription session ────────────────────────────────────────────────

    async def _run_transcription_session(self) -> None:
        """
        Open a streaming transcription session with AWS Transcribe and
        handle transcript events until the stream ends.
        """
        logger.info("[Transcribe] Starting AWS Transcribe streaming session")
        try:
            client = TranscribeStreamingClient(region=config.AWS_REGION)

            stream = await client.start_stream_transcription(
                language_code=self._language_code,
                media_sample_rate_hz=self._sample_rate,
                media_encoding="pcm",
            )

            # Run audio writer and transcript reader concurrently
            handler = _TranscriptEventHandler(stream.output_stream, self)
            await asyncio.gather(
                self._write_audio_to_stream(stream),
                handler.handle_events(),
            )

        except asyncio.CancelledError:
            logger.info("[Transcribe] Session task cancelled")
        except Exception as exc:
            logger.error(f"[Transcribe] Session error: {exc}", exc_info=True)
            await self.push_error(ErrorFrame(str(exc)))
        finally:
            logger.info("[Transcribe] Streaming session ended")

    async def _write_audio_to_stream(self, stream) -> None:
        """
        Continuously read PCM audio chunks from the queue and write them
        to the AWS Transcribe input stream. Ends the stream when None is received.
        """
        async for chunk in self._audio_chunk_generator():
            await stream.input_stream.send_audio_event(audio_chunk=chunk)
        await stream.input_stream.end_stream()

    async def _audio_chunk_generator(self) -> AsyncGenerator[bytes, None]:
        """Async generator that yields audio chunks from the internal queue."""
        while True:
            chunk = await self._audio_queue.get()
            if chunk is None:
                break  # Sentinel received — end the stream
            yield chunk

    async def _stop_session(self) -> None:
        """Signal the audio generator to stop, then await the transcription task."""
        if self._stopped:
            return
        self._stopped = True

        # Send sentinel to unblock the audio generator
        await self._audio_queue.put(None)

        if self._transcribe_task and not self._transcribe_task.done():
            try:
                await asyncio.wait_for(self._transcribe_task, timeout=5.0)
            except asyncio.TimeoutError:
                self._transcribe_task.cancel()
                logger.warning("[Transcribe] Session timed out during shutdown, cancelled")


class _TranscriptEventHandler(TranscriptResultStreamHandler):
    """
    Receives transcript events from AWS Transcribe and pushes them
    as Pipecat frames into the downstream pipeline.

    - Partial transcripts → InterimTranscriptionFrame (for display / barge-in detection)
    - Final transcripts   → TranscriptionFrame (consumed by the LLM context aggregator)
    """

    def __init__(self, output_stream, stt_service: AWSTranscribeSTTService):
        super().__init__(output_stream)
        self._stt = stt_service

    async def handle_transcript_event(self, transcript_event: TranscriptEvent) -> None:
        results = transcript_event.transcript.results

        for result in results:
            if not result.alternatives:
                continue

            transcript_text: str = result.alternatives[0].transcript.strip()

            if not transcript_text:
                continue

            if result.is_partial:
                # Interim result — useful for barge-in and real-time display
                logger.debug(f"[Transcribe] INTERIM: {transcript_text!r}")
                await self._stt.push_frame(
                    InterimTranscriptionFrame(
                        text=transcript_text,
                        user_id="user",
                        timestamp="",
                    )
                )
            else:
                # Final result — this is what the LLM will process
                logger.info(f"[Transcribe] FINAL: {transcript_text!r}")
                await self._stt.push_frame(
                    TranscriptionFrame(
                        text=transcript_text,
                        user_id="user",
                        timestamp="",
                    )
                )
