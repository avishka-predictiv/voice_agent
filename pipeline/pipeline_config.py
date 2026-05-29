"""
pipeline/pipeline_config.py

Assembles the Pipecat real-time audio pipeline.

Data flow:
  Microphone
    → LocalAudioTransport.input()
    → VADProcessor                    — voice activity detection (SileroVAD)
    → AWSTranscribeSTTService         — real-time STT → TranscriptionFrame
    → AgentSDKProcessor               — debounce accumulator → Runner.run() → TTSSpeakFrame (per sentence)
    → AWSPollyTTSService              — TTSSpeakFrame → PCM audio
    → LocalAudioTransport.output()    — speakers

KEY TUNING PARAMETERS (to fix phone-number chunking and latency):
  VAD stop_secs=1.5         — 1.5s silence before declaring end-of-utterance
  DEBOUNCE_SECS=1.5         — accumulate Transcribe partials for 1.5s (in AgentSDKProcessor)
  allow_interruptions=True  — patient can barge in while agent is speaking
"""

import logging

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.services.aws.tts import AWSPollyTTSService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

import config
from services.aws_transcribe import AWSTranscribeSTTService
from pipeline.agent_processor import AgentSDKProcessor

logger = logging.getLogger(__name__)


def build_pipeline(session_id: str | None = None) -> tuple[Pipeline, PipelineTask, LocalAudioTransport]:
    """
    Build and return the complete voice pipeline.

    Args:
        session_id: Optional per-call identifier for SQLiteSession.
                    Auto-generated (UUID) if not provided.
    """

    # ─── 1. Transport — Local Microphone + Speakers ───────────────────────────
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16_000,
            audio_out_sample_rate=16_000,
        )
    )

    # ─── 2. VAD — Voice Activity Detection ───────────────────────────────────
    # stop_secs=1.5: wait 1.5 seconds of silence before declaring end-of-turn.
    # This is the primary fix for phone-number chunking. At 0.5s, a natural
    # pause between digits triggers a premature end-of-turn.
    # 1.5s is comfortable for multi-digit input (phone numbers, dates, DOB).
    # If patients still get cut off, increase to 2.0.
    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(stop_secs=1.5)
    )
    vad_processor = VADProcessor(vad_analyzer=vad_analyzer)

    # ─── 3. STT — AWS Transcribe ──────────────────────────────────────────────
    stt = AWSTranscribeSTTService(
        sample_rate=16_000,
        language_code="en-US",
    )

    # ─── 4. Agent Brain — Agents SDK + Debounce Buffer ────────────────────────
    # The AgentSDKProcessor accumulates TranscriptionFrame fragments for
    # DEBOUNCE_SECS after the last one arrives, then sends the merged text
    # to Runner.run(booking_agent, ...). This is the second layer of protection
    # against premature processing.
    agent_processor = AgentSDKProcessor(session_id=session_id)

    # ─── 5. TTS — AWS Polly Joanna Neural ─────────────────────────────────────
    tts = AWSPollyTTSService(
        aws_access_key_id=config.AWS_ACCESS_KEY_ID,
        api_key=config.AWS_SECRET_ACCESS_KEY,
        region=config.AWS_REGION,
        sample_rate=16_000,
        settings=AWSPollyTTSService.Settings(
            voice=config.POLLY_VOICE_ID,   # "Joanna" — female neural
            engine="neural",
        ),
    )

    # ─── 6. Pipeline Assembly ─────────────────────────────────────────────────
    pipeline = Pipeline(
        [
            transport.input(),    # Mic → InputAudioRawFrame
            vad_processor,        # VAD: 1.5s silence = end of utterance
            stt,                  # PCM → TranscriptionFrame
            agent_processor,      # Debounce → Runner.run() → TTSSpeakFrame (per sentence)
            tts,                  # TTSSpeakFrame → PCM (Polly Joanna neural)
            transport.output(),   # PCM → Speakers
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,  # Barge-in: patient can speak while agent talks
            enable_metrics=True,
        ),
    )

    logger.info(
        f"[Pipeline] Ready | "
        f"VAD stop_secs=1.5 | "
        f"Debounce={AgentSDKProcessor.DEBOUNCE_SECS}s | "
        f"Model: {config.DEEPINFRA_MODEL} | "
        f"Mock: {config.USE_MOCK}"
    )

    return pipeline, task, transport
