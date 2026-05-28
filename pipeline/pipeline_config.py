"""
pipeline/pipeline_config.py

Assembles the Pipecat real-time audio pipeline with the Agents SDK as the brain.

Data flow:
  Microphone
    → LocalAudioTransport.input()    — raw PCM audio frames
    → AWSTranscribeSTTService        — streams to AWS Transcribe → TranscriptionFrame
    → AgentSDKProcessor              — Runner.run(booking_agent, session=SQLiteSession)
                                       Handles: state machine, tool calls, guardrails, tracing
    → PollyTTSService                — TTSSpeakFrame → PCM audio (AWS Polly Joanna neural)
    → LocalAudioTransport.output()   — plays through speakers

The OpenAILLMService and OpenAILLMContext from the previous version are removed entirely.
The Agents SDK Runner replaces them with a proper agentic loop.
"""

import logging

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.services.aws.tts import AWSPollyTTSService, AWSPollyTTSSettings
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

import config
from services.aws_transcribe import AWSTranscribeSTTService
from pipeline.agent_processor import AgentSDKProcessor

logger = logging.getLogger(__name__)


def build_pipeline(session_id: str | None = None) -> tuple[Pipeline, PipelineTask, LocalAudioTransport]:
    """
    Build and return the complete Pipecat + Agents SDK voice pipeline.

    Args:
        session_id: Optional call/session identifier for SQLiteSession.
                    Auto-generated if not provided.

    Returns:
        pipeline  — assembled Pipeline (for inspection)
        task      — PipelineTask to pass to PipelineRunner.run()
        transport — LocalAudioTransport (for event hooks)
    """

    # ─── 1. Transport — Local Microphone + Speakers ───────────────────────────
    # VAD is attached separately via a VADProcessor, not inside TransportParams in v1.2
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16_000,
            audio_out_sample_rate=16_000,
        )
    )

    # Voice Activity Detection — segments speech utterances from continuous audio
    vad_analyzer = SileroVADAnalyzer(params=VADParams(stop_secs=0.8))

    # ─── 2. STT — AWS Transcribe ──────────────────────────────────────────────
    stt = AWSTranscribeSTTService(
        sample_rate=16_000,
        language_code="en-US",
    )

    # ─── 3. Agents SDK Processor (replaces OpenAILLMService entirely) ─────────
    # This is where Runner.run(booking_agent, ...) is called on each patient utterance.
    agent_processor = AgentSDKProcessor(session_id=session_id)

    # ─── 4. TTS — AWS Polly Joanna Neural ─────────────────────────────────────
    # Receives TTSSpeakFrame from AgentSDKProcessor → converts to audio
    # Credentials come from env vars: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY
    tts = AWSPollyTTSService(
        aws_access_key_id=config.AWS_ACCESS_KEY_ID,
        api_key=config.AWS_SECRET_ACCESS_KEY,   # api_key = secret key in this service
        region=config.AWS_REGION,
        voice_id=config.POLLY_VOICE_ID,         # "Joanna" — female neural
        sample_rate=16_000,
        settings=AWSPollyTTSSettings(engine="neural"),
    )

    # ─── 5. Pipeline Assembly ─────────────────────────────────────────────────
    from pipecat.processors.audio.vad_processor import VADProcessor
    vad_processor = VADProcessor(vad_analyzer=vad_analyzer)

    pipeline = Pipeline(
        [
            transport.input(),     # 🎤 Microphone → InputAudioRawFrame
            vad_processor,         # 🎙 VAD: segments speech into utterances
            stt,                   # 🗣 AudioRawFrame → TranscriptionFrame
            agent_processor,       # 🧠 TranscriptionFrame → Runner.run() → TTSSpeakFrame
            tts,                   # 🔊 TTSSpeakFrame → OutputAudioRawFrame (Polly)
            transport.output(),    # 🔈 OutputAudioRawFrame → Speakers
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,   # Patient can speak while agent is talking
            enable_metrics=True,
        ),
    )

    logger.info(
        f"[Pipeline] Ready | "
        # f"Agent: {booking_agent.name} | "
        f"Model: {config.DEEPINFRA_MODEL} | "
        f"STT: AWS Transcribe ({config.AWS_REGION}) | "
        f"TTS: AWS Polly ({config.POLLY_VOICE_ID}) | "
        f"Mock: {config.USE_MOCK}"
    )

    return pipeline, task, transport
