import logging
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.bus.bridge_processor import BusBridgeProcessor

import config
from services.aws_transcribe import AWSTranscribeSTTService

logger = logging.getLogger(__name__)

def build_pipeline(bus) -> tuple[Pipeline, PipelineTask, LocalAudioTransport]:
    # ─── 1. Transport ───
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16_000,
            audio_out_sample_rate=16_000,
        )
    )

    # ─── 2. VAD ───
    vad_analyzer = SileroVADAnalyzer(params=VADParams(stop_secs=1.5))
    vad_processor = VADProcessor(vad_analyzer=vad_analyzer)

    # ─── 3. STT ───
    stt = AWSTranscribeSTTService(
        sample_rate=16_000,
        language_code="en-US",
    )

    # ─── 4. Bus Bridge ───
    bridge = BusBridgeProcessor(bus=bus, worker_name="main_pipeline")

    # ─── 5. Pipeline ───
    pipeline = Pipeline([
        transport.input(),         # Mic
        vad_processor,             # VAD
        stt,                       # STT -> TranscriptionFrame
        bridge,                    # Bus bridge
        transport.output(),        # Speakers
    ])

    return pipeline, transport
