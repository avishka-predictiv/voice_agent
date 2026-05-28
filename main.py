"""
main.py — Entry point for the Medical Appointment Voice Agent.

Run:
    .venv\\Scripts\\Activate.ps1
    python main.py

Architecture (after Agents SDK integration):
    Microphone
      → AWS Transcribe STT        (real-time streaming, ca-central-1)
      → AgentSDKProcessor         ← Runner.run(booking_agent, session=SQLiteSession)
          ├─ booking_agent        ← Agent(DeepSeek-V3 via DeepInfra, @function_tool tools)
          ├─ @input_guardrail     ← rejects garbled/inaudible transcriptions
          ├─ SQLiteSession        ← persistent conversation memory in conversation.db
          └─ trace()              ← traces viewable at platform.openai.com/traces
      → AWS Polly TTS             (Joanna, neural, ca-central-1)
      → Speakers

Prerequisites:
    1. Copy .env.example → .env  and fill in credentials
    2. .venv\\Scripts\\pip install -r requirements.txt   (already done)
    3. Set USE_MOCK=true to test without a backend

Press Ctrl+C to end the call.
"""

import asyncio
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()


def _setup_logging() -> None:
    level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    for noisy in ("httpx", "httpcore", "botocore", "urllib3", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _validate_env() -> bool:
    required = {
        "DEEPINFRA_API_KEY": "DeepInfra API key  (LLM inference — DeepSeek-V3)",
        "AWS_ACCESS_KEY_ID": "AWS Access Key ID  (Transcribe STT + Polly TTS)",
        "AWS_SECRET_ACCESS_KEY": "AWS Secret Access Key",
    }
    missing = [f"  • {k}  ← {v}" for k, v in required.items() if not os.getenv(k)]
    if missing:
        print("\n❌  Missing required environment variables:")
        print("\n".join(missing))
        print("\nCopy .env.example → .env, fill in the values, and retry.\n")
        return False
    return True


def _banner() -> None:
    import config
    mock_str = "YES — mock data, no backend needed" if config.USE_MOCK else f"NO → {config.BACKEND_BASE_URL}"
    tracing  = "YES → platform.openai.com/traces" if config.OPENAI_API_KEY else "NO  (set OPENAI_API_KEY to enable)"
    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║       Medical Appointment Voice Agent  —  Agents SDK Edition     ║
╠══════════════════════════════════════════════════════════════════╣
║  LLM     : DeepSeek-V3  via DeepInfra                           ║
║  STT     : AWS Transcribe  ({config.AWS_REGION:<34}) ║
║  TTS     : AWS Polly  ({config.POLLY_VOICE_ID} neural)                           ║
║  Memory  : SQLiteSession  →  {config.CONVERSATION_DB:<33} ║
║  Mock    : {mock_str:<55} ║
║  Tracing : {tracing:<55} ║
╠══════════════════════════════════════════════════════════════════╣
║  Speak into your microphone to begin booking.                    ║
║  Press  Ctrl+C  to end the call.                                 ║
╚══════════════════════════════════════════════════════════════════╝
""")


async def main() -> None:
    _setup_logging()
    logger = logging.getLogger(__name__)

    if not _validate_env():
        sys.exit(1)

    _banner()

    from pipeline.pipeline_config import build_pipeline
    from pipecat.pipeline.runner import PipelineRunner

    try:
        _pipeline, task, _transport = build_pipeline()
        runner = PipelineRunner()
        logger.info("Pipeline ready — listening for voice input...")
        await runner.run(task)

    except KeyboardInterrupt:
        print("\n\n📞  Call ended. Goodbye!\n")
    except Exception as exc:
        logger.exception(f"Fatal error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
