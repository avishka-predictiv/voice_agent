"""
config.py — Central configuration for the Medical Appointment Voice Agent.

LLM  : DeepSeek-V3 via DeepInfra  (OpenAI-compatible, used via pipecat OpenAILLMService)
STT  : AWS Transcribe  (ca-central-1)
TTS  : AWS Polly Joanna neural  (ca-central-1)
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── LLM: DeepInfra + DeepSeek-V3 ────────────────────────────────────────────
# Used directly by pipecat's OpenAILLMService(base_url=..., api_key=..., model=...)
DEEPINFRA_API_KEY: str = os.getenv("DEEPINFRA_API_KEY", "")
DEEPINFRA_BASE_URL: str = os.getenv(
    "BASE_URL_DEEPINFRA", "https://api.deepinfra.com/v1/openai"
)
DEEPINFRA_MODEL: str = os.getenv("DEEPINFRA_MODEL", "deepseek-ai/DeepSeek-V3")

# ─── AWS ──────────────────────────────────────────────────────────────────────
AWS_REGION: str = os.getenv("AWS_DEFAULT_REGION", "ca-central-1")
AWS_ACCESS_KEY_ID: str = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY: str = os.getenv("AWS_SECRET_ACCESS_KEY", "")
POLLY_VOICE_ID: str = os.getenv("POLLY_VOICE_ID", "Joanna")

# ─── Backend ──────────────────────────────────────────────────────────────────
BACKEND_BASE_URL: str = os.getenv("BACKEND_BASE_URL", "http://localhost:8000")
USE_MOCK: bool = os.getenv("USE_MOCK", "true").lower() == "true"
