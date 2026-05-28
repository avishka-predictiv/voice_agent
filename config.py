"""
config.py — Central configuration for the Medical Appointment Voice Agent.

LLM  : DeepSeek-V3 via DeepInfra  (OpenAI-compatible, Agents SDK pattern)
Trace: OpenAI API key used ONLY for tracing → visible at platform.openai.com/traces
STT  : AWS Transcribe  (ca-central-1)
TTS  : AWS Polly Joanna neural  (ca-central-1)
"""

import os
from dotenv import load_dotenv
from agents import (
    AsyncOpenAI,
    OpenAIChatCompletionsModel,
    set_tracing_export_api_key,
)

load_dotenv()

# ─── LLM: DeepInfra + DeepSeek-V3 ────────────────────────────────────────────
DEEPINFRA_API_KEY: str = os.getenv("DEEPINFRA_API_KEY", "")
DEEPINFRA_BASE_URL: str = os.getenv(
    "BASE_URL_DEEPINFRA", "https://api.deepinfra.com/v1/openai"
)
DEEPINFRA_MODEL: str = os.getenv("DEEPINFRA_MODEL", "deepseek-ai/DeepSeek-V3")

# Build the DeepInfra client — same pattern as your learning project's model_config.py
deepinfra_client = AsyncOpenAI(
    base_url=DEEPINFRA_BASE_URL,
    api_key=DEEPINFRA_API_KEY,
)

# This is the model object passed to Agent(model=deepinfra_model)
deepinfra_model = OpenAIChatCompletionsModel(
    openai_client=deepinfra_client,
    model=DEEPINFRA_MODEL,
)

# ─── OpenAI: TRACING ONLY ─────────────────────────────────────────────────────
# The OpenAI API key is NOT used for LLM inference.
# It is used exclusively so Agent SDK traces appear on platform.openai.com/traces.
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
if OPENAI_API_KEY:
    set_tracing_export_api_key(OPENAI_API_KEY)
# else: tracing is silently skipped — set_tracing_disabled(True) would also work

# ─── AWS ──────────────────────────────────────────────────────────────────────
# boto3 / amazon-transcribe pick up credentials automatically from env vars:
#   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
AWS_REGION: str = os.getenv("AWS_DEFAULT_REGION", "ca-central-1")
AWS_ACCESS_KEY_ID: str = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY: str = os.getenv("AWS_SECRET_ACCESS_KEY", "")
POLLY_VOICE_ID: str = os.getenv("POLLY_VOICE_ID", "Joanna")  # female neural

# ─── Backend ──────────────────────────────────────────────────────────────────
BACKEND_BASE_URL: str = os.getenv("BACKEND_BASE_URL", "http://localhost:8000")
USE_MOCK: bool = os.getenv("USE_MOCK", "true").lower() == "true"

# ─── Conversation DB (SQLiteSession) ─────────────────────────────────────────
# Each call gets its own session stored in this SQLite database.
# This gives the agent persistent memory within a call (and optionally across calls).
CONVERSATION_DB: str = os.getenv("CONVERSATION_DB", "conversation.db")
