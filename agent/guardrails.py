"""
agent/guardrails.py

Input guardrail for the voice booking agent.

Mirrors the pattern in your learning project's guardrail_function/guarrail_input_function.py:

    @input_guardrail
    async def guardrail_input_function(ctx, agent, input):
        results = await Runner.run(guardrails_hotel_agent, input=input, context=ctx.context)
        return GuardrailFunctionOutput(
            output_info=results.final_output,
            tripwire_triggered=not results.final_output.is_hotel_hilton_quary
        )

In the voice agent context, the guardrail catches:
  - Completely inaudible / garbled transcriptions (e.g. "uh um bluh bluh")
  - Single-character or empty transcriptions from AWS Transcribe noise
  - Fully off-topic input that cannot be routed (handled gracefully by the agent itself,
    but the guardrail provides a fast early-exit before spending LLM tokens)

When tripwire_triggered=True, the Agents SDK raises InputGuardrailTripwireTriggered.
The AgentSDKProcessor catches this and asks the patient to repeat themselves.
"""

import logging
from agents import (
    Agent,
    GuardrailFunctionOutput,
    RunContextWrapper,
    Runner,
    input_guardrail,
)
from schemas.booking_schemas import VoiceInputCheck
from config import deepinfra_model

logger = logging.getLogger(__name__)

# ─── Guardrail checker agent ──────────────────────────────────────────────────
# A lightweight agent whose ONLY job is to classify voice input quality.
# Uses the same deepinfra_model (DeepSeek-V3) — fast because the prompt is tiny.
# output_type=VoiceInputCheck forces structured JSON output.

_voice_check_agent = Agent(
    name="VoiceInputChecker",
    model=deepinfra_model,
    output_type=VoiceInputCheck,
    instructions="""
You are a voice input quality checker for a medical clinic appointment booking phone line.

Evaluate the transcribed patient input and determine:
1. is_coherent: Is this a real, understandable sentence or phrase?
   - False if the input is empty, just sounds ("um", "uh", "hmm", "..."), 
     random characters, or completely garbled text from a bad transcription.
   - True if the input contains actual words that form a meaningful thought.

2. is_booking_related: Is this related to booking a medical appointment?
   - True if it mentions a doctor, specialty, date, time, name, phone, or 
     words like "book", "appointment", "available", "cancel", "yes", "no", "confirm".
   - True also for responses to agent questions (e.g., "Monday", "10 AM", "John Smith").
   - False ONLY if it is clearly and completely off-topic (e.g., asking about the weather).

3. reason: A brief one-sentence explanation.

Be LENIENT — err on the side of is_coherent=True. Only reject truly meaningless input.
""",
)


# ─── Guardrail function ───────────────────────────────────────────────────────

def _extract_latest_user_text(input) -> str:
    """
    Extract the latest user message text from the guardrail input.

    When SQLiteSession is active, the Agents SDK prepends the full conversation
    history to the input, passing a list of message dicts instead of a plain string.
    This helper handles both cases.

    Formats seen:
      - str                          → direct speech text (no session history)
      - list[dict]                   → [{role, content}, ...] with history prepended
      - content as str               → plain text
      - content as list[dict]        → [{type: 'text', text: '...'}, ...]  (content blocks)
    """
    if isinstance(input, str):
        return input

    if isinstance(input, list):
        # Walk the list in reverse to find the most recent user message
        for item in reversed(input):
            if not isinstance(item, dict):
                continue
            if item.get("role") != "user":
                continue
            content = item.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                # Content-blocks format: [{type: 'input_text', text: '...'}, ...]
                parts = []
                for block in content:
                    if isinstance(block, dict):
                        text = block.get("text") or block.get("input_text") or ""
                        if text:
                            parts.append(text)
                return " ".join(parts)

    # Fallback: coerce to string
    return str(input)


@input_guardrail
async def voice_input_guardrail(
    ctx: RunContextWrapper,
    agent,
    input,  # str when no history, list[dict] when SQLiteSession prepends history
) -> GuardrailFunctionOutput:
    """
    Validates that the transcribed voice input is coherent before the booking
    agent processes it. Rejects garbled/inaudible transcriptions early.

    NOTE: When SQLiteSession is active the Agents SDK passes the full message
    history as a list. We extract only the latest user turn before checking.
    """
    # Extract just the latest spoken text regardless of input format
    cleaned = _extract_latest_user_text(input).strip()

    if len(cleaned) < 2:
        logger.info(f"[Guardrail] Fast-reject: input too short ({cleaned!r})")
        return GuardrailFunctionOutput(
            output_info=VoiceInputCheck(
                is_coherent=False,
                is_booking_related=False,
                reason="Input is empty or too short to be valid speech.",
            ),
            tripwire_triggered=True,
        )

    # Run the lightweight checker agent
    result = await Runner.run(
        _voice_check_agent,
        input=f"Transcribed voice input: {cleaned!r}",
        context=ctx.context,
    )
    check: VoiceInputCheck = result.final_output

    tripwire = not check.is_coherent
    logger.info(
        f"[Guardrail] coherent={check.is_coherent}, booking_related={check.is_booking_related} | {check.reason}"
    )

    return GuardrailFunctionOutput(
        output_info=check,
        tripwire_triggered=tripwire,
    )
