"""
agent/booking_agent.py

The core booking Agent definition.

The booking_agent is the "brain" of the voice pipeline:
  - model         : DeepSeek-V3 via DeepInfra (OpenAI-compatible)
  - instructions  : The full 11-state machine system prompt
  - tools         : 5 @function_tool functions (list_doctors, confirm_booking, etc.)
  - input_guardrails: Rejects garbled/inaudible voice input
"""

from agents import Agent
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX

from config import deepinfra_model
from prompts.system_prompt import build_system_prompt
from tools.handlers import BOOKING_TOOLS
from agent.guardrails import voice_input_guardrail

# ─── The Medical Appointment Booking Agent ────────────────────────────────────

booking_agent = Agent(
    name="MedicalAppointmentAgent",

    # The system prompt encodes the full 11-state booking state machine.
    # RECOMMENDED_PROMPT_PREFIX adds Agents SDK handoff awareness boilerplate.
    instructions=f"{RECOMMENDED_PROMPT_PREFIX}\n\n{build_system_prompt()}",

    # DeepSeek-V3 via DeepInfra — same model object as your learning project's gemini_model
    model=deepinfra_model,

    # All 5 booking tools, each decorated with @function_tool
    tools=BOOKING_TOOLS,

    # Guardrail: rejects garbled/inaudible transcriptions before processing
    # input_guardrails=[voice_input_guardrail],

    # Human-readable description (useful if this agent is added as a handoff target)
    handoff_description=(
        "A professional medical clinic receptionist that guides patients through "
        "booking appointments step-by-step: doctor selection, date, time slot, "
        "contact details, and confirmation."
    ),
)
