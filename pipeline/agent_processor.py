"""
pipeline/agent_processor.py

The bridge between Pipecat's audio pipeline and the OpenAI Agents SDK.

WHY THIS EXISTS:
  Pipecat manages the real-time audio flow (STT → [LLM] → TTS).
  The Agents SDK manages the reasoning loop (Agent + tools + session + guardrails).
  This processor sits in place of Pipecat's OpenAILLMService and bridges the two.

HOW IT WORKS:
  1. Receives a TranscriptionFrame from AWS Transcribe (patient's spoken words as text)
  2. Calls Runner.run(booking_agent, input=text, session=SQLiteSession) asynchronously
  3. The Agent reasons, calls @function_tool functions, and produces a text response
  4. Emits the response as a TTSSpeakFrame → AWS Polly TTS picks it up → spoken aloud
  5. Handles InputGuardrailTripwireTriggered → asks patient to repeat themselves

SESSION MEMORY:
  Each phone call gets a unique session_id. The SQLiteSession stores the full
  conversation history in conversation.db, so the Agent has perfect memory of
  every turn within the call.

TRACING:
  Every Runner.run() call is automatically traced if set_tracing_export_api_key()
  was called in config.py. View traces at: https://platform.openai.com/traces
"""

import asyncio
import logging
import uuid

from agents import Runner, InputGuardrailTripwireTriggered, trace
from agents.memory.sqlite_session import SQLiteSession

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

import config
from agent.booking_agent import booking_agent

logger = logging.getLogger(__name__)


class AgentSDKProcessor(FrameProcessor):
    """
    Pipecat FrameProcessor that replaces OpenAILLMService.

    Receives TranscriptionFrame → runs Agents SDK Runner → emits TTSSpeakFrame.

    This is the key integration point. Everything else in the pipeline
    (AWS Transcribe STT, AWS Polly TTS, VAD, transport) stays the same.
    """

    def __init__(self, *, session_id: str | None = None, **kwargs):
        super().__init__(**kwargs)

        # Unique session ID per call — used as the SQLiteSession user identifier
        self._session_id = session_id or f"call_{uuid.uuid4().hex[:8]}"

        # SQLiteSession: persists conversation history within (and optionally across) calls
        # Mirrors: session = SQLiteSession("user_1", "conversation.db") from your main.py
        self._session = SQLiteSession(
            session_id=self._session_id,
            db_path=config.CONVERSATION_DB,
        )

        # Guard: prevent sending new input while the agent is still processing
        self._processing = False

        # Trace name for OpenAI tracing dashboard
        self._trace_name = f"MedicalBookingCall_{self._session_id}"

        logger.info(f"[AgentProcessor] Session ID: {self._session_id}")

    # ─── Pipecat frame processing ─────────────────────────────────────────────

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            # Pipeline started — greet the patient immediately
            await self.push_frame(frame, direction)
            await self._greet()

        elif isinstance(frame, TranscriptionFrame):
            # Patient finished speaking — process their input
            await self._handle_transcription(frame.text)

        elif isinstance(frame, (UserStartedSpeakingFrame, UserStoppedSpeakingFrame)):
            # Pass VAD frames through (used for barge-in detection by transport)
            await self.push_frame(frame, direction)

        elif isinstance(frame, (EndFrame, CancelFrame)):
            logger.info(f"[AgentProcessor] Call ending — session {self._session_id}")
            await self.push_frame(frame, direction)

        else:
            # Pass all other frames through unchanged
            await self.push_frame(frame, direction)

    # ─── Greeting ─────────────────────────────────────────────────────────────

    async def _greet(self) -> None:
        """Send the opening greeting to the TTS service when the call starts."""
        greeting = (
            "Welcome to the clinic. "
            "Which doctor or specialty would you like to book an appointment with today?"
        )
        await self._speak(greeting)

    # ─── Main agent call ──────────────────────────────────────────────────────

    async def _handle_transcription(self, text: str) -> None:
        """
        Core method: takes transcribed patient speech, runs the Agents SDK,
        and speaks the response.

        Mirrors the pattern in your learning project's main.py:
            res = Runner.run_sync(starting_agent=engliish_agent, input=prompt, session=session)
            print(res.final_output)
        """
        if self._processing:
            logger.warning("[AgentProcessor] Still processing previous input — skipping")
            return

        text = text.strip()
        if not text:
            return

        logger.info(f"[AgentProcessor] Patient said: {text!r}")
        self._processing = True

        try:
            # Wrap the full turn in a trace so it appears in OpenAI's tracing dashboard
            # Mirrors: with trace("Avi test trace"): in your main.py
            with trace(self._trace_name):
                result = await Runner.run(
                    starting_agent=booking_agent,
                    input=text,
                    session=self._session,
                )

            response_text: str = result.final_output
            logger.info(f"[AgentProcessor] Agent response: {response_text!r}")
            await self._speak(response_text)

        except InputGuardrailTripwireTriggered:
            # Guardrail rejected the input (garbled / inaudible transcription)
            # Ask the patient to repeat themselves
            logger.info("[AgentProcessor] Guardrail triggered — asking to repeat")
            await self._speak(
                "I am sorry, I did not quite catch that. Could you please repeat that for me?"
            )

        except Exception as exc:
            logger.error(f"[AgentProcessor] Unexpected error: {exc}", exc_info=True)
            await self._speak(
                "I am sorry, something went wrong on my end. Let me start over. "
                "Which doctor or specialty would you like to book with today?"
            )

        finally:
            self._processing = False

    # ─── TTS helper ───────────────────────────────────────────────────────────

    async def _speak(self, text: str) -> None:
        """
        Push a TTSSpeakFrame downstream so AWS Polly speaks the given text.
        This is how the AgentSDKProcessor feeds text into the TTS stage of the pipeline.
        """
        await self.push_frame(TTSSpeakFrame(text=text))
