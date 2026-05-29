import logging
from pipecat.workers.llm.llm_worker import LLMWorker
from pipecat.workers.llm.tool_decorator import tool
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.aws.tts import AWSPollyTTSService
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.aggregators.llm_context import LLMContext

import config
from prompts.system_prompt import build_system_prompt
from tools.handlers import _call_backend

logger = logging.getLogger(__name__)

class BookingAgent(LLMWorker):
    def __init__(self):
        llm = OpenAILLMService(
            api_key=config.DEEPINFRA_API_KEY,
            base_url=config.DEEPINFRA_BASE_URL,
            settings=OpenAILLMService.Settings(
                model=config.DEEPINFRA_MODEL,
            ),
        )
        tts = AWSPollyTTSService(
            aws_access_key_id=config.AWS_ACCESS_KEY_ID,
            api_key=config.AWS_SECRET_ACCESS_KEY,
            region=config.AWS_REGION,
            sample_rate=16_000,
            settings=AWSPollyTTSService.Settings(
                voice=config.POLLY_VOICE_ID, # Joanna (Female)
                engine="neural",
            ),
        )

        self._context = LLMContext()
        self._context.add_message({
            "role": "system",
            "content": build_system_prompt()
        })

        self._aggregators = LLMContextAggregatorPair(self._context)

        pipeline = Pipeline([
            self._aggregators.user(),
            llm,
            tts,
            self._aggregators.assistant(),
        ])

        super().__init__(
            "booking",
            llm=llm,
            pipeline=pipeline,
            active=True,
            bridged=() # Wrap the LLM pipeline with bus edge processors
        )

    @tool
    async def list_doctors(self, params, specialty: str = "", first_name: str = "", last_name: str = ""):
        """Search for doctors by specialty, first name, or last name. Call this as soon as the patient mentions a doctor name or specialty. Returns {doctors: [...], count: N}. If count=1, proceed with that doctor. If count>1, ask patient to narrow down. If count=0, the doctor was not found."""
        logger.info(f"[BookingAgent] list_doctors called: specialty={specialty}, first_name={first_name}, last_name={last_name}")
        result = await _call_backend("list_doctors", {
            "specialty": specialty,
            "first_name": first_name,
            "last_name": last_name,
        })
        await params.result_callback(result)

    @tool
    async def check_doctor_availability(self, params, doctor_id: str, date: str):
        """Check if a specific doctor has open slots on a given date. Returns {available: true/false}. If available=true, call get_available_slots next. If available=false, call get_available_dates to find alternatives."""
        logger.info(f"[BookingAgent] check_doctor_availability called: doctor_id={doctor_id}, date={date}")
        result = await _call_backend("check_doctor_availability", {
            "doctor_id": doctor_id,
            "date": date,
        })
        await params.result_callback(result)

    @tool
    async def get_available_dates(self, params, doctor_id: str, near_date: str):
        """Get up to 5 dates on which the doctor has available slots, nearest to near_date. Use when doctor is unavailable on patient's requested date, or when patient says 'whenever is fine'. Returns {available_dates: [YYYY-MM-DD, ...]}."""
        logger.info(f"[BookingAgent] get_available_dates called: doctor_id={doctor_id}, near_date={near_date}")
        result = await _call_backend("get_available_dates", {
            "doctor_id": doctor_id,
            "near_date": near_date,
        })
        await params.result_callback(result)

    @tool
    async def get_available_slots(self, params, doctor_id: str, date: str):
        """Get available appointment time slots for a doctor on a specific date. Call after check_doctor_availability returns available=true, or after patient selects a date from get_available_dates. Returns {slots: ['09:00 AM', '2:30 PM', ...]}. If slots list is empty, all slots are booked — go back to date selection."""
        logger.info(f"[BookingAgent] get_available_slots called: doctor_id={doctor_id}, date={date}")
        result = await _call_backend("get_available_slots", {
            "doctor_id": doctor_id,
            "date": date,
        })
        await params.result_callback(result)

    @tool
    async def confirm_booking(self, params, doctor_id: str, date: str, time_slot: str, patient_name: str, patient_phone: str):
        """Finalise and create an appointment booking. ONLY call this AFTER the patient explicitly says YES / OK / confirm. NEVER call speculatively. Returns {success: true/false, booking_reference: 'ABC12345'} on success."""
        logger.info(f"[BookingAgent] confirm_booking called for {patient_name} with Dr. {doctor_id} on {date} at {time_slot}")
        result = await _call_backend("confirm_booking", {
            "doctor_id": doctor_id,
            "date": date,
            "time_slot": time_slot,
            "patient_name": patient_name,
            "patient_phone": patient_phone,
        })
        await params.result_callback(result)
        
        # After successful booking, end the call.
        if isinstance(result, dict) and result.get("success"):
            await self.end(reason="Booking completed successfully", messages=[{
                "role": "system",
                "content": "Say goodbye warmly and thank them for booking."
            }])
