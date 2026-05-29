"""
tools/handlers.py

Pipecat-native tool handler functions for the medical appointment booking agent.

Each function is registered with OpenAILLMService via:
    llm.register_function("tool_name", handler_function)

The signature every handler MUST follow:
    async def handler(params: FunctionCallParams) -> None
        - params.arguments  : dict of LLM-provided arguments
        - params.result_callback(json_string) : call this to return the result

The result string is fed back to the LLM as the tool output — it continues
generating the response with that data immediately (true streaming, no blocking).

Two execution modes (controlled by USE_MOCK in .env):
  USE_MOCK=true  → returns hardcoded realistic data (no backend needed)
  USE_MOCK=false → makes async HTTP calls to your real backend API

Backend endpoints to implement:
  GET  /api/doctors                      → list_doctors
  GET  /api/doctors/{id}/availability    → check_doctor_availability
  GET  /api/doctors/{id}/available-dates → get_available_dates
  GET  /api/doctors/{id}/slots           → get_available_slots
  POST /api/bookings                     → confirm_booking
"""

import json
import random
import string
import logging
from datetime import datetime, timedelta

import httpx
from pipecat.services.llm_service import FunctionCallParams

import config

logger = logging.getLogger(__name__)


# ─── MOCK DATA ────────────────────────────────────────────────────────────────

_MOCK_DOCTORS = [
    {"id": "D001", "first_name": "Sarah",   "last_name": "Johnson",  "specialty": "Cardiology"},
    {"id": "D002", "first_name": "Michael", "last_name": "Chen",     "specialty": "Cardiology"},
    {"id": "D003", "first_name": "Emily",   "last_name": "Patel",    "specialty": "General Practice"},
    {"id": "D004", "first_name": "James",   "last_name": "Wilson",   "specialty": "Pediatrics"},
    {"id": "D005", "first_name": "Lisa",    "last_name": "Thompson", "specialty": "Neurology"},
    {"id": "D006", "first_name": "Robert",  "last_name": "Martinez", "specialty": "Orthopedics"},
    {"id": "D007", "first_name": "Anna",    "last_name": "Brooks",   "specialty": "Dermatology"},
]

_BLOCKED_WEEKDAY = {
    "D001": 1, "D002": 3, "D003": 4,
    "D004": 0, "D005": 2, "D006": 1, "D007": 3,
}

_MOCK_SLOTS = {
    "D001": ["09:00 AM", "11:00 AM", "02:30 PM"],
    "D002": ["10:00 AM", "01:00 PM", "04:00 PM"],
    "D003": ["08:30 AM", "10:30 AM", "12:00 PM", "03:00 PM"],
    "D004": ["09:30 AM", "11:30 AM", "02:00 PM"],
    "D005": ["10:00 AM", "01:30 PM", "03:30 PM"],
    "D006": ["08:00 AM", "11:00 AM", "03:00 PM"],
    "D007": ["09:00 AM", "12:30 PM", "04:30 PM"],
}


def _mock_available_dates(doctor_id: str, near_date: str) -> list[str]:
    try:
        base = datetime.strptime(near_date, "%Y-%m-%d").date()
    except ValueError:
        base = datetime.now().date()
    blocked = _BLOCKED_WEEKDAY.get(doctor_id, -1)
    dates, candidate = [], base + timedelta(days=1)
    while len(dates) < 5:
        if candidate.weekday() < 5 and candidate.weekday() != blocked:
            dates.append(candidate.strftime("%Y-%m-%d"))
        candidate += timedelta(days=1)
    return dates


# ─── INTERNAL ROUTER ──────────────────────────────────────────────────────────

async def _call_backend(tool_name: str, args: dict) -> str:
    """Route to mock or real backend. Returns a JSON string."""
    if config.USE_MOCK:
        return _mock(tool_name, args)
    return await _real(tool_name, args)


def _mock(tool_name: str, args: dict) -> str:
    if tool_name == "list_doctors":
        results = list(_MOCK_DOCTORS)
        if args.get("specialty"):
            results = [d for d in results if args["specialty"].lower() in d["specialty"].lower()]
        if args.get("first_name"):
            results = [d for d in results if args["first_name"].lower() in d["first_name"].lower()]
        if args.get("last_name"):
            results = [d for d in results if args["last_name"].lower() in d["last_name"].lower()]
        return json.dumps({"doctors": results, "count": len(results)})

    if tool_name == "check_doctor_availability":
        did, date_str = args["doctor_id"], args["date"]
        try:
            d = datetime.strptime(date_str, "%Y-%m-%d")
            available = d.weekday() < 5 and d.weekday() != _BLOCKED_WEEKDAY.get(did, -1)
        except ValueError:
            available = False
        return json.dumps({"doctor_id": did, "date": date_str, "available": available})

    if tool_name == "get_available_dates":
        did = args["doctor_id"]
        near = args.get("near_date", datetime.now().strftime("%Y-%m-%d"))
        return json.dumps({
            "doctor_id": did,
            "near_date": near,
            "available_dates": _mock_available_dates(did, near),
        })

    if tool_name == "get_available_slots":
        did, date_str = args["doctor_id"], args["date"]
        return json.dumps({
            "doctor_id": did,
            "date": date_str,
            "slots": _MOCK_SLOTS.get(did, ["10:00 AM", "02:00 PM"]),
        })

    if tool_name == "confirm_booking":
        ref = "".join(random.choices(string.ascii_uppercase + string.digits, k=8))
        return json.dumps({
            "success": True,
            "booking_reference": ref,
            **args,
            "message": f"Appointment confirmed. Reference: {ref}.",
        })

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


async def _real(tool_name: str, args: dict) -> str:
    base = config.BACKEND_BASE_URL.rstrip("/")
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            if tool_name == "list_doctors":
                r = await client.get(f"{base}/api/doctors",
                                     params={k: v for k, v in args.items() if v})
            elif tool_name == "check_doctor_availability":
                r = await client.get(
                    f"{base}/api/doctors/{args['doctor_id']}/availability",
                    params={"date": args["date"]})
            elif tool_name == "get_available_dates":
                r = await client.get(
                    f"{base}/api/doctors/{args['doctor_id']}/available-dates",
                    params={"near_date": args.get("near_date")})
            elif tool_name == "get_available_slots":
                r = await client.get(
                    f"{base}/api/doctors/{args['doctor_id']}/slots",
                    params={"date": args["date"]})
            elif tool_name == "confirm_booking":
                r = await client.post(f"{base}/api/bookings", json=args)
            else:
                return json.dumps({"error": f"Unknown tool: {tool_name}"})
            r.raise_for_status()
            return r.text
        except httpx.HTTPStatusError as e:
            return json.dumps({"error": f"HTTP {e.response.status_code}", "detail": e.response.text})
        except httpx.RequestError as e:
            return json.dumps({"error": "Backend unreachable", "detail": str(e)})


# ─── PIPECAT TOOL HANDLERS ────────────────────────────────────────────────────
# Each handler follows the Pipecat native function-calling signature:
#   async def handler(params: FunctionCallParams) -> None
#
# params.arguments  = dict of LLM-supplied arguments
# params.result_callback(json_str) = send result back to LLM (pipeline continues streaming)
#
# These are registered in pipeline_config.py via:
#   llm.register_function("list_doctors", list_doctors_handler)
# The JSON schema (shown to the LLM) is built from the LLMContext.tools list.

async def list_doctors_handler(params: FunctionCallParams) -> None:
    args = params.arguments
    logger.info(f"[Tool] list_doctors({args})")
    result = await _call_backend("list_doctors", {
        "specialty":  args.get("specialty", ""),
        "first_name": args.get("first_name", ""),
        "last_name":  args.get("last_name", ""),
    })
    await params.result_callback(result)


async def check_doctor_availability_handler(params: FunctionCallParams) -> None:
    args = params.arguments
    logger.info(f"[Tool] check_doctor_availability({args})")
    result = await _call_backend("check_doctor_availability", {
        "doctor_id": args["doctor_id"],
        "date":      args["date"],
    })
    await params.result_callback(result)


async def get_available_dates_handler(params: FunctionCallParams) -> None:
    args = params.arguments
    logger.info(f"[Tool] get_available_dates({args})")
    result = await _call_backend("get_available_dates", {
        "doctor_id": args["doctor_id"],
        "near_date": args.get("near_date", datetime.now().strftime("%Y-%m-%d")),
    })
    await params.result_callback(result)


async def get_available_slots_handler(params: FunctionCallParams) -> None:
    args = params.arguments
    logger.info(f"[Tool] get_available_slots({args})")
    result = await _call_backend("get_available_slots", {
        "doctor_id": args["doctor_id"],
        "date":      args["date"],
    })
    await params.result_callback(result)


async def confirm_booking_handler(params: FunctionCallParams) -> None:
    args = params.arguments
    logger.info(f"[Tool] confirm_booking({args})")
    result = await _call_backend("confirm_booking", {
        "doctor_id":    args["doctor_id"],
        "date":         args["date"],
        "time_slot":    args["time_slot"],
        "patient_name": args["patient_name"],
        "patient_phone":args["patient_phone"],
    })
    await params.result_callback(result)
