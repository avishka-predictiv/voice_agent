"""
tools/handlers.py

Backend tool functions decorated with @function_tool from the Agents SDK.

Pattern mirrors your learning project's tools/math_tool.py:
    @function_tool
    def add(n1: int, n2: int) -> str: ...

The @function_tool decorator automatically:
  - Generates the OpenAI JSON schema from Python type hints
  - Uses the docstring as the tool description for the LLM
  - Registers the function for the Agent to call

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
from agents import function_tool, RunContextWrapper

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
    """Route to mock or real backend and return a JSON string."""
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


# ─── AGENT SDK TOOLS (@function_tool) ─────────────────────────────────────────
# Each function is decorated with @function_tool (from the Agents SDK).
# The SDK auto-generates the JSON schema from type hints and uses the
# docstring as the description sent to the LLM — same pattern as your
# learning project's tools/math_tool.py (@function_tool on add, multiply, etc.)
#
# RunContextWrapper is the first param (ctx) — gives session/context access.
# It is NOT included in the LLM-facing schema.

@function_tool
async def list_doctors(
    ctx: RunContextWrapper,
    specialty: str = "",
    first_name: str = "",
    last_name: str = "",
) -> str:
    """
    Search for doctors in the clinic database by specialty, first name, or last name.
    Call this as soon as the patient mentions a doctor name or medical specialty.
    Returns a JSON object with a 'doctors' list and 'count'.
    Each doctor has: id, first_name, last_name, specialty.
    If count is 1, proceed with that doctor. If count > 1, ask patient to narrow down.
    If count is 0, the doctor was not found — ask the patient to try again.
    """
    logger.info(f"[Tool] list_doctors(specialty={specialty!r}, first_name={first_name!r}, last_name={last_name!r})")
    return await _call_backend("list_doctors", {
        "specialty": specialty,
        "first_name": first_name,
        "last_name": last_name,
    })


@function_tool
async def check_doctor_availability(
    ctx: RunContextWrapper,
    doctor_id: str,
    date: str,
) -> str:
    """
    Check if a specific doctor has open appointment slots on a given date.
    'date' must be in ISO 8601 format: YYYY-MM-DD (example: 2026-06-04).
    Returns JSON with 'available': true or false.
    If available=true, immediately call get_available_slots next.
    If available=false, call get_available_dates to find nearby alternatives.
    """
    logger.info(f"[Tool] check_doctor_availability(doctor_id={doctor_id!r}, date={date!r})")
    return await _call_backend("check_doctor_availability", {
        "doctor_id": doctor_id,
        "date": date,
    })


@function_tool
async def get_available_dates(
    ctx: RunContextWrapper,
    doctor_id: str,
    near_date: str,
) -> str:
    """
    Get a list of up to 5 dates on which the doctor has available slots,
    nearest to the given near_date. Use this when the doctor is unavailable
    on the patient's requested date, or when the patient says 'whenever is fine'.
    'near_date' must be in ISO 8601 format: YYYY-MM-DD.
    Returns JSON with 'available_dates': list of YYYY-MM-DD strings.
    Present these dates to the patient in natural spoken language.
    """
    logger.info(f"[Tool] get_available_dates(doctor_id={doctor_id!r}, near_date={near_date!r})")
    return await _call_backend("get_available_dates", {
        "doctor_id": doctor_id,
        "near_date": near_date,
    })


@function_tool
async def get_available_slots(
    ctx: RunContextWrapper,
    doctor_id: str,
    date: str,
) -> str:
    """
    Get the list of available appointment time slots for a doctor on a specific date.
    Call this after check_doctor_availability returns available=true,
    or after the patient selects a date from get_available_dates results.
    'date' must be in ISO 8601 format: YYYY-MM-DD.
    Returns JSON with 'slots': list of time strings like '09:00 AM', '2:30 PM'.
    If the slots list is empty, all slots are fully booked — go back to date selection.
    """
    logger.info(f"[Tool] get_available_slots(doctor_id={doctor_id!r}, date={date!r})")
    return await _call_backend("get_available_slots", {
        "doctor_id": doctor_id,
        "date": date,
    })


@function_tool
async def confirm_booking(
    ctx: RunContextWrapper,
    doctor_id: str,
    date: str,
    time_slot: str,
    patient_name: str,
    patient_phone: str,
) -> str:
    """
    Finalise and create an appointment booking in the clinic system.
    ONLY call this after the patient has explicitly said YES, OK, or confirmed.
    NEVER call this speculatively or before patient confirmation.
    'date' must be YYYY-MM-DD. 'time_slot' must match exactly what get_available_slots returned.
    Returns JSON with 'success': true/false and 'booking_reference' on success.
    Only tell the patient the appointment is confirmed after success=true is returned.
    """
    logger.info(f"[Tool] confirm_booking(doctor_id={doctor_id!r}, date={date!r}, slot={time_slot!r}, patient={patient_name!r})")
    return await _call_backend("confirm_booking", {
        "doctor_id": doctor_id,
        "date": date,
        "time_slot": time_slot,
        "patient_name": patient_name,
        "patient_phone": patient_phone,
    })


# ─── EXPORT ───────────────────────────────────────────────────────────────────
# Collect all @function_tool decorated functions for easy import into the agent.
# Used in: agent/booking_agent.py → Agent(tools=BOOKING_TOOLS)

BOOKING_TOOLS = [
    list_doctors,
    check_doctor_availability,
    get_available_dates,
    get_available_slots,
    confirm_booking,
]
