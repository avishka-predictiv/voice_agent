"""
tools/schemas.py

OpenAI-compatible function (tool) schemas for all 5 backend API tools used by
the medical appointment booking voice agent.

These schemas are passed directly to OpenAI's (or DeepInfra's) chat completions API
via the `tools` parameter, enabling the LLM to decide when and how to call each tool.

Backend endpoints these tools map to:
  list_doctors              → GET  /api/doctors
  check_doctor_availability → GET  /api/doctors/{id}/availability
  get_available_dates       → GET  /api/doctors/{id}/available-dates
  get_available_slots       → GET  /api/doctors/{id}/slots
  confirm_booking           → POST /api/bookings
"""

TOOLS: list[dict] = [
    # ─── 1. list_doctors ─────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "list_doctors",
            "description": (
                "Search for doctors in the clinic database. "
                "Call this whenever the patient mentions a doctor's name, last name, first name, "
                "or a medical specialty. At least one parameter should be provided. "
                "Returns a list of matching doctors with their IDs, full names, and specialties. "
                "If multiple doctors are returned, present them to the patient to narrow down. "
                "If exactly one is returned, proceed with that doctor. "
                "If zero are returned, ask the patient to clarify."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "specialty": {
                        "type": "string",
                        "description": (
                            "Medical specialty to search for. "
                            "Examples: 'Cardiology', 'General Practice', 'Pediatrics', "
                            "'Neurology', 'Orthopedics', 'Dermatology'. Optional."
                        ),
                    },
                    "first_name": {
                        "type": "string",
                        "description": "Doctor's first (given) name. Optional.",
                    },
                    "last_name": {
                        "type": "string",
                        "description": "Doctor's last (family) name / surname. Optional.",
                    },
                },
                "required": [],
            },
        },
    },

    # ─── 2. check_doctor_availability ────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "check_doctor_availability",
            "description": (
                "Check whether a specific doctor has any available appointment slots "
                "on a given date. Call this immediately after the patient gives a preferred date. "
                "Returns {available: true} if the doctor is free that day, {available: false} otherwise. "
                "If available, immediately call get_available_slots next to retrieve the time slots. "
                "If not available, transition to the DATE_LIST state and call get_available_dates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {
                        "type": "string",
                        "description": (
                            "The unique identifier of the doctor, as returned by list_doctors."
                        ),
                    },
                    "date": {
                        "type": "string",
                        "description": (
                            "The date to check availability for, in ISO 8601 format (YYYY-MM-DD). "
                            "Example: '2026-06-04'."
                        ),
                    },
                },
                "required": ["doctor_id", "date"],
            },
        },
    },

    # ─── 3. get_available_dates ───────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_available_dates",
            "description": (
                "Retrieve a list of dates on which a specific doctor has available appointment slots, "
                "finding dates as close as possible to the patient's originally requested date. "
                "Call this when: (a) the doctor is not available on the patient's requested date, "
                "or (b) the patient asks for suggestions ('whenever is good', 'next week', 'anytime'). "
                "Returns up to 5 available dates nearest to near_date. "
                "If the patient asks for more options, call again with a further near_date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {
                        "type": "string",
                        "description": "The unique identifier of the doctor.",
                    },
                    "near_date": {
                        "type": "string",
                        "description": (
                            "Reference date in ISO 8601 format (YYYY-MM-DD). "
                            "The backend returns available dates closest to this date. "
                            "Use the patient's originally requested date, or today's date "
                            "if the patient gave no preference."
                        ),
                    },
                },
                "required": ["doctor_id", "near_date"],
            },
        },
    },

    # ─── 4. get_available_slots ───────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_available_slots",
            "description": (
                "Retrieve the list of available time slots for a doctor on a specific date. "
                "Call this after check_doctor_availability returns {available: true}, "
                "or after the patient selects a date from get_available_dates results. "
                "Returns a list of time strings such as '09:00 AM', '2:30 PM'. "
                "If the returned list is empty, all slots on that day are fully booked — "
                "go back to DATE_SELECTION."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {
                        "type": "string",
                        "description": "The unique identifier of the doctor.",
                    },
                    "date": {
                        "type": "string",
                        "description": (
                            "The appointment date in ISO 8601 format (YYYY-MM-DD)."
                        ),
                    },
                },
                "required": ["doctor_id", "date"],
            },
        },
    },

    # ─── 5. confirm_booking ───────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "confirm_booking",
            "description": (
                "Finalise and create an appointment booking in the clinic's system. "
                "ONLY call this tool after the patient has explicitly confirmed all details "
                "by saying 'yes', 'ok', 'go ahead', 'please', or equivalent. "
                "NEVER call this speculatively or before patient confirmation. "
                "Returns {success: true, booking_reference: '...', message: '...'} on success, "
                "or {success: false, message: '...'} if the booking could not be made "
                "(e.g., slot was taken by another patient in the meantime)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_id": {
                        "type": "string",
                        "description": "The unique identifier of the doctor.",
                    },
                    "date": {
                        "type": "string",
                        "description": "Appointment date in ISO 8601 format (YYYY-MM-DD).",
                    },
                    "time_slot": {
                        "type": "string",
                        "description": (
                            "The selected time slot exactly as returned by get_available_slots. "
                            "Example: '10:00 AM', '2:30 PM'."
                        ),
                    },
                    "patient_name": {
                        "type": "string",
                        "description": "Patient's full name (first and last name).",
                    },
                    "patient_phone": {
                        "type": "string",
                        "description": "Patient's mobile phone number (digits only).",
                    },
                },
                "required": [
                    "doctor_id",
                    "date",
                    "time_slot",
                    "patient_name",
                    "patient_phone",
                ],
            },
        },
    },
]
