"""
schemas/booking_schemas.py

Pydantic models for structured tool outputs and guardrail decisions.
Mirrors the pattern in your learning project's schemas/output_schema.py.

Using Pydantic BaseModel gives:
  - Automatic validation of backend API responses
  - Type-safe data passing between tools and the Agent
  - Clear structured output for the Agents SDK output_type= parameter
"""

from pydantic import BaseModel, Field
from typing import Optional


# ─── Doctor ───────────────────────────────────────────────────────────────────

class Doctor(BaseModel):
    id: str = Field(description="Unique doctor identifier")
    first_name: str
    last_name: str
    specialty: str

    @property
    def full_name(self) -> str:
        return f"Doctor {self.first_name} {self.last_name}"


class DoctorListResult(BaseModel):
    doctors: list[Doctor]
    count: int


# ─── Availability ─────────────────────────────────────────────────────────────

class AvailabilityResult(BaseModel):
    doctor_id: str
    date: str
    available: bool


class AvailableDatesResult(BaseModel):
    doctor_id: str
    near_date: str
    available_dates: list[str]


class AvailableSlotsResult(BaseModel):
    doctor_id: str
    date: str
    slots: list[str]


# ─── Booking ──────────────────────────────────────────────────────────────────

class BookingResult(BaseModel):
    success: bool
    booking_reference: Optional[str] = None
    doctor_id: Optional[str] = None
    date: Optional[str] = None
    time_slot: Optional[str] = None
    patient_name: Optional[str] = None
    patient_phone: Optional[str] = None
    message: str


# ─── Guardrail Schemas ────────────────────────────────────────────────────────

class VoiceInputCheck(BaseModel):
    """
    Output schema for the voice input guardrail agent.
    Determines if the transcribed speech is coherent enough to process.
    """
    is_coherent: bool = Field(
        description="True if the input is a valid, understandable request in the booking context."
    )
    is_booking_related: bool = Field(
        description="True if the input is related to medical appointment booking."
    )
    reason: str = Field(
        description="Brief explanation of the decision."
    )
