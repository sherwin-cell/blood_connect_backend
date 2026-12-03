"""Appointment slots and bookings: the rules, without Firestore access.

appointment_slots/{slotId} (PRC creates them in the admin portal):
    date "YYYY-MM-DD", startTime "HH:mm", endTime "HH:mm" (Philippine time),
    capacity, booked, location, status open | closed | cancelled,
    cancelReason?

donors/{uid}.appointment (one current appointment per donor):
    type scheduled | walk_in, slotId?, date, startTime?, endTime?, time
    (display), location, status requested | scheduled | declined |
    cancelled | completed | no_show, requestedAt?, decidedAt?, decidedBy?,
    reason?, cancelledBy?, reminderSentFor?
donors/{uid}.appointmentStatus mirrors appointment.status (older screens
and the notification worker read it).

A booking starts as "requested" and holds a place; PRC approves it
(scheduled) or declines it (the place is freed). Official Workflow §3.3:
walk-in or a scheduled appointment through the app; neither is mandatory.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone
from typing import Optional

PH_TZ = timezone(timedelta(hours=8))

REQUESTED = "requested"
SCHEDULED = "scheduled"
DECLINED = "declined"
CANCELLED = "cancelled"
COMPLETED = "completed"
NO_SHOW = "no_show"
# A booking that still holds a place and blocks booking another.
ACTIVE_BOOKING = (REQUESTED, SCHEDULED)

SLOT_OPEN = "open"

# PRC's default opening days (owner decision 2026-12-02): Monday-Friday,
# 8:00 AM - 3:00 PM, 5 places for app bookings and 5 separate places for
# walk-ins, so neither queue takes the other's places. The backend keeps the
# next WEEKS_AHEAD weeks open; PRC cancels a day (holiday, emergency) with a
# reason, changes a day's limits, or opens an extra day.
DEFAULT_WEEKDAYS = (0, 1, 2, 3, 4)  # Python weekday(): Monday = 0
DEFAULT_START = "08:00"
DEFAULT_END = "15:00"
DEFAULT_BOOKING_PLACES = 5
DEFAULT_WALK_IN_PLACES = 5
DEFAULT_LOCATION = "PRC Sorsogon Chapter blood bank"
WEEKS_AHEAD = 4
# Earliest bookable day: the day after tomorrow, so PRC has a day to confirm
# and the day-before reminder can go out. Walk-ins can come any open day.
MIN_DAYS_AHEAD = 2

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def norm(value) -> str:
    return str(value or "").strip().lower()


def slot_start(slot: dict) -> Optional[datetime]:
    """The slot's start as an aware datetime (Philippine time), or None."""
    day, start = str(slot.get("date") or ""), str(slot.get("startTime") or "")
    if not _DATE.match(day) or not _TIME.match(start):
        return None
    try:
        return datetime.strptime(f"{day} {start}", "%Y-%m-%d %H:%M").replace(tzinfo=PH_TZ)
    except ValueError:
        return None


def time_label(start: str, end: str) -> str:
    """"8:00 AM - 9:00 AM" from "08:00" and "09:00"."""
    def one(value: str) -> str:
        try:
            return datetime.strptime(value, "%H:%M").strftime("%I:%M %p").lstrip("0")
        except ValueError:
            return value
    return f"{one(start)} - {one(end)}" if end else one(start)


def places_left(slot: dict) -> int:
    capacity = slot.get("capacity") if isinstance(slot.get("capacity"), int) else 0
    booked = slot.get("booked") if isinstance(slot.get("booked"), int) else 0
    return max(0, capacity - booked)


def application_status(donor: dict) -> str:
    return norm(donor.get("applicationStatus") or donor.get("donorStatus") or donor.get("status"))


def _paused(donor: dict, now: datetime) -> bool:
    pause = donor.get("donorPause")
    if not isinstance(pause, dict) or pause.get("paused") is not True:
        return False
    until = pause.get("until")
    return until is None or (hasattr(until, "astimezone") and until > now)


def active_booking(donor: dict, today: date) -> Optional[dict]:
    """The donor's booking that still holds a place (today or later)."""
    appointment = donor.get("appointment")
    if not isinstance(appointment, dict) or norm(appointment.get("status")) not in ACTIVE_BOOKING:
        return None
    day = str(appointment.get("date") or "")
    if _DATE.match(day) and day < today.isoformat():
        return None  # the date passed; PRC records the outcome
    return appointment


def visit_request_problem(donor: Optional[dict], now: datetime) -> Optional[str]:
    """Why this donor cannot ask PRC for a visit now, or None.

    Owner decision 2026-12-02: the donor books a visit without choosing a
    day. PRC confirms it, and the visit day is the next day PRC is open
    (with a booking place) after the confirmation, set in the admin portal.
    """
    problem = _donor_problem(donor, now)
    if problem:
        return problem
    today = now.astimezone(PH_TZ).date()
    next_date = str(donor.get("nextEligibleDonationDate") or "")
    tomorrow = (today + timedelta(days=1)).isoformat()
    if _DATE.match(next_date) and next_date > tomorrow:
        return f"You can donate again from {next_date}. Book a visit from the day before."
    return None


def visit_request() -> dict:
    """donors/{uid}.appointment for a new visit request (no day yet)."""
    return {"type": "scheduled", "location": DEFAULT_LOCATION, "status": REQUESTED}


def _donor_problem(donor: Optional[dict], now: datetime) -> Optional[str]:
    if donor is None:
        return "You have no donor application."
    if application_status(donor) != "approved":
        return "Your donor application must be approved by PRC before you book an appointment."
    if norm(donor.get("donorActivationStatus")) == "withdrawn":
        return "You are no longer an active donor."
    if _paused(donor, now):
        return "You paused donating. Resume donating first."
    withdrawal = donor.get("withdrawalRequest")
    if isinstance(withdrawal, dict) and norm(withdrawal.get("status")) == "pending":
        return "Your request to stop being a donor is with PRC."
    if active_booking(donor, now.astimezone(PH_TZ).date()):
        return "You already have a booked visit. Cancel it first to book again."
    return None


def booking_problem(donor: Optional[dict], slot: Optional[dict], now: datetime) -> Optional[str]:
    """Why this donor cannot book this slot now, or None (older flow, where
    the donor chose the day)."""
    problem = _donor_problem(donor, now)
    if problem:
        return problem
    today = now.astimezone(PH_TZ).date()
    if slot is None:
        return "That appointment time no longer exists."
    if norm(slot.get("status")) != SLOT_OPEN:
        return "That appointment time is no longer open."
    start = slot_start(slot)
    if start is None or start <= now:
        return "That appointment time has already started."
    if places_left(slot) < 1:
        return "That appointment time is full. Please choose another."
    earliest = (today + timedelta(days=MIN_DAYS_AHEAD)).isoformat()
    if str(slot.get("date") or "") < earliest:
        return ("Book at least two days ahead, so PRC can confirm your visit. "
                "To come sooner, visit PRC as a walk-in.")
    next_date = str(donor.get("nextEligibleDonationDate") or "")
    if _DATE.match(next_date) and str(slot.get("date")) < next_date:
        return f"You can donate again from {next_date}. Choose a date on or after it."
    return None


def booking_for(slot_id: str, slot: dict) -> dict:
    """donors/{uid}.appointment for a new booking (without timestamps)."""
    start, end = str(slot.get("startTime") or ""), str(slot.get("endTime") or "")
    return {
        "type": "scheduled",
        "slotId": slot_id,
        "date": slot.get("date"),
        "startTime": start,
        "endTime": end,
        "time": time_label(start, end),
        "location": slot.get("location") or "PRC Sorsogon Chapter blood bank",
        "status": REQUESTED,
    }


def cancel_problem(donor: Optional[dict], slot: Optional[dict], now: datetime) -> Optional[str]:
    """Why the donor cannot cancel their booking now, or None."""
    appointment = (donor or {}).get("appointment")
    if not isinstance(appointment, dict) or norm(appointment.get("status")) not in ACTIVE_BOOKING:
        return "You have no booked appointment to cancel."
    start = slot_start(slot or appointment)
    if start is not None and start <= now:
        return "Your appointment has already started. Contact PRC through Chat with PRC."
    return None


def day_slot_id(day: str, start: str = DEFAULT_START) -> str:
    """Same id the admin portal uses: "2026-12-08_0800"."""
    return f"{day}_{start.replace(':', '')}"


def default_days(today: date) -> list[str]:
    """Opening days to keep open: Mon-Fri from today for WEEKS_AHEAD weeks."""
    return [
        (today + timedelta(days=i)).isoformat()
        for i in range(WEEKS_AHEAD * 7)
        if (today + timedelta(days=i)).weekday() in DEFAULT_WEEKDAYS
    ]


def default_day_slot(day: str) -> dict:
    """appointment_slots/{day_0800} for a default opening day."""
    return {
        "date": day,
        "startTime": DEFAULT_START,
        "endTime": DEFAULT_END,
        "capacity": DEFAULT_BOOKING_PLACES,
        "booked": 0,
        "walkInCapacity": DEFAULT_WALK_IN_PLACES,
        "walkIns": 0,
        "location": DEFAULT_LOCATION,
        "status": SLOT_OPEN,
        "auto": True,
    }


def needs_reminder(donor: dict, tomorrow: date) -> bool:
    """A confirmed appointment tomorrow that was not reminded yet."""
    appointment = donor.get("appointment")
    if not isinstance(appointment, dict) or norm(appointment.get("status")) != SCHEDULED:
        return False
    day = str(appointment.get("date") or "")
    return day == tomorrow.isoformat() and appointment.get("reminderSentFor") != day
