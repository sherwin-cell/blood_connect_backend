"""User-facing notification text."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .constants import PH_TZ


def _blood(data: dict) -> str:
    return str(data.get("bloodType") or data.get("requestBloodType") or "blood").strip()


def _hospital_suffix(data: dict) -> str:
    hospital = str(data.get("hospitalName") or "").strip()
    return f" at {hospital}" if hospital else ""


def _needed_by_suffix(data: dict) -> str:
    value = data.get("neededByDate")
    if isinstance(value, datetime):
        return f", needed by {value.strftime('%b %d, %Y')}"
    return ""


def _excerpt(text: str, limit: int = 120) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def donor_application(status: str) -> tuple[str, str]:
    if status == "approved":
        return (
            "Donor application approved",
            "PRC approved your donor application. Watch for your screening appointment.",
        )
    return (
        "Donor application not approved",
        "PRC reviewed your donor application. Open Blood-Connect to see the reason.",
    )


def donor_appointment(donor: dict) -> tuple[str, str]:
    status = str(donor.get("appointmentStatus") or "").strip().lower()
    appointment = donor.get("appointment") or {}
    when = " ".join(
        part for part in (str(appointment.get("date") or ""), str(appointment.get("time") or "")) if part
    )
    where = str(appointment.get("location") or "").strip()
    details = ", ".join(part for part in (when, where) if part)

    if status == "scheduled":
        return ("Screening appointment scheduled", f"PRC scheduled your appointment: {details}." if details else "PRC scheduled your appointment.")
    if status in ("rescheduled", "updated"):
        return ("Appointment updated", f"Your appointment was changed: {details}." if details else "Your appointment details changed.")
    if status in ("cancelled", "canceled"):
        return ("Appointment cancelled", "PRC cancelled your screening appointment.")
    if status == "completed":
        return ("Appointment completed", "Thank you for attending your PRC appointment.")
    if status in ("missed", "no_show", "no-show"):
        return ("Appointment missed", "You missed your PRC appointment. Contact PRC to reschedule.")
    return ("Appointment update", f"Your appointment status is now: {status}.")


def id_verification(status: str) -> tuple[str, str]:
    if status == "approved":
        return ("ID verified", "PRC verified the ID you submitted.")
    return ("ID not verified", "PRC could not verify your ID. Open Blood-Connect for details.")


def request_submitted(request: dict) -> tuple[str, str]:
    return (
        "Blood request received",
        f"Your {_blood(request)} request was submitted. PRC will review it shortly.",
    )


def request_approved(request: dict) -> tuple[str, str]:
    return (
        "Blood request approved",
        f"PRC approved your {_blood(request)} request. Matching donors are being notified.",
    )


def request_rejected(request: dict) -> tuple[str, str]:
    return (
        "Blood request not approved",
        f"PRC could not approve your {_blood(request)} request. Open Blood-Connect to see why.",
    )


def _units(n: int) -> str:
    return f"{n} unit{'' if n == 1 else 's'}"


def _counts(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _released(request: dict) -> int:
    f = request.get("fulfillment") if isinstance(request.get("fulfillment"), dict) else {}
    return _counts(f.get("releasedFromStock")) + _counts(f.get("releasedFromDonors"))


def _needed(request: dict) -> int:
    try:
        return max(1, int(request.get("unitsRequired") or request.get("unitsNeeded") or 1))
    except (TypeError, ValueError):
        return 1


def ph_time(value) -> str:
    """'Nov 27, 9:30 PM' in Philippines time."""
    if not isinstance(value, datetime):
        return ""
    local = (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).astimezone(PH_TZ)
    hour = local.strftime("%I").lstrip("0") or "12"
    return f"{local.strftime('%b')} {local.day}, {hour}:{local.strftime('%M %p')}"


def pickup_deadline(request: dict):
    """readyAt + windowHours (12, plus 12 per extension), or None."""
    pickup = request.get("pickup") if isinstance(request.get("pickup"), dict) else {}
    ready_at = pickup.get("readyAt")
    if not isinstance(ready_at, datetime):
        return None
    hours = _counts(pickup.get("windowHours")) or 12
    return ready_at + timedelta(hours=hours)


def request_fulfilled(request: dict) -> tuple[str, str]:
    # Closing short (Step 4): fulfilled with fewer units released than requested.
    if isinstance(request.get("fulfillment"), dict):
        released, needed = _released(request), _needed(request)
        if released == 0:
            return (
                "Request closed: no units released",
                f"PRC closed your {_blood(request)} request with no units released. "
                "Contact PRC if blood is still needed.",
            )
        if released < needed:
            return (
                "Request completed: partially fulfilled",
                f"PRC completed your {_blood(request)} request with {released} of "
                f"{_units(needed)} released.",
            )
    return (
        "Blood request fulfilled",
        f"PRC marked your {_blood(request)} request as fulfilled.",
    )


def _entry_units(entry: dict) -> int:
    return _counts(entry.get("fromStock")) + sum(
        _counts(d.get("units")) for d in (entry.get("donorUnits") or []) if isinstance(d, dict))


def _released_through(request: dict, entry: dict) -> int:
    """Units released up to and including `entry` in fulfillmentLog, so a
    notice processed late still reports the count at that release."""
    log = request.get("fulfillmentLog")
    if not isinstance(log, list) or entry.get("id") is None:
        return _released(request)
    total = 0
    for item in log:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "released":
            total += _entry_units(item)
        if item.get("id") == entry.get("id"):
            return total
    return _released(request)


def request_ready_for_pickup(request: dict, entry: dict) -> tuple[str, str]:
    """From the log entry (units PRC just marked ready, its instructions);
    the deadline from the current pickup while it still exists."""
    pickup = request.get("pickup") if isinstance(request.get("pickup"), dict) else {}
    units = _entry_units(entry)
    deadline = ph_time(pickup_deadline(request))
    verb = "is" if units == 1 else "are"
    text = (f"{_units(units)} of {_blood(request)} {verb} ready at PRC Sorsogon." if units
            else f"Blood for your {_blood(request)} request is ready at PRC Sorsogon.")
    if deadline:
        text += f" Pick up by {deadline}."
    instructions = str(entry.get("instructions") or pickup.get("instructions") or "").strip()
    if instructions:
        text += f" {instructions}"
    return ("Blood ready for pickup", _excerpt(text, 240))


def request_pickup_extended(request: dict, entry: dict) -> tuple[str, str]:
    deadline = ph_time(entry.get("deadline")) or ph_time(pickup_deadline(request))
    return (
        "Pickup time extended",
        f"PRC extended the pickup time for your {_blood(request)} request"
        + (f" to {deadline}." if deadline else "."),
    )


def request_units_released(request: dict, entry: dict) -> tuple[str, str]:
    units = _entry_units(entry)
    released, needed = _released_through(request, entry), _needed(request)
    return (
        f"{released} of {_units(needed)} released",
        f"PRC released {_units(units)} of {_blood(request)} for your request. "
        f"{_units(max(0, needed - released))} still pending.",
    )


def request_stock_returned(request: dict, entry: dict) -> tuple[str, str]:
    return (
        "Reserved blood updated",
        f"PRC returned {_units(_counts(entry.get('fromStock')))} reserved for your "
        f"{_blood(request)} request to its stock. Open Blood-Connect for the latest status.",
    )


def request_expired(request: dict) -> tuple[str, str]:
    return (
        "Blood request expired",
        f"Your blood request for {_blood(request)} has expired. "
        "Submit a new request if blood is still needed.",
    )


def prc_stock_available(request: dict, reserved_units: int, pickup_instructions: str) -> tuple[str, str]:
    units = f"{reserved_units} unit{'' if reserved_units == 1 else 's'}"
    return (
        "Blood available at PRC Sorsogon",
        _excerpt(f"PRC reserved {units} of {_blood(request)} for your request. "
                 f"{pickup_instructions}", 240),
    )


def request_open(request: dict) -> tuple[str, str]:
    urgent = str(request.get("urgency") or "").strip().lower() == "urgent"
    title = "Urgent: blood donor needed" if urgent else "Blood donor needed near you"
    return (
        title,
        f"A patient needs {_blood(request)}{_hospital_suffix(request)}{_needed_by_suffix(request)}. Tap to help.",
    )


def request_closed_for_donor(request: dict, status: str) -> tuple[str, str]:
    if status == "fulfilled":
        return (
            "Request fulfilled",
            f"The {_blood(request)} request you offered to help with has been fulfilled. Thank you!",
        )
    if status == "expired":
        return (
            "Request expired",
            f"The {_blood(request)} request you offered to help with has expired.",
        )
    return (
        "Request cancelled",
        f"The {_blood(request)} request you offered to help with was cancelled by the requester.",
    )


def offer_received(offer: dict) -> tuple[str, str]:
    blood_type = str(offer.get("donorBloodType") or "").strip()
    donor = f"A {blood_type} donor" if blood_type else "A donor"
    return (
        "A donor offered to help",
        f"{donor} offered to donate. PRC will review the match.",
    )


def offer_confirmed_for_requester(offer: dict) -> tuple[str, str]:
    # Never the donor's name: requesters only see the anonymised code.
    code = str(offer.get("donorCode") or "").strip()
    donor = f"donor {code}" if code else "a donor"
    return ("Donor confirmed", f"PRC confirmed {donor} for your request.")


def offer_approved(offer: dict) -> tuple[str, str]:
    return (
        "Your offer was confirmed",
        f"PRC confirmed your offer to donate{_hospital_suffix(offer)}. PRC will contact you with next steps.",
    )


def offer_rejected(offer: dict) -> tuple[str, str]:
    reason = str(offer.get("rejectionReason") or "").strip().lower()
    if reason == "request_cancelled":
        # PRC approved the requester's cancellation (X2) and closed the offer.
        if offer.get("approvedAt") or offer.get("donorCode"):
            return (
                "Request cancelled",
                f"Your PRC-confirmed donation for this {_blood(offer)} request is no longer needed because "
                "the request was cancelled. You don't need to go to PRC for it. Thank you.",
            )
        return (
            "Request cancelled",
            f"The {_blood(offer)} request you offered to help with was cancelled. Thank you for offering.",
        )
    return (
        "Offer not selected",
        "Thank you for offering. PRC did not need your donation for this request.",
    )


def request_cancellation_approved(request: dict) -> tuple[str, str]:
    return (
        "Cancellation approved",
        f"PRC approved cancelling your {_blood(request)} request.",
    )


def request_cancellation_declined(request: dict) -> tuple[str, str]:
    current = request.get("cancellationRequest") if isinstance(request.get("cancellationRequest"), dict) else {}
    note = _excerpt(current.get("decisionNote") or "")
    message = f"PRC kept your {_blood(request)} request open."
    return ("Request kept open", f"{message} {note}" if note else f"{message} Open the app for details.")


def offer_donated(offer: dict) -> tuple[str, str]:
    return ("Donation recorded", "PRC recorded your donation. Thank you for saving a life!")


def chat_message(sender_name: str, message: dict) -> tuple[str, str]:
    text = message.get("message") or message.get("text") or "Sent you a message."
    return (sender_name or "New message", _excerpt(text))


def announcement(data: dict) -> tuple[str, str]:
    title = str(data.get("title") or "PRC announcement").strip()
    body = data.get("message") or data.get("content") or data.get("body") or ""
    return (title, _excerpt(body, 160) or "Open Blood-Connect to read the announcement.")
