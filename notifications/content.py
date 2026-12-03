"""User-facing notification text."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .constants import PH_TZ
from prc_stock.model import quantities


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


def donor_cancellation(donor: dict, decision: str) -> tuple[str, str]:
    """PRC decided the applicant's cancellation request (W12)."""
    request = donor.get("cancellationRequest") if isinstance(donor.get("cancellationRequest"), dict) else {}
    note = str(request.get("decisionNote") or "").strip()
    if decision == "approved":
        again = ("PRC allows you to apply again." if donor.get("reapplicationAllowed") is True
                 else "You may apply again only if PRC allows it.")
        return (
            "Donor application cancelled",
            _excerpt(f"PRC confirmed your cancellation request. {again}"
                     + (f" PRC note: {note}" if note else ""), 240),
        )
    return (
        "Cancellation request declined",
        _excerpt("PRC kept your donor application open." + (f" Reason: {note}" if note else ""), 240),
    )


def _long_day(day: str) -> str:
    from datetime import date

    try:
        d = date.fromisoformat(day)
    except ValueError:
        return day
    return f"{d:%B} {d.day}, {d.year}"


def donor_visit(donor: dict, result: str) -> tuple[str, str]:
    """PRC recorded the donor's visit. The screening reason stays with PRC."""
    screening = donor.get("lastScreening") if isinstance(donor.get("lastScreening"), dict) else {}
    if result == "eligible":
        last = str(donor.get("lastDonationDate") or "")
        nxt = str(donor.get("nextEligibleDonationDate") or "")
        return ("Donation Completed",
                f"Thank you! Your donation{f' on {_long_day(last)}' if last else ''} is recorded."
                + (f" You can give blood again from {_long_day(nxt)}." if nxt else ""))
    if result == "deferred":
        until = str(screening.get("deferredUntil") or "")
        return ("Screening: not today",
                "PRC asked you to come back later" + (f". You can donate again from {_long_day(until)}." if until else "."))
    return ("PRC screening result",
            "PRC found that you cannot donate blood at this time. For questions, contact PRC through Chat with PRC.")


def donor_withdrawal(donor: dict, decision: str) -> tuple[str, str]:
    """PRC decided the donor's request to stop being a donor."""
    request = donor.get("withdrawalRequest") if isinstance(donor.get("withdrawalRequest"), dict) else {}
    note = str(request.get("decisionNote") or "").strip()
    if decision == "approved":
        return (
            "You are no longer an active donor",
            _excerpt("PRC confirmed your request to stop being a donor. Thank you for donating."
                     + (f" PRC note: {note}" if note else ""), 240),
        )
    return (
        "Request to stop donating declined",
        _excerpt("PRC kept you as an active donor." + (f" Reason: {note}" if note else ""), 240),
    )


def _visit_day(day: str, today=None) -> str:
    """"tomorrow, Tue, Dec 8" or "on Mon, Dec 14" (Philippine time)."""
    from datetime import date, datetime, timedelta, timezone

    try:
        visit = date.fromisoformat(day)
    except ValueError:
        return ""
    today = today or datetime.now(timezone(timedelta(hours=8))).date()
    label = f"{visit:%a}, {visit:%b} {visit.day}"
    return f"tomorrow, {label}" if visit == today + timedelta(days=1) else f"on {label}"


def donor_appointment(donor: dict) -> tuple[str, str]:
    status = str(donor.get("appointmentStatus") or "").strip().lower()
    appointment = donor.get("appointment") or {}
    when = " ".join(
        part for part in (str(appointment.get("date") or ""), str(appointment.get("time") or "")) if part
    )
    where = str(appointment.get("location") or "").strip()
    details = ", ".join(part for part in (when, where) if part)

    reason = str(appointment.get("reason") or "").strip()
    walk_in = str(appointment.get("type") or "").strip().lower() == "walk_in"
    if status == "requested":
        return ("Visit booked", f"PRC will confirm your booking: {details}." if details
                else "PRC will confirm your visit and tell you which day to come.")
    if status == "declined":
        return ("Appointment booking declined",
                "PRC could not confirm your booking" + (f": {reason}" if reason else ".")
                + " Please book another time or visit PRC as a walk-in.")
    moved_from = appointment.get("movedFrom") if isinstance(appointment.get("movedFrom"), dict) else {}
    if status == "scheduled" and moved_from and str(moved_from.get("date") or "") != str(appointment.get("date") or ""):
        # PRC changed the day of a confirmed visit (admin "Change day").
        day = _visit_day(str(appointment.get("date") or ""))
        hours = str(appointment.get("time") or "").strip()
        place = f" at {where}" if where else ""
        return ("Appointment moved",
                f"PRC moved your visit{f': {reason}' if reason else ''}. "
                + (f"Come to PRC-Sorsogon {day}{f', {hours}' if hours else ''}{place}. " if day else "")
                + "Bring your valid ID.")
    if status == "scheduled" and appointment.get("slotId"):
        day = _visit_day(str(appointment.get("date") or ""))
        hours = str(appointment.get("time") or "").strip()
        place = f" at {where}" if where else ""
        if not day:
            return ("Appointment confirmed", "PRC confirmed your appointment. Bring your valid ID.")
        return ("Appointment confirmed",
                f"Come to PRC-Sorsogon {day}{f', {hours}' if hours else ''}{place}. Bring your valid ID.")
    if status == "scheduled":
        return ("Screening appointment scheduled", f"PRC scheduled your appointment: {details}." if details else "PRC scheduled your appointment.")
    if status in ("cancelled", "canceled") and reason:
        return ("Appointment cancelled",
                f"PRC cannot see you on your booked day: {reason}. Open the app to book another day, or visit PRC as a walk-in.")
    if status == "completed" and walk_in:
        return ("Visit recorded", "Thank you for visiting PRC-Sorsogon.")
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
    # Only some units ready: say the rest is still coming, so the requester
    # does not take this as everything (Ready for Pickup per unit, Step 4).
    # Only while the pickup is current: once released, the counts moved on.
    q = quantities(request, [])
    others = q["remaining"] - q["readyStock"] - q["readyDonor"] if pickup else 0
    if others > 0:
        text += (f" The other {_units(others)} {'is' if others == 1 else 'are'} still being arranged;"
                 " you will be notified when ready.")
    instructions = str(entry.get("instructions") or pickup.get("instructions") or "").strip()
    if instructions:
        text += f" {instructions}"
    return ("Blood ready for pickup", _excerpt(text, 300))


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


def request_no_longer_ready(request: dict, entry: dict) -> tuple[str, str]:
    """PRC took back Ready for Pickup because the blood was not picked up."""
    return (
        "Blood no longer ready for pickup",
        f"The blood for your {_blood(request)} request was not picked up in time and is "
        "no longer ready for pickup. Please wait for a new Ready for Pickup notice "
        "before going to PRC Sorsogon.",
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
    if reason == "request_removed":
        # The request was deleted (request_cleanup.py).
        return (
            "Request no longer available",
            f"The {_blood(offer)} request you offered to help with is no longer available. "
            "You don't need to go to PRC for it. Thank you for offering.",
        )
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


def donation_availability(donation: dict, status: str) -> tuple[str, str]:
    """PRC finished checking a recorded donation (Official Workflow §3.6, §4.3)."""
    if status == "available":
        blood_type = str(donation.get("confirmedBloodType") or "").strip().upper()
        return ("Your donated blood is available",
                f"PRC confirmed your{f' {blood_type}' if blood_type else ''} donation is available. "
                "Open Blood Requests to choose the approved request you want it to support.")
    return ("About your donated blood",
            "After testing, PRC could not use your donated blood for matching. "
            "Thank you for donating. For questions, contact PRC through Chat with PRC.")


def offer_not_used(offer: dict) -> tuple[str, str]:
    reason = str(offer.get("notUsedReason") or "").strip()
    return ("Choose another request",
            "Your donated blood could not be used for that request"
            + (f": {reason}." if reason else ".")
            + " It is still available. You can choose another matching request.")


def offer_donated(offer: dict) -> tuple[str, str]:
    return ("Donation recorded", "PRC recorded your donation. Thank you for saving a life!")


def chat_message(sender_name: str, message: dict) -> tuple[str, str]:
    text = message.get("message") or message.get("text") or "Sent you a message."
    return (sender_name or "New message", _excerpt(text))


def announcement(data: dict) -> tuple[str, str]:
    title = str(data.get("title") or "PRC announcement").strip()
    body = data.get("message") or data.get("content") or data.get("body") or ""
    return (title, _excerpt(body, 160) or "Open Blood-Connect to read the announcement.")
