"""Appointment jobs: keep PRC's default opening days open (Mon-Fri, see
model.py) and send the day-before reminder for confirmed appointments.

Runs in the API process (like the notification worker): at start-up and
then every REMINDER_INTERVAL_SECONDS (hourly). Every confirmed appointment
(status "scheduled") whose date is tomorrow in Philippine time gets one
reminder notification; appointment.reminderSentFor records the date so it
is sent once, and the notification id is deterministic as well.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timedelta, timezone

from google.cloud.firestore_v1.base_query import FieldFilter

from notifications.constants import Route
from notifications.outbox import Outbox

from . import model

log = logging.getLogger(__name__)

REMINDER_TYPE = "donor_appointment_reminder"


def reminder_text(appointment: dict) -> tuple[str, str]:
    when = " ".join(p for p in (str(appointment.get("time") or ""),) if p)
    where = str(appointment.get("location") or "PRC-Sorsogon").strip()
    return (
        "Appointment tomorrow",
        f"Reminder: your PRC appointment is tomorrow{f', {when}' if when else ''} at {where}. "
        "Bring your valid ID. Cancel in the app if you cannot come.",
    )


def ensure_default_days(db, now: datetime) -> int:
    """Create the default opening days that do not exist yet. Never touches
    an existing day (PRC may have cancelled it or changed its limits)."""
    from google.api_core.exceptions import AlreadyExists

    created = 0
    today = now.astimezone(model.PH_TZ).date()
    for day in model.default_days(today):
        ref = db.collection("appointment_slots").document(model.day_slot_id(day))
        try:
            ref.create(model.default_day_slot(day))
            created += 1
        except AlreadyExists:
            continue
    if created:
        log.info("Opened %d default appointment day(s)", created)
    return created


def send_due_reminders(db, now: datetime, outbox: Outbox) -> int:
    tomorrow = (now.astimezone(model.PH_TZ) + timedelta(days=1)).date()
    sent = 0
    query = (db.collection("donors")
             .where(filter=FieldFilter("appointment.status", "==", model.SCHEDULED))
             .where(filter=FieldFilter("appointment.date", "==", tomorrow.isoformat())))
    for snap in query.stream():
        donor = snap.to_dict() or {}
        if not model.needs_reminder(donor, tomorrow):
            continue
        appointment = donor["appointment"]
        title, message = reminder_text(appointment)
        outbox.create(
            user_id=str(donor.get("userId") or snap.id),
            notification_type=REMINDER_TYPE,
            event_key=f"{snap.id}_{appointment.get('date')}_{appointment.get('slotId') or 'visit'}",
            title=title,
            message=message,
            route=Route.ACTIVITY,
        )
        snap.reference.update({"appointment.reminderSentFor": appointment.get("date")})
        sent += 1
    if sent:
        log.info("Sent %d appointment reminder(s) for %s", sent, tomorrow)
    return sent


class ReminderJob:
    def __init__(self, db, interval_seconds: int = None):
        self._db = db
        self._interval = interval_seconds or int(os.getenv("REMINDER_INTERVAL_SECONDS", "3600"))
        self._stop = threading.Event()
        self._thread = None
        self._outbox = Outbox(db)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="appointment-reminders", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            now = datetime.now(timezone.utc)
            try:
                ensure_default_days(self._db, now)
            except Exception:
                log.exception("Opening default appointment days failed")
            try:
                send_due_reminders(self._db, now, self._outbox)
            except Exception:
                log.exception("Appointment reminders failed")
            self._stop.wait(self._interval)
