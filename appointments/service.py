"""Book and cancel appointments in one Firestore transaction each, so the
last place in a slot can never be taken twice."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

from firebase_admin import firestore

from . import model

SLOTS = "appointment_slots"
DONORS = "donors"


@dataclass
class Outcome:
    status: int
    message: str
    appointment: dict = field(default_factory=dict)


class AppointmentService:
    def __init__(self, db, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self._db = db
        self._now = now

    def request_visit(self, uid: str) -> Outcome:
        """The donor asks PRC for a visit; PRC's confirmation sets the day."""
        donor_ref = self._db.collection(DONORS).document(uid)
        now = self._now()

        @firestore.transactional
        def run(tx) -> Outcome:
            donor_snap = donor_ref.get(transaction=tx)
            donor = donor_snap.to_dict() if donor_snap.exists else None
            problem = model.visit_request_problem(donor, now)
            if problem:
                return Outcome(409, problem)
            booking = {**model.visit_request(), "requestedAt": firestore.SERVER_TIMESTAMP}
            tx.update(donor_ref, {
                "appointment": booking,
                "appointmentStatus": model.REQUESTED,
                "updatedAt": firestore.SERVER_TIMESTAMP,
            })
            return Outcome(200, "Visit booked. PRC-Sorsogon will confirm it and tell you your visit day.",
                           {k: v for k, v in booking.items() if k != "requestedAt"})

        return run(self._db.transaction())

    def book(self, uid: str, slot_id: Optional[str] = None) -> Outcome:
        slot_id = str(slot_id or "").strip()
        if not slot_id:
            return self.request_visit(uid)
        donor_ref = self._db.collection(DONORS).document(uid)
        slot_ref = self._db.collection(SLOTS).document(slot_id)
        now = self._now()

        @firestore.transactional
        def run(tx) -> Outcome:
            donor_snap = donor_ref.get(transaction=tx)
            slot_snap = slot_ref.get(transaction=tx)
            donor = donor_snap.to_dict() if donor_snap.exists else None
            slot = slot_snap.to_dict() if slot_snap.exists else None
            problem = model.booking_problem(donor, slot, now)
            if problem:
                return Outcome(409, problem)
            booking = {
                **model.booking_for(slot_id, slot),
                "requestedAt": firestore.SERVER_TIMESTAMP,
            }
            tx.update(slot_ref, {"booked": firestore.Increment(1), "updatedAt": firestore.SERVER_TIMESTAMP})
            tx.update(donor_ref, {
                "appointment": booking,
                "appointmentStatus": model.REQUESTED,
                "updatedAt": firestore.SERVER_TIMESTAMP,
            })
            return Outcome(200, "Booking sent. PRC-Sorsogon will confirm it.",
                           {k: v for k, v in booking.items() if k != "requestedAt"})

        return run(self._db.transaction())

    def cancel(self, uid: str) -> Outcome:
        donor_ref = self._db.collection(DONORS).document(uid)
        now = self._now()

        @firestore.transactional
        def run(tx) -> Outcome:
            donor_snap = donor_ref.get(transaction=tx)
            donor = donor_snap.to_dict() if donor_snap.exists else None
            appointment = (donor or {}).get("appointment") or {}
            slot_id = appointment.get("slotId") if isinstance(appointment, dict) else None
            slot_ref: Optional[object] = self._db.collection(SLOTS).document(slot_id) if slot_id else None
            slot_snap = slot_ref.get(transaction=tx) if slot_ref else None
            slot = slot_snap.to_dict() if slot_snap is not None and slot_snap.exists else None
            problem = model.cancel_problem(donor, slot, now)
            if problem:
                return Outcome(409, problem)
            if slot is not None and isinstance(slot.get("booked"), int) and slot["booked"] > 0:
                tx.update(slot_ref, {"booked": firestore.Increment(-1), "updatedAt": firestore.SERVER_TIMESTAMP})
            tx.update(donor_ref, {
                "appointment.status": model.CANCELLED,
                "appointment.cancelledBy": uid,
                "appointment.cancelledAt": firestore.SERVER_TIMESTAMP,
                "appointmentStatus": model.CANCELLED,
                "updatedAt": firestore.SERVER_TIMESTAMP,
            })
            return Outcome(200, "Your booking was cancelled.")

        return run(self._db.transaction())
