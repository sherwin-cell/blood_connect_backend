"""The donor's Respond, in one Firestore transaction: the donation can be
assigned to only one request, and never to a request that no longer needs
donor blood (Official Workflow §4.4-§4.5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from firebase_admin import firestore

from . import model

DONATIONS = "donations"
REQUESTS = "blood_requests"
SUMMARIES = "request_summaries"
COUNTER = ("counters", "donorCodes")


@dataclass
class Outcome:
    status: int
    message: str


class DonationService:
    def __init__(self, db):
        self._db = db

    def respond(self, uid: str, donation_id: str, request_id: str) -> Outcome:
        donation_id = str(donation_id or "").strip()
        request_id = str(request_id or "").strip()
        if not donation_id or not request_id:
            return Outcome(400, "Choose your donation and a blood request.")
        donation_ref = self._db.collection(DONATIONS).document(donation_id)
        request_ref = self._db.collection(REQUESTS).document(request_id)
        summary_ref = self._db.collection(SUMMARIES).document(request_id)
        counter_ref = self._db.collection(COUNTER[0]).document(COUNTER[1])
        offer_ref = request_ref.collection("offers").document(donation_id)
        offer_refs = list(request_ref.collection("offers").list_documents())

        @firestore.transactional
        def run(tx) -> Outcome:
            donation_snap = donation_ref.get(transaction=tx)
            request_snap = request_ref.get(transaction=tx)
            summary_snap = summary_ref.get(transaction=tx)
            counter_snap = counter_ref.get(transaction=tx)
            offers = []
            for ref in offer_refs:
                snap = ref.get(transaction=tx)
                if snap.exists:
                    offers.append({"id": snap.id, **(snap.to_dict() or {})})
            donation = donation_snap.to_dict() if donation_snap.exists else None
            request = {**(request_snap.to_dict() or {}), "_id": request_id} if request_snap.exists else None
            summary = summary_snap.to_dict() if summary_snap.exists else None
            problem = model.respond_problem(uid, donation, request, summary, offers)
            if problem:
                return Outcome(409, problem)

            number, code = model.next_donor_code(counter_snap.to_dict() if counter_snap.exists else None)
            offer = model.offer_for(donation_id, donation, request, code)
            now = firestore.SERVER_TIMESTAMP
            tx.set(counter_ref, {"last": number, "updatedAt": now}, merge=True)
            tx.set(offer_ref, {**offer, "createdAt": now, "donatedAt": now, "updatedAt": now})
            tx.update(request_ref, {"matchedDonorCodes": firestore.ArrayUnion([code]), "updatedAt": now})
            tx.update(donation_ref, {
                "availabilityStatus": model.ASSIGNED,
                "allocatedRequestId": request_id,
                "offerId": donation_id,
                "donorCode": code,
                "assignedAt": now,
                "updatedAt": now,
            })
            if summary is not None:
                after = model.summary_after(request, offers + [{"id": donation_id, **offer}])
                tx.update(summary_ref, {**after, "updatedAt": now})
            return Outcome(200, "Thank you! Your donated blood is now assigned to this request. "
                                "PRC-Sorsogon will process and release it.")

        return run(self._db.transaction())
