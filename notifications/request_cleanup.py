"""Clean up after a blood request that no longer exists.

A request deleted outside the admin portal (for example in the Firebase
console) leaves its donor-facing request_summaries entry behind, and its
offers subcollection too (Firestore does not delete subcollections). Donors
would keep seeing and responding to a request that is gone.

The worker calls cleanup_deleted_request() when the blood_requests listener
reports a removed document, and sweep_orphans() once at start-up for
anything deleted while it was not running. Both only act when the request
document really is gone, so they are safe to repeat; the admin portal's own
Delete already removes the summary and offers.
"""

from __future__ import annotations

import logging

from firebase_admin import firestore

log = logging.getLogger(__name__)

REQUESTS = "blood_requests"
SUMMARIES = "request_summaries"

# offers/{id}.rejectionReason when the backend closed an offer because its
# request no longer exists. Donors are told it is no longer available.
REQUEST_REMOVED = "request_removed"
SYSTEM_ACTOR = "system"

# Offers still waiting or confirmed: the donor expects something to happen.
OPEN_OFFER_STATUSES = ("pending", "approved", "accepted")


def _norm(value) -> str:
    return str(value or "").strip().lower()


def closing_update() -> dict:
    return {
        "status": "rejected",
        "rejectionReason": REQUEST_REMOVED,
        "rejectedBy": SYSTEM_ACTOR,
        "rejectedAt": firestore.SERVER_TIMESTAMP,
        "updatedAt": firestore.SERVER_TIMESTAMP,
    }


def cleanup_deleted_request(db, request_id: str) -> dict:
    """Remove the summary and close the open offers of a request that no
    longer exists. Returns what was done; does nothing if it still exists."""
    request_ref = db.collection(REQUESTS).document(request_id)
    if request_ref.get().exists:
        return {"requestExists": True, "summaryRemoved": False, "offersClosed": 0}

    summary_ref = db.collection(SUMMARIES).document(request_id)
    summary_removed = False
    if summary_ref.get().exists:
        summary_ref.delete()
        summary_removed = True

    closed = 0
    for offer in request_ref.collection("offers").stream():
        if _norm((offer.to_dict() or {}).get("status")) in OPEN_OFFER_STATUSES:
            offer.reference.update(closing_update())
            closed += 1

    if summary_removed or closed:
        log.info("Request %s no longer exists: summary removed=%s, %d open offer(s) closed",
                 request_id, summary_removed, closed)
    return {"requestExists": False, "summaryRemoved": summary_removed, "offersClosed": closed}


def sweep_orphans(db) -> int:
    """At start-up: clean every summary and open offer whose request is gone.
    Returns how many deleted requests were cleaned up."""
    candidates = {snap.id for snap in db.collection(SUMMARIES).stream()}
    for offer in db.collection_group("offers").stream():
        if _norm((offer.to_dict() or {}).get("status")) in OPEN_OFFER_STATUSES:
            parent = offer.reference.parent.parent
            if parent is not None:
                candidates.add(parent.id)
    cleaned = 0
    for request_id in sorted(candidates):
        result = cleanup_deleted_request(db, request_id)
        if result["summaryRemoved"] or result["offersClosed"]:
            cleaned += 1
    if cleaned:
        log.info("Start-up sweep: cleaned up after %d deleted request(s)", cleaned)
    return cleaned
