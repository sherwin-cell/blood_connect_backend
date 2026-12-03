"""The donor responds with an already-collected donation: the rules,
without Firestore access (Official Workflow §4.1-§4.5).

donations/{donationId} (PRC records it in the admin portal):
    donorId, userId, confirmedBloodType, collectionDate, units,
    availabilityStatus pending_lab | available | assigned | released |
    prc_stock | not_usable, allocatedRequestId?, offerId?

A response creates blood_requests/{requestId}/offers/{donationId} with
status "donated" (the blood is already collected), donationId and an
anonymised donorCode, and marks the donation "assigned" to that request.
PRC then assesses, readies and releases it as for any collected donation.

Only the donation decides: the 3-month rest stops a donor giving NEW blood,
not choosing a request for blood already given (owner decision 2026-12-03).
"""

from __future__ import annotations

from typing import Optional

from prc_stock import model as stock

AVAILABLE = "available"
ASSIGNED = "assigned"
OFFER_DONATED = "donated"


def norm(value) -> str:
    return str(value or "").strip().lower()


def respond_problem(uid: str, donation: Optional[dict], request: Optional[dict],
                    summary: Optional[dict], offers: list[dict]) -> Optional[str]:
    """Why this donation cannot be assigned to this request now, or None."""
    if donation is None:
        return "That donation was not found."
    if uid not in (donation.get("userId"), donation.get("donorId")):
        return "That donation is not yours."
    if norm(donation.get("availabilityStatus")) != AVAILABLE:
        return "That donation is no longer available. It may already be assigned to a request."
    if request is None:
        return "That blood request no longer exists."
    if uid in (request.get("userId"), request.get("requesterId")):
        return "This is your own blood request."
    blood_type = str(donation.get("confirmedBloodType") or "").strip().upper()
    if not blood_type or blood_type != str(request.get("bloodType") or "").strip().upper():
        return f"Your donated blood is {blood_type or 'not typed yet'}; this request needs {request.get('bloodType')}."
    status = norm(request.get("status"))
    q = stock.quantities(request, offers)
    if summary is not None and summary.get("acceptingOffers") is False:
        return "This request is not asking for donor blood right now."
    if not stock.accepting_offers(status, q, request):
        return "This request no longer needs donor blood."
    if any(o.get("donorId") == uid and norm(o.get("status")) in ("pending", "approved", "accepted", "donated")
           for o in offers):
        return "You already chose this request."
    return None


def offer_for(donation_id: str, donation: dict, request: dict, donor_code: str) -> dict:
    """blood_requests/{id}/offers/{donationId} for a response (no timestamps)."""
    return {
        "requestId": request.get("_id"),
        "donorId": donation.get("donorId") or donation.get("userId"),
        "donationId": donation_id,
        "source": "donation",
        "donorBloodType": donation.get("confirmedBloodType"),
        # PRC's blood typing (§3.4): Matched Donors shows it (§4.6, W21).
        "confirmedBloodType": donation.get("confirmedBloodType"),
        "requestBloodType": request.get("bloodType"),
        "urgency": request.get("urgency"),
        "hospitalName": request.get("hospitalName"),
        "status": OFFER_DONATED,
        "donatedOn": donation.get("collectionDate"),
        "donationType": donation.get("donationType"),
        "intervalAppliedMonths": donation.get("intervalAppliedMonths"),
        "intervalSource": donation.get("intervalSource"),
        "nextEligibleDonationDate": donation.get("nextEligibleDonationDate"),
        "donorCode": donor_code,
    }


def next_donor_code(counter: Optional[dict]) -> tuple[int, str]:
    """Same as nextDonorCode in the admin portal: DNR-0001, DNR-0002, ..."""
    last = (counter or {}).get("last")
    number = (int(last) if isinstance(last, (int, float)) and not isinstance(last, bool) else 0) + 1
    return number, f"DNR-{number:04d}"


def summary_after(request: dict, offers: list[dict]) -> dict:
    """request_summaries fields after a new response (units still wanted)."""
    q = stock.quantities(request, offers)
    return {
        "outstandingUnits": stock.donor_facing_units(request, q),
        "acceptingOffers": stock.accepting_offers(norm(request.get("status")), q, request),
    }
