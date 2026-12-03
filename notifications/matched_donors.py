"""Matched Donors projection (Official Workflow §4.6, §9; W21, decision D8).

The requester's Matched Donors screen shows only the donors assigned to
their own approved request: an anonymised donor code, blood type and the
matching or donation status. Requesters cannot read `offers` (they hold the
donor's account ID and offers PRC never confirmed), so this module copies
just those fields onto the request:

  blood_requests/{id}.matchedDonors = [
      {"code": "DNR-0023" | None, "bloodType": "A+",
       "bloodTypeConfirmed": true | false,   # PRC's blood typing (W21)
       "status": "matched" | "donated",
       "confirmedAt": <timestamp|None>, "donatedAt": <timestamp|None>}, ...]
  blood_requests/{id}.pendingDonorResponses = <int>   # offers waiting for PRC

Recomputed from all of the request's offers whenever one changes (PRC
confirms, records a donation, declines, a cancellation closes offers, a
donor withdraws or the backend assigns a code), so it never drifts. Only
the backend writes these fields (firestore.rules forbid clients).
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

from .constants import OfferStatus

log = logging.getLogger(__name__)

MATCHED_DONORS = "matchedDonors"
PENDING_RESPONSES = "pendingDonorResponses"

MATCHED = "matched"
DONATED = "donated"

_CONFIRMED = (OfferStatus.APPROVED, OfferStatus.LEGACY_ACCEPTED, OfferStatus.DONATED)


def _norm(value) -> str:
    return str(value or "").strip().lower()


def _code(value) -> Optional[str]:
    """A stored PRC code (DNR-0001...), never one made up here."""
    code = str(value or "").strip().upper()
    digits = code[4:]
    return code if code.startswith("DNR-") and len(digits) >= 4 and digits.isdigit() else None


def _blood_type(data: dict) -> str:
    """The PRC-confirmed type of the donation (Official Workflow §4.6), else
    the type on an older offer."""
    value = str(data.get("confirmedBloodType") or data.get("donorBloodType")
                or data.get("requestBloodType") or "").strip().upper()
    return value or "—"


def project(offers: Iterable[dict]) -> dict:
    """The two request fields for these offer documents (data only)."""
    donors = []
    pending = 0
    for data in offers:
        status = _norm(data.get("status"))
        if status == OfferStatus.PENDING:
            pending += 1
        if status not in _CONFIRMED:
            continue
        donors.append({
            "code": _code(data.get("donorCode")),
            "bloodType": _blood_type(data),
            "bloodTypeConfirmed": bool(str(data.get("confirmedBloodType") or "").strip()),
            "status": DONATED if status == OfferStatus.DONATED else MATCHED,
            # A donor's chosen donation has no PRC confirmation step: it is
            # matched when the donor responded.
            "confirmedAt": data.get("approvedAt") or (data.get("createdAt") if data.get("donationId") else None),
            "donatedAt": data.get("donatedAt") if status == OfferStatus.DONATED else None,
        })
    # Earliest confirmed first; unknown dates last; then by code for a stable order.
    donors.sort(key=lambda d: (d["confirmedAt"] is None,
                               d["confirmedAt"].timestamp() if d["confirmedAt"] else 0,
                               d["code"] or ""))
    return {MATCHED_DONORS: donors, PENDING_RESPONSES: pending}


def sync(db, request_id: str) -> bool:
    """Rewrite the request's projection from its offers. True if it changed."""
    request_ref = db.collection("blood_requests").document(request_id)
    snapshot = request_ref.get()
    if not snapshot.exists:
        return False
    offers = [o.to_dict() or {} for o in request_ref.collection("offers").stream()]
    fields = project(offers)
    current = snapshot.to_dict() or {}
    if all(current.get(key) == value for key, value in fields.items()):
        return False
    request_ref.update(fields)
    return True
