"""PRC stock fields on blood_requests/{id} (no Firestore access; also used by
the notification worker).

    prcStock: {                    latest notice
        reservedUnits, pickupInstructions, notifiedAt, notifiedBy,
        noticeCount, chatMessageSent
    }
    prcStockNotices: [             every notice, oldest first (admin timeline)
        {reservedUnits, pickupInstructions, notifiedAt, notifiedBy, approvedRequest}
    ]

Both are written by the backend only; firestore.rules keep requesters from
changing them. The status keeps its usual values: a pending request becomes
"active" (approved) when PRC reserves stock for it.

Step 4 (Ready for Pickup, partial fulfillment): the admin portal records
releases and per-offer donor collections on the request (fulfillment,
donorCollections, pickup, fulfillmentLog, fulfillmentRevision). The
quantities below mirror blood-connect-admin src/services/firestore/
fulfillment.js and are checked against the same table
(tests/fixtures/fulfillment_cases.json). Every requested unit sits in
exactly one place: released from stock (Rs) or donors (Rd), reserved stock
(S), allocated-not-released donor units, 1 expected unit per collected offer
PRC has not assessed, confirmed donors not collected (Cc), or still needed.
"""

from __future__ import annotations

from typing import Any

PENDING = "pending"
READY_FOR_PICKUP = "ready_for_pickup"
OPEN = ("approved", "active", "matched", READY_FOR_PICKUP)
# Statuses whose donor summary accepts offers (when donors are still needed).
ACCEPTING = ("approved", "active", READY_FOR_PICKUP)
LEGACY_ARCHIVED = "archived"


def norm(value: Any) -> str:
    return str(value or "").strip().lower()


def status_of(request: dict) -> str:
    return norm(request.get("status")) or PENDING


def units_needed(request: dict) -> int:
    """Same as unitsNeededOf in the admin portal."""
    try:
        value = int(request.get("unitsRequired") or request.get("unitsNeeded") or 1)
    except (TypeError, ValueError):
        value = 1
    return max(1, value)


def reserved_units(request: dict) -> int:
    stock = request.get("prcStock")
    if not isinstance(stock, dict):
        return 0
    try:
        return max(0, int(stock.get("reservedUnits") or 0))
    except (TypeError, ValueError):
        return 0


def _count(value: Any) -> int:
    """A stored count: a whole number of 0 or more, anything else is 0."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def fulfillment_of(request: dict) -> tuple[int, int]:
    """(releasedFromStock, releasedFromDonors)."""
    f = request.get("fulfillment")
    if not isinstance(f, dict):
        return 0, 0
    return _count(f.get("releasedFromStock")), _count(f.get("releasedFromDonors"))


def released_units(request: dict) -> int:
    rs, rd = fulfillment_of(request)
    return rs + rd


def collections_of(request: dict) -> dict:
    raw = request.get("donorCollections")
    if not isinstance(raw, dict):
        return {}
    out = {}
    for offer_id, c in raw.items():
        if not isinstance(c, dict):
            continue
        out[offer_id] = {k: _count(c.get(k)) for k in (
            "usableUnits", "unusableUnits", "allocatedUnits", "readyUnits", "releasedUnits")}
    return out


def ready_stock(request: dict) -> int:
    pickup = request.get("pickup")
    return _count(pickup.get("fromStock")) if isinstance(pickup, dict) else 0


def outstanding_units(request: dict) -> int:
    """Units not released and not covered by reserved PRC stock: what must
    still come from donors (Chapter 1: "matching applies to the outstanding
    units"). Both kinds of release count: N - S - Rs - Rd. Same as
    outstandingUnitsOf in the admin portal."""
    return max(0, units_needed(request) - reserved_units(request) - released_units(request))


def quantities(request: dict, offers: list) -> dict:
    """All Step 4 quantities; `offers` = [{"id", "status"}]. Same as
    quantities() in the admin portal's fulfillment.js."""
    n = units_needed(request)
    s = reserved_units(request)
    rs, rd = fulfillment_of(request)
    collections = collections_of(request)
    cc = unassessed = 0
    for offer in offers:
        status = norm(offer.get("status"))
        # Each offer has one status, so confirmed and collected never overlap.
        if status in ("approved", "accepted"):
            cc += 1
        elif status == "donated" and offer.get("id") not in collections:
            unassessed += 1
    allocated_total = sum(c["allocatedUnits"] for c in collections.values())
    allocated_open = sum(c["allocatedUnits"] - c["releasedUnits"] for c in collections.values())
    ready_donor = sum(c["readyUnits"] for c in collections.values())
    outstanding = max(0, n - s - rs - rd)
    coverage = cc + unassessed + allocated_open
    return {
        "N": n, "S": s, "Rs": rs, "Rd": rd, "Cc": cc, "unassessed": unassessed,
        "allocatedTotal": allocated_total, "allocatedOpen": allocated_open,
        "coverage": coverage, "readyStock": ready_stock(request), "readyDonor": ready_donor,
        "remaining": max(0, n - rs - rd), "outstanding": outstanding,
        "stillNeeded": max(0, outstanding - coverage),
    }


# --- Donor matching authorization (Official Workflow §2.2 B, §4.1 #4) ------
#
# blood_requests/{id}.donorMatching = {
#     status: "not_authorized" | "authorized",
#     units, note, authorizedBy, authorizedAt, updatedAt   (when authorized)
# }
# Approving a request no longer opens it to donors: PRC first checks its
# stock, then may authorize donor matching for the outstanding units.
# Requests approved before this field existed have no donorMatching and
# stay open to donors as they were (legacy).

MATCHING_AUTHORIZED = "authorized"
MATCHING_NOT_AUTHORIZED = "not_authorized"


def matching_authorized(request: dict) -> bool:
    """True once PRC authorized donor matching (or for legacy requests)."""
    matching = request.get("donorMatching")
    if not isinstance(matching, dict):
        return True
    return norm(matching.get("status")) == MATCHING_AUTHORIZED


def authorized_units(request: dict):
    """The units PRC authorized donor matching for, or None (no limit:
    legacy requests, or not authorized)."""
    matching = request.get("donorMatching")
    if not isinstance(matching, dict) or norm(matching.get("status")) != MATCHING_AUTHORIZED:
        return None
    units = matching.get("units")
    return units if isinstance(units, int) and not isinstance(units, bool) and units > 0 else None


def donor_facing_units(request: dict, q: dict) -> int:
    """Units donors are asked for: the outstanding units, capped at what PRC
    authorized (request_summaries.outstandingUnits)."""
    cap = authorized_units(request)
    return q["outstanding"] if cap is None else min(cap, q["outstanding"])


def donor_units_wanted(request: dict, q: dict) -> int:
    """Units still wanted from new donors: 0 until matching is authorized."""
    if not matching_authorized(request):
        return 0
    return max(0, donor_facing_units(request, q) - q["coverage"])


def accepting_offers(status: str, q: dict, request: dict = None) -> bool:
    """request_summaries.acceptingOffers: open to donors, matching authorized
    and units still wanted. Without `request` only the quantities count (the
    shared fulfillment_cases.json table)."""
    wanted = q["stillNeeded"] if request is None else donor_units_wanted(request, q)
    return norm(status) in ACCEPTING and wanted > 0


def reservation_limits(request: dict, offers: list) -> tuple[int, int]:
    """(min, max) units for a new PRC stock notice, which replaces
    prcStock.reservedUnits: Rs + S + allocated donor units may not exceed N,
    and the reservation cannot drop below stock already marked ready.
    (0, 0) when no reservation is possible."""
    q = quantities(request, offers)
    high = max(0, q["N"] - q["Rs"] - q["allocatedTotal"])
    return (0 if high == 0 else max(1, q["readyStock"])), high


def has_committed_blood(request: dict, offers: list) -> bool:
    """Step 4 decision 3: the expiration job skips requests with confirmed
    or collected donors, a current PRC reservation, Ready for Pickup, or
    released or allocated units; PRC reviews them instead."""
    if status_of(request) == READY_FOR_PICKUP:
        return True
    if reserved_units(request) > 0 or released_units(request) > 0:
        return True
    if any(c["allocatedUnits"] > 0 for c in collections_of(request).values()):
        return True
    return any(norm(o.get("status")) in ("approved", "accepted", "donated") for o in offers)


def covered_by_prc_stock(request: dict) -> bool:
    """PRC reserved every unit, so no donors need to be alerted."""
    return outstanding_units(request) == 0


def is_archived(request: dict) -> bool:
    return request.get("archived") is True or status_of(request) == LEGACY_ARCHIVED
