"""Phase 6 of donation-first matching: close the old "I can donate" pledges.

Before donation-first matching (Official Workflow §4.4-§4.5) donors pledged
on a request ("I can donate") and PRC approved the pledge. Those offers are
not tied to any donation PRC collected, so they cannot be used any more:

- a pledge still pending or approved (or the older "accepted") is closed as
  withdrawn, with a reason the donor sees, and stops counting toward the
  request;
- a pledge PRC already marked donated is real donation history and is kept;
- responses with donated blood (source "donation") are never touched.

Each request whose pledges were closed gets its request_summaries entry
recounted (units still wanted for donors, and whether it accepts responses),
the same way responding with a donation does.

Nobody is notified: the worker only reacts to PRC decisions on offers, not
to a donor-side withdrawal.

Dry run by default (prints what would change). Write with --apply:

    venv\\Scripts\\python.exe scripts/close_legacy_pledges.py
    venv\\Scripts\\python.exe scripts/close_legacy_pledges.py --apply
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OPEN_PLEDGE = ("pending", "approved", "accepted")
REASON = "Replaced by donation-first matching: respond with your donated blood instead."


def norm(value) -> str:
    return str(value or "").strip().lower()


def is_open_pledge(offer: dict) -> bool:
    """An old pledge that still counts: not a donation response, not closed."""
    return norm(offer.get("source")) != "donation" and norm(offer.get("status")) in OPEN_PLEDGE


def remaining_offers(offers: list[dict]) -> list[dict]:
    """The request's offers as they will be once its open pledges are closed
    (`offers` = [{"id", "status", ...}])."""
    return [
        {**o, "status": "withdrawn"} if is_open_pledge(o) else o
        for o in offers
    ]


def main(apply: bool) -> None:
    from firebase_admin import firestore

    from donations.model import summary_after
    from firebase_config import initialize_firebase  # needs credentials

    db = initialize_firebase()

    by_request: dict[str, list] = defaultdict(list)
    for snap in db.collection_group("offers").stream():
        parent = snap.reference.parent.parent
        if parent is None or parent.parent.id != "blood_requests":
            continue
        by_request[parent.id].append(snap)

    closed = kept_donated = summaries = 0
    for request_id, snaps in sorted(by_request.items()):
        offers = [{"id": s.id, **(s.to_dict() or {})} for s in snaps]
        to_close = [s for s, o in zip(snaps, offers) if is_open_pledge(o)]
        kept_donated += sum(
            1 for o in offers
            if norm(o.get("source")) != "donation" and norm(o.get("status")) == "donated"
        )
        if not to_close:
            continue
        for snap, offer in ((s, o) for s, o in zip(snaps, offers) if is_open_pledge(o)):
            closed += 1
            print(f"blood_requests/{request_id}/offers/{snap.id}: "
                  f"{norm(offer.get('status'))} -> withdrawn")
            if apply:
                snap.reference.update({
                    "status": "withdrawn",
                    "withdrawReason": REASON,
                    "withdrawnAt": firestore.SERVER_TIMESTAMP,
                    "closedByMigration": "legacy_pledges",
                    "updatedAt": firestore.SERVER_TIMESTAMP,
                })

        request_snap = db.collection("blood_requests").document(request_id).get()
        summary_ref = db.collection("request_summaries").document(request_id)
        if not request_snap.exists or not summary_ref.get().exists:
            continue
        fields = summary_after(request_snap.to_dict() or {}, remaining_offers(offers))
        summaries += 1
        print(f"request_summaries/{request_id}: {fields}")
        if apply:
            summary_ref.update({**fields, "updatedAt": firestore.SERVER_TIMESTAMP})

    verb = "done" if apply else "would happen (dry run)"
    print(f"{closed} open pledge(s) closed, {summaries} summary(ies) recounted, "
          f"{kept_donated} donated pledge(s) kept as history: {verb}.")


if __name__ == "__main__":
    main(apply="--apply" in sys.argv[1:])
