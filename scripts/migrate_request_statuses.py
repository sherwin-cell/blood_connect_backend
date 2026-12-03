"""Store the Official Workflow status on existing blood requests: the
legacy values "active" and "matched" become "approved" (Official Workflow
§2: Pending Review, Approved, Cancellation Requested, Ready for Pickup,
Fulfilled, Cancelled, Rejected). Their request_summaries entries follow.

The notification worker ignores these changes (moving between open statuses
is not news), so nobody is notified. A request under cancellation review
keeps its status; only its saved previousStatus is updated.

Orphan summaries (request_summaries whose blood request no longer exists,
e.g. deleted in the Firebase console) are removed: donors must not see or
respond to a request that is gone.

Dry run by default (prints what would change). Write with --apply:

    venv\\Scripts\\python.exe scripts/migrate_request_statuses.py
    venv\\Scripts\\python.exe scripts/migrate_request_statuses.py --apply
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LEGACY = ("active", "matched")
APPROVED = "approved"


def norm(value) -> str:
    return str(value or "").strip().lower()


def request_changes(request: dict) -> dict:
    """Fields to set on one blood request (empty when nothing to do)."""
    changes = {}
    if norm(request.get("status")) in LEGACY:
        changes["status"] = APPROVED
    cancellation = request.get("cancellationRequest")
    if isinstance(cancellation, dict):
        if norm(cancellation.get("previousStatus")) in LEGACY:
            changes["cancellationRequest.previousStatus"] = APPROVED
        if norm(cancellation.get("previousSummaryStatus")) in LEGACY:
            changes["cancellationRequest.previousSummaryStatus"] = APPROVED
    return changes


def summary_changes(summary: dict) -> dict:
    return {"status": APPROVED} if norm(summary.get("status")) in LEGACY else {}


def main(apply: bool) -> None:
    from firebase_config import initialize_firebase  # needs credentials

    db = initialize_firebase()
    request_ids = set()
    updated_requests = 0
    for snap in db.collection("blood_requests").stream():
        request_ids.add(snap.id)
        changes = request_changes(snap.to_dict() or {})
        if not changes:
            continue
        updated_requests += 1
        print(f"blood_requests/{snap.id}: {changes}")
        if apply:
            snap.reference.update(changes)

    updated_summaries = removed = 0
    for snap in db.collection("request_summaries").stream():
        if snap.id not in request_ids:
            removed += 1
            print(f"request_summaries/{snap.id}: <remove orphan summary: its blood request no longer exists>")
            if apply:
                snap.reference.delete()
            continue
        changes = summary_changes(snap.to_dict() or {})
        if not changes:
            continue
        updated_summaries += 1
        print(f"request_summaries/{snap.id}: {changes}")
        if apply:
            snap.reference.update(changes)

    verb = "done" if apply else "would happen (dry run)"
    print(f"{updated_requests} request(s) updated, {updated_summaries} summary(ies) updated, "
          f"{removed} orphan summary(ies) removed: {verb}.")


if __name__ == "__main__":
    main(apply="--apply" in sys.argv[1:])
