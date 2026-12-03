"""Bring existing request_summaries in line with the donor card (Official
Workflow §4.3, W18): remove the blood component and add generalLocation /
neededByTime from the request.

Dry run by default (prints what would change). Write with --apply:

    venv\\Scripts\\python.exe scripts/backfill_request_summaries.py
    venv\\Scripts\\python.exe scripts/backfill_request_summaries.py --apply
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from firebase_admin import firestore  # noqa: E402

from prc_stock.service import general_location  # noqa: E402


def summary_changes(summary: dict, request: dict) -> dict:
    """Fields to set on one summary (firestore.DELETE_FIELD removes)."""
    changes: dict = {}
    if "component" in summary:
        changes["component"] = firestore.DELETE_FIELD
    location = general_location(request)
    if location and summary.get("generalLocation") != location:
        changes["generalLocation"] = location
    time = str(request.get("neededByTime") or "").strip()
    if time and summary.get("neededByTime") != time:
        changes["neededByTime"] = time
    return changes


def main(apply: bool) -> None:
    from firebase_config import initialize_firebase  # needs credentials

    db = initialize_firebase()

    changed = 0
    for snap in db.collection("request_summaries").stream():
        request_snap = db.collection("blood_requests").document(snap.id).get()
        if not request_snap.exists:
            # Orphan: removed by scripts/migrate_request_statuses.py.
            print(f"{snap.id}: skipped (orphan summary; its blood request no longer exists)")
            continue
        changes = summary_changes(snap.to_dict() or {}, request_snap.to_dict() or {})
        if not changes:
            continue
        changed += 1
        shown = {k: ("<delete>" if v is firestore.DELETE_FIELD else v) for k, v in changes.items()}
        print(f"{snap.id}: {shown}")
        if apply:
            snap.reference.update(changes)
    print(f"{changed} summary(ies) {'updated' if apply else 'would change (dry run)'}.")


if __name__ == "__main__":
    main(apply="--apply" in sys.argv[1:])
