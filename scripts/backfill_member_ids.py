"""Give Member IDs (BC-YYYY-NNNNNN) to existing users who have none.

Safe to run more than once:
- Only users without a memberId are touched; an existing ID is never
  overwritten (each assignment re-checks inside its own transaction).
- Numbers continue from member_id_counters/{year}.lastSequence; counters
  are never reset or lowered, and already-claimed IDs are skipped.
- The registration year comes from the Firebase Auth account creation time,
  else users/{uid}.createdAt (Philippine time). Users with neither are
  listed and skipped, unless --fallback-year says which year to use.
- Oldest accounts first, so numbers follow registration order within the
  users being backfilled. PRC admin accounts are skipped unless
  --include-admins.

Dry run by default (a preview of the IDs that would be given); pass
--apply to write. Never run automatically.

    python scripts/backfill_member_ids.py                       # preview
    python scripts/backfill_member_ids.py --apply               # write
    python scripts/backfill_member_ids.py --fallback-year 2025  # undated users -> 2025
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from members.member_id import (  # noqa: E402
    COUNTERS,
    MAX_SEQUENCE,
    MemberIdError,
    MemberIdService,
    _existing,
    _last_sequence,
    format_member_id,
    registration_year,
)


@dataclass(frozen=True)
class Candidate:
    uid: str
    registered_at: Optional[datetime]  # trusted Auth time, else createdAt
    source: str  # "auth", "createdAt" or "missing"


@dataclass(frozen=True)
class Planned:
    uid: str
    year: Optional[int]
    preview_id: Optional[str]  # None when skipped
    note: str


def needs_member_id(data: dict, include_admins: bool = False) -> bool:
    if _existing(data) is not None:
        return False
    return include_admins or data.get("role") != "admin"


def plan_backfill(candidates: Iterable[Candidate], counters: dict,
                  fallback_year: Optional[int] = None) -> list[Planned]:
    """Preview of what --apply would assign, oldest registrations first.

    `counters` maps year -> current lastSequence. Only a preview: the real
    numbers come from the transactions, so registrations happening during
    the run can shift them.
    """
    far_future = datetime.max.replace(tzinfo=timezone.utc)
    ordered = sorted(candidates, key=lambda c: (c.registered_at or far_future, c.uid))
    next_sequence = {int(year): int(last) for year, last in counters.items()}
    plan = []
    for candidate in ordered:
        year = registration_year(candidate.registered_at)
        note = f"registered {candidate.registered_at:%Y-%m-%d} ({candidate.source})" \
            if candidate.registered_at else ""
        if year is None:
            if fallback_year is None:
                plan.append(Planned(candidate.uid, None, None,
                                    "SKIPPED: no registration date (use --fallback-year)"))
                continue
            year, note = fallback_year, f"no registration date; --fallback-year {fallback_year}"
        sequence = next_sequence.get(year, 0) + 1
        if sequence > MAX_SEQUENCE:
            plan.append(Planned(candidate.uid, year, None, f"SKIPPED: {year} is full"))
            continue
        next_sequence[year] = sequence
        plan.append(Planned(candidate.uid, year, format_member_id(year, sequence), note))
    return plan


def _auth_times(uids: list[str]) -> dict:
    from firebase_admin import auth

    times = {}
    for start in range(0, len(uids), 100):  # get_users takes at most 100
        batch = [auth.UidIdentifier(uid) for uid in uids[start:start + 100]]
        for user in auth.get_users(batch).users:
            millis = user.user_metadata.creation_timestamp
            if millis:
                times[user.uid] = datetime.fromtimestamp(millis / 1000, tz=timezone.utc)
    return times


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write the Member IDs")
    parser.add_argument("--fallback-year", type=int, default=None,
                        help="registration year for users with no known registration date")
    parser.add_argument("--include-admins", action="store_true",
                        help="also give PRC admin accounts a Member ID")
    parser.add_argument("--key", default="serviceAccountKey.json",
                        help="service account key (default: serviceAccountKey.json)")
    args = parser.parse_args()
    if args.fallback_year is not None and not 2000 <= args.fallback_year <= 9999:
        parser.error("--fallback-year must be a four-digit year")

    import firebase_admin
    from firebase_admin import credentials, firestore

    firebase_admin.initialize_app(credentials.Certificate(args.key))
    db = firestore.client()

    users = {snap.id: snap.to_dict() or {} for snap in db.collection("users").stream()}
    missing = [uid for uid, data in users.items() if needs_member_id(data, args.include_admins)]
    auth_times = _auth_times(missing)
    candidates = []
    for uid in missing:
        created = users[uid].get("createdAt")
        if uid in auth_times:
            candidates.append(Candidate(uid, auth_times[uid], "auth"))
        elif isinstance(created, datetime):
            candidates.append(Candidate(uid, created, "createdAt"))
        else:
            candidates.append(Candidate(uid, None, "missing"))

    counters = {}
    for snap in db.collection(COUNTERS).stream():
        counters[snap.id] = _last_sequence(snap.to_dict())
    print(f"{len(users)} user(s); {len(missing)} without a Member ID. "
          f"Current counters: {counters or 'none'}")

    plan = plan_backfill(candidates, counters, args.fallback_year)
    by_uid = {c.uid: c for c in candidates}
    service = MemberIdService(db)
    assigned = skipped = failed = 0
    for item in plan:
        if item.preview_id is None:
            skipped += 1
            print(f"  {item.uid}: {item.note}")
            continue
        if not args.apply:
            print(f"  {item.uid}: would get {item.preview_id}  [{item.note}]")
            continue
        candidate = by_uid[item.uid]
        when = candidate.registered_at or datetime(item.year, 7, 1, tzinfo=timezone.utc)
        try:
            result = service.assign(item.uid, registered_at=when)
        except MemberIdError as error:
            failed += 1
            print(f"  {item.uid}: FAILED ({error})")
            continue
        assigned += result.created
        state = "assigned" if result.created else "already had"
        print(f"  {item.uid}: {state} {result.member_id}")

    if args.apply:
        print(f"Assigned {assigned}, skipped {skipped}, failed {failed}.")
    else:
        print(f"Dry run: would assign {len(plan) - skipped}, skip {skipped}. "
              "Run with --apply to write.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
