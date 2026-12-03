"""Member IDs: BC-YYYY-NNNNNN, one per registered account, never changed.

- BC     Blood-Connect
- YYYY   the year the account was registered (Philippine time), so the
         sequence starts again at 000001 every 1 January
- NNNNNN the account's place in that year's sequence (1..999,999)

Requesters and donors share the same ID; becoming a donor changes nothing.

How an ID is assigned (one Firestore transaction, so all-or-nothing):
1. Read users/{uid}. If it already has a memberId, return it unchanged:
   retries and repeated calls are safe and never create a second ID.
2. Read member_id_counters/{year} and take lastSequence + 1. The number is
   never derived from how many user documents exist.
3. Claim member_ids/{memberId} with a create-only write. If that document
   already exists (e.g. a counter was edited by hand) the number is skipped,
   so an ID is never given out twice.
4. Write the new lastSequence, the claim and the four user fields together.

Counters and claims are never deleted, including when an account is
deleted, so a deleted account's number is never reused. Firestore rules let
no client write these collections or the users/{uid} member fields; only
this module (Admin SDK) does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Callable, Optional

from firebase_admin import firestore

from notifications.constants import PH_TZ

PREFIX = "BC"
MAX_SEQUENCE = 999_999
# How many already-claimed numbers to skip before giving up (counter far
# behind the claims means something is wrong; fail instead of guessing).
MAX_SKIPS = 50

USERS = "users"
COUNTERS = "member_id_counters"
CLAIMS = "member_ids"

MEMBER_FIELDS = ("memberId", "registrationYear", "memberSequence", "memberIdAssignedAt")

_PATTERN = re.compile(r"^BC-(\d{4})-(\d{6})$", re.ASCII)


class MemberIdError(Exception):
    """An ID could not be assigned. Nothing was written."""


class UserNotFound(MemberIdError):
    """users/{uid} does not exist yet (registration not finished)."""


class RegistrationDateUnknown(MemberIdError):
    """No trusted registration date, so the year cannot be chosen."""


class YearFull(MemberIdError):
    """All 999,999 numbers of the year are used."""


@dataclass(frozen=True)
class Assignment:
    member_id: str
    registration_year: Optional[int]
    member_sequence: Optional[int]
    # False when the user already had this ID (nothing was written).
    created: bool

    def body(self) -> dict:
        return {
            "memberId": self.member_id,
            "registrationYear": self.registration_year,
            "memberSequence": self.member_sequence,
            "created": self.created,
        }


def format_member_id(year: int, sequence: int) -> str:
    if not 1000 <= int(year) <= 9999:
        raise ValueError(f"Invalid registration year: {year}")
    if not 1 <= int(sequence) <= MAX_SEQUENCE:
        raise ValueError(f"Sequence out of range: {sequence}")
    return f"{PREFIX}-{int(year):04d}-{int(sequence):06d}"


def parse_member_id(value: Any) -> Optional[tuple[int, int]]:
    """(year, sequence) of a well-formed ID, else None."""
    match = _PATTERN.match(value) if isinstance(value, str) else None
    if not match or int(match[2]) == 0:
        return None
    return int(match[1]), int(match[2])


def registration_year(when: Any) -> Optional[int]:
    """Year in Philippine time of a datetime/date, else None."""
    if isinstance(when, datetime):
        aware = when if when.tzinfo else when.replace(tzinfo=timezone.utc)
        return aware.astimezone(PH_TZ).year
    if isinstance(when, date):
        return when.year
    return None


def _last_sequence(counter: Optional[dict]) -> int:
    value = (counter or {}).get("lastSequence")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(int(value), 0)


def _existing(data: dict) -> Optional[Assignment]:
    member_id = data.get("memberId")
    if not isinstance(member_id, str) or not member_id.strip():
        return None
    parsed = parse_member_id(member_id)
    year = data.get("registrationYear")
    sequence = data.get("memberSequence")
    return Assignment(
        member_id,
        year if isinstance(year, int) else (parsed[0] if parsed else None),
        sequence if isinstance(sequence, int) else (parsed[1] if parsed else None),
        created=False,
    )


def assign_in_transaction(transaction, db, uid: str,
                          registered_at: Optional[datetime] = None) -> Assignment:
    """The body of the assignment transaction (see module docstring).

    All reads happen before any write, as Firestore transactions require.
    `registered_at` is the trusted registration time (Firebase Auth creation
    time); users/{uid}.createdAt is used only when it is missing.
    """
    user_ref = db.collection(USERS).document(uid)
    snapshot = user_ref.get(transaction=transaction)
    if not snapshot.exists:
        raise UserNotFound(f"users/{uid} does not exist.")
    data = snapshot.to_dict() or {}

    existing = _existing(data)
    if existing is not None:
        return existing  # never overwritten

    year = registration_year(registered_at) or registration_year(data.get("createdAt"))
    if year is None:
        raise RegistrationDateUnknown(f"No registration date for {uid}.")

    counter_ref = db.collection(COUNTERS).document(str(year))
    counter = counter_ref.get(transaction=transaction)
    sequence = _last_sequence(counter.to_dict() if counter.exists else None)

    for _ in range(MAX_SKIPS + 1):
        sequence += 1
        if sequence > MAX_SEQUENCE:
            raise YearFull(f"No Member IDs left for {year}.")
        member_id = format_member_id(year, sequence)
        claim_ref = db.collection(CLAIMS).document(member_id)
        if not claim_ref.get(transaction=transaction).exists:
            break
    else:
        raise MemberIdError(f"Counter for {year} is behind its claimed IDs; check it.")

    transaction.set(counter_ref, {
        "year": year,
        "lastSequence": sequence,
        "updatedAt": firestore.SERVER_TIMESTAMP,
    }, merge=True)
    # create(): fails the whole transaction if the ID was claimed meanwhile.
    transaction.create(claim_ref, {
        "uid": uid,
        "memberId": member_id,
        "year": year,
        "sequence": sequence,
        "assignedAt": firestore.SERVER_TIMESTAMP,
    })
    transaction.update(user_ref, {
        "memberId": member_id,
        "registrationYear": year,
        "memberSequence": sequence,
        "memberIdAssignedAt": firestore.SERVER_TIMESTAMP,
    })
    return Assignment(member_id, year, sequence, created=True)


# run(fn) runs fn(transaction) in a transaction, retrying on contention.
TransactionRunner = Callable[[Callable[[Any], Assignment]], Assignment]


def firestore_runner(db) -> TransactionRunner:
    def run(fn):
        return firestore.transactional(fn)(db.transaction())
    return run


class MemberIdService:
    def __init__(self, db, run_in_transaction: Optional[TransactionRunner] = None,
                 auth_created_at: Optional[Callable[[str], Optional[datetime]]] = None):
        self._db = db
        self._run = run_in_transaction or firestore_runner(db)
        self._auth_created_at = auth_created_at

    def assign(self, uid: str, registered_at: Optional[datetime] = None) -> Assignment:
        """The user's Member ID, assigning the next one if they have none."""
        if not uid:
            raise UserNotFound("No user.")
        # Fast path: most calls come from users who already have an ID.
        snapshot = self._db.collection(USERS).document(uid).get()
        if snapshot.exists:
            existing = _existing(snapshot.to_dict() or {})
            if existing is not None:
                return existing
        if registered_at is None and self._auth_created_at is not None:
            registered_at = self._auth_created_at(uid)
        return self._run(lambda transaction: assign_in_transaction(
            transaction, self._db, uid, registered_at))
