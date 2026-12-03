"""Request numbers: BR-YYYY-NNNNNN, one per blood request, never changed.

- BR     Blood Request
- YYYY   the year the request was created (Philippine time), so the
         sequence starts again at 000001 every 1 January
- NNNNNN the request's place in that year's sequence (1..999,999)

Shown to the requester, to PRC and on the donor card ("System Request ID",
Official Workflow §4.3). It identifies the request only: it says nothing
about the requester (unlike the Member ID, which identifies a person).

How a number is assigned (one Firestore transaction, so all-or-nothing),
the same way as Member IDs (members/member_id.py):
1. Read blood_requests/{id}. If it already has a requestNumber, return it
   unchanged: retries and repeated calls never create a second number.
2. Read request_number_counters/{year} and take lastSequence + 1.
3. Claim request_numbers/{number} with a create-only write. If it already
   exists the number is skipped, so a number is never given out twice.
4. Write the counter, the claim and the request fields together, and copy
   the number to request_summaries/{id} when PRC already published one.

The notification worker assigns a number to every request that has none
(new requests, and older ones the first time the worker sees them, oldest
first). Counters and claims are never deleted. Firestore rules let no
client write these collections or the request fields; only this module
(Admin SDK) does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from firebase_admin import firestore

from members.member_id import registration_year

PREFIX = "BR"
MAX_SEQUENCE = 999_999
# How many already-claimed numbers to skip before giving up.
MAX_SKIPS = 50

REQUESTS = "blood_requests"
SUMMARIES = "request_summaries"
COUNTERS = "request_number_counters"
CLAIMS = "request_numbers"

REQUEST_NUMBER_FIELDS = (
    "requestNumber", "requestYear", "requestSequence", "requestNumberAssignedAt",
)

_PATTERN = re.compile(r"^BR-(\d{4})-(\d{6})$", re.ASCII)


class RequestNumberError(Exception):
    """A number could not be assigned. Nothing was written."""


class YearFull(RequestNumberError):
    """All 999,999 numbers of the year are used."""


@dataclass(frozen=True)
class Assignment:
    request_number: str
    # False when the request already had this number (nothing was written).
    created: bool


def format_request_number(year: int, sequence: int) -> str:
    if not 1000 <= int(year) <= 9999:
        raise ValueError(f"Invalid year: {year}")
    if not 1 <= int(sequence) <= MAX_SEQUENCE:
        raise ValueError(f"Sequence out of range: {sequence}")
    return f"{PREFIX}-{int(year):04d}-{int(sequence):06d}"


def parse_request_number(value: Any) -> Optional[tuple[int, int]]:
    """(year, sequence) of a well-formed number, else None."""
    match = _PATTERN.match(value) if isinstance(value, str) else None
    if not match or int(match[2]) == 0:
        return None
    return int(match[1]), int(match[2])


def has_request_number(data: Optional[dict]) -> bool:
    return parse_request_number((data or {}).get("requestNumber")) is not None


def _last_sequence(counter: Optional[dict]) -> int:
    value = (counter or {}).get("lastSequence")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(int(value), 0)


def assign_in_transaction(transaction, db, request_id: str,
                          now: Optional[datetime] = None) -> Optional[Assignment]:
    """The body of the assignment transaction (see module docstring).

    All reads happen before any write, as Firestore transactions require.
    Returns None when the request no longer exists.
    """
    request_ref = db.collection(REQUESTS).document(request_id)
    snapshot = request_ref.get(transaction=transaction)
    if not snapshot.exists:
        return None
    data = snapshot.to_dict() or {}
    if has_request_number(data):
        return Assignment(data["requestNumber"], created=False)  # never overwritten

    year = registration_year(data.get("createdAt")) or registration_year(
        now or datetime.now(timezone.utc))

    counter_ref = db.collection(COUNTERS).document(str(year))
    counter = counter_ref.get(transaction=transaction)
    sequence = _last_sequence(counter.to_dict() if counter.exists else None)

    for _ in range(MAX_SKIPS + 1):
        sequence += 1
        if sequence > MAX_SEQUENCE:
            raise YearFull(f"No request numbers left for {year}.")
        number = format_request_number(year, sequence)
        claim_ref = db.collection(CLAIMS).document(number)
        if not claim_ref.get(transaction=transaction).exists:
            break
    else:
        raise RequestNumberError(f"Counter for {year} is behind its claimed numbers; check it.")

    summary_ref = db.collection(SUMMARIES).document(request_id)
    summary_exists = summary_ref.get(transaction=transaction).exists

    transaction.set(counter_ref, {
        "year": year,
        "lastSequence": sequence,
        "updatedAt": firestore.SERVER_TIMESTAMP,
    }, merge=True)
    # create(): fails the whole transaction if the number was claimed meanwhile.
    transaction.create(claim_ref, {
        "requestId": request_id,
        "requestNumber": number,
        "year": year,
        "sequence": sequence,
        "assignedAt": firestore.SERVER_TIMESTAMP,
    })
    transaction.update(request_ref, {
        "requestNumber": number,
        "requestYear": year,
        "requestSequence": sequence,
        "requestNumberAssignedAt": firestore.SERVER_TIMESTAMP,
    })
    if summary_exists:
        transaction.update(summary_ref, {"requestNumber": number})
    return Assignment(number, created=True)


# run(fn) runs fn(transaction) in a transaction, retrying on contention.
TransactionRunner = Callable[[Callable[[Any], Optional[Assignment]]], Optional[Assignment]]


def firestore_runner(db) -> TransactionRunner:
    def run(fn):
        return firestore.transactional(fn)(db.transaction())
    return run


class RequestNumberService:
    def __init__(self, db, run_in_transaction: Optional[TransactionRunner] = None):
        self._db = db
        self._run = run_in_transaction or firestore_runner(db)

    def assign(self, request_id: str) -> Optional[Assignment]:
        """The request's number, assigning the next one if it has none."""
        if not request_id:
            return None
        return self._run(lambda transaction: assign_in_transaction(
            transaction, self._db, request_id))
