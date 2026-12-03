"""Detect lifecycle events from Firestore document changes.

Pure functions only (no Firestore access) so they can be unit tested.
`detect()` compares a document before and after a change and returns the
events that happened. `before` is None for a document the worker has not seen
yet: either a newly created document, or one seen for the first time in the
listener's initial snapshot (the worker filters those by time, see worker.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from .constants import (
    DonorStatus,
    IdVerificationStatus,
    OfferStatus,
    RequestStatus,
)

# Collections the worker watches.
DONORS = "donors"
REQUESTS = "blood_requests"
OFFERS = "offers"
MESSAGES = "messages"
ID_VERIFICATIONS = "id_verifications"
ANNOUNCEMENTS = "announcements"
DONATIONS = "donations"


class Kind:
    """Internal event names. Each maps to a handler in worker.py."""

    DONOR_APPLICATION_REVIEWED = "donor_application_reviewed"
    DONOR_APPOINTMENT_CHANGED = "donor_appointment_changed"
    # PRC confirmed or declined the applicant's cancellation request (W12).
    DONOR_CANCELLATION_DECIDED = "donor_cancellation_decided"
    # PRC confirmed or declined an active donor's request to stop donating.
    DONOR_WITHDRAWAL_DECIDED = "donor_withdrawal_decided"
    DONOR_VISIT_RECORDED = "donor_visit_recorded"
    # PRC marked a recorded donation available for matching, or not usable.
    DONATION_AVAILABILITY_CHANGED = "donation_availability_changed"
    OFFER_NOT_USED = "offer_not_used"
    REQUEST_SUBMITTED = "request_submitted"
    REQUEST_APPROVED = "request_approved"
    REQUEST_REJECTED = "request_rejected"
    REQUEST_FULFILLED = "request_fulfilled"
    REQUEST_CANCELLED = "request_cancelled"
    REQUEST_EXPIRED = "request_expired"
    REQUEST_CANCELLATION_DECLINED = "request_cancellation_declined"
    # PRC authorized donor matching for the outstanding units (§2.2 B).
    DONOR_MATCHING_AUTHORIZED = "donor_matching_authorized"
    # Step 4: one per new fulfillmentLog entry the requester should hear about.
    REQUEST_FULFILLMENT_LOGGED = "request_fulfillment_logged"
    OFFER_CREATED = "offer_created"
    OFFER_APPROVED = "offer_approved"
    OFFER_REJECTED = "offer_rejected"
    OFFER_DONATED = "offer_donated"
    CHAT_MESSAGE = "chat_message"
    ID_VERIFICATION_REVIEWED = "id_verification_reviewed"
    ANNOUNCEMENT_PUBLISHED = "announcement_published"


@dataclass(frozen=True)
class Intent:
    kind: str
    # Stable key for this occurrence. Combined with the recipient it forms the
    # notification document id, so the same event never notifies twice.
    key: str
    occurred_at: Optional[datetime]
    data: dict = field(default_factory=dict)
    ids: dict = field(default_factory=dict)


def norm(value: Any) -> str:
    return str(value or "").strip().lower()


def first_time(data: dict, *fields: str) -> Optional[datetime]:
    """The first Firestore timestamp found among `fields`, or None."""
    for name in fields:
        value = data.get(name)
        if isinstance(value, datetime):
            return value
    return None


def millis(value: Optional[datetime]) -> str:
    return str(int(value.timestamp() * 1000)) if value else "0"


def detect(collection: str, ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    detector = _DETECTORS.get(collection)
    if detector is None or after is None:
        return []
    return detector(ids, before, after)


# --------------------------------------------------------------------------
# donors/{donorId}
# --------------------------------------------------------------------------

def _donor_status(data: Optional[dict]) -> str:
    if not data:
        return ""
    return norm(
        data.get("applicationStatus") or data.get("donorStatus") or data.get("status")
    )


def _appointment_key(data: Optional[dict]) -> str:
    if not data:
        return ""
    status = norm(data.get("appointmentStatus"))
    if not status:
        return ""
    appointment = data.get("appointment") or {}
    return "|".join(
        [status, str(appointment.get("date") or ""), str(appointment.get("time") or "")]
    )


def _donor_cancellation(data: Optional[dict]) -> dict:
    value = (data or {}).get("cancellationRequest")
    return value if isinstance(value, dict) else {}


def _detect_donor_cancellation(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    """PRC decided the applicant's cancellation request (approved: the
    application is cancelled; declined: it is open again). Each decision adds
    a cancellationHistory entry, so the history length keys this decision."""
    decision = norm(_donor_cancellation(after).get("status"))
    if decision not in ("approved", "declined"):
        return []
    if before is not None and norm(_donor_cancellation(before).get("status")) == decision:
        return []  # unrelated edit after the decision
    history = after.get("cancellationHistory")
    count = len(history) if isinstance(history, list) else 0
    return [
        Intent(
            kind=Kind.DONOR_CANCELLATION_DECIDED,
            key=f"{ids['donorId']}_{count}",
            occurred_at=first_time(_donor_cancellation(after), "decidedAt") or first_time(after, "updatedAt"),
            data=after,
            ids={**ids, "decision": decision},
        )
    ]


def _withdrawal(data: Optional[dict]) -> dict:
    value = (data or {}).get("withdrawalRequest")
    return value if isinstance(value, dict) else {}


def _detect_donor_withdrawal(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    """PRC decided the donor's request to stop being a donor."""
    decided = _withdrawal(after)
    decision = norm(decided.get("status"))
    if decision not in ("approved", "declined"):
        return []
    if before is not None and norm(_withdrawal(before).get("status")) == decision:
        return []
    when = first_time(decided, "decidedAt") or first_time(after, "updatedAt")
    return [
        Intent(
            kind=Kind.DONOR_WITHDRAWAL_DECIDED,
            key=f"{ids['donorId']}_withdrawal_{millis(when)}",
            occurred_at=when,
            data=after,
            ids={**ids, "decision": decision},
        )
    ]


def _screening(data: Optional[dict]) -> dict:
    value = (data or {}).get("lastScreening")
    return value if isinstance(value, dict) else {}


def _detect_donor_visit(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    """PRC recorded a visit (Official Workflow §3.4-§3.6): a donation, a
    deferral or not eligible. lastScreening.screenedAt changes per visit."""
    screened_at = str(_screening(after).get("screenedAt") or "")
    result = norm(_screening(after).get("result"))
    if not screened_at or result not in ("eligible", "deferred", "ineligible"):
        return []
    if before is not None and str(_screening(before).get("screenedAt") or "") == screened_at:
        return []
    return [
        Intent(
            kind=Kind.DONOR_VISIT_RECORDED,
            key=f"{ids['donorId']}_visit_{screened_at}",
            occurred_at=first_time(after, "updatedAt"),
            data=after,
            ids={**ids, "result": result},
        )
    ]


def _detect_donor(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    intents = []
    donor_id = ids["donorId"]

    status = _donor_status(after)
    # Back from a declined cancellation request: not a new review decision
    # (DONOR_CANCELLATION_DECIDED tells the applicant instead).
    from_cancellation = _donor_status(before) == DonorStatus.CANCELLATION_REQUESTED
    if (status in (DonorStatus.APPROVED, DonorStatus.REJECTED) and status != _donor_status(before)
            and not from_cancellation):
        # reviewEventId changes on every PRC decision, so a re-review notifies again.
        review_key = after.get("reviewEventId") or millis(first_time(after, "reviewedAt"))
        intents.append(
            Intent(
                kind=Kind.DONOR_APPLICATION_REVIEWED,
                key=f"{status}_{donor_id}_{review_key}",
                occurred_at=first_time(after, "reviewedAt", "updatedAt"),
                data=after,
                ids={**ids, "status": status},
            )
        )

    intents += _detect_donor_cancellation(ids, before, after)
    intents += _detect_donor_withdrawal(ids, before, after)
    intents += _detect_donor_visit(ids, before, after)

    appointment_key = _appointment_key(after)
    if appointment_key and appointment_key != _appointment_key(before):
        intents.append(
            Intent(
                kind=Kind.DONOR_APPOINTMENT_CHANGED,
                key=f"{donor_id}_{appointment_key}",
                occurred_at=first_time(
                    after, "appointmentUpdatedAt", "appointmentScheduledAt", "updatedAt"
                ),
                data=after,
                ids=ids,
            )
        )

    return intents


# --------------------------------------------------------------------------
# blood_requests/{requestId}
# --------------------------------------------------------------------------

_REQUEST_TRANSITIONS = {
    RequestStatus.ACTIVE: (Kind.REQUEST_APPROVED, ("reviewedAt", "updatedAt")),
    RequestStatus.APPROVED: (Kind.REQUEST_APPROVED, ("reviewedAt", "updatedAt")),
    RequestStatus.REJECTED: (Kind.REQUEST_REJECTED, ("reviewedAt", "updatedAt")),
    RequestStatus.FULFILLED: (Kind.REQUEST_FULFILLED, ("fulfilledAt", "updatedAt")),
    RequestStatus.CANCELLED: (Kind.REQUEST_CANCELLED, ("cancelledAt", "updatedAt")),
    RequestStatus.EXPIRED: (Kind.REQUEST_EXPIRED, ("expiredAt", "updatedAt")),
}


def _detect_request(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    return (
        _detect_request_status(ids, before, after)
        + _detect_matching_authorized(ids, before, after)
        + _detect_cancellation_declined(ids, before, after)
        + _detect_fulfillment_log(ids, before, after)
    )


# fulfillmentLog entry types the requester is told about. "released" entries
# that complete the request are covered by the fulfilled notice instead.
NOTIFIED_LOG_TYPES = ("ready", "extended", "released", "returned_to_stock", "unready")


def _log_entries(data: Optional[dict]) -> list:
    log = (data or {}).get("fulfillmentLog")
    return [e for e in log if isinstance(e, dict)] if isinstance(log, list) else []


def _detect_fulfillment_log(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    """New fulfillmentLog entries (Step 4). Each entry has a unique id, which
    is the event key, so re-processing a change never notifies twice."""
    seen = {e.get("id") for e in _log_entries(before)}
    intents = []
    for entry in _log_entries(after):
        entry_id = entry.get("id")
        if not entry_id or entry_id in seen:
            continue
        kind = norm(entry.get("type"))
        if kind not in NOTIFIED_LOG_TYPES:
            continue
        if kind == "released" and entry.get("completes") is True:
            continue
        # "No longer ready" is told to the requester only when PRC took it
        # back because they did not show up to pick it up (noShow).
        if kind == "unready" and entry.get("noShow") is not True:
            continue
        intents.append(
            Intent(
                kind=Kind.REQUEST_FULFILLMENT_LOGGED,
                key=f"{ids['requestId']}_{entry_id}",
                occurred_at=first_time(entry, "at") or first_time(after, "updatedAt"),
                data=after,
                ids={**ids, "entryType": kind, "entry": entry},
            )
        )
    return intents


def _matching_status(data: Optional[dict]) -> str:
    value = (data or {}).get("donorMatching")
    return norm(value.get("status")) if isinstance(value, dict) else ""


def _detect_matching_authorized(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    """PRC authorized donor matching (blood_requests.donorMatching.status
    becomes "authorized"). Matching donors are alerted then, not on approval.
    Changing the authorized units later is not a new event."""
    if _matching_status(after) != "authorized":
        return []
    if before is not None and _matching_status(before) == "authorized":
        return []
    matching = after.get("donorMatching") or {}
    return [
        Intent(
            kind=Kind.DONOR_MATCHING_AUTHORIZED,
            key=f"{ids['requestId']}_matching",
            occurred_at=first_time(matching, "authorizedAt") or first_time(after, "updatedAt"),
            data=after,
            ids=ids,
        )
    ]


def _cancellation_request(data: Optional[dict]) -> dict:
    value = (data or {}).get("cancellationRequest")
    return value if isinstance(value, dict) else {}


def _cancellation_decisions(data: Optional[dict]) -> int:
    history = (data or {}).get("cancellationHistory")
    return len(history) if isinstance(history, list) else 0


def _detect_cancellation_declined(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    """PRC kept the request open after the requester asked to cancel (X2).

    Approval needs no event here: the request becomes cancelled
    (REQUEST_CANCELLED). Each decision adds one cancellationHistory entry, so
    the history length identifies this decision (the requester may ask again
    after a decline).
    """
    current = _cancellation_request(after)
    if norm(current.get("status")) != "declined":
        return []
    decisions = _cancellation_decisions(after)
    if (
        before is not None
        and norm(_cancellation_request(before).get("status")) == "declined"
        and _cancellation_decisions(before) == decisions
    ):
        return []  # unrelated edit after the decline
    return [
        Intent(
            kind=Kind.REQUEST_CANCELLATION_DECLINED,
            key=f"{ids['requestId']}_{decisions}",
            occurred_at=first_time(current, "decidedAt") or first_time(after, "updatedAt"),
            data=after,
            ids=ids,
        )
    ]


def _detect_request_status(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    request_id = ids["requestId"]
    status = norm(after.get("status")) or RequestStatus.PENDING
    previous = norm(before.get("status")) if before else ""

    if before is None and status == RequestStatus.PENDING:
        return [
            Intent(
                kind=Kind.REQUEST_SUBMITTED,
                key=request_id,
                occurred_at=first_time(after, "createdAt"),
                data=after,
                ids=ids,
            )
        ]

    if status == previous or status not in _REQUEST_TRANSITIONS:
        return []

    # PRC declined a cancellation request: the request returns to the status
    # it had before (cancellationRequest.previousStatus). That is not a new
    # approval; the requester hears about it from REQUEST_CANCELLATION_DECLINED.
    if previous == RequestStatus.CANCELLATION_REQUESTED and status != RequestStatus.CANCELLED:
        return []

    # Approval is news only once, coming out of review. Moving between open
    # statuses is not: approved / active / matched (legacy values, migrated to
    # "approved"), or back from Ready for Pickup after a release.
    if status in RequestStatus.OPEN and previous not in ("", RequestStatus.PENDING):
        return []

    kind, time_fields = _REQUEST_TRANSITIONS[status]
    return [
        Intent(
            kind=kind,
            key=request_id,
            occurred_at=first_time(after, *time_fields),
            data=after,
            ids=ids,
        )
    ]


# --------------------------------------------------------------------------
# blood_requests/{requestId}/offers/{offerId}
# --------------------------------------------------------------------------

_OFFER_TRANSITIONS = {
    OfferStatus.APPROVED: (Kind.OFFER_APPROVED, ("approvedAt", "updatedAt")),
    OfferStatus.LEGACY_ACCEPTED: (Kind.OFFER_APPROVED, ("approvedAt", "updatedAt")),
    OfferStatus.REJECTED: (Kind.OFFER_REJECTED, ("rejectedAt", "updatedAt")),
    OfferStatus.DONATED: (Kind.OFFER_DONATED, ("donatedAt", "updatedAt")),
    # PRC could not use a donor's chosen donation for that request (the
    # donation is available again for another request).
    "not_used": (Kind.OFFER_NOT_USED, ("notUsedAt", "updatedAt")),
}


def _detect_offer(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    offer_id = ids["offerId"]
    status = norm(after.get("status")) or OfferStatus.PENDING
    previous = norm(before.get("status")) if before else ""

    if before is None and status == OfferStatus.PENDING:
        return [
            Intent(
                kind=Kind.OFFER_CREATED,
                key=offer_id,
                occurred_at=first_time(after, "createdAt"),
                data=after,
                ids=ids,
            )
        ]

    if status == previous or status not in _OFFER_TRANSITIONS:
        return []
    # The donor chose this request for an already-collected donation (Respond,
    # Official Workflow §4.4): the app already told them on screen.
    if before is None and norm(after.get("source")) == "donation":
        return []

    kind, time_fields = _OFFER_TRANSITIONS[status]
    return [
        Intent(
            kind=kind,
            key=offer_id,
            occurred_at=first_time(after, *time_fields),
            data=after,
            ids=ids,
        )
    ]


# --------------------------------------------------------------------------
# chats/{chatId}/messages/{messageId}
# --------------------------------------------------------------------------

def _detect_message(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    if before is not None:
        return []  # only new messages matter
    return [
        Intent(
            kind=Kind.CHAT_MESSAGE,
            key=ids["messageId"],
            occurred_at=first_time(after, "createdAt", "timestamp"),
            data=after,
            ids=ids,
        )
    ]


# --------------------------------------------------------------------------
# id_verifications/{userId}
# --------------------------------------------------------------------------

def _detect_id_verification(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    status = norm(after.get("status"))
    previous = norm(before.get("status")) if before else ""
    if status not in (IdVerificationStatus.APPROVED, IdVerificationStatus.REJECTED):
        return []
    if status == previous:
        return []
    occurred_at = first_time(after, "reviewedAt", "updatedAt")
    return [
        Intent(
            kind=Kind.ID_VERIFICATION_REVIEWED,
            # A user can be rejected, resubmit and be reviewed again.
            key=f"{status}_{ids['submissionId']}_{millis(occurred_at)}",
            occurred_at=occurred_at,
            data=after,
            ids={**ids, "status": status},
        )
    ]


# --------------------------------------------------------------------------
# announcements/{announcementId}
# --------------------------------------------------------------------------

def is_announcement_published(data: Optional[dict]) -> bool:
    if not data:
        return False
    if norm(data.get("status")) in ("draft", "archived", "deleted", "scheduled"):
        return False
    if data.get("isPublished") is False or data.get("isActive") is False:
        return False
    if data.get("archivedAt") or data.get("deletedAt"):
        return False
    return bool(data.get("title") or data.get("message") or data.get("content"))


def _detect_announcement(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    if not is_announcement_published(after) or is_announcement_published(before):
        return []
    return [
        Intent(
            kind=Kind.ANNOUNCEMENT_PUBLISHED,
            key=ids["announcementId"],
            occurred_at=first_time(after, "publishedAt", "createdAt", "updatedAt"),
            data=after,
            ids=ids,
        )
    ]


# --------------------------------------------------------------------------
# donations/{donationId}
# --------------------------------------------------------------------------

# Availability changes the donor is told about here. pending_lab is the
# "Donation Completed" notice (DONOR_VISIT_RECORDED); assigned, released and
# prc_stock follow the donor's own choice or PRC's processing.
NOTIFIED_AVAILABILITY = ("available", "not_usable")


def _detect_donation(ids: dict, before: Optional[dict], after: dict) -> list[Intent]:
    """Official Workflow §4.3: once PRC confirms a donation available, the
    donor may choose a matching request. One notice per donation and status
    (a donation returned by "Not used" is announced by OFFER_NOT_USED)."""
    status = norm(after.get("availabilityStatus"))
    if status not in NOTIFIED_AVAILABILITY:
        return []
    if before is not None and norm(before.get("availabilityStatus")) == status:
        return []
    return [
        Intent(
            kind=Kind.DONATION_AVAILABILITY_CHANGED,
            key=f"{ids['donationId']}_{status}",
            occurred_at=first_time(after, "availabilityUpdatedAt", "availableAt", "updatedAt"),
            data=after,
            ids={**ids, "status": status},
        )
    ]


_DETECTORS = {
    DONORS: _detect_donor,
    REQUESTS: _detect_request,
    OFFERS: _detect_offer,
    MESSAGES: _detect_message,
    ID_VERIFICATIONS: _detect_id_verification,
    ANNOUNCEMENTS: _detect_announcement,
    DONATIONS: _detect_donation,
}
