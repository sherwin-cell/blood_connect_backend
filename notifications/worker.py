"""The notification worker: Firestore listeners -> outbox -> FCM.

Threads:
    listener callbacks (owned by the Firestore client) only queue changes;
    "notification-events" turns changes into notification records;
    "notification-delivery" sends a push for each pending record;
    "notification-supervisor" writes a heartbeat and restarts dead listeners.

Missed events: each listener keeps the last version of every document it has
seen, so a status change is detected by comparing versions. Documents seen
for the first time in a listener's initial snapshot have no previous version;
for those, only events newer than the last heartbeat (minus a margin) are
processed, so a restart catches up on downtime without re-announcing old
history. On the very first run there is no heartbeat, so nothing old is
announced.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
import queue
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from firebase_admin import firestore
from google.api_core.exceptions import AlreadyExists
from google.cloud.firestore_v1.base_query import FieldFilter

from . import content, events
from .config import Settings
from .constants import (
    PH_TZ,
    PRC_SUPPORT_ID,
    DonorStatus,
    NotificationType as T,
    OfferStatus,
    RequestStatus,
    Route,
)
from .delivery import Delivery, send_announcement
from .donor_code import assign_donor_code
from .events import Intent, Kind
from . import matched_donors
from .matching import select_donation_owners
from .outbox import COLLECTION as NOTIFICATIONS, PUSH_PENDING, Outbox
from . import request_cleanup
from prc_stock.model import OPEN as OPEN_REQUEST_STATUSES, covered_by_prc_stock, is_archived, matching_authorized
from request_numbers.request_number import RequestNumberService, has_request_number

log = logging.getLogger(__name__)

# offers/{id}.rejectionReason when an offer closes because its request was
# cancelled (same value as the admin portal's OfferClosedReason).
OFFER_CLOSED_BY_CANCELLATION = "request_cancelled"
# offers/{id}.rejectedBy when the backend (not a PRC admin) closed the offer.
SYSTEM_ACTOR = "system"


def _norm(value) -> str:
    return str(value or "").strip().lower()


# chats/{id}.type of the retired requester-donor chats (match_{req}_{offer}).
DONOR_MATCH_CHAT = "donor_match"

STATE_COLLECTION = "notification_worker"
STATE_DOC = "state"
BROADCASTS = "notification_broadcasts"


@dataclass
class _Change:
    collection: str
    ids: dict
    before: Optional[dict]
    after: dict
    initial: bool
    # Oldest event still processed for documents first seen in an initial snapshot.
    since: datetime


@dataclass
class _Watch:
    name: str
    start: Callable[["_Watch"], object]  # returns the Firestore Watch handle
    handle: object = None
    inactive_checks: int = 0
    # Window start for this listener's next initial snapshot.
    since: Optional[datetime] = None
    # Last time the supervisor saw this listener streaming.
    last_active: Optional[datetime] = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _created_order(change) -> float:
    """Sort key: the document's createdAt (seconds), unknown dates last."""
    value = (change.document.to_dict() or {}).get("createdAt")
    if isinstance(value, datetime):
        aware = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return aware.timestamp()
    return float("inf")


def _parent_id(reference) -> str:
    """Id of the document that owns a subcollection document."""
    return reference.parent.parent.id


class NotificationWorker:
    def __init__(self, db, settings: Optional[Settings] = None):
        self._db = db
        self._settings = settings or Settings.from_env()
        self._outbox = Outbox(db)
        self._delivery = Delivery(db)
        # BR-YYYY-NNNNNN for every request that has none (request_numbers/).
        self._request_numbers = RequestNumberService(db)

        self._changes: "queue.Queue[_Change]" = queue.Queue()
        self._pushes: "queue.Queue[tuple[str, dict]]" = queue.Queue()
        self._queued_pushes: set[str] = set()
        self._push_lock = threading.Lock()

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._watches: list[_Watch] = []
        # Last seen version of each document, per listener.
        self._cache: dict[str, dict[str, dict]] = {}
        # Requests whose Matched Donors projection was rebuilt since start.
        self._matched_synced: set[str] = set()

        self._catchup_since = _utcnow()
        self._last_heartbeat: Optional[datetime] = None
        self._stats = {"changes": 0, "notifications": 0, "pushes": 0, "errors": 0}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        self._catchup_since = self._load_catchup_since()
        log.info("Notification worker starting; catching up from %s", self._catchup_since)

        for target, name in (
            (self._process_changes, "notification-events"),
            (self._process_pushes, "notification-delivery"),
            (self._supervise, "notification-supervisor"),
        ):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

        self._watches = self._build_watches()
        for watch in self._watches:
            watch.since = self._catchup_since
            self._start_watch(watch)

        # Requests deleted while the worker was down: remove their donor
        # summaries and close their open offers (request_cleanup.py).
        self._run_in_background(lambda: request_cleanup.sweep_orphans(self._db), "orphan-sweep")

    def _run_in_background(self, task, name: str) -> None:
        def run():
            try:
                task()
            except Exception:
                self._stats["errors"] += 1
                log.exception("Background task %s failed", name)

        threading.Thread(target=run, name=name, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        for watch in self._watches:
            self._close_watch(watch)
        for thread in self._threads:
            thread.join(timeout=5)
        log.info("Notification worker stopped")

    def status(self) -> dict:
        return {
            "listeners": {
                w.name: bool(w.handle is not None and getattr(w.handle, "is_active", False))
                for w in self._watches
            },
            "pendingChanges": self._changes.qsize(),
            "pendingPushes": self._pushes.qsize(),
            "lastHeartbeat": self._last_heartbeat.isoformat() if self._last_heartbeat else None,
            **self._stats,
        }

    # ------------------------------------------------------------------
    # Listeners
    # ------------------------------------------------------------------

    def _build_watches(self) -> list[_Watch]:
        db = self._db

        def entity(name, collection, query_fn, ids_fn):
            return _Watch(
                name=name,
                start=lambda watch: query_fn(watch).on_snapshot(
                    self._on_snapshot(watch, collection, ids_fn)
                ),
            )

        return [
            entity("donors", events.DONORS, lambda _w: db.collection("donors"),
                   lambda ref: {"donorId": ref.id}),
            entity("blood_requests", events.REQUESTS, lambda _w: db.collection("blood_requests"),
                   lambda ref: {"requestId": ref.id}),
            entity("offers", events.OFFERS, lambda _w: db.collection_group("offers"),
                   lambda ref: {"requestId": _parent_id(ref), "offerId": ref.id}),
            # Only recent messages: chat history can be large and old messages never matter.
            entity("messages", events.MESSAGES,
                   lambda w: db.collection_group("messages").where(
                       filter=FieldFilter("createdAt", ">=", w.since)),
                   lambda ref: {"chatId": _parent_id(ref), "messageId": ref.id}),
            entity("id_verifications", events.ID_VERIFICATIONS,
                   lambda _w: db.collection("id_verifications"),
                   lambda ref: {"submissionId": ref.id}),
            entity("donations", events.DONATIONS, lambda _w: db.collection("donations"),
                   lambda ref: {"donationId": ref.id}),
            entity("announcements", events.ANNOUNCEMENTS,
                   lambda _w: db.collection("announcements"),
                   lambda ref: {"announcementId": ref.id}),
            _Watch(
                name="pending_pushes",
                start=lambda _w: db.collection(NOTIFICATIONS)
                .where(filter=FieldFilter("pushStatus", "==", PUSH_PENDING))
                .on_snapshot(self._on_pending_pushes),
            ),
        ]

    def _start_watch(self, watch: _Watch) -> None:
        try:
            watch.handle = watch.start(watch)
            watch.inactive_checks = 0
            watch.last_active = _utcnow()
            log.info("Listening to %s", watch.name)
        except Exception:
            self._stats["errors"] += 1
            log.exception("Could not start listener %s", watch.name)

    @staticmethod
    def _close_watch(watch: _Watch) -> None:
        if watch.handle is not None:
            try:
                watch.handle.unsubscribe()
            except Exception:
                log.debug("Listener %s did not close cleanly", watch.name, exc_info=True)
            watch.handle = None

    def _on_snapshot(self, watch: _Watch, collection: str, ids_fn):
        # The cache outlives a listener restart, so changes made while a
        # listener was down are still detected by comparing versions.
        cache = self._cache.setdefault(watch.name, {})
        state = {"initial": True}
        since = watch.since or self._catchup_since

        def callback(_docs, changes, _read_time):
            initial = state["initial"]
            state["initial"] = False
            if initial:
                # Oldest first, so requests that still need a request number
                # are numbered in the order they were created.
                changes = sorted(changes, key=_created_order)
            for change in changes:
                snapshot = change.document
                path = snapshot.reference.path
                if change.type.name == "REMOVED":
                    cache.pop(path, None)
                    if collection == events.REQUESTS:
                        # Deleted outside the portal: donors must not keep
                        # seeing it (summary and open offers are cleaned).
                        request_id = snapshot.reference.id
                        self._run_in_background(
                            lambda: request_cleanup.cleanup_deleted_request(self._db, request_id),
                            f"cleanup-{request_id}",
                        )
                    continue
                after = snapshot.to_dict() or {}
                before = cache.get(path)
                cache[path] = after
                self._changes.put(
                    _Change(collection, ids_fn(snapshot.reference), before, after, initial, since)
                )

        return callback

    def _on_pending_pushes(self, _docs, changes, _read_time) -> None:
        for change in changes:
            if change.type.name != "ADDED":
                continue
            snapshot = change.document
            with self._push_lock:
                if snapshot.id in self._queued_pushes:
                    continue
                self._queued_pushes.add(snapshot.id)
            self._pushes.put((snapshot.id, snapshot.to_dict() or {}))

    # ------------------------------------------------------------------
    # Catch-up window and heartbeat
    # ------------------------------------------------------------------

    def _state_ref(self):
        return self._db.collection(STATE_COLLECTION).document(STATE_DOC)

    def _load_catchup_since(self) -> datetime:
        margin = timedelta(seconds=self._settings.catchup_margin_seconds)
        try:
            snapshot = self._state_ref().get()
            last = (snapshot.to_dict() or {}).get("lastHeartbeatAt") if snapshot.exists else None
        except Exception:
            log.exception("Could not read worker state; not catching up")
            last = None
        if isinstance(last, datetime):
            return last - margin
        return _utcnow()  # first run: never announce old history

    def _supervise(self) -> None:
        interval = max(self._settings.heartbeat_seconds, 10)
        margin = timedelta(seconds=self._settings.catchup_margin_seconds)
        while not self._stop.wait(interval):
            try:
                self._state_ref().set(
                    {"lastHeartbeatAt": firestore.SERVER_TIMESTAMP, "status": self.status()},
                    merge=True,
                )
                self._last_heartbeat = _utcnow()
            except Exception:
                self._stats["errors"] += 1
                log.exception("Heartbeat failed")

            for watch in self._watches:
                active = watch.handle is not None and getattr(watch.handle, "is_active", False)
                if active:
                    watch.inactive_checks = 0
                    watch.last_active = _utcnow()
                    continue
                watch.inactive_checks += 1
                # Two failed checks in a row: the stream is gone, start a new one
                # that catches up from when it was last seen alive.
                if watch.inactive_checks >= 2:
                    log.warning("Listener %s stopped; restarting", watch.name)
                    self._close_watch(watch)
                    watch.since = (watch.last_active or self._catchup_since) - margin
                    self._start_watch(watch)

    # ------------------------------------------------------------------
    # Changes -> notification records
    # ------------------------------------------------------------------

    def _process_changes(self) -> None:
        while not self._stop.is_set():
            try:
                change = self._changes.get(timeout=1)
            except queue.Empty:
                continue
            self._stats["changes"] += 1
            self._ensure_request_number(change)
            self._sync_matched_donors(change)
            try:
                for intent in events.detect(
                    change.collection, change.ids, change.before, change.after
                ):
                    if self._is_stale(change, intent):
                        continue
                    self._handle(intent)
            except Exception:
                self._stats["errors"] += 1
                log.exception("Could not process change %s", change.ids)

    def _ensure_request_number(self, change: _Change) -> None:
        """Give a blood request its BR-YYYY-NNNNNN number if it has none.

        Writing the number triggers one more change for the same request,
        which then already has it, so this never loops. A failure is logged
        and retried the next time the request changes or the worker starts;
        it never blocks the request's notifications.
        """
        if change.collection != events.REQUESTS or has_request_number(change.after):
            return
        try:
            self._request_numbers.assign(change.ids["requestId"])
        except Exception:
            self._stats["errors"] += 1
            log.exception("Could not assign a request number to %s", change.ids)

    def _sync_matched_donors(self, change: _Change) -> None:
        """Keep blood_requests/{id}.matchedDonors in step with its offers (W21).

        The first snapshot after start rebuilds every request that has offers
        once (a backfill); after that every offer change rebuilds its request.
        A failure is logged and retried on the request's next offer change.
        """
        if change.collection != events.OFFERS:
            return
        request_id = change.ids["requestId"]
        if change.initial and change.before == change.after and request_id in self._matched_synced:
            return
        if change.initial and change.before is None and request_id in self._matched_synced:
            return
        try:
            matched_donors.sync(self._db, request_id)
            self._matched_synced.add(request_id)
        except Exception:
            self._stats["errors"] += 1
            log.exception("Could not update Matched Donors for %s", change.ids)

    def _is_stale(self, change: _Change, intent: Intent) -> bool:
        """Skip history: unseen documents in an initial snapshot, before the window."""
        if not (change.initial and change.before is None):
            return False
        return intent.occurred_at is None or intent.occurred_at < change.since

    def _notify(self, user_id, notification_type, intent, title_message, route, **context):
        title, message = title_message
        if not user_id or user_id == PRC_SUPPORT_ID:
            return
        if self._outbox.create(
            user_id=str(user_id),
            notification_type=notification_type,
            event_key=intent.key,
            title=title,
            message=message,
            route=route,
            context=context,
        ):
            self._stats["notifications"] += 1

    def _handle(self, intent: Intent) -> None:
        handler = {
            Kind.DONOR_APPLICATION_REVIEWED: self._donor_application_reviewed,
            Kind.DONOR_APPOINTMENT_CHANGED: self._donor_appointment_changed,
            Kind.DONOR_CANCELLATION_DECIDED: self._donor_cancellation_decided,
            Kind.DONOR_WITHDRAWAL_DECIDED: self._donor_withdrawal_decided,
            Kind.DONOR_VISIT_RECORDED: self._donor_visit_recorded,
            Kind.DONATION_AVAILABILITY_CHANGED: self._donation_availability_changed,
            Kind.ID_VERIFICATION_REVIEWED: self._id_verification_reviewed,
            Kind.REQUEST_SUBMITTED: self._request_submitted,
            Kind.REQUEST_APPROVED: self._request_approved,
            Kind.REQUEST_REJECTED: self._request_rejected,
            Kind.REQUEST_FULFILLED: self._request_closed,
            Kind.REQUEST_CANCELLED: self._request_closed,
            Kind.REQUEST_EXPIRED: self._request_closed,
            Kind.REQUEST_CANCELLATION_DECLINED: self._request_cancellation_declined,
            Kind.DONOR_MATCHING_AUTHORIZED: self._donor_matching_authorized,
            Kind.REQUEST_FULFILLMENT_LOGGED: self._request_fulfillment_logged,
            Kind.OFFER_CREATED: self._offer_created,
            Kind.OFFER_APPROVED: self._offer_approved,
            Kind.OFFER_REJECTED: self._offer_rejected,
            Kind.OFFER_DONATED: self._offer_donated,
            Kind.OFFER_NOT_USED: self._offer_not_used,
            Kind.CHAT_MESSAGE: self._chat_message,
            Kind.ANNOUNCEMENT_PUBLISHED: self._announcement_published,
        }.get(intent.kind)
        if handler:
            handler(intent)

    # --- donors and identity -------------------------------------------

    def _donor_application_reviewed(self, intent: Intent) -> None:
        status = intent.ids["status"]
        notification_type = (
            T.DONOR_APPLICATION_APPROVED if status == DonorStatus.APPROVED
            else T.DONOR_APPLICATION_REJECTED
        )
        user_id = intent.data.get("userId") or intent.ids["donorId"]
        self._notify(user_id, notification_type, intent,
                     content.donor_application(status), Route.ACTIVITY)

    def _donor_cancellation_decided(self, intent: Intent) -> None:
        decision = intent.ids["decision"]
        notification_type = (T.DONOR_CANCELLATION_APPROVED if decision == "approved"
                             else T.DONOR_CANCELLATION_DECLINED)
        user_id = intent.data.get("userId") or intent.ids["donorId"]
        self._notify(user_id, notification_type, intent,
                     content.donor_cancellation(intent.data, decision), Route.ACTIVITY)

    def _donor_withdrawal_decided(self, intent: Intent) -> None:
        decision = intent.ids["decision"]
        notification_type = (T.DONOR_WITHDRAWAL_APPROVED if decision == "approved"
                             else T.DONOR_WITHDRAWAL_DECLINED)
        user_id = intent.data.get("userId") or intent.ids["donorId"]
        self._notify(user_id, notification_type, intent,
                     content.donor_withdrawal(intent.data, decision), Route.ACTIVITY)

    def _donor_visit_recorded(self, intent: Intent) -> None:
        result = intent.ids["result"]
        notification_type = T.DONATION_RECORDED if result == "eligible" else T.DONOR_SCREENING_RESULT
        user_id = intent.data.get("userId") or intent.ids["donorId"]
        self._notify(user_id, notification_type, intent,
                     content.donor_visit(intent.data, result), Route.ACTIVITY)

    def _donation_availability_changed(self, intent: Intent) -> None:
        status = intent.ids["status"]
        available = status == "available"
        user_id = intent.data.get("userId") or intent.data.get("donorId")
        self._notify(user_id, T.DONATION_AVAILABLE if available else T.DONATION_NOT_USABLE, intent,
                     content.donation_availability(intent.data, status),
                     Route.BLOOD_REQUESTS if available else Route.ACTIVITY)

    def _donor_appointment_changed(self, intent: Intent) -> None:
        user_id = intent.data.get("userId") or intent.ids["donorId"]
        appointment = intent.data.get("appointment") or {}
        # The donor did this themselves (booked, or cancelled their own
        # booking): the app already confirmed it on screen.
        status = str(intent.data.get("appointmentStatus") or "").strip().lower()
        if status == "requested" or (status == "cancelled" and appointment.get("cancelledBy") == intent.ids["donorId"]):
            return
        self._notify(user_id, T.DONOR_APPOINTMENT, intent,
                     content.donor_appointment(intent.data), Route.ACTIVITY)

    def _id_verification_reviewed(self, intent: Intent) -> None:
        status = intent.ids["status"]
        notification_type = (
            T.ID_VERIFICATION_APPROVED if status == "approved" else T.ID_VERIFICATION_REJECTED
        )
        user_id = intent.data.get("userId") or intent.ids["submissionId"]
        self._notify(user_id, notification_type, intent,
                     content.id_verification(status), Route.ACTIVITY)

    # --- blood requests --------------------------------------------------

    @staticmethod
    def _requester_id(request: dict) -> Optional[str]:
        return request.get("requesterId") or request.get("userId")

    def _request_submitted(self, intent: Intent) -> None:
        self._notify(self._requester_id(intent.data), T.REQUEST_SUBMITTED, intent,
                     content.request_submitted(intent.data), Route.ACTIVITY,
                     requestId=intent.ids["requestId"])

    def _request_rejected(self, intent: Intent) -> None:
        self._notify(self._requester_id(intent.data), T.REQUEST_REJECTED, intent,
                     content.request_rejected(intent.data), Route.ACTIVITY,
                     requestId=intent.ids["requestId"])

    def _request_approved(self, intent: Intent) -> None:
        request_id = intent.ids["requestId"]
        if covered_by_prc_stock(intent.data):
            # PRC approved it while reserving every unit from its own stock
            # (prc_stock/): the requester already got the "Blood available at
            # PRC" notice, and no donors are needed.
            log.info("Request %s is covered by PRC stock; donors not alerted", request_id)
            return
        self._notify(self._requester_id(intent.data), T.REQUEST_APPROVED, intent,
                     content.request_approved(intent.data), Route.REQUEST_OFFERS,
                     requestId=request_id)
        if not matching_authorized(intent.data):
            # Official Workflow §2.2 B: donors are alerted when PRC authorizes
            # donor matching (DONOR_MATCHING_AUTHORIZED), not on approval.
            log.info("Request %s approved; donor matching not authorized yet", request_id)
            return
        self._alert_matching_donors(intent, request_id)

    def _donor_matching_authorized(self, intent: Intent) -> None:
        request_id = intent.ids["requestId"]
        data = intent.data
        if is_archived(data) or str(data.get("status") or "").strip().lower() not in OPEN_REQUEST_STATUSES:
            log.info("Request %s is no longer open; donors not alerted", request_id)
            return
        self._alert_matching_donors(intent, request_id)

    def _alert_matching_donors(self, intent: Intent, request_id: str) -> None:
        donors = self._matching_donors(intent.data)
        for donor in donors:
            self._notify(donor.user_id, T.REQUEST_OPEN, intent,
                         content.request_open(intent.data), Route.REQUEST,
                         requestId=request_id)
        # Only a count reaches the requester: no donor identities.
        try:
            self._db.collection("blood_requests").document(request_id).update(
                {"matchingDonorsNotified": len(donors)}
            )
        except Exception:
            log.exception("Could not record notified donor count for %s", request_id)

    def _cancellation_approved_by_prc(self, request: dict) -> bool:
        current = request.get("cancellationRequest")
        approved = isinstance(current, dict) and str(current.get("status", "")).strip().lower() == "approved"
        cancelled_by = request.get("cancelledBy")
        return approved and bool(cancelled_by) and cancelled_by != self._requester_id(request)

    def _request_cancellation_declined(self, intent: Intent) -> None:
        self._notify(self._requester_id(intent.data), T.REQUEST_CANCELLATION_DECLINED, intent,
                     content.request_cancellation_declined(intent.data), Route.ACTIVITY,
                     requestId=intent.ids["requestId"])

    def _request_fulfillment_logged(self, intent: Intent) -> None:
        """Step 4: ready for pickup, extended, units released, stock returned."""
        entry = intent.ids.get("entry") or {}
        request = intent.data
        notification_type, text = {
            "ready": (T.REQUEST_READY_FOR_PICKUP, lambda: content.request_ready_for_pickup(request, entry)),
            "extended": (T.REQUEST_PICKUP_EXTENDED,
                         lambda: content.request_pickup_extended(request, entry)),
            "released": (T.REQUEST_UNITS_RELEASED,
                         lambda: content.request_units_released(request, entry)),
            "returned_to_stock": (T.REQUEST_STOCK_RETURNED,
                                  lambda: content.request_stock_returned(request, entry)),
            "unready": (T.REQUEST_NO_LONGER_READY,
                        lambda: content.request_no_longer_ready(request, entry)),
        }[intent.ids["entryType"]]
        self._notify(self._requester_id(request), notification_type, intent, text(),
                     Route.ACTIVITY, requestId=intent.ids["requestId"])

    def _request_closed(self, intent: Intent) -> None:
        request_id = intent.ids["requestId"]
        status = {
            Kind.REQUEST_FULFILLED: RequestStatus.FULFILLED,
            Kind.REQUEST_EXPIRED: RequestStatus.EXPIRED,
        }.get(intent.kind, RequestStatus.CANCELLED)

        # A requester who cancelled directly gets no notice for that. When PRC
        # approved their cancellation request (X2) they are told it is done.
        if status == RequestStatus.CANCELLED and self._cancellation_approved_by_prc(intent.data):
            self._notify(self._requester_id(intent.data), T.REQUEST_CANCELLATION_APPROVED, intent,
                         content.request_cancellation_approved(intent.data), Route.ACTIVITY,
                         requestId=request_id)
        if status == RequestStatus.FULFILLED:
            self._notify(self._requester_id(intent.data), T.REQUEST_FULFILLED, intent,
                         content.request_fulfilled(intent.data), Route.ACTIVITY,
                         requestId=request_id)
        elif status == RequestStatus.EXPIRED:
            # Activity tab shows the request as Expired; they can post a new one.
            self._notify(self._requester_id(intent.data), T.REQUEST_EXPIRED, intent,
                         content.request_expired(intent.data), Route.ACTIVITY,
                         requestId=request_id)

        # Donors with pending or approved offers learn the request closed.

        offers = (
            self._db.collection("blood_requests").document(request_id).collection("offers")
            .where(filter=FieldFilter("status", "in", list(OfferStatus.ACTIVE)))
            .stream()
        )
        # One notice per donor, keyed by how the request closed.
        closed = Intent(intent.kind, f"{status}_{intent.key}", intent.occurred_at)
        for offer in offers:
            data = offer.to_dict() or {}
            donor_id = data.get("donorId")
            if status == RequestStatus.CANCELLED and _norm(data.get("status")) == OfferStatus.PENDING:
                # A cancelled request must not leave offers "Waiting for PRC"
                # (X2): close it. Its own "Request cancelled" notification
                # (OFFER_REJECTED, rejectionReason request_cancelled) is the
                # donor's only notice, so none is sent here. If it changed
                # meanwhile (withdrawn, handled by PRC) it is left alone.
                try:
                    self._close_pending_offer_of_cancelled_request(request_id, offer.id)
                except Exception:
                    log.exception("Could not close pending offer %s/%s", request_id, offer.id)
                continue
            self._notify(donor_id, T.REQUEST_CLOSED_FOR_DONOR, closed,
                         content.request_closed_for_donor(intent.data, status), Route.MY_OFFERS,
                         requestId=request_id, offerId=offer.id)

    def _close_pending_offer_of_cancelled_request(self, request_id: str, offer_id: str) -> bool:
        """Close one still-pending offer of a cancelled request (X2).

        Same fields as the admin portal's approved cancellation: status
        rejected, rejectionReason request_cancelled; everything else on the
        offer is kept. One small transaction per offer (no batch size limit),
        re-reading both documents, so it is safe to run again (after a
        restart) and never touches donated, withdrawn or rejected offers.
        True when this call closed it.
        """
        request_ref = self._db.collection("blood_requests").document(request_id)
        offer_ref = request_ref.collection("offers").document(offer_id)

        @firestore.transactional
        def close(transaction) -> bool:
            request = request_ref.get(transaction=transaction)
            offer = offer_ref.get(transaction=transaction)
            if not request.exists or _norm((request.to_dict() or {}).get("status")) != RequestStatus.CANCELLED:
                return False
            if not offer.exists or _norm((offer.to_dict() or {}).get("status")) != OfferStatus.PENDING:
                return False
            transaction.update(offer_ref, {
                "status": OfferStatus.REJECTED,
                "rejectionReason": OFFER_CLOSED_BY_CANCELLATION,
                "rejectedBy": SYSTEM_ACTOR,
                "rejectedAt": firestore.SERVER_TIMESTAMP,
                "updatedAt": firestore.SERVER_TIMESTAMP,
            })
            return True

        closed = close(self._db.transaction())
        if closed:
            log.info("Closed pending offer %s/%s of a cancelled request", request_id, offer_id)
        return closed

    def _matching_donors(self, request: dict) -> list:
        """Donors to alert (Official Workflow §4.1-§4.3, donation-first): the
        owners of a donation PRC confirmed available with the request's
        blood type. Each item has a `user_id`."""
        requester_id = self._requester_id(request) or ""
        donations = [
            snapshot.to_dict() or {}
            for snapshot in self._db.collection("donations")
            .where(filter=FieldFilter("availabilityStatus", "==", "available"))
            .stream()
        ]
        owner_ids = {d.get("userId") or d.get("donorId") for d in donations} - {None, ""}
        donors = {
            snapshot.id: snapshot.to_dict() or {}
            for snapshot in self._db.get_all(
                [self._db.collection("donors").document(uid) for uid in owner_ids]
            )
            if snapshot.exists
        } if owner_ids else {}
        selected = select_donation_owners(
            request=request,
            requester_id=requester_id,
            donations=donations,
            donors=donors,
            limit=self._settings.max_fanout,
        )
        log.info("Alerting %d donor(s) with available %s donations",
                 len(selected), request.get("bloodType"))
        return [SimpleNamespace(user_id=uid) for uid in selected]

    # --- offers ------------------------------------------------------------

    def _request_for_offer(self, intent: Intent) -> dict:
        snapshot = self._db.collection("blood_requests").document(intent.ids["requestId"]).get()
        return (snapshot.to_dict() or {}) if snapshot.exists else {}

    def _offer_requester_id(self, intent: Intent) -> Optional[str]:
        return intent.data.get("requesterId") or self._requester_id(self._request_for_offer(intent))

    def _offer_created(self, intent: Intent) -> None:
        self._notify(self._offer_requester_id(intent), T.OFFER_RECEIVED, intent,
                     content.offer_received(intent.data), Route.REQUEST_OFFERS,
                     requestId=intent.ids["requestId"], offerId=intent.ids["offerId"])

    def _offer_approved(self, intent: Intent) -> None:
        """PRC confirmed this donor.

        Requester and donor stay anonymous to each other: no chat is opened
        and the requester only learns the donor's DNR code. PRC coordinates.
        """
        ids = {"requestId": intent.ids["requestId"], "offerId": intent.ids["offerId"]}
        offer = dict(intent.data)
        if not offer.get("donorCode"):
            try:
                offer["donorCode"] = assign_donor_code(self._db, ids["requestId"], ids["offerId"])
            except Exception:
                log.exception("Could not assign a donor code to %s/%s",
                              ids["requestId"], ids["offerId"])
        self._notify(intent.data.get("donorId"), T.OFFER_APPROVED, intent,
                     content.offer_approved(offer), Route.MY_OFFERS, **ids)
        self._notify(self._offer_requester_id(intent), T.OFFER_CONFIRMED_FOR_REQUESTER, intent,
                     content.offer_confirmed_for_requester(offer), Route.REQUEST_OFFERS, **ids)

    def _offer_rejected(self, intent: Intent) -> None:
        self._notify(intent.data.get("donorId"), T.OFFER_REJECTED, intent,
                     content.offer_rejected(intent.data), Route.MY_OFFERS,
                     requestId=intent.ids["requestId"], offerId=intent.ids["offerId"])

    def _offer_not_used(self, intent: Intent) -> None:
        self._notify(intent.data.get("donorId"), T.OFFER_NOT_USED, intent,
                     content.offer_not_used(intent.data), Route.MY_OFFERS,
                     requestId=intent.ids["requestId"], offerId=intent.ids["offerId"])

    def _offer_donated(self, intent: Intent) -> None:
        self._notify(intent.data.get("donorId"), T.OFFER_DONATED, intent,
                     content.offer_donated(intent.data), Route.MY_OFFERS,
                     requestId=intent.ids["requestId"], offerId=intent.ids["offerId"])

    # --- chat ------------------------------------------------------------------

    def _sender_name(self, sender_id: str, chat: dict) -> str:
        if sender_id == PRC_SUPPORT_ID:
            return "PRC Support"
        names = chat.get("participantNames") or {}
        if names.get(sender_id):
            return str(names[sender_id])
        profile = self._db.collection("users").document(sender_id).get()
        data = (profile.to_dict() or {}) if profile.exists else {}
        full = " ".join(
            part for part in (data.get("firstName"), data.get("lastName")) if part
        )
        return str(data.get("fullName") or full or data.get("displayName") or "New message")

    def _chat_message(self, intent: Intent) -> None:
        chat_id = intent.ids["chatId"]
        chat_snapshot = self._db.collection("chats").document(chat_id).get()
        if not chat_snapshot.exists:
            return
        chat = chat_snapshot.to_dict() or {}
        # Retired requester-donor chats: firestore.rules block new messages;
        # never notify about one written by an admin tool either.
        if chat.get("type") == DONOR_MATCH_CHAT:
            return
        sender_id = str(intent.data.get("senderId") or "")
        sender_name = self._sender_name(sender_id, chat) if sender_id else "New message"
        # In a PRC support chat, staff replies appear as "PRC Support".
        if chat.get("isPrcSupport") and sender_id not in (chat.get("participants") or []):
            sender_name = "PRC Support"

        for user_id in chat.get("participants") or []:
            if user_id in (sender_id, PRC_SUPPORT_ID):
                continue
            self._notify(user_id, T.CHAT_MESSAGE, intent,
                         content.chat_message(sender_name, intent.data), Route.CHAT,
                         chatId=chat_id, chatName=sender_name)

    # --- announcements ---------------------------------------------------------

    def _announcement_published(self, intent: Intent) -> None:
        announcement_id = intent.ids["announcementId"]
        ref = self._db.collection(BROADCASTS).document(f"announcement_{announcement_id}")
        try:
            ref.create({"announcementId": announcement_id, "state": "sending",
                        "createdAt": firestore.SERVER_TIMESTAMP})
        except AlreadyExists:
            return
        title, message = content.announcement(intent.data)
        try:
            message_id = send_announcement(announcement_id, title, message)
            ref.update({"state": "sent", "messageId": message_id,
                        "sentAt": firestore.SERVER_TIMESTAMP})
            log.info("Announcement %s pushed to all devices", announcement_id)
        except Exception:
            self._stats["errors"] += 1
            log.exception("Announcement %s push failed", announcement_id)
            ref.update({"state": "unknown", "sentAt": firestore.SERVER_TIMESTAMP})

    # ------------------------------------------------------------------
    # Pending records -> FCM
    # ------------------------------------------------------------------

    def _process_pushes(self) -> None:
        max_age = timedelta(hours=self._settings.push_max_age_hours)
        while not self._stop.is_set():
            try:
                notification_id, record = self._pushes.get(timeout=1)
            except queue.Empty:
                continue
            try:
                created = record.get("timestamp")
                if isinstance(created, datetime) and _utcnow() - created > max_age:
                    self._db.collection(NOTIFICATIONS).document(notification_id).update(
                        {"pushStatus": "expired"}
                    )
                    continue
                self._delivery.deliver(notification_id)
                self._stats["pushes"] += 1
            except Exception:
                self._stats["errors"] += 1
                log.exception("Could not deliver %s", notification_id)
            finally:
                with self._push_lock:
                    self._queued_pushes.discard(notification_id)
