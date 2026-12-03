"""X2 cancellation requests: detection, notifications, no duplicate donor notices.

Run: python -m unittest discover tests
"""

import unittest
from datetime import datetime, timezone
from unittest import mock

from notifications import content, events
from notifications.constants import NotificationType as T, Route
from notifications.events import Intent, Kind, detect
from tests.test_events import _FakeOffersDb

T1 = datetime(2026, 11, 25, 8, 0, tzinfo=timezone.utc)
T2 = datetime(2026, 11, 25, 9, 0, tzinfo=timezone.utc)
IDS = {"requestId": "req1"}


def kinds(intents):
    return [i.kind for i in intents]


def request(status="matched", cr=None, history=0, **extra):
    data = {"status": status, "bloodType": "O+", "requesterId": "u1", **extra}
    if cr is not None:
        data["cancellationRequest"] = cr
    if history:
        data["cancellationHistory"] = [{"status": "declined"}] * history
    return data


PENDING = {"reason": "Transferred", "status": "pending", "requestedAt": T1, "requestedBy": "u1"}
DECLINED = {**PENDING, "status": "declined", "decidedAt": T2, "decisionNote": "Blood is processed."}
APPROVED = {**PENDING, "status": "approved", "decidedAt": T2}


class CancellationDetection(unittest.TestCase):
    def test_new_request_for_cancellation_is_not_a_notification(self):
        self.assertEqual(detect(events.REQUESTS, IDS, request(), request(cr=PENDING)), [])

    # W8 (Official Workflow §2.3): the request itself shows
    # "cancellation_requested" while PRC reviews.
    def test_status_cancellation_requested_is_not_a_notification(self):
        before = request(status="active")
        after = request(status="cancellation_requested", cr={**PENDING, "previousStatus": "active"})
        self.assertEqual(detect(events.REQUESTS, IDS, before, after), [])

    def test_decline_back_to_open_is_not_a_new_approval(self):
        # active and approved are in _REQUEST_TRANSITIONS: returning to them
        # after a decline must not tell the requester (or donors) again.
        for previous in ("active", "approved", "matched", "ready_for_pickup", "pending"):
            with self.subTest(previous=previous):
                before = request(status="cancellation_requested",
                                 cr={**PENDING, "previousStatus": previous})
                after = request(status=previous,
                                cr={**DECLINED, "previousStatus": previous}, history=1)
                self.assertEqual(kinds(detect(events.REQUESTS, IDS, before, after)),
                                 [Kind.REQUEST_CANCELLATION_DECLINED])

    def test_approval_from_cancellation_requested_is_cancelled(self):
        before = request(status="cancellation_requested", cr={**PENDING, "previousStatus": "active"})
        after = request(status="cancelled", cr={**APPROVED, "previousStatus": "active"},
                        history=1, cancelledAt=T2, cancelledBy="prc")
        self.assertEqual(kinds(detect(events.REQUESTS, IDS, before, after)), [Kind.REQUEST_CANCELLED])

    def test_account_deletion_closes_requests_under_cancellation_review(self):
        from account.store import IN_PROGRESS_REQUESTS
        self.assertIn("cancellation_requested", IN_PROGRESS_REQUESTS)

    def test_decline_notifies_once_per_decision(self):
        before = request(cr=PENDING)
        after = request(cr=DECLINED, history=1)
        intents = detect(events.REQUESTS, IDS, before, after)
        self.assertEqual(kinds(intents), [Kind.REQUEST_CANCELLATION_DECLINED])
        self.assertEqual(intents[0].key, "req1_1")
        self.assertEqual(intents[0].occurred_at, T2)
        # Unrelated edit afterwards: nothing new.
        self.assertEqual(detect(events.REQUESTS, IDS, after, {**after, "notes": "x"}), [])

    def test_second_decline_after_asking_again_has_a_new_key(self):
        before = request(cr=PENDING, history=1)
        after = request(cr=DECLINED, history=2)
        self.assertEqual(detect(events.REQUESTS, IDS, before, after)[0].key, "req1_2")

    def test_approval_is_the_cancelled_status_event_only(self):
        before = request(cr=PENDING)
        after = request(status="cancelled", cr=APPROVED, history=1, cancelledAt=T2, cancelledBy="prc")
        self.assertEqual(kinds(detect(events.REQUESTS, IDS, before, after)), [Kind.REQUEST_CANCELLED])

    def test_first_seen_after_restart_uses_decision_time(self):
        intents = detect(events.REQUESTS, IDS, None, request(cr=DECLINED, history=1))
        self.assertEqual(kinds(intents), [Kind.REQUEST_CANCELLATION_DECLINED])
        self.assertEqual(intents[0].occurred_at, T2)  # filtered by the worker's window


class CancellationWorker(unittest.TestCase):
    def _worker(self, offers):
        from notifications.worker import NotificationWorker

        worker = NotificationWorker.__new__(NotificationWorker)  # skip Firestore setup
        worker._db = _FakeOffersDb(offers)
        worker._notify = mock.Mock()
        return worker

    def test_prc_approved_cancellation_tells_requester_and_sends_no_duplicate_donor_notice(self):
        # The approval closed every pending/confirmed offer in the same
        # transaction, so the active-offer query finds none: donors are told
        # once, by their offer's own "closed" notification.
        worker = self._worker({})
        data = request(status="cancelled", cr=APPROVED, history=1, cancelledBy="prc-admin")
        worker._handle(Intent(Kind.REQUEST_CANCELLED, "req1", T2, data, IDS))
        calls = worker._notify.call_args_list
        self.assertEqual(len(calls), 1)
        user, ntype, _, (title, message), route = calls[0].args
        self.assertEqual((user, ntype, route), ("u1", T.REQUEST_CANCELLATION_APPROVED, Route.ACTIVITY))
        self.assertEqual(title, "Cancellation approved")
        self.assertIn("O+", message)

    def test_direct_cancellation_closes_pending_offers_without_a_second_notice(self):
        # The requester cancelled directly (no confirmed donor). Pending offers
        # are closed; the donor's only notice comes from the closed offer.
        worker = self._worker({
            "o-pending": {"donorId": "donor-a", "status": "pending"},
            "o-pending-2": {"donorId": "donor-b", "status": "pending"},
        })
        worker._close_pending_offer_of_cancelled_request = mock.Mock(return_value=True)
        data = request(status="cancelled", cancelledBy="u1")
        worker._handle(Intent(Kind.REQUEST_CANCELLED, "req1", T2, data, IDS))
        self.assertEqual(
            worker._close_pending_offer_of_cancelled_request.call_args_list,
            [mock.call("req1", "o-pending"), mock.call("req1", "o-pending-2")],
        )
        self.assertEqual(worker._notify.call_args_list, [])  # no REQUEST_CLOSED_FOR_DONOR

    def test_legacy_confirmed_offer_on_direct_cancel_keeps_its_single_notice(self):
        # Older data: an approved offer without matchedDonorCodes. It is not
        # closed (only pending offers are) and gets the existing notice once.
        worker = self._worker({
            "o-pending": {"donorId": "donor-a", "status": "pending"},
            "o-legacy": {"donorId": "donor-b", "status": "approved"},
        })
        worker._close_pending_offer_of_cancelled_request = mock.Mock(return_value=True)
        worker._handle(Intent(Kind.REQUEST_CANCELLED, "req1", T2, request(status="cancelled", cancelledBy="u1"), IDS))
        worker._close_pending_offer_of_cancelled_request.assert_called_once_with("req1", "o-pending")
        calls = worker._notify.call_args_list
        self.assertEqual([(c.args[0], c.args[1]) for c in calls], [("donor-b", T.REQUEST_CLOSED_FOR_DONOR)])

    def test_close_failure_is_logged_not_fatal_and_sends_no_notice(self):
        worker = self._worker({"o": {"donorId": "donor-a", "status": "pending"}})
        worker._close_pending_offer_of_cancelled_request = mock.Mock(side_effect=RuntimeError("contention"))
        with self.assertLogs("notifications.worker", level="ERROR"):
            worker._handle(Intent(Kind.REQUEST_CANCELLED, "req1", T2, request(status="cancelled", cancelledBy="u1"), IDS))
        self.assertEqual(worker._notify.call_args_list, [])

    def test_fulfilled_and_expired_requests_do_not_close_offers(self):
        for kind, status in ((Kind.REQUEST_FULFILLED, "fulfilled"), (Kind.REQUEST_EXPIRED, "expired")):
            worker = self._worker({"o": {"donorId": "donor-a", "status": "pending"}})
            worker._close_pending_offer_of_cancelled_request = mock.Mock()
            worker._handle(Intent(kind, "req1", T2, request(status=status), IDS))
            worker._close_pending_offer_of_cancelled_request.assert_not_called()
            self.assertIn("donor-a", [c.args[0] for c in worker._notify.call_args_list])

    def test_closed_offer_produces_exactly_one_donor_notification(self):
        # The offer's own change (pending -> rejected) is the single notice.
        before = {"donorId": "donor-a", "status": "pending", "requestBloodType": "O+"}
        after = {**before, "status": "rejected", "rejectionReason": "request_cancelled",
                 "rejectedBy": "system", "rejectedAt": T2}
        ids = {"requestId": "req1", "offerId": "o1"}
        intents = detect(events.OFFERS, ids, before, after)
        self.assertEqual(kinds(intents), [Kind.OFFER_REJECTED])
        worker = self._worker({})
        worker._handle(intents[0])
        (user, ntype, _, (title, message), route), _ = worker._notify.call_args
        self.assertEqual((user, ntype, route), ("donor-a", T.OFFER_REJECTED, Route.MY_OFFERS))
        self.assertEqual(title, "Request cancelled")
        self.assertEqual(message, "The O+ request you offered to help with was cancelled. Thank you for offering.")
        self.assertEqual(worker._notify.call_count, 1)

    def test_requester_cancelling_after_a_declined_request_is_not_prc_approval(self):
        worker = self._worker({})
        data = request(status="cancelled", cr=DECLINED, history=1, cancelledBy="u1")
        worker._handle(Intent(Kind.REQUEST_CANCELLED, "req1", T2, data, IDS))
        self.assertEqual(worker._notify.call_args_list, [])

    def test_decline_tells_the_requester_with_prc_note(self):
        worker = self._worker({})
        data = request(cr=DECLINED, history=1)
        worker._handle(Intent(Kind.REQUEST_CANCELLATION_DECLINED, "req1_1", T2, data, IDS))
        (user, ntype, _, (title, message), route), kwargs = worker._notify.call_args
        self.assertEqual((user, ntype, route), ("u1", T.REQUEST_CANCELLATION_DECLINED, Route.ACTIVITY))
        self.assertEqual(title, "Request kept open")
        self.assertEqual(message, "PRC kept your O+ request open. Blood is processed.")
        self.assertEqual(kwargs, {"requestId": "req1"})


class ClosedOfferMessages(unittest.TestCase):
    def test_confirmed_donor(self):
        title, message = content.offer_rejected(
            {"rejectionReason": "request_cancelled", "requestBloodType": "O+", "approvedAt": T1, "donorCode": "DNR-0001"}
        )
        self.assertEqual(title, "Request cancelled")
        self.assertIn("PRC-confirmed donation for this O+ request is no longer needed", message)
        self.assertIn("don't need to go to PRC", message)

    def test_pending_donor(self):
        title, message = content.offer_rejected({"rejectionReason": "request_cancelled", "requestBloodType": "B+"})
        self.assertEqual(title, "Request cancelled")
        self.assertEqual(message, "The B+ request you offered to help with was cancelled. Thank you for offering.")

    def test_other_rejections_unchanged(self):
        for reason in (None, "request_fulfilled", "not_needed"):
            self.assertEqual(content.offer_rejected({"rejectionReason": reason})[0], "Offer not selected")


if __name__ == "__main__":
    unittest.main()
