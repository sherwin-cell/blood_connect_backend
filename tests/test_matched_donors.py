"""Matched Donors projection (W21): only anonymised, assigned donors reach the requester."""

import unittest
from datetime import datetime, timezone
from unittest import mock

from notifications import matched_donors
from notifications.matched_donors import MATCHED_DONORS, PENDING_RESPONSES, project, sync


def _at(day, hour=9):
    return datetime(2026, 11, day, hour, tzinfo=timezone.utc)


class Project(unittest.TestCase):
    def test_only_confirmed_offers_and_only_anonymised_fields(self):
        fields = project([
            {"status": "approved", "donorId": "secretUid", "donorName": "Maria",
             "donorBloodType": "a+", "donorCode": "DNR-0023", "approvedAt": _at(16)},
            {"status": "pending", "donorId": "uid2", "donorBloodType": "A+"},
            {"status": "rejected", "donorId": "uid3", "donorCode": "DNR-0024"},
            {"status": "withdrawn", "donorId": "uid4"},
        ])
        self.assertEqual(fields[PENDING_RESPONSES], 1)
        self.assertEqual(fields[MATCHED_DONORS], [{
            "code": "DNR-0023", "bloodType": "A+", "bloodTypeConfirmed": False, "status": "matched",
            "confirmedAt": _at(16), "donatedAt": None,
        }])
        self.assertNotIn("secretUid", repr(fields))
        self.assertNotIn("Maria", repr(fields))

    def test_donated_and_legacy_accepted_count_as_assigned(self):
        donors = project([
            {"status": "donated", "donorCode": "DNR-0002", "donorBloodType": "O+",
             "approvedAt": _at(17), "donatedAt": _at(18)},
            {"status": "accepted", "donorCode": "DNR-0001", "requestBloodType": "O+",
             "approvedAt": _at(16)},
        ])[MATCHED_DONORS]
        # Earliest confirmed first.
        self.assertEqual([d["code"] for d in donors], ["DNR-0001", "DNR-0002"])
        self.assertEqual([d["status"] for d in donors], ["matched", "donated"])
        self.assertEqual(donors[1]["donatedAt"], _at(18))

    def test_a_missing_or_invalid_code_is_never_made_up(self):
        for stored in (None, "", "Maria", "DNR-12", "DNR-AB12"):
            donors = project([{"status": "approved", "donorCode": stored}])[MATCHED_DONORS]
            self.assertIsNone(donors[0]["code"], stored)
            self.assertEqual(donors[0]["bloodType"], "—")

    def test_no_offers(self):
        self.assertEqual(project([]), {MATCHED_DONORS: [], PENDING_RESPONSES: 0})


class _Snap:
    def __init__(self, data):
        self._data = data
        self.exists = data is not None

    def to_dict(self):
        return dict(self._data or {})


class Sync(unittest.TestCase):
    def _db(self, request, offers):
        db = mock.MagicMock()
        ref = db.collection.return_value.document.return_value
        ref.get.return_value = _Snap(request)
        ref.collection.return_value.stream.return_value = [_Snap(o) for o in offers]
        return db, ref

    def test_writes_only_when_the_projection_changed(self):
        offers = [{"status": "approved", "donorCode": "DNR-0001", "approvedAt": _at(16)}]
        db, ref = self._db({"status": "active"}, offers)
        self.assertTrue(sync(db, "req1"))
        ref.update.assert_called_once_with(project(offers))

        db, ref = self._db({"status": "active", **project(offers)}, offers)
        self.assertFalse(sync(db, "req1"))
        ref.update.assert_not_called()

    def test_a_deleted_request_is_skipped(self):
        db, ref = self._db(None, [])
        self.assertFalse(sync(db, "gone"))
        ref.update.assert_not_called()


class WorkerHook(unittest.TestCase):
    def _worker(self):
        from notifications.worker import NotificationWorker
        with mock.patch("notifications.worker.Outbox"), mock.patch("notifications.worker.Delivery"), \
                mock.patch("notifications.worker.RequestNumberService"):
            return NotificationWorker(mock.MagicMock(), settings=mock.MagicMock())

    def _change(self, collection, before, after, initial=False):
        from notifications.worker import _Change
        return _Change(collection, {"requestId": "req1", "offerId": "o1"}, before, after, initial,
                       _at(1))

    def test_offer_changes_rebuild_the_request_and_the_backfill_runs_once(self):
        from notifications import events
        worker = self._worker()
        with mock.patch.object(matched_donors, "sync") as sync_mock:
            # First snapshot: two offers of the same request -> one rebuild.
            worker._sync_matched_donors(self._change(events.OFFERS, None, {"status": "pending"}, True))
            worker._sync_matched_donors(self._change(events.OFFERS, None, {"status": "approved"}, True))
            self.assertEqual(sync_mock.call_count, 1)
            # A later change always rebuilds.
            worker._sync_matched_donors(
                self._change(events.OFFERS, {"status": "pending"}, {"status": "approved"}))
            self.assertEqual(sync_mock.call_count, 2)
            # Other collections never do.
            worker._sync_matched_donors(self._change(events.REQUESTS, None, {"status": "active"}))
            self.assertEqual(sync_mock.call_count, 2)

    def test_a_failure_is_counted_and_retried_next_time(self):
        from notifications import events
        worker = self._worker()
        with mock.patch.object(matched_donors, "sync", side_effect=RuntimeError("down")) as sync_mock:
            worker._sync_matched_donors(self._change(events.OFFERS, None, {"status": "approved"}, True))
            worker._sync_matched_donors(self._change(events.OFFERS, None, {"status": "approved"}, True))
        self.assertEqual(sync_mock.call_count, 2)  # not marked synced after a failure
        self.assertEqual(worker._stats["errors"], 2)


if __name__ == "__main__":
    unittest.main()
