"""Tests for request numbers (request_numbers/request_number.py and the
worker hook). Run: python -m unittest tests.test_request_number
"""

import threading
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

from request_numbers.request_number import (
    MAX_SEQUENCE,
    RequestNumberService,
    YearFull,
    format_request_number,
    has_request_number,
    parse_request_number,
)
from tests.test_member_id import FakeDb


def utc(year, month=6, day=15, hour=12):
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


def make(requests=None, summaries=None):
    db = FakeDb()
    for rid, data in (requests or {}).items():
        db.put(f"blood_requests/{rid}", data)
    for rid, data in (summaries or {}).items():
        db.put(f"request_summaries/{rid}", data)
    return db, RequestNumberService(db, run_in_transaction=db.run)


def request(db, rid):
    return db.docs.get(f"blood_requests/{rid}", {})


class Format(unittest.TestCase):
    def test_format_and_parse(self):
        self.assertEqual(format_request_number(2026, 123), "BR-2026-000123")
        self.assertEqual(format_request_number(2027, MAX_SEQUENCE), "BR-2027-999999")
        self.assertEqual(parse_request_number("BR-2026-000123"), (2026, 123))
        for bad in ("BR-2026-000000", "BC-2026-000001", "BR-20261130-9ZK", None, 5):
            self.assertIsNone(parse_request_number(bad), bad)

    def test_has_request_number(self):
        self.assertTrue(has_request_number({"requestNumber": "BR-2026-000001"}))
        self.assertFalse(has_request_number({}))
        self.assertFalse(has_request_number({"requestNumber": "#ABC123"}))
        self.assertFalse(has_request_number(None))


class Assign(unittest.TestCase):
    def test_first_request_of_the_year(self):
        db, service = make({"r1": {"createdAt": utc(2026), "status": "pending"}})
        result = service.assign("r1")
        self.assertEqual(result.request_number, "BR-2026-000001")
        self.assertTrue(result.created)
        self.assertEqual(request(db, "r1")["requestNumber"], "BR-2026-000001")
        self.assertEqual(request(db, "r1")["requestSequence"], 1)
        self.assertEqual(request(db, "r1")["requestYear"], 2026)
        self.assertEqual(db.docs["request_number_counters/2026"]["lastSequence"], 1)
        self.assertEqual(db.docs["request_numbers/BR-2026-000001"]["requestId"], "r1")

    def test_sequence_continues_and_never_repeats(self):
        db, service = make({f"r{i}": {"createdAt": utc(2026)} for i in range(1, 4)})
        numbers = [service.assign(f"r{i}").request_number for i in range(1, 4)]
        self.assertEqual(numbers, ["BR-2026-000001", "BR-2026-000002", "BR-2026-000003"])

    def test_existing_number_is_never_changed(self):
        db, service = make({"r1": {"createdAt": utc(2026), "requestNumber": "BR-2026-000042"}})
        result = service.assign("r1")
        self.assertEqual(result.request_number, "BR-2026-000042")
        self.assertFalse(result.created)
        self.assertEqual(db.commits, 1)  # read-only transaction, nothing written
        self.assertNotIn("request_number_counters/2026", db.docs)

    def test_year_in_philippine_time(self):
        # 31 Dec 2026 17:00 UTC is already 1 Jan 2027 in the Philippines.
        db, service = make({"r1": {"createdAt": datetime(2026, 12, 31, 17, tzinfo=timezone.utc)}})
        self.assertEqual(service.assign("r1").request_number, "BR-2027-000001")

    def test_each_year_starts_at_one(self):
        db, service = make({"a": {"createdAt": utc(2026)}, "b": {"createdAt": utc(2027)}})
        self.assertEqual(service.assign("a").request_number, "BR-2026-000001")
        self.assertEqual(service.assign("b").request_number, "BR-2027-000001")

    def test_skips_a_number_already_claimed(self):
        db, service = make({"r1": {"createdAt": utc(2026)}})
        db.put("request_numbers/BR-2026-000001", {"requestId": "old"})
        self.assertEqual(service.assign("r1").request_number, "BR-2026-000002")

    def test_copies_the_number_to_the_donor_summary(self):
        db, service = make({"r1": {"createdAt": utc(2026)}}, {"r1": {"status": "active"}})
        service.assign("r1")
        self.assertEqual(db.docs["request_summaries/r1"]["requestNumber"], "BR-2026-000001")

    def test_no_summary_is_created(self):
        db, service = make({"r1": {"createdAt": utc(2026)}})
        service.assign("r1")
        self.assertNotIn("request_summaries/r1", db.docs)

    def test_deleted_request(self):
        db, service = make()
        self.assertIsNone(service.assign("gone"))
        self.assertEqual(db.docs, {})

    def test_year_full(self):
        db, service = make({"r1": {"createdAt": utc(2026)}})
        db.put("request_number_counters/2026", {"lastSequence": MAX_SEQUENCE})
        with self.assertRaises(YearFull):
            service.assign("r1")
        self.assertNotIn("requestNumber", request(db, "r1"))

    def test_concurrent_requests_get_different_numbers(self):
        db, service = make({f"r{i}": {"createdAt": utc(2026)} for i in range(20)})
        results = {}

        def work(i):
            results[i] = service.assign(f"r{i}").request_number

        threads = [threading.Thread(target=work, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(set(results.values())), 20)
        self.assertEqual(db.docs["request_number_counters/2026"]["lastSequence"], 20)


class WorkerHook(unittest.TestCase):
    def _worker(self):
        from notifications.worker import NotificationWorker
        worker = NotificationWorker.__new__(NotificationWorker)
        worker._request_numbers = mock.Mock()
        worker._stats = {"errors": 0}
        return worker

    def _change(self, collection, after):
        return SimpleNamespace(collection=collection, ids={"requestId": "r1"}, after=after)

    def test_assigns_only_to_requests_without_a_number(self):
        worker = self._worker()
        worker._ensure_request_number(self._change("blood_requests", {"status": "pending"}))
        worker._request_numbers.assign.assert_called_once_with("r1")

        worker = self._worker()
        worker._ensure_request_number(
            self._change("blood_requests", {"requestNumber": "BR-2026-000001"}))
        worker._request_numbers.assign.assert_not_called()

        worker = self._worker()
        worker._ensure_request_number(self._change("donors", {}))
        worker._request_numbers.assign.assert_not_called()

    def test_failure_is_logged_not_raised(self):
        worker = self._worker()
        worker._request_numbers.assign.side_effect = RuntimeError("down")
        worker._ensure_request_number(self._change("blood_requests", {}))
        self.assertEqual(worker._stats["errors"], 1)

    def test_initial_snapshot_is_numbered_oldest_first(self):
        from notifications.worker import _created_order

        def change(created):
            return SimpleNamespace(document=SimpleNamespace(to_dict=lambda: {"createdAt": created}))

        old, new, unknown = change(utc(2026, 1)), change(utc(2026, 11)), change(None)
        self.assertEqual(sorted([unknown, new, old], key=_created_order), [old, new, unknown])


if __name__ == "__main__":
    unittest.main()
