"""scripts/migrate_request_statuses.py and the worker's view of it: legacy
active/matched become "approved" without notifying anyone."""

import unittest

from notifications import events
from notifications.events import detect
from scripts.migrate_request_statuses import request_changes, summary_changes


class MigrateStatuses(unittest.TestCase):
    def test_legacy_values_become_approved(self):
        self.assertEqual(request_changes({"status": "active"}), {"status": "approved"})
        self.assertEqual(request_changes({"status": "matched"}), {"status": "approved"})
        self.assertEqual(summary_changes({"status": "matched"}), {"status": "approved"})

    def test_other_statuses_are_left_alone(self):
        for status in ("pending", "approved", "ready_for_pickup", "fulfilled", "cancelled", "rejected"):
            with self.subTest(status=status):
                self.assertEqual(request_changes({"status": status}), {})

    def test_cancellation_under_review_keeps_its_status(self):
        changes = request_changes({
            "status": "cancellation_requested",
            "cancellationRequest": {"status": "pending", "previousStatus": "matched",
                                    "previousSummaryStatus": "active"},
        })
        self.assertEqual(changes, {"cancellationRequest.previousStatus": "approved",
                                   "cancellationRequest.previousSummaryStatus": "approved"})

    def test_the_migration_notifies_nobody(self):
        ids = {"requestId": "r1"}
        for legacy in ("active", "matched"):
            with self.subTest(legacy=legacy):
                self.assertEqual(detect(events.REQUESTS, ids, {"status": legacy}, {"status": "approved"}), [])

    def test_back_from_ready_for_pickup_is_not_a_new_approval(self):
        self.assertEqual(
            detect(events.REQUESTS, {"requestId": "r1"}, {"status": "ready_for_pickup"}, {"status": "approved"}), []
        )

    def test_approval_from_review_still_notifies(self):
        intents = detect(events.REQUESTS, {"requestId": "r1"}, {"status": "pending"}, {"status": "approved"})
        self.assertEqual([i.kind for i in intents], [events.Kind.REQUEST_APPROVED])


if __name__ == "__main__":
    unittest.main()
