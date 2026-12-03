"""Donor application cancellation (Official Workflow §3.2, W12): the
applicant is told PRC's decision once; going back to approved after a
declined request is not a second approval notice."""

import unittest

from notifications import content, events
from notifications.events import Kind, detect

IDS = {"donorId": "d1"}


def donor(status, request=None, history=0, **extra):
    data = {"applicationStatus": status, "donorStatus": status, "reviewEventId": "rev1", **extra}
    if request is not None:
        data["cancellationRequest"] = request
        data["cancellationHistory"] = [{}] * history
    return data


class DonorCancellationEvents(unittest.TestCase):
    def test_asking_is_silent(self):
        before = donor("approved")
        after = donor("cancellation_requested", {"status": "pending", "previousStatus": "approved"})
        self.assertEqual(detect(events.DONORS, IDS, before, after), [])

    def test_confirmed_notifies_once(self):
        before = donor("cancellation_requested", {"status": "pending"})
        after = donor("cancelled", {"status": "approved"}, history=1)
        intents = detect(events.DONORS, IDS, before, after)
        self.assertEqual([(i.kind, i.ids["decision"], i.key) for i in intents],
                         [(Kind.DONOR_CANCELLATION_DECIDED, "approved", "d1_1")])
        self.assertEqual(detect(events.DONORS, IDS, after, {**after, "note": "x"}), [])

    def test_declined_is_not_a_second_approval(self):
        before = donor("cancellation_requested", {"status": "pending"})
        after = donor("approved", {"status": "declined", "decisionNote": "Talk to PRC"}, history=1)
        kinds = [i.kind for i in detect(events.DONORS, IDS, before, after)]
        self.assertEqual(kinds, [Kind.DONOR_CANCELLATION_DECIDED])


class Wording(unittest.TestCase):
    def test_messages(self):
        title, message = content.donor_cancellation(
            donor("cancelled", {"decisionNote": "Thank you."}, reapplicationAllowed=True), "approved")
        self.assertEqual(title, "Donor application cancelled")
        self.assertIn("PRC allows you to apply again.", message)
        title, message = content.donor_cancellation(donor("approved", {"decisionNote": "Talk to PRC"}), "declined")
        self.assertEqual(title, "Cancellation request declined")
        self.assertIn("Reason: Talk to PRC", message)


if __name__ == "__main__":
    unittest.main()
