"""An active donor who does not want to donate: a pause keeps them out of
alerts; a pending request to stop does too; PRC's decision is notified."""

import unittest
from datetime import date, datetime, timezone

from notifications import content, events
from notifications.events import Kind, detect
from notifications.matching import donor_paused, is_donor_eligible

TODAY = date(2026, 12, 2)
ACTIVE = {"donorStatus": "approved", "isDonor": True, "isAvailableForDonation": True,
          "nextEligibleDonationDate": "2026-01-01"}


class Eligibility(unittest.TestCase):
    def test_active_donor_is_eligible(self):
        self.assertTrue(is_donor_eligible(ACTIVE, TODAY))

    def test_pause_until_resumed_or_until_a_date(self):
        self.assertFalse(is_donor_eligible({**ACTIVE, "donorPause": {"paused": True, "until": None}}, TODAY))
        later = datetime(2027, 1, 1, tzinfo=timezone.utc)
        self.assertTrue(donor_paused({"donorPause": {"paused": True, "until": later}}, TODAY))
        ended = datetime(2026, 11, 1, tzinfo=timezone.utc)
        self.assertTrue(is_donor_eligible({**ACTIVE, "donorPause": {"paused": True, "until": ended}}, TODAY))
        self.assertTrue(is_donor_eligible({**ACTIVE, "donorPause": {"paused": False, "until": None}}, TODAY))

    def test_pending_request_to_stop(self):
        self.assertFalse(is_donor_eligible({**ACTIVE, "withdrawalRequest": {"status": "pending"}}, TODAY))
        self.assertTrue(is_donor_eligible({**ACTIVE, "withdrawalRequest": {"status": "declined"}}, TODAY))


class WithdrawalNotice(unittest.TestCase):
    ids = {"donorId": "d1"}

    def test_decision_notifies_once(self):
        before = {**ACTIVE, "withdrawalRequest": {"status": "pending"}}
        after = {**ACTIVE, "isDonor": False, "donorActivationStatus": "withdrawn",
                 "withdrawalRequest": {"status": "approved", "decidedAt": datetime(2026, 12, 2, tzinfo=timezone.utc)}}
        intents = detect(events.DONORS, self.ids, before, after)
        self.assertEqual([(i.kind, i.ids["decision"]) for i in intents], [(Kind.DONOR_WITHDRAWAL_DECIDED, "approved")])
        self.assertEqual(detect(events.DONORS, self.ids, after, dict(after)), [])

    def test_asking_and_pausing_are_silent(self):
        self.assertEqual(detect(events.DONORS, self.ids, ACTIVE, {**ACTIVE, "withdrawalRequest": {"status": "pending"}}), [])
        self.assertEqual(detect(events.DONORS, self.ids, ACTIVE, {**ACTIVE, "donorPause": {"paused": True}}), [])

    def test_wording(self):
        self.assertEqual(content.donor_withdrawal({}, "approved")[0], "You are no longer an active donor")
        self.assertIn("Reason: Call PRC",
                      content.donor_withdrawal({"withdrawalRequest": {"decisionNote": "Call PRC"}}, "declined")[1])


if __name__ == "__main__":
    unittest.main()
