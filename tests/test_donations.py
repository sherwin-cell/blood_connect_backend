"""Donation-first matching (Official Workflow §4.1-§4.5): the donor assigns
an already-collected, PRC-confirmed available donation to one request."""

import unittest

from donations import model

DONATION = {"donorId": "d1", "userId": "d1", "confirmedBloodType": "O+", "collectionDate": "2026-12-08",
            "availabilityStatus": "available", "nextEligibleDonationDate": "2027-03-08"}
REQUEST = {"_id": "r1", "userId": "req", "status": "approved", "bloodType": "O+", "unitsNeeded": 2,
           "donorMatching": {"status": "authorized", "units": 2}}
SUMMARY = {"acceptingOffers": True, "outstandingUnits": 2}


class Respond(unittest.TestCase):
    def test_an_available_donation_of_the_same_type(self):
        self.assertIsNone(model.respond_problem("d1", DONATION, REQUEST, SUMMARY, []))

    def test_only_the_donors_own_available_donation(self):
        self.assertIn("not yours", model.respond_problem("x", DONATION, REQUEST, SUMMARY, []))
        for status in ("pending_lab", "assigned", "released", "prc_stock", "not_usable"):
            with self.subTest(status=status):
                self.assertIn("no longer available",
                              model.respond_problem("d1", {**DONATION, "availabilityStatus": status}, REQUEST, SUMMARY, []))

    def test_same_blood_type_only(self):
        self.assertIn("needs A+", model.respond_problem("d1", DONATION, {**REQUEST, "bloodType": "A+"}, SUMMARY, []))

    def test_request_must_want_donor_blood(self):
        self.assertIn("not asking", model.respond_problem("d1", DONATION, REQUEST, {"acceptingOffers": False}, []))
        not_authorized = {**REQUEST, "donorMatching": {"status": "not_authorized"}}
        self.assertIn("no longer needs", model.respond_problem("d1", DONATION, not_authorized, None, []))
        covered = [{"id": "a", "status": "donated"}, {"id": "b", "status": "donated"}]
        self.assertIn("no longer needs", model.respond_problem("d1", DONATION, REQUEST, None, covered))

    def test_not_own_request_and_not_twice(self):
        self.assertIn("own", model.respond_problem("req", {**DONATION, "userId": "req", "donorId": "req"}, REQUEST, SUMMARY, []))
        self.assertIn("already chose",
                      model.respond_problem("d1", DONATION, REQUEST, SUMMARY, [{"id": "o", "donorId": "d1", "status": "donated"}]))

    def test_resting_does_not_block_choosing_a_request(self):
        # The next eligible date is months away: the blood is already given.
        self.assertIsNone(model.respond_problem("d1", {**DONATION, "nextEligibleDonationDate": "2099-01-01"}, REQUEST, SUMMARY, []))

    def test_offer_and_summary(self):
        offer = model.offer_for("d1_2026-12-08", DONATION, REQUEST, "DNR-0007")
        self.assertEqual((offer["status"], offer["donationId"], offer["donorCode"], offer["donatedOn"]),
                         ("donated", "d1_2026-12-08", "DNR-0007", "2026-12-08"))
        self.assertEqual(model.next_donor_code({"last": 6}), (7, "DNR-0007"))
        after = model.summary_after(REQUEST, [{"id": "d1_2026-12-08", **offer}])
        self.assertEqual(after, {"outstandingUnits": 2, "acceptingOffers": True})
        after = model.summary_after(REQUEST, [{"id": "a", "status": "donated"}, {"id": "b", "status": "donated"}])
        self.assertFalse(after["acceptingOffers"])


class Notices(unittest.TestCase):
    def test_respond_is_silent_and_not_used_tells_the_donor(self):
        from notifications import content, events
        ids = {"requestId": "r1", "offerId": "o1"}
        chosen = {"status": "donated", "source": "donation", "donorId": "d1"}
        self.assertEqual(events._detect_offer(ids, None, chosen), [])
        returned = {**chosen, "status": "not_used", "notUsedReason": "Request was cancelled"}
        self.assertEqual([i.kind for i in events._detect_offer(ids, chosen, returned)], [events.Kind.OFFER_NOT_USED])
        title, message = content.offer_not_used(returned)
        self.assertIn("Request was cancelled", message)
        self.assertIn("choose another", message)


class MatchedDonorsView(unittest.TestCase):
    def test_shows_the_prc_confirmed_type(self):
        from notifications.matched_donors import project
        offer = model.offer_for("d1_2026-12-08", {**DONATION, "confirmedBloodType": "O-"}, REQUEST, "DNR-0007")
        entry = project([offer])["matchedDonors"][0]
        self.assertEqual((entry["code"], entry["bloodType"], entry["bloodTypeConfirmed"], entry["status"]),
                         ("DNR-0007", "O-", True, "donated"))
        legacy = project([{"status": "approved", "donorBloodType": "A+", "donorCode": "DNR-0001"}])["matchedDonors"][0]
        self.assertEqual((legacy["bloodType"], legacy["bloodTypeConfirmed"]), ("A+", False))


class Alerts(unittest.TestCase):
    def test_only_owners_of_an_available_donation_of_that_type(self):
        from notifications.matching import select_donation_owners
        donations = [
            {"userId": "a", "confirmedBloodType": "O+", "availabilityStatus": "available"},
            {"userId": "b", "confirmedBloodType": "O+", "availabilityStatus": "pending_lab"},
            {"userId": "c", "confirmedBloodType": "A+", "availabilityStatus": "available"},
            {"userId": "d", "confirmedBloodType": "O+", "availabilityStatus": "available"},
            {"userId": "req", "confirmedBloodType": "O+", "availabilityStatus": "available"},
            {"userId": "a", "confirmedBloodType": "O+", "availabilityStatus": "available"},
        ]
        donors = {"d": {"donorActivationStatus": "withdrawn"}}
        picked = select_donation_owners(request={"bloodType": "O+"}, requester_id="req",
                                        donations=donations, donors=donors, limit=10)
        self.assertEqual(picked, ["a"])


if __name__ == "__main__":
    unittest.main()
