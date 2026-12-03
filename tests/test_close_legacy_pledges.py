import unittest

from scripts.close_legacy_pledges import is_open_pledge, remaining_offers


class CloseLegacyPledges(unittest.TestCase):
    def test_open_pledges(self):
        for status in ("pending", "approved", "accepted", " Approved "):
            self.assertTrue(is_open_pledge({"status": status}), status)

    def test_kept(self):
        # Donated pledges are history; closed ones stay closed.
        for status in ("donated", "withdrawn", "rejected", "not_used"):
            self.assertFalse(is_open_pledge({"status": status}), status)
        # Responses with donated blood are never touched.
        self.assertFalse(is_open_pledge({"status": "donated", "source": "donation"}))
        self.assertFalse(is_open_pledge({"status": "pending", "source": "donation"}))

    def test_remaining_offers_no_longer_count(self):
        offers = [
            {"id": "a", "status": "approved"},
            {"id": "b", "status": "donated"},
            {"id": "c", "status": "donated", "source": "donation"},
        ]
        self.assertEqual(
            [o["status"] for o in remaining_offers(offers)],
            ["withdrawn", "donated", "donated"],
        )
        # The input is not changed.
        self.assertEqual(offers[0]["status"], "approved")


if __name__ == "__main__":
    unittest.main()
