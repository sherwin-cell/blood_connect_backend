"""scripts/backfill_request_summaries.py: the donor card has no component and
gains generalLocation / neededByTime (Official Workflow §4.3, W18)."""

import unittest

from firebase_admin import firestore

from prc_stock.service import general_location
from scripts.backfill_request_summaries import summary_changes


class BackfillSummaries(unittest.TestCase):
    def test_removes_component_and_adds_location_and_time(self):
        changes = summary_changes(
            {"component": "Whole Blood", "bloodType": "A+"},
            {"hospitalMunicipality": "Bulan", "hospitalProvince": "Sorsogon", "neededByTime": "08:30"},
        )
        self.assertIs(changes["component"], firestore.DELETE_FIELD)
        self.assertEqual(changes["generalLocation"], "Bulan, Sorsogon")
        self.assertEqual(changes["neededByTime"], "08:30")

    def test_nothing_to_do_for_an_up_to_date_summary(self):
        self.assertEqual(summary_changes({"generalLocation": "Bulan, Sorsogon"},
                                         {"hospitalMunicipality": "Bulan"}), {})

    def test_general_location(self):
        self.assertEqual(general_location({"hospitalMunicipality": "Gubat"}), "Gubat, Sorsogon")
        self.assertIsNone(general_location({}))


if __name__ == "__main__":
    unittest.main()
