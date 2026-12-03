"""Step 4 (Ready for Pickup, partial fulfillment) on the backend.
Run: python -m unittest discover -s tests -t ."""

import json
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from notifications import content, events
from notifications.constants import PH_TZ
from notifications.events import Kind, detect
from prc_stock.model import (
    accepting_offers,
    covered_by_prc_stock,
    donor_units_wanted,
    matching_authorized,
    has_committed_blood,
    outstanding_units,
    quantities,
    reservation_limits,
)
from prc_stock.service import Code, Notice, Outcome, plan_notice

TABLE = json.loads((Path(__file__).parent / "fixtures" / "fulfillment_cases.json").read_text("utf-8"))
NOW = datetime(2026, 11, 26, 3, 0, tzinfo=timezone.utc)
TS = "SERVER_TIMESTAMP"
GOOD = "Claim at PRC Sorsogon Chapter blood bank before 5 PM. Bring a valid ID."


class SharedTable(unittest.TestCase):
    """The same cases the admin portal (JS) and the app (Dart) check."""

    def test_every_case(self):
        self.assertGreaterEqual(len(TABLE["cases"]), 10)
        for case in TABLE["cases"]:
            with self.subTest(case["name"]):
                q = quantities(case["request"], case["offers"])
                low, high = reservation_limits(case["request"], case["offers"])
                got = {k: q[k] for k in case["expect"] if k in q}
                got["acceptingOffers"] = accepting_offers(case["request"]["status"], q)
                got["maxReservation"] = high
                got["minReservation"] = low
                self.assertEqual(got, case["expect"])

    def test_outstanding_counts_both_release_kinds(self):
        request = {"unitsRequired": 4, "prcStock": {"reservedUnits": 1},
                   "fulfillment": {"releasedFromStock": 1, "releasedFromDonors": 1}}
        self.assertEqual(outstanding_units(request), 1)
        self.assertFalse(covered_by_prc_stock(request))
        request["fulfillment"]["releasedFromDonors"] = 2
        self.assertTrue(covered_by_prc_stock(request))


def open_request(**extra):
    return {"id": "r1", "requesterId": "u1", "status": "active", "bloodType": "O+",
            "unitsRequired": 3, **extra}


class StockNoticeLimits(unittest.TestCase):
    def plan(self, request, units, offers=()):
        return plan_notice(request, Notice(units, GOOD), "prc", NOW, TS, list(offers))

    def test_released_and_allocated_units_leave_less_to_reserve(self):
        request = open_request(
            fulfillment={"releasedFromStock": 1, "releasedFromDonors": 0},
            donorCollections={"o": {"usableUnits": 2, "allocatedUnits": 1, "releasedUnits": 0}},
        )
        offers = [{"id": "o", "status": "donated"}]
        refused = self.plan(request, 2, offers)
        self.assertIsInstance(refused, Outcome)
        self.assertEqual(refused.code, Code.INVALID_UNITS)
        self.assertIn("between 1 and 1", refused.message)
        ok = self.plan(request, 1, offers)
        self.assertEqual(ok.request_update["prcStock"]["reservedUnits"], 1)

    def test_cannot_drop_below_stock_already_ready(self):
        request = open_request(status="ready_for_pickup", prcStock={"reservedUnits": 2},
                               pickup={"fromStock": 2, "instructions": "PRC desk", "windowHours": 12})
        refused = self.plan(request, 1)
        self.assertEqual(refused.code, Code.INVALID_UNITS)
        self.assertIn("already ready for pickup", refused.message)
        self.assertNotIsInstance(self.plan(request, 3), Outcome)

    def test_nothing_left_to_reserve(self):
        request = open_request(unitsRequired=1, fulfillment={"releasedFromStock": 0, "releasedFromDonors": 1},
                               donorCollections={"o": {"usableUnits": 1, "allocatedUnits": 1, "releasedUnits": 1}})
        refused = self.plan(request, 1, [{"id": "o", "status": "donated"}])
        self.assertEqual((refused.status, refused.code), (409, Code.NOTHING_TO_RESERVE))

    def test_ready_for_pickup_is_open_to_a_new_notice(self):
        self.assertNotIsInstance(self.plan(open_request(status="ready_for_pickup"), 1), Outcome)

    def test_revision_bumps_and_summary_gets_accepting_offers(self):
        plan = self.plan(open_request(fulfillmentRevision=4), 1, [{"id": "a", "status": "approved"}])
        self.assertEqual(plan.request_update["fulfillmentRevision"], 5)
        # N 3, S 1, one confirmed donor: U = 3 - 1 - 1 = 1, still accepting.
        self.assertEqual(plan.summary_update["outstandingUnits"], 2)
        self.assertTrue(plan.summary_update["acceptingOffers"])
        covered = self.plan(open_request(status="matched"), 1,
                            [{"id": "a", "status": "approved"}, {"id": "b", "status": "donated"}])
        self.assertFalse(covered.summary_update["acceptingOffers"])

    def test_pending_approval_waits_for_matching_authorization(self):
        # Official Workflow §2.2 B: approving with PRC stock does not open the
        # rest to donors; PRC authorizes donor matching separately.
        plan = self.plan(open_request(status="pending"), 1)
        self.assertTrue(plan.approve)
        self.assertEqual(plan.request_update["donorMatching"], {"status": "not_authorized"})
        self.assertEqual(plan.summary["outstandingUnits"], 2)
        self.assertFalse(plan.summary["acceptingOffers"])
        self.assertEqual(plan.request_update["fulfillmentRevision"], 1)

    def test_authorized_matching_caps_the_units_donors_see(self):
        authorized = {"donorMatching": {"status": "authorized", "units": 1}}
        plan = self.plan(open_request(**authorized), 1)
        # N 3, S 1: 2 outstanding, but PRC authorized donors for 1.
        self.assertEqual(plan.summary_update["outstandingUnits"], 1)
        self.assertTrue(plan.summary_update["acceptingOffers"])
        not_yet = self.plan(open_request(donorMatching={"status": "not_authorized"}), 1)
        self.assertFalse(not_yet.summary_update["acceptingOffers"])

    def test_matching_helpers(self):
        q = {"outstanding": 2, "coverage": 1, "stillNeeded": 1}
        self.assertTrue(matching_authorized({}))  # legacy request
        self.assertFalse(matching_authorized({"donorMatching": {"status": "not_authorized"}}))
        self.assertEqual(donor_units_wanted({"donorMatching": {"status": "not_authorized"}}, q), 0)
        self.assertEqual(donor_units_wanted({"donorMatching": {"status": "authorized", "units": 3}}, q), 1)
        self.assertEqual(donor_units_wanted({"donorMatching": {"status": "authorized", "units": 1}}, q), 0)
        self.assertFalse(accepting_offers("active", q, {"donorMatching": {"status": "not_authorized"}}))
        self.assertTrue(accepting_offers("active", q, {}))


TODAY = date(2026, 11, 26)


def overdue(**extra):
    return {"status": "active", "unitsRequired": 2,
            "neededByDate": datetime(2026, 11, 20, tzinfo=PH_TZ), "createdAt": NOW - timedelta(days=1),
            **extra}


class CommittedBlood(unittest.TestCase):
    def test_uncommitted_request(self):
        self.assertFalse(has_committed_blood(overdue(), []))
        self.assertFalse(has_committed_blood(overdue(), [
            {"id": "p", "status": "pending"}, {"id": "w", "status": "withdrawn"},
            {"id": "x", "status": "rejected"}]))
        # Notice log alone, zero reservation: nothing committed.
        self.assertFalse(has_committed_blood(
            overdue(prcStock={"reservedUnits": 0}, prcStockNotices=[{"reservedUnits": 1}]), []))

    def test_each_commitment_is_skipped(self):
        cases = {
            "confirmed donor": (overdue(), [{"id": "a", "status": "approved"}]),
            "legacy accepted donor": (overdue(), [{"id": "a", "status": "accepted"}]),
            "collected donor": (overdue(), [{"id": "a", "status": "donated"}]),
            "PRC reservation": (overdue(prcStock={"reservedUnits": 1}), []),
            "released units": (overdue(fulfillment={"releasedFromStock": 1, "releasedFromDonors": 0}), []),
            "allocated donor units": (overdue(donorCollections={"o": {"usableUnits": 1, "allocatedUnits": 1}}), []),
        }
        for name, (request, offers) in cases.items():
            with self.subTest(name):
                self.assertTrue(has_committed_blood(request, offers))

    def test_ready_for_pickup_is_committed(self):
        self.assertTrue(has_committed_blood({"status": "ready_for_pickup"}, []))


def entry(entry_id, kind, **extra):
    return {"id": entry_id, "type": kind, "at": NOW, "by": "prc", "fromStock": 0, "donorUnits": [], **extra}


class FulfillmentLogEvents(unittest.TestCase):
    ids = {"requestId": "r1"}

    def logged(self, before, after):
        return [i for i in detect(events.REQUESTS, self.ids, before, after)
                if i.kind == Kind.REQUEST_FULFILLMENT_LOGGED]

    def test_one_intent_per_new_entry(self):
        before = {"status": "matched", "fulfillmentLog": [entry("e1", "assessed")]}
        after = {"status": "ready_for_pickup",
                 "fulfillmentLog": [entry("e1", "assessed"), entry("e2", "ready", fromStock=1)]}
        intents = self.logged(before, after)
        self.assertEqual([(i.ids["entryType"], i.key) for i in intents], [("ready", "r1_e2")])
        self.assertEqual(intents[0].occurred_at, NOW)
        # Re-processing the same document: nothing new.
        self.assertEqual(self.logged(after, dict(after)), [])

    def test_internal_entries_and_completing_release_are_silent(self):
        after = {"fulfillmentLog": [entry("a", "assessed"), entry("b", "allocated"), entry("c", "unready"),
                                    entry("d", "released", fromStock=1, completes=True),
                                    entry("e", "cleared_on_completion")]}
        self.assertEqual(self.logged({"fulfillmentLog": []}, after), [])

    def test_extended_released_returned(self):
        after = {"fulfillmentLog": [entry("x", "extended"), entry("y", "released", fromStock=1, completes=False),
                                    entry("z", "returned_to_stock", fromStock=1)]}
        self.assertEqual([i.ids["entryType"] for i in self.logged({}, after)],
                         ["extended", "released", "returned_to_stock"])

    def test_malformed_log_is_ignored(self):
        self.assertEqual(self.logged(None, {"fulfillmentLog": "x"}), [])
        self.assertEqual(self.logged(None, {"fulfillmentLog": [None, 3, {"type": "ready"}]}), [])

    def test_status_change_to_ready_for_pickup_is_not_an_approval(self):
        intents = detect(events.REQUESTS, self.ids, {"status": "matched"}, {"status": "ready_for_pickup"})
        self.assertEqual(intents, [])


class NoLongerReady(unittest.TestCase):
    ids = {"requestId": "req1"}

    def test_only_a_no_show_is_told_to_the_requester(self):
        before = {"status": "ready_for_pickup", "fulfillmentLog": []}
        no_show = {"status": "active",
                   "fulfillmentLog": [entry("u1", "unready", fromStock=1, noShow=True)]}
        other = {"status": "active", "fulfillmentLog": [entry("u2", "unready", fromStock=1)]}
        self.assertEqual([i.ids["entryType"] for i in detect(events.REQUESTS, self.ids, before, no_show)
                          if i.kind == Kind.REQUEST_FULFILLMENT_LOGGED], ["unready"])
        self.assertEqual([i for i in detect(events.REQUESTS, self.ids, before, other)
                          if i.kind == Kind.REQUEST_FULFILLMENT_LOGGED], [])

    def test_wording(self):
        title, message = content.request_no_longer_ready({"bloodType": "A+"}, {})
        self.assertEqual(title, "Blood no longer ready for pickup")
        self.assertIn("Please wait for a new Ready for Pickup notice", message)


class Wording(unittest.TestCase):
    def test_ready_for_pickup_shows_units_deadline_and_instructions(self):
        ready_at = datetime(2026, 11, 27, 1, 30, tzinfo=timezone.utc)  # 9:30 AM PH
        request = {"bloodType": "O+", "pickup": {"fromStock": 1, "instructions": "Blood bank desk.",
                                                 "readyAt": ready_at, "windowHours": 12}}
        ready = entry("e1", "ready", fromStock=1, donorUnits=[{"offerId": "o", "units": 1}],
                      instructions="Blood bank desk.")
        title, message = content.request_ready_for_pickup(request, ready)
        self.assertEqual(title, "Blood ready for pickup")
        self.assertEqual(message, "2 units of O+ are ready at PRC Sorsogon. Pick up by Nov 27, 9:30 PM. "
                                  "Blood bank desk.")

    def test_partly_ready_says_the_rest_is_still_coming(self):
        ready_at = datetime(2026, 11, 27, 1, 30, tzinfo=timezone.utc)  # 9:30 AM PH
        request = {"bloodType": "A+", "unitsRequired": 2, "prcStock": {"reservedUnits": 1},
                   "pickup": {"fromStock": 1, "readyAt": ready_at, "windowHours": 12}}
        _, message = content.request_ready_for_pickup(request, entry("e1", "ready", fromStock=1))
        self.assertEqual(message, "1 unit of A+ is ready at PRC Sorsogon. Pick up by Nov 27, 9:30 PM. "
                                  "The other 1 unit is still being arranged; you will be notified when ready.")
        request["unitsRequired"] = 3
        _, message = content.request_ready_for_pickup(request, entry("e1", "ready", fromStock=1))
        self.assertIn("The other 2 units are still being arranged", message)

    def test_ready_processed_after_the_pickup_closed_still_reads_well(self):
        _, message = content.request_ready_for_pickup(
            {"bloodType": "O+"}, entry("e1", "ready", fromStock=1, instructions="Desk 2."))
        self.assertEqual(message, "1 unit of O+ is ready at PRC Sorsogon. Desk 2.")

    def test_released_count_is_the_count_at_that_release(self):
        log = [entry("r1", "released", fromStock=1), entry("x", "assessed"),
               entry("r2", "released", donorUnits=[{"offerId": "o", "units": 1}])]
        request = {"bloodType": "B+", "unitsRequired": 3, "fulfillmentLog": log,
                   "fulfillment": {"releasedFromStock": 1, "releasedFromDonors": 1}}
        self.assertEqual(content.request_units_released(request, log[0])[0], "1 of 3 units released")
        self.assertEqual(content.request_units_released(request, log[2])[0], "2 of 3 units released")

    def test_extended_uses_the_logged_deadline(self):
        _, message = content.request_pickup_extended(
            {"bloodType": "A+"}, {"deadline": datetime(2026, 11, 28, 13, 30, tzinfo=timezone.utc)})
        self.assertIn("to Nov 28, 9:30 PM.", message)

    def test_released_counts(self):
        request = {"bloodType": "B+", "unitsRequired": 3,
                   "fulfillment": {"releasedFromStock": 1, "releasedFromDonors": 1}}
        title, message = content.request_units_released(request, {"fromStock": 0, "donorUnits": [{"units": 1}]})
        self.assertEqual(title, "2 of 3 units released")
        self.assertEqual(message, "PRC released 1 unit of B+ for your request. 1 unit still pending.")

    def test_closing_short_and_legacy_fulfilled(self):
        short = {"bloodType": "O-", "unitsRequired": 3, "fulfillment": {"releasedFromStock": 2, "releasedFromDonors": 0}}
        self.assertEqual(content.request_fulfilled(short),
                         ("Request completed: partially fulfilled",
                          "PRC completed your O- request with 2 of 3 units released."))
        none = {**short, "fulfillment": {"releasedFromStock": 0, "releasedFromDonors": 0}}
        self.assertEqual(content.request_fulfilled(none)[0], "Request closed: no units released")
        full = {**short, "fulfillment": {"releasedFromStock": 3, "releasedFromDonors": 0}}
        self.assertEqual(content.request_fulfilled(full)[0], "Blood request fulfilled")
        # Fulfilled before Step 4: no count assumed.
        self.assertEqual(content.request_fulfilled({"bloodType": "O-", "unitsRequired": 3})[0],
                         "Blood request fulfilled")


if __name__ == "__main__":
    unittest.main()
