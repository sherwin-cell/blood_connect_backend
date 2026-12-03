"""Donor appointments (Official Workflow §3.3): booking rules, the day-before
reminder and the notification wording."""

import unittest
from datetime import date, datetime, timedelta, timezone

from appointments import model
from appointments.reminders import reminder_text
from notifications import content

PH = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 2, 10, 0, tzinfo=PH)
APPROVED = {"applicationStatus": "approved", "donorStatus": "approved"}
SLOT = {"date": "2026-12-08", "startTime": "09:00", "endTime": "10:00", "capacity": 5, "booked": 2,
        "location": "PRC Sorsogon Chapter blood bank", "status": "open"}


class BookingRules(unittest.TestCase):
    def test_an_approved_applicant_can_book_an_open_slot(self):
        self.assertIsNone(model.booking_problem(APPROVED, SLOT, NOW))

    def test_application_must_be_approved(self):
        for status in ("pending", "rejected", "cancellation_requested", "cancelled"):
            with self.subTest(status=status):
                self.assertIn("approved", model.booking_problem({"applicationStatus": status}, SLOT, NOW))

    def test_paused_withdrawn_or_stopping_donors_cannot_book(self):
        self.assertIn("paused", model.booking_problem({**APPROVED, "donorPause": {"paused": True, "until": None}}, SLOT, NOW))
        self.assertIn("no longer", model.booking_problem({**APPROVED, "donorActivationStatus": "withdrawn"}, SLOT, NOW))
        self.assertIn("stop being", model.booking_problem({**APPROVED, "withdrawalRequest": {"status": "pending"}}, SLOT, NOW))

    def test_one_booking_at_a_time(self):
        booked = {**APPROVED, "appointment": {"status": "requested", "date": "2026-12-05"}}
        self.assertIn("already have", model.booking_problem(booked, SLOT, NOW))
        past = {**APPROVED, "appointment": {"status": "scheduled", "date": "2026-11-20"}}
        self.assertIsNone(model.booking_problem(past, SLOT, NOW))

    def test_slot_must_be_open_future_and_not_full(self):
        self.assertIn("no longer open", model.booking_problem(APPROVED, {**SLOT, "status": "cancelled"}, NOW))
        self.assertIn("full", model.booking_problem(APPROVED, {**SLOT, "booked": 5}, NOW))
        self.assertIn("started", model.booking_problem(APPROVED, {**SLOT, "date": "2026-12-02", "startTime": "09:00"}, NOW))

    def test_not_before_the_next_eligible_date(self):
        donor = {**APPROVED, "nextEligibleDonationDate": "2026-12-20"}
        self.assertIn("2026-12-20", model.booking_problem(donor, SLOT, NOW))

    def test_booking_holds_the_slot_details(self):
        booking = model.booking_for("s1", SLOT)
        self.assertEqual(booking["status"], "requested")
        self.assertEqual(booking["time"], "9:00 AM - 10:00 AM")
        self.assertEqual(booking["slotId"], "s1")

    def test_cancel_only_before_it_starts(self):
        donor = {"appointment": {"status": "scheduled", "date": "2026-12-08", "startTime": "09:00"}}
        self.assertIsNone(model.cancel_problem(donor, SLOT, NOW))
        late = datetime(2026, 12, 8, 9, 30, tzinfo=PH)
        self.assertIn("already started", model.cancel_problem(donor, SLOT, late))
        self.assertIn("no booked", model.cancel_problem({"appointment": {"status": "completed"}}, SLOT, NOW))


class VisitRequest(unittest.TestCase):
    def test_approved_donor_books_a_visit_without_a_day(self):
        self.assertIsNone(model.visit_request_problem(APPROVED, NOW))
        booking = model.visit_request()
        self.assertEqual(booking["status"], "requested")
        self.assertNotIn("date", booking)

    def test_one_visit_at_a_time_and_rules_still_apply(self):
        waiting = {**APPROVED, "appointment": {"status": "requested"}}
        self.assertIn("already have", model.visit_request_problem(waiting, NOW))
        self.assertIn("approved", model.visit_request_problem({"applicationStatus": "pending"}, NOW))
        self.assertIn("paused", model.visit_request_problem({**APPROVED, "donorPause": {"paused": True, "until": None}}, NOW))

    def test_not_while_resting_unless_eligible_by_tomorrow(self):
        self.assertIn("2026-12-20", model.visit_request_problem({**APPROVED, "nextEligibleDonationDate": "2026-12-20"}, NOW))
        self.assertIsNone(model.visit_request_problem({**APPROVED, "nextEligibleDonationDate": "2026-12-03"}, NOW))

    def test_confirmed_message_says_tomorrow(self):
        from datetime import date as d
        self.assertEqual(content._visit_day("2026-12-03", today=d(2026, 12, 2)), "tomorrow, Thu, Dec 3")
        self.assertEqual(content._visit_day("2026-12-07", today=d(2026, 12, 2)), "on Mon, Dec 7")


class DefaultDays(unittest.TestCase):
    def test_monday_to_friday_for_four_weeks(self):
        days = model.default_days(date(2026, 12, 2))  # a Wednesday
        self.assertEqual(days[0], "2026-12-02")
        self.assertNotIn("2026-12-05", days)  # Saturday
        self.assertNotIn("2026-12-06", days)  # Sunday
        self.assertEqual(len(days), 20)

    def test_default_day_has_separate_booking_and_walk_in_places(self):
        slot = model.default_day_slot("2026-12-08")
        self.assertEqual((slot["startTime"], slot["endTime"]), ("08:00", "15:00"))
        self.assertEqual((slot["capacity"], slot["walkInCapacity"]), (5, 5))
        self.assertEqual(model.day_slot_id("2026-12-08"), "2026-12-08_0800")

    def test_book_at_least_two_days_ahead(self):
        tomorrow = {**SLOT, "date": "2026-12-03"}
        self.assertIn("two days ahead", model.booking_problem(APPROVED, tomorrow, NOW))
        self.assertIsNone(model.booking_problem(APPROVED, {**SLOT, "date": "2026-12-04"}, NOW))


class Reminder(unittest.TestCase):
    def test_once_for_a_confirmed_appointment_tomorrow(self):
        tomorrow = date(2026, 12, 8)
        due = {"appointment": {"status": "scheduled", "date": "2026-12-08"}}
        self.assertTrue(model.needs_reminder(due, tomorrow))
        self.assertFalse(model.needs_reminder({"appointment": {**due["appointment"], "reminderSentFor": "2026-12-08"}}, tomorrow))
        self.assertFalse(model.needs_reminder({"appointment": {"status": "requested", "date": "2026-12-08"}}, tomorrow))

    def test_wording(self):
        title, message = reminder_text({"time": "9:00 AM - 10:00 AM", "location": "PRC Sorsogon Chapter blood bank"})
        self.assertEqual(title, "Appointment tomorrow")
        self.assertIn("9:00 AM - 10:00 AM at PRC Sorsogon Chapter blood bank", message)


class VisitRecorded(unittest.TestCase):
    def test_detected_once_per_visit(self):
        from notifications.events import detect, Kind  # noqa: F401
        from notifications import events
        after = {"userId": "u1", "lastScreening": {"result": "eligible", "screenedAt": "2026-12-08T02:00:00Z"}}
        intents = events._detect_donor_visit({"donorId": "u1"}, {}, after)
        self.assertEqual([i.kind for i in intents], [events.Kind.DONOR_VISIT_RECORDED])
        self.assertEqual(events._detect_donor_visit({"donorId": "u1"}, after, after), [])

    def test_wording(self):
        title, message = content.donor_visit({"lastDonationDate": "2026-12-08", "nextEligibleDonationDate": "2027-03-08"}, "eligible")
        self.assertEqual(title, "Donation Completed")
        self.assertIn("December 8, 2026", message)
        self.assertIn("March 8, 2027", message)
        title, message = content.donor_visit({"lastScreening": {"deferredUntil": "2026-12-15", "notes": "alcohol"}}, "deferred")
        self.assertIn("December 15, 2026", message)
        self.assertNotIn("alcohol", message)
        self.assertIn("Chat with PRC", content.donor_visit({}, "ineligible")[1])


class Wording(unittest.TestCase):
    def test_confirmed_declined_and_emergency_cancel(self):
        base = {"appointment": {"slotId": "s1", "date": "2026-12-08", "time": "9:00 AM - 10:00 AM"}}
        self.assertEqual(content.donor_appointment({**base, "appointmentStatus": "scheduled"})[0], "Appointment confirmed")
        declined = {"appointment": {**base["appointment"], "reason": "Slot is full of walk-ins"}, "appointmentStatus": "declined"}
        self.assertIn("Slot is full of walk-ins", content.donor_appointment(declined)[1])
        cancelled = {"appointment": {**base["appointment"], "reason": "PRC emergency meeting"}, "appointmentStatus": "cancelled"}
        self.assertIn("PRC emergency meeting", content.donor_appointment(cancelled)[1])

    def test_moved_by_prc(self):
        # Admin "Change day" (Official Workflow §6.2 #4): same status, new day.
        moved = {"appointmentStatus": "scheduled", "appointment": {
            "slotId": "s2", "date": "2026-12-14", "time": "8:00 AM - 3:00 PM",
            "reason": "PRC blood drive that day",
            "movedFrom": {"date": "2026-12-08", "slotId": "s1"}}}
        title, message = content.donor_appointment(moved)
        self.assertEqual(title, "Appointment moved")
        self.assertIn("Dec 14", message)
        self.assertIn("PRC blood drive that day", message)
        # The worker sees the new day as a change.
        before = {"appointmentStatus": "scheduled", "appointment": {"slotId": "s1", "date": "2026-12-08", "time": "8:00 AM - 3:00 PM"}}
        from notifications import events
        intents = events.detect(events.DONORS, {"donorId": "d1"}, {"applicationStatus": "approved", **before},
                                {"applicationStatus": "approved", **moved})
        self.assertIn(events.Kind.DONOR_APPOINTMENT_CHANGED, [i.kind for i in intents])


if __name__ == "__main__":
    unittest.main()
