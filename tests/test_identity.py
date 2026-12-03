"""Tests for verification/identity.py (profile-to-ID check).

The first group mirrors blood_connect/test/features/verification/
id_profile_matcher_test.dart case for case, so the app and the backend
apply the same rules. The rest cover fail-closed behaviour that only the
backend can enforce. Run: python -m unittest tests.test_identity
"""

import unittest
from datetime import date, datetime

from verification.identity import (
    Result,
    check_identity,
    id_number_on_id,
    normalize_id_number,
    parse_birthday,
)

NAME = "Juan Miguel Santos Dela Cruz"
BORN = "1990-01-15"
ID_TEXT = [
    "REPUBLIC OF THE PHILIPPINES",
    "Last Name DELA CRUZ",
    "Given Names JUAN MIGUEL",
    "Middle Name SANTOS",
    "Date of Birth JANUARY 15, 1990",
    "1234-5678-9012-3456",
]


def check(lines, name=None, born=None, number=None):
    return check_identity(NAME if name is None else name, BORN if born is None else born,
                          lines, number).result


class SameCasesAsFlutter(unittest.TestCase):
    """id_profile_matcher_test.dart, one test per Dart test."""

    def test_matching_profile_and_id(self):
        self.assertEqual(check(ID_TEXT, number="1234567890123456"), Result.MATCH)
        self.assertEqual(check(ID_TEXT, name="  juan  MIGUEL santos dela cruz jr. "),
                         Result.MATCH)
        self.assertEqual(check([line.lower() for line in ID_TEXT],
                               name="Juán Miguel Santos Dela Cruz"), Result.MATCH)

    def test_layouts_and_date_formats(self):
        for date_text in ("1990/01/15", "1990-01-15", "01/15/1990", "15 JAN 1990",
                          "Jan. 15, 1990", "JANUARY 15 1990"):
            lines = ["DELA CRUZ, JUAN MIGUEL SANTOS", f"Birth Date {date_text}",
                     "ADDRESS PUROK 1 SORSOGON CITY"]
            self.assertEqual(check(lines), Result.MATCH, date_text)

    def test_ocr_noise_is_tolerated(self):
        self.assertEqual(check(["j u an mig uel", "santos", "delacruz", "jan ua ry 155 1990",
                                "republic of the philippines"]), Result.MATCH)
        self.assertEqual(check(["JUAN MIGUEL SANTOS DELA CRUZ", "JANUARY 15, 1990",
                                "REPUBLIC OF THE PHILIPPINES"],
                               name="Juan Migual Santos Dela Cruz"), Result.MATCH)

    def test_middle_name_may_be_an_initial(self):
        self.assertEqual(check(["DELA CRUZ, JUAN MIGUEL S.", "1990/01/15",
                                "REPUBLIC OF THE PHILIPPINES"]), Result.MATCH)

    def test_first_and_last_name_are_required(self):
        self.assertEqual(check(["DELA CRUZ, PEDRO MIGUEL SANTOS", "1990/01/15",
                                "REPUBLIC OF THE PHILIPPINES"]), Result.NAME_MISMATCH)
        self.assertEqual(check(["REYES, JUAN MIGUEL SANTOS", "1990/01/15",
                                "REPUBLIC OF THE PHILIPPINES"]), Result.NAME_MISMATCH)
        self.assertEqual(check(["DELA CRUZ, BANANA SANTOS", "1990/01/15",
                                "REPUBLIC OF THE PHILIPPINES"], name="Ana Santos Dela Cruz"),
                         Result.NAME_MISMATCH)

    def test_another_persons_id(self):
        self.assertEqual(check(["REPUBLIC OF THE PHILIPPINES", "REYES, MARIA CLARA",
                                "1995/03/02", "9999-8888-7777-6666"],
                               number="1234567890123456"), Result.NAME_MISMATCH)

    def test_birthday_mismatch(self):
        self.assertEqual(check(ID_TEXT, born="1990-01-16"), Result.BIRTHDAY_MISMATCH)
        self.assertEqual(check(ID_TEXT, born="1991-01-15"), Result.BIRTHDAY_MISMATCH)

    def test_id_number_must_be_on_the_id(self):
        self.assertEqual(check(ID_TEXT, number="9999-8888-7777-6666"),
                         Result.ID_NUMBER_MISMATCH)
        self.assertTrue(id_number_on_id("N01-12-345678", "licenseno n0ls12s345678"))
        self.assertTrue(id_number_on_id("1234 5678", "id 1234s5678 x"))
        self.assertFalse(id_number_on_id("12", "12"))
        self.assertEqual(normalize_id_number(" n01-12 345678 "), "N0112345678")

    def test_missing_or_unreadable_is_never_a_match(self):
        self.assertEqual(check([]), Result.UNREADABLE)
        self.assertEqual(check(["x7 qq", "lorem"]), Result.UNREADABLE)
        self.assertEqual(check(ID_TEXT, name=""), Result.PROFILE_INCOMPLETE)
        self.assertEqual(check(ID_TEXT, name="Juan"), Result.PROFILE_INCOMPLETE)
        self.assertEqual(check_identity(NAME, None, ID_TEXT).result, Result.PROFILE_INCOMPLETE)


class MoreMatching(unittest.TestCase):
    """Cases added in both implementations beyond the original set."""

    def test_date_with_separators_dropped_by_ocr(self):
        for digits in ("19900115", "01151990", "15011990"):
            self.assertEqual(check(["DELA CRUZ JUAN MIGUEL", f"dob {digits}"]),
                             Result.MATCH, digits)

    def test_slash_read_as_a_digit(self):
        # Real OCR output for "1990/01/15" on a drawn license.
        self.assertEqual(check(["delacruzzjuan", "1990701115"]), Result.MATCH)
        self.assertEqual(check(["DELA CRUZ JUAN", "1990101115"]), Result.MATCH)
        # A different month, run together: could be the profile's date misread
        # (2026-11-29), so unreadable and not counted, never "different".
        self.assertEqual(check(["DELA CRUZ JUAN", "1990711115"]), Result.BIRTHDAY_UNREADABLE)

    def test_birthday_digits_inside_a_longer_number_do_not_count(self):
        lines = ["DELA CRUZ JUAN MIGUEL", "ID 7719900115", "issued 2020-05-01"]
        # Never a match. The only date-like digits sit inside a longer number
        # and 2020 is not a birth year, so no birth date was read at all:
        # "unreadable" (retake the photo), not a mismatch (2026-11-29 rule).
        self.assertEqual(check(lines), Result.BIRTHDAY_UNREADABLE)

    def test_single_digit_day_is_not_confused_with_two_digits(self):
        # Profile: January 1. ID: January 15 (stray-digit tolerance is only
        # for two-digit days).
        lines = ["DELA CRUZ JUAN MIGUEL", "JANUARY 15 1990"]
        self.assertEqual(check(lines, born="1990-01-01"), Result.BIRTHDAY_MISMATCH)
        self.assertEqual(check(["DELA CRUZ JUAN MIGUEL", "JAN 1, 1990"], born="1990-01-01"),
                         Result.MATCH)

    def test_accents_and_enye(self):
        lines = ["PEÑA, JOSÉ MARÍA", "1985-07-04", "REPUBLIC OF THE PHILIPPINES"]
        self.assertEqual(check(lines, name="Jose Maria Pena", born="1985-07-04"), Result.MATCH)
        self.assertEqual(check(["PENA, JOSE MARIA", "1985-07-04", "REPUBLIC"],
                               name="José María Peña", born="1985-07-04"), Result.MATCH)

    def test_one_letter_slip_only_for_long_names(self):
        lines = ["DELA CRUZ, JUAM MIGUEL", "1990-01-15", "REPUBLIC OF THE PHILIPPINES"]
        # "Juan" (4 letters) must be exact.
        self.assertEqual(check(lines), Result.NAME_MISMATCH)
        lines = ["SANTIAGO, MARGARITA", "1990-01-15", "REPUBLIC OF THE PHILIPPINES"]
        self.assertEqual(check(lines, name="Margarita Santiagu"), Result.MATCH)
        self.assertEqual(check(lines, name="Margarita Santuagu"), Result.NAME_MISMATCH)

    def test_id_number_look_alikes_and_spacing(self):
        self.assertTrue(id_number_on_id("A01-23-456789", "no a0l 23 456789"))
        self.assertTrue(id_number_on_id("B12345", "8l2345"))
        self.assertFalse(id_number_on_id("1234-5678", "1234 5679"))
        self.assertFalse(id_number_on_id("", "anything"))
        self.assertFalse(id_number_on_id("123", "123"))


class FailClosed(unittest.TestCase):
    def test_only_match_passes(self):
        results = {
            Result.MATCH: check(ID_TEXT, number="1234567890123456"),
            Result.NAME_MISMATCH: check(["REYES MARIA CLARA", "1990-01-15", "republic"]),
            Result.BIRTHDAY_MISMATCH: check(ID_TEXT, born="2000-12-31"),
            Result.ID_NUMBER_MISMATCH: check(ID_TEXT, number="0000-1111"),
            Result.UNREADABLE: check(["??"]),
            Result.PROFILE_INCOMPLETE: check(ID_TEXT, name="Juan"),
        }
        for expected, actual in results.items():
            self.assertEqual(actual, expected)
        for lines, kwargs in ((["REYES MARIA CLARA", "1990-01-15", "republic"], {}),
                              (ID_TEXT, {"born": "2000-12-31"}),
                              (ID_TEXT, {"number": "0000-1111"}),
                              (["??"], {}),
                              (ID_TEXT, {"name": "Juan"})):
            name = kwargs.get("name", NAME)
            born = kwargs.get("born", BORN)
            self.assertFalse(check_identity(name, born, lines, kwargs.get("number")).passed)

    def test_bad_inputs_never_match(self):
        for name in (None, 123, "   ", "Jr.", "Juan Jr."):
            self.assertEqual(check_identity(name, BORN, ID_TEXT).result,
                             Result.PROFILE_INCOMPLETE, name)
        for born in (None, "", "15/01/1990", "1990-02-31", "1990-1-15", 19900115, "garbage"):
            self.assertEqual(check_identity(NAME, born, ID_TEXT).result,
                             Result.PROFILE_INCOMPLETE, born)
        self.assertEqual(check_identity(NAME, BORN, None).result, Result.UNREADABLE)
        self.assertEqual(check_identity(NAME, BORN, [None, ""]).result, Result.UNREADABLE)

    def test_record_shape_and_no_ocr_text(self):
        record = check_identity(NAME, BORN, ID_TEXT, "1234567890123456").to_record()
        # 2026-11-29: plus the address result and the per-field issues.
        self.assertEqual(record, {"result": "match", "passed": True, "nameMatched": True,
                                  "birthdayMatched": True, "idNumberMatched": True,
                                  "addressMatched": None,
                                  "issues": {"name": "ok", "birthday": "ok",
                                             "address": "not_checked", "idNumber": "ok"}})
        record = check_identity(NAME, BORN, ID_TEXT, "9999888877776666").to_record()
        self.assertEqual(record["result"], "id_number_mismatch")
        self.assertIs(record["passed"], False)
        self.assertIs(record["idNumberMatched"], False)
        self.assertNotIn("DELA", str(record).upper())
        self.assertIsNone(check_identity(NAME, BORN, ID_TEXT).to_record()["idNumberMatched"])
        self.assertEqual(check_identity(NAME, BORN, []).to_record(),
                         {"result": "unreadable", "passed": False, "nameMatched": False,
                          "birthdayMatched": False, "idNumberMatched": None,
                          "addressMatched": None, "issues": {}})

    def test_results_are_plain_strings_for_firestore(self):
        for value in (Result.MATCH, Result.NAME_MISMATCH, Result.UNREADABLE):
            self.assertIs(type(value), str)


class Birthdays(unittest.TestCase):
    def test_parse_birthday(self):
        self.assertEqual(parse_birthday("1990-01-15"), date(1990, 1, 15))
        self.assertEqual(parse_birthday(" 1990-01-15 "), date(1990, 1, 15))
        self.assertEqual(parse_birthday(datetime(1990, 1, 15, 8)), date(1990, 1, 15))
        self.assertEqual(parse_birthday(date(1990, 1, 15)), date(1990, 1, 15))
        for value in (None, "", "15/01/1990", "1990-02-31", "1990/01/15", 0, []):
            self.assertIsNone(parse_birthday(value), value)


if __name__ == "__main__":
    unittest.main()


class BirthdayUnreadableOrDifferent(unittest.TestCase):
    """2026-11-29: "the date of birth was not read" is not "a different date"."""

    NAME_ONLY = ["REPUBLIC OF THE PHILIPPINES", "DRIVER'S LICENSE", "DELA CRUZ, JUAN MIGUEL SANTOS"]
    TODAY = date(2026, 11, 29)

    def result(self, lines, born=BORN):
        return check_identity(NAME, born, lines, today=self.TODAY).result

    def test_no_date_read_at_all_is_unreadable(self):
        # The device test: the name was read, the small print was not.
        self.assertEqual(self.result(self.NAME_ONLY), Result.BIRTHDAY_UNREADABLE)

    def test_only_issue_and_expiry_dates_is_unreadable(self):
        # Recent and future dates are not birth dates.
        lines = [*self.NAME_ONLY, "Issued 2023/05/01", "Expires 2033/07/18"]
        self.assertEqual(self.result(lines), Result.BIRTHDAY_UNREADABLE)

    def test_a_different_birth_date_is_a_mismatch(self):
        for shown in ("1995/03/02", "03-02-1995", "MARCH 2, 1995", "19950302",
                      "1995703702"):  # a slash read as a 7
            self.assertEqual(self.result([*self.NAME_ONLY, f"Date of Birth {shown}"]),
                             Result.BIRTHDAY_MISMATCH, shown)

    def test_the_right_birth_date_still_matches(self):
        lines = [*self.NAME_ONLY, "Date of Birth 1990/01/15", "Expires 2033/07/18"]
        self.assertEqual(self.result(lines), Result.MATCH)

    def test_a_birth_year_too_recent_for_a_birth_date_is_not_counted_as_one(self):
        # 2015 would make the holder 11: treated as an issue date, not a birth date.
        lines = [*self.NAME_ONLY, "2015/02/03"]
        self.assertEqual(self.result(lines), Result.BIRTHDAY_UNREADABLE)

    def test_a_wrong_name_is_still_a_mismatch(self):
        lines = ["REYES, MARIA CLARA", "Date of Birth 1990/01/15"]
        self.assertEqual(self.result(lines), Result.NAME_MISMATCH)


class PerFieldResults(unittest.TestCase):
    """2026-11-29: each field is ok / mismatch / unreadable; address checked."""

    ADDRESS = {"municipality": "Sorsogon City", "province": "Sorsogon"}
    HEAD = ["REPUBLIC OF THE PHILIPPINES", "DELA CRUZ, JUAN MIGUEL SANTOS", "1990/01/15"]

    def run_check(self, lines, address=ADDRESS, name=NAME):
        return check_identity(name, BORN, lines, address=address,
                              today=date(2026, 11, 29))

    def test_address_ok_mismatch_unreadable(self):
        ok = self.run_check([*self.HEAD, "PUROK 3 BRGY BIBINCAHAN SORSOGON CITY SORSOGON"])
        self.assertEqual((ok.result, ok.issues["address"], ok.address_matched),
                         (Result.MATCH, "ok", True))
        other = self.run_check([*self.HEAD, "BRGY SAN ISIDRO, LEGAZPI CITY, ALBAY"])
        self.assertEqual((other.result, other.issues["address"]),
                         (Result.ADDRESS_MISMATCH, "mismatch"))
        unread = self.run_check(self.HEAD)  # no address line was read
        self.assertEqual((unread.result, unread.issues["address"]),
                         (Result.ADDRESS_UNREADABLE, "unreadable"))
        # Only the town of the address found, province not: unclear, so unreadable.
        part = self.run_check([*self.HEAD, "BRGY BIBINCAHAN SORSOGON CITY"],
                              address={"municipality": "Sorsogon City", "province": "Albay"})
        self.assertEqual(part.issues["address"], "unreadable")

    def test_run_together_reader_output(self):
        lines = ["republicofthephilippines", "delacruzjuanmiguelsantos", "1990/01/15",
                 "purok3brgybibincahansorsogoncitysorsogon"]
        self.assertEqual(self.run_check(lines).result, Result.MATCH)

    def test_address_not_checked_without_a_profile_address(self):
        result = self.run_check(self.HEAD, address=None)
        self.assertEqual((result.result, result.issues["address"]), (Result.MATCH, "not_checked"))
        result = self.run_check(self.HEAD, address={"municipality": "", "province": "Sorsogon"})
        self.assertEqual(result.issues["address"], "not_checked")

    def test_name_unreadable_versus_mismatch(self):
        no_name = ["REPUBLIC OF THE PHILIPPINES", "LAST NAME FIRST NAME", "1990/01/15"]
        self.assertEqual(self.run_check(no_name, address=None).result, Result.NAME_UNREADABLE)
        other = ["REPUBLIC OF THE PHILIPPINES", "REYES, MARIA CLARA", "1990/01/15"]
        self.assertEqual(self.run_check(other, address=None).result, Result.NAME_MISMATCH)
        # Surname read, given name line not read: unreadable, not a mismatch.
        half = ["REPUBLIC OF THE PHILIPPINES", "DELA CRUZ", "1990/01/15"]
        self.assertEqual(self.run_check(half, address=None).result, Result.NAME_UNREADABLE)

    def test_every_field_is_reported(self):
        lines = ["REPUBLIC OF THE PHILIPPINES", "REYES, MARIA CLARA", "1995/03/02",
                 "BRGY SAN ISIDRO, LEGAZPI CITY, ALBAY"]
        result = self.run_check(lines)
        self.assertEqual(result.issues, {"name": "mismatch", "birthday": "mismatch",
                                         "address": "mismatch", "idNumber": "ok"})
        self.assertEqual(result.result, Result.NAME_MISMATCH)


class MisreadOwnBirthday(unittest.TestCase):
    """2026-11-29: the profile's own date of birth read with a few wrong
    digits is unreadable (no attempt used), never "a different date"."""

    HEAD = ["REPUBLIC OF THE PHILIPPINES", "DELA CRUZ, JUAN MIGUEL SANTOS"]

    def birthday(self, date_line):
        return check_identity(NAME, BORN, [*self.HEAD, date_line],
                              today=date(2026, 11, 29)).issues["birthday"]

    def test_two_wrong_digits_with_slashes_read_as_ones(self):
        # 1990/01/15 read as 1990 1 07 1 18 run together.
        self.assertEqual(self.birthday("DOB 1990107118"), "unreadable")

    def test_run_together_digits_with_the_profile_year_are_not_called_different(self):
        self.assertEqual(self.birthday("19900827"), "unreadable")

    def test_a_cleanly_printed_date_one_day_off_is_still_different(self):
        # Separators read: trusted, so a profile typo is reported as such.
        self.assertEqual(self.birthday("1990/01/16"), "mismatch")
        self.assertEqual(self.birthday("AUGUST 27, 1990"), "mismatch")

    def test_a_clearly_different_date_is_still_a_mismatch(self):
        self.assertEqual(self.birthday("1995/03/02"), "mismatch")
        self.assertEqual(self.birthday("19750623"), "mismatch")
        self.assertEqual(self.birthday("MARCH 2, 1995"), "mismatch")

    def test_the_real_date_still_matches(self):
        self.assertEqual(self.birthday("1990/01/15"), "ok")

class AddressReadOnlyInPart(unittest.TestCase):
    """2026-11-29: only part of the user's own address was read ("PUROK
    <name>"); that is unreadable (no attempt), never "different"."""

    HEAD = ["REPUBLIC OF THE PHILIPPINES", "DELA CRUZ, JUAN MIGUEL SANTOS", "1990/01/15"]
    HOME = {"municipality": "Sorsogon City", "province": "Sorsogon", "barangay": "Bibincahan"}

    def address(self, *lines, home=HOME):
        return check_identity(NAME, BORN, [*self.HEAD, *lines], address=home,
                              today=date(2026, 11, 29)).issues["address"]

    def test_a_fragment_without_the_town_is_unreadable(self):
        self.assertEqual(self.address("PUROK MAHARLIKA"), "unreadable")
        self.assertEqual(self.address("PUROK 3 BRGY"), "unreadable")

    def test_the_own_barangay_without_the_town_is_unreadable(self):
        self.assertEqual(self.address("PUROK 3 BRGY BIBINCAHAN ST ROAD BLOCK"), "unreadable")

    def test_a_whole_other_address_is_still_a_mismatch(self):
        self.assertEqual(self.address("BRGY SAN ISIDRO, LEGAZPI CITY, ALBAY"), "mismatch")
        self.assertEqual(self.address("PUROK 2 BRGY RAWIS LEGAZPI ALBAY"), "mismatch")

    def test_the_own_address_still_matches(self):
        self.assertEqual(self.address("PUROK 3 BRGY BIBINCAHAN SORSOGON CITY SORSOGON"), "ok")
