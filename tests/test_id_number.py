"""Tests for verification/id_number.py (ID number read from the ID photo).
Run: python -m unittest tests.test_id_number
"""

import unittest

from verification.id_number import read_id_number

DL = "Driver's License"
PHILSYS = "Philippine National ID (PhilSys)"
UMID = "UMID"
PRC = "PRC ID"
OTHER = "Other"

# Text an LTO license front gives (a made-up holder).
LICENSE_FRONT = [
    "REPUBLIC OF THE PHILIPPINES", "DEPARTMENT OF TRANSPORTATION",
    "LAND TRANSPORTATION OFFICE", "DRIVER'S LICENSE",
    "Last Name, First Name, Middle Name", "DELA CRUZ, JUAN SANTOS",
    "Nationality Sex Date of Birth Weight (kg) Height(m)",
    "PHL M 1990/01/15 62 1.70",
    "Address", "PUROK 1, BURABOD, SORSOGON CITY, 4700",
    "License No. Expiration Date Agency Code",
    "A01-23-456789 2030/01/15 A01",
    "Blood Type Eyes Color", "O+ BLACK",
]


class DriversLicense(unittest.TestCase):
    def test_printed_layout(self):
        self.assertEqual(read_id_number(DL, LICENSE_FRONT), "A0123456789")

    def test_ocr_variants_give_the_same_number(self):
        for line in ("a0123456789 20300115 a01",      # separators dropped, lowercase
                     "A01 23 456789",                  # dashes read as spaces
                     "A0I-23-4S6789",                  # I for 1, S for 5
                     "license no a01-z3-456789"):      # Z for 2
            lines = [*LICENSE_FRONT[:10], line]
            self.assertEqual(read_id_number(DL, lines), "A0123456789", line)

    def test_dates_codes_and_words_are_not_numbers(self):
        lines = [line for line in LICENSE_FRONT if not line.startswith("A01")]
        self.assertIsNone(read_id_number(DL, lines))
        # Letters that look like digits do not make a word a number.
        self.assertIsNone(read_id_number(DL, ["X SO-LI-DSOBIG"]))


class OtherTypes(unittest.TestCase):
    def test_philsys(self):
        lines = ["REPUBLIKA NG PILIPINAS", "PCN", "1234-5678-9012-3456", "DELA CRUZ"]
        self.assertEqual(read_id_number(PHILSYS, lines), "1234567890123456")
        self.assertEqual(read_id_number(PHILSYS, ["1234 5678 9012 3456"]), "1234567890123456")
        self.assertEqual(read_id_number(PHILSYS, ["12345678901234S6"]), "1234567890123456")

    def test_umid(self):
        self.assertEqual(read_id_number(UMID, ["CRN-0111-2345678-9", "DELA CRUZ"]),
                         "011123456789")
        self.assertEqual(read_id_number(UMID, ["crn 0111 2345678 9"]), "011123456789")

    def test_prc_needs_its_label(self):
        self.assertEqual(read_id_number(PRC, ["Registration No. 0123456", "Valid until"]),
                         "0123456")
        self.assertEqual(read_id_number(PRC, ["REG NO 0123456"]), "0123456")
        self.assertIsNone(read_id_number(PRC, ["0123456"]))  # a bare 7-digit run is not enough

    def test_other_tries_known_layouts_then_a_labelled_number(self):
        self.assertEqual(read_id_number(OTHER, LICENSE_FRONT), "A0123456789")
        self.assertEqual(read_id_number(OTHER, ["POSTAL ID", "ID No: 1001 4123 4567 P"]),
                         "100141234567P")
        self.assertIsNone(read_id_number(OTHER, ["POSTAL ID", "DELA CRUZ JUAN"]))


class FailClosed(unittest.TestCase):
    def test_two_different_numbers_is_no_number(self):
        lines = [*LICENSE_FRONT, "B02-34-567890"]
        self.assertIsNone(read_id_number(DL, lines))

    def test_the_same_number_twice_is_fine(self):
        lines = [*LICENSE_FRONT, "a0123456789"]
        self.assertEqual(read_id_number(DL, lines), "A0123456789")

    def test_nothing_read(self):
        for lines in (None, [], ["", None], ["blurry"]):
            self.assertIsNone(read_id_number(DL, lines))

    def test_number_inside_a_longer_run_is_ignored(self):
        self.assertIsNone(read_id_number(PHILSYS, ["91234567890123456"]))
        self.assertIsNone(read_id_number(DL, ["XA0123456789"]))


if __name__ == "__main__":
    unittest.main()
