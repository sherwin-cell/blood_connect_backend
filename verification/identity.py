"""Profile-to-ID check: does the government ID belong to the profile's owner?

The backend runs this on text it reads itself from the stored ID photo
(verification/ocr.py). Whatever the mobile app decided is never trusted; the
app runs the same rules (lib/features/verification/domain/services/
id_profile_matcher.dart) only to give quick feedback before uploading.

Rules (kept identical in both places):
- The profile needs a full name of at least two words (suffixes such as "Jr."
  ignored) and a valid YYYY-MM-DD birthday; otherwise PROFILE_INCOMPLETE.
- An ID with almost no readable letters is UNREADABLE.
- The profile's first and last name must both be on the ID. Middle names are
  not required, so a middle initial is fine. Names of 3 letters or fewer
  must be a whole word ("Ana" is not in "BANANA"); longer names may be split
  or merged by OCR; names of 6+ letters may differ by one letter.
- The date of birth must be on the ID, numeric (Y-M-D, M/D/Y, D/M/Y, or the
  8 digits without separators) or with the month's name.
- The ID number, when given, must be printed on the ID, ignoring separators
  and allowing OCR look-alikes (O/0, I/L/1, S/5, B/8, Z/2).

Case, accents and spacing never matter. Missing or unreadable data is never
a match: every path that is not MATCH rejects verification.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Iterable, Optional


class Result:
    """Outcome of check_identity; stored as plain strings in Firestore."""

    MATCH = "match"
    NAME_MISMATCH = "name_mismatch"
    BIRTHDAY_MISMATCH = "birthday_mismatch"
    # No birth date could be found on the ID at all (the date line was not
    # read: small, dark, blurred or covered). Not a mismatch.
    BIRTHDAY_UNREADABLE = "birthday_unreadable"
    # No name could be read on the ID (or only part of it): not a mismatch.
    NAME_UNREADABLE = "name_unreadable"
    # The ID's address shows another city/municipality and province.
    ADDRESS_MISMATCH = "address_mismatch"
    # No address could be read on the ID.
    ADDRESS_UNREADABLE = "address_unreadable"
    ID_NUMBER_MISMATCH = "id_number_mismatch"
    UNREADABLE = "unreadable"
    PROFILE_INCOMPLETE = "profile_incomplete"


# Fewer letters than this in the whole ID means nothing useful was read.
MIN_READABLE_LETTERS = 10
# Shortest ID number accepted; shorter numbers would match by chance.
MIN_ID_NUMBER_LENGTH = 4

_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})

_MONTHS = (
    ("january", "jan"),
    ("february", "feb"),
    ("march", "mar"),
    ("april", "apr"),
    ("may",),
    ("june", "jun"),
    ("july", "jul"),
    ("august", "aug"),
    ("september", "sept", "sep"),
    ("october", "oct"),
    ("november", "nov"),
    ("december", "dec"),
)

_LOOK_ALIKES = {
    "0": "[0o]", "o": "[0o]",
    "1": "[1il|]", "i": "[1il|]", "l": "[1il|]",
    "5": "[5s]", "s": "[5s]",
    "8": "[8b]", "b": "[8b]",
    "2": "[2z]", "z": "[2z]",
}
# Between ID number characters: one optional separator, or a dash read as "s".
_ID_SEPARATOR = r"[\s\-./_:s]?"

_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$", re.ASCII)


@dataclass(frozen=True)
class IdentityCheck:
    result: str
    name_matched: bool = False
    birthday_matched: bool = False
    # None when no ID number was given to check.
    id_number_matched: Optional[bool] = None
    # None when the address is not checked (ID type without an address, or a
    # profile without one).
    address_matched: Optional[bool] = None
    # Per field: "ok" | "mismatch" | "unreadable" (address also "not_checked").
    issues: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.result == Result.MATCH

    def to_record(self) -> dict:
        """Audit record for Firestore. Never contains the OCR text itself."""
        return {
            "result": self.result,
            "passed": self.passed,
            "nameMatched": self.name_matched,
            "birthdayMatched": self.birthday_matched,
            "idNumberMatched": self.id_number_matched,
            "addressMatched": self.address_matched,
            "issues": dict(self.issues),
        }


def normalize_id_number(value: str) -> str:
    """Uppercase letters and digits only: " n01-12 345678 " -> "N0112345678"."""
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def parse_birthday(value) -> Optional[date]:
    """users/{uid}.birthday: a valid YYYY-MM-DD string (or a date/datetime)."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    match = _ISO_DATE.match(value.strip())
    if not match:
        return None
    try:
        return date(int(match[1]), int(match[2]), int(match[3]))
    except ValueError:  # e.g. 1990-02-31
        return None


def id_number_on_id(id_number: str, text: str) -> bool:
    """Whether id_number is printed in text (separators/look-alikes tolerated)."""
    number = normalize_id_number(id_number).lower()
    if len(number) < MIN_ID_NUMBER_LENGTH:
        return False
    pattern = _ID_SEPARATOR.join(_LOOK_ALIKES.get(c, re.escape(c)) for c in number)
    return re.search(pattern, _fold(text)) is not None


OK, MISMATCH, UNREADABLE = "ok", "mismatch", "unreadable"
NOT_CHECKED = "not_checked"

# Results by precedence: a real mismatch first (it is counted), then the
# unreadable fields (not counted). `result` is the first one that applies.
_PRECEDENCE = (
    ("name", MISMATCH, Result.NAME_MISMATCH),
    ("birthday", MISMATCH, Result.BIRTHDAY_MISMATCH),
    ("address", MISMATCH, Result.ADDRESS_MISMATCH),
    ("idNumber", MISMATCH, Result.ID_NUMBER_MISMATCH),
    ("name", UNREADABLE, Result.NAME_UNREADABLE),
    ("birthday", UNREADABLE, Result.BIRTHDAY_UNREADABLE),
    ("address", UNREADABLE, Result.ADDRESS_UNREADABLE),
)
MISMATCH_RESULTS = frozenset({Result.NAME_MISMATCH, Result.BIRTHDAY_MISMATCH,
                              Result.ADDRESS_MISMATCH, Result.ID_NUMBER_MISMATCH})


def check_identity(full_name, birthday, id_text_lines: Optional[Iterable[str]],
                   id_number: Optional[str] = None,
                   today: Optional[date] = None,
                   address: Optional[dict] = None,
                   check_birthday: bool = True) -> IdentityCheck:
    """Compare the ID's text with the profile. Only Result.MATCH passes.

    Each field is "ok", "mismatch" (a different value is clearly printed) or
    "unreadable" (it could not be read; when in doubt, unreadable):
    - name: first and last name both found. Neither found while another name
      is readable -> mismatch; otherwise (nothing name-like, or only part of
      the name) -> unreadable.
    - birthday: found -> ok; another birth date printed -> mismatch; no birth
      date read -> unreadable.
    - address (only when `address` is given: {"municipality", "province"}):
      both found -> ok; an address is readable but shows neither -> mismatch;
      otherwise -> unreadable.
    With check_birthday=False the birthday is neither required nor compared
    ("not_checked"), so only the name (and the ID number, when given) decide.
    """
    name_tokens = [w for w in _words(full_name if isinstance(full_name, str) else "")
                   if w not in _SUFFIXES]
    born = parse_birthday(birthday)
    if len(name_tokens) < 2 or (check_birthday and born is None):
        return IdentityCheck(Result.PROFILE_INCOMPLETE)

    lines = [str(line) for line in (id_text_lines or []) if line is not None]
    # Lines stay separate so a date never runs into the next line's digits.
    text = _fold("\n".join(lines))
    letters = re.sub(r"[^a-z]", "", text)
    if len(letters) < MIN_READABLE_LETTERS:
        return IdentityCheck(Result.UNREADABLE)

    words = set(_words(text))
    first_ok = _name_on_id(name_tokens[0], words, letters)
    last_ok = _name_on_id(name_tokens[-1], words, letters)
    name_ok = first_ok and last_ok
    if name_ok:
        name_state = OK
    elif not first_ok and not last_ok:
        name_state = MISMATCH if _other_name_on_id(text) else UNREADABLE
    else:
        # Part of the name was found. Another name printed next to it
        # ("DELA CRUZ, PEDRO" for Juan Dela Cruz) is a mismatch; nothing else
        # name-like means the rest was simply not read.
        found = name_tokens[0] if first_ok else name_tokens[-1]
        name_state = (MISMATCH if _other_name_beside(text, found, set(name_tokens))
                      else UNREADABLE)

    if not check_birthday:
        birthday_ok, birthday_state = False, NOT_CHECKED
    elif _birthday_on_id(born, text):
        birthday_ok, birthday_state = True, OK
    elif _birth_date_like_on_id(text, today, born=born):
        birthday_ok, birthday_state = False, MISMATCH
    else:
        birthday_ok, birthday_state = False, UNREADABLE

    address_state, address_ok = NOT_CHECKED, None
    places = _address_words(address)
    if places is not None:
        municipality_ok = any(_name_on_id(w, words, letters) for w in places[0])
        province_ok = any(_name_on_id(w, words, letters) for w in places[1])
        address_ok = municipality_ok and province_ok
        barangay = [w for w in _words(str((address or {}).get("barangay") or ""))
                    if len(w) > 2 and w not in {"brgy", "barangay", "poblacion"}]
        barangay_ok = bool(barangay) and any(_name_on_id(w, words, letters) for w in barangay)
        if address_ok:
            address_state = OK
        elif (not municipality_ok and not province_ok and not barangay_ok
              and _full_address_on_id(text)):
            # A whole address was read, and it names another town and province.
            address_state = MISMATCH
        else:
            # Only part of the address was read (e.g. "PUROK 3" without the
            # town), or the user's own barangay is there: not "different".
            address_state = UNREADABLE

    number = normalize_id_number(id_number or "")
    number_ok = id_number_on_id(number, text) if number else None

    issues = {"name": name_state, "birthday": birthday_state, "address": address_state,
              "idNumber": MISMATCH if number_ok is False else OK}
    result = next((res for key, state, res in _PRECEDENCE if issues[key] == state),
                  Result.MATCH)
    return IdentityCheck(result, name_ok, birthday_ok, number_ok, address_ok, issues)


# Words printed on Philippine IDs that are not part of anyone's name (headers,
# field labels and common field values). The reader often returns a line
# without spaces ("lastname", "delacruz"), so they are removed as substrings.
_ID_VOCABULARY = frozenset("""
republic philippines philippine department transportation land office driver
drivers license licence professional regulation commission identification card
national unified multi purpose social security system government service
insurance gsis sss umid prc lto philsys philid pcn crn name names last first
given middle surname nationality sex male female date birth address weight
height expiration expiry agency code blood type eyes eye color colour
restrictions conditions signature licensee holder valid until registration
number filipino phl issued issue official student permit signatory assistant
secretary none black brown blue gray grey green hazel non pro the and
""".split())
_ADDRESS_MARKERS = frozenset("""
brgy barangay purok sitio zone poblacion street city municipality province prov
block subd subdivision village road avenue address
""".split())
# Long vocabulary first, so "drivers" goes before "driver".
_VOCABULARY_BY_LENGTH = sorted((w for w in _ID_VOCABULARY if len(w) >= 3), key=len,
                               reverse=True)


def _line_letters(line: str) -> str:
    return re.sub(r"[^a-z]", "", line)


def _residue(letters: str, remove) -> str:
    """`letters` with every word in `remove` taken out (longest first)."""
    for word in sorted(remove, key=len, reverse=True):
        if word:
            letters = letters.replace(word, "")
    return letters


def _is_address_line(line: str) -> bool:
    letters = _line_letters(line)
    return (any(w in _ADDRESS_MARKERS for w in _words(line))
            or any(m in letters for m in _ADDRESS_MARKERS if len(m) >= 4))


def _other_name_on_id(text: str) -> bool:
    """A readable person's name that is not the profile's: a line without
    digits and without address words that still has 5+ letters once every
    ID word and label is removed ("delacruz", "reyes maria clara")."""
    for line in text.split("\n"):
        if re.search(r"\d", line) or _is_address_line(line):
            continue
        line_words = _words(line)
        if len(line_words) >= 2:
            # Spaced words: whole words only ("reyes" keeps its "eyes").
            names = [w for w in line_words if len(w) >= 3 and w not in _ID_VOCABULARY]
            if len(names) >= 2 or any(len(w) >= 5 for w in names):
                return True
        elif len(_residue(_line_letters(line), _VOCABULARY_BY_LENGTH)) >= 5:
            # Run-together reader output: remove ID words as substrings.
            return True
    return False


def _other_name_beside(text: str, found: str, profile_names: set) -> bool:
    """The line holding the found name part also holds another name: 3+
    letters remain once the profile's names and ID words are removed
    ("dela cruz pedro" for Juan Dela Cruz leaves "pedro")."""
    for line in text.split("\n"):
        if re.search(r"\d", line) or _is_address_line(line):
            continue
        letters = _line_letters(line)
        if found not in letters:
            continue
        line_words = _words(line)
        if len(line_words) >= 2:
            # Spaced words: compare word by word, so "banana" is not read as
            # the profile name "ana" plus "bn".
            rest = "".join(w for w in line_words
                           if len(w) >= 3 and w not in profile_names
                           and w not in _ID_VOCABULARY and w not in found)
        else:
            # Run-together reader output ("delacruzpedro"): remove as substrings.
            rest = _residue(letters, [*profile_names, *_VOCABULARY_BY_LENGTH])
        if len(rest) >= 3:
            return True
    return False


def _address_on_id(text: str) -> bool:
    """An address is readable on the ID (an address word such as BRGY, PUROK,
    CITY, PROVINCE or STREET was read)."""
    return any(_is_address_line(line) for line in text.split("\n"))


# Address words that name the town or province level of an address.
_PLACE_LEVEL_MARKERS = frozenset({"city", "municipality", "province", "prov"})
# Words an address needs to reach the town and province (e.g. "purok 3 brgy
# bibincahan sorsogon city sorsogon"), when no CITY/PROVINCE word was read.
FULL_ADDRESS_MIN_WORDS = 5


def _full_address_on_id(text: str) -> bool:
    """The read address reaches the town/province level: an address line with
    CITY, MUNICIPALITY or PROVINCE, or address lines of at least
    FULL_ADDRESS_MIN_WORDS words. Only then can a missing town and province
    mean a different address rather than an address read only in part."""
    address_lines = [line for line in text.split("\n") if _is_address_line(line)]
    if any(w in _PLACE_LEVEL_MARKERS for line in address_lines for w in _words(line)):
        return True
    return sum(len(_words(line)) for line in address_lines) >= FULL_ADDRESS_MIN_WORDS


def _address_words(address: Optional[dict]):
    """(municipality words, province words) to look for, or None when the
    profile has no municipality or province. Generic words ("city of") are
    left out so "Sorsogon City" is found as "Sorsogon"."""
    if not isinstance(address, dict):
        return None
    generic = {"city", "of", "municipality", "province", "the"}
    parts = []
    for key in ("municipality", "province"):
        found = [w for w in _words(str(address.get(key) or "")) if w not in generic and len(w) > 2]
        if not found:
            return None
        parts.append(found)
    return parts[0], parts[1]


# --------------------------------------------------------------------------


def _fold(value: str) -> str:
    """Lowercase without accents: "Juán" -> "juan", "Ñ" -> "n"."""
    decomposed = unicodedata.normalize("NFKD", str(value).lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _words(value: str) -> list:
    return re.sub(r"[^a-z]+", " ", _fold(value)).split()


def _name_on_id(name: str, words: set, letters: str) -> bool:
    if len(name) <= 3:
        return name in words
    if name in letters:
        return True
    return len(name) >= 6 and _within_one_edit(name, letters)


def _within_one_edit(pattern: str, text: str) -> bool:
    """Approximate substring search: pattern in text with at most one edit."""
    m = len(pattern)
    previous = list(range(m + 1))
    for ch in text:
        current = [0] * (m + 1)  # free start anywhere in text
        for i in range(1, m + 1):
            cost = 0 if pattern[i - 1] == ch else 1
            current[i] = min(previous[i - 1] + cost, previous[i] + 1, current[i - 1] + 1)
        if current[m] <= 1:
            return True
        previous = current
    return False


# A birth date belongs to someone at least this old (rules out issue and
# expiry dates printed on the same ID, which are recent or in the future).
MIN_BIRTH_AGE_YEARS = 15
_MONTH_WORDS = tuple(sorted({w for names in _MONTHS for w in names}, key=len, reverse=True))


_COMPACT_DATE = re.compile(
    r"(?<!\d)(?:(?P<y1>(?:19|20)\d{2})[17]?(?:0[1-9]|1[0-2])[17]?(?:0[1-9]|[12]\d|3[01])"
    r"|(?:0[1-9]|1[0-2]|[12]\d|3[01])[17]?(?:0[1-9]|1[0-2]|[12]\d|3[01])[17]?"
    r"(?P<y2>(?:19|20)\d{2}))(?!\d)", re.ASCII)


# A date read within this many digit edits of the profile's date of birth is
# taken as that date misread, not as a different one.
MISREAD_DIGIT_EDITS = 2


def _digit_edits(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j - 1] + (ca != cb), previous[j] + 1, current[j - 1] + 1))
        previous = current
    return previous[-1]


def _looks_like_misread(digits: str, born: Optional[date]) -> bool:
    """`digits` (a run-together date) is close to the profile's date of birth
    in one of the orders IDs print it (YYYYMMDD, MMDDYYYY, DDMMYYYY), allowing
    a slash read as a 1 or 7: the reader got most of it right."""
    if born is None:
        return False
    y, m, d = f"{born.year:04d}", f"{born.month:02d}", f"{born.day:02d}"
    # Up to two extra digits are slashes read as a 1 or 7, not misreads.
    allowed = MISREAD_DIGIT_EDITS + min(2, max(0, len(digits) - 8))
    return any(_digit_edits(digits, shape) <= allowed
               for shape in (y + m + d, m + d + y, d + m + y))


def _birth_date_like_on_id(text: str, today: Optional[date] = None,
                           born: Optional[date] = None) -> bool:
    """True when the folded ID text clearly shows a date of birth other than
    the profile's: a date whose year could be a birth year (1900 .. today -
    MIN_BIRTH_AGE_YEARS), e.g. "1995/03/02", "MARCH 2, 1995" or "19950302".

    A date printed with separators or a month name was read cleanly, so it
    is trusted: one day off is still "different" (e.g. a profile typo).
    Run-together digits (the slashes were lost or read as 1s and 7s) are not:
    when they have the profile's own birth year or are within
    MISREAD_DIGIT_EDITS digits of the profile's date, the date of birth counts
    as unreadable, which uses no attempt (2026-11-29: a real license's birth
    date, run together with two digits misread, was refused as another
    person's)."""
    latest = (today or date.today()).year - MIN_BIRTH_AGE_YEARS

    def birth_year(value: str) -> bool:
        return 1900 <= int(value) <= latest

    for line in text.split("\n"):
        for match in re.finditer(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", line):
            if not birth_year(match.group(1)):
                continue
            rest = line[:match.start()] + " " + line[match.end():]
            if re.search(r"(?<!\d)\d{1,2}(?!\d)", rest) or any(w in rest for w in _MONTH_WORDS):
                return True
        # Run-together dates: "19950302", "03021995", or a slash read as a 1 or
        # 7 ("1995/03/02" -> "1995703702"), as in _birthday_on_id.
        for token in re.findall(r"[0-9][0-9./\-]*[0-9]", line):
            digits = re.sub(r"[^0-9]", "", token)
            for match in _COMPACT_DATE.finditer(digits):
                year = match.group("y1") or match.group("y2")
                if (birth_year(year)
                        and not (born is not None and int(year) == born.year)
                        and not _looks_like_misread(match.group(0), born)):
                    return True
    return False


def _birthday_on_id(born: date, text: str) -> bool:
    y, m, d = str(born.year), born.month, born.day
    sep = r"[ \t\-./,]+"
    mm, dd = f"0?{m}", f"0?{d}"
    numeric = re.compile(
        rf"(?<!\d)(?:{y}{sep}{mm}{sep}{dd}|{mm}{sep}{dd}{sep}{y}|{dd}{sep}{mm}{sep}{y})(?!\d)",
        re.ASCII,
    )
    if numeric.search(text):
        return True

    compact = re.sub(r"[^a-z0-9\n]", "", text)
    # OCR may drop the separators (19900115, 01151990, 15011990) or read a
    # slash as a 1 or 7 (1990/01/15 -> 1990701115).
    m2, d2, s = f"{m:02d}", f"{d:02d}", "[17]?"
    digits = re.compile(
        rf"(?<!\d)(?:{y}{s}{m2}{s}{d2}|{m2}{s}{d2}{s}{y}|{d2}{s}{m2}{s}{y})(?!\d)", re.ASCII)
    if digits.search(compact):
        return True

    # Month names, on the text without spaces so split words ("jan ua ry")
    # still match. A two-digit day may be followed by one stray digit (a comma
    # read as a number: "155 1990").
    month = "(?:" + "|".join(_MONTHS[m - 1]) + ")"
    noise = r"\d?" if d >= 10 else ""
    named = re.compile(rf"(?:{month}{dd}{noise}{y}|(?<!\d){dd}{month}{y})(?!\d)", re.ASCII)
    return named.search(compact) is not None
