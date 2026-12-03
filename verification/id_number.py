"""Read the ID number from the text of an ID photo (no typing by the user).

The number ties one government ID to one Blood-Connect account
(id_registry, see verification/storage.py claim_id_number), so it must be
read the same way every time: each ID type has a fixed layout, and the
number is returned in one canonical form (uppercase, no separators, OCR
look-alikes such as O/0 and I/1 fixed in digit positions).

Fail closed: when no number, or more than one different number, is found
the result is None and the account is not verified automatically; PRC
reviews the ID instead.

Layouts (separators may be missing or misread by OCR):
- Driver's License (LTO)   E05-24-002328       letter, 2-2-6 digits
- PhilSys (PCN)            1234-5678-9012-3456 16 digits, 4-4-4-4
- UMID (CRN)               0111-2345678-9      12 digits, 4-7-1
- PRC ID (Registration No.) 0123456            7 digits, next to its label
- Other: any of the above, else a number printed next to an "ID No."-style
  label (at least 6 characters with at least 5 digits).
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

# A digit as OCR may print it.
_D = "[0-9OQDILSBZG]"
# Between number groups: nothing, or a separator (never a line break).
_SEP = r"[ \t\-./:]{0,2}"
_DIGIT_FIX = str.maketrans({"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
                            "S": "5", "B": "8", "Z": "2", "G": "6"})


def _groups(*sizes: int) -> str:
    return _SEP.join(f"({_D}{{{n}}})" for n in sizes)


# (?<![A-Z0-9]) / (?![A-Z0-9]): the number is not part of a longer run.
_EDGE_L, _EDGE_R = r"(?<![A-Z0-9])", r"(?![A-Z0-9])"

DRIVERS_LICENSE = re.compile(_EDGE_L + r"([A-Z])" + _SEP + _groups(2, 2, 6) + _EDGE_R)
PHILSYS = re.compile(_EDGE_L + _groups(4, 4, 4, 4) + _EDGE_R)
UMID = re.compile(_EDGE_L + r"(?:CRN" + _SEP + r")?" + _groups(4, 7, 1) + _EDGE_R)
PRC = re.compile(r"(?:REG(?:ISTRATION)?" + _SEP + r"N[O0]" + r"|LICENSE" + _SEP + r"N[O0])"
                 + r"[ \t.:#]{0,3}" + _groups(7) + _EDGE_R)
LABELLED = re.compile(r"(?:ID|CARD|LICENSE|REG(?:ISTRATION)?|CRN|PCN|PSN)" + _SEP
                      + r"(?:N[O0]|NUMBER)?[ \t.:#]{1,3}([A-Z0-9][A-Z0-9 \-]{4,24}[A-Z0-9])"
                      + _EDGE_R)


def _kind(id_type: str) -> str:
    text = " ".join(str(id_type or "").lower().split())
    if "driver" in text:
        return "drivers_license"
    if "philsys" in text or "national id" in text:
        return "philsys"
    if "umid" in text:
        return "umid"
    if "prc" in text:
        return "prc"
    return "other"


def _digits(*groups: str) -> Optional[str]:
    """Digit groups with look-alikes fixed, or None when they are mostly
    letters (a word, not a number): at least 80% must be real digits."""
    raw = "".join(groups)
    if sum(c.isdigit() for c in raw) < 0.8 * len(raw):
        return None
    return raw.translate(_DIGIT_FIX)


def _candidates(kind: str, text: str) -> set[str]:
    found: set[Optional[str]] = set()
    if kind in ("drivers_license", "other"):
        for m in DRIVERS_LICENSE.finditer(text):
            number = _digits(m[2], m[3], m[4])
            found.add(m[1] + number if number else None)
    if kind in ("philsys", "other"):
        found.update(_digits(*m.groups()) for m in PHILSYS.finditer(text))
    if kind in ("umid", "other"):
        found.update(_digits(*m.groups()) for m in UMID.finditer(text))
    if kind in ("prc", "other"):
        found.update(_digits(m[1]) for m in PRC.finditer(text))
    found.discard(None)
    if kind == "other" and not found:
        for m in LABELLED.finditer(text):
            value = re.sub(r"[^A-Z0-9]", "", m[1])
            if len(value) >= 6 and sum(c.isdigit() for c in value) >= 5:
                found.add(value)
    return found  # type: ignore[return-value]


def read_id_number(id_type: str, lines: Optional[Iterable[str]]) -> Optional[str]:
    """The ID's number in canonical form, or None if not exactly one is found."""
    text = "\n".join(str(line) for line in (lines or []) if line is not None).upper()
    if not text.strip():
        return None
    found = _candidates(_kind(id_type), text)
    return found.pop() if len(found) == 1 else None
