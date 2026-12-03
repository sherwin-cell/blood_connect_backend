"""Pick which donors to alert about a newly opened blood request.

Pure functions only, so the rules can be unit tested. Matching follows the
mobile app's rules:

- Blood type: exact match (BloodCompatibility in the app). Requests must name
  a specific type; legacy "Any Type" requests match no one.
- Eligibility: approved donor, isDonor, PRC marked isAvailableForDonation,
  and today is on or after a valid nextEligibleDonationDate (YYYY-MM-DD,
  PH time). A missing or invalid date is not eligible (fails closed).
- Location: the donor's profile (users/{uid}) must be in the requester's
  municipality; when the requester has no municipality, their province.
  Requests from users with no location are not broadcast.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional

from .constants import PH_TZ, DonorStatus

_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


@dataclass(frozen=True)
class Location:
    municipality: str = ""
    province: str = ""

    @staticmethod
    def from_profile(profile: Optional[dict]) -> "Location":
        profile = profile or {}
        return Location(
            municipality=_clean(profile.get("municipality") or profile.get("city")),
            province=_clean(profile.get("province")),
        )

    @property
    def is_known(self) -> bool:
        return bool(self.municipality or self.province)


@dataclass(frozen=True)
class DonorCandidate:
    donor_id: str
    user_id: str
    donor: dict
    location: Location


def _clean(value) -> str:
    return " ".join(str(value or "").split()).casefold()


def normalize_blood_type(value) -> str:
    return " ".join(str(value or "").split()).upper()


def blood_type_matches(request_type, donor_type) -> bool:
    request = normalize_blood_type(request_type)
    donor = normalize_blood_type(donor_type)
    if not request or not donor:
        return False
    return request == donor


def next_eligible_date(donor: dict) -> Optional[date]:
    """nextEligibleDonationDate as a date, or None unless it is a real
    YYYY-MM-DD string (no surrounding spaces; 2026-02-31 is rejected), the
    same check as firestore.rules and DonorEligibility in the app."""
    raw = donor.get("nextEligibleDonationDate")
    if not isinstance(raw, str):
        return None
    match = _DATE.fullmatch(raw)
    if not match:
        return None
    try:
        return date(int(match[1]), int(match[2]), int(match[3]))
    except ValueError:
        return None


def is_donor_eligible(donor: dict, today: date) -> bool:
    """Whether the donor may be alerted to (and offer on) a request today.

    Fails closed like isEligibleDonor() in firestore.rules: a donor without a
    valid nextEligibleDonationDate is not eligible, so they are never told
    about a request their offer would be refused for. [today] is the
    Philippine date (the worker passes datetime.now(PH_TZ).date()).
    """
    if str(donor.get("donorStatus") or "").strip().lower() != DonorStatus.APPROVED:
        return False
    if donor.get("isDonor") is not True:
        return False
    if donor.get("isAvailableForDonation") is not True:
        return False
    # The donor paused donating, or asked PRC to stop being a donor.
    if donor_paused(donor, today):
        return False
    withdrawal = donor.get("withdrawalRequest")
    if isinstance(withdrawal, dict) and str(withdrawal.get("status") or "").strip().lower() == "pending":
        return False
    next_date = next_eligible_date(donor)
    return next_date is not None and today >= next_date


def donor_paused(donor: dict, today: date) -> bool:
    """donors/{uid}.donorPause: paused with no end date, or an end date
    after today (Philippine date)."""
    pause = donor.get("donorPause")
    if not isinstance(pause, dict) or pause.get("paused") is not True:
        return False
    until = pause.get("until")
    if until is None:
        return True
    try:
        until_date = until.astimezone(PH_TZ).date() if hasattr(until, "astimezone") else None
    except (TypeError, ValueError):
        until_date = None
    return until_date is None or until_date > today


def location_matches(request: Location, donor: Location) -> bool:
    if request.municipality:
        if donor.municipality != request.municipality:
            return False
        # Same municipality name in a different province is a different place.
        return not (request.province and donor.province and donor.province != request.province)
    if request.province:
        return donor.province == request.province
    return False


def select_donors(
    *,
    request: dict,
    requester_id: str,
    requester_location: Location,
    candidates: Iterable[DonorCandidate],
    today: date,
    limit: int,
) -> list[DonorCandidate]:
    """Donors to alert about `request`, at most `limit` of them."""
    if not requester_location.is_known:
        return []

    selected = []
    seen_users = set()
    for candidate in candidates:
        if not candidate.user_id or candidate.user_id == requester_id:
            continue
        if candidate.user_id in seen_users:
            continue
        if not blood_type_matches(request.get("bloodType"), candidate.donor.get("bloodType")):
            continue
        if not is_donor_eligible(candidate.donor, today):
            continue
        if not location_matches(requester_location, candidate.location):
            continue
        selected.append(candidate)
        seen_users.add(candidate.user_id)
        if len(selected) >= limit:
            break
    return selected


def select_donation_owners(*, request: dict, requester_id: str, donations: Iterable[dict],
                           donors: dict, limit: int) -> list[str]:
    """Donation-first matching (Official Workflow §4.1-§4.3): the user ids to
    alert about an approved request are the owners of a donation PRC
    confirmed available with the request's blood type (PRC-confirmed type).
    The blood is already at PRC, so neither the donor's location nor their
    rest period matters. Withdrawn donors, donors asking to stop, and the
    requester are skipped. `donors` maps user id -> donors/{id} data."""
    wanted = normalize_blood_type(request.get("bloodType"))
    selected = []
    for donation in donations:
        if str(donation.get("availabilityStatus") or "").strip().lower() != "available":
            continue
        if normalize_blood_type(donation.get("confirmedBloodType")) != wanted or not wanted:
            continue
        uid = donation.get("userId") or donation.get("donorId")
        if not uid or uid == requester_id or uid in selected:
            continue
        donor = donors.get(uid) or {}
        if str(donor.get("donorActivationStatus") or "").strip().lower() == "withdrawn":
            continue
        withdrawal = donor.get("withdrawalRequest")
        if isinstance(withdrawal, dict) and str(withdrawal.get("status") or "").strip().lower() == "pending":
            continue
        selected.append(uid)
        if len(selected) >= limit:
            break
    return selected
