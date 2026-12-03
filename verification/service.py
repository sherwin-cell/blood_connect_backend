"""Identity verification logic, independent of FastAPI and Firestore.

Two stages, each with its own attempt counter and 24-hour lock:

ID VERIFICATION, POST /api/verification/id-check (check_id)
1. Already verified -> 200 already_verified.
2. No ID on file -> 409 id_required; ID URL not ours -> 422
   invalid_id_image_url; profile without a full name / birthday -> 409
   profile_incomplete; ID saved without an ID type -> 409 id_resubmit_required.
3. Not configured -> 503 not_configured.
4. ID already passed for this exact photo and profile -> 200 id_matched
   (idAlreadyPassed), nothing read again.
5. ID verification locked -> 429 id_check_limit with nextAvailableAt.
6. Download the ID and read it (OCR). The name and date of birth on the ID
   must match the profile (verification/identity.py), and the ID photo must
   carry a face compare() can use (matcher.check_face). The ID number
   (verification/id_number.py) is optional: when read it registers the ID to
   one account; an unread number does not fail the check. Otherwise 422
   id_profile_mismatch / id_unreadable / id_number_unreadable /
   no_face_in_id: an UNSUCCESSFUL ID CHECK, counted in id_check_lockout/{uid}. The check that
   reaches `id_max_failed_attempts` locks ID verification for
   `id_lockout_hours` (429 id_check_limit). Not counted: everything refused
   in 1-5, an ID download failure (502), a missing or failing reader or face
   detector (503).
7. Passed -> 200 id_matched. The result is saved to
   id_verifications/{uid}.identityCheck, bound to the ID photo and a hash of
   the profile name and birthday (the passed-ID record), and the ID count
   resets (a new verification cycle). An expired ID lock also clears it.
The face lock does not block an ID check; it is only reported
(faceLockedUntil), so the app does not open the camera while it applies.

FACE VERIFICATION, POST /api/verification/face (verify)
1-2. As above (already verified, ID on file, profile).
3. Bad selfie upload -> 400 invalid_selfie / 413 selfie_too_large.
4. Not configured -> 503 not_configured.
5. Face verification locked -> 429 attempt_limit with lockedUntil.
6. No passed-ID record for this exact photo and profile -> 409
   id_check_required (run check_id first). The ID is not read again here,
   so this endpoint never produces an ID failure, and the ID lock does not
   apply to an ID that already passed.
7. Compare the selfie with the ID portrait. Pass: register the ID number to
   this account (409 duplicate_id if another account holds it), upload the
   selfie, mark the user verified, reset the face count. Fail (not_matched,
   or no_face_in_selfie): a FAILED FACE ATTEMPT, counted in
   face_verification_lockout/{uid}; the one reaching `max_failed_attempts`
   locks face verification for `lockout_hours`. Not counted: anything
   refused before the comparison, no face on the ID photo, the ID download,
   matcher or upload failures, a duplicate ID.

A storage write that fails while counting or registering (e.g. a
transaction conflict) answers 503 server_busy: nothing is counted, nothing is
verified, and no comparison result is returned; the user simply retries.

Strict separation: the two counters live in different documents and no code
path writes one because of the other. A face lock keeps the passed-ID record,
and after it expires the user retries the selfie directly. Resubmitting an ID
creates a new id_verifications document (without a passed-ID record) and never
touches the face lock. Clients cannot read or write either lock document or
identityCheck (firestore.rules); only the backend (Admin SDK) does.

A selfie that matches the ID portrait is not enough on its own: someone
holding another person's ID and photo would pass. The ID check ties the ID to
the profile. There is no manual PRC approval and no manual review fallback:
an account is verified only by step 7 of verify. Every verify request,
including rejected ones, is logged to face_verification_attempts. A selfie
that was compared but did not pass is uploaded to the Cloudinary "review"
subfolder and its URL stored on the attempt record only, for viewing in the
admin portal.
"""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from notifications.constants import PH_TZ

from .audit import audit
from .config import FaceVerificationSettings
from .images import InvalidImage, is_allowed_image_url, validate_selfie
from files.refs import is_secure_ref, parse_ref
from .identity import Result as IdentityResult
from .id_number import read_id_number
from .identity import check_identity, id_number_on_id, normalize_id_number, parse_birthday
from .matcher import FaceMatcher, MatcherError, NoFaceFound
from .ocr import OcrError, TextReader, enhance_for_ocr
from .storage import (
    SERVER_TIMESTAMP_MARKER,
    DuplicateId,
    StorageError,
    VerificationStore,
)

log = logging.getLogger(__name__)


class Code:
    VERIFIED = "verified"
    NOT_MATCHED = "not_matched"
    ALREADY_VERIFIED = "already_verified"
    ID_WITHDRAWN = "id_withdrawn"  # the saved ID was removed; submit another
    ID_REQUIRED = "id_required"
    INVALID_ID_IMAGE_URL = "invalid_id_image_url"
    INVALID_SELFIE = "invalid_selfie"
    SELFIE_TOO_LARGE = "selfie_too_large"
    NOT_CONFIGURED = "not_configured"
    ATTEMPT_LIMIT = "attempt_limit"
    ID_IMAGE_UNAVAILABLE = "id_image_unavailable"
    NO_FACE_IN_SELFIE = "no_face_in_selfie"
    NO_FACE_IN_ID = "no_face_in_id"
    MATCHER_UNAVAILABLE = "matcher_unavailable"
    UPLOAD_FAILED = "upload_failed"
    PROFILE_INCOMPLETE = "profile_incomplete"
    ID_RESUBMIT_REQUIRED = "id_resubmit_required"
    ID_PROFILE_MISMATCH = "id_profile_mismatch"
    ID_UNREADABLE = "id_unreadable"
    ID_NUMBER_UNREADABLE = "id_number_unreadable"
    BIRTHDAY_UNREADABLE = "birthday_unreadable"  # no date of birth could be read
    NAME_UNREADABLE = "name_unreadable"  # the name could not be read
    ADDRESS_UNREADABLE = "address_unreadable"  # the address could not be read
    IDENTITY_CHECK_UNAVAILABLE = "identity_check_unavailable"
    DUPLICATE_ID = "duplicate_id"
    ID_MATCHED = "id_matched"  # check_id only: the ID passed, take the selfie next
    ID_CHECK_LIMIT = "id_check_limit"  # ID verification locked after unsuccessful checks
    ID_CHECK_REQUIRED = "id_check_required"  # /face: no passed ID for this photo/profile
    SERVER_BUSY = "server_busy"  # a storage write failed (e.g. a transaction conflict)


# A clearer photo of the same ID fixes these (the app offers "Retake ID Photo").
ID_IMAGE_UNREADABLE_CODES = frozenset({
    Code.ID_UNREADABLE, Code.ID_NUMBER_UNREADABLE, Code.BIRTHDAY_UNREADABLE,
    Code.NAME_UNREADABLE, Code.ADDRESS_UNREADABLE, Code.NO_FACE_IN_ID,
})

# Unreadable photos are a photo-quality problem, not a wrong ID: they use no
# ID attempt (approved 2026-11-29). They can never pass either. A real
# mismatch (a different name or date of birth was read) still counts, and so
# does no usable face on the ID photo.
UNCOUNTED_ID_CODES = frozenset({
    Code.ID_UNREADABLE, Code.ID_NUMBER_UNREADABLE, Code.BIRTHDAY_UNREADABLE,
    Code.NAME_UNREADABLE, Code.ADDRESS_UNREADABLE,
})

# The ID check compares only the name with the Complete Profile (Official
# Workflow §1.2 #3: "extracts the available information ... such as the
# user's name"). User decisions: 2026-11-29 the address is not checked (OCR
# often reads it only in part); 2026-11-30 the date of birth is not checked
# either. True turns each comparison (verification/identity.py) back on.
CHECK_ID_ADDRESS = False
CHECK_ID_BIRTHDAY = False

# ID types whose front prints the holder's address.
_ADDRESS_ID_TYPES = ("philsys", "national id", "driver", "umid")


def id_type_shows_address(id_type: str) -> bool:
    if not CHECK_ID_ADDRESS:
        return False
    folded = str(id_type or "").lower()
    return any(marker in folded for marker in _ADDRESS_ID_TYPES)


# One sentence per field with a problem, in this order (name, birthday,
# address, ID number). Shown to the user exactly as written.
_ISSUE_SENTENCES = {
    ("name", "mismatch"): "The name on your ID doesn't match the name in your profile.",
    ("birthday", "mismatch"): "The date of birth on your ID doesn't match your profile.",
    ("address", "mismatch"): ("The address on your ID (city or municipality and province) "
                              "doesn't match the address in your profile."),
    ("idNumber", "mismatch"): "The ID number on your ID doesn't match the one you entered.",
    ("name", "unreadable"): "We couldn't read the name on your ID.",
    ("birthday", "unreadable"): "We couldn't read the date of birth on your ID.",
    ("address", "unreadable"): "We couldn't read the address on your ID.",
}
_FIELD_ORDER = ("name", "birthday", "address", "idNumber")


def id_issue_message(issues: dict) -> Optional[str]:
    """The user-facing message for an ID check with field problems: every
    problem in one plain sentence, then what to do and whether it counted."""
    sentences = [_ISSUE_SENTENCES[(key, issues.get(key))] for key in _FIELD_ORDER
                 if (key, issues.get(key)) in _ISSUE_SENTENCES]
    if not sentences:
        return None
    if any(issues.get(key) == "mismatch" for key in _FIELD_ORDER):
        tail = ("Submit your own government-issued ID, or correct your profile if it is "
                "out of date. This used one of your ID attempts.")
    else:
        tail = _RETAKE_ID + _NOT_COUNTED
    return " ".join([*sentences, tail.strip()])

_RETAKE_ID = ("Retake the photo of the front of your ID: lay it flat in good light, "
              "fill the frame, and keep your name, date of birth and photo on the ID "
              "sharp, with no glare.")
_NOT_COUNTED = " This did not use any of your ID or face verification attempts."

MESSAGES = {
    Code.VERIFIED: "Your face matches your ID. Your account is now verified.",
    Code.NOT_MATCHED: "Your selfie did not match the photo on your ID. "
                      "Retake it in good light, facing the camera.",
    Code.ALREADY_VERIFIED: "Your account is already verified.",
    Code.ID_WITHDRAWN: "Your previous ID was removed. Submit the ID you want to use.",
    Code.ID_REQUIRED: "Upload your valid ID before taking your selfie.",
    Code.INVALID_ID_IMAGE_URL: "Your saved ID image could not be used. Please submit your "
                               "ID again.",
    Code.INVALID_SELFIE: "The selfie must be a clear JPEG or PNG photo.",
    Code.SELFIE_TOO_LARGE: "The selfie photo is too large. Please retake it.",
    Code.NOT_CONFIGURED: "Face verification is not available right now. Please try again later.",
    Code.ATTEMPT_LIMIT: "Too many failed face verification attempts, so your account is locked "
                        "for now. Try again after the time shown.",
    Code.ID_IMAGE_UNAVAILABLE: "Your ID image could not be loaded. Please try again later.",
    Code.NO_FACE_IN_SELFIE: "No face was found in your selfie. Please retake it.",
    Code.NO_FACE_IN_ID: ("The photo of your face on your ID could not be found. This counts "
                         "as an unsuccessful ID attempt. " + _RETAKE_ID),
    Code.MATCHER_UNAVAILABLE: "Face verification is not available right now. Please try again later.",
    Code.UPLOAD_FAILED: "Your selfie could not be saved. Please try again.",
    Code.PROFILE_INCOMPLETE: "Complete your profile (full name and date of birth) "
                             "before verifying your identity.",
    Code.ID_RESUBMIT_REQUIRED: "Please submit your government-issued ID again.",
    Code.ID_PROFILE_MISMATCH: "The information on your government-issued ID does not match "
                              "your profile information. Please submit a valid ID belonging "
                              "to you.",
    Code.ID_UNREADABLE: "The details on your ID could not be read. " + _RETAKE_ID
                        + _NOT_COUNTED,
    Code.ID_NUMBER_UNREADABLE: "The ID number on your ID could not be read. " + _RETAKE_ID
                               + _NOT_COUNTED,
    Code.BIRTHDAY_UNREADABLE: "We couldn't read the date of birth on your ID. " + _RETAKE_ID
                              + _NOT_COUNTED,
    Code.NAME_UNREADABLE: "We couldn't read the name on your ID. " + _RETAKE_ID + _NOT_COUNTED,
    Code.ADDRESS_UNREADABLE: "We couldn't read the address on your ID. " + _RETAKE_ID
                             + _NOT_COUNTED,
    Code.ID_MATCHED: "Your ID matches your profile. Next, take a selfie.",
    # Fallback only: the response carries the message with the unlock time.
    Code.ID_CHECK_LIMIT: "ID verification is locked after too many unsuccessful ID "
                         "checks. Try again after the time shown. Your face "
                         "verification attempts are not affected.",
    Code.ID_CHECK_REQUIRED: "Check your ID first, then take your selfie.",
    Code.SERVER_BUSY: "The server is busy right now. Please try again in a moment. "
                      "This did not count as an attempt.",
}

# Outcome code for each failed identity check.
_IDENTITY_CODES = {
    IdentityResult.NAME_MISMATCH: Code.ID_PROFILE_MISMATCH,
    IdentityResult.BIRTHDAY_MISMATCH: Code.ID_PROFILE_MISMATCH,
    IdentityResult.ID_NUMBER_MISMATCH: Code.ID_PROFILE_MISMATCH,
    IdentityResult.UNREADABLE: Code.ID_UNREADABLE,
    IdentityResult.BIRTHDAY_UNREADABLE: Code.BIRTHDAY_UNREADABLE,
    IdentityResult.NAME_UNREADABLE: Code.NAME_UNREADABLE,
    IdentityResult.ADDRESS_MISMATCH: Code.ID_PROFILE_MISMATCH,
    IdentityResult.ADDRESS_UNREADABLE: Code.ADDRESS_UNREADABLE,
    IdentityResult.PROFILE_INCOMPLETE: Code.PROFILE_INCOMPLETE,
}


@dataclass
class Outcome:
    status: int
    code: str
    passed: bool = False
    score: Optional[float] = None
    threshold: Optional[float] = None
    attempts_remaining: Optional[int] = None
    provider: Optional[str] = None
    already_verified: bool = False
    extra: dict = field(default_factory=dict)
    # Overrides MESSAGES[code] when the text depends on the request (a time).
    message: Optional[str] = None

    def body(self) -> dict:
        return {
            "passed": self.passed,
            "code": self.code,
            "message": self.message or MESSAGES.get(self.code, ""),
            "score": None if self.score is None else round(self.score, 4),
            "threshold": self.threshold,
            "attemptsRemaining": self.attempts_remaining,
            "provider": self.provider,
            "alreadyVerified": self.already_verified,
            # The ID photo could not be read: retake and resubmit the ID.
            "retakeId": self.code in ID_IMAGE_UNREADABLE_CODES,
            **self.extra,
        }


# upload(data, filename[, subfolder]) -> https URL on our Cloudinary account
Uploader = Callable[..., str]

# Cloudinary subfolder for selfies that did not pass, kept for PRC review.
REVIEW_FOLDER = "review"
Fetcher = Callable[[str], bytes]


@dataclass
class _IdOnFile:
    url: str
    id_type: str
    full_name: str
    typed_number: str
    profile_key: str
    # {"municipality", "province"} to check on the ID, or None (ID type
    # without an address, or a profile without one).
    address: Optional[dict] = None


def profile_key(full_name, birthday, municipality=None, province=None) -> str:
    """Which profile an ID check applies to: a hash of the normalized full name,
    date of birth and city/municipality + province (none in the clear). Editing
    any of them makes the ID check run again."""
    born = parse_birthday(birthday)

    def norm(value):
        return " ".join(str(value or "").lower().split())

    key = f"{norm(full_name)}|{born.isoformat() if born else ''}|{norm(municipality)}|{norm(province)}"
    return hashlib.sha256(key.encode()).hexdigest()


def user_profile_key(user: dict) -> str:
    """profile_key of users/{uid} with only the fields the ID check compares
    (CHECK_ID_BIRTHDAY, CHECK_ID_ADDRESS): editing a field that is not
    compared never makes the ID check run again."""
    return profile_key(
        user.get("fullName"),
        user.get("birthday") if CHECK_ID_BIRTHDAY else None,
        *((user.get("municipality"), user.get("province")) if CHECK_ID_ADDRESS else ()))


def id_registry_key(id_type: str, id_number: str) -> str:
    """id_registry document id: neither the ID number nor the name in the clear."""
    normalized_type = " ".join(id_type.lower().split())
    return hashlib.sha256(f"{normalized_type}:{normalize_id_number(id_number)}".encode()).hexdigest()


class FaceVerificationService:
    def __init__(
        self,
        store: VerificationStore,
        matcher: FaceMatcher,
        settings: FaceVerificationSettings,
        fetch_id_image: Fetcher,
        upload_selfie: Optional[Uploader],
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        text_reader: Optional[TextReader] = None,
        sleep: Callable[[float], None] = time.sleep,
        new_request_id: Callable[[], str] = lambda: uuid.uuid4().hex,
    ):
        self._store = store
        self._matcher = matcher
        self._settings = settings
        self._fetch = fetch_id_image
        self._upload = upload_selfie
        self._clock = clock
        self._reader = text_reader
        self._sleep = sleep
        self._new_request_id = new_request_id

    @property
    def settings(self) -> FaceVerificationSettings:
        return self._settings

    def _save_identity(self, uid: str, record: dict) -> None:
        try:
            self._store.save_identity_check(uid, record)
        except Exception:
            log.exception("Could not save identity check for %s", uid)

    def _day(self) -> str:
        return self._clock().astimezone(PH_TZ).date().isoformat()

    def _remaining(self, failed: int) -> int:
        return max(self._settings.max_failed_attempts - failed, 0)

    # -- Attempt reservations ------------------------------------------------
    # A reservation (status "pending", a requestId, a timestamp) is written
    # before the work runs and ends as "counted", "released" or reset, always
    # by its requestId. A release that fails is retried; if every retry
    # fails, the pending reservation expires after `reservation_expiry_minutes`
    # and is then treated as released (never counted).

    RETRY_DELAYS = (0.2, 0.5)  # seconds before the 2nd and the 3rd try

    @property
    def _expiry(self) -> timedelta:
        return timedelta(minutes=self._settings.reservation_expiry_minutes)

    def _log_expired(self, uid: str, expired, counter) -> None:
        for request_id, endpoint in expired:
            audit("reservation_expired", uid=uid, endpoint=endpoint, outcome="unfinished",
                  counter=counter, request_id=request_id, level=logging.WARNING)

    def _finalize(self, kind: str, uid: str, request_id: str, how: str, outcome: str,
                  counter: int):
        """End a reservation, retrying a failed write (3 tries, 200 ms then
        500 ms apart). Returns the FinalizeResult, or None if every try failed
        (the reservation then stays pending and expires)."""
        endpoint = "id-check" if kind == "id" else "face"
        finalize = (self._store.finalize_id_attempt if kind == "id"
                    else self._store.finalize_face_attempt)
        max_failures = (self._settings.id_max_failed_attempts if kind == "id"
                        else self._settings.max_failed_attempts)
        lock_for = timedelta(hours=self._settings.id_lockout_hours if kind == "id"
                             else self._settings.lockout_hours)
        tries = len(self.RETRY_DELAYS) + 1
        for attempt in range(1, tries + 1):
            try:
                result = finalize(uid, self._clock(), max_failures, lock_for, self._expiry,
                                  request_id, how)
            except Exception as error:
                audit("release_retry" if attempt < tries else "release_failed",
                      uid=uid, endpoint=endpoint, outcome=outcome, counter=counter,
                      request_id=request_id,
                      level=logging.WARNING if attempt < tries else logging.ERROR)
                log.warning("Finalizing reservation %s for %s failed (try %d/%d): %s",
                            request_id, uid, attempt, tries, type(error).__name__)
                if attempt < tries:
                    self._sleep(self.RETRY_DELAYS[attempt - 1])
                continue
            self._log_expired(uid, result.expired, counter)
            audit(f"reservation_{how}", uid=uid, endpoint=endpoint, outcome=outcome,
                  counter=result.failed, request_id=request_id)
            return result
        log.error("Reservation %s for %s stays pending and expires after %d minutes",
                  request_id, uid, self._settings.reservation_expiry_minutes)
        return None

    def _id_remaining(self, failed: int) -> int:
        return max(self._settings.id_max_failed_attempts - failed, 0)

    @staticmethod
    def _ph_time(moment: datetime) -> str:
        """e.g. "Nov 30, 2026 at 10:00 AM (Philippine time)"; display only."""
        local = moment.astimezone(PH_TZ)
        hour = local.hour % 12 or 12
        period = "AM" if local.hour < 12 else "PM"
        return f"{local:%b} {local.day}, {local.year} at {hour}:{local:%M} {period} (Philippine time)"

    def _id_locked(self, locked_until: datetime, face_remaining: int, **extra) -> Outcome:
        """ID verification is locked (never face verification)."""
        return Outcome(
            429, Code.ID_CHECK_LIMIT, attempts_remaining=face_remaining,
            message=(f"Your ID could not be verified {self._settings.id_max_failed_attempts} "
                     f"times, so ID verification is locked until "
                     f"{self._ph_time(locked_until)}. Your face verification attempts "
                     f"are not affected."),
            extra={"nextAvailableAt": locked_until.isoformat(),
                   "idLockedUntil": locked_until.isoformat(),
                   "idAttemptsRemaining": 0, **extra})

    # -- ID steps -------------------------------------------------------------
    # Each returns either the value the next step needs or a refusal. Nothing
    # here touches the face lock, and nothing here marks the user verified.

    def _id_on_file(self, uid: str, user: dict, record: dict):
        """Steps 2-3: an ID on file, on our storage, and a profile to check it
        against. Refusals: (Outcome, fields for the attempt log); never counted."""
        submission = self._store.get_id_submission(uid) or {}
        id_url = submission.get("frontIdImageUrl")
        record["idImageUrl"] = id_url if isinstance(id_url, str) else None
        if not isinstance(id_url, str) or not id_url.strip():
            return Outcome(409, Code.ID_REQUIRED), {}
        if is_secure_ref(id_url):
            # Private upload: must be this user's own ID front photo.
            ref = parse_ref(id_url, self._settings.private_folder)
            if ref is None or ref.uid != uid or ref.kind != "id_front":
                return Outcome(422, Code.INVALID_ID_IMAGE_URL), {}
        elif not is_allowed_image_url(id_url, self._settings.allowed_image_prefix):
            # Legacy public upload on our Cloudinary account.
            return Outcome(422, Code.INVALID_ID_IMAGE_URL), {}

        # The profile and the ID number are what the ID is checked against.
        full_name = user.get("fullName")
        if (not isinstance(full_name, str) or not full_name.strip()
                or (CHECK_ID_BIRTHDAY and parse_birthday(user.get("birthday")) is None)):
            return Outcome(409, Code.PROFILE_INCOMPLETE), {}
        id_type = str(submission.get("idType") or "").strip()
        if not id_type:
            return Outcome(409, Code.ID_RESUBMIT_REQUIRED), {}
        return _IdOnFile(
            url=id_url,
            id_type=id_type,
            full_name=full_name,
            # Older app builds also saved a number the user typed. It is used
            # only when the number cannot be read from the photo and is printed on it.
            typed_number=normalize_id_number(submission.get("idNumber") or ""),
            # The birthday and the address are part of the key only while
            # they are checked, so editing them alone never re-runs the check.
            profile_key=user_profile_key(user),
            address=({"municipality": user.get("municipality"),
                      "province": user.get("province"),
                      # Not required to match; found, it rules out "different".
                      "barangay": user.get("barangay")}
                     if id_type_shows_address(id_type) else None),
        )

    def _passed_id(self, uid: str, on_file: "_IdOnFile") -> Optional[dict]:
        """The backend's own passed-ID record, if it still applies.

        Read ONLY from id_check_results/{uid}, which only check_id writes
        (Admin SDK) and no client can read or write (no Firestore rule). The
        id_verifications/{uid}.identityCheck display copy is never trusted: a
        client could create it. The record applies only to the authenticated
        user (its userId), the exact ID photo (idImageUrl, itself checked to be
        this user's id_front upload), the ID type, and the profile it was
        checked against (profileKey: name + date of birth). A new ID upload,
        another ID type or a profile edit makes the ID check run again.
        """
        check = self._store.get_id_check_result(uid)
        if not isinstance(check, dict):
            return None
        if (check.get("userId") == uid
                and check.get("passed") is True and check.get("result") == IdentityResult.MATCH
                and check.get("idImageUrl") == on_file.url
                and check.get("idType") == on_file.id_type
                and check.get("profileKey") == on_file.profile_key
                and check.get("idFaceFound") is True):
            return check
        return None

    def _save_trusted(self, uid: str, record: dict) -> bool:
        """Write the trusted ID-check result. False when the write failed."""
        try:
            self._store.save_id_check_result(uid, record)
            return True
        except Exception:
            log.exception("Could not save the trusted ID-check result for %s", uid)
            return False

    def _read_id(self, uid: str, user: dict, on_file: "_IdOnFile", id_image: bytes):
        """Step 7: read the downloaded ID and match it with the profile.

        Checked on text the backend reads from the stored ID photo, never on
        what the app says (and on every upload: the app's own face warning,
        even when the user chose "Use This Photo", never skips this). The
        result (bound to this photo and profile) is saved to
        id_verifications/{uid}.identityCheck. Returns the passed record, or
        (Outcome, counted): `counted` is True only for an unsuccessful ID check
        (unreadable ID or ID number, mismatch, no usable face on the ID photo);
        a reader or face detector error is not counted.
        """
        try:
            lines = self._reader.read(id_image)
        except OcrError as error:
            log.error("ID text reader failed for %s: %s", uid, error)
            return Outcome(503, Code.IDENTITY_CHECK_UNAVAILABLE), False

        def read_identity(text_lines):
            found = check_identity(on_file.full_name, user.get("birthday"), text_lines,
                                   address=on_file.address,
                                   check_birthday=CHECK_ID_BIRTHDAY)
            # The number registers this ID to one account (claim_id_number in verify).
            number = read_id_number(on_file.id_type, text_lines)
            if (number is None and len(on_file.typed_number) >= 4
                    and id_number_on_id(on_file.typed_number,
                                        " ".join(str(line) for line in text_lines))):
                number = on_file.typed_number
            return found, number

        identity, id_number = read_identity(lines)
        # The small print (date of birth, ID number) was not read: read a
        # brightened, enlarged copy once more before giving up. Same check,
        # same rules; only the photo is easier to read.
        if (identity.result == IdentityResult.UNREADABLE
                or "unreadable" in identity.issues.values()
                or (identity.passed and id_number is None)):
            enhanced = enhance_for_ocr(id_image)
            if enhanced is not None:
                try:
                    more = self._reader.read(enhanced)
                except OcrError as error:
                    log.warning("Second ID read failed for %s: %s", uid, error)
                    more = []
                if more:
                    lines = [*lines, *more]
                    identity, id_number = read_identity(lines)
        identity_record = {**identity.to_record(), "idNumberRead": id_number is not None,
                           "provider": self._reader.provider,
                           # What this result applies to (see _passed_id).
                           "idImageUrl": on_file.url,
                           "profileKey": on_file.profile_key,
                           "idType": on_file.id_type,
                           "checkedAt": SERVER_TIMESTAMP_MARKER}
        if id_number is not None:
            identity_record["idNumber"] = id_number  # shown to PRC in the admin portal
        if identity.passed:
            # The ID number is optional (2026-11-29): not every ID shows a
            # readable one. The ID photo must also carry a face the selfie can be compared
            # with: the very detection compare() runs later.
            try:
                self._matcher.check_face(id_image, "id")
                identity_record["idFaceFound"] = True
            except NoFaceFound:
                identity_record.update(idFaceFound=False, passed=False)
                self._save_trusted(uid, identity_record)
                self._save_identity(uid, identity_record)
                return Outcome(422, Code.NO_FACE_IN_ID), True
            except MatcherError as error:
                log.error("ID face check failed for %s: %s", uid, error)
                identity_record.update(idFaceFound=None, passed=False)
                self._save_trusted(uid, identity_record)
                self._save_identity(uid, identity_record)
                return Outcome(503, Code.MATCHER_UNAVAILABLE), False
            # A pass is reported only once the trusted record is saved;
            # otherwise /face would answer id_check_required (the old loop).
            # Not counted: the attempt is released and the user retries.
            if not self._save_trusted(uid, identity_record):
                return Outcome(503, Code.SERVER_BUSY), False
            self._save_identity(uid, identity_record)  # display copy
            return identity_record
        self._save_trusted(uid, identity_record)
        self._save_identity(uid, identity_record)
        if not identity.passed:
            code = _IDENTITY_CODES.get(identity.result, Code.ID_PROFILE_MISMATCH)
            if code == Code.PROFILE_INCOMPLETE:
                return Outcome(409, code), False
            issues = identity.issues
            mismatched = [k for k, v in issues.items() if v == "mismatch"]
            unreadable = [k for k, v in issues.items() if v == "unreadable"]
            if not mismatched and len(unreadable) > 1:
                code = Code.ID_UNREADABLE  # several fields could not be read
            outcome = Outcome(422, code, message=id_issue_message(issues),
                              extra={"idIssues": {k: v for k, v in issues.items()
                                                  if v in ("mismatch", "unreadable")}}
                              if issues else {})
            # Only a real mismatch (a different value was read) uses an attempt.
            return outcome, bool(mismatched) or code not in UNCOUNTED_ID_CODES
        return identity_record

    def withdraw_id(self, uid: str) -> Outcome:
        """POST /api/verification/withdraw-id: remove the caller's saved ID so
        they can submit a different one (wrong ID, or one that did not match).

        Only the caller's own id_verifications/{uid}, and only while the
        account is not verified (a verified account keeps the ID it was
        verified with). Never touches either attempt counter or lock: a new
        ID still goes through POST /id-check with the remaining ID attempts.
        Idempotent: no saved ID is also 200 id_withdrawn.
        """
        user = self._store.get_user(uid) or {}
        if user.get("faceVerified") is True:
            return Outcome(409, Code.ALREADY_VERIFIED, passed=True, already_verified=True)
        removed = self._store.delete_id_submission(uid)
        audit("id_withdrawn", uid=uid, endpoint="withdraw-id",
              outcome="removed" if removed else "none_saved", counter=None, request_id=None)
        return Outcome(200, Code.ID_WITHDRAWN)

    def check_id(self, uid: str) -> Outcome:
        """POST /api/verification/id-check: ID verification, before any selfie.

        The app calls this after the ID is uploaded (and after every
        resubmission) and opens the selfie camera only on 200 `id_matched`.
        ID verification has its own lock (id_check_lockout/{uid}): an
        unsuccessful check (unreadable ID or ID number, mismatch with the
        profile, no usable face on the ID photo) counts;
        `id_max_failed_attempts` of them lock ID verification for
        `id_lockout_hours`. The attempt is reserved in a transaction BEFORE
        the OCR runs: if that write fails, 503 server_busy and nothing is read.
        A pass resets the count and is stored as the passed-ID record that
        verify relies on. Never compares a face, never touches the face lock,
        never marks the user verified. The face lock is reported
        (faceLockedUntil) but does not block an ID check.
        """
        user = self._store.get_user(uid) or {}
        if user.get("faceVerified") is True:
            return Outcome(200, Code.ALREADY_VERIFIED, passed=True, already_verified=True)

        on_file = self._id_on_file(uid, user, {})
        if isinstance(on_file, tuple):
            return on_file[0]
        if self._upload is None:
            return Outcome(503, Code.NOT_CONFIGURED)

        now = self._clock()
        face_failed, face_locked = self._store.lock_state(uid, now)
        face_remaining = 0 if face_locked else self._remaining(face_failed)

        def with_face(outcome: Outcome) -> Outcome:
            outcome.attempts_remaining = face_remaining
            if face_locked is not None:
                outcome.extra["faceLockedUntil"] = face_locked.isoformat()
            return outcome

        # Already passed for this photo and profile: nothing to read again.
        if self._passed_id(uid, on_file) is not None:
            return with_face(Outcome(200, Code.ID_MATCHED, extra={
                "idAlreadyPassed": True,
                "idAttemptsRemaining": self._settings.id_max_failed_attempts}))

        id_failed, id_locked = self._store.id_lock_state(uid, now)
        if id_locked is not None:
            return with_face(self._id_locked(id_locked, face_remaining))

        def not_counted(outcome: Outcome) -> Outcome:
            outcome.extra["idAttemptsRemaining"] = self._id_remaining(id_failed)
            return with_face(outcome)

        try:
            id_image = self._fetch(on_file.url)
        except StorageError as error:
            log.warning("ID image fetch failed for %s: %s", uid, error)
            return not_counted(Outcome(502, Code.ID_IMAGE_UNAVAILABLE))
        if self._reader is None:
            return not_counted(Outcome(503, Code.IDENTITY_CHECK_UNAVAILABLE))

        # Secure the ID attempt BEFORE reading: no counter, no OCR.
        id_max = self._settings.id_max_failed_attempts
        request_id = self._new_request_id()
        try:
            reservation = self._store.reserve_id_attempt(
                uid, self._clock(), id_max, self._expiry, request_id, "id-check")
        except Exception:
            log.exception("Could not reserve an ID check attempt for %s", uid)
            audit("reserve_failed", uid=uid, endpoint="id-check", outcome=Code.SERVER_BUSY,
                  counter=id_failed, request_id=request_id, level=logging.WARNING)
            return not_counted(Outcome(503, Code.SERVER_BUSY))
        counter = reservation.failed + reservation.pending
        self._log_expired(uid, reservation.expired, counter)
        if reservation.status == "locked":  # locked meanwhile (a concurrent request)
            return with_face(self._id_locked(reservation.locked_until, face_remaining))
        if reservation.status == "busy":  # other attempts in flight fill the limit
            return not_counted(Outcome(503, Code.SERVER_BUSY))
        audit("reserved", uid=uid, endpoint="id-check", outcome="pending", counter=counter,
              request_id=request_id)

        def settle(how: str, code: str):
            return self._finalize("id", uid, request_id, how, code, counter)

        try:
            result = self._read_id(uid, user, on_file, id_image)
        except Exception:
            settle("released", "error")  # the router answers 503, nothing counted
            raise
        if isinstance(result, tuple):
            outcome, counted = result
            log.info("ID check for %s: %s (counted=%s)", uid, outcome.code, counted)
            if not counted:
                settle("released", outcome.code)
                return not_counted(outcome)
            final = settle("counted", outcome.code)
            if final is None:  # could not be counted: the reservation expires
                outcome.extra["idAttemptsRemaining"] = self._id_remaining(reservation.failed)
                return with_face(outcome)
            if final.locked_until is not None:
                return with_face(self._id_locked(final.locked_until, face_remaining,
                                                 lastIdResult=outcome.code))
            outcome.extra["idAttemptsRemaining"] = self._id_remaining(final.failed)
            return with_face(outcome)

        settle("reset", Code.ID_MATCHED)  # a pass starts a new cycle
        return with_face(Outcome(200, Code.ID_MATCHED, extra={
            "idAttemptsRemaining": id_max}))

    def verify(self, uid: str, selfie: bytes) -> Outcome:
        now = self._clock()
        day = self._day()
        record = {"userId": uid, "day": day, "counted": False,
                  "provider": self._matcher.provider,
                  "threshold": self._settings.threshold}

        def finish(outcome: Outcome, **fields) -> Outcome:
            try:
                self._store.log_attempt({
                    **record, **fields,
                    "outcome": outcome.code,
                    "passed": outcome.passed,
                    "score": outcome.score,
                    "httpStatus": outcome.status,
                })
            except Exception:
                log.exception("Could not log face verification attempt for %s", uid)
            return outcome

        user = self._store.get_user(uid) or {}

        # 1. Already verified: never re-run, never count.
        if user.get("faceVerified") is True:
            existing = user.get("faceVerification") or {}
            return finish(Outcome(
                200, Code.ALREADY_VERIFIED, passed=True, already_verified=True,
                score=existing.get("score"), provider=existing.get("provider"),
                threshold=existing.get("threshold"),
            ))

        # 2-3. The ID photo must already be on file, on our Cloudinary account.
        on_file = self._id_on_file(uid, user, record)
        if isinstance(on_file, tuple):
            return finish(on_file[0], **on_file[1])
        id_type = on_file.id_type

        # 4. Selfie upload.
        try:
            kind = validate_selfie(selfie, self._settings.max_selfie_bytes)
        except InvalidImage as error:
            status = 413 if error.code == Code.SELFIE_TOO_LARGE else 400
            return finish(Outcome(status, error.code))

        # 5. Without upload credentials a pass could not be saved; do not burn attempts.
        if self._upload is None:
            return finish(Outcome(503, Code.NOT_CONFIGURED))

        # 6. Face lock: a locked account is refused before anything is compared.
        # Per user, so a resubmitted ID cannot reset or bypass it.
        failed, locked_until = self._store.lock_state(uid, now)
        if locked_until is not None:
            return finish(Outcome(429, Code.ATTEMPT_LIMIT, attempts_remaining=0,
                                  extra={"lockedUntil": locked_until.isoformat()}))
        remaining = self._remaining(failed)
        face_max = self._settings.max_failed_attempts

        # 7. The ID must have passed ID verification: the backend's own record
        # for this exact photo and profile. The ID is not read again here, so
        # this step can never produce an ID failure, and the ID lock does not
        # apply to an ID that already passed. Not counted.
        passed_id = self._passed_id(uid, on_file)
        if passed_id is None:
            return finish(Outcome(409, Code.ID_CHECK_REQUIRED, attempts_remaining=remaining))
        record["identityCheck"] = IdentityResult.MATCH
        # None when the number could not be read (it is optional).
        id_number, identity_record = passed_id.get("idNumber") or None, passed_id
        try:
            id_image = self._fetch(on_file.url)  # for the face comparison only
        except StorageError as error:
            log.warning("ID image fetch failed for %s: %s", uid, error)
            return finish(Outcome(502, Code.ID_IMAGE_UNAVAILABLE, attempts_remaining=remaining),
                          error=str(error)[:300])

        # 8. Secure the face attempt BEFORE comparing: if the counter cannot be
        # written (e.g. a transaction conflict), 503 server_busy and the
        # matcher is never called. The attempt counts as a failure from here
        # on; a pass resets it, a technical failure gives it back.
        request_id = self._new_request_id()
        try:
            reservation = self._store.reserve_face_attempt(
                uid, self._clock(), face_max, self._expiry, request_id, "face")
        except Exception as error:
            log.exception("Could not reserve a face attempt for %s", uid)
            audit("reserve_failed", uid=uid, endpoint="face", outcome=Code.SERVER_BUSY,
                  counter=failed, request_id=request_id, level=logging.WARNING)
            return finish(Outcome(503, Code.SERVER_BUSY, attempts_remaining=remaining),
                          error=str(error)[:300])
        counter = reservation.failed + reservation.pending
        self._log_expired(uid, reservation.expired, counter)
        if reservation.status == "locked":  # locked meanwhile (a concurrent request)
            return finish(Outcome(429, Code.ATTEMPT_LIMIT, attempts_remaining=0,
                                  extra={"lockedUntil": reservation.locked_until.isoformat()}))
        if reservation.status == "busy":  # other attempts in flight fill the limit
            return finish(Outcome(503, Code.SERVER_BUSY, attempts_remaining=remaining))
        audit("reserved", uid=uid, endpoint="face", outcome="pending", counter=counter,
              request_id=request_id)

        settled = False

        def settle(how: str, code: str):
            nonlocal settled
            settled = True
            return self._finalize("face", uid, request_id, how, code, counter)

        def release(code: str) -> None:
            settle("released", code)

        def reset() -> None:
            settle("reset", Code.VERIFIED)

        def counted(outcome: Outcome) -> Outcome:
            """A failed face attempt: the reservation is counted."""
            final = settle("counted", outcome.code)
            if final is None:  # could not be counted: the reservation expires
                outcome.attempts_remaining = remaining
                return outcome
            record["counted"] = True
            outcome.attempts_remaining = self._remaining(final.failed)
            if final.locked_until is None:
                return outcome
            return Outcome(429, Code.ATTEMPT_LIMIT, attempts_remaining=0,
                           score=outcome.score, threshold=outcome.threshold,
                           provider=outcome.provider,
                           extra={**outcome.extra,
                                  "lockedUntil": final.locked_until.isoformat()})

        try:
            return self._compare_reserved(uid, selfie, kind, id_image, id_type, id_number,
                                          identity_record, remaining, finish, release,
                                          counted, reset)
        except Exception:
            if not settled:
                release("error")  # the router answers 503, nothing counted
            raise

    def _compare_reserved(self, uid, selfie, kind, id_image, id_type, id_number,
                          identity_record, remaining, finish, release, counted,
                          reset) -> Outcome:
        """Steps 9-11 of verify, run only with a reserved face attempt. Every
        path either keeps the reservation (counted) or gives it back (release)."""
        extension = "png" if kind == "png" else "jpg"

        def store_for_review() -> dict:
            """Keep a selfie that did not pass so PRC can compare it with the ID.

            The URL goes only on the admin-only attempt record, never on
            users/{uid} (readable by every signed-in user). A failed upload
            does not change the user's result.
            """
            try:
                url = self._upload(selfie, f"review_{uid}.{extension}", REVIEW_FOLDER)
                return {"selfieImageUrl": url, "savedForReview": True}
            except StorageError as error:
                log.warning("Review selfie upload failed for %s: %s", uid, error)
                return {"savedForReview": False, "reviewUploadError": str(error)[:300]}

        def reviewed(outcome: Outcome, stored: dict) -> Outcome:
            outcome.extra["savedForReview"] = stored.get("savedForReview", False)
            return finish(outcome, **stored)

        try:
            match = self._matcher.compare(id_image, selfie)
        except NoFaceFound as error:
            stored = store_for_review()
            if error.which == "id":
                # An ID problem, not the selfie's: not counted.
                release(Code.NO_FACE_IN_ID)
                outcome = Outcome(422, Code.NO_FACE_IN_ID, attempts_remaining=remaining,
                                  message="The photo of your face on your ID could not be "
                                          "found. " + _RETAKE_ID + _NOT_COUNTED)
                outcome.extra["savedForReview"] = stored.get("savedForReview", False)
                return finish(outcome, **stored)
            return reviewed(counted(Outcome(422, Code.NO_FACE_IN_SELFIE)), stored)
        except MatcherError as error:
            log.error("Face matcher failed for %s: %s", uid, error)
            release(Code.MATCHER_UNAVAILABLE)
            return finish(Outcome(503, Code.MATCHER_UNAVAILABLE, attempts_remaining=remaining),
                          error=str(error)[:300])

        threshold = self._settings.threshold
        passed = match.score >= threshold
        result = {"score": match.score, "threshold": threshold, "provider": match.provider}

        if not passed:
            outcome = counted(Outcome(200, Code.NOT_MATCHED, passed=False, score=match.score,
                                      threshold=threshold, provider=match.provider))
            stored = store_for_review()
            try:
                self._store.save_result(uid, {
                    "faceVerified": False,
                    "faceVerification": {
                        **result,
                        "passed": False,
                        "result": "failed",
                        "method": "automatic",
                        "checkedAt": SERVER_TIMESTAMP_MARKER,
                    },
                    "updatedAt": SERVER_TIMESTAMP_MARKER,
                })
            except Exception:
                # The failed attempt is already counted; only the audit write failed.
                log.exception("Could not save the failed face result for %s", uid)
            return reviewed(outcome, stored)

        # One government ID per account, registered atomically before verifying.
        # Only possible when the number was read; without it the ID is not
        # registered (the number is optional, 2026-11-29).
        try:
            if id_number:
                self._store.claim_id_number(uid, id_registry_key(id_type, str(id_number)),
                                            id_type)
        except DuplicateId:
            release(Code.DUPLICATE_ID)
            duplicate = {**identity_record, "result": Code.DUPLICATE_ID, "passed": False}
            self._save_trusted(uid, duplicate)
            self._save_identity(uid, duplicate)
            return finish(Outcome(409, Code.DUPLICATE_ID, attempts_remaining=remaining),
                          identityCheck=Code.DUPLICATE_ID)
        except Exception as error:
            # Not registered, so never verified: retry (nothing counted).
            log.exception("Could not register ID number for %s", uid)
            release(Code.SERVER_BUSY)
            return finish(Outcome(503, Code.SERVER_BUSY, attempts_remaining=remaining),
                          error=str(error)[:300])

        try:
            selfie_url = self._upload(selfie, f"selfie_{uid}.{extension}")
        except StorageError as error:
            log.warning("Selfie upload failed for %s: %s", uid, error)
            release(Code.UPLOAD_FAILED)
            return finish(Outcome(502, Code.UPLOAD_FAILED, score=match.score,
                                  threshold=threshold, provider=match.provider,
                                  attempts_remaining=remaining),
                          error=str(error)[:300])

        # An error here propagates: verify releases the attempt and the router
        # answers 503 server_busy (not verified, nothing counted).
        self._store.save_result(uid, {
            "faceVerified": True,
            "selfieImageUrl": selfie_url,
            "faceVerification": {
                **result,
                "passed": True,
                "result": "verified",
                "method": "automatic",
                "selfieImageUrl": selfie_url,
                "verifiedAt": SERVER_TIMESTAMP_MARKER,
                "checkedAt": SERVER_TIMESTAMP_MARKER,
            },
            "updatedAt": SERVER_TIMESTAMP_MARKER,
        })
        # Success clears the failure count (and ends this reservation).
        reset()
        return finish(Outcome(200, Code.VERIFIED, passed=True, score=match.score,
                              threshold=threshold, provider=match.provider,
                              attempts_remaining=self._settings.max_failed_attempts),
                      selfieImageUrl=selfie_url)
