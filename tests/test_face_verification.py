"""Tests for server-side face verification. Run: python -m unittest discover tests"""

import dataclasses
import logging.handlers
import os
import hashlib
import threading
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

import cv2
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from notifications.constants import PH_TZ
from verification import router as face_router
from verification.config import FaceVerificationSettings
from verification.images import InvalidImage, is_allowed_image_url, validate_selfie
from verification.matcher import MatcherError, MatchResult, NoFaceFound, OpenCvSFaceMatcher
from verification.service import Code, FaceVerificationService
from verification.storage import (
    SERVER_TIMESTAMP_MARKER,
    CloudinaryUploader,
    DuplicateId,
    StorageError,
    next_failure,
    plan_finalize,
    plan_reserve,
)
from verification.identity import Result, check_identity, id_number_on_id, normalize_id_number
from verification.ocr import OcrError, OpenCvTextReader
from verification.service import id_issue_message, id_registry_key, user_profile_key
from verification.audit import audit_log, configure_file_logging

UID = "user-1"
ID_URL = "https://res.cloudinary.com/dlk8chosr/image/upload/v1/ids/front.jpg"
NOW = datetime(2026, 11, 23, 10, 0, tzinfo=PH_TZ)  # 10:00 PH
SETTINGS = FaceVerificationSettings(threshold=0.363, max_failed_attempts=3,
                                    cloudinary_api_key="k", cloudinary_api_secret="s")


def jpeg(width=200, height=200) -> bytes:
    ok, data = cv2.imencode(".jpg", np.full((height, width, 3), 128, dtype=np.uint8))
    assert ok
    return data.tobytes()


def png(width=200, height=200) -> bytes:
    ok, data = cv2.imencode(".png", np.full((height, width, 3), 200, dtype=np.uint8))
    assert ok
    return data.tobytes()


SELFIE = jpeg()

# The profile and ID that the default fakes agree on.
PROFILE = {"fullName": "Juan Miguel Santos Dela Cruz", "birthday": "1990-01-15"}
ID_FIELDS = {"idType": "Philippine National ID (PhilSys)", "idNumber": "1234-5678-9012-3456"}
ID_TEXT = ["REPUBLIC OF THE PHILIPPINES", "Last Name DELA CRUZ", "Given Names JUAN MIGUEL",
           "Middle Name SANTOS", "Date of Birth JANUARY 15, 1990", "1234-5678-9012-3456"]


# --------------------------------------------------------------------------
# Fakes
# --------------------------------------------------------------------------


class FakeStore:
    def __init__(self, user=None, submission=None, profile=True):
        self.users = {UID: {**(PROFILE if profile else {}), **(user or {})}}
        self.submissions = ({UID: {**ID_FIELDS, **submission}}
                            if submission is not None else {})
        self.quota = {}
        self.attempts = []
        self.saved = []
        self.identity_checks = []
        self.registry = {}
        # id_check_lockout/{uid}, independent of self.quota (the face lock).
        self.id_lock = {}
        # id_check_results/{uid}: the backend-only (trusted) ID-check result.
        # self.submissions[uid]["identityCheck"] is only the display copy.
        self.trusted = {}
        self.fail_trusted_save = False
        self._lock = threading.Lock()

    def get_user(self, uid):
        return self.users.get(uid)

    def get_id_submission(self, uid):
        return self.submissions.get(uid)

    # self.quota holds the lockout record per uid: {"failedAttempts", "lockedUntil"}.
    def lock_state(self, uid, now):
        record = self.quota.get(uid, {})
        until = record.get("lockedUntil")
        if until is not None and until <= now:
            return 0, None
        return record.get("failedAttempts", 0), until

    def record_failure(self, uid, now, max_failures, lock_for):
        failed, until = self.lock_state(uid, now)
        if until is None:
            failed += 1
            if failed >= max_failures:
                until = now + lock_for
        self.quota[uid] = {"failedAttempts": failed, "lockedUntil": until}
        return failed, until

    def reset_failures(self, uid):
        self.quota[uid] = {"failedAttempts": 0, "lockedUntil": None}

    def log_attempt(self, record):
        self.attempts.append(record)
        return f"attempt-{len(self.attempts)}"

    def save_result(self, uid, fields):
        if self.users.get(uid, {}).get("faceVerified") is True:
            return False
        self.saved.append(fields)
        self.users.setdefault(uid, {}).update(fields)
        return True

    def save_identity_check(self, uid, record):
        self.identity_checks.append(record)
        if uid in self.submissions:
            self.submissions[uid]["identityCheck"] = dict(record)

    def delete_id_submission(self, uid):
        self.trusted.pop(uid, None)
        return self.submissions.pop(uid, None) is not None

    def get_id_check_result(self, uid):
        record = self.trusted.get(uid)
        return dict(record) if record is not None else None

    def save_id_check_result(self, uid, record):
        if self.fail_trusted_save:
            raise RuntimeError("firestore write failed")
        self.trusted[uid] = {**record, "userId": uid}

    def claim_id_number(self, uid, key, id_type):
        owner = self.registry.setdefault(key, uid)
        if owner != uid:
            raise DuplicateId()

    # self.id_lock holds id_check_lockout/{uid}: {"failedAttempts", "lockedUntil"}.
    # The lock stands in for the Firestore transaction; the rule is the real
    # next_failure, shared with the face lock.
    def id_lock_state(self, uid, now):
        record = self.id_lock.get(uid, {})
        until = record.get("lockedUntil")
        if until is not None and until <= now:
            return 0, None
        return record.get("failedAttempts", 0), until

    def record_id_failure(self, uid, now, max_failures, lock_for):
        with self._lock:
            failed, until = next_failure(self.id_lock.get(uid, {}), now, max_failures, lock_for)
            self.id_lock[uid] = {"failedAttempts": failed, "lockedUntil": until}
            return failed, until

    def reset_id_failures(self, uid):
        self.id_lock[uid] = {"failedAttempts": 0, "lockedUntil": None}

    # Reservations (before the comparison / OCR) with the real decision rules
    # (plan_reserve / plan_finalize). The lock stands in for the transaction.
    def _apply(self, table, uid, plan):
        with self._lock:
            fields, result = plan(table.get(uid, {}))
            table[uid] = {**table.get(uid, {}), **fields}
            return result

    def reserve_face_attempt(self, uid, now, max_failures, expiry, request_id, endpoint):
        return self._apply(self.quota, uid, lambda d: plan_reserve(
            d, now, max_failures, expiry, request_id, endpoint))

    def finalize_face_attempt(self, uid, now, max_failures, lock_for, expiry, request_id, how):
        return self._apply(self.quota, uid, lambda d: plan_finalize(
            d, now, max_failures, lock_for, expiry, request_id, how))

    def reserve_id_attempt(self, uid, now, max_failures, expiry, request_id, endpoint):
        return self._apply(self.id_lock, uid, lambda d: plan_reserve(
            d, now, max_failures, expiry, request_id, endpoint))

    def finalize_id_attempt(self, uid, now, max_failures, lock_for, expiry, request_id, how):
        return self._apply(self.id_lock, uid, lambda d: plan_finalize(
            d, now, max_failures, lock_for, expiry, request_id, how))


class FakeReader:
    provider = "fake_ocr"

    def __init__(self, lines=None, error=None):
        self.lines = ID_TEXT if lines is None else lines
        self.error = error
        self.calls = 0

    def read(self, image):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.lines


class FakeMatcher:
    provider = "fake"

    def __init__(self, score=0.9, error=None, id_face_error=None):
        self.score = score
        self.error = error
        self.calls = 0
        # check_face (the ID check's usable-face test): None = a face is found.
        self.id_face_error = id_face_error
        self.face_checks = 0

    def compare(self, id_image, selfie_image):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return MatchResult(score=self.score, provider=self.provider)

    def check_face(self, image, which="id"):
        self.face_checks += 1
        if self.id_face_error is not None:
            raise self.id_face_error


def nothing_counted(table, uid=UID):
    """No failure and no lock on a lock record (a released reservation leaves
    {failedAttempts: 0, lockedUntil: None}, which is "nothing counted")."""
    record = table.get(uid) or {}
    return not record.get("failedAttempts") and record.get("lockedUntil") is None


def passed_id_record(store, uid=UID):
    """The identityCheck a passed /id-check leaves for the user's current ID
    photo and profile (what check_id writes; see service._passed_id)."""
    submission, user = store.submissions[uid], store.users[uid]
    return {"userId": uid, "result": "match", "passed": True, "idNumberRead": True,
            "idNumber": normalize_id_number(submission.get("idNumber") or "1234567890123456"),
            "idImageUrl": submission.get("frontIdImageUrl"),
            "profileKey": user_profile_key(user),
            "idFaceFound": True,
            "idType": submission.get("idType")}


def make(store=None, matcher=None, fetch=None, upload="default", settings=SETTINGS, now=NOW,
         reader="default", clock=None, id_passed=True):
    """id_passed: the face-step tests start with an ID that already passed
    /id-check (as in the app); the ID tests pass id_passed=False."""
    store = store or FakeStore(submission={"frontIdImageUrl": ID_URL})
    if id_passed and UID in store.submissions and UID in store.users:
        # The trusted record a passed /id-check leaves (id_check_results/{uid}).
        store.trusted.setdefault(UID, passed_id_record(store))
    matcher = matcher or FakeMatcher()
    uploads = []

    def default_upload(data, filename, subfolder=""):
        uploads.append((filename, subfolder))
        folder = f"face_verifications/{subfolder}" if subfolder else "face_verifications"
        return f"https://res.cloudinary.com/dlk8chosr/image/upload/v1/{folder}/s.jpg"

    service = FaceVerificationService(
        store=store,
        matcher=matcher,
        settings=settings,
        fetch_id_image=fetch or (lambda url: b"id-image-bytes"),
        upload_selfie=default_upload if upload == "default" else upload,
        clock=clock or (lambda: now),
        text_reader=FakeReader() if reader == "default" else reader,
        sleep=lambda seconds: None,  # no real waiting between finalize retries
    )
    return service, store, matcher, uploads


# --------------------------------------------------------------------------
# Profile-to-ID check (verification/identity.py)
# --------------------------------------------------------------------------


class IdentityMatching(unittest.TestCase):
    NAME, BORN = PROFILE["fullName"], PROFILE["birthday"]

    def check(self, lines, name=None, born=None, number=None):
        return check_identity(name or self.NAME, born or self.BORN, lines, number).result

    def test_matching_profile_and_id(self):
        self.assertEqual(self.check(ID_TEXT, number="1234567890123456"), Result.MATCH)
        # Case, spacing, accents and suffixes do not matter.
        self.assertEqual(self.check(ID_TEXT, name="  juan  MIGUEL santos dela cruz jr. "),
                         Result.MATCH)
        self.assertEqual(self.check([line.lower() for line in ID_TEXT],
                                    name="Juán Miguel Santos Dela Cruz"), Result.MATCH)

    def test_layouts_and_date_formats(self):
        for date_text in ("1990/01/15", "1990-01-15", "01/15/1990", "15 JAN 1990",
                          "Jan. 15, 1990", "JANUARY 15 1990"):
            lines = ["DELA CRUZ, JUAN MIGUEL SANTOS", f"Birth Date {date_text}",
                     "ADDRESS PUROK 1 SORSOGON CITY"]
            self.assertEqual(self.check(lines), Result.MATCH, date_text)

    def test_ocr_noise_is_tolerated(self):
        # Words split or merged, a comma read as a digit, one-letter slip.
        lines = ["j u an mig uel", "santos", "delacruz", "jan ua ry 155 1990",
                 "republic of the philippines"]
        self.assertEqual(self.check(lines), Result.MATCH)
        self.assertEqual(self.check(["JUAN MIGUEL SANTOS DELA CRUZ", "JANUARY 15, 1990",
                                     "REPUBLIC OF THE PHILIPPINES"],
                                    name="Juan Migual Santos Dela Cruz"), Result.MATCH)

    def test_middle_name_may_be_an_initial(self):
        lines = ["DELA CRUZ, JUAN MIGUEL S.", "1990/01/15", "REPUBLIC OF THE PHILIPPINES"]
        self.assertEqual(self.check(lines), Result.MATCH)

    def test_first_and_last_name_are_required(self):
        lines = ["DELA CRUZ, PEDRO MIGUEL SANTOS", "1990/01/15", "REPUBLIC OF THE PHILIPPINES"]
        self.assertEqual(self.check(lines), Result.NAME_MISMATCH)
        lines = ["REYES, JUAN MIGUEL SANTOS", "1990/01/15", "REPUBLIC OF THE PHILIPPINES"]
        self.assertEqual(self.check(lines), Result.NAME_MISMATCH)
        # A short first name must be a whole word, not part of another word.
        lines = ["DELA CRUZ, BANANA SANTOS", "1990/01/15", "REPUBLIC OF THE PHILIPPINES"]
        self.assertEqual(self.check(lines, name="Ana Santos Dela Cruz"), Result.NAME_MISMATCH)

    def test_another_persons_id(self):
        lines = ["REPUBLIC OF THE PHILIPPINES", "REYES, MARIA CLARA", "1995/03/02",
                 "9999-8888-7777-6666"]
        self.assertEqual(self.check(lines, number="1234567890123456"), Result.NAME_MISMATCH)

    def test_birthday_mismatch(self):
        self.assertEqual(self.check(ID_TEXT, born="1990-01-16"), Result.BIRTHDAY_MISMATCH)
        self.assertEqual(self.check(ID_TEXT, born="1991-01-15"), Result.BIRTHDAY_MISMATCH)

    def test_id_number_must_be_on_the_id(self):
        self.assertEqual(self.check(ID_TEXT, number="9999-8888-7777-6666"),
                         Result.ID_NUMBER_MISMATCH)
        # Separators ignored; OCR look-alikes (dash read as "s", O for 0) tolerated.
        self.assertTrue(id_number_on_id("N01-12-345678", "licenseno n0ls12s345678"))
        self.assertTrue(id_number_on_id("1234 5678", "id 1234s5678 x"))
        self.assertFalse(id_number_on_id("12", "12"))
        self.assertEqual(normalize_id_number(" n01-12 345678 "), "N0112345678")

    def test_missing_or_unreadable_is_never_a_match(self):
        self.assertEqual(self.check([]), Result.UNREADABLE)
        self.assertEqual(self.check(["x7 qq", "lorem"]), Result.UNREADABLE)
        self.assertEqual(check_identity("", self.BORN, ID_TEXT).result, Result.PROFILE_INCOMPLETE)
        self.assertEqual(check_identity("Juan", self.BORN, ID_TEXT).result,
                         Result.PROFILE_INCOMPLETE)
        for born in (None, "", "15/01/1990", "1990-02-31"):
            self.assertEqual(check_identity(self.NAME, born, ID_TEXT).result,
                             Result.PROFILE_INCOMPLETE, born)

    def test_record_has_no_ocr_text(self):
        record = check_identity(self.NAME, self.BORN, ID_TEXT, "1234567890123456").to_record()
        # Plus the address result and per-field issues (2026-11-29); still no ID text.
        self.assertEqual(record, {"result": "match", "passed": True, "nameMatched": True,
                                  "birthdayMatched": True, "idNumberMatched": True,
                                  "addressMatched": None,
                                  "issues": {"name": "ok", "birthday": "ok",
                                             "address": "not_checked", "idNumber": "ok"}})

    def test_registry_key_hides_the_number(self):
        key = id_registry_key("PhilSys  ID", "1234-5678")
        self.assertEqual(key, id_registry_key("philsys id", "12345678"))
        self.assertNotIn("12345678", key)
        self.assertNotEqual(key, id_registry_key("Passport", "12345678"))


NOW_UTC = NOW.astimezone(timezone.utc)
NO_NUMBER = [line for line in ID_TEXT if not line[0].isdigit()]  # ID number not read
WRONG_PERSON = ["REPUBLIC OF THE PHILIPPINES", "REYES, MARIA CLARA", "1995/03/02"]
ID_URL_2 = "https://res.cloudinary.com/dlk8chosr/image/upload/v1/ids/front-retaken.jpg"


def app_flow(service):
    """What the app does: /id-check, and only on id_matched the selfie."""
    checked = service.check_id(UID)
    if checked.code != Code.ID_MATCHED:
        return checked
    return service.verify(UID, SELFIE)


def resubmit_id(store, url=ID_URL_2):
    """The user withdraws the ID and uploads another: a new id_verifications
    document, so no identityCheck (clients cannot write it)."""
    submission = dict(store.submissions[UID])
    submission.pop("identityCheck", None)
    store.submissions[UID] = {**submission, "frontIdImageUrl": url}


class IdentityGate(unittest.TestCase):
    """The service never verifies a user whose ID does not match their profile."""

    def assert_not_verified(self, store):
        self.assertNotEqual(store.users[UID].get("faceVerified"), True)
        self.assertFalse(any(f.get("faceVerified") for f in store.saved))

    def test_matching_id_and_selfie_verifies_and_registers_the_id(self):
        service, store, matcher, _ = make(id_passed=False)
        outcome = app_flow(service)
        self.assertEqual((outcome.status, outcome.code), (200, Code.VERIFIED))
        self.assertIs(store.users[UID]["faceVerified"], True)
        self.assertEqual(store.identity_checks[-1]["result"], "match")
        self.assertEqual(list(store.registry.values()), [UID])

    @mock.patch("verification.service.CHECK_ID_BIRTHDAY", True)
    def test_another_persons_id_and_selfie_is_refused(self):
        # The reported bug: someone else's ID with that person's selfie.
        # The faces match each other, but the ID does not match the profile.
        lines = ["REPUBLIC OF THE PHILIPPINES", "REYES, MARIA CLARA", "MARCH 2, 1995",
                 "1234-5678-9012-3456"]
        service, store, matcher, uploads = make(matcher=FakeMatcher(score=0.95),
                                                reader=FakeReader(lines), id_passed=False)
        outcome = app_flow(service)
        self.assertEqual((outcome.status, outcome.code), (422, Code.ID_PROFILE_MISMATCH))
        # 2026-11-29: the message names each field that does not match.
        message = outcome.body()["message"]
        self.assertIn("The name on your ID doesn't match the name in your profile.", message)
        self.assertIn("The date of birth on your ID doesn't match your profile.", message)
        self.assertIn("This used one of your ID attempts.", message)
        self.assertEqual(outcome.body()["idIssues"], {"name": "mismatch", "birthday": "mismatch"})
        # Skipping the ID check does not help: /face needs a passed ID.
        self.assertEqual(service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)
        self.assertEqual(matcher.calls, 0)
        self.assertEqual(uploads, [])
        self.assertEqual(store.registry, {})
        self.assertEqual(store.identity_checks[-1]["result"], "name_mismatch")
        self.assert_not_verified(store)

    @mock.patch("verification.service.CHECK_ID_BIRTHDAY", True)
    def test_birthday_mismatch_is_refused(self):
        store = FakeStore(user={"birthday": "1990-01-16"}, submission={"frontIdImageUrl": ID_URL})
        service, store, _, _ = make(store=store, id_passed=False)
        self.assertEqual(app_flow(service).code, Code.ID_PROFILE_MISMATCH)
        self.assert_not_verified(store)

    def test_unreadable_id_is_not_approved(self):
        service, store, matcher, _ = make(reader=FakeReader(["blurry"]), id_passed=False)
        outcome = app_flow(service)
        self.assertEqual((outcome.status, outcome.code), (422, Code.ID_UNREADABLE))
        self.assertEqual(matcher.calls, 0)
        self.assert_not_verified(store)

    def test_no_reader_or_reader_failure_never_auto_verifies(self):
        for reader in (None, FakeReader(error=OcrError("models missing"))):
            service, store, matcher, _ = make(reader=reader, id_passed=False)
            outcome = app_flow(service)
            self.assertEqual((outcome.status, outcome.code),
                             (503, Code.IDENTITY_CHECK_UNAVAILABLE))
            self.assertEqual(matcher.calls, 0)
            self.assertTrue(nothing_counted(store.quota) and nothing_counted(store.id_lock))
            self.assert_not_verified(store)

    def test_selfie_not_matching_the_id_portrait_fails(self):
        service, store, _, _ = make(matcher=FakeMatcher(score=0.05), id_passed=False)
        self.assertEqual(app_flow(service).code, Code.NOT_MATCHED)
        self.assertEqual(store.registry, {})
        self.assert_not_verified(store)

    def test_id_registered_to_another_account_is_blocked(self):
        service, store, _, uploads = make(id_passed=False)
        store.registry[id_registry_key(ID_FIELDS["idType"], ID_FIELDS["idNumber"])] = "user-2"
        outcome = app_flow(service)
        self.assertEqual((outcome.status, outcome.code), (409, Code.DUPLICATE_ID))
        self.assertNotIn("user-2", str(outcome.body()))
        self.assertEqual(uploads, [])
        self.assertEqual(store.identity_checks[-1]["result"], "duplicate_id")
        self.assert_not_verified(store)

    def test_same_account_may_claim_its_own_id_again(self):
        service, store, _, _ = make(id_passed=False)
        store.registry[id_registry_key(ID_FIELDS["idType"], ID_FIELDS["idNumber"])] = UID
        self.assertEqual(app_flow(service).code, Code.VERIFIED)

    def test_resubmitted_correct_id_after_a_mismatch_verifies(self):
        reader = FakeReader(WRONG_PERSON)
        service, store, _, _ = make(reader=reader, id_passed=False)
        self.assertEqual(app_flow(service).code, Code.ID_PROFILE_MISMATCH)
        resubmit_id(store)
        reader.lines = ID_TEXT  # the user's own ID, submitted again
        self.assertEqual(app_flow(service).code, Code.VERIFIED)
        self.assertIs(store.users[UID]["faceVerified"], True)

    def test_incomplete_profile_or_missing_id_type_is_not_checked(self):
        service, store, matcher, _ = make(store=FakeStore(
            profile=False, submission={"frontIdImageUrl": ID_URL}), id_passed=False)
        self.assertEqual(app_flow(service).code, Code.PROFILE_INCOMPLETE)
        service, store, matcher, _ = make(store=FakeStore(
            submission={"frontIdImageUrl": ID_URL, "idType": ""}), id_passed=False)
        outcome = app_flow(service)
        self.assertEqual((outcome.status, outcome.code), (409, Code.ID_RESUBMIT_REQUIRED))
        self.assertEqual(matcher.calls, 0)
        self.assertEqual((store.quota, store.id_lock), ({}, {}))

    def test_id_mismatch_is_never_counted_toward_the_face_lock(self):
        service, store, matcher, _ = make(reader=FakeReader(WRONG_PERSON), id_passed=False)
        for _ in range(2):
            self.assertEqual(app_flow(service).code, Code.ID_PROFILE_MISMATCH)
        self.assertEqual(store.quota, {})
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 2)  # the ID counter only
        self.assertEqual(matcher.calls, 0)

    # The user no longer types the ID number; it is read from the photo.

    def no_typed_number(self, **submission):
        return FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": None, **submission})

    def test_id_number_is_read_from_the_photo(self):
        service, store, _, _ = make(store=self.no_typed_number(), id_passed=False)
        outcome = app_flow(service)
        self.assertEqual((outcome.status, outcome.code), (200, Code.VERIFIED))
        self.assertEqual(store.identity_checks[-1]["idNumber"], "1234567890123456")
        self.assertIs(store.identity_checks[-1]["idNumberRead"], True)
        # Registered under the number read from the photo.
        self.assertEqual(store.registry,
                         {id_registry_key(ID_FIELDS["idType"], "1234567890123456"): UID})

    def test_same_card_read_on_another_account_is_a_duplicate(self):
        service, store, _, _ = make(store=self.no_typed_number(), id_passed=False)
        store.registry[id_registry_key(ID_FIELDS["idType"], ID_FIELDS["idNumber"])] = "user-2"
        self.assertEqual(app_flow(service).code, Code.DUPLICATE_ID)
        self.assert_not_verified(store)

    def test_an_id_without_a_readable_number_still_verifies(self):
        # 2026-11-29 (user decision): the ID number is optional, since not
        # every ID shows a readable one. Name and date of birth (and the
        # address, where printed) must still match, and the face must match.
        service, store, matcher, uploads = make(store=self.no_typed_number(),
                                                reader=FakeReader(NO_NUMBER), id_passed=False)
        outcome = app_flow(service)
        self.assertEqual((outcome.status, outcome.code), (200, Code.VERIFIED))
        self.assertIs(store.users[UID]["faceVerified"], True)
        self.assertIs(store.identity_checks[-1]["idNumberRead"], False)
        self.assertNotIn("idNumber", store.identity_checks[-1])
        # Without a number the ID cannot be registered to the account.
        self.assertEqual(store.registry, {})
        self.assertTrue(nothing_counted(store.id_lock))

    @mock.patch("verification.service.CHECK_ID_BIRTHDAY", True)
    def test_an_unread_number_never_hides_a_mismatch(self):
        lines = [line for line in NO_NUMBER]
        store = FakeStore(user={"birthday": "1995-03-02"}, submission={"frontIdImageUrl": ID_URL,
                                                                        "idNumber": None})
        service, store, _, _ = make(store=store, reader=FakeReader(lines), id_passed=False)
        self.assertEqual(app_flow(service).code, Code.ID_PROFILE_MISMATCH)
        self.assert_not_verified(store)

    def test_older_typed_number_is_used_only_if_printed_on_the_id(self):
        # The reader cannot pick out the number (layout unknown), but the
        # number typed in an older app version is printed on the ID.
        lines = [*NO_NUMBER, "no 1234 5678 9012 34567"]
        store = FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": "1234-5678-9012-34567"})
        service, store, _, _ = make(store=store, reader=FakeReader(lines), id_passed=False)
        self.assertEqual(app_flow(service).code, Code.VERIFIED)
        # A typed number that is not on the ID is ignored: no number is
        # registered, and the ID still passes (the number is optional, 2026-11-29).
        store = FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": "9999-0000"})
        service, store, _, _ = make(store=store, reader=FakeReader(lines), id_passed=False)
        self.assertEqual(app_flow(service).code, Code.VERIFIED)
        self.assertEqual(store.registry, {})


# --------------------------------------------------------------------------
# Unreadable ID: automatic resubmission, no manual PRC fallback (check_id)
# --------------------------------------------------------------------------


class UnreadableIdResubmission(unittest.TestCase):
    """POST /api/verification/id-check runs ID verification before any selfie."""

    def setUp(self):
        self.reader = FakeReader(NO_NUMBER)
        store = FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": None})
        self.service, self.store, self.matcher, self.uploads = make(
            store=store, reader=self.reader, id_passed=False)

    def assert_untouched(self):
        """Nothing that only a passed face match may do has happened."""
        self.assertNotEqual(self.store.users[UID].get("faceVerified"), True)
        self.assertFalse(any(f.get("faceVerified") for f in self.store.saved))
        self.assertEqual(self.store.registry, {})  # ID number not registered
        self.assertEqual(self.store.quota, {})     # face lock not counted or reset
        self.assertEqual((self.matcher.calls, self.uploads), (0, []))

    def test_an_unread_id_number_does_not_block_the_id_check(self):
        # 2026-11-29: the number is optional.
        outcome = self.service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code), (200, Code.ID_MATCHED))
        body = outcome.body()
        self.assertIs(body["passed"], False)  # matching the ID is not verification
        self.assertEqual(body["attemptsRemaining"], 3)
        self.assertIs(self.store.identity_checks[-1]["idNumberRead"], False)
        self.assertEqual(self.store.attempts, [])  # no selfie, nothing logged
        self.assert_untouched()

    def test_unreadable_details_and_no_face_on_id_also_ask_for_a_retake(self):
        self.reader.lines = ["blurry"]
        outcome = self.service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code), (422, Code.ID_UNREADABLE))
        self.assertIs(outcome.body()["retakeId"], True)
        # No face on the ID photo is found only by the face step: counted on
        # neither counter.
        service, store, _, _ = make(matcher=FakeMatcher(error=NoFaceFound("id")))
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (422, Code.NO_FACE_IN_ID))
        self.assertIs(outcome.body()["retakeId"], True)
        self.assertNotIn("PRC", outcome.body()["message"])
        self.assertTrue(nothing_counted(store.quota) and nothing_counted(store.id_lock))

    def test_mismatch_is_not_a_retake(self):
        self.reader.lines = WRONG_PERSON
        outcome = self.service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_PROFILE_MISMATCH)
        self.assertIs(outcome.body()["retakeId"], False)  # a different ID is needed
        self.assert_untouched()

    def test_resubmitted_clear_id_matches_then_the_selfie_verifies(self):
        self.reader.lines = ["blurry"]
        self.assertEqual(self.service.check_id(UID).code, Code.ID_UNREADABLE)
        resubmit_id(self.store)
        self.reader.lines = ID_TEXT  # the user retook the photo; the number is readable
        outcome = self.service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code), (200, Code.ID_MATCHED))
        # Matching the ID is not verification.
        self.assertIs(outcome.passed, False)
        self.assertIs(outcome.body()["passed"], False)
        self.assertEqual(outcome.attempts_remaining, 3)
        self.assert_untouched()
        # The pass started a new ID cycle.
        self.assertEqual(self.store.id_lock[UID]["failedAttempts"], 0)
        # Only the face step verifies, using the backend's passed-ID record.
        calls_before = self.reader.calls
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.VERIFIED)
        self.assertEqual(self.reader.calls, calls_before)  # the ID is not read again
        self.assertIs(self.store.users[UID]["faceVerified"], True)

    def test_repeated_unreadable_submissions_use_no_attempts(self):
        # 2026-11-29 rule: an unreadable photo is a photo problem, not a wrong
        # ID, so it uses no ID attempt (and no face attempt) and never locks.
        self.reader.lines = ["blurry"]
        for _ in range(5):
            outcome = self.service.check_id(UID)
            self.assertEqual(outcome.code, Code.ID_UNREADABLE)
            self.assertEqual(outcome.body()["idAttemptsRemaining"], 3)
        self.assertTrue(nothing_counted(self.store.id_lock))
        self.assert_untouched()
        # The face step refuses without a passed ID, and counts nothing.
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)
        self.assertEqual(self.store.quota, {})

    def test_check_id_never_marks_a_matching_id_verified(self):
        service, store, matcher, uploads = make(id_passed=False)  # ID matches the profile
        for _ in range(3):
            self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        self.assertNotIn("faceVerified", store.users[UID])
        self.assertEqual((store.saved, store.registry, store.quota), ([], {}, {}))
        self.assertEqual((matcher.calls, uploads, store.attempts), (0, [], []))

    def test_a_passed_id_is_not_read_again(self):
        reader = FakeReader()
        service, store, _, _ = make(reader=reader, id_passed=False)
        first = service.check_id(UID)
        second = service.check_id(UID)
        self.assertEqual((first.code, second.code), (Code.ID_MATCHED, Code.ID_MATCHED))
        self.assertIs(second.body()["idAlreadyPassed"], True)
        self.assertEqual(reader.calls, 1)

    def test_already_verified_and_missing_id_are_answered_without_reading(self):
        service, store, _, _ = make(store=FakeStore(user={"faceVerified": True},
                                                    submission={"frontIdImageUrl": ID_URL}))
        outcome = service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code, outcome.passed),
                         (200, Code.ALREADY_VERIFIED, True))
        service, store, _, _ = make(store=FakeStore())
        self.assertEqual(service.check_id(UID).code, Code.ID_REQUIRED)


# --------------------------------------------------------------------------
# Separate ID and face locks
# --------------------------------------------------------------------------


class IdAndFaceLocks(unittest.TestCase):
    """ID verification and face verification each have their own counter,
    timestamps and 24-hour lock; neither ever changes the other."""

    def setUp(self):
        self.clock = NOW
        self.reader = FakeReader()
        self.matcher = FakeMatcher()
        self.store = FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": None})
        self.service = self.service_on_device()

    def service_on_device(self, reader=None, **kwargs):
        """A fresh service over the same store: an app restart, another
        device, or another backend worker. All state is in the store."""
        service, _, _, _ = make(store=self.store, matcher=self.matcher,
                                reader=reader or self.reader, clock=lambda: self.clock,
                                id_passed=False, **kwargs)
        return service

    def face_lock(self):
        return self.store.lock_state(UID, self.clock)

    def id_lock(self):
        return self.store.id_lock_state(UID, self.clock)

    def pass_id(self):
        self.reader.lines = ID_TEXT
        self.assertEqual(self.service.check_id(UID).code, Code.ID_MATCHED)

    def fail_face_three_times(self):
        self.matcher.score = 0.1
        results = [self.service.verify(UID, SELFIE) for _ in range(3)]
        self.assertEqual([r.code for r in results[:2]], [Code.NOT_MATCHED] * 2)
        self.assertEqual((results[2].status, results[2].code), (429, Code.ATTEMPT_LIMIT))
        self.matcher.score = 0.9
        return results

    def test_three_unsuccessful_id_checks_lock_only_id_verification(self):
        self.reader.lines = WRONG_PERSON
        first, second = self.service.check_id(UID), self.service.check_id(UID)
        self.assertEqual([first.body()["idAttemptsRemaining"],
                          second.body()["idAttemptsRemaining"]], [2, 1])
        self.reader.lines = WRONG_PERSON  # a mismatch counts too
        third = self.service.check_id(UID)
        self.assertEqual((third.status, third.code), (429, Code.ID_CHECK_LIMIT))
        body = third.body()
        until = (NOW + timedelta(hours=24)).isoformat()
        self.assertEqual((body["idLockedUntil"], body["nextAvailableAt"]), (until, until))
        self.assertEqual(body["lastIdResult"], Code.ID_PROFILE_MISMATCH)
        self.assertEqual((body["idAttemptsRemaining"], body["attemptsRemaining"]), (0, 3))
        self.assertNotEqual(body["code"], Code.ATTEMPT_LIMIT)
        self.assertNotIn("lockedUntil", body)
        self.assertIn("Nov 24, 2026 at 10:00 AM (Philippine time)", body["message"])
        self.assertIn("face verification attempts are not affected", body["message"])
        # While locked, nothing is read or counted.
        calls = self.reader.calls
        self.assertEqual(self.service.check_id(UID).code, Code.ID_CHECK_LIMIT)
        self.assertEqual(self.reader.calls, calls)
        self.assertEqual(self.id_lock(), (3, NOW + timedelta(hours=24)))
        # The face lock is untouched.
        self.assertEqual(self.face_lock(), (0, None))
        self.assertEqual(self.store.quota, {})

    def test_three_failed_face_attempts_lock_only_face_verification(self):
        self.pass_id()
        results = self.fail_face_three_times()
        self.assertEqual([r.attempts_remaining for r in results], [2, 1, 0])
        self.assertEqual(results[2].body()["lockedUntil"],
                         (NOW + timedelta(hours=24)).isoformat())
        self.assertEqual(self.face_lock(), (3, NOW + timedelta(hours=24)))
        # The ID counter is untouched, and the ID check is not locked.
        self.assertEqual(self.id_lock(), (0, None))
        outcome = self.service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code), (200, Code.ID_MATCHED))
        self.assertEqual(outcome.body()["faceLockedUntil"],
                         (NOW + timedelta(hours=24)).isoformat())
        self.assertEqual(outcome.attempts_remaining, 0)

    def test_id_lock_does_not_affect_a_passed_id_or_face_verification(self):
        self.pass_id()
        # An ID lock from an earlier cycle is still running.
        self.store.id_lock[UID] = {"failedAttempts": 3,
                                   "lockedUntil": NOW + timedelta(hours=12)}
        outcome = self.service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_MATCHED)
        self.assertIs(outcome.body()["idAlreadyPassed"], True)
        self.matcher.score = 0.1  # a face failure counts on the face counter only
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.NOT_MATCHED)
        self.assertEqual(self.face_lock()[0], 1)
        self.matcher.score = 0.9
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.VERIFIED)
        self.assertEqual(self.id_lock(), (3, NOW + timedelta(hours=12)))  # unchanged

    def test_face_lock_keeps_the_passed_id_and_retry_works_after_24_hours(self):
        self.pass_id()
        reads = self.reader.calls
        self.fail_face_three_times()
        self.assertIs(self.store.submissions[UID]["identityCheck"]["passed"], True)
        self.clock = NOW + timedelta(hours=23, minutes=59)
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ATTEMPT_LIMIT)
        # After the lock: straight to the selfie, no new ID upload or ID check.
        self.clock = NOW + timedelta(hours=24, seconds=1)
        outcome = self.service_on_device().verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (200, Code.VERIFIED))
        self.assertEqual(self.reader.calls, reads)
        self.assertEqual(self.face_lock(), (0, None))

    def test_technical_errors_use_no_attempts(self):
        # ID side: refusals before the OCR, download and reader failures.
        cases = [
            dict(fetch=lambda url: (_ for _ in ()).throw(StorageError("network down"))),
            dict(reader=FakeReader(error=OcrError("model crashed"))),
            dict(upload=None),
        ]
        for kwargs in cases:
            for _ in range(4):
                outcome = self.service_on_device(**kwargs).check_id(UID)
                self.assertNotEqual(outcome.code, Code.ID_CHECK_LIMIT, kwargs)
        no_reader, _, _, _ = make(store=self.store, reader=None, id_passed=False)
        for _ in range(4):
            self.assertEqual(no_reader.check_id(UID).code, Code.IDENTITY_CHECK_UNAVAILABLE)
        self.assertEqual(self.id_lock(), (0, None))
        # Face side: everything that is not an actual failed comparison.
        self.pass_id()
        self.matcher.error = MatcherError("model missing")
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.MATCHER_UNAVAILABLE)
        self.matcher.error = NoFaceFound("id")
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.NO_FACE_IN_ID)
        self.matcher.error = None
        failing_upload = lambda *a: (_ for _ in ()).throw(StorageError("down"))
        self.assertEqual(self.service_on_device(upload=failing_upload).verify(UID, SELFIE).code,
                         Code.UPLOAD_FAILED)
        self.assertEqual(self.service_on_device(
            fetch=lambda url: (_ for _ in ()).throw(StorageError("down"))).verify(UID, SELFIE).code,
            Code.ID_IMAGE_UNAVAILABLE)
        self.assertEqual(self.service.verify(UID, b"not an image").code, Code.INVALID_SELFIE)
        self.assertEqual(self.face_lock(), (0, None))
        self.assertEqual(self.id_lock(), (0, None))

    def test_id_check_required_counts_nothing(self):
        for _ in range(5):
            outcome = self.service.verify(UID, SELFIE)
            self.assertEqual((outcome.status, outcome.code), (409, Code.ID_CHECK_REQUIRED))
        self.assertEqual((self.face_lock(), self.id_lock()), ((0, None), (0, None)))
        self.assertEqual(self.matcher.calls, 0)

    def test_resubmitting_an_id_cannot_bypass_an_active_face_lock(self):
        self.pass_id()
        self.fail_face_three_times()
        locked = self.face_lock()
        resubmit_id(self.store)  # a different ID photo
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ATTEMPT_LIMIT)
        # The new ID can be checked (the face lock does not lock ID checks)...
        outcome = self.service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_MATCHED)
        self.assertIn("faceLockedUntil", outcome.body())
        # ...but the face lock is exactly as before.
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ATTEMPT_LIMIT)
        self.assertEqual(self.face_lock(), locked)
        self.assertEqual(self.matcher.calls, 3)

    def test_a_profile_edit_invalidates_the_passed_id(self):
        self.pass_id()
        self.store.users[UID]["fullName"] = "Juan Miguel Santos Dela Cruz Jr"
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)
        self.store.users[UID]["fullName"] = "Maria Clara Reyes"  # someone else's name
        self.assertEqual(self.service.check_id(UID).code, Code.ID_PROFILE_MISMATCH)
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)
        self.assertEqual(self.matcher.calls, 0)

    def test_counters_survive_restarts_and_other_devices(self):
        self.reader.lines = WRONG_PERSON
        self.service_on_device().check_id(UID)                      # phone, ID failure 1
        self.clock = NOW + timedelta(hours=1)
        self.service_on_device().check_id(UID)                      # app restarted, 2
        self.clock = NOW + timedelta(hours=2)
        third = self.service_on_device().check_id(UID)              # another device, 3
        self.assertEqual(third.code, Code.ID_CHECK_LIMIT)
        self.assertEqual(self.id_lock(), (3, NOW + timedelta(hours=26)))
        # The ID lock ends; a new cycle on yet another device.
        self.clock = NOW + timedelta(hours=26, seconds=1)
        self.reader.lines = ID_TEXT
        self.assertEqual(self.service_on_device().check_id(UID).code, Code.ID_MATCHED)
        # Face failures from two devices add up on the face counter only.
        self.matcher.score = 0.1
        self.service_on_device().verify(UID, SELFIE)
        self.service_on_device().verify(UID, SELFIE)
        self.assertEqual(self.face_lock()[0], 2)
        self.assertEqual(self.id_lock(), (0, None))

    def test_a_pass_or_an_expired_lock_starts_a_new_id_cycle(self):
        self.reader.lines = WRONG_PERSON
        self.service.check_id(UID)
        self.service.check_id(UID)
        self.assertEqual(self.id_lock()[0], 2)
        self.pass_id()                          # a pass resets the count
        self.assertEqual(self.id_lock(), (0, None))
        resubmit_id(self.store)                 # a new photo, needs its own check
        self.reader.lines = WRONG_PERSON
        outcome = self.service.check_id(UID)
        self.assertEqual(outcome.body()["idAttemptsRemaining"], 2)
        # An expired lock clears the count too.
        self.store.id_lock[UID] = {"failedAttempts": 3, "lockedUntil": NOW + timedelta(hours=1)}
        self.clock = NOW + timedelta(hours=1, seconds=1)
        self.assertEqual(self.service.check_id(UID).body()["idAttemptsRemaining"], 2)

    def test_parallel_unsuccessful_checks_never_exceed_the_limit(self):
        self.reader.lines = WRONG_PERSON
        barrier, results = threading.Barrier(10), []

        def worker():
            barrier.wait()
            results.append(self.service.check_id(UID).code)

        pool = [threading.Thread(target=worker) for _ in range(10)]
        for thread in pool:
            thread.start()
        for thread in pool:
            thread.join()
        failed, until = self.id_lock()
        self.assertEqual(failed, 3)  # never more, however many arrived together
        self.assertIsNotNone(until)
        self.assertIn(Code.ID_CHECK_LIMIT, results)
        self.assertEqual(self.store.quota, {})

    def test_id_lock_over_http_is_429_with_next_available_at(self):
        self.reader.lines = WRONG_PERSON
        client = client_for(self.service)
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            codes = [client.post("/api/verification/id-check",
                                 headers={"Authorization": "Bearer good"}) for _ in range(3)]
        self.assertEqual([r.status_code for r in codes], [422, 422, 429])
        body = codes[2].json()
        self.assertEqual(body["code"], "id_check_limit")
        self.assertEqual(datetime.fromisoformat(body["nextAvailableAt"]),
                         NOW + timedelta(hours=24))
        face_router.configure(None)

    def test_auth_failure_uses_no_attempt(self):
        client = client_for(self.service)
        client.post("/api/verification/id-check")
        with mock.patch("auth.auth.verify_id_token", side_effect=ValueError("bad")):
            client.post("/api/verification/id-check", headers={"Authorization": "Bearer x"})
        face_router.configure(None)
        self.assertEqual((self.id_lock(), self.store.id_lock), ((0, None), {}))

    def test_limit_settings_come_from_the_environment(self):
        with mock.patch.dict("os.environ", {"ID_CHECK_MAX_FAILED_ATTEMPTS": "4",
                                            "ID_CHECK_LOCKOUT_HOURS": "12"}):
            settings = FaceVerificationSettings.from_env()
        self.assertEqual((settings.id_max_failed_attempts, settings.id_lockout_hours), (4, 12))
        defaults = FaceVerificationSettings()
        self.assertEqual((defaults.id_max_failed_attempts, defaults.id_lockout_hours), (3, 24))
        self.assertEqual((defaults.max_failed_attempts, defaults.lockout_hours), (3, 24))


# --------------------------------------------------------------------------
# A usable face on the ID photo is part of the ID check
# --------------------------------------------------------------------------


class FaceOnIdPhoto(unittest.TestCase):
    def setUp(self):
        self.matcher = FakeMatcher(id_face_error=NoFaceFound("id"))
        self.service, self.store, _, _ = make(matcher=self.matcher, id_passed=False)

    def test_no_usable_face_on_the_id_is_an_unsuccessful_id_check(self):
        outcome = self.service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code), (422, Code.NO_FACE_IN_ID))
        body = outcome.body()
        self.assertIs(body["retakeId"], True)
        self.assertNotIn("PRC", body["message"])
        self.assertEqual((body["idAttemptsRemaining"], body["attemptsRemaining"]), (2, 3))
        check = self.store.submissions[UID]["identityCheck"]
        self.assertEqual((check["passed"], check["idFaceFound"]), (False, False))
        self.assertEqual(self.store.id_lock[UID]["failedAttempts"], 1)  # ID counter
        self.assertEqual(self.store.quota, {})                          # not the face one
        self.assertEqual((self.matcher.face_checks, self.matcher.calls), (1, 0))
        # So the selfie step never opens for this ID.
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)

    def test_three_ids_without_a_usable_face_lock_id_verification_only(self):
        codes = [self.service.check_id(UID).code for _ in range(3)]
        self.assertEqual(codes, [Code.NO_FACE_IN_ID, Code.NO_FACE_IN_ID, Code.ID_CHECK_LIMIT])
        self.assertEqual(self.store.id_lock_state(UID, NOW), (3, NOW + timedelta(hours=24)))
        self.assertEqual(self.store.lock_state(UID, NOW), (0, None))

    def test_a_retaken_id_with_a_face_passes_and_verifies(self):
        self.service.check_id(UID)
        resubmit_id(self.store)
        self.matcher.id_face_error = None
        outcome = self.service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_MATCHED)
        self.assertIs(self.store.submissions[UID]["identityCheck"]["idFaceFound"], True)
        self.assertEqual(self.store.id_lock[UID]["failedAttempts"], 0)  # new cycle
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.VERIFIED)

    def test_the_face_check_runs_only_on_an_id_that_otherwise_matches(self):
        service, store, matcher, _ = make(matcher=FakeMatcher(id_face_error=NoFaceFound("id")),
                                          reader=FakeReader(WRONG_PERSON), id_passed=False)
        self.assertEqual(service.check_id(UID).code, Code.ID_PROFILE_MISMATCH)
        self.assertEqual(matcher.face_checks, 0)
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 1)  # counted once, not twice

    def test_a_face_detector_error_is_not_counted(self):
        self.matcher.id_face_error = MatcherError("model missing")
        for _ in range(4):
            outcome = self.service.check_id(UID)
            self.assertEqual((outcome.status, outcome.code), (503, Code.MATCHER_UNAVAILABLE))
        self.assertTrue(nothing_counted(self.store.id_lock))
        self.assertIs(self.store.submissions[UID]["identityCheck"]["passed"], False)

    def test_a_passed_record_without_the_face_check_is_not_trusted(self):
        service, store, _, _ = make(id_passed=False)
        record = passed_id_record(store)
        del record["idFaceFound"]  # written before the face check existed
        store.trusted[UID] = record
        self.assertEqual(service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)  # re-checked in full
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)

    # Decision 1: the app's "Use This Photo" only skips its own local warning.
    # The upload is an ordinary ID upload; the backend checks it like any other.

    def test_a_photo_kept_with_use_this_photo_is_still_checked_and_counted(self):
        # The user overrode the device warning twice and uploaded both photos.
        for attempt in (1, 2):
            resubmit_id(self.store, f"{ID_URL_2}?kept={attempt}")
            outcome = self.service.check_id(UID)
            self.assertEqual((outcome.status, outcome.code), (422, Code.NO_FACE_IN_ID))
            self.assertEqual(self.matcher.face_checks, attempt)  # the backend's own check ran
            self.assertEqual(outcome.body()["idAttemptsRemaining"], 3 - attempt)
        # A third one locks ID verification (ID only), like any unsuccessful check.
        resubmit_id(self.store, f"{ID_URL_2}?kept=3")
        self.assertEqual(self.service.check_id(UID).code, Code.ID_CHECK_LIMIT)
        self.assertEqual(self.store.id_lock_state(UID, NOW), (3, NOW + timedelta(hours=24)))
        self.assertTrue(nothing_counted(self.store.quota))

    def test_a_photo_kept_with_use_this_photo_can_never_pass(self):
        for _ in range(2):
            self.assertNotEqual(self.service.check_id(UID).code, Code.ID_MATCHED)
            self.assertIsNot(self.store.submissions[UID]["identityCheck"]["passed"], True)
            # No passed-ID record, so the face step refuses and compares nothing.
            self.assertEqual(self.service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)
        self.assertEqual(self.matcher.calls, 0)
        self.assertNotEqual(self.store.users[UID].get("faceVerified"), True)

    def test_the_client_cannot_ask_the_backend_to_skip_its_face_check(self):
        # /id-check takes no body: whatever the app sends (e.g. "the device
        # found a face" or "user chose Use This Photo") changes nothing.
        client = client_for(self.service)
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            response = client.post("/api/verification/id-check",
                                   headers={"Authorization": "Bearer good"},
                                   json={"faceFoundOnDevice": True, "useThisPhoto": True,
                                         "skipFaceCheck": True})
        face_router.configure(None)
        self.assertEqual((response.status_code, response.json()["code"]),
                         (422, "no_face_in_id"))
        self.assertEqual(self.matcher.face_checks, 1)
        self.assertEqual(self.store.id_lock[UID]["failedAttempts"], 1)


# --------------------------------------------------------------------------
# Duplicate IDs never verify
# --------------------------------------------------------------------------

USER_2 = "user-2"


class DuplicateIdNeverVerifies(unittest.TestCase):
    def add_second_account(self, store):
        store.users[USER_2] = dict(PROFILE)
        store.submissions[USER_2] = {**ID_FIELDS, "frontIdImageUrl": ID_URL_2}
        store.trusted[USER_2] = passed_id_record(store, USER_2)

    def test_the_same_id_on_two_accounts_verifies_only_the_first(self):
        service, store, _, uploads = make()
        self.add_second_account(store)
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)
        for _ in range(3):  # retrying never helps
            outcome = service.verify(USER_2, SELFIE)
            self.assertEqual((outcome.status, outcome.code), (409, Code.DUPLICATE_ID))
            store.trusted[USER_2] = passed_id_record(store, USER_2)
        self.assertNotEqual(store.users[USER_2].get("faceVerified"), True)
        self.assertNotIn("selfieImageUrl", store.users[USER_2])
        self.assertEqual(list(store.registry.values()), [UID])
        self.assertEqual(len([u for u in uploads if u[1] == ""]), 1)  # one verified selfie
        # A duplicate is not a failed face attempt or an ID attempt.
        self.assertTrue(nothing_counted(store.quota, USER_2)
                        and nothing_counted(store.id_lock, USER_2))

    def test_a_duplicate_invalidates_the_passed_id_record(self):
        service, store, _, _ = make()
        store.registry[id_registry_key(ID_FIELDS["idType"], ID_FIELDS["idNumber"])] = USER_2
        self.assertEqual(service.verify(UID, SELFIE).code, Code.DUPLICATE_ID)
        self.assertIs(store.submissions[UID]["identityCheck"]["passed"], False)
        self.assertIs(store.trusted[UID]["passed"], False)
        self.assertEqual(service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)
        self.assertNotEqual(store.users[UID].get("faceVerified"), True)

    def test_a_failed_registration_never_verifies(self):
        service, store, _, uploads = make()
        store.claim_id_number = mock.Mock(side_effect=ValueError(
            "Failed to commit transaction in 5 attempts."))
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (503, Code.SERVER_BUSY))
        self.assertNotEqual(store.users[UID].get("faceVerified"), True)
        self.assertEqual(uploads, [])
        self.assertTrue(nothing_counted(store.quota))


# --------------------------------------------------------------------------
# 503: busy storage never uses an attempt
# --------------------------------------------------------------------------

CONFLICT = ValueError("Failed to commit transaction in 5 attempts.")


class ServerBusyIsNotCounted(unittest.TestCase):
    """Decision 2: the attempt counter is secured BEFORE the comparison / OCR.
    If it cannot be written, 503 server_busy and the work never runs."""

    def test_no_face_comparison_without_a_secured_face_attempt(self):
        matcher = FakeMatcher(score=0.1)
        service, store, _, uploads = make(matcher=matcher)
        store.reserve_face_attempt = mock.Mock(side_effect=CONFLICT)
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (503, Code.SERVER_BUSY))
        self.assertEqual(matcher.calls, 0)  # the matcher was never called
        self.assertEqual(uploads, [])
        body = outcome.body()
        self.assertIsNone(body["score"])
        self.assertEqual(body["attemptsRemaining"], 3)
        self.assertIn("did not count as an attempt", body["message"])
        self.assertTrue(nothing_counted(store.quota))
        self.assertIs(store.attempts[-1]["counted"], False)

    def test_no_id_ocr_without_a_secured_id_attempt(self):
        reader = FakeReader(NO_NUMBER)
        matcher = FakeMatcher()
        service, store, _, _ = make(reader=reader, matcher=matcher, id_passed=False,
                                    store=FakeStore(submission={"frontIdImageUrl": ID_URL,
                                                                "idNumber": None}))
        store.reserve_id_attempt = mock.Mock(side_effect=CONFLICT)
        outcome = service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code), (503, Code.SERVER_BUSY))
        self.assertEqual((reader.calls, matcher.face_checks, matcher.calls), (0, 0, 0))
        self.assertEqual(outcome.body()["idAttemptsRemaining"], 3)
        self.assertTrue(nothing_counted(store.id_lock))
        self.assertNotIn("identityCheck", store.submissions[UID])

    def test_the_attempt_is_secured_before_the_comparison_runs(self):
        order = []
        matcher = FakeMatcher(score=0.1)
        service, store, _, _ = make(matcher=matcher)
        real_reserve, real_compare = store.reserve_face_attempt, matcher.compare
        store.reserve_face_attempt = lambda *a: (order.append("reserve"), real_reserve(*a))[1]
        matcher.compare = lambda *a: (order.append("compare"), real_compare(*a))[1]
        self.assertEqual(service.verify(UID, SELFIE).code, Code.NOT_MATCHED)
        self.assertEqual(order, ["reserve", "compare"])
        self.assertEqual(store.quota[UID]["failedAttempts"], 1)

    def test_technical_failures_after_the_reservation_give_it_back(self):
        cases = {
            Code.MATCHER_UNAVAILABLE: dict(matcher=FakeMatcher(error=MatcherError("x"))),
            Code.NO_FACE_IN_ID: dict(matcher=FakeMatcher(error=NoFaceFound("id"))),
            Code.UPLOAD_FAILED: dict(upload=lambda data, name, sub="": (_ for _ in ()).throw(
                StorageError("down"))),
        }
        for code, kwargs in cases.items():
            service, store, _, _ = make(**kwargs)
            self.assertEqual(service.verify(UID, SELFIE).code, code, code)
            self.assertTrue(nothing_counted(store.quota), code)

    def test_a_failed_release_is_logged_and_still_answers(self):
        # Double fault (the request and every release try fail): the response
        # is still the technical error, and the pending reservation expires
        # (see PendingReservations for what happens next).
        service, store, _, _ = make(matcher=FakeMatcher(error=MatcherError("x")))
        store.finalize_face_attempt = mock.Mock(side_effect=CONFLICT)
        with self.assertLogs("verification.audit", level="ERROR"):
            outcome = service.verify(UID, SELFIE)
        self.assertEqual(outcome.code, Code.MATCHER_UNAVAILABLE)
        self.assertEqual(store.finalize_face_attempt.call_count, 3)

    def test_parallel_face_requests_never_compare_more_than_the_limit(self):
        matcher = FakeMatcher(score=0.1)
        service, store, _, _ = make(matcher=matcher)
        barrier, results = threading.Barrier(10), []

        def worker():
            barrier.wait()
            results.append(service.verify(UID, SELFIE).code)

        pool = [threading.Thread(target=worker) for _ in range(10)]
        for thread in pool:
            thread.start()
        for thread in pool:
            thread.join()
        self.assertEqual(matcher.calls, 3)  # never a 4th comparison
        self.assertEqual(store.quota[UID]["failedAttempts"], 3)
        # The 3 reserved requests compared (the 3rd locked); the others were
        # refused without comparing: 503 while 3 attempts were pending, or 429
        # once the lock was set.
        self.assertEqual(results.count(Code.NOT_MATCHED) + results.count(Code.ATTEMPT_LIMIT)
                         + results.count(Code.SERVER_BUSY), 10)
        self.assertGreaterEqual(results.count(Code.ATTEMPT_LIMIT), 1)

    def test_parallel_id_checks_never_read_more_than_the_limit(self):
        reader = FakeReader(WRONG_PERSON)
        service, store, _, _ = make(reader=reader, id_passed=False,
                                    store=FakeStore(submission={"frontIdImageUrl": ID_URL,
                                                                "idNumber": None}))
        barrier = threading.Barrier(10)

        def worker():
            barrier.wait()
            service.check_id(UID)

        pool = [threading.Thread(target=worker) for _ in range(10)]
        for thread in pool:
            thread.start()
        for thread in pool:
            thread.join()
        self.assertEqual(reader.calls, 3)  # never a 4th OCR
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 3)

    def test_any_other_storage_error_is_a_503_over_http_and_counts_nothing(self):
        cases = {
            "/api/verification/id-check": "id_lock_state",
            "/api/verification/face": "lock_state",
        }
        for path, method in cases.items():
            service, store, _, _ = make(id_passed=(path.endswith("face")))
            setattr(store, method, mock.Mock(side_effect=CONFLICT))
            client = client_for(service)
            with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
                if path.endswith("face"):
                    response = client.post(path, headers={"Authorization": "Bearer good"},
                                           files={"selfie": ("s.jpg", SELFIE, "image/jpeg")})
                else:
                    response = client.post(path, headers={"Authorization": "Bearer good"})
            face_router.configure(None)
            self.assertEqual(response.status_code, 503, path)
            body = response.json()
            self.assertEqual(body["code"], "server_busy", path)
            self.assertIn("did not count as an attempt", body["message"])
            self.assertEqual((store.quota, store.id_lock), ({}, {}), path)

    def test_a_pass_whose_result_cannot_be_saved_is_a_503_and_not_verified(self):
        service, store, _, _ = make()
        store.save_result = mock.Mock(side_effect=CONFLICT)
        client = client_for(service)
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            response = client.post("/api/verification/face",
                                   headers={"Authorization": "Bearer good"},
                                   files={"selfie": ("s.jpg", SELFIE, "image/jpeg")})
        face_router.configure(None)
        self.assertEqual((response.status_code, response.json()["code"]), (503, "server_busy"))
        self.assertNotEqual(store.users[UID].get("faceVerified"), True)
        self.assertTrue(nothing_counted(store.quota))
        # Retrying works: the same account may claim its own ID again.
        del store.save_result
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)


# --------------------------------------------------------------------------
# Pending reservations: requestId, expiry, retried finalize, audit file log
# --------------------------------------------------------------------------

EXPIRY = timedelta(minutes=5)


class PendingReservations(unittest.TestCase):
    def setUp(self):
        self.clock = NOW
        self.matcher = FakeMatcher(score=0.1)
        self.service, self.store, _, _ = make(matcher=self.matcher, clock=lambda: self.clock)

    def crashed_reservation(self, request_id, at, table=None, endpoint="face"):
        """A request that reserved an attempt and then died (never finalized)."""
        table = self.store.quota if table is None else table
        fields, result = plan_reserve(table.get(UID, {}), at, 3, EXPIRY, request_id, endpoint)
        table[UID] = {**table.get(UID, {}), **fields}
        self.assertEqual(result.status, "reserved")

    def test_a_reservation_is_pending_then_settled_by_its_request_id(self):
        service, store, _, _ = make(matcher=FakeMatcher(score=0.1),
                                    clock=lambda: self.clock)
        service._new_request_id = lambda: "req-1"
        seen = {}
        real = store.finalize_face_attempt

        def spy(*args):
            seen["before"] = dict(store.quota[UID]["reservations"]["req-1"])
            return real(*args)

        store.finalize_face_attempt = spy
        self.assertEqual(service.verify(UID, SELFIE).code, Code.NOT_MATCHED)
        self.assertEqual(seen["before"]["status"], "pending")
        self.assertEqual(seen["before"]["endpoint"], "face")
        self.assertEqual(store.quota[UID]["reservations"]["req-1"]["status"], "counted")
        self.assertEqual(store.quota[UID]["failedAttempts"], 1)

    def test_an_expired_pending_reservation_is_not_counted(self):
        self.crashed_reservation("dead-1", NOW)
        self.crashed_reservation("dead-2", NOW)
        self.clock = NOW + EXPIRY + timedelta(seconds=1)
        with self.assertLogs("verification.audit", level="WARNING") as logs:
            outcome = self.service.verify(UID, SELFIE)
        self.assertEqual(outcome.code, Code.NOT_MATCHED)
        self.assertEqual(outcome.attempts_remaining, 2)  # only this failure counted
        self.assertEqual(self.store.quota[UID]["failedAttempts"], 1)
        self.assertNotIn("dead-1", self.store.quota[UID]["reservations"])
        self.assertEqual(sum("event=reservation_expired" in line for line in logs.output), 2)

    def test_a_fresh_pending_reservation_still_counts(self):
        for name in ("r1", "r2", "r3"):  # three requests in flight right now
            self.crashed_reservation(name, NOW)
        self.clock = NOW + timedelta(minutes=1)
        outcome = self.service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (503, Code.SERVER_BUSY))
        self.assertEqual(self.matcher.calls, 0)  # bounded: no 4th comparison
        self.assertTrue(nothing_counted(self.store.quota))
        # Once they expire, the user can go on.
        self.clock = NOW + EXPIRY + timedelta(seconds=1)
        self.assertEqual(self.service.verify(UID, SELFIE).code, Code.NOT_MATCHED)
        self.assertEqual(self.matcher.calls, 1)

    def test_id_check_pending_reservations_expire_too(self):
        for name in ("r1", "r2", "r3"):
            self.crashed_reservation(name, NOW, table=self.store.id_lock, endpoint="id-check")
        reader = FakeReader(NO_NUMBER)
        service, store, _, _ = make(store=self.store, reader=reader, id_passed=False,
                                    clock=lambda: self.clock)
        self.store.trusted.pop(UID, None)  # no passed ID yet (the trusted record)
        self.store.submissions[UID]["idNumber"] = None
        self.clock = NOW + timedelta(minutes=1)
        self.assertEqual(service.check_id(UID).code, Code.SERVER_BUSY)
        self.assertEqual(reader.calls, 0)
        self.clock = NOW + EXPIRY + timedelta(seconds=1)
        reader.lines = WRONG_PERSON  # a real mismatch, which counts
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_PROFILE_MISMATCH)
        self.assertEqual(outcome.body()["idAttemptsRemaining"], 2)

    def test_a_release_that_fails_once_then_succeeds_leaves_the_count_right(self):
        sleeps = []
        service, store, _, _ = make(matcher=FakeMatcher(error=MatcherError("x")))
        service._sleep = sleeps.append
        real, calls = store.finalize_face_attempt, []

        def flaky(*args):
            calls.append(args)
            if len(calls) == 1:
                raise CONFLICT
            return real(*args)

        store.finalize_face_attempt = flaky
        with self.assertLogs("verification.audit", level="WARNING") as logs:
            self.assertEqual(service.verify(UID, SELFIE).code, Code.MATCHER_UNAVAILABLE)
        self.assertEqual((len(calls), sleeps), (2, [0.2]))
        self.assertTrue(nothing_counted(store.quota))
        statuses = {v["status"] for v in store.quota[UID]["reservations"].values()}
        self.assertEqual(statuses, {"released"})
        self.assertTrue(any("event=release_retry" in line for line in logs.output))

    def test_a_release_that_fails_every_retry_expires_and_is_logged(self):
        sleeps = []
        service, store, _, _ = make(matcher=FakeMatcher(error=MatcherError("x")),
                                    clock=lambda: self.clock)
        service._sleep = sleeps.append
        real = store.finalize_face_attempt
        store.finalize_face_attempt = mock.Mock(side_effect=CONFLICT)
        with self.assertLogs("verification.audit", level="WARNING") as logs:
            self.assertEqual(service.verify(UID, SELFIE).code, Code.MATCHER_UNAVAILABLE)
        self.assertEqual(store.finalize_face_attempt.call_count, 3)
        self.assertEqual(sleeps, [0.2, 0.5])
        failed = [line for line in logs.output if "event=release_failed" in line]
        self.assertEqual(len(failed), 1)
        self.assertIn(f"uid={UID}", failed[0])
        self.assertIn("outcome=matcher_unavailable", failed[0])
        # The reservation is still pending, then expires: never counted.
        pending = [v for v in store.quota[UID]["reservations"].values()
                   if v["status"] == "pending"]
        self.assertEqual(len(pending), 1)
        store.finalize_face_attempt = real
        service._matcher = FakeMatcher(score=0.1)
        self.clock = NOW + EXPIRY + timedelta(seconds=1)
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.code, outcome.attempts_remaining), (Code.NOT_MATCHED, 2))

    def test_counter_documents_without_the_new_fields_still_work(self):
        # Written before reservations existed: no "reservations" map.
        self.store.quota[UID] = {"userId": UID, "failedAttempts": 2, "lockedUntil": None}
        outcome = self.service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (429, Code.ATTEMPT_LIMIT))
        self.assertEqual(self.store.quota[UID]["failedAttempts"], 3)
        locked_old = {"userId": UID, "failedAttempts": 3,
                      "lockedUntil": NOW + timedelta(hours=1)}
        service, store, _, _ = make(id_passed=False)
        store.id_lock[UID] = dict(locked_old)
        self.assertEqual(service.check_id(UID).code, Code.ID_CHECK_LIMIT)
        store.id_lock[UID] = {"userId": UID, "failedAttempts": 1, "lockedUntil": None}
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 0)

    def test_the_expiry_window_comes_from_the_environment(self):
        with mock.patch.dict("os.environ", {"ATTEMPT_RESERVATION_EXPIRY_MINUTES": "9"}):
            self.assertEqual(FaceVerificationSettings.from_env().reservation_expiry_minutes, 9)
        self.assertEqual(FaceVerificationSettings().reservation_expiry_minutes, 5)


class AuditFileLog(unittest.TestCase):
    """logs/verification.log: counter events only, never personal data."""

    def setUp(self):
        import tempfile
        self.folder = tempfile.mkdtemp()
        self.path = os.path.join(self.folder, "logs", "verification.log")  # folder is created
        self.handler = configure_file_logging(self.path)

    def tearDown(self):
        audit_log.removeHandler(self.handler)
        self.handler.close()

    def read(self):
        self.handler.flush()
        with open(self.path, encoding="utf-8") as file:
            return file.read()

    def test_a_failed_release_is_written_without_personal_data(self):
        service, store, _, _ = make(matcher=FakeMatcher(error=MatcherError("x")))
        store.finalize_face_attempt = mock.Mock(side_effect=CONFLICT)
        service.verify(UID, SELFIE)
        # And a normal ID check and face pass, to cover the other events.
        good, good_store, _, _ = make(id_passed=False)
        app_flow(good)
        text = self.read()
        failed = [line for line in text.splitlines() if "event=release_failed" in line]
        self.assertEqual(len(failed), 1)
        self.assertIn(f"uid={UID}", failed[0])
        self.assertIn("outcome=matcher_unavailable", failed[0])
        self.assertIn("endpoint=face", failed[0])
        self.assertRegex(failed[0], r"requestId=[0-9a-f]{32}")
        self.assertRegex(failed[0], r"counter=\d")
        for event in ("event=reserved", "event=reservation_reset", "endpoint=id-check"):
            self.assertIn(event, text)
        # Nothing from the fixture's person, ID or images, and no scores.
        for secret in ("Juan", "Miguel", "Santos", "Dela Cruz", "DELA CRUZ", "1990", "01-15",
                       "1234-5678-9012-3456", "1234567890123456", ID_URL, "cloudinary",
                       "score", "0.9", "PhilSys", "Bearer"):
            self.assertNotIn(secret, text, secret)
        self.assertEqual(set(line.split(" ", 3)[2] for line in text.splitlines()) - {"INFO",
                         "WARNING", "ERROR"}, set())

    def test_only_the_allowed_fields_appear(self):
        service, store, _, _ = make(matcher=FakeMatcher(score=0.1))
        service.verify(UID, SELFIE)
        for line in self.read().splitlines():
            fields = [part.split("=", 1)[0] for part in line.split(" ")[3:]]
            self.assertEqual(fields, ["event", "uid", "endpoint", "outcome", "counter",
                                      "requestId"], line)

    def test_values_cannot_forge_extra_fields(self):
        from verification.audit import audit
        audit("x", uid="u1 name=Juan\nevent=fake", endpoint="face", outcome="o",
              counter=1, request_id="r")
        text = self.read()
        self.assertNotIn(" name=", text)
        self.assertEqual(len(text.strip().splitlines()), 1)


# --------------------------------------------------------------------------
# Unreadable is not counted; a second read on an enhanced copy (2026-11-29)
# --------------------------------------------------------------------------

NAME_ONLY = ["REPUBLIC OF THE PHILIPPINES", "DRIVER'S LICENSE",
             "DELA CRUZ, JUAN MIGUEL SANTOS"]


class SequenceReader(FakeReader):
    """Answers the first read, then the second read (the enhanced copy)."""

    def __init__(self, *answers):
        super().__init__()
        self.answers = list(answers)

    def read(self, image):
        self.calls += 1
        return self.answers[min(self.calls, len(self.answers)) - 1]


@mock.patch("verification.service.CHECK_ID_BIRTHDAY", True)
class UnreadableIsNotCounted(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": None})

    def service(self, reader, fetch=None):
        service, _, matcher, _ = make(store=self.store, reader=reader, id_passed=False,
                                      fetch=fetch)
        return service, matcher

    def test_an_unread_date_of_birth_says_so_and_uses_no_attempt(self):
        service, matcher = self.service(FakeReader(NAME_ONLY))  # undecodable photo: one read
        for _ in range(4):
            outcome = service.check_id(UID)
            self.assertEqual((outcome.status, outcome.code), (422, Code.BIRTHDAY_UNREADABLE))
            body = outcome.body()
            self.assertIs(body["retakeId"], True)
            self.assertEqual(body["idAttemptsRemaining"], 3)
            self.assertIn("couldn't read the date of birth", body["message"])
            self.assertIn("did not use any of your ID or face verification attempts",
                          body["message"])
            self.assertNotIn("does not match", body["message"])
        self.assertTrue(nothing_counted(self.store.id_lock))
        self.assertEqual(self.store.submissions[UID]["identityCheck"]["result"],
                         "birthday_unreadable")
        self.assertEqual(matcher.calls, 0)

    def test_a_different_date_of_birth_is_still_a_counted_mismatch(self):
        service, _ = self.service(FakeReader([*NAME_ONLY, "Date of Birth 1995/03/02"]))
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_PROFILE_MISMATCH)
        self.assertEqual(outcome.body()["idAttemptsRemaining"], 2)
        self.assertEqual(self.store.id_lock[UID]["failedAttempts"], 1)

    def test_the_second_read_on_an_enhanced_copy_can_pass_the_id(self):
        # As on the phone: the first read gets only the name; the brightened,
        # enlarged copy also gets the date of birth and the ID number.
        reader = SequenceReader(NAME_ONLY, ID_TEXT)
        service, _ = self.service(reader, fetch=lambda url: jpeg(320, 200))
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_MATCHED)
        self.assertEqual(reader.calls, 2)
        self.assertTrue(nothing_counted(self.store.id_lock))
        check = self.store.submissions[UID]["identityCheck"]
        self.assertEqual((check["result"], check["passed"]), ("match", True))

    def test_no_second_read_when_the_first_one_settles_it(self):
        for lines in (ID_TEXT, WRONG_PERSON):  # a pass, a real name mismatch
            reader = SequenceReader(lines, ID_TEXT)
            store = FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": None})
            service, _, _, _ = make(store=store, reader=reader, id_passed=False,
                                    fetch=lambda url: jpeg(320, 200))
            service.check_id(UID)
            self.assertEqual(reader.calls, 1, lines[1])

    def test_a_failing_second_read_keeps_the_first_result(self):
        class FlakyReader(FakeReader):
            def read(self, image):
                self.calls += 1
                if self.calls > 1:
                    raise OcrError("second read crashed")
                return NAME_ONLY

        reader = FlakyReader()
        service, _ = self.service(reader, fetch=lambda url: jpeg(320, 200))
        self.assertEqual(service.check_id(UID).code, Code.BIRTHDAY_UNREADABLE)
        self.assertEqual(reader.calls, 2)
        self.assertTrue(nothing_counted(self.store.id_lock))

    def test_enhance_for_ocr_brightens_and_enlarges(self):
        from verification.ocr import enhance_for_ocr
        self.assertIsNone(enhance_for_ocr(b"not an image"))
        out = cv2.imdecode(np.frombuffer(enhance_for_ocr(jpeg(320, 200)), np.uint8),
                           cv2.IMREAD_COLOR)
        self.assertEqual(out.shape[:2], (400, 640))
        self.assertGreater(out.mean(), 128)  # the test image is mid-grey (128)

    def test_no_face_on_the_id_still_counts(self):
        matcher = FakeMatcher(id_face_error=NoFaceFound("id"))
        service, _, _, _ = make(store=self.store, matcher=matcher, id_passed=False)
        self.store.submissions[UID]["idNumber"] = ID_FIELDS["idNumber"]
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.NO_FACE_IN_ID)
        self.assertEqual(self.store.id_lock[UID]["failedAttempts"], 1)


# --------------------------------------------------------------------------
# Address and per-field messages (2026-11-29)
# --------------------------------------------------------------------------

HOME = {"municipality": "Sorsogon City", "province": "Sorsogon", "barangay": "Bibincahan"}
LICENSE = {"idType": "Driver's License", "idNumber": None}
LICENSE_TEXT = ["REPUBLIC OF THE PHILIPPINES", "DELA CRUZ, JUAN MIGUEL SANTOS",
                "Date of Birth 1990/01/15", "PUROK 3 BRGY BIBINCAHAN SORSOGON CITY SORSOGON",
                "D01-23-456789"]


class AddressIsNotChecked(unittest.TestCase):
    """2026-11-29 (user decision): the address on the ID is ignored (and
    since 2026-11-30 the date of birth too: only the name is compared)."""

    def test_another_address_or_none_still_passes(self):
        for lines in ([*LICENSE_TEXT[:3], "BRGY SAN ISIDRO, LEGAZPI CITY, ALBAY"],
                      LICENSE_TEXT[:3], [*LICENSE_TEXT[:3], "PUROK MAHARLIKA"]):
            store = FakeStore(user=HOME, submission={"frontIdImageUrl": ID_URL, **LICENSE})
            service, store, _, _ = make(store=store, reader=FakeReader(lines), id_passed=False)
            self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED, lines)
            self.assertEqual(store.submissions[UID]["identityCheck"]["issues"]["address"],
                             "not_checked")

    def test_editing_the_address_keeps_the_passed_id(self):
        store = FakeStore(user=dict(HOME), submission={"frontIdImageUrl": ID_URL, **LICENSE})
        service, store, _, _ = make(store=store, reader=FakeReader(LICENSE_TEXT), id_passed=False)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        store.users[UID]["municipality"] = "Legazpi City"
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)


class BirthdayIsNotChecked(unittest.TestCase):
    """2026-11-30 (user decision, Official Workflow §1.2 #3): only the name
    on the ID is compared with the Complete Profile; the date of birth is
    neither read for the check nor required."""

    def test_an_id_without_a_readable_date_of_birth_passes(self):
        service, store, _, _ = make(reader=FakeReader(NAME_ONLY), id_passed=False)
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_MATCHED)
        self.assertEqual(store.submissions[UID]["identityCheck"]["issues"]["birthday"],
                         "not_checked")
        self.assertTrue(nothing_counted(store.id_lock))

    def test_a_different_date_of_birth_still_passes(self):
        lines = [*NAME_ONLY, "Date of Birth 1995/03/02"]
        service, store, _, _ = make(reader=FakeReader(lines), id_passed=False)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)

    def test_another_persons_name_is_still_refused_and_counted(self):
        service, store, _, _ = make(reader=FakeReader(WRONG_PERSON), id_passed=False)
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_PROFILE_MISMATCH)
        self.assertEqual(outcome.body()["idIssues"], {"name": "mismatch"})
        message = outcome.body()["message"]
        self.assertIn("The name on your ID doesn't match the name in your profile.", message)
        self.assertNotIn("date of birth", message)
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 1)

    def test_a_profile_without_a_birthday_can_check_its_id(self):
        store = FakeStore(user={"birthday": None}, submission={"frontIdImageUrl": ID_URL})
        service, store, _, _ = make(store=store, reader=FakeReader(ID_TEXT), id_passed=False)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)

    def test_editing_the_birthday_keeps_the_passed_id(self):
        service, store, _, _ = make(reader=FakeReader(ID_TEXT), id_passed=False)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        store.users[UID]["birthday"] = "1991-02-02"
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)

    def test_editing_the_name_still_requires_a_new_id_check(self):
        service, store, _, _ = make(reader=FakeReader(ID_TEXT), id_passed=False)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        store.users[UID]["fullName"] = "Pedro Santos Reyes"
        self.assertEqual(service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)


@mock.patch("verification.service.CHECK_ID_ADDRESS", True)
@mock.patch("verification.service.CHECK_ID_BIRTHDAY", True)
class AddressAndFieldMessages(unittest.TestCase):
    """The address comparison, when switched on (CHECK_ID_ADDRESS)."""

    def make_service(self, lines, id_type="Driver's License", user=HOME):
        store = FakeStore(user=user, submission={"frontIdImageUrl": ID_URL, **LICENSE,
                                                  "idType": id_type})
        service, store, _, _ = make(store=store, reader=FakeReader(lines), id_passed=False)
        return service, store

    def replace(self, old, new):
        return [new if line == old else line for line in LICENSE_TEXT]

    def test_a_matching_address_passes(self):
        service, store = self.make_service(LICENSE_TEXT)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        check = store.submissions[UID]["identityCheck"]
        self.assertIs(check["addressMatched"], True)
        self.assertEqual(check["issues"]["address"], "ok")

    def test_a_different_address_says_so_and_counts(self):
        lines = self.replace("PUROK 3 BRGY BIBINCAHAN SORSOGON CITY SORSOGON",
                             "BRGY SAN ISIDRO, LEGAZPI CITY, ALBAY")
        service, store = self.make_service(lines)
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_PROFILE_MISMATCH)
        body = outcome.body()
        self.assertEqual(body["message"],
                         "The address on your ID (city or municipality and province) doesn't "
                         "match the address in your profile. Submit your own government-issued "
                         "ID, or correct your profile if it is out of date. This used one of "
                         "your ID attempts.")
        self.assertEqual(body["idIssues"], {"address": "mismatch"})
        self.assertEqual(body["idAttemptsRemaining"], 2)
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 1)

    def test_an_unreadable_address_says_so_and_does_not_count(self):
        lines = [line for line in LICENSE_TEXT if "PUROK" not in line]
        service, store = self.make_service(lines)
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ADDRESS_UNREADABLE)
        self.assertTrue(outcome.body()["message"].startswith(
            "We couldn't read the address on your ID."))
        self.assertIn("did not use any of your ID or face verification attempts",
                      outcome.body()["message"])
        self.assertIs(outcome.body()["retakeId"], True)
        self.assertEqual(outcome.body()["idAttemptsRemaining"], 3)
        self.assertTrue(nothing_counted(store.id_lock))

    def test_an_unreadable_name_does_not_count(self):
        lines = self.replace("DELA CRUZ, JUAN MIGUEL SANTOS", "LAST NAME FIRST NAME")
        service, store = self.make_service(lines)
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.NAME_UNREADABLE)
        self.assertTrue(outcome.body()["message"].startswith("We couldn't read the name on your ID."))
        self.assertTrue(nothing_counted(store.id_lock))

    def test_several_unreadable_fields_are_all_listed_and_not_counted(self):
        lines = ["REPUBLIC OF THE PHILIPPINES", "LAST NAME FIRST NAME", "DRIVER'S LICENSE"]
        service, store = self.make_service(lines)
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_UNREADABLE)
        message = outcome.body()["message"]
        for sentence in ("We couldn't read the name on your ID.",
                         "We couldn't read the date of birth on your ID.",
                         "We couldn't read the address on your ID."):
            self.assertIn(sentence, message)
        self.assertEqual(outcome.body()["idIssues"],
                         {"name": "unreadable", "birthday": "unreadable", "address": "unreadable"})
        self.assertTrue(nothing_counted(store.id_lock))

    def test_a_mismatch_with_unreadable_fields_lists_both_and_counts(self):
        lines = ["REPUBLIC OF THE PHILIPPINES", "DELA CRUZ, JUAN MIGUEL SANTOS",
                 "BRGY SAN ISIDRO, LEGAZPI CITY, ALBAY"]  # no date read; other town
        service, store = self.make_service(lines)
        outcome = service.check_id(UID)
        message = outcome.body()["message"]
        self.assertIn("We couldn't read the date of birth on your ID.", message)
        self.assertIn("The address on your ID (city or municipality and province) doesn't match",
                      message)
        self.assertIn("This used one of your ID attempts.", message)
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 1)

    def test_ids_without_an_address_skip_the_address_check(self):
        # A PRC ID prints no address (and its number is a 7-digit Registration No.).
        lines = ["PROFESSIONAL REGULATION COMMISSION", "DELA CRUZ, JUAN MIGUEL SANTOS",
                 "Date of Birth 1990/01/15", "Registration No. 0123456"]
        service, store = self.make_service(lines, id_type="PRC ID")
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        self.assertEqual(store.submissions[UID]["identityCheck"]["issues"]["address"],
                         "not_checked")

    def test_editing_the_address_needs_a_new_id_check(self):
        service, store = self.make_service(LICENSE_TEXT)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        store.users[UID]["municipality"] = "Legazpi City"
        self.assertEqual(service.verify(UID, SELFIE).code, Code.ID_CHECK_REQUIRED)

    def test_messages_never_mention_prc_or_internal_codes(self):
        for issues in ({"name": "mismatch"}, {"birthday": "unreadable"},
                       {"address": "mismatch", "name": "unreadable"}):
            message = id_issue_message(issues)
            for banned in ("PRC", "_", "mismatch", "unreadable", "Firestore"):
                self.assertNotIn(banned, message, (issues, banned))


class TrustedPassedIdRecord(unittest.TestCase):
    """The face step trusts only id_check_results/{uid} (backend-only). The
    id_verifications/{uid}.identityCheck display copy can be forged by a
    client under the deployed rules, so it is never trusted (2026-11-29)."""

    def forged_display_copy(self, store):
        """What a modified app could create: a perfect-looking passed record
        on its own ID document, matching every binding."""
        store.submissions[UID]["identityCheck"] = passed_id_record(store)

    def assert_refused_without_comparing(self, service, store, matcher):
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (409, Code.ID_CHECK_REQUIRED))
        self.assertEqual(matcher.calls, 0)
        self.assertNotEqual(store.users[UID].get("faceVerified"), True)
        self.assertTrue(nothing_counted(store.quota))

    def test_a_forged_display_copy_is_ignored_by_the_face_step(self):
        service, store, matcher, _ = make(id_passed=False)
        self.forged_display_copy(store)
        self.assert_refused_without_comparing(service, store, matcher)

    def test_a_forged_display_copy_does_not_skip_the_id_check(self):
        # The ID is read in full: a forged pass on an ID whose name differs
        # from the profile is still refused.
        store = FakeStore(user={"fullName": "Maria Clara Reyes"},
                          submission={"frontIdImageUrl": ID_URL})
        service, store, matcher, _ = make(store=store, id_passed=False)
        self.forged_display_copy(store)
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.ID_PROFILE_MISMATCH)
        self.assertGreater(service._reader.calls, 0)
        self.assert_refused_without_comparing(service, store, matcher)

    def test_a_forged_display_copy_with_any_photo_never_verifies(self):
        # E.g. a selfie uploaded as the "ID": nothing on it reads as an ID.
        service, store, matcher, _ = make(reader=FakeReader(["blurry"]), id_passed=False)
        self.forged_display_copy(store)
        self.assertEqual(service.check_id(UID).code, Code.ID_UNREADABLE)
        self.assert_refused_without_comparing(service, store, matcher)

    def test_the_display_copy_does_not_override_the_trusted_record(self):
        service, store, _, _ = make()  # trusted pass on file
        store.submissions[UID]["identityCheck"] = {"passed": False, "result": "name_mismatch"}
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)

    def test_the_record_is_bound_to_the_uid(self):
        service, store, matcher, _ = make(id_passed=False)
        store.trusted[UID] = {**passed_id_record(store), "userId": "someone-else"}
        self.assert_refused_without_comparing(service, store, matcher)

    def test_the_record_is_bound_to_the_id_photo(self):
        service, store, matcher, _ = make()
        resubmit_id(store)  # a new ID photo, the old record stays behind
        self.assert_refused_without_comparing(service, store, matcher)

    def test_the_record_is_bound_to_the_id_type(self):
        service, store, matcher, _ = make()
        store.submissions[UID]["idType"] = "Driver's License"
        self.assert_refused_without_comparing(service, store, matcher)

    @mock.patch("verification.service.CHECK_ID_BIRTHDAY", True)
    def test_the_record_is_bound_to_the_name_and_date_of_birth(self):
        for field, value in (("fullName", "Juan Miguel Santos Reyes"), ("birthday", "1990-01-16")):
            service, store, matcher, _ = make()
            store.users[UID][field] = value
            self.assert_refused_without_comparing(service, store, matcher)

    def test_check_id_writes_the_bound_trusted_record(self):
        service, store, _, _ = make(id_passed=False)
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        record = store.trusted[UID]
        self.assertEqual({k: record[k] for k in ("userId", "passed", "result", "idImageUrl",
                                                "idType", "profileKey", "idFaceFound")},
                         {"userId": UID, "passed": True, "result": "match",
                          "idImageUrl": ID_URL, "idType": ID_FIELDS["idType"],
                          "profileKey": user_profile_key(PROFILE),
                          "idFaceFound": True})
        # The display copy is still written for the app and the admin portal.
        self.assertIs(store.submissions[UID]["identityCheck"]["passed"], True)
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)

    def test_a_failed_check_leaves_no_passing_trusted_record(self):
        service, store, _, _ = make(reader=FakeReader(["blurry"]), id_passed=False)
        service.check_id(UID)
        self.assertIs(store.trusted[UID]["passed"], False)

    def test_withdrawing_the_id_removes_the_trusted_record(self):
        service, store, _, _ = make()
        self.assertEqual(service.withdraw_id(UID).code, Code.ID_WITHDRAWN)
        self.assertNotIn(UID, store.trusted)


class IdCheckSucceedsOnlyOnceSaved(unittest.TestCase):
    """2026-11-29: id_matched only after the trusted record is saved; else the
    face step would answer id_check_required (the "Check Your ID First" loop)."""

    def test_a_failed_save_is_a_retryable_server_busy_and_not_counted(self):
        service, store, matcher, _ = make(id_passed=False)
        store.fail_trusted_save = True
        outcome = service.check_id(UID)
        self.assertEqual((outcome.status, outcome.code), (503, Code.SERVER_BUSY))
        self.assertNotEqual(outcome.code, Code.ID_MATCHED)
        self.assertEqual(outcome.body()["idAttemptsRemaining"], 3)
        self.assertTrue(nothing_counted(store.id_lock))
        self.assertNotIn(UID, store.trusted)
        # The reservation was given back (nothing pending blocks a retry).
        self.assertEqual(store.id_lock_state(UID, NOW), (0, None))
        # The retry, once Firestore is back, passes and the selfie verifies.
        store.fail_trusted_save = False
        self.assertEqual(service.check_id(UID).code, Code.ID_MATCHED)
        self.assertEqual(service.verify(UID, SELFIE).code, Code.VERIFIED)

    def test_the_http_answer_is_503_server_busy(self):
        service, store, _, _ = make(id_passed=False)
        store.fail_trusted_save = True
        client = client_for(service)
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            response = client.post("/api/verification/id-check",
                                   headers={"Authorization": "Bearer good"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "server_busy")
        self.assertIs(response.json()["passed"], False)


class RetakeAndNoFaceMessages(unittest.TestCase):
    """2026-11-29: the ID number is optional, and a missing face on the ID
    photo says whether it used an ID attempt."""

    def test_retake_instructions_do_not_ask_for_the_id_number(self):
        service, store, _, _ = make(reader=FakeReader(["blurry"]), id_passed=False)
        message = service.check_id(UID).body()["message"]
        self.assertIn("Retake the photo of the front of your ID", message)
        self.assertNotIn("ID number", message)
        self.assertIn("name, date of birth and photo", message)

    def test_no_face_on_the_id_at_the_id_check_says_it_counted(self):
        service, store, matcher, _ = make(id_passed=False)
        matcher.id_face_error = NoFaceFound("id")
        outcome = service.check_id(UID)
        self.assertEqual(outcome.code, Code.NO_FACE_IN_ID)
        self.assertIn("This counts as an unsuccessful ID attempt.", outcome.body()["message"])
        self.assertNotIn("did not use", outcome.body()["message"])
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 1)

    def test_no_face_on_the_id_at_the_face_step_says_it_did_not_count(self):
        service, store, matcher, _ = make()
        matcher.error = NoFaceFound("id")
        outcome = service.verify(UID, SELFIE)
        self.assertEqual(outcome.code, Code.NO_FACE_IN_ID)
        self.assertIn("did not use any of your ID or face verification attempts",
                      outcome.body()["message"])
        self.assertNotIn("counts as an unsuccessful", outcome.body()["message"])
        self.assertTrue(nothing_counted(store.quota) and nothing_counted(store.id_lock))


class WithdrawId(unittest.TestCase):
    """POST /withdraw-id (2026-11-29): the user replaces a wrong ID; the live
    rules let only PRC admins delete id_verifications, so the backend does it."""

    def test_removes_the_saved_id_and_counts_nothing(self):
        service, store, _, _ = make(id_passed=False)
        store.id_lock[UID] = {"failedAttempts": 1, "lockedUntil": None}
        outcome = service.withdraw_id(UID)
        self.assertEqual((outcome.status, outcome.code), (200, Code.ID_WITHDRAWN))
        self.assertNotIn(UID, store.submissions)
        # The ID attempts already used stay used; the face count is untouched.
        self.assertEqual(store.id_lock[UID]["failedAttempts"], 1)
        self.assertTrue(nothing_counted(store.quota))
        # Without an ID the selfie step cannot start.
        self.assertEqual(service.check_id(UID).code, Code.ID_REQUIRED)

    def test_no_saved_id_is_fine(self):
        service, store, _, _ = make(id_passed=False)
        store.submissions.clear()
        self.assertEqual(service.withdraw_id(UID).code, Code.ID_WITHDRAWN)

    def test_a_verified_account_keeps_its_id(self):
        service, store, _, _ = make(id_passed=False)
        store.users[UID]["faceVerified"] = True
        outcome = service.withdraw_id(UID)
        self.assertEqual((outcome.status, outcome.code), (409, Code.ALREADY_VERIFIED))
        self.assertIn(UID, store.submissions)


class RealTextReader(unittest.TestCase):
    """OpenCV OCR on a drawn ID card (skipped until the models are downloaded)."""

    def setUp(self):
        self.reader = OpenCvTextReader(FaceVerificationSettings().models_dir)
        if not self.reader.available:
            self.skipTest("text models not downloaded (scripts/download_face_models.py)")

    def card(self, rows) -> bytes:
        image = np.full((640, 1010, 3), (235, 225, 215), np.uint8)
        cv2.rectangle(image, (40, 140), (300, 480), (180, 160, 150), -1)
        for index, (text, scale) in enumerate(rows):
            cv2.putText(image, text, (330, 70 + index * 55), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (30, 30, 30), 2, cv2.LINE_AA)
        ok, data = cv2.imencode(".jpg", image)
        assert ok
        return data.tobytes()

    def test_reads_a_matching_id_and_rejects_another_person(self):
        lines = self.reader.read(self.card([
            ("REPUBLIC OF THE PHILIPPINES", 1.0), ("Last Name", 0.6), ("DELA CRUZ", 1.1),
            ("Given Names", 0.6), ("JUAN MIGUEL", 1.1), ("Middle Name", 0.6), ("SANTOS", 1.1),
            ("JANUARY 15, 1990", 1.0), ("1234-5678-9012-3456", 1.0)]))
        own = check_identity(PROFILE["fullName"], PROFILE["birthday"], lines, ID_FIELDS["idNumber"])
        self.assertEqual(own.result, Result.MATCH, lines)
        other = check_identity("Maria Clara Reyes", "1995-03-02", lines, "1234567890123456")
        self.assertEqual(other.result, Result.NAME_MISMATCH)

    def test_blank_card_is_unreadable(self):
        lines = self.reader.read(self.card([]))
        self.assertEqual(check_identity(PROFILE["fullName"], PROFILE["birthday"], lines).result,
                         Result.UNREADABLE)


# --------------------------------------------------------------------------
# Service
# --------------------------------------------------------------------------


class AlreadyVerified(unittest.TestCase):
    def test_returns_existing_result_without_matching_or_counting(self):
        store = FakeStore(user={"faceVerified": True,
                                "faceVerification": {"score": 0.71, "provider": "opencv_sface",
                                                     "threshold": 0.363}},
                          submission={"frontIdImageUrl": ID_URL})
        service, store, matcher, uploads = make(store=store)

        outcome = service.verify(UID, SELFIE)

        self.assertEqual((outcome.status, outcome.code), (200, Code.ALREADY_VERIFIED))
        self.assertTrue(outcome.passed and outcome.already_verified)
        self.assertEqual(outcome.score, 0.71)
        self.assertEqual(matcher.calls, 0)
        self.assertEqual(uploads, [])
        self.assertEqual(store.quota, {})
        self.assertEqual(store.attempts[-1]["outcome"], Code.ALREADY_VERIFIED)
        self.assertFalse(store.attempts[-1]["counted"])


class MissingId(unittest.TestCase):
    def test_no_submission(self):
        service, store, matcher, _ = make(store=FakeStore())
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (409, Code.ID_REQUIRED))
        self.assertEqual(matcher.calls, 0)
        self.assertEqual(store.quota, {})
        self.assertEqual(store.attempts[-1]["outcome"], Code.ID_REQUIRED)

    def test_blank_front_url(self):
        for value in ("", "   ", None, 42):
            service, store, _, _ = make(store=FakeStore(submission={"frontIdImageUrl": value}))
            self.assertEqual(service.verify(UID, SELFIE).code, Code.ID_REQUIRED, value)


class NonCloudinaryUrl(unittest.TestCase):
    BAD = [
        "https://example.com/id.jpg",
        "http://res.cloudinary.com/dlk8chosr/image/upload/id.jpg",
        "https://res.cloudinary.com/othercloud/image/upload/id.jpg",
        "https://res.cloudinary.com.evil.com/dlk8chosr/id.jpg",
        "https://user:pw@res.cloudinary.com/dlk8chosr/id.jpg",
        "https://res.cloudinary.com:8443/dlk8chosr/id.jpg",
        "https://res.cloudinary.com/dlk8chosr/../othercloud/id.jpg",
        "file:///etc/passwd",
    ]

    def test_rejected_before_any_download(self):
        for url in self.BAD:
            fetched = []
            service, store, matcher, _ = make(
                store=FakeStore(submission={"frontIdImageUrl": url}),
                fetch=lambda u: fetched.append(u) or b"",
            )
            outcome = service.verify(UID, SELFIE)
            self.assertEqual((outcome.status, outcome.code), (422, Code.INVALID_ID_IMAGE_URL), url)
            self.assertEqual(fetched, [], url)
            self.assertEqual(matcher.calls, 0, url)
            self.assertEqual(store.quota, {}, url)

    def test_url_check(self):
        prefix = SETTINGS.allowed_image_prefix
        self.assertTrue(is_allowed_image_url(ID_URL, prefix))
        for url in self.BAD + [None, 123]:
            self.assertFalse(is_allowed_image_url(url, prefix), url)


class SelfieValidation(unittest.TestCase):
    def test_bad_uploads_are_rejected_and_not_counted(self):
        cases = [
            (b"", 400, Code.INVALID_SELFIE),
            (b"GIF89a" + b"\0" * 100, 400, Code.INVALID_SELFIE),
            (b"\xff\xd8\xff" + b"not really a jpeg", 400, Code.INVALID_SELFIE),
            (jpeg(32, 32), 400, Code.INVALID_SELFIE),
            (b"\xff\xd8\xff" + b"\0" * (5 * 1024 * 1024), 413, Code.SELFIE_TOO_LARGE),
        ]
        for data, status, code in cases:
            service, store, matcher, _ = make()
            outcome = service.verify(UID, data)
            self.assertEqual((outcome.status, outcome.code), (status, code), code)
            self.assertEqual(matcher.calls, 0)
            self.assertEqual(store.quota, {})

    def test_png_and_jpeg_accepted(self):
        self.assertEqual(validate_selfie(jpeg(), SETTINGS.max_selfie_bytes), "jpeg")
        self.assertEqual(validate_selfie(png(), SETTINGS.max_selfie_bytes), "png")
        with self.assertRaises(InvalidImage):
            validate_selfie(b"\x89PNG\r\n\x1a\n" + b"junk", SETTINGS.max_selfie_bytes)


class Threshold(unittest.TestCase):
    def test_exactly_at_threshold_passes(self):
        service, store, _, uploads = make(matcher=FakeMatcher(score=0.363))
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code, outcome.passed), (200, Code.VERIFIED, True))
        self.assertEqual(len(uploads), 1)

    def test_just_below_threshold_fails(self):
        service, store, _, uploads = make(matcher=FakeMatcher(score=0.363 - 1e-6))
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code, outcome.passed), (200, Code.NOT_MATCHED, False))
        self.assertEqual(uploads, [(f"review_{UID}.jpg", "review")])  # kept for PRC review only

    def test_threshold_comes_from_settings(self):
        strict = FaceVerificationSettings(threshold=0.5, cloudinary_api_key="k",
                                          cloudinary_api_secret="s")
        service, _, _, _ = make(matcher=FakeMatcher(score=0.45), settings=strict)
        self.assertEqual(service.verify(UID, SELFIE).code, Code.NOT_MATCHED)

    def test_threshold_env(self):
        env = {"FACE_MATCH_THRESHOLD": "0.42", "FACE_MATCH_MAX_FAILED_ATTEMPTS": "2",
               "FACE_MATCH_LOCKOUT_HOURS": "12"}
        with mock.patch.dict("os.environ", env, clear=True):
            settings = FaceVerificationSettings.from_env()
        self.assertEqual((settings.threshold, settings.max_failed_attempts,
                          settings.lockout_hours), (0.42, 2, 12))
        with mock.patch.dict("os.environ", {}, clear=True):
            settings = FaceVerificationSettings.from_env()
        self.assertEqual((settings.threshold, settings.max_failed_attempts,
                          settings.lockout_hours), (0.363, 3, 24))
        self.assertFalse(settings.can_upload)


class PassAndFailWrites(unittest.TestCase):
    def test_pass_uploads_selfie_and_marks_user_verified(self):
        service, store, _, uploads = make(matcher=FakeMatcher(score=0.8))
        outcome = service.verify(UID, SELFIE)

        self.assertEqual(outcome.attempts_remaining, 3)
        self.assertEqual(uploads, [(f"selfie_{UID}.jpg", "")])
        user = store.users[UID]
        self.assertIs(user["faceVerified"], True)
        face = user["faceVerification"]
        self.assertEqual(face["result"], "verified")
        self.assertIs(face["passed"], True)
        self.assertEqual((face["score"], face["threshold"], face["provider"]), (0.8, 0.363, "fake"))
        self.assertTrue(face["selfieImageUrl"].startswith(SETTINGS.allowed_image_prefix))
        self.assertEqual(user["selfieImageUrl"], face["selfieImageUrl"])
        self.assertEqual(face["verifiedAt"], SERVER_TIMESTAMP_MARKER)

        body = outcome.body()
        self.assertEqual(body["code"], "verified")
        self.assertTrue(body["passed"])
        self.assertNotIn("selfieImageUrl", body)

    def test_fail_records_score_and_keeps_selfie_for_review(self):
        service, store, _, uploads = make(matcher=FakeMatcher(score=0.1))
        outcome = service.verify(UID, SELFIE)

        self.assertEqual(uploads, [(f"review_{UID}.jpg", "review")])
        user = store.users[UID]
        self.assertIs(user["faceVerified"], False)
        self.assertEqual(user["faceVerification"]["result"], "failed")
        self.assertEqual(user["faceVerification"]["score"], 0.1)
        self.assertEqual(outcome.attempts_remaining, 2)

        # The review selfie is only on the admin-only attempt record,
        # never on users/{uid} (readable by every signed-in user).
        self.assertNotIn("selfieImageUrl", user)
        self.assertNotIn("selfieImageUrl", user["faceVerification"])
        attempt = store.attempts[-1]
        self.assertIn("/face_verifications/review/", attempt["selfieImageUrl"])
        self.assertTrue(attempt["savedForReview"])
        self.assertTrue(outcome.body()["savedForReview"])
        self.assertNotIn("selfieImageUrl", outcome.body())

    def test_review_upload_failure_does_not_change_the_result(self):
        def fail(data, filename, subfolder=""):
            raise StorageError("HTTP 500")

        service, store, _, _ = make(matcher=FakeMatcher(score=0.1), upload=fail)
        outcome = service.verify(UID, SELFIE)

        self.assertEqual((outcome.status, outcome.code), (200, Code.NOT_MATCHED))
        self.assertEqual(outcome.attempts_remaining, 2)  # still counted
        attempt = store.attempts[-1]
        self.assertFalse(attempt["savedForReview"])
        self.assertIn("HTTP 500", attempt["reviewUploadError"])
        self.assertNotIn("selfieImageUrl", attempt)
        self.assertFalse(outcome.body()["savedForReview"])

    def test_no_face_in_selfie_is_kept_for_review(self):
        service, store, _, uploads = make(matcher=FakeMatcher(error=NoFaceFound("selfie")))
        outcome = service.verify(UID, SELFIE)
        self.assertEqual(outcome.code, Code.NO_FACE_IN_SELFIE)
        self.assertEqual(uploads, [(f"review_{UID}.jpg", "review")])
        self.assertTrue(store.attempts[-1]["counted"])
        self.assertIn("/review/", store.attempts[-1]["selfieImageUrl"])

    def test_no_face_on_id_is_kept_for_review_and_not_counted(self):
        service, store, _, uploads = make(matcher=FakeMatcher(error=NoFaceFound("id")))
        outcome = service.verify(UID, SELFIE)
        self.assertEqual(outcome.code, Code.NO_FACE_IN_ID)
        self.assertEqual(outcome.attempts_remaining, 3)
        self.assertEqual(uploads, [(f"review_{UID}.jpg", "review")])
        self.assertFalse(store.attempts[-1]["counted"])
        self.assertTrue(outcome.body()["savedForReview"])

    def test_png_selfie_keeps_png_extension(self):
        service, _, _, uploads = make(matcher=FakeMatcher(score=0.1))
        service.verify(UID, png())
        self.assertEqual(uploads, [(f"review_{UID}.png", "review")])

    def test_admin_approval_in_the_meantime_is_not_overwritten(self):
        matcher = FakeMatcher(score=0.1)
        service, store, _, _ = make(matcher=matcher)
        original_compare = matcher.compare

        def approve_then_compare(*args):
            store.users[UID]["faceVerified"] = True  # PRC approved during the match
            return original_compare(*args)

        matcher.compare = approve_then_compare
        service.verify(UID, SELFIE)
        self.assertIs(store.users[UID]["faceVerified"], True)
        self.assertEqual(store.saved, [])


class AttemptLimit(unittest.TestCase):
    def test_three_counted_failures_lock_the_account(self):
        service, store, matcher, _ = make(matcher=FakeMatcher(score=0.0))
        first = service.verify(UID, SELFIE)
        second = service.verify(UID, SELFIE)
        self.assertEqual([first.attempts_remaining, second.attempts_remaining], [2, 1])

        third = service.verify(UID, SELFIE)  # the failure that starts the lockout
        self.assertEqual((third.status, third.code), (429, Code.ATTEMPT_LIMIT))
        self.assertEqual(third.attempts_remaining, 0)
        self.assertEqual(third.extra["lockedUntil"], (NOW + timedelta(hours=24)).isoformat())
        self.assertIs(store.attempts[-1]["counted"], True)

        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (429, Code.ATTEMPT_LIMIT))
        self.assertEqual(matcher.calls, 3)  # the locked request never reached the matcher
        self.assertEqual(store.attempts[-1]["outcome"], Code.ATTEMPT_LIMIT)
        self.assertIn("locked", outcome.body()["message"])

    def test_lock_ends_after_lockout_hours(self):
        store = FakeStore(submission={"frontIdImageUrl": ID_URL})
        locked, _, _, _ = make(store=store, matcher=FakeMatcher(score=0.0))
        for _ in range(3):
            locked.verify(UID, SELFIE)
        self.assertEqual(locked.verify(UID, SELFIE).status, 429)

        # Exactly 24 hours later the lock has ended and the count starts again.
        later, _, _, _ = make(store=store, matcher=FakeMatcher(score=0.0),
                              now=NOW + timedelta(hours=24))
        outcome = later.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.attempts_remaining), (200, 2))

    def test_success_clears_earlier_failures(self):
        matcher = FakeMatcher(score=0.0)
        service, store, _, _ = make(matcher=matcher)
        service.verify(UID, SELFIE)
        service.verify(UID, SELFIE)
        self.assertEqual(store.quota[UID]["failedAttempts"], 2)
        matcher.score = 0.9
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.code, outcome.attempts_remaining), (Code.VERIFIED, 3))
        self.assertEqual(store.quota[UID]["failedAttempts"], 0)

    def test_day_is_ph_calendar_day(self):
        store = FakeStore(submission={"frontIdImageUrl": ID_URL})
        late_utc = datetime(2026, 11, 23, 16, 30, tzinfo=timezone.utc)  # 00:30 PH Nov 24
        service, _, _, _ = make(store=store, matcher=FakeMatcher(score=0.0), now=late_utc)
        service.verify(UID, SELFIE)
        self.assertEqual(store.attempts[-1]["day"], "2026-11-24")

    def test_no_face_in_selfie_counts(self):
        service, store, _, _ = make(matcher=FakeMatcher(error=NoFaceFound("selfie")))
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (422, Code.NO_FACE_IN_SELFIE))
        self.assertEqual(outcome.attempts_remaining, 2)
        self.assertTrue(store.attempts[-1]["counted"])

    def test_every_request_is_logged(self):
        service, store, _, _ = make(matcher=FakeMatcher(score=0.0))
        service.verify(UID, b"")      # invalid selfie
        service.verify(UID, SELFIE)   # counted failure
        self.assertEqual([a["outcome"] for a in store.attempts],
                         [Code.INVALID_SELFIE, Code.NOT_MATCHED])
        self.assertEqual([a["counted"] for a in store.attempts], [False, True])
        for attempt in store.attempts:
            self.assertEqual((attempt["userId"], attempt["day"]), (UID, "2026-11-23"))
            self.assertIn("httpStatus", attempt)


class FailuresThatAreNotCounted(unittest.TestCase):
    """ID problems and server-side failures never move the lockout count."""

    def assert_not_counted(self, outcome, store, status, code):
        self.assertEqual((outcome.status, outcome.code), (status, code))
        self.assertTrue(nothing_counted(store.quota))
        self.assertEqual(outcome.attempts_remaining, 3)
        self.assertFalse(store.attempts[-1]["counted"])
        self.assertIsNot(store.users[UID].get("faceVerified"), True)

    def test_matcher_failure(self):
        service, store, _, uploads = make(matcher=FakeMatcher(error=MatcherError("models missing")))
        outcome = service.verify(UID, SELFIE)
        self.assert_not_counted(outcome, store, 503, Code.MATCHER_UNAVAILABLE)
        self.assertEqual(uploads, [])
        self.assertIn("models missing", store.attempts[-1]["error"])
        self.assertNotIn("models", outcome.body()["message"])  # no internals to the app

    def test_no_face_on_id(self):
        service, store, _, _ = make(matcher=FakeMatcher(error=NoFaceFound("id")))
        self.assert_not_counted(service.verify(UID, SELFIE), store, 422, Code.NO_FACE_IN_ID)

    def test_id_download_failure(self):
        def fail(url):
            raise StorageError("HTTP 404")

        service, store, matcher, _ = make(fetch=fail)
        self.assert_not_counted(service.verify(UID, SELFIE), store, 502, Code.ID_IMAGE_UNAVAILABLE)
        self.assertEqual(matcher.calls, 0)

    def test_upload_failure_does_not_verify(self):
        def fail(data, filename, subfolder=""):
            raise StorageError("HTTP 500")

        service, store, _, _ = make(upload=fail)
        self.assert_not_counted(service.verify(UID, SELFIE), store, 502, Code.UPLOAD_FAILED)

    def test_not_configured_is_not_counted(self):
        service, store, matcher, _ = make(upload=None)
        outcome = service.verify(UID, SELFIE)
        self.assertEqual((outcome.status, outcome.code), (503, Code.NOT_CONFIGURED))
        self.assertEqual((matcher.calls, store.quota), (0, {}))


# --------------------------------------------------------------------------
# HTTP endpoint and auth
# --------------------------------------------------------------------------


def client_for(service):
    app = FastAPI()
    app.include_router(face_router.router)
    face_router.configure(service)
    return TestClient(app)


class Endpoint(unittest.TestCase):
    @staticmethod
    def _is_repo(path):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.abspath(path).startswith(os.path.join(root, "logs"))

    def tearDown(self):
        face_router.configure(None)

    def post(self, client, headers=None, data=SELFIE):
        return client.post("/api/verification/face", headers=headers or {},
                           files={"selfie": ("selfie.jpg", data, "image/jpeg")})

    def test_missing_token_is_401(self):
        service, store, matcher, _ = make()
        response = self.post(client_for(service))
        self.assertEqual(response.status_code, 401)
        self.assertEqual((matcher.calls, store.attempts), (0, []))

    def test_invalid_token_is_401(self):
        service, _, matcher, _ = make()
        with mock.patch("auth.auth.verify_id_token", side_effect=ValueError("bad")):
            response = self.post(client_for(service), {"Authorization": "Bearer nope"})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(matcher.calls, 0)

    def test_valid_token_uses_the_token_uid(self):
        service, store, _, _ = make(matcher=FakeMatcher(score=0.9))
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            response = self.post(client_for(service), {"Authorization": "Bearer good"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual((body["code"], body["passed"], body["attemptsRemaining"]),
                         ("verified", True, 3))
        self.assertIs(store.users[UID]["faceVerified"], True)

    def test_other_users_get_their_own_checks(self):
        service, store, _, _ = make()
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": "someone-else"}):
            response = self.post(client_for(service), {"Authorization": "Bearer good"})
        self.assertEqual((response.status_code, response.json()["code"]), (409, "id_required"))

    def test_oversized_upload_is_413(self):
        service, _, _, _ = make()
        big = b"\xff\xd8\xff" + b"\0" * (6 * 1024 * 1024)
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            response = self.post(client_for(service), {"Authorization": "Bearer good"}, big)
        self.assertEqual(response.status_code, 413)

    def test_unconfigured_service_is_503(self):
        app = FastAPI()
        app.include_router(face_router.router)
        face_router.configure(None)
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            response = TestClient(app).post(
                "/api/verification/face", headers={"Authorization": "Bearer good"},
                files={"selfie": ("s.jpg", SELFIE, "image/jpeg")})
        self.assertEqual(response.status_code, 503)

    def test_id_check_needs_a_token(self):
        service, store, _, _ = make()
        response = client_for(service).post("/api/verification/id-check")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(store.identity_checks, [])

    def test_id_check_endpoint_reports_unreadable_then_matched(self):
        reader = FakeReader(["blurry"])
        service, store, matcher, _ = make(
            store=FakeStore(submission={"frontIdImageUrl": ID_URL, "idNumber": None}),
            reader=reader, id_passed=False)
        client = client_for(service)
        headers = {"Authorization": "Bearer good"}
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": UID}):
            first = client.post("/api/verification/id-check", headers=headers)
            reader.lines = ID_TEXT
            second = client.post("/api/verification/id-check", headers=headers)
        self.assertEqual(first.status_code, 422)
        self.assertEqual((first.json()["code"], first.json()["retakeId"]),
                         ("id_unreadable", True))
        self.assertEqual(second.status_code, 200)
        body = second.json()
        self.assertEqual((body["code"], body["passed"], body["retakeId"]),
                         ("id_matched", False, False))
        self.assertNotIn("faceVerified", store.users[UID])
        self.assertEqual((matcher.calls, store.quota), (0, {}))

    def test_legacy_verify_endpoint_is_gone(self):
        # Tests never write to the real logs/verification.log.
        with mock.patch.dict("os.environ", {"VERIFICATION_LOG_FILE": ""}):
            import main
        self.assertFalse(any(isinstance(h, logging.handlers.RotatingFileHandler)
                             and h.baseFilename.endswith("verification.log")
                             and "logs" in h.baseFilename and self._is_repo(h.baseFilename)
                             for h in audit_log.handlers))

        response = TestClient(main.app).post("/api/verify", json={
            "userId": UID, "status": "approved", "faceMatchPassed": True,
        })
        self.assertEqual(response.status_code, 410)
        self.assertEqual(response.json()["replacement"], "/api/verification/face")


# --------------------------------------------------------------------------
# Cloudinary signing and the OpenCV matcher
# --------------------------------------------------------------------------


class CloudinarySignature(unittest.TestCase):
    def test_sorted_params_plus_secret_sha1(self):
        params = {"timestamp": "1315060510", "public_id": "sample_image"}
        expected = hashlib.sha1(b"public_id=sample_image&timestamp=1315060510abcd").hexdigest()
        self.assertEqual(CloudinaryUploader.signature(params, "abcd"), expected)

    def _upload(self, subfolder=""):
        uploader = CloudinaryUploader("dlk8chosr", "key", "secret", "face_verifications",
                                      SETTINGS.allowed_image_prefix)
        response = mock.Mock(status_code=200)
        response.json.return_value = {
            "secure_url": "https://res.cloudinary.com/dlk8chosr/image/upload/v1/x.jpg"}
        with mock.patch("verification.storage.requests.post", return_value=response) as post:
            uploader.upload(b"data", "s.jpg", subfolder)
        return post.call_args.kwargs["data"]

    def test_review_selfies_go_to_the_review_subfolder_signed(self):
        form = self._upload("review")
        self.assertEqual(form["folder"], "face_verifications/review")
        self.assertEqual(form["api_key"], "key")
        expected = CloudinaryUploader.signature(
            {"folder": "face_verifications/review", "timestamp": form["timestamp"]}, "secret")
        self.assertEqual(form["signature"], expected)
        self.assertNotIn("api_secret", form)  # the secret is never sent

    def test_verified_selfies_go_to_the_main_folder(self):
        self.assertEqual(self._upload()["folder"], "face_verifications")


MODELS = SETTINGS.models_dir


@unittest.skipUnless((MODELS / "face_recognition_sface_2021dec.onnx").is_file(),
                     "face models not downloaded")
class OpenCvMatcher(unittest.TestCase):
    def test_blank_selfie_has_no_face(self):
        matcher = OpenCvSFaceMatcher(MODELS)
        with self.assertRaises(NoFaceFound) as caught:
            matcher.compare(jpeg(), jpeg())
        self.assertEqual(caught.exception.which, "selfie")

    def test_undecodable_image_is_matcher_error(self):
        with self.assertRaises(MatcherError):
            OpenCvSFaceMatcher(MODELS).compare(b"junk", b"junk")


class MatcherSetup(unittest.TestCase):
    def test_missing_models_is_matcher_error(self):
        with self.assertRaises(MatcherError) as caught:
            OpenCvSFaceMatcher(MODELS / "does-not-exist").compare(jpeg(), jpeg())
        self.assertIn("download_face_models", str(caught.exception))


class PrivateIdPhoto(unittest.TestCase):
    """ID front stored privately (files/): accepted only as the user's own id_front."""

    OWN = f"secure://image/blood_connect_private/{UID}/id_front/a1.jpg"

    def test_own_private_id_photo_is_fetched_and_matched(self):
        fetched = []
        service, _, matcher, _ = make(
            store=FakeStore(submission={"frontIdImageUrl": self.OWN}),
            fetch=lambda value: fetched.append(value) or b"id-image-bytes",
        )
        outcome = service.verify(UID, SELFIE)
        self.assertNotEqual(outcome.code, Code.INVALID_ID_IMAGE_URL)
        self.assertEqual(fetched, [self.OWN])
        self.assertEqual(matcher.calls, 1)

    def test_someone_elses_or_wrong_kind_is_rejected(self):
        for value in (
            "secure://image/blood_connect_private/other-user/id_front/a1.jpg",
            f"secure://image/blood_connect_private/{UID}/id_back/a1.jpg",
            f"secure://raw/blood_connect_private/{UID}/brf/a1.pdf",
            f"secure://image/elsewhere/{UID}/id_front/a1.jpg",
        ):
            service, store, matcher, _ = make(store=FakeStore(submission={"frontIdImageUrl": value}))
            outcome = service.verify(UID, SELFIE)
            self.assertEqual((outcome.status, outcome.code), (422, Code.INVALID_ID_IMAGE_URL), value)
            self.assertEqual(matcher.calls, 0, value)
            self.assertEqual(store.quota, {}, value)


if __name__ == "__main__":
    unittest.main()
