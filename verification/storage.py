"""Image download/upload and the Firestore reads/writes face verification needs.

FirestoreVerificationStore is a thin adapter so the service logic can be unit
tested against an in-memory fake.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from typing import Optional, Protocol

import requests
from firebase_admin import firestore

from .images import is_allowed_image_url

ATTEMPTS = "face_verification_attempts"
# lockout/{uid}: failed face attempts and when the account unlocks.
LOCKOUT = "face_verification_lockout"
USERS = "users"
ID_VERIFICATIONS = "id_verifications"
# id_registry/{sha256 of "<idType>:<ID number>"} -> {userId}: one government
# ID per account. Written only here (Admin SDK); clients cannot read it.
ID_REGISTRY = "id_registry"
# id_check_lockout/{uid}: unsuccessful ID checks and when ID verification
# unlocks. Same shape as LOCKOUT, independent of it. Clients cannot read it.
ID_LOCKOUT = "id_check_lockout"
# id_check_results/{uid}: the backend's own ID-check result for the user's
# current ID photo and profile. /face trusts ONLY this record. It has no
# Firestore rule, so no client (not even a PRC admin) can read, create,
# update or delete it; only the Admin SDK writes it. id_verifications/{uid}.
# identityCheck is a display copy for the app and the admin portal and is
# never trusted (deployed rules let a client create it).
ID_CHECK_RESULTS = "id_check_results"

HTTP_TIMEOUT_SECONDS = 15


class StorageError(Exception):
    """Downloading the ID image or uploading the selfie failed."""


class DuplicateId(Exception):
    """The ID number is already registered to another account."""


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------


def fetch_image(url: str, allowed_prefix: str, max_bytes: int) -> bytes:
    """Download an image from our Cloudinary account, refusing anything else."""
    if not is_allowed_image_url(url, allowed_prefix):
        raise StorageError("Image URL is not on the allowed Cloudinary account.")
    try:
        # No redirects: a redirect could leave the allowed host.
        with requests.get(url, timeout=HTTP_TIMEOUT_SECONDS, allow_redirects=False,
                          stream=True) as response:
            if response.status_code != 200:
                raise StorageError(f"Image download returned HTTP {response.status_code}.")
            data = bytearray()
            for chunk in response.iter_content(64 * 1024):
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise StorageError("Image is too large.")
            return bytes(data)
    except requests.RequestException as error:
        raise StorageError(f"Image download failed: {error}") from error


class CloudinaryUploader:
    """Signed upload with backend-only credentials (never shipped in the app)."""

    def __init__(self, cloud_name: str, api_key: str, api_secret: str, folder: str,
                 allowed_prefix: str):
        self._cloud_name = cloud_name
        self._api_key = api_key
        self._api_secret = api_secret
        self._folder = folder
        self._allowed_prefix = allowed_prefix

    @staticmethod
    def signature(params: dict, api_secret: str) -> str:
        """Cloudinary signature: sorted key=value pairs joined by &, plus the secret."""
        payload = "&".join(f"{key}={params[key]}" for key in sorted(params))
        return hashlib.sha1(f"{payload}{api_secret}".encode()).hexdigest()

    def upload(self, data: bytes, filename: str, subfolder: str = "") -> str:
        folder = f"{self._folder}/{subfolder}" if subfolder else self._folder
        params = {"folder": folder, "timestamp": str(int(time.time()))}
        form = {**params, "api_key": self._api_key,
                "signature": self.signature(params, self._api_secret)}
        url = f"https://api.cloudinary.com/v1_1/{self._cloud_name}/image/upload"
        try:
            response = requests.post(url, data=form, files={"file": (filename, data)},
                                     timeout=HTTP_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            raise StorageError(f"Selfie upload failed: {error}") from error
        if response.status_code != 200:
            raise StorageError(f"Selfie upload returned HTTP {response.status_code}.")
        secure_url = (response.json() or {}).get("secure_url")
        if not is_allowed_image_url(secure_url, self._allowed_prefix):
            raise StorageError("Selfie upload returned an unexpected URL.")
        return secure_url

    @staticmethod
    def public_id_from_url(url: str, allowed_prefix: str) -> Optional[str]:
        """`.../image/upload/v123/folder/name.jpg` -> `folder/name`, or None
        for URLs outside our Cloudinary account."""
        if not is_allowed_image_url(url, allowed_prefix):
            return None
        marker = "/image/upload/"
        if marker not in url:
            return None
        path = url.split(marker, 1)[1].split("?", 1)[0]
        parts = path.split("/")
        if parts and len(parts[0]) > 1 and parts[0][0] == "v" and parts[0][1:].isdigit():
            parts = parts[1:]
        if not parts or not parts[-1]:
            return None
        name = parts[-1].rsplit(".", 1)[0]
        return "/".join([*parts[:-1], name]) or None

    def destroy(self, url: str) -> bool:
        """Delete an image we host. True when Cloudinary deleted it or it was
        already gone; False for URLs that are not ours or on failure."""
        public_id = self.public_id_from_url(url, self._allowed_prefix)
        if public_id is None:
            return False
        params = {"public_id": public_id, "timestamp": str(int(time.time()))}
        form = {**params, "api_key": self._api_key,
                "signature": self.signature(params, self._api_secret)}
        endpoint = f"https://api.cloudinary.com/v1_1/{self._cloud_name}/image/destroy"
        try:
            response = requests.post(endpoint, data=form, timeout=HTTP_TIMEOUT_SECONDS)
        except requests.RequestException as error:
            raise StorageError(f"Image delete failed: {error}") from error
        if response.status_code != 200:
            return False
        return (response.json() or {}).get("result") in ("ok", "not found")


# --------------------------------------------------------------------------
# Firestore
# --------------------------------------------------------------------------


class VerificationStore(Protocol):
    def get_user(self, uid: str) -> Optional[dict]: ...
    def get_id_submission(self, uid: str) -> Optional[dict]: ...
    # Face verification lock (face_verification_lockout/{uid}).
    def lock_state(self, uid: str, now: datetime) -> tuple[int, Optional[datetime]]: ...
    def record_failure(self, uid: str, now: datetime, max_failures: int,
                       lock_for: timedelta) -> tuple[int, Optional[datetime]]: ...
    def reset_failures(self, uid: str) -> None: ...
    # ID verification lock (id_check_lockout/{uid}); same rules, own document.
    def id_lock_state(self, uid: str, now: datetime) -> tuple[int, Optional[datetime]]: ...
    def record_id_failure(self, uid: str, now: datetime, max_failures: int,
                          lock_for: timedelta) -> tuple[int, Optional[datetime]]: ...
    def reset_id_failures(self, uid: str) -> None: ...
    # Reserve an attempt before the comparison / OCR, then finalize it by its
    # requestId (see plan_reserve / plan_finalize).
    def reserve_face_attempt(self, uid: str, now: datetime, max_failures: int,
                             expiry: timedelta, request_id: str,
                             endpoint: str) -> "ReserveResult": ...
    def finalize_face_attempt(self, uid: str, now: datetime, max_failures: int,
                              lock_for: timedelta, expiry: timedelta, request_id: str,
                              how: str) -> "FinalizeResult": ...
    def reserve_id_attempt(self, uid: str, now: datetime, max_failures: int,
                           expiry: timedelta, request_id: str,
                           endpoint: str) -> "ReserveResult": ...
    def finalize_id_attempt(self, uid: str, now: datetime, max_failures: int,
                            lock_for: timedelta, expiry: timedelta, request_id: str,
                            how: str) -> "FinalizeResult": ...
    def log_attempt(self, record: dict) -> str: ...
    def save_result(self, uid: str, fields: dict) -> bool: ...
    def save_identity_check(self, uid: str, record: dict) -> None: ...
    def delete_id_submission(self, uid: str) -> bool: ...
    def get_id_check_result(self, uid: str) -> Optional[dict]: ...
    def save_id_check_result(self, uid: str, record: dict) -> None: ...
    def claim_id_number(self, uid: str, key: str, id_type: str) -> None: ...


def _active_lock(data: dict, now: datetime) -> tuple[int, Optional[datetime]]:
    """Failures and lock end that still apply at `now`. An expired lock clears
    the count, so the user gets a fresh set of attempts."""
    failed = int(data.get("failedAttempts", 0) or 0)
    locked_until = data.get("lockedUntil")
    if isinstance(locked_until, datetime):
        if locked_until > now:
            return failed, locked_until
        return 0, None
    return failed, None


def next_failure(data: dict, now: datetime, max_failures: int,
                 lock_for: timedelta) -> tuple[int, Optional[datetime]]:
    """Count one failure against a lock record (run inside a transaction).
    While locked nothing more is counted; the failure that reaches
    `max_failures` starts the lock."""
    failed, locked_until = _active_lock(data, now)
    if locked_until is None:
        failed += 1
        if failed >= max_failures:
            locked_until = now + lock_for
    return failed, locked_until


# --------------------------------------------------------------------------
# Attempt reservations (both locks)
# --------------------------------------------------------------------------
# A lock document keeps its old shape {userId, failedAttempts, lockedUntil,
# updatedAt} plus an optional map
#   reservations: {<requestId>: {status, at, endpoint}}
# status "pending": reserved before the work runs; counts toward the limit
#   while fresh, so parallel requests stay bounded.
# status "counted" / "released": how the request ended (kept briefly as an
#   audit trail). A pending entry older than the expiry window belongs to a
#   request that never finished: it is treated as released (not counted).
# Documents without `reservations` (written before this change) still work.

PENDING, COUNTED, RELEASED = "pending", "counted", "released"
MAX_SETTLED_RESERVATIONS = 10  # settled entries kept per document


@dataclass(frozen=True)
class ReserveResult:
    status: str                      # "reserved" | "locked" | "busy"
    failed: int                      # counted failures (not including pending)
    locked_until: Optional[datetime]
    pending: int                     # fresh pending reservations, incl. this one
    expired: tuple = ()              # ((requestId, endpoint), ...) dropped now


@dataclass(frozen=True)
class FinalizeResult:
    found: bool                      # the reservation was still pending
    failed: int
    locked_until: Optional[datetime]
    expired: tuple = ()


def _split_reservations(data: dict, now: datetime, expiry: timedelta):
    """(fresh pending, expired pending, recent settled) at `now`."""
    stored = data.get("reservations")
    fresh, expired, settled = {}, [], {}
    for request_id, entry in (stored.items() if isinstance(stored, dict) else []):
        if not isinstance(entry, dict):
            continue
        at = entry.get("at")
        young = isinstance(at, datetime) and timedelta(0) <= now - at < expiry
        if entry.get("status") == PENDING:
            if young:
                fresh[request_id] = entry
            else:
                expired.append((request_id, entry.get("endpoint")))
        elif young:
            settled[request_id] = entry
    return fresh, expired, settled


def _keep(fresh: dict, settled: dict) -> dict:
    """Every fresh pending entry, plus the most recent settled ones."""
    recent = sorted(settled.items(), key=lambda item: item[1].get("at"), reverse=True)
    return {**dict(recent[:MAX_SETTLED_RESERVATIONS]), **fresh}


def plan_reserve(data: dict, now: datetime, max_failures: int, expiry: timedelta,
                 request_id: str, endpoint: str) -> tuple[dict, ReserveResult]:
    """Reserve an attempt BEFORE the comparison / OCR (inside a transaction).

    Refused while locked ("locked"), or when counted failures plus fresh
    pending reservations already reach the limit ("busy": other attempts are
    in flight). Expired pending entries are dropped and not counted.
    Returns (fields to write, result)."""
    failed, locked_until = _active_lock(data, now)
    fresh, expired, settled = _split_reservations(data, now, expiry)
    if locked_until is not None:
        status = "locked"
    elif failed + len(fresh) >= max_failures:
        status = "busy"
    else:
        status = "reserved"
        fresh[request_id] = {"status": PENDING, "at": now, "endpoint": endpoint}
    fields = {"failedAttempts": failed, "lockedUntil": locked_until,
              "reservations": _keep(fresh, settled)}
    return fields, ReserveResult(status, failed, locked_until, len(fresh), tuple(expired))


def plan_finalize(data: dict, now: datetime, max_failures: int, lock_for: timedelta,
                  expiry: timedelta, request_id: str,
                  how: str) -> tuple[dict, FinalizeResult]:
    """End reservation `request_id` (inside a transaction).

    how = "counted": a real failure; counted only if the reservation is still
      pending (an expired one was already treated as released). The failure
      that reaches `max_failures` starts the lock.
    how = "released": a technical failure; nothing counted.
    how = "reset": a pass; the count and the lock are cleared.
    """
    failed, locked_until = _active_lock(data, now)
    fresh, expired, settled = _split_reservations(data, now, expiry)
    entry = fresh.pop(request_id, None)
    found = entry is not None
    if how == "reset":
        failed, locked_until = 0, None
    elif how == "counted" and found:
        failed, locked_until = next_failure(
            {"failedAttempts": failed, "lockedUntil": locked_until}, now, max_failures, lock_for)
    if found:
        settled[request_id] = {"status": COUNTED if how == "counted" else RELEASED,
                               "at": now, "endpoint": entry.get("endpoint")}
    fields = {"failedAttempts": failed, "lockedUntil": locked_until,
              "reservations": _keep(fresh, settled)}
    return fields, FinalizeResult(found, failed, locked_until, tuple(expired))


class FirestoreVerificationStore:
    def __init__(self, db):
        self._db = db

    def _transact_lock(self, collection: str, uid: str, decide):
        """Run `decide(data) -> (fields, result)` on a lock document in one
        transaction and write those fields back (each replaced as a whole, so
        dropped reservations really disappear; other fields are kept)."""
        ref = self._db.collection(collection).document(uid)

        @firestore.transactional
        def run(transaction):
            snapshot = ref.get(transaction=transaction)
            fields, result = decide(snapshot.to_dict() or {} if snapshot.exists else {})
            data = {"userId": uid, **fields, "updatedAt": firestore.SERVER_TIMESTAMP}
            transaction.set(ref, data, merge=list(data))
            return result

        return run(self._db.transaction())

    def _reserve(self, collection, uid, now, max_failures, expiry, request_id, endpoint):
        return self._transact_lock(collection, uid, lambda data: plan_reserve(
            data, now, max_failures, expiry, request_id, endpoint))

    def _finalize(self, collection, uid, now, max_failures, lock_for, expiry, request_id, how):
        return self._transact_lock(collection, uid, lambda data: plan_finalize(
            data, now, max_failures, lock_for, expiry, request_id, how))

    def reserve_face_attempt(self, uid, now, max_failures, expiry, request_id, endpoint):
        return self._reserve(LOCKOUT, uid, now, max_failures, expiry, request_id, endpoint)

    def finalize_face_attempt(self, uid, now, max_failures, lock_for, expiry, request_id, how):
        return self._finalize(LOCKOUT, uid, now, max_failures, lock_for, expiry, request_id, how)

    def reserve_id_attempt(self, uid, now, max_failures, expiry, request_id, endpoint):
        return self._reserve(ID_LOCKOUT, uid, now, max_failures, expiry, request_id, endpoint)

    def finalize_id_attempt(self, uid, now, max_failures, lock_for, expiry, request_id, how):
        return self._finalize(ID_LOCKOUT, uid, now, max_failures, lock_for, expiry, request_id,
                              how)

    def get_user(self, uid: str) -> Optional[dict]:
        snapshot = self._db.collection(USERS).document(uid).get()
        return snapshot.to_dict() if snapshot.exists else None

    def get_id_submission(self, uid: str) -> Optional[dict]:
        snapshot = self._db.collection(ID_VERIFICATIONS).document(uid).get()
        return snapshot.to_dict() if snapshot.exists else None

    # -- Locks: face_verification_lockout and id_check_lockout -------------
    # Two independent documents with the same shape
    # {userId, failedAttempts, lockedUntil, updatedAt}. Nothing ever writes
    # one lock when the other changes.

    def _lock_state(self, collection: str, uid: str,
                    now: datetime) -> tuple[int, Optional[datetime]]:
        snapshot = self._db.collection(collection).document(uid).get()
        return _active_lock(snapshot.to_dict() or {} if snapshot.exists else {}, now)

    def _record_failure(self, collection: str, uid: str, now: datetime, max_failures: int,
                        lock_for: timedelta) -> tuple[int, Optional[datetime]]:
        """A transaction, so concurrent failures are all counted."""
        ref = self._db.collection(collection).document(uid)

        @firestore.transactional
        def bump(transaction) -> tuple[int, Optional[datetime]]:
            snapshot = ref.get(transaction=transaction)
            failed, locked_until = next_failure(
                snapshot.to_dict() or {} if snapshot.exists else {}, now,
                max_failures, lock_for)
            transaction.set(ref, {
                "userId": uid,
                "failedAttempts": failed,
                "lockedUntil": locked_until,
                "updatedAt": firestore.SERVER_TIMESTAMP,
            }, merge=True)
            return failed, locked_until

        return bump(self._db.transaction())

    def _reset(self, collection: str, uid: str) -> None:
        self._db.collection(collection).document(uid).set({
            "userId": uid,
            "failedAttempts": 0,
            "lockedUntil": None,
            "updatedAt": firestore.SERVER_TIMESTAMP,
        }, merge=True)

    def lock_state(self, uid: str, now: datetime) -> tuple[int, Optional[datetime]]:
        return self._lock_state(LOCKOUT, uid, now)

    def record_failure(self, uid: str, now: datetime, max_failures: int,
                       lock_for: timedelta) -> tuple[int, Optional[datetime]]:
        """Count one failed face attempt; the one reaching the limit locks face
        verification."""
        return self._record_failure(LOCKOUT, uid, now, max_failures, lock_for)

    def reset_failures(self, uid: str) -> None:
        """Clear the face failure count after a successful verification."""
        self._reset(LOCKOUT, uid)

    def id_lock_state(self, uid: str, now: datetime) -> tuple[int, Optional[datetime]]:
        return self._lock_state(ID_LOCKOUT, uid, now)

    def record_id_failure(self, uid: str, now: datetime, max_failures: int,
                          lock_for: timedelta) -> tuple[int, Optional[datetime]]:
        """Count one unsuccessful ID check; the one reaching the limit locks ID
        verification (never face verification)."""
        return self._record_failure(ID_LOCKOUT, uid, now, max_failures, lock_for)

    def reset_id_failures(self, uid: str) -> None:
        """A passed ID check starts a new verification cycle."""
        self._reset(ID_LOCKOUT, uid)

    def log_attempt(self, record: dict) -> str:
        ref = self._db.collection(ATTEMPTS).document()
        ref.set({**record, "createdAt": firestore.SERVER_TIMESTAMP})
        return ref.id

    def save_result(self, uid: str, fields: dict) -> bool:
        """Merge `fields` into users/{uid} unless the user is already verified
        (e.g. PRC approved them meanwhile). Returns False if skipped."""
        ref = self._db.collection(USERS).document(uid)
        fields = _with_server_timestamps(fields)

        @firestore.transactional
        def save(transaction) -> bool:
            snapshot = ref.get(transaction=transaction)
            if snapshot.exists and (snapshot.to_dict() or {}).get("faceVerified") is True:
                return False
            transaction.set(ref, fields, merge=True)
            return True

        return save(self._db.transaction())

    def save_identity_check(self, uid: str, record: dict) -> None:
        """Result of the profile-to-ID comparison, for the app and PRC review."""
        self._db.collection(ID_VERIFICATIONS).document(uid).set(
            {"identityCheck": _with_server_timestamps(record)}, merge=True)

    def delete_id_submission(self, uid: str) -> bool:
        """Remove id_verifications/{uid} (the user sends a different ID) and
        the trusted ID-check result for it. False when there was no
        submission. Lock documents are not touched."""
        ref = self._db.collection(ID_VERIFICATIONS).document(uid)
        self._db.collection(ID_CHECK_RESULTS).document(uid).delete()
        if not ref.get().exists:
            return False
        ref.delete()
        return True

    def get_id_check_result(self, uid: str) -> Optional[dict]:
        snapshot = self._db.collection(ID_CHECK_RESULTS).document(uid).get()
        return snapshot.to_dict() if snapshot.exists else None

    def save_id_check_result(self, uid: str, record: dict) -> None:
        """Replace the trusted ID-check result. Raises on failure: a pass
        must not be reported unless this write succeeded."""
        self._db.collection(ID_CHECK_RESULTS).document(uid).set(
            _with_server_timestamps({**record, "userId": uid}))

    def claim_id_number(self, uid: str, key: str, id_type: str) -> None:
        """Register the ID number to `uid`, or raise DuplicateId.

        A transaction, so two accounts submitting the same ID at the same time
        cannot both claim it. Claiming again for the same account is a no-op.
        """
        ref = self._db.collection(ID_REGISTRY).document(key)

        @firestore.transactional
        def claim(transaction) -> None:
            snapshot = ref.get(transaction=transaction)
            if snapshot.exists:
                if (snapshot.to_dict() or {}).get("userId") != uid:
                    raise DuplicateId()
                return
            transaction.create(ref, {"userId": uid, "idType": id_type,
                                     "createdAt": firestore.SERVER_TIMESTAMP})

        claim(self._db.transaction())


SERVER_TIMESTAMP_MARKER = "__server_timestamp__"


def _with_server_timestamps(value):
    """Replace SERVER_TIMESTAMP_MARKER (used by the pure service) with the sentinel."""
    if value == SERVER_TIMESTAMP_MARKER:
        return firestore.SERVER_TIMESTAMP
    if isinstance(value, dict):
        return {key: _with_server_timestamps(item) for key, item in value.items()}
    return value
