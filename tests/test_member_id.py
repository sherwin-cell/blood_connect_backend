"""Tests for Member IDs (members/member_id.py, members/router.py and
scripts/backfill_member_ids.py). Run: python -m unittest tests.test_member_id

FakeDb behaves like Firestore transactions for what the code uses:
versioned reads, commit only if nothing read has changed since (otherwise
the whole function is retried), create() failing if the document exists.
"""

import os
import sys
import threading
import unittest
from datetime import datetime, timezone
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from members import router as member_router
from members.member_id import (
    MAX_SEQUENCE,
    MemberIdError,
    MemberIdService,
    RegistrationDateUnknown,
    UserNotFound,
    YearFull,
    format_member_id,
    parse_member_id,
    registration_year,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))
from backfill_member_ids import Candidate, needs_member_id, plan_backfill  # noqa: E402


def utc(year, month=6, day=15, hour=12):
    return datetime(year, month, day, hour, tzinfo=timezone.utc)


# --------------------------------------------------------------------------
# In-memory Firestore with optimistic transactions
# --------------------------------------------------------------------------


class Conflict(Exception):
    pass


class AlreadyExists(Exception):
    pass


class Snapshot:
    def __init__(self, data):
        self.exists = data is not None
        self._data = data

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class Ref:
    def __init__(self, db, path):
        self.db, self.path = db, path

    def get(self, transaction=None):
        with self.db.lock:
            data = self.db.docs.get(self.path)
            version = self.db.versions.get(self.path, 0)
        if transaction is not None:
            transaction.reads.setdefault(self.path, version)
        return Snapshot(dict(data) if data is not None else None)


class Collection:
    def __init__(self, db, name):
        self.db, self.name = db, name

    def document(self, doc_id):
        return Ref(self.db, f"{self.name}/{doc_id}")


class Transaction:
    def __init__(self):
        self.reads, self.writes = {}, []

    def set(self, ref, data, merge=False):
        self.writes.append(("set_merge" if merge else "set", ref.path, dict(data)))

    def create(self, ref, data):
        self.writes.append(("create", ref.path, dict(data)))

    def update(self, ref, data):
        self.writes.append(("update", ref.path, dict(data)))


class FakeDb:
    def __init__(self):
        self.docs, self.versions = {}, {}
        self.lock = threading.RLock()
        self.commits = 0
        self.before_commit = None  # hook to inject a concurrent change

    def collection(self, name):
        return Collection(self, name)

    def put(self, path, data):
        with self.lock:
            self.docs[path] = dict(data)
            self.versions[path] = self.versions.get(path, 0) + 1

    def delete(self, path):
        with self.lock:
            self.docs.pop(path, None)
            self.versions[path] = self.versions.get(path, 0) + 1

    def _commit(self, tx):
        with self.lock:
            for path, version in tx.reads.items():
                if self.versions.get(path, 0) != version:
                    raise Conflict(path)
            for kind, path, data in tx.writes:
                if kind == "create" and path in self.docs:
                    raise AlreadyExists(path)
                if kind == "update" and path not in self.docs:
                    raise Conflict(path)
            for kind, path, data in tx.writes:
                current = self.docs.get(path, {}) if kind in ("set_merge", "update") else {}
                self.docs[path] = {**current, **data}
                self.versions[path] = self.versions.get(path, 0) + 1
            self.commits += 1

    def run(self, fn, attempts=20):
        for _ in range(attempts):
            tx = Transaction()
            result = fn(tx)
            if self.before_commit:
                hook, self.before_commit = self.before_commit, None
                hook()
            try:
                self._commit(tx)
                return result
            except Conflict:
                continue
        raise RuntimeError("transaction contention")


def make(users=None, auth_times=None):
    db = FakeDb()
    for uid, data in (users or {}).items():
        db.put(f"users/{uid}", {"uid": uid, **data})
    times = auth_times or {}
    service = MemberIdService(db, run_in_transaction=db.run,
                              auth_created_at=lambda uid: times.get(uid))
    return db, service


def user(db, uid):
    return db.docs.get(f"users/{uid}", {})


# --------------------------------------------------------------------------
# Format
# --------------------------------------------------------------------------


class Format(unittest.TestCase):
    def test_format_and_parse(self):
        self.assertEqual(format_member_id(2026, 1), "BC-2026-000001")
        self.assertEqual(format_member_id(2027, 999_999), "BC-2027-999999")
        self.assertEqual(parse_member_id("BC-2026-000042"), (2026, 42))
        for bad in ("BC-2026-42", "bc-2026-000001", "BC-2026-000000", "", None, 7):
            self.assertIsNone(parse_member_id(bad), bad)
        for year, seq in ((2026, 0), (2026, 1_000_000), (26, 1)):
            with self.assertRaises(ValueError):
                format_member_id(year, seq)

    def test_year_is_philippine_time(self):
        # 31 Dec 2026 17:00 UTC is already 1 Jan 2027 in the Philippines.
        self.assertEqual(registration_year(datetime(2026, 12, 31, 17, tzinfo=timezone.utc)), 2027)
        self.assertEqual(registration_year(datetime(2026, 12, 31, 15, tzinfo=timezone.utc)), 2026)
        self.assertIsNone(registration_year(None))
        self.assertIsNone(registration_year("2026-01-01"))


# --------------------------------------------------------------------------
# Assignment (the ten required cases plus edge cases)
# --------------------------------------------------------------------------


class Assignment(unittest.TestCase):
    def test_1_first_member_of_a_year(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        result = service.assign("u1")
        self.assertEqual(result.member_id, "BC-2026-000001")
        self.assertTrue(result.created)
        self.assertEqual(user(db, "u1")["memberId"], "BC-2026-000001")
        self.assertEqual(user(db, "u1")["registrationYear"], 2026)
        self.assertEqual(user(db, "u1")["memberSequence"], 1)
        self.assertIn("memberIdAssignedAt", user(db, "u1"))
        counter = db.docs["member_id_counters/2026"]
        self.assertEqual((counter["year"], counter["lastSequence"]), (2026, 1))
        self.assertEqual(db.docs["member_ids/BC-2026-000001"]["uid"], "u1")

    def test_2_sequential_assignment(self):
        uids = [f"u{i}" for i in range(1, 6)]
        db, service = make({u: {} for u in uids}, {u: utc(2026) for u in uids})
        ids = [service.assign(u).member_id for u in uids]
        self.assertEqual(ids, [f"BC-2026-00000{i}" for i in range(1, 6)])
        self.assertEqual(db.docs["member_id_counters/2026"]["lastSequence"], 5)

    def test_3_yearly_counter_reset(self):
        db, service = make({"a": {}, "b": {}, "c": {}},
                           {"a": utc(2026), "b": utc(2026), "c": utc(2027, 1, 1)})
        self.assertEqual(service.assign("a").member_id, "BC-2026-000001")
        self.assertEqual(service.assign("b").member_id, "BC-2026-000002")
        self.assertEqual(service.assign("c").member_id, "BC-2027-000001")
        self.assertEqual(db.docs["member_id_counters/2026"]["lastSequence"], 2)
        self.assertEqual(db.docs["member_id_counters/2027"]["lastSequence"], 1)

    def test_4_concurrent_registrations_get_distinct_ids(self):
        uids = [f"c{i}" for i in range(40)]
        db, service = make({u: {} for u in uids}, {u: utc(2026) for u in uids})
        results, errors = {}, []
        start = threading.Barrier(len(uids))

        def register(uid):
            start.wait()
            try:
                results[uid] = service.assign(uid).member_id
            except Exception as error:  # pragma: no cover - reported below
                errors.append(error)

        threads = [threading.Thread(target=register, args=(u,)) for u in uids]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(set(results.values())), len(uids))
        self.assertEqual(sorted(parse_member_id(i)[1] for i in results.values()),
                         list(range(1, len(uids) + 1)))
        self.assertEqual(db.docs["member_id_counters/2026"]["lastSequence"], len(uids))

    def test_4b_conflicting_commit_is_retried_not_duplicated(self):
        db, service = make({"a": {}, "b": {}}, {"a": utc(2026), "b": utc(2026)})
        # While "a" is mid-transaction, "b" registers and takes number 1.
        db.before_commit = lambda: service.assign("b")
        self.assertEqual(service.assign("a").member_id, "BC-2026-000002")
        self.assertEqual(user(db, "b")["memberId"], "BC-2026-000001")

    def test_5_retry_after_successful_assignment(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        first = service.assign("u1")
        commits = db.commits
        again = service.assign("u1")
        self.assertEqual(again.member_id, first.member_id)
        self.assertFalse(again.created)
        self.assertEqual(db.commits, commits)  # nothing written
        self.assertEqual(db.docs["member_id_counters/2026"]["lastSequence"], 1)

    def test_5b_same_user_racing_itself_gets_one_id(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        db.before_commit = lambda: service.assign("u1")
        self.assertEqual(service.assign("u1").member_id, "BC-2026-000001")
        self.assertEqual(db.docs["member_id_counters/2026"]["lastSequence"], 1)

    def test_6_existing_member_id_is_never_changed(self):
        db, service = make({"old": {"memberId": "BC-2025-000123", "registrationYear": 2025,
                                    "memberSequence": 123}}, {"old": utc(2026)})
        result = service.assign("old")
        self.assertEqual((result.member_id, result.created), ("BC-2025-000123", False))
        self.assertNotIn("member_id_counters/2026", db.docs)
        # Even inside the transaction (fast path skipped), it is kept.
        db.run(lambda tx: __import__("members.member_id", fromlist=["x"])
               .assign_in_transaction(tx, db, "old", utc(2026)))
        self.assertEqual(user(db, "old")["memberId"], "BC-2025-000123")

    def test_7_deleted_account_number_is_not_reused(self):
        db, service = make({"a": {}, "b": {}}, {"a": utc(2026), "b": utc(2026), "c": utc(2026)})
        service.assign("a")
        service.assign("b")
        db.delete("users/b")  # account deletion removes users/{uid} only
        db.put("users/c", {"uid": "c"})
        self.assertEqual(service.assign("c").member_id, "BC-2026-000003")
        self.assertEqual(db.docs["member_ids/BC-2026-000002"]["uid"], "b")

    def test_9_claimed_ids_are_skipped_if_the_counter_is_behind(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        # Counter wrongly lowered by hand; numbers 1-2 are already claimed.
        db.put("member_id_counters/2026", {"year": 2026, "lastSequence": 0})
        db.put("member_ids/BC-2026-000001", {"uid": "x"})
        db.put("member_ids/BC-2026-000002", {"uid": "y"})
        self.assertEqual(service.assign("u1").member_id, "BC-2026-000003")

    def test_9b_claim_taken_at_commit_aborts_instead_of_duplicating(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        db.before_commit = lambda: db.docs.__setitem__("member_ids/BC-2026-000001", {"uid": "x"})
        with self.assertRaises(AlreadyExists):
            service.assign("u1")
        self.assertNotIn("memberId", user(db, "u1"))  # nothing half-written
        self.assertNotIn("member_id_counters/2026", db.docs)

    def test_failed_assignment_writes_nothing(self):
        db, service = make({"nodate": {}})
        with self.assertRaises(RegistrationDateUnknown):
            service.assign("nodate")
        with self.assertRaises(UserNotFound):
            service.assign("ghost")
        self.assertEqual([p for p in db.docs if not p.startswith("users/")], [])
        self.assertNotIn("memberId", user(db, "nodate"))

    def test_year_full(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        db.put("member_id_counters/2026", {"year": 2026, "lastSequence": MAX_SEQUENCE})
        with self.assertRaises(YearFull):
            service.assign("u1")
        self.assertNotIn("memberId", user(db, "u1"))

    def test_registration_year_prefers_auth_time_over_created_at(self):
        db, service = make({"u1": {"createdAt": utc(2020)}}, {"u1": utc(2026)})
        self.assertEqual(service.assign("u1").member_id, "BC-2026-000001")
        db, service = make({"u2": {"createdAt": utc(2025)}})  # no Auth time
        self.assertEqual(service.assign("u2").member_id, "BC-2025-000001")

    def test_counter_is_never_lowered(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        db.put("member_id_counters/2026", {"year": 2026, "lastSequence": 41})
        self.assertEqual(service.assign("u1").member_id, "BC-2026-000042")
        self.assertEqual(db.docs["member_id_counters/2026"]["lastSequence"], 42)

    def test_skip_limit_fails_closed(self):
        db, service = make({"u1": {}}, {"u1": utc(2026)})
        for n in range(1, 60):
            db.put(f"member_ids/{format_member_id(2026, n)}", {"uid": "x"})
        with self.assertRaises(MemberIdError):
            service.assign("u1")
        self.assertNotIn("memberId", user(db, "u1"))


# --------------------------------------------------------------------------
# Backfill (8)
# --------------------------------------------------------------------------


class Backfill(unittest.TestCase):
    def test_8_backfill_plan_and_apply(self):
        users = {
            "has": {"memberId": "BC-2026-000001"},
            "admin": {"role": "admin"},
            "late": {}, "early": {}, "next_year": {}, "undated": {},
        }
        self.assertEqual([u for u, d in users.items() if needs_member_id(d)],
                         ["late", "early", "next_year", "undated"])
        self.assertTrue(needs_member_id(users["admin"], include_admins=True))

        candidates = [
            Candidate("late", utc(2026, 9), "auth"),
            Candidate("early", utc(2026, 2), "createdAt"),
            Candidate("next_year", utc(2027, 3), "auth"),
            Candidate("undated", None, "missing"),
        ]
        plan = plan_backfill(candidates, {"2026": 1})
        self.assertEqual([(p.uid, p.preview_id) for p in plan], [
            ("early", "BC-2026-000002"),  # continues after the existing 000001
            ("late", "BC-2026-000003"),
            ("next_year", "BC-2027-000001"),
            ("undated", None),  # skipped, listed explicitly
        ])
        self.assertIn("--fallback-year", plan[-1].note)
        plan = plan_backfill(candidates, {"2026": 1}, fallback_year=2025)
        self.assertEqual(plan[-1].preview_id, "BC-2025-000001")

        # --apply goes through the same transaction as registration.
        db, service = make({"has": users["has"], "early": {}, "late": {}})
        db.put("member_id_counters/2026", {"year": 2026, "lastSequence": 1})
        db.put("member_ids/BC-2026-000001", {"uid": "has"})
        for uid, when in (("early", utc(2026, 2)), ("late", utc(2026, 9)), ("has", utc(2026))):
            service.assign(uid, registered_at=when)
        self.assertEqual(user(db, "early")["memberId"], "BC-2026-000002")
        self.assertEqual(user(db, "late")["memberId"], "BC-2026-000003")
        self.assertEqual(user(db, "has")["memberId"], "BC-2026-000001")  # untouched
        # Running the backfill again changes nothing.
        commits = db.commits
        for uid in ("early", "late", "has"):
            self.assertFalse(service.assign(uid, registered_at=utc(2026)).created)
        self.assertEqual(db.commits, commits)


# --------------------------------------------------------------------------
# Endpoint (10: only the signed-in user's own ID, no client-chosen values)
# --------------------------------------------------------------------------


class Endpoint(unittest.TestCase):
    def setUp(self):
        self.db, self.service = make({"u1": {}, "nodate": {}}, {"u1": utc(2026)})
        app = FastAPI()
        app.include_router(member_router.router)
        member_router.configure(self.service)
        self.addCleanup(member_router.configure, None)
        self.client = TestClient(app)

    def post(self, uid=None, **kwargs):
        if uid is None:
            return self.client.post("/api/account/member-id", **kwargs)
        with mock.patch("auth.auth.verify_id_token", return_value={"uid": uid}):
            return self.client.post("/api/account/member-id",
                                    headers={"Authorization": "Bearer t"}, **kwargs)

    def test_requires_sign_in(self):
        self.assertEqual(self.post().status_code, 401)
        self.assertNotIn("memberId", user(self.db, "u1"))

    def test_assigns_once_and_ignores_client_values(self):
        response = self.post("u1", json={"memberId": "BC-2026-999999", "uid": "someone"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"memberId": "BC-2026-000001", "registrationYear": 2026,
                                           "memberSequence": 1, "created": True})
        again = self.post("u1")
        self.assertEqual(again.json()["memberId"], "BC-2026-000001")
        self.assertFalse(again.json()["created"])

    def test_errors(self):
        self.assertEqual(self.post("ghost").json()["code"], "registration_incomplete")
        self.assertEqual(self.post("nodate").json()["code"], "registration_date_unknown")
        member_router.configure(None)
        self.assertEqual(self.post("u1").status_code, 503)


if __name__ == "__main__":
    unittest.main()
