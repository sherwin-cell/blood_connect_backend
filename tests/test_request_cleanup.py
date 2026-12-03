"""notifications/request_cleanup.py: a deleted blood request leaves nothing
behind for donors (summary removed, open offers closed), and the donor is
told the request is no longer available."""

import unittest

from notifications import content, request_cleanup


class _Snap:
    def __init__(self, store, path):
        self._store, self._path = store, path
        self.id = path.split("/")[-1]
        self.reference = _Ref(store, path)

    @property
    def exists(self):
        return self._path in self._store

    def to_dict(self):
        return dict(self._store.get(self._path) or {})


class _Collection:
    def __init__(self, store, path):
        self._store, self._path = store, path

    @property
    def parent(self):
        """The document this subcollection belongs to (None at the top)."""
        return _Ref(self._store, self._path.rsplit("/", 1)[0]) if "/" in self._path else None

    def document(self, doc_id):
        return _Ref(self._store, f"{self._path}/{doc_id}")

    def stream(self):
        depth = self._path.count("/") + 1
        return [_Snap(self._store, p) for p in sorted(self._store)
                if p.startswith(self._path + "/") and p.count("/") == depth]


class _Ref:
    def __init__(self, store, path):
        self._store, self.path = store, path
        self.id = path.split("/")[-1]

    @property
    def parent(self):
        return _Collection(self._store, self.path.rsplit("/", 1)[0])

    def get(self):
        return _Snap(self._store, self.path)

    def delete(self):
        self._store.pop(self.path, None)

    def update(self, fields):
        self._store[self.path] = {**self._store[self.path], **fields}

    def collection(self, name):
        return _Collection(self._store, f"{self.path}/{name}")


class _Group:
    def __init__(self, store, name):
        self._store, self._name = store, name

    def stream(self):
        return [_Snap(self._store, p) for p in sorted(self._store)
                if len(p.split("/")) >= 2 and p.split("/")[-2] == self._name]


class _Db:
    def __init__(self, store):
        self.store = store

    def collection(self, name):
        return _Collection(self.store, name)

    def collection_group(self, name):
        return _Group(self.store, name)


def _db(**docs):
    return _Db(dict(docs))


class CleanupDeletedRequest(unittest.TestCase):
    def test_removes_summary_and_closes_open_offers(self):
        db = _db(**{
            "request_summaries/r1": {"status": "approved", "acceptingOffers": True},
            "blood_requests/r1/offers/o1": {"status": "pending"},
            "blood_requests/r1/offers/o2": {"status": "approved"},
            "blood_requests/r1/offers/o3": {"status": "donated"},
        })
        result = request_cleanup.cleanup_deleted_request(db, "r1")
        self.assertEqual(result, {"requestExists": False, "summaryRemoved": True, "offersClosed": 2})
        self.assertNotIn("request_summaries/r1", db.store)
        self.assertEqual(db.store["blood_requests/r1/offers/o1"]["rejectionReason"], "request_removed")
        self.assertEqual(db.store["blood_requests/r1/offers/o2"]["status"], "rejected")
        self.assertEqual(db.store["blood_requests/r1/offers/o3"]["status"], "donated")  # history kept

    def test_does_nothing_while_the_request_exists(self):
        db = _db(**{
            "blood_requests/r1": {"status": "approved"},
            "request_summaries/r1": {"status": "approved"},
            "blood_requests/r1/offers/o1": {"status": "pending"},
        })
        result = request_cleanup.cleanup_deleted_request(db, "r1")
        self.assertTrue(result["requestExists"])
        self.assertIn("request_summaries/r1", db.store)
        self.assertEqual(db.store["blood_requests/r1/offers/o1"]["status"], "pending")

    def test_start_up_sweep_finds_orphan_summaries_and_offers(self):
        db = _db(**{
            "blood_requests/live": {"status": "approved"},
            "request_summaries/live": {"status": "approved"},
            "request_summaries/gone": {"status": "approved"},
            "blood_requests/gone2/offers/o1": {"status": "pending"},
        })
        self.assertEqual(request_cleanup.sweep_orphans(db), 2)
        self.assertIn("request_summaries/live", db.store)
        self.assertNotIn("request_summaries/gone", db.store)
        self.assertEqual(db.store["blood_requests/gone2/offers/o1"]["rejectionReason"], "request_removed")


class DonorIsTold(unittest.TestCase):
    def test_wording(self):
        title, message = content.offer_rejected({"rejectionReason": "request_removed", "requestBloodType": "A+"})
        self.assertEqual(title, "Request no longer available")
        self.assertIn("You don't need to go to PRC", message)


if __name__ == "__main__":
    unittest.main()
