"""Selfie face-detection cutoff (2026-11-29): selfies need YuNet confidence
>= 0.60 (was 0.80); the ID photo keeps 0.80. Detection only decides whether a
face is there. Whether it is the ID holder is still decided by the SFace match
score against FACE_MATCH_THRESHOLD (0.363), unchanged, with the same 3-failure
/ 24-hour face lock.

These tests run the REAL OpenCvSFaceMatcher code path (pick the face, apply
the cutoff, align, embed, compare) with a scripted detector and recognizer in
place of the ONNX models, so each detection confidence and match score is
exact. Run: python -m unittest discover tests
"""

import os
import unittest
from datetime import timedelta
from unittest import mock

import numpy as np

from tests.test_face_verification import NOW, SETTINGS, UID, FakeStore, ID_URL, jpeg, make
from verification import router as face_router
from verification.config import FaceVerificationSettings
from verification.matcher import (
    DEFAULT_ID_DETECTION_SCORE,
    DEFAULT_SELFIE_DETECTION_SCORE,
    NoFaceFound,
    OpenCvSFaceMatcher,
    pick_face,
)
from verification.service import Code

# Different widths tell the scripted detector which image it was given.
SELFIE = jpeg(200, 200)
ID_IMAGE = jpeg(300, 200)
SELFIE_WIDTH, ID_WIDTH = 200, 300


def face_row(score, w=120.0, h=150.0):
    """One YuNet row: x, y, w, h, 5 landmarks (x, y), score."""
    return [10.0, 10.0, w, h] + [0.0] * 10 + [score]


class ScriptedDetector:
    """Stands in for cv2.FaceDetectorYN: returns the rows set for each image."""

    def __init__(self, selfie_rows, id_rows):
        self.rows = {SELFIE_WIDTH: selfie_rows, ID_WIDTH: id_rows}
        self.width = None

    def setInputSize(self, size):
        self.width = size[0]

    def detect(self, image):
        rows = self.rows[self.width]
        return 1, (np.array(rows, dtype=np.float32) if rows else None)


class ScriptedRecognizer:
    """Stands in for cv2.FaceRecognizerSF: match() returns the scripted score."""

    def __init__(self, score):
        self.score = score
        self.matches = 0

    def alignCrop(self, image, face):
        return face

    def feature(self, aligned):
        return np.array(aligned, dtype=np.float32)

    def match(self, a, b, mode):
        self.matches += 1
        return self.score


def scripted_matcher(selfie_score, match_score, id_score=0.95,
                     selfie_rows=None) -> tuple[OpenCvSFaceMatcher, ScriptedRecognizer]:
    """A real OpenCvSFaceMatcher with the default cutoffs (ID 0.8, selfie 0.6)."""
    matcher = OpenCvSFaceMatcher(SETTINGS.models_dir)
    recognizer = ScriptedRecognizer(match_score)
    rows = selfie_rows if selfie_rows is not None else (
        [] if selfie_score is None else [face_row(selfie_score)])
    matcher._detector = ScriptedDetector(rows, [face_row(id_score)])
    matcher._recognizer = recognizer  # _load() is skipped once these are set
    return matcher, recognizer


def verify(selfie_score, match_score, store=None, **kwargs):
    matcher, recognizer = scripted_matcher(selfie_score, match_score, **kwargs)
    service, store, _, _ = make(store=store, matcher=matcher, fetch=lambda url: ID_IMAGE)
    return service.verify(UID, SELFIE), store, recognizer


class Cutoffs(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(DEFAULT_SELFIE_DETECTION_SCORE, 0.6)
        self.assertEqual(DEFAULT_ID_DETECTION_SCORE, 0.8)  # the ID photo is unchanged
        settings = FaceVerificationSettings()
        self.assertEqual(settings.selfie_detection_score_threshold, 0.6)
        self.assertEqual(settings.detection_score_threshold, 0.8)
        # Match threshold and face lock unchanged.
        self.assertEqual(settings.threshold, 0.363)
        self.assertEqual((settings.max_failed_attempts, settings.lockout_hours), (3, 24))

    def test_environment_defaults_and_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in ("FACE_SELFIE_DETECTION_SCORE_THRESHOLD", "FACE_DETECTION_SCORE_THRESHOLD",
                        "FACE_MATCH_THRESHOLD"):
                os.environ.pop(key, None)
            settings = FaceVerificationSettings.from_env()
            self.assertEqual((settings.selfie_detection_score_threshold,
                              settings.detection_score_threshold, settings.threshold),
                             (0.6, 0.8, 0.363))
        with mock.patch.dict(os.environ, {"FACE_SELFIE_DETECTION_SCORE_THRESHOLD": "0.7"}):
            self.assertEqual(FaceVerificationSettings.from_env().selfie_detection_score_threshold,
                             0.7)

    def test_the_backend_builds_its_matcher_with_both_cutoffs(self):
        settings = FaceVerificationSettings(detection_score_threshold=0.8,
                                            selfie_detection_score_threshold=0.6)
        with mock.patch.object(face_router, "OpenCvSFaceMatcher") as matcher_class, \
                mock.patch.object(face_router, "OpenCvTextReader"), \
                mock.patch.object(face_router, "FirestoreVerificationStore"), \
                mock.patch.object(face_router, "build_private_storage", return_value=None):
            face_router.build_service(db=object(), settings=settings)
        matcher_class.assert_called_once_with(settings.models_dir, 0.8, 0.6)


class PickFace(unittest.TestCase):
    def test_selfie_confidences_078_and_079_are_used(self):
        for score in (0.78, 0.79):
            self.assertIsNotNone(pick_face(np.array([face_row(score)]), 0.6), score)

    def test_exactly_060_is_used(self):
        self.assertIsNotNone(pick_face(np.array([face_row(0.60)], dtype=np.float32), 0.6))

    def test_below_060_is_not_a_face(self):
        for score in (0.59, 0.4, 0.0):
            self.assertIsNone(pick_face(np.array([face_row(score)]), 0.6), score)

    def test_no_detections(self):
        self.assertIsNone(pick_face(None, 0.6))
        self.assertIsNone(pick_face(np.zeros((0, 15)), 0.6))

    def test_the_largest_usable_face_is_the_subject(self):
        faces = np.array([face_row(0.95, w=40, h=50),     # small ghost photo
                          face_row(0.70, w=200, h=240),   # the subject
                          face_row(0.50, w=400, h=400)])  # below the cutoff: ignored
        self.assertEqual(float(pick_face(faces, 0.6)[2]), 200.0)

    def test_the_id_cutoff_still_refuses_079(self):
        self.assertIsNone(pick_face(np.array([face_row(0.79)]), 0.8))


class MatcherCutoffs(unittest.TestCase):
    """The real matcher code with scripted models."""

    def test_selfie_at_079_is_compared(self):
        matcher, recognizer = scripted_matcher(0.79, 0.58)
        self.assertAlmostEqual(matcher.compare(ID_IMAGE, SELFIE).score, 0.58)
        self.assertEqual(recognizer.matches, 1)

    def test_selfie_below_060_is_no_face_and_never_compared(self):
        matcher, recognizer = scripted_matcher(0.59, 0.99)
        with self.assertRaises(NoFaceFound) as caught:
            matcher.compare(ID_IMAGE, SELFIE)
        self.assertEqual(caught.exception.which, "selfie")
        self.assertEqual(recognizer.matches, 0)

    def test_the_id_photo_keeps_the_080_cutoff(self):
        matcher, recognizer = scripted_matcher(0.95, 0.99, id_score=0.79)
        with self.assertRaises(NoFaceFound) as caught:
            matcher.compare(ID_IMAGE, SELFIE)
        self.assertEqual(caught.exception.which, "id")
        self.assertEqual(recognizer.matches, 0)

    def test_the_id_check_face_test_keeps_the_080_cutoff(self):
        matcher, _ = scripted_matcher(0.95, 0.99, id_score=0.79)
        with self.assertRaises(NoFaceFound):
            matcher.check_face(ID_IMAGE, "id")
        matcher, _ = scripted_matcher(0.95, 0.99, id_score=0.80)
        matcher.check_face(ID_IMAGE, "id")  # no exception

    def test_the_detector_keeps_candidates_below_the_selfie_cutoff(self):
        # pick_face applies the exact cutoff; the detector must not drop 0.60 first.
        self.assertLess(OpenCvSFaceMatcher(SETTINGS.models_dir)._score_threshold, 0.6)


class SelfieVerification(unittest.TestCase):
    """POST /face end to end (service + real matcher code, scripted models)."""

    def assert_verified(self, outcome, store):
        self.assertEqual((outcome.status, outcome.code, outcome.passed),
                         (200, Code.VERIFIED, True))
        self.assertIs(store.users[UID].get("faceVerified"), True)

    def assert_not_verified(self, store):
        self.assertIsNot(store.users[UID].get("faceVerified"), True)

    def test_confidence_078_and_079_with_a_matching_face_verify(self):
        # The two real selfies refused on 2026-11-29 scored 0.79 and 0.78;
        # the same person's face matched the ID at 0.584.
        for score in (0.78, 0.79):
            outcome, store, recognizer = verify(score, 0.584)
            self.assert_verified(outcome, store)
            self.assertEqual(recognizer.matches, 1, score)

    def test_confidence_exactly_060_is_compared(self):
        outcome, store, recognizer = verify(0.60, 0.5)
        self.assert_verified(outcome, store)
        self.assertEqual(recognizer.matches, 1)

    def test_confidence_below_060_is_no_face_counted_and_never_compared(self):
        outcome, store, recognizer = verify(0.59, 0.99)
        self.assertEqual((outcome.status, outcome.code), (422, Code.NO_FACE_IN_SELFIE))
        self.assertEqual(recognizer.matches, 0)
        self.assertEqual(store.quota[UID]["failedAttempts"], 1)
        self.assert_not_verified(store)

    def test_no_face_at_all_never_verifies(self):
        outcome, store, recognizer = verify(None, 0.99)
        self.assertEqual(outcome.code, Code.NO_FACE_IN_SELFIE)
        self.assertEqual(recognizer.matches, 0)
        self.assert_not_verified(store)

    def test_a_detected_face_that_does_not_match_the_id_fails_and_counts(self):
        # A lower detection cutoff never lowers the match threshold.
        for score in (0.60, 0.79, 0.99):
            outcome, store, _ = verify(score, 0.20)
            self.assertEqual((outcome.status, outcome.code, outcome.passed),
                             (200, Code.NOT_MATCHED, False), score)
            self.assertEqual(store.quota[UID]["failedAttempts"], 1)
            self.assert_not_verified(store)

    def test_the_match_threshold_is_still_exactly_0363(self):
        outcome, store, _ = verify(0.79, 0.363)
        self.assert_verified(outcome, store)
        outcome, store, _ = verify(0.79, 0.3629)
        self.assertEqual(outcome.code, Code.NOT_MATCHED)
        self.assert_not_verified(store)

    def test_three_non_matching_faces_lock_face_verification_for_24_hours(self):
        store = FakeStore(submission={"frontIdImageUrl": ID_URL})
        outcomes = []
        for _ in range(3):
            outcome, store, _ = verify(0.79, 0.20, store=store)
            outcomes.append(outcome)
        self.assertEqual([o.attempts_remaining for o in outcomes[:2]], [2, 1])
        self.assertEqual((outcomes[2].status, outcomes[2].code), (429, Code.ATTEMPT_LIMIT))
        self.assertEqual(outcomes[2].extra["lockedUntil"],
                         (NOW + timedelta(hours=24)).isoformat())
        # Locked: even a matching face is refused before it is compared.
        outcome, store, recognizer = verify(0.79, 0.99, store=store)
        self.assertEqual((outcome.status, outcome.code), (429, Code.ATTEMPT_LIMIT))
        self.assertEqual(recognizer.matches, 0)
        self.assert_not_verified(store)

    def test_a_successful_verification_resets_the_face_counter(self):
        store = FakeStore(submission={"frontIdImageUrl": ID_URL})
        for _ in range(2):
            outcome, store, _ = verify(0.79, 0.20, store=store)
        self.assertEqual(store.quota[UID]["failedAttempts"], 2)
        outcome, store, _ = verify(0.78, 0.584, store=store)
        self.assert_verified(outcome, store)
        self.assertEqual(store.quota[UID]["failedAttempts"], 0)
        self.assertIsNone(store.quota[UID]["lockedUntil"])

    def test_the_id_attempt_counter_is_untouched(self):
        store = FakeStore(submission={"frontIdImageUrl": ID_URL})
        for score in (0.59, 0.79):
            _, store, _ = verify(score, 0.20, store=store)
        self.assertEqual(store.id_lock, {})


if __name__ == "__main__":
    unittest.main()
