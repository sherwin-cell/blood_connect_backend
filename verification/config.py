"""Face verification settings, read from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from notifications.config import _int

ROOT = Path(__file__).resolve().parent.parent

# SFace's published cosine-similarity threshold for "same person".
DEFAULT_THRESHOLD = 0.363

# A reserved attempt (ID check or face step) still "pending" after this many
# minutes belongs to a request that never finished (crash, lost connection,
# a release that kept failing): it is treated as released, not counted.
DEFAULT_RESERVATION_EXPIRY_MINUTES = 5


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class FaceVerificationSettings:
    # Cosine similarity at or above this passes (SFace scores roughly -1..1).
    threshold: float = DEFAULT_THRESHOLD
    # FACE verification: failed face attempts (no match, or no face in the
    # selfie) before face verification is locked, and for how long.
    max_failed_attempts: int = 3
    lockout_hours: int = 24
    # ID verification: unsuccessful ID checks (unreadable ID or ID number, ID
    # does not match the profile) before ID verification is locked, and for
    # how long. Independent of the face lock above.
    id_max_failed_attempts: int = 3
    id_lockout_hours: int = 24
    # Pending reservations older than this are treated as released.
    reservation_expiry_minutes: int = DEFAULT_RESERVATION_EXPIRY_MINUTES
    max_selfie_bytes: int = 5 * 1024 * 1024
    max_id_image_bytes: int = 10 * 1024 * 1024
    # ID photos must come from our own Cloudinary account.
    cloudinary_cloud_name: str = "dlk8chosr"
    cloudinary_api_key: str = ""
    cloudinary_api_secret: str = ""
    cloudinary_folder: str = "face_verifications"
    # Private uploads (ID photos, Blood Request Forms): see files/.
    private_folder: str = "blood_connect_private"
    # YuNet detection confidence needed to accept a face (0..1).
    # YuNet confidence needed for a face on the ID photo (unchanged) and in
    # the selfie (lowered 2026-11-29). Detection only; the match decision is
    # `threshold` above.
    detection_score_threshold: float = 0.8
    selfie_detection_score_threshold: float = 0.6
    models_dir: Path = ROOT / "models"

    @property
    def allowed_image_prefix(self) -> str:
        return f"https://res.cloudinary.com/{self.cloudinary_cloud_name}/"

    @property
    def can_upload(self) -> bool:
        return bool(self.cloudinary_api_key and self.cloudinary_api_secret)

    @staticmethod
    def from_env() -> "FaceVerificationSettings":
        return FaceVerificationSettings(
            threshold=_float("FACE_MATCH_THRESHOLD", DEFAULT_THRESHOLD),
            max_failed_attempts=max(_int("FACE_MATCH_MAX_FAILED_ATTEMPTS", 3), 1),
            lockout_hours=max(_int("FACE_MATCH_LOCKOUT_HOURS", 24), 1),
            id_max_failed_attempts=max(_int("ID_CHECK_MAX_FAILED_ATTEMPTS", 3), 1),
            id_lockout_hours=max(_int("ID_CHECK_LOCKOUT_HOURS", 24), 1),
            reservation_expiry_minutes=max(_int("ATTEMPT_RESERVATION_EXPIRY_MINUTES",
                                                DEFAULT_RESERVATION_EXPIRY_MINUTES), 1),
            cloudinary_cloud_name=os.getenv("CLOUDINARY_CLOUD_NAME", "dlk8chosr").strip(),
            cloudinary_api_key=os.getenv("CLOUDINARY_API_KEY", "").strip(),
            cloudinary_api_secret=os.getenv("CLOUDINARY_API_SECRET", "").strip(),
            cloudinary_folder=os.getenv("CLOUDINARY_FACE_FOLDER", "face_verifications").strip(),
            private_folder=os.getenv("CLOUDINARY_PRIVATE_FOLDER", "blood_connect_private").strip()
            or "blood_connect_private",
            detection_score_threshold=_float("FACE_DETECTION_SCORE_THRESHOLD", 0.8),
            selfie_detection_score_threshold=_float("FACE_SELFIE_DETECTION_SCORE_THRESHOLD",
                                                    0.6),
            models_dir=Path(os.getenv("FACE_MODELS_DIR", str(ROOT / "models"))),
        )
