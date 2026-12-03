"""POST /api/account/member-id"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from firebase_admin import auth

from auth import verify_firebase_token

from .member_id import (
    MemberIdError,
    MemberIdService,
    RegistrationDateUnknown,
    UserNotFound,
    YearFull,
)

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/account", tags=["Account"])

_service: Optional[MemberIdService] = None


def auth_created_at(uid: str) -> Optional[datetime]:
    """When the Firebase Auth account was created: the trusted registration
    time (users/{uid}.createdAt is written by the app)."""
    try:
        millis = auth.get_user(uid).user_metadata.creation_timestamp
    except Exception:
        log.warning("Could not read the Auth creation time of %s", uid, exc_info=True)
        return None
    return datetime.fromtimestamp(millis / 1000, tz=timezone.utc) if millis else None


def build_service(db) -> MemberIdService:
    return MemberIdService(db, auth_created_at=auth_created_at)


def configure(service: Optional[MemberIdService]) -> None:
    global _service
    _service = service


def get_service() -> MemberIdService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Member IDs are not available.")
    return _service


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


@router.post("/member-id")
def assign_member_id(
    uid: str = Depends(verify_firebase_token),
    service: MemberIdService = Depends(get_service),
):
    """Return the caller's Member ID, assigning one if they have none yet.

    Only for the signed-in user's own account; safe to call repeatedly.
    """
    try:
        assignment = service.assign(uid)
    except UserNotFound:
        return _error(409, "registration_incomplete",
                      "Finish creating your account before a Member ID is assigned.")
    except RegistrationDateUnknown:
        return _error(409, "registration_date_unknown",
                      "Your Member ID will be assigned by PRC.")
    except YearFull:
        log.error("Member ID sequence full for this year (uid %s)", uid)
        return _error(503, "member_ids_exhausted",
                      "Member IDs are not available right now. Please contact PRC.")
    except MemberIdError as error:
        log.error("Member ID assignment for %s failed: %s", uid, error)
        return _error(503, "member_id_unavailable",
                      "Your Member ID could not be assigned right now. It will be retried.")
    except Exception:
        log.exception("Member ID assignment for %s failed", uid)
        return _error(503, "member_id_unavailable",
                      "Your Member ID could not be assigned right now. It will be retried.")
    if assignment.created:
        log.info("Assigned Member ID %s to %s", assignment.member_id, uid)
    return JSONResponse(status_code=200, content=assignment.body())
