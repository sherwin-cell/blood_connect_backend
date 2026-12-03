"""POST /api/donations/respond (donor app): assign the caller's available
donation to a matching approved request (Official Workflow §4.4)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from auth import verify_firebase_token

from .service import DonationService

router = APIRouter(prefix="/api/donations", tags=["Donations"])
_service: Optional[DonationService] = None


class RespondBody(BaseModel):
    donationId: str
    requestId: str


def configure(service: Optional[DonationService]) -> None:
    global _service
    _service = service


def get_service() -> DonationService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Donations are not configured.")
    return _service


@router.post("/respond")
def respond(body: RespondBody, uid: str = Depends(verify_firebase_token),
            service: DonationService = Depends(get_service)):
    outcome = service.respond(uid, body.donationId, body.requestId)
    return JSONResponse(status_code=outcome.status, content={"message": outcome.message})
