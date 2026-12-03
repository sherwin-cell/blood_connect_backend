"""POST /api/appointments/book and POST /api/appointments/cancel (donor app)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from auth import verify_firebase_token

from .service import AppointmentService

router = APIRouter(prefix="/api/appointments", tags=["Appointments"])
_service: Optional[AppointmentService] = None


class BookBody(BaseModel):
    # Optional: without it the donor books a visit and PRC's confirmation
    # sets the day (the current app flow).
    slotId: Optional[str] = None


def configure(service: Optional[AppointmentService]) -> None:
    global _service
    _service = service


def get_service() -> AppointmentService:
    if _service is None:
        raise HTTPException(status_code=503, detail="Appointments are not configured.")
    return _service


def _reply(outcome):
    return JSONResponse(
        status_code=outcome.status,
        content={"message": outcome.message, **({"appointment": outcome.appointment} if outcome.appointment else {})},
    )


@router.post("/book")
def book(body: Optional[BookBody] = None, uid: str = Depends(verify_firebase_token),
         service: AppointmentService = Depends(get_service)):
    """Book a place in one of PRC's open slots. PRC confirms it."""
    return _reply(service.book(uid, body.slotId if body else None))


@router.post("/cancel")
def cancel(uid: str = Depends(verify_firebase_token),
           service: AppointmentService = Depends(get_service)):
    """Cancel the caller's booking before it starts (the place is freed)."""
    return _reply(service.cancel(uid))
