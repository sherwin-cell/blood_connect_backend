
import os
import json
import logging
from contextlib import asynccontextmanager

import firebase_admin

from network import force_ipv4_if_enabled

# Before any outbound HTTP: see network.py (slow NAT64 IPv6 on some routers).
force_ipv4_if_enabled()

from firebase_admin import credentials, firestore
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Import donor notification router
from routers.donor_notifications import router as donor_notifications_router
from notifications.config import Settings
from notifications.worker import NotificationWorker
from verification import router as face_verification
from account import router as account_router
from members import router as member_id_router
from files import router as files_router
from prc_stock import router as prc_stock_router
from appointments import router as appointments_router
from donations import router as donations_router
from donations.service import DonationService
from appointments.reminders import ReminderJob
from appointments.service import AppointmentService

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("blood_connect")

# Verification audit log (attempt counters only, no personal data; see
# verification/audit.py): logs/verification.log, ~5 MB x 5 backups. The
# console output above is unchanged. VERIFICATION_LOG_FILE overrides the
# path; an empty value turns the file off (the tests do this).
from verification.audit import configure_file_logging  # noqa: E402

_verification_log = os.getenv(
    "VERIFICATION_LOG_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "verification.log"))
if _verification_log:
    configure_file_logging(_verification_log)


# ------------------------------------------------------------------------------
# 1. Firebase Admin SDK Initialization
# ------------------------------------------------------------------------------

service_account_env = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")

if service_account_env:
    cert_dict = json.loads(service_account_env)
    cred = credentials.Certificate(cert_dict)

elif os.path.exists("serviceAccountKey.json"):
    cred = credentials.Certificate("serviceAccountKey.json")

else:
    cred = None


if cred and not firebase_admin._apps:
    firebase_admin.initialize_app(cred)


db = firestore.client() if cred else None


# ------------------------------------------------------------------------------
# 2. Notification worker (Firestore listeners -> notifications -> FCM)
# ------------------------------------------------------------------------------

notification_worker = None
reminder_job = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global notification_worker, reminder_job

    settings = Settings.from_env()
    if settings.enabled and db is not None:
        notification_worker = NotificationWorker(db, settings)
        notification_worker.start()
    elif settings.enabled:
        log.warning("Firebase credentials missing; notification worker not started.")

    # No request expiration job: the Official Workflow (section 2.3) ends a
    # request only as Fulfilled or Cancelled, each confirmed by PRC. The admin
    # portal flags requests past their needed-by date for PRC review.

    # Face matching for POST /api/verification/face.
    if db is not None:
        face_verification.configure(face_verification.build_service(db))
        account_router.configure(account_router.build_service(db))
        files_router.configure(files_router.build_service(db))
        prc_stock_router.configure(prc_stock_router.build_service(db))
        # Donor appointments (Official Workflow §3.3) and the day-before
        # reminder for confirmed ones.
        appointments_router.configure(AppointmentService(db))
        donations_router.configure(DonationService(db))
        reminder_job = ReminderJob(db)
        reminder_job.start()
        member_id_router.configure(member_id_router.build_service(db))
    else:
        log.warning("Firebase credentials missing; face verification and "
                    "account deletion disabled.")

    yield

    face_verification.configure(None)
    account_router.configure(None)
    files_router.configure(None)
    prc_stock_router.configure(None)
    appointments_router.configure(None)
    donations_router.configure(None)
    if reminder_job is not None:
        reminder_job.stop()
    member_id_router.configure(None)
    if notification_worker is not None:
        notification_worker.stop()


# ------------------------------------------------------------------------------
# 3. FastAPI Setup
# ------------------------------------------------------------------------------

app = FastAPI(
    lifespan=lifespan,
    title="Blood-Connect API",
    description=(
        "Backend API for Blood-Connect. Also runs the notification worker, "
        "which turns Firestore events into in-app notifications and FCM pushes."
    ),
    version="2.2.0"
)

# The PRC admin portal (blood-connect-admin) calls the API from the browser.
# Comma-separated origins; set ADMIN_CORS_ORIGINS to the deployed portal URL.
# The mobile app is not a browser and needs no CORS.
admin_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "ADMIN_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=admin_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
)

# ------------------------------------------------------------------------------
# 4. Register API Routers
# ------------------------------------------------------------------------------

# Deprecated: the notification worker now sends donor approval/rejection
# notifications automatically. Kept so older admin builds do not error.
# POST /api/donors/notify-status
app.include_router(donor_notifications_router)

# POST /api/verification/face (Firebase ID token required)
app.include_router(face_verification.router)

# DELETE /api/account (Firebase ID token from a recent sign-in required)
# DELETE /api/admin/users/{uid} (PRC admin's Firebase ID token required)
app.include_router(account_router.router)

# POST /api/account/member-id (Firebase ID token): the caller's Member ID,
# assigned on first call (members/member_id.py)
app.include_router(member_id_router.router)

# POST /api/files/{id_front|id_back|brf}, GET /api/files/view, GET /api/files/content
# (Firebase ID token)
app.include_router(files_router.router)

# POST /api/admin/requests/{request_id}/prc-stock (admin portal)
app.include_router(prc_stock_router.router)
app.include_router(appointments_router.router)
app.include_router(donations_router.router)


# ------------------------------------------------------------------------------
# 4b. Health Check Endpoints
# ------------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "service": "Blood-Connect API",
        "notificationWorker": (
            notification_worker.status() if notification_worker else "disabled"
        ),
    }


@app.get("/", tags=["System"])
def root():
    return {
        "message": "Blood-Connect API is running!",
        "version": "2.1.0"
    }


# ------------------------------------------------------------------------------
# 5. Legacy identity verification endpoint (removed)
# ------------------------------------------------------------------------------

@app.post("/api/verify", tags=["Identity Verification"], status_code=status.HTTP_410_GONE)
def verify_identity_removed():
    """Removed: it trusted a match result sent by the app.

    Use POST /api/verification/face, which runs the match on the server.
    """
    return JSONResponse(
        status_code=status.HTTP_410_GONE,
        content={
            "detail": "This endpoint was removed. Use POST /api/verification/face.",
            "replacement": "/api/verification/face",
        },
    )
