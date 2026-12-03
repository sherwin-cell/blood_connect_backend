"""Status values, notification types and routes.

Status values must match blood_connect/lib/core/constants/statuses.dart and
blood-connect-admin/src/constants/statuses.js.
"""

from datetime import timedelta, timezone

# Philippines time (UTC+8, no daylight saving). PRC stores
# nextEligibleDonationDate as a YYYY-MM-DD date in this timezone.
PH_TZ = timezone(timedelta(hours=8))


class RequestStatus:
    PENDING = "pending"
    APPROVED = "approved"
    ACTIVE = "active"  # legacy alias of approved (older requests; the admin portal now writes "approved")
    MATCHED = "matched"
    # PRC confirmed blood is ready for release (Step 4); still open.
    READY_FOR_PICKUP = "ready_for_pickup"
    # The requester asked to cancel; PRC is reviewing (Official Workflow
    # §2.3). cancellationRequest.previousStatus holds the status to restore
    # if PRC declines. Becomes cancelled only after PRC confirms.
    CANCELLATION_REQUESTED = "cancellation_requested"
    FULFILLED = "fulfilled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"

    OPEN = (APPROVED, ACTIVE)


class OfferStatus:
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"
    DONATED = "donated"
    LEGACY_ACCEPTED = "accepted"

    ACTIVE = (PENDING, APPROVED, LEGACY_ACCEPTED)


class DonorStatus:
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    # Donor application cancellation (Official Workflow §3.2, W12).
    CANCELLATION_REQUESTED = "cancellation_requested"
    CANCELLED = "cancelled"


class IdVerificationStatus:
    APPROVED = "approved"
    REJECTED = "rejected"


# Placeholder participant used by PRC support chats; not a real user.
PRC_SUPPORT_ID = "prc_support_admin"

# FCM topic every app install subscribes to.
ANNOUNCEMENTS_TOPIC = "announcements"
# App screen an announcement push opens (lib/core/services/notification_router.dart).
ANNOUNCEMENTS_ROUTE = "announcements"

# Android channel created by the mobile app (PushNotificationService).
ANDROID_CHANNEL_ID = "blood_connect_notifications"


class NotificationType:
    """Values stored in notifications/{id}.type."""

    DONOR_APPLICATION_APPROVED = "donor_application_approved"
    DONOR_APPLICATION_REJECTED = "donor_application_rejected"
    # PRC decided the applicant's cancellation request (W12).
    DONOR_CANCELLATION_APPROVED = "donor_cancellation_approved"
    DONOR_CANCELLATION_DECLINED = "donor_cancellation_declined"
    # PRC decided an active donor's request to stop being a donor.
    DONOR_WITHDRAWAL_APPROVED = "donor_withdrawal_approved"
    DONOR_WITHDRAWAL_DECLINED = "donor_withdrawal_declined"
    DONATION_RECORDED = "donation_recorded"
    # PRC confirmed the donation available for matching (§4.3), or not usable.
    DONATION_AVAILABLE = "donation_available"
    DONATION_NOT_USABLE = "donation_not_usable"
    OFFER_NOT_USED = "offer_not_used"
    DONOR_SCREENING_RESULT = "donor_screening_result"
    # Day-before reminder for a confirmed appointment (appointments/reminders.py).
    DONOR_APPOINTMENT_REMINDER = "donor_appointment_reminder"
    DONOR_APPOINTMENT = "donor_appointment"
    ID_VERIFICATION_APPROVED = "id_verification_approved"
    ID_VERIFICATION_REJECTED = "id_verification_rejected"

    REQUEST_SUBMITTED = "request_submitted"
    REQUEST_APPROVED = "request_approved"
    REQUEST_REJECTED = "request_rejected"
    REQUEST_FULFILLED = "request_fulfilled"
    # Legacy: requests expired by the removed expiration job. Nothing sets
    # status=expired now (Official Workflow section 2.3).
    REQUEST_EXPIRED = "request_expired"
    # The requester's cancellation request after PRC committed blood (X2).
    REQUEST_CANCELLATION_APPROVED = "request_cancellation_approved"
    REQUEST_CANCELLATION_DECLINED = "request_cancellation_declined"
    REQUEST_OPEN = "request_open"  # to matching donors
    REQUEST_CLOSED_FOR_DONOR = "request_closed_for_donor"
    # PRC reserved units from its own blood bank (POST /api/admin/requests/{id}/prc-stock).
    PRC_STOCK_AVAILABLE = "prc_stock_available"
    # Step 4, one per fulfillmentLog entry on the request (admin portal).
    REQUEST_READY_FOR_PICKUP = "request_ready_for_pickup"
    REQUEST_PICKUP_EXTENDED = "request_pickup_extended"
    REQUEST_UNITS_RELEASED = "request_units_released"
    REQUEST_STOCK_RETURNED = "request_stock_returned"
    # PRC took back Ready for Pickup after the requester did not show up.
    REQUEST_NO_LONGER_READY = "request_no_longer_ready"

    OFFER_RECEIVED = "offer_received"  # to requester
    OFFER_CONFIRMED_FOR_REQUESTER = "offer_confirmed_for_requester"
    OFFER_APPROVED = "offer_approved"  # to donor
    OFFER_REJECTED = "offer_rejected"
    OFFER_DONATED = "offer_donated"

    CHAT_MESSAGE = "chat_message"
    ANNOUNCEMENT = "announcement"


class Route:
    """Where the mobile app opens a tapped notification (notifications/{id}.route)."""

    ACTIVITY = "activity"  # Activity tab: own requests and donor application
    REQUEST = "request"  # donor-facing request details (needs requestId)
    REQUEST_OFFERS = "request_offers"  # requester's offers list (needs requestId)
    MY_OFFERS = "my_offers"  # donor's "My donation offers"
    CHAT = "chat"  # chat room (needs chatId)
    HOME = "home"
    BLOOD_REQUESTS = "blood_requests"  # donor's matched Blood Requests list
