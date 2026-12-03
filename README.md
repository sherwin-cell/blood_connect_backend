# blood_connect_backend

FastAPI service for Blood-Connect. It also runs the **notification worker**:
Firestore listeners that turn app events into in-app notifications and FCM
push notifications. The project is on the Firebase Spark plan, so this worker
replaces Cloud Functions.

## How notifications work

```
admin app / mobile app write Firestore as usual
        │
        ▼
Firestore listeners (notifications/worker.py)
        │  detect events (notifications/events.py)
        ▼
notifications/{type}_{eventKey}_{uid}   ◄── mobile NotificationsScreen
        │  pushStatus: "pending"
        ▼
delivery loop (notifications/delivery.py)
        │  FCM to users/{uid}/fcm_tokens, deletes expired tokens
        ▼
pushStatus: sent | partial | failed | no_tokens | expired | unknown
```

| Event | Recipient | `route` |
|---|---|---|
| Donor application approved / rejected | applicant | `activity` |
| Donor appointment scheduled or changed | donor | `activity` |
| ID verification approved / rejected | user | `activity` |
| Blood request submitted / rejected | requester | `activity` |
| Blood request approved (`active`) | requester | `request_offers` |
| Blood request approved | matching donors nearby | `request` |
| Request fulfilled | requester; donors with active offers | `activity` / `my_offers` |
| Request cancelled | donors with active offers | `my_offers` |
| New offer | requester | `request_offers` |
| Offer approved by PRC | donor and requester | `my_offers` / `request_offers` |
| Offer rejected / donated | donor | `my_offers` |
| New chat message | other participants | `chat` |
| Announcement published | everyone (FCM topic `announcements`) | `home` |

### Notification record

`notifications/{id}`: `userId`, `title`, `message`, `type`, `route`, `isRead`,
`timestamp`, and when relevant `requestId`, `offerId`, `chatId`, `chatName`.
Delivery adds `pushStatus`, `sentCount`, `failedCount`, `prunedTokenCount`,
`pushedAt`. Users may only change `isRead` and `readAt` (see firestore.rules).

The document id is built from the event and the recipient, and records are
written with `create()`, so the same event can never notify a user twice:
not after a restart, a duplicate snapshot, or with two worker instances.

### Who gets alerted about a new request

Donors who are approved, `isDonor`, marked `isAvailableForDonation` by PRC,
past their `nextEligibleDonationDate`, with the **same blood type** (the app's
matching rule; "Any Type" matches all), and whose profile (`users/{uid}`) is
in the requester's **municipality** (or province, if the requester has no
municipality). Requests from users with no location on their profile are not
broadcast. At most `NOTIFICATION_MAX_FANOUT` donors are alerted.

### Restarts and missed events

The worker writes a heartbeat to `notification_worker/state`. On start it
catches up on events newer than the last heartbeat minus
`NOTIFICATION_CATCHUP_MARGIN_SECONDS`. The very first run has no heartbeat, so
it does not announce anything that happened before it was deployed. Pending
pushes older than `NOTIFICATION_PUSH_MAX_AGE_HOURS` are marked `expired` and
not sent (the in-app record remains).

## No automatic request expiry

Blood requests never expire on their own. The Official Workflow (section 2.3)
ends a request only as **Cancelled** (requester asks, PRC confirms) or
**Fulfilled** (confirmed through the PRC process). A request past its
needed-by date stays open and the admin portal flags it for PRC review.

Requests already marked `expired` by the job that used to run here keep that
status and are shown as closed; nothing sets `expired` any more.

## Face verification

Identity verification is automatic; there is no manual PRC approval. It has
two stages, each with its own attempt counter and 24-hour lock, kept strictly
separate: ID failures never touch the face counter and face failures never
touch the ID counter.

### 1. ID verification: `POST /api/verification/id-check`

No body, header `Authorization: Bearer <Firebase ID token>`. The app calls it
after the ID is uploaded and after every resubmission, and opens the selfie
camera only on 200 `id_matched` (which has `passed: false`: matching the ID is
not verification).

1. Already `faceVerified` -> 200 `already_verified`.
2. Reads `id_verifications/{uid}.frontIdImageUrl`; none -> 409 `id_required`.
   Only our private uploads (`secure://`, the user's own `id_front`) or
   `https://res.cloudinary.com/<CLOUDINARY_CLOUD_NAME>/...` are used, without
   following redirects; anything else -> 422 `invalid_id_image_url`. Profile
   without name/birthday -> 409 `profile_incomplete`; ID saved without an ID
   type -> 409 `id_resubmit_required`. Upload not configured -> 503.
3. Already passed for this exact ID photo and profile (a trusted record in
   `id_check_results/{uid}`, see below) -> 200 `id_matched` with
   `idAlreadyPassed: true`; nothing is read again.
4. ID verification locked -> 429 `id_check_limit` with `nextAvailableAt` /
   `idLockedUntil` (ISO 8601) and a message showing the time in Philippine
   time.
5. The ID must belong to the profile's owner (a selfie that matches the ID
   portrait is not enough: someone holding another person's ID and photo
   would pass). `verification/ocr.py` reads the stored ID photo with OpenCV's
   PP-OCRv3 text detector and CRNN recognizer (Apache-2.0, local, free), and
   `verification/identity.py` checks that the profile's `fullName` and
   `birthday` are printed on it (the address check is switched off,
   `CHECK_ID_ADDRESS = False`). The ID number is **optional**: it is read
   from the photo when possible (`verification/id_number.py`) and, if read,
   registered at the face step; an unread number does not fail the check.
   Then the ID photo must carry a face the selfie can be compared with
   (`matcher.check_face`).
   - **Counted** (unsuccessful ID checks, in `id_check_lockout/{uid}`): a
     name or date of birth that differs from the profile (422
     `id_profile_mismatch`), and no usable face on the ID photo (422
     `no_face_in_id`; the message says it counted). The one reaching
     `ID_CHECK_MAX_FAILED_ATTEMPTS` locks ID verification for
     `ID_CHECK_LOCKOUT_HOURS` (that response is the 429).
   - **Not counted**: a field that could not be read (422 `id_unreadable`,
     `name_unreadable`, `birthday_unreadable`; `retakeId: true`, the user
     retakes the front photo), anything refused in 1-4, an ID download
     failure (502), a missing or failing text reader or face detector (503),
     and a trusted record that could not be saved (503 `server_busy`, below).
6. Pass -> the **trusted passed-ID record** is written to
   `id_check_results/{uid}` first. Only if that write succeeds is the answer
   200 `id_matched`; if it fails the answer is 503 `server_busy`, the attempt
   is released (not counted) and the user simply retries. This guarantees
   that `face` never answers `id_check_required` right after a reported pass.
   Then the ID count resets (a new cycle); an expired ID lock also clears it.

**Trusted passed-ID record (`id_check_results/{uid}`).** Backend-only: it
has no Firestore rule, so every client, including PRC admins, is denied
read, create, update, delete and list; only the Admin SDK writes it. Fields:
`{userId, result: "match", passed: true, idFaceFound: true, idImageUrl,
idType, profileKey, idNumberRead, idNumber?, provider, checkedAt}`. `face`
accepts it only when all of these hold: the document is the caller's own
(`userId` == the authenticated uid), `idImageUrl` equals the current
`frontIdImageUrl` (itself checked to be the caller's own `id_front` upload),
`idType` equals the current ID type, and `profileKey` (sha256 of the
normalized name and date of birth) equals the current profile. A new ID
upload, another ID type or a name / birthday edit makes the ID check run
again. Failed checks overwrite it with a non-passing result; withdrawing the
ID (`POST /api/verification/withdraw-id`) and account deletion remove it.
`id_verifications/{uid}.identityCheck` still receives a **display copy** for
the app and the admin portal, but it is never trusted: the deployed rules
let a client create an ID submission that carries it.

Every response carries `idAttemptsRemaining` (ID) and `attemptsRemaining`
(face). The face lock does not block an ID check; while it applies the
response carries `faceLockedUntil`, so the app does not open the camera.

### 2. Face verification: `POST /api/verification/face`

Multipart field `selfie`, same header. The comparison, the face lock and the
write to `users/{uid}` happen here, so no keys or matching logic ship in the
app.

1. Already `faceVerified` -> 200 `already_verified`. ID on file and profile
   as in step 2 above.
2. Selfie must be a real JPEG/PNG, at most 5 MB (400 / 413). Upload not
   configured -> 503.
3. Face verification locked -> 429 `attempt_limit` with `lockedUntil`. The
   lock is per user, so resubmitting an ID cannot reset or bypass it.
4. No trusted passed-ID record (`id_check_results/{uid}`) for this exact
   photo, ID type and profile -> 409 `id_check_required` (run `id-check`
   first). The ID is not read again here,
   so this endpoint never produces an ID failure, and the ID lock does not
   apply to an ID that already passed. A face lock keeps the passed-ID
   record: after it expires the user retries the selfie directly.
5. `verification/matcher.py` compares faces with OpenCV's YuNet detector and
   SFace recognizer (Apache-2.0, run locally, free). Swap libraries by
   implementing `FaceMatcher`.
6. Before verifying, the ID number (when one was read) is registered to the
   account in a transaction on `id_registry/{sha256("<idType>:<number>")}`;
   if another account holds it -> 409 `duplicate_id` and the trusted record
   is overwritten as not passed. Clients cannot read or write
   `id_registry` (firestore.rules); account deletion frees it.
7. Pass (score >= `FACE_MATCH_THRESHOLD`): the selfie is uploaded to
   Cloudinary with the backend credentials and `users/{uid}` gets
   `faceVerified: true` plus `faceVerification` {provider, score, threshold,
   passed, result: "verified", selfieImageUrl, verifiedAt}; the face count
   resets. Fail: `faceVerified` stays false and `faceVerification.result` is
   "failed" with the score, shown read-only in the admin portal. A selfie that
   was compared but did not pass (no match, or no face found) is uploaded to
   `<CLOUDINARY_FACE_FOLDER>/review` and its URL saved only on the admin-only
   attempt record, never on `users/{uid}`.

**Failed face attempts** (counted in `face_verification_lockout/{uid}`): a
face that does not match, and a selfie with no detectable face. The one
reaching `FACE_MATCH_MAX_FAILED_ATTEMPTS` locks face verification for
`FACE_MATCH_LOCKOUT_HOURS`. Not counted: anything refused before the
comparison (including `id_check_required`), an ID photo with no detectable
face, a duplicate ID, and ID download, matcher or upload errors. Every `face`
request is logged to `face_verification_attempts`.

### The two locks are independent

| | ID verification | Face verification |
|---|---|---|
| Document | `id_check_lockout/{uid}` | `face_verification_lockout/{uid}` |
| Limit / lock | `ID_CHECK_MAX_FAILED_ATTEMPTS` (3), `ID_CHECK_LOCKOUT_HOURS` (24) | `FACE_MATCH_MAX_FAILED_ATTEMPTS` (3), `FACE_MATCH_LOCKOUT_HOURS` (24) |
| Locked response | 429 `id_check_limit` (`nextAvailableAt`, `idLockedUntil`) | 429 `attempt_limit` (`lockedUntil`) |
| Reset | a passed ID check, or the lock expiring | a successful verification, or the lock expiring |

No code path writes one lock because of the other. An ID lock does not block
`face` for an ID that already passed; a face lock does not block `id-check`
(it is reported as `faceLockedUntil`) and keeps the passed-ID record, so after
it expires the user goes straight to the selfie. Resubmitting an ID never
touches the face lock.

### Attempt reservations and the audit log

Before the OCR (`id-check`) or the face comparison (`face`) runs, the
attempt is reserved in a transaction on the lock document: an entry
`reservations.<requestId> = {status: "pending", at, endpoint}`. Fresh pending
entries count toward the limit, so parallel requests stay bounded (a request
that would exceed it gets 503 `server_busy` without any work). When the
request ends, the same entry (by requestId) becomes `counted` (a real
failure), or `released` (a technical failure, or a pass, which also resets
the count). A failed update is retried 3 times (200 ms, then 500 ms apart);
if it still fails, the entry stays pending and, after
`ATTEMPT_RESERVATION_EXPIRY_MINUTES` (default 5, minimum 1), is treated as
released and dropped. If the reservation itself cannot be written: 503
`server_busy`, no OCR, no comparison. Lock documents written before this
change (no `reservations`) work unchanged.

Settling is strictly by requestId (`plan_finalize`): a request can only end
its own entry. A late `released` or `counted` for an entry that already
expired finds nothing and changes nothing, so it can never decrement the
count or end another request's reservation, and a released entry never
lowers a failure counted by someone else. Limits: an operation still running
after the expiry window loses its reservation (a new request may then
reserve that slot), and its late failure is not counted (fail-open, logged);
OCR and matching run locally and image downloads time out after 15 s, so
this needs a request far slower than normal. Expiry compares the backend's
own clock, so run one backend instance (or keep instance clocks in sync).
A pass resets the count even if its own entry had expired.

Every counter event is written to `logs/verification.log` (rotating, 5 MB x
5 backups, created on start; `logs/` is git-ignored;
`VERIFICATION_LOG_FILE` changes the path, an empty value turns the file off)
and to the console:
`event`, `uid`, `endpoint`, `outcome`, `counter`, `requestId`, nothing else
(no names, birthdays, ID numbers, OCR text, scores, image URLs or tokens).
Events: `reserved`, `reservation_counted`, `reservation_released`,
`reservation_reset`, `reserve_failed`, `release_retry`, `release_failed`,
`reservation_expired`, `id_withdrawn`.

Clients, including PRC admins, cannot read or write `id_check_lockout`,
`face_verification_lockout` or `id_check_results` (no rule, so denied by
default); only the backend (Admin SDK) does. Account deletion removes both
lock documents, `id_check_results`, and the legacy `id_check_quota` (from the
replaced 5-per-day limit).

### Deployment requirements

- **Existing passed ID checks are not migrated.** A user who passed
  `id-check` before `id_check_results` existed has no trusted record, gets
  `id_check_required` once at `face`, and runs `id-check` again (it counts
  only if it fails).
- **Firestore rules** (`blood_connect/firestore.rules`, not yet deployed):
  lock `fullName` once `faceVerified` is true (PRC may still correct it) and
  stop clients writing `identityCheck`. The backend does not depend on them
  for the trusted record (it has no rule either way), but until they are
  deployed a client can create an ID submission with a fake display copy
  that the admin portal would show. Deploy only after the emulator suites
  pass and the device checklist is done.
- **Restart**: `uvicorn --reload` restarts as soon as the files change.

The old `POST /api/verify` trusted a result sent by the app and now returns
410 Gone.

## Setup

```bash
python -m venv venv
venv\Scripts\activate            # Windows (source venv/bin/activate elsewhere)
pip install -r requirements.txt
python scripts/download_face_models.py   # open-source face + ID text models -> models/
```

Credentials, one of:

- `FIREBASE_SERVICE_ACCOUNT_JSON`: the service account JSON as a string
  (use this when hosting online), or
- `serviceAccountKey.json` in this folder (local development; git-ignored).

Run:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --env-file .env
```

Copy `.env.example` to `.env` first (git-ignored). Without `--env-file`, set
the variables in the environment instead.

`GET /health` shows whether each listener is running and the worker counters.

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `NOTIFICATION_WORKER_ENABLED` | `true` | `false` runs only the HTTP API |
| `FORCE_IPV4` | `true` | outbound HTTP (Cloudinary, FCM) over IPv4 only; avoids routers whose NAT64 IPv6 addresses hang (`network.py`) |
| `NOTIFICATION_MAX_FANOUT` | `200` | most donors alerted per new request |
| `NOTIFICATION_HEARTBEAT_SECONDS` | `120` | heartbeat and listener check interval |
| `NOTIFICATION_CATCHUP_MARGIN_SECONDS` | `300` | extra catch-up window after a restart |
| `NOTIFICATION_PUSH_MAX_AGE_HOURS` | `24` | do not push records older than this |
| `FACE_MATCH_THRESHOLD` | `0.363` | similarity at or above this passes face verification |
| `FACE_MATCH_MAX_FAILED_ATTEMPTS` | `3` | failed face matches before the account is locked (then 429) |
| `FACE_MATCH_LOCKOUT_HOURS` | `24` | how long the account stays locked after the last allowed failure |
| `ID_CHECK_MAX_FAILED_ATTEMPTS` | `3` | unsuccessful ID checks (unreadable ID or ID number, mismatch) before ID verification is locked (then 429 `id_check_limit`) |
| `ID_CHECK_LOCKOUT_HOURS` | `24` | how long ID verification stays locked; independent of the face lock |
| `ATTEMPT_RESERVATION_EXPIRY_MINUTES` | `5` | a pending attempt reservation older than this is treated as released (not counted) |
| `VERIFICATION_LOG_FILE` | `logs/verification.log` | audit log path; empty turns the file off (console only) |
| `CLOUDINARY_API_KEY` / `CLOUDINARY_API_SECRET` | (none) | backend-only upload of passed selfies; endpoint returns 503 without them |
| `CLOUDINARY_CLOUD_NAME` | `dlk8chosr` | also the only host ID images are downloaded from |
| `CLOUDINARY_FACE_FOLDER` | `face_verifications` | Cloudinary folder for verified selfies |
| `FACE_DETECTION_SCORE_THRESHOLD` | `0.8` | YuNet face detection confidence for the ID photo (ID check and comparison) |
| `FACE_SELFIE_DETECTION_SCORE_THRESHOLD` | `0.6` | YuNet face detection confidence for the selfie. Detection only: whether the face is the ID holder is still decided by `FACE_MATCH_THRESHOLD` |
| `FACE_MODELS_DIR` | `models` | where `download_face_models.py` puts the models |
| `LOG_LEVEL` | `INFO` | Python log level |

## Deploying

The worker holds open Firestore listeners, so it needs **one always-on
process**:

- Run a single uvicorn process (no `--workers N`). Extra instances are safe
  (no duplicate notifications or pushes) but waste Firestore reads.
- Pick a host that does not sleep or scale to zero (for example a small VM,
  Railway, Fly.io, or Render's paid tier). A host that sleeps when idle stops
  the listeners; events are caught up on the next start, but pushes arrive late.
- Set `FIREBASE_SERVICE_ACCOUNT_JSON` as a secret on the host.
- Deploy the Firestore indexes from the mobile repo first
  (`firebase deploy --only firestore:indexes`): the chat listener needs the
  `messages.createdAt` collection-group index.

Firestore usage on the Spark plan: each start reads every document in
`donors`, `blood_requests`, all `offers`, `id_verifications` and
`announcements` once; after that only changes are read.

## Tests

```bash
python -m unittest discover -s tests -t .
```

## Deprecated

`POST /api/donors/notify-status` still works, but the worker now sends donor
approval/rejection notifications automatically. Calling the endpoint as well
sends a second push. The admin app no longer calls it.

## Account deletion (DELETE /api/account)

The app's Profile > Privacy & Security > Delete Account calls this endpoint
(Google Play requires in-app account deletion). The app re-authenticates the
user first, and the endpoint only accepts an ID token whose `auth_time` is
within `ACCOUNT_DELETE_MAX_AUTH_AGE_SECONDS` (default 300); otherwise it
returns 401 `requires_recent_login`.

In order, it cancels the user's in-progress blood requests, withdraws their
active donor offers, destroys their Cloudinary images (ID photos, selfies,
profile photo; best effort), deletes `users/{uid}` (with `fcm_tokens`),
`donors/{uid}` (with `application_history`), `id_verifications`, face
verification attempts and quota, notifications and chats, writes
`account_deletions/{uid}` (counts only), and finally deletes the Firebase Auth
user. Closed requests and recorded donations are kept as PRC service records.
Every step is idempotent, so a failed deletion can simply be retried.

## PRC stock notices (POST /api/admin/requests/{id}/prc-stock)

The admin portal's "Notify: Blood Available at PRC" button. A PRC admin
(`admin` claim or `users/{uid}.role == "admin"`) sends `reservedUnits` (1 to
the units requested), `pickupInstructions` and an optional `chatMessage`.
In one transaction the request gets `prcStock` (latest notice) and a new
`prcStockNotices` entry (timeline); a **pending** request is approved at the
same time (`status: "active"`, `reviewedAt`, `reviewedBy`) and, if PRC did
not cover every unit, published to donors in `request_summaries`. Then a
`prc_stock_available` notification is written (pushed by the worker even when
the requester switched off request updates), and `chatMessage` is posted in
the requester's `{uid}_prc_support` chat. When PRC stock covers every unit,
the worker sends no approval notice and alerts no donors.

## Private files (/api/files)

`POST /api/files/{id_front|id_back|brf}` stores an upload privately and
returns a `secure://` reference. `GET /api/files/view?ref=` returns a signed
link valid for a few minutes; `GET /api/files/content?ref=` returns the file
itself, served inline, for the admin portal's document viewer. Both are
limited to the file's owner and PRC admins.

## Notification preferences

Before each push the worker reads `users/{uid}.notificationPreferences`
(`requestUpdates`, `donorAlerts`, `donationUpdates`, `chatMessages`,
`announcements`; missing means on). A switched-off category is recorded as
`pushStatus: "muted"`; the in-app notification is still written. ID
verification results are always pushed. See `notifications/preferences.py`.

## Matching Center support

- When PRC confirms a donor's offer, the worker creates
  `chats/match_{requestId}_{offerId}` with exactly the requester and the donor
  as participants (`notifications/match_chat.py`). The app cannot create
  these chats (firestore.rules); it only opens them.
- When PRC approves a request, the worker stores `matchingDonorsNotified` (a
  count, no identities) on the request for the requester's Matched Donors
  screen.
- `scripts/backfill_matching.py` fills in existing data once: `hospitalName`
  on older `request_summaries`, and chats for offers PRC had already
  confirmed. It is a dry run unless you pass `--apply`.
