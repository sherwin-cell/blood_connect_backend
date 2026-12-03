"""Verification audit log: one line per attempt-counter event, no personal data.

A line carries only: timestamp, event, uid, endpoint (id-check | face),
outcome code, the counter value after the reservation, and the requestId.
Never names, birthdays, ID numbers, OCR text, scores, image URLs or tokens:
callers pass only those fields, and every value is reduced to one token.

main.py attaches a rotating file handler (logs/verification.log). The logger
also propagates to the console as before.
"""

from __future__ import annotations

import logging
import os
import re
from logging.handlers import RotatingFileHandler
from typing import Optional

AUDIT_LOGGER = "verification.audit"
audit_log = logging.getLogger(AUDIT_LOGGER)

_UNSAFE = re.compile(r"[^A-Za-z0-9_.:-]")


def _token(value) -> str:
    """One safe token: no spaces, newlines or other characters that could
    forge a second field or line."""
    return _UNSAFE.sub("_", str(value))[:80] if value is not None else "-"


def audit(event: str, *, uid: str, endpoint: str, outcome: Optional[str],
          counter: Optional[int], request_id: Optional[str],
          level: int = logging.INFO) -> None:
    audit_log.log(level, "event=%s uid=%s endpoint=%s outcome=%s counter=%s requestId=%s",
                  _token(event), _token(uid), _token(endpoint), _token(outcome),
                  _token(counter), _token(request_id))


def configure_file_logging(path: str, max_bytes: int = 5 * 1024 * 1024,
                           backup_count: int = 5) -> RotatingFileHandler:
    """Write the audit log to `path` (rotating, ~5 MB x 5 backups). Creates the
    folder if missing. Returns the handler (so tests can remove it)."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backup_count,
                                  encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    audit_log.addHandler(handler)
    audit_log.setLevel(logging.INFO)
    return handler
