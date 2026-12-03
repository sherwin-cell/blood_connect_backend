"""Outbound HTTP over IPv4 only (Cloudinary, FCM and other `requests` calls).

Some home routers (e.g. PLDT fibre) answer DNS with NAT64 IPv6 addresses
(64:ff9b::...) that never connect. urllib3 tries them first and waits for
each to time out (about 60 s in total) before falling back to IPv4, which
made ID uploads crawl and expired the 60-second signed download URL of the
ID photo (Cloudinary HTTP 401, the app's "took too long to respond").

FORCE_IPV4=false turns this off (e.g. an IPv6-only server).
"""

import os

import urllib3.util.connection as urllib3_connection


def force_ipv4_if_enabled() -> bool:
    if os.getenv("FORCE_IPV4", "true").strip().lower() in ("0", "false", "no"):
        return False
    urllib3_connection.HAS_IPV6 = False  # resolve and connect with AF_INET only
    return True
