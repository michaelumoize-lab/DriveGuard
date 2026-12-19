"""
DriveGuard — Strict Loopback Access Guard for Local Python Camera & Telemetry API.

Security guarantees (Decision B1):
1. Hard opt-in flag (`settings.LOCAL_CAMERA_API_ENABLED`) that defaults to False
   in cloud/production deployments (e.g. Render).
2. Unconditional rejection of reverse-proxied requests carrying forwarding headers
   (`X-Forwarded-For`, `Forwarded`, `X-Real-IP`, `CF-Connecting-IP`, `True-Client-IP`,
   `X-Client-IP`).
3. Strict peer IP verification: only true IPv4/IPv6 loopback peers (`127.0.0.1`, `::1`,
   `::ffff:127.0.0.1`) are permitted.
4. Strict `Host` and `Origin` header validation preventing DNS-rebinding or cross-site
   hijacking of the local camera hardware from remote web pages.
5. The `Origin` (or, for image requests that send none, the `Referer`) must be the dashboard's own
   address (`LOCAL_DASHBOARD_ORIGINS`) or this API itself, so another page on this machine is refused.

Remaining risk: a program running on this machine can send any header it likes, so this guard stops
web pages, not local software. See docs/LIMITATIONS_AND_FUTURE_WORK.md.
"""

from __future__ import annotations

import ipaddress
import logging
from typing import Mapping, Optional
from urllib.parse import urlparse

from fastapi import HTTPException, Request, WebSocket, status

from backend.app.core.config import settings

logger = logging.getLogger("driveguard.local_guard")

FORBIDDEN_PROXY_HEADERS = frozenset(
    {
        "x-forwarded-for",
        "forwarded",
        "x-real-ip",
        "cf-connecting-ip",
        "true-client-ip",
        "x-client-ip",
    }
)

ALLOWED_LOOPBACK_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})


def is_loopback_ip(host: Optional[str]) -> bool:
    """Return True strictly if `host` parses as a valid IPv4/IPv6 loopback address."""
    if not host or not isinstance(host, str):
        return False
    candidate = host.strip()
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    try:
        addr = ipaddress.ip_address(candidate)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return addr.ipv4_mapped.is_loopback
        return addr.is_loopback
    except ValueError:
        return False


def _extract_hostname_from_host_header(host_header: str) -> Optional[str]:
    """Parse hostname (without port) from an HTTP Host header."""
    raw = host_header.strip().lower()
    if not raw:
        return None
    if raw.startswith("["):
        end_bracket = raw.find("]")
        if end_bracket == -1:
            return None
        return raw[1:end_bracket]
    if ":" in raw:
        # IPv4/hostname with optional :port (multiple colons without brackets is invalid Host)
        if raw.count(":") > 1:
            return None
        return raw.split(":", 1)[0]
    return raw


def _is_allowed_hostname(hostname: Optional[str]) -> bool:
    if not hostname:
        return False
    normalized = hostname.strip().lower()
    if normalized in ALLOWED_LOOPBACK_HOSTNAMES:
        return True
    return is_loopback_ip(normalized)


def _normalise_origin(url: str) -> Optional[str]:
    """Reduce a URL to `scheme://host[:port]`, or None if it is not an http(s) URL."""
    try:
        parsed = urlparse(url.strip().lower())
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return None
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"{parsed.scheme}://{host}:{port}" if port else f"{parsed.scheme}://{host}"


def _is_dashboard_origin(url: str, host_header: Optional[str]) -> bool:
    """True if `url` belongs to the configured dashboard or to this API (for its own /docs page)."""
    origin = _normalise_origin(url)
    if origin is None or not _is_allowed_hostname(urlparse(origin).hostname):
        return False
    if host_header and origin == f"http://{host_header.strip().lower()}":
        return True
    return origin in {_normalise_origin(allowed) for allowed in settings.LOCAL_DASHBOARD_ORIGINS}


def assert_loopback_access(
    client_host: Optional[str],
    headers: Mapping[str, str],
) -> None:
    """
    Validate all loopback security invariants or raise HTTPException(403).
    Used identically for HTTP REST, MJPEG streaming, and WebSocket handshakes.
    """
    if not settings.LOCAL_CAMERA_API_ENABLED:
        logger.warning("Blocked local camera API access: LOCAL_CAMERA_API_ENABLED is False.")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local camera API is disabled in this environment.",
        )

    # Reject any reverse-proxy forwarding header unconditionally
    lowered_headers = {k.lower(): v for k, v in headers.items()}
    for forbidden in FORBIDDEN_PROXY_HEADERS:
        if forbidden in lowered_headers and str(lowered_headers[forbidden]).strip():
            logger.warning(
                "Blocked local camera API request containing proxy header '%s'.",
                forbidden,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Reverse-proxied requests are forbidden on local camera endpoints.",
            )

    # Verify peer IP is strictly loopback
    if not is_loopback_ip(client_host):
        logger.warning(
            "Blocked local camera API request from non-loopback peer '%s'.",
            client_host,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local camera endpoints are restricted to loopback clients (127.0.0.1 / ::1).",
        )

    # Validate Host header (prevents DNS rebinding)
    host_header = lowered_headers.get("host")
    if host_header:
        hostname = _extract_hostname_from_host_header(host_header)
        if not _is_allowed_hostname(hostname):
            logger.warning(
                "Blocked local camera API request with non-loopback Host header '%s'.",
                host_header,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Host header must target a loopback interface.",
            )

    # Validate who is asking (prevents cross-origin browser hijacking). Browsers send no Origin for
    # an <img> such as the MJPEG preview, so fall back to Referer, and refuse a cross-site browser
    # request that hides both.
    source = lowered_headers.get("origin") or lowered_headers.get("referer")
    is_anonymous_cross_site = not source and lowered_headers.get("sec-fetch-site") == "cross-site"
    if is_anonymous_cross_site or (source and not _is_dashboard_origin(source, host_header)):
        logger.warning("Blocked local camera API request from origin '%s'.", source or "hidden")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local camera endpoints only accept the local DriveGuard dashboard.",
        )


def require_loopback_http(request: Request) -> None:
    """FastAPI dependency enforcing loopback-only access for HTTP and MJPEG routes."""
    client_host = request.client.host if request.client else None
    assert_loopback_access(client_host=client_host, headers=request.headers)


def require_loopback_ws(websocket: WebSocket) -> None:
    """FastAPI dependency enforcing loopback-only access prior to WebSocket accept()."""
    client_host = websocket.client.host if websocket.client else None
    assert_loopback_access(client_host=client_host, headers=websocket.headers)
