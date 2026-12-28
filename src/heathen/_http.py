# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Heathen contributors

"""Shared stdlib HTTP transport for Studio and the inference server."""

from __future__ import annotations

import hmac
import ipaddress
import json
import math
import re
import socket
import threading
from collections.abc import Mapping
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_REQUESTS = 32
SOCKET_TIMEOUT_SECONDS = 10.0


class HttpError(Exception):
    """An error with a message suitable for an HTTP client."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def canonical_host(host: str) -> str:
    """Parse a single DNS name or IP literal, never a URL or wildcard."""
    if not isinstance(host, str) or not host:
        raise ValueError("Invalid host")
    if ":" in host:
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        address = ipaddress.IPv6Address(host)
        if address.scope_id and not re.fullmatch(r"[a-zA-Z0-9._~-]+", address.scope_id):
            raise ValueError("Invalid IPv6 scope")
        return str(address.ipv4_mapped or address)
    if len(host) > 253 or not all(
        re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
        for label in host.split(".")
    ):
        raise ValueError("Invalid host")
    return host.lower()


def is_loopback_host(host: str) -> bool:
    try:
        cleaned = canonical_host(host.strip())
        return cleaned == "localhost" or ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def format_url_host(host: str) -> str:
    host = canonical_host(host)
    return f"[{host}]" if ":" in host else host


def authority(header: str, default_port: int | None) -> tuple[str, int | None]:
    match = re.fullmatch(
        r"(\[[a-fA-F0-9:.]+(?:%[a-zA-Z0-9._~-]+)?\]|[a-zA-Z0-9.-]+)(?::([0-9]{1,5}))?",
        header,
    )
    if not match:
        raise ValueError("Invalid authority")
    port = int(match[2]) if match[2] else default_port
    if port is not None and not 0 < port <= 65535:
        raise ValueError("Invalid port")
    return canonical_host(match[1]), port


def check_loopback_request_origin(
    headers: Message,
    bound_host: str,
    bound_port: int,
    *,
    allowed_hosts: set[str] | None = None,
    extra_authorities: frozenset[tuple[str, int | None]] = frozenset(),
    bearer_token: str | None = None,
) -> None:
    """Enforce Host and same-origin browser requests, including on authenticated binds."""
    if bearer_token is not None:
        auth = headers.get_all("Authorization", [])
        if len(auth) != 1 or not hmac.compare_digest(
            auth[0].encode(), f"Bearer {bearer_token}".encode()
        ):
            raise HttpError(401, "Bearer authentication required")

    if allowed_hosts is None:
        norm = canonical_host(bound_host)
        if not is_loopback_host(norm):
            raise HttpError(403, "Loopback host required")
        allowed_hosts = {norm}
        if norm in ("127.0.0.1", "::1"):
            allowed_hosts.add("localhost")
        if norm == "localhost":
            allowed_hosts.update(("127.0.0.1", "::1"))

    hosts = headers.get_all("Host", [])
    origins = headers.get_all("Origin", [])
    if len(hosts) != 1 or len(origins) > 1:
        raise HttpError(403, "Missing or ambiguous Host or Origin header")
    if any(
        v.strip().lower() == "cross-site" for v in headers.get_all("Sec-Fetch-Site", [])
    ):
        raise HttpError(403, "Cross-site requests are not permitted")
    try:
        default_port = 80
        origin_authority = None
        if origins:
            scheme, sep, origin = origins[0].partition("://")
            schemes = {"http", "https"} if bearer_token is not None else {"http"}
            if not sep or scheme.lower() not in schemes:
                raise ValueError("Invalid Origin")
            if scheme.lower() == "https":
                default_port = 443
            origin_authority = authority(origin, default_port)
        host, port = authority(hosts[0], default_port)
        if (
            (host not in allowed_hosts or port != bound_port)
            and (host, None) not in extra_authorities
            and (host, port) not in extra_authorities
        ):
            raise ValueError("Forbidden Host")
        if origin_authority is not None and origin_authority != (host, port):
            raise ValueError("Origin does not match Host")
    except ValueError as error:
        raise HttpError(403, "Forbidden Host or Origin header") from error


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def read_bounded_json_body(
    handler: BaseHTTPRequestHandler,
    *,
    allow_empty: bool = False,
    max_bytes: int = MAX_REQUEST_BYTES,
) -> dict[str, Any]:
    lengths = handler.headers.get_all("Content-Length", [])
    if allow_empty and not lengths:
        lengths = ["0"]
    if (
        "Transfer-Encoding" in handler.headers
        or "Content-Encoding" in handler.headers
        or len(lengths) != 1
        or not re.fullmatch(r"[0-9]{1,20}", lengths[0])
    ):
        raise HttpError(400, "Expected a single valid Content-Length and no encoding")
    length = int(lengths[0])
    if length > max_bytes:
        raise HttpError(413, "Request payload exceeds maximum allowed size")
    if length == 0 and allow_empty:
        return {}
    try:
        raw = handler.rfile.read(length)
    except TimeoutError as error:
        raise HttpError(408, "Request body timed out") from error
    if len(raw) != length:
        raise HttpError(400, "Incomplete request body")
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_finite_float,
            parse_float=_finite_float,
        )
        # Escaped, unpaired surrogates can survive json.loads on valid UTF-8.
        if b"\\u" in raw:
            json.dumps(parsed, ensure_ascii=False).encode("utf-8")
    except (ValueError, RecursionError) as error:
        raise HttpError(400, "Request body must be valid UTF-8 JSON") from error
    if not isinstance(parsed, dict):
        raise HttpError(400, "Request body must be a JSON object")
    return parsed


def sanitize_json_value(value: Any) -> Any:
    """Keep arbitrary log messages, score metadata and nested snapshots valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, str):
        return re.sub(r"[\ud800-\udfff]", "\ufffd", value)
    if isinstance(value, Mapping):
        return {
            sanitize_json_value(k): sanitize_json_value(v) for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    return value


def json_text(value: Any, **kwargs: Any) -> str:
    return json.dumps(
        sanitize_json_value(value), ensure_ascii=False, allow_nan=False, **kwargs
    )


def format_sse_event(
    data: Any,
    *,
    event_id: int | None = None,
    name: str | None = None,
) -> bytes:
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}\n")
    if name is not None:
        if "\n" in name or "\r" in name:
            raise ValueError("Invalid SSE event name")
        lines.append(f"event: {name}\n")
    payload = "[DONE]" if data == "[DONE]" else json_text(data)
    lines.append(f"data: {payload}\n\n")
    return "".join(lines).encode("utf-8")


class BoundedHTTPServer(ThreadingHTTPServer):
    """Cap thread creation before reading even the first request header."""

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        *,
        max_requests: int = MAX_REQUESTS,
        socket_timeout: float = SOCKET_TIMEOUT_SECONDS,
    ) -> None:
        host, port = address
        if host == "localhost":
            host = "127.0.0.1"
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._request_slots = threading.BoundedSemaphore(max_requests)
        self._socket_timeout = socket_timeout
        super().__init__((host, port), handler)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        assert isinstance(request, socket.socket)
        request.settimeout(self._socket_timeout)
        if not self._request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._request_slots.release()
            raise

    def process_request_thread(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()
