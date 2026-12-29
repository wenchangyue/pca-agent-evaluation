"""Hostname-pinned, cross-process limited transport for M4g NCBI calls."""

from __future__ import annotations

import json
import os
import stat
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from pca_research_agent.runtime.store_primitives import (
    FileLock,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    write_private,
)

_ALLOWED_HOST = "eutils.ncbi.nlm.nih.gov"
_ALLOWED_PATHS = {
    "/entrez/eutils/esearch.fcgi": "PUBMED_ESEARCH",
    "/entrez/eutils/esummary.fcgi": "PUBMED_ESUMMARY",
    "/entrez/eutils/efetch.fcgi": "PUBMED_EFETCH",
}


class _HTTPResponse(Protocol):
    status_code: int


class _HTTPClient(Protocol):
    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any],
        timeout: float,
    ) -> _HTTPResponse: ...


class EvidenceNetworkTransportError(RuntimeError):
    """Raised before an unsafe or unbounded HTTP request can be sent."""


class GlobalNCBIHTTPClient:
    """Wrap every adapter retry with one project-wide conservative limiter."""

    def __init__(
        self,
        *,
        runs_root: Path,
        client: _HTTPClient,
        minimum_interval_seconds: float = 0.34,
        wall_clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if client is None:
            raise EvidenceNetworkTransportError("M4g requires an injected HTTP client")
        if minimum_interval_seconds < 0.34:
            raise EvidenceNetworkTransportError(
                "M4g NCBI interval cannot be less than 0.34 seconds"
            )
        self._root = runs_root.expanduser().resolve()
        self._client = client
        self._interval = minimum_interval_seconds
        self._wall_clock = wall_clock
        self._sleep = sleep
        self._retry_failures = 0
        self._request_count = 0

    @property
    def request_count(self) -> int:
        """Return the number of underlying HTTP requests started by this wrapper."""

        return self._request_count

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any],
        timeout: float,
    ) -> _HTTPResponse:
        endpoint_kind = _endpoint_kind(url)
        if timeout <= 0 or timeout > 20:
            raise EvidenceNetworkTransportError("M4g HTTP timeout is outside policy")
        state_root = self._root / ".shared" / "ncbi_rate_limit"
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            state_root,
            error_type=EvidenceNetworkTransportError,
            invalid_directory_message="NCBI rate-limit directory is unsafe",
            create=True,
        )
        with FileLock(
            state_root / ".rate.lock",
            error_type=EvidenceNetworkTransportError,
            invalid_lock_message="NCBI rate-limit lock is unsafe",
        ):
            state_path = state_root / "state.json"
            previous = _read_state(state_path) if state_path.exists() else None
            now = self._wall_clock()
            if previous is not None:
                previous_request = _utc_timestamp(previous["last_request_utc"])
                remaining = self._interval - (now - previous_request)
                if remaining > 0:
                    self._sleep(remaining)
                    now = self._wall_clock()
                if now < previous_request:
                    raise EvidenceNetworkTransportError(
                        "NCBI rate-limit clock moved backwards"
                    )
            _replace_state(
                state_path,
                {
                    "schema_version": "0.1.0",
                    "endpoint_kind": endpoint_kind,
                    "last_request_utc": datetime.fromtimestamp(now, UTC).isoformat(),
                    "policy_version": "M4G_NCBI_CONSERVATIVE_V1",
                },
            )
            fsync_directory(state_root)
        self._request_count += 1
        response = self._client.get(url, params=params, timeout=timeout)
        if response.status_code in {429, 500, 502, 503, 504}:
            self._retry_failures = min(self._retry_failures + 1, 3)
            self._sleep(min(2 ** (self._retry_failures - 1), 4))
        else:
            self._retry_failures = 0
        return response


def _endpoint_kind(url: str) -> str:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != _ALLOWED_HOST
        or parsed.port is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in _ALLOWED_PATHS
    ):
        raise EvidenceNetworkTransportError("M4g HTTP endpoint is outside the allowlist")
    return _ALLOWED_PATHS[parsed.path]


def _replace_state(path: Path, payload: dict[str, Any]) -> None:
    content = _canonical(payload)
    pending = path.with_name(".state.pending")
    try:
        write_private(pending, content)
        os.replace(pending, path)
    except BaseException:
        try:
            pending.unlink()
        except FileNotFoundError:
            pass
        raise


def _read_state(path: Path) -> dict[str, Any]:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise OSError
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceNetworkTransportError("NCBI rate-limit state is unsafe") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if (
        not isinstance(payload, dict)
        or set(payload)
        != {
            "schema_version",
            "endpoint_kind",
            "last_request_utc",
            "policy_version",
        }
        or payload.get("schema_version") != "0.1.0"
        or payload.get("endpoint_kind") not in set(_ALLOWED_PATHS.values())
        or payload.get("policy_version") != "M4G_NCBI_CONSERVATIVE_V1"
        or not isinstance(payload.get("last_request_utc"), str)
        or content != _canonical(payload)
    ):
        raise EvidenceNetworkTransportError("NCBI rate-limit state is invalid")
    _utc_timestamp(payload["last_request_utc"])
    return payload


def _utc_timestamp(value: str) -> float:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise EvidenceNetworkTransportError(
            "NCBI rate-limit timestamp is invalid"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise EvidenceNetworkTransportError("NCBI rate-limit timestamp is not UTC")
    return parsed.timestamp()


def _canonical(payload: dict[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=EvidenceNetworkTransportError,
        error_message="NCBI rate-limit state cannot be canonicalized",
    )
