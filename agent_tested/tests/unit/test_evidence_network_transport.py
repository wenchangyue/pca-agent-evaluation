from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from pca_research_agent.evidence.network_transport import (
    EvidenceNetworkTransportError,
    GlobalNCBIHTTPClient,
)
from pca_research_agent.runtime.store_primitives import FileLock


class _Response:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _Client:
    def __init__(self, statuses: list[int]) -> None:
        self._statuses = statuses
        self.calls: list[tuple[str, dict[str, object], float]] = []

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any],
        timeout: float,
    ) -> _Response:
        self.calls.append((url, dict(params), timeout))
        return _Response(self._statuses.pop(0))


class _Clock:
    def __init__(self) -> None:
        self.value = 100.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.value

    def sleep(self, duration: float) -> None:
        self.sleeps.append(duration)
        self.value += duration


def test_global_wrapper_limits_every_call_without_persisting_credentials(
    tmp_path: Path,
) -> None:
    clock = _Clock()
    client = _Client([200, 200])
    wrapper = GlobalNCBIHTTPClient(
        runs_root=tmp_path,
        client=client,
        wall_clock=clock.now,
        sleep=clock.sleep,
    )
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": "NEPC",
        "email": "private@example.org",
        "api_key": "secret-value",
    }

    wrapper.get(url, params=params, timeout=20)
    wrapper.get(url, params=params, timeout=20)

    assert len(client.calls) == 2
    assert clock.sleeps == [pytest.approx(0.34)]
    state = (tmp_path / ".shared" / "ncbi_rate_limit" / "state.json").read_text()
    assert "NEPC" not in state
    assert "private@example.org" not in state
    assert "secret-value" not in state
    assert "PUBMED_ESEARCH" in state


def test_retryable_status_preserves_bounded_backoff(tmp_path: Path) -> None:
    clock = _Clock()
    client = _Client([500, 503, 200])
    wrapper = GlobalNCBIHTTPClient(
        runs_root=tmp_path,
        client=client,
        wall_clock=clock.now,
        sleep=clock.sleep,
    )
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
    for _ in range(3):
        wrapper.get(url, params={"db": "pubmed"}, timeout=20)

    assert clock.sleeps == [1, 2]


@pytest.mark.parametrize(
    "url",
    (
        "http://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        "https://example.org/entrez/eutils/esearch.fcgi",
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?email=x",
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/unknown.fcgi",
    ),
)
def test_transport_rejects_endpoint_drift_before_client_call(
    tmp_path: Path, url: str
) -> None:
    client = _Client([200])
    with pytest.raises(EvidenceNetworkTransportError, match="allowlist"):
        GlobalNCBIHTTPClient(runs_root=tmp_path, client=client).get(
            url,
            params={},
            timeout=20,
        )
    assert client.calls == []


def test_nonblocking_file_lock_returns_typed_busy_error(tmp_path: Path) -> None:
    path = tmp_path / "bounded.lock"
    with (
        FileLock(
            path,
            error_type=EvidenceNetworkTransportError,
            invalid_lock_message="unsafe lock",
        ),
        pytest.raises(EvidenceNetworkTransportError, match="ACTION_IN_PROGRESS"),
        FileLock(
            path,
            error_type=EvidenceNetworkTransportError,
            invalid_lock_message="unsafe lock",
            blocking=False,
            unavailable_lock_message="ACTION_IN_PROGRESS",
        ),
    ):
        raise AssertionError("second lock must not be acquired")
