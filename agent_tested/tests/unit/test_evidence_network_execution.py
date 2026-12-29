from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import pytest

from pca_research_agent.evidence.artifacts import EvidenceArtifactError
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptEventType,
    EvidenceNetworkAttemptStore,
    EvidenceNetworkTerminalClass,
)
from pca_research_agent.evidence.network_execution import (
    EvidenceNetworkAdvanceState,
    EvidenceNetworkExecutor,
)
from pca_research_agent.evidence.network_release import EvidenceNetworkReleaseStore
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeClient,
    _FakeResponse,
)
from tests.unit.test_evidence_network_manifest_v3 import _authority


class _Clock:
    def __init__(self) -> None:
        self.value = 100.0

    def now(self) -> float:
        return self.value

    def sleep(self, duration: float) -> None:
        self.value += duration


class _Crash(BaseException):
    pass


def _executor(
    root: Path,
    responses: list[_FakeResponse],
    *,
    fault_hook=None,
) -> tuple[EvidenceNetworkExecutor, _FakeClient]:
    client = _FakeClient(responses)
    clock = _Clock()
    transport = GlobalNCBIHTTPClient(
        runs_root=root,
        client=client,
        wall_clock=clock.now,
        sleep=clock.sleep,
    )
    adapter = PubMedEUtilitiesAdapter(
        email="researcher@example.org",
        client=transport,
        enforce_rate_limit=False,
    )
    return (
        EvidenceNetworkExecutor(
            runs_root=root,
            adapter=adapter,
            now=lambda: "2026-08-13T21:00:00+00:00",
            fault_hook=fault_hook,
        ),
        client,
    )


def _release(root: Path, context):
    return EvidenceNetworkReleaseStore(root).load(
        task_id=context.task_id,
        release_id=context.execution_release_id,
    )


def test_executor_completes_mock_search_and_citation(tmp_path: Path) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )

    result = executor.advance(release_bundle=_release(tmp_path, context), context=context)

    assert result.state == EvidenceNetworkAdvanceState.TERMINAL
    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
    )
    assert result.attempt.terminal.request_count == 3
    assert result.attempt.terminal.search_status == "COMPLETE"
    assert result.attempt.terminal.citation_status == "VERIFIED"
    assert len(client.calls) == 3
    assert [event.event_type for event in result.attempt.events] == [
        EvidenceNetworkAttemptEventType.ATTEMPT_STARTED,
        EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
        EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
        EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
    ]


def test_executor_zero_results_never_calls_efetch(tmp_path: Path) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    empty_search = {
        "header": {"type": "esearch", "version": "0.3"},
        "esearchresult": {
            "count": "0",
            "retmax": "0",
            "retstart": "0",
            "idlist": [],
            "querytranslation": '"prostatic neoplasms"[MeSH Terms]',
        },
    }
    executor, client = _executor(
        tmp_path,
        [_FakeResponse(200, payload=empty_search)],
    )

    result = executor.advance(release_bundle=_release(tmp_path, context), context=context)

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_COMPLETE_NO_RESULTS
    )
    assert result.attempt.terminal.request_count == 1
    assert len(client.calls) == 1


def test_request_started_without_result_never_repeats_automatically(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)

    def crash(boundary: str) -> None:
        if boundary == "SEARCH_REQUEST_STARTED":
            raise _Crash

    first, first_client = _executor(
        tmp_path,
        [_FakeResponse(200, payload=_esearch("111"))],
        fault_hook=crash,
    )
    try:
        first.advance(release_bundle=_release(tmp_path, context), context=context)
    except _Crash:
        pass
    else:
        raise AssertionError("fault injection did not interrupt execution")
    assert first_client.calls == []
    identity = {
        "task_id": context.task_id,
        "evidence_network_attempt_id": context.attempt_id,
        "generation": 1,
        "operation_kind": "SEARCH",
        "execution_request_sha256": context.execution_request_sha256,
    }
    manifest_id = "evidence_" + hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()[:16]
    evidence_root = tmp_path / context.task_id / "evidence"
    evidence_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    orphan_staging = evidence_root / f".{manifest_id}.crashed-writer"
    orphan_staging.mkdir(mode=0o700)
    (orphan_staging / "evidence_manifest.json").write_text("{}\n")

    resumed, resumed_client = _executor(
        tmp_path,
        [_FakeResponse(200, payload=_esearch("111"))],
    )
    result = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.state == EvidenceNetworkAdvanceState.NETWORK_OUTCOME_UNKNOWN
    assert result.attempt.terminal is None
    assert orphan_staging.exists()
    assert resumed_client.calls == []


def test_published_search_is_adopted_without_repeating_search(tmp_path: Path) -> None:
    _candidate, context, _attempt = _authority(tmp_path)

    def crash(boundary: str) -> None:
        if boundary == "SEARCH_RESULT_PUBLISHED":
            raise _Crash

    first, first_client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ],
        fault_hook=crash,
    )
    try:
        first.advance(release_bundle=_release(tmp_path, context), context=context)
    except _Crash:
        pass
    else:
        raise AssertionError("fault injection did not interrupt execution")
    assert len(first_client.calls) == 2

    resumed, resumed_client = _executor(
        tmp_path,
        [_FakeResponse(200, content=_efetch_xml("111"))],
    )
    result = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.request_count == 3
    assert len(resumed_client.calls) == 1


def test_published_citation_is_adopted_without_repeating_efetch(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)

    def crash(boundary: str) -> None:
        if boundary == "CITATION_RESULT_PUBLISHED":
            raise _Crash

    first, first_client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
        fault_hook=crash,
    )
    try:
        first.advance(release_bundle=_release(tmp_path, context), context=context)
    except _Crash:
        pass
    else:
        raise AssertionError("fault injection did not interrupt execution")
    assert len(first_client.calls) == 3

    resumed, resumed_client = _executor(tmp_path, [])
    result = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.request_count == 3
    assert resumed_client.calls == []


def test_explicit_recovery_repeats_only_the_authorized_generation(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)

    def crash(boundary: str) -> None:
        if boundary == "SEARCH_REQUEST_STARTED":
            raise _Crash

    interrupted, _client = _executor(
        tmp_path,
        [_FakeResponse(200, payload=_esearch("111"))],
        fault_hook=crash,
    )
    try:
        interrupted.advance(
            release_bundle=_release(tmp_path, context),
            context=context,
        )
    except _Crash:
        pass
    else:
        raise AssertionError("fault injection did not interrupt execution")

    EvidenceNetworkAttemptStore(tmp_path).authorize_repeat(
        context=context,
        operation_kind="SEARCH",
        source_generation=1,
        operation_request_sha256=context.execution_request_sha256,
        operator_id="local-operator-1",
        decision_reason="Allow one repeat after an unattributable read outcome.",
        authorized_at_utc="2026-08-13T21:01:00+00:00",
    )
    resumed, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )
    result = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.network_generations == {
        "CITATION": 1,
        "SEARCH": 2,
    }
    assert len(result.attempt.terminal.recovery_decision_artifacts) == 1
    assert len(client.calls) == 3


@pytest.mark.parametrize("invalid", (False, True))
def test_partial_or_invalid_search_blocks_citation(
    tmp_path: Path,
    invalid: bool,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    search_payload = _esearch("111")
    result_payload = search_payload["esearchresult"]
    assert isinstance(result_payload, dict)
    if invalid:
        result_payload["count"] = "0"
        summary_payload = _esummary("111")
    else:
        result_payload["count"] = "2"
        result_payload["idlist"] = ["111", "222"]
        summary_payload = _esummary("111")
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=search_payload),
            _FakeResponse(200, payload=summary_payload),
        ],
    )

    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert execution.attempt.terminal is not None
    assert execution.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_VALIDATION_BLOCKED
    )
    assert execution.attempt.terminal.search_status == (
        "INVALID" if invalid else "PARTIAL"
    )
    assert execution.attempt.terminal.citation_manifest_artifact is None
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    ("xml", "expected_status"),
    (
        (_efetch_xml("111"), "VERIFIED"),
        (_efetch_xml("111", include_article=False), "INCOMPLETE"),
        (_efetch_xml("111", title="A conflicting title"), "CONFLICT"),
    ),
)
def test_every_legal_citation_status_forms_a_terminal(
    tmp_path: Path,
    xml: bytes,
    expected_status: str,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    executor, _client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=xml),
        ],
    )

    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert execution.attempt.terminal is not None
    assert execution.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
    )
    assert execution.attempt.terminal.citation_status == expected_status


@pytest.mark.parametrize(("status", "expected_calls"), ((400, 1), (503, 3)))
def test_known_http_failure_forms_terminal_without_recovery(
    tmp_path: Path,
    status: int,
    expected_calls: int,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    executor, client = _executor(
        tmp_path,
        [_FakeResponse(status) for _ in range(expected_calls)],
    )

    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert execution.attempt.terminal is not None
    assert execution.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.ATTEMPT_FAILED
    )
    assert execution.attempt.terminal.normalized_failure_code == (
        "EVIDENCE_NETWORK_TRANSPORT_FAILED"
    )
    assert execution.attempt.terminal.request_count == expected_calls
    assert len(client.calls) == expected_calls


def test_citation_failure_terminal_keeps_bound_search_and_total_requests(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(400),
        ],
    )

    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert execution.attempt.terminal is not None
    assert execution.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.ATTEMPT_FAILED
    )
    assert execution.attempt.terminal.search_manifest_artifact is not None
    assert execution.attempt.terminal.citation_manifest_artifact is None
    assert execution.attempt.terminal.search_status == "COMPLETE"
    assert execution.attempt.terminal.request_count == 3
    assert len(client.calls) == 3


def test_post_publish_binding_failure_keeps_observed_request_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ],
    )

    def fail_binding(self, **kwargs):
        del self, kwargs
        raise EvidenceArtifactError("manifest reference failed")

    monkeypatch.setattr(EvidenceNetworkExecutor, "_bind_search", fail_binding)
    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert execution.attempt.terminal is not None
    assert execution.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.ATTEMPT_FAILED
    )
    assert execution.attempt.terminal.search_manifest_artifact is None
    assert execution.attempt.terminal.request_count == 2
    assert len(client.calls) == 2


def test_resumed_citation_failure_counts_prior_search_without_double_count(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)

    def crash_before_citation_response(boundary: str) -> None:
        if boundary == "CITATION_REQUEST_STARTED":
            raise _Crash

    first, first_client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ],
        fault_hook=crash_before_citation_response,
    )
    with pytest.raises(_Crash):
        first.advance(release_bundle=_release(tmp_path, context), context=context)
    pending = EvidenceNetworkAttemptStore(tmp_path).load(
        task_id=context.task_id,
        attempt_id=context.attempt_id,
    )
    request = pending.events[-1]
    assert request.operation_request_sha256 is not None
    EvidenceNetworkAttemptStore(tmp_path).authorize_repeat(
        context=context,
        operation_kind="CITATION",
        source_generation=1,
        operation_request_sha256=request.operation_request_sha256,
        operator_id="local-operator-1",
        decision_reason="The prior read-only response was not attributable.",
        authorized_at_utc="2026-08-13T21:00:01+00:00",
    )
    resumed, resumed_client = _executor(tmp_path, [_FakeResponse(400)])

    execution = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert execution.attempt.terminal is not None
    assert execution.attempt.terminal.search_manifest_artifact is not None
    assert execution.attempt.terminal.request_count == 3
    assert len(first_client.calls) == 2
    assert len(resumed_client.calls) == 1


def test_second_writer_never_reaches_network_while_first_is_pending(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    request_started = threading.Event()
    allow_first = threading.Event()

    def hold_first(boundary: str) -> None:
        if boundary == "SEARCH_REQUEST_STARTED":
            request_started.set()
            assert allow_first.wait(timeout=5)

    first, first_client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
        fault_hook=hold_first,
    )
    first_results = []

    def run_first() -> None:
        first_results.append(
            first.advance(
                release_bundle=_release(tmp_path, context),
                context=context,
            )
        )

    worker = threading.Thread(target=run_first)
    worker.start()
    assert request_started.wait(timeout=5)
    second, second_client = _executor(
        tmp_path,
        [_FakeResponse(200, payload=_esearch("111"))],
    )
    second_result = second.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )
    allow_first.set()
    worker.join(timeout=10)

    assert not worker.is_alive()
    assert second_result.state == EvidenceNetworkAdvanceState.NETWORK_OUTCOME_UNKNOWN
    assert second_client.calls == []
    assert len(first_client.calls) == 3
    assert first_results[0].attempt.terminal is not None
