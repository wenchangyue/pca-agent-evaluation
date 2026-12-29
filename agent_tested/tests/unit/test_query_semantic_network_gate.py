from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import pca_research_agent.evidence.network_execution as network_execution_module
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptError,
    EvidenceNetworkAttemptEventType,
    EvidenceNetworkAttemptStore,
    EvidenceNetworkTerminalClass,
)
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationError,
    QuerySemanticValidationStatus,
    QuerySemanticValidationStore,
    audit_persisted_search_query_semantics,
)
from pca_research_agent.evidence.relevance import (
    PubMedRelevanceWorkflow,
    RelevanceScreeningError,
    RelevanceWorkflowStore,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidenceLaneProjector,
)
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeResponse,
)
from tests.unit.test_evidence_network_execution import (
    _Crash,
    _executor,
    _release,
)
from tests.unit.test_evidence_network_manifest_v3 import _authority


def _pass_esearch() -> dict[str, object]:
    payload = _esearch("111")
    payload["esearchresult"]["querytranslation"] = (
        '"prostatic neoplasms"[MeSH Terms] AND '
        '("neuroendocrine prostate cancer"[Title/Abstract] OR '
        '"NEPC"[Title/Abstract])'
    )
    return payload


def _semantic_report(root: Path, attempt) -> object:
    event = next(
        item
        for item in attempt.events
        if item.event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND
    )
    artifact = event.query_semantic_validation_artifact
    assert artifact is not None
    validation_id = Path(str(artifact["relative_path"])).parent.name
    return (
        QuerySemanticValidationStore(root)
        .load(
            task_id=attempt.context.task_id,
            validation_id=validation_id,
        )
        .report
    )


def _projection_request(candidate, terminal) -> EvidenceLaneProjectionRequest:
    return EvidenceLaneProjectionRequest(
        task_id=candidate.task_id,
        research_question_graph_id=candidate.research_question_graph_id,
        research_question_node_id=candidate.selected_question_node["node_id"],
        evidence_manifest_id=Path(
            str(terminal.search_manifest_artifact["relative_path"])
        ).parent.name,
        citation_verification_id=Path(
            str(terminal.citation_manifest_artifact["relative_path"])
        ).parent.name,
    )


def test_v0_2_pass_orders_search_semantics_before_citation(tmp_path: Path) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_pass_esearch()),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )

    result = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.schema_version == "0.2.0"
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
    )
    assert result.attempt.terminal.query_semantic_status == "PASS"
    assert len(client.calls) == 3
    assert [event.event_type for event in result.attempt.events] == [
        EvidenceNetworkAttemptEventType.ATTEMPT_STARTED,
        EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
        EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND,
        EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
        EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
    ]
    assert _semantic_report(tmp_path, result.attempt).status is (QuerySemanticValidationStatus.PASS)


def test_v0_3_unbounded_count_over_limit_stops_before_citation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
        maximum_total_count_for_citation=20,
    )
    over_limit = _pass_esearch()
    over_limit["esearchresult"]["count"] = "21"
    constructor_calls = 0

    class _ForbiddenCitationVerifier:
        def __init__(self, *_args, **_kwargs) -> None:
            nonlocal constructor_calls
            constructor_calls += 1
            raise AssertionError("Citation verifier must not be constructed")

    monkeypatch.setattr(
        network_execution_module,
        "PubMedCitationVerifier",
        _ForbiddenCitationVerifier,
    )
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=over_limit),
            _FakeResponse(200, payload=_esummary("111")),
        ],
    )

    result = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_RESULT_SET_LIMIT_BLOCKED
    )
    assert result.attempt.terminal.query_semantic_status == "PASS"
    assert result.attempt.terminal.citation_manifest_artifact is None
    assert result.attempt.terminal.request_count == 2
    assert constructor_calls == 0
    assert len(client.calls) == 2


def test_v0_3_unbounded_count_at_limit_can_reach_citation(tmp_path: Path) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
        maximum_total_count_for_citation=20,
    )
    at_limit = _pass_esearch()
    at_limit["esearchresult"]["count"] = "20"
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=at_limit),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )

    result = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
    )
    assert len(client.calls) == 3


def test_v0_2_blocked_never_constructs_citation_verifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )
    constructor_calls = 0

    class _ForbiddenCitationVerifier:
        def __init__(self, *_args, **_kwargs) -> None:
            nonlocal constructor_calls
            constructor_calls += 1
            raise AssertionError("Citation verifier must not be constructed")

    monkeypatch.setattr(
        network_execution_module,
        "PubMedCitationVerifier",
        _ForbiddenCitationVerifier,
    )
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ],
    )

    result = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED
    )
    assert result.attempt.terminal.query_semantic_status == "BLOCKED"
    assert result.attempt.terminal.citation_manifest_artifact is None
    assert constructor_calls == 0
    assert len(client.calls) == 2


def test_v0_2_zero_result_with_dropped_branch_is_semantic_blocked(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )
    empty = _esearch("111")
    empty["esearchresult"].update({"count": "0", "retmax": "0", "idlist": []})
    executor, client = _executor(
        tmp_path,
        [_FakeResponse(200, payload=empty)],
    )

    result = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED
    )
    assert result.attempt.terminal.search_status == "COMPLETE"
    assert result.attempt.terminal.request_count == 1
    assert len(client.calls) == 1


def test_v0_2_semantic_pass_precedes_partial_search_validation(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )
    partial = _pass_esearch()
    partial["esearchresult"].update({"count": "2", "retmax": "2", "idlist": ["111", "222"]})
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=partial),
            _FakeResponse(200, payload=_esummary("111")),
        ],
    )

    result = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_VALIDATION_BLOCKED
    )
    assert result.attempt.terminal.query_semantic_status == "PASS"
    assert result.attempt.terminal.search_status == "PARTIAL"
    assert result.attempt.terminal.citation_manifest_artifact is None
    assert len(client.calls) == 2


def test_v0_2_proof_integrity_failure_reaches_terminal_as_closed_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )

    def fail_with_source_drift(**_kwargs):
        raise QuerySemanticValidationError(
            "test source drift",
            reason_code="QUERY_SEMANTIC_SOURCE_DRIFT",
        )

    monkeypatch.setattr(
        network_execution_module,
        "audit_persisted_search_query_semantics",
        fail_with_source_drift,
    )
    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_pass_esearch()),
            _FakeResponse(200, payload=_esummary("111")),
        ],
    )

    result = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (EvidenceNetworkTerminalClass.ATTEMPT_FAILED)
    assert result.attempt.terminal.normalized_failure_code == ("QUERY_SEMANTIC_SOURCE_DRIFT")
    assert len(client.calls) == 2


def test_v0_2_semantic_block_replays_after_completed_event_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )
    constructor_calls = 0

    class _ForbiddenCitationVerifier:
        def __init__(self, *_args, **_kwargs) -> None:
            nonlocal constructor_calls
            constructor_calls += 1
            raise AssertionError("Citation verifier must not be constructed")

    monkeypatch.setattr(
        network_execution_module,
        "PubMedCitationVerifier",
        _ForbiddenCitationVerifier,
    )

    def crash_after_completed(boundary: str) -> None:
        if boundary == "ATTEMPT_COMPLETED":
            raise _Crash

    first, first_client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ],
        fault_hook=crash_after_completed,
    )
    with pytest.raises(_Crash):
        first.advance(
            release_bundle=_release(tmp_path, context),
            context=context,
        )
    pending = EvidenceNetworkAttemptStore(tmp_path).load(
        task_id=context.task_id,
        attempt_id=context.attempt_id,
    )
    assert pending.terminal is None
    assert pending.events[-1].event_type is (EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED)
    assert len(first_client.calls) == 2

    resumed, resumed_client = _executor(tmp_path, [])
    result = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )
    repeated = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt == repeated.attempt
    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED
    )
    assert result.attempt.terminal.completed_at_utc == (pending.events[-1].occurred_at_utc)
    assert resumed_client.calls == []
    assert constructor_calls == 0


def test_v0_2_store_rejects_direct_search_to_citation_bypass(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )

    def crash_after_search_binding(boundary: str) -> None:
        if boundary == "SEARCH_RESULT_BOUND":
            raise _Crash

    executor, client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_pass_esearch()),
            _FakeResponse(200, payload=_esummary("111")),
        ],
        fault_hook=crash_after_search_binding,
    )
    with pytest.raises(_Crash):
        executor.advance(
            release_bundle=_release(tmp_path, context),
            context=context,
        )
    assert len(client.calls) == 2

    with pytest.raises(EvidenceNetworkAttemptError, match="order is invalid"):
        EvidenceNetworkAttemptStore(tmp_path).append_event(
            context=context,
            event_type="CITATION_REQUEST_STARTED",
            occurred_at_utc="2026-08-13T21:00:01+00:00",
            operation_kind="CITATION",
            generation=1,
            operation_request_sha256="f" * 64,
        )


def test_v0_2_store_rejects_citation_after_nonpass_semantic_event(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )

    def crash_after_semantic_binding(boundary: str) -> None:
        if boundary == "QUERY_SEMANTIC_VALIDATION_BOUND":
            raise _Crash

    executor, _client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ],
        fault_hook=crash_after_semantic_binding,
    )
    with pytest.raises(_Crash):
        executor.advance(
            release_bundle=_release(tmp_path, context),
            context=context,
        )

    with pytest.raises(EvidenceNetworkAttemptError, match="Non-PASS"):
        EvidenceNetworkAttemptStore(tmp_path).append_event(
            context=context,
            event_type="CITATION_REQUEST_STARTED",
            occurred_at_utc="2026-08-13T21:00:01+00:00",
            operation_kind="CITATION",
            generation=1,
            operation_request_sha256="f" * 64,
        )


def test_v0_2_pass_replays_after_completed_event_without_network(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )

    def crash_after_completed(boundary: str) -> None:
        if boundary == "ATTEMPT_COMPLETED":
            raise _Crash

    first, first_client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_pass_esearch()),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
        fault_hook=crash_after_completed,
    )
    with pytest.raises(_Crash):
        first.advance(
            release_bundle=_release(tmp_path, context),
            context=context,
        )
    pending = EvidenceNetworkAttemptStore(tmp_path).load(
        task_id=context.task_id,
        attempt_id=context.attempt_id,
    )
    assert pending.terminal is None
    assert pending.events[-1].event_type is (EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED)
    assert len(first_client.calls) == 3

    resumed, resumed_client = _executor(tmp_path, [])
    result = resumed.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    assert result.attempt.terminal is not None
    assert result.attempt.terminal.terminal_class is (
        EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE
    )
    assert result.attempt.terminal.completed_at_utc == (pending.events[-1].occurred_at_utc)
    assert resumed_client.calls == []


def test_v0_1_persisted_search_supports_retrospective_audit(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    executor, _client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )
    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )

    audited = audit_persisted_search_query_semantics(
        runs_root=tmp_path,
        task_id=context.task_id,
        attempt_id=context.attempt_id,
        generation=1,
        validation_mode="RETROSPECTIVE_AUDIT",
    )

    assert execution.attempt.terminal is not None
    assert audited.report.validation_mode.value == "RETROSPECTIVE_AUDIT"
    assert audited.report.status is QuerySemanticValidationStatus.BLOCKED
    assert audited.report.can_proceed_to_citation_verification is False


def test_managed_relevance_binds_exact_pass_report_in_snapshot_v2(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )
    executor, _client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_pass_esearch()),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )
    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )
    terminal = execution.attempt.terminal
    assert terminal is not None
    search_id = Path(str(terminal.search_manifest_artifact["relative_path"])).parent.name
    citation_id = Path(str(terminal.citation_manifest_artifact["relative_path"])).parent.name

    prepared = PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(tmp_path)).prepare(
        task_id=context.task_id,
        evidence_manifest_id=search_id,
        citation_verification_id=citation_id,
        research_question_graph_id="graph_fixture_1",
        research_question_node_id="node_fixture_1",
        research_question="What characterizes neuroendocrine prostate cancer?",
    )
    snapshot = RelevanceWorkflowStore(tmp_path).load_stage(
        task_id=context.task_id,
        workflow_id=prepared["run_state"]["workflow_id"],
        artifact_type="abstract_snapshot",
    )
    snapshot_schema = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "schemas"
            / "relevance_abstract_snapshot_v2.schema.json"
        ).read_text(encoding="utf-8")
    )
    Draft202012Validator(snapshot_schema).validate(snapshot)

    assert snapshot["schema_version"] == "2.0.0"
    assert snapshot["query_semantic_validation_artifact"] == (
        terminal.query_semantic_validation_artifact
    )


def test_relevance_snapshot_v2_schema_is_enforced_before_write(
    tmp_path: Path,
) -> None:
    with pytest.raises(RelevanceScreeningError, match="schema validation"):
        RelevanceWorkflowStore(tmp_path).write_stage(
            task_id="snapshot-schema-task",
            workflow_id="relevance_1111111111111111",
            artifact_type="abstract_snapshot",
            payload={"schema_version": "2.0.0"},
        )


def test_managed_relevance_rejects_v3_citation_without_prospective_report(
    tmp_path: Path,
) -> None:
    _candidate, context, _attempt = _authority(tmp_path)
    executor, _client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )
    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )
    terminal = execution.attempt.terminal
    assert terminal is not None
    search_id = Path(str(terminal.search_manifest_artifact["relative_path"])).parent.name
    citation_id = Path(str(terminal.citation_manifest_artifact["relative_path"])).parent.name

    with pytest.raises(
        RelevanceScreeningError,
        match="QUERY_SEMANTIC_REPORT_MISSING",
    ):
        PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(tmp_path)).prepare(
            task_id=context.task_id,
            evidence_manifest_id=search_id,
            citation_verification_id=citation_id,
            research_question_graph_id="graph_fixture_1",
            research_question_node_id="node_fixture_1",
            research_question="What characterizes neuroendocrine prostate cancer?",
        )


def test_managed_projection_requires_exact_prospective_pass(tmp_path: Path) -> None:
    candidate, context, _attempt = _authority(
        tmp_path,
        enable_query_semantic_gate=True,
    )
    executor, _client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_pass_esearch()),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )
    passed_execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )
    passed_terminal = passed_execution.attempt.terminal
    assert passed_terminal is not None

    passed = EvidenceLaneProjector(tmp_path).project(
        _projection_request(candidate, passed_terminal)
    )

    assert passed["nodes"][1]["status"] == "COMPLETED"
    assert passed["nodes"][1]["authoritative_source"]["query_semantic_status"] == "PASS"
    assert (
        passed["nodes"][1]["completion_import_candidate"]["source_terminal"]["disposition"]
        == "IMPORTABLE_SUCCESS"
    )


def test_managed_projection_blocks_legacy_v3_without_proof(tmp_path: Path) -> None:
    candidate, context, _attempt = _authority(tmp_path)
    executor, _client = _executor(
        tmp_path,
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ],
    )
    execution = executor.advance(
        release_bundle=_release(tmp_path, context),
        context=context,
    )
    terminal = execution.attempt.terminal
    assert terminal is not None

    blocked = EvidenceLaneProjector(tmp_path).project(_projection_request(candidate, terminal))

    assert blocked["nodes"][1]["status"] == "BLOCKED"
    assert blocked["nodes"][1]["next_action"] == ("RESOLVE_QUERY_SEMANTIC_VALIDATION")
    assert blocked["nodes"][1]["authoritative_source"]["query_semantic_status"] == "UNAVAILABLE"
    assert (
        blocked["nodes"][1]["authoritative_source"]["query_semantic_reason_code"]
        == "QUERY_SEMANTIC_REPORT_MISSING"
    )
    assert (
        blocked["nodes"][1]["completion_import_candidate"]["source_terminal"]["disposition"]
        == "BLOCKED"
    )
