from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from pca_research_agent.coordinator import (
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.store import ResearchTaskControlTransaction
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptEventType,
)
from pca_research_agent.evidence.network_decision import (
    EVIDENCE_NETWORK_CONFIRMATIONS,
)
from pca_research_agent.evidence.network_execution import EvidenceNetworkExecutor
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter
from pca_research_agent.host_bridge import CodexHostBridge
from tests.fixtures.non_recipe_registry import legacy_registry_kwargs
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeClient,
    _FakeResponse,
)
from tests.unit.test_research_task_coordinator_host_handoff import (
    EXECUTOR,
    _approved_evidence_entry_review,
    _decomposition_stage_receipts,
    _evidence_host_stage_receipt,
    _persist_host_decomposition,
)


def _m4f_task(
    root: Path, *, task_id: str, contract_version: str = "m4a-0.1.0"
) -> tuple[dict, dict]:
    text = "神经内分泌前列腺癌到底有什么特征？"
    bridge = CodexHostBridge(e2n_runs_root=root, **legacy_registry_kwargs(root))
    started = bridge.start_research_task(
        task_id, text, coordinator_contract_version=contract_version
    )
    decompose = bridge.prepare_research_task_model_action(
        task_id,
        started["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )
    intent, graph, outputs = _persist_host_decomposition(
        bridge,
        task_id=task_id,
        source_binding=decompose["host_model_action_source_binding"],
        text=text,
    )
    decomposition = outputs["persisted"]
    ready = bridge.adopt_research_task_model_action_result(
        task_id,
        decompose["control_revision"],
        "DECOMPOSE",
        decompose["action_key_sha256"],
        decomposition["decomposition_bundle_id"],
        _decomposition_stage_receipts(
            prepared=decompose,
            intent=intent,
            graph=graph,
            child=decomposition,
        ),
    )
    prepared = bridge.prepare_research_task_evidence_entry(
        task_id,
        ready["control_revision"],
        EXECUTOR,
    )
    selected = prepared["context_packet"]["evidence_entry_eligible_lanes"][0]
    entity_clause = '"neuroendocrine prostate cancer"[Title/Abstract]'
    proposal = bridge.propose_evidence_entry(
        task_id,
        decomposition["decomposition_bundle_id"],
        selected["node_id"],
        (
            f"({entity_clause} OR NEPC[Title/Abstract]) AND "
            '("prostatic neoplasms"[MeSH Terms] OR '
            '"prostate cancer"[Title/Abstract])'
        ),
        20,
        "relevance",
        "Retrieve the bounded NEPC definition and context literature.",
        entity_clause,
        ["NEPC", "prostate cancer", "definition"],
        ["non-prostatic neuroendocrine carcinoma"],
        "Keep de novo and treatment-emergent contexts unresolved and visible.",
        prepared["host_model_action_source_binding"],
    )
    reviewed = bridge.finalize_evidence_entry_review(
        task_id,
        proposal["candidate"],
        _approved_evidence_entry_review(),
        f"{task_id}-review-session",
        EXECUTOR,
    )
    candidate_sha = proposal["candidate_payload_sha256"]
    stages = [
        _evidence_host_stage_receipt(
            stage_name="EvidenceEntryCandidate",
            source_sha256=prepared["model_action_request"][
                "context_payload_sha256"
            ],
            predecessor_sha256=None,
            result_sha256=candidate_sha,
        ),
        _evidence_host_stage_receipt(
            stage_name="EvidenceEntryScientificReview",
            source_sha256=candidate_sha,
            predecessor_sha256=candidate_sha,
            result_sha256=reviewed["artifact_index_artifact"]["sha256"],
        ),
    ]
    adopted = bridge.adopt_research_task_evidence_entry(
        task_id,
        prepared["control_revision"],
        prepared["action_key_sha256"],
        reviewed["evidence_entry_bundle_id"],
        stages,
    )
    return reviewed, adopted


class _Clock:
    def __init__(self) -> None:
        self.value = 100.0

    def now(self) -> float:
        return self.value

    def sleep(self, duration: float) -> None:
        self.value += duration


class _Crash(BaseException):
    pass


def _semantic_esearch(pmid: str = "111") -> dict[str, object]:
    payload = _esearch(pmid)
    payload["esearchresult"]["querytranslation"] = (
        '("neuroendocrine prostate cancer"[Title/Abstract] OR '
        '"NEPC"[Title/Abstract]) AND '
        '("prostatic neoplasms"[MeSH Terms] OR '
        '"prostate cancer"[Title/Abstract])'
    )
    return payload


class _AdapterFactory:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self.client = _FakeClient(responses)
        self.construction_count = 0

    @contextmanager
    def __call__(self, *, runs_root: Path, release_bundle) -> Iterator:
        del release_bundle
        self.construction_count += 1
        clock = _Clock()
        transport = GlobalNCBIHTTPClient(
            runs_root=runs_root,
            client=self.client,
            wall_clock=clock.now,
            sleep=clock.sleep,
        )
        yield PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=transport,
            enforce_rate_limit=False,
        )


def _decision(action: str) -> dict:
    positive = action == "APPROVE"
    return {
        "action": action,
        "researcher_id": "researcher-local-1",
        "decision_reason": f"{action} only this exact bounded request.",
        "confirmations": {
            key: positive for key in EVIDENCE_NETWORK_CONFIRMATIONS
        },
    }


def test_task_facing_approve_executes_one_mock_search_citation(
    tmp_path: Path,
) -> None:
    reviewed, adopted = _m4f_task(tmp_path, task_id="m4g-task-facing")
    factory = _AdapterFactory(
        [
            _FakeResponse(200, payload=_semantic_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ]
    )
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    approved = coordinator.decide_research_task_evidence_network(
        task_id="m4g-task-facing",
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=reviewed["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )

    assert approved["status"] == "READY_FOR_EVIDENCE_NETWORK_EXECUTION"
    assert approved["permissions"]["control_execute_evidence_search_citation"] is True
    assert factory.construction_count == 0
    release = approved["delegated_state"]["execution_release"]
    terminal = coordinator.execute_research_task_evidence_search_citation(
        task_id="m4g-task-facing",
        expected_control_revision=approved["control_revision"],
        expected_execution_release_sha256=release["release_sha256"],
    )

    assert terminal["status"] == "EVIDENCE_SEARCH_CITATION_TERMINAL"
    assert terminal["delegated_state"]["terminal"]["request_count"] == 3
    assert terminal["delegated_state"]["terminal"]["citation_status"] == "VERIFIED"
    assert terminal["delegated_state"]["can_proceed_to_relevance_screening"] is False
    assert factory.construction_count == 1
    assert len(factory.client.calls) == 3


def test_task_facing_query_semantic_block_stops_before_citation(
    tmp_path: Path,
) -> None:
    reviewed, adopted = _m4f_task(tmp_path, task_id="m4h-semantic-block")
    factory = _AdapterFactory(
        [
            _FakeResponse(200, payload=_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ]
    )
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    approved = coordinator.decide_research_task_evidence_network(
        task_id="m4h-semantic-block",
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=reviewed["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )

    release = approved["delegated_state"]["execution_release"]
    terminal = coordinator.execute_research_task_evidence_search_citation(
        task_id="m4h-semantic-block",
        expected_control_revision=approved["control_revision"],
        expected_execution_release_sha256=release["release_sha256"],
    )

    assert terminal["delegated_state"]["terminal"]["terminal_class"] == (
        "QUERY_SEMANTIC_VALIDATION_BLOCKED"
    )
    assert terminal["delegated_state"]["terminal"]["query_semantic_status"] == (
        "BLOCKED"
    )
    assert len(factory.client.calls) == 2
    assert factory.construction_count == 1


def test_task_facing_reject_performs_zero_network_work(tmp_path: Path) -> None:
    reviewed, adopted = _m4f_task(tmp_path, task_id="m4g-task-reject")
    factory = _AdapterFactory([])
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )

    rejected = coordinator.decide_research_task_evidence_network(
        task_id="m4g-task-reject",
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=reviewed["evidence_entry_bundle_id"],
        researcher_decision=_decision("REJECT"),
    )

    assert rejected["status"] == "EVIDENCE_NETWORK_REJECTED"
    assert rejected["delegated_state"]["network_execution_authorized"] is False
    assert factory.construction_count == 0
    assert factory.client.calls == []


def test_task_facing_second_writer_returns_action_in_progress_before_adapter(
    tmp_path: Path,
) -> None:
    reviewed, adopted = _m4f_task(tmp_path, task_id="m4g-task-lock")
    factory = _AdapterFactory([])
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    approved = coordinator.decide_research_task_evidence_network(
        task_id="m4g-task-lock",
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=reviewed["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )
    release = approved["delegated_state"]["execution_release"]

    with coordinator._control.transaction("m4g-task-lock"), pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="ACTION_IN_PROGRESS",
    ):
        coordinator.execute_research_task_evidence_search_citation(
            task_id="m4g-task-lock",
            expected_control_revision=approved["control_revision"],
            expected_execution_release_sha256=release["release_sha256"],
        )

    assert factory.construction_count == 0
    assert factory.client.calls == []


def test_terminal_without_control_binding_is_rebound_without_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reviewed, adopted = _m4f_task(tmp_path, task_id="m4g-terminal-rebind")
    first_factory = _AdapterFactory(
        [
            _FakeResponse(200, payload=_semantic_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ]
    )
    first = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=first_factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    approved = first.decide_research_task_evidence_network(
        task_id="m4g-terminal-rebind",
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=reviewed["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )
    release = approved["delegated_state"]["execution_release"]
    original_binding = ResearchTaskControlTransaction.append_action_binding

    def crash_before_binding(self, **kwargs):
        del self, kwargs
        raise _Crash

    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        crash_before_binding,
    )
    with pytest.raises(_Crash):
        first.execute_research_task_evidence_search_citation(
            task_id="m4g-terminal-rebind",
            expected_control_revision=approved["control_revision"],
            expected_execution_release_sha256=release["release_sha256"],
        )
    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        original_binding,
    )

    replay_factory = _AdapterFactory([])
    replay = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=replay_factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    terminal = replay.execute_research_task_evidence_search_citation(
        task_id="m4g-terminal-rebind",
        expected_control_revision=approved["control_revision"],
        expected_execution_release_sha256=release["release_sha256"],
    )

    assert terminal["status"] == "EVIDENCE_SEARCH_CITATION_TERMINAL"
    assert first_factory.construction_count == 1
    assert len(first_factory.client.calls) == 3
    assert replay_factory.construction_count == 0
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="Completed network release differs",
    ):
        replay.execute_research_task_evidence_search_citation(
            task_id="m4g-terminal-rebind",
            expected_control_revision=terminal["control_revision"],
            expected_execution_release_sha256="f" * 64,
        )


def test_recovery_adopts_published_search_before_authorizing_repeat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reviewed, adopted = _m4f_task(tmp_path, task_id="m4g-adopt-before-repeat")
    first_factory = _AdapterFactory(
        [
            _FakeResponse(200, payload=_semantic_esearch("111")),
            _FakeResponse(200, payload=_esummary("111")),
        ]
    )
    first = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=first_factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    approved = first.decide_research_task_evidence_network(
        task_id="m4g-adopt-before-repeat",
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=reviewed["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )
    release = approved["delegated_state"]["execution_release"]
    original_bind = EvidenceNetworkExecutor._bind_search

    def crash_before_search_binding(self, **kwargs):
        del self, kwargs
        raise _Crash

    monkeypatch.setattr(
        EvidenceNetworkExecutor,
        "_bind_search",
        crash_before_search_binding,
    )
    with pytest.raises(_Crash):
        first.execute_research_task_evidence_search_citation(
            task_id="m4g-adopt-before-repeat",
            expected_control_revision=approved["control_revision"],
            expected_execution_release_sha256=release["release_sha256"],
        )
    monkeypatch.setattr(EvidenceNetworkExecutor, "_bind_search", original_bind)
    pending = first._control.state("m4g-adopt-before-repeat")
    assert pending.pending_action_intent is not None
    assert pending.pending_action_intent.action_key_sha256 is not None

    resumed_factory = _AdapterFactory(
        [_FakeResponse(200, content=_efetch_xml("111"))]
    )
    resumed = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=resumed_factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    terminal = resumed.resume_research_task_evidence_network_attempt(
        task_id="m4g-adopt-before-repeat",
        expected_control_revision=pending.control_revision,
        expected_action_key_sha256=(
            pending.pending_action_intent.action_key_sha256
        ),
        recovery_decision={
            "operator_id": "local-operator-1",
            "decision_reason": "Prior read-only response was not attributable.",
        },
    )

    assert terminal["status"] == "EVIDENCE_SEARCH_CITATION_TERMINAL"
    assert len(first_factory.client.calls) == 2
    assert len(resumed_factory.client.calls) == 1
    attempt = resumed._evidence_network_attempts.load(
        task_id="m4g-adopt-before-repeat",
        attempt_id=pending.pending_action_intent.evidence_network_attempt_id,
    )
    assert EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED not in {
        event.event_type for event in attempt.events
    }
