"""Offline Coordinator routing tests with an injected synthetic decomposition store.

These do not certify a live decomposition or mutate historical sessions.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from pca_research_agent.coordinator import ControlAction, ResearchTaskCoordinator
from pca_research_agent.coordinator.service import _payload_sha256
from pca_research_agent.evidence.entry import (
    EvidenceEntryEligibilityError,
    evidence_entry_runtime_eligible_lanes,
)
from pca_research_agent.evidence.entry_store import EvidenceEntryBundleStoreError
from pca_research_agent.review.service import ScientificReviewer
from tests.unit.test_evidence_entry import _ReviewClient
from tests.unit.test_research_task_coordinator_service import REQUEST_TEXT, _artifact, _bind, _start
from tests.unit.test_route_a_assessment import _assess, _dependencies, _inputs


def _fixture(tmp_path, graph, version="m5-0.3.0"):
    control = _start(tmp_path, coordinator_contract_version=version)
    child = _artifact(
        tmp_path,
        filename="decomposition.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=child,
        payload_digit="2",
    )
    bundle = SimpleNamespace(
        artifact_index_artifact=child,
        decomposition_bundle_id="decomposition_1111111111111111",
        intent={"raw_text": REQUEST_TEXT},
        question_graph=graph.to_dict(),
        scientific_review=ScientificReviewer(_ReviewClient(graph)).review(graph).to_dict(),
    )
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: bundle),
    )
    with control.read_state("task-1") as state:
        pass
    return coordinator, state, bundle


@pytest.mark.parametrize("version", ["m4a-0.1.0", "m5-0.1.0", "m5-0.2.0", "m5-0.3.0"])
def test_versioned_route_preserves_analysis_gap(tmp_path, version):
    coordinator, state, _ = _fixture(tmp_path, _inputs(), version)
    snapshot = coordinator._project_state(state)
    if version != "m5-0.3.0":
        assert snapshot["status"] == "BLOCKED"
        assert "route_a_assessment" not in snapshot
        return
    assert snapshot["next_action"] == "AUTHOR_EVIDENCE_ENTRY"
    assert {key for key, value in snapshot["permissions"].items() if value} == {
        "control_prepare_evidence_entry"
    }
    assessment = snapshot["route_a_assessment"]
    assert assessment["execution_authorized"] is False
    assert all(gap["coverage"] == "UNCOVERED" for gap in assessment["analysis_gaps"])
    context = coordinator._action_context(
        state, action=ControlAction.AUTHOR_EVIDENCE_ENTRY, decision_payload=None
    )
    assert context["intent_payload"]["route_a_assessment"] == assessment
    assert len(context["evidence_entry_eligible_lanes"]) == 2


def test_prepare_and_adopt_context_exclude_dependent_lane(tmp_path):
    graph = _inputs()
    lanes = _assess(graph).independent_lane_ids
    graph = _dependencies(graph, {lanes[0]: ("analysis",), lanes[1]: ()})
    coordinator, state, _ = _fixture(tmp_path, graph)
    context = coordinator._action_context(
        state, action=ControlAction.AUTHOR_EVIDENCE_ENTRY, decision_payload=None
    )
    assert tuple(lane.node_id for lane in context["evidence_entry_eligible_lanes"]) == (lanes[1],)
    assert coordinator._project_state(state)["next_action"] == "AUTHOR_EVIDENCE_ENTRY"


@pytest.mark.parametrize(
    "case", ["dependent", "analysis_prohibited", "download_prohibited", "bad_edges"]
)
def test_unsafe_route_stays_closed(tmp_path, case):
    graph = _inputs()
    if case == "dependent":
        graph = _dependencies(
            graph, {lane: ("analysis",) for lane in _assess(graph).independent_lane_ids}
        )
    elif case == "bad_edges":
        graph = replace(graph, edges=())
    else:
        graph = replace(graph, intent=replace(graph.intent, constraints=("DATA_" + case.upper(),)))
    coordinator, state, _ = _fixture(tmp_path, graph)
    snapshot = coordinator._project_state(state)
    assert snapshot["status"] == "BLOCKED"
    assert not any(snapshot["permissions"].values())
    with pytest.raises(EvidenceEntryEligibilityError):
        coordinator._action_context(
            state, action=ControlAction.AUTHOR_EVIDENCE_ENTRY, decision_payload=None
        )


def test_changed_source_recomputes_gap_binding(tmp_path):
    coordinator, state, bundle = _fixture(tmp_path, _inputs())
    before = coordinator._project_state(state)["route_a_assessment"]
    graph = _inputs()
    bundle.question_graph = replace(
        graph, warnings=graph.warnings + ("synthetic warning",)
    ).to_dict()
    after = coordinator._project_state(state)["route_a_assessment"]
    assert before["graph_sha256"] != after["graph_sha256"]


def test_public_prepare_persists_gap_in_bound_context_and_pending_snapshot(tmp_path):
    coordinator, _, _ = _fixture(tmp_path, _inputs())
    initial = coordinator.inspect(task_id="task-1")
    prepared = coordinator.prepare_research_task_evidence_entry(
        task_id="task-1",
        expected_control_revision=initial["control_revision"],
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "test",
            "host_client_label": "offline fixture",
        },
    )
    assert prepared["context_packet"]["route_a_assessment"] == initial["route_a_assessment"]
    pending = coordinator.inspect(task_id="task-1")
    assert pending["route_a_assessment"] == initial["route_a_assessment"]
    assert pending["route_a_assessment"]["analysis_gaps"]


def test_adoption_verifier_rejects_dependent_selection(tmp_path):
    graph = _inputs()
    lanes = _assess(graph).independent_lane_ids
    graph = _dependencies(graph, {lanes[0]: ("analysis",), lanes[1]: ()})
    coordinator, state, decomposition = _fixture(tmp_path, graph)
    context = coordinator._action_context(
        state, action=ControlAction.AUTHOR_EVIDENCE_ENTRY, decision_payload=None
    )
    unfiltered = evidence_entry_runtime_eligible_lanes(
        graph,
        ScientificReviewer(_ReviewClient(graph)).review(graph),
        context["capability_retrieval"],
        capability_registry=coordinator._capability_registry,
        runtime_registry=coordinator._evidence_runtime_registry,
    )
    dependent = next(lane for lane in unfiltered if lane.node_id == lanes[0])
    candidate = SimpleNamespace(
        selected_question_node={"node_id": lanes[0]},
        selected_question_node_sha256=dependent.node_sha256,
        source_decomposition_bundle_id=decomposition.decomposition_bundle_id,
        source_decomposition_bundle_artifact=decomposition.artifact_index_artifact,
        capability_retrieval_sha256=_payload_sha256(context["capability_retrieval"].to_dict()),
        capability_registry_sha256=coordinator._capability_registry.registry_sha256,
        selection_policy_registry_sha256=coordinator._capability_registry.selection_policy_registry_sha256,
        playbook_registry_sha256=coordinator._capability_registry.playbook_registry_sha256,
        evidence_runtime_registry_sha256=coordinator._evidence_runtime_registry.registry_sha256,
    )
    with pytest.raises(EvidenceEntryBundleStoreError, match="current authoritative sources"):
        coordinator._verify_current_evidence_entry_bundle(
            state=state,
            bundle=SimpleNamespace(candidate=candidate, host_model_action_source_binding={}),
            expected_source_binding={},
        )
    independent = context["evidence_entry_eligible_lanes"][0]
    candidate.selected_question_node = {"node_id": independent.node_id}
    candidate.selected_question_node_sha256 = independent.node_sha256
    coordinator._verify_current_evidence_entry_bundle(
        state=state,
        bundle=SimpleNamespace(candidate=candidate, host_model_action_source_binding={}),
        expected_source_binding={},
    )
