from __future__ import annotations

import hashlib
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from pca_research_agent.coordinator import (
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.evidence.entry import EVIDENCE_ENTRY_REVIEW_DIMENSIONS
from pca_research_agent.evidence.runtime_registry import EvidenceRuntimeRegistry
from pca_research_agent.host_bridge import (
    CodexHostBridge,
    E2nHostBridgeError,
    EvidenceEntryHostBridgeError,
)
from pca_research_agent.planning.focus_store import FocusedPlanEntryStore
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from tests.fixtures.non_recipe_registry import legacy_registries, legacy_registry_kwargs

REQUEST_TEXT = "全面研究 AR 在前列腺癌中的机制并分析数据"
EXECUTOR = {
    "model_provider_label": "OpenAI",
    "model_name_label": "gpt-5.6-sol",
    "host_client_label": "Codex",
}


def _sha256(payload: Mapping[str, Any]) -> str:
    content = canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="test payload cannot be canonicalized",
    )
    return hashlib.sha256(content).hexdigest()


def _approved_review(graph: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} passes for this bounded scope.",
                "affected_node_ids": [],
            }
            for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
        ],
        "node_reviews": [
            {
                "node_id": node["node_id"],
                "verdict": "KEEP",
                "rationale": "The node is proportionate to the stated scope.",
                "revised_question": None,
            }
            for node in graph["nodes"]
        ],
        "missing_questions": [],
        "clarification_questions": [],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": "The complete graph is approved for this engineering test.",
    }


def _host_stage_receipt(
    *,
    stage_name: str,
    source_sha256: str,
    predecessor_sha256: str | None,
    result_sha256: str,
) -> dict[str, Any]:
    tool_names = {
        "Intent": "get_question_candidates",
        "QuestionGraph": "finalize_scientific_decomposition",
        "ScientificReview": "persist_task_decomposition_bundle",
        "FocusedSelection": "propose_focused_plan",
        "FocusedScientificReview": "finalize_focused_plan_review",
    }
    return {
        "stage_name": stage_name,
        "host_tool_name": tool_names[stage_name],
        "host_bridge_contract_version": "m4e-0.1.0",
        "source_payload_sha256": source_sha256,
        "predecessor_result_sha256": predecessor_sha256,
        "structured_result_sha256": result_sha256,
        **EXECUTOR,
        "host_session_label_sha256": hashlib.sha256(b"host-session-1").hexdigest(),
        "identity_assurance": "PROVIDER_VERIFIED",
        "independence_assurance": "DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
        "runtime_verifiable_model_identity": True,
        "usage_disposition": "UNAVAILABLE",
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }


def _evidence_host_stage_receipt(
    *,
    stage_name: str,
    source_sha256: str,
    predecessor_sha256: str | None,
    result_sha256: str,
) -> dict[str, Any]:
    tool_names = {
        "EvidenceEntryCandidate": "propose_evidence_entry",
        "EvidenceEntryScientificReview": "finalize_evidence_entry_review",
    }
    return {
        "stage_name": stage_name,
        "host_tool_name": tool_names[stage_name],
        "host_bridge_contract_version": "m4f-0.1.0",
        "source_payload_sha256": source_sha256,
        "predecessor_result_sha256": predecessor_sha256,
        "structured_result_sha256": result_sha256,
        **EXECUTOR,
        "host_session_label_sha256": hashlib.sha256(b"host-evidence-session-1").hexdigest(),
        "identity_assurance": "SELF_ASSERTED_HOST",
        "independence_assurance": (
            "NOT_APPLICABLE"
            if stage_name == "EvidenceEntryCandidate"
            else "SAME_SESSION_NOT_INDEPENDENT"
        ),
        "runtime_verifiable_model_identity": False,
        "usage_disposition": "UNAVAILABLE",
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }


def _approved_evidence_entry_review() -> dict[str, Any]:
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": (
                    "The proposed bibliographic entry is bounded and preserves "
                    "the approved question context."
                ),
            }
            for dimension in EVIDENCE_ENTRY_REVIEW_DIMENSIONS
        ],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": ("The prospective Search-to-Citation entry may proceed to researcher decision."),
    }


def _persist_host_decomposition(
    bridge: CodexHostBridge,
    *,
    task_id: str,
    source_binding: Mapping[str, Any],
    text: str = REQUEST_TEXT,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prepared_intent = bridge.prepare_intent(
        text,
        host_model_action_source_binding=source_binding,
    )
    assert prepared_intent["host_model_action_source_binding"] == source_binding
    intent = prepared_intent["candidate_intent"]
    candidates = bridge.get_question_candidates(
        text,
        intent,
        host_model_action_source_binding=source_binding,
    )
    intent = candidates["validated_intent"]
    selected_nodes = [
        {
            "node_id": node["node_id"],
            "question": node["question"],
            "why_included": node["why_included"],
            "selection_reason": "Retained from the bounded playbook candidate set.",
        }
        for node in candidates["candidate_nodes"]
    ]
    graph = bridge.finalize_decomposition(
        text,
        intent,
        selected_nodes,
        host_model_action_source_binding=source_binding,
    )
    graph_payload = dict(graph)
    graph_payload.pop("host_model_action_source_binding")
    graph_payload.pop("host_stage_receipt_basis")
    review_payload = _approved_review(graph_payload)
    review = bridge.finalize_scientific_review(
        text,
        intent,
        selected_nodes,
        review_payload,
        host_model_action_source_binding=source_binding,
    )
    persisted = bridge.persist_task_decomposition_bundle(
        text,
        task_id,
        intent,
        selected_nodes,
        review_payload,
        host_model_action_source_binding=source_binding,
    )
    assert persisted["source_type"] == "CODEX_HOST_HANDOFF"
    assert persisted["host_model_action_source_binding"] == source_binding
    return (
        intent,
        graph_payload,
        {
            "review": review,
            "persisted": persisted,
            "receipt_bases": [
                candidates["host_stage_receipt_basis"],
                graph["host_stage_receipt_basis"],
                persisted["host_stage_receipt_basis"],
            ],
        },
    )


def _decomposition_stage_receipts(
    *,
    prepared: Mapping[str, Any],
    intent: Mapping[str, Any],
    graph: Mapping[str, Any],
    child: Mapping[str, Any],
) -> list[dict[str, Any]]:
    intent_sha = _sha256(intent)
    graph_sha = _sha256(graph)
    return [
        _host_stage_receipt(
            stage_name="Intent",
            source_sha256=prepared["model_action_request"]["context_payload_sha256"],
            predecessor_sha256=None,
            result_sha256=intent_sha,
        ),
        _host_stage_receipt(
            stage_name="QuestionGraph",
            source_sha256=_sha256(
                {
                    "research_intent": intent,
                    "predecessor_result_sha256": intent_sha,
                }
            ),
            predecessor_sha256=intent_sha,
            result_sha256=graph_sha,
        ),
        _host_stage_receipt(
            stage_name="ScientificReview",
            source_sha256=_sha256(
                {
                    "research_question_graph": graph,
                    "predecessor_result_sha256": graph_sha,
                }
            ),
            predecessor_sha256=graph_sha,
            result_sha256=child["artifact_index_artifact"]["sha256"],
        ),
    ]


def test_decompose_host_handoff_adopts_and_exactly_replays(tmp_path: Path) -> None:
    bridge = CodexHostBridge(e2n_runs_root=tmp_path, **legacy_registry_kwargs(tmp_path))
    started = bridge.start_research_task("host-task", REQUEST_TEXT)
    prepared = bridge.prepare_research_task_model_action(
        "host-task",
        started["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )

    assert prepared["status"] == "MODEL_ACTION_REQUEST_PREPARED"
    assert prepared["control_revision"] == 2
    pending = bridge.research_task_state("host-task")
    assert pending["status"] == "MODEL_ACTION_RESULT_REQUIRED"
    assert pending["permissions"]["control_adopt_host_model_result"] is True
    assert pending["permissions"]["control_resume_interrupted_action"] is False
    replayed_prepare = bridge.prepare_research_task_model_action(
        "host-task",
        started["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )
    assert replayed_prepare == prepared
    with pytest.raises(ResearchTaskCoordinatorActionError):
        bridge.prepare_research_task_model_action(
            "host-task",
            prepared["control_revision"],
            "DECOMPOSE",
            {**EXECUTOR, "model_name_label": "different-model"},
        )

    intent, graph, outputs = _persist_host_decomposition(
        bridge,
        task_id="host-task",
        source_binding=prepared["host_model_action_source_binding"],
    )
    child = outputs["persisted"]
    intent_result_sha = _sha256(intent)
    graph_result_sha = _sha256(graph)
    stages = [
        _host_stage_receipt(
            stage_name="Intent",
            source_sha256=prepared["model_action_request"]["context_payload_sha256"],
            predecessor_sha256=None,
            result_sha256=intent_result_sha,
        ),
        _host_stage_receipt(
            stage_name="QuestionGraph",
            source_sha256=_sha256(
                {
                    "research_intent": intent,
                    "predecessor_result_sha256": intent_result_sha,
                }
            ),
            predecessor_sha256=intent_result_sha,
            result_sha256=graph_result_sha,
        ),
        _host_stage_receipt(
            stage_name="ScientificReview",
            source_sha256=_sha256(
                {
                    "research_question_graph": graph,
                    "predecessor_result_sha256": graph_result_sha,
                }
            ),
            predecessor_sha256=graph_result_sha,
            result_sha256=child["artifact_index_artifact"]["sha256"],
        ),
    ]
    for stage, basis in zip(stages, outputs["receipt_bases"], strict=True):
        assert {key: stage[key] for key in basis} == basis
    adopted = bridge.adopt_research_task_model_action_result(
        "host-task",
        prepared["control_revision"],
        "DECOMPOSE",
        prepared["action_key_sha256"],
        child["decomposition_bundle_id"],
        stages,
    )

    assert adopted["control_revision"] == 3
    replayed = bridge.adopt_research_task_model_action_result(
        "host-task",
        prepared["control_revision"],
        "DECOMPOSE",
        prepared["action_key_sha256"],
        child["decomposition_bundle_id"],
        stages,
    )
    assert replayed == adopted

    changed = [dict(item) for item in stages]
    changed[1]["source_payload_sha256"] = "f" * 64
    with pytest.raises(ResearchTaskCoordinatorActionError):
        bridge.adopt_research_task_model_action_result(
            "host-task",
            prepared["control_revision"],
            "DECOMPOSE",
            prepared["action_key_sha256"],
            child["decomposition_bundle_id"],
            changed,
        )


def test_pending_host_intent_rejects_provider_resume(tmp_path: Path) -> None:
    bridge = CodexHostBridge(e2n_runs_root=tmp_path, **legacy_registry_kwargs(tmp_path))
    started = bridge.start_research_task("host-pending", REQUEST_TEXT)
    bridge.prepare_research_task_model_action(
        "host-pending",
        started["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )

    with pytest.raises(ResearchTaskCoordinatorActionError):
        bridge.advance_research_task(
            "host-pending",
            2,
            "DECOMPOSE",
        )


def test_concurrent_prepare_and_adopt_return_one_exact_result(tmp_path: Path) -> None:
    bridge = CodexHostBridge(e2n_runs_root=tmp_path, **legacy_registry_kwargs(tmp_path))
    started = bridge.start_research_task("host-concurrent", REQUEST_TEXT)
    prepare_barrier = Barrier(2)

    def prepare() -> dict[str, Any]:
        prepare_barrier.wait()
        return bridge.prepare_research_task_model_action(
            "host-concurrent",
            started["control_revision"],
            "DECOMPOSE",
            EXECUTOR,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        prepared_results = list(executor.map(lambda _: prepare(), range(2)))
    assert prepared_results[0] == prepared_results[1]
    prepared = prepared_results[0]
    intent, graph, outputs = _persist_host_decomposition(
        bridge,
        task_id="host-concurrent",
        source_binding=prepared["host_model_action_source_binding"],
    )
    child = outputs["persisted"]
    stages = _decomposition_stage_receipts(
        prepared=prepared,
        intent=intent,
        graph=graph,
        child=child,
    )
    adopt_barrier = Barrier(2)

    def adopt() -> dict[str, Any]:
        adopt_barrier.wait()
        return bridge.adopt_research_task_model_action_result(
            "host-concurrent",
            prepared["control_revision"],
            "DECOMPOSE",
            prepared["action_key_sha256"],
            child["decomposition_bundle_id"],
            stages,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        adopted_results = list(executor.map(lambda _: adopt(), range(2)))
    assert adopted_results[0] == adopted_results[1]
    assert adopted_results[0]["control_revision"] == 3


def test_unfulfilled_prepare_is_auditable_and_new_task_id_can_continue(
    tmp_path: Path,
) -> None:
    bridge = CodexHostBridge(e2n_runs_root=tmp_path, **legacy_registry_kwargs(tmp_path))
    first = bridge.start_research_task("host-unfulfilled", REQUEST_TEXT)
    blocked = bridge.prepare_research_task_model_action(
        "host-unfulfilled",
        first["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )
    original_state = bridge.research_task_state("host-unfulfilled")
    assert original_state["status"] == "MODEL_ACTION_RESULT_REQUIRED"
    assert original_state["control_revision"] == blocked["control_revision"]

    second = bridge.start_research_task("host-replacement", REQUEST_TEXT)
    replacement = bridge.prepare_research_task_model_action(
        "host-replacement",
        second["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )
    assert replacement["model_action_request"]["task_id"] == "host-replacement"
    assert (
        replacement["model_action_request"]["model_action_request_id"]
        != blocked["model_action_request"]["model_action_request_id"]
    )


def test_review_stages_reject_mutated_host_source_binding(tmp_path: Path) -> None:
    bridge = CodexHostBridge(e2n_runs_root=tmp_path, **legacy_registry_kwargs(tmp_path))
    started = bridge.start_research_task("host-review-binding", REQUEST_TEXT)
    prepared = bridge.prepare_research_task_model_action(
        "host-review-binding",
        started["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )
    binding = prepared["host_model_action_source_binding"]
    intent_candidate = bridge.prepare_intent(
        REQUEST_TEXT,
        host_model_action_source_binding=binding,
    )["candidate_intent"]
    candidates = bridge.get_question_candidates(
        REQUEST_TEXT,
        intent_candidate,
        host_model_action_source_binding=binding,
    )
    intent = candidates["validated_intent"]
    selections = [
        {
            "node_id": node["node_id"],
            "question": node["question"],
            "why_included": node["why_included"],
            "selection_reason": "Retained for the binding test.",
        }
        for node in candidates["candidate_nodes"]
    ]
    graph = bridge.finalize_decomposition(
        REQUEST_TEXT,
        intent,
        selections,
        host_model_action_source_binding=binding,
    )
    graph.pop("host_model_action_source_binding")
    graph.pop("host_stage_receipt_basis")
    mutated = {**binding, "expected_action_key_sha256": "f" * 64}

    with pytest.raises(E2nHostBridgeError, match="differs from its immutable"):
        bridge.prepare_scientific_review(
            REQUEST_TEXT,
            intent,
            selections,
            host_model_action_source_binding=mutated,
        )
    with pytest.raises(E2nHostBridgeError, match="differs from its immutable"):
        bridge.finalize_scientific_review(
            REQUEST_TEXT,
            intent,
            selections,
            _approved_review(graph),
            host_model_action_source_binding=mutated,
        )


def test_focus_select_host_handoff_stops_for_researcher_decision(
    tmp_path: Path,
) -> None:
    text = "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
    capabilities, workflows = legacy_registries(tmp_path, synthetic=True)
    bridge = CodexHostBridge(
        registry_path=capabilities.playbook_registry_path,
        e2n_runs_root=tmp_path,
        capability_registry=capabilities,
        workflow_registry=workflows,
    )
    started = bridge.start_research_task("host-focus", text)
    decompose = bridge.prepare_research_task_model_action(
        "host-focus",
        started["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )
    intent, graph, outputs = _persist_host_decomposition(
        bridge,
        task_id="host-focus",
        source_binding=decompose["host_model_action_source_binding"],
        text=text,
    )
    decomposition = outputs["persisted"]
    intent_sha = _sha256(intent)
    graph_sha = _sha256(graph)
    decompose_stages = [
        _host_stage_receipt(
            stage_name="Intent",
            source_sha256=decompose["model_action_request"]["context_payload_sha256"],
            predecessor_sha256=None,
            result_sha256=intent_sha,
        ),
        _host_stage_receipt(
            stage_name="QuestionGraph",
            source_sha256=_sha256(
                {
                    "research_intent": intent,
                    "predecessor_result_sha256": intent_sha,
                }
            ),
            predecessor_sha256=intent_sha,
            result_sha256=graph_sha,
        ),
        _host_stage_receipt(
            stage_name="ScientificReview",
            source_sha256=_sha256(
                {
                    "research_question_graph": graph,
                    "predecessor_result_sha256": graph_sha,
                }
            ),
            predecessor_sha256=graph_sha,
            result_sha256=decomposition["artifact_index_artifact"]["sha256"],
        ),
    ]
    ready = bridge.adopt_research_task_model_action_result(
        "host-focus",
        decompose["control_revision"],
        "DECOMPOSE",
        decompose["action_key_sha256"],
        decomposition["decomposition_bundle_id"],
        decompose_stages,
    )
    assert ready["status"] == "READY_FOR_FOCUS_SELECTION"

    focus = bridge.prepare_research_task_model_action(
        "host-focus",
        ready["control_revision"],
        "FOCUS_SELECT",
        EXECUTOR,
    )
    eligible = focus["context_packet"]["runtime_eligible_selections"]
    assert eligible
    selections = [
        {
            "node_id": item["node_id"],
            "capability_id": item["capability_id"],
            "version": item["version"],
            "focus_reason": "Retain this exact registered test Runtime.",
        }
        for item in eligible
    ]
    proposal = bridge.propose_focused_plan(
        "host-focus",
        decomposition["decomposition_bundle_id"],
        selections,
        "Codex Host",
        "Exercise the exact registered survival-analysis slice.",
        focus["host_model_action_source_binding"],
    )
    entry_store = FocusedPlanEntryStore(
        tmp_path,
        capability_registry=capabilities,
        workflow_registry=workflows,
    )
    candidate = entry_store.load_candidate(
        task_id="host-focus",
        focused_plan_candidate_id=proposal["focused_plan_candidate_id"],
    ).candidate
    review = bridge.finalize_focused_plan_review(
        "host-focus",
        candidate.focused_plan_candidate_id,
        _approved_review(candidate.focused_graph.to_dict()),
    )
    assert review["host_model_action_source_binding"] == focus["host_model_action_source_binding"]
    selection_sha = proposal["candidate_artifact"]["sha256"]
    focus_stages = [
        _host_stage_receipt(
            stage_name="FocusedSelection",
            source_sha256=focus["model_action_request"]["context_payload_sha256"],
            predecessor_sha256=None,
            result_sha256=selection_sha,
        ),
        _host_stage_receipt(
            stage_name="FocusedScientificReview",
            source_sha256=_sha256(candidate.review_context()),
            predecessor_sha256=selection_sha,
            result_sha256=review["review_index_artifact"]["sha256"],
        ),
    ]
    for stage, basis in zip(
        focus_stages,
        [
            proposal["host_stage_receipt_basis"],
            review["host_stage_receipt_basis"],
        ],
        strict=True,
    ):
        assert {key: stage[key] for key in basis} == basis
    adopted = bridge.adopt_research_task_model_action_result(
        "host-focus",
        focus["control_revision"],
        "FOCUS_SELECT",
        focus["action_key_sha256"],
        review["focused_plan_review_receipt_id"],
        focus_stages,
    )
    assert adopted["status"] == "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
    assert adopted["action_owner"] == "RESEARCHER"


@pytest.fixture
def _legacy_handoff_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Imported continuation helpers construct coordinators without registry arguments.
    capabilities, workflows = legacy_registries(tmp_path)
    monkeypatch.setattr(
        "pca_research_agent.coordinator.service.CapabilityRegistry",
        lambda **kwargs: capabilities,
    )
    monkeypatch.setattr(
        "pca_research_agent.coordinator.service.AnalysisWorkflowRegistry",
        lambda capability_registry=None: workflows,
    )


@pytest.mark.parametrize(
    "contract_version,mixed_analysis",
    [("m4a-0.1.0", False), ("m5-0.3.0", False), ("m5-0.3.0", True),
     ("m5-0.4.0", True)],
)
def test_evidence_entry_host_handoff_is_exact_recoverable_and_network_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    contract_version: str,
    mixed_analysis: bool,
    _legacy_handoff_defaults: None,
) -> None:
    text = "神经内分泌前列腺癌到底有什么特征？"
    if mixed_analysis:
        text += "并分析 SPOP 和 ERG 基因突变的互斥关系。"

    def reject_adapter_construction(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("M4f must not construct the PubMed network adapter")

    monkeypatch.setattr(
        "pca_research_agent.evidence.pubmed.PubMedEUtilitiesAdapter.__init__",
        reject_adapter_construction,
    )
    bridge = CodexHostBridge(e2n_runs_root=tmp_path, **legacy_registry_kwargs(tmp_path))
    started = bridge.start_research_task(
        "host-evidence", text, coordinator_contract_version=contract_version
    )
    decompose = bridge.prepare_research_task_model_action(
        "host-evidence",
        started["control_revision"],
        "DECOMPOSE",
        EXECUTOR,
    )
    intent, graph, outputs = _persist_host_decomposition(
        bridge,
        task_id="host-evidence",
        source_binding=decompose["host_model_action_source_binding"],
        text=text,
    )
    decomposition = outputs["persisted"]
    ready = bridge.adopt_research_task_model_action_result(
        "host-evidence",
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
    assert ready["status"] == "READY_FOR_EVIDENCE_ENTRY_AUTHORING"
    assert ready["next_action"] == "AUTHOR_EVIDENCE_ENTRY"
    assert ready["permissions"]["control_prepare_evidence_entry"] is True
    assert ready["permissions"]["control_advance_focus_select"] is False
    if mixed_analysis:
        gaps = ready["route_a_assessment"]["analysis_gaps"]
        assert gaps
        assert all(gap["coverage"] == "UNCOVERED" for gap in gaps)

    prepared = bridge.prepare_research_task_evidence_entry(
        "host-evidence",
        ready["control_revision"],
        EXECUTOR,
    )
    assert prepared["model_action_request"]["schema_version"] == "0.2.0"
    assert prepared["context_packet"]["network_execution_authorized"] is False
    assert len(prepared["context_packet"]["evidence_entry_eligible_lanes"]) == (
        3 if mixed_analysis else 2
    )
    assert (
        bridge.prepare_research_task_evidence_entry(
            "host-evidence",
            ready["control_revision"],
            EXECUTOR,
        )
        == prepared
    )

    selected_node_id = prepared["context_packet"]["evidence_entry_eligible_lanes"][0]["node_id"]
    entity_clause = '"neuroendocrine prostate cancer"[Title/Abstract]'
    query = (
        f"({entity_clause} OR NEPC[Title/Abstract]) AND "
        '("prostate neoplasms"[MeSH Terms] OR prostate cancer[Title/Abstract])'
    )
    proposal = bridge.propose_evidence_entry(
        "host-evidence",
        decomposition["decomposition_bundle_id"],
        selected_node_id,
        query,
        100,
        "relevance",
        "Capture the defining terminology and clinicopathologic context of NEPC.",
        entity_clause,
        ["NEPC", "prostate cancer", "definition", "pathology"],
        ["non-prostatic neuroendocrine carcinoma"],
        "Retain treatment-emergent status as unresolved and separate it during screening.",
        prepared["host_model_action_source_binding"],
    )
    assert proposal["candidate"]["network_execution_authorized"] is False
    assert proposal["candidate"]["full_scope_claim"] is False
    if mixed_analysis:
        gap_ids = {gap["node_id"] for gap in gaps}
        assert gap_ids <= set(proposal["candidate"]["visible_omissions"]["unselected_node_ids"])
        assert _sha256(prepared["context_packet"]["research_question_graph"]) == _sha256(graph)
    assert len(proposal["model_request"]["evidence_entry_eligible_lanes"]) == (
        3 if mixed_analysis else 2
    )
    assert (
        proposal["host_stage_receipt_basis"]["structured_result_sha256"]
        == (proposal["candidate_payload_sha256"])
    )

    with pytest.raises(EvidenceEntryHostBridgeError):
        bridge.propose_evidence_entry(
            "host-evidence",
            decomposition["decomposition_bundle_id"],
            "not-an-eligible-node",
            query,
            100,
            "relevance",
            "This node is not authorized.",
            entity_clause,
            ["NEPC"],
            [],
            "Keep unresolved context visible.",
            prepared["host_model_action_source_binding"],
        )

    reviewed = bridge.finalize_evidence_entry_review(
        "host-evidence",
        proposal["candidate"],
        _approved_evidence_entry_review(),
        "host-evidence-review-session",
        EXECUTOR,
    )
    assert reviewed["status"] == "EVIDENCE_ENTRY_RESEARCHER_DECISION_REQUIRED"
    assert reviewed["network_execution_authorized"] is False
    alternate_proposal = bridge.propose_evidence_entry(
        "host-evidence",
        decomposition["decomposition_bundle_id"],
        selected_node_id,
        f"({entity_clause}) AND treatment-emergent[Title/Abstract]",
        50,
        "pub_date",
        "Bound a narrower treatment-emergent terminology query for comparison.",
        entity_clause,
        ["NEPC", "treatment-emergent"],
        [],
        "Keep de novo disease outside this narrower candidate.",
        prepared["host_model_action_source_binding"],
    )
    alternate_reviewed = bridge.finalize_evidence_entry_review(
        "host-evidence",
        alternate_proposal["candidate"],
        _approved_evidence_entry_review(),
        "host-evidence-review-session-2",
        EXECUTOR,
    )
    assert alternate_reviewed["evidence_entry_bundle_id"] != reviewed["evidence_entry_bundle_id"]
    candidate_sha = proposal["candidate_payload_sha256"]
    stages = [
        _evidence_host_stage_receipt(
            stage_name="EvidenceEntryCandidate",
            source_sha256=prepared["model_action_request"]["context_payload_sha256"],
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
    assert [
        {key: stage[key] for key in basis}
        for stage, basis in zip(
            stages,
            [
                proposal["host_stage_receipt_basis"],
                reviewed["host_stage_receipt_basis"],
            ],
            strict=True,
        )
    ] == [
        proposal["host_stage_receipt_basis"],
        reviewed["host_stage_receipt_basis"],
    ]

    adopted = bridge.adopt_research_task_evidence_entry(
        "host-evidence",
        prepared["control_revision"],
        prepared["action_key_sha256"],
        reviewed["evidence_entry_bundle_id"],
        stages,
    )
    evidence_completion = contract_version == "m5-0.4.0"
    assert adopted["status"] == (
        "EVIDENCE_DELIVERY_SCOPE_AUTHORING_REQUIRED" if evidence_completion
        else "EVIDENCE_ENTRY_RESEARCHER_DECISION_REQUIRED"
    )
    assert adopted["action_owner"] == ("MODEL" if evidence_completion else "RESEARCHER")
    assert adopted["automatic_action_allowed"] is False
    assert adopted["permissions"]["control_decide_evidence_network_access"] is not evidence_completion
    assert sum(adopted["permissions"].values()) == 1
    if not evidence_completion:
        assert "No network request has run" in adopted["instructions"]
        with pytest.raises(ResearchTaskCoordinatorActionError):
            ResearchTaskCoordinator(
                tmp_path, **legacy_registry_kwargs(tmp_path),
            ).prepare_research_task_model_action(
                task_id="host-evidence", expected_control_revision=adopted["control_revision"],
                action_type="SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL", executor_assertion=EXECUTOR,
            )
    if mixed_analysis:
        assert adopted["route_a_assessment"]["analysis_gaps"] == gaps
        assert prepared["context_packet"]["route_a_assessment"]["analysis_gaps"] == gaps
        assert adopted["route_a_assessment"]["execution_authorized"] is False
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="No exact bound Host adoption",
    ):
        bridge.adopt_research_task_evidence_entry(
            "host-evidence",
            prepared["control_revision"],
            prepared["action_key_sha256"],
            alternate_reviewed["evidence_entry_bundle_id"],
            stages,
        )
    assert (
        bridge.adopt_research_task_evidence_entry(
            "host-evidence",
            prepared["control_revision"],
            prepared["action_key_sha256"],
            reviewed["evidence_entry_bundle_id"],
            stages,
        )
        == adopted
    )
    assert not (tmp_path / "host-evidence" / "evidence" / "searches").exists()

    if evidence_completion:
        from tests.unit.test_evidence_scope_control import check_evidence_scope_control

        check_evidence_scope_control(tmp_path, graph)
    elif mixed_analysis:
        from tests.unit.test_evidence_delivery_scope_adapter import check_persisted_handoff

        check_persisted_handoff(tmp_path, graph)

    drifted_registry = EvidenceRuntimeRegistry()
    monkeypatch.setattr(drifted_registry, "_registry_sha256", "f" * 64)
    drifted = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_runtime_registry=drifted_registry,
    ).inspect(task_id="host-evidence")
    assert drifted["status"] == "BLOCKED"
    assert drifted["blockers"][0]["code"] == ("HOST_MODEL_ACTION_ARTIFACT_UNTRUSTED")
    assert all(value is False for value in drifted["permissions"].values())
    if mixed_analysis:
        from pca_research_agent.task_completion.evidence_delivery_scope import (
            EvidenceDeliveryScopeAdapter,
            EvidenceDeliveryScopeAdapterError,
        )

        with pytest.raises(EvidenceDeliveryScopeAdapterError, match="verification is blocked"):
            EvidenceDeliveryScopeAdapter(
                ResearchTaskCoordinator(
                    tmp_path, evidence_runtime_registry=drifted_registry,
                    **legacy_registry_kwargs(tmp_path),
                )
            ).prepare(task_id="host-evidence")
