"""Bounded offline checks of intake-to-native-planning wiring, not science validation."""
import copy

import pytest

from pca_research_agent.decomposition.store import TaskDecompositionBundleStoreError
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from tests.unit.test_unified_intake import CASES, assessment, complete


def inputs(bridge, case):
    handoff = complete(bridge, case)
    assert handoff["status"] == "HANDOFF_READY"
    return {
        "text": case["text"], "task_id": "offline-planning-test",
        "research_intent": handoff["validated_intent"],
        "selected_nodes": case["selected_nodes"], "source_assessment": assessment(case),
        "expected_intent_id": handoff["validated_intent"]["intent_id"],
    }, handoff


def approve(graph):
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [{"dimension": d, "verdict": "PASS", "rationale": "Synthetic check",
                               "affected_node_ids": []} for d in SCIENTIFIC_REVIEW_DIMENSIONS],
        "node_reviews": [{"node_id": n["node_id"], "verdict": "KEEP", "rationale": "Synthetic check",
                          "revised_question": None} for n in graph["nodes"]],
        "missing_questions": [], "clarification_questions": [], "critical_issues": [],
        "warnings": [], "revision_instructions": [], "summary": "Synthetic review fixture",
    }


READY_CASES = [c for c in CASES if c["expected"]["status"] == "HANDOFF_READY"]


@pytest.mark.parametrize("case", READY_CASES, ids=lambda c: c["id"])
def test_exact_graph_survives_review_matching_and_empty_plan(case, tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args, handoff = inputs(bridge, case)
    prepared = bridge.research_task_plan(**args)
    assert prepared["status"] == "HOST_SCIENTIFIC_REVIEW_REQUIRED"
    assert prepared["question_graph"] == handoff["question_graph"]
    args.update(scientific_review=approve(prepared["question_graph"]),
                expected_graph_id=prepared["question_graph"]["graph_id"])
    matched = bridge.research_task_plan(**args)
    assert matched["status"] in {"HOST_CAPABILITY_SELECTION_REQUIRED", "CAPABILITY_GAP_RESOLUTION"}
    assert matched["capability_retrieval"]["graph_id"] == args["expected_graph_id"]
    planned = bridge.research_task_plan(**args, capability_selections=[])
    assert planned["status"] == "PLAN_PREVIEW_BLOCKED"
    assert not planned["plan_persisted"]
    assert not any(planned["permissions"].values())
    assert planned["missing_dependencies"] == handoff["missing_dependencies"]
    assert not list(tmp_path.rglob("*"))


def test_source_and_review_identity_are_not_bypassed():
    bridge = CodexHostBridge()
    args, handoff = inputs(bridge, READY_CASES[0])
    with pytest.raises(ValueError, match="expected_graph_id"):
        bridge.research_task_plan(**args, scientific_review=approve(handoff["question_graph"]),
                                 expected_graph_id="stale")
    corrupted = copy.deepcopy(args)
    corrupted["source_assessment"]["input_sha256"] = "0" * 64
    assert bridge.research_task_plan(**corrupted)["status"] == "HOST_REPAIR"
    with pytest.raises(ValueError, match="source-bound scientific review"):
        bridge.research_task_plan(**args, capability_selections=[])


def test_unregistered_selection_rejected():
    bridge = CodexHostBridge()
    args, handoff = inputs(bridge, READY_CASES[0])
    with pytest.raises(ValueError, match="exact candidate"):
        bridge.research_task_plan(
            **args, scientific_review=approve(handoff["question_graph"]),
            expected_graph_id=handoff["question_graph"]["graph_id"],
            capability_selections=[{"node_id": handoff["branches"][0]["node_id"],
                                    "capability_id": "fake", "version": "1.0.0"}],
        )


def test_registered_candidate_without_runtime_is_not_executable(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    case = next(c for c in READY_CASES if c["id"] == "open")
    args, handoff = inputs(bridge, case)
    args.update(scientific_review=approve(handoff["question_graph"]),
                expected_graph_id=handoff["question_graph"]["graph_id"])
    matched = bridge.research_task_plan(**args)
    selections = [
        {"node_id": match["node_id"], "capability_id": candidate["capability_id"],
         "version": candidate["version"]}
        for match in matched["capability_retrieval"]["node_matches"]
        for candidate in match["candidates"]
    ]
    assert selections
    result = bridge.research_task_plan(**args, capability_selections=selections)
    assert result["plan_preview"]["nodes"]
    assert result["runtime_gaps"]
    assert result["status"] == "PLAN_PREVIEW_BLOCKED"
    assert not any(result["permissions"].values())
    assert not list(tmp_path.rglob("*"))


def test_mcp_continuation_delegates_without_interpreting(monkeypatch):
    from pca_research_agent import mcp_server
    received = {}

    def capture(*args, **kwargs):
        received.update(args=args, kwargs=kwargs)
        return {"status": "sentinel"}

    monkeypatch.setattr(mcp_server.bridge, "research_task_plan", capture)
    assert mcp_server.research_task_plan("q", "t", {}, [], {}, "i") == {"status": "sentinel"}
    assert received["args"] == ("q", "t", {}, [], {}, "i")


def test_checkpoint_reuses_native_bundle_and_fresh_bridge_recovers(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args, handoff = inputs(bridge, next(c for c in READY_CASES if c["id"] == "open"))
    args.update(scientific_review=approve(handoff["question_graph"]),
                expected_graph_id=handoff["question_graph"]["graph_id"], save_checkpoint=True)
    first = bridge.research_task_plan(**args)
    bundle_id = first["planning_checkpoint"]["decomposition_bundle_id"]
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    second = bridge.research_task_plan(**args)
    assert second["planning_checkpoint"]["decomposition_bundle_id"] == bundle_id
    resumed = CodexHostBridge(e2n_runs_root=tmp_path).resume_research_task_planning(
        args["task_id"], bundle_id,
    )
    assert resumed["question_graph"] == first["question_graph"]
    assert resumed["scientific_review"] == first["scientific_review"]
    assert resumed["capability_retrieval"] == first["capability_retrieval"]
    assert not resumed["can_execute"]
    assert not any(resumed["provider_receipts_present"].values())
    after = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after


def test_checkpoint_requires_valid_source_review_and_detects_tampering(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args, handoff = inputs(bridge, READY_CASES[0])
    result = bridge.research_task_plan(**args, save_checkpoint=True)
    assert result["status"] == "HOST_SCIENTIFIC_REVIEW_REQUIRED"
    assert not list(tmp_path.rglob("*"))
    result = bridge.research_task_plan(
        **args, scientific_review=approve(handoff["question_graph"]),
        expected_graph_id=handoff["question_graph"]["graph_id"], save_checkpoint=True,
    )
    bundle_id = result["planning_checkpoint"]["decomposition_bundle_id"]
    source = next(tmp_path.rglob("research_intent.json"))
    source.write_text("{}")
    with pytest.raises(TaskDecompositionBundleStoreError, match="schema validation"):
        bridge.resume_research_task_planning(args["task_id"], bundle_id)
