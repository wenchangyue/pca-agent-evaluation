"""Source-bound adoption checks, not a demonstration of a production execution loop."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.store import ResearchPlanStore
from tests.unit.test_plan_execution_runtime import _plan
from tests.unit.test_unified_task_plan import READY_CASES, approve, inputs


def prepared(bridge):
    args, handoff = inputs(bridge, next(c for c in READY_CASES if c["id"] == "open"))
    args.update(scientific_review=approve(handoff["question_graph"]),
                expected_graph_id=handoff["question_graph"]["graph_id"], capability_selections=[])
    return args


def test_real_blocked_plan_cannot_be_adopted_or_create_checkpoint(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args = prepared(bridge)
    preview = bridge.research_task_plan(**args)
    result = bridge.research_task_plan(**args, persist_plan=True, save_checkpoint=True,
                                       expected_plan_id=preview["plan_preview"]["plan_id"])
    assert result["status"] == "PLAN_ADOPTION_BLOCKED"
    assert not result["plan_persisted"] and not any(result["permissions"].values())
    assert not list(tmp_path.rglob("*"))


def test_wrong_plan_identity_rejected(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    with pytest.raises(ValueError, match="expected_plan_id"):
        bridge.research_task_plan(**prepared(bridge), persist_plan=True, expected_plan_id="stale")
    assert not list(tmp_path.rglob("*"))


def synthetic_ready(monkeypatch, bridge):
    # Isolate persistence from missing production capabilities; never register this fixture.
    from pca_research_agent import host_bridge
    def build(self, *, task_id, graph, review, **kwargs):
        return replace(_plan(task_id, two_nodes=False), graph_id=graph.graph_id,
                       review_id=review.review_id)
    monkeypatch.setattr(host_bridge.ResearchPlanBuilder, "build", build)
    bridge._workflow_registry = SimpleNamespace(by_capability=lambda *args:
                                                SimpleNamespace(adapter="tests.pca.test.upstream"))


def test_native_adoption_idempotent_and_partial_checkpoint_recoverable(tmp_path, monkeypatch):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args = prepared(bridge)
    synthetic_ready(monkeypatch, bridge)
    plan_id = "plan_0123456789abcdef"
    real_persist = ResearchPlanStore.persist
    def fail_once(*args, **kwargs):
        raise OSError("simulated interrupted publication")
    monkeypatch.setattr(ResearchPlanStore, "persist", fail_once)
    with pytest.raises(OSError, match="interrupted"):
        bridge.research_task_plan(**args, persist_plan=True, expected_plan_id=plan_id)
    monkeypatch.setattr(ResearchPlanStore, "persist", real_persist)
    first = bridge.research_task_plan(**args, persist_plan=True, expected_plan_id=plan_id)
    assert first["status"] == "PLAN_ADOPTED_NOT_AUTHORIZED"
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    second = bridge.research_task_plan(**args, persist_plan=True, expected_plan_id=plan_id)
    assert first == second
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert len(ResearchPlanStore(tmp_path).plans(task_id=args["task_id"])) == 1
    observed = bridge.inspect_research_task_execution(
        args["task_id"], plan_id, first["planning_checkpoint"]["decomposition_bundle_id"],
    )
    assert observed["status"] == "EXECUTION_STATE_INSPECTED"
    assert observed["nodes"][0]["next_action"] == "TASK_EXECUTION_CONTRACT_REQUIRED"
    assert not observed["can_execute"] and not observed["research_task_completed"]
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_other_root_rejected(tmp_path, monkeypatch):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args = prepared(bridge)
    synthetic_ready(monkeypatch, bridge)
    ResearchPlanStore(tmp_path).persist(replace(_plan(args["task_id"]), plan_id="plan_1111111111111111"))
    with pytest.raises(ValueError, match="already has a plan"):
        bridge.research_task_plan(**args, persist_plan=True, expected_plan_id="plan_0123456789abcdef")


def test_inspection_checks_source_binding_before_runtime(tmp_path, monkeypatch):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    ResearchPlanStore(tmp_path).persist(_plan("test-task"))
    monkeypatch.setattr(bridge, "resume_research_task_planning", lambda *args: {
        "question_graph": {"graph_id": "different"}, "scientific_review": {"review_id": "review_test"}})
    with pytest.raises(ValueError, match="exact reviewed source"):
        bridge.inspect_research_task_execution("test-task", "plan_0123456789abcdef", "test-bundle")


def test_mcp_inspection_delegates(monkeypatch):
    from pca_research_agent import mcp_server
    monkeypatch.setattr(mcp_server.bridge, "inspect_research_task_execution", lambda *args: {"args": args})
    assert mcp_server.inspect_research_task_execution("t", "p", "d") == {"args": ("t", "p", "d")}
