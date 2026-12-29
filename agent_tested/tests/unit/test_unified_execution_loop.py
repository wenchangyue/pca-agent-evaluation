"""Synthetic native-loop integration; approval/data admission is never mocked in production."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.runtime import PlanExecutionError, PlanExecutionStore
from tests.unit.test_plan_execution_runtime import (
    _FakeRegistry,
    _finalize,
    _WorkflowFactory,
)
from tests.unit.test_unified_plan_adoption import prepared, synthetic_ready


def setup_loop(tmp_path, monkeypatch):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args = prepared(bridge)
    synthetic_ready(monkeypatch, bridge)
    result = bridge.research_task_plan(**args, persist_plan=True,
                                       expected_plan_id="plan_0123456789abcdef")
    ids = (args["task_id"], "plan_0123456789abcdef",
           result["planning_checkpoint"]["decomposition_bundle_id"])
    factory = _WorkflowFactory("pca.test.upstream", [None])
    registry = _FakeRegistry({"pca.test.upstream": factory})
    native_lookup = registry.by_capability
    def lookup(*args):
        registration = native_lookup(*args)
        registration.adapter = "tests.pca.test.upstream"
        return registration
    registry.by_capability = lookup
    bridge._workflow_registry = registry
    original = bridge._capability_registry.capabilities()
    monkeypatch.setattr(bridge._capability_registry, "capabilities",
                        lambda: (*original, *registry.capabilities()))
    return bridge, ids, factory


def permit_synthetic_scope(monkeypatch):
    from pca_research_agent.planning import scope_binding
    # Fixture-only authorization seam, not scientific or real scope-validation evidence.
    monkeypatch.setattr(scope_binding, "load_approved_delivery_scope", lambda *a, **kw: object())
    monkeypatch.setattr(PlanExecutionStore, "_scope_binding_for_start", lambda *a, **kw: None)


def test_real_missing_scope_stops_before_execution(tmp_path, monkeypatch):
    bridge, ids, factory = setup_loop(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="approved delivery-scope"):
        bridge.advance_research_plan_execution(*ids, "EXECUTE", expected_last_event_id=None,
                                                work_node_id="work_1111111111111111")
    from pca_research_agent.planning.scope_binding import PlanScopeBindingError
    with pytest.raises(PlanScopeBindingError):
        bridge.advance_research_plan_execution(*ids, "EXECUTE", expected_last_event_id=None,
                                                work_node_id="work_1111111111111111",
                                                delivery_scope_contract_id="missing")
    assert factory.run_count == 0


def test_native_execution_review_recovery_delivery_without_reexecution(tmp_path, monkeypatch):
    bridge, ids, factory = setup_loop(tmp_path, monkeypatch)
    permit_synthetic_scope(monkeypatch)
    pending = bridge.research_plan_delivery_handoff(*ids)
    assert pending["status"] == "INCOMPLETE_EXECUTION_HANDOFF"
    result = bridge.advance_research_plan_execution(
        *ids, "EXECUTE", expected_last_event_id=None,
        work_node_id="work_1111111111111111", delivery_scope_contract_id="synthetic-scope")
    assert result["nodes"][0]["status"] == "REVIEW_REQUIRED"
    assert factory.run_count == 1
    with pytest.raises(ValueError, match="Stale"):
        bridge.advance_research_plan_execution(
            *ids, "EXECUTE", expected_last_event_id=None,
            work_node_id="work_1111111111111111", delivery_scope_contract_id="synthetic-scope")
    analysis_id = next((tmp_path / ids[0] / "analyses").iterdir()).name
    _finalize(root=tmp_path, task_id=ids[0], analysis_id=analysis_id)
    runtime = PlanExecutionStore(tmp_path, capability_registry=bridge._capability_registry,
                                 workflow_registry=bridge._workflow_registry)
    with pytest.raises(PlanExecutionError, match="another plan"):
        runtime.reconcile_analysis_review(task_id=ids[0], analysis_id=analysis_id,
                                           expected_plan_id="plan_1111111111111111")
    result = bridge.advance_research_plan_execution(
        *ids, "RECONCILE_REVIEW", expected_last_event_id=result["runtime"]["last_event_id"],
        analysis_id=analysis_id, delivery_scope_contract_id="synthetic-scope")
    assert result["nodes"][0]["status"] == "COMPLETED"
    fresh = CodexHostBridge(e2n_runs_root=tmp_path, capability_registry=bridge._capability_registry,
                           workflow_registry=bridge._workflow_registry)
    delivered = fresh.research_plan_delivery_handoff(*ids)
    assert delivered["status"] == "EXECUTION_DELIVERY_HANDOFF"
    assert len(delivered["completed_artifacts"]) == 1
    assert delivered["report_ready_from_execution"] and not delivered["research_task_completed"]
    with pytest.raises(ValueError, match="Only a READY"):
        fresh.advance_research_plan_execution(
            *ids, "EXECUTE", expected_last_event_id=result["runtime"]["last_event_id"],
            work_node_id="work_1111111111111111", delivery_scope_contract_id="synthetic-scope")
    assert factory.run_count == 1


def test_public_data_still_blocked_even_with_fixture_scope(tmp_path, monkeypatch):
    bridge, ids, factory = setup_loop(tmp_path, monkeypatch)
    permit_synthetic_scope(monkeypatch)
    original = bridge._capability_registry.capabilities()
    monkeypatch.setattr(bridge._capability_registry, "capabilities", lambda: tuple(
        SimpleNamespace(capability_id=d.capability_id, version=d.version,
                        capability_class="survival_analysis", network_required=True,
                        resource_ids=("cbioportal.prad_tcga_pan_can_atlas_2018",))
        if d.capability_id == "pca.test.upstream" else d for d in original))
    result = bridge.advance_research_plan_execution(
        *ids, "EXECUTE", expected_last_event_id=None,
        work_node_id="work_1111111111111111", delivery_scope_contract_id="synthetic-scope")
    assert result["status"] == "EXECUTION_BLOCKED"
    assert any("PASSPORT" in b for b in result["blockers"])
    assert factory.run_count == 0


def test_revision_review_is_not_a_successful_delivery(tmp_path, monkeypatch):
    bridge, ids, factory = setup_loop(tmp_path, monkeypatch)
    permit_synthetic_scope(monkeypatch)
    result = bridge.advance_research_plan_execution(
        *ids, "EXECUTE", expected_last_event_id=None,
        work_node_id="work_1111111111111111", delivery_scope_contract_id="synthetic-scope")
    analysis_id = next((tmp_path / ids[0] / "analyses").iterdir()).name
    _finalize(root=tmp_path, task_id=ids[0], analysis_id=analysis_id,
              recommendation="REQUEST_REVISION")
    result = bridge.advance_research_plan_execution(
        *ids, "RECONCILE_REVIEW", expected_last_event_id=result["runtime"]["last_event_id"],
        analysis_id=analysis_id, delivery_scope_contract_id="synthetic-scope")
    assert result["nodes"][0]["status"] == "REVISION_REQUIRED"
    assert not bridge.research_plan_delivery_handoff(*ids)["report_ready_from_execution"]
    assert factory.run_count == 1


def test_replan_rejects_wrong_task_and_nested_writes(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    for request in ({"task_id": "other"}, {"task_id": "task", "persist_plan": True}):
        with pytest.raises(ValueError, match="same-task"):
            bridge.revise_unified_research_plan("task", "plan", "bundle", request,
                                                "USER_CHANGE", "reason", expected_last_event_id=None)
    assert not list(tmp_path.rglob("*"))


def revised_builder(monkeypatch):
    from pca_research_agent import host_bridge
    from tests.unit.test_plan_execution_runtime import _plan
    def build(self, *, task_id, graph, review, **kwargs):
        plan = _plan(task_id, two_nodes=False)
        return replace(plan, graph_id=graph.graph_id, review_id=review.review_id,
                       nodes=(replace(plan.nodes[0], question="Revised synthetic method"),))
    monkeypatch.setattr(host_bridge.ResearchPlanBuilder, "build", build)


def test_native_replan_preserves_parent_and_exposes_successor(tmp_path, monkeypatch):
    bridge, ids, _ = setup_loop(tmp_path, monkeypatch)
    args = prepared(bridge)
    revised_builder(monkeypatch)
    result = bridge.revise_unified_research_plan(
        *ids, args, "USER_CHANGE", "Synthetic scoped method change", expected_last_event_id=None)
    assert result["status"] == "REPLAN_PERSISTED_NOT_AUTHORIZED"
    assert result["plan"]["parent_plan_id"] == ids[1]
    assert result["plan"]["plan_version"] == 2
    observed = bridge.inspect_research_task_execution(*ids)
    assert observed["status"] == "SUPERSEDED_PLAN"
    assert observed["successor_plans"][0]["plan_id"] == result["plan"]["plan_id"]
    with pytest.raises(ValueError, match="superseded"):
        bridge.revise_unified_research_plan(
            *ids, args, "USER_CHANGE", "Do not fork again", expected_last_event_id=None)


def test_failure_is_not_retried_or_reset_by_new_plan(tmp_path, monkeypatch):
    bridge, ids, factory = setup_loop(tmp_path, monkeypatch)
    args = prepared(bridge)
    permit_synthetic_scope(monkeypatch)
    factory.outcomes = [RuntimeError("Synthetic failure")]
    from pca_research_agent.planning.executor import AnalysisPlanExecutionError
    with pytest.raises(AnalysisPlanExecutionError):
        bridge.advance_research_plan_execution(
            *ids, "EXECUTE", expected_last_event_id=None,
            work_node_id="work_1111111111111111", delivery_scope_contract_id="synthetic-scope")
    observed = bridge.inspect_research_task_execution(*ids)
    event_id = observed["runtime"]["last_event_id"]
    assert observed["nodes"][0]["status"] == "FAILED_RETRYABLE"
    with pytest.raises(ValueError, match="Only a READY"):
        bridge.advance_research_plan_execution(
            *ids, "EXECUTE", expected_last_event_id=event_id,
            work_node_id="work_1111111111111111", delivery_scope_contract_id="synthetic-scope")
    revised_builder(monkeypatch)
    with pytest.raises(ValueError, match="reset attempts"):
        bridge.revise_unified_research_plan(
            *ids, args, "WORK_NODE_FAILURE", "Synthetic repair", expected_last_event_id=event_id,
            source_work_node_id="work_1111111111111111")
    assert factory.run_count == 1
