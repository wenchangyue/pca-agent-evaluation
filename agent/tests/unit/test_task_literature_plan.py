"""Native planning from synthetic provider evidence, not a real scientific run."""

from dataclasses import replace

import pytest

from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
from pca_research_agent.planning.models import ResearchPlanGraph, derive_root_plan_series_id
from pca_research_agent.planning.runtime import PlanExecutionError, PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from pca_research_agent.planning.task_literature_plan import (
    build_task_literature_plan,
    derive_task_literature_plan_id,
)
from tests.unit.test_budgeted_scientific_caller import TASK
from tests.unit.test_task_graph_review import prepared


def setup_plan(tmp_path):
    caller, client, graph = prepared(tmp_path)
    reviewed = review_confirmed_task_graph(caller)
    plan = build_task_literature_plan(
        runs_root=caller.root, task_id=TASK,
        decomposition_bundle_id=reviewed["decomposition_bundle_id"],
    )
    return caller, client, graph, plan


def reidentify(plan):
    plan_id = derive_task_literature_plan_id(plan)
    return replace(plan, plan_id=plan_id,
                   plan_series_id=derive_root_plan_series_id(task_id=plan.task_id, root_plan_id=plan_id))


def test_native_plan_roundtrip_preserves_whole_question_scope(tmp_path):
    caller, client, graph, plan = setup_plan(tmp_path)
    assert plan.schema_version == "6.0.0"
    assert len(plan.nodes) == 4 and len(plan.edges) == 3
    assert plan.coverage_budget.question_node_count == len(graph.nodes)
    assert plan.coverage_budget.covered_question_node_count == 0
    assert plan.coverage_budget.covered_capability_class_count == 2
    scope = plan.evidence_plan_authorization["delivery_scope"]
    assert len(scope["original_question_scope"]) == len(graph.nodes)
    assert all(r["status"] == "UNSATISFIED_NOT_WAIVED" for r in scope["original_dependency_obligations"])
    assert [n.source_work_unit_binding["stage"] for n in plan.nodes] == ["SEARCH", "CITATION", "RELEVANCE", "CLAIM_DIRECTION"]
    assert plan.nodes[-1].source_work_unit_binding["claim_iteration"] == "EACH_ACCEPTED_EXPLICIT_CLAIM"
    assert all(n.analysis_attempt_allowed is False for n in plan.nodes)
    assert plan.can_execute is False
    assert ResearchPlanGraph.from_dict(plan.to_dict()) == plan
    store = ResearchPlanStore(caller.root)
    result = store.persist(plan)
    assert store.persist(plan) == result
    assert store.load(task_id=TASK, plan_id=plan.plan_id) == plan
    assert store.plans(task_id=TASK) == ()  # Never becomes an Analysis lineage.
    assert len(client.calls) == 1  # Planning performs no model call.


@pytest.mark.parametrize("mutation", ["capability", "dependency", "coverage", "scope", "confirmation", "guardrails", "claim_iteration"])
def test_rehashed_plan_still_requires_exact_source_reconstruction(tmp_path, mutation):
    caller, _, _, plan = setup_plan(tmp_path)
    payload = plan.to_dict()
    if mutation == "capability":
        payload["nodes"][0]["capability_version"] = "99.0.0"
    elif mutation == "dependency":
        payload["nodes"][1]["dependencies"] = []
        payload["edges"].pop(0)
    elif mutation == "coverage":
        payload["coverage_budget"]["covered_capability_class_count"] += 1
    elif mutation == "scope":
        payload["evidence_plan_authorization"]["delivery_scope"]["original_question_scope"].pop()
    elif mutation == "confirmation":
        payload["evidence_plan_authorization"]["confirmation_sha256"] = "0" * 64
    elif mutation == "guardrails":
        payload["nodes"][0]["guardrail_ids"] = []
    else:
        payload["nodes"][-1]["source_work_unit_binding"]["claim_iteration"] = "QUESTION_SHARED"
    forged = reidentify(ResearchPlanGraph.from_dict(payload))
    with pytest.raises(ResearchPlanStoreError):
        ResearchPlanStore(caller.root).persist(forged)
    assert not list(caller.root.rglob("research_plan_graph.json"))


def test_task_plan_cannot_run_through_analysis_attempts(tmp_path):
    caller, _, _, plan = setup_plan(tmp_path)
    ResearchPlanStore(caller.root).persist(plan)
    runtime = PlanExecutionStore(caller.root)
    state = runtime.state(task_id=TASK, plan_id=plan.plan_id)
    assert not any(n.can_execute for n in state.nodes)
    with pytest.raises(PlanExecutionError, match="cannot start AnalysisAttempts"):
        runtime.start_attempt(plan=plan, work_node_id=plan.nodes[0].work_node_id)
    assert runtime.events(task_id=TASK, plan_id=plan.plan_id) == ()


def test_tampered_review_source_invalidates_existing_plan(tmp_path):
    caller, _, _, plan = setup_plan(tmp_path)
    store = ResearchPlanStore(caller.root)
    store.persist(plan)
    source = caller.root / plan.evidence_plan_authorization["decomposition_manifest_artifact"]["relative_path"]
    source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises((ValueError, RuntimeError)):
        store.load(task_id=TASK, plan_id=plan.plan_id)


def test_cross_task_source_cannot_build_plan(tmp_path):
    caller, _, _, plan = setup_plan(tmp_path)
    with pytest.raises((ValueError, RuntimeError)):
        build_task_literature_plan(
            runs_root=caller.root, task_id="another-task",
            decomposition_bundle_id=plan.evidence_plan_authorization["decomposition_bundle_id"],
        )
