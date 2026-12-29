"""Execution coverage derived from native claim-gated task outcome bindings.

No separate mutable ledger, legacy AnalysisAttempt or original-question
completion is manufactured. This projection is not report admission.
"""

import hashlib

from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.planning.store import ResearchPlanStore


def task_literature_coverage(*, runs_root, task_id, plan_id):
    plan = ResearchPlanStore(runs_root).load(task_id=task_id, plan_id=plan_id)
    if plan.schema_version not in {"6.0.0", "6.1.0"}:
        raise ValueError("Task literature coverage requires a native v6 plan")
    bound = TaskBudgetControlStore(runs_root).literature_outcomes(task_id, plan_id=plan_id)
    return project_task_literature_coverage(plan, bound)


def project_task_literature_coverage(plan, verified_outcomes):
    """Inputs must come from source-verified native plan and outcome stores."""
    if plan.schema_version not in {"6.0.0", "6.1.0"}:
        raise ValueError("Unsupported task coverage plan")
    scope = plan.evidence_plan_authorization["delivery_scope"]
    selected = set(scope["included_literature_nodes"])
    if not selected:
        raise ValueError("Task plan has no literature lane to account for")
    native_nodes = {n.work_node_id: n for n in plan.nodes}
    by_question, by_work = {}, {}
    last_refs = {}
    references = []
    for bound in verified_outcomes:
        outcome = bound["outcome"]
        qid = outcome["question_node_id"]
        if (outcome["task_id"] != plan.task_id or outcome["plan_id"] != plan.plan_id
                or qid not in selected):
            raise ValueError("Duplicate or foreign task outcome in coverage")
        if qid in by_question:
            if bound.get("predecessor_outcome_sha256") != last_refs[qid]["sha256"]:
                raise ValueError("Duplicate outcome lacks an exact predecessor link")
        elif "predecessor_outcome_sha256" in bound:
            raise ValueError("Successor outcome is missing its predecessor in coverage")
        expected = {n.work_node_id for n in plan.nodes if n.question_node_id == qid}
        rows = outcome["outcomes"]
        if len(rows) != len(expected) or {r["work_node_id"] for r in rows} != expected:
            raise ValueError("Task outcome omits or repeats planned work nodes")
        for row in rows:
            node = native_nodes[row["work_node_id"]]
            if (row["stage"] != node.source_work_unit_binding["stage"]
                    or row["status"] not in {"EXECUTION_RECORDED", "NOT_EXECUTED_NO_ELIGIBLE_INPUT"}):
                raise ValueError("Task outcome stage or status differs from plan")
            if by_work.get(row["work_node_id"], {}).get("status") != "EXECUTION_RECORDED":
                by_work[row["work_node_id"]] = row
        round_executed = {r["work_node_id"] for r in rows if r["status"] == "EXECUTION_RECORDED"}
        for wid in round_executed:
            if not set(native_nodes[wid].dependencies) <= round_executed:
                raise ValueError("Successor round lacks its own dependency closure")
        by_question[qid] = outcome
        last_refs[qid] = bound["artifact"]
        references.append({"artifact": bound["artifact"], "event_id": bound["event_id"]})
    executed = {wid for wid, row in by_work.items() if row["status"] == "EXECUTION_RECORDED"}
    for wid in executed:
        if not set(native_nodes[wid].dependencies) <= executed:
            raise ValueError("Executed work node lacks recorded dependency closure")
    scope_nodes = {r["question_node_id"]: r for r in scope["original_question_scope"]}
    executed_requested = {(native_nodes[wid].question_node_id, native_nodes[wid].capability_class)
                          for wid in executed if native_nodes[wid].capability_class in
                          scope_nodes[native_nodes[wid].question_node_id]["matched_requested_classes"]}
    payload = {
        "schema_version": "1.0.0", "task_id": plan.task_id, "plan_id": plan.plan_id,
        "status": "ALL_LITERATURE_LANES_ACCOUNTED" if set(by_question) == selected else "INCOMPLETE_EXECUTION_ACCOUNTING",
        "work_node_count": len(plan.nodes), "executed_work_node_count": len(executed),
        "not_executed_no_eligible_input_count": sum(r["status"] == "NOT_EXECUTED_NO_ELIGIBLE_INPUT" for r in by_work.values()),
        "not_recorded_work_node_count": len(plan.nodes) - len(by_work),
        "capability_count_unit": "QUESTION_NODE_CAPABILITY_CLASS_PAIR",
        "original_requested_class_count": scope["requested_class_count"],
        "executed_requested_class_count": len(executed_requested),
        "executed_requested_class_pairs": [{"question_node_id": q, "capability_class": c}
                                            for q, c in sorted(executed_requested)],
        "original_question_count": len(scope_nodes), "original_questions_answered_count": 0,
        "original_question_scope": scope["original_question_scope"],
        "original_dependency_obligations": scope["original_dependency_obligations"],
        "work_nodes": [{"work_node_id": n.work_node_id, "question_node_id": n.question_node_id,
                        "status": by_work.get(n.work_node_id, {}).get("status", "NOT_RECORDED"),
                        "completed_execution_dependencies": [d for d in n.dependencies if d in executed]}
                       for n in plan.nodes],
        "outcome_sources": references, "full_scope_claim": False,
        "report_authorized": False, "task_completion_authorized": False,
    }
    if len(verified_outcomes) > len(by_question):
        payload.update(schema_version="1.1.0", search_round_count=len(verified_outcomes),
                       counting_policy="UNIQUE_PLANNED_WORK_NODES_NOT_SUM_OF_ROUNDS")
    return {**payload, "coverage_sha256": hashlib.sha256(encoded(payload)).hexdigest()}
