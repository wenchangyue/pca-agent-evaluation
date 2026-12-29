"""Continue native literature execution through final researcher review.

The caller supplies an already confirmed task, executable native plan and exact
query set. Provider readiness and autonomous query generation are upstream
responsibilities; this function does not manufacture either authority.
"""

from pca_research_agent.coordinator.abstract_report_review import review_abstract_report
from pca_research_agent.coordinator.task_literature_executor import (
    execute_task_literature_plan,
    execute_task_literature_successor,
)
from pca_research_agent.reporting.abstract_claim_admission import admit_abstract_direction_claims
from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionWorkflow


def execute_confirmed_research(*, caller, network, successor_authorization_sha256=None):
    """Continue one confirmed task without user-supplied per-lane queries.

    This is the native executor, not provider initialization or live authority.
    Non-approved graph review returns a blocked projection, not a fake terminal.
    """
    from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
    from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
    from pca_research_agent.coordinator.task_query_planning import plan_literature_queries
    from pca_research_agent.planning.store import ResearchPlanStore
    from pca_research_agent.planning.task_literature_plan import build_task_literature_plan
    from pca_research_agent.review.models import ScientificReviewStatus
    from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore

    if network.task_id != caller.task_id or network.control._runs_root.resolve() != caller.root.resolve():
        raise ValueError("Research executors must share the same native task")
    terminals = ResearchTaskTerminalDecisionStore(caller.root)
    current = terminals.load_current(task_id=caller.task_id)
    if current is not None:
        return {"status": "TASK_ALREADY_CLOSED", "task_id": caller.task_id,
                "current_terminal": current, "live_execution_started": False,
                "report_authorized": False, "research_task_completed": False}
    terminals.ensure_terminal_inventory_consistent(task_id=caller.task_id)
    caller.authorize_request = ConfirmedScientificScope(runs_root=caller.root, task_id=caller.task_id)
    confirmation = caller.control.confirmed_boundary(caller.task_id)
    scoped = confirmation["packet"]["schema_version"] == "1.7.0"
    if scoped:
        from pca_research_agent.coordinator.literature_scope_review import (
            review_confirmed_literature_scope,
        )
        from pca_research_agent.coordinator.scoped_literature_source import scoped_source_id

        review = review_confirmed_literature_scope(caller)
        if review["status"] != "APPROVE_SCOPED_LITERATURE":
            return {"status": "BLOCKED_BY_LITERATURE_SCOPE_REVIEW", "task_id": caller.task_id,
                    "literature_scope_review": review, "report_authorized": False,
                    "research_task_completed": False}
        source_id = scoped_source_id(review["provider_call_id"])
    else:
        review = review_confirmed_task_graph(caller)
        if review["status"] != ScientificReviewStatus.APPROVED.value:
            return {"status": "BLOCKED_BY_QUESTION_GRAPH_REVIEW", "task_id": caller.task_id,
                    "scientific_review": review, "report_authorized": False,
                    "research_task_completed": False}
        source_id = review["decomposition_bundle_id"]
    caller.authorize_request.decomposition_bundle_id = source_id
    plan = build_task_literature_plan(runs_root=caller.root, task_id=caller.task_id,
                                      decomposition_bundle_id=source_id, schema_version="6.1.0")
    ResearchPlanStore(caller.root).persist(plan)
    query_plan = plan_literature_queries(caller, plan_id=plan.plan_id)
    result = execute_to_researcher_review(caller=caller, network=network,
                                         plan_id=plan.plan_id, queries=query_plan["queries"],
                                         successor_authorization_sha256=successor_authorization_sha256)
    review_key = "literature_scope_review" if scoped else "question_graph_review"
    return {**result, review_key: review, "query_plan": query_plan}


def execute_to_researcher_review(*, caller, network, plan_id, queries, successor_authorization_sha256=None):
    """Run or recover existing owners; never create a researcher decision.

    Exceptions preserve their native journal/receipt evidence and propagate.
    They are not converted into fabricated successful terminal artifacts.
    """
    if successor_authorization_sha256 is None:
        execution = execute_task_literature_plan(caller=caller, network=network,
                                                plan_id=plan_id, queries=queries)
    else:
        execution = execute_task_literature_successor(caller=caller, network=network,
            plan_id=plan_id, authorization_sha256=successor_authorization_sha256)
    admission = admit_abstract_direction_claims(runs_root=caller.root,
                                                task_id=caller.task_id, plan_id=plan_id)
    report = review_abstract_report(caller, plan_id=plan_id)
    workflow_id = report.get("workflow_id") or report["packet"]["workflow_id"]
    final = ResearchTaskTerminalDecisionWorkflow(caller.root).prepare_abstract(
        task_id=caller.task_id, report_workflow_id=workflow_id,
    )
    return {"status": "RESEARCHER_FINAL_DECISION_REQUIRED", "task_id": caller.task_id,
            "plan_id": plan_id, "execution": execution, "admission": admission,
            "report_review": report, "final_review": final,
            "report_markdown": final["packet"]["source"]["rendered_markdown"],
            "report_authorized": False, "research_task_completed": False}
