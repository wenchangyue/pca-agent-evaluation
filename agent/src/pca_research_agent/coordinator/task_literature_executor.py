"""Run reviewed native literature lanes under the one confirmed task boundary.

This is the execution spine, not a provider configuration or final report gate.
Queries are runtime inputs, validated before I/O; their executed bytes become
immutable native HTTP requests. No legacy per-action decisions are created.
"""

from pca_research_agent.coordinator.scientific_flow import ScientificLiteratureFlow
from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
from pca_research_agent.coordinator.task_pubmed_citations import verify_confirmed_pubmed_citations
from pca_research_agent.coordinator.task_pubmed_search import search_confirmed_pubmed
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationMode,
    compile_query_semantic_contract,
)
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.task_completion.literature_coverage import task_literature_coverage


def execute_task_literature_plan(*, caller, network, plan_id, queries):
    """Execute or resume each selected lane; never substitute query or sources.

    The caller must already carry a production token bound and provider config.
    This function installs the native scope guard itself, rather than trusting an
    arbitrary caller-supplied no-op authorization hook.
    """
    root, task = caller.root, caller.task_id
    if network.task_id != task or network.control._runs_root.resolve() != root.resolve():
        raise ValueError("Model and network executors must share a task and native root")
    # Recovery is accounting, not permission for another request. A landed
    # receipt must be settled before the scope guard rejects pending activity.
    # Missing/uncertain receipts raise here without any new transport.
    _recover_landed_receipts(caller.control, task)
    plan = ResearchPlanStore(root).load(task_id=task, plan_id=plan_id)
    if plan.schema_version != "6.1.0" or not plan.can_execute:
        raise ValueError("Autonomous literature execution requires an executable native v6.1 plan")
    scope = plan.evidence_plan_authorization["delivery_scope"]
    selected = scope["included_literature_nodes"]
    if not isinstance(queries, dict) or set(queries) != set(selected):
        raise ValueError("Queries must cover exactly the confirmed literature lanes")
    bundle_id = plan.evidence_plan_authorization["decomposition_bundle_id"]
    guard = ConfirmedScientificScope(runs_root=root, task_id=task, decomposition_bundle_id=bundle_id)
    guard.reviewed_bundle()
    confirmation = caller.control.confirmed_boundary(task)
    limit = confirmation["packet"]["front_door"]["task_boundary"]["retrieval_limits"]["retmax"]
    questions = {n["question_node_id"]: n for n in scope["original_question_scope"]}
    requests = []
    history = caller.control.network_calls(task)
    for qid in selected:
        spec = queries[qid]
        if (not isinstance(spec, dict) or set(spec) != {"query", "retmax", "sort"}
                or not isinstance(spec["retmax"], int) or isinstance(spec["retmax"], bool)
                or not 1 <= spec["retmax"] <= limit):
            raise ValueError("Query specification exceeds the confirmed retrieval boundary")
        request = QuestionBoundPubMedSearchRequest(
            **spec, source_decomposition_bundle_id=bundle_id,
            research_question_graph_id=plan.graph_id, research_question_node_id=qid,
        )
        contract = compile_query_semantic_contract(
            request.query, validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        )
        if contract.compile_status != "SUPPORTED":
            raise ValueError("Query is not supported by the prospective semantic gate")
        prior = [r["request"] for r in history if r["request"]["node_id"] == qid
                 and r["request"]["operation"] == "PUBMED_ESEARCH"]
        if any(r["parameters"] != spec or r["graph_id"] != plan.graph_id
               or r["source_decomposition_bundle_id"] != bundle_id for r in prior):
            raise ValueError("Recorded query cannot be replaced or repeated with different inputs")
        requests.append(request)
    # Validate all lane inputs before the first call. The network journal then
    # rejects replacement of any previously executed logical unit on replay.
    caller.authorize_request = guard
    plan_ref = ResearchPlanStore(root).persist(plan)["artifact"]
    flow = ScientificLiteratureFlow(runs_root=root, caller=caller)
    outcome_refs = []
    for request in requests:
        search = search_confirmed_pubmed(network, request)
        citation, _ = verify_confirmed_pubmed_citations(network, evidence_manifest_id=search.manifest_id)
        admission = caller.control.bind_literature_admission(
            task, evidence_manifest_id=search.manifest_id,
            citation_verification_id=citation.verification_id,
        )
        result = flow.run(
            evidence_manifest_id=search.manifest_id, citation_verification_id=citation.verification_id,
            research_question_graph_id=plan.graph_id,
            research_question_node_id=request.research_question_node_id,
            research_question=questions[request.research_question_node_id]["question"],
            task_literature_admission_artifact=admission,
        )
        outcome_refs.append(caller.control.bind_literature_outcome(task, plan_artifact=plan_ref, flow_result=result))
    coverage = task_literature_coverage(runs_root=root, task_id=task, plan_id=plan_id)
    return {"status": coverage["status"], "task_id": task, "plan_id": plan_id,
            "plan_artifact": plan_ref, "outcome_artifacts": outcome_refs, "coverage": coverage,
            "report_authorized": False, "task_completion_authorized": False}


def execute_task_literature_successor(*, caller, network, plan_id, authorization_sha256):
    """Resume one explicitly authorized query round in the same task budget."""
    root, task = caller.root, caller.task_id
    if network.task_id != task or network.control._runs_root.resolve() != root.resolve():
        raise ValueError("Successor executors must share the native task")
    _recover_landed_receipts(caller.control, task)
    plan = ResearchPlanStore(root).load(task_id=task, plan_id=plan_id)
    if plan.schema_version != "6.1.0" or not plan.can_execute:
        raise ValueError("Successor requires an executable native plan")
    grants = [g for g in caller.control.search_successors(task)
              if g["artifact"]["sha256"] == authorization_sha256]
    if len(grants) != 1:
        raise ValueError("Missing exact native successor authorization")
    grant = grants[0]["request"]
    sources = [r for r in caller.control.network_calls(task)
               if r["receipt_sha256"] == grant["source_receipt_sha256"]]
    if len(sources) != 1:
        raise ValueError("Missing predecessor search")
    source = sources[0]["request"]
    qid = source["node_id"]
    scope = plan.evidence_plan_authorization["delivery_scope"]
    bundle_id = plan.evidence_plan_authorization["decomposition_bundle_id"]
    if (qid not in scope["included_literature_nodes"] or source["graph_id"] != plan.graph_id
            or source["source_decomposition_bundle_id"] != bundle_id):
        raise ValueError("Successor source differs from its plan")
    predecessors = [o for o in caller.control.literature_outcomes(task, plan_id=plan_id)
                    if o["outcome"]["question_node_id"] == qid
                    and "predecessor_outcome_sha256" not in o]
    if len(predecessors) != 1:
        raise ValueError("Finish and bind the original round before continuing")
    caller.authorize_request = ConfirmedScientificScope(runs_root=root, task_id=task,
                                                        decomposition_bundle_id=bundle_id)
    caller.authorize_request.reviewed_bundle()
    request = QuestionBoundPubMedSearchRequest(**grant["parameters"],
        source_decomposition_bundle_id=bundle_id, research_question_graph_id=plan.graph_id,
        research_question_node_id=qid)
    search = search_confirmed_pubmed(network, request, successor_authorization_sha256=authorization_sha256)
    citation, _ = verify_confirmed_pubmed_citations(network, evidence_manifest_id=search.manifest_id)
    admission = caller.control.bind_literature_admission(task, evidence_manifest_id=search.manifest_id,
                                                        citation_verification_id=citation.verification_id)
    question = next(q["question"] for q in scope["original_question_scope"] if q["question_node_id"] == qid)
    result = ScientificLiteratureFlow(runs_root=root, caller=caller).run(
        evidence_manifest_id=search.manifest_id, citation_verification_id=citation.verification_id,
        research_question_graph_id=plan.graph_id, research_question_node_id=qid,
        research_question=question, task_literature_admission_artifact=admission)
    plan_ref = ResearchPlanStore(root).persist(plan)["artifact"]
    outcome = caller.control.bind_literature_outcome(task, plan_artifact=plan_ref, flow_result=result,
        predecessor_outcome_sha256=predecessors[0]["artifact"]["sha256"],
        successor_authorization_sha256=authorization_sha256)
    coverage = task_literature_coverage(runs_root=root, task_id=task, plan_id=plan_id)
    return {"status": coverage["status"], "task_id": task, "plan_id": plan_id,
            "outcome_artifact": outcome, "coverage": coverage,
            "report_authorized": False, "task_completion_authorized": False}


def _recover_landed_receipts(control, task):
    pending_models = [r for r in control.model_calls(task) if r["settlement"] is None]
    pending_network = [r for r in control.network_calls(task) if r["result"] is None]
    if len(pending_models) + len(pending_network) > 1:
        raise ValueError("Multiple unresolved task operations")
    if pending_models:
        control.settle_call(task, pending_models[0]["request"]["call_id"])
    if pending_network:
        receipt = control.pending_network_receipt(task)
        if receipt is None:
            raise ValueError("Network outcome unresolved; transport must not repeat")
        control.settle_network_call(task, receipt)
