"""Native task outcome binding helpers; no separate execution journal."""

from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.coordinator.scoped_literature_source import evidence_source_prefix
from pca_research_agent.coordinator.task_literature_outcomes import derive_task_outcome
from pca_research_agent.evidence.claim_direction import ClaimDirectionWorkflowStore
from pca_research_agent.evidence.explicit_claim import MAX_CLAIMS, ExplicitClaimBindingStore
from pca_research_agent.evidence.relevance import RelevanceWorkflowStore


def terminal_selectors(flow_result):
    relevance, claims = flow_result["relevance"], flow_result["explicit_claims"]
    return {
        "relevance": None if relevance is None else {k: relevance[k] for k in ("workflow_id", "screening_id")},
        "explicit_claims": None if claims is None else {k: claims[k] for k in ("workflow_id", "claim_binding_id")},
        "directions": [{k: d[k] for k in ("workflow_id", "direction_screening_id")} for d in flow_result["directions"]],
    }


def _sources(root, task_id, selectors, admission_ref):
    if set(selectors) != {"relevance", "explicit_claims", "directions"}:
        raise ValueError("Invalid task outcome terminal selectors")
    rel, claims = selectors["relevance"], selectors["explicit_claims"]
    if rel is not None and set(rel) != {"workflow_id", "screening_id"}:
        raise ValueError("Invalid relevance selector")
    if claims is not None and set(claims) != {"workflow_id", "claim_binding_id"}:
        raise ValueError("Invalid explicit-claim selector")
    if (not isinstance(selectors["directions"], list) or len(selectors["directions"]) > MAX_CLAIMS or any(
        not isinstance(d, dict) or set(d) != {"workflow_id", "direction_screening_id"}
        for d in selectors["directions"]
    )):
        raise ValueError("Invalid direction selectors")
    return {
        "task_literature_admission_artifact": admission_ref,
        "relevance": None if rel is None else RelevanceWorkflowStore(root).load_manifest(task_id=task_id, **rel).to_dict(),
        "explicit_claims": None if claims is None else ExplicitClaimBindingStore(root).load_manifest(task_id=task_id, **claims),
        "directions": [ClaimDirectionWorkflowStore(root).load_manifest(task_id=task_id, **d).to_dict()
                       for d in selectors["directions"]],
    }


def derive_bound_outcome(control, *, task_id, plan_ref, admission_ref, bound, selectors,
                         confirmation, confirmation_ref, budget, model_rows):
    with evidence_source_prefix(root=control._runs_root, task_id=task_id,
                                confirmation=confirmation, budget=budget):
        return _derive_bound_outcome(control, task_id=task_id, plan_ref=plan_ref,
            admission_ref=admission_ref, bound=bound, selectors=selectors,
            confirmation=confirmation, confirmation_ref=confirmation_ref,
            budget=budget, model_rows=model_rows)


def _derive_bound_outcome(control, *, task_id, plan_ref, admission_ref, bound, selectors,
                          confirmation, confirmation_ref, budget, model_rows):
    # Local imports avoid control-store / planning import recursion. This path
    # uses the verified prefix, never ResearchPlanStore.load -> control.read_state.
    from pca_research_agent.planning.store import ResearchPlanStore
    from pca_research_agent.planning.task_literature_plan import task_literature_plan_from_prefix

    payload = control._verify_child_artifact(plan_ref, task_id=task_id)
    plan = task_literature_plan_from_prefix(
        runs_root=control._runs_root, task_id=task_id, confirmation=confirmation,
        confirmation_ref=confirmation_ref, budget=budget,
        decomposition_bundle_id=bound["admission"]["source_decomposition_bundle_id"],
        schema_version=payload.get("schema_version"),
    )
    expected_path = (ResearchPlanStore(control._runs_root)._bundle(task_id, plan.plan_id)
                     / "research_plan_graph.json").relative_to(control._runs_root).as_posix()
    if (plan_ref["artifact_type"] != "research_plan_graph" or plan_ref["relative_path"] != expected_path
            or encoded(payload) != encoded(plan.to_dict())):
        raise ValueError("Task outcome plan differs from native confirmed sources")
    return derive_task_outcome(
        root=control._runs_root, task_id=task_id, plan=plan, bound=bound,
        admission_ref=admission_ref, model_rows=model_rows,
        flow_result=_sources(control._runs_root, task_id, selectors, admission_ref),
    )


def validate_outcome_request(control, *, task_id, request, admissions, confirmation,
                             confirmation_ref, budget, model_rows, prior_outcomes=None, network_rows=()):
    fields = {"schema_version", "task_id", "plan_artifact", "admission_artifact", "terminals", "outcome"}
    if request.get("schema_version") == "1.1.0":
        fields |= {"predecessor_outcome_sha256", "successor_authorization_sha256"}
    if (set(request) != fields
            or request["schema_version"] not in {"1.0.0", "1.1.0"} or request["task_id"] != task_id):
        raise ValueError("Invalid task outcome request")
    ref = request["admission_artifact"]
    prior = admissions.get(ref.get("sha256"))
    if prior is None or prior[0] != ref:
        raise ValueError("Task outcome requires a journal-bound admission")
    expected = derive_bound_outcome(
        control, task_id=task_id, plan_ref=request["plan_artifact"], admission_ref=ref,
        bound=prior[1], selectors=request["terminals"], confirmation=confirmation,
        confirmation_ref=confirmation_ref, budget=budget, model_rows=model_rows,
    )
    if encoded(request["outcome"]) != encoded(expected):
        raise ValueError("Task outcome differs from its native source reconstruction")
    key = (expected["plan_id"], expected["question_node_id"])
    previous = (prior_outcomes or {}).get(key)
    if request["schema_version"] == "1.1.0":
        if previous is None or previous["sha256"] != request["predecessor_outcome_sha256"]:
            raise ValueError("Successor outcome lacks its exact predecessor")
        previous_payload = control._verify_child_artifact(previous, task_id=task_id)
        if previous_payload["schema_version"] != "1.0.0":
            raise ValueError("Only one successor outcome per question is supported")
        search_hash = prior[1]["admission"]["network_receipt_sha256"]["PUBMED_ESEARCH"]
        searches = [r for r in network_rows if r["receipt_sha256"] == search_hash]
        if (len(searches) != 1 or searches[0]["request"].get("schema_version") != "1.1.0"
                or searches[0]["request"].get("successor_authorization_sha256") != request["successor_authorization_sha256"]):
            raise ValueError("Successor outcome is not linked to the admitted successor search")
    elif previous is not None:
        raise ValueError("A question outcome cannot be replaced or repeated")
    return expected
