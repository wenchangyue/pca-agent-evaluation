"""Read-only report inputs from journal-bound abstract outcomes.

Prototype only: no ClaimLedger append, report publication or task completion.
The target is an assessed proposition, never an affirmed biological conclusion.
"""

from dataclasses import asdict

from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.evidence.claim_direction import ClaimDirectionWorkflowStore
from pca_research_agent.evidence.claim_direction_models import QuantityPresenceStatus
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.reporting.abstract_admission_policy import permits_qualitative
from pca_research_agent.task_completion.literature_coverage import project_task_literature_coverage


def deduplicate_round_candidates(candidates):
    """Deduplicate exact propositions, never infer study/patient independence."""
    groups = {}
    for row in candidates:
        key = (row["question_node_id"], row["assessed_target_claim"], row["pmid"])
        groups.setdefault(key, []).append(row)
    kept, excluded = [], []
    for rows in groups.values():
        first = rows[0]
        fields = ("abstract_direction", "evidence_spans", "quantity_audit")
        conflict = any(any(row[k] != first[k] for k in fields) for row in rows[1:])
        if not conflict:
            kept.append(first)
        for row in rows if conflict else rows[1:]:
            excluded.append({"question_node_id": row["question_node_id"],
                "claim_id": row["claim_id"], "pmid": row["pmid"],
                "stage": "CROSS_ROUND_RECONCILIATION",
                "reason": "CROSS_ROUND_ASSESSMENT_CONFLICT" if conflict else "DUPLICATE_SOURCE_CLASSIFICATION",
                "source_outcome": row["source_outcome"]})
    return kept, excluded


def prepare_abstract_direction_candidate(*, runs_root, task_id, plan_id):
    """Reload native sources; expose admitted-source classifications, not truth."""
    plan = ResearchPlanStore(runs_root).load(task_id=task_id, plan_id=plan_id)
    qualitative = permits_qualitative(plan.evidence_plan_authorization["delivery_scope"])
    outcomes = TaskBudgetControlStore(runs_root).literature_outcomes(task_id, plan_id=plan_id)
    coverage = project_task_literature_coverage(plan, outcomes)
    if coverage["status"] != "ALL_LITERATURE_LANES_ACCOUNTED":
        raise ValueError("Report candidate requires all selected literature outcomes")
    scope = {n["question_node_id"]: n for n in coverage["original_question_scope"]}
    candidates, exclusions = [], []
    for bound in outcomes:
        outcome = bound["outcome"]
        question_id = outcome["question_node_id"]
        exclusions.extend({"question_node_id": question_id, **row} for row in outcome["exclusions"])
        for selector in outcome["source_ids"].get("directions", []):
            manifest = ClaimDirectionWorkflowStore(runs_root).load_manifest(
                task_id=task_id, workflow_id=selector["workflow_id"],
                direction_screening_id=selector["direction_screening_id"],
            )
            # The native outcome replay has verified the reviewed terminal,
            # scientific requests/receipts, original abstracts and citation gates.
            # Do not bypass a blocked batch by selecting its apparently good row.
            if not manifest.can_proceed_to_evidence_strength_assessment:
                continue
            for record in manifest.records:
                reason = None
                if record.final_direction.value not in {"SUPPORTS", "REFUTES", "MIXED"}:
                    reason = "NO_DIRECTIONAL_EVIDENCE"
                elif (not qualitative
                      and record.quantity_audit.status is not QuantityPresenceStatus.COMPLETE_IN_EVIDENCE_SPANS):
                    reason = "QUANTITY_GATE_NOT_PASSED"
                if reason:
                    exclusions.append({"question_node_id": question_id,
                                       "stage": "ABSTRACT_REPORT_CANDIDATE", "pmid": record.pmid,
                                       "claim_id": manifest.claim_id, "reason": reason,
                                       "quantity_audit": asdict(record.quantity_audit)})
                    continue
                candidates.append({
                    "question_node_id": question_id, "claim_id": manifest.claim_id,
                    "pmid": record.pmid, "assessed_target_claim": manifest.target_claim,
                    "abstract_direction": record.final_direction.value,
                    "evidence_spans": list(record.evidence_spans),
                    "quantity_audit": asdict(record.quantity_audit),
                    "axis_claim_ceiling": scope[question_id]["allowed_claim_level"],
                    "claim_ceiling_assessment": "REQUIRED_BEFORE_LEDGER_ADMISSION",
                    "evidence_strength": "NOT_ASSESSED", "target_claim_asserted": False,
                    "source_outcome": bound["artifact"], "source_event_id": bound["event_id"],
                    "source_direction_workflow_id": manifest.workflow_id,
                    "source_direction_screening_id": manifest.direction_screening_id,
                    "source_reviewed_at_utc": manifest.reviewed_at_utc,
                    "source_artifacts": [asdict(r) for r in manifest.source_artifacts],
                    "limitations": ["Abstract-only direction classification; no full-text appraisal.",
                                    "No pooled effect or causal/clinical conclusion is authorized.",
                                    "Direction does not establish evidence strength or target truth."],
                })
                if qualitative:
                    candidates[-1]["classification_mode"] = "QUALITATIVE_SOURCE_CLASSIFICATION_V1"
                    candidates[-1]["magnitude_claim_authorized"] = False
                    candidates[-1]["limitations"].append(
                        "Qualitative source classification only. Quantity audit is retained, not waived or "
                        "upgraded; quoted numbers are source text, not admitted effect estimates."
                    )
    if coverage.get("search_round_count", 1) > 1:
        candidates, repeated = deduplicate_round_candidates(candidates)
        exclusions.extend(repeated)
    return {"schema_version": "0.1.0", "task_id": task_id, "plan_id": plan_id,
            "status": "CANDIDATE_REQUIRES_ADMISSION" if candidates else "NO_REPORT_CANDIDATES",
            "candidates": candidates, "exclusions": exclusions, "coverage": coverage,
            "count_unit": "QUESTION_CLAIM_PMID", "can_enter_claim_ledger": False,
            "report_authorized": False, "task_completion_authorized": False}
