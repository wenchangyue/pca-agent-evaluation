"""Derive task execution outcomes from an already verified native journal prefix."""

from pca_research_agent.coordinator.direction_terminal_audit import (
    verify_native_terminal,
    verify_task_direction_terminal,
)
from pca_research_agent.coordinator.scientific_receipt_audit import audit_pair, encoded
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.claim_direction import ClaimDirectionWorkflowStore
from pca_research_agent.evidence.explicit_claim import ExplicitClaimBindingStore
from pca_research_agent.evidence.relevance import RelevanceWorkflowStore, _extract_abstract_records
from pca_research_agent.evidence.relevance_models import RelevanceAbstractSnapshot


def derive_task_outcome(*, root, task_id, plan, bound, admission_ref, model_rows, flow_result):
    """Reload original sources; result values are selectors, never authority."""
    if plan.schema_version not in {"6.0.0", "6.1.0"} or plan.task_id != task_id:
        raise ValueError("Requires native task plan v6")
    if encoded(flow_result["task_literature_admission_artifact"]) != encoded(admission_ref):
        raise ValueError("Outcome differs from its journal-bound literature admission")
    admission = bound["admission"]
    if (admission["graph_id"] != plan.graph_id
            or admission["source_decomposition_bundle_id"] != plan.evidence_plan_authorization["decomposition_bundle_id"]):
        raise ValueError("Admission differs from the native plan")
    nodes = {n.source_work_unit_binding["stage"]: n for n in plan.nodes
             if n.question_node_id == admission["node_id"]}
    if set(nodes) != {"SEARCH", "CITATION", "RELEVANCE", "CLAIM_DIRECTION"}:
        raise ValueError("Admission has no complete native literature chain")
    rows = model_rows
    audits, completed, exclusions = [], ["SEARCH", "CITATION"], []
    exclusions.extend({"stage": "CITATION", "record": r} for r in admission["records"] if not r["eligible"])
    source_ids = {"search": bound["evidence_manifest_id"], "citation": bound["citation_verification_id"]}
    rel, claims, directions = flow_result["relevance"], flow_result["explicit_claims"], flow_result["directions"]
    if not admission["eligible_pmids"]:
        if rel is not None or claims is not None or directions:
            raise ValueError("Excluded citations cannot have downstream science")
        reason = "NO_ELIGIBLE_CITATIONS"
    else:
        if rel is None:
            raise ValueError("Missing relevance terminal")
        native_rel = RelevanceWorkflowStore(root).load_manifest(
            task_id=task_id, workflow_id=rel["workflow_id"], screening_id=rel["screening_id"],
        )
        verify_native_terminal(root=root, payload=native_rel.to_dict(), kind="RELEVANCE")
        snapshot = RelevanceAbstractSnapshot.from_dict(RelevanceWorkflowStore(root).load_stage(
            task_id=task_id, workflow_id=rel["workflow_id"], artifact_type="abstract_snapshot",
        ))
        evidence_store = EvidenceArtifactStore(root)
        evidence = evidence_store.load_evidence_manifest(task_id=task_id, manifest_id=source_ids["search"])
        citation = evidence_store.load_citation_manifest(task_id=task_id, evidence_manifest_id=source_ids["search"],
                                                         verification_id=source_ids["citation"])
        expected_abstracts = _extract_abstract_records(
            evidence_store.read_verified_artifact(citation.source_artifact), evidence,
            eligible_pmids=tuple(admission["eligible_pmids"]),
        )
        if (snapshot.schema_version != "3.1.0"
                or encoded(snapshot.task_literature_admission_artifact) != encoded(admission_ref)
                or snapshot.records != expected_abstracts):
            raise ValueError("Outcome relevance snapshot differs from admitted original abstracts")
        if (encoded(native_rel.to_dict()) != encoded(rel)
                or native_rel.evidence_manifest_id != source_ids["search"]
                or native_rel.citation_verification_id != source_ids["citation"]
                or native_rel.research_question_graph_id != plan.graph_id
                or native_rel.research_question_node_id != admission["node_id"]):
            raise ValueError("Relevance differs from native admitted source")
        audits.append(audit_pair(root=root, task_id=task_id, workflow_id=native_rel.workflow_id,
                                 stage="RELEVANCE", model_rows=rows))
        completed.append("RELEVANCE")
        source_ids["relevance"] = native_rel.screening_id
        exclusions.extend({"stage": "RELEVANCE", "record": r} for r in rel["records"]
                          if r["final_decision"] != "RELEVANT")
        if not native_rel.can_proceed_to_claim_direction_screening:
            if claims is not None or directions:
                raise ValueError("Excluded relevance cannot have downstream science")
            reason = "NO_ELIGIBLE_RELEVANCE"
        else:
            if claims is None:
                raise ValueError("Missing explicit-claim terminal")
            native_claims = ExplicitClaimBindingStore(root).load_manifest(
                task_id=task_id, workflow_id=claims["workflow_id"], claim_binding_id=claims["claim_binding_id"],
            )
            verify_native_terminal(root=root, payload=native_claims, kind="EXPLICIT_CLAIMS")
            if (encoded(native_claims) != encoded(claims)
                    or claims["source_relevance_workflow_id"] != native_rel.workflow_id
                    or claims["source_screening_id"] != native_rel.screening_id):
                raise ValueError("Claims differ from native relevance source")
            audits.append(audit_pair(root=root, task_id=task_id, workflow_id=claims["workflow_id"],
                                     stage="EXPLICIT_CLAIMS", model_rows=rows))
            source_ids["explicit_claims"] = claims["claim_binding_id"]
            expected = {r["claim_id"] for r in claims["claims"] if r["claim_id"] is not None}
            observed = [r["claim_id"] for r in directions]
            if len(observed) != len(set(observed)) or set(observed) != expected:
                raise ValueError("Every accepted claim requires exactly one direction terminal")
            exclusions.extend({"stage": "EXPLICIT_CLAIMS", "record": r} for r in claims["claims"]
                              if r["claim_id"] is None)
            source_ids["directions"] = []
            for candidate in directions:
                direction = ClaimDirectionWorkflowStore(root).load_manifest(
                    task_id=task_id, workflow_id=candidate["workflow_id"],
                    direction_screening_id=candidate["direction_screening_id"],
                )
                if (encoded(direction.to_dict()) != encoded(candidate)
                        or direction.source_claim_binding_id != claims["claim_binding_id"]
                        or direction.source_claim_binding_workflow_id != claims["workflow_id"]):
                    raise ValueError("Direction differs from native explicit-claim source")
                verify_task_direction_terminal(root=root, manifest=direction)
                audits.append(audit_pair(root=root, task_id=task_id, workflow_id=direction.workflow_id,
                                         stage="CLAIM_DIRECTION", model_rows=rows))
                source_ids["directions"].append({"workflow_id": direction.workflow_id,
                                                  "direction_screening_id": direction.direction_screening_id,
                                                  "claim_id": direction.claim_id})
                if not direction.can_proceed_to_evidence_strength_assessment:
                    exclusions.append({"stage": "CLAIM_DIRECTION", "claim_id": direction.claim_id,
                                       "workflow_id": direction.workflow_id,
                                       "direction_screening_id": direction.direction_screening_id,
                                       "reason": "DIRECTION_GATE_NOT_PASSED"})
            if expected:
                completed.append("CLAIM_DIRECTION")
            reason = "DIRECTION_TERMINALS_ACCOUNTED" if expected else "NO_ACCEPTED_EXPLICIT_CLAIMS"
    return {
        "schema_version": "1.0.0", "task_id": task_id, "plan_id": plan.plan_id,
        "question_node_id": admission["node_id"], "source_ids": source_ids,
        "outcomes": [{"work_node_id": nodes[stage].work_node_id, "stage": stage,
                      "status": "EXECUTION_RECORDED" if stage in completed else "NOT_EXECUTED_NO_ELIGIBLE_INPUT"}
                     for stage in ("SEARCH", "CITATION", "RELEVANCE", "CLAIM_DIRECTION")],
        "terminal_reason": reason, "scientific_receipt_audits": audits, "exclusions": exclusions,
        "original_dependency_obligations": plan.evidence_plan_authorization["delivery_scope"]["original_dependency_obligations"],
        "question_answered": False, "coverage_updated": False, "report_authorized": False,
        "task_completion_authorized": False,
    }
