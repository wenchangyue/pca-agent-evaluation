"""Opt-in natural-input focused-plan through E2q product-entry smoke.

This gate uses the production CLI for natural-input decomposition persistence,
focused proposal/review/researcher decision, focused E2n, real-Registry plan
execution, analysis review/report construction, E2o, E2p, and E2q.  E2h has no
CLI surface, so the production ``AnalysisResultAdmissionWorkflow`` is called
directly.  Scientific-review and researcher-decision payloads are controlled
test fixtures; this gate does not call an external LLM.

The registered TP53-PFS workflow calls the public cBioPortal API and R, so this
test is intentionally excluded from default suites.  The official cBioPortal
repository likewise keeps real-HTTP E2E tests opt-in.  Set
``PCA_RUN_FOCUSED_PRODUCT_ENTRY_SMOKE=1`` to run this gate.
"""

from __future__ import annotations

import copy
import hashlib
import os
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.result_admission import (
    AnalysisResultAdmissionWorkflow,
)
from pca_research_agent.analysis.review import REVIEW_DIMENSIONS
from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
from pca_research_agent.planning.focus import research_question_graph_from_payload
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.task_completion.report_validation import (
    research_task_report_id,
)
from tests.integration.test_task_completion_product_entry_smoke import (
    _run_cli,
    _tree_snapshot,
    _write_json,
)
from tests.unit.test_delivery_scope_approval import _decision as _e2n_decision
from tests.unit.test_delivery_scope_approval import _review as _e2n_review
from tests.unit.test_focused_plan_compiler import (
    _ApprovingReviewClient,
    _source,
    _survival_node,
)
from tests.unit.test_focused_plan_host_cli import _decision as _focused_decision
from tests.unit.test_research_task_report_workflow import (
    _decision as _e2p_decision,
)
from tests.unit.test_research_task_report_workflow import _review as _e2p_review
from tests.unit.test_research_task_terminal_decision import (
    _decision as _e2q_decision,
)

TASK_ID = "focused-product-entry-tp53-pfs"
RESEARCH_TEXT = "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
MODEL_PROVENANCE = {
    "provider": "TEST_FIXTURE",
    "model": "controlled-integration-payload",
    "mode": "LOCAL_FALLBACK",
    "reasoning_effort": "deterministic",
}
CERTAINTY_JOIN_FIELDS = [
    "claim_record.source_certainty_workflow_id",
    "certainty_manifest.workflow_id",
    "claim_record.source_certainty_id",
    "certainty_manifest.certainty_id",
    "scope_item.question",
    "certainty_manifest.target_claim",
    "claim_record.scope",
    "certainty_packet.synthesis_target",
]


def _focused_selection(graph: Any) -> list[dict[str, str]]:
    return [
        {
            "node_id": _survival_node(graph).node_id,
            "capability_id": "pca.survival.tp53_pfs",
            "version": "0.1.0",
            "focus_reason": "Run one exact registered TP53-PFS validation slice.",
        }
    ]


def _read_task_state(
    runs_root: Path,
    *,
    expected_status: str,
    checkpoint: str,
) -> dict[str, object]:
    before = _tree_snapshot(runs_root)
    state = _run_cli(
        runs_root,
        "task-completion-state",
        "--task-id",
        TASK_ID,
    )
    after = _tree_snapshot(runs_root)
    if before != after:
        raise AssertionError(f"current-state changed the runs tree at {checkpoint}")
    if state["status"] != expected_status:
        raise AssertionError(
            f"unexpected state at {checkpoint}: "
            f"{state['status']} != {expected_status}"
        )
    return state


def _focused_scope_authoring(
    locked_scope_seed: list[dict[str, object]],
) -> dict[str, object]:
    scope_items: list[dict[str, object]] = []
    delivery_items: list[dict[str, object]] = []
    for position, seed in enumerate(locked_scope_seed, start=1):
        node_id = str(seed["source_question_node_id"])
        covered = seed["coverage_state"] == "COVERED_BY_FOCUS"
        record_type = "ANALYSIS_RESULT" if covered else "UNANSWERED"
        delivery_key = f"focused_scope_delivery_{position}"
        criteria: list[dict[str, object]] = []
        required_artifacts: list[str] = []
        required_validators: list[str] = []
        if covered:
            required_artifacts = ["analysis_stage_manifest"]
            required_validators = ["analysis.final_review"]
            criteria.append(
                {
                    "criterion_key": f"reviewed_stage_{position}",
                    "criterion_type": "ARTIFACT_PRESENT",
                    "target": "analysis_stage_manifest",
                    "operator": "EXISTS",
                    "expected_value": True,
                }
            )
        criteria.append(
            {
                "criterion_key": f"one_record_{position}",
                "criterion_type": "MINIMUM_COUNT",
                "target": record_type,
                "operator": "GTE",
                "expected_value": 1,
            }
        )
        scope_items.append(
            {
                "question_node_id": node_id,
                "required_delivery_keys": [delivery_key],
                "expected_record_bindings": [
                    {
                        "claim_record_type": record_type,
                        "producer_type": (
                            "WORK_NODE_COMPLETION"
                            if covered
                            else "CERTAINTY_WORKFLOW"
                        ),
                        "question_node_id": node_id,
                        "required_min_count": 1,
                        "join_fields": (
                            ["source_analysis_id", "work_node_completion.analysis_id"]
                            if covered
                            else CERTAINTY_JOIN_FIELDS
                        ),
                    }
                ],
                "researcher_confirmation_required": False,
            }
        )
        delivery_items.append(
            {
                "delivery_key": delivery_key,
                "delivery_type": (
                    "ANALYSIS_RESULT_SET"
                    if covered
                    else "LIMITATIONS_AND_UNANSWERED_QUESTIONS"
                ),
                "description": (
                    "Reviewed TP53 progression-free-survival result."
                    if covered
                    else "Explicit record that this required question remains unanswered."
                ),
                "required_for_task_completion": True,
                "source_question_node_ids": [node_id],
                "required_artifact_types": required_artifacts,
                "required_validator_ids": required_validators,
                "acceptance_criteria": criteria,
                "human_acceptance_required": False,
            }
        )
    return {
        "schema_version": "1.0.0",
        "proposed_by": "focused-product-entry-scope-author",
        "proposal_reason": (
            "Bind the complete reviewed source scope to one limited real-Registry "
            "execution without claiming that omitted questions were answered."
        ),
        "scope_items": scope_items,
        "delivery_items": delivery_items,
    }


def _analysis_review(
    *,
    task_id: str,
    analysis_id: str,
    stage_manifest_sha256: str,
) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "stage_manifest_sha256": stage_manifest_sha256,
        "model_provenance": {
            "provider": "TEST_FIXTURE",
            "model": "controlled-integration-payload",
            "host": "INTEGRATION_TEST",
            "prompt_version": "analysis-review-v1",
            "role": "SCIENTIFIC_REVIEWER",
        },
        "recommendation": "APPROVE",
        "dimensions": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": "Verified against the immutable TP53-PFS stage bundle.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "critical_issues": [],
        "warnings": ["This is a single-cohort association analysis."],
        "approved_interpretation": (
            "The registered workflow estimated the prespecified association between "
            "TP53 alteration status and progression-free survival within the "
            "analyzed prostate-cancer cohort; the effect estimate and uncertainty "
            "remain source-bound to the immutable analysis bundle."
        ),
        "claim_boundary": (
            "The analysis does not establish causality, independent validation, "
            "clinical utility, or a treatment recommendation."
        ),
        "limitations": [
            "Single public cohort.",
            "No independent external validation in this focused execution.",
        ],
        "summary": "The source-bound analysis may proceed to audited admission.",
    }


def _admit_analysis_result(
    runs_root: Path,
    *,
    task_id: str,
    analysis_id: str,
) -> dict[str, Any]:
    workflow = AnalysisResultAdmissionWorkflow(runs_root)
    prepared = workflow.prepare(task_id=task_id, analysis_id=analysis_id)
    packet = prepared["analysis_result_admission_packet"]
    normalized = packet["normalized_result"]
    cohort = normalized["cohort"]
    groups = cohort["group_counts"]
    primary = normalized["primary_result"]
    if (
        normalized["normalization_profile"]
        != {
            "profile_id": "pca.analysis_result.tp53_pfs_association",
            "profile_version": "0.1.0",
            "analysis_kind": "TIME_TO_EVENT_ASSOCIATION",
        }
        or normalized["endpoint_or_outcome"]["type"] != "TIME_TO_EVENT"
        or len(groups) != 2
        or cohort["n_total"] <= 1
        or cohort["total_events"] <= 0
        or cohort["total_events"] >= cohort["n_total"]
        or any(group["n"] <= 0 or group["events"] <= 0 for group in groups)
        or sum(group["n"] for group in groups) != cohort["n_total"]
        or sum(group["events"] for group in groups) != cohort["total_events"]
        or primary["n_total"] != cohort["n_total"]
        or primary["event_count"] != cohort["total_events"]
        or normalized["qc_summary"]["error_count"] != 0
    ):
        raise AssertionError(
            "real TP53-PFS normalized result is empty, degenerate, or inconsistent"
        )
    proposal = {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "claim_id": packet["claim_id"],
        "proposer_id": "focused-product-entry-admission-proposer",
        "model_provenance": MODEL_PROVENANCE,
        "claim_record_type": "ANALYSIS_RESULT",
        **copy.deepcopy(packet["normalized_result"]),
        "source_statement_rewritten": False,
        "primary_result_changed": False,
        "secondary_result_promoted": False,
        "required_limitations_acknowledged": True,
        "report_eligibility": copy.deepcopy(packet["expected_report_eligibility"]),
        "association_only": True,
        "causal_conclusion_claimed": False,
        "clinical_utility_claimed": False,
        "clinical_recommendation_claimed": False,
        "classification_confidence": 0.99,
    }
    workflow.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        proposal=proposal,
    )
    dimensions = packet["contract_snapshot"]["contract"]["review_dimensions"]
    workflow.finalize_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review={
            "schema_version": "1.0.0",
            "workflow_id": prepared["workflow_id"],
            "claim_id": packet["claim_id"],
            "reviewer_id": "focused-product-entry-admission-reviewer",
            "independent_review": True,
            "model_provenance": MODEL_PROVENANCE,
            "action": "AGREE",
            "dimension_reviews": [
                {
                    "dimension": dimension,
                    "judgement": "PASS",
                    "rationale": "Verified against the bound analysis source.",
                }
                for dimension in dimensions
            ],
            "replacement_proposal": None,
            "rationale": "Normalized fields and scientific boundaries match.",
            "classification_confidence": 0.99,
        },
    )
    confirmations = (
        "confirmed_statement",
        "confirmed_scope_and_analysis_unit",
        "confirmed_endpoint_or_outcome",
        "confirmed_primary_and_secondary_roles",
        "confirmed_sample_and_event_counts",
        "confirmed_qc_and_provenance",
        "confirmed_figures_and_source_data",
        "confirmed_limitations_and_boundary",
        "confirmed_report_eligibility",
        "confirmed_no_causal_or_clinical_claim",
    )
    terminal = workflow.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision={
            "schema_version": "1.0.0",
            "workflow_id": prepared["workflow_id"],
            "claim_id": packet["claim_id"],
            "researcher_id": "focused-product-entry-researcher",
            "action": "APPROVE",
            "confirmation_statement": "I_CONFIRM_THIS_ANALYSIS_RESULT_ADMISSION",
            **{field: True for field in confirmations},
            "replacement_proposal": None,
            "rationale": "The exact analysis result and limitations were verified.",
        },
    )
    return terminal["analysis_result_admission_manifest"]["claim_record"]


def _partial_report(packet: dict[str, Any]) -> dict[str, Any]:
    scope = next(
        row
        for row in packet["scope_source_catalog"]
        if row["allowed_claim_record_ids"] and row["scope_record_link_ids"]
    )
    claim = next(
        row
        for row in packet["claim_record_catalog"]
        if row["claim_record_id"] in scope["allowed_claim_record_ids"]
    )
    claim_id = str(claim["claim_record_id"])
    artifact = next(
        row
        for row in packet["source_artifact_catalog"]
        if row["source_artifact_id"] in scope["allowed_source_artifact_ids"]
        and set(row["source_claim_record_ids"]).issubset({claim_id})
        and row["artifact_role"] == "SCOPE_EVIDENCE"
    )
    link_id = next(
        link_id
        for link_id in claim["scope_record_link_ids"]
        if link_id in scope["scope_record_link_ids"]
    )
    sections = list(packet["writing_policy"]["required_body_sections"])
    units = [
        {
            "narrative_unit_id": f"narrative_unit_{position:016x}",
            "section": section,
            "position": 1,
            "text": (
                "This partial report is limited to the exact source-bound focused "
                "execution and retains every uncovered question as a gap."
            ),
            "unit_role": "LIMITATION",
            "source_scope_item_ids": [scope["scope_item_id"]],
            "source_scope_record_link_ids": [link_id],
            "source_claim_record_ids": [claim_id],
            "source_content_unit_ids": [],
            "source_artifact_ids": [artifact["source_artifact_id"]],
            "allowed_claim_strength": "NON_CLAIM",
            "scope": {
                "scope_item_ids": [scope["scope_item_id"]],
                "claim_record_scopes": [
                    {
                        "claim_record_id": claim_id,
                        "scope": claim["record"]["scope"],
                    }
                ],
            },
            "numeric_token_trace": [],
            "citation_trace": [],
            "review_status": "PENDING_INDEPENDENT_REVIEW",
        }
        for position, section in enumerate(sections, start=1)
    ]
    report = {
        "schema_version": "1.0.0",
        "report_id": "research_task_report_0000000000000000",
        "report_version": 1,
        "task_id": packet["task_id"],
        "report_kind": "SOURCE_BOUND_FULL_RESEARCH_TASK_REPORT",
        "body_status": "PARTIAL",
        "title": "Source-bound ResearchTask report",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "generated_by": "CONTROLLED_E2P_RESEARCH_TASK_REPORT_WRITER_V0.1",
        "source_report_writing_packet_id": packet["report_writing_packet_id"],
        "source_coverage_matrix_id": packet["coverage_matrix_id"],
        "source_coverage_epoch_id": packet["coverage_epoch_id"],
        "source_delivery_scope_contract_id": packet[
            "delivery_scope_contract_id"
        ],
        "section_order": sections,
        "sections": [
            {
                "section_id": section,
                "position": position,
                "heading": section.replace("_", " ").title(),
                "narrative_unit_ids": [units[position - 1]["narrative_unit_id"]],
            }
            for position, section in enumerate(sections, start=1)
        ],
        "narrative_units": units,
        "abstract": None,
        "discussion": None,
        "conclusion": None,
        "coverage_gaps": packet["coverage_gaps"],
        "required_coverage_gaps": packet["required_coverage_gaps"],
        "writing_mode_reason_codes": packet["writing_mode_reason_codes"],
        "e2m_source_status": packet["e2m_source_status"],
        "permissions": {
            "complete_body_generated": False,
            "can_proceed_to_task_completion_decision": False,
            "can_mark_research_task_complete": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    report["report_id"] = research_task_report_id(report)
    return report


def run_focused_product_entry_smoke(workspace: Path) -> dict[str, Any]:
    input_root = workspace / "inputs"
    runs_root = workspace / "runs"
    input_root.mkdir(parents=True)
    runs_root.mkdir(parents=True)

    graph, _ = _source(RESEARCH_TEXT)
    intent_path = _write_json(input_root, "intent.json", graph.intent.to_dict())
    nodes_path = _write_json(
        input_root,
        "selected_nodes.json",
        graph.to_dict()["nodes"],
    )
    source_review_path = _write_json(
        input_root,
        "source_scientific_review.json",
        _ApprovingReviewClient(
            summary="The complete source graph is approved."
        ).review_question_graph({"research_question_graph": graph.to_dict()}),
    )
    decomposition = _run_cli(
        runs_root,
        "persist-task-decomposition",
        "--task-id",
        TASK_ID,
        "--text",
        RESEARCH_TEXT,
        "--intent-file",
        str(intent_path),
        "--selected-nodes-file",
        str(nodes_path),
        "--scientific-review-file",
        str(source_review_path),
    )
    source_bundle = TaskDecompositionBundleStore(runs_root).load(
        task_id=TASK_ID,
        decomposition_bundle_id=str(decomposition["decomposition_bundle_id"]),
    )
    source_graph = research_question_graph_from_payload(
        source_bundle.question_graph
    )
    if decomposition["graph_id"] != source_graph.graph_id:
        raise AssertionError("decomposition response differs from its immutable bundle")

    selection_path = _write_json(
        input_root,
        "focused_selections.json",
        _focused_selection(source_graph),
    )
    proposed_focus = _run_cli(
        runs_root,
        "propose-focused-plan",
        "--task-id",
        TASK_ID,
        "--decomposition-bundle-id",
        str(decomposition["decomposition_bundle_id"]),
        "--selections-file",
        str(selection_path),
        "--proposed-by",
        "focused-product-entry-planner",
        "--proposal-reason",
        "Create one honest real-Registry validation slice.",
    )
    focused_review = _ApprovingReviewClient(
        summary="The limited focused graph is scientifically honest."
    ).review_question_graph(proposed_focus["model_request"])
    focused_review_path = _write_json(
        input_root,
        "focused_review.json",
        focused_review,
    )
    reviewed_focus = _run_cli(
        runs_root,
        "review-focused-plan",
        "--task-id",
        TASK_ID,
        "--focused-plan-candidate-id",
        str(proposed_focus["focused_plan_candidate_id"]),
        "--review-file",
        str(focused_review_path),
    )
    focused_decision_path = _write_json(
        input_root,
        "focused_decision.json",
        _focused_decision(),
    )
    focused = _run_cli(
        runs_root,
        "decide-focused-plan",
        "--task-id",
        TASK_ID,
        "--focused-plan-candidate-id",
        str(proposed_focus["focused_plan_candidate_id"]),
        "--focused-plan-review-receipt-id",
        str(reviewed_focus["focused_plan_review_receipt_id"]),
        "--decision-file",
        str(focused_decision_path),
    )
    if focused["full_scope_claim"] is not False:
        raise AssertionError("focused compilation made a full-scope claim")

    prepared_scope = _run_cli(
        runs_root,
        "prepare-focused-delivery-scope",
        "--task-id",
        TASK_ID,
        "--focused-plan-compilation-id",
        str(focused["focused_plan_compilation_id"]),
    )
    authoring_path = _write_json(
        input_root,
        "focused_delivery_scope_authoring.json",
        _focused_scope_authoring(prepared_scope["locked_scope_seed"]),
    )
    proposed_scope = _run_cli(
        runs_root,
        "propose-focused-delivery-scope",
        "--task-id",
        TASK_ID,
        "--focused-plan-compilation-id",
        str(focused["focused_plan_compilation_id"]),
        "--authoring-file",
        str(authoring_path),
    )
    contract = proposed_scope["contract"]
    if contract["graph_id"] == contract["execution_graph_id"]:
        raise AssertionError("source and focused execution graph identities collapsed")
    contract_id = str(proposed_scope["delivery_scope_contract_id"])

    approval = _run_cli(
        runs_root,
        "prepare-delivery-scope-approval",
        "--task-id",
        TASK_ID,
        "--delivery-scope-contract-id",
        contract_id,
    )
    e2n_review_path = _write_json(input_root, "e2n_review.json", _e2n_review())
    _run_cli(
        runs_root,
        "review-delivery-scope",
        "--task-id",
        TASK_ID,
        "--workflow-id",
        str(approval["workflow_id"]),
        "--review-file",
        str(e2n_review_path),
    )
    e2n_decision_path = _write_json(
        input_root,
        "e2n_decision.json",
        _e2n_decision(),
    )
    _run_cli(
        runs_root,
        "decide-delivery-scope",
        "--task-id",
        TASK_ID,
        "--workflow-id",
        str(approval["workflow_id"]),
        "--decision-file",
        str(e2n_decision_path),
    )

    plan = ResearchPlanStore(runs_root).load(
        task_id=TASK_ID,
        plan_id=str(focused["plan_id"]),
    )
    if len(plan.nodes) != 1:
        raise AssertionError("focused product-entry smoke expected one WorkNode")
    stage = _run_cli(
        runs_root,
        "run-plan",
        "--task-id",
        TASK_ID,
        "--plan-id",
        plan.plan_id,
        "--work-node-id",
        plan.nodes[0].work_node_id,
        "--delivery-scope-contract-id",
        contract_id,
    )
    if stage["workflow_id"] != "pca.survival.tp53_pfs":
        raise AssertionError("run-plan did not resolve the registered TP53-PFS workflow")
    analysis_id = str(stage["analysis_id"])
    stage_path = runs_root / TASK_ID / "analyses" / analysis_id / "stage_manifest.json"
    review_path = _write_json(
        input_root,
        "analysis_review.json",
        _analysis_review(
            task_id=TASK_ID,
            analysis_id=analysis_id,
            stage_manifest_sha256=hashlib.sha256(stage_path.read_bytes()).hexdigest(),
        ),
    )
    _run_cli(
        runs_root,
        "finalize-analysis-review",
        "--task-id",
        TASK_ID,
        "--analysis-id",
        analysis_id,
        "--review-file",
        str(review_path),
    )
    _run_cli(
        runs_root,
        "build-analysis-report",
        "--task-id",
        TASK_ID,
        "--analysis-id",
        analysis_id,
    )
    admitted_record = _admit_analysis_result(
        runs_root,
        task_id=TASK_ID,
        analysis_id=analysis_id,
    )

    epoch = _run_cli(
        runs_root,
        "capture-execution-coverage-epoch",
        "--task-id",
        TASK_ID,
        "--delivery-scope-contract-id",
        contract_id,
    )
    matrix = _run_cli(
        runs_root,
        "adjudicate-execution-coverage",
        "--task-id",
        TASK_ID,
        "--coverage-epoch-id",
        str(epoch["coverage_epoch_id"]),
    )
    if matrix["coverage_status"] != "READY_FOR_PARTIAL_REPORT_WRITING":
        raise AssertionError("focused smoke must retain uncovered source scope")
    if matrix["summary"]["required_scope_count"] != len(source_graph.nodes):
        raise AssertionError("coverage matrix lost source question nodes")
    if matrix["summary"]["satisfied_required_scope_count"] != 0:
        raise AssertionError("partial focused execution satisfied full source scope")
    executed_scope = next(
        row
        for row in matrix["scope_adjudications"]
        if row["question_node_id"]
        == "single_gene_or_protein__clinical_association"
    )
    if (
        matrix["scope_record_link_count"] != 1
        or executed_scope["matched_record_count"] != 1
        or executed_scope["work_node_count"] != 1
        or executed_scope["judgement"] != "UNSATISFIED"
        or executed_scope["reason_codes"]
        != ["REQUIRED_CAPABILITY_CLASS_NOT_COMPLETED"]
    ):
        raise AssertionError(
            "real analysis progress or remaining within-node class gap was lost"
        )

    writing = _run_cli(
        runs_root,
        "capture-report-writing-inputs",
        "--task-id",
        TASK_ID,
        "--coverage-matrix-id",
        str(matrix["coverage_matrix_id"]),
    )
    packet = writing["writing_packet"]
    if packet["writing_mode"] != "PARTIAL" or packet["e2m_source_status"] != "ABSENT":
        raise AssertionError("focused smoke did not preserve its partial-report boundary")
    report_path = _write_json(
        input_root,
        "partial_research_task_report.json",
        _partial_report(packet),
    )
    submitted = _run_cli(
        runs_root,
        "submit-research-task-report",
        "--task-id",
        TASK_ID,
        "--report-writing-packet-id",
        str(writing["report_writing_packet_id"]),
        "--proposer-id",
        "focused-product-entry-report-writer",
        "--report-file",
        str(report_path),
    )
    e2p_review_path = _write_json(
        input_root,
        "e2p_review.json",
        _e2p_review(submitted["review_contract"]),
    )
    _run_cli(
        runs_root,
        "review-research-task-report",
        "--task-id",
        TASK_ID,
        "--workflow-id",
        str(submitted["workflow_id"]),
        "--review-file",
        str(e2p_review_path),
    )
    e2p_decision_path = _write_json(
        input_root,
        "e2p_decision.json",
        _e2p_decision(),
    )
    report_terminal = _run_cli(
        runs_root,
        "decide-research-task-report",
        "--task-id",
        TASK_ID,
        "--workflow-id",
        str(submitted["workflow_id"]),
        "--decision-file",
        str(e2p_decision_path),
    )
    terminal_prepared = _run_cli(
        runs_root,
        "prepare-task-terminal",
        "--task-id",
        TASK_ID,
        "--coverage-matrix-id",
        str(matrix["coverage_matrix_id"]),
        "--report-workflow-id",
        str(report_terminal["workflow_id"]),
        "--report-result-id",
        str(report_terminal["result_id"]),
    )
    e2q_decision_path = _write_json(
        input_root,
        "e2q_decision.json",
        _e2q_decision("ACCEPT_PARTIAL_AND_CLOSE"),
    )
    terminal = _run_cli(
        runs_root,
        "decide-task-terminal",
        "--task-id",
        TASK_ID,
        "--workflow-id",
        str(terminal_prepared["workflow_id"]),
        "--decision-file",
        str(e2q_decision_path),
    )
    current = _read_task_state(
        runs_root,
        expected_status="TERMINAL",
        checkpoint="FOCUSED_PARTIAL_TERMINAL_RECORDED",
    )
    return {
        "task_id": TASK_ID,
        "source_question_node_count": len(source_graph.nodes),
        "focused_execution_node_count": 1,
        "not_in_focus_question_node_count": len(source_graph.nodes) - 1,
        "satisfied_source_scope_count": matrix["summary"][
            "satisfied_required_scope_count"
        ],
        "unsatisfied_source_scope_count": matrix["summary"][
            "scope_judgement_counts"
        ]["UNSATISFIED"],
        "focused_plan_compilation_id": focused["focused_plan_compilation_id"],
        "delivery_scope_contract_id": contract_id,
        "analysis_id": analysis_id,
        "analysis_record_id": admitted_record["record_id"],
        "coverage_status": matrix["coverage_status"],
        "report_body_status": report_terminal["body_status"],
        "terminal_status": terminal["status"],
        "research_task_completed": terminal["research_task_terminal_manifest"][
            "permissions"
        ]["research_task_completed"],
        "current_state": current["status"],
        "next_action": current["next_action"],
    }


@unittest.skipUnless(
    os.environ.get("PCA_RUN_FOCUSED_PRODUCT_ENTRY_SMOKE") == "1",
    "set PCA_RUN_FOCUSED_PRODUCT_ENTRY_SMOKE=1 to run the real-Registry smoke",
)
class FocusedProductEntrySmokeTests(unittest.TestCase):
    def test_natural_input_real_registry_chain_closes_partial_at_e2q(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = run_focused_product_entry_smoke(Path(directory))

        self.assertEqual(result["source_question_node_count"], 14)
        self.assertEqual(result["focused_execution_node_count"], 1)
        self.assertEqual(result["not_in_focus_question_node_count"], 13)
        self.assertEqual(result["satisfied_source_scope_count"], 0)
        self.assertEqual(result["unsatisfied_source_scope_count"], 14)
        self.assertEqual(
            result["coverage_status"],
            "READY_FOR_PARTIAL_REPORT_WRITING",
        )
        self.assertEqual(result["report_body_status"], "PARTIAL")
        self.assertEqual(result["terminal_status"], "PARTIAL")
        self.assertFalse(result["research_task_completed"])
        self.assertEqual(result["current_state"], "TERMINAL")
        self.assertEqual(result["next_action"], "NONE")
        self.assertTrue(
            str(result["focused_plan_compilation_id"]).startswith(
                "focused_compilation_"
            )
        )
        self.assertTrue(
            str(result["delivery_scope_contract_id"]).startswith(
                "delivery_scope_contract_"
            )
        )
        self.assertTrue(str(result["analysis_id"]).startswith("analysis_"))
        self.assertTrue(
            str(result["analysis_record_id"]).startswith("claim_record_")
        )


if __name__ == "__main__":
    unittest.main()
