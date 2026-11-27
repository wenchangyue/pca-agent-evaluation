from __future__ import annotations

import copy
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pca_research_agent.analysis.result_admission import (
    AnalysisResultAdmissionWorkflow,
)
from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.reporting.analysis_result_consumption import (
    AnalysisResultReportConsumptionError,
    AnalysisResultReportConsumptionStore,
    AnalysisResultReportConsumptionWorkflow,
)
from tests.unit.test_claim_ledger_report_consumption import _admitted_claim

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_TASK = "m2-spop-erg-tcga-final-20260728"
SOURCE_ANALYSIS = "analysis_906e967d8dc00049"


class AnalysisResultReportConsumptionTests(unittest.TestCase):
    def test_source_evidence_record_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            task_id = "e2i-wrong-record-type"
            root, admission_manifest = _admitted_claim(Path(directory), task_id)
            record = admission_manifest["claim_record"]
            with self.assertRaisesRegex(
                AnalysisResultReportConsumptionError,
                "only ANALYSIS_RESULT",
            ):
                AnalysisResultReportConsumptionWorkflow(root).prepare(
                    task_id=task_id,
                    record_id=str(record["record_id"]),
                )

    def test_full_flow_is_exact_idempotent_and_reverified(self) -> None:
        with TemporaryDirectory() as directory:
            root, record = _admitted_source(Path(directory))
            workflow, prepared = _prepared(root, record)
            packet = prepared["analysis_result_report_packet"]
            self.assertEqual(packet["expected_report_block"]["cohort"]["n_total"], 494)
            self.assertAlmostEqual(
                packet["expected_report_block"]["primary_result"]["estimate"],
                0.0218141320128499,
            )
            proposal = _proposal(prepared)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                proposal=proposal,
            )
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(prepared),
            )
            decision = _decision(prepared)
            terminal = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                researcher_decision=decision,
            )
            repeated = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                researcher_decision=decision,
            )
            self.assertEqual(terminal, repeated)
            self.assertEqual(
                terminal,
                workflow.prepare(
                    task_id=SOURCE_TASK,
                    record_id=record["record_id"],
                ),
            )
            self.assertEqual(
                terminal["status"],
                "READY_FOR_ANALYSIS_RESULT_REPORT_ASSEMBLY",
            )
            self.assertEqual(terminal["run_state"]["event_count"], 6)
            manifest = terminal["analysis_result_report_consumption_manifest"]
            block = manifest["analysis_result_report_block"]
            self.assertEqual(block["primary_result"]["result_role"], "PRIMARY")
            self.assertEqual(block["target_section"], "ANALYSIS_RESULTS")
            self.assertFalse(
                manifest["can_proceed_to_current_evidence_only_report_assembly"]
            )
            AnalysisResultReportConsumptionStore(root).load_manifest(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                consumption_id=manifest["consumption_id"],
            )

    def test_proposal_rejects_any_result_or_provenance_change(self) -> None:
        with TemporaryDirectory() as directory:
            root, record = _admitted_source(Path(directory))
            workflow, prepared = _prepared(root, record)
            mutations = (
                ("primary", lambda block: block["primary_result"].update({"estimate": 1.0})),
                (
                    "secondary_role",
                    lambda block: block["secondary_results"].append(
                        {"result_role": "PRIMARY"}
                    ),
                ),
                ("n", lambda block: block["cohort"].update({"n_total": 493})),
                ("qc", lambda block: block.update({"qc_summary": {}})),
                ("limitations", lambda block: block.update({"limitations": []})),
                (
                    "source",
                    lambda block: block["provenance"].update(
                        {"source_analysis_id": "analysis_1111111111111111"}
                    ),
                ),
            )
            for name, mutate in mutations:
                with self.subTest(name=name):
                    changed = _proposal(prepared)
                    mutate(changed["report_block"])
                    with self.assertRaisesRegex(
                        AnalysisResultReportConsumptionError,
                        "rewrites, promotes, changes, or omits",
                    ):
                        workflow.submit_proposal(
                            task_id=SOURCE_TASK,
                            workflow_id=prepared["workflow_id"],
                            proposal=changed,
                        )

    def test_review_must_be_independent_and_exact(self) -> None:
        with TemporaryDirectory() as directory:
            root, record = _admitted_source(Path(directory))
            workflow, prepared = _prepared(root, record)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                proposal=_proposal(prepared),
            )
            review = _review(prepared)
            review["reviewer_id"] = "analysis-result-report-proposer"
            with self.assertRaisesRegex(
                AnalysisResultReportConsumptionError,
                "independence",
            ):
                workflow.finalize_review(
                    task_id=SOURCE_TASK,
                    workflow_id=prepared["workflow_id"],
                    scientific_review=review,
                )

    def test_blocked_review_cannot_be_overridden(self) -> None:
        with TemporaryDirectory() as directory:
            root, record = _admitted_source(Path(directory))
            workflow, prepared = _prepared(root, record)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                proposal=_proposal(prepared),
            )
            review = _review(prepared)
            review["action"] = "BLOCK"
            review["dimension_reviews"][0]["judgement"] = "BLOCK"
            review["rationale"] = "The bound result requires correction."
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                scientific_review=review,
            )
            with self.assertRaisesRegex(
                AnalysisResultReportConsumptionError,
                "cannot be overridden",
            ):
                workflow.confirm_researcher_decision(
                    task_id=SOURCE_TASK,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision(prepared),
                )

    def test_researcher_block_creates_no_report_block(self) -> None:
        with TemporaryDirectory() as directory:
            root, record = _admitted_source(Path(directory))
            workflow, prepared = _prepared(root, record)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                proposal=_proposal(prepared),
            )
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(prepared),
            )
            decision = _decision(prepared, action="BLOCK")
            terminal = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                researcher_decision=decision,
            )
            manifest = terminal["analysis_result_report_consumption_manifest"]
            self.assertEqual(terminal["status"], "BLOCKED")
            self.assertIsNone(manifest["analysis_result_report_block"])
            self.assertFalse(
                manifest["can_proceed_to_analysis_result_report_assembly"]
            )

    def test_ledger_advance_blocks_in_progress_workflow(self) -> None:
        with TemporaryDirectory() as directory:
            root, record = _admitted_source(Path(directory))
            workflow, prepared = _prepared(root, record)
            second = copy.deepcopy(record)
            second.update(
                {
                    "record_id": "claim_record_1111111111111111",
                    "claim_id": "claim_1111111111111111",
                    "source_analysis_id": "analysis_1111111111111111",
                    "admitted_at_utc": "2026-08-01T00:00:00+00:00",
                }
            )
            ClaimLedgerStore(root).append(task_id=SOURCE_TASK, entry=second)
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "latest verified ledger",
            ):
                workflow.submit_proposal(
                    task_id=SOURCE_TASK,
                    workflow_id=prepared["workflow_id"],
                    proposal=_proposal(prepared),
                )

    def test_terminal_index_tampering_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root, record = _admitted_source(Path(directory))
            workflow, prepared = _prepared(root, record)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                proposal=_proposal(prepared),
            )
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(prepared),
            )
            decision = _decision(prepared)
            terminal = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                researcher_decision=decision,
            )
            manifest = terminal["analysis_result_report_consumption_manifest"]
            index_path = root / manifest["artifact_index_relative_path"]
            index = json.loads(index_path.read_text(encoding="utf-8"))
            index["artifact_index_id"] = "index_tampered"
            index_path.write_text(json.dumps(index), encoding="utf-8")
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "Artifact index is invalid",
            ):
                workflow.confirm_researcher_decision(
                    task_id=SOURCE_TASK,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=decision,
                )


def _admitted_source(directory: Path) -> tuple[Path, dict[str, Any]]:
    root = directory / "runs"
    shutil.copytree(PROJECT_ROOT / "runs" / SOURCE_TASK, root / SOURCE_TASK)
    admission = AnalysisResultAdmissionWorkflow(root)
    prepared = admission.prepare(task_id=SOURCE_TASK, analysis_id=SOURCE_ANALYSIS)
    packet = prepared["analysis_result_admission_packet"]
    proposal = {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "claim_id": packet["claim_id"],
        "proposer_id": "analysis-result-proposer",
        "model_provenance": _provenance(),
        "claim_record_type": "ANALYSIS_RESULT",
        **copy.deepcopy(packet["normalized_result"]),
        "source_statement_rewritten": False,
        "primary_result_changed": False,
        "secondary_result_promoted": False,
        "required_limitations_acknowledged": True,
        "report_eligibility": copy.deepcopy(
            packet["expected_report_eligibility"]
        ),
        "association_only": True,
        "causal_conclusion_claimed": False,
        "clinical_utility_claimed": False,
        "clinical_recommendation_claimed": False,
        "classification_confidence": 0.99,
    }
    admission.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=prepared["workflow_id"],
        proposal=proposal,
    )
    dimensions = packet["contract_snapshot"]["contract"]["review_dimensions"]
    admission.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=prepared["workflow_id"],
        scientific_review={
            "schema_version": "1.0.0",
            "workflow_id": prepared["workflow_id"],
            "claim_id": packet["claim_id"],
            "reviewer_id": "analysis-result-reviewer",
            "independent_review": True,
            "model_provenance": _provenance(),
            "action": "AGREE",
            "dimension_reviews": [
                {
                    "dimension": dimension,
                    "judgement": "PASS",
                    "rationale": "Verified against the bound source.",
                }
                for dimension in dimensions
            ],
            "replacement_proposal": None,
            "rationale": "All E2h fields and boundaries match.",
            "classification_confidence": 0.99,
        },
    )
    confirmation_fields = (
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
    terminal = admission.confirm_researcher_decision(
        task_id=SOURCE_TASK,
        workflow_id=prepared["workflow_id"],
        researcher_decision={
            "schema_version": "1.0.0",
            "workflow_id": prepared["workflow_id"],
            "claim_id": packet["claim_id"],
            "researcher_id": "fixture-researcher",
            "action": "APPROVE",
            "confirmation_statement": "I_CONFIRM_THIS_ANALYSIS_RESULT_ADMISSION",
            **{field: True for field in confirmation_fields},
            "replacement_proposal": None,
            "rationale": "Fixture approval for isolated Runtime tests.",
        },
    )
    record = terminal["analysis_result_admission_manifest"]["claim_record"]
    return root, record


def _prepared(
    root: Path,
    record: dict[str, Any],
) -> tuple[AnalysisResultReportConsumptionWorkflow, dict[str, Any]]:
    workflow = AnalysisResultReportConsumptionWorkflow(root)
    prepared = workflow.prepare(
        task_id=SOURCE_TASK,
        record_id=record["record_id"],
    )
    return workflow, prepared


def _proposal(prepared: dict[str, Any]) -> dict[str, Any]:
    packet = prepared["analysis_result_report_packet"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "record_id": packet["source_record"]["record_id"],
        "proposer_id": "analysis-result-report-proposer",
        "model_provenance": _provenance(),
        "report_block": copy.deepcopy(packet["expected_report_block"]),
        "source_statement_rewritten": False,
        "scope_broadened": False,
        "primary_result_changed": False,
        "secondary_result_promoted": False,
        "sample_or_event_counts_changed": False,
        "qc_or_method_omitted": False,
        "figure_or_source_data_omitted": False,
        "limitations_or_boundary_omitted": False,
        "causal_conclusion_claimed": False,
        "clinical_utility_claimed": False,
        "clinical_recommendation_claimed": False,
        "whole_report_claimed": False,
        "rationale": "Exact deterministic ANALYSIS_RESULT report block.",
        "classification_confidence": 0.99,
    }


def _review(prepared: dict[str, Any]) -> dict[str, Any]:
    packet = prepared["analysis_result_report_packet"]
    dimensions = packet["contract_snapshot"]["contract"]["review_dimensions"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "record_id": packet["source_record"]["record_id"],
        "reviewer_id": "analysis-result-report-reviewer",
        "independent_review": True,
        "model_provenance": _provenance(),
        "action": "AGREE",
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": "PASS",
                "rationale": "Verified against ledger and E2h provenance.",
            }
            for dimension in dimensions
        ],
        "replacement_proposal": None,
        "rationale": "The exact block preserves all analysis-result boundaries.",
        "classification_confidence": 0.99,
    }


def _decision(
    prepared: dict[str, Any],
    *,
    action: str = "APPROVE",
) -> dict[str, Any]:
    packet = prepared["analysis_result_report_packet"]
    statements = {
        "APPROVE": "I_CONFIRM_THIS_ANALYSIS_RESULT_REPORT_BLOCK",
        "BLOCK": "I_BLOCK_THIS_ANALYSIS_RESULT_REPORT_BLOCK",
    }
    positive = action == "APPROVE"
    fields = (
        "confirmed_exact_statement_scope_and_profile",
        "confirmed_cohort_analysis_unit_and_endpoint",
        "confirmed_primary_result_sample_and_event_counts",
        "confirmed_secondary_result_roles",
        "confirmed_qc_and_method_provenance",
        "confirmed_figures_and_source_data",
        "confirmed_limitations_and_claim_boundary",
        "confirmed_ledger_and_admission_provenance",
        "confirmed_report_placement",
        "confirmed_no_causal_clinical_or_whole_report_claim",
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "record_id": packet["source_record"]["record_id"],
        "researcher_id": "report-fixture-researcher",
        "action": action,
        "confirmation_statement": statements[action],
        **{field: positive for field in fields},
        "replacement_proposal": None,
        "rationale": "Fixture decision for isolated Runtime tests.",
    }


def _provenance() -> dict[str, str]:
    return {
        "provider": "OpenAI",
        "model": "gpt-5.6",
        "mode": "CODEX_HOST",
        "reasoning_effort": "high",
    }


if __name__ == "__main__":
    unittest.main()
