from __future__ import annotations

import copy
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pca_research_agent.analysis.result_admission import (
    AnalysisResultAdmissionError,
    AnalysisResultAdmissionWorkflow,
)
from pca_research_agent.analysis.result_admission_contracts import (
    AnalysisResultAdmissionContractError,
    AnalysisResultAdmissionContractRegistry,
    validate_analysis_result_admission_contract_snapshot,
)
from pca_research_agent.analysis.result_bundle import (
    AnalysisResultBundleError,
    load_verified_analysis_result_bundle,
)
from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionError,
    ClaimLedgerReportConsumptionWorkflow,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_TASK = "m2-spop-erg-tcga-final-20260728"
SOURCE_ANALYSIS = "analysis_906e967d8dc00049"


class AnalysisResultAdmissionTests(unittest.TestCase):
    def test_contract_and_real_spop_bundle_are_verified(self) -> None:
        contract = AnalysisResultAdmissionContractRegistry().contract()
        snapshot = AnalysisResultAdmissionContractRegistry.snapshot_payload(contract)
        self.assertEqual(
            validate_analysis_result_admission_contract_snapshot(snapshot),
            contract.payload,
        )
        bundle = load_verified_analysis_result_bundle(
            runs_root=PROJECT_ROOT / "runs",
            task_id=SOURCE_TASK,
            analysis_id=SOURCE_ANALYSIS,
        )
        result = bundle["normalized_result"]
        self.assertEqual(result["cohort"]["n_total"], 494)
        self.assertAlmostEqual(
            result["primary_result"]["estimate"],
            0.0218141320128499,
        )
        self.assertAlmostEqual(
            result["primary_result"]["p_value"],
            1.93177758670373e-12,
        )
        self.assertEqual(len(bundle["source_artifacts"]), 7)

    def test_contract_snapshot_tampering_is_rejected(self) -> None:
        registry = AnalysisResultAdmissionContractRegistry()
        snapshot = registry.snapshot_payload(registry.contract())
        snapshot["contract"]["project_safety_policy"][
            "causal_conclusion_allowed"
        ] = True
        with self.assertRaises(AnalysisResultAdmissionContractError):
            validate_analysis_result_admission_contract_snapshot(snapshot)

    def test_full_admission_is_idempotent_and_evidence_consumer_rejects_type(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = _copy_source(Path(directory))
            workflow, packet, proposal = _prepared_proposal(root)
            prepared_again = workflow.prepare(
                task_id=SOURCE_TASK,
                analysis_id=SOURCE_ANALYSIS,
            )
            self.assertEqual(prepared_again["workflow_id"], packet["workflow_id"])
            self.assertEqual(prepared_again["run_state"]["event_count"], 1)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                proposal=proposal,
            )
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                scientific_review=_review(packet, proposal),
            )
            decision = _decision(packet)
            terminal = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                researcher_decision=decision,
            )
            repeated = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                researcher_decision=decision,
            )
            manifest = terminal["analysis_result_admission_manifest"]
            self.assertEqual(terminal, repeated)
            self.assertEqual(
                terminal,
                workflow.prepare(
                    task_id=SOURCE_TASK,
                    analysis_id=SOURCE_ANALYSIS,
                ),
            )
            self.assertEqual(terminal["status"], "ADMITTED")
            self.assertEqual(terminal["run_state"]["event_count"], 6)
            self.assertEqual(
                manifest["claim_record"]["claim_record_type"],
                "ANALYSIS_RESULT",
            )
            self.assertEqual(manifest["claim_record"]["cohort"]["n_total"], 494)
            latest = ClaimLedgerStore(root).latest(task_id=SOURCE_TASK)
            self.assertIsNotNone(latest)
            assert latest is not None
            self.assertEqual(latest[0]["version"], 1)
            with self.assertRaisesRegex(
                ClaimLedgerReportConsumptionError,
                "evidence-only",
            ):
                ClaimLedgerReportConsumptionWorkflow(root).prepare(
                    task_id=SOURCE_TASK,
                    record_id=manifest["claim_record"]["record_id"],
                )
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
                    workflow_id=packet["workflow_id"],
                    researcher_decision=decision,
                )

    def test_proposal_cannot_change_primary_estimate_or_limitations(self) -> None:
        for field in ("primary_result", "limitations"):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                root = _copy_source(Path(directory))
                workflow, packet, proposal = _prepared_proposal(root)
                changed = copy.deepcopy(proposal)
                if field == "primary_result":
                    changed[field]["estimate"] = 1.0
                else:
                    changed[field] = changed[field][:-1]
                with self.assertRaisesRegex(
                    AnalysisResultAdmissionError,
                    "differs from deterministic normalization",
                ):
                    workflow.submit_proposal(
                        task_id=SOURCE_TASK,
                        workflow_id=packet["workflow_id"],
                        proposal=changed,
                    )

    def test_review_must_be_independent_and_cover_exact_dimensions(self) -> None:
        with TemporaryDirectory() as directory:
            root = _copy_source(Path(directory))
            workflow, packet, proposal = _prepared_proposal(root)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                proposal=proposal,
            )
            review = _review(packet, proposal)
            review["reviewer_id"] = proposal["proposer_id"]
            with self.assertRaisesRegex(
                AnalysisResultAdmissionError,
                "independence",
            ):
                workflow.finalize_review(
                    task_id=SOURCE_TASK,
                    workflow_id=packet["workflow_id"],
                    scientific_review=review,
                )

    def test_researcher_block_creates_no_ledger_snapshot(self) -> None:
        with TemporaryDirectory() as directory:
            root = _copy_source(Path(directory))
            workflow, packet, proposal = _prepared_proposal(root)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                proposal=proposal,
            )
            review = _review(packet, proposal)
            review["action"] = "BLOCK"
            review["dimension_reviews"][0]["judgement"] = "BLOCK"
            review["rationale"] = "The source requires researcher resolution."
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                scientific_review=review,
            )
            decision = _decision(packet)
            decision.update(
                {
                    "action": "BLOCK",
                    "confirmation_statement": (
                        "I_BLOCK_THIS_ANALYSIS_RESULT_ADMISSION"
                    ),
                    "rationale": "I block admission pending a corrected source.",
                }
            )
            for field in _confirmation_fields():
                decision[field] = False
            terminal = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                researcher_decision=decision,
            )
            manifest = terminal["analysis_result_admission_manifest"]
            self.assertEqual(terminal["status"], "BLOCKED")
            self.assertIsNone(manifest["claim_record"])
            self.assertIsNone(manifest["ledger_snapshot"])
            self.assertIsNone(ClaimLedgerStore(root).latest(task_id=SOURCE_TASK))

    def test_researcher_approval_requires_every_confirmation(self) -> None:
        with TemporaryDirectory() as directory:
            root = _copy_source(Path(directory))
            workflow, packet, proposal = _prepared_proposal(root)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                proposal=proposal,
            )
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                scientific_review=_review(packet, proposal),
            )
            decision = _decision(packet)
            decision["confirmed_sample_and_event_counts"] = False
            with self.assertRaisesRegex(
                AnalysisResultAdmissionError,
                "every explicit researcher confirmation",
            ):
                workflow.confirm_researcher_decision(
                    task_id=SOURCE_TASK,
                    workflow_id=packet["workflow_id"],
                    researcher_decision=decision,
                )

    def test_report_tampering_is_rejected_before_packet_creation(self) -> None:
        with TemporaryDirectory() as directory:
            root = _copy_source(Path(directory))
            report = (
                root
                / SOURCE_TASK
                / "analyses"
                / SOURCE_ANALYSIS
                / "report.md"
            )
            report.write_text(report.read_text() + "\ntampered\n", encoding="utf-8")
            with self.assertRaisesRegex(AnalysisResultBundleError, "Report manifest"):
                AnalysisResultAdmissionWorkflow(root).prepare(
                    task_id=SOURCE_TASK,
                    analysis_id=SOURCE_ANALYSIS,
                )

    def test_stage_artifact_tampering_is_rejected_before_packet_creation(self) -> None:
        with TemporaryDirectory() as directory:
            root = _copy_source(Path(directory))
            statistics = (
                root
                / SOURCE_TASK
                / "analyses"
                / SOURCE_ANALYSIS
                / "results"
                / "statistics.csv"
            )
            statistics.write_text(
                statistics.read_text() + "\ntampered\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AnalysisResultBundleError, "integrity"):
                AnalysisResultAdmissionWorkflow(root).prepare(
                    task_id=SOURCE_TASK,
                    analysis_id=SOURCE_ANALYSIS,
                )


def _copy_source(directory: Path) -> Path:
    root = directory / "runs"
    shutil.copytree(PROJECT_ROOT / "runs" / SOURCE_TASK, root / SOURCE_TASK)
    return root


def _prepared_proposal(
    root: Path,
) -> tuple[AnalysisResultAdmissionWorkflow, dict[str, Any], dict[str, Any]]:
    workflow = AnalysisResultAdmissionWorkflow(root)
    prepared = workflow.prepare(task_id=SOURCE_TASK, analysis_id=SOURCE_ANALYSIS)
    packet = prepared["analysis_result_admission_packet"]
    proposal = {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "claim_id": packet["claim_id"],
        "proposer_id": "proposer-a",
        "model_provenance": _provenance(),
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
    return workflow, packet, proposal


def _review(packet: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
    dimensions = packet["contract_snapshot"]["contract"]["review_dimensions"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "reviewer_id": "reviewer-b",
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
        "rationale": "All normalized fields and scientific boundaries match.",
        "classification_confidence": 0.99,
    }


def _decision(packet: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "researcher_id": "researcher-c",
        "action": "APPROVE",
        "confirmation_statement": "I_CONFIRM_THIS_ANALYSIS_RESULT_ADMISSION",
        **{field: True for field in _confirmation_fields()},
        "replacement_proposal": None,
        "rationale": "I verified the exact analysis result and limitations.",
    }


def _confirmation_fields() -> tuple[str, ...]:
    return (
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


def _provenance() -> dict[str, str]:
    return {
        "provider": "OpenAI",
        "model": "gpt-5.6",
        "mode": "CODEX_HOST",
        "reasoning_effort": "high",
    }


if __name__ == "__main__":
    unittest.main()
