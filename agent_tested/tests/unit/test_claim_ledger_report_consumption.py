from __future__ import annotations

import shutil
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.claim_admission import (
    ClaimLedgerAdmissionWorkflow,
)
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionError,
    ClaimLedgerReportConsumptionStore,
    ClaimLedgerReportConsumptionWorkflow,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_claim_admission import (
    _approved_certainty,
)
from tests.unit.test_claim_admission import (
    _decision as _admission_decision,
)
from tests.unit.test_claim_admission import (
    _proposal as _admission_proposal,
)
from tests.unit.test_claim_admission import (
    _review as _admission_review,
)

REVIEW_DIMENSIONS = [
    "LATEST_LEDGER_SNAPSHOT_INTEGRITY",
    "ACTIVE_RECORD_IDENTITY",
    "EXACT_STATEMENT_AND_SCOPE",
    "EXACT_EVIDENCE_AND_PROVENANCE",
    "CERTAINTY_AND_LIMITATIONS_DISCLOSURE",
    "REPORT_SECTION_PLACEMENT",
    "CAUSAL_AND_CLINICAL_BOUNDARY",
    "REPORT_ASSEMBLY_READINESS",
]


def _admitted_claim(
    workspace: Path,
    task_id: str,
) -> tuple[Path, dict[str, object]]:
    root, source = _approved_certainty(workspace, task_id)
    admission = ClaimLedgerAdmissionWorkflow(root)
    prepared = admission.prepare(
        task_id=task_id,
        certainty_workflow_id=str(source["workflow_id"]),
        certainty_id=str(source["certainty_id"]),
    )
    admission.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        proposal=_admission_proposal(prepared),
    )
    admission.finalize_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_admission_review(prepared),
    )
    result = admission.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_admission_decision(prepared),
    )
    return root, result["claim_admission_manifest"]


def _proposal(prepared: dict[str, object]) -> dict[str, object]:
    packet = prepared["claim_ledger_report_packet"]
    assert isinstance(packet, dict)
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "record_id": packet["source_record"]["record_id"],
        "proposer_id": "report-block-proposer-one",
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "report_block": packet["expected_report_block"],
        "source_statement_rewritten": False,
        "scope_broadened": False,
        "certainty_regraded": False,
        "limitations_omitted": False,
        "citations_omitted": False,
        "causal_conclusion_claimed": False,
        "clinical_utility_claimed": False,
        "clinical_recommendation_claimed": False,
        "rationale": "Preserve the exact admitted ledger record.",
        "classification_confidence": 0.99,
    }


def _review(
    prepared: dict[str, object],
    *,
    action: str = "AGREE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["claim_ledger_report_packet"]
    assert isinstance(packet, dict)
    judgement = (
        "PASS"
        if action == "AGREE"
        else ("BLOCK" if action == "BLOCK" else "CONCERN")
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "record_id": packet["source_record"]["record_id"],
        "reviewer_id": "report-block-reviewer-one",
        "independent_review": True,
        "model_provenance": {
            "provider": "anthropic",
            "model": "claude",
            "mode": "PROVIDER_API",
            "reasoning_effort": "low",
        },
        "action": action,
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": judgement,
                "rationale": "Synthetic independent report-block review.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "replacement_proposal": replacement,
        "rationale": "Synthetic independent report-block review.",
        "classification_confidence": 0.99,
    }


def _decision(
    prepared: dict[str, object],
    *,
    action: str = "APPROVE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["claim_ledger_report_packet"]
    assert isinstance(packet, dict)
    confirmed = action in {"APPROVE", "REVISE"}
    statements = {
        "APPROVE": "I_CONFIRM_THIS_REPORT_EVIDENCE_BLOCK",
        "REVISE": "I_REQUEST_REPORT_EVIDENCE_BLOCK_REVISION",
        "BLOCK": "I_BLOCK_THIS_REPORT_EVIDENCE_BLOCK",
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "record_id": packet["source_record"]["record_id"],
        "researcher_id": "researcher-one",
        "action": action,
        "confirmation_statement": statements[action],
        "confirmed_exact_statement_and_scope": confirmed,
        "confirmed_certainty_and_limitations": confirmed,
        "confirmed_evidence_and_provenance": confirmed,
        "confirmed_report_section": confirmed,
        "confirmed_no_causal_or_clinical_claim": confirmed,
        "replacement_proposal": replacement,
        "rationale": "Synthetic researcher report-block decision.",
    }


class ClaimLedgerReportConsumptionTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        ClaimLedgerReportConsumptionWorkflow,
        dict[str, object],
        dict[str, object],
    ]:
        root, admission = _admitted_claim(workspace, task_id)
        record = admission["claim_record"]
        assert isinstance(record, dict)
        workflow = ClaimLedgerReportConsumptionWorkflow(root)
        prepared = workflow.prepare(
            task_id=task_id,
            record_id=str(record["record_id"]),
        )
        return workflow, prepared, admission

    def test_complete_chain_emits_one_exact_evidence_gap_block(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-complete"
            workflow, prepared, admission = self._prepared(
                workspace,
                task_id,
            )
            proposal = _proposal(prepared)
            checked = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            self.assertEqual(
                checked["report_evidence_block_check"][
                    "checked_target_section"
                ],
                "EVIDENCE_GAPS_AND_LIMITATIONS",
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared),
            )
            decision = _decision(prepared)
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )
            repeated = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )
            self.assertEqual(result, repeated)
            self.assertEqual(
                result["status"],
                "READY_FOR_REPORT_ASSEMBLY",
            )
            manifest = result[
                "claim_ledger_report_consumption_manifest"
            ]
            block = manifest["report_evidence_block"]
            source_record = admission["claim_record"]
            self.assertEqual(block["statement"], source_record["statement"])
            self.assertEqual(block["scope"], source_record["scope"])
            self.assertEqual(
                block["evidence_citations"],
                source_record["record_evidence"],
            )
            self.assertEqual(
                block["limitations"],
                source_record["limitations"],
            )
            self.assertEqual(block["block_kind"], "EVIDENCE_GAP")
            self.assertFalse(manifest["whole_report_generated"])
            self.assertFalse(
                manifest["abstract_conclusion_authorized"]
            )
            events = RunEventStore(workspace / "runs").events(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.CLAIM_LEDGER_SNAPSHOT_VERIFIED,
                    RunStage.REPORT_EVIDENCE_BLOCK_PROPOSED,
                    RunStage.REPORT_EVIDENCE_BLOCK_CHECKED,
                    RunStage.REPORT_EVIDENCE_BLOCK_REVIEWED,
                    RunStage.RESEARCHER_REPORT_EVIDENCE_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = ClaimLedgerReportConsumptionStore(
                workspace / "runs"
            ).load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                consumption_id=str(manifest["consumption_id"]),
            )
            self.assertEqual(loaded, manifest)
            admission_path = (
                workspace
                / "runs"
                / manifest["source_artifacts"][1]["relative_path"]
            )
            shutil.rmtree(admission_path.parent)
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "missing",
            ):
                ClaimLedgerReportConsumptionStore(
                    workspace / "runs"
                ).load_manifest(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    consumption_id=str(manifest["consumption_id"]),
                )

    def test_rewrite_omission_regrading_and_placement_fail_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-invalid"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            cases = []
            rewritten = deepcopy(_proposal(prepared))
            rewritten["report_block"]["statement"] += " Stronger."
            cases.append(rewritten)
            broader = deepcopy(_proposal(prepared))
            broader["report_block"]["scope"] = {"population": "all cancer"}
            cases.append(broader)
            regraded = deepcopy(_proposal(prepared))
            regraded["report_block"]["certainty"] = "HIGH"
            cases.append(regraded)
            missing_limit = deepcopy(_proposal(prepared))
            missing_limit["report_block"]["limitations"] = []
            cases.append(missing_limit)
            missing_citation = deepcopy(_proposal(prepared))
            missing_citation["report_block"]["evidence_citations"] = []
            cases.append(missing_citation)
            wrong_section = deepcopy(_proposal(prepared))
            wrong_section["report_block"][
                "target_section"
            ] = "EVIDENCE_SYNTHESIS"
            cases.append(wrong_section)
            for invalid in cases:
                with self.subTest(), self.assertRaises(
                    ClaimLedgerReportConsumptionError
                ):
                    workflow.submit_proposal(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                        proposal=invalid,
                    )

    def test_new_ledger_version_invalidates_unfinished_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-stale"
            workflow, prepared, admission = self._prepared(
                workspace,
                task_id,
            )
            extra = deepcopy(admission["claim_record"])
            extra["record_id"] = "claim_record_aaaaaaaaaaaaaaaa"
            extra["claim_id"] = "claim_bbbbbbbbbbbbbbbb"
            extra[
                "source_certainty_workflow_id"
            ] = "certainty_cccccccccccccccc"
            extra[
                "source_certainty_id"
            ] = "certainty_result_dddddddddddddddd"
            ClaimLedgerStore(workspace / "runs").append(
                task_id=task_id,
                entry=extra,
            )
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "latest verified ledger",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=_proposal(prepared),
                )

    def test_ledger_record_without_verified_e2e_admission_is_rejected(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-no-admission"
            root, admission = _admitted_claim(workspace, task_id)
            final_directory = (
                root
                / task_id
                / "workflows"
                / str(admission["workflow_id"])
                / "final"
                / str(admission["admission_id"])
            )
            shutil.rmtree(final_directory)
            record = admission["claim_record"]
            assert isinstance(record, dict)
            with self.assertRaisesRegex(
                ClaimLedgerReportConsumptionError,
                "unique verified E2e admission",
            ):
                ClaimLedgerReportConsumptionWorkflow(root).prepare(
                    task_id=task_id,
                    record_id=str(record["record_id"]),
                )

    def test_reviewer_must_be_independent_from_proposer(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-nonindependent"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            proposal = _proposal(prepared)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            review = _review(prepared)
            review["reviewer_id"] = proposal["proposer_id"]
            with self.assertRaisesRegex(
                ClaimLedgerReportConsumptionError,
                "invalid or nonindependent",
            ):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=review,
                )

    def test_reviewer_revision_uses_only_a_valid_exact_replacement(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-review-revise"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            proposal = _proposal(prepared)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            invalid = deepcopy(proposal)
            invalid["report_block"]["statement"] += " Stronger."
            with self.assertRaises(
                ClaimLedgerReportConsumptionError
            ):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=_review(
                        prepared,
                        action="REVISE",
                        replacement=invalid,
                    ),
                )
            replacement = deepcopy(proposal)
            replacement["proposer_id"] = "replacement-proposer"
            replacement[
                "rationale"
            ] = "Retain the exact block with corrected proposal metadata."
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(
                    prepared,
                    action="REVISE",
                    replacement=replacement,
                ),
            )
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(prepared),
            )
            manifest = result[
                "claim_ledger_report_consumption_manifest"
            ]
            self.assertEqual(
                manifest["final_proposal"],
                replacement,
            )
            self.assertEqual(
                manifest["report_evidence_block"],
                replacement["report_block"],
            )

    def test_researcher_revision_uses_only_a_valid_exact_replacement(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-researcher-revise"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            proposal = _proposal(prepared)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared),
            )
            replacement = deepcopy(proposal)
            replacement["proposer_id"] = "researcher-replacement"
            replacement[
                "rationale"
            ] = "Researcher replacement retains the deterministic block."
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(
                    prepared,
                    action="REVISE",
                    replacement=replacement,
                ),
            )
            manifest = result[
                "claim_ledger_report_consumption_manifest"
            ]
            self.assertEqual(result["status"], "READY_FOR_REPORT_ASSEMBLY")
            self.assertEqual(
                manifest["final_proposal"],
                replacement,
            )
            self.assertEqual(manifest["researcher_action"], "REVISE")

    def test_blocked_decision_creates_no_report_block(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "report-consumption-blocked"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared),
            )
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(
                    prepared,
                    action="BLOCK",
                ),
            )
            manifest = result[
                "claim_ledger_report_consumption_manifest"
            ]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIsNone(manifest["report_evidence_block"])
            self.assertFalse(manifest["can_proceed_to_report_assembly"])


if __name__ == "__main__":
    unittest.main()
