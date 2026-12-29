from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.certainty import (
    EvidenceCertaintyWorkflow,
)
from pca_research_agent.evidence.claim_admission import (
    ClaimAdmissionError,
    ClaimAdmissionWorkflowStore,
    ClaimLedgerAdmissionWorkflow,
)
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_certainty import (
    _approved_synthesis,
)
from tests.unit.test_certainty import (
    _decision as _certainty_decision,
)
from tests.unit.test_certainty import (
    _proposal as _certainty_proposal,
)
from tests.unit.test_certainty import (
    _review as _certainty_review,
)

REVIEW_DIMENSIONS = [
    "SOURCE_CERTAINTY_INTEGRITY",
    "CLAIM_TYPE_AND_STATEMENT",
    "SCOPE_NOT_BROADER_THAN_EVIDENCE",
    "EVIDENCE_PARTITION",
    "CERTAINTY_DISCLOSURE",
    "CONTRADICTIONS_AND_LIMITATIONS",
    "CAUSAL_LANGUAGE_BOUNDARY",
    "CLINICAL_LANGUAGE_BOUNDARY",
    "REPORT_ELIGIBILITY",
    "PROVENANCE_AND_AUDIT",
]


def _approved_certainty(
    workspace: Path,
    task_id: str,
) -> tuple[Path, dict[str, object]]:
    root, source = _approved_synthesis(workspace, task_id)
    workflow = EvidenceCertaintyWorkflow(root)
    prepared = workflow.prepare(
        task_id=task_id,
        synthesis_workflow_id=str(source["workflow_id"]),
        synthesis_id=str(source["synthesis_id"]),
    )
    workflow.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        proposal=_certainty_proposal(prepared),
    )
    workflow.finalize_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_certainty_review(prepared),
    )
    result = workflow.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_certainty_decision(prepared),
    )
    return root, result["evidence_certainty_manifest"]


def _proposal(prepared: dict[str, object]) -> dict[str, object]:
    packet = prepared["claim_admission_packet"]
    assert isinstance(packet, dict)
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "proposer_id": "claim-proposer-one",
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "claim_record_type": packet["expected_claim_record_type"],
        "statement": packet["source_statement"],
        "source_statement_rewritten": False,
        "scope": packet["source_scope"],
        "evidence_pattern": packet["expected_evidence_pattern"],
        "certainty": packet["final_certainty"],
        "record_evidence": [
            {
                "pmid": item["pmid"],
                "classification": "UNRESOLVED",
                "evidence_span_ids": item["evidence_span_ids"],
                "rationale": (
                    "The approved synthesis has insufficient evidence "
                    "for a directional cross-study assessment."
                ),
            }
            for item in packet["study_evidence"]
        ],
        "limitations": packet["required_limitations"],
        "required_limitations_acknowledged": True,
        "report_eligibility": packet["expected_report_eligibility"],
        "association_only": True,
        "causal_conclusion_claimed": False,
        "clinical_utility_claimed": False,
        "clinical_recommendation_claimed": False,
        "conclusion_boundary": (
            "Uncertainty-only source evidence; no causal or clinical claim."
        ),
        "classification_confidence": 0.9,
    }


def _review(
    prepared: dict[str, object],
    *,
    action: str = "AGREE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["claim_admission_packet"]
    assert isinstance(packet, dict)
    judgement = (
        "PASS"
        if action == "AGREE"
        else ("BLOCK" if action == "BLOCK" else "CONCERN")
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "reviewer_id": "claim-reviewer-one",
        "independent_review": True,
        "model_provenance": {
            "provider": "anthropic",
            "model": "claude",
            "mode": "PROVIDER_API",
            "reasoning_effort": "medium",
        },
        "action": action,
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": judgement,
                "rationale": "Synthetic independent admission review.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "replacement_proposal": replacement,
        "rationale": "Synthetic independent admission review.",
        "classification_confidence": 0.9,
    }


def _decision(
    prepared: dict[str, object],
    *,
    action: str = "APPROVE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["claim_admission_packet"]
    assert isinstance(packet, dict)
    confirmed = action in {"APPROVE", "REVISE"}
    statements = {
        "APPROVE": "I_CONFIRM_THIS_CLAIM_LEDGER_ADMISSION",
        "REVISE": "I_REQUEST_CLAIM_LEDGER_REVISION",
        "BLOCK": "I_BLOCK_THIS_CLAIM_LEDGER_ADMISSION",
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "researcher_id": "researcher-one",
        "action": action,
        "confirmation_statement": statements[action],
        "confirmed_pmids": packet["included_pmids"] if confirmed else [],
        "confirmed_statement": confirmed,
        "confirmed_scope": confirmed,
        "confirmed_evidence_partition": confirmed,
        "confirmed_certainty_and_limitations": confirmed,
        "confirmed_report_eligibility": confirmed,
        "confirmed_no_causal_or_clinical_claim": confirmed,
        "replacement_proposal": replacement,
        "rationale": "Synthetic researcher admission decision.",
    }


class ClaimLedgerAdmissionWorkflowTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        ClaimLedgerAdmissionWorkflow,
        dict[str, object],
        dict[str, object],
    ]:
        root, source = _approved_certainty(workspace, task_id)
        workflow = ClaimLedgerAdmissionWorkflow(root)
        prepared = workflow.prepare(
            task_id=task_id,
            certainty_workflow_id=str(source["workflow_id"]),
            certainty_id=str(source["certainty_id"]),
        )
        return workflow, prepared, source

    def test_complete_chain_appends_one_immutable_ledger_record(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "claim-admission-complete"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            proposal = _proposal(prepared)
            checked = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            self.assertEqual(
                checked["claim_admission_check"]["evidence_partition"],
                {
                    "CONCORDANT": [],
                    "DISCORDANT": [],
                    "UNRESOLVED": ["111"],
                },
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
            self.assertEqual(result["status"], "ADMITTED")
            manifest = result["claim_admission_manifest"]
            self.assertTrue(manifest["claim_ledger_entry_created"])
            self.assertTrue(manifest["can_enter_claim_ledger"])
            self.assertTrue(
                manifest["can_proceed_to_claim_ledger_report_generation"]
            )
            self.assertEqual(
                manifest["claim_record"]["statement"],
                prepared["claim_admission_packet"]["source_statement"],
            )
            for field in (
                "causal_conclusion_authorized",
                "clinical_utility_authorized",
                "clinical_recommendation_authorized",
            ):
                self.assertFalse(manifest[field])
            latest = ClaimLedgerStore(workspace / "runs").latest(
                task_id=task_id
            )
            assert latest is not None
            snapshot, reference = latest
            self.assertEqual(snapshot["version"], 1)
            self.assertEqual(
                snapshot["entries"],
                [manifest["claim_record"]],
            )
            self.assertEqual(
                reference.relative_path,
                manifest["ledger_snapshot"]["relative_path"],
            )
            events = RunEventStore(workspace / "runs").events(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.CERTAINTY_ASSESSMENT_APPROVED,
                    RunStage.CLAIM_ADMISSION_PROPOSED,
                    RunStage.CLAIM_ADMISSION_CHECKED,
                    RunStage.CLAIM_ADMISSION_REVIEWED,
                    RunStage.RESEARCHER_CLAIM_ADMISSION_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = ClaimAdmissionWorkflowStore(
                workspace / "runs"
            ).load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                admission_id=str(manifest["admission_id"]),
            )
            self.assertEqual(loaded, manifest)

    def test_statement_scope_certainty_partition_and_limits_fail_closed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "claim-admission-invalid"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            cases = []
            rewritten = _proposal(prepared)
            rewritten["statement"] += " Stronger conclusion."
            cases.append(rewritten)
            broader = _proposal(prepared)
            broader["scope"] = {"population": "all cancer"}
            cases.append(broader)
            regraded = _proposal(prepared)
            regraded["certainty"] = "HIGH"
            cases.append(regraded)
            missing_limit = _proposal(prepared)
            missing_limit["limitations"] = missing_limit["limitations"][1:]
            cases.append(missing_limit)
            wrong_class = _proposal(prepared)
            wrong_class["record_evidence"][0]["classification"] = "CONCORDANT"
            cases.append(wrong_class)
            wrong_span = _proposal(prepared)
            wrong_span["record_evidence"][0]["evidence_span_ids"] = [
                "span_unknown"
            ]
            cases.append(wrong_span)
            for invalid in cases:
                with self.subTest(), self.assertRaises(
                    ClaimAdmissionError
                ):
                    workflow.submit_proposal(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                        proposal=invalid,
                    )

    def test_blocked_researcher_decision_creates_no_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "claim-admission-blocked"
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
            manifest = result["claim_admission_manifest"]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIsNone(manifest["claim_record"])
            self.assertIsNone(manifest["ledger_snapshot"])
            self.assertIsNone(
                ClaimLedgerStore(workspace / "runs").latest(
                    task_id=task_id
                )
            )

    def test_nonindependent_or_blocked_review_cannot_be_approved(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "claim-admission-review"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )
            same = _review(prepared)
            same["reviewer_id"] = "claim-proposer-one"
            with self.assertRaises(ClaimAdmissionError):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=same,
                )
            blocked = _review(prepared, action="BLOCK")
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=blocked,
            )
            with self.assertRaises(ClaimAdmissionError):
                workflow.confirm_researcher_decision(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    researcher_decision=_decision(prepared),
                )

    def test_researcher_revision_is_the_only_admitted_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "claim-admission-revise"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            original = _proposal(prepared)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=original,
            )
            workflow.finalize_review(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared),
            )
            replacement = deepcopy(original)
            replacement["limitations"] = [
                *replacement["limitations"],
                "Researcher-added bounded limitation.",
            ]
            replacement["conclusion_boundary"] = (
                "Researcher-revised uncertainty-only boundary."
            )
            result = workflow.confirm_researcher_decision(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(
                    prepared,
                    action="REVISE",
                    replacement=replacement,
                ),
            )
            manifest = result["claim_admission_manifest"]
            self.assertEqual(manifest["final_proposal"], replacement)
            self.assertEqual(
                manifest["claim_record"]["limitations"],
                replacement["limitations"],
            )
