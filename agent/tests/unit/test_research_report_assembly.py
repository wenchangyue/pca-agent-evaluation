from __future__ import annotations

import shutil
import tempfile
import unittest
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionWorkflow,
)
from pca_research_agent.reporting.research_report_assembly import (
    ResearchReportAssemblyError,
    ResearchReportAssemblyStore,
    ResearchReportAssemblyWorkflow,
    _escape_markdown_text,
    _render_markdown,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_claim_ledger_report_consumption import (
    _admitted_claim,
)
from tests.unit.test_claim_ledger_report_consumption import (
    _decision as _block_decision,
)
from tests.unit.test_claim_ledger_report_consumption import (
    _proposal as _block_proposal,
)
from tests.unit.test_claim_ledger_report_consumption import (
    _review as _block_review,
)

REVIEW_DIMENSIONS = [
    "SOURCE_MANIFEST_INTEGRITY",
    "LATEST_LEDGER_COMPLETENESS",
    "EXACT_BLOCK_PRESERVATION",
    "SECTION_AND_ORDER",
    "SENTENCE_PROVENANCE_COMPLETENESS",
    "CITATION_AND_NUMERIC_TRACEABILITY",
    "LIMITATION_AND_CONFLICT_VISIBILITY",
    "UNCOMPLETED_BRANCH_DISCLOSURE",
    "CAUSAL_AND_CLINICAL_BOUNDARY",
    "PARTIAL_STATUS_AND_RELEASE_READINESS",
]


def _approved_block(
    workspace: Path,
    task_id: str,
) -> tuple[Path, dict[str, object]]:
    root, admission = _admitted_claim(workspace, task_id)
    record = admission["claim_record"]
    assert isinstance(record, dict)
    workflow = ClaimLedgerReportConsumptionWorkflow(root)
    prepared = workflow.prepare(
        task_id=task_id,
        record_id=str(record["record_id"]),
    )
    workflow.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        proposal=_block_proposal(prepared),
    )
    workflow.finalize_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_block_review(prepared),
    )
    result = workflow.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_block_decision(prepared),
    )
    return root, result["claim_ledger_report_consumption_manifest"]


def _proposal(prepared: dict[str, object]) -> dict[str, object]:
    packet = prepared["research_report_assembly_packet"]
    assert isinstance(packet, dict)
    report = packet["expected_research_report"]
    assert isinstance(report, dict)
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "report_id": report["report_id"],
        "proposer_id": "report-assembler-one",
        "model_provenance": {
            "provider": "openai",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "research_report": report,
        "source_blocks_rewritten": False,
        "source_scope_broadened": False,
        "certainty_regraded": False,
        "citations_or_limitations_omitted": False,
        "uncompleted_branches_omitted": False,
        "cross_claim_narrative_added": False,
        "abstract_or_conclusion_added": False,
        "causal_or_clinical_claim_added": False,
        "rationale": "Assemble the exact deterministic evidence-only report.",
        "assembly_confidence": 0.99,
    }


def _review(
    prepared: dict[str, object],
    *,
    action: str = "AGREE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["research_report_assembly_packet"]
    assert isinstance(packet, dict)
    report = packet["expected_research_report"]
    assert isinstance(report, dict)
    judgement = (
        "PASS"
        if action == "AGREE"
        else ("BLOCK" if action == "BLOCK" else "CONCERN")
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "report_id": report["report_id"],
        "reviewer_id": "report-reviewer-one",
        "model_provenance": {
            "provider": "anthropic",
            "model": "claude-haiku",
            "mode": "LOCAL_CLI",
            "reasoning_effort": "low",
        },
        "independent_review": True,
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": judgement,
                "rationale": "Synthetic independent ResearchReport review.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "action": action,
        "replacement_proposal": replacement,
        "summary": "Synthetic independent ResearchReport review.",
        "reviewed_at_utc": datetime.now(UTC).isoformat(),
    }


def _decision(
    prepared: dict[str, object],
    *,
    action: str = "APPROVE",
    replacement: dict[str, object] | None = None,
) -> dict[str, object]:
    packet = prepared["research_report_assembly_packet"]
    assert isinstance(packet, dict)
    report = packet["expected_research_report"]
    assert isinstance(report, dict)
    confirmed = action in {"APPROVE", "REVISE"}
    statements = {
        "APPROVE": "I_APPROVE_THIS_PARTIAL_EVIDENCE_ONLY_RESEARCH_REPORT",
        "REVISE": "I_REQUEST_PARTIAL_EVIDENCE_REPORT_REVISION",
        "BLOCK": "I_BLOCK_THIS_PARTIAL_EVIDENCE_REPORT",
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "report_id": report["report_id"],
        "researcher_id": "researcher-one",
        "action": action,
        "confirmed_complete_latest_ledger_block_set": confirmed,
        "confirmed_exact_claims_and_provenance": confirmed,
        "confirmed_citations_numbers_and_limitations": confirmed,
        "confirmed_partial_scope_and_uncompleted_branches": confirmed,
        "confirmed_no_causal_or_clinical_claim": confirmed,
        "confirmed_evidence_only_release": confirmed,
        "confirmation_statement": statements[action],
        "replacement_proposal": replacement,
        "rationale": "Synthetic researcher ResearchReport decision.",
        "decided_at_utc": datetime.now(UTC).isoformat(),
    }


class ResearchReportAssemblyTests(unittest.TestCase):
    def _prepared(
        self,
        workspace: Path,
        task_id: str,
    ) -> tuple[
        ResearchReportAssemblyWorkflow,
        dict[str, object],
        dict[str, object],
    ]:
        root, source = _approved_block(workspace, task_id)
        workflow = ResearchReportAssemblyWorkflow(root)
        prepared = workflow.prepare(
            task_id=task_id,
            consumption_ids=[str(source["consumption_id"])],
        )
        return workflow, prepared, source

    def test_complete_chain_emits_partial_evidence_only_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "research-report-complete"
            workflow, prepared, source = self._prepared(workspace, task_id)
            repeated_prepare = workflow.prepare(
                task_id=task_id,
                consumption_ids=[str(source["consumption_id"])],
            )
            self.assertEqual(
                repeated_prepare["research_report_assembly_packet"],
                prepared["research_report_assembly_packet"],
            )
            proposal = _proposal(prepared)
            checked = workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            self.assertEqual(
                checked["research_report_draft_check"]["status"],
                "PASS",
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
            self.assertEqual(result["status"], "EVIDENCE_REPORT_APPROVED")
            manifest = result["research_report_manifest"]
            report = manifest["research_report"]
            self.assertEqual(report["report_status"], "PARTIAL")
            self.assertEqual(
                report["report_kind"],
                "EVIDENCE_ONLY_RESEARCH_REPORT",
            )
            self.assertEqual(report["report_blocks"], [source["report_evidence_block"]])
            self.assertEqual(report["input_block_count"], 1)
            self.assertEqual(len(report["uncompleted_branches"]), 5)
            self.assertTrue(report["citation_index"])
            self.assertTrue(report["numeric_token_index"])
            self.assertFalse(report["task_completion_asserted"])
            self.assertFalse(manifest["complete_research_report_generated"])
            markdown_path = (
                workspace
                / "runs"
                / manifest["report_markdown_artifact"]["relative_path"]
            )
            markdown = markdown_path.read_text()
            self.assertIn(source["report_evidence_block"]["statement"], markdown)
            self.assertNotIn("## Conclusion", markdown)
            self.assertIn("ClaimLedger snapshot:", markdown)
            self.assertIn("E2e admission manifest:", markdown)
            self.assertIn("Upstream source Artifact:", markdown)
            invalid_section = deepcopy(report)
            invalid_section["sections"][-1]["section_id"] = "UNEXPECTED"
            with self.assertRaisesRegex(
                ResearchReportAssemblyError,
                "Unsupported ResearchReport section",
            ):
                _render_markdown(invalid_section)
            self.assertEqual(
                _escape_markdown_text("\\`_[x]"),
                "&#92;&#96;&#95;&#91;x&#93;",
            )
            events = RunEventStore(workspace / "runs").events(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.REPORT_ASSEMBLY_SOURCES_VERIFIED,
                    RunStage.RESEARCH_REPORT_DRAFT_PROPOSED,
                    RunStage.RESEARCH_REPORT_DRAFT_CHECKED,
                    RunStage.RESEARCH_REPORT_REVIEWED,
                    RunStage.RESEARCHER_RESEARCH_REPORT_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            loaded = ResearchReportAssemblyStore(
                workspace / "runs"
            ).load_manifest(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                assembly_id=str(manifest["assembly_id"]),
            )
            self.assertEqual(loaded, manifest)
            markdown_path.write_text(markdown + "tampered\n")
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "integrity failed",
            ):
                ResearchReportAssemblyStore(
                    workspace / "runs"
                ).load_manifest(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    assembly_id=str(manifest["assembly_id"]),
                )

    def test_report_rewrite_and_uncompleted_branch_omission_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "research-report-invalid"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            rewritten = deepcopy(_proposal(prepared))
            rewritten["research_report"]["report_blocks"][0]["statement"] += " Stronger."
            omitted = deepcopy(_proposal(prepared))
            omitted["research_report"]["uncompleted_branches"].pop()
            for invalid in (rewritten, omitted):
                with self.subTest(), self.assertRaises(
                    ResearchReportAssemblyError
                ):
                    workflow.submit_proposal(
                        task_id=task_id,
                        workflow_id=str(prepared["workflow_id"]),
                        proposal=invalid,
                    )

    def test_new_ledger_version_invalidates_unfinished_assembly(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "research-report-stale"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            record = deepcopy(
                ClaimLedgerStore(workspace / "runs")
                .latest(task_id=task_id)[0]["entries"][0]
            )
            record["record_id"] = "claim_record_aaaaaaaaaaaaaaaa"
            record["claim_id"] = "claim_bbbbbbbbbbbbbbbb"
            record["source_certainty_workflow_id"] = "certainty_cccccccccccccccc"
            record["source_certainty_id"] = "certainty_result_dddddddddddddddd"
            ClaimLedgerStore(workspace / "runs").append(
                task_id=task_id,
                entry=record,
            )
            with self.assertRaisesRegex(
                ResearchReportAssemblyError,
                "latest ClaimLedger",
            ):
                workflow.submit_proposal(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    proposal=_proposal(prepared),
                )

    def test_reviewer_must_be_independent_and_revision_exact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "research-report-review"
            workflow, prepared, _ = self._prepared(workspace, task_id)
            proposal = _proposal(prepared)
            workflow.submit_proposal(
                task_id=task_id,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            invalid_review = _review(prepared)
            invalid_review["reviewer_id"] = proposal["proposer_id"]
            with self.assertRaisesRegex(
                ResearchReportAssemblyError,
                "nonindependent",
            ):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=invalid_review,
                )
            invalid_replacement = deepcopy(proposal)
            invalid_replacement["research_report"]["report_blocks"][0][
                "statement"
            ] += " Stronger."
            with self.assertRaises(ResearchReportAssemblyError):
                workflow.finalize_review(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    scientific_review=_review(
                        prepared,
                        action="REVISE",
                        replacement=invalid_replacement,
                    ),
                )
            replacement = deepcopy(proposal)
            replacement["proposer_id"] = "replacement-assembler"
            replacement["rationale"] = "Retain the exact deterministic report."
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
            self.assertEqual(
                result["research_report_manifest"]["final_proposal"],
                replacement,
            )

    def test_researcher_revision_and_block_paths_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            workflow, prepared, _ = self._prepared(
                workspace,
                "research-report-researcher-revise",
            )
            proposal = _proposal(prepared)
            workflow.submit_proposal(
                task_id="research-report-researcher-revise",
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )
            workflow.finalize_review(
                task_id="research-report-researcher-revise",
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared),
            )
            replacement = deepcopy(proposal)
            replacement["proposer_id"] = "researcher-replacement"
            result = workflow.confirm_researcher_decision(
                task_id="research-report-researcher-revise",
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(
                    prepared,
                    action="REVISE",
                    replacement=replacement,
                ),
            )
            self.assertEqual(result["status"], "EVIDENCE_REPORT_APPROVED")
            self.assertEqual(
                result["research_report_manifest"]["researcher_action"],
                "REVISE",
            )
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            workflow, prepared, _ = self._prepared(
                workspace,
                "research-report-blocked",
            )
            workflow.submit_proposal(
                task_id="research-report-blocked",
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )
            workflow.finalize_review(
                task_id="research-report-blocked",
                workflow_id=str(prepared["workflow_id"]),
                scientific_review=_review(prepared),
            )
            result = workflow.confirm_researcher_decision(
                task_id="research-report-blocked",
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(prepared, action="BLOCK"),
            )
            manifest = result["research_report_manifest"]
            self.assertEqual(result["status"], "BLOCKED")
            self.assertIsNone(manifest["research_report"])
            self.assertIsNone(manifest["report_markdown_artifact"])
            self.assertFalse(manifest["can_release_to_researcher"])

    def test_terminal_source_deletion_fails_integrity_check(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            task_id = "research-report-source-delete"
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
                researcher_decision=_decision(prepared),
            )
            manifest = result["research_report_manifest"]
            source_path = (
                workspace
                / "runs"
                / manifest["source_artifacts"][1]["relative_path"]
            )
            shutil.rmtree(source_path.parent)
            with self.assertRaisesRegex(
                EvidenceArtifactIntegrityError,
                "missing",
            ):
                ResearchReportAssemblyStore(workspace / "runs").load_manifest(
                    task_id=task_id,
                    workflow_id=str(prepared["workflow_id"]),
                    assembly_id=str(manifest["assembly_id"]),
                )


if __name__ == "__main__":
    unittest.main()
