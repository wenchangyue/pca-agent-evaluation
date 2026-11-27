from __future__ import annotations

import copy
import json
import shutil
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.reporting.analysis_result_consumption import (
    AnalysisResultReportConsumptionWorkflow,
)
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionWorkflow,
)
from pca_research_agent.reporting.combined_research_report_assembly import (
    CombinedResearchReportAssemblyError,
    CombinedResearchReportAssemblyStore,
    CombinedResearchReportAssemblyWorkflow,
    _escape_markdown_text,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_analysis_result_report_consumption import (
    SOURCE_TASK,
    _admitted_source,
)
from tests.unit.test_analysis_result_report_consumption import (
    _decision as _analysis_decision,
)
from tests.unit.test_analysis_result_report_consumption import (
    _proposal as _analysis_proposal,
)
from tests.unit.test_analysis_result_report_consumption import (
    _review as _analysis_review,
)
from tests.unit.test_claim_ledger_report_consumption import _admitted_claim
from tests.unit.test_claim_ledger_report_consumption import (
    _decision as _evidence_decision,
)
from tests.unit.test_claim_ledger_report_consumption import (
    _proposal as _evidence_proposal,
)
from tests.unit.test_claim_ledger_report_consumption import (
    _review as _evidence_review,
)


def _approved_sources(
    workspace: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    root, analysis_record = _admitted_source(workspace)
    _, evidence_admission = _admitted_claim(workspace, SOURCE_TASK)
    evidence_record = evidence_admission["claim_record"]
    assert isinstance(evidence_record, dict)

    evidence_workflow = ClaimLedgerReportConsumptionWorkflow(root)
    evidence_prepared = evidence_workflow.prepare(
        task_id=SOURCE_TASK,
        record_id=str(evidence_record["record_id"]),
    )
    evidence_workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=str(evidence_prepared["workflow_id"]),
        proposal=_evidence_proposal(evidence_prepared),
    )
    evidence_workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=str(evidence_prepared["workflow_id"]),
        scientific_review=_evidence_review(evidence_prepared),
    )
    evidence_terminal = evidence_workflow.confirm_researcher_decision(
        task_id=SOURCE_TASK,
        workflow_id=str(evidence_prepared["workflow_id"]),
        researcher_decision=_evidence_decision(evidence_prepared),
    )

    analysis_workflow = AnalysisResultReportConsumptionWorkflow(root)
    analysis_prepared = analysis_workflow.prepare(
        task_id=SOURCE_TASK,
        record_id=str(analysis_record["record_id"]),
    )
    analysis_workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=str(analysis_prepared["workflow_id"]),
        proposal=_analysis_proposal(analysis_prepared),
    )
    analysis_workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=str(analysis_prepared["workflow_id"]),
        scientific_review=_analysis_review(analysis_prepared),
    )
    analysis_terminal = analysis_workflow.confirm_researcher_decision(
        task_id=SOURCE_TASK,
        workflow_id=str(analysis_prepared["workflow_id"]),
        researcher_decision=_analysis_decision(analysis_prepared),
    )
    return (
        root,
        evidence_terminal["claim_ledger_report_consumption_manifest"],
        analysis_terminal["analysis_result_report_consumption_manifest"],
    )


def _prepared_from_sources(
    root: Path,
    evidence: dict[str, Any],
    analysis: dict[str, Any],
) -> tuple[
    CombinedResearchReportAssemblyWorkflow,
    dict[str, Any],
]:
    workflow = CombinedResearchReportAssemblyWorkflow(root)
    prepared = workflow.prepare(
        task_id=SOURCE_TASK,
        evidence_consumption_ids=[str(evidence["consumption_id"])],
        analysis_consumption_ids=[str(analysis["consumption_id"])],
    )
    return workflow, prepared


def _proposal(prepared: dict[str, Any]) -> dict[str, Any]:
    packet = prepared["combined_research_report_assembly_packet"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "report_id": prepared["report_id"],
        "proposer_id": "combined-report-proposer",
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "research_report": copy.deepcopy(packet["expected_research_report"]),
        "source_blocks_rewritten": False,
        "source_scope_broadened": False,
        "certainty_regraded": False,
        "analysis_result_or_role_changed": False,
        "sample_event_or_group_counts_changed": False,
        "citations_or_limitations_omitted": False,
        "qc_figure_source_data_or_method_omitted": False,
        "uncompleted_branches_omitted": False,
        "cross_source_narrative_added": False,
        "inference_or_hypothesis_added": False,
        "abstract_or_conclusion_added": False,
        "causal_or_clinical_claim_added": False,
        "task_completion_claim_added": False,
        "rationale": "Preserve both approved source block types exactly.",
        "assembly_confidence": 0.99,
    }


def _review(
    prepared: dict[str, Any],
    *,
    action: str = "AGREE",
    replacement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    packet = prepared["combined_research_report_assembly_packet"]
    judgement = "PASS" if action == "AGREE" else ("BLOCK" if action == "BLOCK" else "CONCERN")
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "report_id": prepared["report_id"],
        "reviewer_id": "combined-report-reviewer",
        "model_provenance": {
            "provider": "Anthropic",
            "model": "claude-haiku",
            "mode": "LOCAL_CLI",
            "reasoning_effort": "low",
        },
        "independent_review": True,
        "dimension_reviews": [
            {
                "dimension": dimension,
                "judgement": judgement,
                "rationale": "Checked against both bound source manifests.",
            }
            for dimension in packet["contract_snapshot"]["contract"]["review_dimensions"]
        ],
        "action": action,
        "replacement_proposal": replacement,
        "summary": "Independent combined report review.",
        "reviewed_at_utc": datetime.now(UTC).isoformat(),
    }


def _decision(
    prepared: dict[str, Any],
    *,
    action: str = "APPROVE",
    replacement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    confirmed = action in {"APPROVE", "REVISE"}
    statements = {
        "APPROVE": ("I_APPROVE_THIS_PARTIAL_EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT"),
        "REVISE": "I_REQUEST_COMBINED_RESEARCH_REPORT_REVISION",
        "BLOCK": "I_BLOCK_THIS_COMBINED_RESEARCH_REPORT",
    }
    fields = (
        "confirmed_complete_latest_ledger_block_sets",
        "confirmed_evidence_blocks_exact",
        "confirmed_analysis_blocks_exact",
        "confirmed_citations_numbers_roles_and_provenance",
        "confirmed_qc_figures_methods_limitations_and_boundaries",
        "confirmed_partial_scope_and_uncompleted_branches",
        "confirmed_no_cross_source_inference",
        "confirmed_no_causal_clinical_or_task_completion_claim",
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "report_id": prepared["report_id"],
        "researcher_id": "combined-report-researcher",
        "action": action,
        **{field: confirmed for field in fields},
        "confirmation_statement": statements[action],
        "replacement_proposal": replacement,
        "rationale": "Researcher checked the partial combined report.",
        "decided_at_utc": datetime.now(UTC).isoformat(),
    }


class CombinedResearchReportAssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._source_directory = TemporaryDirectory()
        cls._source_root, cls._source_evidence, cls._source_analysis = _approved_sources(
            Path(cls._source_directory.name)
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._source_directory.cleanup()

    def setUp(self) -> None:
        self._case_directory = TemporaryDirectory()
        self.root = Path(self._case_directory.name) / "runs"
        shutil.copytree(self._source_root, self.root)
        self.evidence = copy.deepcopy(self._source_evidence)
        self.analysis = copy.deepcopy(self._source_analysis)

    def tearDown(self) -> None:
        self._case_directory.cleanup()

    def _prepared_case(
        self,
    ) -> tuple[CombinedResearchReportAssemblyWorkflow, dict[str, Any]]:
        return _prepared_from_sources(self.root, self.evidence, self.analysis)

    def test_complete_chain_emits_exact_partial_combined_report(self) -> None:
        with TemporaryDirectory() as _directory:
            workflow, prepared = self._prepared_case()
            evidence = self.evidence
            analysis = self.analysis
            repeated = workflow.prepare(
                task_id=SOURCE_TASK,
                evidence_consumption_ids=[str(evidence["consumption_id"])],
                analysis_consumption_ids=[str(analysis["consumption_id"])],
            )
            self.assertEqual(
                repeated["combined_research_report_assembly_packet"],
                prepared["combined_research_report_assembly_packet"],
            )
            checked = workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                proposal=_proposal(prepared),
            )
            self.assertEqual(
                checked["combined_research_report_draft_check"]["status"],
                "PASS",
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
            self.assertEqual(
                terminal,
                workflow.confirm_researcher_decision(
                    task_id=SOURCE_TASK,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=decision,
                ),
            )
            self.assertEqual(terminal["status"], "COMBINED_REPORT_APPROVED")
            manifest = terminal["combined_research_report_manifest"]
            report = manifest["research_report"]
            self.assertEqual(report["report_status"], "PARTIAL")
            self.assertEqual(report["input_evidence_block_count"], 1)
            self.assertEqual(report["input_analysis_block_count"], 1)
            self.assertEqual(
                report["report_blocks"],
                [
                    evidence["report_evidence_block"],
                    analysis["analysis_result_report_block"],
                ],
            )
            self.assertEqual(
                report["section_order"],
                [
                    "REPORT_SCOPE",
                    "EVIDENCE_SYNTHESIS",
                    "EVIDENCE_GAPS_AND_LIMITATIONS",
                    "ANALYSIS_RESULTS",
                    "UNCOMPLETED_BRANCHES",
                    "PROVENANCE",
                ],
            )
            self.assertEqual(len(report["uncompleted_branches"]), 5)
            self.assertTrue(report["analysis_result_trace_index"])
            self.assertFalse(report["task_completion_asserted"])
            self.assertFalse(report["complete_research_report"])
            markdown = (
                self.root / manifest["report_markdown_artifact"]["relative_path"]
            ).read_text(encoding="utf-8")
            self.assertIn(evidence["report_evidence_block"]["statement"], markdown)
            self.assertIn(
                _escape_markdown_text(analysis["analysis_result_report_block"]["statement"]),
                markdown,
            )
            self.assertNotIn("## Conclusion", markdown)
            events = RunEventStore(self.root).events(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
            )
            self.assertEqual(
                [event.stage for event in events],
                [
                    RunStage.COMBINED_REPORT_ASSEMBLY_SOURCES_VERIFIED,
                    RunStage.COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED,
                    RunStage.COMBINED_RESEARCH_REPORT_DRAFT_CHECKED,
                    RunStage.COMBINED_RESEARCH_REPORT_REVIEWED,
                    RunStage.RESEARCHER_COMBINED_RESEARCH_REPORT_DECIDED,
                    RunStage.APPROVED,
                ],
            )
            CombinedResearchReportAssemblyStore(self.root).load_manifest(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                assembly_id=terminal["assembly_id"],
            )

    def test_proposal_rejects_source_result_or_provenance_change(self) -> None:
        with TemporaryDirectory() as _directory:
            workflow, prepared = self._prepared_case()
            mutations = (
                (
                    "evidence_statement",
                    lambda report: report["report_blocks"][0].update({"statement": "rewritten"}),
                ),
                (
                    "primary_estimate",
                    lambda report: report["report_blocks"][1]["primary_result"].update(
                        {"estimate": 1.0}
                    ),
                ),
                (
                    "sample_count",
                    lambda report: report["report_blocks"][1]["cohort"].update({"n_total": 1}),
                ),
                (
                    "trace",
                    lambda report: report["analysis_result_trace_index"].clear(),
                ),
                (
                    "provenance",
                    lambda report: report["content_units"][0]["source_artifacts"].append(
                        {"tampered": True}
                    ),
                ),
            )
            for name, mutation in mutations:
                with self.subTest(name=name):
                    proposal = _proposal(prepared)
                    mutation(proposal["research_report"])
                    with self.assertRaisesRegex(
                        CombinedResearchReportAssemblyError,
                        "rewrites|schema validation",
                    ):
                        workflow.submit_proposal(
                            task_id=SOURCE_TASK,
                            workflow_id=prepared["workflow_id"],
                            proposal=proposal,
                        )

    def test_reviewer_block_cannot_be_overridden(self) -> None:
        with TemporaryDirectory() as _directory:
            workflow, prepared = self._prepared_case()
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                proposal=_proposal(prepared),
            )
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=prepared["workflow_id"],
                scientific_review=_review(prepared, action="BLOCK"),
            )
            with self.assertRaisesRegex(
                CombinedResearchReportAssemblyError,
                "Reviewer BLOCK cannot be overridden",
            ):
                workflow.confirm_researcher_decision(
                    task_id=SOURCE_TASK,
                    workflow_id=prepared["workflow_id"],
                    researcher_decision=_decision(prepared),
                )

    def test_missing_current_source_and_later_ledger_advance_are_rejected(
        self,
    ) -> None:
        with TemporaryDirectory() as _directory:
            root = self.root
            evidence = self.evidence
            analysis = self.analysis
            workflow = CombinedResearchReportAssemblyWorkflow(root)
            with self.assertRaisesRegex(
                CombinedResearchReportAssemblyError,
                "unique valid E2i identities",
            ):
                workflow.prepare(
                    task_id=SOURCE_TASK,
                    evidence_consumption_ids=[str(evidence["consumption_id"])],
                    analysis_consumption_ids=[],
                )
            prepared = workflow.prepare(
                task_id=SOURCE_TASK,
                evidence_consumption_ids=[str(evidence["consumption_id"])],
                analysis_consumption_ids=[str(analysis["consumption_id"])],
            )
            latest = ClaimLedgerStore(root).latest(task_id=SOURCE_TASK)
            assert latest is not None
            entry = copy.deepcopy(latest[0]["entries"][0])
            entry.update(
                {
                    "record_id": "claim_record_1111111111111111",
                    "claim_id": "claim_1111111111111111",
                    "source_analysis_id": "analysis_1111111111111111",
                    "admitted_at_utc": datetime.now(UTC).isoformat(),
                }
            )
            ClaimLedgerStore(root).append(task_id=SOURCE_TASK, entry=entry)
            with self.assertRaises(
                (CombinedResearchReportAssemblyError, EvidenceArtifactIntegrityError)
            ):
                workflow.submit_proposal(
                    task_id=SOURCE_TASK,
                    workflow_id=prepared["workflow_id"],
                    proposal=_proposal(prepared),
                )

    def test_terminal_index_tampering_is_rejected(self) -> None:
        with TemporaryDirectory() as _directory:
            workflow, prepared = self._prepared_case()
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
            manifest = terminal["combined_research_report_manifest"]
            index_path = self.root / manifest["artifact_index_relative_path"]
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


if __name__ == "__main__":
    unittest.main()
