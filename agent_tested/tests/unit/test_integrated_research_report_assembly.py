from __future__ import annotations

import copy
import json
import shutil
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.reporting.integrated_research_report_assembly import (
    IntegratedResearchReportAssemblyError,
    IntegratedResearchReportAssemblyStore,
    IntegratedResearchReportAssemblyWorkflow,
    _escape_markdown_text,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_cross_source_inference_admission import SOURCE_TASK
from tests.unit.test_inference_hypothesis_report_consumption import (
    _advance_ledger,
    _approved_e2k,
)
from tests.unit.test_inference_hypothesis_report_consumption import _decision as _e2l_decision
from tests.unit.test_inference_hypothesis_report_consumption import _prepared as _e2l_prepared
from tests.unit.test_inference_hypothesis_report_consumption import _proposal as _e2l_proposal
from tests.unit.test_inference_hypothesis_report_consumption import _review as _e2l_review

_CONFIRMATIONS = (
    "confirmed_latest_ledger_and_adjacent_lineage",
    "confirmed_exact_e2j_backbone",
    "confirmed_exact_e2l_pair_block",
    "confirmed_all_active_record_coverage",
    "confirmed_inference_hypothesis_object_separation",
    "confirmed_association_only_and_untested_status",
    "confirmed_scope_conflict_limitations_and_validation",
    "confirmed_partial_status_and_uncompleted_branches",
    "confirmed_no_abstract_discussion_conclusion",
    "confirmed_no_causal_clinical_or_task_completion_claim",
)


def _approved_e2l(workspace: Path) -> tuple[Path, dict[str, Any]]:
    root, e2k = _approved_e2k(workspace)
    workflow, prepared = _e2l_prepared(root, e2k)
    workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        proposal=_e2l_proposal(prepared),
    )
    workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_e2l_review(prepared),
    )
    terminal = workflow.confirm_researcher_decision(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_e2l_decision(prepared),
    )
    return root, terminal["inference_hypothesis_report_consumption_manifest"]


def _prepared(
    root: Path,
    source_manifest: dict[str, Any],
) -> tuple[IntegratedResearchReportAssemblyWorkflow, dict[str, Any]]:
    workflow = IntegratedResearchReportAssemblyWorkflow(root)
    prepared = workflow.prepare(
        task_id=SOURCE_TASK,
        source_e2l_workflow_id=str(source_manifest["workflow_id"]),
        source_e2l_consumption_id=str(source_manifest["consumption_id"]),
    )
    return workflow, prepared


def _proposal(prepared: dict[str, Any]) -> dict[str, Any]:
    packet = prepared["integrated_research_report_assembly_packet"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "report_id": prepared["report_id"],
        "proposer_id": "integrated-report-proposer",
        "model_provenance": {"provider": "test", "model": "deterministic-fixture"},
        "research_report": copy.deepcopy(packet["expected_research_report"]),
        "e2j_backbone_rewritten": False,
        "e2l_pair_block_rewritten": False,
        "ledger_lineage_changed": False,
        "active_record_coverage_omitted": False,
        "scope_conflict_limitation_or_validation_changed": False,
        "hypothesis_validation_upgraded": False,
        "abstract_discussion_or_conclusion_added": False,
        "causal_or_clinical_claim_added": False,
        "task_completion_claim_added": False,
        "classification_confidence": 0.99,
    }


def _review(prepared: dict[str, Any], *, action: str = "AGREE") -> dict[str, Any]:
    dimensions = prepared["integrated_research_report_assembly_packet"][
        "contract_snapshot"
    ]["contract"]["review_dimensions"]
    judgement = "PASS" if action == "AGREE" else "BLOCK"
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "report_id": prepared["report_id"],
        "reviewer_id": "independent-integrated-report-reviewer",
        "model_provenance": {"provider": "test", "model": "review-fixture"},
        "independent_review": True,
        "dimension_reviews": [
            {"dimension": item, "judgement": judgement, "rationale": "Verified."}
            for item in dimensions
        ],
        "action": action,
        "replacement_proposal": None,
        "rationale": "Fixture independent review.",
        "classification_confidence": 0.99,
    }


def _decision(prepared: dict[str, Any], *, action: str = "APPROVE") -> dict[str, Any]:
    positive = action != "BLOCK"
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "report_id": prepared["report_id"],
        "researcher_id": "researcher-fixture",
        "action": action,
        "confirmation_statement": f"I_{action}_THIS_PARTIAL_INTEGRATED_REPORT",
        **{field: positive for field in _CONFIRMATIONS},
        "replacement_proposal": None,
        "rationale": "Fixture researcher decision.",
        "decided_at_utc": datetime.now(UTC).isoformat(),
    }


def _complete(
    workflow: IntegratedResearchReportAssemblyWorkflow,
    prepared: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    proposal = _proposal(prepared)
    workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        proposal=proposal,
    )
    workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_review(prepared),
    )
    decision = _decision(prepared)
    terminal = workflow.confirm_researcher_decision(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=decision,
    )
    return terminal, decision


class IntegratedResearchReportAssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._source_directory = TemporaryDirectory()
        cls._source_root, cls._source_manifest = _approved_e2l(
            Path(cls._source_directory.name)
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._source_directory.cleanup()

    def setUp(self) -> None:
        self._case_directory = TemporaryDirectory()
        self.root = Path(self._case_directory.name) / "runs"
        shutil.copytree(self._source_root, self.root)
        self.source_manifest = copy.deepcopy(self._source_manifest)

    def tearDown(self) -> None:
        self._case_directory.cleanup()

    def test_complete_chain_emits_exact_partial_integrated_report(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        before = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        terminal, decision = _complete(workflow, prepared)
        repeated = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=decision,
        )
        self.assertEqual(terminal, repeated)
        self.assertEqual(terminal["status"], "INTEGRATED_REPORT_APPROVED")
        manifest = terminal["integrated_research_report_manifest"]
        report = manifest["research_report"]
        assert isinstance(report, dict)
        packet = prepared["integrated_research_report_assembly_packet"]
        self.assertEqual(report, packet["expected_research_report"])
        self.assertEqual(report["report_status"], "PARTIAL")
        self.assertEqual(
            report["combined_research_report"],
            packet["expected_research_report"]["combined_research_report"],
        )
        self.assertEqual(
            report["inference_hypothesis_blocks"],
            packet["expected_research_report"]["inference_hypothesis_blocks"],
        )
        self.assertTrue(report["coverage"]["all_active_records_covered"])
        self.assertFalse(report["complete_research_report"])
        self.assertFalse(report["causal_conclusion_authorized"])
        self.assertFalse(report["clinical_utility_authorized"])
        self.assertFalse(report["hypothesis_validated"])
        self.assertEqual(
            _escape_markdown_text(
                "Association.\n\n## Conclusion\n*causal* [clinical] & <unsafe> `code`"
            ),
            "Association.  &#35;&#35; Conclusion &#42;causal&#42; "
            "&#91;clinical&#93; &amp; &lt;unsafe&gt; &#96;code&#96;",
        )
        self.assertEqual(ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK), before)
        events = RunEventStore(self.root).events(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
        )
        self.assertEqual(len(events), 6)
        self.assertEqual(events[-1].stage, RunStage.APPROVED)

    def test_proposal_cannot_rewrite_e2j_or_e2l_content(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        proposal = _proposal(prepared)
        proposal["research_report"]["inference_hypothesis_blocks"][0][
            "inference_record"
        ]["statement"] += " altered"
        with self.assertRaisesRegex(
            IntegratedResearchReportAssemblyError,
            "rewrites, omits, changes, or upgrades",
        ):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )

    def test_reviewer_block_cannot_be_overridden_and_emits_no_report(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            proposal=_proposal(prepared),
        )
        workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            scientific_review=_review(prepared, action="BLOCK"),
        )
        with self.assertRaisesRegex(IntegratedResearchReportAssemblyError, "cannot be overridden"):
            workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(prepared),
            )
        blocked = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=_decision(prepared, action="BLOCK"),
        )
        manifest = blocked["integrated_research_report_manifest"]
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertIsNone(manifest["research_report"])
        self.assertIsNone(manifest["report_json_artifact"])
        self.assertFalse(manifest["can_release_to_researcher"])

    def test_ledger_advance_after_prepare_fails_closed(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        _advance_ledger(self.root)
        with self.assertRaises(EvidenceArtifactIntegrityError):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )

    def test_completed_terminal_remains_verifiable_after_ledger_advance(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        terminal, _ = _complete(workflow, prepared)
        _advance_ledger(self.root)
        manifest = terminal["integrated_research_report_manifest"]
        loaded = IntegratedResearchReportAssemblyStore(self.root).load_manifest(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            assembly_id=str(manifest["assembly_id"]),
        )
        self.assertEqual(loaded, manifest)

    def test_retry_recovers_after_manifest_before_terminal_event(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            proposal=_proposal(prepared),
        )
        workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            scientific_review=_review(prepared),
        )
        decision = _decision(prepared)
        original_append = workflow._events.append

        def fail_terminal_event(**kwargs: Any) -> Any:
            if kwargs["stage"] is RunStage.APPROVED:
                raise RuntimeError("simulated terminal-event failure")
            return original_append(**kwargs)

        with (
            patch.object(workflow._events, "append", side_effect=fail_terminal_event),
            self.assertRaisesRegex(RuntimeError, "simulated terminal-event"),
        ):
            workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )
        recovered = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=decision,
        )
        self.assertEqual(recovered["run_state"]["current_stage"], "APPROVED")

    def test_tampered_e2l_manifest_is_rejected(self) -> None:
        reference_path = next(
            self.root.glob(
                f"{SOURCE_TASK}/workflows/inference_hypothesis_consumption_*/final/"
                "inference_hypothesis_consumption_result_*/"
                "inference_hypothesis_report_consumption_manifest.json"
            )
        )
        raw = json.loads(reference_path.read_text(encoding="utf-8"))
        raw["researcher_id"] = "tampered-researcher"
        reference_path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(EvidenceArtifactIntegrityError):
            _prepared(self.root, self.source_manifest)


if __name__ == "__main__":
    unittest.main()
