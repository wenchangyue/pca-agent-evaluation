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
from pca_research_agent.inference.admission import CrossSourceInferenceAdmissionWorkflow
from pca_research_agent.reporting.inference_hypothesis_consumption import (
    InferenceHypothesisReportConsumptionError,
    InferenceHypothesisReportConsumptionStore,
    InferenceHypothesisReportConsumptionWorkflow,
)
from pca_research_agent.reporting.inference_hypothesis_contracts import (
    InferenceHypothesisReportContractError,
    InferenceHypothesisReportContractRegistry,
    validate_inference_hypothesis_report_contract_snapshot,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_cross_source_inference_admission import (
    SOURCE_TASK,
    _approved_combined_report,
)
from tests.unit.test_cross_source_inference_admission import _decision as _e2k_decision
from tests.unit.test_cross_source_inference_admission import _proposal as _e2k_proposal
from tests.unit.test_cross_source_inference_admission import _review as _e2k_review

_CONFIRMATIONS = (
    "confirmed_pair_identity_and_object_separation",
    "confirmed_exact_statements_and_shared_scope",
    "confirmed_source_statements_and_conflict_context",
    "confirmed_conflict_assessment",
    "confirmed_limitations_and_boundaries",
    "confirmed_falsification_and_uncertainty",
    "confirmed_testable_prediction_and_validation_plan",
    "confirmed_ledger_and_e2k_provenance",
    "confirmed_report_placement",
    "confirmed_association_only_untested_and_no_downstream_claim",
)


def _approved_e2k(workspace: Path) -> tuple[Path, dict[str, Any]]:
    root, source_manifest = _approved_combined_report(workspace)
    workflow = CrossSourceInferenceAdmissionWorkflow(root)
    prepared = workflow.prepare(
        task_id=SOURCE_TASK,
        source_report_workflow_id=str(source_manifest["workflow_id"]),
        source_report_assembly_id=str(source_manifest["assembly_id"]),
    )
    workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        proposal=_e2k_proposal(prepared),
    )
    workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_e2k_review(prepared),
    )
    terminal = workflow.confirm_researcher_decision(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_e2k_decision(prepared),
    )
    return root, terminal["cross_source_inference_admission_manifest"]


def _prepared(
    root: Path,
    source_manifest: dict[str, Any],
) -> tuple[InferenceHypothesisReportConsumptionWorkflow, dict[str, Any]]:
    workflow = InferenceHypothesisReportConsumptionWorkflow(root)
    prepared = workflow.prepare(
        task_id=SOURCE_TASK,
        pair_id=str(source_manifest["pair_id"]),
    )
    return workflow, prepared


def _proposal(prepared: dict[str, Any]) -> dict[str, Any]:
    packet = prepared["inference_hypothesis_report_packet"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "pair_id": packet["source_pair"]["pair_id"],
        "proposer_id": "inference-hypothesis-block-proposer",
        "model_provenance": {"provider": "test", "model": "deterministic-fixture"},
        "report_block": copy.deepcopy(packet["expected_report_block"]),
        "pair_or_object_changed": False,
        "source_statement_rewritten": False,
        "scope_or_conflict_changed": False,
        "source_content_omitted": False,
        "limitations_boundaries_or_falsification_omitted": False,
        "hypothesis_validation_changed": False,
        "causal_conclusion_claimed": False,
        "clinical_claimed": False,
        "abstract_or_conclusion_claimed": False,
        "whole_report_or_task_completion_claimed": False,
        "classification_confidence": 0.99,
    }


def _review(
    prepared: dict[str, Any],
    *,
    action: str = "AGREE",
    replacement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dimensions = prepared["inference_hypothesis_report_packet"]["contract_snapshot"]["contract"][
        "review_dimensions"
    ]
    judgement = "PASS" if action == "AGREE" else ("BLOCK" if action == "BLOCK" else "CONCERN")
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "pair_id": prepared["inference_hypothesis_report_packet"]["source_pair"]["pair_id"],
        "reviewer_id": "independent-inference-hypothesis-block-reviewer",
        "independent_review": True,
        "model_provenance": {"provider": "test", "model": "review-fixture"},
        "action": action,
        "dimension_reviews": [
            {"dimension": item, "judgement": judgement, "rationale": "Fixture review."}
            for item in dimensions
        ],
        "replacement_proposal": replacement,
        "rationale": "Fixture independent review.",
        "classification_confidence": 0.99,
    }


def _decision(prepared: dict[str, Any], *, action: str = "APPROVE") -> dict[str, Any]:
    statements = {
        "APPROVE": "I_CONFIRM_THIS_INFERENCE_HYPOTHESIS_REPORT_BLOCK",
        "REVISE": "I_REQUEST_INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVISION",
        "BLOCK": "I_BLOCK_THIS_INFERENCE_HYPOTHESIS_REPORT_BLOCK",
    }
    positive = action != "BLOCK"
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "pair_id": prepared["inference_hypothesis_report_packet"]["source_pair"]["pair_id"],
        "researcher_id": "researcher-fixture",
        "action": action,
        "confirmation_statement": statements[action],
        **{field: positive for field in _CONFIRMATIONS},
        "replacement_proposal": None,
        "rationale": "Fixture researcher decision.",
        "decided_at_utc": datetime.now(UTC).isoformat(),
    }


def _advance_ledger(root: Path) -> None:
    latest = ClaimLedgerStore(root).latest(task_id=SOURCE_TASK)
    assert latest is not None
    source = copy.deepcopy(
        next(
            item
            for item in latest[0]["entries"]
            if item["claim_record_type"] in {"SOURCE_EVIDENCE", "UNANSWERED"}
        )
    )
    source.update(
        {
            "record_id": "claim_record_2222222222222222",
            "claim_id": "claim_2222222222222222",
            "source_certainty_workflow_id": "certainty_2222222222222222",
            "source_certainty_id": "certainty_result_2222222222222222",
            "admitted_at_utc": datetime.now(UTC).isoformat(),
        }
    )
    ClaimLedgerStore(root).append(task_id=SOURCE_TASK, entry=source)


class InferenceHypothesisReportConsumptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._source_directory = TemporaryDirectory()
        cls._source_root, cls._source_manifest = _approved_e2k(Path(cls._source_directory.name))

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

    def test_contract_snapshot_is_stable(self) -> None:
        registry = InferenceHypothesisReportContractRegistry()
        contract = registry.contract()
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_inference_hypothesis_report_contract_snapshot(snapshot),
            contract.payload,
        )
        self.assertEqual(contract.payload["allowed_record_types"], ["INFERENCE", "HYPOTHESIS"])

    def test_old_ledger_entries_without_pair_id_do_not_break_pair_selection(self) -> None:
        latest = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert latest is not None
        self.assertTrue(any("pair_id" not in item for item in latest[0]["entries"]))
        _, prepared = _prepared(self.root, self.source_manifest)
        self.assertEqual(
            prepared["inference_hypothesis_report_packet"]["source_pair"]["pair_id"],
            self.source_manifest["pair_id"],
        )

    def test_duplicate_matching_e2k_manifest_is_rejected(self) -> None:
        _, prepared = _prepared(self.root, self.source_manifest)
        reference = prepared["inference_hypothesis_report_packet"]["source_admission_manifest"]
        source_path = self.root / reference["relative_path"]
        duplicate_path = (
            self.root
            / SOURCE_TASK
            / "workflows"
            / "cross_source_inference_admission_ffffffffffffffff"
            / "final"
            / "cross_source_inference_admission_result_ffffffffffffffff"
            / "cross_source_inference_admission_manifest.json"
        )
        duplicate_path.parent.mkdir(parents=True)
        shutil.copy2(source_path, duplicate_path)
        with self.assertRaisesRegex(
            InferenceHypothesisReportConsumptionError,
            "lacks one unique verified E2k admission",
        ):
            InferenceHypothesisReportConsumptionWorkflow(self.root).prepare(
                task_id=SOURCE_TASK,
                pair_id=str(self.source_manifest["pair_id"]),
            )

    def test_contract_snapshot_drift_after_prepare_is_rejected(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        packet_path = workflow._store.stage_path(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            artifact_type="inference_hypothesis_report_packet",
        )
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        packet["contract_snapshot"]["contract"]["method_boundary"] += " tampered"
        packet_path.write_text(json.dumps(packet), encoding="utf-8")
        with self.assertRaises(InferenceHypothesisReportContractError):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )

    def test_partial_disclosures_are_rejected(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        proposal = _proposal(prepared)
        proposal["report_block"]["disclosures"]["required"].pop()
        with self.assertRaisesRegex(
            InferenceHypothesisReportConsumptionError,
            "rewrites, promotes, changes, or omits",
        ):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )

    def test_artifact_path_traversal_is_rejected(self) -> None:
        store = InferenceHypothesisReportConsumptionStore(self.root)
        with self.assertRaisesRegex(EvidenceArtifactIntegrityError, "escapes run root"):
            store.resolve("../outside.json")

    def test_complete_chain_creates_exact_pair_block_without_ledger_write(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        before = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert before is not None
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
        repeated = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=decision,
        )
        self.assertEqual(terminal, repeated)
        self.assertEqual(terminal["status"], "READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY")
        manifest = terminal["inference_hypothesis_report_consumption_manifest"]
        block = manifest["inference_hypothesis_report_block"]
        assert isinstance(block, dict)
        packet = prepared["inference_hypothesis_report_packet"]
        self.assertEqual(block["inference_record"], packet["source_pair"]["inference_record"])
        self.assertEqual(block["hypothesis_record"], packet["source_pair"]["hypothesis_record"])
        self.assertEqual(block["hypothesis_record"]["hypothesis_status"], "UNTESTED")
        self.assertFalse(block["integrated_report_assembly_authorized"])
        self.assertTrue(manifest["can_proceed_to_integrated_research_report_assembly"])
        self.assertFalse(manifest["whole_report_generated"])
        after = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        self.assertEqual(after, before)
        events = RunEventStore(self.root).events(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
        )
        self.assertEqual(len(events), 6)
        self.assertEqual(events[-1].stage, RunStage.APPROVED)

    def test_changed_pair_block_is_rejected(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        proposal = _proposal(prepared)
        proposal["report_block"]["inference_record"]["statement"] += " altered"
        with self.assertRaisesRegex(
            InferenceHypothesisReportConsumptionError,
            "rewrites, promotes, changes, or omits",
        ):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=proposal,
            )

    def test_reviewer_block_cannot_be_overridden_and_creates_no_block(self) -> None:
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
        with self.assertRaisesRegex(
            InferenceHypothesisReportConsumptionError,
            "cannot be overridden",
        ):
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
        manifest = blocked["inference_hypothesis_report_consumption_manifest"]
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertIsNone(manifest["inference_hypothesis_report_block"])

    def test_reviewer_revision_cannot_be_directly_approved(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        proposal = _proposal(prepared)
        workflow.submit_proposal(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            proposal=proposal,
        )
        workflow.finalize_review(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            scientific_review=_review(prepared, action="REVISE", replacement=proposal),
        )
        with self.assertRaisesRegex(
            InferenceHypothesisReportConsumptionError,
            "must revise or block",
        ):
            workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=_decision(prepared),
            )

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
        terminal = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=_decision(prepared),
        )
        _advance_ledger(self.root)
        loaded = InferenceHypothesisReportConsumptionStore(self.root).load_manifest(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            consumption_id=str(
                terminal["inference_hypothesis_report_consumption_manifest"]["consumption_id"]
            ),
        )
        self.assertEqual(
            loaded,
            terminal["inference_hypothesis_report_consumption_manifest"],
        )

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

    def test_tampered_e2k_manifest_is_rejected(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        reference = prepared["inference_hypothesis_report_packet"]["source_admission_manifest"]
        path = self.root / reference["relative_path"]
        raw = json.loads(path.read_text())
        raw["researcher_id"] = "tampered-researcher"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(EvidenceArtifactIntegrityError):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )
