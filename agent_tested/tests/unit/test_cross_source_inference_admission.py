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
from pca_research_agent.inference.admission import (
    CrossSourceInferenceAdmissionError,
    CrossSourceInferenceAdmissionStore,
    CrossSourceInferenceAdmissionWorkflow,
)
from pca_research_agent.inference.contracts import (
    CrossSourceInferenceContractRegistry,
    validate_cross_source_inference_contract_snapshot,
)
from pca_research_agent.runtime.events import RunEventStore, RunStage
from tests.unit.test_combined_research_report_assembly import (
    SOURCE_TASK,
    _approved_sources,
    _prepared_from_sources,
)
from tests.unit.test_combined_research_report_assembly import (
    _decision as _combined_decision,
)
from tests.unit.test_combined_research_report_assembly import (
    _proposal as _combined_proposal,
)
from tests.unit.test_combined_research_report_assembly import (
    _review as _combined_review,
)


def _approved_combined_report(
    workspace: Path,
) -> tuple[Path, dict[str, Any]]:
    root, evidence, analysis = _approved_sources(workspace)
    workflow, prepared = _prepared_from_sources(root, evidence, analysis)
    workflow.submit_proposal(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        proposal=_combined_proposal(prepared),
    )
    workflow.finalize_review(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_combined_review(prepared),
    )
    terminal = workflow.confirm_researcher_decision(
        task_id=SOURCE_TASK,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_combined_decision(prepared),
    )
    return root, terminal["combined_research_report_manifest"]


def _prepared(
    root: Path,
    source_manifest: dict[str, Any],
) -> tuple[CrossSourceInferenceAdmissionWorkflow, dict[str, Any]]:
    workflow = CrossSourceInferenceAdmissionWorkflow(root)
    prepared = workflow.prepare(
        task_id=SOURCE_TASK,
        source_report_workflow_id=str(source_manifest["workflow_id"]),
        source_report_assembly_id=str(source_manifest["assembly_id"]),
    )
    return workflow, prepared


def _proposal(prepared: dict[str, Any]) -> dict[str, Any]:
    packet = prepared["cross_source_inference_admission_packet"]
    statements = packet["eligible_statement_content_units"]
    selected = [
        next(unit for unit in statements if unit["source_kind"] == "EVIDENCE"),
        next(unit for unit in statements if unit["source_kind"] == "ANALYSIS"),
    ]
    selected_ids = [unit["content_unit_id"] for unit in selected]
    selected_blocks = {unit["report_block_id"] for unit in selected}
    scope_ids = [
        unit["content_unit_id"]
        for unit in packet["eligible_scope_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    limitation_ids = [
        unit["content_unit_id"]
        for unit in packet["required_limitation_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    boundary_ids = [
        unit["content_unit_id"]
        for unit in packet["required_boundary_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    conflict = {
        "status": "UNRESOLVED",
        "rationale": (
            "The cohort analysis reports an association, while the selected "
            "literature synthesis classifies the evidence as insufficient."
        ),
        "supporting_content_unit_ids": [selected_ids[1]],
        "contradicting_content_unit_ids": [],
        "unresolved_content_unit_ids": [selected_ids[0]],
    }
    scope = {
        "disease_context": "Prostate cancer",
        "population_boundary": (
            "Only the populations and analysis units represented by the selected "
            "source scope content units"
        ),
        "scope_basis_content_unit_ids": scope_ids,
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "pair_id": prepared["pair_id"],
        "proposer_id": "cross-source-inference-proposer",
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "selected_statement_content_unit_ids": selected_ids,
        "selected_scope_content_unit_ids": scope_ids,
        "selected_limitation_content_unit_ids": limitation_ids,
        "selected_boundary_content_unit_ids": boundary_ids,
        "agent_derived_inference": {
            "object_type": "AGENT_DERIVED_INFERENCE",
            "statement": (
                "Within the bounded source contexts, the cohort analysis reports an "
                "association between the selected molecular features, while the "
                "literature evidence remains insufficient to assess reproducibility."
            ),
            "scope": scope,
            "scope_relation": "INTERSECTION_OR_NARROWER",
            "claim_strength": "ASSOCIATION_LEVEL",
            "conflict_assessment": conflict,
            "limitations": [
                "The two source types do not establish temporal or mechanistic direction."
            ],
            "falsification_conditions": [
                (
                    "The bounded association is absent or reverses in a prespecified "
                    "independent prostate-cancer cohort."
                )
            ],
            "uncertainty_statement": (
                "This synthesis is Agent-derived and remains limited by the source "
                "cohorts, methods, and recorded evidence certainty."
            ),
        },
        "testable_hypothesis": {
            "object_type": "TESTABLE_HYPOTHESIS",
            "statement": (
                "The selected molecular features will show the same bounded association "
                "in an independent prostate-cancer cohort."
            ),
            "scope": scope,
            "hypothesis_status": "UNTESTED",
            "derived_from_inference": True,
            "testable_prediction": (
                "A prespecified independent analysis will estimate an association in "
                "the same direction while retaining its confidence interval and sample count."
            ),
            "conflict_assessment": conflict,
            "limitations": [
                "Replication would support reproducibility but would not by itself establish mechanism."
            ],
            "falsification_conditions": [
                "The prespecified estimate is null or directionally opposite with adequate precision."
            ],
            "validation_plan": [
                {
                    "validation_type": "INDEPENDENT_COHORT",
                    "description": (
                        "Repeat the registered association analysis in a non-overlapping "
                        "prostate-cancer cohort."
                    ),
                    "success_criterion": (
                        "The estimate has the prespecified direction and all QC gates pass."
                    ),
                    "failure_criterion": (
                        "The estimate is null or opposite, or a required QC gate fails."
                    ),
                }
            ],
        },
        "source_statements_rewritten": False,
        "scope_broadened": False,
        "limitations_or_boundaries_omitted": False,
        "causal_upgrade_claimed": False,
        "clinical_claimed": False,
        "abstract_or_conclusion_claimed": False,
        "task_completion_claimed": False,
        "classification_confidence": 0.9,
    }


def _review(
    prepared: dict[str, Any],
    *,
    action: str = "AGREE",
    replacement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dimensions = prepared["cross_source_inference_admission_packet"]["contract_snapshot"][
        "contract"
    ]["review_dimensions"]
    judgement = "PASS" if action == "AGREE" else ("BLOCK" if action == "BLOCK" else "CONCERN")
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "pair_id": prepared["pair_id"],
        "reviewer_id": "independent-cross-source-reviewer",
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
                "rationale": "Checked against exact E2j content units and boundaries.",
            }
            for dimension in dimensions
        ],
        "action": action,
        "replacement_proposal": replacement,
        "summary": "Independent E2k scientific review.",
        "reviewed_at_utc": datetime.now(UTC).isoformat(),
    }


def _decision(
    prepared: dict[str, Any],
    *,
    action: str = "APPROVE",
    replacement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    confirmed = action in {"APPROVE", "REVISE"}
    statement = {
        "APPROVE": "I_APPROVE_THIS_CROSS_SOURCE_INFERENCE_AND_HYPOTHESIS_ADMISSION",
        "REVISE": "I_REQUEST_CROSS_SOURCE_INFERENCE_REVISION",
        "BLOCK": "I_BLOCK_THIS_CROSS_SOURCE_INFERENCE_ADMISSION",
    }[action]
    fields = (
        "confirmed_exact_source_statements",
        "confirmed_cross_source_support",
        "confirmed_scope_not_broadened",
        "confirmed_conflicts_visible",
        "confirmed_all_source_limitations_and_boundaries",
        "confirmed_inference_is_agent_derived",
        "confirmed_hypothesis_is_untested",
        "confirmed_falsification_and_validation_plan",
        "confirmed_no_causal_or_clinical_upgrade",
        "confirmed_no_abstract_conclusion_or_task_completion",
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": prepared["workflow_id"],
        "pair_id": prepared["pair_id"],
        "researcher_id": "cross-source-researcher",
        "action": action,
        **{field: confirmed for field in fields},
        "confirmation_statement": statement,
        "replacement_proposal": replacement,
        "rationale": "Researcher checked the source/inference/hypothesis separation.",
        "decided_at_utc": datetime.now(UTC).isoformat(),
    }


class CrossSourceInferenceAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._source_directory = TemporaryDirectory()
        cls._source_root, cls._source_manifest = _approved_combined_report(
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

    def test_contract_snapshot_and_registry_are_stable(self) -> None:
        registry = CrossSourceInferenceContractRegistry()
        contract = registry.contract()
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_cross_source_inference_contract_snapshot(snapshot),
            contract.payload,
        )
        self.assertEqual(contract.payload["admitted_record_types"], ["INFERENCE", "HYPOTHESIS"])

    def test_complete_chain_atomically_admits_distinct_objects(self) -> None:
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
        self.assertEqual(
            terminal,
            workflow.prepare(
                task_id=SOURCE_TASK,
                source_report_workflow_id=str(self.source_manifest["workflow_id"]),
                source_report_assembly_id=str(self.source_manifest["assembly_id"]),
            ),
        )
        self.assertEqual(
            terminal,
            workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            ),
        )
        self.assertEqual(terminal["status"], "INFERENCE_HYPOTHESIS_ADMITTED")
        manifest = terminal["cross_source_inference_admission_manifest"]
        inference = manifest["inference_record"]
        hypothesis = manifest["hypothesis_record"]
        assert isinstance(inference, dict) and isinstance(hypothesis, dict)
        self.assertEqual(inference["claim_record_type"], "INFERENCE")
        self.assertEqual(hypothesis["claim_record_type"], "HYPOTHESIS")
        self.assertEqual(hypothesis["hypothesis_status"], "UNTESTED")
        self.assertEqual(hypothesis["rationale_inference_record_id"], inference["record_id"])
        self.assertEqual(
            [unit["content_unit_id"] for unit in inference["source_statements"]],
            proposal["selected_statement_content_unit_ids"],
        )
        after = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert after is not None
        self.assertEqual(after[0]["version"], before[0]["version"] + 1)
        self.assertEqual(after[0]["entries"][-2:], [inference, hypothesis])
        self.assertEqual(
            [
                event.stage
                for event in RunEventStore(self.root).events(
                    task_id=SOURCE_TASK,
                    workflow_id=str(prepared["workflow_id"]),
                )
            ],
            [
                RunStage.CROSS_SOURCE_REPORT_VERIFIED,
                RunStage.CROSS_SOURCE_INFERENCE_PROPOSED,
                RunStage.CROSS_SOURCE_INFERENCE_CHECKED,
                RunStage.CROSS_SOURCE_INFERENCE_REVIEWED,
                RunStage.RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED,
                RunStage.APPROVED,
            ],
        )
        CrossSourceInferenceAdmissionStore(self.root).load_manifest(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            admission_id=str(terminal["admission_id"]),
        )

    def test_proposal_rejects_causal_language_and_boundary_omission(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        causal = _proposal(prepared)
        causal["agent_derived_inference"]["statement"] = (
            "The selected alteration causes prostate-cancer progression."
        )
        with self.assertRaisesRegex(
            CrossSourceInferenceAdmissionError,
            "prohibited causal",
        ):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=causal,
            )
        omitted = _proposal(prepared)
        omitted["selected_boundary_content_unit_ids"] = []
        with self.assertRaises(CrossSourceInferenceAdmissionError):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=omitted,
            )
        laundered = _proposal(prepared)
        for object_name in ("agent_derived_inference", "testable_hypothesis"):
            conflict = laundered[object_name]["conflict_assessment"]
            conflict["status"] = "NO_CONFLICT_IDENTIFIED"
            conflict["supporting_content_unit_ids"] = laundered[
                "selected_statement_content_unit_ids"
            ]
            conflict["unresolved_content_unit_ids"] = []
        with self.assertRaisesRegex(
            CrossSourceInferenceAdmissionError,
            "cannot be labeled no conflict",
        ):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=laundered,
            )

    def test_reviewer_block_cannot_be_overridden(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        before = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert before is not None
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
            CrossSourceInferenceAdmissionError,
            "Reviewer BLOCK cannot be overridden",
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
        after = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert after is not None
        self.assertEqual(blocked["status"], "BLOCKED")
        self.assertEqual(after, before)
        self.assertIsNone(blocked["cross_source_inference_admission_manifest"]["ledger_snapshot"])

    def test_retry_recovers_after_ledger_append_before_terminal_manifest(self) -> None:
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
        before = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert before is not None
        with (
            patch.object(
                workflow._store,
                "persist_manifest",
                side_effect=RuntimeError("simulated terminal-write failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "simulated terminal-write"),
        ):
            workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )
        after_append = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert after_append is not None
        self.assertEqual(after_append[0]["version"], before[0]["version"] + 1)
        terminal = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=decision,
        )
        recovered = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert recovered is not None
        self.assertEqual(recovered[0]["version"], after_append[0]["version"])
        self.assertEqual(terminal["status"], "INFERENCE_HYPOTHESIS_ADMITTED")

    def test_retry_recovers_after_terminal_manifest_before_terminal_event(self) -> None:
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
            patch.object(
                workflow._events,
                "append",
                side_effect=fail_terminal_event,
            ),
            self.assertRaisesRegex(RuntimeError, "simulated terminal-event"),
        ):
            workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )
        terminal = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=decision,
        )
        self.assertEqual(terminal["status"], "INFERENCE_HYPOTHESIS_ADMITTED")
        self.assertEqual(terminal["run_state"]["current_stage"], "APPROVED")

    def test_ledger_advance_after_prepare_fails_closed(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        latest = ClaimLedgerStore(self.root).latest(task_id=SOURCE_TASK)
        assert latest is not None
        source_entry = copy.deepcopy(
            next(
                entry
                for entry in latest[0]["entries"]
                if entry["claim_record_type"] in {"SOURCE_EVIDENCE", "UNANSWERED"}
            )
        )
        source_entry.update(
            {
                "record_id": "claim_record_1111111111111111",
                "claim_id": "claim_1111111111111111",
                "source_certainty_workflow_id": "certainty_1111111111111111",
                "source_certainty_id": "certainty_result_1111111111111111",
                "admitted_at_utc": datetime.now(UTC).isoformat(),
            }
        )
        ClaimLedgerStore(self.root).append(task_id=SOURCE_TASK, entry=source_entry)
        with self.assertRaisesRegex(
            CrossSourceInferenceAdmissionError,
            "advanced during E2k",
        ):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )

    def test_source_report_and_terminal_index_tampering_are_rejected(self) -> None:
        workflow, prepared = _prepared(self.root, self.source_manifest)
        report_path = self.root / self.source_manifest["report_json_artifact"]["relative_path"]
        original = report_path.read_bytes()
        report_path.write_bytes(original + b" ")
        with self.assertRaises(EvidenceArtifactIntegrityError):
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=str(prepared["workflow_id"]),
                proposal=_proposal(prepared),
            )
        report_path.write_bytes(original)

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
        terminal = workflow.confirm_researcher_decision(
            task_id=SOURCE_TASK,
            workflow_id=str(prepared["workflow_id"]),
            researcher_decision=decision,
        )
        manifest = terminal["cross_source_inference_admission_manifest"]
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
                workflow_id=str(prepared["workflow_id"]),
                researcher_decision=decision,
            )


if __name__ == "__main__":
    unittest.main()
