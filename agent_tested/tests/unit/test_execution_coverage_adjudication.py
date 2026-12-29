from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import jsonschema

from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.evidence.certainty import EvidenceCertaintyWorkflowStore
from pca_research_agent.evidence.claim_admission import ClaimLedgerAdmissionWorkflow
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.planning.builder import CapabilitySelection, ResearchPlanBuilder
from pca_research_agent.planning.executor import AnalysisPlanExecutor
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.review.service import ScientificReviewer
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicationError,
    ExecutionCoverageAdjudicationStaleError,
    ExecutionCoverageAdjudicator,
    ExecutionCoverageMatrixStore,
    _distinct_linked_record_count,
    _find_analysis_admission,
    _find_inference_admission,
    _finish_scope_row,
    _matrix_id,
    _validator_assessment,
)
from pca_research_agent.task_completion.approval import DeliveryScopeApprovalWorkflow
from pca_research_agent.task_completion.coverage import ExecutionCoverageEpochCapture
from pca_research_agent.task_completion.delivery_scope import DeliveryScopeContractCompiler
from pca_research_agent.task_completion.store import DeliveryScopeContractStore
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_analysis_result_admission import (
    SOURCE_ANALYSIS,
    SOURCE_TASK,
    _copy_source,
)
from tests.unit.test_analysis_result_admission import (
    _decision as _analysis_decision,
)
from tests.unit.test_analysis_result_admission import (
    _prepared_proposal as _analysis_prepared_proposal,
)
from tests.unit.test_analysis_result_admission import (
    _review as _analysis_review,
)
from tests.unit.test_claim_admission import (
    _approved_certainty,
)
from tests.unit.test_claim_admission import (
    _decision as _claim_decision,
)
from tests.unit.test_claim_admission import (
    _proposal as _claim_proposal,
)
from tests.unit.test_claim_admission import (
    _review as _claim_review,
)
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_delivery_scope_contract import (
    _persist_sources_and_plan,
    _proposal,
    _ReviewClient,
    _sources,
)
from tests.unit.test_integrated_research_report_assembly import (
    _approved_e2l,
)
from tests.unit.test_integrated_research_report_assembly import (
    _complete as _complete_e2m,
)
from tests.unit.test_integrated_research_report_assembly import (
    _prepared as _prepared_e2m,
)
from tests.unit.test_plan_completion_inheritance import _complete_source, _revise
from tests.unit.test_plan_execution_runtime import _FakeRegistry, _finalize, _WorkflowFactory

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXED_NOW = datetime(2030, 1, 2, 0, 0, tzinfo=UTC)


def _capture_and_adjudicate(root: Path, *, task_id: str):
    contract, plan, _, _ = _complete_source(root, task_id=task_id, bind_contract=True)
    epoch = ExecutionCoverageEpochCapture(
        root,
        now=lambda: FIXED_NOW,
    ).capture(
        task_id=task_id,
        delivery_scope_contract_id=contract.delivery_scope_contract_id,
    )
    matrix = ExecutionCoverageAdjudicator(
        root,
        now=lambda: FIXED_NOW + timedelta(minutes=1),
    ).adjudicate(
        task_id=task_id,
        coverage_epoch_id=epoch.coverage_epoch_id,
    )
    return contract, plan, epoch, matrix


def _complete_custom_contract(
    root: Path,
    *,
    task_id: str,
    transform,
):
    base = datetime.now(UTC)
    decomposition, graph, plan = _persist_sources_and_plan(root, task_id)
    proposal = transform(copy.deepcopy(_proposal(graph, plan)))
    contract = DeliveryScopeContractCompiler(root, now=lambda: base).compile_initial(
        task_id=task_id,
        decomposition_bundle_id=decomposition.decomposition_bundle_id,
        proposal=proposal,
    )
    bundle = DeliveryScopeContractStore(
        root,
        now=lambda: base + timedelta(seconds=1),
    ).persist(contract=contract)
    approval = DeliveryScopeApprovalWorkflow(
        root,
        now=lambda: base + timedelta(seconds=2),
    )
    prepared = approval.prepare(
        task_id=task_id,
        delivery_scope_contract_id=bundle.delivery_scope_contract_id,
    )
    approval.finalize_review(
        task_id=task_id,
        workflow_id=prepared["workflow_id"],
        scientific_review=_review(),
    )
    approval.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=prepared["workflow_id"],
        researcher_decision=_decision(),
    )
    capability_id = plan.nodes[0].capability_id
    executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
        _FakeRegistry({capability_id: _WorkflowFactory(capability_id, [None])}),
        capability_registry=synthetic_analysis_registries(root)[0],
    )
    stage = executor.execute(
        runs_root=root,
        task_id=task_id,
        plan_id=plan.plan_id,
        work_node_id=plan.nodes[0].work_node_id,
        delivery_scope_contract_id=bundle.delivery_scope_contract_id,
    )
    _finalize(root=root, task_id=task_id, analysis_id=str(stage["analysis_id"]))
    executor.reconcile_analysis_review(
        runs_root=root,
        task_id=task_id,
        analysis_id=str(stage["analysis_id"]),
    )
    return bundle, plan


def _evidence_link_sources(root: Path, *, task_id: str):
    runs_root, certainty = _approved_certainty(root, task_id)
    admission = ClaimLedgerAdmissionWorkflow(runs_root)
    prepared = admission.prepare(
        task_id=task_id,
        certainty_workflow_id=str(certainty["workflow_id"]),
        certainty_id=str(certainty["certainty_id"]),
    )
    proposal = _claim_proposal(prepared)
    admission.submit_proposal(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        proposal=proposal,
    )
    admission.finalize_review(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        scientific_review=_claim_review(prepared),
    )
    terminal = admission.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=str(prepared["workflow_id"]),
        researcher_decision=_claim_decision(prepared),
    )
    record = terminal["claim_admission_manifest"]["claim_record"]

    bundle, plan = _approve_evidence_scope(
        runs_root,
        task_id=task_id,
        certainty=certainty,
        record=record,
    )
    return runs_root, bundle, plan, record


def _approve_evidence_scope(
    runs_root: Path,
    *,
    task_id: str,
    certainty,
    record,
):

    intent, graph, _ = _sources()
    node = replace(
        graph.nodes[0],
        question=str(certainty["target_claim"]),
        candidate_capability_classes=("evidence_synthesis",),
    )
    focused = replace(graph, nodes=(node,), edges=())
    review = ScientificReviewer(_ReviewClient()).review(focused)
    decomposition = TaskDecompositionBundleStore(runs_root).persist(
        task_id=task_id,
        intent=intent,
        question_graph=focused,
        scientific_review=review,
        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
    )
    capability_registry, _ = synthetic_analysis_registries(runs_root)
    plan = ResearchPlanBuilder(capability_registry).build(
        task_id=task_id,
        graph=focused,
        review=review,
        selections=(
            CapabilitySelection(
                node_id=node.node_id,
                capability_id="pca.evidence.synthesis_execution",
                version="0.1.0",
            ),
        ),
        experimental_approvals=("pca.evidence.synthesis_execution@0.1.0",),
    )
    ResearchPlanStore(runs_root).persist(plan)
    scope_proposal = _proposal(focused, plan)
    binding = scope_proposal["scope_items"][0]["expected_record_bindings"][0]
    binding.update(
        {
            "claim_record_type": record["claim_record_type"],
            "producer_type": "CERTAINTY_WORKFLOW",
            "join_fields": [
                "claim_record.source_certainty_workflow_id",
                "certainty_manifest.workflow_id",
                "claim_record.source_certainty_id",
                "certainty_manifest.certainty_id",
                "scope_item.question",
                "certainty_manifest.target_claim",
                "claim_record.scope",
                "certainty_packet.synthesis_target",
            ],
        }
    )
    delivery = scope_proposal["delivery_items"][0]
    # This fixture adjudicates an evidence-certainty record. The former TP53/PFS
    # plan could not scientifically produce that record or its report wording.
    delivery["description"] = "Reviewed evidence-synthesis result."
    delivery["required_artifact_types"] = ["evidence_certainty_manifest"]
    delivery["required_validator_ids"] = []
    delivery["acceptance_criteria"] = [
        {
            "criterion_key": "one_evidence_record",
            "criterion_type": "MINIMUM_COUNT",
            "target": record["claim_record_type"],
            "operator": "GTE",
            "expected_value": 1,
        }
    ]
    base = datetime.now(UTC)
    contract = DeliveryScopeContractCompiler(
        runs_root,
        now=lambda: base,
    ).compile_initial(
        task_id=task_id,
        decomposition_bundle_id=decomposition.decomposition_bundle_id,
        proposal=scope_proposal,
    )
    bundle = DeliveryScopeContractStore(
        runs_root,
        now=lambda: base + timedelta(seconds=1),
    ).persist(contract=contract)
    approval = DeliveryScopeApprovalWorkflow(
        runs_root,
        now=lambda: base + timedelta(seconds=2),
    )
    approval_prepared = approval.prepare(
        task_id=task_id,
        delivery_scope_contract_id=bundle.delivery_scope_contract_id,
    )
    approval.finalize_review(
        task_id=task_id,
        workflow_id=approval_prepared["workflow_id"],
        scientific_review=_review(),
    )
    approval.confirm_researcher_decision(
        task_id=task_id,
        workflow_id=approval_prepared["workflow_id"],
        researcher_decision=_decision(),
    )
    return bundle, plan


class ExecutionCoverageAdjudicationTests(unittest.TestCase):
    def test_inference_and_hypothesis_require_exact_e2k_atomic_pair_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root, _ = _approved_e2l(Path(temp_dir))
            latest = ClaimLedgerStore(root).latest(task_id=SOURCE_TASK)
            self.assertIsNotNone(latest)
            pair = [
                item
                for item in latest[0]["entries"]
                if item["claim_record_type"] in {"INFERENCE", "HYPOTHESIS"}
            ]
            self.assertEqual(len(pair), 2)
            manifests = []
            for record in pair:
                manifest, reference = _find_inference_admission(
                    root,
                    task_id=SOURCE_TASK,
                    record=record,
                )
                self.assertIsNotNone(manifest)
                self.assertIsNotNone(reference)
                self.assertEqual(manifest["pair_id"], record["pair_id"])
                manifests.append(manifest["admission_id"])
            self.assertEqual(len(set(manifests)), 1)
            forged = copy.deepcopy(pair[0])
            forged["statement"] = "A forged inference without the approved E2k terminal."
            self.assertEqual(
                _find_inference_admission(root, task_id=SOURCE_TASK, record=forged),
                (None, None),
            )

    def test_analysis_record_requires_and_finds_exact_e2h_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = _copy_source(Path(temp_dir))
            workflow, packet, proposal = _analysis_prepared_proposal(root)
            workflow.submit_proposal(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                proposal=proposal,
            )
            workflow.finalize_review(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                scientific_review=_analysis_review(packet, proposal),
            )
            terminal = workflow.confirm_researcher_decision(
                task_id=SOURCE_TASK,
                workflow_id=packet["workflow_id"],
                researcher_decision=_analysis_decision(packet),
            )
            record = terminal["analysis_result_admission_manifest"]["claim_record"]
            manifest, reference = _find_analysis_admission(
                root,
                task_id=SOURCE_TASK,
                record=record,
            )

            self.assertIsNotNone(manifest)
            self.assertIsNotNone(reference)
            self.assertEqual(manifest["source_analysis_id"], SOURCE_ANALYSIS)
            self.assertEqual(reference["artifact_type"], "analysis_result_admission_manifest")
            forged = copy.deepcopy(record)
            forged["statement"] = "A hand-written ledger statement without an E2h terminal."
            self.assertEqual(
                _find_analysis_admission(root, task_id=SOURCE_TASK, record=forged),
                (None, None),
            )

    def test_certainty_record_builds_unique_deep_verified_scope_record_link(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root, contract, plan, record = _evidence_link_sources(
                Path(temp_dir),
                task_id="coverage-matrix-evidence-link",
            )
            epoch = ExecutionCoverageEpochCapture(root, now=lambda: FIXED_NOW).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            bundle = ExecutionCoverageAdjudicator(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=1),
            ).adjudicate(
                task_id=plan.task_id,
                coverage_epoch_id=epoch.coverage_epoch_id,
            )

            self.assertEqual(len(bundle.scope_record_links), 1)
            link = bundle.scope_record_links[0]
            self.assertEqual(link["record_id"], record["record_id"])
            self.assertEqual(link["join_policy_id"], "CERTAINTY_RECORD_TO_SCOPE_V1")
            self.assertTrue(all(item["exact_match"] for item in link["join_checks"]))
            self.assertIsNone(link["record_content_index"])
            binding = bundle.matrix["scope_rows"][0]["record_binding_assessments"][0]
            self.assertEqual(binding["matched_count"], 1)
            self.assertEqual(binding["judgement"], "PARTIAL")
            self.assertEqual(
                binding["reason_codes"],
                ["LINKED_RECORD_MISSING_FROM_E2M_CONTENT"],
            )
            self.assertFalse(bundle.matrix["permissions"]["ready_for_complete_report_writing"])

            rogue = (
                root
                / plan.task_id
                / "workflows"
                / "claim_admission_aaaaaaaaaaaaaaaa"
                / "final"
                / "claim_admission_result_bbbbbbbbbbbbbbbb"
                / "claim_admission_manifest.json"
            )
            rogue.parent.mkdir(parents=True, mode=0o700)
            rogue.write_text("{}", encoding="utf-8")
            os.chmod(rogue, 0o600)
            historically_loaded = ExecutionCoverageMatrixStore(root).load(
                task_id=plan.task_id,
                coverage_matrix_id=bundle.coverage_matrix_id,
            )
            self.assertEqual(historically_loaded.matrix, bundle.matrix)

            link_path = root / bundle.scope_record_link_artifacts[0]["relative_path"]
            moved_link = root / "moved-scope-record-link.json"
            link_path.rename(moved_link)
            link_path.symlink_to(moved_link)
            with self.assertRaisesRegex(
                ExecutionCoverageAdjudicationError,
                "ScopeRecordLink",
            ):
                ExecutionCoverageMatrixStore(root).load(
                    task_id=plan.task_id,
                    coverage_matrix_id=bundle.coverage_matrix_id,
                )
            link_path.unlink()
            moved_link.rename(link_path)

            delivery_proof = next(
                item
                for item in record["source_artifacts"]
                if item["artifact_type"] == "evidence_certainty_manifest"
            )
            (root / delivery_proof["relative_path"]).unlink()
            with self.assertRaises(ExecutionCoverageAdjudicationError):
                ExecutionCoverageMatrixStore(root).load(
                    task_id=plan.task_id,
                    coverage_matrix_id=bundle.coverage_matrix_id,
                )

    def test_exact_e2m_evidence_chain_can_open_complete_report_writing_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root, e2l_manifest = _approved_e2l(Path(temp_dir))
            e2m_workflow, e2m_prepared = _prepared_e2m(root, e2l_manifest)
            e2m_terminal, _ = _complete_e2m(e2m_workflow, e2m_prepared)
            e2m_manifest = e2m_terminal["integrated_research_report_manifest"]
            latest = ClaimLedgerStore(root).latest(task_id=SOURCE_TASK)
            self.assertIsNotNone(latest)
            record = next(
                item
                for item in latest[0]["entries"]
                if item["claim_record_type"] in {"SOURCE_EVIDENCE", "UNANSWERED"}
            )
            certainty = EvidenceCertaintyWorkflowStore(root).load_manifest(
                task_id=SOURCE_TASK,
                workflow_id=str(record["source_certainty_workflow_id"]),
                certainty_id=str(record["source_certainty_id"]),
            )
            contract, plan = _approve_evidence_scope(
                root,
                task_id=SOURCE_TASK,
                certainty=certainty,
                record=record,
            )
            capability_id = plan.nodes[0].capability_id
            executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
                _FakeRegistry({capability_id: _WorkflowFactory(capability_id, [None])}),
                capability_registry=synthetic_analysis_registries(root)[0],
            )
            stage = executor.execute(
                runs_root=root,
                task_id=SOURCE_TASK,
                plan_id=plan.plan_id,
                work_node_id=plan.nodes[0].work_node_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            _finalize(
                root=root,
                task_id=SOURCE_TASK,
                analysis_id=str(stage["analysis_id"]),
            )
            executor.reconcile_analysis_review(
                runs_root=root,
                task_id=SOURCE_TASK,
                analysis_id=str(stage["analysis_id"]),
            )
            epoch = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=SOURCE_TASK,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
                e2m_workflow_id=str(e2m_manifest["workflow_id"]),
                e2m_assembly_id=str(e2m_manifest["assembly_id"]),
            )
            matrix = (
                ExecutionCoverageAdjudicator(
                    root,
                    now=lambda: FIXED_NOW + timedelta(minutes=1),
                )
                .adjudicate(
                    task_id=SOURCE_TASK,
                    coverage_epoch_id=epoch.coverage_epoch_id,
                )
                .matrix
            )

            self.assertEqual(matrix["status"], "READY_FOR_COMPLETE_REPORT_WRITING")
            self.assertEqual(matrix["scope_rows"][0]["judgement"], "SATISFIED")
            self.assertEqual(matrix["delivery_rows"][0]["judgement"], "SATISFIED")
            self.assertTrue(matrix["permissions"]["ready_for_complete_report_writing"])
            self.assertFalse(matrix["permissions"]["ready_for_partial_report_writing"])
            self.assertFalse(matrix["permissions"]["can_mark_research_task_complete"])
            self.assertFalse(matrix["permissions"]["hypothesis_validated"])
            self.assertFalse(matrix["permissions"]["causal_conclusion_authorized"])
            self.assertFalse(matrix["permissions"]["clinical_utility_authorized"])
            self.assertFalse(matrix["permissions"]["clinical_recommendation_authorized"])

    def test_completed_work_node_without_ledger_or_e2m_is_partial_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, plan, epoch, bundle = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-partial",
            )
            matrix = bundle.matrix

            self.assertEqual(matrix["status"], "READY_FOR_PARTIAL_REPORT_WRITING")
            self.assertEqual(matrix["scope_rows"][0]["judgement"], "PARTIAL")
            self.assertEqual(
                matrix["scope_rows"][0]["record_binding_assessments"][0]["judgement"],
                "UNSATISFIED",
            )
            self.assertEqual(
                matrix["delivery_rows"][0]["judgement"],
                "NOT_MACHINE_VERIFIABLE",
            )
            self.assertFalse(matrix["permissions"]["ready_for_complete_report_writing"])
            self.assertTrue(matrix["permissions"]["ready_for_partial_report_writing"])
            self.assertFalse(matrix["permissions"]["can_mark_research_task_complete"])
            self.assertEqual(bundle.scope_record_links, ())

            loaded = ExecutionCoverageMatrixStore(root).load(
                task_id=plan.task_id,
                coverage_matrix_id=bundle.coverage_matrix_id,
            )
            self.assertEqual(loaded.matrix, matrix)
            repeated = ExecutionCoverageAdjudicator(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).adjudicate(
                task_id=plan.task_id,
                coverage_epoch_id=epoch.coverage_epoch_id,
            )
            self.assertEqual(repeated.coverage_matrix_id, bundle.coverage_matrix_id)
            matrix_directories = [
                path
                for path in (
                    root
                    / plan.task_id
                    / "task_completion"
                    / "coverage_matrices"
                ).iterdir()
                if path.is_dir()
            ]
            self.assertEqual(
                [path.name for path in matrix_directories],
                [bundle.coverage_matrix_id],
            )

    def test_new_epoch_ignores_unrelated_matrix_bundle_extra_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, first = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-unrelated-extra-file",
            )
            first_directory = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_matrices"
                / first.coverage_matrix_id
            )
            stray = first_directory / ".DS_Store"
            stray.write_bytes(b"unrelated local metadata")
            os.chmod(stray, 0o600)

            _revise(root, contract.delivery_scope_contract_id, plan)
            second_epoch = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            second = ExecutionCoverageAdjudicator(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=3),
            ).adjudicate(
                task_id=plan.task_id,
                coverage_epoch_id=second_epoch.coverage_epoch_id,
            )

            self.assertNotEqual(
                second.coverage_matrix_id,
                first.coverage_matrix_id,
            )
            self.assertEqual(
                second.matrix["coverage_epoch_id"],
                second_epoch.coverage_epoch_id,
            )

    def test_unsupported_join_fields_are_not_machine_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def transform(proposal):
                proposal["scope_items"][0]["expected_record_bindings"][0]["join_fields"] = [
                    "llm.free_text_join"
                ]
                return proposal

            contract, plan = _complete_custom_contract(
                root,
                task_id="coverage-matrix-unsupported-join",
                transform=transform,
            )
            epoch = ExecutionCoverageEpochCapture(root, now=lambda: FIXED_NOW).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            matrix = (
                ExecutionCoverageAdjudicator(
                    root,
                    now=lambda: FIXED_NOW + timedelta(minutes=1),
                )
                .adjudicate(
                    task_id=plan.task_id,
                    coverage_epoch_id=epoch.coverage_epoch_id,
                )
                .matrix
            )
            binding = matrix["scope_rows"][0]["record_binding_assessments"][0]
            self.assertEqual(binding["judgement"], "NOT_MACHINE_VERIFIABLE")
            self.assertEqual(binding["reason_codes"], ["UNSUPPORTED_JOIN_POLICY"])
            self.assertFalse(matrix["permissions"]["ready_for_complete_report_writing"])

    def test_researcher_confirmation_remains_not_machine_verifiable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def transform(proposal):
                proposal["scope_items"][0]["researcher_confirmation_required"] = True
                proposal["delivery_items"][0]["human_acceptance_required"] = True
                proposal["delivery_items"][0]["acceptance_criteria"].append(
                    {
                        "criterion_key": "researcher_accepts_delivery",
                        "criterion_type": "RESEARCHER_CONFIRMATION",
                        "target": "DELIVERY_ITEM_ACCEPTED",
                        "operator": "EQ",
                        "expected_value": True,
                    }
                )
                return proposal

            contract, plan = _complete_custom_contract(
                root,
                task_id="coverage-matrix-human",
                transform=transform,
            )
            epoch = ExecutionCoverageEpochCapture(root, now=lambda: FIXED_NOW).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            matrix = (
                ExecutionCoverageAdjudicator(
                    root,
                    now=lambda: FIXED_NOW + timedelta(minutes=1),
                )
                .adjudicate(
                    task_id=plan.task_id,
                    coverage_epoch_id=epoch.coverage_epoch_id,
                )
                .matrix
            )
            self.assertEqual(
                matrix["scope_rows"][0]["judgement"],
                "NOT_MACHINE_VERIFIABLE",
            )
            criterion = next(
                item
                for item in matrix["delivery_rows"][0]["criterion_assessments"]
                if item["criterion_type"] == "RESEARCHER_CONFIRMATION"
            )
            self.assertEqual(criterion["status"], "NOT_MACHINE_VERIFIABLE")
            delivery = matrix["delivery_rows"][0]
            self.assertEqual(delivery["judgement"], "NOT_MACHINE_VERIFIABLE")
            self.assertEqual(
                delivery["reason_codes"],
                ["SOURCE_SCOPE_NOT_MACHINE_VERIFIABLE"],
            )
            self.assertFalse(matrix["permissions"]["ready_for_complete_report_writing"])

    def test_adjudication_rechecks_current_epoch_after_persist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-matrix-race",
                bind_contract=True,
            )
            epoch = ExecutionCoverageEpochCapture(
                root,
                now=lambda: FIXED_NOW,
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            original_persist = ExecutionCoverageMatrixStore._persist_locked

            def persist_then_replan(
                store,
                *,
                matrix,
                scope_record_links,
            ):
                bundle = original_persist(
                    store,
                    matrix=matrix,
                    scope_record_links=scope_record_links,
                )
                _revise(root, contract.delivery_scope_contract_id, plan)
                return bundle

            with (
                patch.object(
                    ExecutionCoverageMatrixStore,
                    "_persist_locked",
                    new=persist_then_replan,
                ),
                self.assertRaisesRegex(
                    ExecutionCoverageAdjudicationStaleError,
                    "changed during adjudication",
                ),
            ):
                ExecutionCoverageAdjudicator(
                    root,
                    now=lambda: FIXED_NOW + timedelta(minutes=1),
                ).adjudicate(
                    task_id=plan.task_id,
                    coverage_epoch_id=epoch.coverage_epoch_id,
                )

    def test_new_plan_head_makes_matrix_stale_but_not_historically_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, bundle = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-stale",
            )
            _revise(root, contract.delivery_scope_contract_id, plan)

            historical = ExecutionCoverageMatrixStore(root).load(
                task_id=plan.task_id,
                coverage_matrix_id=bundle.coverage_matrix_id,
            )
            self.assertEqual(historical.matrix, bundle.matrix)
            with self.assertRaisesRegex(
                ExecutionCoverageAdjudicationStaleError,
                "no longer current",
            ):
                ExecutionCoverageMatrixStore(root).verify_current(
                    task_id=plan.task_id,
                    coverage_matrix_id=bundle.coverage_matrix_id,
                )

    def test_matrix_tamper_symlink_and_permissions_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, plan, _, bundle = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-integrity",
            )
            directory = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_matrices"
                / bundle.coverage_matrix_id
            )
            matrix_path = directory / "research_task_execution_coverage_matrix.json"
            original = matrix_path.read_text(encoding="utf-8")
            matrix_path.write_text(original.replace("PARTIAL", "SATISFIED", 1), encoding="utf-8")
            with self.assertRaises(ExecutionCoverageAdjudicationError):
                ExecutionCoverageMatrixStore(root).load(
                    task_id=plan.task_id,
                    coverage_matrix_id=bundle.coverage_matrix_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, plan, _, bundle = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-symlink",
            )
            directory = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_matrices"
                / bundle.coverage_matrix_id
            )
            index_path = directory / "artifact_index.json"
            outside = root / "outside-index.json"
            index_path.rename(outside)
            index_path.symlink_to(outside)
            with self.assertRaisesRegex(
                ExecutionCoverageAdjudicationError,
                "linked",
            ):
                ExecutionCoverageMatrixStore(root).load(
                    task_id=plan.task_id,
                    coverage_matrix_id=bundle.coverage_matrix_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, plan, _, bundle = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-link-mode",
            )
            directory = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_matrices"
                / bundle.coverage_matrix_id
            )
            os.chmod(directory / "artifact_index.json", 0o644)
            with self.assertRaisesRegex(
                ExecutionCoverageAdjudicationError,
                "private",
            ):
                ExecutionCoverageMatrixStore(root).load(
                    task_id=plan.task_id,
                    coverage_matrix_id=bundle.coverage_matrix_id,
                )

    def test_public_persist_rederives_before_writing_and_capability_classes_are_exact(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, plan, _, bundle = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-persist-forgery",
            )
            forged = copy.deepcopy(bundle.matrix)
            forged["status"] = "BLOCKED"
            forged["permissions"]["ready_for_partial_report_writing"] = False
            forged["coverage_matrix_id"] = _matrix_id(forged)
            target = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_matrices"
                / forged["coverage_matrix_id"]
            )
            with self.assertRaisesRegex(
                ExecutionCoverageAdjudicationError,
                "already has a different immutable coverage matrix",
            ):
                ExecutionCoverageMatrixStore(root).persist(
                    matrix=forged,
                    scope_record_links=(),
                )
            self.assertFalse(target.exists())

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, plan, _, bundle = _capture_and_adjudicate(
                root,
                task_id="coverage-matrix-first-write-forgery",
            )
            matrix_directory = (
                root
                / plan.task_id
                / "task_completion"
                / "coverage_matrices"
                / bundle.coverage_matrix_id
            )
            matrix_directory.rename(root / "removed-legitimate-matrix")
            forged = copy.deepcopy(bundle.matrix)
            forged["status"] = "BLOCKED"
            forged["permissions"]["ready_for_partial_report_writing"] = False
            forged["coverage_matrix_id"] = _matrix_id(forged)
            with self.assertRaisesRegex(
                ExecutionCoverageAdjudicationError,
                "deterministic source adjudication",
            ):
                ExecutionCoverageMatrixStore(root).persist(
                    matrix=forged,
                    scope_record_links=(),
                )

        row = {
            "disposition": "INCLUDED",
            "required_for_completion": True,
            "required_capability_classes": ["class_a", "class_b"],
            "work_node_evidence": [
                {
                    "capability_class": "class_a",
                    "judgement": "SATISFIED",
                }
            ],
            "record_binding_assessments": [],
            "researcher_confirmation_required": False,
            "judgement": "UNSATISFIED",
            "reason_codes": [],
            "next_actions": [],
        }
        _finish_scope_row(row)
        self.assertEqual(row["judgement"], "UNSATISFIED")
        self.assertEqual(
            row["reason_codes"],
            ["REQUIRED_CAPABILITY_CLASS_NOT_COMPLETED"],
        )

        no_binding = {
            "disposition": "INCLUDED",
            "required_for_completion": True,
            "required_capability_classes": ["class_a"],
            "work_node_evidence": [
                {
                    "capability_class": "class_a",
                    "judgement": "SATISFIED",
                }
            ],
            "record_binding_assessments": [],
            "researcher_confirmation_required": False,
            "judgement": "UNSATISFIED",
            "reason_codes": [],
            "next_actions": [],
        }
        _finish_scope_row(no_binding)
        self.assertEqual(no_binding["judgement"], "UNSATISFIED")
        self.assertEqual(no_binding["reason_codes"], ["NO_EXPECTED_RECORD_BINDING"])

    def test_validator_proof_is_per_scope_and_minimum_count_is_distinct(self) -> None:
        artifact = {
            "artifact_type": "analysis_final_manifest",
            "relative_path": "task/analyses/analysis/final/manifest.json",
            "sha256": "a" * 64,
            "byte_size": 1,
            "media_type": "application/json",
        }
        sources = [
            {
                "scope_item_id": "scope_a",
                "work_node_evidence": [{"judgement": "SATISFIED"}],
            },
            {
                "scope_item_id": "scope_b",
                "work_node_evidence": [{"judgement": "SATISFIED"}],
            },
        ]
        assessment = _validator_assessment(
            validator_id="pca.analysis.scientific_review_validator",
            sources=sources,
            artifacts_by_scope={"scope_a": [artifact], "scope_b": []},
        )
        self.assertEqual(assessment["status"], "FAIL")
        run_event = _validator_assessment(
            validator_id="pca.runtime.run_event_validator",
            sources=sources,
            artifacts_by_scope={"scope_a": [], "scope_b": []},
        )
        self.assertEqual(run_event["status"], "NOT_MACHINE_VERIFIABLE")
        self.assertEqual(
            _distinct_linked_record_count(
                [
                    {"linked_record_ids": ["claim_record_a"]},
                    {"linked_record_ids": ["claim_record_a", "claim_record_b"]},
                ]
            ),
            2,
        )

    def test_evaluation_time_and_schemas_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="coverage-matrix-time",
                bind_contract=True,
            )
            epoch = ExecutionCoverageEpochCapture(root, now=lambda: FIXED_NOW).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            with self.assertRaisesRegex(
                ExecutionCoverageAdjudicationError,
                "precedes",
            ):
                ExecutionCoverageAdjudicator(
                    root,
                    now=lambda: FIXED_NOW - timedelta(seconds=1),
                ).adjudicate(
                    task_id=plan.task_id,
                    coverage_epoch_id=epoch.coverage_epoch_id,
                )

        for name in (
            "research_task_scope_record_link.schema.json",
            "research_task_execution_coverage_matrix.schema.json",
            "research_task_execution_coverage_matrix_artifact_index.schema.json",
        ):
            schema = json.loads((PROJECT_ROOT / "schemas" / name).read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator.check_schema(schema)


if __name__ == "__main__":
    unittest.main()
