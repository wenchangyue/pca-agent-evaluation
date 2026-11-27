from __future__ import annotations

import copy
import importlib
import json
import os
import shutil
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import jsonschema
from jsonschema import Draft202012Validator

from pca_research_agent.evidence.certainty import EvidenceCertaintyWorkflowStore
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.planning.executor import AnalysisPlanExecutor
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicator,
    ExecutionCoverageMatrixBundle,
    _sha256_value,
)
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochCapture,
    ExecutionCoverageEpochError,
)
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputCapture,
    ResearchTaskReportWritingInputError,
    ResearchTaskReportWritingInputStaleError,
    ResearchTaskReportWritingInputStore,
    _build_packet,
)
from tests.fixtures.synthetic_analysis_registry import synthetic_analysis_registries
from tests.unit.test_cross_source_inference_admission import SOURCE_TASK
from tests.unit.test_execution_coverage_adjudication import (
    FIXED_NOW,
    _approve_evidence_scope,
    _capture_and_adjudicate,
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
from tests.unit.test_plan_completion_inheritance import _revise
from tests.unit.test_plan_execution_runtime import _FakeRegistry, _finalize, _WorkflowFactory

PROJECT_ROOT = Path(__file__).resolve().parents[2]
report_writing_module = importlib.import_module(
    "pca_research_agent.task_completion.report_writing"
)


def _schema_validator(definition: str) -> Draft202012Validator:
    schema = json.loads(
        (PROJECT_ROOT / "schemas" / "research_task_report.schema.json").read_text(
            encoding="utf-8"
        )
    )
    return Draft202012Validator(
        {
            "$schema": schema["$schema"],
            "$defs": schema["$defs"],
            "$ref": f"#/$defs/{definition}",
        }
    )


def _narrative_unit(*, role: str = "VERBATIM", section: str = "LITERATURE_EVIDENCE"):
    return {
        "narrative_unit_id": "narrative_unit_aaaaaaaaaaaaaaaa",
        "section": section,
        "position": 1,
        "text": "Source-bound statement.",
        "unit_role": role,
        "source_scope_item_ids": ["scope_aaaaaaaaaaaaaaaa"],
        "source_scope_record_link_ids": ["scope_record_link_aaaaaaaaaaaaaaaa"],
        "source_claim_record_ids": ["claim_record_aaaaaaaaaaaaaaaa"],
        "source_content_unit_ids": ["combined_report_content_aaaaaaaaaaaaaaaa"],
        "source_artifact_ids": ["source_artifact_aaaaaaaaaaaaaaaa"],
        "allowed_claim_strength": "EVIDENCE_CERTAINTY_BOUND",
        "scope": {
            "scope_item_ids": ["scope_aaaaaaaaaaaaaaaa"],
            "claim_record_scopes": [
                {
                    "claim_record_id": "claim_record_aaaaaaaaaaaaaaaa",
                    "scope": {"population": "localized prostate cancer"},
                }
            ],
        },
        "numeric_token_trace": [],
        "citation_trace": [],
        "review_status": "PENDING_INDEPENDENT_REVIEW",
    }


def _read_raw_reference(root: Path, reference: dict) -> dict:
    path = root / reference["relative_path"]
    return json.loads(path.read_text(encoding="utf-8"))


def _complete_ready_matrix(root: Path):
    runs_root, e2l_manifest = _approved_e2l(root)
    e2m_workflow, e2m_prepared = _prepared_e2m(runs_root, e2l_manifest)
    e2m_terminal, _ = _complete_e2m(e2m_workflow, e2m_prepared)
    e2m_manifest = e2m_terminal["integrated_research_report_manifest"]
    latest = ClaimLedgerStore(runs_root).latest(task_id=SOURCE_TASK)
    assert latest is not None
    record = next(
        item
        for item in latest[0]["entries"]
        if item["claim_record_type"] in {"SOURCE_EVIDENCE", "UNANSWERED"}
    )
    certainty = EvidenceCertaintyWorkflowStore(runs_root).load_manifest(
        task_id=SOURCE_TASK,
        workflow_id=str(record["source_certainty_workflow_id"]),
        certainty_id=str(record["source_certainty_id"]),
    )
    contract, plan = _approve_evidence_scope(
        runs_root,
        task_id=SOURCE_TASK,
        certainty=certainty,
        record=record,
    )
    capability_id = plan.nodes[0].capability_id
    executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
        _FakeRegistry({capability_id: _WorkflowFactory(capability_id, [None])}),
        capability_registry=synthetic_analysis_registries(runs_root)[0],
    )
    stage = executor.execute(
        runs_root=runs_root,
        task_id=SOURCE_TASK,
        plan_id=plan.plan_id,
        work_node_id=plan.nodes[0].work_node_id,
        delivery_scope_contract_id=contract.delivery_scope_contract_id,
    )
    _finalize(
        root=runs_root,
        task_id=SOURCE_TASK,
        analysis_id=str(stage["analysis_id"]),
    )
    executor.reconcile_analysis_review(
        runs_root=runs_root,
        task_id=SOURCE_TASK,
        analysis_id=str(stage["analysis_id"]),
    )
    epoch = ExecutionCoverageEpochCapture(
        runs_root,
        now=lambda: FIXED_NOW,
    ).capture(
        task_id=SOURCE_TASK,
        delivery_scope_contract_id=contract.delivery_scope_contract_id,
        e2m_workflow_id=str(e2m_manifest["workflow_id"]),
        e2m_assembly_id=str(e2m_manifest["assembly_id"]),
    )
    matrix = ExecutionCoverageAdjudicator(
        runs_root,
        now=lambda: FIXED_NOW + timedelta(minutes=1),
    ).adjudicate(
        task_id=SOURCE_TASK,
        coverage_epoch_id=epoch.coverage_epoch_id,
    )
    return runs_root, contract, plan, matrix, record, e2m_manifest


class ResearchTaskReportWritingInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._source_directory = tempfile.TemporaryDirectory()
        (
            cls._base_source_root,
            cls._contract,
            cls._plan,
            cls._matrix,
            cls._record,
            cls._e2m_manifest,
        ) = _complete_ready_matrix(Path(cls._source_directory.name))
        cls._epoch_source = _read_raw_reference(
            cls._base_source_root,
            cls._matrix.matrix["coverage_epoch_artifact"],
        )
        cls._contract_source = _read_raw_reference(
            cls._base_source_root,
            cls._epoch_source["delivery_scope"]["contract_artifact"],
        )
        cls._ledger_source = _read_raw_reference(
            cls._base_source_root,
            cls._epoch_source["claim_ledger_artifact"],
        )
        cls._e2m_report_source = _read_raw_reference(
            cls._base_source_root,
            cls._epoch_source["e2m_source"]["report_json_artifact"],
        )

    def setUp(self) -> None:
        self._test_directory = tempfile.TemporaryDirectory()
        source_root = Path(self._test_directory.name) / "runs"
        shutil.copytree(self._base_source_root, source_root)
        self._source_root = source_root.resolve()

    def tearDown(self) -> None:
        self._test_directory.cleanup()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._source_directory.cleanup()

    def test_complete_packet_filters_e2m_to_exact_linked_scope(self) -> None:
        capture = ResearchTaskReportWritingInputCapture(
            self._source_root,
            now=lambda: FIXED_NOW + timedelta(minutes=2),
        )
        bundle = capture.capture(
            task_id=SOURCE_TASK,
            coverage_matrix_id=self._matrix.coverage_matrix_id,
        )
        repeated = capture.capture(
            task_id=SOURCE_TASK,
            coverage_matrix_id=self._matrix.coverage_matrix_id,
        )

        self.assertEqual(bundle, repeated)
        packet = bundle.packet
        self.assertEqual(packet["writing_mode"], "COMPLETE_BODY")
        self.assertEqual(packet["coverage_gaps"], [])
        self.assertTrue(packet["permissions"]["can_propose_complete_body"])
        self.assertFalse(packet["permissions"]["can_mark_research_task_complete"])
        self.assertEqual(
            [item["claim_record_id"] for item in packet["claim_record_catalog"]],
            [self._record["record_id"]],
        )
        e2m_records = self._e2m_manifest["research_report"]["source_record_ids"]
        self.assertGreater(len(e2m_records), len(packet["claim_record_catalog"]))
        self.assertTrue(packet["content_unit_catalog"])
        self.assertTrue(packet["citation_catalog"])
        self.assertTrue(
            all(
                item["claim_record_id"] == self._record["record_id"]
                for item in packet["content_unit_catalog"]
            )
        )
        self.assertTrue(
            all(
                item["allowed_scope_item_ids"]
                for item in packet["source_artifact_catalog"]
            )
        )
        self.assertTrue(
            all(
                (self._source_root / item["artifact"]["relative_path"]).is_file()
                for item in packet["source_artifact_catalog"]
            )
        )
        aggregate_paths = {
            packet["source_artifacts"][key]["relative_path"]
            for key in (
                "claim_ledger_artifact",
                "e2m_manifest_artifact",
                "e2m_report_artifact",
            )
        }
        self.assertTrue(
            aggregate_paths.isdisjoint(
                item["artifact"]["relative_path"]
                for item in packet["source_artifact_catalog"]
            )
        )
        self.assertNotIn("coverage_row", packet["scope_source_catalog"][0])
        self.assertNotIn(
            "candidate_record_ids",
            json.dumps(packet["scope_source_catalog"], sort_keys=True),
        )

    def test_partial_packet_discloses_gaps_without_inventing_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            _, plan, _, matrix = _capture_and_adjudicate(
                root,
                task_id="report-writing-partial",
            )
            bundle = ResearchTaskReportWritingInputCapture(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).capture(
                task_id=plan.task_id,
                coverage_matrix_id=matrix.coverage_matrix_id,
            )
            packet = bundle.packet
            self.assertEqual(packet["writing_mode"], "PARTIAL")
            self.assertTrue(packet["coverage_gaps"])
            self.assertTrue(packet["required_coverage_gaps"])
            self.assertEqual(
                packet["writing_mode_reason_codes"],
                ["REQUIRED_SCOPE_OR_DELIVERY_NOT_SATISFIED"],
            )
            self.assertEqual(packet["e2m_source_status"], "ABSENT")
            self.assertIsNone(packet["source_artifacts"]["claim_ledger_artifact"])
            self.assertIsNone(packet["source_artifacts"]["e2m_manifest_artifact"])
            self.assertEqual(packet["claim_record_catalog"], [])
            self.assertEqual(packet["content_unit_catalog"], [])
            self.assertEqual(packet["citation_catalog"], [])
            self.assertTrue(packet["permissions"]["can_propose_partial_report"])
            self.assertFalse(packet["permissions"]["can_propose_complete_body"])

    def test_complete_mode_discloses_optional_gap_and_partial_mode_can_have_no_gap(
        self,
    ) -> None:
        coverage = copy.deepcopy(self._matrix.matrix)
        epoch = copy.deepcopy(self._epoch_source)
        contract = copy.deepcopy(self._contract_source)
        optional_scope = copy.deepcopy(contract["scope_items"][0])
        optional_scope.update(
            {
                "scope_item_id": "scope_eeeeeeeeeeeeeeee",
                "question_node_id": "optional-excluded-question",
                "question": "An optional excluded question.",
                "priority": "OPTIONAL",
                "disposition": "EXCLUDED",
                "inclusion_or_exclusion_reason": "Researcher excluded this optional scope.",
                "required_capability_classes": [],
                "required_delivery_item_ids": [],
                "expected_record_bindings": [],
                "researcher_confirmation_required": False,
            }
        )
        contract["scope_items"].append(optional_scope)
        optional_row = copy.deepcopy(coverage["scope_rows"][0])
        optional_row.update(
            {
                "scope_item_id": optional_scope["scope_item_id"],
                "question_node_id": optional_scope["question_node_id"],
                "question": optional_scope["question"],
                "priority": "OPTIONAL",
                "disposition": "EXCLUDED",
                "required_for_completion": False,
                "required_capability_classes": [],
                "work_node_evidence": [],
                "record_binding_assessments": [],
                "researcher_confirmation_required": False,
                "judgement": "UNSATISFIED",
                "reason_codes": ["EXCLUDED_BY_APPROVED_SCOPE"],
                "next_actions": [],
            }
        )
        coverage["scope_rows"].append(optional_row)
        coverage["scope_rows"].sort(key=lambda item: item["scope_item_id"])
        coverage["gaps"] = sorted(
            [
                *coverage["gaps"],
                f"scope:{optional_scope['scope_item_id']}:EXCLUDED_BY_APPROVED_SCOPE",
            ]
        )
        synthetic = ExecutionCoverageMatrixBundle(
            matrix=coverage,
            matrix_artifact=self._matrix.matrix_artifact,
            scope_record_links=self._matrix.scope_record_links,
            scope_record_link_artifacts=self._matrix.scope_record_link_artifacts,
            artifact_index=self._matrix.artifact_index,
            artifact_index_artifact=self._matrix.artifact_index_artifact,
        )
        def read_with_optional_scope(root, reference):
            frozen = {
                coverage["coverage_epoch_artifact"]["relative_path"]: epoch,
                epoch["delivery_scope"]["contract_artifact"]["relative_path"]: contract,
                epoch["claim_ledger_artifact"]["relative_path"]: self._ledger_source,
                epoch["e2m_source"]["report_json_artifact"][
                    "relative_path"
                ]: self._e2m_report_source,
            }
            return copy.deepcopy(frozen[reference["relative_path"]])

        with (
            patch.object(
                report_writing_module,
                "_read_reference_json",
                side_effect=read_with_optional_scope,
            ),
            patch.object(
                report_writing_module,
                "_resolve_reference",
                side_effect=lambda root, reference: root,
            ),
        ):
            packet = _build_packet(
                self._source_root,
                matrix=synthetic,
                captured_at_utc=(FIXED_NOW + timedelta(minutes=2)).isoformat(),
            )
        self.assertEqual(packet["writing_mode"], "COMPLETE_BODY")
        self.assertTrue(packet["coverage_gaps"])
        self.assertEqual(packet["required_coverage_gaps"], [])
        Draft202012Validator(
            json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "research_task_report_writing_packet.schema.json"
                ).read_text(encoding="utf-8")
            )
        ).validate(packet)

        partial_coverage = copy.deepcopy(coverage)
        partial_contract = copy.deepcopy(contract)
        partial_coverage["status"] = "READY_FOR_PARTIAL_REPORT_WRITING"
        partial_coverage["gaps"] = []
        partial_coverage["scope_rows"] = [copy.deepcopy(self._matrix.matrix["scope_rows"][0])]
        partial_contract["scope_items"] = [copy.deepcopy(contract["scope_items"][0])]
        partial_coverage["delivery_rows"][0]["required_for_completion"] = False
        partial_contract["delivery_items"][0]["required_for_task_completion"] = False
        partial_synthetic = ExecutionCoverageMatrixBundle(
            matrix=partial_coverage,
            matrix_artifact=self._matrix.matrix_artifact,
            scope_record_links=self._matrix.scope_record_links,
            scope_record_link_artifacts=self._matrix.scope_record_link_artifacts,
            artifact_index=self._matrix.artifact_index,
            artifact_index_artifact=self._matrix.artifact_index_artifact,
        )

        def read_with_no_required_delivery(root, reference):
            frozen = {
                coverage["coverage_epoch_artifact"]["relative_path"]: epoch,
                epoch["delivery_scope"]["contract_artifact"][
                    "relative_path"
                ]: partial_contract,
                epoch["claim_ledger_artifact"]["relative_path"]: self._ledger_source,
                epoch["e2m_source"]["report_json_artifact"][
                    "relative_path"
                ]: self._e2m_report_source,
            }
            return copy.deepcopy(frozen[reference["relative_path"]])

        with (
            patch.object(
                report_writing_module,
                "_read_reference_json",
                side_effect=read_with_no_required_delivery,
            ),
            patch.object(
                report_writing_module,
                "_resolve_reference",
                side_effect=lambda root, reference: root,
            ),
        ):
            partial_packet = _build_packet(
                self._source_root,
                matrix=partial_synthetic,
                captured_at_utc=(FIXED_NOW + timedelta(minutes=2)).isoformat(),
            )
        self.assertEqual(partial_packet["writing_mode"], "PARTIAL")
        self.assertEqual(partial_packet["coverage_gaps"], [])
        self.assertEqual(
            partial_packet["writing_mode_reason_codes"],
            ["NO_REQUIRED_DELIVERY_ITEMS"],
        )

    def test_report_schema_blocks_special_section_and_unbound_verbatim_bypass(
        self,
    ) -> None:
        body_validator = _schema_validator("bodyNarrativeUnit")
        valid = _narrative_unit()
        self.assertFalse(list(body_validator.iter_errors(valid)))

        disguised_conclusion = copy.deepcopy(valid)
        disguised_conclusion["section"] = "CONCLUSION"
        self.assertTrue(list(body_validator.iter_errors(disguised_conclusion)))

        unbound = copy.deepcopy(valid)
        unbound["source_scope_record_link_ids"] = []
        unbound["source_claim_record_ids"] = []
        unbound["source_content_unit_ids"] = []
        unbound["source_artifact_ids"] = []
        self.assertTrue(list(body_validator.iter_errors(unbound)))

        abstract_validator = _schema_validator("abstractNarrativeUnit")
        abstract = copy.deepcopy(valid)
        abstract["section"] = "ABSTRACT"
        self.assertFalse(list(abstract_validator.iter_errors(abstract)))

    def test_stale_e2m_is_disclosed_and_excluded_from_partial_sources(self) -> None:
        coverage = copy.deepcopy(self._matrix.matrix)
        epoch = copy.deepcopy(self._epoch_source)
        stale_epoch = copy.deepcopy(epoch)
        stale_epoch["e2m_matches_captured_ledger"] = False
        scope_id = coverage["scope_rows"][0]["scope_item_id"]
        reason = "LINKED_RECORD_MISSING_FROM_E2M_CONTENT"
        coverage["status"] = "READY_FOR_PARTIAL_REPORT_WRITING"
        coverage["permissions"]["ready_for_complete_report_writing"] = False
        coverage["permissions"]["ready_for_partial_report_writing"] = True
        coverage["scope_rows"][0]["judgement"] = "PARTIAL"
        coverage["scope_rows"][0]["reason_codes"] = [reason]
        coverage["scope_rows"][0]["next_actions"] = [
            "Reassemble E2m from the captured ClaimLedger before complete writing."
        ]
        for binding in coverage["scope_rows"][0]["record_binding_assessments"]:
            binding["e2m_content_record_ids"] = []
            binding["judgement"] = "PARTIAL"
            binding["reason_codes"] = [reason]
            binding["next_actions"] = list(coverage["scope_rows"][0]["next_actions"])
        coverage["gaps"] = [f"scope:{scope_id}:{reason}"]
        stale_links = []
        for link in self._matrix.scope_record_links:
            stale_link = copy.deepcopy(link)
            stale_link["record_content_index"] = None
            stale_links.append(stale_link)
        synthetic = ExecutionCoverageMatrixBundle(
            matrix=coverage,
            matrix_artifact=self._matrix.matrix_artifact,
            scope_record_links=tuple(stale_links),
            scope_record_link_artifacts=self._matrix.scope_record_link_artifacts,
            artifact_index=self._matrix.artifact_index,
            artifact_index_artifact=self._matrix.artifact_index_artifact,
        )
        def read_with_stale_e2m(root, reference):
            frozen = {
                coverage["coverage_epoch_artifact"]["relative_path"]: stale_epoch,
                stale_epoch["delivery_scope"]["contract_artifact"][
                    "relative_path"
                ]: self._contract_source,
                stale_epoch["claim_ledger_artifact"][
                    "relative_path"
                ]: self._ledger_source,
            }
            return copy.deepcopy(frozen[reference["relative_path"]])

        with (
            patch.object(
                report_writing_module,
                "_read_reference_json",
                side_effect=read_with_stale_e2m,
            ),
            patch.object(
                report_writing_module,
                "_resolve_reference",
                side_effect=lambda root, reference: root,
            ),
        ):
            packet = _build_packet(
                self._source_root,
                matrix=synthetic,
                captured_at_utc=(FIXED_NOW + timedelta(minutes=2)).isoformat(),
            )
        self.assertEqual(packet["writing_mode"], "PARTIAL")
        self.assertEqual(packet["e2m_source_status"], "STALE_LEDGER")
        self.assertIsNotNone(packet["source_artifacts"]["claim_ledger_artifact"])
        self.assertIsNone(packet["source_artifacts"]["e2m_manifest_artifact"])
        self.assertIsNone(packet["source_artifacts"]["e2m_report_artifact"])
        self.assertTrue(packet["claim_record_catalog"])
        self.assertEqual(packet["content_unit_catalog"], [])
        self.assertEqual(packet["citation_catalog"], [])
        Draft202012Validator(
            json.loads(
                (
                    PROJECT_ROOT
                    / "schemas"
                    / "research_task_report_writing_packet.schema.json"
                ).read_text(encoding="utf-8")
            )
        ).validate(packet)

    def test_two_scopes_do_not_receive_each_others_record_or_aggregate_artifacts(
        self,
    ) -> None:
        coverage = copy.deepcopy(self._matrix.matrix)
        epoch = copy.deepcopy(self._epoch_source)
        contract = copy.deepcopy(self._contract_source)
        ledger = copy.deepcopy(self._ledger_source)
        second_record = next(
            item
            for item in ledger["entries"]
            if item["claim_record_type"] == "ANALYSIS_RESULT"
        )
        e2m_index = {
            item["record_id"]: item for item in epoch["e2m_source"]["record_content_index"]
        }
        first_scope_id = coverage["scope_rows"][0]["scope_item_id"]
        second_scope_id = "scope_bbbbbbbbbbbbbbbb"
        second_link_id = "scope_record_link_bbbbbbbbbbbbbbbb"

        second_scope = copy.deepcopy(contract["scope_items"][0])
        second_binding = copy.deepcopy(second_scope["expected_record_bindings"][0])
        second_binding.update(
            {
                "claim_record_type": "ANALYSIS_RESULT",
                "producer_type": "WORK_NODE_COMPLETION",
                "question_node_id": "second-scope-question",
                "join_fields": [
                    "source_analysis_id",
                    "work_node_completion.analysis_id",
                ],
            }
        )
        second_scope.update(
            {
                "scope_item_id": second_scope_id,
                "question_node_id": "second-scope-question",
                "question": "A second independently linked analysis scope.",
                "priority": "OPTIONAL",
                "disposition": "INCLUDED",
                "inclusion_or_exclusion_reason": "Included as a separate optional scope.",
                "required_capability_classes": [],
                "required_delivery_item_ids": [],
                "expected_record_bindings": [second_binding],
                "researcher_confirmation_required": False,
            }
        )
        contract["scope_items"].append(second_scope)

        template_link = copy.deepcopy(self._matrix.scope_record_links[0])
        template_link.update(
            {
                "scope_record_link_id": second_link_id,
                "scope_item_id": second_scope_id,
                "question_node_id": second_scope["question_node_id"],
                "expected_record_binding": second_binding,
                "record_id": second_record["record_id"],
                "claim_record_type": second_record["claim_record_type"],
                "record_sha256": _sha256_value(second_record),
                "record_content_index": e2m_index[second_record["record_id"]],
            }
        )
        template_link["producer_proof"]["producer_manifest_artifact"] = second_record[
            "source_artifacts"
        ][0]
        template_link["producer_proof"]["work_node_completion_artifact"] = None
        second_link_ref = {
            "artifact_type": "research_task_scope_record_link",
            "relative_path": f"synthetic/{second_link_id}.json",
            "sha256": "b" * 64,
            "byte_size": 1,
            "media_type": "application/json",
        }

        second_row = copy.deepcopy(coverage["scope_rows"][0])
        binding_context = copy.deepcopy(second_row["record_binding_assessments"][0])
        binding_context.update(
            {
                "claim_record_type": "ANALYSIS_RESULT",
                "producer_type": "WORK_NODE_COMPLETION",
                "question_node_id": second_scope["question_node_id"],
                "required_min_count": 1,
                "join_fields": list(second_binding["join_fields"]),
                "candidate_record_ids": [second_record["record_id"]],
                "linked_record_ids": [second_record["record_id"]],
                "scope_record_link_ids": [second_link_id],
                "scope_record_link_artifacts": [second_link_ref],
                "matched_count": 1,
                "e2m_content_record_ids": [second_record["record_id"]],
                "judgement": "SATISFIED",
                "reason_codes": [],
                "next_actions": [],
            }
        )
        second_row.update(
            {
                "scope_item_id": second_scope_id,
                "question_node_id": second_scope["question_node_id"],
                "question": second_scope["question"],
                "priority": "OPTIONAL",
                "disposition": "INCLUDED",
                "required_for_completion": False,
                "required_capability_classes": [],
                "work_node_evidence": [],
                "record_binding_assessments": [binding_context],
                "researcher_confirmation_required": False,
                "judgement": "SATISFIED",
                "reason_codes": [],
                "next_actions": [],
            }
        )
        coverage["scope_rows"].append(second_row)
        coverage["scope_rows"].sort(key=lambda item: item["scope_item_id"])
        synthetic = ExecutionCoverageMatrixBundle(
            matrix=coverage,
            matrix_artifact=self._matrix.matrix_artifact,
            scope_record_links=(*self._matrix.scope_record_links, template_link),
            scope_record_link_artifacts=(
                *self._matrix.scope_record_link_artifacts,
                second_link_ref,
            ),
            artifact_index=self._matrix.artifact_index,
            artifact_index_artifact=self._matrix.artifact_index_artifact,
        )
        def read_with_second_scope(root, reference):
            frozen = {
                coverage["coverage_epoch_artifact"]["relative_path"]: epoch,
                epoch["delivery_scope"]["contract_artifact"]["relative_path"]: contract,
                epoch["claim_ledger_artifact"]["relative_path"]: ledger,
                epoch["e2m_source"]["report_json_artifact"][
                    "relative_path"
                ]: self._e2m_report_source,
            }
            return copy.deepcopy(frozen[reference["relative_path"]])

        def resolve_synthetic_link(root, reference):
            return root

        with (
            patch.object(
                report_writing_module,
                "_read_reference_json",
                side_effect=read_with_second_scope,
            ),
            patch.object(
                report_writing_module,
                "_resolve_reference",
                side_effect=resolve_synthetic_link,
            ),
        ):
            packet = _build_packet(
                self._source_root,
                matrix=synthetic,
                captured_at_utc=(FIXED_NOW + timedelta(minutes=2)).isoformat(),
            )
        self.assertEqual(len(packet["claim_record_catalog"]), 2)
        aggregate_paths = {
            packet["source_artifacts"][key]["relative_path"]
            for key in (
                "claim_ledger_artifact",
                "e2m_manifest_artifact",
                "e2m_report_artifact",
            )
        }
        self.assertTrue(
            aggregate_paths.isdisjoint(
                item["artifact"]["relative_path"]
                for item in packet["source_artifact_catalog"]
            )
        )
        first_scope_artifacts = set(
            next(
                item
                for item in packet["scope_source_catalog"]
                if item["scope_item_id"] == first_scope_id
            )["allowed_source_artifact_ids"]
        )
        first_record_id = self._record["record_id"]
        second_only_artifacts = {
            item["source_artifact_id"]
            for item in packet["source_artifact_catalog"]
            if second_record["record_id"] in item["source_claim_record_ids"]
            and first_record_id not in item["source_claim_record_ids"]
        }
        self.assertTrue(second_only_artifacts)
        self.assertTrue(second_only_artifacts.isdisjoint(first_scope_artifacts))

    def test_public_persist_rederives_and_rejects_scope_leakage(self) -> None:
        bundle = ResearchTaskReportWritingInputCapture(
            self._source_root,
            now=lambda: FIXED_NOW + timedelta(minutes=2),
        ).capture(
            task_id=SOURCE_TASK,
            coverage_matrix_id=self._matrix.coverage_matrix_id,
        )
        forged = copy.deepcopy(bundle.packet)
        unlinked = next(
            item
            for item in self._e2m_manifest["research_report"]["source_record_ids"]
            if item != self._record["record_id"]
        )
        forged["scope_source_catalog"][0]["allowed_claim_record_ids"].append(unlinked)
        with self.assertRaisesRegex(
            ResearchTaskReportWritingInputError,
            "deterministic source filtering",
        ):
            ResearchTaskReportWritingInputStore(self._source_root).persist(packet=forged)

    def test_public_persist_normalizes_artifact_index_credential_scan_error(
        self,
    ) -> None:
        packet = _build_packet(
            self._source_root,
            matrix=self._matrix,
            captured_at_utc=(FIXED_NOW + timedelta(minutes=2)).isoformat(),
        )
        with (
            patch.object(
                report_writing_module,
                "_reject_credentials",
                side_effect=[None, ExecutionCoverageEpochError("synthetic scan failure")],
            ),
            self.assertRaisesRegex(
                ResearchTaskReportWritingInputError,
                "Artifact Index failed credential scanning",
            ),
        ):
            ResearchTaskReportWritingInputStore(self._source_root).persist(packet=packet)

    def test_packet_tamper_symlink_and_permissions_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "runs"
            shutil.copytree(self._source_root, root)
            bundle = ResearchTaskReportWritingInputCapture(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).capture(
                task_id=SOURCE_TASK,
                coverage_matrix_id=self._matrix.coverage_matrix_id,
            )
            directory = (
                root
                / SOURCE_TASK
                / "task_completion"
                / "report_writing_inputs"
                / bundle.report_writing_packet_id
            )
            packet_path = directory / "research_task_report_writing_packet.json"
            packet_path.write_text(
                packet_path.read_text(encoding="utf-8").replace(
                    '"COMPLETE_BODY"', '"PARTIAL"', 1
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ResearchTaskReportWritingInputError):
                ResearchTaskReportWritingInputStore(root).load(
                    task_id=SOURCE_TASK,
                    report_writing_packet_id=bundle.report_writing_packet_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "runs"
            shutil.copytree(self._source_root, root)
            bundle = ResearchTaskReportWritingInputCapture(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).capture(
                task_id=SOURCE_TASK,
                coverage_matrix_id=self._matrix.coverage_matrix_id,
            )
            directory = (
                root
                / SOURCE_TASK
                / "task_completion"
                / "report_writing_inputs"
                / bundle.report_writing_packet_id
            )
            index_path = directory / "artifact_index.json"
            outside = root / "outside-e2p-index.json"
            index_path.rename(outside)
            index_path.symlink_to(outside)
            with self.assertRaises(ResearchTaskReportWritingInputError):
                ResearchTaskReportWritingInputStore(root).load(
                    task_id=SOURCE_TASK,
                    report_writing_packet_id=bundle.report_writing_packet_id,
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "runs"
            shutil.copytree(self._source_root, root)
            bundle = ResearchTaskReportWritingInputCapture(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).capture(
                task_id=SOURCE_TASK,
                coverage_matrix_id=self._matrix.coverage_matrix_id,
            )
            packet_path = (
                root
                / SOURCE_TASK
                / "task_completion"
                / "report_writing_inputs"
                / bundle.report_writing_packet_id
                / "research_task_report_writing_packet.json"
            )
            os.chmod(packet_path, 0o644)
            with self.assertRaises(ResearchTaskReportWritingInputError):
                ResearchTaskReportWritingInputStore(root).load(
                    task_id=SOURCE_TASK,
                    report_writing_packet_id=bundle.report_writing_packet_id,
                )

    def test_replan_makes_packet_stale_but_preserves_historical_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "runs"
            shutil.copytree(self._source_root, root)
            bundle = ResearchTaskReportWritingInputCapture(
                root,
                now=lambda: FIXED_NOW + timedelta(minutes=2),
            ).capture(
                task_id=SOURCE_TASK,
                coverage_matrix_id=self._matrix.coverage_matrix_id,
            )
            _revise(root, self._contract.delivery_scope_contract_id, self._plan)
            historical = ResearchTaskReportWritingInputStore(root).load(
                task_id=SOURCE_TASK,
                report_writing_packet_id=bundle.report_writing_packet_id,
            )
            self.assertEqual(historical.packet, bundle.packet)
            with self.assertRaisesRegex(
                ResearchTaskReportWritingInputStaleError,
                "no longer current",
            ):
                ResearchTaskReportWritingInputStore(root).verify_current(
                    task_id=SOURCE_TASK,
                    report_writing_packet_id=bundle.report_writing_packet_id,
                )

    def test_capture_rechecks_epoch_after_persist(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "runs"
            shutil.copytree(self._source_root, root)
            original_persist = ResearchTaskReportWritingInputStore.persist

            def persist_then_replan(store, *, packet):
                bundle = original_persist(store, packet=packet)
                _revise(root, self._contract.delivery_scope_contract_id, self._plan)
                return bundle

            with (
                patch.object(
                    ResearchTaskReportWritingInputStore,
                    "persist",
                    new=persist_then_replan,
                ),
                self.assertRaisesRegex(
                    ResearchTaskReportWritingInputStaleError,
                    "changed during input capture",
                ),
            ):
                ResearchTaskReportWritingInputCapture(
                    root,
                    now=lambda: FIXED_NOW + timedelta(minutes=2),
                ).capture(
                    task_id=SOURCE_TASK,
                    coverage_matrix_id=self._matrix.coverage_matrix_id,
                )

    def test_clock_and_schemas_fail_closed(self) -> None:
        with self.assertRaisesRegex(
            ResearchTaskReportWritingInputError,
            "precedes",
        ):
            ResearchTaskReportWritingInputCapture(
                self._source_root,
                now=lambda: datetime(2029, 1, 1, tzinfo=UTC),
            ).capture(
                task_id=SOURCE_TASK,
                coverage_matrix_id=self._matrix.coverage_matrix_id,
            )

        for name in (
            "research_task_report_writing_packet.schema.json",
            "research_task_report_writing_packet_artifact_index.schema.json",
            "research_task_report.schema.json",
        ):
            schema = json.loads((PROJECT_ROOT / "schemas" / name).read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator.check_schema(schema)


if __name__ == "__main__":
    unittest.main()
