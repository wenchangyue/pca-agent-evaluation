from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pca_research_agent.cli import main
from pca_research_agent.host_bridge import CodexHostBridge, E2oHostBridgeError
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicator,
    ExecutionCoverageMatrixStore,
)
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochCapture,
    ExecutionCoverageEpochStaleError,
    ExecutionCoverageEpochStore,
)
from tests.unit.test_cross_source_inference_admission import SOURCE_TASK
from tests.unit.test_delivery_scope_versioning import _approved_parent
from tests.unit.test_inference_hypothesis_report_consumption import _advance_ledger
from tests.unit.test_integrated_research_report_assembly import _approved_e2l
from tests.unit.test_integrated_research_report_assembly import _complete as _complete_e2m
from tests.unit.test_integrated_research_report_assembly import _prepared as _prepared_e2m
from tests.unit.test_plan_completion_inheritance import _complete_source, _revise


class E2oHostBridgeTests(unittest.TestCase):
    def test_capture_epoch_returns_compact_verified_product_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="e2o-host-positive",
                bind_contract=True,
            )

            with patch(
                "pca_research_agent.host_bridge.ExecutionCoverageEpochCapture",
                side_effect=lambda runs_root: ExecutionCoverageEpochCapture(
                    runs_root,
                    now=lambda: datetime(2040, 1, 1, tzinfo=UTC),
                ),
            ):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).capture_execution_coverage_epoch(
                    plan.task_id,
                    contract.delivery_scope_contract_id,
                )

            self.assertEqual(result["status"], "EXECUTION_COVERAGE_EPOCH_CAPTURED")
            self.assertEqual(result["task_id"], plan.task_id)
            self.assertEqual(
                result["delivery_scope_contract_id"],
                contract.delivery_scope_contract_id,
            )
            self.assertEqual(result["head_plan_id"], plan.plan_id)
            self.assertEqual(
                result["head_delivery_scope_alignment"],
                "EXACT_EVENT_BINDING",
            )
            self.assertEqual(result["current_verification"], "VERIFIED")
            self.assertIsNone(result["e2m_source"])
            self.assertIsNone(result["e2m_matches_captured_ledger"])
            self.assertTrue(
                result["permissions"]["can_build_execution_coverage_matrix"]
            )
            self.assertFalse(
                result["permissions"]["can_mark_research_task_complete"]
            )
            self.assertNotIn("plan_lineage", result)
            self.assertTrue(
                (
                    root / result["artifact_index_artifact"]["relative_path"]
                ).is_file()
            )
            loaded = ExecutionCoverageEpochStore(root).verify_current(
                task_id=plan.task_id,
                coverage_epoch_id=result["coverage_epoch_id"],
            )
            self.assertEqual(loaded.coverage_epoch_id, result["coverage_epoch_id"])

    def test_capture_epoch_fails_if_immediate_current_verification_fails(self) -> None:
        captured = SimpleNamespace(
            coverage_epoch_id="coverage_epoch_1111111111111111"
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "pca_research_agent.host_bridge.ExecutionCoverageEpochCapture",
                autospec=True,
            ) as capture_class,
            patch(
                "pca_research_agent.host_bridge.ExecutionCoverageEpochStore",
                autospec=True,
            ) as store_class,
        ):
            capture_class.return_value.capture.return_value = captured
            store_class.return_value.verify_current.side_effect = (
                ExecutionCoverageEpochStaleError("source changed after capture")
            )

            with self.assertRaisesRegex(
                E2oHostBridgeError,
                "source changed after capture",
            ) as raised:
                CodexHostBridge(
                    e2n_runs_root=Path(directory)
                ).capture_execution_coverage_epoch(
                    "task-a",
                    "delivery_scope_contract_1111111111111111",
                )

            self.assertIn(
                "coverage_epoch_1111111111111111",
                str(raised.exception),
            )

            store_class.return_value.verify_current.assert_called_once_with(
                task_id="task-a",
                coverage_epoch_id="coverage_epoch_1111111111111111",
            )

    def test_capture_epoch_maps_half_e2m_pair_to_domain_error(self) -> None:
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(
            E2oHostBridgeError,
            "supplied together",
        ):
            CodexHostBridge(
                e2n_runs_root=Path(directory)
            ).capture_execution_coverage_epoch(
                "task-a",
                "delivery_scope_contract_1111111111111111",
                "integrated_research_report_assembly_2222222222222222",
            )

    def test_capture_epoch_surfaces_real_stale_ledger_e2m_without_large_index(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root, source_manifest = _approved_e2l(Path(directory))
            workflow, prepared = _prepared_e2m(root, source_manifest)
            terminal, _ = _complete_e2m(workflow, prepared)
            e2m_manifest = terminal["integrated_research_report_manifest"]
            _advance_ledger(root)
            _, contract, _, plan, _, _ = _approved_parent(root, SOURCE_TASK)

            with patch(
                "pca_research_agent.host_bridge.ExecutionCoverageEpochCapture",
                side_effect=lambda runs_root: ExecutionCoverageEpochCapture(
                    runs_root,
                    now=lambda: datetime(2040, 1, 1, tzinfo=UTC),
                ),
            ):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).capture_execution_coverage_epoch(
                    plan.task_id,
                    contract.delivery_scope_contract_id,
                    str(e2m_manifest["workflow_id"]),
                    str(e2m_manifest["assembly_id"]),
                )

            self.assertFalse(result["e2m_matches_captured_ledger"])
            self.assertEqual(
                result["e2m_source"]["source_ledger_snapshot_id"],
                e2m_manifest["research_report"]["source_ledger"]["snapshot_id"],
            )
            self.assertEqual(
                result["e2m_source"]["source_record_count"],
                len(e2m_manifest["research_report"]["source_record_ids"]),
            )
            self.assertNotIn("record_content_index", result["e2m_source"])
            self.assertIn("treat that E2m report as stale", result["instructions"])

    def test_adjudicate_coverage_returns_compact_verified_product_result(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="e2o-host-coverage-positive",
                bind_contract=True,
            )
            epoch = ExecutionCoverageEpochCapture(
                root,
                now=lambda: datetime(2040, 1, 1, tzinfo=UTC),
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )

            adjudication_times = iter(
                (
                    datetime(2040, 1, 1, 0, 1, tzinfo=UTC),
                    datetime(2040, 1, 1, 0, 2, tzinfo=UTC),
                )
            )
            with patch(
                "pca_research_agent.host_bridge.ExecutionCoverageAdjudicator",
                side_effect=lambda runs_root: ExecutionCoverageAdjudicator(
                    runs_root,
                    now=lambda: next(adjudication_times),
                ),
            ):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).adjudicate_execution_coverage(
                    plan.task_id,
                    epoch.coverage_epoch_id,
                )
                recovered = CodexHostBridge(
                    e2n_runs_root=root
                ).adjudicate_execution_coverage(
                    plan.task_id,
                    epoch.coverage_epoch_id,
                )

            self.assertEqual(result["status"], "EXECUTION_COVERAGE_ADJUDICATED")
            self.assertEqual(result["task_id"], plan.task_id)
            self.assertEqual(result["coverage_epoch_id"], epoch.coverage_epoch_id)
            self.assertEqual(
                result["coverage_status"],
                "READY_FOR_PARTIAL_REPORT_WRITING",
            )
            self.assertEqual(result["current_verification"], "VERIFIED")
            self.assertEqual(
                recovered["coverage_matrix_id"],
                result["coverage_matrix_id"],
            )
            self.assertEqual(len(result["scope_adjudications"]), 1)
            self.assertEqual(len(result["delivery_adjudications"]), 1)
            self.assertFalse(
                result["permissions"]["can_mark_research_task_complete"]
            )
            self.assertNotIn("scope_rows", result)
            self.assertNotIn("delivery_rows", result)
            self.assertIn("REPLAN_REQUIRED or BLOCKED", result["instructions"])
            self.assertIn(
                "capture_research_task_report_writing_inputs",
                result["instructions"],
            )
            loaded = ExecutionCoverageMatrixStore(root).verify_current(
                task_id=plan.task_id,
                coverage_matrix_id=result["coverage_matrix_id"],
            )
            self.assertEqual(loaded.matrix["summary"], result["summary"])
            self.assertTrue(
                (root / result["matrix_artifact"]["relative_path"]).is_file()
            )
            self.assertTrue(
                (
                    root
                    / result["artifact_index_artifact"]["relative_path"]
                ).is_file()
            )
            self.assertFalse(
                Path(result["matrix_artifact"]["relative_path"]).is_absolute()
            )
            self.assertNotIn(
                "work_node_evidence",
                result["scope_adjudications"][0],
            )
            self.assertNotIn(
                "record_binding_assessments",
                result["scope_adjudications"][0],
            )
            self.assertEqual(
                result["scope_adjudications"][0]["matched_record_count"],
                len(
                    {
                        record_id
                        for binding in loaded.matrix["scope_rows"][0][
                            "record_binding_assessments"
                        ]
                        for record_id in binding["linked_record_ids"]
                    }
                ),
            )

    def test_adjudicate_coverage_preserves_persisted_id_on_real_stale_window(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract, plan, _, _ = _complete_source(
                root,
                task_id="e2o-host-coverage-stale-window",
                bind_contract=True,
            )
            epoch = ExecutionCoverageEpochCapture(
                root,
                now=lambda: datetime(2040, 1, 1, tzinfo=UTC),
            ).capture(
                task_id=plan.task_id,
                delivery_scope_contract_id=contract.delivery_scope_contract_id,
            )
            original_verify = ExecutionCoverageEpochStore(root).verify_current
            verification_count = 0

            def verify_with_drift(*, task_id: str, coverage_epoch_id: str):
                nonlocal verification_count
                verification_count += 1
                if verification_count == 2:
                    _revise(root, contract.delivery_scope_contract_id, plan)
                return original_verify(
                    task_id=task_id,
                    coverage_epoch_id=coverage_epoch_id,
                )

            with (
                patch(
                    "pca_research_agent.task_completion.adjudication."
                    "ExecutionCoverageEpochStore.verify_current",
                    side_effect=verify_with_drift,
                ),
                patch(
                    "pca_research_agent.host_bridge.ExecutionCoverageAdjudicator",
                    side_effect=lambda runs_root: ExecutionCoverageAdjudicator(
                        runs_root,
                        now=lambda: datetime(2040, 1, 1, 0, 1, tzinfo=UTC),
                    ),
                ),
                self.assertRaisesRegex(
                    E2oHostBridgeError,
                    "Persisted coverage_matrix_id=coverage_matrix_",
                ) as raised,
            ):
                CodexHostBridge(e2n_runs_root=root).adjudicate_execution_coverage(
                    plan.task_id,
                    epoch.coverage_epoch_id,
                )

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
            self.assertEqual(len(matrix_directories), 1)
            self.assertIn(matrix_directories[0].name, str(raised.exception))

    def test_adjudicate_coverage_sanitizes_raw_persistence_oserror(self) -> None:
        private_path = "/private/absolute/coverage-matrix.json"
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "pca_research_agent.host_bridge.ExecutionCoverageAdjudicator",
                autospec=True,
            ) as adjudicator,
        ):
            adjudicator.return_value.adjudicate.side_effect = OSError(
                13,
                "permission denied",
                private_path,
            )
            with self.assertRaisesRegex(
                E2oHostBridgeError,
                "could not persist its immutable bundle",
            ) as raised:
                CodexHostBridge(
                    e2n_runs_root=Path(directory)
                ).adjudicate_execution_coverage(
                    "task-a",
                    "coverage_epoch_1111111111111111",
                )

            self.assertNotIn(private_path, str(raised.exception))

    def test_adjudicate_coverage_counts_distinct_linked_records_and_preserves_block(
        self,
    ) -> None:
        artifact = {
            "artifact_type": "research_task_execution_coverage_matrix",
            "relative_path": "task-a/task_completion/coverage_matrices/matrix.json",
            "sha256": "0" * 64,
            "byte_size": 1,
            "media_type": "application/json",
        }
        matrix = {
            "task_id": "task-a",
            "coverage_matrix_id": "coverage_matrix_1111111111111111",
            "coverage_epoch_id": "coverage_epoch_2222222222222222",
            "delivery_scope_contract_id": "delivery_scope_contract_3333333333333333",
            "delivery_scope_version": 1,
            "head_plan_id": "plan_4444444444444444",
            "head_plan_version": 1,
            "status": "BLOCKED",
            "summary": {},
            "scope_rows": [
                {
                    "scope_item_id": "scope_5555555555555555",
                    "question_node_id": "question-a",
                    "required_for_completion": True,
                    "judgement": "PARTIAL",
                    "reason_codes": ["SYNTHETIC_BLOCK"],
                    "next_actions": ["REPLAN"],
                    "work_node_evidence": [],
                    "record_binding_assessments": [
                        {
                            "matched_count": 1,
                            "linked_record_ids": ["claim_record_6666666666666666"],
                        },
                        {
                            "matched_count": 1,
                            "linked_record_ids": ["claim_record_6666666666666666"],
                        },
                    ],
                }
            ],
            "delivery_rows": [
                {
                    "delivery_item_id": "delivery_7777777777777777",
                    "delivery_key": "synthetic-delivery",
                    "delivery_type": "SYNTHETIC",
                    "required_for_completion": True,
                    "judgement": "UNSATISFIED",
                    "reason_codes": ["SYNTHETIC_BLOCK"],
                    "next_actions": ["REPLAN"],
                }
            ],
            "gaps": ["scope:scope_5555555555555555:SYNTHETIC_BLOCK"],
            "evaluated_at_utc": "2040-01-01T00:00:00+00:00",
            "permissions": {
                "ready_for_complete_report_writing": False,
                "ready_for_partial_report_writing": False,
                "can_mark_research_task_complete": False,
                "hypothesis_validated": False,
                "causal_conclusion_authorized": False,
                "clinical_utility_authorized": False,
                "clinical_recommendation_authorized": False,
            },
        }
        bundle = SimpleNamespace(
            matrix=matrix,
            scope_record_links=(object(),),
            matrix_artifact=artifact,
            artifact_index_artifact={
                **artifact,
                "artifact_type": (
                    "research_task_execution_coverage_matrix_artifact_index"
                ),
            },
        )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "pca_research_agent.host_bridge.ExecutionCoverageAdjudicator",
                autospec=True,
            ) as adjudicator,
        ):
            adjudicator.return_value.adjudicate.return_value = bundle
            result = CodexHostBridge(
                e2n_runs_root=Path(directory)
            ).adjudicate_execution_coverage(
                "task-a",
                "coverage_epoch_2222222222222222",
            )

        self.assertEqual(result["coverage_status"], "BLOCKED")
        self.assertEqual(
            result["scope_adjudications"][0]["matched_record_count"],
            1,
        )
        self.assertFalse(
            result["permissions"]["ready_for_complete_report_writing"]
        )
        self.assertFalse(
            result["permissions"]["ready_for_partial_report_writing"]
        )


class E2oCliTests(unittest.TestCase):
    def test_capture_epoch_cli_passes_optional_e2m_pair(self) -> None:
        expected = {"status": "EXECUTION_COVERAGE_EPOCH_CAPTURED"}
        output = StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
            redirect_stdout(output),
        ):
            bridge.return_value.capture_execution_coverage_epoch.return_value = expected
            exit_code = main(
                [
                    "capture-execution-coverage-epoch",
                    "--task-id",
                    "task-a",
                    "--delivery-scope-contract-id",
                    "delivery_scope_contract_1111111111111111",
                    "--e2m-workflow-id",
                    "integrated_research_report_assembly_2222222222222222",
                    "--e2m-assembly-id",
                    "integrated_research_report_result_3333333333333333",
                    "--runs-root",
                    directory,
                    "--compact",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        bridge.assert_called_once_with(e2n_runs_root=Path(directory))
        bridge.return_value.capture_execution_coverage_epoch.assert_called_once_with(
            "task-a",
            "delivery_scope_contract_1111111111111111",
            "integrated_research_report_assembly_2222222222222222",
            "integrated_research_report_result_3333333333333333",
        )

    def test_capture_epoch_cli_rejects_half_e2m_pair_as_input_error(self) -> None:
        stderr = StringIO()
        with (
            patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            main(
                [
                    "capture-execution-coverage-epoch",
                    "--task-id",
                    "task-a",
                    "--delivery-scope-contract-id",
                    "delivery_scope_contract_1111111111111111",
                    "--e2m-workflow-id",
                    "integrated_research_report_assembly_2222222222222222",
                ]
            )

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("must be supplied together", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        bridge.assert_not_called()

    def test_capture_epoch_cli_reports_domain_error_without_traceback(self) -> None:
        stderr = StringIO()
        with (
            patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
            redirect_stderr(stderr),
        ):
            bridge.return_value.capture_execution_coverage_epoch.side_effect = (
                E2oHostBridgeError("approved contract is missing")
            )
            exit_code = main(
                [
                    "capture-execution-coverage-epoch",
                    "--task-id",
                    "task-a",
                    "--delivery-scope-contract-id",
                    "delivery_scope_contract_1111111111111111",
                ]
            )

        self.assertEqual(exit_code, 1)
        self.assertIn("approved contract is missing", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("usage:", stderr.getvalue())

    def test_capture_epoch_cli_does_not_swallow_programming_error(self) -> None:
        with patch(
            "pca_research_agent.cli.CodexHostBridge",
            autospec=True,
        ) as bridge:
            bridge.return_value.capture_execution_coverage_epoch.side_effect = TypeError(
                "programming defect"
            )
            with self.assertRaisesRegex(TypeError, "programming defect"):
                main(
                    [
                        "capture-execution-coverage-epoch",
                        "--task-id",
                        "task-a",
                        "--delivery-scope-contract-id",
                        "delivery_scope_contract_1111111111111111",
                    ]
                )

    def test_adjudicate_coverage_cli_passes_exact_epoch(self) -> None:
        expected = {"status": "EXECUTION_COVERAGE_ADJUDICATED"}
        output = StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
            redirect_stdout(output),
        ):
            bridge.return_value.adjudicate_execution_coverage.return_value = expected
            exit_code = main(
                [
                    "adjudicate-execution-coverage",
                    "--task-id",
                    "task-a",
                    "--coverage-epoch-id",
                    "coverage_epoch_1111111111111111",
                    "--runs-root",
                    directory,
                    "--compact",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        bridge.assert_called_once_with(e2n_runs_root=Path(directory))
        bridge.return_value.adjudicate_execution_coverage.assert_called_once_with(
            "task-a",
            "coverage_epoch_1111111111111111",
        )

    def test_adjudicate_coverage_cli_reports_domain_error_without_traceback(
        self,
    ) -> None:
        stderr = StringIO()
        with (
            patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
            redirect_stderr(stderr),
        ):
            bridge.return_value.adjudicate_execution_coverage.side_effect = (
                E2oHostBridgeError("coverage epoch is stale")
            )
            exit_code = main(
                [
                    "adjudicate-execution-coverage",
                    "--task-id",
                    "task-a",
                    "--coverage-epoch-id",
                    "coverage_epoch_1111111111111111",
                ]
            )

        self.assertEqual(exit_code, 1)
        self.assertIn("coverage epoch is stale", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("usage:", stderr.getvalue())

    def test_adjudicate_coverage_cli_does_not_swallow_programming_error(
        self,
    ) -> None:
        with patch(
            "pca_research_agent.cli.CodexHostBridge",
            autospec=True,
        ) as bridge:
            bridge.return_value.adjudicate_execution_coverage.side_effect = TypeError(
                "programming defect"
            )
            with self.assertRaisesRegex(TypeError, "programming defect"):
                main(
                    [
                        "adjudicate-execution-coverage",
                        "--task-id",
                        "task-a",
                        "--coverage-epoch-id",
                        "coverage_epoch_1111111111111111",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
