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

from jsonschema import Draft202012Validator

from pca_research_agent.cli import main
from pca_research_agent.host_bridge import CodexHostBridge, E2pHostBridgeError
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicationStaleError,
)
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflow,
)
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputCapture,
    ResearchTaskReportWritingInputStaleError,
)
from tests.unit.test_research_task_report_validation import (
    TASK_ID,
    _packet,
    _report,
)
from tests.unit.test_research_task_report_workflow import (
    NOW,
    _decision,
    _review,
    _source_bundle,
)


class E2pHostBridgeTests(unittest.TestCase):
    def test_post_persist_stale_error_retains_packet_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = _packet()
            bundle = _source_bundle(root, packet)
            matrix = SimpleNamespace(
                matrix={
                    "task_id": TASK_ID,
                    "coverage_matrix_id": packet["coverage_matrix_id"],
                    "status": "READY_FOR_COMPLETE_REPORT_WRITING",
                    "evaluated_at_utc": "2030-01-02T00:01:00+00:00",
                },
                matrix_artifact={"sha256": "a" * 64},
                artifact_index_artifact={"sha256": "b" * 64},
            )
            capture = ResearchTaskReportWritingInputCapture(
                root,
                now=lambda: datetime(2030, 1, 2, 0, 2, tzinfo=UTC),
            )
            with (
                patch.object(
                    capture._matrices, "verify_current", autospec=True,
                ) as verify_matrix,
                patch(
                    "pca_research_agent.task_completion.report_writing."
                    "_derive_packet_or_raise",
                    return_value=packet,
                ),
                patch.object(capture._store, "exists", return_value=False),
                patch.object(capture._store, "persist", return_value=bundle),
            ):
                verify_matrix.side_effect = [
                    matrix,
                    ExecutionCoverageAdjudicationStaleError("source drift"),
                ]
                with self.assertRaisesRegex(
                    ResearchTaskReportWritingInputStaleError,
                    f"Persisted report_writing_packet_id={bundle.report_writing_packet_id}",
                ):
                    capture.capture(
                        task_id=TASK_ID,
                        coverage_matrix_id=packet["coverage_matrix_id"],
                    )
                self.assertEqual(verify_matrix.call_count, 2)
                capture._store.persist.assert_called_once_with(packet=packet)

    def test_capture_returns_verified_packet_contract_and_source_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = _packet()
            bundle = _source_bundle(root, packet)
            with (
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskReportWritingInputCapture",
                    autospec=True,
                ) as capture_class,
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskReportWritingInputStore",
                    autospec=True,
                ) as store_class,
            ):
                capture_class.return_value.capture.return_value = bundle
                store_class.return_value.verify_current.return_value = bundle
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).capture_research_task_report_writing_inputs(
                    TASK_ID,
                    packet["coverage_matrix_id"],
                )

            self.assertEqual(
                result["status"],
                "RESEARCH_TASK_REPORT_WRITING_INPUTS_CAPTURED",
            )
            self.assertEqual(result["writing_packet"], packet)
            self.assertEqual(result["current_verification"], "VERIFIED")
            self.assertEqual(result["source_counts"]["scope_sources"], 1)
            self.assertEqual(result["source_counts"]["claim_records"], 1)
            self.assertEqual(result["source_counts"]["content_units"], 1)
            self.assertEqual(result["source_counts"]["citations"], 1)
            self.assertEqual(result["source_counts"]["source_artifacts"], 2)
            self.assertEqual(
                result["report_contract"]["host_computed_fields"],
                ["report_id"],
            )
            self.assertEqual(
                result["report_contract"]["json_schema"]["title"],
                "Source-bound Full ResearchTask Report",
            )
            self.assertNotIn(
                "report_id",
                result["report_contract"]["json_schema"]["required"],
            )
            self.assertNotIn(
                "$id",
                result["report_contract"]["json_schema"],
            )
            Draft202012Validator.check_schema(
                result["report_contract"]["json_schema"]
            )
            self.assertFalse(
                result["permissions"]["can_mark_research_task_complete"]
            )
            capture_class.return_value.capture.assert_called_once_with(
                task_id=TASK_ID,
                coverage_matrix_id=packet["coverage_matrix_id"],
            )
            store_class.return_value.verify_current.assert_called_once_with(
                task_id=TASK_ID,
                report_writing_packet_id=packet["report_writing_packet_id"],
            )

    def test_host_runs_exact_report_workflow_and_returns_compact_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            packet = _packet()
            bundle = _source_bundle(root, packet)

            def load_source(task_id: str, packet_id: str, require_current: bool):
                self.assertEqual(task_id, TASK_ID)
                self.assertEqual(packet_id, bundle.report_writing_packet_id)
                self.assertIsInstance(require_current, bool)
                return bundle

            workflow = ResearchTaskReportWorkflow(
                root,
                now=lambda: NOW,
                source_loader=load_source,
            )
            report = _report(packet)
            report.pop("report_id")
            with (
                patch(
                    "pca_research_agent.host_bridge.ResearchTaskReportWorkflow",
                    return_value=workflow,
                ),
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskReportWritingInputStore",
                    autospec=True,
                ) as packet_store,
            ):
                packet_store.return_value.verify_current.return_value = bundle
                bridge = CodexHostBridge(e2n_runs_root=root)
                submitted = bridge.submit_research_task_report_proposal(
                    TASK_ID,
                    bundle.report_writing_packet_id,
                    "writer-a",
                    report,
                )
                reviewed = bridge.finalize_research_task_report_review(
                    TASK_ID,
                    submitted["workflow_id"],
                    _review(submitted["review_contract"]),
                )
                terminal = bridge.confirm_research_task_report_decision(
                    TASK_ID,
                    submitted["workflow_id"],
                    _decision(),
                )
                repeated_submit = bridge.submit_research_task_report_proposal(
                    TASK_ID,
                    bundle.report_writing_packet_id,
                    "writer-a",
                    report,
                )
                repeated_review = bridge.finalize_research_task_report_review(
                    TASK_ID,
                    submitted["workflow_id"],
                    _review(submitted["review_contract"]),
                )
                repeated_decision = bridge.confirm_research_task_report_decision(
                    TASK_ID,
                    submitted["workflow_id"],
                    _decision(),
                )

            self.assertRegex(
                submitted["proposal_report_id"],
                r"^research_task_report_[0-9a-f]{16}$",
            )
            self.assertNotIn("report_proposal", submitted)
            self.assertNotIn("proposal_semantic_check", submitted)
            self.assertEqual(
                submitted["independent_review_packet"]["report_proposal"][
                    "report_id"
                ],
                submitted["proposal_report_id"],
            )
            self.assertEqual(
                submitted["independent_review_packet"]["writing_packet"],
                packet,
            )
            self.assertEqual(
                reviewed["status"],
                "RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECISION_REQUIRED",
            )
            self.assertEqual(
                reviewed["researcher_decision_packet"]["independent_review"][
                    "action"
                ],
                "APPROVE",
            )
            self.assertEqual(
                terminal["status"],
                "FULL_RESEARCH_TASK_REPORT_APPROVED",
            )
            self.assertTrue(terminal["permissions"]["can_enter_e2q"])
            self.assertFalse(terminal["permissions"]["research_task_completed"])
            self.assertNotIn("research_task_report_manifest", terminal)
            self.assertNotIn("final_report", terminal)
            for field in (
                "report_json_artifact",
                "report_markdown_artifact",
                "final_semantic_check_artifact",
                "manifest_artifact",
                "artifact_index_artifact",
            ):
                self.assertTrue((root / terminal[field]["relative_path"]).is_file())
            self.assertIn("E2q", terminal["instructions"])
            for repeated in (
                repeated_submit,
                repeated_review,
                repeated_decision,
            ):
                self.assertEqual(repeated["workflow_id"], terminal["workflow_id"])
                self.assertEqual(repeated["result_id"], terminal["result_id"])
                self.assertEqual(repeated["final_report_id"], terminal["final_report_id"])

    def test_outer_capture_stale_retains_persisted_packet_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packet = _packet()
            bundle = _source_bundle(root, packet)
            with (
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskReportWritingInputCapture",
                    autospec=True,
                ) as capture_class,
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskReportWritingInputStore",
                    autospec=True,
                ) as store_class,
            ):
                capture_class.return_value.capture.return_value = bundle
                store_class.return_value.verify_current.side_effect = (
                    ResearchTaskReportWritingInputStaleError("outer source drift")
                )
                with self.assertRaisesRegex(
                    E2pHostBridgeError,
                    f"Persisted report_writing_packet_id={bundle.report_writing_packet_id}",
                ):
                    CodexHostBridge(
                        e2n_runs_root=root
                    ).capture_research_task_report_writing_inputs(
                        TASK_ID,
                        packet["coverage_matrix_id"],
                    )

    def test_blocked_terminal_is_compact_and_cannot_enter_e2q(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            packet = _packet()
            bundle = _source_bundle(root, packet)

            def load_source(task_id: str, packet_id: str, require_current: bool):
                self.assertEqual(task_id, TASK_ID)
                self.assertEqual(packet_id, bundle.report_writing_packet_id)
                self.assertIsInstance(require_current, bool)
                return bundle

            workflow = ResearchTaskReportWorkflow(
                root,
                now=lambda: NOW,
                source_loader=load_source,
            )
            report = _report(packet)
            report.pop("report_id")
            with (
                patch(
                    "pca_research_agent.host_bridge.ResearchTaskReportWorkflow",
                    return_value=workflow,
                ),
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskReportWritingInputStore",
                    autospec=True,
                ) as packet_store,
            ):
                packet_store.return_value.verify_current.return_value = bundle
                bridge = CodexHostBridge(e2n_runs_root=root)
                submitted = bridge.submit_research_task_report_proposal(
                    TASK_ID,
                    bundle.report_writing_packet_id,
                    "writer-a",
                    report,
                )
                bridge.finalize_research_task_report_review(
                    TASK_ID,
                    submitted["workflow_id"],
                    _review(submitted["review_contract"], action="BLOCK"),
                )
                terminal = bridge.confirm_research_task_report_decision(
                    TASK_ID,
                    submitted["workflow_id"],
                    _decision(action="REJECT"),
                )

            self.assertEqual(terminal["status"], "BLOCKED")
            self.assertFalse(terminal["permissions"]["can_enter_e2q"])
            self.assertIsNone(terminal["final_report_id"])
            self.assertIsNone(terminal["report_json_artifact"])
            self.assertIsNone(terminal["report_markdown_artifact"])
            self.assertIsNone(terminal["final_semantic_check_artifact"])
            self.assertIn("cannot enter E2q", terminal["instructions"])

    def test_submit_post_persist_stale_retains_workflow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            packet = _packet()
            bundle = _source_bundle(root, packet)

            def load_source(task_id: str, packet_id: str, require_current: bool):
                self.assertEqual(task_id, TASK_ID)
                self.assertEqual(packet_id, bundle.report_writing_packet_id)
                self.assertIsInstance(require_current, bool)
                return bundle

            workflow = ResearchTaskReportWorkflow(
                root,
                now=lambda: NOW,
                source_loader=load_source,
            )
            report = _report(packet)
            report.pop("report_id")
            with (
                patch(
                    "pca_research_agent.host_bridge.ResearchTaskReportWorkflow",
                    return_value=workflow,
                ),
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskReportWritingInputStore",
                    autospec=True,
                ) as packet_store,
            ):
                packet_store.return_value.verify_current.side_effect = (
                    ResearchTaskReportWritingInputStaleError("outer source drift")
                )
                with self.assertRaisesRegex(
                    E2pHostBridgeError,
                    r"Persisted workflow_id=research_task_report_workflow_[0-9a-f]{16}",
                ):
                    CodexHostBridge(
                        e2n_runs_root=root
                    ).submit_research_task_report_proposal(
                        TASK_ID,
                        bundle.report_writing_packet_id,
                        "writer-a",
                        report,
                    )

    def test_supplied_wrong_report_id_and_raw_oserror_are_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = _report(_packet())
            report["report_id"] = "research_task_report_ffffffffffffffff"
            with self.assertRaisesRegex(
                E2pHostBridgeError,
                "differs from canonical report content",
            ):
                CodexHostBridge(
                    e2n_runs_root=Path(directory)
                ).submit_research_task_report_proposal(
                    TASK_ID,
                    "report_writing_packet_1111111111111111",
                    "writer-a",
                    report,
                )

        private_path = "/private/absolute/e2p-packet.json"
        with (
            tempfile.TemporaryDirectory() as directory,
            patch(
                "pca_research_agent.host_bridge."
                "ResearchTaskReportWritingInputCapture",
                autospec=True,
            ) as capture_class,
        ):
            capture_class.return_value.capture.side_effect = OSError(
                13,
                "permission denied",
                private_path,
            )
            with self.assertRaisesRegex(
                E2pHostBridgeError,
                "could not persist its immutable bundle",
            ) as raised:
                CodexHostBridge(
                    e2n_runs_root=Path(directory)
                ).capture_research_task_report_writing_inputs(
                    "task-a",
                    "coverage_matrix_1111111111111111",
                )
            self.assertNotIn(private_path, str(raised.exception))


class E2pCliTests(unittest.TestCase):
    def test_four_cli_commands_forward_exact_inputs(self) -> None:
        expected = {"status": "OK"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_file = root / "report.json"
            review_file = root / "review.json"
            decision_file = root / "decision.json"
            report = {"schema_version": "1.0.0"}
            review = {"reviewer_id": "reviewer-b"}
            decision = {"researcher_id": "researcher-c"}
            report_file.write_text(json.dumps(report), encoding="utf-8")
            review_file.write_text(json.dumps(review), encoding="utf-8")
            decision_file.write_text(json.dumps(decision), encoding="utf-8")

            commands = (
                (
                    [
                        "capture-report-writing-inputs",
                        "--task-id",
                        "task-a",
                        "--coverage-matrix-id",
                        "coverage_matrix_1111111111111111",
                    ],
                    "capture_research_task_report_writing_inputs",
                    (
                        "task-a",
                        "coverage_matrix_1111111111111111",
                    ),
                ),
                (
                    [
                        "submit-research-task-report",
                        "--task-id",
                        "task-a",
                        "--report-writing-packet-id",
                        "report_writing_packet_1111111111111111",
                        "--proposer-id",
                        "writer-a",
                        "--report-file",
                        str(report_file),
                    ],
                    "submit_research_task_report_proposal",
                    (
                        "task-a",
                        "report_writing_packet_1111111111111111",
                        "writer-a",
                        report,
                    ),
                ),
                (
                    [
                        "review-research-task-report",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "research_task_report_workflow_1111111111111111",
                        "--review-file",
                        str(review_file),
                    ],
                    "finalize_research_task_report_review",
                    (
                        "task-a",
                        "research_task_report_workflow_1111111111111111",
                        review,
                    ),
                ),
                (
                    [
                        "decide-research-task-report",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "research_task_report_workflow_1111111111111111",
                        "--decision-file",
                        str(decision_file),
                    ],
                    "confirm_research_task_report_decision",
                    (
                        "task-a",
                        "research_task_report_workflow_1111111111111111",
                        decision,
                    ),
                ),
            )
            for arguments, method_name, expected_call in commands:
                with self.subTest(command=arguments[0]):
                    output = StringIO()
                    with (
                        patch(
                            "pca_research_agent.cli.CodexHostBridge",
                            autospec=True,
                        ) as bridge,
                        redirect_stdout(output),
                    ):
                        getattr(bridge.return_value, method_name).return_value = expected
                        exit_code = main(
                            [*arguments, "--runs-root", directory, "--compact"]
                        )
                    self.assertEqual(exit_code, 0)
                    self.assertEqual(json.loads(output.getvalue()), expected)
                    bridge.assert_called_once_with(e2n_runs_root=Path(directory))
                    getattr(bridge.return_value, method_name).assert_called_once_with(
                        *expected_call
                    )

    def test_cli_maps_domain_and_json_input_errors_without_traceback(self) -> None:
        stderr = StringIO()
        with (
            patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
            redirect_stderr(stderr),
        ):
            bridge.return_value.capture_research_task_report_writing_inputs.side_effect = (
                E2pHostBridgeError("coverage matrix is stale")
            )
            exit_code = main(
                [
                    "capture-report-writing-inputs",
                    "--task-id",
                    "task-a",
                    "--coverage-matrix-id",
                    "coverage_matrix_1111111111111111",
                ]
            )
        self.assertEqual(exit_code, 1)
        self.assertIn("coverage matrix is stale", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            valid = root / "valid.json"
            valid.write_text("{}", encoding="utf-8")
            domain_commands = (
                (
                    "submit_research_task_report_proposal",
                    [
                        "submit-research-task-report",
                        "--task-id",
                        "task-a",
                        "--report-writing-packet-id",
                        "report_writing_packet_1111111111111111",
                        "--proposer-id",
                        "writer-a",
                        "--report-file",
                        str(valid),
                    ],
                ),
                (
                    "finalize_research_task_report_review",
                    [
                        "review-research-task-report",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "research_task_report_workflow_1111111111111111",
                        "--review-file",
                        str(valid),
                    ],
                ),
                (
                    "confirm_research_task_report_decision",
                    [
                        "decide-research-task-report",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "research_task_report_workflow_1111111111111111",
                        "--decision-file",
                        str(valid),
                    ],
                ),
            )
            for method_name, arguments in domain_commands:
                with self.subTest(command=arguments[0]):
                    stderr = StringIO()
                    with (
                        patch(
                            "pca_research_agent.cli.CodexHostBridge",
                            autospec=True,
                        ) as bridge,
                        redirect_stderr(stderr),
                    ):
                        getattr(bridge.return_value, method_name).side_effect = (
                            E2pHostBridgeError("E2p domain failure")
                        )
                        exit_code = main(arguments)
                    self.assertEqual(exit_code, 1)
                    self.assertIn("E2p domain failure", stderr.getvalue())
                    self.assertNotIn("Traceback", stderr.getvalue())

            malformed = Path(directory) / "report.json"
            malformed.write_text("[]", encoding="utf-8")
            stderr = StringIO()
            with (
                patch(
                    "pca_research_agent.cli.CodexHostBridge",
                    autospec=True,
                ) as bridge,
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as raised,
            ):
                main(
                    [
                        "submit-research-task-report",
                        "--task-id",
                        "task-a",
                        "--report-writing-packet-id",
                        "report_writing_packet_1111111111111111",
                        "--proposer-id",
                        "writer-a",
                        "--report-file",
                        str(malformed),
                    ]
                )
            self.assertEqual(raised.exception.code, 2)
            self.assertNotIn("Traceback", stderr.getvalue())
            bridge.assert_not_called()

    def test_cli_does_not_swallow_programming_error(self) -> None:
        with patch(
            "pca_research_agent.cli.CodexHostBridge",
            autospec=True,
        ) as bridge:
            bridge.return_value.capture_research_task_report_writing_inputs.side_effect = (
                TypeError("programming defect")
            )
            with self.assertRaisesRegex(TypeError, "programming defect"):
                main(
                    [
                        "capture-report-writing-inputs",
                        "--task-id",
                        "task-a",
                        "--coverage-matrix-id",
                        "coverage_matrix_1111111111111111",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
