from __future__ import annotations

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pca_research_agent.cli import main
from pca_research_agent.task_completion.terminal import (
    ResearchTaskTerminalDecisionError,
)


class ResearchTaskTerminalCliTests(unittest.TestCase):
    def test_prepare_task_terminal_passes_exact_source_identities(self) -> None:
        expected = {"status": "RESEARCH_TASK_TERMINAL_DECISION_REQUIRED"}
        output = StringIO()
        with (
            TemporaryDirectory() as directory,
            patch(
                "pca_research_agent.cli.ResearchTaskTerminalDecisionWorkflow",
                autospec=True,
            ) as workflow_class,
            redirect_stdout(output),
        ):
            workflow_class.return_value.prepare.return_value = expected
            exit_code = main(
                [
                    "prepare-task-terminal",
                    "--task-id",
                    "task-a",
                    "--coverage-matrix-id",
                    "coverage_matrix_1111111111111111",
                    "--report-workflow-id",
                    "research_task_report_workflow_2222222222222222",
                    "--report-result-id",
                    "research_task_report_result_3333333333333333",
                    "--runs-root",
                    directory,
                    "--compact",
                ]
            )
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        workflow_class.assert_called_once_with(Path(directory))
        workflow_class.return_value.prepare.assert_called_once_with(
            task_id="task-a",
            coverage_matrix_id="coverage_matrix_1111111111111111",
            report_workflow_id="research_task_report_workflow_2222222222222222",
            report_result_id="research_task_report_result_3333333333333333",
        )

    def test_decide_task_terminal_loads_researcher_decision_object(self) -> None:
        expected = {"status": "ACTIVE", "terminal_created": False}
        decision = {
            "researcher_id": "researcher-a",
            "action": "CONTINUE_OR_REPLAN",
            "confirmed_exact_sources_and_contract": True,
            "confirmed_effect_for_this_contract_version": True,
            "confirmed_report_status_gaps_and_limits": False,
            "confirmed_retry_exhausted": False,
            "confirmed_no_viable_alternative": False,
            "confirmed_no_acceptable_partial_deliverable": False,
            "decision_reason": "More execution is required.",
        }
        output = StringIO()
        with TemporaryDirectory() as directory:
            decision_path = Path(directory) / "decision.json"
            decision_path.write_text(json.dumps(decision), encoding="utf-8")
            with (
                patch(
                    "pca_research_agent.cli.ResearchTaskTerminalDecisionWorkflow",
                    autospec=True,
                ) as workflow_class,
                redirect_stdout(output),
            ):
                workflow_class.return_value.decide.return_value = expected
                exit_code = main(
                    [
                        "decide-task-terminal",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "research_task_completion_workflow_1111111111111111",
                        "--decision-file",
                        str(decision_path),
                        "--runs-root",
                        directory,
                        "--compact",
                    ]
                )
        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        workflow_class.assert_called_once_with(Path(directory))
        workflow_class.return_value.decide.assert_called_once_with(
            task_id="task-a",
            workflow_id="research_task_completion_workflow_1111111111111111",
            researcher_decision=decision,
        )

    def test_prepare_task_terminal_rejects_half_report_identity_cleanly(self) -> None:
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            main(
                [
                    "prepare-task-terminal",
                    "--task-id",
                    "task-a",
                    "--coverage-matrix-id",
                    "coverage_matrix_1111111111111111",
                    "--report-workflow-id",
                    "research_task_report_workflow_2222222222222222",
                ]
            )
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("must be supplied together", stderr.getvalue())

    def test_prepare_task_terminal_requires_one_report_mode(self) -> None:
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            main(
                [
                    "prepare-task-terminal",
                    "--task-id",
                    "task-a",
                    "--coverage-matrix-id",
                    "coverage_matrix_1111111111111111",
                ]
            )
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("choose exactly one E2q report mode", stderr.getvalue())

    def test_prepare_task_terminal_reports_domain_error_without_traceback(self) -> None:
        stderr = StringIO()
        with (
            TemporaryDirectory() as directory,
            patch(
                "pca_research_agent.cli.ResearchTaskTerminalDecisionWorkflow",
                autospec=True,
            ) as workflow_class,
            redirect_stderr(stderr),
        ):
            workflow_class.return_value.prepare.side_effect = (
                ResearchTaskTerminalDecisionError("coverage source is stale")
            )
            exit_code = main(
                [
                    "prepare-task-terminal",
                    "--task-id",
                    "task-a",
                    "--coverage-matrix-id",
                    "coverage_matrix_1111111111111111",
                    "--confirm-no-approved-e2p-report",
                    "--runs-root",
                    directory,
                ]
            )
        self.assertEqual(exit_code, 1)
        self.assertIn("coverage source is stale", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("usage:", stderr.getvalue())

    def test_decide_task_terminal_reports_malformed_json_without_traceback(self) -> None:
        stderr = StringIO()
        with TemporaryDirectory() as directory:
            decision_path = Path(directory) / "decision.json"
            decision_path.write_text("{", encoding="utf-8")
            with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                main(
                    [
                        "decide-task-terminal",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "research_task_completion_workflow_1111111111111111",
                        "--decision-file",
                        str(decision_path),
                        "--runs-root",
                        directory,
                    ]
                )
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("Cannot read E2q researcher decision JSON", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_decide_task_terminal_returns_one_for_domain_failure(self) -> None:
        decision = {
            "researcher_id": "researcher-a",
            "action": "CONTINUE_OR_REPLAN",
            "confirmed_exact_sources_and_contract": True,
            "confirmed_effect_for_this_contract_version": True,
            "confirmed_report_status_gaps_and_limits": False,
            "confirmed_retry_exhausted": False,
            "confirmed_no_viable_alternative": False,
            "confirmed_no_acceptable_partial_deliverable": False,
            "decision_reason": "More execution is required.",
        }
        stderr = StringIO()
        with TemporaryDirectory() as directory:
            decision_path = Path(directory) / "decision.json"
            decision_path.write_text(json.dumps(decision), encoding="utf-8")
            with (
                patch(
                    "pca_research_agent.cli.ResearchTaskTerminalDecisionWorkflow",
                    autospec=True,
                ) as workflow_class,
                redirect_stderr(stderr),
            ):
                workflow_class.return_value.decide.side_effect = (
                    ResearchTaskTerminalDecisionError("task already has a terminal")
                )
                exit_code = main(
                    [
                        "decide-task-terminal",
                        "--task-id",
                        "task-a",
                        "--workflow-id",
                        "research_task_completion_workflow_1111111111111111",
                        "--decision-file",
                        str(decision_path),
                        "--runs-root",
                        directory,
                    ]
                )
        self.assertEqual(exit_code, 1)
        self.assertIn("task already has a terminal", stderr.getvalue())
        self.assertNotIn("usage:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
