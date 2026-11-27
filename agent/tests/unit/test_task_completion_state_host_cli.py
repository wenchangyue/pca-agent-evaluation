from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pca_research_agent.cli import main
from pca_research_agent.host_bridge import (
    CodexHostBridge,
    TaskCompletionStateHostBridgeError,
)
from pca_research_agent.task_completion.current_state import (
    ResearchTaskCompletionStateError,
)


class TaskCompletionStateHostTests(unittest.TestCase):
    def test_host_returns_read_only_not_started_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            before = tuple(root.rglob("*"))

            result = CodexHostBridge(
                e2n_runs_root=root
            ).get_research_task_completion_state("task-host-empty")

            after = tuple(root.rglob("*"))

        self.assertEqual(result["status"], "NOT_STARTED")
        self.assertEqual(result["next_action"], "PROPOSE_INITIAL_DELIVERY_SCOPE")
        self.assertEqual(result["schema_version"], "1.1.0")
        self.assertIsNone(result["upstream_frontier"])
        self.assertEqual(before, after)

    def test_host_converts_domain_error_and_removes_runs_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            with (
                patch(
                    "pca_research_agent.host_bridge."
                    "ResearchTaskCompletionStateResolver.discover",
                    side_effect=ResearchTaskCompletionStateError(
                        f"inventory failed at {root / 'task-a' / 'secret.json'}"
                    ),
                ),
                self.assertRaises(TaskCompletionStateHostBridgeError) as raised,
            ):
                CodexHostBridge(
                    e2n_runs_root=root
                ).get_research_task_completion_state("task-a")

        self.assertNotIn(str(root), str(raised.exception))
        self.assertIn("task-a/secret.json", str(raised.exception))


class TaskCompletionStateCliTests(unittest.TestCase):
    def test_cli_prints_compact_current_state(self) -> None:
        expected = {
            "status": "COVERAGE_EPOCH_REQUIRED",
            "next_action": "CAPTURE_EXECUTION_COVERAGE_EPOCH",
        }
        output = StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                CodexHostBridge,
                "get_research_task_completion_state",
                return_value=expected,
            ) as discover,
            redirect_stdout(output),
        ):
            exit_code = main(
                [
                    "task-completion-state",
                    "--task-id",
                    "task-a",
                    "--runs-root",
                    directory,
                    "--compact",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), expected)
        discover.assert_called_once_with("task-a")

    def test_cli_returns_one_for_domain_failure_without_traceback(self) -> None:
        stderr = StringIO()
        with (
            patch.object(
                CodexHostBridge,
                "get_research_task_completion_state",
                side_effect=TaskCompletionStateHostBridgeError(
                    "ambiguous current epoch"
                ),
            ),
            redirect_stderr(stderr),
        ):
            exit_code = main(
                [
                    "task-completion-state",
                    "--task-id",
                    "task-a",
                ]
            )

        self.assertEqual(exit_code, 1)
        self.assertIn("ambiguous current epoch", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        self.assertNotIn("usage:", stderr.getvalue())

    def test_cli_rejects_missing_task_identity_as_input_error(self) -> None:
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
            main(["task-completion-state"])

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--task-id", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
