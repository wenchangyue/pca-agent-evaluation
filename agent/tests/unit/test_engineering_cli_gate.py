from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError
from pca_research_agent.analysis.spop_erg import (
    _validate_execution_context as validate_spop_execution_context,
)
from pca_research_agent.analysis.tp53_pfs import (
    _validate_execution_context as validate_tp53_execution_context,
)
from pca_research_agent.cli import main as cli_main

ENGINEERING_CONTEXT = {
    "execution_mode": "ENGINEERING_ONLY",
    "product_entry": False,
    "dataset_audit_verification_status": "NOT_IMPLEMENTED",
}


class _FakeWorkflow:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def run(self, **kwargs: object) -> dict[str, object]:
        self.calls.append(dict(kwargs))
        return {"status": "SCIENTIFIC_REVIEW_REQUIRED"}


class _FakeAnalysisRegistry:
    def __init__(self, workflow: _FakeWorkflow) -> None:
        self._workflow = workflow

    @staticmethod
    def cli_names() -> tuple[str, ...]:
        return ("fixture-workflow",)

    def by_cli_name(self, cli_name: str) -> SimpleNamespace:
        if cli_name != "fixture-workflow":
            raise AssertionError(cli_name)
        return SimpleNamespace(factory=lambda: self._workflow)


class EngineeringCliGateTests(unittest.TestCase):
    def test_run_analysis_refuses_before_workflow_without_acknowledgement(
        self,
    ) -> None:
        workflow = _FakeWorkflow()
        registry = _FakeAnalysisRegistry(workflow)
        stderr = io.StringIO()
        with (
            patch(
                "pca_research_agent.cli.AnalysisWorkflowRegistry",
                return_value=registry,
            ),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as caught,
        ):
            cli_main(
                (
                    "run-analysis",
                    "fixture-workflow",
                    "--task-id",
                    "engineering-cli-block",
                )
            )

        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(workflow.calls, [])
        self.assertIn("ENGINEERING_ONLY", stderr.getvalue())

    def test_run_analysis_persists_exact_engineering_context(self) -> None:
        workflow = _FakeWorkflow()
        registry = _FakeAnalysisRegistry(workflow)
        stdout = io.StringIO()
        with (
            patch(
                "pca_research_agent.cli.AnalysisWorkflowRegistry",
                return_value=registry,
            ),
            redirect_stdout(stdout),
        ):
            exit_code = cli_main(
                (
                    "run-analysis",
                    "fixture-workflow",
                    "--task-id",
                    "engineering-cli-allowed",
                    "--engineering-only",
                    "--compact",
                )
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(
            workflow.calls[0]["execution_context"],
            ENGINEERING_CONTEXT,
        )
        self.assertEqual(
            json.loads(stdout.getvalue())["status"],
            "SCIENTIFIC_REVIEW_REQUIRED",
        )

    def test_optional_verifier_also_requires_engineering_acknowledgement(
        self,
    ) -> None:
        workflow = _FakeWorkflow()
        registry = _FakeAnalysisRegistry(workflow)
        stderr = io.StringIO()
        with (
            patch(
                "pca_research_agent.cli.AnalysisWorkflowRegistry",
                return_value=registry,
            ),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as caught,
        ):
            cli_main(
                (
                    "run-optional-cox-verifier",
                    "--task-id",
                    "engineering-verifier-block",
                    "--analysis-id",
                    "analysis_0000000000000000",
                )
            )

        self.assertEqual(caught.exception.code, 2)
        self.assertIn("ENGINEERING_ONLY", stderr.getvalue())

    def test_workflows_reject_forged_engineering_context(self) -> None:
        self.assertEqual(
            validate_spop_execution_context(ENGINEERING_CONTEXT),
            ENGINEERING_CONTEXT,
        )
        self.assertEqual(
            validate_tp53_execution_context(ENGINEERING_CONTEXT),
            ENGINEERING_CONTEXT,
        )
        for validate in (
            validate_spop_execution_context,
            validate_tp53_execution_context,
        ):
            with self.subTest(validate=validate.__module__), self.assertRaisesRegex(
                AnalysisWorkflowError,
                "exact ENGINEERING_ONLY contract",
            ):
                validate(
                    {
                        **ENGINEERING_CONTEXT,
                        "product_entry": True,
                    }
                )


if __name__ == "__main__":
    unittest.main()
