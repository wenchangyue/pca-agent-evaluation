"""Offline product stop from unified planning before public-data execution.

The decomposition Provider stages use deterministic local fixtures. Production
planning must stop before focused selection while DatasetPassport verification has
no registered implementation; no researcher decision can override that boundary.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.providers import OpenAIProviderConfig
from tests.unit.test_openai_research_planning_orchestration import (
    _FiveStageHarness,
    _orchestrator,
)


class OpenAIResearchPlanningHandoffSmokeTests(unittest.TestCase):
    def _run_planning(
        self,
        runs_root: Path,
        *,
        task_id: str,
    ) -> tuple[dict[str, object], _FiveStageHarness]:
        request = DispatchRequest(
            raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        harness = _FiveStageHarness()
        result = _orchestrator(
            runs_root,
            harness,
            use_synthetic_analysis_registry=False,
        ).run(
            request=request,
            dispatch=Dispatcher().dispatch(request),
            task_id=task_id,
            decomposition_attempt_label="attempt-1",
            focused_plan_attempt_label="attempt-1",
            config=OpenAIProviderConfig(),
        )
        return result, harness

    def test_public_data_planning_stops_before_focused_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runs_root = Path(directory) / "runs"
            task_id = "planning-handoff-success"
            planning, harness = self._run_planning(
                runs_root,
                task_id=task_id,
            )

            self.assertEqual(
                planning["status"],
                "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
            )
            self.assertEqual(len(harness.decomposition_calls), 3)
            self.assertEqual(len(harness.focused_calls), 0)
            self.assertEqual(
                planning["child_status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS",
            )
            self.assertEqual(
                planning["focused_plan"]["dataset_audit_verification_status"],
                "NOT_IMPLEMENTED",
            )
            self.assertFalse(planning["can_enter_researcher_decision"])
            self.assertFalse(planning["can_execute"])
            self.assertNotIn("focused_plan_candidate_id", planning)
            self.assertNotIn("focused_plan_review_receipt_id", planning)
            self.assertFalse((runs_root / task_id / "focused_plan_candidates").exists())
            self.assertFalse((runs_root / task_id / "focused_plan_reviews").exists())

    def test_researcher_decision_contract_is_never_exposed_while_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            runs_root = Path(directory) / "runs"
            task_id = "planning-handoff-fail-closed"
            planning, harness = self._run_planning(runs_root, task_id=task_id)
            self.assertEqual(len(harness.focused_calls), 0)
            self.assertFalse(planning["can_enter_researcher_decision"])
            self.assertNotIn("researcher_decision_contract", planning)
            self.assertNotIn("focused_plan_candidate_id", planning)


if __name__ == "__main__":
    unittest.main()
