from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.focus_orchestration import (
    OpenAIFocusedPlanOrchestrator,
)
from pca_research_agent.planning.focus_store import FocusedPlanEntryStore
from pca_research_agent.providers import (
    OpenAIFocusedPlanReviewClient,
    OpenAIFocusedPlanSelectionClient,
    OpenAIProviderConfig,
)
from tests.fixtures.non_recipe_registry import legacy_registries
from tests.unit.test_focused_plan_compiler import (
    _ApprovingReviewClient,
    _persist_source,
    _source,
    _survival_node,
)
from tests.unit.test_openai_focused_plan_selection_provider import (
    SCHEMA_ROOT,
    _FakeResponse,
    _selection,
)


class _DynamicResponses:
    def __init__(self, harness: _ProviderHarness, stage: str) -> None:
        self._harness = harness
        self._stage = stage

    def create(self, **kwargs: object) -> object:
        self._harness.calls.append((self._stage, dict(kwargs)))
        if self._stage == "selection":
            output = _selection(self._harness.node_id)
        else:
            sent = json.loads(kwargs["input"][0]["content"][0]["text"])  # type: ignore[index]
            output = _ApprovingReviewClient(
                summary="The limited focus and all visible omissions are approved."
            ).review_question_graph(
                {"research_question_graph": sent["research_question_graph"]}
            )
            if self._harness.revise_review:
                output["overall_recommendation"] = "REVISE"
                output["node_reviews"][0]["verdict"] = "REVISE"
                output["node_reviews"][0]["revised_question"] = (
                    "Narrow the focused endpoint before execution."
                )
                output["revision_instructions"] = [
                    "Return to focused selection and narrow the endpoint."
                ]
                output["summary"] = "The focused plan requires revision."
            if self._harness.fail_review:
                output = {}
        return _FakeResponse(output)


class _DynamicClient:
    def __init__(self, harness: _ProviderHarness, stage: str) -> None:
        self.responses = _DynamicResponses(harness, stage)


class _ProviderHarness:
    def __init__(
        self,
        *,
        node_id: str,
        fail_review: bool = False,
        revise_review: bool = False,
    ) -> None:
        self.node_id = node_id
        self.fail_review = fail_review
        self.revise_review = revise_review
        self.calls: list[tuple[str, dict[str, object]]] = []

    def selection_factory(self, **kwargs: Any) -> OpenAIFocusedPlanSelectionClient:
        return OpenAIFocusedPlanSelectionClient(
            **kwargs,
            client=_DynamicClient(self, "selection"),
            schema_root=SCHEMA_ROOT,
        )

    def review_factory(self, **kwargs: Any) -> OpenAIFocusedPlanReviewClient:
        return OpenAIFocusedPlanReviewClient(
            **kwargs,
            client=_DynamicClient(self, "review"),
            schema_root=SCHEMA_ROOT,
        )


class _CrashBeforeReceiptReviewClient:
    last_receipt = None

    def review_question_graph(self, payload: object) -> dict[str, object]:
        del payload
        raise KeyboardInterrupt("simulated power loss after possible review send")


def _orchestrator(root: Path, harness: _ProviderHarness):
    capability_registry, workflow_registry = legacy_registries(root, synthetic=True)
    return OpenAIFocusedPlanOrchestrator(
        runs_root=root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        selection_client_factory=harness.selection_factory,
        review_client_factory=harness.review_factory,
    )


class OpenAIFocusedPlanOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph, self.review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        self.config = OpenAIProviderConfig()

    def _source_bundle(self, root: Path, task_id: str):
        return _persist_source(
            root,
            task_id=task_id,
            graph=self.graph,
            review=self.review,
        )

    def test_pre_audit_restriction_stops_before_any_provider_call(self) -> None:
        graph, review = _source(
            "系统研究 TP53 与前列腺癌 PFS 的预后关系；数据审计项目发布正式 "
            "release 前不要下载或分析数据。"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-pre-audit"
            source = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
            )
            harness = _ProviderHarness(node_id=_survival_node(graph).node_id)
            result = OpenAIFocusedPlanOrchestrator(runs_root=root).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )

        self.assertEqual(
            result["status"],
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS",
        )
        self.assertEqual(result["disposition"], "REVIEW_REQUIRED")
        self.assertEqual(
            result["dataset_audit_verification_status"],
            "NOT_IMPLEMENTED",
        )
        self.assertEqual(len(result["execution_constraints"]), 2)
        self.assertEqual(harness.calls, [])

    def test_execution_constraint_blocks_even_with_runtime_eligible_capability(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-eligible-but-constrained"
            source = self._source_bundle(root, task_id)
            harness = _ProviderHarness(node_id=_survival_node(self.graph).node_id)
            orchestrator = OpenAIFocusedPlanOrchestrator(
                runs_root=root,
                selection_client_factory=harness.selection_factory,
                review_client_factory=harness.review_factory,
            )
            with (
                patch(
                    "pca_research_agent.planning.focus_orchestration."
                    "focused_plan_runtime_eligible_selections",
                    return_value=({"node_id": "node-1"},),
                ),
                patch(
                    "pca_research_agent.planning.focus_orchestration."
                    "focused_plan_runtime_blocking_execution_constraints",
                    return_value=(
                        "DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS",
                    ),
                ),
            ):
                result = orchestrator.run(
                    task_id=task_id,
                    decomposition_bundle_id=source.decomposition_bundle_id,
                    attempt_label="attempt-1",
                    config=self.config,
                )

        self.assertEqual(
            result["status"],
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS",
        )
        self.assertEqual(result["disposition"], "REVIEW_REQUIRED")
        self.assertEqual(harness.calls, [])

    def test_success_and_restart_resume_exact_two_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-success"
            source = self._source_bundle(root, task_id)
            harness = _ProviderHarness(node_id=_survival_node(self.graph).node_id)
            first = _orchestrator(root, harness).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )
            second = _orchestrator(root, harness).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                first["status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED",
            )
            self.assertEqual(len(harness.calls), 2)
            self.assertEqual(
                second["resumed_stages"],
                ["focused_plan_selection", "focused_plan_scientific_review"],
            )
            self.assertEqual(
                first["focused_plan_candidate_id"],
                second["focused_plan_candidate_id"],
            )
            self.assertEqual(
                first["focused_plan_review_receipt_id"],
                second["focused_plan_review_receipt_id"],
            )
            capability_registry, workflow_registry = legacy_registries(root, synthetic=True)
            stored = FocusedPlanEntryStore(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            ).load_review(
                task_id=task_id,
                focused_plan_candidate_id=first["focused_plan_candidate_id"],
                focused_plan_review_receipt_id=first[
                    "focused_plan_review_receipt_id"
                ],
            )
            self.assertIsNotNone(stored.review_receipt.review_provider_call_id)

    def test_failed_review_receipt_is_not_called_again(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-failed-review"
            source = self._source_bundle(root, task_id)
            harness = _ProviderHarness(
                node_id=_survival_node(self.graph).node_id,
                fail_review=True,
            )
            first = _orchestrator(root, harness).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )
            second = _orchestrator(root, harness).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                first["status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_PROVIDER_CALL_FAILED",
            )
            self.assertEqual(first["stopped_after"], "focused_plan_scientific_review")
            self.assertEqual(second["status"], first["status"])
            self.assertEqual(len(harness.calls), 2)

    def test_review_revision_never_opens_researcher_decision(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-revise"
            source = self._source_bundle(root, task_id)
            harness = _ProviderHarness(
                node_id=_survival_node(self.graph).node_id,
                revise_review=True,
            )
            result = _orchestrator(root, harness).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_REVIEW_REQUIRES_ACTION",
            )
            self.assertEqual(result["scientific_review"]["status"], "REVISE")
            candidate_root = (
                root
                / task_id
                / "focused_plan_candidates"
                / result["focused_plan_candidate_id"]
            )
            self.assertFalse((candidate_root / "reviews").exists())

    def test_hard_kill_marker_blocks_same_review_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-hard-kill"
            source = self._source_bundle(root, task_id)
            harness = _ProviderHarness(node_id=_survival_node(self.graph).node_id)
            capability_registry, workflow_registry = legacy_registries(root, synthetic=True)
            crashing = OpenAIFocusedPlanOrchestrator(
                runs_root=root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
                selection_client_factory=harness.selection_factory,
                review_client_factory=lambda **kwargs: _CrashBeforeReceiptReviewClient(),
            )
            with self.assertRaises(KeyboardInterrupt):
                crashing.run(
                    task_id=task_id,
                    decomposition_bundle_id=source.decomposition_bundle_id,
                    attempt_label="attempt-1",
                    config=self.config,
                )

            retry_harness = _ProviderHarness(
                node_id=_survival_node(self.graph).node_id
            )
            result = _orchestrator(root, retry_harness).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_INFLIGHT_UNKNOWN",
            )
            self.assertEqual(result["resumed_stages"], ["focused_plan_selection"])
            self.assertEqual(retry_harness.calls, [])

    def test_concurrent_same_identity_runs_only_two_calls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-concurrent"
            source = self._source_bundle(root, task_id)
            harness = _ProviderHarness(node_id=_survival_node(self.graph).node_id)

            def run_once() -> dict[str, Any]:
                return _orchestrator(root, harness).run(
                    task_id=task_id,
                    decomposition_bundle_id=source.decomposition_bundle_id,
                    attempt_label="attempt-1",
                    config=self.config,
                )

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(lambda _: run_once(), range(4)))

            self.assertTrue(
                all(
                    result["status"]
                    == "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED"
                    for result in results
                )
            )
            self.assertEqual(len(harness.calls), 2)
            self.assertEqual(
                len({result["focused_plan_candidate_id"] for result in results}),
                1,
            )

    def test_completed_attempt_resumes_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-no-key-resume"
            source = self._source_bundle(root, task_id)
            harness = _ProviderHarness(node_id=_survival_node(self.graph).node_id)
            first = _orchestrator(root, harness).run(
                task_id=task_id,
                decomposition_bundle_id=source.decomposition_bundle_id,
                attempt_label="attempt-1",
                config=self.config,
            )
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                capability_registry, workflow_registry = (
                    legacy_registries(root, synthetic=True)
                )
                second = OpenAIFocusedPlanOrchestrator(
                    runs_root=root,
                    capability_registry=capability_registry,
                    workflow_registry=workflow_registry,
                ).run(
                    task_id=task_id,
                    decomposition_bundle_id=source.decomposition_bundle_id,
                    attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(second["status"], first["status"])
            self.assertEqual(
                second["resumed_stages"],
                ["focused_plan_selection", "focused_plan_scientific_review"],
            )

    def test_host_missing_key_is_structured_before_provider_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-orchestration-host-no-key"
            source = self._source_bundle(root, task_id)
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).run_openai_focused_plan_orchestration(
                    task_id,
                    source.decomposition_bundle_id,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS",
            )
            self.assertEqual(
                result["dataset_audit_verification_status"],
                "NOT_IMPLEMENTED",
            )
            self.assertFalse((root / task_id / "provider_calls").exists())


if __name__ == "__main__":
    unittest.main()
