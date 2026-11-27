from __future__ import annotations

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pca_research_agent import mcp_server
from pca_research_agent.cli import main
from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionOrchestrator,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.focus_orchestration import (
    OpenAIFocusedPlanOrchestrationError,
    OpenAIFocusedPlanOrchestrator,
)
from pca_research_agent.planning.research_orchestration import (
    OpenAIResearchPlanningOrchestrationError,
    OpenAIResearchPlanningOrchestrator,
)
from pca_research_agent.providers import (
    OpenAIFocusedPlanReviewClient,
    OpenAIFocusedPlanSelectionClient,
    OpenAIProviderConfig,
    OpenAIQuestionGraphClient,
    OpenAIResearchIntentClient,
    OpenAIScientificReviewClient,
)
from tests.fixtures.non_recipe_registry import legacy_registries
from tests.unit.test_focused_plan_compiler import _ApprovingReviewClient
from tests.unit.test_openai_decomposition_orchestration import (
    _FakeResponse as _DecompositionFakeResponse,
)
from tests.unit.test_openai_decomposition_orchestration import (
    _intent_candidate,
    _review_approval,
    _review_revision,
)
from tests.unit.test_openai_focused_plan_orchestration import (
    _CrashBeforeReceiptReviewClient,
)
from tests.unit.test_openai_focused_plan_selection_provider import (
    _FakeResponse as _FocusedFakeResponse,
)
from tests.unit.test_openai_focused_plan_selection_provider import (
    _selection as _focused_selection,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT_ROOT / "schemas"


def _question_selection(payload: dict[str, Any]) -> dict[str, object]:
    candidates = payload["candidate_nodes"]
    node = next(
        item
        for item in candidates
        if "survival_analysis" in item.get("candidate_capability_classes", [])
    )
    return {
        "selected_nodes": [
            {
                "node_id": node["node_id"],
                "question": "TP53 与前列腺癌 PFS 的关联在人体队列中是否一致？",
                "why_included": "该问题直接连接 TP53 与明确的 PFS 终点。",
                "selection_reason": "选择有真实登记 Runtime 的预后分析轴。",
            }
        ]
    }


class _DecompositionResponses:
    def __init__(self, harness: _FiveStageHarness, stage: str) -> None:
        self._harness = harness
        self._stage = stage

    def create(self, **kwargs: object) -> object:
        self._harness.decomposition_calls.append((self._stage, dict(kwargs)))
        sent = json.loads(kwargs["input"][0]["content"][0]["text"])  # type: ignore[index]
        if self._stage == "research_intent":
            output = _intent_candidate()
        elif self._stage == "question_graph":
            output = _question_selection(sent)
        else:
            output = (
                _review_revision(sent)
                if self._harness.revise_decomposition
                else _review_approval(sent)
            )
        return _DecompositionFakeResponse(
            self._stage,
            output,
            len(self._harness.decomposition_calls),
        )


class _FocusedResponses:
    def __init__(self, harness: _FiveStageHarness, stage: str) -> None:
        self._harness = harness
        self._stage = stage

    def create(self, **kwargs: object) -> object:
        self._harness.focused_calls.append((self._stage, dict(kwargs)))
        sent = json.loads(kwargs["input"][0]["content"][0]["text"])  # type: ignore[index]
        if self._stage == "focused_plan_selection":
            selected = next(
                (node, capability)
                for node in sent["source_nodes"]
                for capability in node["applicable_capabilities"]
                if capability["capability_id"] == "pca.survival.tp53_pfs"
            )
            output = _focused_selection(selected[0]["node_id"])
        else:
            if self._harness.fail_focused_review:
                output = {}
            else:
                output = _ApprovingReviewClient(
                    summary="The limited focus and visible omissions are approved."
                ).review_question_graph(
                    {"research_question_graph": sent["research_question_graph"]}
                )
        return _FocusedFakeResponse(output)


class _DynamicClient:
    def __init__(self, responses: object) -> None:
        self.responses = responses


class _FiveStageHarness:
    def __init__(
        self,
        *,
        revise_decomposition: bool = False,
        fail_focused_review: bool = False,
        crash_focused_review: bool = False,
    ) -> None:
        self.revise_decomposition = revise_decomposition
        self.fail_focused_review = fail_focused_review
        self.crash_focused_review = crash_focused_review
        self.decomposition_calls: list[tuple[str, dict[str, object]]] = []
        self.focused_calls: list[tuple[str, dict[str, object]]] = []

    def intent_factory(self, **kwargs: Any) -> OpenAIResearchIntentClient:
        return OpenAIResearchIntentClient(
            **kwargs,
            client=_DynamicClient(
                _DecompositionResponses(self, "research_intent")
            ),
            schema_root=SCHEMA_ROOT,
        )

    def graph_factory(self, **kwargs: Any) -> OpenAIQuestionGraphClient:
        return OpenAIQuestionGraphClient(
            **kwargs,
            client=_DynamicClient(_DecompositionResponses(self, "question_graph")),
            schema_root=SCHEMA_ROOT,
        )

    def decomposition_review_factory(
        self,
        **kwargs: Any,
    ) -> OpenAIScientificReviewClient:
        return OpenAIScientificReviewClient(
            **kwargs,
            client=_DynamicClient(
                _DecompositionResponses(self, "scientific_review")
            ),
            schema_root=SCHEMA_ROOT,
        )

    def focused_selection_factory(
        self,
        **kwargs: Any,
    ) -> OpenAIFocusedPlanSelectionClient:
        return OpenAIFocusedPlanSelectionClient(
            **kwargs,
            client=_DynamicClient(
                _FocusedResponses(self, "focused_plan_selection")
            ),
            schema_root=SCHEMA_ROOT,
        )

    def focused_review_factory(self, **kwargs: Any) -> Any:
        if self.crash_focused_review:
            return _CrashBeforeReceiptReviewClient()
        return OpenAIFocusedPlanReviewClient(
            **kwargs,
            client=_DynamicClient(
                _FocusedResponses(self, "focused_plan_scientific_review")
            ),
            schema_root=SCHEMA_ROOT,
        )


def _orchestrator(
    root: Path,
    harness: _FiveStageHarness,
    *,
    focused_factory_override: Any | None = None,
    use_synthetic_analysis_registry: bool = True,
):
    def decomposition_factory(**kwargs: Any) -> OpenAIDecompositionOrchestrator:
        return OpenAIDecompositionOrchestrator(
            runs_root=kwargs["runs_root"],
            registry_path=kwargs.get("registry_path"),
            intent_client_factory=harness.intent_factory,
            question_graph_client_factory=harness.graph_factory,
            scientific_review_client_factory=(
                harness.decomposition_review_factory
            ),
        )

    def focused_factory(**kwargs: Any) -> OpenAIFocusedPlanOrchestrator:
        registry_kwargs: dict[str, object] = {}
        if use_synthetic_analysis_registry:
            capability_registry, workflow_registry = legacy_registries(kwargs["runs_root"], synthetic=True)
            registry_kwargs = {
                "capability_registry": capability_registry,
                "workflow_registry": workflow_registry,
            }
        return OpenAIFocusedPlanOrchestrator(
            runs_root=kwargs["runs_root"],
            **registry_kwargs,
            selection_client_factory=harness.focused_selection_factory,
            review_client_factory=harness.focused_review_factory,
        )

    return OpenAIResearchPlanningOrchestrator(
        runs_root=root,
        decomposition_orchestrator_factory=decomposition_factory,
        focused_plan_orchestrator_factory=(
            focused_factory
            if focused_factory_override is None
            else focused_factory_override
        ),
    )


class OpenAIResearchPlanningOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = DispatchRequest(
            raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        self.dispatch = Dispatcher().dispatch(self.request)
        self.config = OpenAIProviderConfig()

    def _run(
        self,
        root: Path,
        harness: _FiveStageHarness,
        task_id: str,
        *,
        decomposition_attempt_label: str = "attempt-1",
        focused_plan_attempt_label: str = "attempt-1",
        decomposition_bundle_id: str | None = None,
        config: OpenAIProviderConfig | None = None,
    ) -> dict[str, Any]:
        return _orchestrator(root, harness).run(
            request=self.request,
            dispatch=self.dispatch,
            task_id=task_id,
            decomposition_attempt_label=decomposition_attempt_label,
            focused_plan_attempt_label=focused_plan_attempt_label,
            config=self.config if config is None else config,
            decomposition_bundle_id=decomposition_bundle_id,
        )

    def test_success_and_restart_use_exactly_five_provider_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            harness = _FiveStageHarness()
            first = self._run(root, harness, "planning-five-stage")
            second = self._run(root, harness, "planning-five-stage")

            self.assertEqual(first["status"], "OPENAI_RESEARCH_PLANNING_COMPLETED")
            self.assertEqual(len(harness.decomposition_calls), 3)
            self.assertEqual(len(harness.focused_calls), 2)
            self.assertEqual(
                second["decomposition"]["resumed_stages"],
                ["research_intent", "question_graph", "scientific_review"],
            )
            self.assertEqual(
                second["focused_plan"]["resumed_stages"],
                ["focused_plan_selection", "focused_plan_scientific_review"],
            )
            self.assertEqual(
                first["focused_plan_candidate_id"],
                second["focused_plan_candidate_id"],
            )
            self.assertTrue(first["can_enter_researcher_decision"])
            self.assertFalse(first["can_execute"])
            self.assertNotIn("research_question_graph", json.dumps(first))
            intent_receipt = first["decomposition"]["provider_calls"][
                "research_intent"
            ]
            for field in (
                "response_id",
                "request_id",
                "request_artifact",
                "outcome_artifact",
                "reasoning_effort",
            ):
                self.assertIn(field, intent_receipt)

    def test_decomposition_review_revise_never_runs_focused_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            harness = _FiveStageHarness(revise_decomposition=True)
            result = self._run(root, harness, "planning-decomposition-stop")

            self.assertEqual(
                result["status"],
                "OPENAI_RESEARCH_PLANNING_DECOMPOSITION_STOPPED",
            )
            self.assertEqual(
                result["child_status"],
                "OPENAI_DECOMPOSITION_REVIEW_REQUIRES_ACTION",
            )
            self.assertEqual(len(harness.decomposition_calls), 3)
            self.assertEqual(harness.focused_calls, [])
            self.assertFalse(result["can_enter_researcher_decision"])
            self.assertIn("scientific_review", result["decomposition"])
            self.assertIn(
                "research_question_graph",
                result["decomposition"],
            )
            self.assertTrue(
                result["decomposition"]["scientific_review"][
                    "revision_instructions"
                ]
            )

    def test_new_focused_label_reuses_three_decomposition_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            failing = _FiveStageHarness(fail_focused_review=True)
            first = self._run(root, failing, "planning-focused-retry")
            healthy = _FiveStageHarness()
            second = self._run(
                root,
                healthy,
                "planning-focused-retry",
                focused_plan_attempt_label="attempt-2",
            )

            self.assertEqual(
                first["status"],
                "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
            )
            self.assertEqual(second["status"], "OPENAI_RESEARCH_PLANNING_COMPLETED")
            self.assertEqual(len(failing.decomposition_calls), 3)
            self.assertEqual(healthy.decomposition_calls, [])
            self.assertEqual(len(failing.focused_calls), 2)
            self.assertEqual(len(healthy.focused_calls), 2)
            self.assertEqual(
                first["decomposition_bundle_id"],
                second["decomposition_bundle_id"],
            )
            self.assertEqual(
                second["decomposition"]["resumed_stages"],
                ["research_intent", "question_graph", "scientific_review"],
            )

    def test_explicit_bundle_skips_decomposition_when_focused_config_changes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            failing = _FiveStageHarness(fail_focused_review=True)
            first = self._run(root, failing, "planning-explicit-bundle")
            bundle_id = first["decomposition_bundle_id"]
            healthy = _FiveStageHarness()
            second = self._run(
                root,
                healthy,
                "planning-explicit-bundle",
                focused_plan_attempt_label="focused-high-2",
                decomposition_bundle_id=bundle_id,
                config=OpenAIProviderConfig(reasoning_effort="high"),
            )

            self.assertEqual(second["status"], "OPENAI_RESEARCH_PLANNING_COMPLETED")
            self.assertEqual(healthy.decomposition_calls, [])
            self.assertEqual(len(healthy.focused_calls), 2)
            self.assertEqual(second["decomposition_bundle_id"], bundle_id)
            self.assertEqual(
                second["decomposition"]["status"],
                "OPENAI_DECOMPOSITION_BUNDLE_REUSED",
            )
            self.assertEqual(second["decomposition"]["provider_calls"], {})
            self.assertEqual(
                second["next_stage"],
                "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED",
            )

    def test_hard_kill_in_focused_review_blocks_same_five_stage_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            crashing = _FiveStageHarness(crash_focused_review=True)
            with self.assertRaises(KeyboardInterrupt):
                self._run(root, crashing, "planning-hard-kill")

            retry = _FiveStageHarness()
            result = self._run(root, retry, "planning-hard-kill")

            self.assertEqual(
                result["status"],
                "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
            )
            self.assertEqual(
                result["child_status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_INFLIGHT_UNKNOWN",
            )
            self.assertEqual(retry.decomposition_calls, [])
            self.assertEqual(retry.focused_calls, [])

    def test_concurrent_same_identity_runs_only_five_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            harness = _FiveStageHarness()

            def run_once() -> dict[str, Any]:
                return self._run(root, harness, "planning-concurrent")

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(lambda _: run_once(), range(4)))

            self.assertTrue(
                all(
                    result["status"] == "OPENAI_RESEARCH_PLANNING_COMPLETED"
                    for result in results
                )
            )
            self.assertEqual(len(harness.decomposition_calls), 3)
            self.assertEqual(len(harness.focused_calls), 2)
            self.assertEqual(
                len({result["planning_orchestration_id"] for result in results}),
                1,
            )

    def test_completed_five_stage_attempt_resumes_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            harness = _FiveStageHarness()
            first = self._run(root, harness, "planning-no-key-resume")
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                second = _orchestrator(root, harness).run(
                    request=self.request,
                    dispatch=self.dispatch,
                    task_id="planning-no-key-resume",
                    decomposition_attempt_label="attempt-1",
                    focused_plan_attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(second["status"], first["status"])
            self.assertEqual(
                second["focused_plan_review_receipt_id"],
                first["focused_plan_review_receipt_id"],
            )

    def test_cross_task_child_result_is_rejected_before_focused_stage(self) -> None:
        class _WrongTaskDecomposition:
            def run(self, **kwargs: Any) -> dict[str, Any]:
                del kwargs
                return {
                    "status": "OPENAI_DECOMPOSITION_COMPLETED",
                    "task_id": "different-task",
                    "decomposition_bundle": {
                        "decomposition_bundle_id": "decomposition_1111111111111111"
                    },
                }

        focused_calls: list[dict[str, Any]] = []

        def focused_factory(**kwargs: Any) -> object:
            focused_calls.append(kwargs)
            raise AssertionError("focused factory must not run")

        orchestrator = OpenAIResearchPlanningOrchestrator(
            runs_root=Path("runs"),
            decomposition_orchestrator_factory=(
                lambda **kwargs: _WrongTaskDecomposition()
            ),
            focused_plan_orchestrator_factory=focused_factory,
        )
        with self.assertRaises(OpenAIResearchPlanningOrchestrationError):
            orchestrator.run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="expected-task",
                decomposition_attempt_label="attempt-1",
                focused_plan_attempt_label="attempt-1",
                config=self.config,
            )
        self.assertEqual(focused_calls, [])

    def test_focused_setup_error_preserves_paid_decomposition_provenance(
        self,
    ) -> None:
        class _RaisingFocused:
            def run(self, **kwargs: Any) -> dict[str, Any]:
                del kwargs
                raise OpenAIFocusedPlanOrchestrationError(
                    "focused source bundle cannot be verified"
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            harness = _FiveStageHarness()
            orchestrator = _orchestrator(
                root,
                harness,
                focused_factory_override=lambda **kwargs: _RaisingFocused(),
            )
            result = orchestrator.run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="planning-focused-setup-error",
                decomposition_attempt_label="attempt-1",
                focused_plan_attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(len(harness.decomposition_calls), 3)
            self.assertEqual(
                result["status"],
                "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
            )
            self.assertEqual(
                result["child_status"],
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
            )
            self.assertRegex(
                result["decomposition_bundle_id"],
                r"^decomposition_[0-9a-f]{16}$",
            )
            self.assertEqual(
                len(result["decomposition"]["provider_calls"]),
                3,
            )
            self.assertFalse(result["can_enter_researcher_decision"])
            self.assertFalse(result["can_execute"])

    def test_focused_not_ready_keeps_capability_diagnostics(self) -> None:
        bundle_id = "decomposition_1111111111111111"

        class _NotReadyFocused:
            def run(self, **kwargs: Any) -> dict[str, Any]:
                return {
                    "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_NOT_READY",
                    "task_id": kwargs["task_id"],
                    "decomposition_bundle_id": kwargs["decomposition_bundle_id"],
                    "source_retrieval_id": "retrieval_1111111111111111",
                    "capability_retrieval": {
                        "status": "NO_APPLICABLE_RUNTIME",
                        "unresolved_nodes": ["question-1"],
                    },
                }

        orchestrator = OpenAIResearchPlanningOrchestrator(
            runs_root=Path("runs"),
            decomposition_orchestrator_factory=lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("decomposition must be skipped")
            ),
            focused_plan_orchestrator_factory=lambda **kwargs: _NotReadyFocused(),
        )
        result = orchestrator.run(
            request=self.request,
            dispatch=self.dispatch,
            task_id="planning-not-ready",
            decomposition_attempt_label="attempt-1",
            focused_plan_attempt_label="attempt-2",
            config=self.config,
            decomposition_bundle_id=bundle_id,
        )

        self.assertEqual(
            result["child_status"],
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_NOT_READY",
        )
        self.assertEqual(
            result["focused_plan"]["capability_retrieval"]["unresolved_nodes"],
            ["question-1"],
        )
        self.assertFalse(result["can_enter_researcher_decision"])

    def test_malformed_completed_focused_result_keeps_provider_provenance(
        self,
    ) -> None:
        bundle_id = "decomposition_2222222222222222"

        class _MissingIdsFocused:
            def run(self, **kwargs: Any) -> dict[str, Any]:
                return {
                    "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED",
                    "task_id": kwargs["task_id"],
                    "decomposition_bundle_id": kwargs["decomposition_bundle_id"],
                    "attempt_label": kwargs["attempt_label"],
                    "orchestration_id": "focused_orchestration_2222222222222222",
                    "provider_calls": {
                        "focused_plan_selection": {
                            "call_id": "openai_call_2222222222222222"
                        }
                    },
                }

        orchestrator = OpenAIResearchPlanningOrchestrator(
            runs_root=Path("runs"),
            decomposition_orchestrator_factory=lambda **kwargs: object(),
            focused_plan_orchestrator_factory=lambda **kwargs: _MissingIdsFocused(),
        )
        result = orchestrator.run(
            request=self.request,
            dispatch=self.dispatch,
            task_id="planning-focused-missing-ids",
            decomposition_attempt_label="attempt-1",
            focused_plan_attempt_label="attempt-2",
            config=self.config,
            decomposition_bundle_id=bundle_id,
        )

        self.assertEqual(
            result["child_status"],
            "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
        )
        self.assertEqual(
            result["focused_plan"]["provider_calls"][
                "focused_plan_selection"
            ]["call_id"],
            "openai_call_2222222222222222",
        )
        self.assertFalse(result["can_enter_researcher_decision"])
        self.assertFalse(result["can_execute"])

    def test_malformed_completed_decomposition_stops_with_provenance(self) -> None:
        class _MissingBundleDecomposition:
            def run(self, **kwargs: Any) -> dict[str, Any]:
                return {
                    "status": "OPENAI_DECOMPOSITION_COMPLETED",
                    "task_id": kwargs["task_id"],
                    "attempt_label": kwargs["attempt_label"],
                    "orchestration_id": "decomposition_orchestration_1111111111111111",
                    "provider_calls": {
                        "research_intent": {"call_id": "openai_call_1111111111111111"}
                    },
                }

        focused_calls: list[dict[str, Any]] = []
        orchestrator = OpenAIResearchPlanningOrchestrator(
            runs_root=Path("runs"),
            decomposition_orchestrator_factory=(
                lambda **kwargs: _MissingBundleDecomposition()
            ),
            focused_plan_orchestrator_factory=lambda **kwargs: focused_calls.append(
                kwargs
            ),
        )
        result = orchestrator.run(
            request=self.request,
            dispatch=self.dispatch,
            task_id="planning-missing-bundle",
            decomposition_attempt_label="attempt-1",
            focused_plan_attempt_label="attempt-1",
            config=self.config,
        )

        self.assertEqual(
            result["child_status"],
            "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
        )
        self.assertEqual(
            result["decomposition"]["provider_calls"]["research_intent"][
                "call_id"
            ],
            "openai_call_1111111111111111",
        )
        self.assertEqual(focused_calls, [])

    def test_child_attempt_label_mismatch_is_rejected(self) -> None:
        class _WrongLabelDecomposition:
            def run(self, **kwargs: Any) -> dict[str, Any]:
                return {
                    "status": "OPENAI_DECOMPOSITION_COMPLETED",
                    "task_id": kwargs["task_id"],
                    "attempt_label": "different-attempt",
                    "orchestration_id": "decomposition_orchestration_1111111111111111",
                }

        orchestrator = OpenAIResearchPlanningOrchestrator(
            runs_root=Path("runs"),
            decomposition_orchestrator_factory=lambda **kwargs: _WrongLabelDecomposition(),
            focused_plan_orchestrator_factory=lambda **kwargs: object(),
        )
        with self.assertRaisesRegex(
            OpenAIResearchPlanningOrchestrationError,
            "attempt_label",
        ):
            orchestrator.run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="planning-wrong-label",
                decomposition_attempt_label="attempt-1",
                focused_plan_attempt_label="attempt-1",
                config=self.config,
            )

    def test_invalid_identity_is_rejected_before_child_construction(self) -> None:
        cases = (
            ("../unsafe", "attempt-1", "attempt-1", None),
            ("safe-task", "", "attempt-1", None),
            ("safe-task", "attempt-1", "", None),
            ("safe-task", "attempt-1", "attempt-1", "decomposition_bad"),
        )
        for task_id, decomposition_label, focused_label, bundle_id in cases:
            with self.subTest(task_id=task_id, bundle_id=bundle_id):
                orchestrator = OpenAIResearchPlanningOrchestrator(
                    runs_root=Path("runs"),
                    decomposition_orchestrator_factory=lambda **kwargs: (_ for _ in ()).throw(
                        AssertionError("child must not be constructed")
                    ),
                    focused_plan_orchestrator_factory=lambda **kwargs: (_ for _ in ()).throw(
                        AssertionError("child must not be constructed")
                    ),
                )
                with self.assertRaises(OpenAIResearchPlanningOrchestrationError):
                    orchestrator.run(
                        request=self.request,
                        dispatch=self.dispatch,
                        task_id=task_id,
                        decomposition_attempt_label=decomposition_label,
                        focused_plan_attempt_label=focused_label,
                        config=self.config,
                        decomposition_bundle_id=bundle_id,
                    )

    def test_host_no_key_stops_before_initial_artifact_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "runs"
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).run_openai_research_planning(
                    self.request.raw_text,
                    "planning-host-no-key",
                )

            self.assertEqual(
                result["status"],
                "OPENAI_RESEARCH_PLANNING_PROVIDER_CONFIGURATION_ERROR",
            )
            self.assertFalse(result["can_enter_researcher_decision"])
            self.assertFalse(result["can_execute"])
            self.assertFalse(root.exists())

    def test_cli_and_mcp_route_separate_attempt_labels(self) -> None:
        completed = {
            "schema_version": "1.0.0",
            "status": "OPENAI_RESEARCH_PLANNING_COMPLETED",
            "task_id": "planning-route",
        }
        output = StringIO()
        with (
            patch("pca_research_agent.cli.CodexHostBridge", autospec=True) as bridge,
            redirect_stdout(output),
        ):
            bridge.return_value.run_openai_research_planning.return_value = completed
            exit_code = main(
                [
                    "run-openai-research-planning",
                    "--task-id",
                    "planning-route",
                    "--text",
                    self.request.raw_text,
                    "--attempt-label",
                    "decomposition-1",
                    "--focused-plan-attempt-label",
                    "focused-2",
                    "--decomposition-bundle-id",
                    "decomposition_1111111111111111",
                    "--openai-reasoning-effort",
                    "high",
                    "--compact",
                ]
            )

            self.assertEqual(exit_code, 0)
            bridge.return_value.run_openai_research_planning.assert_called_once_with(
                self.request.raw_text,
                "planning-route",
                attempt_label="decomposition-1",
                focused_plan_attempt_label="focused-2",
                decomposition_bundle_id="decomposition_1111111111111111",
                input_mode="TEXT",
                context="RESEARCH_SESSION",
                model="gpt-5.6-sol",
                reasoning_effort="high",
                timeout_seconds=120.0,
                max_retries=2,
            )
        self.assertEqual(json.loads(output.getvalue()), completed)

        with patch.object(mcp_server, "bridge", autospec=True) as bridge:
            bridge.run_openai_research_planning.return_value = completed
            self.assertEqual(
                mcp_server.run_openai_research_planning(
                    self.request.raw_text,
                    "planning-route",
                    attempt_label="decomposition-1",
                    focused_plan_attempt_label="focused-2",
                    decomposition_bundle_id="decomposition_1111111111111111",
                    model="gpt-5.6-sol",
                    reasoning_effort="high",
                ),
                completed,
            )
            bridge.run_openai_research_planning.assert_called_once_with(
                self.request.raw_text,
                "planning-route",
                attempt_label="decomposition-1",
                focused_plan_attempt_label="focused-2",
                decomposition_bundle_id="decomposition_1111111111111111",
                input_mode="TEXT",
                context="RESEARCH_SESSION",
                model="gpt-5.6-sol",
                reasoning_effort="high",
            )

    def test_cli_exit_codes_distinguish_action_from_configuration(self) -> None:
        cases = (
            (
                {
                    "status": "OPENAI_RESEARCH_PLANNING_DECOMPOSITION_STOPPED",
                    "child_status": "OPENAI_DECOMPOSITION_REVIEW_REQUIRES_ACTION",
                },
                1,
            ),
            (
                {
                    "status": "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
                    "child_status": (
                        "OPENAI_FOCUSED_PLAN_ORCHESTRATION_CONFIGURATION_ERROR"
                    ),
                },
                2,
            ),
            (
                {"status": "OPENAI_RESEARCH_PLANNING_ARTIFACT_REJECTED"},
                1,
            ),
            (
                {
                    "status": "OPENAI_RESEARCH_PLANNING_DECOMPOSITION_STOPPED",
                    "child_status": "OPENAI_DECOMPOSITION_NOT_READY",
                },
                2,
            ),
            (
                {
                    "status": "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
                    "child_status": (
                        "OPENAI_FOCUSED_PLAN_ORCHESTRATION_NOT_READY"
                    ),
                },
                2,
            ),
            (
                {
                    "status": (
                        "OPENAI_RESEARCH_PLANNING_PROVIDER_CONFIGURATION_ERROR"
                    )
                },
                2,
            ),
            ({"status": "HOST_BRIDGE_BLOCKED"}, 2),
            ({"status": "UNRECOGNIZED"}, 2),
        )
        for result, expected in cases:
            with (
                self.subTest(status=result["status"]),
                patch.object(
                    CodexHostBridge,
                    "run_openai_research_planning",
                    return_value=result,
                ),
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(
                    main(
                        [
                            "run-openai-research-planning",
                            "--task-id",
                            "planning-exit",
                            "--text",
                            self.request.raw_text,
                            "--compact",
                        ]
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
