from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pca_research_agent import mcp_server
from pca_research_agent.cli import main as cli_main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.models import ReplanTrigger
from pca_research_agent.planning.replan_prompts import (
    replan_recommendation_provider_input_payload,
    replan_recommendation_request_payload,
)
from pca_research_agent.planning.replan_recommendation import (
    OpenAIReplanRecommendationError,
    OpenAIReplanRecommendationOrchestrator,
    ReplanRecommendationNotReadyError,
    ReplanRecommendationSnapshotBuilder,
)
from pca_research_agent.planning.replanner import ResearchPlanReplanner
from pca_research_agent.planning.runtime import PlanExecutionStore
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.providers import (
    OpenAIProviderConfig,
    OpenAIReplanRecommendationClient,
    ProviderCallStore,
)
from pca_research_agent.providers.openai_responses import _openai_schema_subset
from tests.unit.test_openai_focused_plan_selection_provider import (
    SCHEMA_ROOT,
    _FakeOpenAIClient,
    _FakeResponse,
)
from tests.unit.test_plan_replanner import (
    FIRST_ID,
    _candidate,
    _plan,
    _request,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _recommendation(
    snapshot: dict[str, Any],
    *,
    action: str,
) -> dict[str, object]:
    return {
        "replan_snapshot_id": snapshot["replan_snapshot_id"],
        "source_plan_id": snapshot["source_plan_id"],
        "source_last_event_id": snapshot["source_last_event_id"],
        "source_work_node_id": snapshot["source_work_node_id"],
        "trigger": snapshot["trigger"],
        "action": action,
        "rationale": "The verified runtime state supports this routing step.",
        "evidence_refs": list(snapshot["allowed_evidence_refs"]),
        "unresolved_requirements": [
            "A separate validated workflow must authorize any state mutation."
        ],
    }


def _persist_plan(root: Path, task_id: str):
    plan = _plan(task_id)
    ResearchPlanStore(root).persist(plan)
    return plan


def _failed_plan(root: Path, task_id: str):
    plan = _persist_plan(root, task_id)
    execution = PlanExecutionStore(root)
    started, _ = execution.start_attempt(plan=plan, work_node_id=FIRST_ID)
    failed, _ = execution.record_execution_failed(
        plan=plan,
        work_node_id=FIRST_ID,
        attempt_id=started.attempt_id,
        error_code="TEST_FAILURE",
        error_message="The fixture analysis failed before scientific review.",
    )
    return plan, failed


class _DynamicResponses:
    def __init__(
        self,
        harness: _ProviderHarness,
        *,
        action: str,
        mutate_identity: bool,
        evidence_mode: str | None,
        invalid_output: bool,
        before_response: Callable[[], None] | None,
    ) -> None:
        self._harness = harness
        self._action = action
        self._mutate_identity = mutate_identity
        self._evidence_mode = evidence_mode
        self._invalid_output = invalid_output
        self._before_response = before_response

    def create(self, **kwargs: object) -> object:
        self._harness.calls.append(dict(kwargs))
        sent = json.loads(kwargs["input"][0]["content"][0]["text"])  # type: ignore[index]
        if self._before_response is not None:
            self._before_response()
        if self._invalid_output:
            return _FakeResponse({})
        output = _recommendation(sent, action=self._action)
        if self._mutate_identity:
            output["source_plan_id"] = "plan_ffffffffffffffff"
        if self._evidence_mode == "missing":
            output["evidence_refs"] = [sent["source_plan_id"]]
        elif self._evidence_mode == "foreign":
            output["evidence_refs"] = [
                *sent["allowed_evidence_refs"],
                "plan_event_ffffffffffffffff",
            ]
        return _FakeResponse(output)


class _DynamicClient:
    def __init__(
        self,
        harness: _ProviderHarness,
        *,
        action: str,
        mutate_identity: bool,
        evidence_mode: str | None,
        invalid_output: bool,
        before_response: Callable[[], None] | None,
    ) -> None:
        self.responses = _DynamicResponses(
            harness,
            action=action,
            mutate_identity=mutate_identity,
            evidence_mode=evidence_mode,
            invalid_output=invalid_output,
            before_response=before_response,
        )


class _ProviderHarness:
    def __init__(
        self,
        *,
        action: str,
        mutate_identity: bool = False,
        evidence_mode: str | None = None,
        invalid_output: bool = False,
        before_response: Callable[[], None] | None = None,
    ) -> None:
        self.action = action
        self.mutate_identity = mutate_identity
        self.evidence_mode = evidence_mode
        self.invalid_output = invalid_output
        self.before_response = before_response
        self.calls: list[dict[str, object]] = []

    def factory(self, **kwargs: Any) -> OpenAIReplanRecommendationClient:
        return OpenAIReplanRecommendationClient(
            **kwargs,
            client=_DynamicClient(
                self,
                action=self.action,
                mutate_identity=self.mutate_identity,
                evidence_mode=self.evidence_mode,
                invalid_output=self.invalid_output,
                before_response=self.before_response,
            ),
            schema_root=SCHEMA_ROOT,
        )


class _CrashBeforeReceiptClient:
    last_receipt = None

    def recommend_replan(self, payload: object) -> dict[str, object]:
        del payload
        raise KeyboardInterrupt("simulated loss after a possible Provider send")


class OpenAIReplanRecommendationProviderTests(unittest.TestCase):
    def test_provider_schemas_use_only_supported_strict_composition(self) -> None:
        filenames = (
            "research_intent_candidate.schema.json",
            "question_graph_candidate.schema.json",
            "scientific_review_candidate.schema.json",
            "focused_plan_selection_candidate.schema.json",
            "replan_recommendation_candidate.schema.json",
        )

        def contains_key(value: object, key: str) -> bool:
            if isinstance(value, dict):
                return key in value or any(
                    contains_key(item, key) for item in value.values()
                )
            if isinstance(value, list):
                return any(contains_key(item, key) for item in value)
            return False

        for filename in filenames:
            with self.subTest(filename=filename):
                schema = json.loads(
                    (PROJECT_ROOT / "schemas" / filename).read_text(
                        encoding="utf-8"
                    )
                )
                api_schema = _openai_schema_subset(schema)
                self.assertFalse(contains_key(api_schema, "oneOf"))

    def test_provider_is_tool_free_strict_and_receipt_deep_loads(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-provider"
            plan = _persist_plan(root, task_id)
            snapshot = ReplanRecommendationSnapshotBuilder(root).build(
                task_id=task_id,
                source_plan_id=plan.plan_id,
                trigger=ReplanTrigger.USER_CHANGE,
                reason="The researcher changed the approved question.",
                source_work_node_id=None,
            )
            fake = _FakeOpenAIClient(
                _FakeResponse(
                    _recommendation(
                        snapshot,
                        action="AUTHOR_NEW_PLAN_CANDIDATE",
                    )
                )
            )
            client = OpenAIReplanRecommendationClient(
                task_id=task_id,
                runs_root=root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_replan_recommendation",
            )

            output = client.recommend_replan(
                replan_recommendation_request_payload(snapshot)
            )

            self.assertEqual(output["replan_snapshot_id"], snapshot["replan_snapshot_id"])
            self.assertEqual(len(fake.responses.calls), 1)
            request = fake.responses.calls[0]
            self.assertNotIn("tools", request)
            self.assertNotIn("tool_choice", request)
            self.assertFalse(request["store"])
            self.assertEqual(request["truncation"], "disabled")
            self.assertEqual(
                request["text"]["format"]["name"],  # type: ignore[index]
                "replan_recommendation_candidate",
            )
            sent = json.loads(request["input"][0]["content"][0]["text"])  # type: ignore[index]
            self.assertEqual(
                sent,
                replan_recommendation_provider_input_payload(snapshot),
            )
            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            bundle = ProviderCallStore(root).load(
                task_id=task_id,
                call_id=receipt.call_id,  # type: ignore[union-attr]
            )
            self.assertEqual(bundle.receipt.operation, "replan_recommendation")


class OpenAIReplanRecommendationOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = OpenAIProviderConfig()

    def test_failed_node_success_and_restart_use_exactly_one_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-success"
            plan, failed = _failed_plan(root, task_id)
            harness = _ProviderHarness(action="RETRY_CURRENT_PLAN")
            orchestrator = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            )
            arguments = {
                "task_id": task_id,
                "source_plan_id": plan.plan_id,
                "trigger": ReplanTrigger.WORK_NODE_FAILURE,
                "reason": "Determine the safe route after the failed attempt.",
                "source_work_node_id": FIRST_ID,
                "attempt_label": "attempt-1",
                "config": self.config,
            }

            first = orchestrator.run(**arguments)
            second = orchestrator.run(**arguments)

            self.assertEqual(
                first["status"],
                "OPENAI_REPLAN_RECOMMENDATION_COMPLETED",
            )
            self.assertEqual(first["recommendation"]["action"], "RETRY_CURRENT_PLAN")
            self.assertEqual(first["source_last_event_id"], failed.event_id)
            self.assertFalse(first["can_author_plan"])
            self.assertFalse(first["can_create_successor"])
            self.assertFalse(first["can_execute"])
            self.assertFalse(first["can_complete_task"])
            self.assertTrue(second["resumed"])
            self.assertEqual(second["provider_call"], first["provider_call"])
            self.assertEqual(len(harness.calls), 1)


class OpenAIReplanRecommendationPublicEntryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = OpenAIProviderConfig()

    def test_host_not_ready_stops_before_provider_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-host-not-ready"
            plan = _persist_plan(root, task_id)

            result = CodexHostBridge(
                e2n_runs_root=root
            ).run_openai_replan_recommendation(
                task_id,
                plan.plan_id,
                ReplanTrigger.WORK_NODE_FAILURE.value,
                "This node has not failed.",
                source_work_node_id=FIRST_ID,
            )

            self.assertEqual(
                result["status"],
                "OPENAI_REPLAN_RECOMMENDATION_NOT_READY",
            )
            self.assertFalse(result["can_author_plan"])
            self.assertFalse(result["can_execute"])
            self.assertFalse((root / task_id / "provider_calls").exists())

    def test_host_missing_key_is_structured_before_provider_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-host-no-key"
            plan = _persist_plan(root, task_id)

            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                result = CodexHostBridge(
                    e2n_runs_root=root
                ).run_openai_replan_recommendation(
                    task_id,
                    plan.plan_id,
                    ReplanTrigger.USER_CHANGE.value,
                    "The researcher changed the approved question.",
                )

            self.assertEqual(
                result["status"],
                "OPENAI_REPLAN_RECOMMENDATION_CONFIGURATION_ERROR",
            )
            self.assertFalse(result["can_author_plan"])
            self.assertFalse(result["can_execute"])
            self.assertFalse((root / task_id / "provider_calls").exists())

    def test_cli_routes_exact_arguments_and_success_exit(self) -> None:
        completed = {"status": "OPENAI_REPLAN_RECOMMENDATION_COMPLETED"}
        with patch(
            "pca_research_agent.cli.CodexHostBridge"
        ) as cli_bridge, redirect_stdout(io.StringIO()) as stdout:
            cli_bridge.return_value.run_openai_replan_recommendation.return_value = (
                completed
            )
            exit_code = cli_main(
                [
                    "recommend-openai-replan",
                    "--task-id",
                    "replan-cli",
                    "--source-plan-id",
                    "plan_0123456789abcdef",
                    "--trigger",
                    "NEW_EVIDENCE",
                    "--reason",
                    "A new public cohort was released.",
                    "--source-work-node-id",
                    FIRST_ID,
                    "--attempt-label",
                    "attempt-2",
                    "--openai-model",
                    "gpt-5.6-sol",
                    "--openai-reasoning-effort",
                    "high",
                    "--openai-timeout-seconds",
                    "90",
                    "--openai-max-retries",
                    "1",
                    "--runs-root",
                    "/tmp/replan-cli-runs",
                    "--compact",
                ]
            )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), completed)
        cli_bridge.assert_called_once_with(
            e2n_runs_root=Path("/tmp/replan-cli-runs")
        )
        cli_bridge.return_value.run_openai_replan_recommendation.assert_called_once_with(
            "replan-cli",
            "plan_0123456789abcdef",
            "NEW_EVIDENCE",
            "A new public cohort was released.",
            source_work_node_id=FIRST_ID,
            attempt_label="attempt-2",
            model="gpt-5.6-sol",
            reasoning_effort="high",
            timeout_seconds=90.0,
            max_retries=1,
        )

    def test_mcp_routes_exact_read_only_request(self) -> None:
        expected = {"status": "OPENAI_REPLAN_RECOMMENDATION_COMPLETED"}
        with patch.object(mcp_server, "bridge") as mcp_bridge:
            mcp_bridge.run_openai_replan_recommendation.return_value = expected

            result = mcp_server.recommend_openai_replan(
                "replan-mcp",
                "plan_0123456789abcdef",
                "USER_CHANGE",
                "The researcher changed the approved question.",
                source_work_node_id=None,
                attempt_label="attempt-1",
                model="gpt-5.6-sol",
                reasoning_effort="medium",
            )

        self.assertEqual(result, expected)
        mcp_bridge.run_openai_replan_recommendation.assert_called_once_with(
            "replan-mcp",
            "plan_0123456789abcdef",
            "USER_CHANGE",
            "The researcher changed the approved question.",
            source_work_node_id=None,
            attempt_label="attempt-1",
            model="gpt-5.6-sol",
            reasoning_effort="medium",
        )

    def test_invalid_trigger_is_rejected_before_provider_factory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-not-ready"
            plan = _persist_plan(root, task_id)
            factory_calls: list[dict[str, object]] = []

            def factory(**kwargs: Any) -> OpenAIReplanRecommendationClient:
                factory_calls.append(dict(kwargs))
                raise AssertionError("Provider factory must not be called")

            with self.assertRaisesRegex(
                ReplanRecommendationNotReadyError,
                "failed or blocked",
            ):
                OpenAIReplanRecommendationOrchestrator(
                    runs_root=root,
                    client_factory=factory,
                ).run(
                    task_id=task_id,
                    source_plan_id=plan.plan_id,
                    trigger=ReplanTrigger.WORK_NODE_FAILURE,
                    reason="This node has not failed.",
                    source_work_node_id=FIRST_ID,
                    attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(factory_calls, [])
            self.assertFalse((root / task_id / "provider_calls").exists())

    def test_provider_identity_mutation_is_rejected_without_authority(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-identity-rejected"
            plan = _persist_plan(root, task_id)
            harness = _ProviderHarness(
                action="AUTHOR_NEW_PLAN_CANDIDATE",
                mutate_identity=True,
            )

            result = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(
                task_id=task_id,
                source_plan_id=plan.plan_id,
                trigger=ReplanTrigger.USER_CHANGE,
                reason="The researcher changed the approved question.",
                source_work_node_id=None,
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                result["status"],
                "OPENAI_REPLAN_RECOMMENDATION_CANDIDATE_REJECTED",
            )
            self.assertIsNone(result["recommendation"])
            self.assertFalse(result["can_author_plan"])
            self.assertFalse(result["can_create_successor"])
            self.assertFalse(result["can_execute"])
            self.assertFalse(result["can_complete_task"])
            self.assertEqual(len(harness.calls), 1)

    def test_hard_kill_marker_blocks_repeat_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-hard-kill"
            plan = _persist_plan(root, task_id)
            crashing = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=lambda **kwargs: _CrashBeforeReceiptClient(),
            )
            arguments = {
                "task_id": task_id,
                "source_plan_id": plan.plan_id,
                "trigger": ReplanTrigger.USER_CHANGE,
                "reason": "The researcher changed the approved question.",
                "source_work_node_id": None,
                "attempt_label": "attempt-1",
                "config": self.config,
            }
            with self.assertRaises(KeyboardInterrupt):
                crashing.run(**arguments)

            harness = _ProviderHarness(action="AUTHOR_NEW_PLAN_CANDIDATE")
            result = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(**arguments)

            self.assertEqual(
                result["status"],
                "OPENAI_REPLAN_RECOMMENDATION_INFLIGHT_UNKNOWN",
            )
            self.assertEqual(harness.calls, [])
            self.assertFalse(result["can_author_plan"])
            self.assertFalse(result["can_execute"])

    def test_concurrent_same_snapshot_uses_one_provider_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-concurrent"
            plan = _persist_plan(root, task_id)
            harness = _ProviderHarness(action="AUTHOR_NEW_PLAN_CANDIDATE")

            def run_once() -> dict[str, Any]:
                return OpenAIReplanRecommendationOrchestrator(
                    runs_root=root,
                    client_factory=harness.factory,
                ).run(
                    task_id=task_id,
                    source_plan_id=plan.plan_id,
                    trigger=ReplanTrigger.USER_CHANGE,
                    reason="The researcher changed the approved question.",
                    source_work_node_id=None,
                    attempt_label="attempt-1",
                    config=self.config,
                )

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(lambda _: run_once(), range(4)))

            self.assertTrue(
                all(
                    item["status"] == "OPENAI_REPLAN_RECOMMENDATION_COMPLETED"
                    for item in results
                )
            )
            self.assertEqual(len(harness.calls), 1)
            self.assertEqual(
                len({item["replan_snapshot_id"] for item in results}),
                1,
            )

    def test_terminal_receipt_resumes_without_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-no-key-resume"
            plan = _persist_plan(root, task_id)
            harness = _ProviderHarness(action="AUTHOR_NEW_PLAN_CANDIDATE")
            arguments = {
                "task_id": task_id,
                "source_plan_id": plan.plan_id,
                "trigger": ReplanTrigger.USER_CHANGE,
                "reason": "The researcher changed the approved question.",
                "source_work_node_id": None,
                "attempt_label": "attempt-1",
                "config": self.config,
            }
            first = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(**arguments)

            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                second = OpenAIReplanRecommendationOrchestrator(
                    runs_root=root
                ).run(**arguments)

            self.assertEqual(second["status"], first["status"])
            self.assertTrue(second["resumed"])
            self.assertEqual(second["provider_call"], first["provider_call"])

    def test_disallowed_retry_and_invalid_evidence_fail_closed(self) -> None:
        cases = (
            (_ProviderHarness(action="RETRY_CURRENT_PLAN"), "disallowed-action"),
            (
                _ProviderHarness(
                    action="AUTHOR_NEW_PLAN_CANDIDATE",
                    evidence_mode="foreign",
                ),
                "foreign-evidence",
            ),
        )
        for harness, suffix in cases:
            with self.subTest(case=suffix), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                task_id = f"replan-recommendation-{suffix}"
                plan = _persist_plan(root, task_id)

                result = OpenAIReplanRecommendationOrchestrator(
                    runs_root=root,
                    client_factory=harness.factory,
                ).run(
                    task_id=task_id,
                    source_plan_id=plan.plan_id,
                    trigger=ReplanTrigger.USER_CHANGE,
                    reason="The researcher changed the approved question.",
                    source_work_node_id=None,
                    attempt_label="attempt-1",
                    config=self.config,
                )

                self.assertEqual(
                    result["status"],
                    "OPENAI_REPLAN_RECOMMENDATION_CANDIDATE_REJECTED",
                )
                self.assertIsNone(result["recommendation"])
                self.assertFalse(result["can_author_plan"])
                self.assertFalse(result["can_execute"])
                self.assertEqual(len(harness.calls), 1)
                self.assertEqual(
                    ResearchPlanStore(root).children(
                        task_id=task_id,
                        plan_id=plan.plan_id,
                    ),
                    (),
                )

    def test_superseded_and_running_sources_stop_before_provider_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            superseded = _persist_plan(root, "replan-recommendation-superseded")
            ResearchPlanReplanner(root).revise(
                request=_request(superseded),
                candidate_plan=_candidate(superseded),
            )
            running = _persist_plan(root, "replan-recommendation-running")
            PlanExecutionStore(root).start_attempt(
                plan=running,
                work_node_id=FIRST_ID,
            )
            factory_calls: list[dict[str, object]] = []

            def factory(**kwargs: Any) -> OpenAIReplanRecommendationClient:
                factory_calls.append(dict(kwargs))
                raise AssertionError("Provider factory must not be called")

            for plan, reason in (
                (superseded, "superseded"),
                (running, "RUNNING"),
            ):
                with self.subTest(reason=reason), self.assertRaisesRegex(
                    ReplanRecommendationNotReadyError,
                    reason,
                ):
                    OpenAIReplanRecommendationOrchestrator(
                        runs_root=root,
                        client_factory=factory,
                    ).run(
                        task_id=plan.task_id,
                        source_plan_id=plan.plan_id,
                        trigger=ReplanTrigger.USER_CHANGE,
                        reason="The researcher changed the approved question.",
                        source_work_node_id=None,
                        attempt_label="attempt-1",
                        config=self.config,
                    )

            self.assertEqual(factory_calls, [])

    def test_failed_receipt_resumes_without_api_key_or_second_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-failed-no-key-resume"
            plan = _persist_plan(root, task_id)
            harness = _ProviderHarness(
                action="AUTHOR_NEW_PLAN_CANDIDATE",
                invalid_output=True,
            )
            arguments = {
                "task_id": task_id,
                "source_plan_id": plan.plan_id,
                "trigger": ReplanTrigger.USER_CHANGE,
                "reason": "The researcher changed the approved question.",
                "source_work_node_id": None,
                "attempt_label": "attempt-1",
                "config": self.config,
            }
            first = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(**arguments)

            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                second = OpenAIReplanRecommendationOrchestrator(
                    runs_root=root
                ).run(**arguments)

            self.assertEqual(
                first["status"],
                "OPENAI_REPLAN_RECOMMENDATION_PROVIDER_CALL_FAILED",
            )
            self.assertEqual(second["status"], first["status"])
            self.assertTrue(second["resumed"])
            self.assertEqual(second["provider_call"], first["provider_call"])
            self.assertEqual(len(harness.calls), 1)

    def test_state_change_during_call_marks_recommendation_stale(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-stale"
            plan = _persist_plan(root, task_id)
            execution = PlanExecutionStore(root)

            def append_failure() -> None:
                started, _ = execution.start_attempt(
                    plan=plan,
                    work_node_id=FIRST_ID,
                )
                execution.record_execution_failed(
                    plan=plan,
                    work_node_id=FIRST_ID,
                    attempt_id=started.attempt_id,
                    error_code="CONCURRENT_FAILURE",
                    error_message="State changed while the Provider was responding.",
                )

            harness = _ProviderHarness(
                action="AUTHOR_NEW_PLAN_CANDIDATE",
                before_response=append_failure,
            )
            result = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(
                task_id=task_id,
                source_plan_id=plan.plan_id,
                trigger=ReplanTrigger.USER_CHANGE,
                reason="The researcher changed the approved question.",
                source_work_node_id=None,
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                result["status"],
                "OPENAI_REPLAN_RECOMMENDATION_STALE",
            )
            self.assertFalse(result["snapshot_still_current"])
            self.assertEqual(
                result["next_stage"],
                "REPLAN_RECOMMENDATION_REFRESH_REQUIRED",
            )
            self.assertFalse(result["can_author_plan"])
            self.assertFalse(result["can_execute"])

    def test_foreign_inflight_marker_survives_state_change_and_blocks_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-foreign-inflight"
            plan = _persist_plan(root, task_id)
            arguments = {
                "task_id": task_id,
                "source_plan_id": plan.plan_id,
                "trigger": ReplanTrigger.USER_CHANGE,
                "reason": "The researcher changed the approved question.",
                "source_work_node_id": None,
                "attempt_label": "attempt-1",
                "config": self.config,
            }
            with self.assertRaises(KeyboardInterrupt):
                OpenAIReplanRecommendationOrchestrator(
                    runs_root=root,
                    client_factory=lambda **kwargs: _CrashBeforeReceiptClient(),
                ).run(**arguments)
            execution = PlanExecutionStore(root)
            started, _ = execution.start_attempt(
                plan=plan,
                work_node_id=FIRST_ID,
            )
            execution.record_execution_failed(
                plan=plan,
                work_node_id=FIRST_ID,
                attempt_id=started.attempt_id,
                error_code="AFTER_CRASH",
                error_message="The state changed after an unresolved call.",
            )
            harness = _ProviderHarness(action="AUTHOR_NEW_PLAN_CANDIDATE")

            result = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(**arguments)

            self.assertEqual(
                result["status"],
                "OPENAI_REPLAN_RECOMMENDATION_INFLIGHT_UNKNOWN",
            )
            self.assertEqual(harness.calls, [])

    def test_symlinked_plan_file_is_rejected_before_provider_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-plan-symlink"
            plan = _persist_plan(root, task_id)
            bundle = root / task_id / "plans" / plan.plan_id
            plan_path = bundle / "research_plan_graph.json"
            copied_path = bundle / "copied_plan.json"
            copied_path.write_bytes(plan_path.read_bytes())
            os.chmod(copied_path, 0o600)
            plan_path.unlink()
            plan_path.symlink_to(copied_path.name)
            factory_calls: list[dict[str, object]] = []

            def factory(**kwargs: Any) -> OpenAIReplanRecommendationClient:
                factory_calls.append(dict(kwargs))
                raise AssertionError("Provider factory must not be called")

            with self.assertRaisesRegex(
                OpenAIReplanRecommendationError,
                "symlink",
            ):
                OpenAIReplanRecommendationOrchestrator(
                    runs_root=root,
                    client_factory=factory,
                ).run(
                    task_id=task_id,
                    source_plan_id=plan.plan_id,
                    trigger=ReplanTrigger.USER_CHANGE,
                    reason="The researcher changed the approved question.",
                    source_work_node_id=None,
                    attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(factory_calls, [])

    def test_exact_receipt_resumes_even_when_another_marker_is_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-resume-with-foreign-marker"
            plan = _persist_plan(root, task_id)
            harness = _ProviderHarness(action="AUTHOR_NEW_PLAN_CANDIDATE")
            arguments = {
                "task_id": task_id,
                "source_plan_id": plan.plan_id,
                "trigger": ReplanTrigger.USER_CHANGE,
                "reason": "The researcher changed the approved question.",
                "source_work_node_id": None,
                "attempt_label": "attempt-1",
                "config": self.config,
            }
            first = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(**arguments)
            marker = (
                root
                / task_id
                / "replan_recommendations"
                / ".provider_call_foreign.inflight.json"
            )
            marker.write_text("{}", encoding="utf-8")
            os.chmod(marker, 0o600)

            second = OpenAIReplanRecommendationOrchestrator(
                runs_root=root,
                client_factory=harness.factory,
            ).run(**arguments)

            self.assertEqual(first["status"], "OPENAI_REPLAN_RECOMMENDATION_COMPLETED")
            self.assertEqual(second["status"], first["status"])
            self.assertTrue(second["resumed"])
            self.assertEqual(second["provider_call"], first["provider_call"])
            self.assertEqual(len(harness.calls), 1)

    def test_input_contract_error_is_not_mislabeled_as_candidate_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "replan-recommendation-input-contract"
            plan = _persist_plan(root, task_id)
            harness = _ProviderHarness(action="AUTHOR_NEW_PLAN_CANDIDATE")

            with patch(
                "pca_research_agent.planning.replan_recommendation."
                "replan_recommendation_request_payload",
                side_effect=TypeError("contract drift"),
            ):
                result = OpenAIReplanRecommendationOrchestrator(
                    runs_root=root,
                    client_factory=harness.factory,
                ).run(
                    task_id=task_id,
                    source_plan_id=plan.plan_id,
                    trigger=ReplanTrigger.USER_CHANGE,
                    reason="The researcher changed the approved question.",
                    source_work_node_id=None,
                    attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_REPLAN_RECOMMENDATION_ARTIFACT_REJECTED",
            )
            self.assertEqual(harness.calls, [])


if __name__ == "__main__":
    unittest.main()
