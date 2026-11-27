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

from pca_research_agent.cli import main
from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionOrchestrator,
)
from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.providers import (
    OpenAIProviderConfig,
    OpenAIQuestionGraphClient,
    OpenAIResearchIntentClient,
    OpenAIScientificReviewClient,
)
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT_ROOT / "schemas"


def _unresolved() -> dict[str, object]:
    return {"values": [], "status": "UNRESOLVED", "evidence": []}


def _intent_candidate() -> dict[str, object]:
    context = {
        field: _unresolved()
        for field in (
            "disease",
            "disease_stage",
            "subtype",
            "specimen_site",
            "treatment_context",
            "species_model",
            "comparator",
            "clinical_endpoint",
            "time_origin",
            "analysis_unit",
            "data_modality",
            "biological_compartment",
        )
    }
    context["disease"] = {
        "values": ["prostate_cancer"],
        "status": "EXPLICIT",
        "evidence": ["前列腺癌"],
    }
    context["clinical_endpoint"] = {
        "values": ["PFS"],
        "status": "EXPLICIT",
        "evidence": ["PFS"],
    }
    return {
        "language": "zh",
        "confidence": 0.94,
        "subjects": [
            {
                "input_name": "TP53",
                "subject_type": "gene_or_protein",
                "normalized_name": "TP53",
                "identity_status": "UNVERIFIED",
            }
        ],
        "question_types": ["prognosis", "analysis"],
        "context": context,
        "desired_outputs": ["analysis_results", "research_report"],
        "constraints": [],
        "critical_ambiguities": [],
        "notes": [],
    }


def _question_selection(payload: dict[str, Any]) -> dict[str, object]:
    candidates = payload["candidate_nodes"]
    assert isinstance(candidates, list) and candidates
    node = candidates[0]
    assert isinstance(node, dict)
    return {
        "selected_nodes": [
            {
                "node_id": node["node_id"],
                "question": "TP53 与前列腺癌 PFS 的关联在人体队列中是否一致？",
                "why_included": "该问题直接连接研究对象与明确临床终点。",
                "selection_reason": "这是当前输入的主要预后分析轴。",
            }
        ]
    }


def _review_approval(payload: dict[str, Any]) -> dict[str, object]:
    graph = payload["research_question_graph"]
    assert isinstance(graph, dict)
    nodes = graph["nodes"]
    assert isinstance(nodes, list)
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} is adequate for this bounded graph.",
                "affected_node_ids": [],
            }
            for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
        ],
        "node_reviews": [
            {
                "node_id": node["node_id"],
                "verdict": "KEEP",
                "rationale": "The node is relevant and proportionate.",
                "revised_question": None,
            }
            for node in nodes
        ],
        "missing_questions": [],
        "clarification_questions": [],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": "The graph may proceed to capability retrieval.",
    }


def _review_revision(payload: dict[str, Any]) -> dict[str, object]:
    result = _review_approval(payload)
    result["overall_recommendation"] = "REVISE"
    node_reviews = result["node_reviews"]
    assert isinstance(node_reviews, list) and node_reviews
    node_reviews[0]["verdict"] = "REVISE"
    node_reviews[0]["revised_question"] = "限定队列和 PFS time origin 后再分析。"
    result["revision_instructions"] = [
        "Return to decomposition and specify the cohort and PFS time origin."
    ]
    result["summary"] = "The graph requires a bounded revision."
    return result


class _FakeUsage:
    def to_dict(self) -> dict[str, object]:
        return {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }


class _FakeResponse:
    def __init__(self, stage: str, payload: dict[str, object], serial: int) -> None:
        self.id = f"resp_orchestration_{stage}_{serial}"
        self.model = "gpt-5.6-sol"
        self.status = "completed"
        self.error = None
        self.output_text = json.dumps(payload, ensure_ascii=False)
        self.usage = _FakeUsage()
        self._request_id = f"req_orchestration_{stage}_{serial}"

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "model": self.model,
            "status": self.status,
            "error": self.error,
            "output_text": self.output_text,
            "usage": self.usage.to_dict(),
        }


class _DynamicResponses:
    def __init__(self, harness: _ProviderHarness, stage: str) -> None:
        self._harness = harness
        self._stage = stage

    def create(self, **kwargs: object) -> object:
        self._harness.calls.append((self._stage, dict(kwargs)))
        input_items = kwargs["input"]
        assert isinstance(input_items, list)
        content = input_items[0]["content"]
        payload = json.loads(content[0]["text"])
        if self._stage == "research_intent":
            output = _intent_candidate()
        elif self._stage == "question_graph":
            output = (
                {"selected_nodes": []}
                if self._harness.fail_question_graph
                else _question_selection(payload)
            )
        else:
            output = (
                _review_revision(payload)
                if self._harness.revise_review
                else _review_approval(payload)
            )
        return _FakeResponse(self._stage, output, len(self._harness.calls))


class _DynamicOpenAIClient:
    def __init__(self, harness: _ProviderHarness, stage: str) -> None:
        self.responses = _DynamicResponses(harness, stage)


class _ProviderHarness:
    def __init__(
        self,
        *,
        fail_question_graph: bool = False,
        revise_review: bool = False,
    ) -> None:
        self.fail_question_graph = fail_question_graph
        self.revise_review = revise_review
        self.calls: list[tuple[str, dict[str, object]]] = []

    def intent_factory(self, **kwargs: Any) -> OpenAIResearchIntentClient:
        return OpenAIResearchIntentClient(
            **kwargs,
            client=_DynamicOpenAIClient(self, "research_intent"),
            schema_root=SCHEMA_ROOT,
        )

    def graph_factory(self, **kwargs: Any) -> OpenAIQuestionGraphClient:
        return OpenAIQuestionGraphClient(
            **kwargs,
            client=_DynamicOpenAIClient(self, "question_graph"),
            schema_root=SCHEMA_ROOT,
        )

    def review_factory(self, **kwargs: Any) -> OpenAIScientificReviewClient:
        return OpenAIScientificReviewClient(
            **kwargs,
            client=_DynamicOpenAIClient(self, "scientific_review"),
            schema_root=SCHEMA_ROOT,
        )


class _CrashBeforeReceiptQuestionClient:
    last_receipt = None

    def compose_question_graph(self, payload: object) -> dict[str, object]:
        del payload
        raise KeyboardInterrupt("simulated power loss after possible send")


def _orchestrator(runs_root: Path, harness: _ProviderHarness):
    return OpenAIDecompositionOrchestrator(
        runs_root=runs_root,
        intent_client_factory=harness.intent_factory,
        question_graph_client_factory=harness.graph_factory,
        scientific_review_client_factory=harness.review_factory,
    )


class OpenAIDecompositionOrchestrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.request = DispatchRequest(
            raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。"
        )
        self.dispatch = Dispatcher().dispatch(self.request)
        self.config = OpenAIProviderConfig()

    def test_success_persists_three_receipts_and_v13_bundle(self) -> None:
        harness = _ProviderHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            result = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-success",
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(result["status"], "OPENAI_DECOMPOSITION_COMPLETED")
            self.assertEqual([stage for stage, _ in harness.calls], [
                "research_intent",
                "question_graph",
                "scientific_review",
            ])
            self.assertEqual(set(result["provider_calls"]), {
                "research_intent",
                "question_graph",
                "scientific_review",
            })
            bundle_id = result["decomposition_bundle"]["decomposition_bundle_id"]
            bundle = TaskDecompositionBundleStore(runs_root).load(
                task_id="orchestration-success",
                decomposition_bundle_id=bundle_id,
            )
            self.assertEqual(bundle.manifest["schema_version"], "1.3.0")
            self.assertIsNotNone(bundle.research_intent_provider_call_receipt)
            self.assertIsNotNone(bundle.question_graph_provider_call_receipt)
            self.assertIsNotNone(bundle.scientific_review_provider_call_receipt)

    def test_process_restart_resumes_all_calls_and_same_bundle_without_charge(self) -> None:
        harness = _ProviderHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            first = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-resume",
                attempt_label="attempt-1",
                config=self.config,
            )
            second = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-resume",
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(len(harness.calls), 3)
            self.assertEqual(second["resumed_stages"], [
                "research_intent",
                "question_graph",
                "scientific_review",
            ])
            self.assertEqual(
                first["decomposition_bundle"]["decomposition_bundle_id"],
                second["decomposition_bundle"]["decomposition_bundle_id"],
            )

    def test_failed_question_receipt_stops_review_and_is_not_called_again(self) -> None:
        harness = _ProviderHarness(fail_question_graph=True)
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            first = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-failed-question",
                attempt_label="attempt-1",
                config=self.config,
            )
            second = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-failed-question",
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                first["status"],
                "OPENAI_DECOMPOSITION_PROVIDER_CALL_FAILED",
            )
            self.assertEqual(first["stopped_after"], "question_graph")
            self.assertEqual([stage for stage, _ in harness.calls], [
                "research_intent",
                "question_graph",
            ])
            self.assertEqual(second["status"], first["status"])
            self.assertEqual(len(harness.calls), 2)
            self.assertEqual(second["resumed_stages"], [
                "research_intent",
                "question_graph",
            ])

    def test_new_attempt_label_creates_new_calls_and_bundle(self) -> None:
        harness = _ProviderHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            first = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-new-attempt",
                attempt_label="attempt-1",
                config=self.config,
            )
            second = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-new-attempt",
                attempt_label="attempt-2",
                config=self.config,
            )

            self.assertEqual(len(harness.calls), 6)
            self.assertNotEqual(first["orchestration_id"], second["orchestration_id"])
            self.assertNotEqual(
                first["decomposition_bundle"]["decomposition_bundle_id"],
                second["decomposition_bundle"]["decomposition_bundle_id"],
            )

    def test_review_revise_never_persists_decomposition_bundle(self) -> None:
        harness = _ProviderHarness(revise_review=True)
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            result = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-review-revise",
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                result["status"],
                "OPENAI_DECOMPOSITION_REVIEW_REQUIRES_ACTION",
            )
            self.assertEqual(result["scientific_review"]["status"], "REVISE")
            self.assertFalse(
                (runs_root / "orchestration-review-revise" / "decomposition").exists()
            )

    def test_tampered_resumed_call_fails_closed_without_new_provider_call(self) -> None:
        harness = _ProviderHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            first = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-tamper",
                attempt_label="attempt-1",
                config=self.config,
            )
            intent_call_id = first["provider_calls"]["research_intent"]["call_id"]
            response_path = (
                runs_root
                / "orchestration-tamper"
                / "provider_calls"
                / intent_call_id
                / "response.json"
            )
            response_path.write_text("{}", encoding="utf-8")

            second = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-tamper",
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                second["status"],
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
            )
            self.assertEqual(second["stopped_after"], "research_intent")
            self.assertEqual(len(harness.calls), 3)

    def test_hard_kill_marker_blocks_same_attempt_from_calling_again(self) -> None:
        harness = _ProviderHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            crashing = OpenAIDecompositionOrchestrator(
                runs_root=runs_root,
                intent_client_factory=harness.intent_factory,
                question_graph_client_factory=(
                    lambda **kwargs: _CrashBeforeReceiptQuestionClient()
                ),
                scientific_review_client_factory=harness.review_factory,
            )
            with self.assertRaises(KeyboardInterrupt):
                crashing.run(
                    request=self.request,
                    dispatch=self.dispatch,
                    task_id="orchestration-hard-kill",
                    attempt_label="attempt-1",
                    config=self.config,
                )

            retry_harness = _ProviderHarness()
            retried = _orchestrator(runs_root, retry_harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-hard-kill",
                attempt_label="attempt-1",
                config=self.config,
            )

            self.assertEqual(
                retried["status"],
                "OPENAI_DECOMPOSITION_INFLIGHT_UNKNOWN",
            )
            self.assertEqual(retried["stopped_after"], "question_graph")
            self.assertEqual(retried["resumed_stages"], ["research_intent"])
            self.assertEqual(retry_harness.calls, [])

    def test_concurrent_same_identity_runs_only_three_provider_calls(self) -> None:
        harness = _ProviderHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"

            def run_once() -> dict[str, Any]:
                return _orchestrator(runs_root, harness).run(
                    request=self.request,
                    dispatch=self.dispatch,
                    task_id="orchestration-concurrent",
                    attempt_label="attempt-1",
                    config=self.config,
                )

            with ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(lambda _: run_once(), range(4)))

            self.assertTrue(
                all(
                    result["status"] == "OPENAI_DECOMPOSITION_COMPLETED"
                    for result in results
                )
            )
            self.assertEqual(len(harness.calls), 3)
            self.assertEqual(
                len(
                    {
                        result["decomposition_bundle"]["decomposition_bundle_id"]
                        for result in results
                    }
                ),
                1,
            )

    def test_attempt_mismatch_does_not_report_foreign_receipt_as_resumed(self) -> None:
        harness = _ProviderHarness()
        forced_id = "decomposition_orchestration_forced_mismatch"
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            with patch(
                "pca_research_agent.decomposition.orchestration._orchestration_id",
                return_value=forced_id,
            ):
                _orchestrator(runs_root, harness).run(
                    request=self.request,
                    dispatch=self.dispatch,
                    task_id="orchestration-mismatch",
                    attempt_label="attempt-1",
                    config=self.config,
                )
                changed = DispatchRequest(
                    raw_text="系统研究 TP53 与前列腺癌总生存的关系。"
                )
                result = _orchestrator(runs_root, harness).run(
                    request=changed,
                    dispatch=Dispatcher().dispatch(changed),
                    task_id="orchestration-mismatch",
                    attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
            )
            self.assertEqual(result["provider_calls"], {})
            self.assertEqual(result["resumed_stages"], [])
            self.assertEqual(len(harness.calls), 3)

    def test_symlinked_task_root_returns_structured_artifact_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            runs_root = root / "runs"
            runs_root.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (runs_root / "orchestration-symlink").symlink_to(
                outside,
                target_is_directory=True,
            )

            result = CodexHostBridge(
                e2n_runs_root=runs_root,
            ).run_openai_decomposition_orchestration(
                self.request.raw_text,
                "orchestration-symlink",
            )

            self.assertEqual(
                result["status"],
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
            )

    def test_completed_attempt_resumes_without_api_key(self) -> None:
        harness = _ProviderHarness()
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            first = _orchestrator(runs_root, harness).run(
                request=self.request,
                dispatch=self.dispatch,
                task_id="orchestration-resume-no-key",
                attempt_label="attempt-1",
                config=self.config,
            )
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                second = OpenAIDecompositionOrchestrator(
                    runs_root=runs_root,
                ).run(
                    request=self.request,
                    dispatch=self.dispatch,
                    task_id="orchestration-resume-no-key",
                    attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(second["status"], "OPENAI_DECOMPOSITION_COMPLETED")
            self.assertEqual(second["resumed_stages"], [
                "research_intent",
                "question_graph",
                "scientific_review",
            ])
            self.assertEqual(
                first["decomposition_bundle"]["decomposition_bundle_id"],
                second["decomposition_bundle"]["decomposition_bundle_id"],
            )

    def test_registry_drift_before_bundle_persistence_is_structured(self) -> None:
        harness = _ProviderHarness()
        stable = "a" * 64
        changed = "b" * 64
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            with patch(
                "pca_research_agent.decomposition.orchestration._registry_fingerprint",
                side_effect=[stable, stable, stable, stable, changed],
            ):
                result = _orchestrator(runs_root, harness).run(
                    request=self.request,
                    dispatch=self.dispatch,
                    task_id="orchestration-registry-drift",
                    attempt_label="attempt-1",
                    config=self.config,
                )

            self.assertEqual(
                result["status"],
                "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
            )
            self.assertEqual(result["stopped_after"], "bundle_persistence")
            self.assertEqual(len(result["provider_calls"]), 3)
            self.assertEqual(len(harness.calls), 3)
            self.assertNotIn("decomposition_bundle", result)

    def test_missing_key_fails_before_initial_runs_root_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                result = CodexHostBridge(
                    e2n_runs_root=runs_root,
                ).run_openai_decomposition_orchestration(
                    self.request.raw_text,
                    "orchestration-no-key",
                )

            self.assertEqual(
                result["status"],
                "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
            )
            self.assertFalse(runs_root.exists())

    def test_cli_exit_codes_follow_terminal_or_action_required_status(self) -> None:
        completed = {
            "schema_version": "1.0.0",
            "status": "OPENAI_DECOMPOSITION_COMPLETED",
            "task_id": "orchestration-cli",
        }
        action_required = {
            "schema_version": "1.0.0",
            "status": "OPENAI_DECOMPOSITION_REVIEW_REQUIRES_ACTION",
            "task_id": "orchestration-cli",
        }
        configuration_error = {
            "schema_version": "1.0.0",
            "status": "OPENAI_DECOMPOSITION_PROVIDER_CONFIGURATION_ERROR",
            "task_id": "orchestration-cli",
        }
        for result, expected_exit in (
            (completed, 0),
            (action_required, 1),
            (configuration_error, 2),
        ):
            stdout = StringIO()
            with (
                patch.object(
                    CodexHostBridge,
                    "run_openai_decomposition_orchestration",
                    return_value=result,
                ),
                redirect_stdout(stdout),
            ):
                exit_code = main(
                    [
                        "run-openai-decomposition",
                        "--task-id",
                        "orchestration-cli",
                        "--text",
                        self.request.raw_text,
                        "--compact",
                    ]
                )
            self.assertEqual(exit_code, expected_exit)
            self.assertEqual(json.loads(stdout.getvalue())["status"], result["status"])


if __name__ == "__main__":
    unittest.main()
