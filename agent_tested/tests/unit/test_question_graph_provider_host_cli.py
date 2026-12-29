from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pca_research_agent.cli import main
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIProviderConfigurationError,
)


def _selected_node() -> dict[str, object]:
    return {
        "node_id": "disease_entity_nepc_characteristics__lineage_evolution",
        "question": "哪些证据能够区分 NEPC 谱系状态与真实谱系转变？",
        "why_included": "谱系变化决定这一疾病实体应如何解释。",
        "selection_reason": "该节点直接回答研究者提出的 NEPC 特征问题。",
    }


class _SuccessfulProvider:
    def __init__(self, **kwargs: object) -> None:
        del kwargs
        self.last_receipt = SimpleNamespace(
            to_dict=lambda: {
                "call_id": "provider_call_host_graph",
                "operation": "question_graph_composition",
                "status": "SUCCESS",
            }
        )

    def compose_question_graph(self, payload: dict[str, object]) -> dict[str, object]:
        if set(payload) != {
            "system_rules",
            "research_intent",
            "candidate_nodes",
            "output_contract",
        }:
            raise AssertionError("Host did not send the stable question-graph contract")
        return {"selected_nodes": [_selected_node()]}


class QuestionGraphProviderHostCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = "请系统研究 NEPC 的特征。"

    def test_host_returns_exact_receipt_and_dependency_closed_graph(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            bridge = CodexHostBridge(e2n_runs_root=Path(temp_dir))
            intent = bridge.prepare_intent(self.text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIQuestionGraphClient",
                _SuccessfulProvider,
            ):
                result = bridge.run_openai_question_graph_composition(
                    self.text,
                    "host-question-graph",
                    intent,
                )

        self.assertEqual(result["status"], "QUESTION_GRAPH_COMPLETED")
        self.assertEqual(
            result["provider_call"]["call_id"],
            "provider_call_host_graph",
        )
        self.assertEqual(
            {node["node_id"] for node in result["research_question_graph"]["nodes"]},
            {
                "disease_entity_nepc_characteristics__definition_context",
                "disease_entity_nepc_characteristics__lineage_evolution",
            },
        )

    def test_host_preserves_failed_provider_receipt(self) -> None:
        class _FailedProvider:
            def __init__(self, **kwargs: object) -> None:
                del kwargs
                self.last_receipt = SimpleNamespace(
                    to_dict=lambda: {
                        "call_id": "provider_call_host_graph_failed",
                        "operation": "question_graph_composition",
                        "status": "FAILED",
                    }
                )

            def compose_question_graph(self, payload: object) -> dict[str, object]:
                del payload
                raise OpenAIProviderCallError(
                    "OpenAI QuestionGraph call failed: RuntimeError",
                    call_id="provider_call_host_graph_failed",
                    receipt_path=(
                        "host-question-graph-failed/provider_calls/"
                        "provider_call_host_graph_failed/receipt.json"
                    ),
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            bridge = CodexHostBridge(e2n_runs_root=Path(temp_dir))
            intent = bridge.prepare_intent(self.text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIQuestionGraphClient",
                _FailedProvider,
            ):
                result = bridge.run_openai_question_graph_composition(
                    self.text,
                    "host-question-graph-failed",
                    intent,
                )

        self.assertEqual(result["status"], "QUESTION_GRAPH_PROVIDER_CALL_FAILED")
        self.assertEqual(result["provider_call"]["status"], "FAILED")
        self.assertIn("receipt.json", result["receipt_path"])

    def test_host_rejects_duplicate_selection_but_preserves_success_receipt(self) -> None:
        class _DuplicateProvider(_SuccessfulProvider):
            def compose_question_graph(
                self,
                payload: dict[str, object],
            ) -> dict[str, object]:
                del payload
                selected = _selected_node()
                return {"selected_nodes": [selected, dict(selected)]}

        with tempfile.TemporaryDirectory() as temp_dir:
            bridge = CodexHostBridge(e2n_runs_root=Path(temp_dir))
            intent = bridge.prepare_intent(self.text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIQuestionGraphClient",
                _DuplicateProvider,
            ):
                result = bridge.run_openai_question_graph_composition(
                    self.text,
                    "host-question-graph-duplicate",
                    intent,
                )

        self.assertEqual(result["status"], "QUESTION_GRAPH_CANDIDATE_REJECTED")
        self.assertEqual(result["provider_call"]["status"], "SUCCESS")
        self.assertIn("more than once", result["error"])

    def test_host_configuration_error_occurs_without_provider_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            bridge = CodexHostBridge(e2n_runs_root=Path(temp_dir))
            intent = bridge.prepare_intent(self.text)["candidate_intent"]
            with patch(
                "pca_research_agent.host_bridge.OpenAIQuestionGraphClient",
                side_effect=OpenAIProviderConfigurationError("missing API key"),
            ):
                result = bridge.run_openai_question_graph_composition(
                    self.text,
                    "host-question-graph-no-key",
                    intent,
                )

        self.assertEqual(
            result["status"],
            "QUESTION_GRAPH_PROVIDER_CONFIGURATION_ERROR",
        )
        self.assertNotIn("provider_call", result)

    def test_cli_returns_completed_graph_and_zero_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bridge = CodexHostBridge(e2n_runs_root=root)
            intent = bridge.prepare_intent(self.text)["candidate_intent"]
            intent_path = root / "intent.json"
            intent_path.write_text(
                json.dumps(intent, ensure_ascii=False),
                encoding="utf-8",
            )
            stdout = StringIO()
            with (
                patch(
                    "pca_research_agent.host_bridge.OpenAIQuestionGraphClient",
                    _SuccessfulProvider,
                ),
                redirect_stdout(stdout),
            ):
                exit_code = main(
                    [
                        "compose-question-graph",
                        "--task-id",
                        "cli-question-graph",
                        "--text",
                        self.text,
                        "--intent-file",
                        str(intent_path),
                        "--runs-root",
                        str(root),
                        "--compact",
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["status"], "QUESTION_GRAPH_COMPLETED")

    def test_cli_without_api_key_fails_before_provider_artifact_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bridge = CodexHostBridge(e2n_runs_root=root)
            intent = bridge.prepare_intent(self.text)["candidate_intent"]
            intent_path = root / "intent.json"
            intent_path.write_text(
                json.dumps(intent, ensure_ascii=False),
                encoding="utf-8",
            )
            runs_root = root / "runs"
            stdout = StringIO()
            with (
                patch.dict(os.environ, {"OPENAI_API_KEY": ""}),
                redirect_stdout(stdout),
            ):
                exit_code = main(
                    [
                        "compose-question-graph",
                        "--task-id",
                        "cli-question-graph-no-key",
                        "--text",
                        self.text,
                        "--intent-file",
                        str(intent_path),
                        "--runs-root",
                        str(runs_root),
                        "--compact",
                    ]
                )

        self.assertEqual(exit_code, 2)
        output = json.loads(stdout.getvalue())
        self.assertEqual(
            output["status"],
            "QUESTION_GRAPH_PROVIDER_CONFIGURATION_ERROR",
        )
        self.assertFalse(runs_root.exists())


if __name__ == "__main__":
    unittest.main()
