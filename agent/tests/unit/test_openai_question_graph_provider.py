from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from pca_research_agent.decomposition.composer import (
    QuestionGraphCompositionError,
    StructuredQuestionGraphComposer,
)
from pca_research_agent.decomposition.prompts import (
    question_graph_provider_input_payload,
)
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIQuestionGraphClient,
    ProviderCallStore,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT_ROOT / "schemas"


def _baseline():
    request = DispatchRequest(raw_text="神经内分泌前列腺癌有什么特征？")
    dispatch = Dispatcher().dispatch(request)
    graph = ScientificDecomposer().decompose(request, dispatch)
    return request, dispatch, graph


def _selection(node_id: str) -> dict[str, object]:
    return {
        "selected_nodes": [
            {
                "node_id": node_id,
                "question": "哪些证据能够区分 NEPC 谱系状态与真实谱系转变？",
                "why_included": "谱系变化决定这一疾病实体应如何解释。",
                "selection_reason": "该节点直接回答研究者提出的 NEPC 特征问题。",
            }
        ]
    }


class _FakeUsage:
    def to_dict(self) -> dict[str, object]:
        return {
            "input_tokens": 400,
            "input_tokens_details": {"cached_tokens": 80},
            "output_tokens": 120,
            "output_tokens_details": {"reasoning_tokens": 40},
            "total_tokens": 520,
        }


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.id = "resp_question_graph_test"
        self.model = "gpt-5.6-sol"
        self.status = "completed"
        self.error = None
        self.output_text = json.dumps(payload, ensure_ascii=False)
        self.usage = _FakeUsage()
        self._request_id = "req_question_graph_test"

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "model": self.model,
            "status": self.status,
            "error": self.error,
            "output_text": self.output_text,
            "usage": self.usage.to_dict(),
        }


class _FakeResponses:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(dict(kwargs))
        return self.response


class _FakeOpenAIClient:
    def __init__(self, response: object) -> None:
        self.responses = _FakeResponses(response)


class OpenAIQuestionGraphProviderTests(unittest.TestCase):
    def test_success_is_tool_free_strict_and_closes_dependencies_locally(self) -> None:
        request, dispatch, baseline = _baseline()
        node_id = "disease_entity_nepc_characteristics__lineage_evolution"
        fake = _FakeOpenAIClient(_FakeResponse(_selection(node_id)))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIQuestionGraphClient(
                task_id="question-graph-provider",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_question_graph",
            )
            graph = ScientificDecomposer(
                question_composer=StructuredQuestionGraphComposer(client),
            ).decompose(request, dispatch)

            self.assertEqual(graph.source.value, "STRUCTURED_MODEL")
            self.assertEqual(
                {node.node_id for node in graph.nodes},
                {
                    "disease_entity_nepc_characteristics__definition_context",
                    node_id,
                },
            )
            self.assertEqual(len(fake.responses.calls), 1)
            api_request = fake.responses.calls[0]
            self.assertNotIn("tools", api_request)
            self.assertNotIn("tool_choice", api_request)
            self.assertFalse(api_request["store"])
            self.assertEqual(api_request["truncation"], "disabled")
            output_format = api_request["text"]["format"]  # type: ignore[index]
            self.assertEqual(output_format["name"], "question_graph_candidate")
            self.assertTrue(output_format["strict"])

            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.operation, "question_graph_composition")
            self.assertEqual(receipt.prompt_version, "question_graph.v1")
            bundle = ProviderCallStore(
                Path(temp_dir),
                schema_root=SCHEMA_ROOT,
            ).load(
                task_id="question-graph-provider",
                call_id="provider_call_question_graph",
            )
            expected_input = json.loads(
                json.dumps(
                    question_graph_provider_input_payload(
                        baseline.intent.to_dict(),
                        [asdict(node) for node in baseline.nodes],
                    ),
                    ensure_ascii=False,
                )
            )
            self.assertEqual(bundle.request["input_payload"], expected_input)
            self.assertNotIn("system_rules", bundle.request["input_payload"])
            self.assertNotIn("output_contract", bundle.request["input_payload"])

    def test_duplicate_selection_is_rejected_after_success_receipt(self) -> None:
        request, dispatch, baseline = _baseline()
        node_id = baseline.nodes[0].node_id
        duplicate = _selection(node_id)
        duplicate["selected_nodes"].append(  # type: ignore[union-attr]
            dict(duplicate["selected_nodes"][0])  # type: ignore[index]
        )
        fake = _FakeOpenAIClient(_FakeResponse(duplicate))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIQuestionGraphClient(
                task_id="question-graph-duplicate",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_question_graph_duplicate",
            )
            with self.assertRaisesRegex(
                QuestionGraphCompositionError,
                "more than once",
            ):
                ScientificDecomposer(
                    question_composer=StructuredQuestionGraphComposer(client),
                ).decompose(request, dispatch)
            self.assertEqual(client.last_receipt.status, "SUCCESS")  # type: ignore[union-attr]

    def test_empty_selection_fails_schema_and_persists_failed_receipt(self) -> None:
        request, dispatch, _ = _baseline()
        fake = _FakeOpenAIClient(_FakeResponse({"selected_nodes": []}))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIQuestionGraphClient(
                task_id="question-graph-empty",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_question_graph_empty",
            )
            with self.assertRaises(OpenAIProviderCallError):
                ScientificDecomposer(
                    question_composer=StructuredQuestionGraphComposer(client),
                ).decompose(request, dispatch)
            self.assertEqual(client.last_receipt.status, "FAILED")  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
