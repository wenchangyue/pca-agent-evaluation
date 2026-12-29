from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIScientificReviewClient,
    ProviderCallStore,
)
from pca_research_agent.review.prompts import (
    SCIENTIFIC_REVIEW_DIMENSIONS,
    scientific_review_provider_input_payload,
)
from pca_research_agent.review.service import ScientificReviewer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT_ROOT / "schemas"


def _graph():
    request = DispatchRequest(raw_text="神经内分泌前列腺癌有什么特征？")
    return ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )


def _approve_payload(graph) -> dict[str, object]:
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} is adequate for this graph.",
                "affected_node_ids": [],
            }
            for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
        ],
        "node_reviews": [
            {
                "node_id": node.node_id,
                "verdict": "KEEP",
                "rationale": "The node is relevant and proportionate.",
                "revised_question": None,
            }
            for node in graph.nodes
        ],
        "missing_questions": [],
        "clarification_questions": [],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": "The graph may proceed to capability retrieval.",
    }


class _FakeUsage:
    def to_dict(self) -> dict[str, object]:
        return {
            "input_tokens": 500,
            "input_tokens_details": {"cached_tokens": 100},
            "output_tokens": 250,
            "output_tokens_details": {"reasoning_tokens": 80},
            "total_tokens": 750,
        }


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.id = "resp_review_test"
        self.model = "gpt-5.6-sol"
        self.status = "completed"
        self.error = None
        self.output_text = json.dumps(payload, ensure_ascii=False)
        self.usage = _FakeUsage()
        self._request_id = "req_review_test"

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


class OpenAIScientificReviewProviderTests(unittest.TestCase):
    def test_success_is_tool_free_strict_and_persists_exact_review_input(self) -> None:
        graph = _graph()
        fake = _FakeOpenAIClient(_FakeResponse(_approve_payload(graph)))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIScientificReviewClient(
                task_id="scientific-review-provider",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_scientific_review",
            )
            reviewer = ScientificReviewer(client)
            expected_request = json.loads(
                json.dumps(
                    scientific_review_provider_input_payload(graph.to_dict()),
                    ensure_ascii=False,
                )
            )
            review = reviewer.review(graph)

            self.assertEqual(review.status.value, "APPROVED")
            self.assertTrue(review.can_proceed_to_capability_retrieval)
            self.assertEqual(len(fake.responses.calls), 1)
            api_request = fake.responses.calls[0]
            self.assertNotIn("tools", api_request)
            self.assertFalse(api_request["store"])
            self.assertEqual(api_request["truncation"], "disabled")
            self.assertEqual(api_request["reasoning"], {"effort": "medium"})
            output_format = api_request["text"]["format"]  # type: ignore[index]
            self.assertEqual(output_format["name"], "scientific_review_candidate")
            self.assertTrue(output_format["strict"])

            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.operation, "scientific_review")
            self.assertEqual(receipt.prompt_version, "scientific_review.v2")
            self.assertEqual(receipt.status, "SUCCESS")
            bundle = ProviderCallStore(
                Path(temp_dir),
                schema_root=SCHEMA_ROOT,
            ).load(
                task_id="scientific-review-provider",
                call_id="provider_call_scientific_review",
            )
            self.assertEqual(bundle.request["input_payload"], expected_request)
            self.assertEqual(bundle.outcome["parsed_output"], _approve_payload(graph))

    def test_candidate_schema_failure_persists_failed_call(self) -> None:
        graph = _graph()
        invalid = _approve_payload(graph)
        invalid["dimension_results"] = invalid["dimension_results"][:-1]  # type: ignore[index]
        fake = _FakeOpenAIClient(_FakeResponse(invalid))
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIScientificReviewClient(
                task_id="scientific-review-invalid",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_scientific_review_invalid",
            )
            with self.assertRaises(OpenAIProviderCallError):
                ScientificReviewer(client).review(graph)
            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.status, "FAILED")
            self.assertEqual(receipt.operation, "scientific_review")
            self.assertEqual(receipt.error["error_type"], "ValueError")  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
