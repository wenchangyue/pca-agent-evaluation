from __future__ import annotations

import json
import unittest
from pathlib import Path

from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.review.models import ScientificReviewStatus
from pca_research_agent.review.prompts import (
    SCIENTIFIC_REVIEW_DIMENSIONS,
    SCIENTIFIC_REVIEW_SYSTEM_RULES,
    SCIENTIFIC_REVIEW_SYSTEM_RULES_V1,
)
from pca_research_agent.review.service import (
    ScientificReviewer,
    ScientificReviewError,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _FakeReviewClient:
    def __init__(self, payload: object) -> None:
        self.payload = payload
        self.called = False

    def review_question_graph(self, payload: object) -> object:
        del payload
        self.called = True
        return self.payload


def _graph(text: str = "神经内分泌前列腺癌有什么特征？"):
    request = DispatchRequest(raw_text=text)
    dispatch = Dispatcher().dispatch(request)
    return ScientificDecomposer().decompose(request, dispatch)


def _approve_payload(graph) -> dict[str, object]:
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} is adequate for this candidate graph.",
                "affected_node_ids": [],
            }
            for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
        ],
        "node_reviews": [
            {
                "node_id": node.node_id,
                "verdict": "KEEP",
                "rationale": "This node is relevant and proportionate to the input.",
                "revised_question": None,
            }
            for node in graph.nodes
        ],
        "missing_questions": [],
        "clarification_questions": [],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": "The candidate graph is suitable for capability retrieval.",
    }


class ScientificReviewerTests(unittest.TestCase):
    def test_candidate_without_model_remains_pending(self) -> None:
        review = ScientificReviewer().review(_graph())
        self.assertEqual(review.status, ScientificReviewStatus.PENDING_MODEL_REVIEW)
        self.assertFalse(review.can_proceed_to_capability_retrieval)
        self.assertEqual(review.next_stage, "SCIENTIFIC_REVIEW_REQUIRED")

    def test_model_request_declares_edge_direction(self) -> None:
        request = ScientificReviewer().build_model_request(_graph())
        self.assertEqual(
            request["edge_semantics"],
            "For every edge, target DEPENDS_ON source.",
        )
        self.assertNotEqual(
            SCIENTIFIC_REVIEW_SYSTEM_RULES,
            SCIENTIFIC_REVIEW_SYSTEM_RULES_V1,
        )
        self.assertIn(
            "target DEPENDS_ON source",
            SCIENTIFIC_REVIEW_SYSTEM_RULES,
        )

    def test_unresolved_clarification_blocks_model_review(self) -> None:
        graph = _graph("系统研究 TP53 在前列腺癌中的预后价值。")
        client = _FakeReviewClient({})
        review = ScientificReviewer(client).review(graph)
        self.assertEqual(review.status, ScientificReviewStatus.NEEDS_CLARIFICATION)
        self.assertFalse(client.called)
        self.assertTrue(review.clarification_questions)

    def test_valid_complete_review_approves_capability_retrieval(self) -> None:
        graph = _graph()
        review = ScientificReviewer(_FakeReviewClient(_approve_payload(graph))).review(graph)
        self.assertEqual(review.status, ScientificReviewStatus.APPROVED)
        self.assertTrue(review.can_proceed_to_capability_retrieval)
        self.assertEqual(len(review.dimension_results), 7)
        self.assertEqual(len(review.node_reviews), len(graph.nodes))

    def test_missing_review_dimension_is_rejected(self) -> None:
        graph = _graph()
        payload = _approve_payload(graph)
        payload["dimension_results"] = payload["dimension_results"][:-1]
        with self.assertRaisesRegex(ScientificReviewError, "Missing review dimensions"):
            ScientificReviewer(_FakeReviewClient(payload)).review(graph)

    def test_missing_node_review_is_rejected(self) -> None:
        graph = _graph()
        payload = _approve_payload(graph)
        payload["node_reviews"] = payload["node_reviews"][:-1]
        with self.assertRaisesRegex(ScientificReviewError, "Missing node reviews"):
            ScientificReviewer(_FakeReviewClient(payload)).review(graph)

    def test_unknown_node_reference_is_rejected(self) -> None:
        graph = _graph()
        payload = _approve_payload(graph)
        payload["node_reviews"][0]["node_id"] = "invented__node"
        with self.assertRaisesRegex(ScientificReviewError, "unknown node"):
            ScientificReviewer(_FakeReviewClient(payload)).review(graph)

    def test_approve_cannot_hide_a_node_revision(self) -> None:
        graph = _graph()
        payload = _approve_payload(graph)
        payload["node_reviews"][0]["verdict"] = "REVISE"
        payload["node_reviews"][0]["revised_question"] = "A repaired question."
        with self.assertRaisesRegex(ScientificReviewError, "APPROVE conflicts"):
            ScientificReviewer(_FakeReviewClient(payload)).review(graph)

    def test_revision_returns_to_decomposer_without_mutating_graph(self) -> None:
        graph = _graph()
        original_question = graph.nodes[0].question
        payload = _approve_payload(graph)
        payload["overall_recommendation"] = "REVISE"
        payload["dimension_results"][0]["verdict"] = "FAIL"
        payload["dimension_results"][0]["affected_node_ids"] = [graph.nodes[0].node_id]
        payload["node_reviews"][0]["verdict"] = "REVISE"
        payload["node_reviews"][0]["revised_question"] = (
            "明确区分 treatment-emergent 与 de novo NEPC 的研究问题。"
        )
        payload["revision_instructions"] = [
            "Return to the decomposer and separate the two NEPC contexts."
        ]
        review = ScientificReviewer(_FakeReviewClient(payload)).review(graph)
        self.assertEqual(review.status, ScientificReviewStatus.REVISE)
        self.assertEqual(review.next_stage, "DECOMPOSITION_REPAIR")
        self.assertFalse(review.can_proceed_to_capability_retrieval)
        self.assertEqual(graph.nodes[0].question, original_question)

    def test_output_matches_top_level_schema_contract(self) -> None:
        graph = _graph()
        payload = (
            ScientificReviewer(_FakeReviewClient(_approve_payload(graph))).review(graph).to_dict()
        )
        schema = json.loads(
            (PROJECT_ROOT / "schemas" / "scientific_review.schema.json").read_text(encoding="utf-8")
        )
        self.assertEqual(set(payload), set(schema["required"]))
        self.assertIn(payload["status"], schema["properties"]["status"]["enum"])
        self.assertIn(payload["source"], schema["properties"]["source"]["enum"])


if __name__ == "__main__":
    unittest.main()
