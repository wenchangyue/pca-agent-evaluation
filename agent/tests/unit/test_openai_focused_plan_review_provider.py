from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.planning.focus import (
    FocusedPlanError,
    FocusedPlanReviewer,
)
from pca_research_agent.planning.focus_prompts import (
    focused_plan_review_provider_input_payload,
)
from pca_research_agent.providers import (
    OpenAIFocusedPlanReviewClient,
    OpenAIProviderConfigurationError,
    ProviderCallStore,
)
from tests.unit.test_focused_plan_compiler import (
    _ApprovingReviewClient,
    _candidate_fixture,
)
from tests.unit.test_openai_focused_plan_selection_provider import (
    SCHEMA_ROOT,
    _FakeOpenAIClient,
    _FakeResponse,
)


class _StaticFocusedReviewClient:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def review_question_graph(self, request):
        del request
        return self.payload


class OpenAIFocusedPlanReviewProviderTests(unittest.TestCase):
    def test_review_sends_full_omission_packet_and_binds_v1_1_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-review-provider"
            compiler, candidate, _ = _candidate_fixture(root, task_id=task_id)
            request = FocusedPlanReviewer.build_model_request(candidate)
            provider_output = _ApprovingReviewClient(
                summary="The bounded focus and all visible omissions are approved."
            ).review_question_graph(request)
            fake = _FakeOpenAIClient(_FakeResponse(provider_output))
            client = OpenAIFocusedPlanReviewClient(
                task_id=task_id,
                runs_root=root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_focused_review",
            )

            receipt = FocusedPlanReviewer(client).review(
                candidate,
                review_provider_call_id="provider_call_focused_review",
            )

            self.assertEqual(receipt.schema_version, "1.1.0")
            self.assertEqual(
                receipt.review_provider_call_id,
                "provider_call_focused_review",
            )
            self.assertEqual(
                compiler.verify_review_receipt(
                    candidate=candidate,
                    review_receipt=receipt,
                ),
                receipt,
            )
            api_request = fake.responses.calls[0]
            self.assertNotIn("tools", api_request)
            self.assertNotIn("tool_choice", api_request)
            sent = json.loads(api_request["input"][0]["content"][0]["text"])
            self.assertEqual(
                sent,
                json.loads(
                    json.dumps(
                        focused_plan_review_provider_input_payload(
                            candidate.focused_graph.to_dict(),
                            candidate.review_context(),
                        ),
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                ),
            )
            self.assertEqual(
                len(sent["focus_provenance"]["node_partitions"]),
                len(candidate.node_partitions),
            )
            self.assertNotIn("output_contract", sent)
            self.assertNotIn("system_rules", sent)
            bundle = ProviderCallStore(root).load(
                task_id=task_id,
                call_id="provider_call_focused_review",
            )
            self.assertEqual(
                bundle.receipt.operation,
                "focused_plan_scientific_review",
            )

    def test_review_contract_drift_fails_before_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-review-contract"
            _, candidate, _ = _candidate_fixture(root, task_id=task_id)
            request = FocusedPlanReviewer.build_model_request(candidate)
            request["focus_provenance"] = {}
            fake = _FakeOpenAIClient(_FakeResponse({}))
            client = OpenAIFocusedPlanReviewClient(
                task_id=task_id,
                runs_root=root,
                client=fake,
                schema_root=SCHEMA_ROOT,
            )

            with self.assertRaises(OpenAIProviderConfigurationError):
                client.review_question_graph(request)
            self.assertEqual(fake.responses.calls, [])
            self.assertFalse((root / task_id / "provider_calls").exists())

    def test_review_receipt_rejects_provider_output_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-review-output-drift"
            compiler, candidate, _ = _candidate_fixture(root, task_id=task_id)
            request = FocusedPlanReviewer.build_model_request(candidate)
            provider_output = _ApprovingReviewClient(
                summary="The Provider-approved focused review."
            ).review_question_graph(request)
            fake = _FakeOpenAIClient(_FakeResponse(provider_output))
            client = OpenAIFocusedPlanReviewClient(
                task_id=task_id,
                runs_root=root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_focused_review_drift",
            )
            client.review_question_graph(request)
            altered_output = _ApprovingReviewClient(
                summary="A substituted review not returned by the Provider."
            ).review_question_graph(request)
            forged_receipt = FocusedPlanReviewer(
                _StaticFocusedReviewClient(altered_output)
            ).review(
                candidate,
                review_provider_call_id="provider_call_focused_review_drift",
            )

            with self.assertRaisesRegex(
                FocusedPlanError,
                "differs from its Provider structured output",
            ):
                compiler.verify_review_receipt(
                    candidate=candidate,
                    review_receipt=forged_receipt,
                )


if __name__ == "__main__":
    unittest.main()
