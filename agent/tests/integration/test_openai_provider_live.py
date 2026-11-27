from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.decomposition.intent import StructuredResearchIntentExtractor
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.providers import OpenAIResearchIntentClient


@unittest.skipUnless(
    os.environ.get("PCA_RUN_OPENAI_PROVIDER_LIVE") == "1",
    "set PCA_RUN_OPENAI_PROVIDER_LIVE=1 to run the paid OpenAI provider smoke",
)
class OpenAIProviderLiveTests(unittest.TestCase):
    def test_gpt_5_6_sol_extracts_one_research_intent_with_receipt(self) -> None:
        if not os.environ.get("OPENAI_API_KEY"):
            self.fail("OPENAI_API_KEY is required when the paid live smoke is enabled")

        request = DispatchRequest(
            raw_text="系统研究 TP53 与前列腺癌 PFS 的预后关系。",
        )
        dispatch = Dispatcher().dispatch(request)
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIResearchIntentClient(
                task_id="openai-provider-live-smoke",
                runs_root=Path(temp_dir),
            )
            intent = StructuredResearchIntentExtractor(client).extract(
                request,
                request.raw_text,
                dispatch,
            )

            self.assertEqual(intent.context.disease.values, ("prostate_cancer",))
            self.assertIn("PFS", intent.context.clinical_endpoint.values)
            self.assertTrue(
                any(subject.normalized_name == "TP53" for subject in intent.subjects)
            )
            receipt = client.last_receipt
            self.assertIsNotNone(receipt)
            assert receipt is not None
            self.assertEqual(receipt.status, "SUCCESS")
            self.assertEqual(receipt.model_requested, "gpt-5.6-sol")
            self.assertIsNotNone(receipt.response_id)
            self.assertIsNotNone(receipt.request_id)
            self.assertGreater(receipt.usage["total_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
