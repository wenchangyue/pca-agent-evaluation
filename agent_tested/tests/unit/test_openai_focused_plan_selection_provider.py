from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.planning.focus import (
    FocusCapabilitySelection,
    FocusedPlanCompiler,
    FocusedPlanError,
    focused_plan_runtime_eligible_selections,
)
from pca_research_agent.planning.focus_prompts import (
    focused_plan_selection_provider_input_payload,
    focused_plan_selection_request_payload,
)
from pca_research_agent.providers import (
    OpenAIFocusedPlanSelectionClient,
    OpenAIProviderCallError,
    OpenAIProviderConfigurationError,
    ProviderCallStore,
)
from tests.fixtures.synthetic_analysis_registry import (
    synthetic_analysis_registries,
)
from tests.unit.test_focused_plan_compiler import (
    _persist_source,
    _source,
    _survival_node,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT_ROOT / "schemas"


def _selection(node_id: str) -> dict[str, object]:
    return {
        "proposal_reason": (
            "Run one registered survival slice while retaining all other source "
            "questions as unfinished scope."
        ),
        "selections": [
            {
                "node_id": node_id,
                "capability_id": "pca.survival.tp53_pfs",
                "version": "0.1.0",
                "focus_reason": (
                    "This exact TP53-PFS workflow tests the primary prognosis axis; "
                    "it does not complete the broader graph."
                ),
            }
        ],
    }


class _FakeUsage:
    def to_dict(self) -> dict[str, object]:
        return {
            "input_tokens": 500,
            "input_tokens_details": {"cached_tokens": 100},
            "output_tokens": 100,
            "output_tokens_details": {"reasoning_tokens": 25},
            "total_tokens": 600,
        }


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.id = "resp_focused_selection_test"
        self.model = "gpt-5.6-sol"
        self.status = "completed"
        self.error = None
        self.output_text = json.dumps(payload, ensure_ascii=False)
        self.usage = _FakeUsage()
        self._request_id = "req_focused_selection_test"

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


def _request() -> tuple[dict[str, object], object, object, object, object]:
    graph, review = _source("系统研究 TP53 与前列腺癌 PFS 的预后关系。")
    with tempfile.TemporaryDirectory() as temp_dir:
        capability_registry, workflow_registry = synthetic_analysis_registries(
            Path(temp_dir)
        )
        retrieval = CapabilityRetriever(capability_registry).retrieve(graph, review)
        runtime_eligible = focused_plan_runtime_eligible_selections(
            retrieval,
            workflow_registry,
            research_intent=graph.intent,
            capability_registry=capability_registry,
        )
    request = focused_plan_selection_request_payload(
        graph.to_dict(),
        review.to_dict(),
        retrieval.to_dict(),
        runtime_eligible,
    )
    return request, graph, review, retrieval, runtime_eligible


class OpenAIFocusedPlanSelectionProviderTests(unittest.TestCase):
    def test_success_is_tool_free_strict_and_sends_only_exact_candidates(
        self,
    ) -> None:
        request, graph, review, retrieval, runtime_eligible = _request()
        fake = _FakeOpenAIClient(
            _FakeResponse(_selection(_survival_node(graph).node_id))
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIFocusedPlanSelectionClient(
                task_id="focused-selection-provider",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_focused_selection",
            )
            output = client.select_focused_plan(request)

            self.assertEqual(
                output["selections"][0]["capability_id"],  # type: ignore[index]
                "pca.survival.tp53_pfs",
            )
            self.assertEqual(len(fake.responses.calls), 1)
            api_request = fake.responses.calls[0]
            self.assertNotIn("tools", api_request)
            self.assertNotIn("tool_choice", api_request)
            self.assertFalse(api_request["store"])
            self.assertEqual(api_request["truncation"], "disabled")
            output_format = api_request["text"]["format"]  # type: ignore[index]
            self.assertEqual(
                output_format["name"],
                "focused_plan_selection_candidate",
            )
            self.assertTrue(output_format["strict"])
            sent = json.loads(api_request["input"][0]["content"][0]["text"])  # type: ignore[index]
            expected = json.loads(
                json.dumps(
                    focused_plan_selection_provider_input_payload(
                        graph.to_dict(),
                        review.to_dict(),
                        retrieval.to_dict(),
                        runtime_eligible,
                    ),
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            self.assertEqual(sent, expected)
            self.assertNotIn("rejected_candidates", json.dumps(sent))
            self.assertNotIn("pca.evidence.pubmed_search", json.dumps(sent))
            self.assertEqual(
                sum(
                    len(item["applicable_capabilities"])
                    for item in sent["source_nodes"]
                ),
                3,
            )
            self.assertNotIn("system_rules", sent)
            self.assertNotIn("output_contract", sent)

            bundle = ProviderCallStore(
                Path(temp_dir),
                schema_root=SCHEMA_ROOT,
            ).load(
                task_id="focused-selection-provider",
                call_id="provider_call_focused_selection",
            )
            self.assertEqual(bundle.receipt.operation, "focused_plan_selection")
            self.assertEqual(
                bundle.receipt.prompt_version,
                "focused_plan_selection.v1",
            )
            self.assertEqual(bundle.request["input_payload"], sent)

    def test_contract_mismatch_fails_before_call_or_artifact(self) -> None:
        request, _, _, _, _ = _request()
        request["output_contract"] = {}
        fake = _FakeOpenAIClient(_FakeResponse({"selections": []}))
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            client = OpenAIFocusedPlanSelectionClient(
                task_id="focused-selection-contract",
                runs_root=runs_root,
                client=fake,
                schema_root=SCHEMA_ROOT,
            )
            with self.assertRaises(OpenAIProviderConfigurationError):
                client.select_focused_plan(request)
            self.assertEqual(fake.responses.calls, [])
            self.assertFalse(runs_root.exists())

    def test_forged_runtime_eligible_selection_fails_before_call(self) -> None:
        request, _, _, _, _ = _request()
        request["runtime_eligible_selections"].append(  # type: ignore[union-attr]
            {
                "node_id": "invented-node",
                "capability_id": "invented.capability",
                "version": "9.9.9",
            }
        )
        fake = _FakeOpenAIClient(_FakeResponse({"selections": []}))
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_root = Path(temp_dir) / "runs"
            client = OpenAIFocusedPlanSelectionClient(
                task_id="focused-selection-forged-runtime",
                runs_root=runs_root,
                client=fake,
                schema_root=SCHEMA_ROOT,
            )
            with self.assertRaises(OpenAIProviderConfigurationError):
                client.select_focused_plan(request)
            self.assertEqual(fake.responses.calls, [])
            self.assertFalse(runs_root.exists())

    def test_empty_selection_fails_schema_and_persists_failed_receipt(self) -> None:
        request, _, _, _, _ = _request()
        fake = _FakeOpenAIClient(
            _FakeResponse({"proposal_reason": "No executable focus.", "selections": []})
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            client = OpenAIFocusedPlanSelectionClient(
                task_id="focused-selection-empty",
                runs_root=Path(temp_dir),
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_focused_selection_empty",
            )
            with self.assertRaises(OpenAIProviderCallError):
                client.select_focused_plan(request)
            self.assertEqual(client.last_receipt.status, "FAILED")  # type: ignore[union-attr]

    def test_successful_call_binds_replayable_focused_candidate_v1_1(self) -> None:
        request, graph, review, _, _ = _request()
        provider_output = _selection(_survival_node(graph).node_id)
        fake = _FakeOpenAIClient(_FakeResponse(provider_output))
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-selection-binding"
            source_bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
            )
            client = OpenAIFocusedPlanSelectionClient(
                task_id=task_id,
                runs_root=root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_focused_binding",
            )
            output = client.select_focused_plan(request)
            selection = output["selections"][0]  # type: ignore[index]
            capability_registry, workflow_registry = synthetic_analysis_registries(
                root
            )
            compiler = FocusedPlanCompiler(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )
            candidate = compiler.propose(
                task_id=task_id,
                decomposition_bundle_id=source_bundle.decomposition_bundle_id,
                source_graph=graph,
                source_review=review,
                selections=(
                    FocusCapabilitySelection(
                        node_id=selection["node_id"],
                        capability_id=selection["capability_id"],
                        version=selection["version"],
                        focus_reason=selection["focus_reason"],
                    ),
                ),
                proposed_by="OpenAI:gpt-5.6-sol",
                proposal_reason=output["proposal_reason"],
                proposal_provider_call_id="provider_call_focused_binding",
            )

            self.assertEqual(candidate.schema_version, "1.1.0")
            self.assertEqual(
                candidate.proposal_provider_call_id,
                "provider_call_focused_binding",
            )
            self.assertEqual(
                compiler.rebuild_candidate(candidate.to_dict()),
                candidate,
            )

    def test_provider_binding_rejects_missing_call_and_output_drift(self) -> None:
        request, graph, review, _, _ = _request()
        provider_output = _selection(_survival_node(graph).node_id)
        fake = _FakeOpenAIClient(_FakeResponse(provider_output))
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "focused-selection-adversarial"
            source_bundle = _persist_source(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
            )
            client = OpenAIFocusedPlanSelectionClient(
                task_id=task_id,
                runs_root=root,
                client=fake,
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_focused_adversarial",
            )
            output = client.select_focused_plan(request)
            selection = output["selections"][0]  # type: ignore[index]
            exact_selection = FocusCapabilitySelection(
                node_id=selection["node_id"],
                capability_id=selection["capability_id"],
                version=selection["version"],
                focus_reason=selection["focus_reason"],
            )
            capability_registry, workflow_registry = synthetic_analysis_registries(
                root
            )
            compiler = FocusedPlanCompiler(
                root,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
            )

            with self.assertRaisesRegex(
                FocusedPlanError,
                "Provider call cannot be verified",
            ):
                compiler.propose(
                    task_id=task_id,
                    decomposition_bundle_id=source_bundle.decomposition_bundle_id,
                    source_graph=graph,
                    source_review=review,
                    selections=(exact_selection,),
                    proposed_by="OpenAI:gpt-5.6-sol",
                    proposal_reason=output["proposal_reason"],
                    proposal_provider_call_id="provider_call_absent",
                )

            with self.assertRaisesRegex(
                FocusedPlanError,
                "differs from its Provider structured output",
            ):
                compiler.propose(
                    task_id=task_id,
                    decomposition_bundle_id=source_bundle.decomposition_bundle_id,
                    source_graph=graph,
                    source_review=review,
                    selections=(exact_selection,),
                    proposed_by="OpenAI:gpt-5.6-sol",
                    proposal_reason="A substituted reason not returned by the Provider.",
                    proposal_provider_call_id="provider_call_focused_adversarial",
                )


if __name__ == "__main__":
    unittest.main()
