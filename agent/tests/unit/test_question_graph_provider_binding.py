from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.decomposition.composer import StructuredQuestionGraphComposer
from pca_research_agent.decomposition.prompts import (
    SCIENTIFIC_DECOMPOSER_SYSTEM_RULES,
    question_graph_provider_input_payload,
)
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.providers import OpenAIQuestionGraphClient, ProviderCallStore
from pca_research_agent.review.service import ScientificReviewer
from tests.unit.test_openai_question_graph_provider import (
    SCHEMA_ROOT,
    _baseline,
    _FakeOpenAIClient,
    _FakeResponse,
)
from tests.unit.test_openai_question_graph_provider import (
    _selection as _provider_selection,
)
from tests.unit.test_task_decomposition_store import (
    _approved_structured_sources,
    _persist_provider_call,
    _persist_review_provider_call,
    _provider_request_contract,
    _ReviewClient,
)


def _selection(graph) -> dict[str, object]:
    return {
        "selected_nodes": [
            {
                "node_id": node.node_id,
                "question": node.question,
                "why_included": node.why_included,
                "selection_reason": node.selection_reason,
            }
            for node in graph.nodes
        ]
    }


def _persist_graph_provider_call(
    root: Path,
    *,
    task_id: str,
    graph,
    call_id: str,
    candidate_override: dict[str, object] | None = None,
    request_instructions: str | None = None,
) -> str:
    graph_payload = graph.to_dict()
    input_payload = question_graph_provider_input_payload(
        graph_payload["intent"],
        graph_payload["nodes"],
    )
    request_contract = _provider_request_contract(
        instructions=(
            request_instructions
            if request_instructions is not None
            else SCIENTIFIC_DECOMPOSER_SYSTEM_RULES
        ),
        schema_filename="question_graph_candidate.schema.json",
        schema_name="question_graph_candidate",
    )
    ProviderCallStore(root).persist(
        task_id=task_id,
        call_id=call_id,
        request_payload={
            "schema_version": "1.0.0",
            "call_id": call_id,
            "task_id": task_id,
            "provider": "OpenAI",
            "operation": "question_graph_composition",
            "started_at_utc": "2026-08-06T12:00:00Z",
            "prompt_version": "question_graph.v1",
            "input_payload": input_payload,
            "request_body": {
                "model": "gpt-5.6-sol",
                "reasoning": {"effort": "medium"},
                **request_contract,
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": json.dumps(
                                    input_payload,
                                    ensure_ascii=False,
                                    sort_keys=True,
                                ),
                            }
                        ],
                    }
                ],
            },
        },
        outcome_payload={
            "schema_version": "1.0.0",
            "call_id": call_id,
            "sdk_response": {
                "id": "resp_graph_binding",
                "model": "gpt-5.6-sol",
                "status": "completed",
            },
            "parsed_output": candidate_override or _selection(graph),
        },
        receipt_fields={
            "schema_version": "1.0.0",
            "call_id": call_id,
            "task_id": task_id,
            "provider": "OpenAI",
            "operation": "question_graph_composition",
            "status": "SUCCESS",
            "started_at_utc": "2026-08-06T12:00:00Z",
            "completed_at_utc": "2026-08-06T12:00:01Z",
            "duration_ms": 1000,
            "model_requested": "gpt-5.6-sol",
            "model_returned": "gpt-5.6-sol",
            "reasoning_effort": "medium",
            "prompt_version": "question_graph.v1",
            "response_id": "resp_graph_binding",
            "request_id": "req_graph_binding",
            "usage": {
                "input_tokens": 200,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "output_tokens": 80,
                "reasoning_output_tokens": 20,
                "total_tokens": 280,
                "raw": {},
            },
            "error": None,
        },
    )
    return call_id


class QuestionGraphProviderBindingTests(unittest.TestCase):
    def test_real_subset_call_binds_after_local_dependency_closure(self) -> None:
        request, dispatch, _ = _baseline()
        node_id = "disease_entity_nepc_characteristics__lineage_evolution"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-graph-subset-bound"
            client = OpenAIQuestionGraphClient(
                task_id=task_id,
                runs_root=root,
                client=_FakeOpenAIClient(_FakeResponse(_provider_selection(node_id))),
                schema_root=SCHEMA_ROOT,
                call_id_factory=lambda: "provider_call_graph_subset_bound",
            )
            graph = ScientificDecomposer(
                question_composer=StructuredQuestionGraphComposer(client),
            ).decompose(request, dispatch)
            review = ScientificReviewer(_ReviewClient()).review(graph)
            bundle = TaskDecompositionBundleStore(root).persist(
                task_id=task_id,
                intent=graph.intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                question_graph_provider_call_id="provider_call_graph_subset_bound",
            )

            self.assertEqual(bundle.manifest["schema_version"], "1.3.0")
            self.assertEqual(
                {item["node_id"] for item in bundle.question_graph["nodes"]},
                {
                    "disease_entity_nepc_characteristics__definition_context",
                    node_id,
                },
            )

    def test_v13_snapshots_and_deeply_verifies_all_three_provider_calls(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-all-provider-bound"
            intent_call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_intent_all_bound",
            )
            graph_call_id = _persist_graph_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                call_id="provider_call_graph_all_bound",
            )
            review_call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
                call_id="provider_call_review_all_bound",
            )
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                research_intent_provider_call_id=intent_call_id,
                question_graph_provider_call_id=graph_call_id,
                scientific_review_provider_call_id=review_call_id,
            )

            self.assertEqual(bundle.manifest["schema_version"], "1.3.0")
            self.assertEqual(bundle.artifact_index["schema_version"], "1.3.0")
            self.assertEqual(len(bundle.artifact_index["files"]), 7)
            self.assertEqual(
                bundle.question_graph_provider_call_receipt["call_id"],  # type: ignore[index]
                graph_call_id,
            )
            self.assertEqual(
                bundle.manifest["question_graph_provider_call"]["operation"],
                "question_graph_composition",
            )
            self.assertEqual(
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                ),
                bundle,
            )

    def test_graph_provider_output_must_match_closed_bundle_nodes(self) -> None:
        intent, graph, review = _approved_structured_sources()
        changed = _selection(graph)
        changed["selected_nodes"][0]["question"] = "不同的问题"  # type: ignore[index]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-graph-output-mismatch"
            call_id = _persist_graph_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                call_id="provider_call_graph_output_mismatch",
                candidate_override=changed,
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "does not match closed bundle nodes",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    question_graph_provider_call_id=call_id,
                )

    def test_graph_provider_instruction_drift_fails_deep_verification(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-graph-instruction-drift"
            call_id = _persist_graph_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                call_id="provider_call_graph_instruction_drift",
                request_instructions="drifted instructions",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "failed deep verification",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    question_graph_provider_call_id=call_id,
                )


if __name__ == "__main__":
    unittest.main()
