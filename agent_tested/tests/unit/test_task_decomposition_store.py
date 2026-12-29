from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import jsonschema

from pca_research_agent.decomposition.models import DecompositionSource
from pca_research_agent.decomposition.prompts import RESEARCH_INTENT_SYSTEM_RULES
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.providers import ProviderCallStore
from pca_research_agent.providers.openai_responses import _openai_schema_subset
from pca_research_agent.review.prompts import (
    SCIENTIFIC_REVIEW_DIMENSIONS,
    SCIENTIFIC_REVIEW_SYSTEM_RULES_V1,
    scientific_review_provider_input_payload,
)
from pca_research_agent.review.service import ScientificReviewer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = PROJECT_ROOT / "schemas"


def _provider_request_contract(
    *,
    instructions: str,
    schema_filename: str,
    schema_name: str,
) -> dict[str, object]:
    schema = json.loads((SCHEMA_ROOT / schema_filename).read_text(encoding="utf-8"))
    return {
        "instructions": instructions,
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "strict": True,
                "schema": _openai_schema_subset(schema),
            }
        },
        "store": False,
        "truncation": "disabled",
    }


class _ReviewClient:
    def review_question_graph(self, payload: object) -> dict[str, object]:
        graph = payload["research_question_graph"]
        return {
            "overall_recommendation": "APPROVE",
            "dimension_results": [
                {
                    "dimension": dimension,
                    "verdict": "PASS",
                    "rationale": f"{dimension} is adequate.",
                    "affected_node_ids": [],
                }
                for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
            ],
            "node_reviews": [
                {
                    "node_id": node["node_id"],
                    "verdict": "KEEP",
                    "rationale": "The node is required by the research question.",
                    "revised_question": None,
                }
                for node in graph["nodes"]
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": [],
            "revision_instructions": [],
            "summary": "The graph may enter capability retrieval.",
        }


def _approved_sources():
    request = DispatchRequest(
        raw_text="系统研究 TP53 与前列腺癌生化复发的预后关系。"
    )
    graph = ScientificDecomposer().decompose(
        request,
        Dispatcher().dispatch(request),
    )
    review = ScientificReviewer(_ReviewClient()).review(graph)
    return graph.intent, graph, review


def _approved_structured_sources():
    intent, graph, review = _approved_sources()
    structured_intent = replace(
        intent,
        source=DecompositionSource.STRUCTURED_MODEL,
    )
    structured_graph = replace(
        graph,
        intent=structured_intent,
        source=DecompositionSource.STRUCTURED_MODEL,
    )
    return structured_intent, structured_graph, review


def _canonical_bytes(payload: dict[str, object]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _host_binding(
    *,
    task_id: str,
    intent_event_id: str = "control_event_1111111111111111",
    action_key_sha256: str = "a" * 64,
) -> dict[str, object]:
    return {
        "schema_version": "0.1.0",
        "source_type": "CODEX_HOST_HANDOFF",
        "task_id": task_id,
        "action_type": "DECOMPOSE",
        "source_action_intent_event_id": intent_event_id,
        "expected_action_key_sha256": action_key_sha256,
        "child_attempt_label": f"m4e-decompose-{action_key_sha256[:16]}",
        "model_action_request_id": "model_action_request_2222222222222222",
        "model_action_request_artifact": {
            "artifact_type": "research_task_model_action_request",
            "relative_path": (
                f"{task_id}/model_actions/requests/"
                "model_action_request_2222222222222222.json"
            ),
            "sha256": "b" * 64,
            "byte_size": 123,
            "media_type": "application/json",
        },
    }


def _persist_provider_call(
    root: Path,
    *,
    task_id: str,
    intent,
    call_id: str,
    language: str | None = None,
    raw_text: str | None = None,
    transmitted_raw_text: str | None = None,
    usage_raw: dict[str, object] | None = None,
) -> str:
    intent_payload = intent.to_dict()
    input_payload = {
        "raw_text": raw_text or intent_payload["raw_text"],
        "normalized_text": intent_payload["normalized_text"],
        "task_mode": intent_payload["task_mode"],
    }
    transmitted_payload = dict(input_payload)
    if transmitted_raw_text is not None:
        transmitted_payload["raw_text"] = transmitted_raw_text
    candidate_fields = (
        "language",
        "confidence",
        "subjects",
        "question_types",
        "context",
        "desired_outputs",
        "constraints",
        "critical_ambiguities",
        "notes",
    )
    candidate = {field: intent_payload[field] for field in candidate_fields}
    if language is not None:
        candidate["language"] = language
    ProviderCallStore(root).persist(
        task_id=task_id,
        call_id=call_id,
        request_payload={
            "schema_version": "1.0.0",
            "call_id": call_id,
            "task_id": task_id,
            "provider": "OpenAI",
            "operation": "research_intent_extraction",
            "started_at_utc": "2026-08-05T12:00:00Z",
            "prompt_version": "research_intent.v1",
            "input_payload": input_payload,
            "request_body": {
                "model": "gpt-5.6-sol",
                "reasoning": {"effort": "medium"},
                **_provider_request_contract(
                    instructions=RESEARCH_INTENT_SYSTEM_RULES,
                    schema_filename="research_intent_candidate.schema.json",
                    schema_name="research_intent_candidate",
                ),
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": json.dumps(
                                    transmitted_payload,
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
                "id": "resp_provider_binding",
                "model": "gpt-5.6-sol",
                "status": "completed",
            },
            "parsed_output": candidate,
        },
        receipt_fields={
            "schema_version": "1.0.0",
            "call_id": call_id,
            "task_id": task_id,
            "provider": "OpenAI",
            "operation": "research_intent_extraction",
            "status": "SUCCESS",
            "started_at_utc": "2026-08-05T12:00:00Z",
            "completed_at_utc": "2026-08-05T12:00:01Z",
            "duration_ms": 1000,
            "model_requested": "gpt-5.6-sol",
            "model_returned": "gpt-5.6-sol",
            "reasoning_effort": "medium",
            "prompt_version": "research_intent.v1",
            "response_id": "resp_provider_binding",
            "request_id": "req_provider_binding",
            "usage": {
                "input_tokens": 100,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "output_tokens": 50,
                "reasoning_output_tokens": 10,
                "total_tokens": 150,
                "raw": usage_raw or {},
            },
            "error": None,
        },
    )
    return call_id


def _review_candidate(review) -> dict[str, object]:
    payload = review.to_dict()
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": payload["dimension_results"],
        "node_reviews": payload["node_reviews"],
        "missing_questions": payload["missing_questions"],
        "clarification_questions": payload["clarification_questions"],
        "critical_issues": payload["critical_issues"],
        "warnings": payload["warnings"],
        "revision_instructions": payload["revision_instructions"],
        "summary": payload["summary"],
    }


def _persist_review_provider_call(
    root: Path,
    *,
    task_id: str,
    graph,
    review,
    call_id: str,
    candidate_summary: str | None = None,
    candidate_override: dict[str, object] | None = None,
    request_graph: dict[str, object] | None = None,
    request_instructions: str | None = None,
    operation: str = "scientific_review",
) -> str:
    graph_payload = graph.to_dict()
    if request_graph is not None:
        graph_payload = request_graph
    input_payload = scientific_review_provider_input_payload(graph_payload)
    candidate = candidate_override or _review_candidate(review)
    if candidate_summary is not None:
        candidate["summary"] = candidate_summary
    request_contract = _provider_request_contract(
        instructions=SCIENTIFIC_REVIEW_SYSTEM_RULES_V1,
        schema_filename="scientific_review_candidate.schema.json",
        schema_name="scientific_review_candidate",
    )
    if request_instructions is not None:
        request_contract["instructions"] = request_instructions
    ProviderCallStore(root).persist(
        task_id=task_id,
        call_id=call_id,
        request_payload={
            "schema_version": "1.0.0",
            "call_id": call_id,
            "task_id": task_id,
            "provider": "OpenAI",
            "operation": operation,
            "started_at_utc": "2026-08-05T12:00:00Z",
            "prompt_version": (
                "scientific_review.v1"
                if operation == "scientific_review"
                else "research_intent.v1"
            ),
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
                "id": "resp_review_binding",
                "model": "gpt-5.6-sol",
                "status": "completed",
            },
            "parsed_output": candidate,
        },
        receipt_fields={
            "schema_version": "1.0.0",
            "call_id": call_id,
            "task_id": task_id,
            "provider": "OpenAI",
            "operation": operation,
            "status": "SUCCESS",
            "started_at_utc": "2026-08-05T12:00:00Z",
            "completed_at_utc": "2026-08-05T12:00:01Z",
            "duration_ms": 1000,
            "model_requested": "gpt-5.6-sol",
            "model_returned": "gpt-5.6-sol",
            "reasoning_effort": "medium",
            "prompt_version": (
                "scientific_review.v1"
                if operation == "scientific_review"
                else "research_intent.v1"
            ),
            "response_id": "resp_review_binding",
            "request_id": "req_review_binding",
            "usage": {
                "input_tokens": 500,
                "cached_input_tokens": 100,
                "cache_write_input_tokens": 0,
                "output_tokens": 250,
                "reasoning_output_tokens": 80,
                "total_tokens": 750,
                "raw": {},
            },
            "error": None,
        },
    )
    return call_id


def _rewrite_timestamp_consistently(bundle_root: Path, created_at: str) -> None:
    manifest_path = bundle_root / "task_decomposition_bundle_manifest.json"
    index_path = bundle_root / "artifact_index.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    manifest["created_at_utc"] = created_at
    manifest_content = _canonical_bytes(manifest)
    manifest_path.write_bytes(manifest_content)
    index["created_at_utc"] = created_at
    manifest_reference = next(
        item
        for item in index["files"]
        if item["artifact_type"] == "task_decomposition_bundle_manifest"
    )
    manifest_reference["sha256"] = hashlib.sha256(manifest_content).hexdigest()
    manifest_reference["byte_size"] = len(manifest_content)
    identity_payload = {
        "task_id": index["task_id"],
        "decomposition_bundle_id": index["decomposition_bundle_id"],
        "files": index["files"],
    }
    index["artifact_index_id"] = (
        "decomposition_index_"
        f"{hashlib.sha256(_canonical_bytes(identity_payload)).hexdigest()[:16]}"
    )
    index_path.write_bytes(_canonical_bytes(index))


class TaskDecompositionBundleStoreTests(unittest.TestCase):
    def test_approved_bundle_round_trips_with_exact_sources_and_schemas(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-store",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            loaded = store.load(
                task_id=bundle.task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
            )

            self.assertEqual(loaded, bundle)
            self.assertEqual(
                loaded.intent,
                json.loads(json.dumps(intent.to_dict(), ensure_ascii=False)),
            )
            self.assertEqual(
                loaded.question_graph,
                json.loads(json.dumps(graph.to_dict(), ensure_ascii=False)),
            )
            self.assertEqual(
                loaded.scientific_review,
                json.loads(json.dumps(review.to_dict(), ensure_ascii=False)),
            )
            self.assertEqual(loaded.source_type, DecompositionBundleSourceType.LIVE_PIPELINE)
            self.assertEqual(len(loaded.artifact_index["files"]), 4)
            self.assertEqual(
                loaded.artifact_index_artifact["artifact_type"],
                "task_decomposition_bundle_artifact_index",
            )

            for schema_name, payload in (
                (
                    "task_decomposition_bundle_manifest.schema.json",
                    loaded.manifest,
                ),
                (
                    "task_decomposition_bundle_artifact_index.schema.json",
                    loaded.artifact_index,
                ),
            ):
                schema = json.loads(
                    (PROJECT_ROOT / "schemas" / schema_name).read_text(
                        encoding="utf-8"
                    )
                )
                jsonschema.Draft202012Validator.check_schema(schema)
                jsonschema.validate(payload, schema)

            bundle_root = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
            )
            self.assertEqual(
                {path.name for path in bundle_root.iterdir()},
                {
                    "research_intent.json",
                    "research_question_graph.json",
                    "scientific_review.json",
                    "task_decomposition_bundle_manifest.json",
                    "artifact_index.json",
                },
            )
            self.assertTrue(
                all((path.stat().st_mode & 0o777) == 0o600 for path in bundle_root.iterdir())
            )

            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "already exists",
            ):
                store.persist(
                    task_id="decomposition-store",
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                )

    def test_provider_receipt_is_snapshotted_and_deeply_bound(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-bound"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_decomposition_bound",
            )
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                research_intent_provider_call_id=call_id,
            )

            self.assertEqual(bundle.manifest["schema_version"], "1.1.0")
            self.assertEqual(bundle.artifact_index["schema_version"], "1.1.0")
            self.assertEqual(len(bundle.artifact_index["files"]), 5)
            self.assertEqual(
                bundle.research_intent_provider_call_receipt["call_id"],  # type: ignore[index]
                call_id,
            )
            binding = bundle.manifest["research_intent_provider_call"]
            self.assertEqual(binding["call_id"], call_id)
            self.assertEqual(binding["status"], "SUCCESS")
            self.assertEqual(
                binding["source_artifact"]["relative_path"],
                f"{task_id}/provider_calls/{call_id}/receipt.json",
            )
            self.assertEqual(
                binding["snapshot_artifact"]["relative_path"],
                f"{task_id}/decomposition/{bundle.decomposition_bundle_id}/"
                "research_intent_provider_call_receipt.json",
            )
            self.assertEqual(
                binding["source_artifact"]["sha256"],
                binding["snapshot_artifact"]["sha256"],
            )
            loaded = store.load(
                task_id=task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
            )
            self.assertEqual(loaded, bundle)

    def test_provider_constraint_prose_remains_exact_and_persists(self) -> None:
        intent, graph, review = _approved_structured_sources()
        prose = "Do not analyze public data before a DatasetPassport is verified."
        raw_text = (
            "DatasetPassport 验证前不要分析公共数据，系统研究 TP53 与前列腺癌。"
        )
        restricted_intent = replace(
            intent,
            raw_text=raw_text,
            normalized_text=raw_text,
            constraints=(prose,),
        )
        restricted_graph = replace(graph, intent=restricted_intent)
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-constraint-prose"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=restricted_intent,
                call_id="provider_call_constraint_prose",
            )
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id=task_id,
                intent=restricted_intent,
                question_graph=restricted_graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                research_intent_provider_call_id=call_id,
            )

            self.assertEqual(bundle.intent["constraints"], [prose])
            self.assertEqual(
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                ).intent["constraints"],
                [prose],
            )

    def test_review_provider_receipt_is_snapshotted_and_deeply_bound(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-review-provider-bound"
            call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
                call_id="provider_call_review_bound",
            )
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                scientific_review_provider_call_id=call_id,
            )

            self.assertEqual(bundle.manifest["schema_version"], "1.2.0")
            self.assertEqual(bundle.artifact_index["schema_version"], "1.2.0")
            self.assertEqual(len(bundle.artifact_index["files"]), 5)
            self.assertIsNone(bundle.research_intent_provider_call_receipt)
            self.assertEqual(
                bundle.scientific_review_provider_call_receipt["call_id"],  # type: ignore[index]
                call_id,
            )
            binding = bundle.manifest["scientific_review_provider_call"]
            self.assertEqual(binding["operation"], "scientific_review")
            self.assertEqual(binding["status"], "SUCCESS")
            self.assertEqual(
                binding["snapshot_artifact"]["relative_path"],
                f"{task_id}/decomposition/{bundle.decomposition_bundle_id}/"
                "scientific_review_provider_call_receipt.json",
            )
            self.assertEqual(
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                ),
                bundle,
            )

    def test_review_provider_whitespace_normalization_preserves_raw_identity(self) -> None:
        intent, graph, review = _approved_sources()
        raw_candidate = json.loads(
            json.dumps(_review_candidate(review), ensure_ascii=False)
        )
        raw_candidate["summary"] = f"  {raw_candidate['summary']}\n"
        raw_candidate["dimension_results"][0]["rationale"] = (  # type: ignore[index]
            "  padded but valid rationale  "
        )

        class _RawReviewClient:
            def review_question_graph(self, payload: object) -> dict[str, object]:
                del payload
                return raw_candidate

        normalized_review = ScientificReviewer(_RawReviewClient()).review(graph)
        self.assertEqual(
            normalized_review.summary,
            str(review.summary).strip(),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-review-whitespace"
            call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=normalized_review,
                call_id="provider_call_review_whitespace",
                candidate_override=raw_candidate,
            )
            bundle = TaskDecompositionBundleStore(root).persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=normalized_review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                scientific_review_provider_call_id=call_id,
            )

            self.assertEqual(bundle.manifest["schema_version"], "1.2.0")
            self.assertEqual(
                bundle.scientific_review["review_id"],
                normalized_review.review_id,
            )

    def test_review_provider_binding_rejects_transmitted_instruction_drift(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-review-instruction-drift"
            call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
                call_id="provider_call_review_instruction_drift",
                request_instructions="Answer the scientific question directly.",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "ScientificReview provider call failed deep verification",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    scientific_review_provider_call_id=call_id,
                )

    def test_both_provider_receipts_form_one_v1_2_bundle(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-both-providers"
            intent_call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_both_intent",
            )
            review_call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
                call_id="provider_call_both_review",
            )
            bundle = TaskDecompositionBundleStore(root).persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                research_intent_provider_call_id=intent_call_id,
                scientific_review_provider_call_id=review_call_id,
            )

            self.assertEqual(bundle.manifest["schema_version"], "1.2.0")
            self.assertEqual(len(bundle.artifact_index["files"]), 6)
            self.assertEqual(
                bundle.manifest["research_intent_provider_call"]["call_id"],
                intent_call_id,
            )
            self.assertEqual(
                bundle.manifest["scientific_review_provider_call"]["call_id"],
                review_call_id,
            )

    def test_review_provider_candidate_must_match_exact_bundle_review(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-review-candidate-mismatch"
            call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
                call_id="provider_call_review_candidate_mismatch",
                candidate_summary="A different review summary.",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "candidate does not match",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    scientific_review_provider_call_id=call_id,
                )

    def test_review_provider_request_must_match_exact_bundle_graph(self) -> None:
        intent, graph, review = _approved_sources()
        changed_graph = json.loads(json.dumps(graph.to_dict(), ensure_ascii=False))
        changed_graph["graph_id"] = "graph_wrong_provider_input"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-review-request-mismatch"
            call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
                call_id="provider_call_review_request_mismatch",
                request_graph=changed_graph,
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "request does not match",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    scientific_review_provider_call_id=call_id,
                )

    def test_review_binding_rejects_wrong_operation_and_forged_review_id(self) -> None:
        intent, graph, review = _approved_sources()
        forged_review = replace(review, review_id="review_forged")
        cases = (
            ("wrong-operation", review, "research_intent_extraction"),
            ("forged-id", forged_review, "scientific_review"),
        )
        for label, supplied_review, operation in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                task_id = f"decomposition-review-{label}"
                call_id = _persist_review_provider_call(
                    root,
                    task_id=task_id,
                    graph=graph,
                    review=review,
                    call_id=f"provider_call_review_{label}",
                    operation=operation,
                )
                with self.assertRaises(TaskDecompositionBundleStoreError):
                    TaskDecompositionBundleStore(root).persist(
                        task_id=task_id,
                        intent=intent,
                        question_graph=graph,
                        scientific_review=supplied_review,
                        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                        scientific_review_provider_call_id=call_id,
                    )

    def test_review_provider_source_tampering_invalidates_bound_bundle(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-review-source-tamper"
            call_id = _persist_review_provider_call(
                root,
                task_id=task_id,
                graph=graph,
                review=review,
                call_id="provider_call_review_source_tamper",
            )
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                scientific_review_provider_call_id=call_id,
            )
            (
                root / task_id / "provider_calls" / call_id / "response.json"
            ).write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "ScientificReview provider call failed deep verification",
            ):
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_provider_candidate_must_match_exact_bundle_intent(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-mismatch"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_decomposition_mismatch",
                language="en",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "candidate does not match",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    research_intent_provider_call_id=call_id,
                )

    def test_provider_request_must_match_exact_bundle_intent(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-request-mismatch"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_decomposition_request_mismatch",
                raw_text="研究 AR 与前列腺癌进展的关系。",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "request identity does not match",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    research_intent_provider_call_id=call_id,
                )

    def test_provider_transmitted_prompt_must_match_audited_input(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-prompt-mismatch"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_decomposition_prompt_mismatch",
                transmitted_raw_text="研究 AR 与前列腺癌进展的关系。",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "provider call failed deep verification",
            ):
                TaskDecompositionBundleStore(root).persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    research_intent_provider_call_id=call_id,
                )

    def test_provider_source_tampering_invalidates_bound_decomposition(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-source-tamper"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_decomposition_tamper",
            )
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                research_intent_provider_call_id=call_id,
            )
            (
                root
                / task_id
                / "provider_calls"
                / call_id
                / "response.json"
            ).write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "provider call failed deep verification",
            ):
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_provider_receipt_snapshot_tampering_invalidates_bundle(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-snapshot-tamper"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_decomposition_snapshot_tamper",
            )
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                research_intent_provider_call_id=call_id,
            )
            snapshot_path = (
                root
                / task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
                / "research_intent_provider_call_receipt.json"
            )
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            snapshot["response_id"] = "resp_forged"
            snapshot_path.write_bytes(_canonical_bytes(snapshot))
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "bundle identity failed integrity check|"
                "Artifact Index failed integrity check|snapshot does not match",
            ):
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_provider_receipt_snapshot_is_credential_scanned_on_load(self) -> None:
        intent, graph, review = _approved_structured_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            task_id = "decomposition-provider-receipt-credential"
            call_id = _persist_provider_call(
                root,
                task_id=task_id,
                intent=intent,
                call_id="provider_call_decomposition_receipt_credential",
                usage_raw={"token": "must-not-pass-load"},
            )
            store = TaskDecompositionBundleStore(root)
            with patch(
                "pca_research_agent.decomposition.store._reject_credentials",
                return_value=None,
            ):
                bundle = store.persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                    research_intent_provider_call_id=call_id,
                )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "contains a sensitive field",
            ):
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_nonapproved_review_is_rejected(self) -> None:
        intent, graph, _ = _approved_sources()
        pending = ScientificReviewer().review(graph)
        with tempfile.TemporaryDirectory() as temp_dir, self.assertRaisesRegex(
            TaskDecompositionBundleStoreError,
            "exact approval",
        ):
            TaskDecompositionBundleStore(Path(temp_dir)).persist(
                task_id="decomposition-pending",
                intent=intent,
                question_graph=graph,
                scientific_review=pending,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )

    def test_graph_must_contain_exact_supplied_intent(self) -> None:
        intent, graph, review = _approved_sources()
        changed_intent = replace(
            intent,
            raw_text="另一项研究问题。",
            normalized_text="另一项研究问题。",
        )
        with tempfile.TemporaryDirectory() as temp_dir, self.assertRaisesRegex(
            TaskDecompositionBundleStoreError,
            "exact ResearchIntent",
        ):
            TaskDecompositionBundleStore(Path(temp_dir)).persist(
                task_id="decomposition-intent-mismatch",
                intent=changed_intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )

    def test_approved_label_cannot_bypass_complete_review_semantics(self) -> None:
        intent, graph, review = _approved_sources()
        forged_reviews = (
            replace(review, dimension_results=()),
            replace(
                review,
                node_reviews=(review.node_reviews[0],) * len(review.node_reviews),
            ),
        )
        for index, forged_review in enumerate(forged_reviews):
            with (
                self.subTest(index=index),
                tempfile.TemporaryDirectory() as temp_dir,
                self.assertRaisesRegex(
                    TaskDecompositionBundleStoreError,
                    "exact approval",
                ),
            ):
                TaskDecompositionBundleStore(Path(temp_dir)).persist(
                    task_id=f"decomposition-forged-review-{index}",
                    intent=intent,
                    question_graph=graph,
                    scientific_review=forged_review,
                    source_type=DecompositionBundleSourceType.MIGRATED_SOURCE,
                )

    def test_source_tampering_fails_closed(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-tamper",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.MIGRATED_SOURCE,
            )
            intent_path = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
                / "research_intent.json"
            )
            intent_path.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "schema validation",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_artifact_index_tampering_fails_closed(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-index-tamper",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            index_path = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
                / "artifact_index.json"
            )
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            payload["artifact_index_id"] = "decomposition_index_0000000000000000"
            index_path.write_text(
                json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "Artifact Index failed integrity check",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_consistent_timestamp_rewrite_cannot_escape_directory_identity(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-time-tamper",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            bundle_root = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
            )
            _rewrite_timestamp_consistently(
                bundle_root,
                "2020-01-02T03:04:05+00:00",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "identity failed integrity check",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_invalid_datetime_is_rejected_by_runtime_schema_validation(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-invalid-time",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            bundle_root = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
            )
            _rewrite_timestamp_consistently(bundle_root, "yesterday")
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "ISO-8601 UTC date-time|"
                "failed schema validation: "
                "task_decomposition_bundle_manifest.schema.json",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_unindexed_file_and_manifest_only_tamper_fail_closed(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-directory-closure",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            bundle_root = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
            )
            extra_path = bundle_root / "unindexed.json"
            extra_path.write_text('{"api_key":"hidden"}\n', encoding="utf-8")
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "unindexed or missing files",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )
            extra_path.unlink()

            manifest_path = bundle_root / "task_decomposition_bundle_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["research_intent"]["intent_id"] = "intent_forged"
            manifest_path.write_bytes(_canonical_bytes(manifest))
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "manifest failed integrity check",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_semantically_equal_noncanonical_source_json_is_rejected(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-noncanonical",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            intent_path = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
                / "research_intent.json"
            )
            payload = json.loads(intent_path.read_text(encoding="utf-8"))
            intent_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "not canonical JSON",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_source_type_changes_identity_and_nan_never_reaches_disk(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            live = store.persist(
                task_id="decomposition-source-type",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            migrated = store.persist(
                task_id="decomposition-source-type",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.MIGRATED_SOURCE,
            )
            self.assertNotEqual(
                live.decomposition_bundle_id,
                migrated.decomposition_bundle_id,
            )

            class _NaNIntent:
                @staticmethod
                def to_dict() -> dict[str, object]:
                    payload = intent.to_dict()
                    payload["confidence"] = float("nan")
                    return payload

            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "strict JSON",
            ):
                store.persist(
                    task_id="decomposition-nan",
                    intent=_NaNIntent(),
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                )
            self.assertFalse((root / "decomposition-nan").exists())

    def test_sensitive_field_tampering_is_rejected_before_reuse(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-credential-tamper",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            graph_path = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
                / "research_question_graph.json"
            )
            payload = json.loads(graph_path.read_text(encoding="utf-8"))
            payload["nodes"][0]["source_playbook"]["token"] = "do-not-persist"
            graph_path.write_text(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "sensitive field",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_symlink_and_invalid_identity_are_rejected(self) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            bundle = store.persist(
                task_id="decomposition-symlink",
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            bundle_root = (
                root
                / bundle.task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
            )
            intent_path = bundle_root / "research_intent.json"
            replacement = root / "outside.json"
            replacement.write_text(intent_path.read_text(encoding="utf-8"), encoding="utf-8")
            intent_path.unlink()
            os.symlink(replacement, intent_path)
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "must not contain symlinks",
            ):
                store.load(
                    task_id=bundle.task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "Invalid decomposition_bundle_id",
            ):
                store.load(
                    task_id="decomposition-symlink",
                    decomposition_bundle_id="../escape",
                )

    def test_host_source_binding_is_indexed_and_part_of_duplicate_identity(
        self,
    ) -> None:
        intent, graph, review = _approved_sources()
        task_id = "decomposition-host"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            legacy = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
            )
            binding = _host_binding(task_id=task_id)
            host = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.CODEX_HOST_HANDOFF,
                host_model_action_source_binding=binding,
            )
            replay = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.CODEX_HOST_HANDOFF,
                host_model_action_source_binding=binding,
                allow_existing=True,
            )

            self.assertNotEqual(legacy.decomposition_bundle_id, host.decomposition_bundle_id)
            self.assertEqual(replay.decomposition_bundle_id, host.decomposition_bundle_id)
            self.assertEqual(
                host.source_type,
                DecompositionBundleSourceType.CODEX_HOST_HANDOFF,
            )
            self.assertEqual(host.host_model_action_source_binding, binding)
            self.assertEqual(host.manifest["schema_version"], "1.4.0")
            self.assertEqual(host.artifact_index["schema_version"], "1.4.0")
            self.assertEqual(len(host.artifact_index["files"]), 5)
            self.assertEqual(
                host.manifest["host_model_action_source_binding"][
                    "source_action_intent_event_id"
                ],
                binding["source_action_intent_event_id"],
            )

            second_binding = _host_binding(
                task_id=task_id,
                intent_event_id="control_event_3333333333333333",
            )
            second = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.CODEX_HOST_HANDOFF,
                host_model_action_source_binding=second_binding,
            )
            self.assertNotEqual(
                second.decomposition_bundle_id,
                host.decomposition_bundle_id,
            )

    def test_host_source_binding_is_required_and_tamper_evident(self) -> None:
        intent, graph, review = _approved_sources()
        task_id = "decomposition-host-tamper"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TaskDecompositionBundleStore(root)
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "requires an exact Host source binding",
            ):
                store.persist(
                    task_id=task_id,
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=(
                        DecompositionBundleSourceType.CODEX_HOST_HANDOFF
                    ),
                )
            bundle = store.persist(
                task_id=task_id,
                intent=intent,
                question_graph=graph,
                scientific_review=review,
                source_type=DecompositionBundleSourceType.CODEX_HOST_HANDOFF,
                host_model_action_source_binding=_host_binding(task_id=task_id),
            )
            binding_path = (
                root
                / task_id
                / "decomposition"
                / bundle.decomposition_bundle_id
                / "host_model_action_source_binding.json"
            )
            changed = json.loads(binding_path.read_text(encoding="utf-8"))
            changed["source_action_intent_event_id"] = (
                "control_event_4444444444444444"
            )
            binding_path.write_bytes(_canonical_bytes(changed))
            with self.assertRaisesRegex(
                TaskDecompositionBundleStoreError,
                "identity failed integrity check|manifest failed integrity check",
            ):
                store.load(
                    task_id=task_id,
                    decomposition_bundle_id=bundle.decomposition_bundle_id,
                )

    def test_concurrent_duplicate_persist_has_one_winner_and_no_partial_bundle(
        self,
    ) -> None:
        intent, graph, review = _approved_sources()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)

            def persist_once() -> str:
                bundle = TaskDecompositionBundleStore(root).persist(
                    task_id="decomposition-concurrent",
                    intent=intent,
                    question_graph=graph,
                    scientific_review=review,
                    source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
                )
                return bundle.decomposition_bundle_id

            outcomes: list[str] = []
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(persist_once) for _ in range(2)]
                for future in futures:
                    try:
                        outcomes.append(future.result())
                    except TaskDecompositionBundleStoreError as error:
                        outcomes.append(str(error))

            bundle_ids = [
                outcome
                for outcome in outcomes
                if outcome.startswith("decomposition_")
            ]
            self.assertEqual(len(bundle_ids), 1)
            self.assertEqual(
                sum("already exists" in outcome for outcome in outcomes),
                1,
            )
            decomposition_root = root / "decomposition-concurrent" / "decomposition"
            self.assertEqual(
                [path.name for path in decomposition_root.iterdir() if path.is_dir()],
                bundle_ids,
            )
            loaded = TaskDecompositionBundleStore(root).load(
                task_id="decomposition-concurrent",
                decomposition_bundle_id=bundle_ids[0],
            )
            self.assertEqual(loaded.decomposition_bundle_id, bundle_ids[0])


if __name__ == "__main__":
    unittest.main()
