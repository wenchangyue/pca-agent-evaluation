"""Materialize scientific payloads from verified native provider receipts.

This establishes transport/source identity only. The native scientific workflow
must still check exact PMIDs, spans, quantities, direction and claim ceilings.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.providers.openai_responses import ProviderCallStore
from pca_research_agent.providers.scientific_contracts import (
    REVIEW_PROPOSALS,
    SCIENTIFIC_CONTRACTS,
    scientific_candidate_schema,
    scientific_provider_input,
)
from pca_research_agent.providers.subscription_receipts import source_model, source_output
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from pca_research_agent.schema_validation import check_schema


def _bytes(value):
    return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid scientific payload")


def raw_structured_output(raw):
    """Decode exact native response text and reject refusal/representation drift."""
    parts = []
    for item in raw.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") == "refusal":
                raise ValueError("Refusal cannot become scientific output")
            if content.get("type") == "output_text":
                parts.append(content["text"])
    text = raw.get("output_text")
    joined = "".join(parts)
    if text is not None and parts and text != joined:
        raise ValueError("Raw scientific output representations differ")
    return json.loads(text if isinstance(text, str) else joined)


@dataclass(frozen=True)
class ScientificProviderOutput:
    payload: dict
    receipt_artifact: dict
    proposal_receipt_artifact: dict | None
    independence_assurance: str


def materialize_scientific_output(
    store: ProviderCallStore, *, task_id: str, call_id: str,
    proposal_call_id: str | None = None,
) -> ScientificProviderOutput:
    bundle = store.load(task_id=task_id, call_id=call_id)
    receipt = bundle.receipt
    operation = receipt.operation
    if (operation not in SCIENTIFIC_CONTRACTS or receipt.status != "SUCCESS"
            or source_model(bundle) != receipt.model_requested):
        raise ValueError("No successful exact-model scientific receipt")
    request = bundle.request["input_payload"]
    if _bytes(scientific_provider_input(operation, request)) != _bytes(request):
        raise ValueError("Provider input includes runtime-owned output fields")
    if any(name in bundle.request["request_body"] for name in ("previous_response_id", "conversation")):
        raise ValueError("Scientific calls must not inherit hidden conversation state")
    candidate = bundle.outcome["parsed_output"]
    if _bytes(source_output(bundle)) != _bytes(candidate):
        raise ValueError("Parsed scientific output differs from raw response")
    filename, _ = SCIENTIFIC_CONTRACTS[operation]
    schema = json.loads((resource_root() / "schemas" / filename).read_text())
    if receipt.schema_version == "2.0.0":
        from pca_research_agent.providers.subscription_receipts import subscription_schema

        schema = subscription_schema(operation, resource_root() / "schemas")
    check_schema(schema)
    Draft202012Validator(scientific_candidate_schema(schema), format_checker=FormatChecker()).validate(candidate)
    context = request["task_context"]
    for identity in ("workflow_id", "claim_id"):
        if identity in candidate and candidate[identity] != context.get(identity):
            raise ValueError("Scientific response targets another workflow or claim")
    payload = json.loads(_bytes(candidate))
    payload["model_provenance"] = {
        "provider": receipt.provider, "model": source_model(bundle),
        "mode": "CODEX_HOST" if receipt.schema_version == "2.0.0" else "PROVIDER_API",
        "reasoning_effort": receipt.reasoning_effort,
    }
    source_ref = None
    assurance = "NOT_A_REVIEW"
    if operation == "pubmed_query_plan":
        from pca_research_agent.coordinator.task_query_planning import validate_query_candidate

        validate_query_candidate(candidate, request)
    if operation in REVIEW_PROPOSALS:
        if not proposal_call_id or proposal_call_id == call_id:
            raise ValueError("Review requires a distinct exact proposal call")
        source = store.load(task_id=task_id, call_id=proposal_call_id)
        if source.receipt.operation != REVIEW_PROPOSALS[operation]:
            raise ValueError("Review references the wrong proposal operation")
        proposal = materialize_scientific_output(store, task_id=task_id, call_id=proposal_call_id)
        if (proposal.payload["workflow_id"] != payload["workflow_id"]
                or proposal.payload.get("claim_id") != payload.get("claim_id")
                or receipt.response_id == source.receipt.response_id
                or datetime.fromisoformat(receipt.started_at_utc)
                < datetime.fromisoformat(source.receipt.completed_at_utc)):
            raise ValueError("Review source identity or call ordering differs")
        if operation == "pubmed_relevance_blind_review":
            for key in ("task_context", "external_data"):
                if _bytes(request[key]) != _bytes(source.request["input_payload"][key]):
                    raise ValueError("Blind review does not use the exact proposal source context")
        else:
            supplied = (request["model_generated_input"]["proposal"]
                        if operation == "explicit_claim_review" else request["validated_proposal"])
            if _bytes(supplied) != _bytes(proposal.payload):
                raise ValueError("Review did not inspect the exact recorded proposal")
        payload["independent_review"] = True
        source_ref = proposal.receipt_artifact
        assurance = "DISTINCT_STATELESS_PROVIDER_CALL_EXACT_SOURCE_BINDING"
    elif operation == "abstract_report_review":
        if proposal_call_id is not None:
            raise ValueError("Deterministic report cannot claim a model proposal receipt")
        if candidate["source_packet_sha256"] != context.get("source_packet_sha256"):
            raise ValueError("Report review targets another source packet")
        payload["independent_review"] = True
        assurance = "STATELESS_REVIEW_OF_DETERMINISTIC_REPORT"
    elif proposal_call_id is not None:
        raise ValueError("Proposal operation cannot claim reviewer provenance")
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    return ScientificProviderOutput(payload, bundle.receipt_artifact, source_ref, assurance)
