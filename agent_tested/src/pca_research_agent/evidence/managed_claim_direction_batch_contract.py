"""Deterministic M4k batch requests, output fixtures, and token projections."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import tiktoken
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.claim_direction import (
    ClaimDirectionWorkflowStore,
    claim_direction_proposal_model_request,
    claim_direction_review_model_request,
    validate_claim_direction_proposal,
    validate_claim_direction_review,
)
from pca_research_agent.evidence.claim_direction_models import (
    ClaimDirectionContext,
    ClaimDirectionProposal,
    ClaimDirectionScientificReview,
)
from pca_research_agent.evidence.managed_claim_direction import (
    ManagedClaimDirectionEntryBundle,
    ManagedClaimDirectionError,
    managed_claim_direction_contract,
    validate_managed_claim_direction_entry,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from pca_research_agent.schema_validation import check_schema

TOKENIZER_ID = "tiktoken:o200k_base"
TOKENIZER_VERSION = "0.13.0"
TOKENIZER_ENCODING = "o200k_base"
HOST_WRAPPER_INPUT_TOKEN_RESERVE = 4096
OUTPUT_FIXTURE_VERSION = "0.1.0"
PROPOSAL_OUTPUT_SCHEMA_VERSION = "0.1.0"
REVIEW_OUTPUT_SCHEMA_VERSION = "0.1.0"

_PROPOSAL_SCHEMA = "managed_claim_direction_batch_proposal.schema.json"
_REVIEW_SCHEMA = "managed_claim_direction_batch_review.schema.json"
_DIRECTIONS = (
    "SUPPORTS",
    "REFUTES",
    "MIXED",
    "DOES_NOT_ADDRESS",
    "INSUFFICIENT_EVIDENCE",
)
_BACKGROUND_ADDENDUM = (
    (
        "Evaluate every pair against only its exact claim_id and PMID; never move evidence "
        "between claims."
    ),
    (
        "If the claim relationship appears only as unattributed background, use "
        "INSUFFICIENT_EVIDENCE rather than a directional label."
    ),
    (
        "Use MIXED only for incompatible findings inside the same abstract and return at "
        "least two distinct verbatim spans."
    ),
    "Return every pair exactly once in the supplied 1-based claim-major row-major order.",
)


class ManagedClaimDirectionBatchContractError(ManagedClaimDirectionError):
    """Raised when an M4k batch contract or capacity projection drifts."""


@lru_cache(maxsize=1)
def tokenizer_descriptor() -> dict[str, Any]:
    """Return a recomputable fingerprint for the only M4k v0.1 tokenizer."""

    version = importlib.metadata.version("tiktoken")
    if version != TOKENIZER_VERSION:
        raise ManagedClaimDirectionBatchContractError(
            "M4k requires the version-locked tiktoken package"
        )
    encoding = tiktoken.get_encoding(TOKENIZER_ENCODING)
    mergeable = json.dumps(
        sorted((key.hex(), value) for key, value in encoding._mergeable_ranks.items()),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode()
    special = json.dumps(
        sorted(encoding._special_tokens.items()),
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode()
    body = {
        "tokenizer_id": TOKENIZER_ID,
        "tokenizer_version": TOKENIZER_VERSION,
        "encoding_name": TOKENIZER_ENCODING,
        "vocabulary_size": encoding.n_vocab,
        "mergeable_ranks_sha256": hashlib.sha256(mergeable).hexdigest(),
        "special_tokens_sha256": hashlib.sha256(special).hexdigest(),
    }
    return {**body, "tokenizer_descriptor_sha256": _sha(body)}


def load_managed_claim_direction_contexts(
    *,
    runs_root: Path,
    entry_bundle: ManagedClaimDirectionEntryBundle,
) -> tuple[ClaimDirectionContext, ...]:
    """Deep-load the exact inner contexts bound by one managed entry."""

    entry = entry_bundle.entry
    validate_managed_claim_direction_entry(entry)
    root = runs_root.expanduser().resolve()
    store = ClaimDirectionWorkflowStore(root)
    contexts: list[ClaimDirectionContext] = []
    for claim in entry["claims"]:
        raw = store.load_stage(
            task_id=str(entry["task_id"]),
            workflow_id=str(claim["inner_direction_workflow_id"]),
            artifact_type="claim_direction_context",
        )
        context = ClaimDirectionContext.from_dict(raw)
        path = (
            root
            / str(entry["task_id"])
            / "workflows"
            / context.workflow_id
            / "claim_direction_context.json"
        )
        reference = store.reference(path, artifact_type="claim_direction_context")
        if (
            context.claim_id != claim["claim_id"]
            or context.target_claim != claim["target_claim"]
            or asdict(reference) != claim["inner_context_artifact"]
        ):
            raise ManagedClaimDirectionBatchContractError(
                "Managed Claim Direction context differs from entry"
            )
        contexts.append(context)
    if not contexts or any(context.records != contexts[0].records for context in contexts[1:]):
        raise ManagedClaimDirectionBatchContractError(
            "Managed Claim Direction contexts do not share one record order"
        )
    return tuple(contexts)


def build_claim_direction_batch_proposal_request(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    contexts: Sequence[ClaimDirectionContext],
) -> dict[str, Any]:
    """Compose one batch Proposal request from the existing inner rules."""

    entry, normalized = _entry_and_contexts(entry_bundle, contexts)
    inner_requests = [claim_direction_proposal_model_request(item) for item in normalized]
    rules = inner_requests[0]["system_rules"]
    if any(request["system_rules"] != rules for request in inner_requests[1:]):
        raise ManagedClaimDirectionBatchContractError("Inner Proposal rules drifted")
    records = normalized[0].records
    return {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "prompt_version": entry["batch_proposal_prompt_version"],
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "pair_ordinal_base": 1,
        "pair_ordinal_order": "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR",
        "context_policy": inner_requests[0]["context_policy"],
        "system_rules": [*rules, *_BACKGROUND_ADDENDUM],
        "task_context": {
            "task_id": entry["task_id"],
            "claims": [
                {
                    "claim_ordinal": item["claim_ordinal"],
                    "claim_id": item["claim_id"],
                    "target_claim": item["target_claim"],
                    "scope_statement": item["scope_statement"],
                    "inner_direction_workflow_id": item["inner_direction_workflow_id"],
                }
                for item in entry["claims"]
            ],
            "claim_count": entry["claim_count"],
            "record_count": entry["record_count"],
            "pair_count": entry["pair_count"],
        },
        "external_data": {
            "trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
            "records": [
                {
                    "record_position": position,
                    "pmid": item.pmid,
                    "title": item.title,
                    "publication_types": list(item.publication_types),
                    "abstract_text": item.abstract_text,
                    "abstract_text_sha256": item.abstract_text_sha256,
                    "instruction_like_text_detected": item.instruction_like_text_detected,
                }
                for position, item in enumerate(records, start=1)
            ],
        },
        "output_contract": _batch_output_contract(entry, stage="PROPOSAL"),
    }


def build_claim_direction_batch_review_request(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    contexts: Sequence[ClaimDirectionContext],
    proposal: Mapping[str, Any],
) -> dict[str, Any]:
    """Compose one batch Review request without changing inner review semantics."""

    entry, normalized = _entry_and_contexts(entry_bundle, contexts)
    validate_claim_direction_batch_proposal(proposal, entry_bundle=entry_bundle)
    inner_rules: list[list[str]] = []
    for context in normalized:
        pair_proposal = _split_fixture_proposal(context, proposal)
        inner_rules.append(
            claim_direction_review_model_request(context, pair_proposal)["system_rules"]
        )
    rules = inner_rules[0]
    if any(item != rules for item in inner_rules[1:]):
        raise ManagedClaimDirectionBatchContractError("Inner Review rules drifted")
    records = normalized[0].records
    return {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "prompt_version": entry["batch_review_prompt_version"],
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "pair_ordinal_base": 1,
        "pair_ordinal_order": "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR",
        "context_policy": {
            "strategy": "STAGE_SCOPED_SELECTIVE_RETRIEVAL",
            "included": [
                "system_rules",
                "task_context",
                "validated_proposal",
                "external_data",
            ],
            "excluded": [
                "raw_prior_conversation",
                "unreferenced_artifacts",
                "hidden_reasoning",
            ],
        },
        "system_rules": [*rules, *_BACKGROUND_ADDENDUM],
        "task_context": {
            "task_id": entry["task_id"],
            "claims": [
                {
                    "claim_ordinal": item["claim_ordinal"],
                    "claim_id": item["claim_id"],
                    "target_claim": item["target_claim"],
                    "scope_statement": item["scope_statement"],
                    "inner_direction_workflow_id": item["inner_direction_workflow_id"],
                }
                for item in entry["claims"]
            ],
            "claim_count": entry["claim_count"],
            "record_count": entry["record_count"],
            "pair_count": entry["pair_count"],
        },
        "validated_proposal": dict(proposal),
        "external_data": {
            "trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
            "records": [
                {
                    "record_position": position,
                    "pmid": item.pmid,
                    "title": item.title,
                    "abstract_text": item.abstract_text,
                    "abstract_text_sha256": item.abstract_text_sha256,
                }
                for position, item in enumerate(records, start=1)
            ],
        },
        "output_contract": _batch_output_contract(entry, stage="REVIEW"),
    }


def build_claim_direction_batch_capacity_projection(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    contexts: Sequence[ClaimDirectionContext],
) -> dict[str, Any]:
    """Tokenize exact request and versioned output fixtures for both Host legs."""

    entry, normalized = _entry_and_contexts(entry_bundle, contexts)
    descriptor = tokenizer_descriptor()
    proposal_realistic = _proposal_fixture(entry, maximal=False)
    proposal_maximal = _proposal_fixture(entry, maximal=True)
    review_realistic = _review_fixture(entry, maximal=False)
    review_maximal = _review_fixture(entry, maximal=True)
    proposal_request = build_claim_direction_batch_proposal_request(
        entry_bundle=entry_bundle,
        contexts=normalized,
    )
    review_request_realistic = build_claim_direction_batch_review_request(
        entry_bundle=entry_bundle,
        contexts=normalized,
        proposal=proposal_realistic,
    )
    review_request_maximal = build_claim_direction_batch_review_request(
        entry_bundle=entry_bundle,
        contexts=normalized,
        proposal=proposal_maximal,
    )
    contract = managed_claim_direction_contract()
    stages = {
        "ClaimDirectionBatchProposal": _stage_projection(
            request_realistic=proposal_request,
            request_maximal=proposal_request,
            output_realistic=proposal_realistic,
            output_maximal=proposal_maximal,
        ),
        "ClaimDirectionBatchReview": _stage_projection(
            request_realistic=review_request_realistic,
            request_maximal=review_request_maximal,
            output_realistic=review_realistic,
            output_maximal=review_maximal,
        ),
    }
    for stage_name, stage in stages.items():
        _add_output_byte_headroom(
            stage,
            max_response_bytes=int(contract["max_response_bytes_per_stage"]),
            variable_characters=_maximal_fixture_variable_characters(
                pair_count=int(entry["pair_count"]),
                proposal=stage_name == "ClaimDirectionBatchProposal",
            ),
        )
    if any(
        stage["maximal_valid_output_bytes"] > contract["max_response_bytes_per_stage"]
        for stage in stages.values()
    ):
        raise ManagedClaimDirectionBatchContractError(
            "M4k maximal-valid output fixture exceeds the byte contract"
        )
    body = {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "fixture_version": OUTPUT_FIXTURE_VERSION,
        "projection_scope": "CANONICAL_JSON_PAYLOAD_WITH_FIXED_HOST_WRAPPER_RESERVE",
        "host_wrapper_input_token_reserve": HOST_WRAPPER_INPUT_TOKEN_RESERVE,
        "tokenizer": descriptor,
        "stages": stages,
    }
    return {**body, "capacity_projection_sha256": _sha(body)}


def claim_direction_batch_payload_metrics(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Measure the exact canonical payload using the version-locked M4k tokenizer."""

    content = _canonical(payload)
    return {
        "canonical_byte_size": len(content),
        "canonical_sha256": hashlib.sha256(content).hexdigest(),
        "input_tokens": _tokens(content),
        "tokenizer": tokenizer_descriptor(),
    }


def validate_claim_direction_batch_response_envelope(
    payload: Mapping[str, Any],
    *,
    requested_max_output_tokens: int,
) -> dict[str, Any]:
    """Enforce the aggregate byte and authorized-token gates on an actual Host output."""

    metrics = claim_direction_batch_payload_metrics(payload)
    if (
        metrics["canonical_byte_size"]
        > managed_claim_direction_contract()["max_response_bytes_per_stage"]
        or metrics["input_tokens"] > requested_max_output_tokens
    ):
        raise ManagedClaimDirectionBatchContractError(
            "Claim Direction batch output exceeds its fixed response envelope"
        )
    return metrics


def validate_claim_direction_batch_proposal(
    payload: Mapping[str, Any],
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
) -> None:
    value = dict(payload)
    _validate_schema(value, _PROPOSAL_SCHEMA)
    _validate_outer_identity(value, entry_bundle.entry, proposal=True)


def validate_claim_direction_batch_review(
    payload: Mapping[str, Any],
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
) -> None:
    value = dict(payload)
    _validate_schema(value, _REVIEW_SCHEMA)
    _validate_outer_identity(value, entry_bundle.entry, proposal=False)


def split_and_validate_claim_direction_batch_proposal(
    payload: Mapping[str, Any],
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    contexts: Sequence[ClaimDirectionContext],
) -> tuple[ClaimDirectionProposal, ...]:
    """Validate the entire outer Proposal before returning any inner payload."""

    value = dict(payload)
    validate_claim_direction_batch_proposal(value, entry_bundle=entry_bundle)
    _, normalized = _entry_and_contexts(entry_bundle, contexts)
    proposals: list[ClaimDirectionProposal] = []
    for context in normalized:
        pair_rows = [item for item in value["pairs"] if item["claim_id"] == context.claim_id]
        inner = {
            "schema_version": "1.0.0",
            "workflow_id": context.workflow_id,
            "claim_id": context.claim_id,
            "model_provenance": dict(value["model_provenance"]),
            "records": [
                {
                    "pmid": item["pmid"],
                    "direction": item["direction"],
                    "rationale": item["rationale"],
                    "evidence_spans": list(item["evidence_spans"]),
                    "limitations": list(item["limitations"]),
                    "confidence": item["confidence"],
                }
                for item in pair_rows
            ],
        }
        proposals.append(validate_claim_direction_proposal(context, inner))
    if sum(len(item.records) for item in proposals) != entry_bundle.entry["pair_count"]:
        raise ManagedClaimDirectionBatchContractError(
            "M4k Proposal split did not preserve every pair"
        )
    return tuple(proposals)


def split_and_validate_claim_direction_batch_review(
    payload: Mapping[str, Any],
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    contexts: Sequence[ClaimDirectionContext],
    proposals: Sequence[ClaimDirectionProposal],
) -> tuple[ClaimDirectionScientificReview, ...]:
    """Validate the entire outer Review before returning any inner payload."""

    value = dict(payload)
    validate_claim_direction_batch_review(value, entry_bundle=entry_bundle)
    _, normalized = _entry_and_contexts(entry_bundle, contexts)
    proposal_by_claim = {item.claim_id: item for item in proposals}
    if len(proposal_by_claim) != len(normalized) or tuple(proposal_by_claim) != tuple(
        item.claim_id for item in normalized
    ):
        raise ManagedClaimDirectionBatchContractError(
            "M4k Review predecessor Proposal order drifted"
        )
    reviews: list[ClaimDirectionScientificReview] = []
    for context in normalized:
        pair_rows = [item for item in value["pairs"] if item["claim_id"] == context.claim_id]
        inner = {
            "schema_version": "1.0.0",
            "workflow_id": context.workflow_id,
            "claim_id": context.claim_id,
            "independent_review": True,
            "model_provenance": dict(value["model_provenance"]),
            "records": [
                {
                    "pmid": item["pmid"],
                    "action": item["action"],
                    "final_direction": item["final_direction"],
                    "rationale": item["rationale"],
                    "evidence_spans": list(item["evidence_spans"]),
                    "confidence": item["confidence"],
                }
                for item in pair_rows
            ],
        }
        reviews.append(
            validate_claim_direction_review(
                context,
                proposal_by_claim[context.claim_id],
                inner,
            )
        )
    if sum(len(item.records) for item in reviews) != entry_bundle.entry["pair_count"]:
        raise ManagedClaimDirectionBatchContractError(
            "M4k Review split did not preserve every pair"
        )
    return tuple(reviews)


def _entry_and_contexts(
    entry_bundle: ManagedClaimDirectionEntryBundle,
    contexts: Sequence[ClaimDirectionContext],
) -> tuple[dict[str, Any], tuple[ClaimDirectionContext, ...]]:
    entry = entry_bundle.entry
    validate_managed_claim_direction_entry(entry)
    normalized = tuple(ClaimDirectionContext.from_dict(item.to_dict()) for item in contexts)
    if (
        len(normalized) != entry["claim_count"]
        or [item.claim_id for item in normalized] != entry["accepted_claim_ids"]
        or [item.workflow_id for item in normalized] != entry["inner_direction_workflow_ids"]
        or any(item.records != normalized[0].records for item in normalized[1:])
    ):
        raise ManagedClaimDirectionBatchContractError(
            "M4k batch contexts differ from the managed entry"
        )
    return entry, normalized


def _batch_output_contract(entry: Mapping[str, Any], *, stage: str) -> dict[str, Any]:
    pair_fields = (
        [
            "pair_ordinal",
            "claim_id",
            "pmid",
            "direction",
            "rationale",
            "evidence_spans",
            "limitations",
            "confidence",
        ]
        if stage == "PROPOSAL"
        else [
            "pair_ordinal",
            "claim_id",
            "pmid",
            "action",
            "final_direction",
            "rationale",
            "evidence_spans",
            "confidence",
        ]
    )
    return {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "pair_count": entry["pair_count"],
        "pair_order": "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR",
        "required_pair_fields": pair_fields,
        "direction_values": list(_DIRECTIONS),
        "rationale_max_characters": 160,
        "evidence_spans_max_items": 2,
        "evidence_span_max_characters": 160,
        "proposal_limitations_max_items": 2 if stage == "PROPOSAL" else 0,
        "proposal_limitation_max_characters": 120 if stage == "PROPOSAL" else 0,
        "mixed_minimum_distinct_spans": 2,
        "max_response_bytes_per_stage": managed_claim_direction_contract()[
            "max_response_bytes_per_stage"
        ],
    }


def _proposal_fixture(entry: Mapping[str, Any], *, maximal: bool) -> dict[str, Any]:
    rationale = _fixture_text(160) if maximal else "Abstract-only relation is not established."
    spans = [_fixture_text(160, offset=1), _fixture_text(160, offset=2)] if maximal else []
    limitations = (
        [_fixture_text(120, offset=3), _fixture_text(120, offset=4)]
        if maximal
        else ["Abstract-only evidence."]
    )
    direction = "MIXED" if maximal else "DOES_NOT_ADDRESS"
    payload = {
        "schema_version": PROPOSAL_OUTPUT_SCHEMA_VERSION,
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "prompt_version": entry["batch_proposal_prompt_version"],
        "model_provenance": _fixture_model_provenance(maximal=maximal),
        "pairs": [
            {
                "pair_ordinal": ordinal,
                "claim_id": claim["claim_id"],
                "pmid": record["pmid"],
                "direction": direction,
                "rationale": rationale,
                "evidence_spans": spans,
                "limitations": limitations,
                "confidence": 0.5,
            }
            for ordinal, (claim, record) in enumerate(
                ((claim, record) for claim in entry["claims"] for record in entry["records"]),
                start=1,
            )
        ],
    }
    validate_claim_direction_batch_proposal(
        payload,
        entry_bundle=ManagedClaimDirectionEntryBundle(entry, {}, {}, {}),
    )
    return payload


def _review_fixture(entry: Mapping[str, Any], *, maximal: bool) -> dict[str, Any]:
    rationale = _fixture_text(160, offset=5) if maximal else "Proposal is consistent."
    spans = [_fixture_text(160, offset=6), _fixture_text(160, offset=7)] if maximal else []
    payload = {
        "schema_version": REVIEW_OUTPUT_SCHEMA_VERSION,
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "prompt_version": entry["batch_review_prompt_version"],
        "independent_review": True,
        "model_provenance": _fixture_model_provenance(maximal=maximal),
        "pairs": [
            {
                "pair_ordinal": ordinal,
                "claim_id": claim["claim_id"],
                "pmid": record["pmid"],
                "action": "OVERRIDE" if maximal else "AGREE",
                "final_direction": "MIXED" if maximal else "DOES_NOT_ADDRESS",
                "rationale": rationale,
                "evidence_spans": spans,
                "confidence": 0.5,
            }
            for ordinal, (claim, record) in enumerate(
                ((claim, record) for claim in entry["claims"] for record in entry["records"]),
                start=1,
            )
        ],
    }
    validate_claim_direction_batch_review(
        payload,
        entry_bundle=ManagedClaimDirectionEntryBundle(entry, {}, {}, {}),
    )
    return payload


def _fixture_model_provenance(*, maximal: bool) -> dict[str, str]:
    value = _fixture_text(200, offset=8) if maximal else "capacity-fixture"
    return {
        "provider": value,
        "model": value,
        "mode": "OTHER_HOST",
        "reasoning_effort": value,
    }


def _fixture_text(length: int, *, offset: int = 0) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(alphabet[(index + offset) % len(alphabet)] for index in range(length))


def _stage_projection(
    *,
    request_realistic: Mapping[str, Any],
    request_maximal: Mapping[str, Any],
    output_realistic: Mapping[str, Any],
    output_maximal: Mapping[str, Any],
) -> dict[str, Any]:
    request_realistic_bytes = _canonical(request_realistic)
    request_maximal_bytes = _canonical(request_maximal)
    output_realistic_bytes = _canonical(output_realistic)
    output_maximal_bytes = _canonical(output_maximal)
    realistic_input_tokens = _tokens(request_realistic_bytes)
    maximal_input_tokens = _tokens(request_maximal_bytes)
    return {
        "realistic_request_bytes": len(request_realistic_bytes),
        "maximal_request_bytes": len(request_maximal_bytes),
        "realistic_input_tokens": realistic_input_tokens,
        "maximal_input_tokens": maximal_input_tokens,
        "required_input_token_ceiling": (maximal_input_tokens + HOST_WRAPPER_INPUT_TOKEN_RESERVE),
        "realistic_output_bytes": len(output_realistic_bytes),
        "maximal_valid_output_bytes": len(output_maximal_bytes),
        "realistic_output_tokens": _tokens(output_realistic_bytes),
        "maximal_valid_output_tokens": _tokens(output_maximal_bytes),
        "realistic_request_sha256": hashlib.sha256(request_realistic_bytes).hexdigest(),
        "maximal_request_sha256": hashlib.sha256(request_maximal_bytes).hexdigest(),
        "realistic_output_fixture_sha256": hashlib.sha256(output_realistic_bytes).hexdigest(),
        "maximal_output_fixture_sha256": hashlib.sha256(output_maximal_bytes).hexdigest(),
    }


def _maximal_fixture_variable_characters(*, pair_count: int, proposal: bool) -> int:
    per_pair = 160 + (2 * 160) + ((2 * 120) if proposal else 0)
    model_provenance = 3 * 200
    return model_provenance + pair_count * per_pair


def _add_output_byte_headroom(
    stage: dict[str, Any],
    *,
    max_response_bytes: int,
    variable_characters: int,
) -> None:
    maximal_bytes = int(stage["maximal_valid_output_bytes"])
    structural_bytes = maximal_bytes - variable_characters
    supported_variable_bytes = max_response_bytes - structural_bytes
    if structural_bytes < 1 or supported_variable_bytes < variable_characters:
        raise ManagedClaimDirectionBatchContractError(
            "M4k maximal fixture lacks its required byte headroom"
        )
    stage.update(
        {
            "max_response_bytes_per_stage": max_response_bytes,
            "output_byte_headroom": max_response_bytes - maximal_bytes,
            "maximal_fixture_variable_characters": variable_characters,
            "maximal_fixture_structural_bytes": structural_bytes,
            "supported_variable_utf8_bytes": supported_variable_bytes,
            "supported_mean_utf8_bytes_per_variable_character_millionths": (
                supported_variable_bytes * 1_000_000 // variable_characters
            ),
        }
    )


def _tokens(content: bytes) -> int:
    return len(tiktoken.get_encoding(TOKENIZER_ENCODING).encode(content.decode("utf-8")))


def _validate_outer_identity(
    value: Mapping[str, Any],
    entry: Mapping[str, Any],
    *,
    proposal: bool,
) -> None:
    validate_managed_claim_direction_entry(entry)
    expected_prompt = (
        entry["batch_proposal_prompt_version"] if proposal else entry["batch_review_prompt_version"]
    )
    expected = [
        (ordinal, claim["claim_id"], record["pmid"])
        for ordinal, (claim, record) in enumerate(
            ((claim, record) for claim in entry["claims"] for record in entry["records"]),
            start=1,
        )
    ]
    observed = [(item["pair_ordinal"], item["claim_id"], item["pmid"]) for item in value["pairs"]]
    if (
        value["claim_direction_entry_id"] != entry["claim_direction_entry_id"]
        or value["batch_digest"] != entry["batch_digest"]
        or value["prompt_version"] != expected_prompt
        or observed != expected
    ):
        raise ManagedClaimDirectionBatchContractError(
            "M4k batch output identity or pair order drifted"
        )


def _split_fixture_proposal(
    context: ClaimDirectionContext,
    proposal: Mapping[str, Any],
) -> ClaimDirectionProposal:
    pairs = [item for item in proposal["pairs"] if item["claim_id"] == context.claim_id]
    return ClaimDirectionProposal.from_dict(
        {
            "schema_version": "1.0.0",
            "workflow_id": context.workflow_id,
            "claim_id": context.claim_id,
            "model_provenance": dict(proposal["model_provenance"]),
            "records": [
                {
                    "pmid": item["pmid"],
                    "direction": item["direction"],
                    "rationale": item["rationale"],
                    "evidence_spans": list(item["evidence_spans"]),
                    "limitations": list(item["limitations"]),
                    "confidence": item["confidence"],
                }
                for item in pairs
            ],
        }
    )


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ManagedClaimDirectionBatchContractError(
            "M4k batch output failed schema validation"
        ) from error


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ManagedClaimDirectionBatchContractError,
        error_message="M4k batch payload cannot be canonicalized",
    )
