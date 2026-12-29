"""Immutable M4k entry and pre-write inventory for managed Claim Direction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.claim_direction import ClaimDirectionWorkflowStore
from pca_research_agent.evidence.claim_direction_models import ClaimDirectionContext
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

if TYPE_CHECKING:
    from pca_research_agent.evidence.managed_explicit_claim_results import (
        ExplicitClaimResultDecisionBundle,
        ManagedExplicitClaimResultBundleStored,
    )

MANAGED_CLAIM_DIRECTION_ELIGIBILITY_CHECKS = (
    "CURRENT_CONTROL_HEAD_VERIFIED",
    "EXACT_M4J_RESULT_BUNDLE_VERIFIED",
    "EXACT_M4J_RESEARCHER_ACCEPT_VERIFIED",
    "ACCEPTED_CLAIM_SUBSET_ORDER_VERIFIED",
    "CLAIM_TEXT_SCOPE_SOURCE_PMIDS_AND_TRUTH_VERIFIED",
    "M4J_PERMISSIONS_REMAIN_CLOSED",
    "INNER_EXPLICIT_CLAIM_BINDING_VERIFIED",
    "RELEVANCE_RECORD_SET_RECOMPUTED",
    "INNER_WORKFLOW_IDS_UNIQUE",
    "PREWRITE_INNER_STATE_INVENTORY_VERIFIED",
    "NO_COMPETING_MANAGED_DIRECTION_ENTRY",
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ENTRY_ID = re.compile(r"^claim_direction_entry_[0-9a-f]{16}$")
_PREPARATION_ID = re.compile(r"^claim_direction_preparation_[0-9a-f]{16}$")
_WORKFLOW_ID = re.compile(r"^direction_[0-9a-f]{16}$")
_CLAIM_ID = re.compile(r"^claim_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ENTRY_FILE = "managed_claim_direction_entry.json"
_INVENTORY_FILE = "prewrite_inventory.json"
_INDEX_FILE = "artifact_index.json"


class ManagedClaimDirectionError(RuntimeError):
    """Raised when M4k source authority or immutable state cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ClaimDirectionPrewriteInventoryBundle:
    inventory: dict[str, Any]
    inventory_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ManagedClaimDirectionEntryBundle:
    entry: dict[str, Any]
    entry_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


def managed_claim_direction_contract() -> dict[str, Any]:
    """Return the frozen M4k orchestration contract, not a Capability claim."""

    body: dict[str, Any] = {
        "schema_version": "0.1.0",
        "contract_name": "ManagedClaimDirectionContract",
        "plan_version": "M4k-0.1.0",
        "inner_workflow_implementation": (
            "pca_research_agent.evidence.claim_direction.PubMedClaimDirectionWorkflow"
        ),
        "inner_context_schema_version": "1.1.0",
        "inner_manifest_schema_version": "1.1.0",
        "inner_proposal_prompt_version": "pubmed_claim_direction_proposal_v1",
        "inner_review_prompt_version": "pubmed_claim_direction_review_v1",
        "batch_proposal_prompt_version": ("pubmed_claim_direction_batch_proposal_v1"),
        "batch_review_prompt_version": "pubmed_claim_direction_batch_review_v1",
        "pair_validator": "claim_direction.validate_claim_direction_proposal@1",
        "review_validator": "claim_direction.validate_claim_direction_review@1",
        "source_adapter": "accepted_m4j_explicit_claim_result_adapter",
        "source_adapter_version": "0.1.0",
        "outer_output_schema_version": "0.1.0",
        "output_fixture_version": "0.1.0",
        "host_request_contract_version": "0.5.0",
        "stage_executor_allowlist_contract_version": "0.2.0",
        "minimum_independence_assurance": "DISTINCT_SESSION_SELF_ASSERTED",
        "max_claims": 10,
        "max_records": 20,
        "max_pairs": 200,
        "max_total_abstract_characters": 100_000,
        "max_output_records": 200,
        "max_response_bytes_per_stage": 250_000,
        "max_rationale_characters": 160,
        "max_evidence_spans": 2,
        "max_evidence_span_characters": 160,
        "max_proposal_limitations": 2,
        "max_proposal_limitation_characters": 120,
        "mixed_minimum_distinct_spans": 2,
        "mixed_two_sided_semantics_machine_checked": False,
        "max_host_attempts_per_stage": 2,
        "host_attempts_strictly_serial": True,
        "automatic_sharding_allowed": False,
        "automatic_claim_reduction_allowed": False,
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "pair_ordinal_base": 1,
        "pair_ordinal_order": "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR",
        "source_trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
        "model_output_trust_boundary": "UNTRUSTED_MODEL_OUTPUT",
        "direct_tool_boundary_policy_version": "0.2.0",
        "failure_terminal_version": "0.1.0",
        "runtime_verifiable_model_identity": False,
    }
    return {**body, "contract_sha256": _sha(body)}


def preparation_identity(
    *,
    task_id: str,
    explicit_claim_result_decision_id: str,
) -> str:
    base = {
        "task_id": task_id,
        "explicit_claim_result_decision_id": explicit_claim_result_decision_id,
        "managed_contract_sha256": managed_claim_direction_contract()["contract_sha256"],
    }
    return f"claim_direction_preparation_{_sha(base)[:16]}"


def claim_direction_batch_digest(
    *,
    approved_claims: Sequence[Mapping[str, Any]],
    contexts: Sequence[ClaimDirectionContext],
) -> str:
    """Bind the scientific batch identity without depending on persisted paths."""

    normalized_contexts = [
        ClaimDirectionContext.from_dict(context.to_dict()) for context in contexts
    ]
    if len(approved_claims) != len(normalized_contexts) or not normalized_contexts:
        raise ManagedClaimDirectionError(
            "Managed Claim Direction batch identity has invalid cardinality"
        )
    claims: list[dict[str, Any]] = []
    for approved, context in zip(approved_claims, normalized_contexts, strict=True):
        claim = dict(approved)
        if (
            claim.get("claim_id") != context.claim_id
            or claim.get("target_claim") != context.target_claim
            or claim.get("truth_status") != "UNASSESSED"
        ):
            raise ManagedClaimDirectionError(
                "Managed Claim Direction batch claim differs from its context"
            )
        claims.append(
            {
                "claim_id": context.claim_id,
                "target_claim": context.target_claim,
                "scope_statement": claim["scope_statement"],
                "source_pmids": list(claim["source_pmids"]),
                "truth_status": "UNASSESSED",
                "inner_direction_workflow_id": context.workflow_id,
            }
        )
    record_payloads = [context.to_dict()["records"] for context in normalized_contexts]
    if any(items != record_payloads[0] for items in record_payloads[1:]):
        raise ManagedClaimDirectionError(
            "Managed Claim Direction batch contexts do not share one record order"
        )
    records = [
        {
            "record_position": position,
            "pmid": item.pmid,
            "title": item.title,
            "publication_types": list(item.publication_types),
            "abstract_text_sha256": item.abstract_text_sha256,
            "abstract_characters": len(item.abstract_text),
            "instruction_like_text_detected": item.instruction_like_text_detected,
        }
        for position, item in enumerate(normalized_contexts[0].records, start=1)
    ]
    return _batch_digest_from_entry_fields(claims=claims, records=records)


def _batch_digest_from_entry_fields(
    *,
    claims: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> str:
    normalized_claims = [
        {
            "claim_id": item["claim_id"],
            "target_claim": item["target_claim"],
            "scope_statement": item["scope_statement"],
            "source_pmids": list(item["source_pmids"]),
            "truth_status": item["truth_status"],
            "inner_direction_workflow_id": item["inner_direction_workflow_id"],
        }
        for item in claims
    ]
    return _sha(
        {
            "claims": normalized_claims,
            "records": [dict(item) for item in records],
            "pair_ordinal_order": "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR",
        }
    )


def inspect_claim_direction_inner_state(
    *,
    runs_root: Path,
    contexts: Sequence[ClaimDirectionContext],
) -> list[dict[str, Any]]:
    """Classify deterministic inner state before any M4k context write."""

    root = runs_root.expanduser().resolve()
    workflow_store = ClaimDirectionWorkflowStore(root)
    event_store = RunEventStore(root)
    inventory: list[dict[str, Any]] = []
    workflow_ids: set[str] = set()
    for claim_ordinal, context in enumerate(contexts, start=1):
        context = ClaimDirectionContext.from_dict(context.to_dict())
        if context.workflow_id in workflow_ids:
            raise ManagedClaimDirectionError("Managed Claim Direction inner workflow IDs collapsed")
        workflow_ids.add(context.workflow_id)
        workflow_dir = (root / context.task_id / "workflows" / context.workflow_id).resolve()
        if not workflow_dir.is_relative_to(root):
            raise ManagedClaimDirectionError(
                "Managed Claim Direction workflow path escaped run root"
            )
        if not workflow_dir.exists():
            status = "ABSENT"
        else:
            if not workflow_dir.is_dir() or workflow_dir.is_symlink():
                raise ManagedClaimDirectionError("Managed Claim Direction inner workflow is unsafe")
            names = {item.name for item in workflow_dir.iterdir()}
            allowed = {
                "claim_direction_context.json",
                "events.jsonl",
                "events.lock",
            }
            if not names.issubset(allowed) or "claim_direction_context.json" not in names:
                raise ManagedClaimDirectionError(
                    "Pre-existing Claim Direction workflow requires quarantine"
                )
            try:
                stored_context = workflow_store.load_stage(
                    task_id=context.task_id,
                    workflow_id=context.workflow_id,
                    artifact_type="claim_direction_context",
                )
                context_reference = workflow_store.reference(
                    workflow_dir / "claim_direction_context.json",
                    artifact_type="claim_direction_context",
                )
                events = event_store.events(
                    task_id=context.task_id,
                    workflow_id=context.workflow_id,
                )
            except Exception as error:
                raise ManagedClaimDirectionError(
                    "Pre-existing Claim Direction context cannot be verified"
                ) from error
            if (
                stored_context != context.to_dict()
                or len(events) != 1
                or events[0].stage is not RunStage.EXPLICIT_CLAIM_APPROVED
                or events[0].outcome is not RunEventOutcome.PASS
                or events[0].payload_sha256 != context_reference.sha256
                or events[0].idempotency_key != f"{context.workflow_id}:explicit-claim"
            ):
                raise ManagedClaimDirectionError(
                    "Pre-existing Claim Direction state requires quarantine"
                )
            status = "ADOPTABLE_CONTEXT_ONLY"
        inventory.append(
            {
                "claim_ordinal": claim_ordinal,
                "claim_id": context.claim_id,
                "inner_direction_workflow_id": context.workflow_id,
                "expected_context_sha256": _sha(context.to_dict()),
                "prewrite_status": status,
                "quarantine_required": False,
            }
        )
    return inventory


class ClaimDirectionPreparationStore:
    """Freeze the first pre-write inventory so crash replay keeps entry identity."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_or_load(
        self,
        *,
        task_id: str,
        explicit_claim_result_decision_id: str,
        inventory_items: Sequence[Mapping[str, Any]],
    ) -> ClaimDirectionPrewriteInventoryBundle:
        preparation_id = preparation_identity(
            task_id=task_id,
            explicit_claim_result_decision_id=explicit_claim_result_decision_id,
        )
        body = {
            "schema_version": "0.1.0",
            "preparation_id": preparation_id,
            "task_id": task_id,
            "explicit_claim_result_decision_id": (explicit_claim_result_decision_id),
            "managed_contract_sha256": managed_claim_direction_contract()["contract_sha256"],
            "inventory_items": [dict(item) for item in inventory_items],
            "inventory_status": "ELIGIBLE",
        }
        inventory = {**body, "inventory_sha256": _sha(body)}
        validate_claim_direction_prewrite_inventory(inventory)
        path = self._path(task_id, preparation_id)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ManagedClaimDirectionError,
            invalid_directory_message=("Managed Claim Direction preparation Store is unsafe"),
            create=True,
        )
        content = _canonical(inventory)
        _reject_sensitive(content)
        with FileLock(
            path.parent / ".store.lock",
            error_type=ManagedClaimDirectionError,
            invalid_lock_message=("Managed Claim Direction preparation lock is unsafe"),
        ):
            if path.exists():
                existing, existing_content = _read(path)
                validate_claim_direction_prewrite_inventory(existing)
                if (
                    existing["preparation_id"] != preparation_id
                    or existing["task_id"] != task_id
                    or existing["explicit_claim_result_decision_id"]
                    != explicit_claim_result_decision_id
                ):
                    raise ManagedClaimDirectionError(
                        "Managed Claim Direction preparation identity collided"
                    )
                return ClaimDirectionPrewriteInventoryBundle(
                    existing,
                    artifact_reference(
                        artifact_type="claim_direction_prewrite_inventory",
                        relative_path=path.relative_to(self._root).as_posix(),
                        content=existing_content,
                    ),
                )
            write_private(path, content)
            fsync_directory(path.parent)
        return ClaimDirectionPrewriteInventoryBundle(
            inventory,
            artifact_reference(
                artifact_type="claim_direction_prewrite_inventory",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def _path(self, task_id: str, preparation_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _PREPARATION_ID.fullmatch(preparation_id):
            raise ManagedClaimDirectionError("Managed Claim Direction preparation path is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "preparations"
            / preparation_id
            / _INVENTORY_FILE
        )


def validate_claim_direction_prewrite_inventory(
    payload: Mapping[str, Any],
) -> None:
    value = dict(payload)
    _validate_schema(
        value,
        "managed_claim_direction_prewrite_inventory.schema.json",
    )
    body = dict(value)
    digest = str(body.pop("inventory_sha256"))
    items = value["inventory_items"]
    workflow_ids = [item["inner_direction_workflow_id"] for item in items]
    claim_ids = [item["claim_id"] for item in items]
    if (
        value["schema_version"] != "0.1.0"
        or not _PREPARATION_ID.fullmatch(value["preparation_id"])
        or digest != _sha(body)
        or value["managed_contract_sha256"] != managed_claim_direction_contract()["contract_sha256"]
        or value["inventory_status"] != "ELIGIBLE"
        or not 1 <= len(items) <= 10
        or len(workflow_ids) != len(set(workflow_ids))
        or len(claim_ids) != len(set(claim_ids))
        or [item["claim_ordinal"] for item in items] != list(range(1, len(items) + 1))
        or any(
            item["prewrite_status"] not in {"ABSENT", "ADOPTABLE_CONTEXT_ONLY"}
            or item["quarantine_required"] is not False
            for item in items
        )
    ):
        raise ManagedClaimDirectionError("Managed Claim Direction pre-write inventory drifted")


def verify_inventory_replay_progression(
    *,
    frozen_inventory: Mapping[str, Any],
    current_inventory_items: Sequence[Mapping[str, Any]],
) -> None:
    """Allow only ABSENT to become the exact context-only state on replay."""

    validate_claim_direction_prewrite_inventory(frozen_inventory)
    frozen = list(frozen_inventory["inventory_items"])
    current = [dict(item) for item in current_inventory_items]
    if len(frozen) != len(current):
        raise ManagedClaimDirectionError("Managed Claim Direction replay inventory length drifted")
    for expected, observed in zip(frozen, current, strict=True):
        stable_fields = {
            "claim_ordinal",
            "claim_id",
            "inner_direction_workflow_id",
            "expected_context_sha256",
            "quarantine_required",
        }
        if any(expected[field] != observed[field] for field in stable_fields):
            raise ManagedClaimDirectionError(
                "Managed Claim Direction replay inventory identity drifted"
            )
        allowed = (
            {"ABSENT", "ADOPTABLE_CONTEXT_ONLY"}
            if expected["prewrite_status"] == "ABSENT"
            else {"ADOPTABLE_CONTEXT_ONLY"}
        )
        if observed["prewrite_status"] not in allowed:
            raise ManagedClaimDirectionError(
                "Managed Claim Direction replay state is not adoptable"
            )


def build_managed_claim_direction_entry(
    *,
    task_id: str,
    source_control_revision: int,
    control_session_id: str,
    control_head_event_id: str,
    control_head_event_sha256: str,
    explicit_claim_result_bundle: ManagedExplicitClaimResultBundleStored,
    explicit_claim_result_decision_bundle: ExplicitClaimResultDecisionBundle,
    contexts: Sequence[ClaimDirectionContext],
    context_artifacts: Sequence[Mapping[str, Any]],
    prewrite_inventory_bundle: ClaimDirectionPrewriteInventoryBundle,
) -> dict[str, Any]:
    """Build one timestamp-free entry from an exact accepted M4j subset."""

    from pca_research_agent.evidence.managed_explicit_claim_results import (
        validate_explicit_claim_result_researcher_decision,
        validate_managed_explicit_claim_result_bundle,
    )

    if not _TASK_ID.fullmatch(task_id) or source_control_revision < 1:
        raise ManagedClaimDirectionError("Managed Claim Direction source identity is invalid")
    _require_sha(control_head_event_sha256, "control_head_event_sha256")
    result = explicit_claim_result_bundle.bundle
    decision = explicit_claim_result_decision_bundle.decision
    validate_managed_explicit_claim_result_bundle(result)
    validate_explicit_claim_result_researcher_decision(
        decision,
        result_bundle=explicit_claim_result_bundle,
    )
    validate_claim_direction_prewrite_inventory(prewrite_inventory_bundle.inventory)
    accepted = [str(item) for item in decision["accepted_for_direction_preparation"]]
    approved_by_id = {str(item["claim_id"]): dict(item) for item in result["approved_claim_index"]}
    if (
        result["task_id"] != task_id
        or decision["task_id"] != task_id
        or decision["action"] != "ACCEPT"
        or decision["explicit_claim_result_bundle_id"] != result["explicit_claim_result_bundle_id"]
        or decision["explicit_claim_result_bundle_artifact"]
        != explicit_claim_result_bundle.artifact_index_artifact
        or decision["can_prepare_claim_direction_entry"] is not True
        or decision["can_execute_claim_direction"] is not False
        or decision["can_enter_claim_ledger"] is not False
        or not accepted
        or accepted != [item for item in approved_by_id if item in set(accepted)]
    ):
        raise ManagedClaimDirectionError(
            "Managed Claim Direction requires one exact accepted M4j result"
        )
    if (
        len(contexts) != len(accepted)
        or len(context_artifacts) != len(contexts)
        or len(prewrite_inventory_bundle.inventory["inventory_items"]) != len(contexts)
    ):
        raise ManagedClaimDirectionError("Managed Claim Direction context count drifted")
    normalized_contexts = [
        ClaimDirectionContext.from_dict(context.to_dict()) for context in contexts
    ]
    frozen_inventory_items = prewrite_inventory_bundle.inventory["inventory_items"]
    if any(
        frozen["claim_ordinal"] != ordinal
        or frozen["claim_id"] != context.claim_id
        or frozen["inner_direction_workflow_id"] != context.workflow_id
        or frozen["expected_context_sha256"] != _sha(context.to_dict())
        for ordinal, (frozen, context) in enumerate(
            zip(frozen_inventory_items, normalized_contexts, strict=True),
            start=1,
        )
    ):
        raise ManagedClaimDirectionError(
            "Managed Claim Direction frozen inventory differs from contexts"
        )
    workflow_ids = [context.workflow_id for context in normalized_contexts]
    if len(workflow_ids) != len(set(workflow_ids)):
        raise ManagedClaimDirectionError("Managed Claim Direction workflow IDs are not unique")
    record_payloads = [context.to_dict()["records"] for context in normalized_contexts]
    if not record_payloads or any(items != record_payloads[0] for items in record_payloads[1:]):
        raise ManagedClaimDirectionError(
            "Managed Claim Direction contexts do not share one record order"
        )
    records_with_text = normalized_contexts[0].records
    contract = managed_claim_direction_contract()
    if (
        len(normalized_contexts) > contract["max_claims"]
        or len(records_with_text) > contract["max_records"]
        or len(normalized_contexts) * len(records_with_text) > contract["max_pairs"]
    ):
        raise ManagedClaimDirectionError(
            "Managed Claim Direction entry exceeds contract cardinality"
        )

    claims: list[dict[str, Any]] = []
    for claim_ordinal, (claim_id, context, context_artifact) in enumerate(
        zip(accepted, normalized_contexts, context_artifacts, strict=True),
        start=1,
    ):
        approved = approved_by_id[claim_id]
        if (
            context.task_id != task_id
            or context.claim_id != claim_id
            or context.target_claim != approved["target_claim"]
            or context.source_claim_binding_workflow_id
            != result["inner_explicit_claim_workflow_id"]
            or context.source_claim_binding_id != result["inner_claim_binding_id"]
            or context.source_claim_binding_manifest
            != _reference_from_mapping(result["inner_manifest_artifact"])
            or approved["truth_status"] != "UNASSESSED"
            or dict(context_artifact).get("artifact_type") != "claim_direction_context"
        ):
            raise ManagedClaimDirectionError(
                "Managed Claim Direction accepted claim context drifted"
            )
        claims.append(
            {
                "claim_ordinal": claim_ordinal,
                "claim_id": claim_id,
                "target_claim": approved["target_claim"],
                "scope_statement": approved["scope_statement"],
                "source_pmids": list(approved["source_pmids"]),
                "truth_status": "UNASSESSED",
                "inner_direction_workflow_id": context.workflow_id,
                "inner_context_artifact": dict(context_artifact),
                "claim_canonical_sha256": _sha(
                    {
                        "claim_id": claim_id,
                        "target_claim": approved["target_claim"],
                        "scope_statement": approved["scope_statement"],
                        "source_pmids": list(approved["source_pmids"]),
                        "truth_status": "UNASSESSED",
                    }
                ),
            }
        )
    records = [
        {
            "record_position": record_position,
            "pmid": item.pmid,
            "title": item.title,
            "publication_types": list(item.publication_types),
            "abstract_text_sha256": item.abstract_text_sha256,
            "abstract_characters": len(item.abstract_text),
            "instruction_like_text_detected": (item.instruction_like_text_detected),
        }
        for record_position, item in enumerate(records_with_text, start=1)
    ]
    total_abstract_characters = sum(int(item["abstract_characters"]) for item in records)
    if total_abstract_characters > contract["max_total_abstract_characters"]:
        raise ManagedClaimDirectionError(
            "Managed Claim Direction abstracts exceed contract capacity"
        )
    source_artifacts: dict[str, dict[str, Any]] = {
        "explicit_claim_result_bundle": (explicit_claim_result_bundle.bundle_artifact),
        "explicit_claim_result_index": (explicit_claim_result_bundle.artifact_index_artifact),
        "explicit_claim_result_decision": (explicit_claim_result_decision_bundle.decision_artifact),
        "explicit_claim_entry": dict(result["explicit_claim_entry_artifact"]),
        "inner_explicit_claim_manifest": dict(result["inner_manifest_artifact"]),
        "inner_explicit_claim_manifest_index": dict(result["inner_manifest_index_artifact"]),
        "prewrite_inventory": prewrite_inventory_bundle.inventory_artifact,
    }
    for claim in claims:
        source_artifacts[f"inner_direction_context_{claim['claim_ordinal']:02d}"] = dict(
            claim["inner_context_artifact"]
        )
    base: dict[str, Any] = {
        "schema_version": "0.1.0",
        "task_id": task_id,
        "source_control_revision": source_control_revision,
        "control_session_id": control_session_id,
        "control_head_event_id": control_head_event_id,
        "control_head_event_sha256": control_head_event_sha256,
        "explicit_claim_result_bundle_id": result["explicit_claim_result_bundle_id"],
        "explicit_claim_result_bundle_sha256": result["bundle_sha256"],
        "explicit_claim_result_decision_id": decision["explicit_claim_result_decision_id"],
        "explicit_claim_result_decision_sha256": decision["decision_sha256"],
        "explicit_claim_result_action": "ACCEPT",
        "preparation_id": prewrite_inventory_bundle.inventory["preparation_id"],
        "prewrite_inventory_sha256": prewrite_inventory_bundle.inventory["inventory_sha256"],
        "claims": claims,
        "accepted_claim_ids": accepted,
        "inner_direction_workflow_ids": workflow_ids,
        "records": records,
        "ordered_record_sha256": _sha(records),
        "claim_count": len(claims),
        "record_count": len(records),
        "pair_count": len(claims) * len(records),
        "total_abstract_characters": total_abstract_characters,
        "max_abstract_characters": max(int(item["abstract_characters"]) for item in records),
        "instruction_like_record_count": sum(
            bool(item["instruction_like_text_detected"]) for item in records
        ),
        "batch_digest": claim_direction_batch_digest(
            approved_claims=[approved_by_id[item] for item in accepted],
            contexts=normalized_contexts,
        ),
        "pair_ordinal_base": 1,
        "pair_ordinal_order": "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR",
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "batch_proposal_prompt_version": (contract["batch_proposal_prompt_version"]),
        "batch_review_prompt_version": contract["batch_review_prompt_version"],
        "inner_proposal_prompt_version": (contract["inner_proposal_prompt_version"]),
        "inner_review_prompt_version": contract["inner_review_prompt_version"],
        "prompt_identity_mapping": {
            "actual_transmitted_proposal": (contract["batch_proposal_prompt_version"]),
            "actual_transmitted_review": contract["batch_review_prompt_version"],
            "pair_contract_proposal": contract["inner_proposal_prompt_version"],
            "pair_contract_review": contract["inner_review_prompt_version"],
            "per_claim_prompt_was_transmitted": False,
        },
        "source_artifacts": source_artifacts,
        "managed_contract": contract,
        "managed_contract_sha256": contract["contract_sha256"],
        "source_trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
        "model_output_trust_boundary": "UNTRUSTED_MODEL_OUTPUT",
        "eligibility_checks": list(MANAGED_CLAIM_DIRECTION_ELIGIBILITY_CHECKS),
        "can_request_claim_direction_model_access": True,
        "model_access_authorized": False,
        "claim_direction_executed": False,
        "can_prepare_evidence_appraisal_entry": False,
        "can_execute_evidence_appraisal": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
        "report_conclusion_authorized": False,
    }
    digest = _sha(base)
    entry = {
        **base,
        "claim_direction_entry_id": f"claim_direction_entry_{digest[:16]}",
        "claim_direction_entry_sha256": digest,
    }
    validate_managed_claim_direction_entry(entry)
    return entry


def validate_managed_claim_direction_entry(payload: Mapping[str, Any]) -> None:
    value = dict(payload)
    _validate_schema(value, "managed_claim_direction_entry.schema.json")
    base = {
        key: item
        for key, item in value.items()
        if key not in {"claim_direction_entry_id", "claim_direction_entry_sha256"}
    }
    digest = _sha(base)
    claims = value["claims"]
    records = value["records"]
    contract = managed_claim_direction_contract()
    workflow_ids = [item["inner_direction_workflow_id"] for item in claims]
    if (
        value["schema_version"] != "0.1.0"
        or not _ENTRY_ID.fullmatch(value["claim_direction_entry_id"])
        or value["claim_direction_entry_id"] != f"claim_direction_entry_{digest[:16]}"
        or value["claim_direction_entry_sha256"] != digest
        or value["managed_contract"] != contract
        or value["managed_contract_sha256"] != contract["contract_sha256"]
        or value["eligibility_checks"] != list(MANAGED_CLAIM_DIRECTION_ELIGIBILITY_CHECKS)
        or value["claim_count"] != len(claims)
        or value["record_count"] != len(records)
        or value["pair_count"] != len(claims) * len(records)
        or value["pair_count"] > contract["max_pairs"]
        or value["accepted_claim_ids"] != [item["claim_id"] for item in claims]
        or value["inner_direction_workflow_ids"] != workflow_ids
        or len(workflow_ids) != len(set(workflow_ids))
        or value["ordered_record_sha256"] != _sha(records)
        or value["batch_digest"]
        != _batch_digest_from_entry_fields(
            claims=claims,
            records=records,
        )
        or [item["claim_ordinal"] for item in claims] != list(range(1, len(claims) + 1))
        or [item["record_position"] for item in records] != list(range(1, len(records) + 1))
        or value["pair_ordinal_base"] != 1
        or value["pair_ordinal_order"] != "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR"
        or value["batch_conditioning_not_equivalent_to_per_claim"] is not True
        or value["prompt_identity_mapping"]["per_claim_prompt_was_transmitted"] is not False
    ):
        raise ManagedClaimDirectionError(
            "Managed Claim Direction entry identity or cardinality drifted"
        )
    if any(
        value[key] is not expected
        for key, expected in {
            "can_request_claim_direction_model_access": True,
            "model_access_authorized": False,
            "claim_direction_executed": False,
            "can_prepare_evidence_appraisal_entry": False,
            "can_execute_evidence_appraisal": False,
            "can_enter_claim_ledger": False,
            "truth_assessed": False,
            "causal_conclusion_authorized": False,
            "clinical_recommendation_authorized": False,
            "report_conclusion_authorized": False,
        }.items()
    ):
        raise ManagedClaimDirectionError("Managed Claim Direction entry permissions drifted")


class ManagedClaimDirectionEntryStore:
    """Persist immutable M4k entries and deep-verify source Artifacts."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist(
        self,
        entry: Mapping[str, Any],
    ) -> ManagedClaimDirectionEntryBundle:
        value = dict(entry)
        validate_managed_claim_direction_entry(value)
        self._verify_sources(value)
        task_id = str(value["task_id"])
        entry_id = str(value["claim_direction_entry_id"])
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=ManagedClaimDirectionError,
            invalid_directory_message="Managed Claim Direction entry Store is unsafe",
            create=True,
        )
        with FileLock(
            collection / ".store.lock",
            error_type=ManagedClaimDirectionError,
            invalid_lock_message="Managed Claim Direction entry lock is unsafe",
        ):
            target = collection / entry_id
            if target.exists():
                existing = self._load_unlocked(task_id=task_id, entry_id=entry_id)
                if existing.entry != value:
                    raise ManagedClaimDirectionError(
                        "Managed Claim Direction entry identity collided"
                    )
                return existing
            content = _canonical(value)
            _reject_sensitive(content)
            index = self._index(value, content)
            index_content = _canonical(index)
            _reject_sensitive(index_content)
            staging = Path(
                tempfile.mkdtemp(
                    prefix=".pending-claim-direction-entry-",
                    dir=collection,
                )
            )
            staging.chmod(0o700)
            try:
                write_private(staging / _ENTRY_FILE, content)
                write_private(staging / _INDEX_FILE, index_content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(collection)
            except BaseException:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
            return self._load_unlocked(task_id=task_id, entry_id=entry_id)

    def load(
        self,
        *,
        task_id: str,
        entry_id: str,
    ) -> ManagedClaimDirectionEntryBundle:
        if not _TASK_ID.fullmatch(task_id) or not _ENTRY_ID.fullmatch(entry_id):
            raise ManagedClaimDirectionError("Managed Claim Direction entry path is invalid")
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=ManagedClaimDirectionError,
            invalid_directory_message="Managed Claim Direction entry Store is unsafe",
            create=False,
        )
        with FileLock(
            collection / ".store.lock",
            error_type=ManagedClaimDirectionError,
            invalid_lock_message="Managed Claim Direction entry lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(task_id=task_id, entry_id=entry_id)

    def _load_unlocked(
        self,
        *,
        task_id: str,
        entry_id: str,
    ) -> ManagedClaimDirectionEntryBundle:
        target = self._collection(task_id) / entry_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=ManagedClaimDirectionError,
            invalid_directory_message="Managed Claim Direction entry is unsafe",
            create=False,
        )
        if {item.name for item in target.iterdir()} != {_ENTRY_FILE, _INDEX_FILE}:
            raise ManagedClaimDirectionError("Managed Claim Direction entry files drifted")
        entry, content = _read(target / _ENTRY_FILE)
        index, index_content = _read(target / _INDEX_FILE)
        validate_managed_claim_direction_entry(entry)
        if entry["task_id"] != task_id or entry["claim_direction_entry_id"] != entry_id:
            raise ManagedClaimDirectionError("Managed Claim Direction entry path identity drifted")
        self._verify_sources(entry)
        if index != self._index(entry, content):
            raise ManagedClaimDirectionError("Managed Claim Direction entry index drifted")
        return ManagedClaimDirectionEntryBundle(
            entry=entry,
            entry_artifact=artifact_reference(
                artifact_type="managed_claim_direction_entry",
                relative_path=(
                    Path(task_id) / "claim_direction" / "entries" / entry_id / _ENTRY_FILE
                ).as_posix(),
                content=content,
            ),
            artifact_index=index,
            artifact_index_artifact=artifact_reference(
                artifact_type="managed_claim_direction_entry_artifact_index",
                relative_path=(
                    Path(task_id) / "claim_direction" / "entries" / entry_id / _INDEX_FILE
                ).as_posix(),
                content=index_content,
            ),
        )

    def _collection(self, task_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id):
            raise ManagedClaimDirectionError("Managed Claim Direction task_id is invalid")
        return self._root / task_id / "claim_direction" / "entries"

    def _verify_sources(self, entry: Mapping[str, Any]) -> None:
        for reference in dict(entry["source_artifacts"]).values():
            _verify_reference(self._root, reference)

    def _index(self, entry: Mapping[str, Any], content: bytes) -> dict[str, Any]:
        entry_reference = artifact_reference(
            artifact_type="managed_claim_direction_entry",
            relative_path=(
                Path(str(entry["task_id"]))
                / "claim_direction"
                / "entries"
                / str(entry["claim_direction_entry_id"])
                / _ENTRY_FILE
            ).as_posix(),
            content=content,
        )
        return {
            "schema_version": "0.1.0",
            "task_id": entry["task_id"],
            "claim_direction_entry_id": entry["claim_direction_entry_id"],
            "explicit_claim_result_decision_id": entry["explicit_claim_result_decision_id"],
            "claim_count": entry["claim_count"],
            "record_count": entry["record_count"],
            "pair_count": entry["pair_count"],
            "batch_digest": entry["batch_digest"],
            "inner_direction_workflow_ids": entry["inner_direction_workflow_ids"],
            "entry_artifact": entry_reference,
            "source_artifacts": entry["source_artifacts"],
            "credential_scan": "PASS",
        }


def _reference_from_mapping(payload: Mapping[str, Any]):
    from pca_research_agent.evidence.models import EvidenceArtifactReference

    return EvidenceArtifactReference(
        artifact_type=str(payload["artifact_type"]),
        relative_path=str(payload["relative_path"]),
        sha256=str(payload["sha256"]),
        byte_size=int(payload["byte_size"]),
        media_type=str(payload["media_type"]),
    )


def _verify_reference(root: Path, reference: Mapping[str, Any]) -> None:
    required = {"artifact_type", "relative_path", "sha256", "byte_size", "media_type"}
    if set(reference) != required or reference.get("media_type") != "application/json":
        raise ManagedClaimDirectionError("Managed Claim Direction source reference is invalid")
    relative = Path(str(reference["relative_path"]))
    if relative.is_absolute() or any(part == ".." for part in relative.parts):
        raise ManagedClaimDirectionError("Managed Claim Direction source path is unsafe")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.is_symlink():
        raise ManagedClaimDirectionError("Managed Claim Direction source is unavailable")
    content = path.read_bytes()
    if (
        len(content) != reference["byte_size"]
        or hashlib.sha256(content).hexdigest() != reference["sha256"]
    ):
        raise ManagedClaimDirectionError("Managed Claim Direction source integrity failed")


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ManagedClaimDirectionError(
            "Managed Claim Direction failed schema validation"
        ) from error


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    content = path.read_bytes()
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManagedClaimDirectionError("Managed Claim Direction JSON is invalid") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ManagedClaimDirectionError("Managed Claim Direction JSON is not canonical")
    return payload, content


def _canonical(payload: Mapping[str, Any] | Sequence[Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ManagedClaimDirectionError,
        error_message="Managed Claim Direction JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _require_sha(value: str, field: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ManagedClaimDirectionError(f"{field} is invalid")


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ManagedClaimDirectionError,
        invalid_json_message="Managed Claim Direction JSON is invalid",
        sensitive_field_message="Managed Claim Direction contains a credential",
        nesting_message="Managed Claim Direction nesting is unsafe",
    )
