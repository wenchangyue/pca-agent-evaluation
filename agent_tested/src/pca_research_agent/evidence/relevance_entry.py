"""Typed, timestamp-free entry contract for coordinator-managed relevance screening."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.provenance import (
    capability_descriptor_sha256,
    capability_descriptor_snapshot,
)
from pca_research_agent.evidence.relevance_models import RelevanceAbstractSnapshot
from pca_research_agent.evidence.relevance_runtime_registry import (
    RelevanceRuntimeRegistry,
)

SOURCE_ARTIFACT_KEYS = (
    "control_session",
    "evidence_entry_index",
    "network_decision",
    "network_release",
    "network_attempt_context",
    "network_terminal",
    "search_manifest",
    "query_semantic_report",
    "citation_manifest",
    "research_question_graph",
    "relevance_abstract_snapshot",
)

ELIGIBILITY_CHECKS = (
    "CURRENT_CONTROL_HEAD_VERIFIED",
    "EVIDENCE_ENTRY_APPROVED",
    "NETWORK_DECISION_AND_RELEASE_VERIFIED",
    "NETWORK_ATTEMPT_TERMINAL_VERIFIED",
    "SEARCH_COMPLETE",
    "PROSPECTIVE_QUERY_SEMANTIC_PASS",
    "CITATION_VERIFIED",
    "FROZEN_QUESTION_NODE_MATCH",
    "RELEVANCE_CAPABILITY_AND_REGISTRY_MATCH",
    "ABSTRACT_BATCH_WITHIN_POLICY",
)


class RelevanceEntryError(ValueError):
    """Raised when a managed Relevance entry cannot be identified safely."""


@dataclass(frozen=True, slots=True)
class RelevanceEntryRecordDescriptor:
    pmid: str
    availability: str
    title_sha256: str
    abstract_sha256: str
    publication_types: tuple[str, ...]
    abstract_characters: int
    instruction_like_text_detected: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["publication_types"] = list(self.publication_types)
        return payload


@dataclass(frozen=True, slots=True)
class RelevanceScreeningEntry:
    schema_version: str
    relevance_entry_id: str
    relevance_entry_sha256: str
    task_id: str
    source_control_revision: int
    control_session_id: str
    control_head_event_id: str
    control_head_event_sha256: str
    evidence_entry_bundle_id: str
    network_decision_id: str
    network_release_id: str
    network_attempt_id: str
    network_terminal_id: str
    research_question_graph_id: str
    research_question_node_id: str
    research_question_node_sha256: str
    research_question: str
    research_question_sha256: str
    relevance_workflow_id: str
    source_artifacts: dict[str, dict[str, Any]]
    records: tuple[RelevanceEntryRecordDescriptor, ...]
    ordered_record_sha256: str
    record_count: int
    present_abstract_count: int
    missing_abstract_count: int
    instruction_like_record_count: int
    total_abstract_characters: int
    max_abstract_characters: int
    capability_descriptor_snapshot: dict[str, Any]
    capability_descriptor_sha256: str
    relevance_runtime_registration: dict[str, Any]
    relevance_runtime_registry_sha256: str
    proposal_prompt_version: str
    blind_review_prompt_version: str
    review_mapper_name: str
    review_mapper_version: str
    review_mapper_truth_table_sha256: str
    trust_boundary: str
    eligibility_checks: tuple[str, ...]
    can_request_relevance_model_access: bool
    model_access_authorized: bool
    screening_executed: bool
    can_enter_claim_direction: bool
    can_enter_claim_ledger: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["records"] = [item.to_dict() for item in self.records]
        payload["eligibility_checks"] = list(self.eligibility_checks)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RelevanceScreeningEntry:
        expected = set(cls.__dataclass_fields__)
        if set(payload) != expected:
            raise RelevanceEntryError("Relevance entry fields do not match the contract")
        try:
            entry = cls(
                schema_version=str(payload["schema_version"]),
                relevance_entry_id=str(payload["relevance_entry_id"]),
                relevance_entry_sha256=str(payload["relevance_entry_sha256"]),
                task_id=str(payload["task_id"]),
                source_control_revision=int(payload["source_control_revision"]),
                control_session_id=str(payload["control_session_id"]),
                control_head_event_id=str(payload["control_head_event_id"]),
                control_head_event_sha256=str(payload["control_head_event_sha256"]),
                evidence_entry_bundle_id=str(payload["evidence_entry_bundle_id"]),
                network_decision_id=str(payload["network_decision_id"]),
                network_release_id=str(payload["network_release_id"]),
                network_attempt_id=str(payload["network_attempt_id"]),
                network_terminal_id=str(payload["network_terminal_id"]),
                research_question_graph_id=str(payload["research_question_graph_id"]),
                research_question_node_id=str(payload["research_question_node_id"]),
                research_question_node_sha256=str(
                    payload["research_question_node_sha256"]
                ),
                research_question=str(payload["research_question"]),
                research_question_sha256=str(payload["research_question_sha256"]),
                relevance_workflow_id=str(payload["relevance_workflow_id"]),
                source_artifacts={
                    str(key): dict(value)
                    for key, value in dict(payload["source_artifacts"]).items()
                },
                records=tuple(
                    RelevanceEntryRecordDescriptor(
                        pmid=str(item["pmid"]),
                        availability=str(item["availability"]),
                        title_sha256=str(item["title_sha256"]),
                        abstract_sha256=str(item["abstract_sha256"]),
                        publication_types=tuple(
                            str(value) for value in item["publication_types"]
                        ),
                        abstract_characters=int(item["abstract_characters"]),
                        instruction_like_text_detected=_bool(
                            item["instruction_like_text_detected"]
                        ),
                    )
                    for item in payload["records"]
                ),
                ordered_record_sha256=str(payload["ordered_record_sha256"]),
                record_count=int(payload["record_count"]),
                present_abstract_count=int(payload["present_abstract_count"]),
                missing_abstract_count=int(payload["missing_abstract_count"]),
                instruction_like_record_count=int(
                    payload["instruction_like_record_count"]
                ),
                total_abstract_characters=int(payload["total_abstract_characters"]),
                max_abstract_characters=int(payload["max_abstract_characters"]),
                capability_descriptor_snapshot=dict(
                    payload["capability_descriptor_snapshot"]
                ),
                capability_descriptor_sha256=str(
                    payload["capability_descriptor_sha256"]
                ),
                relevance_runtime_registration=dict(
                    payload["relevance_runtime_registration"]
                ),
                relevance_runtime_registry_sha256=str(
                    payload["relevance_runtime_registry_sha256"]
                ),
                proposal_prompt_version=str(payload["proposal_prompt_version"]),
                blind_review_prompt_version=str(
                    payload["blind_review_prompt_version"]
                ),
                review_mapper_name=str(payload["review_mapper_name"]),
                review_mapper_version=str(payload["review_mapper_version"]),
                review_mapper_truth_table_sha256=str(
                    payload["review_mapper_truth_table_sha256"]
                ),
                trust_boundary=str(payload["trust_boundary"]),
                eligibility_checks=tuple(
                    str(value) for value in payload["eligibility_checks"]
                ),
                can_request_relevance_model_access=_bool(
                    payload["can_request_relevance_model_access"]
                ),
                model_access_authorized=_bool(payload["model_access_authorized"]),
                screening_executed=_bool(payload["screening_executed"]),
                can_enter_claim_direction=_bool(payload["can_enter_claim_direction"]),
                can_enter_claim_ledger=_bool(payload["can_enter_claim_ledger"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RelevanceEntryError("Relevance entry payload is invalid") from error
        validate_relevance_entry(entry)
        return entry


def build_relevance_screening_entry(
    *,
    task_id: str,
    source_control_revision: int,
    control_session_id: str,
    control_head_event_id: str,
    control_head_event_sha256: str,
    evidence_entry_bundle_id: str,
    network_decision_id: str,
    network_release_id: str,
    network_attempt_id: str,
    network_terminal_id: str,
    research_question_node_sha256: str,
    source_artifacts: Mapping[str, Mapping[str, Any]],
    snapshot: RelevanceAbstractSnapshot,
    capability_registry: CapabilityRegistry | None = None,
    runtime_registry: RelevanceRuntimeRegistry | None = None,
) -> RelevanceScreeningEntry:
    capabilities = capability_registry or CapabilityRegistry()
    runtimes = runtime_registry or RelevanceRuntimeRegistry(capabilities)
    registration = runtimes.registration
    descriptor_matches = tuple(
        item
        for item in capabilities.capabilities()
        if item.capability_id == registration.capability_id
        and item.version == registration.capability_version
    )
    if len(descriptor_matches) != 1:
        raise RelevanceEntryError("Relevance Capability descriptor is not unique")
    descriptor = descriptor_matches[0]
    if snapshot.schema_version != "2.0.0":
        raise RelevanceEntryError("Managed Relevance entry requires snapshot v2")
    if snapshot.task_id != task_id:
        raise RelevanceEntryError("Relevance snapshot belongs to another task")
    if not snapshot.records or len(snapshot.records) > registration.max_records:
        raise RelevanceEntryError("Relevance record count is outside policy")
    artifacts = {str(key): dict(value) for key, value in source_artifacts.items()}
    if tuple(sorted(artifacts)) != tuple(sorted(SOURCE_ARTIFACT_KEYS)):
        raise RelevanceEntryError("Relevance entry source Artifact set is incomplete")
    if (
        snapshot.query_semantic_validation_artifact
        != artifacts["query_semantic_report"]
    ):
        raise RelevanceEntryError("Snapshot query-semantic Artifact drifted")
    snapshot_content = json.dumps(
        snapshot.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    snapshot_artifact = artifacts["relevance_abstract_snapshot"]
    if (
        snapshot_artifact.get("sha256")
        != hashlib.sha256(snapshot_content).hexdigest()
        or snapshot_artifact.get("byte_size") != len(snapshot_content)
        or snapshot_artifact.get("artifact_type") != "abstract_snapshot"
    ):
        raise RelevanceEntryError("Relevance abstract snapshot Artifact drifted")
    descriptors = tuple(
        RelevanceEntryRecordDescriptor(
            pmid=record.pmid,
            availability=record.availability.value,
            title_sha256=hashlib.sha256(record.title.encode("utf-8")).hexdigest(),
            abstract_sha256=record.abstract_text_sha256,
            publication_types=record.publication_types,
            abstract_characters=len(record.abstract_text),
            instruction_like_text_detected=record.instruction_like_text_detected,
        )
        for record in snapshot.records
    )
    total_characters = sum(item.abstract_characters for item in descriptors)
    max_characters = max(item.abstract_characters for item in descriptors)
    if (
        max_characters > registration.max_abstract_characters_per_record
        or total_characters > registration.max_total_abstract_characters
    ):
        raise RelevanceEntryError("Relevance abstract characters exceed policy")
    registration_payload = _json_value(asdict(registration))
    if not isinstance(registration_payload, dict):
        raise RelevanceEntryError("Relevance Runtime registration is invalid")
    descriptor_payload = capability_descriptor_snapshot(descriptor)
    ordered_hash = _sha256([item.to_dict() for item in descriptors])
    base: dict[str, Any] = {
        "schema_version": "0.1.0",
        "task_id": task_id,
        "source_control_revision": source_control_revision,
        "control_session_id": control_session_id,
        "control_head_event_id": control_head_event_id,
        "control_head_event_sha256": control_head_event_sha256,
        "evidence_entry_bundle_id": evidence_entry_bundle_id,
        "network_decision_id": network_decision_id,
        "network_release_id": network_release_id,
        "network_attempt_id": network_attempt_id,
        "network_terminal_id": network_terminal_id,
        "research_question_graph_id": snapshot.research_question_graph_id,
        "research_question_node_id": snapshot.research_question_node_id,
        "research_question_node_sha256": research_question_node_sha256,
        "research_question": snapshot.research_question,
        "research_question_sha256": hashlib.sha256(
            snapshot.research_question.encode("utf-8")
        ).hexdigest(),
        "relevance_workflow_id": snapshot.workflow_id,
        "source_artifacts": artifacts,
        "records": [item.to_dict() for item in descriptors],
        "ordered_record_sha256": ordered_hash,
        "record_count": len(descriptors),
        "present_abstract_count": sum(
            item.availability == "PRESENT" for item in descriptors
        ),
        "missing_abstract_count": sum(
            item.availability == "MISSING" for item in descriptors
        ),
        "instruction_like_record_count": sum(
            item.instruction_like_text_detected for item in descriptors
        ),
        "total_abstract_characters": total_characters,
        "max_abstract_characters": max_characters,
        "capability_descriptor_snapshot": descriptor_payload,
        "capability_descriptor_sha256": capability_descriptor_sha256(descriptor),
        "relevance_runtime_registration": registration_payload,
        "relevance_runtime_registry_sha256": runtimes.registry_sha256,
        "proposal_prompt_version": registration.proposal_prompt_version,
        "blind_review_prompt_version": registration.blind_review_prompt_version,
        "review_mapper_name": registration.review_mapper_name,
        "review_mapper_version": registration.review_mapper_version,
        "review_mapper_truth_table_sha256": (
            registration.review_mapper_truth_table_sha256
        ),
        "trust_boundary": registration.trust_boundary,
        "eligibility_checks": list(ELIGIBILITY_CHECKS),
        "can_request_relevance_model_access": True,
        "model_access_authorized": False,
        "screening_executed": False,
        "can_enter_claim_direction": False,
        "can_enter_claim_ledger": False,
    }
    digest = _sha256(base)
    payload = {
        **base,
        "relevance_entry_id": f"relevance_entry_{digest[:16]}",
        "relevance_entry_sha256": digest,
    }
    return RelevanceScreeningEntry.from_dict(payload)


def validate_relevance_entry(entry: RelevanceScreeningEntry) -> None:
    payload = entry.to_dict()
    if entry.schema_version != "0.1.0":
        raise RelevanceEntryError("Unsupported Relevance entry schema")
    base = {
        key: value
        for key, value in payload.items()
        if key not in {"relevance_entry_id", "relevance_entry_sha256"}
    }
    digest = _sha256(base)
    if (
        entry.relevance_entry_sha256 != digest
        or entry.relevance_entry_id != f"relevance_entry_{digest[:16]}"
    ):
        raise RelevanceEntryError("Relevance entry identity drifted")
    if set(entry.source_artifacts) != set(SOURCE_ARTIFACT_KEYS):
        raise RelevanceEntryError("Relevance entry source Artifact set drifted")
    if entry.record_count != len(entry.records) or entry.record_count < 1:
        raise RelevanceEntryError("Relevance entry record count drifted")
    if len({item.pmid for item in entry.records}) != entry.record_count:
        raise RelevanceEntryError("Relevance entry contains duplicate PMIDs")
    if entry.ordered_record_sha256 != _sha256(
        [item.to_dict() for item in entry.records]
    ):
        raise RelevanceEntryError("Relevance entry ordered record hash drifted")
    if entry.present_abstract_count + entry.missing_abstract_count != entry.record_count:
        raise RelevanceEntryError("Relevance entry abstract counts drifted")
    if entry.total_abstract_characters != sum(
        item.abstract_characters for item in entry.records
    ) or entry.max_abstract_characters != max(
        item.abstract_characters for item in entry.records
    ):
        raise RelevanceEntryError("Relevance entry character counts drifted")
    if entry.instruction_like_record_count != sum(
        item.instruction_like_text_detected for item in entry.records
    ):
        raise RelevanceEntryError("Relevance entry instruction count drifted")
    if entry.eligibility_checks != ELIGIBILITY_CHECKS:
        raise RelevanceEntryError("Relevance entry eligibility checks drifted")
    if (
        not entry.can_request_relevance_model_access
        or entry.model_access_authorized
        or entry.screening_executed
        or entry.can_enter_claim_direction
        or entry.can_enter_claim_ledger
        or entry.trust_boundary != "UNTRUSTED_EXTERNAL_DATA"
    ):
        raise RelevanceEntryError("Relevance entry permissions are invalid")
    for reference in entry.source_artifacts.values():
        _validate_artifact_reference(reference)


def _validate_artifact_reference(reference: Mapping[str, Any]) -> None:
    if set(reference) != {
        "artifact_type",
        "relative_path",
        "sha256",
        "byte_size",
        "media_type",
    }:
        raise RelevanceEntryError("Relevance source Artifact fields are invalid")
    if (
        not isinstance(reference["artifact_type"], str)
        or not reference["artifact_type"]
        or not isinstance(reference["relative_path"], str)
        or not reference["relative_path"]
        or not isinstance(reference["sha256"], str)
        or len(reference["sha256"]) != 64
        or not isinstance(reference["byte_size"], int)
        or isinstance(reference["byte_size"], bool)
        or reference["byte_size"] < 1
        or reference["media_type"] != "application/json"
    ):
        raise RelevanceEntryError("Relevance source Artifact reference is invalid")


def _bool(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("Expected a boolean")
    return value


def _json_value(value: Any) -> Any:
    if hasattr(value, "value"):
        return _json_value(value.value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _sha256(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
