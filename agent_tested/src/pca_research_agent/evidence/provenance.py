"""Approved-question and exact-Capability provenance for new Evidence runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Any

from pca_research_agent.capabilities.models import CapabilityDescriptor
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundle,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.evidence.models import (
    EvidenceArtifactReference,
    EvidenceExecutionProvenance,
    QuestionBoundPubMedSearchRequest,
)

PUBMED_SEARCH_CAPABILITY = ("pca.evidence.pubmed_search", "0.2.0")
PUBMED_CITATION_CAPABILITY = (
    "pca.evidence.pubmed_citation_verification",
    "0.1.0",
)


def question_node_authorizes_evidence_lane(
    node: Mapping[str, Any],
    *,
    capability_id: str,
    capability_version: str,
    capability_class: str,
) -> bool:
    """Return whether one frozen question node authorizes an Evidence lane.

    PubMed Search is intentionally coupled to Citation Verification so a
    coordinator cannot authorize an identity-unchecked search terminal.
    """

    requested_classes = node.get("candidate_capability_classes")
    if (
        not isinstance(requested_classes, Sequence)
        or isinstance(requested_classes, (str, bytes))
        or any(not isinstance(item, str) or not item.strip() for item in requested_classes)
    ):
        return False
    required_classes = {capability_class}
    if (capability_id, capability_version) == PUBMED_SEARCH_CAPABILITY:
        required_classes.add("citation_verification")
    return required_classes.issubset(set(requested_classes))


class EvidenceProvenanceError(RuntimeError):
    """Raised when an Evidence execution cannot prove its source identity."""


def pubmed_search_execution_request(
    *,
    task_id: str,
    request: QuestionBoundPubMedSearchRequest,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "operation": "pubmed_evidence_search",
        "task_id": task_id,
        "source_decomposition_bundle_id": request.source_decomposition_bundle_id,
        "research_question_graph_id": request.research_question_graph_id,
        "research_question_node_id": request.research_question_node_id,
        "capability_id": PUBMED_SEARCH_CAPABILITY[0],
        "capability_version": PUBMED_SEARCH_CAPABILITY[1],
        "query": request.query,
        "retmax": request.retmax,
        "sort": request.sort,
    }


def pubmed_citation_execution_request(
    *,
    task_id: str,
    evidence_manifest_id: str,
    pmids: Sequence[str],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "operation": "pubmed_citation_verification",
        "task_id": task_id,
        "evidence_manifest_id": evidence_manifest_id,
        "capability_id": PUBMED_CITATION_CAPABILITY[0],
        "capability_version": PUBMED_CITATION_CAPABILITY[1],
        "pmids": list(pmids),
    }


def compile_evidence_execution_provenance(
    *,
    runs_root: Path,
    task_id: str,
    source_decomposition_bundle_id: str,
    research_question_graph_id: str,
    research_question_node_id: str,
    capability_id: str,
    capability_version: str,
    execution_request: Mapping[str, Any],
    upstream_manifest_artifact: EvidenceArtifactReference | None = None,
    capability_registry: CapabilityRegistry | None = None,
    coordinator_binding: Mapping[str, Any] | None = None,
) -> EvidenceExecutionProvenance:
    registry = capability_registry or CapabilityRegistry()
    try:
        from pca_research_agent.coordinator.scoped_literature_source import (
            load_evidence_question_source,
        )

        bundle = load_evidence_question_source(runs_root=runs_root, task_id=task_id,
                                               source_id=source_decomposition_bundle_id)
    except TaskDecompositionBundleStoreError as error:
        raise EvidenceProvenanceError(
            "Approved decomposition bundle failed deep verification"
        ) from error
    node = _verified_question_node(
        bundle,
        graph_id=research_question_graph_id,
        node_id=research_question_node_id,
    )
    descriptor = _exact_descriptor(
        registry,
        capability_id=capability_id,
        capability_version=capability_version,
    )
    if not question_node_authorizes_evidence_lane(
        node,
        capability_id=capability_id,
        capability_version=capability_version,
        capability_class=descriptor.capability_class,
    ):
        raise EvidenceProvenanceError(
            "Approved question node does not authorize the complete Search/Citation lane"
        )
    graph_binding = _object(
        bundle.manifest.get("research_question_graph"),
        "research question graph binding",
    )
    review_binding = _object(
        bundle.manifest.get("scientific_review"),
        "scientific review binding",
    )
    coordinator = _coordinator_binding(coordinator_binding)
    return EvidenceExecutionProvenance(
        schema_version="2.0.0" if coordinator is not None else "1.0.0",
        source_decomposition_bundle_id=bundle.decomposition_bundle_id,
        source_decomposition_bundle_artifact=_artifact_reference(bundle.artifact_index_artifact),
        research_question_graph_id=str(bundle.question_graph["graph_id"]),
        research_question_graph_artifact=_artifact_reference(
            _object(graph_binding.get("artifact"), "question graph Artifact")
        ),
        research_question_node_id=str(node["node_id"]),
        research_question_node_sha256=_sha256(_canonical_json_bytes(node)),
        scientific_review_id=str(bundle.scientific_review["review_id"]),
        scientific_review_artifact=_artifact_reference(
            _object(review_binding.get("artifact"), "scientific review Artifact")
        ),
        capability_id=descriptor.capability_id,
        capability_version=descriptor.version,
        capability_descriptor_snapshot=capability_descriptor_snapshot(descriptor),
        capability_descriptor_sha256=capability_descriptor_sha256(descriptor),
        execution_request_sha256=evidence_execution_request_sha256(
            execution_request
        ),
        upstream_manifest_artifact=upstream_manifest_artifact,
        **(coordinator or {}),
    )


def verify_evidence_execution_provenance(
    provenance: EvidenceExecutionProvenance,
    *,
    runs_root: Path,
    task_id: str,
    capability_id: str,
    capability_version: str,
    execution_request: Mapping[str, Any],
    upstream_manifest_artifact: EvidenceArtifactReference | None,
) -> tuple[str, ...]:
    try:
        from pca_research_agent.coordinator.scoped_literature_source import (
            load_evidence_question_source,
        )

        bundle = load_evidence_question_source(runs_root=runs_root, task_id=task_id,
                                               source_id=provenance.source_decomposition_bundle_id)
    except TaskDecompositionBundleStoreError as error:
        raise EvidenceProvenanceError(
            "Evidence provenance decomposition source failed deep verification"
        ) from error
    node = _verified_question_node(
        bundle,
        graph_id=provenance.research_question_graph_id,
        node_id=provenance.research_question_node_id,
    )
    graph_binding = _object(
        bundle.manifest.get("research_question_graph"),
        "research question graph binding",
    )
    review_binding = _object(
        bundle.manifest.get("scientific_review"),
        "scientific review binding",
    )
    expected_bundle_artifact = _artifact_reference(bundle.artifact_index_artifact)
    expected_graph_artifact = _artifact_reference(
        _object(graph_binding.get("artifact"), "question graph Artifact")
    )
    expected_review_artifact = _artifact_reference(
        _object(review_binding.get("artifact"), "scientific review Artifact")
    )
    if (
        provenance.schema_version not in {"1.0.0", "2.0.0"}
        or provenance.source_decomposition_bundle_artifact != expected_bundle_artifact
        or provenance.research_question_graph_artifact != expected_graph_artifact
        or provenance.research_question_node_sha256 != _sha256(_canonical_json_bytes(node))
        or provenance.scientific_review_id != str(bundle.scientific_review["review_id"])
        or provenance.scientific_review_artifact != expected_review_artifact
    ):
        raise EvidenceProvenanceError(
            "Evidence provenance does not match the approved question source"
        )
    descriptor_snapshot = provenance.capability_descriptor_snapshot
    if (
        provenance.capability_id != capability_id
        or provenance.capability_version != capability_version
        or descriptor_snapshot.get("capability_id") != capability_id
        or descriptor_snapshot.get("version") != capability_version
        or provenance.capability_descriptor_sha256
        != _sha256(_canonical_json_bytes(descriptor_snapshot))
        or descriptor_snapshot.get("capability_class")
        not in set(node["candidate_capability_classes"])
    ):
        raise EvidenceProvenanceError(
            "Evidence provenance Capability snapshot is internally inconsistent"
        )
    if not question_node_authorizes_evidence_lane(
        node,
        capability_id=capability_id,
        capability_version=capability_version,
        capability_class=str(descriptor_snapshot["capability_class"]),
    ):
        raise EvidenceProvenanceError(
            "Evidence provenance question does not authorize the complete lane"
        )
    if provenance.execution_request_sha256 != evidence_execution_request_sha256(
        execution_request
    ):
        raise EvidenceProvenanceError("Evidence provenance execution request hash does not match")
    if provenance.upstream_manifest_artifact != upstream_manifest_artifact:
        raise EvidenceProvenanceError("Evidence provenance upstream Artifact does not match")
    checks = [
        ("SCOPED_LITERATURE_SOURCE_VERIFIED" if bundle.source_type == "SCOPED_LITERATURE_RECEIPT"
         else "APPROVED_QUESTION_SOURCE_VERIFIED"),
        "CAPABILITY_DESCRIPTOR_SNAPSHOT_VERIFIED",
        "EXECUTION_REQUEST_VERIFIED",
        "UPSTREAM_ARTIFACT_BINDING_VERIFIED",
    ]
    if provenance.schema_version == "2.0.0":
        _verify_coordinator_binding(provenance, runs_root=runs_root, task_id=task_id)
        checks.append("COORDINATOR_ATTEMPT_BINDING_VERIFIED")
    return tuple(checks)


def evidence_execution_request_sha256(
    execution_request: Mapping[str, Any],
) -> str:
    """Return the established provenance hash without changing legacy bytes."""

    return _sha256(_canonical_json_bytes(dict(execution_request)))


def _coordinator_binding(
    value: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    expected = {
        "control_session_id",
        "source_control_action_intent_event_id",
        "source_control_action_key_sha256",
        "evidence_entry_bundle_id",
        "evidence_network_decision_id",
        "evidence_execution_release_sha256",
        "evidence_network_attempt_id",
        "operation_kind",
        "generation",
        "attempt_context_artifact",
    }
    if set(value) != expected:
        raise EvidenceProvenanceError("Coordinator Evidence binding fields are invalid")
    artifact_value = value["attempt_context_artifact"]
    artifact = (
        artifact_value
        if isinstance(artifact_value, EvidenceArtifactReference)
        else _artifact_reference(_object(artifact_value, "attempt context Artifact"))
    )
    generation = value["generation"]
    if isinstance(generation, bool) or not isinstance(generation, int) or generation < 1:
        raise EvidenceProvenanceError("Coordinator Evidence generation must be positive")
    operation = str(value["operation_kind"])
    if operation not in {"SEARCH", "CITATION"}:
        raise EvidenceProvenanceError("Coordinator Evidence operation is invalid")
    normalized = {
        key: str(value[key])
        for key in expected
        if key not in {"attempt_context_artifact", "generation"}
    }
    if any(not item for item in normalized.values()):
        raise EvidenceProvenanceError("Coordinator Evidence binding cannot be empty")
    normalized["generation"] = generation
    normalized["attempt_context_artifact"] = artifact
    return normalized


def _verify_coordinator_binding(
    provenance: EvidenceExecutionProvenance,
    *,
    runs_root: Path,
    task_id: str,
) -> None:
    from pca_research_agent.evidence.entry_store import (
        EvidenceEntryBundleStore,
        EvidenceEntryBundleStoreError,
    )
    from pca_research_agent.evidence.network_attempt import (
        EvidenceNetworkAttemptError,
        EvidenceNetworkAttemptStore,
    )

    attempt_id = provenance.evidence_network_attempt_id
    if attempt_id is None or provenance.attempt_context_artifact is None:
        raise EvidenceProvenanceError("Coordinator Evidence provenance is incomplete")
    try:
        bundle = EvidenceNetworkAttemptStore(runs_root).load(
            task_id=task_id,
            attempt_id=attempt_id,
        )
    except EvidenceNetworkAttemptError as error:
        raise EvidenceProvenanceError(
            "Coordinator Evidence attempt failed deep verification"
        ) from error
    context = bundle.context
    expected_artifact = _artifact_reference(bundle.context_artifact)
    if (
        provenance.control_session_id != context.control_session_id
        or provenance.source_control_action_intent_event_id
        != context.source_action_intent_event_id
        or provenance.source_control_action_key_sha256
        != context.source_action_key_sha256
        or provenance.evidence_entry_bundle_id != context.evidence_entry_bundle_id
        or provenance.evidence_network_decision_id != context.decision_id
        or provenance.evidence_execution_release_sha256
        != context.execution_release_sha256
        or provenance.evidence_network_attempt_id != context.attempt_id
        or provenance.attempt_context_artifact != expected_artifact
        or provenance.operation_kind not in {"SEARCH", "CITATION"}
        or provenance.generation is None
        or provenance.generation < 1
    ):
        raise EvidenceProvenanceError(
            "Coordinator Evidence provenance differs from attempt context"
        )
    try:
        entry = EvidenceEntryBundleStore(runs_root).load(
            task_id=task_id,
            evidence_entry_bundle_id=context.evidence_entry_bundle_id,
        )
    except EvidenceEntryBundleStoreError as error:
        raise EvidenceProvenanceError(
            "Coordinator Evidence entry failed deep verification"
        ) from error
    candidate = entry.candidate
    if (
        candidate.control_session_id != context.control_session_id
        or candidate.source_decomposition_bundle_id
        != provenance.source_decomposition_bundle_id
        or candidate.research_question_graph_id
        != provenance.research_question_graph_id
        or str(candidate.selected_question_node.get("node_id"))
        != provenance.research_question_node_id
    ):
        raise EvidenceProvenanceError(
            "Coordinator Evidence entry differs from approved question provenance"
        )


def current_capability_matches_provenance(
    provenance: EvidenceExecutionProvenance,
    *,
    capability_id: str,
    capability_version: str,
    capability_registry: CapabilityRegistry,
) -> bool:
    try:
        descriptor = _exact_descriptor(
            capability_registry,
            capability_id=capability_id,
            capability_version=capability_version,
        )
    except EvidenceProvenanceError:
        return False
    return (
        provenance.capability_id == descriptor.capability_id
        and provenance.capability_version == descriptor.version
        and provenance.capability_descriptor_sha256 == capability_descriptor_sha256(descriptor)
        and provenance.capability_descriptor_snapshot == capability_descriptor_snapshot(descriptor)
    )


def _verified_question_node(
    bundle: TaskDecompositionBundle,
    *,
    graph_id: str,
    node_id: str,
) -> dict[str, Any]:
    from pca_research_agent.coordinator.scoped_literature_source import ScopedLiteratureSource

    scoped = isinstance(bundle, ScopedLiteratureSource)
    approved = (bundle.scientific_review.get("status") == "APPROVE_SCOPED_LITERATURE"
                and node_id in bundle.included_literature_nodes
                and bundle.scientific_review.get("full_question_approved") is False) if scoped else (
                    bundle.scientific_review.get("status") == "APPROVED"
                    and bundle.scientific_review.get("can_proceed_to_capability_retrieval") is True)
    if (
        bundle.question_graph.get("graph_id") != graph_id
        or bundle.scientific_review.get("graph_id") != graph_id
        or not approved
    ):
        raise EvidenceProvenanceError(
            "Evidence execution requires an approved, exactly bound question graph"
        )
    matches = tuple(
        dict(item)
        for item in bundle.question_graph.get("nodes", ())
        if isinstance(item, Mapping) and item.get("node_id") == node_id
    )
    if len(matches) != 1:
        raise EvidenceProvenanceError(
            "Evidence execution requires one exact approved question node"
        )
    classes = matches[0].get("candidate_capability_classes")
    if not isinstance(classes, list) or any(not isinstance(item, str) for item in classes):
        raise EvidenceProvenanceError("Approved question Capability classes are invalid")
    return matches[0]


def _exact_descriptor(
    registry: CapabilityRegistry,
    *,
    capability_id: str,
    capability_version: str,
) -> CapabilityDescriptor:
    matches = tuple(
        descriptor
        for descriptor in registry.capabilities()
        if descriptor.capability_id == capability_id and descriptor.version == capability_version
    )
    if len(matches) != 1:
        raise EvidenceProvenanceError(
            "Exact Evidence Capability is absent or duplicated in the Registry"
        )
    return matches[0]


def capability_descriptor_sha256(descriptor: CapabilityDescriptor) -> str:
    """Return the canonical descriptor hash shared by planning and execution."""

    return _sha256(_canonical_json_bytes(capability_descriptor_snapshot(descriptor)))


def capability_descriptor_snapshot(
    descriptor: CapabilityDescriptor,
) -> dict[str, Any]:
    """Return the JSON-compatible descriptor snapshot used in provenance."""

    value = _json_value(asdict(descriptor))
    if not isinstance(value, dict):
        raise EvidenceProvenanceError("Capability descriptor snapshot must be an object")
    return value


def _artifact_reference(payload: Mapping[str, Any]) -> EvidenceArtifactReference:
    try:
        return EvidenceArtifactReference(
            artifact_type=str(payload["artifact_type"]),
            relative_path=str(payload["relative_path"]),
            sha256=str(payload["sha256"]),
            byte_size=int(payload["byte_size"]),
            media_type=str(payload["media_type"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceProvenanceError("Evidence source Artifact reference is invalid") from error


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceProvenanceError(f"{label} must be an object")
    return dict(value)


def _json_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        _json_value(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
