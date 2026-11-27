from __future__ import annotations

from dataclasses import replace

import pytest

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.provenance import (
    question_node_authorizes_evidence_lane,
)
from pca_research_agent.evidence.runtime_registry import (
    EvidenceOperationKind,
    EvidenceRuntimeRegistry,
    EvidenceRuntimeRegistryError,
)


def test_registry_exposes_typed_search_then_citation_without_constructing_adapters() -> None:
    registry = EvidenceRuntimeRegistry()

    search = registry.by_capability("pca.evidence.pubmed_search", "0.2.0")
    citation = registry.by_capability(
        "pca.evidence.pubmed_citation_verification",
        "0.1.0",
    )

    assert len(registry.registry_sha256) == 64
    assert search.operation_kind is EvidenceOperationKind.PUBMED_SEARCH
    assert search.predecessor_operation_kind is None
    assert citation.predecessor_operation_kind is search.operation_kind
    assert search.required_input_type == "QuestionBoundPubMedSearchRequest"


def test_registry_fails_closed_when_descriptor_adapter_drifts() -> None:
    capabilities = CapabilityRegistry()
    original = capabilities.capabilities

    def drifted():
        return tuple(
            replace(item, adapter="example.InvalidAdapter")
            if item.capability_id == "pca.evidence.pubmed_search"
            else item
            for item in original()
        )

    capabilities.capabilities = drifted  # type: ignore[method-assign]
    with pytest.raises(EvidenceRuntimeRegistryError, match="adapter mismatch"):
        EvidenceRuntimeRegistry(capabilities)


def test_shared_lane_predicate_requires_search_and_citation_classes() -> None:
    complete = {"candidate_capability_classes": ["evidence_search", "citation_verification"]}
    incomplete = {"candidate_capability_classes": ["evidence_search"]}

    assert question_node_authorizes_evidence_lane(
        complete,
        capability_id="pca.evidence.pubmed_search",
        capability_version="0.2.0",
        capability_class="evidence_search",
    )
    assert not question_node_authorizes_evidence_lane(
        incomplete,
        capability_id="pca.evidence.pubmed_search",
        capability_version="0.2.0",
        capability_class="evidence_search",
    )
