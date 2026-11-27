"""Closed prospective Registry for typed Evidence operations.

Registrations describe planning eligibility only.  Constructing this Registry
must never construct an adapter, read credentials, or perform network work.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from enum import StrEnum

from pca_research_agent.capabilities.models import CapabilityMaturity
from pca_research_agent.capabilities.registry import CapabilityRegistry


class EvidenceRuntimeRegistryError(ValueError):
    """Raised when an Evidence registration and Capability disagree."""


class EvidenceOperationKind(StrEnum):
    PUBMED_SEARCH = "PUBMED_SEARCH"
    PUBMED_CITATION_VERIFICATION = "PUBMED_CITATION_VERIFICATION"


@dataclass(frozen=True, slots=True)
class EvidenceRuntimeRegistration:
    capability_id: str
    capability_version: str
    operation_kind: EvidenceOperationKind
    adapter: str
    required_input_type: str
    required_output_type: str
    network_required: bool
    predecessor_operation_kind: EvidenceOperationKind | None


class EvidenceRuntimeRegistry:
    """Validate the exact Evidence operations admitted to prospective plans."""

    def __init__(self, capability_registry: CapabilityRegistry | None = None) -> None:
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._registrations = (
            EvidenceRuntimeRegistration(
                capability_id="pca.evidence.pubmed_search",
                capability_version="0.2.0",
                operation_kind=EvidenceOperationKind.PUBMED_SEARCH,
                adapter=("pca_research_agent.evidence.pubmed.PubMedEUtilitiesAdapter"),
                required_input_type="QuestionBoundPubMedSearchRequest",
                required_output_type="EvidenceSearchManifest",
                network_required=True,
                predecessor_operation_kind=None,
            ),
            EvidenceRuntimeRegistration(
                capability_id="pca.evidence.pubmed_citation_verification",
                capability_version="0.1.0",
                operation_kind=EvidenceOperationKind.PUBMED_CITATION_VERIFICATION,
                adapter=("pca_research_agent.evidence.citations.PubMedCitationVerifier"),
                required_input_type="Persisted EvidenceSearchManifest",
                required_output_type="CitationVerificationManifest",
                network_required=True,
                predecessor_operation_kind=EvidenceOperationKind.PUBMED_SEARCH,
            ),
        )
        self._validate()
        self._registry_sha256 = _sha256(
            [
                {
                    **asdict(item),
                    "operation_kind": item.operation_kind.value,
                    "predecessor_operation_kind": (
                        item.predecessor_operation_kind.value
                        if item.predecessor_operation_kind is not None
                        else None
                    ),
                }
                for item in self._registrations
            ]
        )

    @property
    def registry_sha256(self) -> str:
        return self._registry_sha256

    def registrations(self) -> tuple[EvidenceRuntimeRegistration, ...]:
        return self._registrations

    def by_capability(
        self,
        capability_id: str,
        capability_version: str,
    ) -> EvidenceRuntimeRegistration:
        matches = tuple(
            item
            for item in self._registrations
            if item.capability_id == capability_id and item.capability_version == capability_version
        )
        if len(matches) != 1:
            raise EvidenceRuntimeRegistryError(
                f"No unique registered Evidence Runtime for {capability_id}@{capability_version}"
            )
        return matches[0]

    def _validate(self) -> None:
        if len(
            {(item.capability_id, item.capability_version) for item in self._registrations}
        ) != len(self._registrations):
            raise EvidenceRuntimeRegistryError("Duplicate Evidence Runtime Capability")
        if len({item.operation_kind for item in self._registrations}) != len(self._registrations):
            raise EvidenceRuntimeRegistryError("Duplicate Evidence operation kind")
        descriptors = {
            (item.capability_id, item.version): item
            for item in self._capability_registry.capabilities()
        }
        for registration in self._registrations:
            descriptor = descriptors.get(
                (registration.capability_id, registration.capability_version)
            )
            if descriptor is None:
                raise EvidenceRuntimeRegistryError(
                    "Evidence registration lacks an exact Capability descriptor: "
                    f"{registration.capability_id}@{registration.capability_version}"
                )
            if descriptor.maturity not in {
                CapabilityMaturity.AVAILABLE,
                CapabilityMaturity.EXPERIMENTAL,
            }:
                raise EvidenceRuntimeRegistryError("Evidence Runtime Capability is not runnable")
            if descriptor.adapter != registration.adapter:
                raise EvidenceRuntimeRegistryError(
                    f"Evidence adapter mismatch for {registration.capability_id}"
                )
            if descriptor.network_required is not registration.network_required:
                raise EvidenceRuntimeRegistryError(
                    f"Evidence network flag mismatch for {registration.capability_id}"
                )
            if registration.required_input_type not in descriptor.input_types:
                raise EvidenceRuntimeRegistryError(
                    f"Evidence input contract mismatch for {registration.capability_id}"
                )
            if registration.required_output_type not in descriptor.output_types:
                raise EvidenceRuntimeRegistryError(
                    f"Evidence output contract mismatch for {registration.capability_id}"
                )
        search = self.by_capability("pca.evidence.pubmed_search", "0.2.0")
        citation = self.by_capability(
            "pca.evidence.pubmed_citation_verification",
            "0.1.0",
        )
        if search.predecessor_operation_kind is not None or (
            citation.predecessor_operation_kind is not search.operation_kind
        ):
            raise EvidenceRuntimeRegistryError(
                "Evidence Search/Citation predecessor contract is invalid"
            )


def _sha256(payload: object) -> str:
    content = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()
