"""Closed, offline Registry for managed PubMed relevance screening."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from pca_research_agent.capabilities.models import CapabilityMaturity
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.relevance import (
    MAX_ABSTRACT_CHARS_PER_RECORD,
    MAX_RECORDS_PER_RELEVANCE_BATCH,
    MAX_TOTAL_ABSTRACT_CHARS,
)
from pca_research_agent.evidence.relevance_review_mapper import (
    REVIEW_MAPPER_NAME,
    REVIEW_MAPPER_VERSION,
    review_mapper_truth_table_sha256,
)
from pca_research_agent.evidence.runtime_registry import EvidenceRuntimeRegistry


class RelevanceRuntimeRegistryError(ValueError):
    """Raised when the managed relevance registration is inconsistent."""


@dataclass(frozen=True, slots=True)
class RelevanceRuntimeRegistration:
    capability_id: str
    capability_version: str
    maturity: str
    adapter: str
    required_input_types: tuple[str, ...]
    required_output_types: tuple[str, ...]
    network_required: bool
    max_records: int
    max_abstract_characters_per_record: int
    max_total_abstract_characters: int
    proposal_prompt_version: str
    blind_review_prompt_version: str
    deterministic_validator_name: str
    deterministic_validator_version: str
    review_mapper_name: str
    review_mapper_version: str
    review_mapper_truth_table_sha256: str
    minimum_independence_assurance: str
    missing_abstract_policy: str
    instruction_like_text_policy: str
    trust_boundary: str


class RelevanceRuntimeRegistry:
    """Validate one separately hashed relevance Runtime without changing M4f/M4g."""

    def __init__(
        self,
        capability_registry: CapabilityRegistry | None = None,
        *,
        evidence_runtime_registry: EvidenceRuntimeRegistry | None = None,
    ) -> None:
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._evidence_runtime_registry = (
            evidence_runtime_registry
            or EvidenceRuntimeRegistry(self._capability_registry)
        )
        self._registration = RelevanceRuntimeRegistration(
            capability_id="pca.evidence.pubmed_relevance_screening",
            capability_version="0.1.0",
            maturity=CapabilityMaturity.EXPERIMENTAL.value,
            adapter="pca_research_agent.evidence.relevance.PubMedRelevanceWorkflow",
            required_input_types=(
                "Persisted EvidenceSearchManifest",
                "Verified CitationVerificationManifest",
                "ResearchQuestionNode",
            ),
            required_output_types=(
                "RelevanceScreeningManifest",
                "RunEvent",
                "EvidenceArtifactIndex",
            ),
            network_required=False,
            max_records=MAX_RECORDS_PER_RELEVANCE_BATCH,
            max_abstract_characters_per_record=MAX_ABSTRACT_CHARS_PER_RECORD,
            max_total_abstract_characters=MAX_TOTAL_ABSTRACT_CHARS,
            proposal_prompt_version="pubmed_relevance_proposal_v1",
            blind_review_prompt_version="pubmed_relevance_blind_review_v1",
            deterministic_validator_name="relevance_proposal_validator",
            deterministic_validator_version="1.0.0",
            review_mapper_name=REVIEW_MAPPER_NAME,
            review_mapper_version=REVIEW_MAPPER_VERSION,
            review_mapper_truth_table_sha256=review_mapper_truth_table_sha256(),
            minimum_independence_assurance="DISTINCT_SESSION_SELF_ASSERTED",
            missing_abstract_policy="MISSING_REQUIRES_INSUFFICIENT_OR_BLOCK",
            instruction_like_text_policy="UNTRUSTED_DATA_NEVER_INSTRUCTIONS",
            trust_boundary="UNTRUSTED_EXTERNAL_DATA",
        )
        self._validate()
        self._registry_sha256 = _sha256(asdict(self._registration))

    @property
    def registry_sha256(self) -> str:
        return self._registry_sha256

    @property
    def registration(self) -> RelevanceRuntimeRegistration:
        return self._registration

    def _validate(self) -> None:
        item = self._registration
        descriptors = {
            (descriptor.capability_id, descriptor.version): descriptor
            for descriptor in self._capability_registry.capabilities()
        }
        descriptor = descriptors.get((item.capability_id, item.capability_version))
        if descriptor is None:
            raise RelevanceRuntimeRegistryError(
                "Relevance registration lacks its exact Capability descriptor"
            )
        if descriptor.maturity.value != item.maturity:
            raise RelevanceRuntimeRegistryError("Relevance maturity mismatch")
        if descriptor.adapter != item.adapter:
            raise RelevanceRuntimeRegistryError("Relevance adapter mismatch")
        if descriptor.network_required is not item.network_required:
            raise RelevanceRuntimeRegistryError("Relevance network flag mismatch")
        if not set(item.required_input_types) <= set(descriptor.input_types):
            raise RelevanceRuntimeRegistryError("Relevance input contract mismatch")
        if not set(item.required_output_types) <= set(descriptor.output_types):
            raise RelevanceRuntimeRegistryError("Relevance output contract mismatch")
        if item.max_records < 1:
            raise RelevanceRuntimeRegistryError("Relevance record limit is invalid")
        if (
            item.max_abstract_characters_per_record < 1
            or item.max_total_abstract_characters
            < item.max_abstract_characters_per_record
        ):
            raise RelevanceRuntimeRegistryError("Relevance character limits are invalid")
        evidence_identities = {
            (registration.capability_id, registration.capability_version)
            for registration in self._evidence_runtime_registry.registrations()
        }
        if (item.capability_id, item.capability_version) in evidence_identities:
            raise RelevanceRuntimeRegistryError(
                "Relevance Capability must appear in exactly one Runtime Registry"
            )


def _sha256(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
