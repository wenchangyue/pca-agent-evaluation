"""Fail-closed public boundary for coordinator-managed claim lineage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.claim_direction import (
    ClaimDirectionScreeningError,
    PubMedClaimDirectionWorkflow,
)
from pca_research_agent.evidence.explicit_claim import (
    ExplicitClaimBindingError,
    ExplicitClaimBindingStore,
    PubMedExplicitClaimBindingWorkflow,
)
from pca_research_agent.evidence.relevance import (
    RelevanceScreeningError,
    RelevanceWorkflowStore,
)


class CoordinatorManagedClaimLineagePolicyError(RuntimeError):
    """Raised when a public claim tool would bypass task authority."""


@dataclass(frozen=True, slots=True)
class _ManagedLineageInventory:
    source_identities: frozenset[tuple[str, str, int, str]]
    explicit_claim_workflow_ids: frozenset[str]


class CoordinatorManagedClaimLineagePolicy:
    """Reject public claim tools for content reachable from managed M4i."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def assert_explicit_claim_prepare_allowed(
        self,
        *,
        task_id: str,
        relevance_workflow_id: str,
        relevance_screening_id: str,
    ) -> None:
        """Resolve the exact relevance content before any legacy child write."""

        try:
            relevance = RelevanceWorkflowStore(self._root).load_manifest(
                task_id=task_id,
                workflow_id=relevance_workflow_id,
                screening_id=relevance_screening_id,
            )
            manifest_path = (
                self._root
                / task_id
                / "workflows"
                / relevance_workflow_id
                / "final"
                / relevance_screening_id
                / "relevance_screening_manifest.json"
            )
            manifest_reference = ExplicitClaimBindingStore(self._root).reference(
                manifest_path,
                artifact_type="relevance_screening_manifest",
            )
            snapshot_reference = next(
                (
                    item
                    for item in relevance.stage_artifacts
                    if item.artifact_type == "abstract_snapshot"
                ),
                None,
            )
            if snapshot_reference is None:
                raise CoordinatorManagedClaimLineagePolicyError(
                    "Cannot resolve Explicit Claim source lineage"
                )
        except CoordinatorManagedClaimLineagePolicyError:
            raise
        except (
            EvidenceArtifactIntegrityError,
            ExplicitClaimBindingError,
            RelevanceScreeningError,
            OSError,
        ) as error:
            raise CoordinatorManagedClaimLineagePolicyError(
                "Cannot resolve Explicit Claim source lineage"
            ) from error
        self._assert_sources_unmanaged((manifest_reference, snapshot_reference))

    def assert_explicit_claim_workflow_access_allowed(
        self,
        *,
        task_id: str,
        workflow_id: str,
    ) -> None:
        """Resolve a legacy workflow's true sources before proposal/review writes."""

        try:
            context = PubMedExplicitClaimBindingWorkflow(runs_root=self._root)._load_context(
                task_id=task_id, workflow_id=workflow_id
            )
        except (
            EvidenceArtifactIntegrityError,
            ExplicitClaimBindingError,
            OSError,
        ) as error:
            raise CoordinatorManagedClaimLineagePolicyError(
                "Cannot resolve Explicit Claim workflow lineage"
            ) from error
        self._assert_sources_unmanaged(
            (
                context["source_relevance_manifest"],
                context["source_abstract_snapshot"],
            ),
            explicit_claim_workflow_id=workflow_id,
        )

    def assert_claim_direction_prepare_allowed(
        self,
        *,
        task_id: str,
        claim_binding_workflow_id: str,
        claim_binding_id: str,
    ) -> None:
        """Reject a raw inner binding whose source belongs to managed M4i."""

        try:
            manifest = ExplicitClaimBindingStore(self._root).load_manifest(
                task_id=task_id,
                workflow_id=claim_binding_workflow_id,
                claim_binding_id=claim_binding_id,
            )
        except (
            EvidenceArtifactIntegrityError,
            ExplicitClaimBindingError,
            OSError,
        ) as error:
            raise CoordinatorManagedClaimLineagePolicyError(
                "Cannot resolve Claim Direction source lineage"
            ) from error
        self._assert_sources_unmanaged(
            manifest["source_artifacts"],
            explicit_claim_workflow_id=claim_binding_workflow_id,
        )

    def assert_claim_direction_workflow_access_allowed(
        self,
        *,
        task_id: str,
        workflow_id: str,
    ) -> None:
        """Recheck source lineage before public Direction proposal/review writes."""

        try:
            context = PubMedClaimDirectionWorkflow(runs_root=self._root)._load_context(
                task_id=task_id,
                workflow_id=workflow_id,
            )
        except (
            ClaimDirectionScreeningError,
            EvidenceArtifactIntegrityError,
            ExplicitClaimBindingError,
            OSError,
            ValueError,
        ) as error:
            raise CoordinatorManagedClaimLineagePolicyError(
                "Cannot resolve Claim Direction workflow lineage"
            ) from error
        self._assert_sources_unmanaged(
            (
                context.source_relevance_manifest,
                context.source_abstract_snapshot,
            ),
            explicit_claim_workflow_id=context.source_claim_binding_workflow_id,
        )

    def _assert_sources_unmanaged(
        self,
        references: Sequence[object],
        *,
        explicit_claim_workflow_id: str | None = None,
    ) -> None:
        inventory = self._managed_inventory()
        if explicit_claim_workflow_id in inventory.explicit_claim_workflow_ids or any(
            _content_identity(reference) in inventory.source_identities for reference in references
        ):
            raise CoordinatorManagedClaimLineagePolicyError(
                "Coordinator-managed claim lineage cannot use public direct tools"
            )

    def _managed_inventory(self) -> _ManagedLineageInventory:
        """Rebuild immutable content identities from verified managed Stores."""

        from pca_research_agent.evidence.managed_explicit_claim import (
            ManagedExplicitClaimEntryStore,
            ManagedExplicitClaimError,
        )
        from pca_research_agent.evidence.relevance_entry_store import (
            RelevanceScreeningEntryStore,
            RelevanceScreeningEntryStoreError,
        )
        from pca_research_agent.evidence.relevance_result_bundle import (
            RelevanceResultBundleError,
            RelevanceResultBundleStore,
        )

        identities: set[tuple[str, str, int, str]] = set()
        workflow_ids: set[str] = set()
        if not self._root.exists():
            return _ManagedLineageInventory(frozenset(), frozenset())
        try:
            entry_paths = sorted(
                self._root.glob(
                    "*/relevance_entries/relevance_entry_*/relevance_screening_entry.json"
                )
            )
            result_paths = sorted(
                self._root.glob(
                    "*/relevance/result_bundles/relevance_result_bundle_*/"
                    "relevance_result_bundle.json"
                )
            )
            managed_entry_paths = sorted(
                self._root.glob(
                    "*/explicit_claim/entries/explicit_claim_entry_*/"
                    "managed_explicit_claim_entry.json"
                )
            )
            for path in entry_paths:
                bundle = RelevanceScreeningEntryStore(self._root).load(
                    task_id=path.parents[2].name,
                    relevance_entry_id=path.parent.name,
                )
                identities.add(
                    _content_identity(bundle.entry.source_artifacts["relevance_abstract_snapshot"])
                )
            for path in result_paths:
                bundle = RelevanceResultBundleStore(self._root).load(
                    task_id=path.parents[3].name,
                    result_id=path.parent.name,
                )
                identities.add(_content_identity(bundle.bundle["screening_manifest_artifact"]))
            for path in managed_entry_paths:
                bundle = ManagedExplicitClaimEntryStore(self._root).load(
                    task_id=path.parents[3].name,
                    entry_id=path.parent.name,
                )
                identities.update(
                    {
                        _content_identity(bundle.entry["source_artifacts"]["relevance_manifest"]),
                        _content_identity(bundle.entry["source_artifacts"]["abstract_snapshot"]),
                    }
                )
                workflow_ids.add(str(bundle.entry["inner_explicit_claim_workflow_id"]))
        except (
            KeyError,
            ManagedExplicitClaimError,
            OSError,
            RelevanceResultBundleError,
            RelevanceScreeningEntryStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise CoordinatorManagedClaimLineagePolicyError(
                "Managed claim lineage inventory cannot be verified"
            ) from error
        return _ManagedLineageInventory(
            source_identities=frozenset(identities),
            explicit_claim_workflow_ids=frozenset(workflow_ids),
        )


def _content_identity(reference: object) -> tuple[str, str, int, str]:
    if isinstance(reference, Mapping):
        value: Mapping[str, Any] = reference
        artifact_type = value.get("artifact_type")
        sha256 = value.get("sha256")
        byte_size = value.get("byte_size")
        media_type = value.get("media_type")
    else:
        artifact_type = getattr(reference, "artifact_type", None)
        sha256 = getattr(reference, "sha256", None)
        byte_size = getattr(reference, "byte_size", None)
        media_type = getattr(reference, "media_type", None)
    if (
        not isinstance(artifact_type, str)
        or not artifact_type
        or not isinstance(sha256, str)
        or len(sha256) != 64
        or any(character not in "0123456789abcdef" for character in sha256)
        or not isinstance(byte_size, int)
        or isinstance(byte_size, bool)
        or byte_size < 0
        or not isinstance(media_type, str)
        or not media_type
    ):
        raise CoordinatorManagedClaimLineagePolicyError("Claim source content identity is invalid")
    return artifact_type, sha256, byte_size, media_type
