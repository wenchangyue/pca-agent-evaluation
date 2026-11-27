"""Fail-closed boundary for direct Evidence tools on coordinator-managed data."""

from __future__ import annotations

import re
from pathlib import Path

from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactError,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.relevance import (
    RelevanceScreeningError,
    RelevanceWorkflowStore,
)
from pca_research_agent.evidence.relevance_models import RelevanceAbstractSnapshot

_WORKFLOW_ID_PATTERN = re.compile(r"^relevance_[0-9a-f]{16}$")


class CoordinatorManagedEvidencePolicyError(RuntimeError):
    """Raised when a direct Evidence tool would bypass task control."""


class CoordinatorManagedEvidencePolicy:
    """Permit legacy data and reject every direct path to managed Artifacts."""

    def __init__(self, runs_root: Path) -> None:
        self._runs_root = runs_root.expanduser().resolve()

    def assert_direct_access_allowed(
        self,
        *,
        task_id: str,
        artifact_store_root: Path,
    ) -> None:
        self._assert_same_root(artifact_store_root)
        self._assert_task_unmanaged(task_id)

    def assert_relevance_prepare_allowed(
        self,
        *,
        task_id: str,
        artifact_store_root: Path,
        evidence_manifest_id: str,
        citation_verification_id: str,
    ) -> None:
        """Reject managed ownership before legacy relevance preparation writes."""

        self._assert_same_root(artifact_store_root)
        self._assert_task_unmanaged(task_id)
        store = EvidenceArtifactStore(self._runs_root)
        try:
            evidence = store.load_evidence_manifest(
                task_id=task_id,
                manifest_id=evidence_manifest_id,
            )
            store.load_citation_manifest(
                task_id=task_id,
                evidence_manifest_id=evidence_manifest_id,
                verification_id=citation_verification_id,
            )
        except EvidenceArtifactError as error:
            raise CoordinatorManagedEvidencePolicyError(
                "Cannot verify legacy Relevance source ownership"
            ) from error
        self._assert_manifest_unmanaged(evidence.execution_provenance)

    def assert_relevance_workflow_access_allowed(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_store_root: Path,
    ) -> None:
        """Resolve snapshot and upstream owners before proposal/review writes."""

        self._assert_same_root(artifact_store_root)
        self._assert_task_unmanaged(task_id)
        if not _WORKFLOW_ID_PATTERN.fullmatch(workflow_id):
            raise CoordinatorManagedEvidencePolicyError(
                "Cannot verify legacy Relevance workflow ownership"
            )
        try:
            snapshot = RelevanceAbstractSnapshot.from_dict(
                RelevanceWorkflowStore(self._runs_root).load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="abstract_snapshot",
                )
            )
        except (RelevanceScreeningError, ValueError) as error:
            raise CoordinatorManagedEvidencePolicyError(
                "Cannot verify legacy Relevance workflow ownership"
            ) from error
        if snapshot.task_id != task_id or snapshot.workflow_id != workflow_id:
            raise CoordinatorManagedEvidencePolicyError(
                "Relevance workflow owner differs from the caller task"
            )
        self._assert_task_unmanaged(snapshot.task_id)
        store = EvidenceArtifactStore(self._runs_root)
        try:
            evidence = store.load_evidence_manifest(
                task_id=snapshot.task_id,
                manifest_id=snapshot.evidence_manifest_id,
            )
            store.load_citation_manifest(
                task_id=snapshot.task_id,
                evidence_manifest_id=snapshot.evidence_manifest_id,
                verification_id=snapshot.citation_verification_id,
            )
        except EvidenceArtifactError as error:
            raise CoordinatorManagedEvidencePolicyError(
                "Cannot verify legacy Relevance source ownership"
            ) from error
        self._assert_manifest_unmanaged(evidence.execution_provenance)

    def _assert_same_root(self, artifact_store_root: Path) -> None:
        if artifact_store_root.expanduser().resolve() != self._runs_root:
            raise CoordinatorManagedEvidencePolicyError(
                "Evidence Artifact and coordinator roots differ"
            )

    def _assert_task_unmanaged(self, task_id: str) -> None:
        control_root = self._runs_root / task_id / "control"
        try:
            control_root.lstat()
        except FileNotFoundError:
            return
        except OSError as error:
            raise CoordinatorManagedEvidencePolicyError(
                "Cannot determine whether the Evidence task is coordinator-managed"
            ) from error
        try:
            ResearchTaskControlStore(self._runs_root).state(task_id)
        except ResearchTaskControlStoreError as error:
            raise CoordinatorManagedEvidencePolicyError(
                "Coordinator-managed Evidence task has an invalid control record"
            ) from error
        raise CoordinatorManagedEvidencePolicyError(
            "Coordinator-managed task cannot use direct Evidence tools"
        )

    @staticmethod
    def _assert_manifest_unmanaged(execution_provenance: object) -> None:
        if execution_provenance is None:
            return
        if (
            getattr(execution_provenance, "schema_version", None) == "2.0.0"
            or getattr(execution_provenance, "control_session_id", None) is not None
            or getattr(
                execution_provenance,
                "source_control_action_intent_event_id",
                None,
            )
            is not None
        ):
            raise CoordinatorManagedEvidencePolicyError(
                "Coordinator-managed Evidence provenance cannot use direct Relevance tools"
            )
