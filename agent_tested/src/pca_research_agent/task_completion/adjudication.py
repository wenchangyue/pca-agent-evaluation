"""Fail-closed E2o ScopeRecordLink and delivery coverage adjudication."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.analysis.result_admission import (
    AnalysisResultAdmissionError,
    AnalysisResultAdmissionWorkflowStore,
)
from pca_research_agent.analysis.result_bundle import (
    AnalysisResultBundleError,
    load_verified_analysis_result_bundle,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.certainty import (
    EvidenceCertaintyError,
    EvidenceCertaintyWorkflowStore,
)
from pca_research_agent.evidence.claim_admission import (
    ClaimAdmissionError,
    ClaimAdmissionWorkflowStore,
)
from pca_research_agent.evidence.claim_ledger import ClaimLedgerError, ClaimLedgerStore
from pca_research_agent.inference.admission import (
    CrossSourceInferenceAdmissionError,
    CrossSourceInferenceAdmissionStore,
)
from pca_research_agent.planning.models import ResearchPlanGraph
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.coverage import (
    _SENSITIVE_FIELD_NAMES,
    ExecutionCoverageEpochBundle,
    ExecutionCoverageEpochError,
    ExecutionCoverageEpochStore,
    _artifact_reference,
    _assert_no_symlink_components,
    _assert_private_regular_or_directory,
    _canonical_json_bytes,
    _fsync_directory,
    _fsync_tree_directories,
    _json_object,
    _reference_matches,
    _reject_credentials,
    _write_private_bytes,
)

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_MATRIX_PATTERN = re.compile(r"^coverage_matrix_[0-9a-f]{16}$")
_LINK_PATTERN = re.compile(r"^scope_record_link_[0-9a-f]{16}$")
_ANALYSIS_ADMISSION_WORKFLOW = re.compile(r"^analysis_result_admission_[0-9a-f]{16}$")
_ANALYSIS_ADMISSION_RESULT = re.compile(r"^analysis_result_admission_result_[0-9a-f]{16}$")
_EVIDENCE_ADMISSION_WORKFLOW = re.compile(r"^claim_admission_[0-9a-f]{16}$")
_EVIDENCE_ADMISSION_RESULT = re.compile(r"^claim_admission_result_[0-9a-f]{16}$")
_INFERENCE_ADMISSION_WORKFLOW = re.compile(r"^cross_source_inference_admission_[0-9a-f]{16}$")
_INFERENCE_ADMISSION_RESULT = re.compile(r"^cross_source_inference_admission_result_[0-9a-f]{16}$")

_ANALYSIS_JOIN_FIELDS = tuple(sorted(("source_analysis_id", "work_node_completion.analysis_id")))
_CERTAINTY_JOIN_FIELDS = tuple(
    sorted(
        (
            "claim_record.source_certainty_workflow_id",
            "certainty_manifest.workflow_id",
            "claim_record.source_certainty_id",
            "certainty_manifest.certainty_id",
            "scope_item.question",
            "certainty_manifest.target_claim",
            "claim_record.scope",
            "certainty_packet.synthesis_target",
        )
    )
)
_INFERENCE_JOIN_FIELDS = tuple(
    sorted(
        (
            "claim_record.pair_id",
            "paired_claim_record.pair_id",
            "claim_record.source_scope_content_units.claim_record_id",
            "scope_record_links.record_id",
            "scope_item.question",
            "claim_record.statement",
        )
    )
)
_DIRECTLY_VERIFIABLE_VALIDATORS = frozenset(
    {
        "pca.analysis.artifact_integrity_validator",
        "pca.analysis.scientific_review_validator",
    }
)
_JUDGEMENTS = (
    "SATISFIED",
    "PARTIAL",
    "UNSATISFIED",
    "NOT_MACHINE_VERIFIABLE",
)


class ExecutionCoverageAdjudicationError(RuntimeError):
    """Raised when E2o coverage cannot be derived or trusted."""


class ExecutionCoverageAdjudicationStaleError(ExecutionCoverageAdjudicationError):
    """Raised when a matrix no longer describes the current task epoch."""


@dataclass(frozen=True, slots=True)
class ExecutionCoverageMatrixBundle:
    matrix: dict[str, Any]
    matrix_artifact: dict[str, Any]
    scope_record_links: tuple[dict[str, Any], ...]
    scope_record_link_artifacts: tuple[dict[str, Any], ...]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]

    @property
    def coverage_matrix_id(self) -> str:
        return str(self.matrix["coverage_matrix_id"])


class ExecutionCoverageAdjudicator:
    """Build one immutable matrix from one current immutable source epoch."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry
        self._workflow_registry = workflow_registry
        self._now = now or (lambda: datetime.now(UTC))

    def adjudicate(
        self,
        *,
        task_id: str,
        coverage_epoch_id: str,
    ) -> ExecutionCoverageMatrixBundle:
        store = ExecutionCoverageMatrixStore(
            self._root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        with store.locked_epoch(
            task_id=task_id,
            coverage_epoch_id=coverage_epoch_id,
        ):
            existing = store._for_epoch_locked(
                task_id=task_id,
                coverage_epoch_id=coverage_epoch_id,
            )
            if existing is not None:
                try:
                    ExecutionCoverageEpochStore(
                        self._root,
                        capability_registry=self._capability_registry,
                        workflow_registry=self._workflow_registry,
                    ).verify_current(
                        task_id=task_id,
                        coverage_epoch_id=coverage_epoch_id,
                    )
                except ExecutionCoverageEpochError as error:
                    raise ExecutionCoverageAdjudicationStaleError(
                        "Coverage matrix source epoch is no longer current. "
                        f"Persisted coverage_matrix_id={existing.coverage_matrix_id}."
                    ) from error
                return existing

            try:
                epoch = ExecutionCoverageEpochStore(
                    self._root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                ).verify_current(
                    task_id=task_id,
                    coverage_epoch_id=coverage_epoch_id,
                )
            except ExecutionCoverageEpochError as error:
                raise ExecutionCoverageAdjudicationError(
                    "Coverage adjudication requires a current, verified source epoch"
                ) from error
            evaluated_at = _utc_now(self._now)
            if evaluated_at < _parse_utc(str(epoch.epoch["captured_at_utc"])):
                raise ExecutionCoverageAdjudicationError(
                    "Coverage evaluation time precedes its source epoch"
                )
            matrix, links = _derive_matrix_checked(
                self._root,
                epoch=epoch,
                evaluated_at_utc=evaluated_at.isoformat(),
            )
            bundle = store._persist_locked(
                matrix=matrix,
                scope_record_links=links,
            )
            try:
                ExecutionCoverageEpochStore(
                    self._root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                ).verify_current(
                    task_id=task_id,
                    coverage_epoch_id=coverage_epoch_id,
                )
            except ExecutionCoverageEpochError as error:
                raise ExecutionCoverageAdjudicationStaleError(
                    "Coverage matrix source epoch changed during adjudication. "
                    f"Persisted coverage_matrix_id={bundle.coverage_matrix_id}."
                ) from error
            return bundle


class ExecutionCoverageMatrixStore:
    """Persist and deeply rederive closed coverage-matrix bundles."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        self._capability_registry = capability_registry
        self._workflow_registry = workflow_registry

    def persist(
        self,
        *,
        matrix: Mapping[str, Any],
        scope_record_links: Sequence[Mapping[str, Any]],
    ) -> ExecutionCoverageMatrixBundle:
        """Persist through the same per-epoch lock used by adjudication."""

        try:
            task_id = str(matrix["task_id"])
            coverage_epoch_id = str(matrix["coverage_epoch_id"])
        except (KeyError, TypeError) as error:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix persistence identity is incomplete"
            ) from error
        with self.locked_epoch(
            task_id=task_id,
            coverage_epoch_id=coverage_epoch_id,
        ):
            return self._persist_locked(
                matrix=matrix,
                scope_record_links=scope_record_links,
            )

    def _persist_locked(
        self,
        *,
        matrix: Mapping[str, Any],
        scope_record_links: Sequence[Mapping[str, Any]],
    ) -> ExecutionCoverageMatrixBundle:
        payload = _json_object(matrix)
        links = tuple(_json_object(item) for item in scope_record_links)
        self._validate_schema(
            payload,
            "research_task_execution_coverage_matrix.schema.json",
        )
        for link in links:
            self._validate_schema(
                link,
                "research_task_scope_record_link.schema.json",
            )
            _validate_link_identity(link)
        _validate_matrix_identity(payload)
        _validate_matrix_link_inventory(payload, links)
        _reject_credentials(_canonical_json_bytes(payload))
        for link in links:
            _reject_credentials(_canonical_json_bytes(link))

        task_id = str(payload["task_id"])
        coverage_epoch_id = str(payload["coverage_epoch_id"])
        existing_for_epoch = self._for_epoch_locked(
            task_id=task_id,
            coverage_epoch_id=coverage_epoch_id,
        )
        if existing_for_epoch is not None:
            if (
                existing_for_epoch.matrix != payload
                or existing_for_epoch.scope_record_links != links
            ):
                raise ExecutionCoverageAdjudicationError(
                    "One source epoch already has a different immutable coverage matrix"
                )
            return existing_for_epoch

        try:
            epoch = ExecutionCoverageEpochStore(
                self._root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).load(
                task_id=str(payload["task_id"]),
                coverage_epoch_id=str(payload["coverage_epoch_id"]),
            )
        except ExecutionCoverageEpochError as error:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix source epoch failed before persistence"
            ) from error
        expected_matrix, expected_links = _derive_matrix_checked(
            self._root,
            epoch=epoch,
            evaluated_at_utc=str(payload["evaluated_at_utc"]),
        )
        if payload != expected_matrix or links != expected_links:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix differs from deterministic source adjudication"
            )

        matrix_id = str(payload["coverage_matrix_id"])
        final_directory = self._matrix_directory(task_id, matrix_id)
        if final_directory.exists():
            existing = self.load(task_id=task_id, coverage_matrix_id=matrix_id)
            if existing.matrix != payload or existing.scope_record_links != links:
                raise ExecutionCoverageAdjudicationError(
                    "Existing coverage matrix differs from immutable content"
                )
            return existing

        matrix_content = _canonical_json_bytes(payload)
        matrix_path = final_directory / "research_task_execution_coverage_matrix.json"
        matrix_reference = _artifact_reference(
            artifact_type="research_task_execution_coverage_matrix",
            relative_path=matrix_path.relative_to(self._root).as_posix(),
            content=matrix_content,
            media_type="application/json",
        )
        link_contents = {
            str(link["scope_record_link_id"]): _canonical_json_bytes(link) for link in links
        }
        link_references = tuple(
            _artifact_reference(
                artifact_type="research_task_scope_record_link",
                relative_path=(final_directory / "scope_record_links" / f"{link_id}.json")
                .relative_to(self._root)
                .as_posix(),
                content=content,
                media_type="application/json",
            )
            for link_id, content in sorted(link_contents.items())
        )
        if sorted(
            (
                artifact
                for row in payload["scope_rows"]
                for binding in row["record_binding_assessments"]
                for artifact in binding["scope_record_link_artifacts"]
            ),
            key=lambda item: item["relative_path"],
        ) != sorted(
            link_references,
            key=lambda item: item["relative_path"],
        ):
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix link Artifact references differ from link content"
            )
        index = _matrix_artifact_index(
            payload,
            link_references=link_references,
            matrix_reference=matrix_reference,
        )
        self._validate_schema(
            index,
            "research_task_execution_coverage_matrix_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(final_directory.parent, 0o700)
        staging = Path(tempfile.mkdtemp(prefix=f".{matrix_id}.", dir=final_directory.parent))
        os.chmod(staging, 0o700)
        try:
            _write_private_bytes(
                staging / matrix_path.name,
                matrix_content,
            )
            for link_id, content in sorted(link_contents.items()):
                _write_private_bytes(
                    staging / "scope_record_links" / f"{link_id}.json",
                    content,
                )
            _write_private_bytes(staging / "artifact_index.json", index_content)
            _fsync_tree_directories(staging)
            os.rename(staging, final_directory)
            _fsync_directory(final_directory.parent)
        except OSError as error:
            if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                existing = self.load(task_id=task_id, coverage_matrix_id=matrix_id)
                if existing.matrix != payload or existing.scope_record_links != links:
                    raise ExecutionCoverageAdjudicationError(
                        "Concurrent coverage matrix differs from immutable content"
                    ) from error
                return existing
            raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return self.load(task_id=task_id, coverage_matrix_id=matrix_id)

    def load(
        self,
        *,
        task_id: str,
        coverage_matrix_id: str,
    ) -> ExecutionCoverageMatrixBundle:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or ".." in task_id
            or not _MATRIX_PATTERN.fullmatch(coverage_matrix_id)
        ):
            raise ExecutionCoverageAdjudicationError("Invalid execution coverage matrix identity")
        directory = self._matrix_directory(task_id, coverage_matrix_id)
        matrix_path = directory / "research_task_execution_coverage_matrix.json"
        index_path = directory / "artifact_index.json"
        try:
            for path in (directory, matrix_path, index_path):
                _assert_private_regular_or_directory(path)
        except (ExecutionCoverageEpochError, OSError) as error:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix bundle is missing, linked, shared, or not private"
            ) from error
        try:
            matrix_content = matrix_path.read_bytes()
            index_content = index_path.read_bytes()
            matrix = _load_json_object_bytes(matrix_content)
            index = _load_json_object_bytes(index_content)
        except OSError as error:
            raise ExecutionCoverageAdjudicationError(
                "Cannot read execution coverage matrix bundle"
            ) from error
        self._validate_schema(
            matrix,
            "research_task_execution_coverage_matrix.schema.json",
        )
        self._validate_schema(
            index,
            "research_task_execution_coverage_matrix_artifact_index.schema.json",
        )
        _validate_matrix_identity(matrix)
        if matrix["task_id"] != task_id or matrix["coverage_matrix_id"] != coverage_matrix_id:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix identity differs from its path"
            )
        link_ids = sorted(
            {
                str(link_id)
                for row in matrix["scope_rows"]
                for binding in row["record_binding_assessments"]
                for link_id in binding["scope_record_link_ids"]
            }
        )
        links: list[dict[str, Any]] = []
        link_references: list[dict[str, Any]] = []
        for link_id in link_ids:
            path = directory / "scope_record_links" / f"{link_id}.json"
            try:
                _assert_private_regular_or_directory(path)
                content = path.read_bytes()
            except (ExecutionCoverageEpochError, OSError) as error:
                raise ExecutionCoverageAdjudicationError(
                    "Coverage matrix ScopeRecordLink is missing, linked, shared, or not private"
                ) from error
            link = _load_json_object_bytes(content)
            self._validate_schema(
                link,
                "research_task_scope_record_link.schema.json",
            )
            _validate_link_identity(link)
            if link["scope_record_link_id"] != link_id or link["task_id"] != task_id:
                raise ExecutionCoverageAdjudicationError(
                    "ScopeRecordLink identity differs from its path"
                )
            links.append(link)
            link_references.append(
                _artifact_reference(
                    artifact_type="research_task_scope_record_link",
                    relative_path=path.relative_to(self._root).as_posix(),
                    content=content,
                    media_type="application/json",
                )
            )
        _validate_matrix_link_inventory(matrix, tuple(links))
        flattened_references = tuple(
            artifact
            for row in matrix["scope_rows"]
            for binding in row["record_binding_assessments"]
            for artifact in binding["scope_record_link_artifacts"]
        )
        if sorted(
            flattened_references,
            key=lambda item: item["relative_path"],
        ) != sorted(link_references, key=lambda item: item["relative_path"]):
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix ScopeRecordLink references are not canonical"
            )
        matrix_reference = _artifact_reference(
            artifact_type="research_task_execution_coverage_matrix",
            relative_path=matrix_path.relative_to(self._root).as_posix(),
            content=matrix_content,
            media_type="application/json",
        )
        expected_index = _matrix_artifact_index(
            matrix,
            link_references=tuple(link_references),
            matrix_reference=matrix_reference,
        )
        if index != expected_index:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix Artifact Index is not closed or canonical"
            )
        expected_local_files = sorted(
            [
                "artifact_index.json",
                matrix_path.name,
                *[f"scope_record_links/{link_id}.json" for link_id in link_ids],
            ]
        )
        actual_local_files = sorted(
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file()
        )
        if actual_local_files != expected_local_files:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix bundle contains an unexpected file set"
            )
        try:
            for path in [directory, *directory.rglob("*")]:
                _assert_private_regular_or_directory(path)
        except ExecutionCoverageEpochError as error:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix bundle is linked, shared, or not private"
            ) from error

        try:
            epoch = ExecutionCoverageEpochStore(
                self._root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).load(
                task_id=task_id,
                coverage_epoch_id=str(matrix["coverage_epoch_id"]),
            )
        except ExecutionCoverageEpochError as error:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix source epoch failed historical verification"
            ) from error
        if (
            matrix["coverage_epoch_artifact"] != epoch.epoch_artifact
            or matrix["coverage_epoch_artifact_index"] != epoch.artifact_index_artifact
        ):
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix source epoch references changed"
            )
        producer_manifest_references: dict[str, dict[str, Any]] = {}
        for link in links:
            record_id = str(link["record_id"])
            reference = dict(link["producer_proof"]["producer_manifest_artifact"])
            previous = producer_manifest_references.setdefault(record_id, reference)
            if previous != reference:
                raise ExecutionCoverageAdjudicationError(
                    "One record has conflicting frozen producer terminal references"
                )
        expected_matrix, expected_links = _derive_matrix_checked(
            self._root,
            epoch=epoch,
            evaluated_at_utc=str(matrix["evaluated_at_utc"]),
            producer_manifest_references=producer_manifest_references,
        )
        if matrix != expected_matrix or tuple(links) != expected_links:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix differs from deterministic source re-adjudication"
            )
        index_reference = _artifact_reference(
            artifact_type="research_task_execution_coverage_matrix_artifact_index",
            relative_path=index_path.relative_to(self._root).as_posix(),
            content=index_content,
            media_type="application/json",
        )
        return ExecutionCoverageMatrixBundle(
            matrix=matrix,
            matrix_artifact=matrix_reference,
            scope_record_links=tuple(links),
            scope_record_link_artifacts=tuple(link_references),
            artifact_index=index,
            artifact_index_artifact=index_reference,
        )

    def verify_current(
        self,
        *,
        task_id: str,
        coverage_matrix_id: str,
    ) -> ExecutionCoverageMatrixBundle:
        bundle = self.load(
            task_id=task_id,
            coverage_matrix_id=coverage_matrix_id,
        )
        try:
            ExecutionCoverageEpochStore(
                self._root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            ).verify_current(
                task_id=task_id,
                coverage_epoch_id=str(bundle.matrix["coverage_epoch_id"]),
            )
        except ExecutionCoverageEpochError as error:
            raise ExecutionCoverageAdjudicationStaleError(
                "Coverage matrix source epoch is no longer current"
            ) from error
        return bundle

    def for_epoch(
        self,
        *,
        task_id: str,
        coverage_epoch_id: str,
    ) -> ExecutionCoverageMatrixBundle | None:
        """Return the unique published matrix for an epoch without mutating state."""

        if not re.fullmatch(r"coverage_epoch_[0-9a-f]{16}", coverage_epoch_id):
            raise ExecutionCoverageAdjudicationError("Invalid execution coverage epoch identity")
        matrices_root = self._matrix_directory(
            task_id,
            "coverage_matrix_0000000000000000",
        ).parent
        if not matrices_root.exists():
            return None
        return self._for_epoch_locked(
            task_id=task_id,
            coverage_epoch_id=coverage_epoch_id,
        )

    def locked_epoch(
        self,
        *,
        task_id: str,
        coverage_epoch_id: str,
    ) -> _CoverageMatrixFileLock:
        """Serialize unique matrix publication and recovery for one source epoch."""

        if not re.fullmatch(r"coverage_epoch_[0-9a-f]{16}", coverage_epoch_id):
            raise ExecutionCoverageAdjudicationError("Invalid execution coverage epoch identity")
        matrices_root = self._matrix_directory(
            task_id,
            "coverage_matrix_0000000000000000",
        ).parent
        try:
            matrices_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(matrices_root, 0o700)
        except OSError as error:
            raise ExecutionCoverageAdjudicationError(
                "Cannot prepare execution coverage matrix inventory"
            ) from error
        return _CoverageMatrixFileLock(matrices_root / f".{coverage_epoch_id}.lock")

    def _for_epoch_locked(
        self,
        *,
        task_id: str,
        coverage_epoch_id: str,
    ) -> ExecutionCoverageMatrixBundle | None:
        matrices_root = self._matrix_directory(
            task_id,
            "coverage_matrix_0000000000000000",
        ).parent
        try:
            candidates = sorted(
                path.name
                for path in matrices_root.iterdir()
                if path.is_dir() and _MATRIX_PATTERN.fullmatch(path.name)
            )
        except OSError as error:
            raise ExecutionCoverageAdjudicationError(
                "Cannot enumerate execution coverage matrix inventory"
            ) from error
        matching_ids: list[str] = []
        for matrix_id in candidates:
            matrix_path = matrices_root / matrix_id / "research_task_execution_coverage_matrix.json"
            try:
                _assert_no_symlink_components(matrix_path, root=self._root)
                _assert_private_regular_or_directory(matrix_path)
                matrix = _load_json_object_bytes(matrix_path.read_bytes())
            except (ExecutionCoverageEpochError, OSError) as error:
                raise ExecutionCoverageAdjudicationError(
                    "Coverage matrix inventory identity file failed verification"
                ) from error
            self._validate_schema(
                matrix,
                "research_task_execution_coverage_matrix.schema.json",
            )
            _validate_matrix_identity(matrix)
            if matrix["task_id"] != task_id or matrix["coverage_matrix_id"] != matrix_id:
                raise ExecutionCoverageAdjudicationError(
                    "Coverage matrix inventory identity differs from its path"
                )
            if matrix["coverage_epoch_id"] == coverage_epoch_id:
                matching_ids.append(matrix_id)
        if len(matching_ids) > 1:
            raise ExecutionCoverageAdjudicationError(
                "One source epoch has multiple immutable coverage matrices"
            )
        if not matching_ids:
            return None
        return self.load(
            task_id=task_id,
            coverage_matrix_id=matching_ids[0],
        )

    def _matrix_directory(self, task_id: str, matrix_id: str) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _MATRIX_PATTERN.fullmatch(matrix_id)
        ):
            raise ExecutionCoverageAdjudicationError("Invalid execution coverage matrix identity")
        candidate = self._root / task_id / "task_completion" / "coverage_matrices" / matrix_id
        try:
            _assert_no_symlink_components(candidate, root=self._root)
        except ExecutionCoverageEpochError as error:
            raise ExecutionCoverageAdjudicationError(
                "Coverage matrix path contains a symlink"
            ) from error
        path = candidate.resolve()
        if not path.is_relative_to(self._root):
            raise ExecutionCoverageAdjudicationError("Coverage matrix path escapes runs root")
        return path

    def _validate_schema(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise ExecutionCoverageAdjudicationError(
                f"Coverage adjudication payload failed {schema_name}"
            ) from error


def _derive_matrix(
    root: Path,
    *,
    epoch: ExecutionCoverageEpochBundle,
    evaluated_at_utc: str,
    producer_manifest_references: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    evaluated_at = _parse_utc(evaluated_at_utc)
    if evaluated_at < _parse_utc(str(epoch.epoch["captured_at_utc"])):
        raise ExecutionCoverageAdjudicationError(
            "Coverage evaluation time precedes its source epoch"
        )
    payload = epoch.epoch
    task_id = str(payload["task_id"])
    contract = _read_reference_json(root, payload["delivery_scope"]["contract_artifact"])
    if (
        contract.get("delivery_scope_contract_id") != payload["delivery_scope_contract_id"]
        or contract.get("delivery_scope_version") != payload["delivery_scope_version"]
    ):
        raise ExecutionCoverageAdjudicationError(
            "Coverage epoch contract content differs from its identity"
        )
    plans = {
        str(row["plan_id"]): ResearchPlanStore(root).load(
            task_id=task_id,
            plan_id=str(row["plan_id"]),
        )
        for row in payload["plan_lineage"]
    }
    head = plans[str(payload["head_plan_id"])]
    head_row = payload["plan_lineage"][-1]
    ledger_entries = _ledger_entries(root, payload)
    e2m_by_record = _e2m_index(payload)
    links: list[dict[str, Any]] = []
    scope_rows: list[dict[str, Any]] = []
    deferred_inference: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = []

    for scope in sorted(contract["scope_items"], key=lambda item: item["scope_item_id"]):
        nodes = _work_node_evidence(
            root,
            scope=scope,
            head=head,
            head_row=head_row,
            plans=plans,
            lineage_rows=payload["plan_lineage"],
        )
        assessments: list[dict[str, Any]] = []
        for binding in scope["expected_record_bindings"]:
            if binding["question_node_id"] != scope["question_node_id"]:
                raise ExecutionCoverageAdjudicationError(
                    "Expected record binding differs from its scope question node"
                )
            candidates = sorted(
                (
                    record
                    for record in ledger_entries
                    if record["claim_record_type"] == binding["claim_record_type"]
                ),
                key=lambda item: item["record_id"],
            )
            assessment = _empty_binding_assessment(binding, candidates)
            if binding["claim_record_type"] in {"INFERENCE", "HYPOTHESIS"}:
                deferred_inference.append((scope, assessment, candidates))
            else:
                for record in candidates:
                    link = _build_direct_link(
                        root,
                        epoch=epoch,
                        scope=scope,
                        binding=binding,
                        record=record,
                        work_nodes=nodes,
                        e2m_by_record=e2m_by_record,
                        linked_at_utc=evaluated_at_utc,
                        producer_manifest_references=producer_manifest_references,
                    )
                    if link is not None:
                        links.append(link)
                        _attach_link(assessment, link, e2m_by_record)
                _finish_binding_assessment(assessment, e2m_by_record=e2m_by_record)
            assessments.append(assessment)
        scope_rows.append(
            {
                "scope_item_id": scope["scope_item_id"],
                "question_node_id": scope["question_node_id"],
                "question": scope["question"],
                "priority": scope["priority"],
                "disposition": scope["disposition"],
                "required_for_completion": (
                    scope["priority"] == "REQUIRED" and scope["disposition"] == "INCLUDED"
                ),
                "required_capability_classes": list(scope["required_capability_classes"]),
                "work_node_evidence": nodes,
                "record_binding_assessments": assessments,
                "researcher_confirmation_required": scope["researcher_confirmation_required"],
                "judgement": "UNSATISFIED",
                "reason_codes": [],
                "next_actions": [],
            }
        )

    base_linked_ids = {
        str(link["record_id"])
        for link in links
        if link["claim_record_type"] in {"SOURCE_EVIDENCE", "UNANSWERED", "ANALYSIS_RESULT"}
    }
    for scope, assessment, candidates in deferred_inference:
        binding = {
            key: assessment[key]
            for key in (
                "claim_record_type",
                "producer_type",
                "question_node_id",
                "required_min_count",
                "join_fields",
            )
        }
        for record in candidates:
            link = _build_inference_link(
                root,
                epoch=epoch,
                scope=scope,
                binding=binding,
                record=record,
                ledger_entries=ledger_entries,
                linked_source_record_ids=base_linked_ids,
                e2m_by_record=e2m_by_record,
                linked_at_utc=evaluated_at_utc,
                producer_manifest_references=producer_manifest_references,
            )
            if link is not None:
                links.append(link)
                _attach_link(assessment, link, e2m_by_record)
        _finish_binding_assessment(assessment, e2m_by_record=e2m_by_record)

    link_by_id = {str(link["scope_record_link_id"]): link for link in links}
    if len(link_by_id) != len(links):
        raise ExecutionCoverageAdjudicationError(
            "Coverage adjudication derived duplicate ScopeRecordLink identity"
        )
    for row in scope_rows:
        _finish_scope_row(row)

    delivery_rows = [
        _delivery_row(
            root,
            delivery,
            scope_rows=scope_rows,
            links=tuple(links),
            ledger_entries=ledger_entries,
            epoch_payload=payload,
        )
        for delivery in sorted(
            contract["delivery_items"], key=lambda item: item["delivery_item_id"]
        )
    ]
    summary = _summary(scope_rows, delivery_rows)
    status = _matrix_status(
        scope_rows=scope_rows,
        delivery_rows=delivery_rows,
        head_runtime_status=str(head_row["runtime_status"]),
    )
    permissions = {
        "ready_for_complete_report_writing": status == "READY_FOR_COMPLETE_REPORT_WRITING",
        "ready_for_partial_report_writing": status == "READY_FOR_PARTIAL_REPORT_WRITING",
        "can_mark_research_task_complete": False,
        "hypothesis_validated": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    base = {
        "schema_version": "1.0.0",
        "coverage_matrix_id": "",
        "task_id": task_id,
        "coverage_epoch_id": payload["coverage_epoch_id"],
        "coverage_epoch_artifact": epoch.epoch_artifact,
        "coverage_epoch_artifact_index": epoch.artifact_index_artifact,
        "delivery_scope_contract_id": payload["delivery_scope_contract_id"],
        "delivery_scope_version": payload["delivery_scope_version"],
        "head_plan_id": payload["head_plan_id"],
        "head_plan_version": payload["head_plan_version"],
        "scope_rows": scope_rows,
        "delivery_rows": delivery_rows,
        "summary": summary,
        "status": status,
        "gaps": sorted(
            {
                f"scope:{row['scope_item_id']}:{reason}"
                for row in scope_rows
                for reason in row["reason_codes"]
                if row["judgement"] != "SATISFIED"
            }
            | {
                f"delivery:{row['delivery_item_id']}:{reason}"
                for row in delivery_rows
                for reason in row["reason_codes"]
                if row["judgement"] != "SATISFIED"
            }
        ),
        "evaluated_at_utc": evaluated_at_utc,
        "permissions": permissions,
    }
    matrix_id = _matrix_id(base)
    matrix_directory = root / task_id / "task_completion" / "coverage_matrices" / matrix_id
    link_references = {
        link_id: _artifact_reference(
            artifact_type="research_task_scope_record_link",
            relative_path=(matrix_directory / "scope_record_links" / f"{link_id}.json")
            .relative_to(root)
            .as_posix(),
            content=_canonical_json_bytes(link),
            media_type="application/json",
        )
        for link_id, link in sorted(link_by_id.items())
    }
    for row in scope_rows:
        for assessment in row["record_binding_assessments"]:
            assessment["scope_record_link_artifacts"] = [
                link_references[link_id] for link_id in assessment["scope_record_link_ids"]
            ]
    matrix = {**base, "coverage_matrix_id": matrix_id}
    _validate_matrix_identity(matrix)
    return matrix, tuple(link_by_id[key] for key in sorted(link_by_id))


def _derive_matrix_checked(
    root: Path,
    *,
    epoch: ExecutionCoverageEpochBundle,
    evaluated_at_utc: str,
    producer_manifest_references: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    try:
        return _derive_matrix(
            root,
            epoch=epoch,
            evaluated_at_utc=evaluated_at_utc,
            producer_manifest_references=producer_manifest_references,
        )
    except ExecutionCoverageAdjudicationError:
        raise
    except (
        AnalysisResultAdmissionError,
        AnalysisResultBundleError,
        ClaimAdmissionError,
        ClaimLedgerError,
        CrossSourceInferenceAdmissionError,
        EvidenceArtifactIntegrityError,
        EvidenceCertaintyError,
        ExecutionCoverageEpochError,
        ResearchPlanStoreError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        raise ExecutionCoverageAdjudicationError(
            "Coverage source record or producer terminal failed deep verification"
        ) from error


def _work_node_evidence(
    root: Path,
    *,
    scope: Mapping[str, Any],
    head: ResearchPlanGraph,
    head_row: Mapping[str, Any],
    plans: Mapping[str, ResearchPlanGraph],
    lineage_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    head_runtime = {str(item["work_node_id"]): item for item in head_row["work_nodes"]}
    required_classes = {str(item) for item in scope["required_capability_classes"]}
    candidates = [
        node
        for node in head.nodes
        if node.question_node_id == scope["question_node_id"]
        and (not required_classes or node.capability_class in required_classes)
    ]
    lineage_ids = [str(row["plan_id"]) for row in lineage_rows]
    output: list[dict[str, Any]] = []
    for node in sorted(candidates, key=lambda item: item.work_node_id):
        runtime = head_runtime.get(node.work_node_id)
        if runtime is None:
            raise ExecutionCoverageAdjudicationError(
                "Coverage epoch head runtime omitted a matching WorkNode"
            )
        completion_reference = runtime["completion_artifact"]
        completion: dict[str, Any] | None = None
        source_plan_id = runtime["completion_source_plan_id"]
        source_plan_version: int | None = None
        source_digest: str | None = None
        analysis_id: str | None = None
        if completion_reference is not None:
            completion = _read_reference_json(root, completion_reference)
            source_plan_id = str(completion["plan_id"])
            source_plan = plans.get(source_plan_id)
            if source_plan is None:
                raise ExecutionCoverageAdjudicationError(
                    "WorkNode completion source plan is absent from the epoch lineage"
                )
            source_node = next(
                (item for item in source_plan.nodes if item.work_node_id == node.work_node_id),
                None,
            )
            if source_node is None:
                raise ExecutionCoverageAdjudicationError(
                    "WorkNode completion source node is absent"
                )
            source_plan_version = int(completion["plan_version"])
            source_digest = _sha256_value(asdict(source_node))
            if source_digest != _sha256_value(asdict(node)):
                raise ExecutionCoverageAdjudicationError(
                    "WorkNode completion source differs from the current head WorkNode"
                )
            analysis_id = str(completion["analysis_id"])
            if (
                completion["question_node_id"] != scope["question_node_id"]
                or completion["scope_binding"]["scope_item_id"] != scope["scope_item_id"]
                or completion["outcome"] != "APPROVED"
            ):
                raise ExecutionCoverageAdjudicationError(
                    "WorkNode completion differs from the governing scope item"
                )
        completed = runtime["runtime_status"] == "COMPLETED" and completion_reference is not None
        reason_codes = (
            []
            if completed
            else ["APPROVED_ANALYSIS_COMPLETION_MISSING"]
            if runtime["runtime_status"] == "COMPLETED"
            else ["WORK_NODE_NOT_COMPLETED"]
        )
        output.append(
            {
                "work_node_id": node.work_node_id,
                "question_node_id": node.question_node_id,
                "capability_class": node.capability_class,
                "capability_id": node.capability_id,
                "capability_version": node.capability_version,
                "head_work_node_sha256": _sha256_value(asdict(node)),
                "runtime_status": runtime["runtime_status"],
                "source_plan_id": source_plan_id,
                "source_plan_version": source_plan_version,
                "source_work_node_sha256": source_digest,
                "lineage_plan_ids": (
                    lineage_ids[lineage_ids.index(str(source_plan_id)) :]
                    if source_plan_id in lineage_ids
                    else lineage_ids
                ),
                "completion_artifact": completion_reference,
                "analysis_id": analysis_id,
                "inherited_completion": bool(runtime["inherited_completion"]),
                "judgement": "SATISFIED" if completed else "UNSATISFIED",
                "reason_codes": reason_codes,
            }
        )
    return output


def _empty_binding_assessment(
    binding: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "claim_record_type": binding["claim_record_type"],
        "producer_type": binding["producer_type"],
        "question_node_id": binding["question_node_id"],
        "required_min_count": binding["required_min_count"],
        "join_fields": list(binding["join_fields"]),
        "candidate_record_ids": [item["record_id"] for item in candidates],
        "linked_record_ids": [],
        "scope_record_link_ids": [],
        "scope_record_link_artifacts": [],
        "matched_count": 0,
        "e2m_content_record_ids": [],
        "judgement": "UNSATISFIED",
        "reason_codes": [],
        "next_actions": [],
    }


def _build_direct_link(
    root: Path,
    *,
    epoch: ExecutionCoverageEpochBundle,
    scope: Mapping[str, Any],
    binding: Mapping[str, Any],
    record: Mapping[str, Any],
    work_nodes: Sequence[Mapping[str, Any]],
    e2m_by_record: Mapping[str, Mapping[str, Any]],
    linked_at_utc: str,
    producer_manifest_references: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any] | None:
    record_type = str(record["claim_record_type"])
    if record_type == "ANALYSIS_RESULT":
        if (
            binding["producer_type"] != "WORK_NODE_COMPLETION"
            or tuple(sorted(binding["join_fields"])) != _ANALYSIS_JOIN_FIELDS
        ):
            return None
        matching_nodes = [
            node
            for node in work_nodes
            if node["judgement"] == "SATISFIED"
            and node["analysis_id"] == record.get("source_analysis_id")
        ]
        if len(matching_nodes) != 1:
            return None
        node = matching_nodes[0]
        source = load_verified_analysis_result_bundle(
            runs_root=root,
            task_id=str(epoch.epoch["task_id"]),
            analysis_id=str(record["source_analysis_id"]),
        )
        if source["source_artifacts"] != record["source_artifacts"]:
            raise ExecutionCoverageAdjudicationError(
                "ANALYSIS_RESULT record sources differ from its verified Analysis bundle"
            )
        manifest, manifest_reference = _find_analysis_admission(
            root,
            task_id=str(epoch.epoch["task_id"]),
            record=record,
            producer_manifest_reference=(
                producer_manifest_references.get(str(record["record_id"]))
                if producer_manifest_references is not None
                else None
            ),
            scan_live=producer_manifest_references is None,
        )
        if manifest is None or manifest_reference is None:
            return None
        checks = [
            _join_check(
                "claim_record.source_analysis_id",
                record["source_analysis_id"],
                "work_node_completion.analysis_id",
                node["analysis_id"],
            ),
            _join_check(
                "claim_record.task_id",
                record["task_id"],
                "coverage_epoch.task_id",
                epoch.epoch["task_id"],
            ),
        ]
        proof = {
            "producer_type": "WORK_NODE_COMPLETION",
            "producer_manifest_artifact": manifest_reference,
            "work_node_completion_artifact": node["completion_artifact"],
            "source_plan_id": node["source_plan_id"],
            "source_plan_version": node["source_plan_version"],
            "work_node_id": node["work_node_id"],
            "analysis_id": node["analysis_id"],
            "certainty_workflow_id": None,
            "certainty_id": None,
            "pair_id": None,
            "paired_record_id": None,
            "upstream_record_ids": [],
        }
        policy = "ANALYSIS_RESULT_TO_WORK_NODE_COMPLETION_V1"
    elif record_type in {"SOURCE_EVIDENCE", "UNANSWERED"}:
        if (
            binding["producer_type"] != "CERTAINTY_WORKFLOW"
            or tuple(sorted(binding["join_fields"])) != _CERTAINTY_JOIN_FIELDS
        ):
            return None
        manifest, manifest_reference = _find_evidence_admission(
            root,
            task_id=str(epoch.epoch["task_id"]),
            record=record,
            producer_manifest_reference=(
                producer_manifest_references.get(str(record["record_id"]))
                if producer_manifest_references is not None
                else None
            ),
            scan_live=producer_manifest_references is None,
        )
        if manifest is None or manifest_reference is None:
            return None
        certainty_store = EvidenceCertaintyWorkflowStore(root)
        certainty = certainty_store.load_manifest(
            task_id=str(epoch.epoch["task_id"]),
            workflow_id=str(record["source_certainty_workflow_id"]),
            certainty_id=str(record["source_certainty_id"]),
        )
        packet = certainty_store.load_stage(
            task_id=str(epoch.epoch["task_id"]),
            workflow_id=str(record["source_certainty_workflow_id"]),
            artifact_type="evidence_certainty_packet",
        )
        if (
            certainty["workflow_id"] != record["source_certainty_workflow_id"]
            or certainty["certainty_id"] != record["source_certainty_id"]
            or certainty["target_claim"] != scope["question"]
            or packet["synthesis_target"] != record["scope"]
        ):
            return None
        checks = [
            _join_check(
                "claim_record.source_certainty_workflow_id",
                record["source_certainty_workflow_id"],
                "certainty_manifest.workflow_id",
                certainty["workflow_id"],
            ),
            _join_check(
                "claim_record.source_certainty_id",
                record["source_certainty_id"],
                "certainty_manifest.certainty_id",
                certainty["certainty_id"],
            ),
            _join_check(
                "scope_item.question",
                scope["question"],
                "certainty_manifest.target_claim",
                certainty["target_claim"],
            ),
            _join_check(
                "claim_record.scope",
                record["scope"],
                "certainty_packet.synthesis_target",
                packet["synthesis_target"],
            ),
        ]
        proof = {
            "producer_type": "CERTAINTY_WORKFLOW",
            "producer_manifest_artifact": manifest_reference,
            "work_node_completion_artifact": None,
            "source_plan_id": None,
            "source_plan_version": None,
            "work_node_id": None,
            "analysis_id": None,
            "certainty_workflow_id": certainty["workflow_id"],
            "certainty_id": certainty["certainty_id"],
            "pair_id": None,
            "paired_record_id": None,
            "upstream_record_ids": [],
        }
        policy = "CERTAINTY_RECORD_TO_SCOPE_V1"
    else:
        return None
    return _scope_record_link(
        epoch=epoch,
        scope=scope,
        binding=binding,
        record=record,
        join_policy_id=policy,
        join_checks=checks,
        producer_proof=proof,
        record_content_index=e2m_by_record.get(str(record["record_id"])),
        linked_at_utc=linked_at_utc,
    )


def _build_inference_link(
    root: Path,
    *,
    epoch: ExecutionCoverageEpochBundle,
    scope: Mapping[str, Any],
    binding: Mapping[str, Any],
    record: Mapping[str, Any],
    ledger_entries: Sequence[Mapping[str, Any]],
    linked_source_record_ids: set[str],
    e2m_by_record: Mapping[str, Mapping[str, Any]],
    linked_at_utc: str,
    producer_manifest_references: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, Any] | None:
    if (
        binding["producer_type"] != "INFERENCE_PAIR"
        or tuple(sorted(binding["join_fields"])) != _INFERENCE_JOIN_FIELDS
        or record["statement"] != scope["question"]
    ):
        return None
    pair = [item for item in ledger_entries if item.get("pair_id") == record.get("pair_id")]
    if len(pair) != 2 or {item["claim_record_type"] for item in pair} != {
        "INFERENCE",
        "HYPOTHESIS",
    }:
        raise ExecutionCoverageAdjudicationError(
            "Inference or hypothesis record lacks one exact atomic pair"
        )
    paired = next(item for item in pair if item["record_id"] != record["record_id"])
    upstream_ids = sorted(
        {str(item["claim_record_id"]) for item in record["source_scope_content_units"]}
    )
    if not upstream_ids or not set(upstream_ids).issubset(linked_source_record_ids):
        return None
    manifest, manifest_reference = _find_inference_admission(
        root,
        task_id=str(epoch.epoch["task_id"]),
        record=record,
        producer_manifest_reference=(
            producer_manifest_references.get(str(record["record_id"]))
            if producer_manifest_references is not None
            else None
        ),
        scan_live=producer_manifest_references is None,
    )
    if manifest is None or manifest_reference is None:
        return None
    checks = [
        _join_check(
            "claim_record.pair_id",
            record["pair_id"],
            "paired_claim_record.pair_id",
            paired["pair_id"],
        ),
        _join_check(
            "scope_item.question",
            scope["question"],
            "claim_record.statement",
            record["statement"],
        ),
        _join_check(
            "claim_record.source_scope_content_units.claim_record_id",
            upstream_ids,
            "scope_record_links.record_id",
            sorted(set(upstream_ids) & linked_source_record_ids),
        ),
    ]
    proof = {
        "producer_type": "INFERENCE_PAIR",
        "producer_manifest_artifact": manifest_reference,
        "work_node_completion_artifact": None,
        "source_plan_id": None,
        "source_plan_version": None,
        "work_node_id": None,
        "analysis_id": None,
        "certainty_workflow_id": None,
        "certainty_id": None,
        "pair_id": record["pair_id"],
        "paired_record_id": paired["record_id"],
        "upstream_record_ids": upstream_ids,
    }
    return _scope_record_link(
        epoch=epoch,
        scope=scope,
        binding=binding,
        record=record,
        join_policy_id="INFERENCE_PAIR_TO_LINKED_SOURCE_RECORDS_V1",
        join_checks=checks,
        producer_proof=proof,
        record_content_index=e2m_by_record.get(str(record["record_id"])),
        linked_at_utc=linked_at_utc,
    )


def _scope_record_link(
    *,
    epoch: ExecutionCoverageEpochBundle,
    scope: Mapping[str, Any],
    binding: Mapping[str, Any],
    record: Mapping[str, Any],
    join_policy_id: str,
    join_checks: Sequence[Mapping[str, Any]],
    producer_proof: Mapping[str, Any],
    record_content_index: Mapping[str, Any] | None,
    linked_at_utc: str,
) -> dict[str, Any]:
    base = {
        "schema_version": "1.0.0",
        "scope_record_link_id": "",
        "task_id": epoch.epoch["task_id"],
        "coverage_epoch_id": epoch.epoch["coverage_epoch_id"],
        "delivery_scope_contract_id": epoch.epoch["delivery_scope_contract_id"],
        "delivery_scope_version": epoch.epoch["delivery_scope_version"],
        "scope_item_id": scope["scope_item_id"],
        "question_node_id": scope["question_node_id"],
        "expected_record_binding": dict(binding),
        "claim_ledger_artifact": epoch.epoch["claim_ledger_artifact"],
        "record_id": record["record_id"],
        "claim_record_type": record["claim_record_type"],
        "record_sha256": _sha256_value(record),
        "join_policy_id": join_policy_id,
        "join_checks": list(join_checks),
        "producer_proof": dict(producer_proof),
        "record_content_index": (
            dict(record_content_index) if record_content_index is not None else None
        ),
        "linked_at_utc": linked_at_utc,
        "permissions": {
            "can_support_coverage_adjudication": True,
            "ready_for_complete_report_writing": False,
            "can_mark_research_task_complete": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    link = {**base, "scope_record_link_id": _link_id(base)}
    _validate_link_identity(link)
    return link


def _attach_link(
    assessment: dict[str, Any],
    link: Mapping[str, Any],
    e2m_by_record: Mapping[str, Mapping[str, Any]],
) -> None:
    record_id = str(link["record_id"])
    assessment["linked_record_ids"].append(record_id)
    assessment["scope_record_link_ids"].append(link["scope_record_link_id"])
    if record_id in e2m_by_record and _has_report_content(e2m_by_record[record_id]):
        assessment["e2m_content_record_ids"].append(record_id)


def _finish_binding_assessment(
    assessment: dict[str, Any],
    *,
    e2m_by_record: Mapping[str, Mapping[str, Any]],
) -> None:
    assessment["linked_record_ids"] = sorted(set(assessment["linked_record_ids"]))
    assessment["scope_record_link_ids"] = sorted(set(assessment["scope_record_link_ids"]))
    assessment["e2m_content_record_ids"] = sorted(set(assessment["e2m_content_record_ids"]))
    assessment["matched_count"] = len(assessment["linked_record_ids"])
    supported = _binding_policy_supported(assessment)
    required = int(assessment["required_min_count"])
    if not supported:
        assessment["judgement"] = "NOT_MACHINE_VERIFIABLE"
        assessment["reason_codes"] = ["UNSUPPORTED_JOIN_POLICY"]
        assessment["next_actions"] = ["CREATE_SUPPORTED_SCOPE_RECORD_LINK_POLICY"]
    elif assessment["matched_count"] < required:
        assessment["judgement"] = "PARTIAL" if assessment["candidate_record_ids"] else "UNSATISFIED"
        assessment["reason_codes"] = ["INSUFFICIENT_VERIFIED_RECORD_LINKS"]
        assessment["next_actions"] = ["ADMIT_AND_LINK_REQUIRED_CLAIM_RECORDS"]
    elif len(assessment["e2m_content_record_ids"]) < required:
        assessment["judgement"] = "PARTIAL"
        assessment["reason_codes"] = ["LINKED_RECORD_MISSING_FROM_E2M_CONTENT"]
        assessment["next_actions"] = ["ASSEMBLE_RECORD_INTO_APPROVED_E2M_REPORT"]
    else:
        assessment["judgement"] = "SATISFIED"
        assessment["reason_codes"] = []
        assessment["next_actions"] = []


def _finish_scope_row(row: dict[str, Any]) -> None:
    completed_classes = {
        item["capability_class"]
        for item in row["work_node_evidence"]
        if item["judgement"] == "SATISFIED"
    }
    required_classes_missing = bool(set(row["required_capability_classes"]) - completed_classes)
    incomplete_nodes = any(item["judgement"] != "SATISFIED" for item in row["work_node_evidence"])
    binding_judgements = [item["judgement"] for item in row["record_binding_assessments"]]
    if row["disposition"] == "EXCLUDED":
        row["judgement"] = "UNSATISFIED"
        row["reason_codes"] = ["EXCLUDED_BY_APPROVED_SCOPE"]
        row["next_actions"] = []
    elif not row["work_node_evidence"]:
        row["judgement"] = "UNSATISFIED"
        row["reason_codes"] = ["NO_MATCHING_WORK_NODE"]
        row["next_actions"] = ["REPLAN_WITH_REQUIRED_CAPABILITY"]
    elif required_classes_missing:
        row["judgement"] = "UNSATISFIED"
        row["reason_codes"] = ["REQUIRED_CAPABILITY_CLASS_NOT_COMPLETED"]
        row["next_actions"] = ["COMPLETE_OR_REPLAN_REQUIRED_CAPABILITY_CLASS"]
    elif incomplete_nodes:
        row["judgement"] = "UNSATISFIED"
        row["reason_codes"] = ["REQUIRED_WORK_NODE_NOT_COMPLETED"]
        row["next_actions"] = ["COMPLETE_OR_REPLAN_REQUIRED_WORK_NODE"]
    elif row["required_for_completion"] and not row["record_binding_assessments"]:
        row["judgement"] = "UNSATISFIED"
        row["reason_codes"] = ["NO_EXPECTED_RECORD_BINDING"]
        row["next_actions"] = ["ADD_REQUIRED_RECORD_BINDING_AND_REAPPROVE_SCOPE"]
    elif row["researcher_confirmation_required"]:
        row["judgement"] = "NOT_MACHINE_VERIFIABLE"
        row["reason_codes"] = ["RESEARCHER_CONFIRMATION_PENDING"]
        row["next_actions"] = ["OBTAIN_RESEARCHER_SCOPE_CONFIRMATION"]
    elif "NOT_MACHINE_VERIFIABLE" in binding_judgements:
        row["judgement"] = "NOT_MACHINE_VERIFIABLE"
        row["reason_codes"] = ["RECORD_BINDING_NOT_MACHINE_VERIFIABLE"]
        row["next_actions"] = sorted(
            {
                action
                for item in row["record_binding_assessments"]
                for action in item["next_actions"]
            }
        )
    elif any(item != "SATISFIED" for item in binding_judgements):
        row["judgement"] = "PARTIAL"
        row["reason_codes"] = ["RECORD_COVERAGE_INCOMPLETE"]
        row["next_actions"] = sorted(
            {
                action
                for item in row["record_binding_assessments"]
                for action in item["next_actions"]
            }
        )
    else:
        row["judgement"] = "SATISFIED"
        row["reason_codes"] = []
        row["next_actions"] = []


def _delivery_row(
    root: Path,
    delivery: Mapping[str, Any],
    *,
    scope_rows: Sequence[Mapping[str, Any]],
    links: Sequence[Mapping[str, Any]],
    ledger_entries: Sequence[Mapping[str, Any]],
    epoch_payload: Mapping[str, Any],
) -> dict[str, Any]:
    source_ids = {str(item) for item in delivery["source_scope_item_ids"]}
    sources = [row for row in scope_rows if row["scope_item_id"] in source_ids]
    source_links = [link for link in links if link["scope_item_id"] in source_ids]
    artifacts_by_scope: dict[str, list[dict[str, Any]]] = {}
    for source in sources:
        scope_id = str(source["scope_item_id"])
        artifacts_by_scope[scope_id] = _delivery_artifacts(
            root,
            sources=(source,),
            links=tuple(link for link in source_links if link["scope_item_id"] == scope_id),
            ledger_entries=ledger_entries,
            epoch_payload=epoch_payload,
        )
    unique_available: dict[tuple[str, str, str], dict[str, Any]] = {}
    for artifacts in artifacts_by_scope.values():
        for artifact in artifacts:
            unique_available[
                (
                    str(artifact["artifact_type"]),
                    str(artifact["relative_path"]),
                    str(artifact["sha256"]),
                )
            ] = artifact
    available_artifacts = [unique_available[key] for key in sorted(unique_available)]
    by_type: dict[str, list[dict[str, Any]]] = {}
    for artifact in available_artifacts:
        by_type.setdefault(str(artifact["artifact_type"]), []).append(artifact)
    artifact_assessments = []
    for artifact_type in delivery["required_artifact_types"]:
        proof = sorted(
            by_type.get(str(artifact_type), []),
            key=lambda item: (item["relative_path"], item["sha256"]),
        )
        artifact_assessments.append(
            {
                "artifact_type": artifact_type,
                "status": "PASS" if proof else "MISSING",
                "proof_artifacts": proof,
                "reason_code": ("EXACT_ARTIFACT_PRESENT" if proof else "REQUIRED_ARTIFACT_MISSING"),
            }
        )
    validator_assessments = [
        _validator_assessment(
            validator_id=str(validator_id),
            sources=sources,
            artifacts_by_scope=artifacts_by_scope,
        )
        for validator_id in delivery["required_validator_ids"]
    ]
    review_proofs = sorted(
        {
            (
                str(node["completion_artifact"]["relative_path"]),
                str(node["completion_artifact"]["sha256"]),
            ): dict(node["completion_artifact"])
            for source in sources
            for node in source["work_node_evidence"]
            if node["judgement"] == "SATISFIED" and node["completion_artifact"] is not None
        }.values(),
        key=lambda item: (item["relative_path"], item["sha256"]),
    )
    required_review_outcome = str(delivery["required_review_outcome"])
    review_pass = (
        required_review_outcome == "APPROVED"
        and bool(sources)
        and all(
            source["work_node_evidence"]
            and all(
                node["judgement"] == "SATISFIED" and node["completion_artifact"] is not None
                for node in source["work_node_evidence"]
            )
            for source in sources
        )
    )
    review_outcome_assessment = {
        "required_outcome": required_review_outcome,
        "status": "PASS" if review_pass else "FAIL",
        "proof_artifacts": review_proofs if review_pass else [],
        "reason_code": (
            "ALL_SOURCE_WORK_NODE_REVIEWS_APPROVED"
            if review_pass
            else "REQUIRED_APPROVED_REVIEW_MISSING"
        ),
    }
    binding_by_type: dict[str, list[Mapping[str, Any]]] = {}
    for source in sources:
        for binding in source["record_binding_assessments"]:
            binding_by_type.setdefault(str(binding["claim_record_type"]), []).append(binding)
    criteria = []
    for criterion in delivery["acceptance_criteria"]:
        kind = criterion["criterion_type"]
        target = str(criterion["target"])
        if kind == "ARTIFACT_PRESENT":
            observed: bool | int | None = bool(by_type.get(target))
            status = "PASS" if observed else "FAIL"
            reason = "EXACT_ARTIFACT_PRESENT" if observed else "ACCEPTANCE_ARTIFACT_MISSING"
        elif kind == "VALIDATOR_PASS":
            match = next(
                (item for item in validator_assessments if item["validator_id"] == target),
                None,
            )
            if match is None:
                observed = None
                status = "FAIL"
                reason = "ACCEPTANCE_VALIDATOR_NOT_REQUIRED"
            else:
                observed = match["status"] == "PASS"
                status = match["status"]
                reason = match["reason_code"]
        elif kind == "MINIMUM_COUNT":
            observed = _distinct_linked_record_count(binding_by_type.get(target, []))
            status = "PASS" if observed >= int(criterion["expected_value"]) else "FAIL"
            reason = "RECORD_MINIMUM_MET" if status == "PASS" else "RECORD_MINIMUM_NOT_MET"
        else:
            observed = None
            status = "NOT_MACHINE_VERIFIABLE"
            reason = "RESEARCHER_DELIVERY_CONFIRMATION_PENDING"
        criteria.append(
            {
                "criterion_id": criterion["criterion_id"],
                "criterion_type": kind,
                "target": target,
                "status": status,
                "observed_value": observed,
                "reason_code": reason,
            }
        )
    source_judgements = [str(item["judgement"]) for item in sources]
    machine_statuses = [
        review_outcome_assessment["status"],
        *[item["status"] for item in [*validator_assessments, *criteria]],
        *[item["status"] for item in artifact_assessments],
    ]
    if any(item == "UNSATISFIED" for item in source_judgements):
        judgement = "UNSATISFIED"
        reasons = ["SOURCE_SCOPE_UNSATISFIED"]
        actions = ["COMPLETE_SOURCE_SCOPE"]
    elif "NOT_MACHINE_VERIFIABLE" in source_judgements:
        judgement = "NOT_MACHINE_VERIFIABLE"
        reasons = ["SOURCE_SCOPE_NOT_MACHINE_VERIFIABLE"]
        actions = ["RESOLVE_SOURCE_SCOPE_RESEARCHER_OR_VALIDATOR_DECISION"]
    elif "NOT_MACHINE_VERIFIABLE" in machine_statuses or delivery["human_acceptance_required"]:
        judgement = "NOT_MACHINE_VERIFIABLE"
        reasons = ["DELIVERY_ACCEPTANCE_NOT_MACHINE_VERIFIABLE"]
        actions = ["PROVIDE_VERIFIABLE_VALIDATOR_RECEIPT_OR_RESEARCHER_CONFIRMATION"]
    elif "FAIL" in machine_statuses or "MISSING" in machine_statuses:
        judgement = "PARTIAL"
        reasons = ["DELIVERY_ACCEPTANCE_INCOMPLETE"]
        actions = ["PRODUCE_MISSING_DELIVERY_ARTIFACT_OR_RECORD"]
    elif any(item != "SATISFIED" for item in source_judgements):
        judgement = "PARTIAL"
        reasons = ["SOURCE_SCOPE_PARTIAL"]
        actions = ["COMPLETE_SOURCE_SCOPE_RECORD_AND_E2M_COVERAGE"]
    else:
        judgement = "SATISFIED"
        reasons = []
        actions = []
    return {
        "delivery_item_id": delivery["delivery_item_id"],
        "delivery_key": delivery["delivery_key"],
        "delivery_type": delivery["delivery_type"],
        "required_for_completion": delivery["required_for_task_completion"],
        "source_scope_item_ids": list(delivery["source_scope_item_ids"]),
        "artifact_assessments": artifact_assessments,
        "validator_assessments": validator_assessments,
        "review_outcome_assessment": review_outcome_assessment,
        "criterion_assessments": criteria,
        "human_acceptance_required": delivery["human_acceptance_required"],
        "judgement": judgement,
        "reason_codes": reasons,
        "next_actions": actions,
    }


def _distinct_linked_record_count(bindings: Sequence[Mapping[str, Any]]) -> int:
    return len({str(record_id) for item in bindings for record_id in item["linked_record_ids"]})


def _validator_assessment(
    *,
    validator_id: str,
    sources: Sequence[Mapping[str, Any]],
    artifacts_by_scope: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    proof: list[dict[str, Any]] = []
    expected_type = {
        "pca.analysis.scientific_review_validator": "analysis_final_manifest",
        "pca.analysis.artifact_integrity_validator": "analysis_final_artifact_index",
    }.get(validator_id)
    every_source_verified = bool(sources) and expected_type is not None
    for source in sources:
        source_completed = bool(source["work_node_evidence"]) and all(
            node["judgement"] == "SATISFIED" for node in source["work_node_evidence"]
        )
        matches = sorted(
            (
                dict(item)
                for item in artifacts_by_scope.get(str(source["scope_item_id"]), ())
                if item["artifact_type"] == expected_type
            ),
            key=lambda item: (item["relative_path"], item["sha256"]),
        )
        if not source_completed or not matches:
            every_source_verified = False
        else:
            proof.extend(matches)
    proof_by_identity = {(str(item["relative_path"]), str(item["sha256"])): item for item in proof}
    proof = [proof_by_identity[key] for key in sorted(proof_by_identity)]
    if every_source_verified:
        return {
            "validator_id": validator_id,
            "status": "PASS",
            "proof_artifacts": proof,
            "reason_code": "VALIDATOR_TERMINAL_PROOF_REVERIFIED",
        }
    if validator_id in _DIRECTLY_VERIFIABLE_VALIDATORS:
        return {
            "validator_id": validator_id,
            "status": "FAIL",
            "proof_artifacts": [],
            "reason_code": "VALIDATOR_TERMINAL_PROOF_MISSING",
        }
    return {
        "validator_id": validator_id,
        "status": "NOT_MACHINE_VERIFIABLE",
        "proof_artifacts": [],
        "reason_code": "NO_MACHINE_VERIFIABLE_VALIDATOR_RECEIPT",
    }


def _delivery_artifacts(
    root: Path,
    *,
    sources: Sequence[Mapping[str, Any]],
    links: Sequence[Mapping[str, Any]],
    ledger_entries: Sequence[Mapping[str, Any]],
    epoch_payload: Mapping[str, Any],
) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for source in sources:
        for node in source["work_node_evidence"]:
            completion_reference = node["completion_artifact"]
            if completion_reference is None:
                continue
            artifacts.append(dict(completion_reference))
            completion = _read_reference_json(root, completion_reference)
            for key in ("stage_manifest", "final_manifest", "final_artifact_index"):
                artifacts.append(dict(completion[key]))
    record_by_id = {str(item["record_id"]): item for item in ledger_entries}
    for link in links:
        artifacts.append(dict(link["producer_proof"]["producer_manifest_artifact"]))
        completion = link["producer_proof"]["work_node_completion_artifact"]
        if completion is not None:
            artifacts.append(dict(completion))
        record = record_by_id[str(link["record_id"])]
        artifacts.extend(dict(item) for item in record.get("source_artifacts", []))
    if links and epoch_payload["e2m_source"] is not None:
        for key in (
            "manifest_artifact",
            "report_json_artifact",
            "report_markdown_artifact",
            "source_ledger_artifact",
        ):
            artifacts.append(dict(epoch_payload["e2m_source"][key]))
    unique: dict[tuple[str, str, str], dict[str, Any]] = {}
    for artifact in artifacts:
        unique[
            (
                str(artifact["artifact_type"]),
                str(artifact["relative_path"]),
                str(artifact["sha256"]),
            )
        ] = artifact
    output = [unique[key] for key in sorted(unique)]
    for artifact in output:
        _resolve_reference(root, artifact)
    return output


def _summary(
    scope_rows: Sequence[Mapping[str, Any]],
    delivery_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    required_scopes = [row for row in scope_rows if row["required_for_completion"]]
    required_deliveries = [row for row in delivery_rows if row["required_for_completion"]]
    scope_counts = Counter(str(row["judgement"]) for row in scope_rows)
    delivery_counts = Counter(str(row["judgement"]) for row in delivery_rows)
    return {
        "required_scope_count": len(required_scopes),
        "satisfied_required_scope_count": sum(
            row["judgement"] == "SATISFIED" for row in required_scopes
        ),
        "required_delivery_count": len(required_deliveries),
        "satisfied_required_delivery_count": sum(
            row["judgement"] == "SATISFIED" for row in required_deliveries
        ),
        "scope_judgement_counts": {key: scope_counts[key] for key in _JUDGEMENTS},
        "delivery_judgement_counts": {key: delivery_counts[key] for key in _JUDGEMENTS},
    }


def _matrix_status(
    *,
    scope_rows: Sequence[Mapping[str, Any]],
    delivery_rows: Sequence[Mapping[str, Any]],
    head_runtime_status: str,
) -> str:
    if head_runtime_status == "BLOCKED":
        return "BLOCKED"
    required_scopes = [row for row in scope_rows if row["required_for_completion"]]
    required_deliveries = [row for row in delivery_rows if row["required_for_completion"]]
    if (
        required_scopes
        and required_deliveries
        and all(row["judgement"] == "SATISFIED" for row in [*required_scopes, *required_deliveries])
    ):
        return "READY_FOR_COMPLETE_REPORT_WRITING"
    progress = any(
        node["judgement"] == "SATISFIED" for row in scope_rows for node in row["work_node_evidence"]
    ) or any(
        binding["matched_count"] > 0
        for row in scope_rows
        for binding in row["record_binding_assessments"]
    )
    return "READY_FOR_PARTIAL_REPORT_WRITING" if progress else "REPLAN_REQUIRED"


def _ledger_entries(root: Path, epoch: Mapping[str, Any]) -> list[dict[str, Any]]:
    reference = epoch["claim_ledger_artifact"]
    if reference is None:
        return []
    try:
        snapshot = ClaimLedgerStore(root).load_reference(_evidence_reference(reference))
    except (ClaimLedgerError, EvidenceArtifactIntegrityError) as error:
        raise ExecutionCoverageAdjudicationError(
            "Coverage adjudication ClaimLedger failed verification"
        ) from error
    return sorted(
        (dict(item) for item in snapshot["entries"] if item["status"] == "ACTIVE"),
        key=lambda item: item["record_id"],
    )


def _e2m_index(epoch: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    source = epoch["e2m_source"]
    if source is None or epoch["e2m_matches_captured_ledger"] is not True:
        return {}
    return {str(item["record_id"]): dict(item) for item in source["record_content_index"]}


def _binding_policy_supported(binding: Mapping[str, Any]) -> bool:
    fields = tuple(sorted(str(item) for item in binding["join_fields"]))
    pair = (binding["claim_record_type"], binding["producer_type"])
    if pair == ("ANALYSIS_RESULT", "WORK_NODE_COMPLETION"):
        return fields == _ANALYSIS_JOIN_FIELDS
    if pair in {
        ("SOURCE_EVIDENCE", "CERTAINTY_WORKFLOW"),
        ("UNANSWERED", "CERTAINTY_WORKFLOW"),
    }:
        return fields == _CERTAINTY_JOIN_FIELDS
    if pair in {
        ("INFERENCE", "INFERENCE_PAIR"),
        ("HYPOTHESIS", "INFERENCE_PAIR"),
    }:
        return fields == _INFERENCE_JOIN_FIELDS
    return False


def _find_analysis_admission(
    root: Path,
    *,
    task_id: str,
    record: Mapping[str, Any],
    producer_manifest_reference: Mapping[str, Any] | None = None,
    scan_live: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    store = AnalysisResultAdmissionWorkflowStore(root)
    if producer_manifest_reference is not None:
        if producer_manifest_reference.get("artifact_type") != "analysis_result_admission_manifest":
            raise ExecutionCoverageAdjudicationError(
                "Frozen ANALYSIS_RESULT producer reference has the wrong Artifact type"
            )
        raw = _read_reference_json(root, producer_manifest_reference)
        if raw.get("claim_record") != dict(record):
            raise ExecutionCoverageAdjudicationError(
                "Frozen ANALYSIS_RESULT producer terminal differs from its record"
            )
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=str(raw["workflow_id"]),
            admission_id=str(raw["admission_id"]),
        )
        if manifest != raw:
            raise ExecutionCoverageAdjudicationError(
                "Frozen ANALYSIS_RESULT producer terminal is not canonical"
            )
        return manifest, dict(producer_manifest_reference)
    if not scan_live:
        return None, None
    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for workflow, result, path in _terminal_paths(
        root,
        task_id=task_id,
        workflow_pattern=_ANALYSIS_ADMISSION_WORKFLOW,
        result_pattern=_ANALYSIS_ADMISSION_RESULT,
        filename="analysis_result_admission_manifest.json",
    ):
        raw = _read_json_file(root, path)
        if raw.get("claim_record") != dict(record):
            continue
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=workflow,
            admission_id=result,
        )
        matches.append(
            (
                manifest,
                asdict(
                    store.reference(
                        path,
                        artifact_type="analysis_result_admission_manifest",
                    )
                ),
            )
        )
    return _unique_terminal(matches, label="ANALYSIS_RESULT")


def _find_evidence_admission(
    root: Path,
    *,
    task_id: str,
    record: Mapping[str, Any],
    producer_manifest_reference: Mapping[str, Any] | None = None,
    scan_live: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    store = ClaimAdmissionWorkflowStore(root)
    if producer_manifest_reference is not None:
        if producer_manifest_reference.get("artifact_type") != "claim_admission_manifest":
            raise ExecutionCoverageAdjudicationError(
                "Frozen evidence producer reference has the wrong Artifact type"
            )
        raw = _read_reference_json(root, producer_manifest_reference)
        if raw.get("claim_record") != dict(record):
            raise ExecutionCoverageAdjudicationError(
                "Frozen evidence producer terminal differs from its record"
            )
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=str(raw["workflow_id"]),
            admission_id=str(raw["admission_id"]),
        )
        if manifest != raw:
            raise ExecutionCoverageAdjudicationError(
                "Frozen evidence producer terminal is not canonical"
            )
        return manifest, dict(producer_manifest_reference)
    if not scan_live:
        return None, None
    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for workflow, result, path in _terminal_paths(
        root,
        task_id=task_id,
        workflow_pattern=_EVIDENCE_ADMISSION_WORKFLOW,
        result_pattern=_EVIDENCE_ADMISSION_RESULT,
        filename="claim_admission_manifest.json",
    ):
        raw = _read_json_file(root, path)
        if raw.get("claim_record") != dict(record):
            continue
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=workflow,
            admission_id=result,
        )
        matches.append(
            (
                manifest,
                asdict(store.reference(path, artifact_type="claim_admission_manifest")),
            )
        )
    return _unique_terminal(matches, label="SOURCE_EVIDENCE")


def _find_inference_admission(
    root: Path,
    *,
    task_id: str,
    record: Mapping[str, Any],
    producer_manifest_reference: Mapping[str, Any] | None = None,
    scan_live: bool = True,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    store = CrossSourceInferenceAdmissionStore(root)
    field = (
        "inference_record" if record["claim_record_type"] == "INFERENCE" else "hypothesis_record"
    )
    if producer_manifest_reference is not None:
        if (
            producer_manifest_reference.get("artifact_type")
            != "cross_source_inference_admission_manifest"
        ):
            raise ExecutionCoverageAdjudicationError(
                "Frozen inference producer reference has the wrong Artifact type"
            )
        raw = _read_reference_json(root, producer_manifest_reference)
        if raw.get(field) != dict(record):
            raise ExecutionCoverageAdjudicationError(
                "Frozen inference producer terminal differs from its record"
            )
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=str(raw["workflow_id"]),
            admission_id=str(raw["admission_id"]),
        )
        if manifest != raw:
            raise ExecutionCoverageAdjudicationError(
                "Frozen inference producer terminal is not canonical"
            )
        return manifest, dict(producer_manifest_reference)
    if not scan_live:
        return None, None
    matches: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for workflow, result, path in _terminal_paths(
        root,
        task_id=task_id,
        workflow_pattern=_INFERENCE_ADMISSION_WORKFLOW,
        result_pattern=_INFERENCE_ADMISSION_RESULT,
        filename="cross_source_inference_admission_manifest.json",
    ):
        raw = _read_json_file(root, path)
        if raw.get(field) != dict(record):
            continue
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=workflow,
            admission_id=result,
        )
        matches.append(
            (
                manifest,
                asdict(
                    store.reference(
                        path,
                        artifact_type="cross_source_inference_admission_manifest",
                    )
                ),
            )
        )
    return _unique_terminal(matches, label=str(record["claim_record_type"]))


def _terminal_paths(
    root: Path,
    *,
    task_id: str,
    workflow_pattern: re.Pattern[str],
    result_pattern: re.Pattern[str],
    filename: str,
) -> list[tuple[str, str, Path]]:
    workflows = root / task_id / "workflows"
    if not workflows.exists():
        return []
    output: list[tuple[str, str, Path]] = []
    for workflow_path in sorted(workflows.iterdir()):
        if not workflow_path.is_dir() or not workflow_pattern.fullmatch(workflow_path.name):
            continue
        final = workflow_path / "final"
        if not final.exists():
            continue
        for result_path in sorted(final.iterdir()):
            if not result_path.is_dir() or not result_pattern.fullmatch(result_path.name):
                continue
            path = result_path / filename
            if path.is_file():
                output.append((workflow_path.name, result_path.name, path))
    return output


def _unique_terminal(
    matches: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    label: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if len(matches) > 1:
        raise ExecutionCoverageAdjudicationError(
            f"{label} record has multiple producer terminal manifests"
        )
    return matches[0] if matches else (None, None)


def _matrix_artifact_index(
    matrix: Mapping[str, Any],
    *,
    link_references: Sequence[Mapping[str, Any]],
    matrix_reference: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": f"index_{matrix['coverage_matrix_id']}",
        "task_id": matrix["task_id"],
        "coverage_matrix_id": matrix["coverage_matrix_id"],
        "coverage_epoch_id": matrix["coverage_epoch_id"],
        "created_at_utc": matrix["evaluated_at_utc"],
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": sorted(_SENSITIVE_FIELD_NAMES),
        },
        "files": [
            matrix["coverage_epoch_artifact"],
            matrix["coverage_epoch_artifact_index"],
            *link_references,
            matrix_reference,
        ],
    }


def _validate_matrix_link_inventory(
    matrix: Mapping[str, Any],
    links: Sequence[Mapping[str, Any]],
) -> None:
    expected = sorted(
        str(link_id)
        for row in matrix["scope_rows"]
        for binding in row["record_binding_assessments"]
        for link_id in binding["scope_record_link_ids"]
    )
    actual = sorted(str(link["scope_record_link_id"]) for link in links)
    if expected != actual or len(actual) != len(set(actual)):
        raise ExecutionCoverageAdjudicationError(
            "Coverage matrix ScopeRecordLink inventory differs"
        )


def _matrix_id(matrix: Mapping[str, Any]) -> str:
    identity = json.loads(json.dumps(matrix))
    identity["coverage_matrix_id"] = ""
    for row in identity["scope_rows"]:
        for binding in row["record_binding_assessments"]:
            binding["scope_record_link_artifacts"] = []
    return f"coverage_matrix_{hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()[:16]}"


def _validate_matrix_identity(matrix: Mapping[str, Any]) -> None:
    matrix_id = str(matrix.get("coverage_matrix_id", ""))
    if not _MATRIX_PATTERN.fullmatch(matrix_id) or matrix_id != _matrix_id(matrix):
        raise ExecutionCoverageAdjudicationError(
            "Coverage matrix content does not match its immutable identity"
        )


def _link_id(link: Mapping[str, Any]) -> str:
    identity = json.loads(json.dumps(link))
    identity["scope_record_link_id"] = ""
    return f"scope_record_link_{hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()[:16]}"


def _validate_link_identity(link: Mapping[str, Any]) -> None:
    link_id = str(link.get("scope_record_link_id", ""))
    if not _LINK_PATTERN.fullmatch(link_id) or link_id != _link_id(link):
        raise ExecutionCoverageAdjudicationError(
            "ScopeRecordLink content does not match its immutable identity"
        )
    if any(not bool(item.get("exact_match")) for item in link["join_checks"]):
        raise ExecutionCoverageAdjudicationError("ScopeRecordLink contains a failed exact join")


def _join_check(
    left_path: str,
    left_value: Any,
    right_path: str,
    right_value: Any,
) -> dict[str, Any]:
    left = _sha256_value(left_value)
    right = _sha256_value(right_value)
    if left != right:
        raise ExecutionCoverageAdjudicationError(
            f"ScopeRecordLink exact join failed: {left_path} != {right_path}"
        )
    return {
        "left_path": left_path,
        "left_sha256": left,
        "right_path": right_path,
        "right_sha256": right,
        "exact_match": True,
    }


def _sha256_value(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _has_report_content(index: Mapping[str, Any]) -> bool:
    return bool(index["content_unit_ids"] or index["report_block_ids"])


def _read_reference_json(root: Path, reference: Mapping[str, Any]) -> dict[str, Any]:
    path = _resolve_reference(root, reference)
    if reference.get("media_type") != "application/json":
        raise ExecutionCoverageAdjudicationError("Expected a JSON Artifact reference")
    try:
        return _load_json_object_bytes(path.read_bytes())
    except OSError as error:
        raise ExecutionCoverageAdjudicationError("Cannot read referenced JSON Artifact") from error


def _resolve_reference(root: Path, reference: Mapping[str, Any]) -> Path:
    relative = Path(str(reference.get("relative_path", "")))
    if relative.is_absolute():
        raise ExecutionCoverageAdjudicationError("Artifact path must be relative")
    candidate = root / relative
    try:
        _assert_no_symlink_components(candidate, root=root)
    except ExecutionCoverageEpochError as error:
        raise ExecutionCoverageAdjudicationError(
            "Artifact reference path contains a symlink"
        ) from error
    path = candidate.resolve()
    if (
        not path.is_relative_to(root)
        or not path.is_file()
        or not _reference_matches(reference, path)
    ):
        raise ExecutionCoverageAdjudicationError("Artifact reference failed integrity verification")
    try:
        _assert_private_regular_or_directory(path)
    except ExecutionCoverageEpochError as error:
        raise ExecutionCoverageAdjudicationError(
            "Artifact reference is linked, shared, or not private"
        ) from error
    return path


def _read_json_file(root: Path, path: Path) -> dict[str, Any]:
    try:
        _assert_no_symlink_components(path, root=root)
        _assert_private_regular_or_directory(path)
        return _load_json_object_bytes(path.read_bytes())
    except ExecutionCoverageEpochError as error:
        raise ExecutionCoverageAdjudicationError(
            "Producer terminal manifest is linked, shared, or not private"
        ) from error
    except OSError as error:
        raise ExecutionCoverageAdjudicationError(
            "Cannot read producer terminal manifest"
        ) from error


def _load_json_object_bytes(content: bytes) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExecutionCoverageAdjudicationError("Artifact is not valid UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ExecutionCoverageAdjudicationError("Artifact JSON must be an object")
    return value


def _evidence_reference(raw: Mapping[str, Any]):
    from pca_research_agent.evidence.models import EvidenceArtifactReference

    return EvidenceArtifactReference(
        artifact_type=str(raw["artifact_type"]),
        relative_path=str(raw["relative_path"]),
        sha256=str(raw["sha256"]),
        byte_size=int(raw["byte_size"]),
        media_type=str(raw["media_type"]),
    )


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ExecutionCoverageAdjudicationError("Invalid UTC timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ExecutionCoverageAdjudicationError("Timestamp must use UTC offset")
    return parsed


def _utc_now(now: Callable[[], datetime]) -> datetime:
    value = now()
    if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
        raise ExecutionCoverageAdjudicationError("Coverage clock must return UTC")
    return value


class _CoverageMatrixFileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: BinaryIO | None = None

    def __enter__(self) -> Self:
        try:
            descriptor = os.open(
                self._path,
                os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                os.close(descriptor)
                raise ExecutionCoverageAdjudicationError(
                    "Coverage-matrix lock must be one regular file"
                )
            os.fchmod(descriptor, 0o600)
        except ExecutionCoverageAdjudicationError:
            raise
        except OSError as error:
            raise ExecutionCoverageAdjudicationError(
                "Cannot acquire coverage-matrix lock"
            ) from error
        self._handle = os.fdopen(descriptor, "r+b", closefd=True)
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        except OSError as error:
            self._handle.close()
            self._handle = None
            raise ExecutionCoverageAdjudicationError(
                "Cannot acquire coverage-matrix lock"
            ) from error
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
