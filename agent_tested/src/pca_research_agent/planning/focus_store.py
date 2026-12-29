"""Immutable persistence and recovery for approved focused-plan compilations."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistration,
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.capabilities.registry import (
    CapabilityRegistry,
    CapabilityRegistryError,
)
from pca_research_agent.planning.focus import (
    FocusedPlanCandidate,
    FocusedPlanCompilationResult,
    FocusedPlanCompiler,
    FocusedPlanError,
    FocusedPlanReviewReceipt,
    focused_plan_compilation_result_from_payloads,
    focused_plan_review_receipt_from_payload,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    SENSITIVE_FIELD_NAMES_V1,
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

FOCUSED_PLAN_COMPILATION_ID_PATTERN = re.compile(
    r"^focused_compilation_[0-9a-f]{16}$"
)
FOCUSED_PLAN_CANDIDATE_ID_PATTERN = re.compile(
    r"^focused_candidate_[0-9a-f]{16}$"
)
FOCUSED_PLAN_REVIEW_RECEIPT_ID_PATTERN = re.compile(
    r"^focused_review_[0-9a-f]{16}$"
)
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SENSITIVE_FIELD_NAMES_V1 = SENSITIVE_FIELD_NAMES_V1
_PAYLOAD_FILES = (
    (
        "candidate",
        "focused_plan_candidate.json",
        "focused_plan_candidate",
        "focused_plan_candidate.schema.json",
    ),
    (
        "review_receipt",
        "focused_plan_review_receipt.json",
        "focused_plan_review_receipt",
        "focused_plan_review_receipt.schema.json",
    ),
    (
        "researcher_decision",
        "focused_plan_researcher_decision.json",
        "focused_plan_researcher_decision",
        "focused_plan_researcher_decision.schema.json",
    ),
    (
        "plan",
        "research_plan_graph.json",
        "research_plan_graph",
        "research_plan_graph.schema.json",
    ),
    (
        "manifest",
        "focused_plan_compilation_manifest.json",
        "focused_plan_compilation_manifest",
        "focused_plan_compilation_manifest.schema.json",
    ),
    (
        "registry_snapshot",
        "focused_plan_registry_snapshot.json",
        "focused_plan_registry_snapshot",
        "focused_plan_registry_snapshot.schema.json",
    ),
)
_INDEX_FILENAME = "artifact_index.json"
_BUNDLE_FILENAMES = frozenset(
    [item[1] for item in _PAYLOAD_FILES] + [_INDEX_FILENAME]
)


class FocusedPlanCompilationStoreError(RuntimeError):
    """Raised when a focused compilation cannot be trusted or persisted."""


@dataclass(frozen=True, slots=True)
class FocusedPlanCandidateBundle:
    task_id: str
    focused_plan_candidate_id: str
    candidate: FocusedPlanCandidate
    artifact_index: dict[str, Any]
    candidate_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FocusedPlanReviewBundle:
    task_id: str
    focused_plan_candidate_id: str
    focused_plan_review_receipt_id: str
    review_receipt: FocusedPlanReviewReceipt
    artifact_index: dict[str, Any]
    review_receipt_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]
    source_candidate_artifact: dict[str, Any]
    source_candidate_index_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FocusedPlanCompilationBundle:
    task_id: str
    focused_plan_compilation_id: str
    result: FocusedPlanCompilationResult
    artifact_index: dict[str, Any]
    candidate_artifact: dict[str, Any]
    review_receipt_artifact: dict[str, Any]
    researcher_decision_artifact: dict[str, Any]
    plan_artifact: dict[str, Any]
    manifest_artifact: dict[str, Any]
    registry_snapshot_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]
    persisted_plan_artifact: dict[str, Any]
    registry_snapshot: dict[str, Any]


class FocusedPlanEntryStore:
    """Persist candidate and approved-review handoffs without resending payloads."""

    _CANDIDATE_FILENAME = "focused_plan_candidate.json"
    _CANDIDATE_DIRECTORY = "candidate"
    _REVIEWS_DIRECTORY = "reviews"
    _REVIEW_FILENAME = "focused_plan_review_receipt.json"

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        capability_registry = capability_registry or CapabilityRegistry()
        workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            capability_registry
        )
        self._compiler = FocusedPlanCompiler(
            self._runs_root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._schema_root = resource_root() / "schemas"
        self._now = now or (lambda: datetime.now(UTC))

    def persist_candidate(
        self,
        candidate: FocusedPlanCandidate,
    ) -> FocusedPlanCandidateBundle:
        try:
            self._compiler.verify_candidate(candidate)
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        task_id = candidate.task_id
        candidate_id = candidate.focused_plan_candidate_id
        _validate_candidate_identity(task_id, candidate_id)
        content = _canonical_json_bytes(candidate.to_dict())
        _reject_credentials(content)

        task_root = self._runs_root / task_id
        _assert_existing_directory(task_root, runs_root=self._runs_root)
        entries_root = task_root / "focused_plan_candidates"
        _ensure_private_directory(entries_root, runs_root=self._runs_root)
        target = entries_root / candidate_id
        candidate_target = target / self._CANDIDATE_DIRECTORY
        candidate_reference = _artifact_reference(
            artifact_type="focused_plan_candidate",
            relative_path=(candidate_target / self._CANDIDATE_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=content,
        )
        persisted_at = _runtime_timestamp(self._now)
        index = _candidate_artifact_index(
            candidate=candidate,
            persisted_at_utc=persisted_at,
            candidate_artifact=candidate_reference,
        )
        self._validate_schema(
            index,
            "focused_plan_candidate_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        with _FileLock(entries_root / ".focused_candidates.lock"):
            if target.exists():
                existing = self.load_candidate(
                    task_id=task_id,
                    focused_plan_candidate_id=candidate_id,
                )
                if existing.candidate.to_dict() != candidate.to_dict():
                    raise FocusedPlanCompilationStoreError(
                        "Focused-plan candidate ID collision"
                    )
                return existing
            staging = Path(
                tempfile.mkdtemp(
                    prefix=".focused_candidate_staging_",
                    dir=entries_root,
                )
            )
            os.chmod(staging, 0o700)
            try:
                candidate_staging = staging / self._CANDIDATE_DIRECTORY
                candidate_staging.mkdir(mode=0o700)
                _write_private(
                    candidate_staging / self._CANDIDATE_FILENAME,
                    content,
                )
                _write_private(candidate_staging / _INDEX_FILENAME, index_content)
                _fsync_directory(candidate_staging)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(entries_root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load_candidate(
                        task_id=task_id,
                        focused_plan_candidate_id=candidate_id,
                    )
                    if existing.candidate.to_dict() != candidate.to_dict():
                        raise FocusedPlanCompilationStoreError(
                            "Focused-plan candidate ID collision"
                        ) from error
                    return existing
                raise FocusedPlanCompilationStoreError(
                    "Cannot persist focused-plan candidate"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load_candidate(
            task_id=task_id,
            focused_plan_candidate_id=candidate_id,
        )

    def load_candidate(
        self,
        *,
        task_id: str,
        focused_plan_candidate_id: str,
    ) -> FocusedPlanCandidateBundle:
        _validate_candidate_identity(task_id, focused_plan_candidate_id)
        target = self._candidate_path(task_id, focused_plan_candidate_id)
        _assert_no_symlink_components(target, runs_root=self._runs_root)
        _assert_private_directory(target)
        try:
            parent_names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise FocusedPlanCompilationStoreError(
                "Cannot enumerate focused-plan candidate entry"
            ) from error
        if not parent_names.issubset(
            {self._CANDIDATE_DIRECTORY, self._REVIEWS_DIRECTORY}
        ) or self._CANDIDATE_DIRECTORY not in parent_names:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan candidate entry contains an unexpected item"
            )
        if self._REVIEWS_DIRECTORY in parent_names:
            _assert_private_directory(target / self._REVIEWS_DIRECTORY)

        candidate_root = target / self._CANDIDATE_DIRECTORY
        _assert_private_directory(candidate_root)
        self._assert_exact_names(
            candidate_root,
            {self._CANDIDATE_FILENAME, _INDEX_FILENAME},
            "candidate bundle",
        )
        payload, stored_content = _read_json_artifact(
            candidate_root / self._CANDIDATE_FILENAME
        )
        index, stored_index_content = _read_json_artifact(
            candidate_root / _INDEX_FILENAME
        )
        self._validate_schema(payload, "focused_plan_candidate.schema.json")
        self._validate_schema(
            index,
            "focused_plan_candidate_artifact_index.schema.json",
        )
        content = _canonical_json_bytes(payload)
        index_content = _canonical_json_bytes(index)
        if stored_content != content or stored_index_content != index_content:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan candidate bundle is not canonical JSON"
            )
        _reject_credentials(content)
        _reject_credentials(index_content)
        try:
            candidate = self._compiler.rebuild_candidate(payload)
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        if (
            candidate.task_id != task_id
            or candidate.focused_plan_candidate_id != focused_plan_candidate_id
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused-plan candidate identity does not match its path"
            )
        candidate_reference = _artifact_reference(
            artifact_type="focused_plan_candidate",
            relative_path=(candidate_root / self._CANDIDATE_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=content,
        )
        persisted_at = str(index["persisted_at_utc"])
        _validate_utc_datetime(persisted_at, "persisted_at_utc")
        expected_index = _candidate_artifact_index(
            candidate=candidate,
            persisted_at_utc=persisted_at,
            candidate_artifact=candidate_reference,
        )
        if index != expected_index:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan candidate Artifact Index failed integrity check"
            )
        index_reference = _artifact_reference(
            artifact_type="focused_plan_candidate_artifact_index",
            relative_path=(candidate_root / _INDEX_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=index_content,
        )
        return FocusedPlanCandidateBundle(
            task_id=task_id,
            focused_plan_candidate_id=focused_plan_candidate_id,
            candidate=candidate,
            artifact_index=index,
            candidate_artifact=candidate_reference,
            artifact_index_artifact=index_reference,
        )

    def persist_review(
        self,
        *,
        candidate: FocusedPlanCandidate,
        review_receipt: FocusedPlanReviewReceipt,
    ) -> FocusedPlanReviewBundle:
        candidate_bundle = self.load_candidate(
            task_id=candidate.task_id,
            focused_plan_candidate_id=candidate.focused_plan_candidate_id,
        )
        if candidate_bundle.candidate.to_dict() != candidate.to_dict():
            raise FocusedPlanCompilationStoreError(
                "Focused review candidate differs from immutable candidate"
            )
        try:
            self._compiler.verify_review_receipt(
                candidate=candidate_bundle.candidate,
                review_receipt=review_receipt,
            )
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        review_id = review_receipt.focused_plan_review_receipt_id
        _validate_review_identity(candidate.task_id, review_id)
        content = _canonical_json_bytes(review_receipt.to_dict())
        _reject_credentials(content)
        reviews_root = (
            self._candidate_path(candidate.task_id, candidate.focused_plan_candidate_id)
            / self._REVIEWS_DIRECTORY
        )
        _ensure_private_directory(reviews_root, runs_root=self._runs_root)
        target = reviews_root / review_id
        review_reference = _artifact_reference(
            artifact_type="focused_plan_review_receipt",
            relative_path=(target / self._REVIEW_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=content,
        )
        persisted_at = _runtime_timestamp(self._now)
        index = _review_artifact_index(
            task_id=candidate.task_id,
            candidate_id=candidate.focused_plan_candidate_id,
            review_receipt_id=review_id,
            persisted_at_utc=persisted_at,
            source_candidate_artifact=candidate_bundle.candidate_artifact,
            source_candidate_index_artifact=(
                candidate_bundle.artifact_index_artifact
            ),
            review_receipt_artifact=review_reference,
        )
        self._validate_schema(
            index,
            "focused_plan_review_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        with _FileLock(reviews_root / ".focused_reviews.lock"):
            if target.exists():
                existing = self.load_review(
                    task_id=candidate.task_id,
                    focused_plan_candidate_id=(
                        candidate.focused_plan_candidate_id
                    ),
                    focused_plan_review_receipt_id=review_id,
                )
                if existing.review_receipt.to_dict() != review_receipt.to_dict():
                    raise FocusedPlanCompilationStoreError(
                        "Focused-plan review receipt ID collision"
                    )
                return existing
            staging = Path(
                tempfile.mkdtemp(
                    prefix=".focused_review_staging_",
                    dir=reviews_root,
                )
            )
            os.chmod(staging, 0o700)
            try:
                _write_private(staging / self._REVIEW_FILENAME, content)
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(reviews_root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load_review(
                        task_id=candidate.task_id,
                        focused_plan_candidate_id=(
                            candidate.focused_plan_candidate_id
                        ),
                        focused_plan_review_receipt_id=review_id,
                    )
                    if existing.review_receipt.to_dict() != review_receipt.to_dict():
                        raise FocusedPlanCompilationStoreError(
                            "Focused-plan review receipt ID collision"
                        ) from error
                    return existing
                raise FocusedPlanCompilationStoreError(
                    "Cannot persist focused-plan review receipt"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load_review(
            task_id=candidate.task_id,
            focused_plan_candidate_id=candidate.focused_plan_candidate_id,
            focused_plan_review_receipt_id=review_id,
        )

    def load_review(
        self,
        *,
        task_id: str,
        focused_plan_candidate_id: str,
        focused_plan_review_receipt_id: str,
    ) -> FocusedPlanReviewBundle:
        _validate_candidate_identity(task_id, focused_plan_candidate_id)
        _validate_review_identity(task_id, focused_plan_review_receipt_id)
        candidate_bundle = self.load_candidate(
            task_id=task_id,
            focused_plan_candidate_id=focused_plan_candidate_id,
        )
        reviews_root = (
            self._candidate_path(task_id, focused_plan_candidate_id)
            / self._REVIEWS_DIRECTORY
        )
        _assert_no_symlink_components(reviews_root, runs_root=self._runs_root)
        _assert_private_directory(reviews_root)
        self._assert_review_inventory(reviews_root)
        target = reviews_root / focused_plan_review_receipt_id
        _assert_private_directory(target)
        self._assert_exact_names(
            target,
            {self._REVIEW_FILENAME, _INDEX_FILENAME},
            "review bundle",
        )
        payload, stored_content = _read_json_artifact(
            target / self._REVIEW_FILENAME
        )
        index, stored_index_content = _read_json_artifact(target / _INDEX_FILENAME)
        self._validate_schema(
            payload,
            "focused_plan_review_receipt.schema.json",
        )
        self._validate_schema(
            index,
            "focused_plan_review_artifact_index.schema.json",
        )
        content = _canonical_json_bytes(payload)
        index_content = _canonical_json_bytes(index)
        if stored_content != content or stored_index_content != index_content:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan review bundle is not canonical JSON"
            )
        _reject_credentials(content)
        _reject_credentials(index_content)
        try:
            review_receipt = focused_plan_review_receipt_from_payload(payload)
            self._compiler.verify_review_receipt(
                candidate=candidate_bundle.candidate,
                review_receipt=review_receipt,
            )
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        if review_receipt.focused_plan_review_receipt_id != (
            focused_plan_review_receipt_id
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused-plan review identity does not match its path"
            )
        review_reference = _artifact_reference(
            artifact_type="focused_plan_review_receipt",
            relative_path=(target / self._REVIEW_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=content,
        )
        persisted_at = str(index["persisted_at_utc"])
        _validate_utc_datetime(persisted_at, "persisted_at_utc")
        expected_index = _review_artifact_index(
            task_id=task_id,
            candidate_id=focused_plan_candidate_id,
            review_receipt_id=focused_plan_review_receipt_id,
            persisted_at_utc=persisted_at,
            source_candidate_artifact=candidate_bundle.candidate_artifact,
            source_candidate_index_artifact=(
                candidate_bundle.artifact_index_artifact
            ),
            review_receipt_artifact=review_reference,
        )
        if index != expected_index:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan review Artifact Index failed integrity check"
            )
        index_reference = _artifact_reference(
            artifact_type="focused_plan_review_artifact_index",
            relative_path=(target / _INDEX_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=index_content,
        )
        return FocusedPlanReviewBundle(
            task_id=task_id,
            focused_plan_candidate_id=focused_plan_candidate_id,
            focused_plan_review_receipt_id=focused_plan_review_receipt_id,
            review_receipt=review_receipt,
            artifact_index=index,
            review_receipt_artifact=review_reference,
            artifact_index_artifact=index_reference,
            source_candidate_artifact=candidate_bundle.candidate_artifact,
            source_candidate_index_artifact=(
                candidate_bundle.artifact_index_artifact
            ),
        )

    def _candidate_path(self, task_id: str, candidate_id: str) -> Path:
        return (
            self._runs_root
            / task_id
            / "focused_plan_candidates"
            / candidate_id
        )

    def _validate_schema(self, payload: Mapping[str, Any], name: str) -> None:
        try:
            schema = json.loads((self._schema_root / name).read_text())
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise FocusedPlanCompilationStoreError(
                f"Focused-plan payload failed schema validation: {name}"
            ) from error

    @staticmethod
    def _assert_exact_names(root: Path, expected: set[str], label: str) -> None:
        try:
            actual = {path.name for path in root.iterdir()}
        except OSError as error:
            raise FocusedPlanCompilationStoreError(
                f"Cannot enumerate focused-plan {label}"
            ) from error
        if actual != expected:
            raise FocusedPlanCompilationStoreError(
                f"Focused-plan {label} contains unindexed or missing files"
            )

    @staticmethod
    def _assert_review_inventory(reviews_root: Path) -> None:
        try:
            entries = tuple(reviews_root.iterdir())
        except OSError as error:
            raise FocusedPlanCompilationStoreError(
                "Cannot enumerate focused-plan review inventory"
            ) from error
        for entry in entries:
            if entry.name == ".focused_reviews.lock":
                continue
            if entry.name.startswith(".focused_review_staging_"):
                if entry.is_symlink() or not entry.is_dir():
                    raise FocusedPlanCompilationStoreError(
                        "Focused-plan review inventory contains unsafe staging"
                    )
                _assert_private_directory(entry)
                continue
            if (
                entry.is_symlink()
                or not entry.is_dir()
                or not FOCUSED_PLAN_REVIEW_RECEIPT_ID_PATTERN.fullmatch(entry.name)
            ):
                raise FocusedPlanCompilationStoreError(
                    "Focused-plan review inventory contains an unexpected entry"
                )


class FocusedPlanCompilationStore:
    """Persist one replay-verifiable focus result as a closed immutable bundle."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )
        self._compiler = FocusedPlanCompiler(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        self._plans = ResearchPlanStore(self._runs_root)
        self._schema_root = resource_root() / "schemas"
        self._now = now or (lambda: datetime.now(UTC))

    def persist(
        self,
        result: FocusedPlanCompilationResult,
    ) -> FocusedPlanCompilationBundle:
        try:
            self._compiler.verify_result(result)
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error

        task_id = result.manifest.task_id
        compilation_id = result.manifest.focused_plan_compilation_id
        _validate_identity(task_id, compilation_id)
        if result.candidate.task_id != task_id or result.plan.task_id != task_id:
            raise FocusedPlanCompilationStoreError(
                "Focused compilation task identity is inconsistent"
            )
        _assert_no_symlink_components(
            self._runs_root / task_id,
            runs_root=self._runs_root,
        )
        payloads = _result_payloads(result)
        payloads["registry_snapshot"] = self._capture_registry_snapshot(result)
        contents = {
            name: _canonical_json_bytes(payload)
            for name, payload in payloads.items()
        }
        for content in contents.values():
            _reject_credentials(content)
        persisted_plan_artifact = self._persist_or_verify_plan(result)
        target = self._bundle_path(task_id, compilation_id)
        file_references = [
            _artifact_reference(
                artifact_type=artifact_type,
                relative_path=(target / filename)
                .relative_to(self._runs_root)
                .as_posix(),
                content=contents[name],
            )
            for name, filename, artifact_type, _ in _PAYLOAD_FILES
        ]
        persisted_at = _runtime_timestamp(self._now)
        decided_at = result.researcher_decision.decided_at_utc
        _validate_utc_datetime(decided_at, "decided_at_utc")
        if _parse_datetime(persisted_at) < _parse_datetime(decided_at):
            raise FocusedPlanCompilationStoreError(
                "Focused compilation persistence predates researcher decision"
            )
        index = _artifact_index(
            result=result,
            persisted_at_utc=persisted_at,
            source_decomposition_bundle_artifact=(
                result.candidate.source_decomposition_bundle_artifact
            ),
            persisted_plan_artifact=persisted_plan_artifact,
            file_references=file_references,
        )
        self._validate_schema(
            index,
            "focused_plan_compilation_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        task_root = self._runs_root / task_id
        _assert_existing_directory(task_root, runs_root=self._runs_root)
        focus_root = task_root / "focused_plans"
        _ensure_private_directory(focus_root, runs_root=self._runs_root)
        with _FileLock(focus_root / ".focused_plans.lock"):
            if target.exists():
                existing = self.load(
                    task_id=task_id,
                    focused_plan_compilation_id=compilation_id,
                )
                _assert_same_result(existing.result, result)
                return existing
            existing_for_candidate = self._find_candidate_unlocked(
                task_id=task_id,
                focused_plan_candidate_id=(
                    result.candidate.focused_plan_candidate_id
                ),
                focus_root=focus_root,
            )
            if existing_for_candidate is not None:
                raise FocusedPlanCompilationStoreError(
                    "Focused candidate already has a different immutable compilation"
                )
            staging = Path(
                tempfile.mkdtemp(prefix=".focus_staging_", dir=focus_root)
            )
            os.chmod(staging, 0o700)
            try:
                for name, filename, _, _ in _PAYLOAD_FILES:
                    _write_private(staging / filename, contents[name])
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(focus_root)
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                    existing = self.load(
                        task_id=task_id,
                        focused_plan_compilation_id=compilation_id,
                    )
                    _assert_same_result(existing.result, result)
                    return existing
                raise FocusedPlanCompilationStoreError(
                    "Cannot persist focused-plan compilation"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return self.load(
            task_id=task_id,
            focused_plan_compilation_id=compilation_id,
        )

    def load(
        self,
        *,
        task_id: str,
        focused_plan_compilation_id: str,
    ) -> FocusedPlanCompilationBundle:
        _validate_identity(task_id, focused_plan_compilation_id)
        target = self._bundle_path(task_id, focused_plan_compilation_id)
        _assert_no_symlink_components(target, runs_root=self._runs_root)
        _assert_private_directory(target)
        try:
            actual_names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise FocusedPlanCompilationStoreError(
                "Cannot enumerate focused-plan compilation bundle"
            ) from error
        if actual_names != _BUNDLE_FILENAMES:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan bundle contains unindexed or missing files"
            )

        payloads: dict[str, dict[str, Any]] = {}
        stored_contents: dict[str, bytes] = {}
        for name, filename, _, schema_name in _PAYLOAD_FILES:
            payload, stored = _read_json_artifact(target / filename)
            payloads[name] = payload
            stored_contents[name] = stored
            self._validate_schema(payload, schema_name)
        index, stored_index_content = _read_json_artifact(
            target / _INDEX_FILENAME
        )
        self._validate_schema(
            index,
            "focused_plan_compilation_artifact_index.schema.json",
        )
        contents = {
            name: _canonical_json_bytes(payload)
            for name, payload in payloads.items()
        }
        index_content = _canonical_json_bytes(index)
        if any(stored_contents[name] != contents[name] for name in contents) or (
            stored_index_content != index_content
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused-plan bundle is not canonical JSON"
            )
        for content in (*contents.values(), index_content):
            _reject_credentials(content)

        try:
            result = focused_plan_compilation_result_from_payloads(
                candidate_payload=payloads["candidate"],
                review_receipt_payload=payloads["review_receipt"],
                researcher_decision_payload=payloads["researcher_decision"],
                plan_payload=payloads["plan"],
                manifest_payload=payloads["manifest"],
            )
            self._verify_against_snapshot(
                payloads["registry_snapshot"],
                result=result,
            )
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        if (
            result.manifest.task_id != task_id
            or result.candidate.task_id != task_id
            or result.plan.task_id != task_id
            or result.manifest.focused_plan_compilation_id
            != focused_plan_compilation_id
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused-plan bundle identity does not match its path"
            )

        persisted_plan_artifact = self._verify_persisted_plan(result)
        file_references = [
            _artifact_reference(
                artifact_type=artifact_type,
                relative_path=(target / filename)
                .relative_to(self._runs_root)
                .as_posix(),
                content=contents[name],
            )
            for name, filename, artifact_type, _ in _PAYLOAD_FILES
        ]
        persisted_at = str(index["persisted_at_utc"])
        _validate_utc_datetime(persisted_at, "persisted_at_utc")
        if _parse_datetime(persisted_at) < _parse_datetime(
            result.researcher_decision.decided_at_utc
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused compilation persistence predates researcher decision"
            )
        expected_index = _artifact_index(
            result=result,
            persisted_at_utc=persisted_at,
            source_decomposition_bundle_artifact=(
                result.candidate.source_decomposition_bundle_artifact
            ),
            persisted_plan_artifact=persisted_plan_artifact,
            file_references=file_references,
        )
        if index != expected_index:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan Artifact Index failed integrity check"
            )

        references = {item[0]: reference for item, reference in zip(
            _PAYLOAD_FILES,
            file_references,
            strict=True,
        )}
        index_reference = _artifact_reference(
            artifact_type="focused_plan_compilation_artifact_index",
            relative_path=(target / _INDEX_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=index_content,
        )
        return FocusedPlanCompilationBundle(
            task_id=task_id,
            focused_plan_compilation_id=focused_plan_compilation_id,
            result=result,
            artifact_index=index,
            candidate_artifact=references["candidate"],
            review_receipt_artifact=references["review_receipt"],
            researcher_decision_artifact=references["researcher_decision"],
            plan_artifact=references["plan"],
            manifest_artifact=references["manifest"],
            registry_snapshot_artifact=references["registry_snapshot"],
            artifact_index_artifact=index_reference,
            persisted_plan_artifact=persisted_plan_artifact,
            registry_snapshot=payloads["registry_snapshot"],
        )

    def verify_current(
        self,
        bundle: FocusedPlanCompilationBundle,
    ) -> FocusedPlanCompilationBundle:
        """Require the frozen compilation to remain executable in today's registries."""

        reloaded = self.load(
            task_id=bundle.task_id,
            focused_plan_compilation_id=bundle.focused_plan_compilation_id,
        )
        if (
            reloaded.result != bundle.result
            or reloaded.artifact_index != bundle.artifact_index
            or reloaded.artifact_index_artifact
            != bundle.artifact_index_artifact
        ):
            raise FocusedPlanCompilationStoreError(
                "Current verification input differs from immutable focused bundle"
            )
        try:
            self._compiler.verify_result(reloaded.result)
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        return reloaded

    def find_by_candidate(
        self,
        *,
        task_id: str,
        focused_plan_candidate_id: str,
    ) -> FocusedPlanCompilationBundle | None:
        """Recover the unique persisted result after a lost finalize response."""

        _validate_task_id(task_id)
        if not FOCUSED_PLAN_CANDIDATE_ID_PATTERN.fullmatch(
            focused_plan_candidate_id
        ):
            raise FocusedPlanCompilationStoreError(
                f"Invalid focused_plan_candidate_id; expected string matching {FOCUSED_PLAN_CANDIDATE_ID_PATTERN.pattern}; "
            "copy the ID returned by the preceding focused-plan step"
            )
        focus_root = self._runs_root / task_id / "focused_plans"
        _assert_no_symlink_components(focus_root, runs_root=self._runs_root)
        if not focus_root.exists():
            return None
        _assert_private_directory(focus_root)
        lock_path = focus_root / ".focused_plans.lock"
        if not lock_path.exists():
            try:
                has_entries = any(focus_root.iterdir())
            except OSError as error:
                raise FocusedPlanCompilationStoreError(
                    "Cannot inspect focused-plan recovery directory"
                ) from error
            if has_entries:
                raise FocusedPlanCompilationStoreError(
                    "Focused-plan recovery lock is absent"
                )
            return None
        with _FileLock(lock_path, create=False):
            return self._find_candidate_unlocked(
                task_id=task_id,
                focused_plan_candidate_id=focused_plan_candidate_id,
                focus_root=focus_root,
            )

    def _find_candidate_unlocked(
        self,
        *,
        task_id: str,
        focused_plan_candidate_id: str,
        focus_root: Path,
    ) -> FocusedPlanCompilationBundle | None:
        try:
            entries = tuple(focus_root.iterdir())
        except OSError as error:
            raise FocusedPlanCompilationStoreError(
                "Cannot enumerate focused-plan compilation inventory"
            ) from error
        matches: list[FocusedPlanCompilationBundle] = []
        for entry in entries:
            if entry.name == ".focused_plans.lock":
                continue
            if entry.name.startswith(".focus_staging_"):
                if entry.is_symlink() or not entry.is_dir():
                    raise FocusedPlanCompilationStoreError(
                        "Focused-plan inventory contains an unsafe staging entry"
                    )
                _assert_private_directory(entry)
                continue
            if (
                entry.is_symlink()
                or not entry.is_dir()
                or not FOCUSED_PLAN_COMPILATION_ID_PATTERN.fullmatch(entry.name)
            ):
                raise FocusedPlanCompilationStoreError(
                    "Focused-plan inventory contains an unexpected entry"
                )
            bundle = self.load(
                task_id=task_id,
                focused_plan_compilation_id=entry.name,
            )
            if (
                bundle.result.candidate.focused_plan_candidate_id
                == focused_plan_candidate_id
            ):
                matches.append(bundle)
        if len(matches) > 1:
            raise FocusedPlanCompilationStoreError(
                "Focused candidate has multiple persisted compilations"
            )
        return matches[0] if matches else None

    def _capture_registry_snapshot(
        self,
        result: FocusedPlanCompilationResult,
    ) -> dict[str, Any]:
        capability_sources = [
            _json_source(path)
            for path in sorted(self._capability_registry.registry_path.glob("*.json"))
        ]
        playbook_sources = [
            _json_source(path)
            for path in sorted(
                self._capability_registry.playbook_registry_path.glob("*.json")
            )
        ]
        policy_source = _json_source(
            self._capability_registry.selection_policy_registry_path
        )
        registrations: list[dict[str, Any]] = []
        selected_versions = sorted(
            {
                (item.capability_id, item.version)
                for item in result.candidate.selections
            }
        )
        try:
            for capability_id, version in selected_versions:
                registration = self._workflow_registry.by_capability(
                    capability_id,
                    version,
                )
                registrations.append(
                    {
                        "workflow_id": registration.workflow_id,
                        "workflow_version": registration.workflow_version,
                        "capability_id": registration.capability_id,
                        "capability_version": registration.capability_version,
                        "adapter": registration.adapter,
                    }
                )
        except AnalysisWorkflowRegistryError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        snapshot = {
            "schema_version": "1.0.0",
            "registry_version": self._capability_registry.registry_version,
            "selection_policy_registry_sha256": (
                self._capability_registry.selection_policy_registry_sha256
            ),
            "playbook_registry_sha256": (
                self._capability_registry.playbook_registry_sha256
            ),
            "capability_registry_files": capability_sources,
            "selection_policy_registry_file": policy_source,
            "research_playbook_files": playbook_sources,
            "analysis_workflow_registrations": registrations,
        }
        self._validate_schema(
            snapshot,
            "focused_plan_registry_snapshot.schema.json",
        )
        self._verify_against_snapshot(snapshot, result=result)
        return snapshot

    def _verify_against_snapshot(
        self,
        snapshot: Mapping[str, Any],
        *,
        result: FocusedPlanCompilationResult,
    ) -> None:
        self._validate_schema(
            snapshot,
            "focused_plan_registry_snapshot.schema.json",
        )
        _validate_registry_snapshot_sources(snapshot)
        if (
            snapshot["registry_version"] != result.candidate.registry_version
            or snapshot["selection_policy_registry_sha256"]
            != result.candidate.selection_policy_registry_sha256
            or snapshot["playbook_registry_sha256"]
            != result.candidate.playbook_registry_sha256
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused Registry snapshot identity differs from candidate"
            )
        expected_workflows = {
            (item.capability_id, item.version)
            for item in result.candidate.selections
        }
        actual_workflows = {
            (str(item["capability_id"]), str(item["capability_version"]))
            for item in snapshot["analysis_workflow_registrations"]
        }
        if (
            len(actual_workflows)
            != len(snapshot["analysis_workflow_registrations"])
            or actual_workflows != expected_workflows
        ):
            raise FocusedPlanCompilationStoreError(
                "Focused workflow snapshot differs from exact selections"
            )
        try:
            with tempfile.TemporaryDirectory(
                prefix="pca_focused_registry_"
            ) as temp_dir:
                root = Path(temp_dir)
                capability_root = root / "capabilities"
                policy_root = root / "capability_policies"
                playbook_root = root / "research_playbooks"
                for directory in (capability_root, policy_root, playbook_root):
                    directory.mkdir(mode=0o700)
                for source in snapshot["capability_registry_files"]:
                    _write_private(
                        capability_root / source["filename"],
                        _canonical_json_bytes(source["content"]),
                    )
                policy_source = snapshot["selection_policy_registry_file"]
                policy_path = policy_root / policy_source["filename"]
                _write_private(
                    policy_path,
                    _canonical_json_bytes(policy_source["content"]),
                )
                for source in snapshot["research_playbook_files"]:
                    _write_private(
                        playbook_root / source["filename"],
                        _canonical_json_bytes(source["content"]),
                    )
                frozen_registry = CapabilityRegistry(
                    capability_root,
                    playbook_registry_path=playbook_root,
                    selection_policy_registry_path=policy_path,
                )
                frozen_workflows = _FrozenAnalysisWorkflowRegistry(
                    snapshot["analysis_workflow_registrations"],
                    capability_registry=frozen_registry,
                )
                if (
                    frozen_registry.registry_version
                    != snapshot["registry_version"]
                    or frozen_registry.selection_policy_registry_sha256
                    != snapshot["selection_policy_registry_sha256"]
                    or frozen_registry.playbook_registry_sha256
                    != snapshot["playbook_registry_sha256"]
                ):
                    raise FocusedPlanCompilationStoreError(
                        "Focused Registry snapshot digest failed integrity check"
                    )
                FocusedPlanCompiler(
                    self._runs_root,
                    capability_registry=frozen_registry,
                    workflow_registry=frozen_workflows,
                ).verify_result(result)
        except FocusedPlanError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        except (
            CapabilityRegistryError,
            AnalysisWorkflowRegistryError,
            OSError,
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise FocusedPlanCompilationStoreError(
                "Focused Registry snapshot cannot be reconstructed"
            ) from error

    def _persist_or_verify_plan(
        self,
        result: FocusedPlanCompilationResult,
    ) -> dict[str, Any]:
        try:
            self._plans.persist(result.plan)
        except ResearchPlanStoreError as error:
            plan_path = self._plan_path(result.plan.task_id, result.plan.plan_id)
            if not plan_path.exists():
                raise FocusedPlanCompilationStoreError(str(error)) from error
        reference = self._verify_persisted_plan(result)
        plan_path = self._plan_path(result.plan.task_id, result.plan.plan_id)
        plan_bundle = plan_path.parent
        plans_root = plan_bundle.parent
        task_root = plans_root.parent
        _fsync_regular_file(plan_path)
        _fsync_regular_file(plan_bundle / "artifact_index.json")
        _fsync_directory(plan_bundle)
        _fsync_directory(plans_root)
        _fsync_directory(task_root)
        return reference

    def _verify_persisted_plan(
        self,
        result: FocusedPlanCompilationResult,
    ) -> dict[str, Any]:
        try:
            stored_plan = self._plans.load(
                task_id=result.plan.task_id,
                plan_id=result.plan.plan_id,
            )
        except ResearchPlanStoreError as error:
            raise FocusedPlanCompilationStoreError(str(error)) from error
        if stored_plan.to_dict() != result.plan.to_dict():
            raise FocusedPlanCompilationStoreError(
                "Persisted ResearchPlanGraph differs from focused compilation"
            )
        plan_path = self._plan_path(result.plan.task_id, result.plan.plan_id)
        _assert_no_symlink_components(plan_path, runs_root=self._runs_root)
        payload, stored_content = _read_json_artifact(plan_path)
        expected_content = _canonical_json_bytes(result.plan.to_dict())
        if payload != result.plan.to_dict() or stored_content != expected_content:
            raise FocusedPlanCompilationStoreError(
                "Persisted ResearchPlanGraph is not the canonical focused plan"
            )
        return _artifact_reference(
            artifact_type="research_plan_graph",
            relative_path=plan_path.relative_to(self._runs_root).as_posix(),
            content=stored_content,
        )

    def _validate_schema(
        self,
        payload: Mapping[str, Any],
        schema_name: str,
    ) -> None:
        try:
            schema = json.loads(
                (self._schema_root / schema_name).read_text(encoding="utf-8")
            )
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (
            OSError,
            json.JSONDecodeError,
            RecursionError,
            SchemaError,
            ValidationError,
        ) as error:
            raise FocusedPlanCompilationStoreError(
                f"Focused-plan bundle failed schema validation: {schema_name}"
            ) from error

    def _bundle_path(self, task_id: str, compilation_id: str) -> Path:
        target = (
            self._runs_root
            / task_id
            / "focused_plans"
            / compilation_id
        )
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan bundle path escapes runs root"
            ) from error
        return target

    def _plan_path(self, task_id: str, plan_id: str) -> Path:
        target = (
            self._runs_root
            / task_id
            / "plans"
            / plan_id
            / "research_plan_graph.json"
        )
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise FocusedPlanCompilationStoreError(
                "Focused plan path escapes runs root"
            ) from error
        return target


class _FrozenAnalysisWorkflowRegistry:
    def __init__(
        self,
        registrations: list[Mapping[str, Any]],
        *,
        capability_registry: CapabilityRegistry,
    ) -> None:
        descriptors = {
            (item.capability_id, item.version): item
            for item in capability_registry.capabilities()
        }
        rebuilt: list[AnalysisWorkflowRegistration] = []
        keys: set[tuple[str, str]] = set()
        for item in registrations:
            key = (str(item["capability_id"]), str(item["capability_version"]))
            descriptor = descriptors.get(key)
            if key in keys or descriptor is None:
                raise AnalysisWorkflowRegistryError(
                    "Frozen workflow registration identity is invalid"
                )
            keys.add(key)
            adapter = str(item["adapter"])
            if (
                descriptor.adapter != adapter
                or str(item["workflow_id"]) != key[0]
                or str(item["workflow_version"]) != key[1]
            ):
                raise AnalysisWorkflowRegistryError(
                    "Frozen workflow identity differs from Capability snapshot"
                )
            rebuilt.append(
                AnalysisWorkflowRegistration(
                    cli_name=f"frozen:{key[0]}@{key[1]}",
                    workflow_id=str(item["workflow_id"]),
                    workflow_version=str(item["workflow_version"]),
                    capability_id=key[0],
                    capability_version=key[1],
                    adapter=adapter,
                    factory=lambda: None,
                )
            )
        self._registrations = tuple(rebuilt)

    def by_capability(
        self,
        capability_id: str,
        capability_version: str,
    ) -> AnalysisWorkflowRegistration:
        matches = [
            item
            for item in self._registrations
            if item.capability_id == capability_id
            and item.capability_version == capability_version
        ]
        if len(matches) != 1:
            raise AnalysisWorkflowRegistryError(
                "No unique frozen workflow registration for "
                f"{capability_id}@{capability_version}"
            )
        return matches[0]


def _json_source(path: Path) -> dict[str, Any]:
    payload = _read_registry_json_source(path)
    content = _canonical_json_bytes(payload)
    return {
        "filename": path.name,
        "sha256": _sha256(content),
        "content": payload,
    }


def _read_registry_json_source(path: Path) -> dict[str, Any]:
    if path.is_symlink():
        raise FocusedPlanCompilationStoreError(
            "Focused Registry source must not be a symlink"
        )
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise FocusedPlanCompilationStoreError(
                "Focused Registry source must be a regular file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            payload = json.loads(handle.read().decode("utf-8"))
    except FocusedPlanCompilationStoreError:
        raise
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
    ) as error:
        raise FocusedPlanCompilationStoreError(
            f"Cannot read Focused Registry source: {path.name}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict):
        raise FocusedPlanCompilationStoreError(
            f"Focused Registry source must be an object: {path.name}"
        )
    return payload


def _validate_registry_snapshot_sources(snapshot: Mapping[str, Any]) -> None:
    groups = (
        ("capability_registry_files", snapshot["capability_registry_files"]),
        ("research_playbook_files", snapshot["research_playbook_files"]),
    )
    for label, sources in groups:
        names = [str(item["filename"]) for item in sources]
        if len(names) != len(set(names)):
            raise FocusedPlanCompilationStoreError(
                f"Focused Registry snapshot repeats a {label} filename"
            )
        for source in sources:
            if source["sha256"] != _sha256(
                _canonical_json_bytes(source["content"])
            ):
                raise FocusedPlanCompilationStoreError(
                    "Focused Registry snapshot source digest is invalid"
                )
    capability_names = {
        str(item["filename"])
        for item in snapshot["capability_registry_files"]
    }
    if "classes.json" not in capability_names:
        raise FocusedPlanCompilationStoreError(
            "Focused Registry snapshot lacks classes.json"
        )
    policy = snapshot["selection_policy_registry_file"]
    if policy["sha256"] != _sha256(
        _canonical_json_bytes(policy["content"])
    ):
        raise FocusedPlanCompilationStoreError(
            "Focused selection-policy snapshot digest is invalid"
        )


def _result_payloads(
    result: FocusedPlanCompilationResult,
) -> dict[str, dict[str, Any]]:
    return {
        "candidate": _json_object(result.candidate.to_dict()),
        "review_receipt": _json_object(result.review_receipt.to_dict()),
        "researcher_decision": _json_object(
            result.researcher_decision.to_dict()
        ),
        "plan": _json_object(result.plan.to_dict()),
        "manifest": _json_object(result.manifest.to_dict()),
    }


def _assert_same_result(
    stored: FocusedPlanCompilationResult,
    submitted: FocusedPlanCompilationResult,
) -> None:
    if _result_payloads(stored) != _result_payloads(submitted):
        raise FocusedPlanCompilationStoreError(
            "Focused-plan compilation ID collision"
        )


def _artifact_index(
    *,
    result: FocusedPlanCompilationResult,
    persisted_at_utc: str,
    source_decomposition_bundle_artifact: Mapping[str, Any],
    persisted_plan_artifact: Mapping[str, Any],
    file_references: list[dict[str, Any]],
) -> dict[str, Any]:
    identity = {
        "task_id": result.manifest.task_id,
        "focused_plan_compilation_id": (
            result.manifest.focused_plan_compilation_id
        ),
        "persisted_at_utc": persisted_at_utc,
        "source_decomposition_bundle_artifact": dict(
            source_decomposition_bundle_artifact
        ),
        "persisted_plan_artifact": dict(persisted_plan_artifact),
        "files": file_references,
    }
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": (
            "focused_compilation_index_"
            f"{_sha256(_canonical_json_bytes(identity))[:16]}"
        ),
        "task_id": result.manifest.task_id,
        "focused_plan_compilation_id": (
            result.manifest.focused_plan_compilation_id
        ),
        "focused_plan_candidate_id": (
            result.candidate.focused_plan_candidate_id
        ),
        "plan_id": result.plan.plan_id,
        "status": result.manifest.status,
        "persisted_at_utc": persisted_at_utc,
        "source_decomposition_bundle_artifact": dict(
            source_decomposition_bundle_artifact
        ),
        "persisted_plan_artifact": dict(persisted_plan_artifact),
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": list(_SENSITIVE_FIELD_NAMES_V1),
        },
        "files": file_references,
    }


def _candidate_artifact_index(
    *,
    candidate: FocusedPlanCandidate,
    persisted_at_utc: str,
    candidate_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    identity = {
        "task_id": candidate.task_id,
        "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
        "persisted_at_utc": persisted_at_utc,
        "source_decomposition_bundle_artifact": dict(
            candidate.source_decomposition_bundle_artifact
        ),
        "files": [dict(candidate_artifact)],
    }
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": (
            "focused_candidate_index_"
            f"{_sha256(_canonical_json_bytes(identity))[:16]}"
        ),
        "task_id": candidate.task_id,
        "focused_plan_candidate_id": candidate.focused_plan_candidate_id,
        "status": candidate.status,
        "persisted_at_utc": persisted_at_utc,
        "source_decomposition_bundle_artifact": dict(
            candidate.source_decomposition_bundle_artifact
        ),
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": list(_SENSITIVE_FIELD_NAMES_V1),
        },
        "files": [dict(candidate_artifact)],
    }


def _review_artifact_index(
    *,
    task_id: str,
    candidate_id: str,
    review_receipt_id: str,
    persisted_at_utc: str,
    source_candidate_artifact: Mapping[str, Any],
    source_candidate_index_artifact: Mapping[str, Any],
    review_receipt_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    identity = {
        "task_id": task_id,
        "focused_plan_candidate_id": candidate_id,
        "focused_plan_review_receipt_id": review_receipt_id,
        "persisted_at_utc": persisted_at_utc,
        "source_candidate_artifact": dict(source_candidate_artifact),
        "source_candidate_index_artifact": dict(
            source_candidate_index_artifact
        ),
        "files": [dict(review_receipt_artifact)],
    }
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": (
            "focused_review_index_"
            f"{_sha256(_canonical_json_bytes(identity))[:16]}"
        ),
        "task_id": task_id,
        "focused_plan_candidate_id": candidate_id,
        "focused_plan_review_receipt_id": review_receipt_id,
        "status": "APPROVED",
        "persisted_at_utc": persisted_at_utc,
        "source_candidate_artifact": dict(source_candidate_artifact),
        "source_candidate_index_artifact": dict(
            source_candidate_index_artifact
        ),
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": list(_SENSITIVE_FIELD_NAMES_V1),
        },
        "files": [dict(review_receipt_artifact)],
    }


def _artifact_reference(
    *,
    artifact_type: str,
    relative_path: str,
    content: bytes,
) -> dict[str, Any]:
    return artifact_reference(
        artifact_type=artifact_type,
        relative_path=relative_path,
        content=content,
    )


def _validate_identity(task_id: str, compilation_id: str) -> None:
    _validate_task_id(task_id)
    if not FOCUSED_PLAN_COMPILATION_ID_PATTERN.fullmatch(compilation_id):
        raise FocusedPlanCompilationStoreError(
            f"Invalid focused_plan_compilation_id; expected string matching {FOCUSED_PLAN_COMPILATION_ID_PATTERN.pattern}; "
            "copy the ID returned by the preceding focused-plan step"
        )


def _validate_candidate_identity(task_id: str, candidate_id: str) -> None:
    _validate_task_id(task_id)
    if not FOCUSED_PLAN_CANDIDATE_ID_PATTERN.fullmatch(candidate_id):
        raise FocusedPlanCompilationStoreError(
            f"Invalid focused_plan_candidate_id; expected string matching {FOCUSED_PLAN_CANDIDATE_ID_PATTERN.pattern}; "
            "copy the ID returned by the preceding focused-plan step"
        )


def _validate_review_identity(task_id: str, review_receipt_id: str) -> None:
    _validate_task_id(task_id)
    if not FOCUSED_PLAN_REVIEW_RECEIPT_ID_PATTERN.fullmatch(review_receipt_id):
        raise FocusedPlanCompilationStoreError(
            f"Invalid focused_plan_review_receipt_id; expected string matching {FOCUSED_PLAN_REVIEW_RECEIPT_ID_PATTERN.pattern}; "
            "copy the ID returned by the preceding focused-plan step"
        )


def _validate_task_id(task_id: str) -> None:
    if (
        not _TASK_ID_PATTERN.fullmatch(task_id)
        or task_id in {".", ".."}
        or ".." in task_id
    ):
        raise FocusedPlanCompilationStoreError("Invalid task_id; expected string matching [A-Za-z0-9][A-Za-z0-9._-]{0,79} "
                                               "without '..'; use the same task_id as research_task_plan")


def _runtime_timestamp(now: Callable[[], datetime]) -> str:
    value = now()
    if value.tzinfo is None or value.utcoffset() is None:
        raise FocusedPlanCompilationStoreError(
            "Focused-plan Store clock must return a timezone-aware datetime"
        )
    return value.astimezone(UTC).isoformat()


def _validate_utc_datetime(value: str, field: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise FocusedPlanCompilationStoreError(
            f"{field} must be a canonical UTC date-time"
        ) from error
    if (
        "T" not in value
        or parsed.utcoffset() != timedelta(0)
        or parsed.astimezone(UTC).isoformat() != value
    ):
        raise FocusedPlanCompilationStoreError(
            f"{field} must be a canonical UTC date-time"
        )


def _parse_datetime(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise FocusedPlanCompilationStoreError(
            "Focused-plan date-time is invalid"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise FocusedPlanCompilationStoreError(
            "Focused-plan date-time lacks a timezone"
        )
    return parsed.astimezone(UTC)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=FocusedPlanCompilationStoreError,
        error_message="Focused-plan payload is not strict JSON",
    )


def _json_object(payload: Mapping[str, Any]) -> dict[str, Any]:
    try:
        normalized = json.loads(
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    except (RecursionError, TypeError, ValueError) as error:
        raise FocusedPlanCompilationStoreError(
            "Focused-plan source is not strict JSON"
        ) from error
    if not isinstance(normalized, dict):
        raise FocusedPlanCompilationStoreError(
            "Focused-plan source must be a JSON object"
        )
    return normalized


def _read_json_artifact(path: Path) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink():
        raise FocusedPlanCompilationStoreError(
            "Focused-plan bundle must not contain symlinks"
        )
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise FocusedPlanCompilationStoreError(
                "Focused-plan Artifact must be one regular, unlinked file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content.decode("utf-8"))
    except FocusedPlanCompilationStoreError:
        raise
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
    ) as error:
        raise FocusedPlanCompilationStoreError(
            f"Cannot read focused-plan Artifact: {path.name}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict):
        raise FocusedPlanCompilationStoreError(
            f"Focused-plan Artifact must be an object: {path.name}"
        )
    return payload, content


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=FocusedPlanCompilationStoreError,
        invalid_json_message="Focused-plan Artifact is not valid JSON",
        sensitive_field_message=(
            "Focused-plan Artifact contains a sensitive field"
        ),
        nesting_message="Focused-plan Artifact nesting is too deep",
    )


def _assert_no_symlink_components(path: Path, *, runs_root: Path) -> None:
    try:
        relative = path.relative_to(runs_root)
    except ValueError as error:
        raise FocusedPlanCompilationStoreError(
            "Focused-plan path escapes runs root"
        ) from error
    current = runs_root
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise FocusedPlanCompilationStoreError(
                "Focused-plan path must not contain symlinks"
            )


def _assert_existing_directory(path: Path, *, runs_root: Path) -> None:
    _assert_no_symlink_components(path, runs_root=runs_root)
    if not path.is_dir():
        raise FocusedPlanCompilationStoreError(
            "Focused-plan task directory is absent or unsafe"
        )


def _ensure_private_directory(path: Path, *, runs_root: Path) -> None:
    _assert_no_symlink_components(path.parent, runs_root=runs_root)
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    except OSError as error:
        raise FocusedPlanCompilationStoreError(
            "Cannot create focused-plan directory"
        ) from error
    _assert_no_symlink_components(path, runs_root=runs_root)
    _assert_private_directory(path)
    _fsync_directory(path.parent)


def _assert_private_directory(path: Path) -> None:
    try:
        metadata = path.stat(follow_symlinks=False)
    except OSError as error:
        raise FocusedPlanCompilationStoreError(
            "Focused-plan directory is absent or unsafe"
        ) from error
    if (
        path.is_symlink()
        or not stat.S_ISDIR(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise FocusedPlanCompilationStoreError(
            "Focused-plan directory must be private and must not be a symlink"
        )


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content)


def _fsync_directory(path: Path) -> None:
    fsync_directory(path)


def _fsync_regular_file(path: Path) -> None:
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise FocusedPlanCompilationStoreError(
                "Persisted plan file must be one regular, unlinked file"
            )
        os.fsync(descriptor)
    except FocusedPlanCompilationStoreError:
        raise
    except OSError as error:
        raise FocusedPlanCompilationStoreError(
            "Cannot durably synchronize persisted ResearchPlanGraph"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class _FileLock(FileLock):
    def __init__(self, path: Path, *, create: bool = True) -> None:
        super().__init__(
            path,
            error_type=FocusedPlanCompilationStoreError,
            invalid_lock_message=(
                "Focused-plan lock must be one private regular file"
            ),
            create=create,
        )
