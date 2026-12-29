"""Immutable persistence for approved task-decomposition source bundles."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.decomposition.execution_constraints import (
    missing_explicit_execution_constraints,
)
from pca_research_agent.decomposition.models import (
    ResearchIntent,
    ResearchQuestionGraph,
)
from pca_research_agent.decomposition.prompts import (
    question_graph_provider_input_payload,
)
from pca_research_agent.providers import (
    ProviderCallBundle,
    ProviderCallStore,
    ProviderCallStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.review.models import ScientificReview
from pca_research_agent.review.prompts import (
    AUTHORIZED_REVIEW_VERSION,
    SCOPED_REVIEW_VERSION,
    scientific_review_provider_input_payload,
)
from pca_research_agent.review.service import (
    normalized_scientific_review_candidate,
    structured_review_id,
)
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

DECOMPOSITION_BUNDLE_ID_PATTERN = re.compile(r"^decomposition_[0-9a-f]{16}$")
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")

_SENSITIVE_FIELD_NAMES_V1 = (
    "api_key",
    "apikey",
    "authorization",
    "email",
    "ncbi_api_key",
    "ncbi_email",
    "secret",
    "token",
)
_SCIENTIFIC_REVIEW_DIMENSIONS_V1 = (
    "scope_alignment",
    "scientific_relevance",
    "coverage",
    "non_redundancy",
    "pca_context_integrity",
    "evidence_claim_boundary",
    "downstream_actionability",
)

_SOURCE_FILENAMES = {
    "research_intent": "research_intent.json",
    "research_question_graph": "research_question_graph.json",
    "scientific_review": "scientific_review.json",
}
_SOURCE_SCHEMAS = {
    "research_intent": "research_intent.schema.json",
    "research_question_graph": "research_question_graph.schema.json",
    "scientific_review": "scientific_review.schema.json",
}
_MANIFEST_FILENAME = "task_decomposition_bundle_manifest.json"
_INDEX_FILENAME = "artifact_index.json"
_INTENT_PROVIDER_RECEIPT_FILENAME = "research_intent_provider_call_receipt.json"
_GRAPH_PROVIDER_RECEIPT_FILENAME = "question_graph_provider_call_receipt.json"
_REVIEW_PROVIDER_RECEIPT_FILENAME = "scientific_review_provider_call_receipt.json"
_HOST_SOURCE_BINDING_FILENAME = "host_model_action_source_binding.json"
_LEGACY_BUNDLE_FILENAMES = frozenset(
    (*_SOURCE_FILENAMES.values(), _MANIFEST_FILENAME, _INDEX_FILENAME)
)
_PROVIDER_CANDIDATE_FIELDS = (
    "language",
    "confidence",
    "subjects",
    "question_types",
    "context",
    "desired_outputs",
    "constraints",
    "critical_ambiguities",
    "notes",
)


class DecompositionBundleSourceType(StrEnum):
    LIVE_PIPELINE = "LIVE_PIPELINE"
    MIGRATED_SOURCE = "MIGRATED_SOURCE"
    CODEX_HOST_HANDOFF = "CODEX_HOST_HANDOFF"


class TaskDecompositionBundleStoreError(RuntimeError):
    """Raised when an approved decomposition bundle is invalid or untrusted."""


@dataclass(frozen=True, slots=True)
class TaskDecompositionBundle:
    task_id: str
    decomposition_bundle_id: str
    source_type: DecompositionBundleSourceType
    intent: dict[str, Any]
    question_graph: dict[str, Any]
    scientific_review: dict[str, Any]
    research_intent_provider_call_receipt: dict[str, Any] | None
    question_graph_provider_call_receipt: dict[str, Any] | None
    scientific_review_provider_call_receipt: dict[str, Any] | None
    host_model_action_source_binding: dict[str, Any] | None
    manifest: dict[str, Any]
    artifact_index: dict[str, Any]
    manifest_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class TaskDecompositionBundleStore:
    """Persist and deeply verify an approved Intent/Graph/Review bundle."""

    def __init__(self, runs_root: Path) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"

    def persist(
        self,
        *,
        task_id: str,
        intent: ResearchIntent,
        question_graph: ResearchQuestionGraph,
        scientific_review: ScientificReview,
        source_type: DecompositionBundleSourceType,
        research_intent_provider_call_id: str | None = None,
        question_graph_provider_call_id: str | None = None,
        scientific_review_provider_call_id: str | None = None,
        host_model_action_source_binding: Mapping[str, Any] | None = None,
        allow_existing: bool = False,
    ) -> TaskDecompositionBundle:
        _validate_task_id(task_id)
        try:
            normalized_source_type = DecompositionBundleSourceType(source_type)
        except ValueError as error:
            raise TaskDecompositionBundleStoreError(
                "Invalid decomposition bundle source_type"
            ) from error

        payloads = {
            "research_intent": _json_object(intent.to_dict()),
            "research_question_graph": _json_object(question_graph.to_dict()),
            "scientific_review": _json_object(scientific_review.to_dict()),
        }
        self._validate_sources(payloads)
        host_source_binding = self._validate_host_source_binding(
            task_id=task_id,
            source_type=normalized_source_type,
            source_binding=host_model_action_source_binding,
        )
        intent_provider_call = self._load_intent_provider_call_binding(
            task_id=task_id,
            source_type=normalized_source_type,
            call_id=research_intent_provider_call_id,
            intent=payloads["research_intent"],
        )
        graph_provider_call = self._load_graph_provider_call_binding(
            task_id=task_id,
            source_type=normalized_source_type,
            call_id=question_graph_provider_call_id,
            question_graph=payloads["research_question_graph"],
        )
        review_provider_call = self._load_review_provider_call_binding(
            task_id=task_id,
            source_type=normalized_source_type,
            call_id=scientific_review_provider_call_id,
            question_graph=payloads["research_question_graph"],
            scientific_review=payloads["scientific_review"],
        )
        intent_provider_receipt = (
            intent_provider_call.receipt.to_dict()
            if intent_provider_call is not None
            else None
        )
        graph_provider_receipt = (
            graph_provider_call.receipt.to_dict()
            if graph_provider_call is not None
            else None
        )
        review_provider_receipt = (
            review_provider_call.receipt.to_dict()
            if review_provider_call is not None
            else None
        )
        source_bytes = {
            name: _canonical_json_bytes(payload)
            for name, payload in payloads.items()
        }
        if intent_provider_receipt is not None:
            source_bytes["research_intent_provider_call_receipt"] = (
                _canonical_json_bytes(intent_provider_receipt)
            )
        if graph_provider_receipt is not None:
            source_bytes["question_graph_provider_call_receipt"] = (
                _canonical_json_bytes(graph_provider_receipt)
            )
        if review_provider_receipt is not None:
            source_bytes["scientific_review_provider_call_receipt"] = (
                _canonical_json_bytes(review_provider_receipt)
            )
        if host_source_binding is not None:
            source_bytes["host_model_action_source_binding"] = (
                _canonical_json_bytes(host_source_binding)
            )
        for content in source_bytes.values():
            _reject_credentials(content)

        created_at = datetime.now(UTC).isoformat()
        bundle_id = _decomposition_bundle_id(
            task_id=task_id,
            source_type=normalized_source_type,
            source_bytes=source_bytes,
            created_at=created_at,
        )
        target = self._bundle_path(task_id, bundle_id)
        if target.exists():
            raise TaskDecompositionBundleStoreError(
                f"Task decomposition bundle already exists: {target}"
            )

        source_references: dict[str, dict[str, Any]] = {
            name: _artifact_reference(
                artifact_type=name,
                relative_path=(target / filename)
                .relative_to(self._runs_root)
                .as_posix(),
                content=source_bytes[name],
            )
            for name, filename in _SOURCE_FILENAMES.items()
        }
        if intent_provider_receipt is not None:
            source_references["research_intent_provider_call_receipt"] = (
                _artifact_reference(
                    artifact_type="research_intent_provider_call_receipt",
                    relative_path=(target / _INTENT_PROVIDER_RECEIPT_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes["research_intent_provider_call_receipt"],
                )
            )
        if graph_provider_receipt is not None:
            source_references["question_graph_provider_call_receipt"] = (
                _artifact_reference(
                    artifact_type="question_graph_provider_call_receipt",
                    relative_path=(target / _GRAPH_PROVIDER_RECEIPT_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes["question_graph_provider_call_receipt"],
                )
            )
        if review_provider_receipt is not None:
            source_references["scientific_review_provider_call_receipt"] = (
                _artifact_reference(
                    artifact_type="scientific_review_provider_call_receipt",
                    relative_path=(target / _REVIEW_PROVIDER_RECEIPT_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes["scientific_review_provider_call_receipt"],
                )
            )
        if host_source_binding is not None:
            source_references["host_model_action_source_binding"] = (
                _artifact_reference(
                    artifact_type="host_model_action_source_binding",
                    relative_path=(target / _HOST_SOURCE_BINDING_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes["host_model_action_source_binding"],
                )
            )
        manifest = _manifest(
            task_id=task_id,
            bundle_id=bundle_id,
            source_type=normalized_source_type,
            created_at=created_at,
            payloads=payloads,
            source_references=source_references,
            intent_provider_call=intent_provider_call,
            graph_provider_call=graph_provider_call,
            review_provider_call=review_provider_call,
            host_source_binding=host_source_binding,
        )
        self._validate_named_schema(
            manifest,
            "task_decomposition_bundle_manifest.schema.json",
        )
        _validate_created_at(created_at)
        manifest_content = _canonical_json_bytes(manifest)
        _reject_credentials(manifest_content)
        manifest_reference = _artifact_reference(
            artifact_type="task_decomposition_bundle_manifest",
            relative_path=(target / _MANIFEST_FILENAME)
            .relative_to(self._runs_root)
            .as_posix(),
            content=manifest_content,
        )
        index = _artifact_index(
            task_id=task_id,
            bundle_id=bundle_id,
            created_at=created_at,
            source_references=source_references,
            manifest_reference=manifest_reference,
            intent_provider_bound=intent_provider_call is not None,
            graph_provider_bound=graph_provider_call is not None,
            review_provider_bound=review_provider_call is not None,
            host_source_bound=host_source_binding is not None,
        )
        self._validate_named_schema(
            index,
            "task_decomposition_bundle_artifact_index.schema.json",
        )
        _validate_created_at(str(index["created_at_utc"]))
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        task_root = self._runs_root / task_id
        task_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        parent = task_root / "decomposition"
        parent.mkdir(exist_ok=True, mode=0o700)
        os.chmod(parent, 0o700)
        with _FileLock(parent / ".decomposition.lock"):
            existing_bundle_id = self._matching_bundle_id(
                task_id=task_id,
                source_type=normalized_source_type,
                payloads=payloads,
                provider_call_id=(
                    intent_provider_call.receipt.call_id
                    if intent_provider_call is not None
                    else None
                ),
                graph_provider_call_id=(
                    graph_provider_call.receipt.call_id
                    if graph_provider_call is not None
                    else None
                ),
                review_provider_call_id=(
                    review_provider_call.receipt.call_id
                    if review_provider_call is not None
                    else None
                ),
                host_source_binding=host_source_binding,
            )
            if existing_bundle_id is not None:
                if allow_existing:
                    return self.load(
                        task_id=task_id,
                        decomposition_bundle_id=existing_bundle_id,
                    )
                raise TaskDecompositionBundleStoreError(
                    "Task decomposition bundle already exists: "
                    f"{parent / existing_bundle_id}"
                )
            if target.exists():
                raise TaskDecompositionBundleStoreError(
                    f"Task decomposition bundle already exists: {target}"
                )
            staging = Path(
                tempfile.mkdtemp(prefix=".decomposition_staging_", dir=parent)
            )
            try:
                for name, filename in _SOURCE_FILENAMES.items():
                    _write_private(staging / filename, source_bytes[name])
                if intent_provider_receipt is not None:
                    _write_private(
                        staging / _INTENT_PROVIDER_RECEIPT_FILENAME,
                        source_bytes["research_intent_provider_call_receipt"],
                    )
                if graph_provider_receipt is not None:
                    _write_private(
                        staging / _GRAPH_PROVIDER_RECEIPT_FILENAME,
                        source_bytes["question_graph_provider_call_receipt"],
                    )
                if review_provider_receipt is not None:
                    _write_private(
                        staging / _REVIEW_PROVIDER_RECEIPT_FILENAME,
                        source_bytes["scientific_review_provider_call_receipt"],
                    )
                if host_source_binding is not None:
                    _write_private(
                        staging / _HOST_SOURCE_BINDING_FILENAME,
                        source_bytes["host_model_action_source_binding"],
                    )
                _write_private(staging / _MANIFEST_FILENAME, manifest_content)
                _write_private(staging / _INDEX_FILENAME, index_content)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(parent)
            except FileExistsError as error:
                raise TaskDecompositionBundleStoreError(
                    f"Task decomposition bundle already exists: {target}"
                ) from error
            except OSError as error:
                raise TaskDecompositionBundleStoreError(
                    "Cannot persist task decomposition bundle"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)

        return self.load(task_id=task_id, decomposition_bundle_id=bundle_id)

    def load(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
    ) -> TaskDecompositionBundle:
        _validate_identity(task_id, decomposition_bundle_id)
        target = self._bundle_path(task_id, decomposition_bundle_id)
        expected_paths = {
            name: target / filename for name, filename in _SOURCE_FILENAMES.items()
        }
        manifest_path = target / _MANIFEST_FILENAME
        index_path = target / _INDEX_FILENAME
        try:
            actual_names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise TaskDecompositionBundleStoreError(
                "Cannot enumerate task decomposition bundle"
            ) from error
        intent_provider_bound = _INTENT_PROVIDER_RECEIPT_FILENAME in actual_names
        graph_provider_bound = _GRAPH_PROVIDER_RECEIPT_FILENAME in actual_names
        review_provider_bound = _REVIEW_PROVIDER_RECEIPT_FILENAME in actual_names
        host_source_bound = _HOST_SOURCE_BINDING_FILENAME in actual_names
        expected_names = set(_LEGACY_BUNDLE_FILENAMES)
        if intent_provider_bound:
            expected_names.add(_INTENT_PROVIDER_RECEIPT_FILENAME)
        if graph_provider_bound:
            expected_names.add(_GRAPH_PROVIDER_RECEIPT_FILENAME)
        if review_provider_bound:
            expected_names.add(_REVIEW_PROVIDER_RECEIPT_FILENAME)
        if host_source_bound:
            expected_names.add(_HOST_SOURCE_BINDING_FILENAME)
        if actual_names != expected_names:
            raise TaskDecompositionBundleStoreError(
                "Task decomposition bundle contains unindexed or missing files"
            )

        source_artifacts = {
            name: _read_json_artifact(path)
            for name, path in expected_paths.items()
        }
        payloads = {
            name: artifact[0] for name, artifact in source_artifacts.items()
        }
        stored_source_bytes = {
            name: artifact[1] for name, artifact in source_artifacts.items()
        }
        intent_provider_receipt: dict[str, Any] | None = None
        stored_intent_provider_receipt_bytes: bytes | None = None
        if intent_provider_bound:
            (
                intent_provider_receipt,
                stored_intent_provider_receipt_bytes,
            ) = _read_json_artifact(target / _INTENT_PROVIDER_RECEIPT_FILENAME)
        graph_provider_receipt: dict[str, Any] | None = None
        stored_graph_provider_receipt_bytes: bytes | None = None
        if graph_provider_bound:
            (
                graph_provider_receipt,
                stored_graph_provider_receipt_bytes,
            ) = _read_json_artifact(target / _GRAPH_PROVIDER_RECEIPT_FILENAME)
        review_provider_receipt: dict[str, Any] | None = None
        stored_review_provider_receipt_bytes: bytes | None = None
        if review_provider_bound:
            (
                review_provider_receipt,
                stored_review_provider_receipt_bytes,
            ) = _read_json_artifact(target / _REVIEW_PROVIDER_RECEIPT_FILENAME)
        host_source_binding: dict[str, Any] | None = None
        stored_host_source_binding_bytes: bytes | None = None
        if host_source_bound:
            (
                host_source_binding,
                stored_host_source_binding_bytes,
            ) = _read_json_artifact(target / _HOST_SOURCE_BINDING_FILENAME)
        manifest, stored_manifest_bytes = _read_json_artifact(manifest_path)
        index, stored_index_bytes = _read_json_artifact(index_path)
        self._validate_sources(payloads)
        self._validate_named_schema(
            manifest,
            "task_decomposition_bundle_manifest.schema.json",
        )
        self._validate_named_schema(
            index,
            "task_decomposition_bundle_artifact_index.schema.json",
        )
        _validate_created_at(str(manifest["created_at_utc"]))
        _validate_created_at(str(index["created_at_utc"]))
        if intent_provider_bound != ("research_intent_provider_call" in manifest):
            raise TaskDecompositionBundleStoreError(
                "ResearchIntent receipt file and manifest binding are inconsistent"
            )
        if graph_provider_bound != ("question_graph_provider_call" in manifest):
            raise TaskDecompositionBundleStoreError(
                "QuestionGraph receipt file and manifest binding are inconsistent"
            )
        if review_provider_bound != ("scientific_review_provider_call" in manifest):
            raise TaskDecompositionBundleStoreError(
                "ScientificReview receipt file and manifest binding are inconsistent"
            )
        if host_source_bound != ("host_model_action_source_binding" in manifest):
            raise TaskDecompositionBundleStoreError(
                "Host source file and manifest binding are inconsistent"
            )

        source_bytes = {
            name: _canonical_json_bytes(payload)
            for name, payload in payloads.items()
        }
        if intent_provider_receipt is not None:
            canonical_intent_receipt = _canonical_json_bytes(intent_provider_receipt)
            if stored_intent_provider_receipt_bytes != canonical_intent_receipt:
                raise TaskDecompositionBundleStoreError(
                    "Persisted ResearchIntent receipt snapshot is not canonical JSON"
                )
            source_bytes["research_intent_provider_call_receipt"] = (
                canonical_intent_receipt
            )
        if graph_provider_receipt is not None:
            canonical_graph_receipt = _canonical_json_bytes(graph_provider_receipt)
            if stored_graph_provider_receipt_bytes != canonical_graph_receipt:
                raise TaskDecompositionBundleStoreError(
                    "Persisted QuestionGraph receipt snapshot is not canonical JSON"
                )
            source_bytes["question_graph_provider_call_receipt"] = (
                canonical_graph_receipt
            )
        if review_provider_receipt is not None:
            canonical_review_receipt = _canonical_json_bytes(review_provider_receipt)
            if stored_review_provider_receipt_bytes != canonical_review_receipt:
                raise TaskDecompositionBundleStoreError(
                    "Persisted ScientificReview receipt snapshot is not canonical JSON"
                )
            source_bytes["scientific_review_provider_call_receipt"] = (
                canonical_review_receipt
            )
        if host_source_binding is not None:
            self._validate_named_schema(
                host_source_binding,
                "host_model_action_source_binding.schema.json",
            )
            canonical_host_source_binding = _canonical_json_bytes(
                host_source_binding
            )
            if stored_host_source_binding_bytes != canonical_host_source_binding:
                raise TaskDecompositionBundleStoreError(
                    "Persisted Host source binding is not canonical JSON"
                )
            source_bytes["host_model_action_source_binding"] = (
                canonical_host_source_binding
            )
        for name in expected_paths:
            if stored_source_bytes[name] != source_bytes[name]:
                raise TaskDecompositionBundleStoreError(
                    f"Persisted {name} is not canonical JSON"
                )
        for content in source_bytes.values():
            _reject_credentials(content)

        try:
            source_type = DecompositionBundleSourceType(manifest["source_type"])
        except (KeyError, ValueError) as error:
            raise TaskDecompositionBundleStoreError(
                "Decomposition bundle source_type is invalid"
            ) from error
        self._validate_host_source_binding(
            task_id=task_id,
            source_type=source_type,
            source_binding=host_source_binding,
        )
        expected_bundle_id = _decomposition_bundle_id(
            task_id=task_id,
            source_type=source_type,
            source_bytes=source_bytes,
            created_at=str(manifest["created_at_utc"]),
        )
        if expected_bundle_id != decomposition_bundle_id:
            raise TaskDecompositionBundleStoreError(
                "Task decomposition bundle identity failed integrity check"
            )

        source_references: dict[str, dict[str, Any]] = {
            name: _artifact_reference(
                artifact_type=name,
                relative_path=path.relative_to(self._runs_root).as_posix(),
                content=source_bytes[name],
            )
            for name, path in expected_paths.items()
        }
        if host_source_binding is not None:
            source_references["host_model_action_source_binding"] = (
                _artifact_reference(
                    artifact_type="host_model_action_source_binding",
                    relative_path=(target / _HOST_SOURCE_BINDING_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes["host_model_action_source_binding"],
                )
            )
        intent_provider_call: ProviderCallBundle | None = None
        if intent_provider_receipt is not None:
            provider_manifest = manifest["research_intent_provider_call"]
            try:
                intent_provider_call = ProviderCallStore(self._runs_root).load(
                    task_id=task_id,
                    call_id=str(provider_manifest["call_id"]),
                )
            except ProviderCallStoreError as error:
                raise TaskDecompositionBundleStoreError(
                    "ResearchIntent provider call failed deep verification"
                ) from error
            if intent_provider_call.receipt.to_dict() != intent_provider_receipt:
                raise TaskDecompositionBundleStoreError(
                    "ResearchIntent receipt snapshot does not match its source Artifact"
                )
            if (
                provider_manifest["source_artifact"]
                != intent_provider_call.receipt_artifact
            ):
                raise TaskDecompositionBundleStoreError(
                    "ResearchIntent receipt source reference failed integrity verification"
                )
            self._validate_provider_intent_binding(
                provider_call=intent_provider_call,
                intent=payloads["research_intent"],
            )
            source_references["research_intent_provider_call_receipt"] = (
                _artifact_reference(
                    artifact_type="research_intent_provider_call_receipt",
                    relative_path=(target / _INTENT_PROVIDER_RECEIPT_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes[
                        "research_intent_provider_call_receipt"
                    ],
                )
            )
        graph_provider_call: ProviderCallBundle | None = None
        if graph_provider_receipt is not None:
            provider_manifest = manifest["question_graph_provider_call"]
            try:
                graph_provider_call = ProviderCallStore(self._runs_root).load(
                    task_id=task_id,
                    call_id=str(provider_manifest["call_id"]),
                )
            except ProviderCallStoreError as error:
                raise TaskDecompositionBundleStoreError(
                    "QuestionGraph provider call failed deep verification"
                ) from error
            if graph_provider_call.receipt.to_dict() != graph_provider_receipt:
                raise TaskDecompositionBundleStoreError(
                    "QuestionGraph receipt snapshot does not match its source Artifact"
                )
            if (
                provider_manifest["source_artifact"]
                != graph_provider_call.receipt_artifact
            ):
                raise TaskDecompositionBundleStoreError(
                    "QuestionGraph receipt source reference failed integrity verification"
                )
            self._validate_provider_graph_binding(
                provider_call=graph_provider_call,
                question_graph=payloads["research_question_graph"],
            )
            source_references["question_graph_provider_call_receipt"] = (
                _artifact_reference(
                    artifact_type="question_graph_provider_call_receipt",
                    relative_path=(target / _GRAPH_PROVIDER_RECEIPT_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes["question_graph_provider_call_receipt"],
                )
            )
        review_provider_call: ProviderCallBundle | None = None
        if review_provider_receipt is not None:
            provider_manifest = manifest["scientific_review_provider_call"]
            try:
                review_provider_call = ProviderCallStore(self._runs_root).load(
                    task_id=task_id,
                    call_id=str(provider_manifest["call_id"]),
                )
            except ProviderCallStoreError as error:
                raise TaskDecompositionBundleStoreError(
                    "ScientificReview provider call failed deep verification"
                ) from error
            if review_provider_call.receipt.to_dict() != review_provider_receipt:
                raise TaskDecompositionBundleStoreError(
                    "ScientificReview receipt snapshot does not match its source Artifact"
                )
            if (
                provider_manifest["source_artifact"]
                != review_provider_call.receipt_artifact
            ):
                raise TaskDecompositionBundleStoreError(
                    "ScientificReview receipt source reference failed integrity verification"
                )
            self._validate_provider_review_binding(
                provider_call=review_provider_call,
                question_graph=payloads["research_question_graph"],
                scientific_review=payloads["scientific_review"],
            )
            source_references["scientific_review_provider_call_receipt"] = (
                _artifact_reference(
                    artifact_type="scientific_review_provider_call_receipt",
                    relative_path=(target / _REVIEW_PROVIDER_RECEIPT_FILENAME)
                    .relative_to(self._runs_root)
                    .as_posix(),
                    content=source_bytes[
                        "scientific_review_provider_call_receipt"
                    ],
                )
            )
        expected_manifest = _manifest(
            task_id=task_id,
            bundle_id=decomposition_bundle_id,
            source_type=source_type,
            created_at=str(manifest["created_at_utc"]),
            payloads=payloads,
            source_references=source_references,
            intent_provider_call=intent_provider_call,
            graph_provider_call=graph_provider_call,
            review_provider_call=review_provider_call,
            host_source_binding=host_source_binding,
        )
        manifest_content = _canonical_json_bytes(manifest)
        if manifest != expected_manifest or stored_manifest_bytes != manifest_content:
            raise TaskDecompositionBundleStoreError(
                "Task decomposition bundle manifest failed integrity check"
            )
        _reject_credentials(manifest_content)
        manifest_reference = _artifact_reference(
            artifact_type="task_decomposition_bundle_manifest",
            relative_path=manifest_path.relative_to(self._runs_root).as_posix(),
            content=manifest_content,
        )
        expected_index = _artifact_index(
            task_id=task_id,
            bundle_id=decomposition_bundle_id,
            created_at=str(manifest["created_at_utc"]),
            source_references=source_references,
            manifest_reference=manifest_reference,
            intent_provider_bound=intent_provider_bound,
            graph_provider_bound=graph_provider_bound,
            review_provider_bound=review_provider_bound,
            host_source_bound=host_source_bound,
        )
        index_content = _canonical_json_bytes(index)
        if index != expected_index or stored_index_bytes != index_content:
            raise TaskDecompositionBundleStoreError(
                "Task decomposition bundle Artifact Index failed integrity check"
            )
        _reject_credentials(index_content)
        index_reference = _artifact_reference(
            artifact_type="task_decomposition_bundle_artifact_index",
            relative_path=index_path.relative_to(self._runs_root).as_posix(),
            content=index_content,
        )
        return TaskDecompositionBundle(
            task_id=task_id,
            decomposition_bundle_id=decomposition_bundle_id,
            source_type=source_type,
            intent=payloads["research_intent"],
            question_graph=payloads["research_question_graph"],
            scientific_review=payloads["scientific_review"],
            research_intent_provider_call_receipt=intent_provider_receipt,
            question_graph_provider_call_receipt=graph_provider_receipt,
            scientific_review_provider_call_receipt=review_provider_receipt,
            host_model_action_source_binding=host_source_binding,
            manifest=manifest,
            artifact_index=index,
            manifest_artifact=manifest_reference,
            artifact_index_artifact=index_reference,
        )

    def _matching_bundle_id(
        self,
        *,
        task_id: str,
        source_type: DecompositionBundleSourceType,
        payloads: Mapping[str, dict[str, Any]],
        provider_call_id: str | None,
        graph_provider_call_id: str | None,
        review_provider_call_id: str | None,
        host_source_binding: Mapping[str, Any] | None,
    ) -> str | None:
        parent = self._runs_root / task_id / "decomposition"
        try:
            candidates = sorted(parent.iterdir())
        except OSError:
            return None
        for candidate in candidates:
            if (
                candidate.is_symlink()
                or not candidate.is_dir()
                or not DECOMPOSITION_BUNDLE_ID_PATTERN.fullmatch(candidate.name)
            ):
                continue
            try:
                bundle = self.load(
                    task_id=task_id,
                    decomposition_bundle_id=candidate.name,
                )
            except TaskDecompositionBundleStoreError:
                continue
            if (
                bundle.source_type is source_type
                and bundle.intent == payloads["research_intent"]
                and bundle.question_graph == payloads["research_question_graph"]
                and bundle.scientific_review == payloads["scientific_review"]
                and (
                    (
                        bundle.research_intent_provider_call_receipt or {}
                    ).get("call_id")
                    == provider_call_id
                )
                and (
                    (
                        bundle.question_graph_provider_call_receipt or {}
                    ).get("call_id")
                    == graph_provider_call_id
                )
                and (
                    (
                        bundle.scientific_review_provider_call_receipt or {}
                    ).get("call_id")
                    == review_provider_call_id
                )
                and bundle.host_model_action_source_binding
                == (
                    dict(host_source_binding)
                    if host_source_binding is not None
                    else None
                )
            ):
                return bundle.decomposition_bundle_id
        return None

    def _validate_host_source_binding(
        self,
        *,
        task_id: str,
        source_type: DecompositionBundleSourceType,
        source_binding: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        if source_binding is None:
            if source_type is DecompositionBundleSourceType.CODEX_HOST_HANDOFF:
                raise TaskDecompositionBundleStoreError(
                    "CODEX_HOST_HANDOFF requires an exact Host source binding"
                )
            return None
        if source_type is not DecompositionBundleSourceType.CODEX_HOST_HANDOFF:
            raise TaskDecompositionBundleStoreError(
                "Host source binding is valid only for CODEX_HOST_HANDOFF"
            )
        payload = dict(source_binding)
        self._validate_named_schema(
            payload,
            "host_model_action_source_binding.schema.json",
        )
        if payload.get("task_id") != task_id or payload.get(
            "action_type"
        ) != "DECOMPOSE":
            raise TaskDecompositionBundleStoreError(
                "Host source binding does not match the decomposition task"
            )
        expected_attempt = (
            "m4e-decompose-"
            f"{str(payload['expected_action_key_sha256'])[:16]}"
        )
        if payload.get("child_attempt_label") != expected_attempt:
            raise TaskDecompositionBundleStoreError(
                "Host source binding attempt does not match its action key"
            )
        return payload

    def _load_intent_provider_call_binding(
        self,
        *,
        task_id: str,
        source_type: DecompositionBundleSourceType,
        call_id: str | None,
        intent: Mapping[str, Any],
    ) -> ProviderCallBundle | None:
        if call_id is None:
            return None
        if source_type is not DecompositionBundleSourceType.LIVE_PIPELINE:
            raise TaskDecompositionBundleStoreError(
                "Provider call binding is only valid for LIVE_PIPELINE sources"
            )
        try:
            provider_call = ProviderCallStore(self._runs_root).load(
                task_id=task_id,
                call_id=call_id,
            )
        except (ProviderCallStoreError, ValueError) as error:
            raise TaskDecompositionBundleStoreError(
                "ResearchIntent provider call failed deep verification"
            ) from error
        self._validate_provider_intent_binding(
            provider_call=provider_call,
            intent=intent,
        )
        return provider_call

    def _load_review_provider_call_binding(
        self,
        *,
        task_id: str,
        source_type: DecompositionBundleSourceType,
        call_id: str | None,
        question_graph: Mapping[str, Any],
        scientific_review: Mapping[str, Any],
    ) -> ProviderCallBundle | None:
        if call_id is None:
            return None
        if source_type is not DecompositionBundleSourceType.LIVE_PIPELINE:
            raise TaskDecompositionBundleStoreError(
                "Provider call binding is only valid for LIVE_PIPELINE sources"
            )
        try:
            provider_call = ProviderCallStore(self._runs_root).load(
                task_id=task_id,
                call_id=call_id,
            )
        except (ProviderCallStoreError, ValueError) as error:
            raise TaskDecompositionBundleStoreError(
                "ScientificReview provider call failed deep verification"
            ) from error
        self._validate_provider_review_binding(
            provider_call=provider_call,
            question_graph=question_graph,
            scientific_review=scientific_review,
        )
        return provider_call

    def _load_graph_provider_call_binding(
        self,
        *,
        task_id: str,
        source_type: DecompositionBundleSourceType,
        call_id: str | None,
        question_graph: Mapping[str, Any],
    ) -> ProviderCallBundle | None:
        if call_id is None:
            return None
        if source_type is not DecompositionBundleSourceType.LIVE_PIPELINE:
            raise TaskDecompositionBundleStoreError(
                "Provider call binding is only valid for LIVE_PIPELINE sources"
            )
        try:
            provider_call = ProviderCallStore(self._runs_root).load(
                task_id=task_id,
                call_id=call_id,
            )
        except (ProviderCallStoreError, ValueError) as error:
            raise TaskDecompositionBundleStoreError(
                "QuestionGraph provider call failed deep verification"
            ) from error
        self._validate_provider_graph_binding(
            provider_call=provider_call,
            question_graph=question_graph,
        )
        return provider_call

    def _validate_provider_intent_binding(
        self,
        *,
        provider_call: ProviderCallBundle,
        intent: Mapping[str, Any],
    ) -> None:
        receipt = provider_call.receipt
        if (
            receipt.status != "SUCCESS"
            or receipt.provider != "OpenAI"
            or receipt.operation != "research_intent_extraction"
        ):
            raise TaskDecompositionBundleStoreError(
                "Provider receipt is not a successful ResearchIntent extraction"
            )
        candidate = provider_call.outcome.get("parsed_output")
        if not isinstance(candidate, Mapping):
            raise TaskDecompositionBundleStoreError(
                "Provider outcome does not contain a ResearchIntent candidate"
            )
        expected_candidate = {
            field: intent.get(field) for field in _PROVIDER_CANDIDATE_FIELDS
        }
        if dict(candidate) != expected_candidate:
            raise TaskDecompositionBundleStoreError(
                "Provider ResearchIntent candidate does not match the bundle Intent"
            )
        input_payload = provider_call.request.get("input_payload")
        if not isinstance(input_payload, Mapping):
            raise TaskDecompositionBundleStoreError(
                "Provider request does not contain its structured input payload"
            )
        if (
            intent.get("source") != "STRUCTURED_MODEL"
            or input_payload.get("raw_text") != intent.get("raw_text")
            or input_payload.get("normalized_text") != intent.get("normalized_text")
            or input_payload.get("task_mode") != intent.get("task_mode")
        ):
            raise TaskDecompositionBundleStoreError(
                "Provider request identity does not match the bundle Intent"
            )

    def _validate_provider_graph_binding(
        self,
        *,
        provider_call: ProviderCallBundle,
        question_graph: Mapping[str, Any],
    ) -> None:
        receipt = provider_call.receipt
        if (
            receipt.status != "SUCCESS"
            or receipt.provider != "OpenAI"
            or receipt.operation != "question_graph_composition"
        ):
            raise TaskDecompositionBundleStoreError(
                "Provider receipt is not a successful QuestionGraph composition"
            )
        candidate = provider_call.outcome.get("parsed_output")
        input_payload = provider_call.request.get("input_payload")
        if not isinstance(candidate, Mapping) or not isinstance(input_payload, Mapping):
            raise TaskDecompositionBundleStoreError(
                "Provider call does not contain a QuestionGraph input and candidate"
            )
        intent = input_payload.get("research_intent")
        candidate_nodes = input_payload.get("candidate_nodes")
        selected_nodes = candidate.get("selected_nodes")
        if (
            not isinstance(intent, Mapping)
            or not isinstance(candidate_nodes, list)
            or not candidate_nodes
            or any(not isinstance(node, Mapping) for node in candidate_nodes)
            or not isinstance(selected_nodes, list)
            or not selected_nodes
            or any(not isinstance(node, Mapping) for node in selected_nodes)
            or input_payload
            != question_graph_provider_input_payload(intent, candidate_nodes)
            or question_graph.get("intent") != intent
            or question_graph.get("source") != "STRUCTURED_MODEL"
        ):
            raise TaskDecompositionBundleStoreError(
                "Provider QuestionGraph request does not match the bundle graph"
            )

        candidate_by_id: dict[str, dict[str, Any]] = {}
        for item in candidate_nodes:
            node_id = item.get("node_id")
            dependencies = item.get("dependencies")
            if (
                not isinstance(node_id, str)
                or not node_id
                or node_id in candidate_by_id
                or not isinstance(dependencies, list)
                or any(not isinstance(value, str) for value in dependencies)
            ):
                raise TaskDecompositionBundleStoreError(
                    "Provider QuestionGraph candidates are malformed or duplicated"
                )
            candidate_by_id[node_id] = dict(item)

        selected_by_id: dict[str, dict[str, Any]] = {}
        selected_fields = {
            "node_id",
            "question",
            "why_included",
            "selection_reason",
        }
        for item in selected_nodes:
            node_id = item.get("node_id")
            if (
                set(item) != selected_fields
                or not isinstance(node_id, str)
                or node_id not in candidate_by_id
                or node_id in selected_by_id
            ):
                raise TaskDecompositionBundleStoreError(
                    "Provider QuestionGraph selection is malformed or outside candidates"
                )
            normalized = {"node_id": node_id}
            for field in ("question", "why_included", "selection_reason"):
                value = item.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise TaskDecompositionBundleStoreError(
                        "Provider QuestionGraph selection contains empty scientific text"
                    )
                normalized[field] = value.strip()
            selected_by_id[node_id] = normalized

        expected_by_id: dict[str, dict[str, Any]] = {}
        visiting: set[str] = set()
        visited: set[str] = set()

        def include(node_id: str) -> None:
            if node_id in visiting:
                raise TaskDecompositionBundleStoreError(
                    "Provider QuestionGraph candidate dependencies are cyclic"
                )
            if node_id in visited:
                return
            base = candidate_by_id.get(node_id)
            if base is None:
                raise TaskDecompositionBundleStoreError(
                    "Provider QuestionGraph candidate has an unknown dependency"
                )
            visiting.add(node_id)
            expected = dict(base)
            if node_id in selected_by_id:
                expected.update(selected_by_id[node_id])
            expected_by_id[node_id] = expected
            for dependency in base["dependencies"]:
                include(dependency)
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in selected_by_id:
            include(node_id)
        try:
            expected_nodes = sorted(
                expected_by_id.values(),
                key=lambda item: (-int(item["priority"]), str(item["node_id"])),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise TaskDecompositionBundleStoreError(
                "Provider QuestionGraph candidate priority is invalid"
            ) from error
        expected_edges = [
            {
                "source": dependency,
                "target": node["node_id"],
                "relation": "DEPENDS_ON",
            }
            for node in expected_nodes
            for dependency in node["dependencies"]
        ]
        if (
            question_graph.get("nodes") != expected_nodes
            or question_graph.get("edges") != expected_edges
        ):
            raise TaskDecompositionBundleStoreError(
                "Provider QuestionGraph candidate does not match closed bundle nodes"
            )

    def _validate_provider_review_binding(
        self,
        *,
        provider_call: ProviderCallBundle,
        question_graph: Mapping[str, Any],
        scientific_review: Mapping[str, Any],
    ) -> None:
        receipt = provider_call.receipt
        if (
            receipt.status != "SUCCESS"
            or receipt.provider != "OpenAI"
            or receipt.operation != "scientific_review"
        ):
            raise TaskDecompositionBundleStoreError(
                "Provider receipt is not a successful ScientificReview call"
            )
        candidate = provider_call.outcome.get("parsed_output")
        if not isinstance(candidate, Mapping):
            raise TaskDecompositionBundleStoreError(
                "Provider outcome does not contain a ScientificReview candidate"
            )
        expected_candidate = _scientific_review_candidate(scientific_review)
        if normalized_scientific_review_candidate(candidate) != expected_candidate:
            raise TaskDecompositionBundleStoreError(
                "Provider ScientificReview candidate does not match the bundle review"
            )
        graph_id = question_graph.get("graph_id")
        if (
            not isinstance(graph_id, str)
            or scientific_review.get("source") != "STRUCTURED_MODEL"
            or scientific_review.get("review_id")
            != structured_review_id(graph_id, candidate)
        ):
            raise TaskDecompositionBundleStoreError(
                "Provider ScientificReview identity does not match the bundle review"
            )
        input_payload = provider_call.request.get("input_payload")
        context = (input_payload.get("confirmed_delivery_context")
                   if receipt.prompt_version in {SCOPED_REVIEW_VERSION, AUTHORIZED_REVIEW_VERSION}
                   and isinstance(input_payload, Mapping)
                   else None)
        if receipt.prompt_version in {SCOPED_REVIEW_VERSION, AUTHORIZED_REVIEW_VERSION} and context is None:
            raise TaskDecompositionBundleStoreError("Scoped review requires its delivery context")
        if input_payload != scientific_review_provider_input_payload(
                question_graph, confirmed_delivery_context=context):
            raise TaskDecompositionBundleStoreError(
                "Provider review request does not match the bundle question graph"
            )

    def _validate_sources(self, payloads: Mapping[str, dict[str, Any]]) -> None:
        for name, schema_name in _SOURCE_SCHEMAS.items():
            self._validate_named_schema(payloads[name], schema_name)
        intent = payloads["research_intent"]
        graph = payloads["research_question_graph"]
        review = payloads["scientific_review"]
        missing_execution_constraints = missing_explicit_execution_constraints(
            str(intent.get("raw_text", "")),
            (
                str(item)
                for item in intent.get("constraints", [])
                if isinstance(item, str)
            ),
        )
        if missing_execution_constraints:
            raise TaskDecompositionBundleStoreError(
                "ResearchIntent omitted explicit execution constraints: "
                f"{list(missing_execution_constraints)}"
            )
        if graph.get("intent") != intent:
            raise TaskDecompositionBundleStoreError(
                "ResearchQuestionGraph does not contain the exact ResearchIntent"
            )
        if (
            graph.get("status") != "CANDIDATE"
            or graph.get("next_stage") != "SCIENTIFIC_REVIEW"
            or graph.get("requires_scientific_review") is not True
        ):
            raise TaskDecompositionBundleStoreError(
                "Only candidate question graphs may enter an approved bundle"
            )
        if any(
            item.get("severity") == "ERROR"
            for item in graph.get("validation_results", [])
            if isinstance(item, dict)
        ):
            raise TaskDecompositionBundleStoreError(
                "Question graph contains a deterministic validation error"
            )
        graph_nodes = graph.get("nodes", [])
        node_ids = {
            item["node_id"]
            for item in graph_nodes
            if isinstance(item, dict) and isinstance(item.get("node_id"), str)
        }
        review_items = review.get("node_reviews", [])
        reviewed_node_ids = {
            item["node_id"]
            for item in review_items
            if isinstance(item, dict) and isinstance(item.get("node_id"), str)
        }
        dimension_items = review.get("dimension_results", [])
        reviewed_dimensions = {
            item["dimension"]
            for item in dimension_items
            if isinstance(item, dict) and isinstance(item.get("dimension"), str)
        }
        if (
            len(node_ids) != len(graph_nodes)
            or review.get("graph_id") != graph.get("graph_id")
            or review.get("status") != "APPROVED"
            or review.get("next_stage") != "CAPABILITY_RETRIEVAL"
            or review.get("source") != "STRUCTURED_MODEL"
            or review.get("can_proceed_to_capability_retrieval") is not True
            or reviewed_node_ids != node_ids
            or len(review_items) != len(node_ids)
            or any(
                item.get("verdict") != "KEEP"
                or item.get("revised_question") is not None
                for item in review_items
                if isinstance(item, dict)
            )
            or review.get("missing_questions")
            or review.get("clarification_questions")
            or review.get("critical_issues")
            or review.get("revision_instructions")
            or review.get("deterministic_validation_results")
            != graph.get("validation_results")
            or reviewed_dimensions != set(_SCIENTIFIC_REVIEW_DIMENSIONS_V1)
            or len(dimension_items) != len(_SCIENTIFIC_REVIEW_DIMENSIONS_V1)
        ):
            raise TaskDecompositionBundleStoreError(
                "ScientificReview is not an exact approval of the question graph"
            )
        if any(
            item.get("verdict") == "FAIL"
            for item in review.get("dimension_results", [])
            if isinstance(item, dict)
        ):
            raise TaskDecompositionBundleStoreError(
                "Approved ScientificReview contains a failed dimension"
            )

    def _validate_named_schema(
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
            raise TaskDecompositionBundleStoreError(
                f"Task decomposition bundle failed schema validation: {schema_name}"
            ) from error

    def _bundle_path(self, task_id: str, bundle_id: str) -> Path:
        target = (
            self._runs_root / task_id / "decomposition" / bundle_id
        ).resolve()
        try:
            target.relative_to(self._runs_root)
        except ValueError as error:
            raise TaskDecompositionBundleStoreError(
                "Task decomposition bundle path escapes runs root"
            ) from error
        return target


def _scientific_review_candidate(
    scientific_review: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": scientific_review.get("dimension_results"),
        "node_reviews": scientific_review.get("node_reviews"),
        "missing_questions": scientific_review.get("missing_questions"),
        "clarification_questions": scientific_review.get("clarification_questions"),
        "critical_issues": scientific_review.get("critical_issues"),
        "warnings": scientific_review.get("warnings"),
        "revision_instructions": scientific_review.get("revision_instructions"),
        "summary": scientific_review.get("summary"),
    }


def _bundle_schema_version(
    *,
    intent_provider_bound: bool,
    graph_provider_bound: bool,
    review_provider_bound: bool,
    host_source_bound: bool,
) -> str:
    if host_source_bound:
        return "1.4.0"
    if graph_provider_bound:
        return "1.3.0"
    if review_provider_bound:
        return "1.2.0"
    if intent_provider_bound:
        return "1.1.0"
    return "1.0.0"


def _manifest(
    *,
    task_id: str,
    bundle_id: str,
    source_type: DecompositionBundleSourceType,
    created_at: str,
    payloads: Mapping[str, dict[str, Any]],
    source_references: Mapping[str, dict[str, Any]],
    intent_provider_call: ProviderCallBundle | None,
    graph_provider_call: ProviderCallBundle | None,
    review_provider_call: ProviderCallBundle | None,
    host_source_binding: Mapping[str, Any] | None,
) -> dict[str, Any]:
    manifest = {
        "schema_version": _bundle_schema_version(
            intent_provider_bound=intent_provider_call is not None,
            graph_provider_bound=graph_provider_call is not None,
            review_provider_bound=review_provider_call is not None,
            host_source_bound=host_source_binding is not None,
        ),
        "task_id": task_id,
        "decomposition_bundle_id": bundle_id,
        "source_type": source_type.value,
        "created_at_utc": created_at,
        "research_intent": {
            "intent_id": payloads["research_intent"]["intent_id"],
            "artifact": source_references["research_intent"],
        },
        "research_question_graph": {
            "graph_id": payloads["research_question_graph"]["graph_id"],
            "intent_id": payloads["research_intent"]["intent_id"],
            "artifact": source_references["research_question_graph"],
        },
        "scientific_review": {
            "review_id": payloads["scientific_review"]["review_id"],
            "graph_id": payloads["scientific_review"]["graph_id"],
            "status": payloads["scientific_review"]["status"],
            "artifact": source_references["scientific_review"],
        },
    }
    if intent_provider_call is not None:
        manifest["research_intent_provider_call"] = {
            "call_id": intent_provider_call.receipt.call_id,
            "provider": intent_provider_call.receipt.provider,
            "operation": intent_provider_call.receipt.operation,
            "status": intent_provider_call.receipt.status,
            "source_artifact": intent_provider_call.receipt_artifact,
            "snapshot_artifact": source_references[
                "research_intent_provider_call_receipt"
            ],
        }
    if graph_provider_call is not None:
        manifest["question_graph_provider_call"] = {
            "call_id": graph_provider_call.receipt.call_id,
            "provider": graph_provider_call.receipt.provider,
            "operation": graph_provider_call.receipt.operation,
            "status": graph_provider_call.receipt.status,
            "source_artifact": graph_provider_call.receipt_artifact,
            "snapshot_artifact": source_references[
                "question_graph_provider_call_receipt"
            ],
        }
    if review_provider_call is not None:
        manifest["scientific_review_provider_call"] = {
            "call_id": review_provider_call.receipt.call_id,
            "provider": review_provider_call.receipt.provider,
            "operation": review_provider_call.receipt.operation,
            "status": review_provider_call.receipt.status,
            "source_artifact": review_provider_call.receipt_artifact,
            "snapshot_artifact": source_references[
                "scientific_review_provider_call_receipt"
            ],
        }
    if host_source_binding is not None:
        manifest["host_model_action_source_binding"] = {
            "source_action_intent_event_id": host_source_binding[
                "source_action_intent_event_id"
            ],
            "expected_action_key_sha256": host_source_binding[
                "expected_action_key_sha256"
            ],
            "child_attempt_label": host_source_binding[
                "child_attempt_label"
            ],
            "model_action_request_id": host_source_binding[
                "model_action_request_id"
            ],
            "artifact": source_references["host_model_action_source_binding"],
        }
    return manifest


def _artifact_index(
    *,
    task_id: str,
    bundle_id: str,
    created_at: str,
    source_references: Mapping[str, dict[str, Any]],
    manifest_reference: dict[str, Any],
    intent_provider_bound: bool,
    graph_provider_bound: bool,
    review_provider_bound: bool,
    host_source_bound: bool,
) -> dict[str, Any]:
    files = [
        source_references["research_intent"],
        source_references["research_question_graph"],
        source_references["scientific_review"],
        manifest_reference,
    ]
    receipt_references: list[dict[str, Any]] = []
    if intent_provider_bound:
        receipt_references.append(
            source_references["research_intent_provider_call_receipt"],
        )
    if graph_provider_bound:
        receipt_references.append(
            source_references["question_graph_provider_call_receipt"],
        )
    if review_provider_bound:
        receipt_references.append(
            source_references["scientific_review_provider_call_receipt"],
        )
    if host_source_bound:
        receipt_references.append(
            source_references["host_model_action_source_binding"],
        )
    files[3:3] = receipt_references
    identity_payload = {
        "task_id": task_id,
        "decomposition_bundle_id": bundle_id,
        "files": files,
    }
    return {
        "schema_version": _bundle_schema_version(
            intent_provider_bound=intent_provider_bound,
            graph_provider_bound=graph_provider_bound,
            review_provider_bound=review_provider_bound,
            host_source_bound=host_source_bound,
        ),
        "artifact_index_id": (
            "decomposition_index_"
            f"{_sha256(_canonical_json_bytes(identity_payload))[:16]}"
        ),
        "task_id": task_id,
        "decomposition_bundle_id": bundle_id,
        "created_at_utc": created_at,
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": list(_SENSITIVE_FIELD_NAMES_V1),
        },
        "files": files,
    }


def _decomposition_bundle_id(
    *,
    task_id: str,
    source_type: DecompositionBundleSourceType,
    source_bytes: Mapping[str, bytes],
    created_at: str,
) -> str:
    identity = {
        "task_id": task_id,
        "source_type": source_type.value,
        "created_at_utc": created_at,
        "source_sha256": {
            name: _sha256(content) for name, content in sorted(source_bytes.items())
        },
    }
    return f"decomposition_{_sha256(_canonical_json_bytes(identity))[:16]}"


def _artifact_reference(
    *,
    artifact_type: str,
    relative_path: str,
    content: bytes,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": _sha256(content),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def _validate_identity(task_id: str, bundle_id: str) -> None:
    _validate_task_id(task_id)
    if not DECOMPOSITION_BUNDLE_ID_PATTERN.fullmatch(bundle_id):
        raise TaskDecompositionBundleStoreError(
            "Invalid decomposition_bundle_id; expected string matching decomposition_[0-9a-f]{16}; "
            "copy planning_checkpoint.decomposition_bundle_id from research_task_plan"
        )


def _validate_task_id(task_id: str) -> None:
    if (
        not _TASK_ID_PATTERN.fullmatch(task_id)
        or task_id in {".", ".."}
        or ".." in task_id
    ):
        raise TaskDecompositionBundleStoreError("Invalid task_id; expected string matching [A-Za-z0-9][A-Za-z0-9._-]{0,79} "
                                               "without '..'; use the same task_id as research_task_plan")


def _validate_created_at(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise TaskDecompositionBundleStoreError(
            "created_at_utc must be an ISO-8601 UTC date-time"
        ) from error
    if "T" not in value or parsed.utcoffset() != timedelta(0):
        raise TaskDecompositionBundleStoreError(
            "created_at_utc must be an ISO-8601 UTC date-time"
        )


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
    except (RecursionError, TypeError, ValueError) as error:
        raise TaskDecompositionBundleStoreError(
            "Task decomposition payload is not strict JSON"
        ) from error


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
        raise TaskDecompositionBundleStoreError(
            "Task decomposition source is not strict JSON"
        ) from error
    if not isinstance(normalized, dict):
        raise TaskDecompositionBundleStoreError(
            "Task decomposition source must be a JSON object"
        )
    return normalized


def _read_json_artifact(path: Path) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink():
        raise TaskDecompositionBundleStoreError(
            "Task decomposition bundle must not contain symlinks"
        )
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise TaskDecompositionBundleStoreError(
                "Task decomposition Artifact must be one regular, unlinked file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content.decode("utf-8"))
    except TaskDecompositionBundleStoreError:
        raise
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        RecursionError,
    ) as error:
        raise TaskDecompositionBundleStoreError(
            f"Cannot read task decomposition Artifact: {path.name}"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict):
        raise TaskDecompositionBundleStoreError(
            f"Task decomposition Artifact must be an object: {path.name}"
        )
    return payload, content


def _reject_credentials(content: bytes) -> None:
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise TaskDecompositionBundleStoreError(
            "Task decomposition Artifact is not valid JSON"
        ) from error

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in _SENSITIVE_FIELD_NAMES_V1:
                    raise TaskDecompositionBundleStoreError(
                        "Task decomposition Artifact contains a sensitive field"
                    )
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    try:
        visit(payload)
    except RecursionError as error:
        raise TaskDecompositionBundleStoreError(
            "Task decomposition Artifact nesting is too deep"
        ) from error


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class _FileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: BinaryIO | None = None

    def __enter__(self) -> Self:
        descriptor: int | None = os.open(
            self._path,
            os.O_RDWR | os.O_CREAT,
            0o600,
        )
        try:
            self._handle = os.fdopen(descriptor, "r+b", closefd=True)
            descriptor = None
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        except BaseException:
            if self._handle is not None:
                self._handle.close()
                self._handle = None
            if descriptor is not None:
                os.close(descriptor)
            raise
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
