"""Immutable managed Relevance result bundle and private Store."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import ControlAction, ControlEvent
from pca_research_agent.evidence.relevance_access import (
    RelevanceExecutionReleaseBundle,
    RelevanceModelAccessDecisionBundle,
)
from pca_research_agent.evidence.relevance_blind_assessment import (
    RelevanceBlindScientificAssessment,
)
from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryBundle,
)
from pca_research_agent.evidence.relevance_models import (
    RelevanceScientificReview,
    RelevanceScreeningManifest,
)
from pca_research_agent.evidence.relevance_proposal_bundle import (
    RelevanceProposalBundleStored,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    SENSITIVE_FIELD_NAMES_V1,
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_RESULT_ID = re.compile(r"^relevance_result_bundle_[0-9a-f]{16}$")
_RESULT_FILE = "relevance_result_bundle.json"
_INDEX_FILE = "artifact_index.json"
_LOCK_FILE = ".result_bundles.lock"


class RelevanceResultBundleError(RuntimeError):
    """Raised when a managed Relevance result cannot be trusted."""


@dataclass(frozen=True, slots=True)
class RelevanceResultBundleStored:
    bundle: dict[str, Any]
    bundle_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


def build_relevance_result_bundle(
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
    decision_bundle: RelevanceModelAccessDecisionBundle,
    release_bundle: RelevanceExecutionReleaseBundle,
    proposal_bundle: RelevanceProposalBundleStored,
    proposal_request_artifact: Mapping[str, Any],
    proposal_receipt_artifact: Mapping[str, Any],
    review_request: Mapping[str, Any],
    review_request_artifact: Mapping[str, Any],
    review_intent: ControlEvent,
    assessment: RelevanceBlindScientificAssessment,
    assessment_artifact: Mapping[str, Any],
    mapped_review: RelevanceScientificReview,
    scientific_review_artifact: Mapping[str, Any],
    manifest: RelevanceScreeningManifest,
    manifest_artifact: Mapping[str, Any],
    manifest_index_artifact: Mapping[str, Any],
    review_host_assertion: Mapping[str, Any],
    actual_independence_assurance: str,
) -> dict[str, Any]:
    """Build one result before its review Host receipt and control binding exist."""

    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    proposal = proposal_bundle.bundle
    if (
        review_intent.schema_version != "7.0.0"
        or review_intent.action_type
        is not ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW
        or review_intent.relevance_attempt_id != proposal.relevance_attempt_id
        or review_intent.relevance_proposal_bundle_id
        != proposal.relevance_proposal_bundle_id
        or review_request.get("action_type")
        != "EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW"
        or review_request.get("relevance_workflow_id")
        != entry.relevance_workflow_id
        or assessment.workflow_id != entry.relevance_workflow_id
        or mapped_review.workflow_id != entry.relevance_workflow_id
        or manifest.workflow_id != entry.relevance_workflow_id
        or manifest.task_id != entry.task_id
    ):
        raise RelevanceResultBundleError(
            "Relevance result identities differ from the exact review action"
        )
    if manifest.review_model_provenance != assessment.model_provenance:
        raise RelevanceResultBundleError(
            "Terminal manifest review provenance differs from blind assessment"
        )
    records = [item for item in manifest.to_dict()["records"]]
    counts = {
        "relevant": manifest.relevant_count,
        "not_relevant": manifest.not_relevant_count,
        "insufficient_abstract": manifest.insufficient_abstract_count,
        "overrides": sum(
            item.review_action.value == "OVERRIDE" for item in manifest.records
        ),
        "blocked": manifest.blocked_count,
    }
    base = {
        "task_id": entry.task_id,
        "control_session_id": entry.control_session_id,
        "relevance_attempt_id": proposal.relevance_attempt_id,
        "source_action_intent_event_id": review_intent.event_id,
        "source_action_intent_sha256": _sha256(review_intent.to_dict()),
        "action_key_sha256": review_intent.action_key_sha256,
        "relevance_entry_id": entry.relevance_entry_id,
        "relevance_entry_artifact": entry_bundle.entry_artifact,
        "relevance_access_decision_id": decision.relevance_access_decision_id,
        "relevance_access_decision_artifact": decision_bundle.decision_artifact,
        "relevance_execution_release_id": release.relevance_execution_release_id,
        "relevance_execution_release_sha256": release.relevance_execution_release_sha256,
        "relevance_execution_release_artifact": release_bundle.release_artifact,
        "relevance_proposal_bundle_id": proposal.relevance_proposal_bundle_id,
        "relevance_proposal_bundle_artifact": (
            proposal_bundle.artifact_index_artifact
        ),
        "proposal_model_action_request_artifact": dict(
            proposal_request_artifact
        ),
        "proposal_model_action_receipt_artifact": dict(
            proposal_receipt_artifact
        ),
        "review_model_action_request_id": review_request[
            "model_action_request_id"
        ],
        "review_model_action_request_artifact": dict(review_request_artifact),
        "relevance_workflow_id": entry.relevance_workflow_id,
        "relevance_runtime_registry_sha256": entry.relevance_runtime_registry_sha256,
        "capability_descriptor_sha256": entry.capability_descriptor_sha256,
        "blind_review_prompt_version": entry.blind_review_prompt_version,
        "review_mapper_name": entry.review_mapper_name,
        "review_mapper_version": entry.review_mapper_version,
        "review_mapper_truth_table_sha256": (
            entry.review_mapper_truth_table_sha256
        ),
        "model_plan_sha256": decision.model_plan_sha256,
        "independent_review_minimum": decision.independent_review_minimum,
        "actual_independence_assurance": actual_independence_assurance,
        "runtime_verifiable_model_identity": False,
        "review_executor_identity_sha256": review_request[
            "model_executor_identity_sha256"
        ],
        "review_host_assertion": dict(review_host_assertion),
        "review_model_provenance": assessment.to_dict()["model_provenance"],
        "blind_assessment_artifact": dict(assessment_artifact),
        "scientific_review_artifact": dict(scientific_review_artifact),
        "screening_manifest_artifact": dict(manifest_artifact),
        "screening_artifact_index_artifact": dict(manifest_index_artifact),
        "screening_id": manifest.screening_id,
        "status": manifest.status.value,
        "records": records,
        "counts": counts,
        "warnings": list(manifest.warnings),
        "stage_completion": {
            "RelevanceProposal": "PASS",
            "LocalDeterministicCheck": "PASS",
            "RelevanceScientificReview": "PASS",
            "TerminalManifest": "PASS",
        },
        "model_access_authorized": True,
        "release_consumed": True,
        "screening_executed": True,
        "can_enter_claim_direction": False,
        "can_enter_claim_ledger": False,
    }
    result_id = f"relevance_result_bundle_{_sha256(base)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "relevance_result_bundle_id": result_id,
        **base,
    }
    payload = {**body, "bundle_sha256": _sha256(body)}
    validate_relevance_result_bundle(payload)
    return payload


def validate_relevance_result_bundle(payload: Mapping[str, Any]) -> None:
    """Validate schema, content ID, counts and closed downstream permissions."""

    value = dict(payload)
    _validate_schema(value, "relevance_result_bundle.schema.json")
    body = dict(value)
    digest = str(body.pop("bundle_sha256"))
    base = dict(body)
    base.pop("schema_version")
    result_id = str(base.pop("relevance_result_bundle_id"))
    if (
        not _RESULT_ID.fullmatch(result_id)
        or result_id != f"relevance_result_bundle_{_sha256(base)[:16]}"
        or digest != _sha256(body)
    ):
        raise RelevanceResultBundleError("Relevance result identity drifted")
    counts = dict(value["counts"])
    if (
        counts["relevant"]
        + counts["not_relevant"]
        + counts["insufficient_abstract"]
        + counts["blocked"]
        != len(value["records"])
        or value["screening_executed"] is not True
        or value["can_enter_claim_direction"] is not False
        or value["can_enter_claim_ledger"] is not False
    ):
        raise RelevanceResultBundleError(
            "Relevance result counts or permissions drifted"
        )


class RelevanceResultBundleStore:
    """Persist one immutable result and verify every referenced Artifact."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def persist(self, payload: Mapping[str, Any]) -> RelevanceResultBundleStored:
        value = dict(payload)
        validate_relevance_result_bundle(value)
        self._verify_references(value)
        task_id = str(value["task_id"])
        result_id = str(value["relevance_result_bundle_id"])
        collection = self._collection(task_id)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=RelevanceResultBundleError,
            invalid_directory_message="Relevance result Store directory is unsafe",
            create=True,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=RelevanceResultBundleError,
            invalid_lock_message="Relevance result Store lock is unsafe",
        ):
            target = collection / result_id
            if target.exists():
                existing = self._load_unlocked(
                    task_id=task_id,
                    result_id=result_id,
                )
                if existing.bundle != value:
                    raise RelevanceResultBundleError(
                        "Relevance result ID collided with different content"
                    )
                return existing
            content = _canonical(value)
            _reject_sensitive(content)
            index = self._build_index(value, content)
            index_content = _canonical(index)
            _reject_sensitive(index_content)
            staging = Path(
                tempfile.mkdtemp(prefix=".pending-relevance-result-", dir=collection)
            )
            staging.chmod(0o700)
            try:
                write_private(staging / _RESULT_FILE, content)
                write_private(staging / _INDEX_FILE, index_content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(collection)
            except BaseException:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
            return self._load_unlocked(task_id=task_id, result_id=result_id)

    def load(
        self,
        *,
        task_id: str,
        result_id: str,
    ) -> RelevanceResultBundleStored:
        _validate_path(task_id, result_id)
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=RelevanceResultBundleError,
            invalid_directory_message="Relevance result Store directory is unsafe",
            create=False,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=RelevanceResultBundleError,
            invalid_lock_message="Relevance result Store lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(task_id=task_id, result_id=result_id)

    def _load_unlocked(
        self,
        *,
        task_id: str,
        result_id: str,
    ) -> RelevanceResultBundleStored:
        target = self._collection(task_id) / result_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=RelevanceResultBundleError,
            invalid_directory_message="Relevance result bundle directory is unsafe",
            create=False,
        )
        if {path.name for path in target.iterdir()} != {_RESULT_FILE, _INDEX_FILE}:
            raise RelevanceResultBundleError("Relevance result file set changed")
        value, content = _read_json(target / _RESULT_FILE)
        index, index_content = _read_json(target / _INDEX_FILE)
        validate_relevance_result_bundle(value)
        _validate_schema(index, "relevance_result_bundle_artifact_index.schema.json")
        if value["task_id"] != task_id or value["relevance_result_bundle_id"] != result_id:
            raise RelevanceResultBundleError("Relevance result path identity drifted")
        self._verify_references(value)
        expected_index = self._build_index(value, content)
        if index != expected_index:
            raise RelevanceResultBundleError("Relevance result index drifted")
        bundle_artifact = artifact_reference(
            artifact_type="relevance_result_bundle",
            relative_path=(
                Path(task_id) / "relevance" / "result_bundles" / result_id / _RESULT_FILE
            ).as_posix(),
            content=content,
        )
        index_artifact = artifact_reference(
            artifact_type="relevance_result_bundle_artifact_index",
            relative_path=(
                Path(task_id) / "relevance" / "result_bundles" / result_id / _INDEX_FILE
            ).as_posix(),
            content=index_content,
        )
        return RelevanceResultBundleStored(
            bundle=value,
            bundle_artifact=bundle_artifact,
            artifact_index=index,
            artifact_index_artifact=index_artifact,
        )

    def _collection(self, task_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id):
            raise RelevanceResultBundleError("Relevance result task ID is invalid")
        return self._root / task_id / "relevance" / "result_bundles"

    def _verify_references(self, value: Mapping[str, Any]) -> None:
        for field in _REFERENCE_FIELDS:
            _verify_reference(self._root, value[field])

    def _build_index(
        self,
        value: Mapping[str, Any],
        content: bytes,
    ) -> dict[str, Any]:
        task_id = str(value["task_id"])
        result_id = str(value["relevance_result_bundle_id"])
        result_artifact = artifact_reference(
            artifact_type="relevance_result_bundle",
            relative_path=(
                Path(task_id) / "relevance" / "result_bundles" / result_id / _RESULT_FILE
            ).as_posix(),
            content=content,
        )
        files = [
            result_artifact,
            value["blind_assessment_artifact"],
            value["scientific_review_artifact"],
            value["screening_manifest_artifact"],
            value["screening_artifact_index_artifact"],
        ]
        identity = {
            "task_id": task_id,
            "relevance_result_bundle_id": result_id,
            "files": files,
        }
        return {
            "schema_version": "0.1.0",
            "artifact_index_id": f"relevance_result_index_{_sha256(identity)[:16]}",
            "task_id": task_id,
            "relevance_entry_id": value["relevance_entry_id"],
            "relevance_access_decision_id": value[
                "relevance_access_decision_id"
            ],
            "relevance_attempt_id": value["relevance_attempt_id"],
            "relevance_execution_release_sha256": value[
                "relevance_execution_release_sha256"
            ],
            "relevance_proposal_bundle_id": value[
                "relevance_proposal_bundle_id"
            ],
            "relevance_result_bundle_id": result_id,
            "terminal_status": "RELEVANCE_SCREENING_RESULT_BOUND",
            "files": files,
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": list(SENSITIVE_FIELD_NAMES_V1),
            },
        }


_REFERENCE_FIELDS = (
    "relevance_entry_artifact",
    "relevance_access_decision_artifact",
    "relevance_execution_release_artifact",
    "relevance_proposal_bundle_artifact",
    "proposal_model_action_request_artifact",
    "proposal_model_action_receipt_artifact",
    "review_model_action_request_artifact",
    "blind_assessment_artifact",
    "scientific_review_artifact",
    "screening_manifest_artifact",
    "screening_artifact_index_artifact",
)


def _verify_reference(root: Path, reference: Any) -> None:
    if not isinstance(reference, Mapping):
        raise RelevanceResultBundleError("Relevance result Artifact is invalid")
    relative = Path(str(reference.get("relative_path", "")))
    if relative.is_absolute() or any(part == ".." for part in relative.parts):
        raise RelevanceResultBundleError("Relevance result Artifact path is unsafe")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise RelevanceResultBundleError("Relevance result Artifact escapes root")
    content = _read_bytes(path)
    if (
        reference.get("byte_size") != len(content)
        or reference.get("sha256") != hashlib.sha256(content).hexdigest()
    ):
        raise RelevanceResultBundleError("Relevance result Artifact drifted")


def _validate_path(task_id: str, result_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _RESULT_ID.fullmatch(result_id):
        raise RelevanceResultBundleError("Relevance result path identity is invalid")


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    path = resource_root() / "schemas" / schema_name
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(
            dict(payload)
        )
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise RelevanceResultBundleError(
            "Relevance result failed schema validation"
        ) from error


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    content = _read_bytes(path)
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RelevanceResultBundleError("Relevance result JSON is invalid") from error
    if not isinstance(payload, dict) or _canonical(payload) != content:
        raise RelevanceResultBundleError("Relevance result JSON is not canonical")
    return payload, content


def _read_bytes(path: Path) -> bytes:
    try:
        metadata = path.lstat()
        content = path.read_bytes()
    except OSError as error:
        raise RelevanceResultBundleError("Relevance result Artifact is unavailable") from error
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise RelevanceResultBundleError("Relevance result Artifact is unsafe")
    return content


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=RelevanceResultBundleError,
        error_message="Relevance result JSON cannot be canonicalized",
    )


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=RelevanceResultBundleError,
        invalid_json_message="Relevance result credential scan cannot parse JSON",
        sensitive_field_message="Relevance result contains a sensitive field",
        nesting_message="Relevance result credential scan nesting is unsafe",
    )


def _sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()
