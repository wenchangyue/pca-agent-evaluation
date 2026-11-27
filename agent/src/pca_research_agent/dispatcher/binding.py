"""Strict, content-addressed semantic-dispatch classification binding."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.dispatcher.models import (
    DecisionSource,
    DispatchDecision,
    RequestKind,
    SemanticAssessment,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

SEMANTIC_CLASSIFICATION_CONTRACT_VERSION = "0.1.0"
SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR = 0.80
SEMANTIC_DISPATCH_POLICY_VERSION = "1.1.0"
SEMANTIC_DISPATCH_IDENTITY_VERSION = "0.1.0"
SEMANTIC_CLASSIFICATION_MAX_LIST_ITEMS = 64
SEMANTIC_CLASSIFICATION_MAX_STRING_LENGTH = 1000
SEMANTIC_CLASSIFICATION_RESULT_FIELDS = frozenset(
    {
        "request_kind",
        "confidence",
        "rationale",
        "subject_types",
        "suggested_playbook_families",
    }
)


class SemanticDispatchBindingError(RuntimeError):
    """Raised when a structured classification or immutable binding is untrusted."""


@dataclass(frozen=True, slots=True)
class SemanticDispatchClassificationBundle:
    task_id: str
    classification_id: str
    classification: dict[str, Any]
    classification_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]

    @property
    def assessment(self) -> SemanticAssessment:
        return semantic_assessment_from_payload(self.classification["semantic_assessment"])


@dataclass(frozen=True, slots=True)
class SemanticDispatchFailureBundle:
    task_id: str
    failure_terminal_id: str
    terminal: dict[str, Any]
    terminal_artifact: dict[str, Any]


def semantic_dispatcher_identity() -> dict[str, Any]:
    """Return the versioned deterministic identity used by M5 semantic dispatch."""

    payload: dict[str, Any] = {
        "schema_version": SEMANTIC_DISPATCH_IDENTITY_VERSION,
        "product_direction_conflict_gate_version": "1.0.0",
        "personal_clinical_request_gate_version": "1.0.0",
        "abstaining_rule_fallback": {
            "name": "RuleBasedSemanticClassifier",
            "version": "1.0.0",
        },
        "strict_classification_contract_version": (SEMANTIC_CLASSIFICATION_CONTRACT_VERSION),
        "minimum_automatic_decomposition_confidence": (SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR),
        "route_policy_version": SEMANTIC_DISPATCH_POLICY_VERSION,
    }
    payload["identity_sha256"] = _sha256(payload)
    return payload


def validate_semantic_classification_result(
    value: Mapping[str, Any],
) -> SemanticAssessment:
    """Validate the persisted five-field contract without permissive coercion."""

    if not isinstance(value, Mapping) or set(value) != SEMANTIC_CLASSIFICATION_RESULT_FIELDS:
        raise SemanticDispatchBindingError(
            "Semantic classification result must contain exactly the five contract fields"
        )
    try:
        request_kind = RequestKind(value["request_kind"])
    except (TypeError, ValueError) as error:
        raise SemanticDispatchBindingError(
            "Semantic classification request_kind is unknown"
        ) from error
    confidence = _strict_confidence(value["confidence"])
    rationale = _strict_string_list(value["rationale"], "rationale", empty_allowed=False)
    subject_types = _strict_string_list(
        value["subject_types"],
        "subject_types",
        empty_allowed=False,
    )
    playbooks = _strict_string_list(
        value["suggested_playbook_families"],
        "suggested_playbook_families",
        empty_allowed=True,
    )
    return SemanticAssessment(
        request_kind=request_kind,
        confidence=confidence,
        rationale=rationale,
        subject_types=subject_types,
        suggested_playbooks=playbooks,
        source=DecisionSource.OPERATOR_ATTESTED_STRUCTURED_MODEL,
    )


def semantic_assessment_from_payload(value: Mapping[str, Any]) -> SemanticAssessment:
    expected = {
        "request_kind",
        "confidence",
        "rationale",
        "subject_types",
        "suggested_playbooks",
        "source",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise SemanticDispatchBindingError("Stored semantic assessment has invalid fields")
    if value.get("source") != DecisionSource.OPERATOR_ATTESTED_STRUCTURED_MODEL.value:
        raise SemanticDispatchBindingError("Stored semantic assessment source is invalid")
    return SemanticAssessment(
        request_kind=RequestKind(value["request_kind"]),
        confidence=_strict_confidence(value["confidence"]),
        rationale=_strict_string_list(value["rationale"], "rationale", empty_allowed=False),
        subject_types=_strict_string_list(
            value["subject_types"], "subject_types", empty_allowed=False
        ),
        suggested_playbooks=_strict_string_list(
            value["suggested_playbooks"], "suggested_playbooks", empty_allowed=True
        ),
        source=DecisionSource.OPERATOR_ATTESTED_STRUCTURED_MODEL,
    )


class SemanticDispatchClassificationStore:
    """Persist and deep-verify one classification and its Artifact Index."""

    _TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
    _ID_PATTERN = re.compile(r"^semantic_dispatch_classification_[0-9a-f]{16}$")
    _INDEX_PATTERN = re.compile(r"^semantic_dispatch_artifact_index_[0-9a-f]{16}$")
    _FAILURE_PATTERN = re.compile(r"^semantic_dispatch_failure_terminal_[0-9a-f]{16}$")

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        schemas_root = resource_root() / "schemas"
        self._classification_schema = schemas_root / "semantic_dispatch_classification.schema.json"
        self._index_schema = schemas_root / "semantic_dispatch_artifact_index.schema.json"
        self._failure_schema = schemas_root / "semantic_dispatch_failure_terminal.schema.json"
        self._dispatch_schema = schemas_root / "dispatch_decision.schema.json"

    def persist(
        self,
        *,
        task_id: str,
        control_session_id: str,
        control_session_request_sha256: str,
        source_action_intent_event_id: str,
        source_action_key_sha256: str,
        model_action_request: Mapping[str, Any],
        model_action_request_artifact: Mapping[str, Any],
        model_executor_identity_sha256: str,
        structured_result: Mapping[str, Any],
        dispatch_decision: DispatchDecision,
    ) -> SemanticDispatchClassificationBundle:
        normalized_task = self._task_id(task_id)
        assessment = validate_semantic_classification_result(structured_result)
        identity = semantic_dispatcher_identity()
        assessment_payload = {
            "request_kind": assessment.request_kind.value,
            "confidence": assessment.confidence,
            "rationale": list(assessment.rationale),
            "subject_types": list(assessment.subject_types),
            "suggested_playbooks": list(assessment.suggested_playbooks),
            "source": assessment.source.value,
        }
        candidate = dict(structured_result)
        classification: dict[str, Any] = {
            "schema_version": "0.1.0",
            "classification_id": "",
            "task_id": normalized_task,
            "control_session_id": control_session_id,
            "control_session_request_sha256": control_session_request_sha256,
            "source_action_intent_event_id": source_action_intent_event_id,
            "source_action_key_sha256": source_action_key_sha256,
            "model_action_request_id": model_action_request.get("model_action_request_id"),
            "model_action_request_artifact": dict(model_action_request_artifact),
            "model_executor_identity_sha256": model_executor_identity_sha256,
            "dispatcher_identity": identity,
            "dispatcher_identity_sha256": identity["identity_sha256"],
            "classification_contract_version": (SEMANTIC_CLASSIFICATION_CONTRACT_VERSION),
            "classification_contract_sha256": semantic_classification_contract_sha256(),
            "minimum_automatic_decomposition_confidence": (
                SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
            ),
            "structured_result": candidate,
            "structured_result_sha256": _sha256(candidate),
            "semantic_assessment": assessment_payload,
            "dispatch_decision": dispatch_decision.to_dict(),
            "status": "BOUND",
        }
        classification["classification_id"] = _content_id(
            classification,
            field="classification_id",
            prefix="semantic_dispatch_classification_",
        )
        self._validate(classification, self._classification_schema)
        self._validate(classification["dispatch_decision"], self._dispatch_schema)
        classification_content = _canonical(classification)
        self._reject_sensitive(classification_content)
        directory = self._directory(
            normalized_task,
            classification["classification_id"],
            create=True,
        )
        classification_path = directory / "classification.json"
        classification_artifact = artifact_reference(
            artifact_type="semantic_dispatch_classification",
            relative_path=classification_path.relative_to(self._root).as_posix(),
            content=classification_content,
        )
        index: dict[str, Any] = {
            "schema_version": "1.0.0",
            "artifact_index_id": "",
            "task_id": normalized_task,
            "classification_id": classification["classification_id"],
            "classification_artifact": classification_artifact,
            "source_model_action_request_artifact": dict(model_action_request_artifact),
            "credential_scan": {
                "policy_version": "sensitive-json-fields-v1",
                "status": "PASSED",
            },
        }
        index["artifact_index_id"] = _content_id(
            index,
            field="artifact_index_id",
            prefix="semantic_dispatch_artifact_index_",
        )
        self._validate(index, self._index_schema)
        index_content = _canonical(index)
        self._reject_sensitive(index_content)
        index_path = directory / "artifact_index.json"
        with FileLock(
            directory.parent / ".semantic_dispatch.lock",
            error_type=SemanticDispatchBindingError,
            invalid_lock_message="Semantic dispatch lock is unsafe",
        ):
            if classification_path.exists() or index_path.exists():
                existing = self.load(
                    task_id=normalized_task,
                    classification_id=classification["classification_id"],
                )
                if existing.classification != classification or existing.artifact_index != index:
                    raise SemanticDispatchBindingError(
                        "Semantic classification ID binds different content"
                    )
                return existing
            write_private(classification_path, classification_content)
            write_private(index_path, index_content)
            fsync_directory(directory)
        return self.load(
            task_id=normalized_task,
            classification_id=classification["classification_id"],
        )

    def load(
        self,
        *,
        task_id: str,
        classification_id: str,
    ) -> SemanticDispatchClassificationBundle:
        normalized_task = self._task_id(task_id)
        if not self._ID_PATTERN.fullmatch(classification_id):
            raise SemanticDispatchBindingError("Semantic classification ID is invalid")
        directory = self._directory(normalized_task, classification_id, create=False)
        classification, classification_content = self._load_json(directory / "classification.json")
        index, index_content = self._load_json(directory / "artifact_index.json")
        self._validate(classification, self._classification_schema)
        self._validate(index, self._index_schema)
        self._validate(classification["dispatch_decision"], self._dispatch_schema)
        self._reject_sensitive(classification_content)
        self._reject_sensitive(index_content)
        if (
            classification.get("task_id") != normalized_task
            or classification.get("classification_id") != classification_id
            or _content_id(
                classification,
                field="classification_id",
                prefix="semantic_dispatch_classification_",
            )
            != classification_id
            or index.get("task_id") != normalized_task
            or index.get("classification_id") != classification_id
            or not self._INDEX_PATTERN.fullmatch(str(index.get("artifact_index_id", "")))
            or _content_id(
                index,
                field="artifact_index_id",
                prefix="semantic_dispatch_artifact_index_",
            )
            != index.get("artifact_index_id")
        ):
            raise SemanticDispatchBindingError("Semantic classification identity is invalid")
        classification_artifact = artifact_reference(
            artifact_type="semantic_dispatch_classification",
            relative_path=(directory / "classification.json").relative_to(self._root).as_posix(),
            content=classification_content,
        )
        if index.get("classification_artifact") != classification_artifact:
            raise SemanticDispatchBindingError("Semantic classification Artifact Index drifted")
        identity = semantic_dispatcher_identity()
        if (
            classification.get("dispatcher_identity") != identity
            or classification.get("dispatcher_identity_sha256") != identity["identity_sha256"]
            or classification.get("classification_contract_sha256")
            != semantic_classification_contract_sha256()
            or classification.get("structured_result_sha256")
            != _sha256(classification.get("structured_result"))
        ):
            raise SemanticDispatchBindingError("Semantic classification runtime identity drifted")
        expected_assessment = validate_semantic_classification_result(
            classification["structured_result"]
        )
        if expected_assessment != semantic_assessment_from_payload(
            classification["semantic_assessment"]
        ):
            raise SemanticDispatchBindingError("Stored semantic assessment drifted")
        artifact_index_artifact = artifact_reference(
            artifact_type="semantic_dispatch_artifact_index",
            relative_path=(directory / "artifact_index.json").relative_to(self._root).as_posix(),
            content=index_content,
        )
        return SemanticDispatchClassificationBundle(
            task_id=normalized_task,
            classification_id=classification_id,
            classification=classification,
            classification_artifact=classification_artifact,
            artifact_index=index,
            artifact_index_artifact=artifact_index_artifact,
        )

    def persist_failure(
        self,
        *,
        task_id: str,
        control_session_id: str,
        control_session_request_sha256: str,
        source_action_intent_event_id: str,
        source_action_key_sha256: str,
        model_action_request: Mapping[str, Any],
        model_action_request_artifact: Mapping[str, Any],
        model_executor_identity_sha256: str,
        structured_result_sha256: str,
        stage_receipts_sha256: str,
        failure_code: str,
        failure_reason: str,
    ) -> SemanticDispatchFailureBundle:
        """Persist the single failed classification attempt without raw model output."""

        normalized_task = self._task_id(task_id)
        reason = failure_reason.strip()
        if not reason or len(reason) > SEMANTIC_CLASSIFICATION_MAX_STRING_LENGTH:
            raise SemanticDispatchBindingError("Semantic dispatch failure reason is invalid")
        terminal: dict[str, Any] = {
            "schema_version": "0.1.0",
            "failure_terminal_id": "",
            "task_id": normalized_task,
            "control_session_id": control_session_id,
            "control_session_request_sha256": control_session_request_sha256,
            "source_action_intent_event_id": source_action_intent_event_id,
            "source_action_key_sha256": source_action_key_sha256,
            "model_action_request_id": model_action_request.get("model_action_request_id"),
            "model_action_request_artifact": dict(model_action_request_artifact),
            "model_executor_identity_sha256": model_executor_identity_sha256,
            "attempt_number": 1,
            "structured_result_sha256": structured_result_sha256,
            "stage_receipts_sha256": stage_receipts_sha256,
            "failure_code": failure_code,
            "failure_reason": reason,
            "retry_authorized": False,
            "status": "SEMANTIC_CLASSIFICATION_ATTEMPT_REJECTED",
        }
        terminal["failure_terminal_id"] = _content_id(
            terminal,
            field="failure_terminal_id",
            prefix="semantic_dispatch_failure_terminal_",
        )
        self._validate(terminal, self._failure_schema)
        content = _canonical(terminal)
        self._reject_sensitive(content)
        directory = self._failure_directory(
            normalized_task,
            terminal["failure_terminal_id"],
            create=True,
        )
        path = directory / "failure_terminal.json"
        with FileLock(
            directory.parent / ".semantic_dispatch_failures.lock",
            error_type=SemanticDispatchBindingError,
            invalid_lock_message="Semantic dispatch failure lock is unsafe",
        ):
            for candidate in sorted(directory.parent.iterdir()):
                if (
                    not candidate.is_dir()
                    or not self._FAILURE_PATTERN.fullmatch(candidate.name)
                    or not (candidate / "failure_terminal.json").exists()
                ):
                    continue
                existing = self.load_failure(
                    task_id=normalized_task,
                    failure_terminal_id=candidate.name,
                )
                if (
                    existing.terminal.get("source_action_intent_event_id")
                    == source_action_intent_event_id
                ):
                    if existing.terminal != terminal:
                        raise SemanticDispatchBindingError(
                            "Semantic dispatch intent already has a different failure terminal"
                        )
                    return existing
            if path.exists():
                existing = self.load_failure(
                    task_id=normalized_task,
                    failure_terminal_id=terminal["failure_terminal_id"],
                )
                if existing.terminal != terminal:
                    raise SemanticDispatchBindingError(
                        "Semantic dispatch failure ID binds different content"
                    )
                return existing
            write_private(path, content)
            fsync_directory(directory)
        return self.load_failure(
            task_id=normalized_task,
            failure_terminal_id=terminal["failure_terminal_id"],
        )

    def load_failure(
        self,
        *,
        task_id: str,
        failure_terminal_id: str,
    ) -> SemanticDispatchFailureBundle:
        normalized_task = self._task_id(task_id)
        if not self._FAILURE_PATTERN.fullmatch(failure_terminal_id):
            raise SemanticDispatchBindingError("Semantic dispatch failure terminal ID is invalid")
        directory = self._failure_directory(
            normalized_task,
            failure_terminal_id,
            create=False,
        )
        path = directory / "failure_terminal.json"
        terminal, content = self._load_json(path)
        self._validate(terminal, self._failure_schema)
        self._reject_sensitive(content)
        if (
            terminal.get("task_id") != normalized_task
            or terminal.get("failure_terminal_id") != failure_terminal_id
            or _content_id(
                terminal,
                field="failure_terminal_id",
                prefix="semantic_dispatch_failure_terminal_",
            )
            != failure_terminal_id
        ):
            raise SemanticDispatchBindingError(
                "Semantic dispatch failure terminal identity is invalid"
            )
        artifact = artifact_reference(
            artifact_type="semantic_dispatch_failure_terminal",
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )
        return SemanticDispatchFailureBundle(
            task_id=normalized_task,
            failure_terminal_id=failure_terminal_id,
            terminal=terminal,
            terminal_artifact=artifact,
        )

    def _directory(self, task_id: str, classification_id: str, *, create: bool) -> Path:
        directory = self._root / task_id / "coordinator" / "semantic_dispatch" / classification_id
        ensure_private_directory_chain(
            self._root,
            directory,
            error_type=SemanticDispatchBindingError,
            invalid_directory_message="Semantic dispatch directory is unsafe",
            create=create,
        )
        return directory

    def _failure_directory(
        self,
        task_id: str,
        failure_terminal_id: str,
        *,
        create: bool,
    ) -> Path:
        directory = (
            self._root
            / task_id
            / "coordinator"
            / "semantic_dispatch"
            / "failures"
            / failure_terminal_id
        )
        ensure_private_directory_chain(
            self._root,
            directory,
            error_type=SemanticDispatchBindingError,
            invalid_directory_message="Semantic dispatch failure directory is unsafe",
            create=create,
        )
        return directory

    @staticmethod
    def _load_json(path: Path) -> tuple[dict[str, Any], bytes]:
        try:
            metadata = path.lstat()
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SemanticDispatchBindingError("Cannot load semantic dispatch Artifact") from error
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
            or not isinstance(payload, dict)
            or content != _canonical(payload)
        ):
            raise SemanticDispatchBindingError("Semantic dispatch Artifact is unsafe")
        return payload, content

    @staticmethod
    def _validate(payload: Mapping[str, Any], schema_path: Path) -> None:
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise SemanticDispatchBindingError(
                "Semantic dispatch Artifact failed schema validation"
            ) from error

    @classmethod
    def _task_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not cls._TASK_PATTERN.fullmatch(value):
            raise SemanticDispatchBindingError("task_id is invalid")
        return value

    @staticmethod
    def _reject_sensitive(content: bytes) -> None:
        reject_sensitive_json_fields(
            content,
            error_type=SemanticDispatchBindingError,
            invalid_json_message="Semantic dispatch credential scan could not parse JSON",
            sensitive_field_message="Semantic dispatch Artifact contains credential-like fields",
            nesting_message="Semantic dispatch Artifact exceeds credential-scan nesting limit",
        )


def semantic_classification_contract_sha256() -> str:
    return _sha256(
        {
            "schema_version": SEMANTIC_CLASSIFICATION_CONTRACT_VERSION,
            "exact_fields": sorted(SEMANTIC_CLASSIFICATION_RESULT_FIELDS),
            "request_kind_vocabulary": [item.value for item in RequestKind],
            "confidence_type": "FINITE_JSON_NUMBER_NOT_BOOLEAN",
            "rationale": "NON_EMPTY_STRING_ARRAY",
            "subject_types": "NON_EMPTY_STRING_ARRAY",
            "suggested_playbook_families": "STRING_ARRAY",
            "maximum_list_items": SEMANTIC_CLASSIFICATION_MAX_LIST_ITEMS,
            "maximum_string_length": SEMANTIC_CLASSIFICATION_MAX_STRING_LENGTH,
        }
    )


def _strict_string_list(value: Any, field: str, *, empty_allowed: bool) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or (not empty_allowed and not value)
        or len(value) > SEMANTIC_CLASSIFICATION_MAX_LIST_ITEMS
    ):
        raise SemanticDispatchBindingError(f"{field} must be a JSON array")
    if any(
        not isinstance(item, str)
        or not item.strip()
        or item != item.strip()
        or len(item) > SEMANTIC_CLASSIFICATION_MAX_STRING_LENGTH
        for item in value
    ):
        raise SemanticDispatchBindingError(f"{field} contains an invalid string")
    return tuple(value)


def _strict_confidence(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise SemanticDispatchBindingError(
            "Semantic classification confidence must be one finite JSON number in [0, 1]"
        )
    return float(value)


def _canonical(value: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        value,
        error_type=SemanticDispatchBindingError,
        error_message="Cannot canonicalize semantic dispatch Artifact",
    )


def _sha256(value: Any) -> str:
    if not isinstance(value, Mapping):
        value = {"value": value}
    return hashlib.sha256(_canonical(value)).hexdigest()


def _content_id(payload: Mapping[str, Any], *, field: str, prefix: str) -> str:
    identity = dict(payload)
    identity[field] = ""
    return prefix + hashlib.sha256(_canonical(identity)).hexdigest()[:16]
