"""Immutable researcher authority over one exact managed Relevance result."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.relevance_result_bundle import (
    RelevanceResultBundleStored,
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

RELEVANCE_RESULT_CONFIRMATIONS = (
    "reviewed_exact_screening_manifest",
    "reviewed_decision_counts_overrides_and_blocks",
    "understands_abstract_only_relevance_scope",
    "understands_relevance_is_not_claim_support_or_quality",
    "understands_model_identity_is_self_asserted",
    "understands_no_automatic_downstream_permission",
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_RESULT_ID = re.compile(r"^relevance_result_bundle_[0-9a-f]{16}$")
_DECISION_ID = re.compile(r"^relevance_result_decision_[0-9a-f]{16}$")
_DECISION_FILE = "relevance_result_researcher_decision.json"


class RelevanceResultDecisionError(RuntimeError):
    """Raised when researcher authority over a result cannot be trusted."""


class RelevanceResultAction(StrEnum):
    ACCEPT = "ACCEPT"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class RelevanceResultResearcherDecision:
    schema_version: str
    relevance_result_decision_id: str
    decision_sha256: str
    task_id: str
    control_session_id: str
    relevance_entry_id: str
    relevance_access_decision_id: str
    relevance_attempt_id: str
    relevance_execution_release_sha256: str
    relevance_proposal_bundle_id: str
    relevance_result_bundle_id: str
    relevance_result_bundle_artifact: dict[str, Any]
    screening_id: str
    screening_manifest_artifact: dict[str, Any]
    result_status: str
    counts: dict[str, int]
    actual_independence_assurance: str
    runtime_verifiable_model_identity: bool
    action: RelevanceResultAction
    researcher_id: str
    researcher_assurance: str
    decision_reason: str
    confirmations: dict[str, bool]
    decided_at_utc: str
    can_enter_claim_direction: bool
    can_enter_claim_ledger: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action"] = self.action.value
        return payload


@dataclass(frozen=True, slots=True)
class RelevanceResultResearcherDecisionBundle:
    decision: RelevanceResultResearcherDecision
    decision_artifact: dict[str, Any]


def build_relevance_result_researcher_decision(
    *,
    result_bundle: RelevanceResultBundleStored,
    action: RelevanceResultAction | str,
    researcher_id: str,
    decision_reason: str,
    confirmations: Mapping[str, bool],
    decided_at_utc: str,
) -> RelevanceResultResearcherDecision:
    """Build a closed ACCEPT/REJECT decision over one exact result bundle."""

    try:
        normalized_action = RelevanceResultAction(action)
    except ValueError as error:
        raise RelevanceResultDecisionError(
            "Unsupported Relevance result decision"
        ) from error
    researcher = _required_text(researcher_id, "researcher_id", 200)
    reason = _required_text(decision_reason, "decision_reason", 2000)
    normalized_confirmations = _confirmations(confirmations)
    _validate_utc(decided_at_utc)
    result = result_bundle.bundle
    if (
        result.get("relevance_result_bundle_id") is None
        or result.get("can_enter_claim_direction") is not False
        or result.get("can_enter_claim_ledger") is not False
    ):
        raise RelevanceResultDecisionError(
            "Relevance result is not eligible for a researcher decision"
        )
    counts = {
        key: int(result["counts"][key])
        for key in (
            "relevant",
            "not_relevant",
            "insufficient_abstract",
            "overrides",
            "blocked",
        )
    }
    if normalized_action is RelevanceResultAction.ACCEPT and (
        result["status"] != "APPROVED" or counts["blocked"] != 0
    ):
        raise RelevanceResultDecisionError(
            "A blocked Relevance result cannot be accepted"
        )
    identity = {
        "task_id": result["task_id"],
        "control_session_id": result["control_session_id"],
        "relevance_entry_id": result["relevance_entry_id"],
        "relevance_access_decision_id": result[
            "relevance_access_decision_id"
        ],
        "relevance_attempt_id": result["relevance_attempt_id"],
        "relevance_execution_release_sha256": result[
            "relevance_execution_release_sha256"
        ],
        "relevance_proposal_bundle_id": result[
            "relevance_proposal_bundle_id"
        ],
        "relevance_result_bundle_id": result[
            "relevance_result_bundle_id"
        ],
        "relevance_result_bundle_artifact": (
            result_bundle.artifact_index_artifact
        ),
        "screening_id": result["screening_id"],
        "screening_manifest_artifact": result[
            "screening_manifest_artifact"
        ],
        "result_status": result["status"],
        "counts": counts,
        "actual_independence_assurance": result[
            "actual_independence_assurance"
        ],
        "runtime_verifiable_model_identity": False,
        "action": normalized_action.value,
        "researcher_id": researcher,
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "decision_reason": reason,
        "confirmations": normalized_confirmations,
        "can_enter_claim_direction": False,
        "can_enter_claim_ledger": False,
    }
    decision_id = f"relevance_result_decision_{_sha256(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "relevance_result_decision_id": decision_id,
        **identity,
        "decided_at_utc": decided_at_utc,
    }
    decision = RelevanceResultResearcherDecision(
        schema_version="0.1.0",
        relevance_result_decision_id=decision_id,
        decision_sha256=_sha256(body),
        task_id=str(identity["task_id"]),
        control_session_id=str(identity["control_session_id"]),
        relevance_entry_id=str(identity["relevance_entry_id"]),
        relevance_access_decision_id=str(
            identity["relevance_access_decision_id"]
        ),
        relevance_attempt_id=str(identity["relevance_attempt_id"]),
        relevance_execution_release_sha256=str(
            identity["relevance_execution_release_sha256"]
        ),
        relevance_proposal_bundle_id=str(
            identity["relevance_proposal_bundle_id"]
        ),
        relevance_result_bundle_id=str(identity["relevance_result_bundle_id"]),
        relevance_result_bundle_artifact=dict(
            result_bundle.artifact_index_artifact
        ),
        screening_id=str(identity["screening_id"]),
        screening_manifest_artifact=dict(result["screening_manifest_artifact"]),
        result_status=str(identity["result_status"]),
        counts=counts,
        actual_independence_assurance=str(
            identity["actual_independence_assurance"]
        ),
        runtime_verifiable_model_identity=False,
        action=normalized_action,
        researcher_id=researcher,
        researcher_assurance="SELF_ASSERTED_LOCAL_RESEARCHER",
        decision_reason=reason,
        confirmations=normalized_confirmations,
        decided_at_utc=decided_at_utc,
        can_enter_claim_direction=False,
        can_enter_claim_ledger=False,
    )
    _validate_schema(decision.to_dict())
    return decision


def validate_relevance_result_researcher_decision(
    decision: RelevanceResultResearcherDecision,
    *,
    result_bundle: RelevanceResultBundleStored,
) -> None:
    rebuilt = build_relevance_result_researcher_decision(
        result_bundle=result_bundle,
        action=decision.action,
        researcher_id=decision.researcher_id,
        decision_reason=decision.decision_reason,
        confirmations=decision.confirmations,
        decided_at_utc=decision.decided_at_utc,
    )
    if rebuilt != decision:
        raise RelevanceResultDecisionError(
            "Relevance result researcher decision identity drifted"
        )


class RelevanceResultResearcherDecisionStore:
    """Persist one immutable researcher decision per exact result bundle."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist(
        self,
        *,
        result_bundle: RelevanceResultBundleStored,
        decision: RelevanceResultResearcherDecision,
    ) -> RelevanceResultResearcherDecisionBundle:
        validate_relevance_result_researcher_decision(
            decision,
            result_bundle=result_bundle,
        )
        path = self._path(decision.task_id, decision.relevance_result_bundle_id)
        content = _canonical(decision.to_dict())
        _reject_sensitive(content)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=RelevanceResultDecisionError,
            invalid_directory_message="Relevance result decision Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=RelevanceResultDecisionError,
            invalid_lock_message="Relevance result decision lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read_private(path)
                if stored != decision.to_dict() or stored_content != content:
                    raise RelevanceResultDecisionError(
                        "Relevance result decision identity collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return RelevanceResultResearcherDecisionBundle(
            decision=decision,
            decision_artifact=artifact_reference(
                artifact_type="relevance_result_researcher_decision",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def load(
        self,
        *,
        result_bundle: RelevanceResultBundleStored,
    ) -> RelevanceResultResearcherDecisionBundle:
        result = result_bundle.bundle
        path = self._path(
            str(result["task_id"]),
            str(result["relevance_result_bundle_id"]),
        )
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=RelevanceResultDecisionError,
            invalid_directory_message="Relevance result decision Store is unsafe",
            create=False,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=RelevanceResultDecisionError,
            invalid_lock_message="Relevance result decision lock is unsafe",
            create=False,
            shared=True,
        ):
            payload, content = _read_private(path)
        _validate_schema(payload)
        decision = _from_dict(payload)
        validate_relevance_result_researcher_decision(
            decision,
            result_bundle=result_bundle,
        )
        return RelevanceResultResearcherDecisionBundle(
            decision=decision,
            decision_artifact=artifact_reference(
                artifact_type="relevance_result_researcher_decision",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def _path(self, task_id: str, result_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _RESULT_ID.fullmatch(result_id):
            raise RelevanceResultDecisionError(
                "Relevance result decision path identity is invalid"
            )
        return (
            self._root
            / task_id
            / "relevance"
            / "result_decisions"
            / result_id
            / _DECISION_FILE
        )


def _from_dict(payload: Mapping[str, Any]) -> RelevanceResultResearcherDecision:
    try:
        decision = RelevanceResultResearcherDecision(
            schema_version=str(payload["schema_version"]),
            relevance_result_decision_id=str(
                payload["relevance_result_decision_id"]
            ),
            decision_sha256=str(payload["decision_sha256"]),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            relevance_entry_id=str(payload["relevance_entry_id"]),
            relevance_access_decision_id=str(
                payload["relevance_access_decision_id"]
            ),
            relevance_attempt_id=str(payload["relevance_attempt_id"]),
            relevance_execution_release_sha256=str(
                payload["relevance_execution_release_sha256"]
            ),
            relevance_proposal_bundle_id=str(
                payload["relevance_proposal_bundle_id"]
            ),
            relevance_result_bundle_id=str(payload["relevance_result_bundle_id"]),
            relevance_result_bundle_artifact=dict(
                payload["relevance_result_bundle_artifact"]
            ),
            screening_id=str(payload["screening_id"]),
            screening_manifest_artifact=dict(
                payload["screening_manifest_artifact"]
            ),
            result_status=str(payload["result_status"]),
            counts={
                str(key): int(value)
                for key, value in dict(payload["counts"]).items()
            },
            actual_independence_assurance=str(
                payload["actual_independence_assurance"]
            ),
            runtime_verifiable_model_identity=bool(
                payload["runtime_verifiable_model_identity"]
            ),
            action=RelevanceResultAction(str(payload["action"])),
            researcher_id=str(payload["researcher_id"]),
            researcher_assurance=str(payload["researcher_assurance"]),
            decision_reason=str(payload["decision_reason"]),
            confirmations={
                str(key): value
                for key, value in dict(payload["confirmations"]).items()
            },
            decided_at_utc=str(payload["decided_at_utc"]),
            can_enter_claim_direction=bool(payload["can_enter_claim_direction"]),
            can_enter_claim_ledger=bool(payload["can_enter_claim_ledger"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RelevanceResultDecisionError(
            "Malformed Relevance result researcher decision"
        ) from error
    if not _DECISION_ID.fullmatch(decision.relevance_result_decision_id):
        raise RelevanceResultDecisionError(
            "Invalid Relevance result decision identity"
        )
    return decision


def _confirmations(value: Mapping[str, bool]) -> dict[str, bool]:
    if set(value) != set(RELEVANCE_RESULT_CONFIRMATIONS) or any(
        item is not True for item in value.values()
    ):
        raise RelevanceResultDecisionError(
            "Relevance result decision requires every exact confirmation"
        )
    return {key: True for key in RELEVANCE_RESULT_CONFIRMATIONS}


def _required_text(value: str, label: str, maximum: int) -> str:
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > maximum:
        raise RelevanceResultDecisionError(
            f"{label} must contain 1-{maximum} characters"
        )
    return normalized


def _validate_utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise RelevanceResultDecisionError(
            "decided_at_utc must be ISO-8601"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RelevanceResultDecisionError(
            "decided_at_utc must include a UTC offset"
        )


def _validate_schema(payload: Mapping[str, Any]) -> None:
    path = (
        resource_root()
        / "schemas"
        / "relevance_result_researcher_decision.schema.json"
    )
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise RelevanceResultDecisionError(
            "Relevance result researcher decision failed schema validation"
        ) from error


def _read_private(path: Path) -> tuple[dict[str, Any], bytes]:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise OSError
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RelevanceResultDecisionError(
            "Relevance result decision Artifact is unsafe"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise RelevanceResultDecisionError(
            "Relevance result decision Artifact is not canonical JSON"
        )
    return payload, content


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=RelevanceResultDecisionError,
        error_message="Relevance result decision JSON cannot be canonicalized",
    )


def _sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=RelevanceResultDecisionError,
        invalid_json_message="Relevance result decision is invalid JSON",
        sensitive_field_message="Relevance result decision contains a credential",
        nesting_message="Relevance result decision nesting is unsafe",
    )
