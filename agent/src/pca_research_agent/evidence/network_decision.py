"""Immutable researcher decision for one exact Evidence-entry bundle."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.entry_store import EvidenceEntryBundle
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

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_BUNDLE_ID = re.compile(r"^evidence_entry_[0-9a-f]{16}$")
_DECISION_ID = re.compile(r"^evidence_network_decision_[0-9a-f]{16}$")
_DECISION_FILE = "evidence_network_researcher_decision.json"
_INDEX_FILE = "artifact_index.json"

EVIDENCE_NETWORK_CONFIRMATIONS = (
    "reviewed_exact_query_and_scope",
    "understands_single_question_node_scope",
    "approves_ncbi_request_content",
    "approves_bounded_endpoint_sequence",
    "approves_experimental_capabilities",
    "understands_citation_identity_limit",
    "understands_no_automatic_relevance",
)


class EvidenceNetworkDecisionError(RuntimeError):
    """Raised when a network decision cannot be trusted."""


class EvidenceNetworkDecisionAction(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class EvidenceNetworkResearcherDecision:
    schema_version: str
    decision_id: str
    task_id: str
    control_session_id: str
    evidence_entry_bundle_id: str
    evidence_entry_index_artifact: dict[str, Any]
    candidate_id: str
    candidate_sha256: str
    query_sha256: str
    retmax: int
    sort: str
    selected_question_node_id: str
    ordered_lane: tuple[str, ...]
    action: EvidenceNetworkDecisionAction
    researcher_id: str
    researcher_assurance: str
    decision_reason: str
    confirmations: dict[str, bool]
    decided_at_utc: str
    decision_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))


@dataclass(frozen=True, slots=True)
class EvidenceNetworkDecisionBundle:
    decision: EvidenceNetworkResearcherDecision
    decision_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


def build_evidence_network_researcher_decision(
    *,
    entry: EvidenceEntryBundle,
    action: EvidenceNetworkDecisionAction | str,
    researcher_id: str,
    decision_reason: str,
    confirmations: Mapping[str, bool],
    decided_at_utc: str,
) -> EvidenceNetworkResearcherDecision:
    """Build a final decision from time-free input and the intent event time."""

    try:
        normalized_action = EvidenceNetworkDecisionAction(action)
    except ValueError as error:
        raise EvidenceNetworkDecisionError("Unsupported evidence network decision") from error
    researcher = _required_text(researcher_id, "researcher_id")
    reason = _required_text(decision_reason, "decision_reason")
    _validate_utc(decided_at_utc)
    normalized_confirmations = _confirmations(confirmations)
    positive = normalized_action is EvidenceNetworkDecisionAction.APPROVE
    if any(value is not positive for value in normalized_confirmations.values()):
        raise EvidenceNetworkDecisionError(
            "Evidence network confirmations conflict with the decision action"
        )
    candidate = entry.candidate
    if (
        entry.manifest.get("status") != "APPROVED_FOR_RESEARCHER_DECISION"
        or entry.artifact_index.get("terminal_status") != "RESEARCHER_DECISION_REQUIRED"
        or candidate.network_execution_authorized
    ):
        raise EvidenceNetworkDecisionError(
            "Evidence entry is not eligible for a researcher network decision"
        )
    time_free = {
        "task_id": entry.task_id,
        "control_session_id": candidate.control_session_id,
        "evidence_entry_bundle_id": entry.evidence_entry_bundle_id,
        "evidence_entry_index_artifact": entry.artifact_index_artifact,
        "candidate_id": candidate.candidate_id,
        "candidate_sha256": candidate.candidate_sha256,
        "query_sha256": hashlib.sha256(candidate.query.encode("utf-8")).hexdigest(),
        "retmax": candidate.retmax,
        "sort": candidate.sort,
        "selected_question_node_id": str(candidate.selected_question_node["node_id"]),
        "ordered_lane": list(candidate.ordered_lane),
        "action": normalized_action.value,
        "researcher_id": researcher,
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "decision_reason": reason,
        "confirmations": normalized_confirmations,
    }
    decision_id = (
        "evidence_network_decision_" + hashlib.sha256(_canonical(time_free)).hexdigest()[:16]
    )
    body = {
        "schema_version": "0.1.0",
        "decision_id": decision_id,
        **time_free,
        "decided_at_utc": decided_at_utc,
    }
    decision_sha256 = hashlib.sha256(_canonical(body)).hexdigest()
    decision = EvidenceNetworkResearcherDecision(
        schema_version="0.1.0",
        decision_id=decision_id,
        task_id=entry.task_id,
        control_session_id=candidate.control_session_id,
        evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
        evidence_entry_index_artifact=dict(entry.artifact_index_artifact),
        candidate_id=candidate.candidate_id,
        candidate_sha256=candidate.candidate_sha256,
        query_sha256=time_free["query_sha256"],
        retmax=candidate.retmax,
        sort=candidate.sort,
        selected_question_node_id=time_free["selected_question_node_id"],
        ordered_lane=tuple(candidate.ordered_lane),
        action=normalized_action,
        researcher_id=researcher,
        researcher_assurance="SELF_ASSERTED_LOCAL_RESEARCHER",
        decision_reason=reason,
        confirmations=normalized_confirmations,
        decided_at_utc=decided_at_utc,
        decision_sha256=decision_sha256,
    )
    return decision


class EvidenceNetworkDecisionStore:
    """Persist exactly one final decision per task and Evidence-entry bundle."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def persist(
        self,
        *,
        entry: EvidenceEntryBundle,
        decision: EvidenceNetworkResearcherDecision,
    ) -> EvidenceNetworkDecisionBundle:
        _validate_decision_identity(decision, entry=entry)
        collection = self._collection(decision.task_id)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=EvidenceNetworkDecisionError,
            invalid_directory_message="Evidence network decision directory is unsafe",
            create=True,
        )
        with FileLock(
            collection / ".decisions.lock",
            error_type=EvidenceNetworkDecisionError,
            invalid_lock_message="Evidence network decision lock is unsafe",
        ):
            target = collection / decision.evidence_entry_bundle_id
            if target.exists():
                existing = self._load_unlocked(
                    task_id=decision.task_id,
                    evidence_entry_bundle_id=decision.evidence_entry_bundle_id,
                )
                if existing.decision != decision:
                    raise EvidenceNetworkDecisionError(
                        "Evidence entry already has another final network decision"
                    )
                return existing
            decision_content = _canonical(decision.to_dict())
            _reject_credentials(decision_content)
            decision_artifact = artifact_reference(
                artifact_type="evidence_network_researcher_decision",
                relative_path=(
                    Path(decision.task_id)
                    / "evidence_network"
                    / "decisions"
                    / decision.evidence_entry_bundle_id
                    / _DECISION_FILE
                ).as_posix(),
                content=decision_content,
            )
            index = _decision_index(decision, decision_artifact)
            index_content = _canonical(index)
            _validate_schema(
                decision.to_dict(),
                self._schemas / "evidence_network_researcher_decision.schema.json",
            )
            _validate_schema(
                index,
                self._schemas / "evidence_network_decision_artifact_index.schema.json",
            )
            pending = Path(tempfile.mkdtemp(prefix=".pending-decision-", dir=collection))
            pending.chmod(0o700)
            try:
                write_private(pending / _DECISION_FILE, decision_content)
                write_private(pending / _INDEX_FILE, index_content)
                fsync_directory(pending)
                os.rename(pending, target)
                fsync_directory(collection)
            except BaseException:
                if pending.exists():
                    shutil.rmtree(pending)
                raise
            return self._load_unlocked(
                task_id=decision.task_id,
                evidence_entry_bundle_id=decision.evidence_entry_bundle_id,
            )

    def load(
        self,
        *,
        task_id: str,
        evidence_entry_bundle_id: str,
    ) -> EvidenceNetworkDecisionBundle:
        _validate_path_identity(task_id, evidence_entry_bundle_id)
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=EvidenceNetworkDecisionError,
            invalid_directory_message="Evidence network decision directory is unsafe",
            create=False,
        )
        with FileLock(
            collection / ".decisions.lock",
            error_type=EvidenceNetworkDecisionError,
            invalid_lock_message="Evidence network decision lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(
                task_id=task_id,
                evidence_entry_bundle_id=evidence_entry_bundle_id,
            )

    def _load_unlocked(
        self,
        *,
        task_id: str,
        evidence_entry_bundle_id: str,
    ) -> EvidenceNetworkDecisionBundle:
        _validate_path_identity(task_id, evidence_entry_bundle_id)
        target = self._collection(task_id) / evidence_entry_bundle_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=EvidenceNetworkDecisionError,
            invalid_directory_message="Evidence network decision bundle is unsafe",
            create=False,
        )
        if {path.name for path in target.iterdir()} != {_DECISION_FILE, _INDEX_FILE}:
            raise EvidenceNetworkDecisionError("Evidence network decision file set changed")
        decision_payload, decision_content = _read_private_json(target / _DECISION_FILE)
        index, index_content = _read_private_json(target / _INDEX_FILE)
        _validate_schema(
            decision_payload,
            self._schemas / "evidence_network_researcher_decision.schema.json",
        )
        _validate_schema(
            index,
            self._schemas / "evidence_network_decision_artifact_index.schema.json",
        )
        decision = _decision_from_dict(decision_payload)
        if (
            decision.task_id != task_id
            or decision.evidence_entry_bundle_id != evidence_entry_bundle_id
        ):
            raise EvidenceNetworkDecisionError(
                "Evidence network decision identity differs from its path"
            )
        decision_artifact = artifact_reference(
            artifact_type="evidence_network_researcher_decision",
            relative_path=(
                Path(task_id)
                / "evidence_network"
                / "decisions"
                / evidence_entry_bundle_id
                / _DECISION_FILE
            ).as_posix(),
            content=decision_content,
        )
        if index != _decision_index(decision, decision_artifact):
            raise EvidenceNetworkDecisionError("Evidence network decision index drifted")
        index_artifact = artifact_reference(
            artifact_type="evidence_network_decision_artifact_index",
            relative_path=(
                Path(task_id)
                / "evidence_network"
                / "decisions"
                / evidence_entry_bundle_id
                / _INDEX_FILE
            ).as_posix(),
            content=index_content,
        )
        return EvidenceNetworkDecisionBundle(
            decision=decision,
            decision_artifact=decision_artifact,
            artifact_index=index,
            artifact_index_artifact=index_artifact,
        )

    def _collection(self, task_id: str) -> Path:
        return self._root / task_id / "evidence_network" / "decisions"


def _validate_decision_identity(
    decision: EvidenceNetworkResearcherDecision,
    *,
    entry: EvidenceEntryBundle,
) -> None:
    if decision.schema_version != "0.1.0":
        raise EvidenceNetworkDecisionError("Unsupported evidence network decision schema")
    _validate_path_identity(decision.task_id, decision.evidence_entry_bundle_id)
    if not _DECISION_ID.fullmatch(decision.decision_id):
        raise EvidenceNetworkDecisionError("Invalid evidence network decision ID")
    rebuilt = (
        build_evidence_network_researcher_decision(
            entry=entry,
            action=decision.action,
            researcher_id=decision.researcher_id,
            decision_reason=decision.decision_reason,
            confirmations=decision.confirmations,
            decided_at_utc=decision.decided_at_utc,
        )
        if decision.decision_sha256
        else decision
    )
    if rebuilt != decision:
        raise EvidenceNetworkDecisionError(
            "Evidence network decision differs from deterministic validation"
        )


def _decision_from_dict(payload: Mapping[str, Any]) -> EvidenceNetworkResearcherDecision:
    try:
        return EvidenceNetworkResearcherDecision(
            schema_version=str(payload["schema_version"]),
            decision_id=str(payload["decision_id"]),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            evidence_entry_bundle_id=str(payload["evidence_entry_bundle_id"]),
            evidence_entry_index_artifact=dict(payload["evidence_entry_index_artifact"]),
            candidate_id=str(payload["candidate_id"]),
            candidate_sha256=str(payload["candidate_sha256"]),
            query_sha256=str(payload["query_sha256"]),
            retmax=int(payload["retmax"]),
            sort=str(payload["sort"]),
            selected_question_node_id=str(payload["selected_question_node_id"]),
            ordered_lane=tuple(str(value) for value in payload["ordered_lane"]),
            action=EvidenceNetworkDecisionAction(str(payload["action"])),
            researcher_id=str(payload["researcher_id"]),
            researcher_assurance=str(payload["researcher_assurance"]),
            decision_reason=str(payload["decision_reason"]),
            confirmations={
                str(key): bool(value) for key, value in dict(payload["confirmations"]).items()
            },
            decided_at_utc=str(payload["decided_at_utc"]),
            decision_sha256=str(payload["decision_sha256"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceNetworkDecisionError("Malformed evidence network decision") from error


def _decision_index(
    decision: EvidenceNetworkResearcherDecision,
    decision_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    identity = {
        "task_id": decision.task_id,
        "evidence_entry_bundle_id": decision.evidence_entry_bundle_id,
        "decision_id": decision.decision_id,
        "decision_artifact": dict(decision_artifact),
    }
    return {
        "schema_version": "0.1.0",
        "artifact_index_id": (
            "evidence_network_decision_index_"
            + hashlib.sha256(_canonical(identity)).hexdigest()[:16]
        ),
        **identity,
        "files": [dict(decision_artifact)],
    }


def _confirmations(value: Mapping[str, bool]) -> dict[str, bool]:
    if set(value) != set(EVIDENCE_NETWORK_CONFIRMATIONS):
        raise EvidenceNetworkDecisionError(
            "Evidence network decision requires every exact confirmation"
        )
    if any(type(item) is not bool for item in value.values()):
        raise EvidenceNetworkDecisionError("Evidence network confirmations must be boolean")
    return {key: bool(value[key]) for key in EVIDENCE_NETWORK_CONFIRMATIONS}


def _required_text(value: str, label: str) -> str:
    normalized = " ".join(str(value).split())
    if not normalized:
        raise EvidenceNetworkDecisionError(f"{label} must not be empty")
    return normalized


def _validate_utc(value: str) -> None:
    from datetime import datetime

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise EvidenceNetworkDecisionError("decided_at_utc must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise EvidenceNetworkDecisionError("decided_at_utc must include a UTC offset")


def _validate_path_identity(task_id: str, bundle_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _BUNDLE_ID.fullmatch(bundle_id):
        raise EvidenceNetworkDecisionError("Invalid evidence network decision path identity")


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=EvidenceNetworkDecisionError,
        error_message="Evidence network decision JSON cannot be canonicalized",
    )


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_compatible(item) for item in value]
    if isinstance(value, StrEnum):
        return value.value
    return value


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=EvidenceNetworkDecisionError,
        invalid_json_message="Evidence network decision is invalid JSON",
        sensitive_field_message="Evidence network decision contains a credential field",
        nesting_message="Evidence network decision nesting is unsafe",
    )


def _read_private_json(path: Path) -> tuple[dict[str, Any], bytes]:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise OSError
        if metadata.st_mode & 0o077:
            raise OSError
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceNetworkDecisionError(
            "Evidence network decision Artifact is unsafe"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise EvidenceNetworkDecisionError(
            "Evidence network decision Artifact is not canonical JSON"
        )
    _reject_credentials(content)
    return payload, content


def _validate_schema(payload: Mapping[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise EvidenceNetworkDecisionError(
            f"Evidence network decision failed Schema validation: {path.name}"
        ) from error
