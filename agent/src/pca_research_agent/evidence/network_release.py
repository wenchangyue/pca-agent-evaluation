"""Current execution release for one approved Evidence network decision."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.entry_store import EvidenceEntryBundle
from pca_research_agent.evidence.network_decision import (
    EvidenceNetworkDecisionAction,
    EvidenceNetworkDecisionBundle,
)
from pca_research_agent.evidence.provenance import (
    PUBMED_CITATION_CAPABILITY,
    PUBMED_SEARCH_CAPABILITY,
    capability_descriptor_sha256,
    evidence_execution_request_sha256,
)
from pca_research_agent.evidence.runtime_registry import EvidenceRuntimeRegistry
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
_RELEASE_ID = re.compile(r"^evidence_network_release_[0-9a-f]{16}$")
_RELEASE_FILE = "evidence_network_execution_release.json"
_INDEX_FILE = "artifact_index.json"
_NETWORK_ENDPOINT_COUNT = 3
_NETWORK_PERSISTENCE_MARGIN_SECONDS = 20.0


class EvidenceNetworkReleaseError(RuntimeError):
    """Raised when a network release cannot be trusted."""


@dataclass(frozen=True, slots=True)
class EvidenceNetworkExecutionRelease:
    schema_version: str
    release_id: str
    release_sha256: str
    task_id: str
    control_session_id: str
    source_control_revision: int
    source_control_event_sha256: str
    evidence_entry_bundle_id: str
    evidence_entry_index_artifact: dict[str, Any]
    decision_id: str
    decision_artifact: dict[str, Any]
    candidate_id: str
    candidate_sha256: str
    selected_question_node_id: str
    ordered_lane: tuple[str, ...]
    question_bound_pubmed_search_request: dict[str, Any]
    pubmed_search_execution_request: dict[str, Any]
    execution_request_sha256: str
    capability_registry_sha256: str
    selection_policy_registry_sha256: str
    playbook_registry_sha256: str
    evidence_runtime_registry_sha256: str
    search_descriptor_sha256: str
    citation_descriptor_sha256: str
    network_policy: dict[str, Any]
    credential_preflight: dict[str, bool]
    execution_attempt_number: int
    release_status: str
    blocker_codes: tuple[str, ...]
    query_semantic_contract: dict[str, Any] | None = None
    result_set_policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = _json_compatible(asdict(self))
        fields = _RELEASE_FIELDS_BY_VERSION.get(self.schema_version)
        if fields is None:
            raise EvidenceNetworkReleaseError("Unsupported Evidence network release schema version")
        known_fields = set().union(*_RELEASE_FIELDS_BY_VERSION.values())
        if set(payload) != known_fields or not fields <= set(payload):
            raise EvidenceNetworkReleaseError(
                "Evidence network release fields differ from version projection"
            )
        return {key: value for key, value in payload.items() if key in fields}


@dataclass(frozen=True, slots=True)
class EvidenceNetworkReleaseBundle:
    release: EvidenceNetworkExecutionRelease
    release_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


_RELEASE_FIELDS_V0_1 = frozenset(
    {
        "schema_version",
        "release_id",
        "release_sha256",
        "task_id",
        "control_session_id",
        "source_control_revision",
        "source_control_event_sha256",
        "evidence_entry_bundle_id",
        "evidence_entry_index_artifact",
        "decision_id",
        "decision_artifact",
        "candidate_id",
        "candidate_sha256",
        "selected_question_node_id",
        "ordered_lane",
        "question_bound_pubmed_search_request",
        "pubmed_search_execution_request",
        "execution_request_sha256",
        "capability_registry_sha256",
        "selection_policy_registry_sha256",
        "playbook_registry_sha256",
        "evidence_runtime_registry_sha256",
        "search_descriptor_sha256",
        "citation_descriptor_sha256",
        "network_policy",
        "credential_preflight",
        "execution_attempt_number",
        "release_status",
        "blocker_codes",
    }
)
_RELEASE_FIELDS_BY_VERSION = {
    "0.1.0": _RELEASE_FIELDS_V0_1,
    "0.2.0": _RELEASE_FIELDS_V0_1 | {"query_semantic_contract"},
    "0.3.0": _RELEASE_FIELDS_V0_1 | {"query_semantic_contract", "result_set_policy"},
}


def build_evidence_network_execution_release(
    *,
    entry: EvidenceEntryBundle,
    decision_bundle: EvidenceNetworkDecisionBundle,
    source_control_revision: int,
    source_control_event_sha256: str,
    contact_email_configured: bool,
    api_key_configured: bool,
    capability_registry: CapabilityRegistry | None = None,
    evidence_runtime_registry: EvidenceRuntimeRegistry | None = None,
    enable_query_semantic_gate: bool = False,
    maximum_total_count_for_citation: int | None = None,
) -> EvidenceNetworkExecutionRelease:
    """Freeze current authority before any network adapter is constructed."""

    capabilities = capability_registry or CapabilityRegistry()
    runtimes = evidence_runtime_registry or EvidenceRuntimeRegistry(capabilities)
    decision = decision_bundle.decision
    candidate = entry.candidate
    if decision.action is not EvidenceNetworkDecisionAction.APPROVE:
        raise EvidenceNetworkReleaseError("Rejected evidence entry cannot receive a release")
    if (
        decision.task_id != entry.task_id
        or decision.evidence_entry_bundle_id != entry.evidence_entry_bundle_id
        or decision.evidence_entry_index_artifact != entry.artifact_index_artifact
        or decision.candidate_sha256 != candidate.candidate_sha256
    ):
        raise EvidenceNetworkReleaseError("Decision differs from its exact Evidence entry")
    if source_control_revision < 1:
        raise EvidenceNetworkReleaseError("source_control_revision must be positive")
    _sha(source_control_event_sha256, "source_control_event_sha256")
    descriptors = {(item.capability_id, item.version): item for item in capabilities.capabilities()}
    search = descriptors[PUBMED_SEARCH_CAPABILITY]
    citation = descriptors[PUBMED_CITATION_CAPABILITY]
    blockers: list[str] = []
    current = {
        "capability_registry_sha256": capabilities.registry_sha256,
        "selection_policy_registry_sha256": (capabilities.selection_policy_registry_sha256),
        "playbook_registry_sha256": capabilities.playbook_registry_sha256,
        "evidence_runtime_registry_sha256": runtimes.registry_sha256,
        "search_descriptor_sha256": capability_descriptor_sha256(search),
        "citation_descriptor_sha256": capability_descriptor_sha256(citation),
    }
    for field, observed in current.items():
        if getattr(candidate, field) != observed:
            blockers.append(f"CURRENT_{field.upper()}_MISMATCH")
    if not contact_email_configured:
        blockers.append("NCBI_CONTACT_EMAIL_NOT_CONFIGURED")
    query_semantic_contract: dict[str, Any] | None = None
    result_set_policy: dict[str, Any] | None = None
    release_schema_version = "0.1.0"
    if enable_query_semantic_gate:
        from pca_research_agent.evidence.query_semantics import (
            QuerySemanticValidationMode,
            compile_query_semantic_contract,
        )

        release_schema_version = "0.2.0"
        compiled_contract = compile_query_semantic_contract(
            candidate.query,
            validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        )
        query_semantic_contract = compiled_contract.to_dict()
        if compiled_contract.compile_status != "SUPPORTED":
            blockers.append("QUERY_CONTRACT_UNSUPPORTED")
    if maximum_total_count_for_citation is not None:
        if not enable_query_semantic_gate:
            raise EvidenceNetworkReleaseError(
                "Result-set limit requires the prospective query semantic gate"
            )
        if (
            type(maximum_total_count_for_citation) is not int
            or not 1 <= maximum_total_count_for_citation <= 100
        ):
            raise EvidenceNetworkReleaseError(
                "Result-set limit must be an integer between 1 and 100"
            )
        if candidate.retmax > maximum_total_count_for_citation:
            raise EvidenceNetworkReleaseError(
                "Released retmax exceeds the unbounded result-set limit"
            )
        release_schema_version = "0.3.0"
        result_set_policy = {
            "schema_version": "0.1.0",
            "maximum_unbounded_total_count": maximum_total_count_for_citation,
            "on_exceed": "STOP_BEFORE_CITATION",
            "silent_truncation_allowed": False,
            "query_refinement_predecessor_artifacts": [],
        }
    execution_request_sha256 = evidence_execution_request_sha256(
        candidate.pubmed_search_execution_request
    )
    task_lock_budget_diagnostic_seconds = compute_task_lock_budget_diagnostic_seconds(
        request_timeout_seconds=20.0,
        max_attempts_per_endpoint=3,
        global_minimum_interval_seconds=0.34,
    )
    status = "READY_FOR_NETWORK_EXECUTION" if not blockers else "BLOCKED"
    identity = {
        "task_id": entry.task_id,
        "control_session_id": candidate.control_session_id,
        "source_control_revision": source_control_revision,
        "source_control_event_sha256": source_control_event_sha256,
        "evidence_entry_bundle_id": entry.evidence_entry_bundle_id,
        "evidence_entry_index_artifact": entry.artifact_index_artifact,
        "decision_id": decision.decision_id,
        "decision_artifact": decision_bundle.decision_artifact,
        "candidate_id": candidate.candidate_id,
        "candidate_sha256": candidate.candidate_sha256,
        "selected_question_node_id": decision.selected_question_node_id,
        "ordered_lane": list(candidate.ordered_lane),
        "question_bound_pubmed_search_request": (candidate.question_bound_pubmed_search_request),
        "pubmed_search_execution_request": candidate.pubmed_search_execution_request,
        "execution_request_sha256": execution_request_sha256,
        **current,
        "network_policy": {
            "schema_version": "0.1.0",
            "https_hostname_allowlist": ["eutils.ncbi.nlm.nih.gov"],
            "operations": ["PUBMED_ESEARCH", "PUBMED_ESUMMARY", "PUBMED_EFETCH"],
            "follow_redirects": False,
            "global_minimum_interval_seconds": 0.34,
            "request_timeout_seconds": 20.0,
            "max_attempts_per_endpoint": 3,
            "task_lock_budget_diagnostic_seconds": (task_lock_budget_diagnostic_seconds),
            "max_efetch_bytes": 20_000_000,
            "tool_email_registration_status": "UNVERIFIED",
            "policy_reference": "https://www.ncbi.nlm.nih.gov/books/NBK25497/",
        },
        "credential_preflight": {
            "contact_email_configured": bool(contact_email_configured),
            "api_key_configured": bool(api_key_configured),
        },
        "execution_attempt_number": 1,
        "release_status": status,
        "blocker_codes": sorted(blockers),
    }
    if query_semantic_contract is not None:
        identity["query_semantic_contract"] = query_semantic_contract
    if result_set_policy is not None:
        identity["result_set_policy"] = result_set_policy
    release_id = "evidence_network_release_" + hashlib.sha256(_canonical(identity)).hexdigest()[:16]
    body = {
        "schema_version": release_schema_version,
        "release_id": release_id,
        **identity,
    }
    release_sha256 = hashlib.sha256(_canonical(body)).hexdigest()
    return EvidenceNetworkExecutionRelease(
        schema_version=release_schema_version,
        release_id=release_id,
        release_sha256=release_sha256,
        task_id=entry.task_id,
        control_session_id=candidate.control_session_id,
        source_control_revision=source_control_revision,
        source_control_event_sha256=source_control_event_sha256,
        evidence_entry_bundle_id=entry.evidence_entry_bundle_id,
        evidence_entry_index_artifact=dict(entry.artifact_index_artifact),
        decision_id=decision.decision_id,
        decision_artifact=dict(decision_bundle.decision_artifact),
        candidate_id=candidate.candidate_id,
        candidate_sha256=candidate.candidate_sha256,
        selected_question_node_id=decision.selected_question_node_id,
        ordered_lane=tuple(candidate.ordered_lane),
        question_bound_pubmed_search_request=dict(candidate.question_bound_pubmed_search_request),
        pubmed_search_execution_request=dict(candidate.pubmed_search_execution_request),
        execution_request_sha256=execution_request_sha256,
        capability_registry_sha256=current["capability_registry_sha256"],
        selection_policy_registry_sha256=current["selection_policy_registry_sha256"],
        playbook_registry_sha256=current["playbook_registry_sha256"],
        evidence_runtime_registry_sha256=current["evidence_runtime_registry_sha256"],
        search_descriptor_sha256=current["search_descriptor_sha256"],
        citation_descriptor_sha256=current["citation_descriptor_sha256"],
        network_policy=dict(identity["network_policy"]),
        credential_preflight=dict(identity["credential_preflight"]),
        execution_attempt_number=1,
        release_status=status,
        blocker_codes=tuple(sorted(blockers)),
        query_semantic_contract=(
            dict(query_semantic_contract) if query_semantic_contract is not None else None
        ),
        result_set_policy=(dict(result_set_policy) if result_set_policy is not None else None),
    )


class EvidenceNetworkReleaseStore:
    """Persist immutable content-addressed execution releases."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def persist(
        self,
        release: EvidenceNetworkExecutionRelease,
    ) -> EvidenceNetworkReleaseBundle:
        _validate_release(release)
        collection = self._root / release.task_id / "evidence_network" / "releases"
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=EvidenceNetworkReleaseError,
            invalid_directory_message="Evidence network release directory is unsafe",
            create=True,
        )
        with FileLock(
            collection / ".releases.lock",
            error_type=EvidenceNetworkReleaseError,
            invalid_lock_message="Evidence network release lock is unsafe",
        ):
            target = collection / release.release_id
            if target.exists():
                existing = self._load_unlocked(release.task_id, release.release_id)
                if existing.release != release:
                    raise EvidenceNetworkReleaseError(
                        "Evidence network release ID collided with different content"
                    )
                return existing
            release_content = _canonical(release.to_dict())
            _reject_credentials(release_content)
            reference = artifact_reference(
                artifact_type="evidence_network_execution_release",
                relative_path=(
                    Path(release.task_id)
                    / "evidence_network"
                    / "releases"
                    / release.release_id
                    / _RELEASE_FILE
                ).as_posix(),
                content=release_content,
            )
            index = _index(release, reference)
            _validate_schema(
                release.to_dict(),
                _release_schema_path(self._schemas, release.schema_version),
            )
            _validate_schema(
                index,
                self._schemas / "evidence_network_release_artifact_index.schema.json",
            )
            pending = Path(tempfile.mkdtemp(prefix=".pending-release-", dir=collection))
            pending.chmod(0o700)
            try:
                write_private(pending / _RELEASE_FILE, release_content)
                write_private(pending / _INDEX_FILE, _canonical(index))
                fsync_directory(pending)
                os.rename(pending, target)
                fsync_directory(collection)
            except BaseException:
                if pending.exists():
                    shutil.rmtree(pending)
                raise
            return self._load_unlocked(release.task_id, release.release_id)

    def load(self, *, task_id: str, release_id: str) -> EvidenceNetworkReleaseBundle:
        _path_identity(task_id, release_id)
        collection = self._root / task_id / "evidence_network" / "releases"
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=EvidenceNetworkReleaseError,
            invalid_directory_message="Evidence network release directory is unsafe",
            create=False,
        )
        with FileLock(
            collection / ".releases.lock",
            error_type=EvidenceNetworkReleaseError,
            invalid_lock_message="Evidence network release lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(task_id, release_id)

    def _load_unlocked(self, task_id: str, release_id: str) -> EvidenceNetworkReleaseBundle:
        _path_identity(task_id, release_id)
        target = self._root / task_id / "evidence_network" / "releases" / release_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=EvidenceNetworkReleaseError,
            invalid_directory_message="Evidence network release bundle is unsafe",
            create=False,
        )
        if {item.name for item in target.iterdir()} != {_RELEASE_FILE, _INDEX_FILE}:
            raise EvidenceNetworkReleaseError("Evidence network release file set changed")
        payload, content = _read(target / _RELEASE_FILE)
        index, index_content = _read(target / _INDEX_FILE)
        _validate_schema(
            payload,
            _release_schema_path(self._schemas, str(payload.get("schema_version"))),
        )
        _validate_schema(
            index,
            self._schemas / "evidence_network_release_artifact_index.schema.json",
        )
        release = _release_from_dict(payload)
        _validate_release(release)
        if release.task_id != task_id or release.release_id != release_id:
            raise EvidenceNetworkReleaseError("Evidence network release path drifted")
        reference = artifact_reference(
            artifact_type="evidence_network_execution_release",
            relative_path=(
                Path(task_id) / "evidence_network" / "releases" / release_id / _RELEASE_FILE
            ).as_posix(),
            content=content,
        )
        if index != _index(release, reference):
            raise EvidenceNetworkReleaseError("Evidence network release index drifted")
        return EvidenceNetworkReleaseBundle(
            release=release,
            release_artifact=reference,
            artifact_index=index,
            artifact_index_artifact=artifact_reference(
                artifact_type="evidence_network_release_artifact_index",
                relative_path=(
                    Path(task_id) / "evidence_network" / "releases" / release_id / _INDEX_FILE
                ).as_posix(),
                content=index_content,
            ),
        )


def _validate_release(release: EvidenceNetworkExecutionRelease) -> None:
    _path_identity(release.task_id, release.release_id)
    body = release.to_dict()
    observed = body.pop("release_sha256")
    if hashlib.sha256(_canonical(body)).hexdigest() != observed:
        raise EvidenceNetworkReleaseError("Evidence network release identity drifted")
    _sha(release.source_control_event_sha256, "source_control_event_sha256")
    _sha(release.execution_request_sha256, "execution_request_sha256")
    if release.release_status not in {"READY_FOR_NETWORK_EXECUTION", "BLOCKED"}:
        raise EvidenceNetworkReleaseError("Unsupported evidence network release status")
    if release.schema_version == "0.1.0":
        if release.query_semantic_contract is not None or release.result_set_policy is not None:
            raise EvidenceNetworkReleaseError(
                "Legacy evidence network release cannot carry later gates"
            )
    elif release.schema_version in {"0.2.0", "0.3.0"}:
        contract = release.query_semantic_contract
        from pca_research_agent.evidence.query_semantics import (
            QuerySemanticValidationMode,
            compile_query_semantic_contract,
        )

        expected_contract = compile_query_semantic_contract(
            str(release.question_bound_pubmed_search_request.get("query", "")),
            validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        ).to_dict()
        if (
            not isinstance(contract, dict)
            or contract != expected_contract
            or contract.get("validation_mode") != "PROSPECTIVE_GATE"
            or contract.get("approved_query")
            != release.question_bound_pubmed_search_request.get("query")
        ):
            raise EvidenceNetworkReleaseError(
                "Query semantic contract differs from the released request"
            )
        supported = contract.get("compile_status") == "SUPPORTED"
        if supported is not ("QUERY_CONTRACT_UNSUPPORTED" not in release.blocker_codes):
            raise EvidenceNetworkReleaseError("Query semantic release gate is inconsistent")
        if release.schema_version == "0.2.0":
            if release.result_set_policy is not None:
                raise EvidenceNetworkReleaseError(
                    "Evidence network release v0.2 cannot carry result-set policy"
                )
        else:
            policy = release.result_set_policy
            if not isinstance(policy, dict) or policy != {
                "schema_version": "0.1.0",
                "maximum_unbounded_total_count": policy.get("maximum_unbounded_total_count"),
                "on_exceed": "STOP_BEFORE_CITATION",
                "silent_truncation_allowed": False,
                "query_refinement_predecessor_artifacts": [],
            }:
                raise EvidenceNetworkReleaseError("Evidence network result-set policy is invalid")
            maximum = policy["maximum_unbounded_total_count"]
            if (
                type(maximum) is not int
                or not 1 <= maximum <= 100
                or int(release.question_bound_pubmed_search_request.get("retmax", 0)) > maximum
            ):
                raise EvidenceNetworkReleaseError(
                    "Evidence network result-set limit is inconsistent"
                )
    else:
        raise EvidenceNetworkReleaseError("Unsupported evidence network release version")
    if (release.release_status == "READY_FOR_NETWORK_EXECUTION") is not (
        not release.blocker_codes
        and release.credential_preflight.get("contact_email_configured") is True
    ):
        raise EvidenceNetworkReleaseError("Evidence network release gate is inconsistent")


def _release_from_dict(payload: dict[str, Any]) -> EvidenceNetworkExecutionRelease:
    try:
        return EvidenceNetworkExecutionRelease(
            schema_version=str(payload["schema_version"]),
            release_id=str(payload["release_id"]),
            release_sha256=str(payload["release_sha256"]),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            source_control_revision=int(payload["source_control_revision"]),
            source_control_event_sha256=str(payload["source_control_event_sha256"]),
            evidence_entry_bundle_id=str(payload["evidence_entry_bundle_id"]),
            evidence_entry_index_artifact=dict(payload["evidence_entry_index_artifact"]),
            decision_id=str(payload["decision_id"]),
            decision_artifact=dict(payload["decision_artifact"]),
            candidate_id=str(payload["candidate_id"]),
            candidate_sha256=str(payload["candidate_sha256"]),
            selected_question_node_id=str(payload["selected_question_node_id"]),
            ordered_lane=tuple(str(item) for item in payload["ordered_lane"]),
            question_bound_pubmed_search_request=dict(
                payload["question_bound_pubmed_search_request"]
            ),
            pubmed_search_execution_request=dict(payload["pubmed_search_execution_request"]),
            execution_request_sha256=str(payload["execution_request_sha256"]),
            capability_registry_sha256=str(payload["capability_registry_sha256"]),
            selection_policy_registry_sha256=str(payload["selection_policy_registry_sha256"]),
            playbook_registry_sha256=str(payload["playbook_registry_sha256"]),
            evidence_runtime_registry_sha256=str(payload["evidence_runtime_registry_sha256"]),
            search_descriptor_sha256=str(payload["search_descriptor_sha256"]),
            citation_descriptor_sha256=str(payload["citation_descriptor_sha256"]),
            network_policy=dict(payload["network_policy"]),
            credential_preflight={
                str(key): bool(value)
                for key, value in dict(payload["credential_preflight"]).items()
            },
            execution_attempt_number=int(payload["execution_attempt_number"]),
            release_status=str(payload["release_status"]),
            blocker_codes=tuple(str(item) for item in payload["blocker_codes"]),
            query_semantic_contract=(
                dict(payload["query_semantic_contract"])
                if payload.get("query_semantic_contract") is not None
                else None
            ),
            result_set_policy=(
                dict(payload["result_set_policy"])
                if payload.get("result_set_policy") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceNetworkReleaseError("Malformed evidence network release") from error


def _index(
    release: EvidenceNetworkExecutionRelease,
    reference: dict[str, Any],
) -> dict[str, Any]:
    identity = {
        "task_id": release.task_id,
        "release_id": release.release_id,
        "release_artifact": reference,
    }
    return {
        "schema_version": "0.1.0",
        "artifact_index_id": (
            "evidence_network_release_index_"
            + hashlib.sha256(_canonical(identity)).hexdigest()[:16]
        ),
        **identity,
        "files": [reference],
    }


def _path_identity(task_id: str, release_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _RELEASE_ID.fullmatch(release_id):
        raise EvidenceNetworkReleaseError("Invalid evidence network release path identity")


def _release_schema_path(schema_root: Path, schema_version: str) -> Path:
    if schema_version == "0.1.0":
        return schema_root / "evidence_network_execution_release.schema.json"
    if schema_version == "0.2.0":
        return schema_root / "evidence_network_execution_release_v0_2.schema.json"
    if schema_version == "0.3.0":
        return schema_root / "evidence_network_execution_release_v0_3.schema.json"
    raise EvidenceNetworkReleaseError("Unsupported evidence network release version")


def _sha(value: str, label: str) -> None:
    if len(value) != 64 or any(item not in "0123456789abcdef" for item in value):
        raise EvidenceNetworkReleaseError(f"{label} must be lowercase SHA-256")


def _canonical(payload: Any) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=EvidenceNetworkReleaseError,
        error_message="Evidence network release JSON cannot be canonicalized",
    )


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_compatible(item) for item in value]
    return value


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=EvidenceNetworkReleaseError,
        invalid_json_message="Evidence network release is invalid JSON",
        sensitive_field_message="Evidence network release contains a credential field",
        nesting_message="Evidence network release nesting is unsafe",
    )


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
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
        raise EvidenceNetworkReleaseError("Evidence network release Artifact is unsafe") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise EvidenceNetworkReleaseError("Evidence network release Artifact is not canonical JSON")
    _reject_credentials(content)
    return payload, content


def _validate_schema(payload: dict[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise EvidenceNetworkReleaseError(
            f"Evidence network release failed Schema validation: {path.name}"
        ) from error


def compute_task_lock_budget_diagnostic_seconds(
    *,
    request_timeout_seconds: float,
    max_attempts_per_endpoint: int,
    global_minimum_interval_seconds: float,
) -> float:
    """Return the conservative closed-release budget for one synchronous task lock."""

    request_budget = _NETWORK_ENDPOINT_COUNT * max_attempts_per_endpoint * request_timeout_seconds
    retry_backoff_budget = _NETWORK_ENDPOINT_COUNT * sum(
        min(2**attempt_index, 4) for attempt_index in range(max_attempts_per_endpoint)
    )
    rate_wait_budget = (
        _NETWORK_ENDPOINT_COUNT * max_attempts_per_endpoint * global_minimum_interval_seconds
    )
    return float(
        math.ceil(
            request_budget
            + retry_backoff_budget
            + rate_wait_budget
            + _NETWORK_PERSISTENCE_MARGIN_SECONDS
        )
    )
