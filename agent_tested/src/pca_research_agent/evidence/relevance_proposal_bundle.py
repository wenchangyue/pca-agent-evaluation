"""Immutable coordinator-owned Proposal plus local deterministic-check bundle."""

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
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.coordinator.models import ControlAction, ControlEvent
from pca_research_agent.evidence.relevance_access import (
    RelevanceExecutionReleaseBundle,
    RelevanceModelAccessDecisionBundle,
)
from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryBundle,
)
from pca_research_agent.evidence.relevance_models import RelevanceProposal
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
_BUNDLE_ID = re.compile(r"^relevance_proposal_bundle_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_LABEL = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{0,119}$")
_SAFE_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_COST = re.compile(r"^(0|[1-9][0-9]*)(\.[0-9]{1,8})?$")
_BUNDLE_FILE = "relevance_proposal_bundle.json"
_INDEX_FILE = "artifact_index.json"
_LOCK_FILE = ".proposal_bundles.lock"
_CHECKS = (
    "PROPOSAL_SCHEMA_VALID",
    "WORKFLOW_ID_MATCH",
    "PMID_SET_MATCH",
    "DECISIONS_VALID",
    "MISSING_ABSTRACT_POLICY_VALID",
    "EVIDENCE_SPANS_VERBATIM",
    "EXTERNAL_CONTENT_CONTROL_FIELDS_SEPARATE",
)
_HOST_ASSERTION_FIELDS = {
    "stage_name",
    "host_tool_name",
    "host_bridge_contract_version",
    "model_provider_label",
    "model_name_label",
    "host_client_label",
    "host_session_label_sha256",
    "usage_disposition",
    "input_tokens",
    "output_tokens",
    "cost_usd",
}


class RelevanceProposalBundleError(RuntimeError):
    """Raised when a managed Proposal bundle cannot be trusted."""


@dataclass(frozen=True, slots=True)
class RelevanceProposalBundle:
    schema_version: str
    relevance_proposal_bundle_id: str
    bundle_sha256: str
    task_id: str
    control_session_id: str
    relevance_attempt_id: str
    source_action_intent_event_id: str
    source_action_intent_sha256: str
    action_key_sha256: str
    relevance_entry_id: str
    relevance_entry_artifact: dict[str, Any]
    relevance_access_decision_id: str
    relevance_access_decision_artifact: dict[str, Any]
    relevance_execution_release_id: str
    relevance_execution_release_sha256: str
    relevance_execution_release_artifact: dict[str, Any]
    model_action_request_id: str
    model_action_request_artifact: dict[str, Any]
    relevance_workflow_id: str
    ordered_record_sha256: str
    record_count: int
    relevance_runtime_registry_sha256: str
    capability_descriptor_sha256: str
    proposal_prompt_version: str
    model_plan_sha256: str
    independent_review_minimum: str
    proposal_executor_identity_sha256: str
    proposal_host_assertion: dict[str, Any]
    proposal_model_provenance: dict[str, Any]
    proposal_artifact: dict[str, Any]
    deterministic_check_artifact: dict[str, Any]
    local_validator_name: str
    local_validator_version: str
    proposal_record_count: int
    decision_counts: dict[str, int]
    stage_completion: dict[str, str]
    trust_boundary: str
    model_access_authorized: bool
    release_consumed: bool
    screening_executed: bool
    can_enter_claim_direction: bool
    can_enter_claim_ledger: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RelevanceProposalBundle:
        if set(payload) != set(cls.__dataclass_fields__):
            raise RelevanceProposalBundleError(
                "Relevance Proposal bundle fields do not match the contract"
            )
        try:
            bundle = cls(
                **{
                    field: _field_value(field, payload[field])
                    for field in cls.__dataclass_fields__
                }
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RelevanceProposalBundleError(
                "Relevance Proposal bundle payload is malformed"
            ) from error
        validate_relevance_proposal_bundle(bundle)
        return bundle


@dataclass(frozen=True, slots=True)
class RelevanceProposalBundleStored:
    bundle: RelevanceProposalBundle
    bundle_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


def normalize_relevance_proposal_host_assertion(
    assertion: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize the closed Host metadata supplied with one Proposal output."""

    return normalize_relevance_host_assertion(
        assertion,
        expected_stage_name="RelevanceProposal",
    )


def normalize_relevance_host_assertion(
    assertion: Mapping[str, Any],
    *,
    expected_stage_name: str,
) -> dict[str, Any]:
    """Normalize closed Host metadata for one managed Relevance stage."""

    if set(assertion) != _HOST_ASSERTION_FIELDS:
        raise RelevanceProposalBundleError(
            "Proposal Host assertion fields do not match the contract"
        )
    stage_name = str(assertion["stage_name"])
    if stage_name != expected_stage_name:
        raise RelevanceProposalBundleError("Relevance Host stage name is invalid")
    host_tool = str(assertion["host_tool_name"])
    bridge_version = str(assertion["host_bridge_contract_version"])
    if not _SAFE_LABEL.fullmatch(host_tool) or not _SAFE_VERSION.fullmatch(
        bridge_version
    ):
        raise RelevanceProposalBundleError("Proposal Host tool identity is invalid")
    provider = _label(assertion["model_provider_label"], 80)
    model = _label(assertion["model_name_label"], 120)
    client = _label(assertion["host_client_label"], 80)
    session = str(assertion["host_session_label_sha256"])
    if not _SHA256.fullmatch(session):
        raise RelevanceProposalBundleError("Proposal Host session hash is invalid")
    usage = str(assertion["usage_disposition"])
    input_tokens = _nullable_nonnegative_int(assertion["input_tokens"])
    output_tokens = _nullable_nonnegative_int(assertion["output_tokens"])
    cost = assertion["cost_usd"]
    if cost is not None and not _COST.fullmatch(str(cost)):
        raise RelevanceProposalBundleError("Proposal Host cost is invalid")
    if usage == "UNAVAILABLE":
        if any(value is not None for value in (input_tokens, output_tokens, cost)):
            raise RelevanceProposalBundleError(
                "Unavailable Proposal usage cannot contain measurements"
            )
    elif usage == "HOST_REPORTED":
        if all(value is None for value in (input_tokens, output_tokens, cost)):
            raise RelevanceProposalBundleError(
                "Host-reported Proposal usage requires a measurement"
            )
    else:
        raise RelevanceProposalBundleError(
            "Proposal Host usage disposition is invalid"
        )
    return {
        "stage_name": stage_name,
        "host_tool_name": host_tool,
        "host_bridge_contract_version": bridge_version,
        "model_provider_label": provider,
        "model_name_label": model,
        "host_client_label": client,
        "host_session_label_sha256": session,
        "usage_disposition": usage,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": str(cost) if cost is not None else None,
    }


def verify_relevance_proposal_host_result_authority(
    *,
    proposal: RelevanceProposal,
    host_assertion: Mapping[str, Any],
    request: Mapping[str, Any],
    decision_bundle: RelevanceModelAccessDecisionBundle,
) -> dict[str, Any]:
    """Reject a mismatched Host result before any workflow Artifact is written."""

    assertion = normalize_relevance_proposal_host_assertion(host_assertion)
    decision = decision_bundle.decision
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    if (
        executor != request.get("model_executor_identity_sha256")
        or executor
        not in {
            item.executor_identity_sha256
            for item in decision.model_plan["RelevanceProposal"]
        }
    ):
        raise RelevanceProposalBundleError(
            "Proposal result executor is not the approved prepared executor"
        )
    provenance = proposal.to_dict()["model_provenance"]
    expected_mode = {
        "Codex": "CODEX_HOST",
        "Claude Code": "CLAUDE_CODE_HOST",
    }.get(assertion["host_client_label"], "OTHER_HOST")
    if (
        provenance["provider"] != assertion["model_provider_label"]
        or provenance["model"] != assertion["model_name_label"]
        or provenance["mode"] != expected_mode
    ):
        raise RelevanceProposalBundleError(
            "Proposal model provenance differs from its Host assertion"
        )
    return assertion


def build_relevance_proposal_bundle(
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
    decision_bundle: RelevanceModelAccessDecisionBundle,
    release_bundle: RelevanceExecutionReleaseBundle,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    source_action_intent: ControlEvent,
    proposal: RelevanceProposal,
    proposal_artifact: Mapping[str, Any],
    deterministic_check: Mapping[str, Any],
    deterministic_check_artifact: Mapping[str, Any],
    host_assertion: Mapping[str, Any],
) -> RelevanceProposalBundle:
    """Build the timestamp-free result of Proposal plus local validation."""

    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    assertion = verify_relevance_proposal_host_result_authority(
        proposal=proposal,
        host_assertion=host_assertion,
        request=request,
        decision_bundle=decision_bundle,
    )
    if (
        source_action_intent.schema_version != "7.0.0"
        or source_action_intent.action_type
        is not ControlAction.EXECUTE_RELEVANCE_PROPOSAL
        or source_action_intent.task_id != entry.task_id
        or source_action_intent.relevance_attempt_id is None
        or source_action_intent.action_key_sha256 is None
    ):
        raise RelevanceProposalBundleError(
            "Proposal source control intent is invalid"
        )
    if (
        request.get("schema_version") != "0.3.0"
        or request.get("action_type") != "EXECUTE_RELEVANCE_PROPOSAL"
        or request.get("model_action_request_id") is None
        or request.get("relevance_entry_id") != entry.relevance_entry_id
        or request.get("relevance_access_decision_id")
        != decision.relevance_access_decision_id
        or request.get("relevance_execution_release_sha256")
        != release.relevance_execution_release_sha256
        or request.get("relevance_workflow_id") != entry.relevance_workflow_id
        or request.get("model_plan_sha256") != decision.model_plan_sha256
    ):
        raise RelevanceProposalBundleError(
            "Proposal Host request differs from approved authority"
        )
    executor = str(request["model_executor_identity_sha256"])
    provenance = proposal.to_dict()["model_provenance"]
    if (
        proposal.workflow_id != entry.relevance_workflow_id
        or len(proposal.records) != entry.record_count
    ):
        raise RelevanceProposalBundleError(
            "Proposal content differs from the frozen Relevance entry"
        )
    expected_check = {
        "schema_version": "1.0.0",
        "workflow_id": entry.relevance_workflow_id,
        "status": "PASS",
        "checks": list(_CHECKS),
    }
    if dict(deterministic_check) != expected_check:
        raise RelevanceProposalBundleError(
            "Coordinator deterministic check is incomplete or changed"
        )
    registration = entry.relevance_runtime_registration
    counts = {
        name: sum(record.decision.value == name for record in proposal.records)
        for name in ("RELEVANT", "NOT_RELEVANT", "INSUFFICIENT_ABSTRACT")
    }
    base = {
        "task_id": entry.task_id,
        "control_session_id": entry.control_session_id,
        "relevance_attempt_id": source_action_intent.relevance_attempt_id,
        "source_action_intent_event_id": source_action_intent.event_id,
        "source_action_intent_sha256": _sha256(source_action_intent.to_dict()),
        "action_key_sha256": source_action_intent.action_key_sha256,
        "relevance_entry_id": entry.relevance_entry_id,
        "relevance_entry_artifact": entry_bundle.entry_artifact,
        "relevance_access_decision_id": decision.relevance_access_decision_id,
        "relevance_access_decision_artifact": decision_bundle.decision_artifact,
        "relevance_execution_release_id": release.relevance_execution_release_id,
        "relevance_execution_release_sha256": release.relevance_execution_release_sha256,
        "relevance_execution_release_artifact": release_bundle.release_artifact,
        "model_action_request_id": request["model_action_request_id"],
        "model_action_request_artifact": dict(request_artifact),
        "relevance_workflow_id": entry.relevance_workflow_id,
        "ordered_record_sha256": entry.ordered_record_sha256,
        "record_count": entry.record_count,
        "relevance_runtime_registry_sha256": entry.relevance_runtime_registry_sha256,
        "capability_descriptor_sha256": entry.capability_descriptor_sha256,
        "proposal_prompt_version": entry.proposal_prompt_version,
        "model_plan_sha256": decision.model_plan_sha256,
        "independent_review_minimum": decision.independent_review_minimum,
        "proposal_executor_identity_sha256": executor,
        "proposal_host_assertion": assertion,
        "proposal_model_provenance": provenance,
        "proposal_artifact": dict(proposal_artifact),
        "deterministic_check_artifact": dict(deterministic_check_artifact),
        "local_validator_name": registration["deterministic_validator_name"],
        "local_validator_version": registration["deterministic_validator_version"],
        "proposal_record_count": len(proposal.records),
        "decision_counts": counts,
        "stage_completion": {
            "RelevanceProposal": "PASS",
            "LocalDeterministicCheck": "PASS",
            "RelevanceScientificReview": "PENDING",
        },
        "trust_boundary": entry.trust_boundary,
        "model_access_authorized": True,
        "release_consumed": True,
        "screening_executed": False,
        "can_enter_claim_direction": False,
        "can_enter_claim_ledger": False,
    }
    bundle_id = f"relevance_proposal_bundle_{_sha256(base)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "relevance_proposal_bundle_id": bundle_id,
        **base,
    }
    return RelevanceProposalBundle.from_dict(
        {**body, "bundle_sha256": _sha256(body)}
    )


def validate_relevance_proposal_bundle(bundle: RelevanceProposalBundle) -> None:
    payload = bundle.to_dict()
    if bundle.schema_version != "0.1.0" or not _BUNDLE_ID.fullmatch(
        bundle.relevance_proposal_bundle_id
    ):
        raise RelevanceProposalBundleError("Proposal bundle identity is invalid")
    body = dict(payload)
    digest = str(body.pop("bundle_sha256"))
    base = dict(body)
    base.pop("schema_version")
    bundle_id = str(base.pop("relevance_proposal_bundle_id"))
    if (
        bundle_id != f"relevance_proposal_bundle_{_sha256(base)[:16]}"
        or digest != _sha256(body)
        or sum(bundle.decision_counts.values()) != bundle.proposal_record_count
        or bundle.proposal_record_count != bundle.record_count
    ):
        raise RelevanceProposalBundleError("Proposal bundle hash or counts drifted")
    normalize_relevance_proposal_host_assertion(bundle.proposal_host_assertion)
    if (
        bundle.independent_review_minimum != "DISTINCT_SESSION_SELF_ASSERTED"
        or bundle.stage_completion
        != {
            "RelevanceProposal": "PASS",
            "LocalDeterministicCheck": "PASS",
            "RelevanceScientificReview": "PENDING",
        }
        or bundle.trust_boundary != "UNTRUSTED_EXTERNAL_DATA"
        or bundle.model_access_authorized is not True
        or bundle.release_consumed is not True
        or bundle.screening_executed is not False
        or bundle.can_enter_claim_direction is not False
        or bundle.can_enter_claim_ledger is not False
    ):
        raise RelevanceProposalBundleError("Proposal bundle permissions drifted")


class RelevanceProposalBundleStore:
    """Persist one immutable Proposal bundle and deep-verify all referenced files."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def persist(
        self,
        bundle: RelevanceProposalBundle,
    ) -> RelevanceProposalBundleStored:
        validate_relevance_proposal_bundle(bundle)
        self._verify_references(bundle)
        collection = self._collection(bundle.task_id)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=RelevanceProposalBundleError,
            invalid_directory_message="Proposal bundle Store directory is unsafe",
            create=True,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=RelevanceProposalBundleError,
            invalid_lock_message="Proposal bundle Store lock is unsafe",
        ):
            target = collection / bundle.relevance_proposal_bundle_id
            if target.exists():
                existing = self._load_unlocked(
                    task_id=bundle.task_id,
                    bundle_id=bundle.relevance_proposal_bundle_id,
                )
                if existing.bundle != bundle:
                    raise RelevanceProposalBundleError(
                        "Proposal bundle ID collided with different content"
                    )
                return existing
            bundle_content = _canonical(bundle.to_dict())
            _reject_sensitive(bundle_content)
            _validate_schema(
                bundle.to_dict(),
                self._schemas / "relevance_proposal_bundle.schema.json",
            )
            index = self._build_index(bundle, bundle_content)
            index_content = _canonical(index)
            _reject_sensitive(index_content)
            _validate_schema(
                index,
                self._schemas
                / "relevance_proposal_bundle_artifact_index.schema.json",
            )
            staging = Path(
                tempfile.mkdtemp(prefix=".pending-proposal-bundle-", dir=collection)
            )
            staging.chmod(0o700)
            try:
                write_private(staging / _BUNDLE_FILE, bundle_content)
                write_private(staging / _INDEX_FILE, index_content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(collection)
            except BaseException:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
            return self._load_unlocked(
                task_id=bundle.task_id,
                bundle_id=bundle.relevance_proposal_bundle_id,
            )

    def load(
        self,
        *,
        task_id: str,
        bundle_id: str,
    ) -> RelevanceProposalBundleStored:
        _validate_path_identity(task_id, bundle_id)
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=RelevanceProposalBundleError,
            invalid_directory_message="Proposal bundle Store directory is unsafe",
            create=False,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=RelevanceProposalBundleError,
            invalid_lock_message="Proposal bundle Store lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(task_id=task_id, bundle_id=bundle_id)

    def _load_unlocked(
        self,
        *,
        task_id: str,
        bundle_id: str,
    ) -> RelevanceProposalBundleStored:
        target = self._collection(task_id) / bundle_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=RelevanceProposalBundleError,
            invalid_directory_message="Proposal bundle directory is unsafe",
            create=False,
        )
        if {path.name for path in target.iterdir()} != {_BUNDLE_FILE, _INDEX_FILE}:
            raise RelevanceProposalBundleError("Proposal bundle file set changed")
        payload, bundle_content = _read_private_json(target / _BUNDLE_FILE)
        index, index_content = _read_private_json(target / _INDEX_FILE)
        _validate_schema(
            payload,
            self._schemas / "relevance_proposal_bundle.schema.json",
        )
        _validate_schema(
            index,
            self._schemas / "relevance_proposal_bundle_artifact_index.schema.json",
        )
        bundle = RelevanceProposalBundle.from_dict(payload)
        if bundle.task_id != task_id or bundle.relevance_proposal_bundle_id != bundle_id:
            raise RelevanceProposalBundleError("Proposal bundle path identity drifted")
        self._verify_references(bundle)
        expected_index = self._build_index(bundle, bundle_content)
        if index != expected_index:
            raise RelevanceProposalBundleError("Proposal bundle index drifted")
        bundle_artifact = artifact_reference(
            artifact_type="relevance_proposal_bundle",
            relative_path=(
                Path(task_id) / "relevance" / "proposal_bundles" / bundle_id / _BUNDLE_FILE
            ).as_posix(),
            content=bundle_content,
        )
        index_artifact = artifact_reference(
            artifact_type="relevance_proposal_bundle_artifact_index",
            relative_path=(
                Path(task_id) / "relevance" / "proposal_bundles" / bundle_id / _INDEX_FILE
            ).as_posix(),
            content=index_content,
        )
        return RelevanceProposalBundleStored(
            bundle=bundle,
            bundle_artifact=bundle_artifact,
            artifact_index=index,
            artifact_index_artifact=index_artifact,
        )

    def _collection(self, task_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id):
            raise RelevanceProposalBundleError("Proposal bundle task ID is invalid")
        return self._root / task_id / "relevance" / "proposal_bundles"

    def _verify_references(self, bundle: RelevanceProposalBundle) -> None:
        for reference in (
            bundle.relevance_entry_artifact,
            bundle.relevance_access_decision_artifact,
            bundle.relevance_execution_release_artifact,
            bundle.model_action_request_artifact,
            bundle.proposal_artifact,
            bundle.deterministic_check_artifact,
        ):
            relative = Path(str(reference.get("relative_path", "")))
            if relative.is_absolute() or any(part == ".." for part in relative.parts):
                raise RelevanceProposalBundleError(
                    "Proposal bundle Artifact path is unsafe"
                )
            path = (self._root / relative).resolve()
            if not path.is_relative_to(self._root):
                raise RelevanceProposalBundleError(
                    "Proposal bundle Artifact escapes the runs root"
                )
            content = _read_private_bytes(path)
            if (
                reference.get("byte_size") != len(content)
                or reference.get("sha256") != hashlib.sha256(content).hexdigest()
            ):
                raise RelevanceProposalBundleError(
                    "Proposal bundle Artifact hash or size drifted"
                )

    def _build_index(
        self,
        bundle: RelevanceProposalBundle,
        bundle_content: bytes,
    ) -> dict[str, Any]:
        bundle_artifact = artifact_reference(
            artifact_type="relevance_proposal_bundle",
            relative_path=(
                Path(bundle.task_id)
                / "relevance"
                / "proposal_bundles"
                / bundle.relevance_proposal_bundle_id
                / _BUNDLE_FILE
            ).as_posix(),
            content=bundle_content,
        )
        files = [
            bundle_artifact,
            bundle.proposal_artifact,
            bundle.deterministic_check_artifact,
        ]
        identity = {
            "task_id": bundle.task_id,
            "relevance_entry_id": bundle.relevance_entry_id,
            "relevance_access_decision_id": bundle.relevance_access_decision_id,
            "relevance_attempt_id": bundle.relevance_attempt_id,
            "relevance_execution_release_sha256": (
                bundle.relevance_execution_release_sha256
            ),
            "relevance_proposal_bundle_id": bundle.relevance_proposal_bundle_id,
            "files": files,
        }
        return {
            "schema_version": "0.1.0",
            "artifact_index_id": (
                f"relevance_proposal_index_{_sha256(identity)[:16]}"
            ),
            "task_id": bundle.task_id,
            "relevance_entry_id": bundle.relevance_entry_id,
            "relevance_access_decision_id": bundle.relevance_access_decision_id,
            "relevance_attempt_id": bundle.relevance_attempt_id,
            "relevance_execution_release_sha256": (
                bundle.relevance_execution_release_sha256
            ),
            "relevance_proposal_bundle_id": bundle.relevance_proposal_bundle_id,
            "terminal_status": "RELEVANCE_PROPOSAL_BOUND",
            "files": files,
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": list(SENSITIVE_FIELD_NAMES_V1),
            },
        }


def _field_value(field: str, value: Any) -> Any:
    if field in {
        "relevance_entry_artifact",
        "relevance_access_decision_artifact",
        "relevance_execution_release_artifact",
        "model_action_request_artifact",
        "proposal_host_assertion",
        "proposal_model_provenance",
        "proposal_artifact",
        "deterministic_check_artifact",
        "decision_counts",
        "stage_completion",
    }:
        return dict(value)
    if field in {"record_count", "proposal_record_count"}:
        return int(value)
    if field in {
        "model_access_authorized",
        "release_consumed",
        "screening_executed",
        "can_enter_claim_direction",
        "can_enter_claim_ledger",
    }:
        if not isinstance(value, bool):
            raise ValueError(f"{field} is not boolean")
        return value
    return str(value)


def _label(value: Any, maximum: int) -> str:
    normalized = str(value).strip()
    if not normalized or len(normalized) > maximum:
        raise RelevanceProposalBundleError("Proposal Host label is invalid")
    return normalized


def _nullable_nonnegative_int(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RelevanceProposalBundleError("Proposal Host token count is invalid")
    return value


def _validate_path_identity(task_id: str, bundle_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or not _BUNDLE_ID.fullmatch(bundle_id):
        raise RelevanceProposalBundleError("Proposal bundle path identity is invalid")


def _validate_schema(payload: Mapping[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(
            dict(payload)
        )
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise RelevanceProposalBundleError(
            "Proposal bundle failed schema validation"
        ) from error


def _read_private_json(path: Path) -> tuple[dict[str, Any], bytes]:
    content = _read_private_bytes(path)
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RelevanceProposalBundleError(
            "Proposal bundle JSON cannot be read"
        ) from error
    if not isinstance(payload, dict) or _canonical(payload) != content:
        raise RelevanceProposalBundleError("Proposal bundle JSON is not canonical")
    return payload, content


def _read_private_bytes(path: Path) -> bytes:
    try:
        metadata = path.lstat()
        content = path.read_bytes()
    except OSError as error:
        raise RelevanceProposalBundleError(
            "Proposal bundle Artifact is unavailable"
        ) from error
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise RelevanceProposalBundleError("Proposal bundle Artifact is unsafe")
    return content


def _sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=RelevanceProposalBundleError,
        error_message="Proposal bundle JSON cannot be canonicalized",
    )


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=RelevanceProposalBundleError,
        invalid_json_message="Proposal bundle credential scan cannot parse JSON",
        sensitive_field_message="Proposal bundle contains a sensitive field",
        nesting_message="Proposal bundle credential scan nesting is unsafe",
    )
