"""Immutable entry contract for coordinator-managed explicit-claim binding."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryBundle,
)
from pca_research_agent.evidence.relevance_result_bundle import (
    RelevanceResultBundleStored,
)
from pca_research_agent.evidence.relevance_result_decision import (
    RelevanceResultAction,
    RelevanceResultResearcherDecisionBundle,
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

MANAGED_EXPLICIT_CLAIM_ELIGIBILITY_CHECKS = (
    "CURRENT_CONTROL_HEAD_VERIFIED",
    "EXACT_RELEVANCE_RESULT_BUNDLE_VERIFIED",
    "EXACT_RELEVANCE_RESEARCHER_ACCEPT_VERIFIED",
    "RELEVANCE_RESULT_PERMISSIONS_REMAIN_CLOSED",
    "INNER_RELEVANCE_MANIFEST_MATCHES_RESULT",
    "INNER_RELEVANCE_SNAPSHOT_MATCHES_CONTEXT",
    "RELEVANT_RECORD_SET_RECOMPUTED",
    "ALL_SELECTED_ABSTRACTS_PRESENT",
    "INNER_EXPLICIT_CLAIM_CONTEXT_VERIFIED",
    "NO_COMPETING_MANAGED_ENTRY",
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ENTRY_ID = re.compile(r"^explicit_claim_entry_[0-9a-f]{16}$")
_WORKFLOW_ID = re.compile(r"^claim_binding_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ENTRY_FILE = "managed_explicit_claim_entry.json"
_INDEX_FILE = "artifact_index.json"
_LOCK_FILE = ".managed_explicit_claim_entries.lock"


class ManagedExplicitClaimError(RuntimeError):
    """Raised when a managed explicit-claim entry cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ManagedExplicitClaimEntryBundle:
    entry: dict[str, Any]
    entry_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


def managed_explicit_claim_contract() -> dict[str, Any]:
    """Return the frozen M4j orchestration contract, not a Capability claim."""

    body: dict[str, Any] = {
        "schema_version": "0.1.0",
        "contract_name": "ManagedExplicitClaimContract",
        "inner_workflow_implementation": (
            "pca_research_agent.evidence.explicit_claim.PubMedExplicitClaimBindingWorkflow"
        ),
        "inner_context_schema_version": "1.0.0",
        "inner_manifest_schema_version": "1.0.0",
        "proposal_prompt_version": "explicit_claim_proposal_v1",
        "review_prompt_version": "explicit_claim_review_v1",
        "proposal_validator": "explicit_claim._validate_proposal@1",
        "deterministic_check": "explicit_claim._expected_check@1",
        "review_validator": "explicit_claim._validate_review@1",
        "source_adapter": "accepted_m4i_relevance_result_adapter",
        "source_adapter_version": "0.1.0",
        "host_request_contract_version": "0.4.0",
        "stage_executor_allowlist_contract_version": "0.1.0",
        "minimum_independence_assurance": "DISTINCT_SESSION_SELF_ASSERTED",
        "max_claims": 10,
        "max_source_pmids_per_claim": 20,
        "formulation_rules": [
            "ATOMIC",
            "DECLARATIVE",
            "FALSIFIABLE",
            "NOT_QUESTION_EQUIVALENT",
        ],
        "truth_status": "UNASSESSED",
        "source_trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
        "model_output_trust_boundary": "UNTRUSTED_MODEL_OUTPUT",
        "instruction_like_text_policy": "TREAT_AS_DATA_ONLY",
        "direct_tool_boundary_policy_version": "0.1.0",
        "runtime_verifiable_model_identity": False,
    }
    return {**body, "contract_sha256": _sha(body)}


def build_managed_explicit_claim_entry(
    *,
    task_id: str,
    source_control_revision: int,
    control_session_id: str,
    control_head_event_id: str,
    control_head_event_sha256: str,
    relevance_entry_bundle: RelevanceScreeningEntryBundle,
    relevance_result_bundle: RelevanceResultBundleStored,
    relevance_result_decision_bundle: RelevanceResultResearcherDecisionBundle,
    inner_context: Mapping[str, Any],
    inner_context_artifact: Mapping[str, Any],
    abstract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    """Build one timestamp-free entry from an exact accepted M4i result."""

    if not _TASK_ID.fullmatch(task_id) or source_control_revision < 1:
        raise ManagedExplicitClaimError("Managed Explicit Claim source identity is invalid")
    _require_sha(control_head_event_sha256, "control_head_event_sha256")
    result = relevance_result_bundle.bundle
    decision = relevance_result_decision_bundle.decision
    relevance_entry = relevance_entry_bundle.entry
    context = dict(inner_context)
    snapshot = dict(abstract_snapshot)
    if (
        result.get("task_id") != task_id
        or decision.task_id != task_id
        or relevance_entry.task_id != task_id
        or decision.action is not RelevanceResultAction.ACCEPT
        or decision.relevance_result_bundle_id != result.get("relevance_result_bundle_id")
        or result.get("status") != "APPROVED"
        or result.get("counts", {}).get("blocked") != 0
        or result.get("can_enter_claim_direction") is not False
        or result.get("can_enter_claim_ledger") is not False
        or decision.can_enter_claim_direction is not False
        or decision.can_enter_claim_ledger is not False
    ):
        raise ManagedExplicitClaimError(
            "Managed Explicit Claim requires one exact accepted closed M4i result"
        )
    if (
        result.get("relevance_entry_id") != relevance_entry.relevance_entry_id
        or result.get("relevance_entry_artifact") != relevance_entry_bundle.entry_artifact
        or result.get("screening_manifest_artifact") != decision.screening_manifest_artifact
        or decision.relevance_result_bundle_artifact
        != relevance_result_bundle.artifact_index_artifact
    ):
        raise ManagedExplicitClaimError("M4i entry/result/decision lineage drifted")
    required_context = {
        "schema_version",
        "workflow_id",
        "task_id",
        "attempt_label",
        "source_relevance_workflow_id",
        "source_screening_id",
        "research_question_graph_id",
        "research_question_node_id",
        "research_question",
        "trust_boundary",
        "source_relevance_manifest",
        "source_abstract_snapshot",
        "relevant_pmids",
    }
    if (
        set(context) != required_context
        or context.get("task_id") != task_id
        or not _WORKFLOW_ID.fullmatch(str(context.get("workflow_id", "")))
        or context.get("source_relevance_workflow_id") != result.get("relevance_workflow_id")
        or context.get("source_screening_id") != result.get("screening_id")
        or context.get("source_relevance_manifest") != result.get("screening_manifest_artifact")
        or context.get("trust_boundary") != "UNTRUSTED_EXTERNAL_DATA"
    ):
        raise ManagedExplicitClaimError("Inner Explicit Claim context drifted")
    if (
        snapshot.get("task_id") != task_id
        or snapshot.get("workflow_id") != result.get("relevance_workflow_id")
        or snapshot.get("research_question_graph_id") != context.get("research_question_graph_id")
        or snapshot.get("research_question_node_id") != context.get("research_question_node_id")
        or snapshot.get("research_question") != context.get("research_question")
    ):
        raise ManagedExplicitClaimError("Abstract snapshot identity drifted")

    result_relevant_pmids = [
        str(record["pmid"])
        for record in result.get("records", [])
        if record.get("final_decision") == "RELEVANT"
    ]
    ordered_pmids = [str(value) for value in context.get("relevant_pmids", [])]
    if (
        not ordered_pmids
        or ordered_pmids != sorted(result_relevant_pmids)
        or len(ordered_pmids) != len(set(ordered_pmids))
        or len(ordered_pmids) != int(result["counts"]["relevant"])
    ):
        raise ManagedExplicitClaimError("Relevant PMID set differs from exact M4i result")
    snapshot_records = {
        str(item.get("pmid")): item
        for item in snapshot.get("records", [])
        if isinstance(item, Mapping)
    }
    records: list[dict[str, Any]] = []
    for pmid in ordered_pmids:
        item = snapshot_records.get(pmid)
        if (
            item is None
            or item.get("availability") != "PRESENT"
            or not isinstance(item.get("title"), str)
            or not isinstance(item.get("abstract_text"), str)
            or not item["abstract_text"]
        ):
            raise ManagedExplicitClaimError(
                "Every selected M4i record must retain a present abstract"
            )
        abstract_hash = hashlib.sha256(item["abstract_text"].encode()).hexdigest()
        if item.get("abstract_text_sha256") != abstract_hash:
            raise ManagedExplicitClaimError("Selected abstract hash drifted")
        records.append(
            {
                "pmid": pmid,
                "title_sha256": hashlib.sha256(item["title"].encode()).hexdigest(),
                "abstract_sha256": abstract_hash,
                "abstract_characters": len(item["abstract_text"]),
                "instruction_like_text_detected": bool(item.get("instruction_like_text_detected")),
            }
        )

    contract = managed_explicit_claim_contract()
    source_artifacts = {
        "relevance_entry": relevance_entry_bundle.entry_artifact,
        "relevance_entry_index": relevance_entry_bundle.artifact_index_artifact,
        "relevance_result_bundle": relevance_result_bundle.bundle_artifact,
        "relevance_result_index": relevance_result_bundle.artifact_index_artifact,
        "relevance_result_decision": (relevance_result_decision_bundle.decision_artifact),
        "relevance_manifest": result["screening_manifest_artifact"],
        "abstract_snapshot": context["source_abstract_snapshot"],
        "inner_explicit_claim_context": dict(inner_context_artifact),
    }
    base: dict[str, Any] = {
        "schema_version": "0.1.0",
        "task_id": task_id,
        "source_control_revision": source_control_revision,
        "control_session_id": control_session_id,
        "control_head_event_id": control_head_event_id,
        "control_head_event_sha256": control_head_event_sha256,
        "relevance_entry_id": relevance_entry.relevance_entry_id,
        "relevance_result_bundle_id": result["relevance_result_bundle_id"],
        "relevance_result_bundle_sha256": result["bundle_sha256"],
        "relevance_result_decision_id": decision.relevance_result_decision_id,
        "relevance_result_decision_sha256": decision.decision_sha256,
        "relevance_result_action": "ACCEPT",
        "inner_relevance_workflow_id": result["relevance_workflow_id"],
        "inner_relevance_screening_id": result["screening_id"],
        "inner_explicit_claim_workflow_id": context["workflow_id"],
        "research_question_graph_id": context["research_question_graph_id"],
        "research_question_node_id": context["research_question_node_id"],
        "research_question_node_sha256": relevance_entry.research_question_node_sha256,
        "research_question": context["research_question"],
        "research_question_sha256": hashlib.sha256(
            str(context["research_question"]).encode()
        ).hexdigest(),
        "ordered_relevant_pmids": ordered_pmids,
        "records": records,
        "ordered_record_sha256": _sha(records),
        "record_count": len(records),
        "total_abstract_characters": sum(int(item["abstract_characters"]) for item in records),
        "max_abstract_characters": max(int(item["abstract_characters"]) for item in records),
        "instruction_like_record_count": sum(
            bool(item["instruction_like_text_detected"]) for item in records
        ),
        "source_artifacts": source_artifacts,
        "managed_contract": contract,
        "managed_contract_sha256": contract["contract_sha256"],
        "source_trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
        "model_output_trust_boundary": "UNTRUSTED_MODEL_OUTPUT",
        "eligibility_checks": list(MANAGED_EXPLICIT_CLAIM_ELIGIBILITY_CHECKS),
        "can_request_explicit_claim_model_access": True,
        "model_access_authorized": False,
        "claims_formulated": False,
        "can_prepare_claim_direction_entry": False,
        "can_execute_claim_direction": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    digest = _sha(base)
    payload = {
        **base,
        "explicit_claim_entry_id": f"explicit_claim_entry_{digest[:16]}",
        "explicit_claim_entry_sha256": digest,
    }
    validate_managed_explicit_claim_entry(payload)
    return payload


def validate_managed_explicit_claim_entry(payload: Mapping[str, Any]) -> None:
    value = dict(payload)
    _validate_schema(value, "managed_explicit_claim_entry.schema.json")
    base = {
        key: item
        for key, item in value.items()
        if key not in {"explicit_claim_entry_id", "explicit_claim_entry_sha256"}
    }
    digest = _sha(base)
    if (
        value["explicit_claim_entry_sha256"] != digest
        or value["explicit_claim_entry_id"] != f"explicit_claim_entry_{digest[:16]}"
        or value["managed_contract"] != managed_explicit_claim_contract()
        or value["managed_contract_sha256"] != value["managed_contract"]["contract_sha256"]
        or value["eligibility_checks"] != list(MANAGED_EXPLICIT_CLAIM_ELIGIBILITY_CHECKS)
        or value["ordered_record_sha256"] != _sha(value["records"])
        or value["record_count"] != len(value["records"])
        or value["ordered_relevant_pmids"] != [item["pmid"] for item in value["records"]]
    ):
        raise ManagedExplicitClaimError("Managed Explicit Claim entry drifted")
    if any(
        value[key] is not expected
        for key, expected in {
            "can_request_explicit_claim_model_access": True,
            "model_access_authorized": False,
            "claims_formulated": False,
            "can_prepare_claim_direction_entry": False,
            "can_execute_claim_direction": False,
            "can_enter_claim_ledger": False,
            "truth_assessed": False,
            "causal_conclusion_authorized": False,
            "clinical_recommendation_authorized": False,
        }.items()
    ):
        raise ManagedExplicitClaimError("Managed Explicit Claim permissions drifted")


class ManagedExplicitClaimEntryStore:
    """Persist immutable entries and deep-verify every source Artifact."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist(self, entry: Mapping[str, Any]) -> ManagedExplicitClaimEntryBundle:
        value = dict(entry)
        validate_managed_explicit_claim_entry(value)
        self._verify_sources(value)
        task_id = str(value["task_id"])
        entry_id = str(value["explicit_claim_entry_id"])
        collection = self._collection(task_id)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=ManagedExplicitClaimError,
            invalid_directory_message="Managed Explicit Claim entry Store is unsafe",
            create=True,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=ManagedExplicitClaimError,
            invalid_lock_message="Managed Explicit Claim entry lock is unsafe",
        ):
            target = collection / entry_id
            if target.exists():
                existing = self._load_unlocked(task_id=task_id, entry_id=entry_id)
                if existing.entry != value:
                    raise ManagedExplicitClaimError(
                        "Managed Explicit Claim entry identity collided"
                    )
                return existing
            content = _canonical(value)
            _reject_sensitive(content)
            index = self._index(value, content)
            index_content = _canonical(index)
            _reject_sensitive(index_content)
            staging = Path(
                tempfile.mkdtemp(prefix=".pending-explicit-claim-entry-", dir=collection)
            )
            staging.chmod(0o700)
            try:
                write_private(staging / _ENTRY_FILE, content)
                write_private(staging / _INDEX_FILE, index_content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(collection)
            except BaseException:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
            return self._load_unlocked(task_id=task_id, entry_id=entry_id)

    def load(self, *, task_id: str, entry_id: str) -> ManagedExplicitClaimEntryBundle:
        if not _TASK_ID.fullmatch(task_id) or not _ENTRY_ID.fullmatch(entry_id):
            raise ManagedExplicitClaimError("Managed Explicit Claim entry path is invalid")
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=ManagedExplicitClaimError,
            invalid_directory_message="Managed Explicit Claim entry Store is unsafe",
            create=False,
        )
        with FileLock(
            collection / _LOCK_FILE,
            error_type=ManagedExplicitClaimError,
            invalid_lock_message="Managed Explicit Claim entry lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(task_id=task_id, entry_id=entry_id)

    def _load_unlocked(self, *, task_id: str, entry_id: str) -> ManagedExplicitClaimEntryBundle:
        target = self._collection(task_id) / entry_id
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=ManagedExplicitClaimError,
            invalid_directory_message="Managed Explicit Claim entry bundle is unsafe",
            create=False,
        )
        if {item.name for item in target.iterdir()} != {_ENTRY_FILE, _INDEX_FILE}:
            raise ManagedExplicitClaimError("Managed Explicit Claim entry files drifted")
        entry, content = _read_canonical(target / _ENTRY_FILE)
        index, index_content = _read_canonical(target / _INDEX_FILE)
        validate_managed_explicit_claim_entry(entry)
        if entry["task_id"] != task_id or entry["explicit_claim_entry_id"] != entry_id:
            raise ManagedExplicitClaimError("Managed Explicit Claim path identity drifted")
        self._verify_sources(entry)
        if index != self._index(entry, content):
            raise ManagedExplicitClaimError("Managed Explicit Claim index drifted")
        return ManagedExplicitClaimEntryBundle(
            entry=entry,
            entry_artifact=artifact_reference(
                artifact_type="managed_explicit_claim_entry",
                relative_path=(
                    Path(task_id) / "explicit_claim" / "entries" / entry_id / _ENTRY_FILE
                ).as_posix(),
                content=content,
            ),
            artifact_index=index,
            artifact_index_artifact=artifact_reference(
                artifact_type="managed_explicit_claim_entry_artifact_index",
                relative_path=(
                    Path(task_id) / "explicit_claim" / "entries" / entry_id / _INDEX_FILE
                ).as_posix(),
                content=index_content,
            ),
        )

    def _collection(self, task_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id):
            raise ManagedExplicitClaimError("Managed Explicit Claim task_id is invalid")
        return self._root / task_id / "explicit_claim" / "entries"

    def _verify_sources(self, entry: Mapping[str, Any]) -> None:
        for reference in dict(entry["source_artifacts"]).values():
            _verify_reference(self._root, reference)

    def _index(self, entry: Mapping[str, Any], content: bytes) -> dict[str, Any]:
        entry_reference = artifact_reference(
            artifact_type="managed_explicit_claim_entry",
            relative_path=(
                Path(str(entry["task_id"]))
                / "explicit_claim"
                / "entries"
                / str(entry["explicit_claim_entry_id"])
                / _ENTRY_FILE
            ).as_posix(),
            content=content,
        )
        return {
            "schema_version": "0.1.0",
            "task_id": entry["task_id"],
            "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
            "inner_explicit_claim_workflow_id": entry["inner_explicit_claim_workflow_id"],
            "entry_artifact": entry_reference,
            "source_artifacts": entry["source_artifacts"],
            "credential_scan": "PASS",
        }


def _verify_reference(root: Path, reference: Mapping[str, Any]) -> None:
    required = {"artifact_type", "relative_path", "sha256", "byte_size", "media_type"}
    if set(reference) != required or reference.get("media_type") != "application/json":
        raise ManagedExplicitClaimError("Managed Explicit Claim source reference is invalid")
    relative = Path(str(reference["relative_path"]))
    if relative.is_absolute() or any(part == ".." for part in relative.parts):
        raise ManagedExplicitClaimError("Managed Explicit Claim source path is unsafe")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.is_symlink():
        raise ManagedExplicitClaimError("Managed Explicit Claim source is unavailable")
    content = path.read_bytes()
    if (
        len(content) != reference["byte_size"]
        or hashlib.sha256(content).hexdigest() != reference["sha256"]
    ):
        raise ManagedExplicitClaimError("Managed Explicit Claim source integrity failed")


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ManagedExplicitClaimError(
            "Managed Explicit Claim entry failed schema validation"
        ) from error


def _read_canonical(path: Path) -> tuple[dict[str, Any], bytes]:
    content = path.read_bytes()
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManagedExplicitClaimError("Managed Explicit Claim JSON is invalid") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ManagedExplicitClaimError("Managed Explicit Claim JSON is not canonical")
    return payload, content


def _canonical(payload: Mapping[str, Any] | Sequence[Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ManagedExplicitClaimError,
        error_message="Managed Explicit Claim JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _require_sha(value: str, field: str) -> None:
    if not _SHA256.fullmatch(value):
        raise ManagedExplicitClaimError(f"{field} is invalid")


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ManagedExplicitClaimError,
        invalid_json_message="Managed Explicit Claim JSON is invalid",
        sensitive_field_message="Managed Explicit Claim contains a credential",
        nesting_message="Managed Explicit Claim nesting is unsafe",
    )
