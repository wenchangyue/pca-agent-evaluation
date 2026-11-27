"""Fail-closed import of externally completed prognostic-factor appraisals.

This candidate deliberately does not contain, retrieve, interpret, or expose
QUIPS instrument content.  It validates a closed, opaque six-slot result and
binds it to one exact full-text snapshot.  It is not a registered Capability.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import jsonschema
from jsonschema import FormatChecker

from pca_research_agent.evidence.artifacts import (
    SENSITIVE_FIELD_NAMES,
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.full_text import (
    FullTextWorkflowStore,
    _reference_from_dict,
    _validate_full_text_section_snapshot,
)
from pca_research_agent.evidence.full_text import (
    _read_json_object as _read_full_text_json,
)
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

METHOD_ID = "pca.method.quips_2013@0.1.0"
SUMMARY_POLICY_ID = "pca.policy.external_prognostic_factor_import_summary@0.1.0"
INTENDED_USE = "PROGNOSTIC_FACTOR_EVIDENCE_APPRAISAL"
IDENTITY_LIMITATIONS = (
    "ACTOR_IDENTITY_UNVERIFIED",
    "ASSESSOR_QUALIFICATION_UNVERIFIED",
    "ASSESSOR_INDEPENDENCE_UNVERIFIED",
)
JUDGEMENTS = frozenset({"LOW", "MODERATE", "HIGH", "UNCLEAR"})
INFORMATION_STATUSES = frozenset(
    {"ADEQUATE_INFORMATION", "PARTIAL_INFORMATION", "NO_REPORTED_INFORMATION"}
)
_WORKFLOW_PATTERN = re.compile(r"^external_appraisal_[0-9a-f]{16}$")
_IMPORT_PATTERN = re.compile(r"^external_appraisal_import_[0-9a-f]{16}$")
_ACTOR_PATTERN = re.compile(r"^actor_[0-9a-f]{16,32}$")
_SPAN_PATTERN = re.compile(r"^span_[0-9a-f]{8,32}$")
_PROHIBITED_METHOD_MARKERS = (
    "quality in prognosis studies",
    "signalling question",
    "signaling question",
    "prompting item",
    "quips item",
    "quips domain",
)


class ExternalAppraisalImportError(RuntimeError):
    """Raised when an external appraisal import cannot advance safely."""


def downstream_denied_permissions() -> dict[str, bool]:
    """Return the immutable deny-by-default permissions for this pilot."""

    return {
        "can_proceed_to_body_of_evidence_synthesis": False,
        "grade_certainty_assessed": False,
        "body_of_evidence_synthesized": False,
        "can_enter_claim_ledger": False,
        "can_release_report": False,
        "can_complete_research_plan_node": False,
        "can_train_model": False,
        "can_run_external_validation": False,
    }


def require_method_aware_downstream(
    *,
    artifact_method_id: str,
    expected_method_id: str,
) -> None:
    """Default-deny method-confused downstream consumption."""

    if artifact_method_id != expected_method_id:
        raise ExternalAppraisalImportError(
            "Appraisal Artifact method identity is incompatible with this consumer"
        )


class ExternalAppraisalImportStore:
    """Persist immutable external-import stages and final manifests."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "external_appraisal_context": "external_appraisal_context.json",
        "external_assessor_one_submission": "external_assessor_one_submission.json",
        "external_assessor_two_submission": "external_assessor_two_submission.json",
        "external_appraisal_comparison": "external_appraisal_comparison.json",
        "external_appraisal_adjudication": "external_appraisal_adjudication.json",
        "external_appraisal_recheck": "external_appraisal_recheck.json",
        "external_appraisal_scientific_review": "external_appraisal_scientific_review.json",
        "external_appraisal_researcher_decision": ("external_appraisal_researcher_decision.json"),
    }

    def __init__(self, root: Path) -> None:
        self._root = root.expanduser().resolve()

    @property
    def root(self) -> Path:
        return self._root

    def write_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        payload: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        filename = self._filename(artifact_type)
        _validate_artifact(payload)
        _reject_restricted_content(payload)
        content = _canonical_json_bytes(payload)
        _reject_credentials(payload)
        target = self._workflow_directory(task_id, workflow_id) / filename
        _write_immutable(target, content)
        return self.reference(target, artifact_type=artifact_type)

    def load_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        target = self._workflow_directory(task_id, workflow_id) / self._filename(artifact_type)
        payload = _read_json_object(target)
        _validate_artifact(payload)
        _reject_restricted_content(payload)
        _reject_credentials(payload)
        return payload

    def stage_reference(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        target = self._workflow_directory(task_id, workflow_id) / self._filename(artifact_type)
        return self.reference(target, artifact_type=artifact_type)

    def has_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> bool:
        return (
            self._workflow_directory(task_id, workflow_id) / self._filename(artifact_type)
        ).is_file()

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "External-appraisal Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError("External-appraisal Artifact must not be empty")
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )

    def verify_reference(self, reference: EvidenceArtifactReference) -> Path:
        candidate = Path(reference.relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "External-appraisal Artifact path must be relative"
            )
        target = (self._root / candidate).resolve()
        if not target.is_relative_to(self._root) or not target.is_file():
            raise EvidenceArtifactIntegrityError(
                "External-appraisal Artifact path escapes run root or is missing"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "External-appraisal Artifact integrity check failed"
            )
        return target

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_artifact(manifest)
        _reject_restricted_content(manifest)
        _reject_credentials(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        import_id = str(manifest["import_id"])
        if not _IMPORT_PATTERN.fullmatch(import_id):
            raise ExternalAppraisalImportError("Invalid external appraisal import ID")
        final_directory = self._workflow_directory(task_id, workflow_id) / "final" / import_id
        expected_index = (
            (final_directory / "artifact_index.json").relative_to(self._root).as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise ExternalAppraisalImportError(
                "External appraisal index path differs from import identity"
            )
        manifest_content = _canonical_json_bytes(manifest)
        manifest_path = final_directory / "external_appraisal_import_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="external_appraisal_import_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(manifest_content),
            byte_size=len(manifest_content),
            media_type="application/json",
        )
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{import_id}",
            "task_id": task_id,
            "manifest_id": import_id,
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": [
                *manifest["source_artifacts"],
                *manifest["stage_artifacts"],
                _reference_to_dict(manifest_reference),
            ],
        }
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index)
        if final_directory.exists():
            existing = _read_json_object(manifest_path)
            if existing != dict(manifest):
                raise EvidenceArtifactIntegrityError(
                    "Existing immutable external appraisal manifest differs"
                )
            self._verify_index(final_directory / "artifact_index.json", index)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(tempfile.mkdtemp(prefix=f".{import_id}.", dir=final_directory.parent))
        os.chmod(staging, 0o700)
        try:
            _write_private(staging / manifest_path.name, manifest_content)
            _write_private(staging / "artifact_index.json", index_content)
            os.replace(staging, final_directory)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        self._verify_index(final_directory / "artifact_index.json", index)
        return manifest_reference

    def load_manifest(
        self,
        *,
        task_id: str,
        workflow_id: str,
        import_id: str,
    ) -> dict[str, Any]:
        if not _IMPORT_PATTERN.fullmatch(import_id):
            raise ExternalAppraisalImportError("Invalid external appraisal import ID")
        final_directory = self._workflow_directory(task_id, workflow_id) / "final" / import_id
        payload = _read_json_object(final_directory / "external_appraisal_import_manifest.json")
        _validate_artifact(payload)
        if (
            payload["task_id"] != task_id
            or payload["workflow_id"] != workflow_id
            or payload["import_id"] != import_id
        ):
            raise EvidenceArtifactIntegrityError(
                "External appraisal manifest identity differs from path"
            )
        expected_index_path = (
            (final_directory / "artifact_index.json").relative_to(self._root).as_posix()
        )
        if payload["artifact_index_relative_path"] != expected_index_path:
            raise EvidenceArtifactIntegrityError(
                "External appraisal index path differs from manifest identity"
            )
        for item in [*payload["source_artifacts"], *payload["stage_artifacts"]]:
            self.verify_reference(_artifact_reference(item))
        manifest_reference = self.reference(
            final_directory / "external_appraisal_import_manifest.json",
            artifact_type="external_appraisal_import_manifest",
        )
        expected_index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{import_id}",
            "task_id": task_id,
            "manifest_id": import_id,
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": [
                *payload["source_artifacts"],
                *payload["stage_artifacts"],
                _reference_to_dict(manifest_reference),
            ],
        }
        self._verify_index(final_directory / "artifact_index.json", expected_index)
        return payload

    def _verify_index(self, path: Path, expected: Mapping[str, Any]) -> None:
        if _read_json_object(path) != dict(expected):
            raise EvidenceArtifactIntegrityError("External appraisal Artifact index differs")

    def _filename(self, artifact_type: str) -> str:
        try:
            return self._STAGE_FILENAMES[artifact_type]
        except KeyError as error:
            raise ExternalAppraisalImportError(
                f"Unsupported external appraisal stage: {artifact_type}"
            ) from error

    def _workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise ExternalAppraisalImportError("Invalid external appraisal workflow ID")
        resolved = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not resolved.is_relative_to(self._root):
            raise ExternalAppraisalImportError("External appraisal workflow path escapes run root")
        return resolved


class ExternalPrognosticAppraisalImportWorkflow:
    """Stage external appraisals without granting downstream authority."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._store = ExternalAppraisalImportStore(self._root)
        self._events = RunEventStore(self._root)

    def prepare(
        self,
        *,
        task_id: str,
        full_text_workflow_id: str,
        full_text_materialization_id: str,
        intended_use: str,
        local_file_sha256: str | None = None,
        attempt_number: int = 1,
    ) -> dict[str, Any]:
        if intended_use != INTENDED_USE:
            raise ExternalAppraisalImportError(
                "External appraisal import is scoped only to prognostic-factor evidence appraisal"
            )
        if isinstance(attempt_number, bool) or not isinstance(attempt_number, int):
            raise ExternalAppraisalImportError("Attempt number must be an integer")
        if attempt_number < 1 or attempt_number > 999:
            raise ExternalAppraisalImportError("Attempt number must be between 1 and 999")
        source = self._load_full_text_source(
            task_id=task_id,
            workflow_id=full_text_workflow_id,
            materialization_id=full_text_materialization_id,
        )
        snapshot = source["snapshot"]
        if local_file_sha256 is not None and local_file_sha256 != snapshot.get(
            "source_file_sha256"
        ):
            raise ExternalAppraisalImportError(
                "Provided local file hash differs from the bound full-text snapshot"
            )
        identity = {
            "task_id": task_id,
            "claim_id": source["manifest"]["claim_id"],
            "full_text_manifest_sha256": source["manifest_reference"].sha256,
            "section_snapshot_sha256": source["snapshot_reference"].sha256,
            "method_id": METHOD_ID,
            "intended_use": intended_use,
            "attempt_number": attempt_number,
        }
        workflow_id = f"external_appraisal_{_sha256(_canonical_json_bytes(identity))[:16]}"
        context = {
            "schema_version": "1.0.0",
            "artifact_type": "external_appraisal_context",
            "workflow_id": workflow_id,
            "task_id": task_id,
            "claim_id": source["manifest"]["claim_id"],
            "pmid": source["record"]["pmid"],
            "target_claim": source["manifest"]["target_claim"],
            "source_full_text_workflow_id": full_text_workflow_id,
            "source_full_text_materialization_id": full_text_materialization_id,
            "source_full_text_manifest": _reference_to_dict(source["manifest_reference"]),
            "source_section_snapshot": _reference_to_dict(source["snapshot_reference"]),
            "source_file_sha256": snapshot["source_file_sha256"],
            "local_file_sha256": local_file_sha256,
            "method_id": METHOD_ID,
            "method_execution_mode": "EXTERNAL_HUMAN_APPRAISAL",
            "summary_policy_id": SUMMARY_POLICY_ID,
            "intended_use": intended_use,
            "attempt_number": attempt_number,
            "slot_count": 6,
            "runtime_method_content_available": False,
            "identity_limitations": list(IDENTITY_LIMITATIONS),
            "permissions": downstream_denied_permissions(),
        }
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_context",
            payload=context,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_CONTEXT_PREPARED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:context",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "ASSESSOR_ONE_REQUIRED",
            "workflow_id": workflow_id,
            "external_appraisal_context": context,
            "run_state": state.to_dict(),
            "submission_contract": _submission_contract("ASSESSOR_ONE"),
        }

    def submit_assessor_one(
        self,
        *,
        task_id: str,
        workflow_id: str,
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        payload = self._normalize_submission(
            workflow_id=workflow_id,
            role="ASSESSOR_ONE",
            submission=submission,
        )
        context, snapshot = self._reload_context_and_source(task_id, workflow_id)
        _validate_submission_semantics(payload, context=context, snapshot=snapshot)
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_assessor_one_submission",
            payload=payload,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:assessor-one",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "ASSESSOR_TWO_REQUIRED",
            "run_state": state.to_dict(),
            "submission_contract": _submission_contract("ASSESSOR_TWO"),
        }

    def submit_assessor_two(
        self,
        *,
        task_id: str,
        workflow_id: str,
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        payload = self._normalize_submission(
            workflow_id=workflow_id,
            role="ASSESSOR_TWO",
            submission=submission,
        )
        context, snapshot = self._reload_context_and_source(task_id, workflow_id)
        assessor_one = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_assessor_one_submission",
        )
        _validate_submission_semantics(assessor_one, context=context, snapshot=snapshot)
        _validate_submission_semantics(payload, context=context, snapshot=snapshot)
        if _actor_identity(assessor_one["assessor_id"]) == _actor_identity(payload["assessor_id"]):
            raise ExternalAppraisalImportError("The two declared assessor IDs must differ")
        _validate_agreed_slot_merge_budgets(assessor_one, payload)
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_assessor_two_submission",
            payload=payload,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:assessor-two",
            payload_sha256=reference.sha256,
        )
        comparison = _compare_submissions(workflow_id, assessor_one, payload)
        comparison_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_comparison",
            payload=comparison,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_COMPARED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:comparison",
            payload_sha256=comparison_reference.sha256,
        )
        return {
            "status": (
                "ADJUDICATION_REQUIRED"
                if comparison["status"] == "ADJUDICATION_REQUIRED"
                else "READY_FOR_DETERMINISTIC_RECHECK"
            ),
            "comparison": comparison,
            "run_state": state.to_dict(),
        }

    def submit_adjudication(
        self,
        *,
        task_id: str,
        workflow_id: str,
        adjudication: Mapping[str, Any],
    ) -> dict[str, Any]:
        _require_exact_keys(
            adjudication,
            {"adjudicator_id", "attestations", "resolutions"},
            "adjudication submission",
        )
        payload = {
            "schema_version": "1.0.0",
            "artifact_type": "external_appraisal_adjudication",
            "workflow_id": workflow_id,
            **dict(adjudication),
        }
        _validate_artifact(payload)
        context, snapshot = self._reload_context_and_source(task_id, workflow_id)
        assessor_one, assessor_two, comparison = self._load_two_and_comparison(
            task_id, workflow_id, context, snapshot
        )
        if comparison["status"] != "ADJUDICATION_REQUIRED":
            raise ExternalAppraisalImportError(
                "Adjudication is forbidden when the two submissions agree"
            )
        if _actor_identity(payload["adjudicator_id"]) in {
            _actor_identity(assessor_one["assessor_id"]),
            _actor_identity(assessor_two["assessor_id"]),
        }:
            raise ExternalAppraisalImportError(
                "Declared adjudicator ID must differ from both assessors"
            )
        expected = {item["slot_index"] for item in comparison["disagreements"]}
        actual = {item["slot_index"] for item in payload["resolutions"]}
        if actual != expected or len(actual) != len(payload["resolutions"]):
            raise ExternalAppraisalImportError(
                "Adjudication must resolve every disagreement exactly once"
            )
        for slot in payload["resolutions"]:
            _validate_slot_semantics(slot, context=context, snapshot=snapshot)
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_adjudication",
            payload=payload,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_ADJUDICATED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:adjudication",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "READY_FOR_DETERMINISTIC_RECHECK",
            "run_state": state.to_dict(),
        }

    def deterministic_recheck(
        self,
        *,
        task_id: str,
        workflow_id: str,
    ) -> dict[str, Any]:
        checks: list[str] = []
        self._verify_current_state_artifacts(task_id, workflow_id)
        checks.append("PRIOR_STAGE_ARTIFACTS_MATCH_RUN_EVENTS")
        context, snapshot = self._reload_context_and_source(task_id, workflow_id)
        checks.extend(
            [
                "CURRENT_FULL_TEXT_TERMINAL_AND_HASHES_REVERIFIED",
                "PMID_METADATA_MATCHES_BOUND_ARTIFACT",
                "FIXED_EXTERNAL_METHOD_IDENTITY_BOUND",
            ]
        )
        assessor_one, assessor_two, comparison = self._load_two_and_comparison(
            task_id, workflow_id, context, snapshot
        )
        if _actor_identity(assessor_one["assessor_id"]) == _actor_identity(
            assessor_two["assessor_id"]
        ):
            raise ExternalAppraisalImportError(
                "The two declared assessor IDs must remain distinct at recheck"
            )
        checks.extend(
            [
                "TWO_SEPARATE_COMPLETE_SUBMISSIONS_PRESENT",
                "SIX_ORDERED_OPAQUE_SLOTS_PRESENT",
                "NO_CALLER_SUPPLIED_OVERALL_OR_APPROVAL_FIELD",
            ]
        )
        final_slots: list[dict[str, Any]]
        actor_ids = {
            _actor_identity(assessor_one["assessor_id"]),
            _actor_identity(assessor_two["assessor_id"]),
        }
        if comparison["status"] == "ADJUDICATION_REQUIRED":
            adjudication = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="external_appraisal_adjudication",
            )
            if _actor_identity(adjudication["adjudicator_id"]) in actor_ids:
                raise ExternalAppraisalImportError("Declared role IDs are not distinct")
            actor_ids.add(_actor_identity(adjudication["adjudicator_id"]))
            expected = {item["slot_index"] for item in comparison["disagreements"]}
            resolutions = {item["slot_index"]: item for item in adjudication["resolutions"]}
            if set(resolutions) != expected:
                raise ExternalAppraisalImportError(
                    "Current adjudication does not cover every disagreement"
                )
            final_slots = []
            first_by_index = {item["slot_index"]: item for item in assessor_one["slots"]}
            second_by_index = {item["slot_index"]: item for item in assessor_two["slots"]}
            for slot_index in range(1, 7):
                resolution = resolutions.get(slot_index)
                final_slots.append(
                    dict(resolution)
                    if resolution is not None
                    else _merge_agreed_slot(
                        first_by_index[slot_index],
                        second_by_index[slot_index],
                    )
                )
        else:
            second_by_index = {item["slot_index"]: item for item in assessor_two["slots"]}
            final_slots = [
                _merge_agreed_slot(item, second_by_index[item["slot_index"]])
                for item in assessor_one["slots"]
            ]
        checks.append("ALL_DISAGREEMENTS_RESOLVED_ONCE_IF_REQUIRED")
        for slot in final_slots:
            _validate_slot_semantics(slot, context=context, snapshot=snapshot)
        checks.append("EVIDENCE_SPANS_MATCH_EXACT_SOURCE_OFFSETS_AND_HASHES")
        checks.append("DECLARED_ACTOR_ROLES_PAIRWISE_DISTINCT_SO_FAR")
        summary = _derive_project_summary(final_slots)
        checks.append("PROJECT_SUMMARY_DERIVED_BY_VERSIONED_POLICY")
        permissions = downstream_denied_permissions()
        if any(permissions.values()):
            raise ExternalAppraisalImportError(
                "External appraisal import must deny every downstream permission"
            )
        checks.append("ALL_DOWNSTREAM_PERMISSION_FLAGS_FALSE")
        identity = {
            "workflow_id": workflow_id,
            "source_manifest_sha256": context["source_full_text_manifest"]["sha256"],
            "source_snapshot_sha256": context["source_section_snapshot"]["sha256"],
            "assessor_one_sha256": self._store.stage_reference(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="external_assessor_one_submission",
            ).sha256,
            "assessor_two_sha256": self._store.stage_reference(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="external_assessor_two_submission",
            ).sha256,
            "final_slots": final_slots,
            "summary_policy_id": SUMMARY_POLICY_ID,
        }
        recheck = {
            "schema_version": "1.0.0",
            "artifact_type": "external_appraisal_recheck",
            "workflow_id": workflow_id,
            "recheck_id": (
                f"external_appraisal_recheck_{_sha256(_canonical_json_bytes(identity))[:16]}"
            ),
            "status": "PASS",
            "checks": checks,
            "final_slots": final_slots,
            "project_summary_judgement": summary,
            "summary_policy_id": SUMMARY_POLICY_ID,
            "method_id": METHOD_ID,
            "identity_limitations": list(IDENTITY_LIMITATIONS),
            "permissions": permissions,
        }
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_recheck",
            payload=recheck,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:recheck",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "SCIENTIFIC_REVIEW_REQUIRED",
            "external_appraisal_recheck": recheck,
            "run_state": state.to_dict(),
        }

    def submit_scientific_review(
        self,
        *,
        task_id: str,
        workflow_id: str,
        review: Mapping[str, Any],
    ) -> dict[str, Any]:
        _require_exact_keys(
            review,
            {"reviewer_id", "action", "checklist", "accepted_limitations"},
            "scientific review",
        )
        recheck = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_recheck",
        )
        recheck_reference = self._store.stage_reference(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_recheck",
        )
        identity = {
            "workflow_id": workflow_id,
            "recheck_sha256": recheck_reference.sha256,
            "review": dict(review),
        }
        payload = {
            "schema_version": "1.0.0",
            "artifact_type": "external_appraisal_scientific_review",
            "workflow_id": workflow_id,
            "review_id": (
                f"external_appraisal_review_{_sha256(_canonical_json_bytes(identity))[:16]}"
            ),
            "reviewer_id": review["reviewer_id"],
            "source_recheck_id": recheck["recheck_id"],
            "source_recheck_sha256": recheck_reference.sha256,
            "action": review["action"],
            "checklist": review["checklist"],
            "accepted_limitations": review["accepted_limitations"],
        }
        _validate_artifact(payload)
        actor_ids = self._declared_actor_ids(task_id, workflow_id)
        if _actor_identity(payload["reviewer_id"]) in actor_ids:
            raise ExternalAppraisalImportError(
                "Scientific reviewer ID must differ from assessors and adjudicator"
            )
        if set(payload["accepted_limitations"]) != set(IDENTITY_LIMITATIONS):
            raise ExternalAppraisalImportError(
                "Scientific review must retain all unverified-identity limitations"
            )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_scientific_review",
            payload=payload,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:scientific-review",
            payload_sha256=reference.sha256,
        )
        if payload["action"] != "APPROVE_IMPORT":
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.BLOCKED,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:review-blocked",
                payload_sha256=reference.sha256,
            )
            return {"status": "BLOCKED", "run_state": state.to_dict()}
        state = self._events.state(task_id=task_id, workflow_id=workflow_id)
        return {
            "status": "RESEARCHER_DECISION_REQUIRED",
            "external_appraisal_scientific_review": payload,
            "run_state": state.to_dict(),
        }

    def confirm_researcher_decision(
        self,
        *,
        task_id: str,
        workflow_id: str,
        decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        _require_exact_keys(
            decision,
            {"researcher_id", "action", "confirmations"},
            "researcher decision",
        )
        context, _ = self._reload_context_and_source(task_id, workflow_id)
        review = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_scientific_review",
        )
        if review["action"] != "APPROVE_IMPORT":
            raise ExternalAppraisalImportError(
                "A blocked scientific review cannot enter researcher approval"
            )
        review_reference = self._store.stage_reference(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_scientific_review",
        )
        identity = {
            "workflow_id": workflow_id,
            "review_sha256": review_reference.sha256,
            "decision": dict(decision),
        }
        payload = {
            "schema_version": "1.0.0",
            "artifact_type": "external_appraisal_researcher_decision",
            "workflow_id": workflow_id,
            "decision_id": (
                f"external_appraisal_decision_{_sha256(_canonical_json_bytes(identity))[:16]}"
            ),
            "researcher_id": decision["researcher_id"],
            "source_review_id": review["review_id"],
            "source_review_sha256": review_reference.sha256,
            "action": decision["action"],
            "confirmations": decision["confirmations"],
        }
        _validate_artifact(payload)
        actor_ids = self._declared_actor_ids(task_id, workflow_id) | {
            _actor_identity(review["reviewer_id"])
        }
        if _actor_identity(payload["researcher_id"]) in actor_ids:
            raise ExternalAppraisalImportError(
                "Researcher ID must differ from assessors, adjudicator, and reviewer"
            )
        decision_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_researcher_decision",
            payload=payload,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_RESEARCHER_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher-decision",
            payload_sha256=decision_reference.sha256,
        )
        if payload["action"] != "APPROVE_IMPORT":
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.BLOCKED,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:researcher-blocked",
                payload_sha256=decision_reference.sha256,
            )
            return {"status": "BLOCKED", "run_state": state.to_dict()}
        recheck = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_recheck",
        )
        stage_types = [
            "external_appraisal_context",
            "external_assessor_one_submission",
            "external_assessor_two_submission",
            "external_appraisal_comparison",
        ]
        if self._store.has_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_adjudication",
        ):
            stage_types.append("external_appraisal_adjudication")
        stage_types.extend(
            [
                "external_appraisal_recheck",
                "external_appraisal_scientific_review",
                "external_appraisal_researcher_decision",
            ]
        )
        stage_artifacts = [
            _reference_to_dict(
                self._store.stage_reference(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type=artifact_type,
                )
            )
            for artifact_type in stage_types
        ]
        import_identity = {
            "workflow_id": workflow_id,
            "recheck_id": recheck["recheck_id"],
            "review_id": review["review_id"],
            "decision_id": payload["decision_id"],
        }
        import_id = (
            f"external_appraisal_import_{_sha256(_canonical_json_bytes(import_identity))[:16]}"
        )
        final_directory = self._root / task_id / "workflows" / workflow_id / "final" / import_id
        manifest = {
            "schema_version": "1.0.0",
            "artifact_type": "external_appraisal_import_manifest",
            "import_id": import_id,
            "workflow_id": workflow_id,
            "task_id": task_id,
            "claim_id": context["claim_id"],
            "pmid": context["pmid"],
            "status": "APPROVED_EXTERNAL_APPRAISAL",
            "method_id": METHOD_ID,
            "method_execution_mode": "EXTERNAL_HUMAN_APPRAISAL",
            "summary_policy_id": SUMMARY_POLICY_ID,
            "project_summary_judgement": recheck["project_summary_judgement"],
            "external_appraisal_import_complete": True,
            "automated_appraisal": False,
            "runtime_method_content_available": False,
            "source_artifacts": [
                context["source_full_text_manifest"],
                context["source_section_snapshot"],
            ],
            "stage_artifacts": stage_artifacts,
            "artifact_index_relative_path": (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix(),
            "identity_limitations": list(IDENTITY_LIMITATIONS),
            "permissions": downstream_denied_permissions(),
        }
        manifest_reference = self._store.persist_manifest(manifest)
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EXTERNAL_APPRAISAL_IMPORTED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:imported",
            payload_sha256=manifest_reference.sha256,
        )
        return {
            "status": "APPROVED_EXTERNAL_APPRAISAL",
            "external_appraisal_import_manifest": manifest,
            "run_state": state.to_dict(),
        }

    def current_state(self, *, task_id: str, workflow_id: str) -> dict[str, Any]:
        state = self._events.state(task_id=task_id, workflow_id=workflow_id)
        self._verify_current_state_artifacts(task_id, workflow_id)
        next_actions = {
            RunStage.EXTERNAL_APPRAISAL_CONTEXT_PREPARED: (
                "submit_external_appraisal_assessor_one"
            ),
            RunStage.EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED: (
                "submit_external_appraisal_assessor_two"
            ),
            RunStage.EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED: (
                "submit_external_appraisal_assessor_two"
            ),
            RunStage.EXTERNAL_APPRAISAL_COMPARED: (
                "submit_external_appraisal_adjudication_or_recheck"
            ),
            RunStage.EXTERNAL_APPRAISAL_ADJUDICATED: ("recheck_external_appraisal_import"),
            RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED: (
                "submit_external_appraisal_scientific_review"
            ),
            RunStage.EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED: (
                "confirm_external_appraisal_researcher_decision"
            ),
            RunStage.EXTERNAL_APPRAISAL_RESEARCHER_DECIDED: (
                "confirm_external_appraisal_researcher_decision"
            ),
            RunStage.EXTERNAL_APPRAISAL_IMPORTED: None,
            RunStage.BLOCKED: None,
        }
        return {
            "status": "CURRENT_STATE",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "next_action": next_actions.get(state.current_stage),
            "registered_capability": False,
            "plan_node_execution_authorized": False,
            "permissions": downstream_denied_permissions(),
        }

    def _verify_current_state_artifacts(self, task_id: str, workflow_id: str) -> None:
        self._reload_context_and_source(task_id, workflow_id)
        stage_artifacts = {
            RunStage.EXTERNAL_APPRAISAL_CONTEXT_PREPARED: ("external_appraisal_context"),
            RunStage.EXTERNAL_APPRAISAL_ASSESSOR_ONE_SUBMITTED: (
                "external_assessor_one_submission"
            ),
            RunStage.EXTERNAL_APPRAISAL_ASSESSOR_TWO_SUBMITTED: (
                "external_assessor_two_submission"
            ),
            RunStage.EXTERNAL_APPRAISAL_COMPARED: ("external_appraisal_comparison"),
            RunStage.EXTERNAL_APPRAISAL_ADJUDICATED: ("external_appraisal_adjudication"),
            RunStage.EXTERNAL_APPRAISAL_DETERMINISTICALLY_RECHECKED: ("external_appraisal_recheck"),
            RunStage.EXTERNAL_APPRAISAL_SCIENTIFICALLY_REVIEWED: (
                "external_appraisal_scientific_review"
            ),
            RunStage.EXTERNAL_APPRAISAL_RESEARCHER_DECIDED: (
                "external_appraisal_researcher_decision"
            ),
        }
        events = self._events.events(task_id=task_id, workflow_id=workflow_id)
        for event in events:
            artifact_type = stage_artifacts.get(event.stage)
            if artifact_type is None:
                continue
            self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type=artifact_type,
            )
            reference = self._store.stage_reference(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type=artifact_type,
            )
            if reference.sha256 != event.payload_sha256:
                raise EvidenceArtifactIntegrityError(
                    "External appraisal stage Artifact differs from its RunEvent"
                )
        imported_event = next(
            (event for event in events if event.stage is RunStage.EXTERNAL_APPRAISAL_IMPORTED),
            None,
        )
        if imported_event is not None:
            final_root = self._root / task_id / "workflows" / workflow_id / "final"
            candidates = sorted(final_root.glob("external_appraisal_import_*"))
            if len(candidates) != 1 or not candidates[0].is_dir():
                raise EvidenceArtifactIntegrityError(
                    "Imported external appraisal must have exactly one final bundle"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                import_id=candidates[0].name,
            )
            manifest_reference = self._store.reference(
                candidates[0] / "external_appraisal_import_manifest.json",
                artifact_type="external_appraisal_import_manifest",
            )
            if (
                manifest["import_id"] != candidates[0].name
                or manifest_reference.sha256 != imported_event.payload_sha256
            ):
                raise EvidenceArtifactIntegrityError(
                    "Imported external appraisal differs from its terminal RunEvent"
                )

    def _normalize_submission(
        self,
        *,
        workflow_id: str,
        role: str,
        submission: Mapping[str, Any],
    ) -> dict[str, Any]:
        _require_exact_keys(
            submission,
            {"assessor_id", "assessment_date", "attestations", "slots"},
            f"{role} submission",
        )
        artifact_type = (
            "external_assessor_one_submission"
            if role == "ASSESSOR_ONE"
            else "external_assessor_two_submission"
        )
        payload = {
            "schema_version": "1.0.0",
            "artifact_type": artifact_type,
            "workflow_id": workflow_id,
            "assessor_role": role,
            **dict(submission),
        }
        _validate_artifact(payload)
        return payload

    def _reload_context_and_source(
        self, task_id: str, workflow_id: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        context = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_context",
        )
        if context["task_id"] != task_id or context["workflow_id"] != workflow_id:
            raise EvidenceArtifactIntegrityError(
                "External appraisal context identity differs from path"
            )
        source = self._load_full_text_source(
            task_id=task_id,
            workflow_id=context["source_full_text_workflow_id"],
            materialization_id=context["source_full_text_materialization_id"],
        )
        if (
            _reference_to_dict(source["manifest_reference"]) != context["source_full_text_manifest"]
            or _reference_to_dict(source["snapshot_reference"])
            != context["source_section_snapshot"]
            or source["manifest"]["claim_id"] != context["claim_id"]
            or source["record"]["pmid"] != context["pmid"]
            or source["snapshot"].get("source_file_sha256") != context["source_file_sha256"]
        ):
            raise ExternalAppraisalImportError(
                "External appraisal source is stale or differs from the prepared context"
            )
        return context, source["snapshot"]

    def _load_full_text_source(
        self,
        *,
        task_id: str,
        workflow_id: str,
        materialization_id: str,
    ) -> dict[str, Any]:
        full_text_store = FullTextWorkflowStore(self._root)
        manifest = full_text_store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            materialization_id=materialization_id,
        )
        if (
            manifest["status"] != "COMPLETE"
            or not manifest["can_proceed_to_formal_appraisal"]
            or manifest["target_record_count"] != 1
            or manifest["eligible_record_count"] != 1
            or len(manifest["records"]) != 1
        ):
            raise ExternalAppraisalImportError(
                "External import requires one complete E2b full-text record"
            )
        record = manifest["records"][0]
        if (
            record["method_id"] != "pca.method.quips_2013"
            or record["method_version"] != "0.1.0"
            or record["appraisal_route_profile"] != "PROGNOSTIC_FACTOR_APPRAISAL"
            or not record["eligible_for_formal_appraisal"]
        ):
            raise ExternalAppraisalImportError(
                "Source is not the approved QUIPS prognostic-factor route"
            )
        manifest_path = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / materialization_id
            / "full_text_method_manifest.json"
        )
        manifest_reference = full_text_store.reference(
            manifest_path,
            artifact_type="full_text_method_manifest",
            media_type="application/json",
        )
        events = RunEventStore(self._root).events(task_id=task_id, workflow_id=workflow_id)
        if (
            not events
            or events[-1].stage is not RunStage.APPROVED
            or events[-1].payload_sha256 != manifest_reference.sha256
        ):
            raise ExternalAppraisalImportError(
                "Current E2b terminal event does not bind the full-text manifest"
            )
        snapshot_reference = _reference_from_dict(record["section_snapshot_artifact"])
        snapshot_path = full_text_store.verify_reference(snapshot_reference)
        snapshot = _read_full_text_json(snapshot_path)
        _validate_full_text_section_snapshot(
            snapshot,
            artifact_type=snapshot_reference.artifact_type,
            expected_pmid=record["pmid"],
            expected_pmcid=record["pmcid"],
        )
        if "source_file_sha256" not in snapshot:
            raise ExternalAppraisalImportError(
                "External import pilot requires a locally hash-bound full-text source"
            )
        return {
            "manifest": manifest,
            "manifest_reference": manifest_reference,
            "record": record,
            "snapshot": snapshot,
            "snapshot_reference": snapshot_reference,
        }

    def _load_two_and_comparison(
        self,
        task_id: str,
        workflow_id: str,
        context: Mapping[str, Any],
        snapshot: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        assessor_one = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_assessor_one_submission",
        )
        assessor_two = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_assessor_two_submission",
        )
        comparison = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_comparison",
        )
        _validate_submission_semantics(assessor_one, context=context, snapshot=snapshot)
        _validate_submission_semantics(assessor_two, context=context, snapshot=snapshot)
        if comparison != _compare_submissions(workflow_id, assessor_one, assessor_two):
            raise EvidenceArtifactIntegrityError(
                "Persisted external appraisal comparison is not deterministic"
            )
        return assessor_one, assessor_two, comparison

    def _declared_actor_ids(self, task_id: str, workflow_id: str) -> set[str]:
        actor_ids = {
            _actor_identity(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="external_assessor_one_submission",
                )["assessor_id"]
            ),
            _actor_identity(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="external_assessor_two_submission",
                )["assessor_id"]
            ),
        }
        if self._store.has_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="external_appraisal_adjudication",
        ):
            actor_ids.add(
                _actor_identity(
                    self._store.load_stage(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        artifact_type="external_appraisal_adjudication",
                    )["adjudicator_id"]
                )
            )
        return actor_ids


def _submission_contract(role: str) -> dict[str, Any]:
    return {
        "assessor_role": role,
        "required_fields": [
            "assessor_id",
            "assessment_date",
            "attestations",
            "slots",
        ],
        "slot_indices": list(range(1, 7)),
        "allowed_judgements": sorted(JUDGEMENTS),
        "allowed_information_statuses": sorted(INFORMATION_STATUSES),
        "free_text_allowed": False,
        "method_content_allowed": False,
        "actor_identity_verified_by_runtime": False,
        "actor_id_pattern": _ACTOR_PATTERN.pattern,
        "span_id_pattern": _SPAN_PATTERN.pattern,
    }


def _validate_submission_semantics(
    payload: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> None:
    _validate_artifact(payload)
    if payload["workflow_id"] != context["workflow_id"]:
        raise ExternalAppraisalImportError("Assessor submission workflow differs from context")
    indices = [item["slot_index"] for item in payload["slots"]]
    if indices != list(range(1, 7)):
        raise ExternalAppraisalImportError("Assessor slots must be exactly ordered 1 through 6")
    span_ids: set[str] = set()
    total_quote_characters = 0
    for slot in payload["slots"]:
        _validate_slot_semantics(slot, context=context, snapshot=snapshot)
        for span in slot["evidence_spans"]:
            if span["span_id"] in span_ids:
                raise ExternalAppraisalImportError(
                    "Evidence span IDs must be unique within one submission"
                )
            span_ids.add(span["span_id"])
            total_quote_characters += len(span["quote"])
    if total_quote_characters > 6000:
        raise ExternalAppraisalImportError("Assessor evidence excerpts exceed the import budget")


def _validate_slot_semantics(
    slot: Mapping[str, Any],
    *,
    context: Mapping[str, Any],
    snapshot: Mapping[str, Any],
) -> None:
    if slot["judgement"] not in JUDGEMENTS:
        raise ExternalAppraisalImportError("Unsupported normalized judgement")
    if slot["information_status"] not in INFORMATION_STATUSES:
        raise ExternalAppraisalImportError("Unsupported information status")
    spans = slot["evidence_spans"]
    if not spans and not (
        slot["judgement"] == "UNCLEAR" and slot["information_status"] == "NO_REPORTED_INFORMATION"
    ):
        raise ExternalAppraisalImportError(
            "Only UNCLEAR with no reported information may omit evidence spans"
        )
    sections = {item["section_id"]: item for item in snapshot["sections"]}
    for span in spans:
        if span["source_artifact_sha256"] != context["source_section_snapshot"]["sha256"]:
            raise ExternalAppraisalImportError(
                "Evidence span source Artifact hash differs from context"
            )
        section = sections.get(span["section_id"])
        if section is None or section["text_sha256"] != span["section_text_sha256"]:
            raise ExternalAppraisalImportError(
                "Evidence span section identity or text hash differs"
            )
        start = span["start_char"]
        end = span["end_char"]
        if end <= start or end > len(section["text"]):
            raise ExternalAppraisalImportError("Evidence span offsets are invalid")
        exact = section["text"][start:end]
        if exact != span["quote"] or _sha256(exact.encode()) != span["quote_sha256"]:
            raise ExternalAppraisalImportError(
                "Evidence span does not match exact source offsets and hash"
            )
        lowered = exact.casefold()
        if any(marker in lowered for marker in _PROHIBITED_METHOD_MARKERS):
            raise ExternalAppraisalImportError(
                "Evidence excerpt contains prohibited method-content markers"
            )


def _compare_submissions(
    workflow_id: str,
    assessor_one: Mapping[str, Any],
    assessor_two: Mapping[str, Any],
) -> dict[str, Any]:
    agreements: list[int] = []
    disagreements: list[dict[str, Any]] = []
    two_by_index = {item["slot_index"]: item for item in assessor_two["slots"]}
    for first in assessor_one["slots"]:
        second = two_by_index[first["slot_index"]]
        fields = [
            field for field in ("judgement", "information_status") if first[field] != second[field]
        ]
        if not fields:
            agreements.append(first["slot_index"])
            continue
        disagreements.append(
            {
                "slot_index": first["slot_index"],
                "assessor_one_judgement": first["judgement"],
                "assessor_two_judgement": second["judgement"],
                "assessor_one_information_status": first["information_status"],
                "assessor_two_information_status": second["information_status"],
                "disagreement_fields": fields,
            }
        )
    payload = {
        "schema_version": "1.0.0",
        "artifact_type": "external_appraisal_comparison",
        "workflow_id": workflow_id,
        "status": "ADJUDICATION_REQUIRED" if disagreements else "AGREEMENT",
        "agreements": agreements,
        "disagreements": disagreements,
    }
    _validate_artifact(payload)
    return payload


def _validate_agreed_slot_merge_budgets(
    assessor_one: Mapping[str, Any],
    assessor_two: Mapping[str, Any],
) -> None:
    """Reject an unrecoverable final-slot overflow before assessor two is stored."""

    second_by_index = {item["slot_index"]: item for item in assessor_two["slots"]}
    for first in assessor_one["slots"]:
        second = second_by_index[first["slot_index"]]
        if (
            first["judgement"] == second["judgement"]
            and first["information_status"] == second["information_status"]
        ):
            _merge_agreed_slot(first, second)


def _derive_project_summary(slots: list[dict[str, Any]]) -> str:
    values = {item["judgement"] for item in slots}
    if "HIGH" in values:
        return "HIGH"
    if "UNCLEAR" in values:
        return "UNCLEAR"
    if "MODERATE" in values:
        return "MODERATE"
    return "LOW"


def _merge_agreed_slot(
    assessor_one_slot: Mapping[str, Any],
    assessor_two_slot: Mapping[str, Any],
) -> dict[str, Any]:
    if (
        assessor_one_slot["slot_index"] != assessor_two_slot["slot_index"]
        or assessor_one_slot["judgement"] != assessor_two_slot["judgement"]
        or assessor_one_slot["information_status"] != assessor_two_slot["information_status"]
    ):
        raise ExternalAppraisalImportError("Only matching normalized slot results may be merged")
    evidence_by_identity: dict[tuple[Any, ...], dict[str, Any]] = {}
    for span in [
        *assessor_one_slot["evidence_spans"],
        *assessor_two_slot["evidence_spans"],
    ]:
        identity = (
            span["source_artifact_sha256"],
            span["section_id"],
            span["start_char"],
            span["end_char"],
            span["quote_sha256"],
        )
        evidence_by_identity.setdefault(identity, dict(span))
    merged = {
        "slot_index": assessor_one_slot["slot_index"],
        "judgement": assessor_one_slot["judgement"],
        "information_status": assessor_one_slot["information_status"],
        "evidence_spans": list(evidence_by_identity.values()),
    }
    if len(merged["evidence_spans"]) > 8:
        raise ExternalAppraisalImportError(
            "Combined independent evidence spans exceed the final slot budget"
        )
    return merged


def _require_exact_keys(
    payload: Mapping[str, Any],
    expected: set[str],
    label: str,
) -> None:
    if set(payload) != expected:
        extra = sorted(set(payload) - expected)
        missing = sorted(expected - set(payload))
        raise ExternalAppraisalImportError(
            f"{label} fields differ from the closed contract; extra={extra}, missing={missing}"
        )


def _actor_identity(actor_id: str) -> str:
    """Normalize a declared opaque ID before enforcing role separation."""

    normalized = unicodedata.normalize("NFKC", actor_id).casefold()
    if not _ACTOR_PATTERN.fullmatch(normalized):
        raise ExternalAppraisalImportError("Actor ID must use the required opaque form")
    return normalized


def _validate_artifact(payload: Mapping[str, Any]) -> None:
    schema = _read_json_object(_schema_path())
    try:
        check_schema(schema)
        jsonschema.Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    except (jsonschema.SchemaError, jsonschema.ValidationError) as error:
        raise ExternalAppraisalImportError(
            f"External appraisal schema validation failed: {error.message}"
        ) from error


def _schema_path() -> Path:
    candidates = [Path.cwd() / "schemas" / "external_prognostic_appraisal_import.schema.json"]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "schemas" / "external_prognostic_appraisal_import.schema.json"
        for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "schemas" / "external_prognostic_appraisal_import.schema.json"
    if candidate.is_file():
        return candidate
    raise ExternalAppraisalImportError("Cannot locate external prognostic appraisal import schema")


def _reject_restricted_content(payload: Mapping[str, Any]) -> None:
    forbidden_keys = {
        "rationale",
        "missing_information",
        "domain_id",
        "domain_label",
        "domain_title",
        "signalling_question",
        "signaling_question",
        "question_text",
        "instruction",
        "instructions",
        "algorithm",
        "source_url",
        "overall_judgement",
        "final_judgement",
    }

    def visit(value: Any, key: str | None = None) -> None:
        if isinstance(value, Mapping):
            for child_key, child in value.items():
                normalized = str(child_key).casefold()
                if normalized in forbidden_keys:
                    raise ExternalAppraisalImportError(
                        "External import contains a prohibited method-content field"
                    )
                visit(child, normalized)
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif isinstance(value, str) and key not in {
            "method_id",
            "artifact_type",
            "summary_policy_id",
        }:
            lowered = value.casefold()
            if any(marker in lowered for marker in _PROHIBITED_METHOD_MARKERS):
                raise ExternalAppraisalImportError(
                    "External import contains prohibited method-content markers"
                )

    visit(payload)


def _reject_credentials(payload: Mapping[str, Any]) -> None:
    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if str(key).casefold() in SENSITIVE_FIELD_NAMES:
                    raise ExternalAppraisalImportError("External import contains a sensitive field")
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(payload)


def _artifact_reference(payload: Any) -> EvidenceArtifactReference:
    if not isinstance(payload, Mapping):
        raise EvidenceArtifactIntegrityError("Invalid Artifact reference")
    try:
        return EvidenceArtifactReference(
            artifact_type=str(payload["artifact_type"]),
            relative_path=str(payload["relative_path"]),
            sha256=str(payload["sha256"]),
            byte_size=int(payload["byte_size"]),
            media_type=str(payload["media_type"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceArtifactIntegrityError("Invalid Artifact reference") from error


def _reference_to_dict(reference: EvidenceArtifactReference) -> dict[str, Any]:
    return {
        "artifact_type": reference.artifact_type,
        "relative_path": reference.relative_path,
        "sha256": reference.sha256,
        "byte_size": reference.byte_size,
        "media_type": reference.media_type,
    }


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceArtifactIntegrityError(
            f"Cannot read external appraisal JSON: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise EvidenceArtifactIntegrityError(
            "External appraisal JSON Artifact must contain an object"
        )
    return payload


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        + b"\n"
    )


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _write_immutable(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    if path.exists():
        if path.is_symlink() or not path.is_file() or path.read_bytes() != content:
            raise EvidenceArtifactIntegrityError(
                "Existing immutable external appraisal Artifact differs"
            )
        return
    _write_private(path, content)


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content, cleanup_on_error=True)
