"""Researcher-confirmed body-of-evidence assembly (E2d0)."""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.artifacts import (
    SENSITIVE_FIELD_NAMES,
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.body_evidence_contracts import (
    BodyEvidenceContractError,
    BodyEvidenceContractRegistry,
    validate_contract_snapshot,
)
from pca_research_agent.evidence.domain_adjudication import (
    DomainAdjudicationWorkflowStore,
)
from pca_research_agent.evidence.domain_appraisal import (
    DomainAppraisalWorkflowStore,
    _canonical_json_bytes,
    _read_json_object,
    _reference_from_dict,
    _reference_to_dict,
    _reject_credentials,
    _sha256,
    _verify_single_stage_event,
    _write_immutable,
    _write_private,
)
from pca_research_agent.evidence.external_appraisal_import import (
    ExternalAppraisalImportError,
    require_method_aware_downstream,
)
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SOURCE_WORKFLOW_PATTERN = re.compile(r"^adjudication_[0-9a-f]{16}$")
_SOURCE_RESULT_PATTERN = re.compile(
    r"^adjudication_result_[0-9a-f]{16}$"
)
_WORKFLOW_PATTERN = re.compile(r"^body_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^body_result_[0-9a-f]{16}$")
_CHECKS = (
    "APPROVED_E2C3_MANIFEST_AND_TERMINAL_EVENT_BOUND",
    "COMPLETE_SOURCE_BATCH_PRESERVED_WITHOUT_SUBSETTING",
    "SYNTHESIS_TARGET_FIELDS_COMPLETE_AND_EVIDENCE_LINKED",
    "EFFECT_EXTRACTIONS_LINK_TO_CONFIRMED_FULL_TEXT_SPANS",
    "EFFECT_NUMBERS_AND_INTERVALS_ARE_COHERENT",
    "ALL_APPLICABILITY_DIMENSIONS_RECORDED",
    "SYNTHESIS_MODE_MATCHES_AVAILABLE_EFFECT_DATA",
    "SIGNIFICANCE_VOTE_COUNTING_EXPLICITLY_PROHIBITED",
)
_BODY_EVIDENCE_SOURCE_METHOD_ID = "pca.method.robins_e_2024@0.1.0"


class BodyEvidenceAssemblyError(RuntimeError):
    """Raised when E2d0 cannot advance safely."""


class BodyEvidenceWorkflowStore:
    """Persist immutable E2d0 stages and terminal results."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "body_evidence_packet": "body_evidence_packet.json",
        "body_evidence_assembly_proposal": (
            "body_evidence_assembly_proposal.json"
        ),
        "body_evidence_assembly_check": (
            "body_evidence_assembly_check.json"
        ),
        "body_evidence_assembly_review": (
            "body_evidence_assembly_review.json"
        ),
        "body_evidence_researcher_decision": (
            "body_evidence_researcher_decision.json"
        ),
    }
    _STAGE_SCHEMAS: ClassVar[dict[str, str]] = {
        "body_evidence_packet": "body_evidence_packet.schema.json",
        "body_evidence_assembly_proposal": (
            "body_evidence_assembly_proposal.schema.json"
        ),
        "body_evidence_assembly_check": (
            "body_evidence_assembly_check.schema.json"
        ),
        "body_evidence_assembly_review": (
            "body_evidence_assembly_review.schema.json"
        ),
        "body_evidence_researcher_decision": (
            "body_evidence_researcher_decision.schema.json"
        ),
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
        try:
            filename = self._STAGE_FILENAMES[artifact_type]
            schema_name = self._STAGE_SCHEMAS[artifact_type]
        except KeyError as error:
            raise BodyEvidenceAssemblyError(
                f"Unsupported body-evidence stage: {artifact_type}"
            ) from error
        _validate_schema(payload, schema_name)
        content = _canonical_json_bytes(payload)
        _reject_credentials(content)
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
        try:
            filename = self._STAGE_FILENAMES[artifact_type]
            schema_name = self._STAGE_SCHEMAS[artifact_type]
        except KeyError as error:
            raise BodyEvidenceAssemblyError(
                f"Unsupported body-evidence stage: {artifact_type}"
            ) from error
        payload = _read_json_object(
            self._workflow_directory(task_id, workflow_id) / filename
        )
        _validate_schema(payload, schema_name)
        return payload

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "Body-evidence Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Body-evidence Artifact is empty"
            )
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )

    def verify_reference(
        self,
        reference: EvidenceArtifactReference,
    ) -> Path:
        target = self.resolve(reference.relative_path)
        if not target.is_file():
            raise EvidenceArtifactIntegrityError(
                "Body-evidence Artifact is missing: "
                f"{reference.relative_path}"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "Body-evidence Artifact integrity failed: "
                f"{reference.relative_path}"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Body-evidence Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Body-evidence Artifact path escapes run root"
            )
        return resolved

    def stage_path(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> Path:
        return (
            self._workflow_directory(task_id, workflow_id)
            / self._STAGE_FILENAMES[artifact_type]
        )

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        result_id = str(manifest["assembly_id"])
        final_directory = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / result_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise BodyEvidenceAssemblyError(
                "Body-evidence index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = final_directory / "body_evidence_assembly_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="body_evidence_assembly_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{result_id}",
            "task_id": task_id,
            "manifest_id": result_id,
            "created_at_utc": manifest["researcher_decided_at_utc"],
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
        _reject_credentials(index_content)
        if final_directory.exists():
            if (
                not manifest_path.is_file()
                or manifest_path.read_bytes() != content
            ):
                raise EvidenceArtifactIntegrityError(
                    "Existing body-evidence manifest differs from "
                    "requested immutable content"
                )
            self.verify_manifest(manifest)
            return manifest_reference
        final_directory.parent.mkdir(
            parents=True,
            exist_ok=True,
            mode=0o700,
        )
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{result_id}.",
                dir=final_directory.parent,
            )
        )
        os.chmod(staging, 0o700)
        try:
            _write_private(staging / manifest_path.name, content)
            _write_private(staging / "artifact_index.json", index_content)
            os.replace(staging, final_directory)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        try:
            self.verify_manifest(manifest)
        except Exception:
            if final_directory.exists():
                shutil.rmtree(final_directory)
            raise
        return manifest_reference

    def load_manifest(
        self,
        *,
        task_id: str,
        workflow_id: str,
        assembly_id: str,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(assembly_id):
            raise BodyEvidenceAssemblyError(
                "Invalid body-evidence assembly identity"
            )
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / assembly_id
            / "body_evidence_assembly_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("assembly_id") != assembly_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Body-evidence manifest identity differs from path"
            )
        self.verify_manifest(manifest)
        reference = self.reference(
            path,
            artifact_type="body_evidence_assembly_manifest",
        )
        _verify_single_stage_event(
            RunEventStore(self._root),
            task_id=task_id,
            workflow_id=workflow_id,
            stage=(
                RunStage.APPROVED
                if manifest["status"] == "READY_FOR_SYNTHESIS"
                else RunStage.BLOCKED
            ),
            expected_sha256=reference.sha256,
        )
        return manifest

    def verify_manifest(self, manifest: Mapping[str, Any]) -> None:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        expected_types = list(self._STAGE_FILENAMES)
        if [
            item["artifact_type"] for item in manifest["stage_artifacts"]
        ] != expected_types:
            raise EvidenceArtifactIntegrityError(
                "Body-evidence stage Artifact order is invalid"
            )
        expected_paths = [
            (
                Path(task_id)
                / "workflows"
                / workflow_id
                / self._STAGE_FILENAMES[item]
            ).as_posix()
            for item in expected_types
        ]
        if [
            item["relative_path"] for item in manifest["stage_artifacts"]
        ] != expected_paths:
            raise EvidenceArtifactIntegrityError(
                "Body-evidence stage paths differ from identity"
            )
        for raw in [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]:
            self.verify_reference(_reference_from_dict(raw))
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_assembly_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_assembly_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_assembly_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_researcher_decision",
        )
        source = _load_source_adjudication(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_adjudication_workflow_id"],
            adjudication_id=packet["source_adjudication_id"],
        )
        contract = validate_contract_snapshot(
            packet["assembly_contract_snapshot"]
        )
        expected_packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["assembly_contract_snapshot"],
        )
        if packet != expected_packet:
            raise EvidenceArtifactIntegrityError(
                "Body-evidence packet differs from verified source"
            )
        _validate_proposal(proposal, packet=packet, contract=contract)
        _validate_check(check, proposal=proposal, packet=packet)
        _validate_review(
            review,
            proposal=proposal,
            packet=packet,
            contract=contract,
        )
        _validate_researcher_decision(
            decision,
            review=review,
            proposal=proposal,
            packet=packet,
            contract=contract,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=decision,
        )
        complete = sum(
            item["status"] == "COMPLETE" for item in chosen["records"]
        )
        blocked = len(chosen["records"]) - complete
        approved = (
            decision["action"] in {"APPROVE", "REVISE"}
            and review["action"] != "BLOCK"
            and blocked == 0
        ) or (
            decision["action"] == "REVISE"
            and blocked == 0
        )
        expected_status = (
            "READY_FOR_SYNTHESIS" if approved else "BLOCKED"
        )
        expected_sources = [
            _reference_to_dict(source["adjudication_reference"]),
            _reference_to_dict(source["domain_index_reference"]),
        ]
        if (
            manifest["claim_id"] != packet["claim_id"]
            or manifest["target_claim"] != packet["target_claim"]
            or manifest["source_adjudication_workflow_id"]
            != packet["source_adjudication_workflow_id"]
            or manifest["source_adjudication_id"]
            != packet["source_adjudication_id"]
            or manifest["status"] != expected_status
            or manifest["record_count"] != len(chosen["records"])
            or manifest["complete_record_count"] != complete
            or manifest["blocked_record_count"] != blocked
            or manifest["final_proposal"] != chosen
            or manifest["source_artifacts"] != expected_sources
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Body-evidence terminal result differs from stages"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "body_evidence_packet": (
                RunStage.DOMAIN_ADJUDICATION_APPROVED
            ),
            "body_evidence_assembly_proposal": (
                RunStage.BODY_EVIDENCE_ASSEMBLY_PROPOSED
            ),
            "body_evidence_assembly_check": (
                RunStage.BODY_EVIDENCE_ASSEMBLY_CHECKED
            ),
            "body_evidence_assembly_review": (
                RunStage.BODY_EVIDENCE_ASSEMBLY_REVIEWED
            ),
            "body_evidence_researcher_decision": (
                RunStage.RESEARCHER_BODY_EVIDENCE_DECIDED
            ),
        }
        for raw in manifest["stage_artifacts"]:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=stage_map[raw["artifact_type"]],
                expected_sha256=raw["sha256"],
            )
        decision_event = next(
            event
            for event in events.events(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            if (
                event.stage
                is RunStage.RESEARCHER_BODY_EVIDENCE_DECIDED
                and event.outcome is RunEventOutcome.PASS
            )
        )
        if (
            manifest["researcher_decided_at_utc"]
            != decision_event.occurred_at_utc
        ):
            raise EvidenceArtifactIntegrityError(
                "Body-evidence researcher timestamp differs from event"
            )
        result_id = str(manifest["assembly_id"])
        index_path = self.resolve(
            str(manifest["artifact_index_relative_path"])
        )
        artifact_index = _read_json_object(index_path)
        manifest_path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / result_id
            / "body_evidence_assembly_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="body_evidence_assembly_manifest",
        )
        if (
            artifact_index.get("task_id") != task_id
            or artifact_index.get("manifest_id") != result_id
            or artifact_index.get("credential_scan")
            != {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            }
            or artifact_index.get("files")
            != [
                *manifest["source_artifacts"],
                *manifest["stage_artifacts"],
                _reference_to_dict(manifest_reference),
            ]
        ):
            raise EvidenceArtifactIntegrityError(
                "Body-evidence Artifact index is inconsistent"
            )

    def _workflow_directory(
        self,
        task_id: str,
        workflow_id: str,
    ) -> Path:
        if (
            not _TASK_ID_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise BodyEvidenceAssemblyError(
                "Invalid body-evidence workflow identity"
            )
        resolved = (
            self._root / task_id / "workflows" / workflow_id
        ).resolve()
        if not resolved.is_relative_to(self._root):
            raise BodyEvidenceAssemblyError(
                "Body-evidence workflow path escapes run root"
            )
        return resolved


class BodyEvidenceAssemblyWorkflow:
    """Assemble one complete E2c3 batch for later synthesis and certainty."""

    def __init__(
        self,
        runs_root: Path,
        *,
        contract_registry: BodyEvidenceContractRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._store = BodyEvidenceWorkflowStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = contract_registry or BodyEvidenceContractRegistry()

    def prepare(
        self,
        *,
        task_id: str,
        adjudication_workflow_id: str,
        adjudication_id: str,
    ) -> dict[str, Any]:
        source = _load_source_adjudication(
            self._root,
            task_id=task_id,
            workflow_id=adjudication_workflow_id,
            adjudication_id=adjudication_id,
        )
        manifest = source["adjudication_manifest"]
        try:
            contract = self._registry.contract(
                manifest["capability_id"],
                manifest["capability_version"],
            )
        except BodyEvidenceContractError as error:
            raise BodyEvidenceAssemblyError(
                "Current body-evidence registry does not support the "
                "approved E2c3 source"
            ) from error
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id,
            adjudication_workflow_id,
            adjudication_id,
            source["adjudication_reference"].sha256,
            snapshot["snapshot_sha256"],
        )
        packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=snapshot,
        )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.DOMAIN_ADJUDICATION_APPROVED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:source",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "BODY_EVIDENCE_ASSEMBLY_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "body_evidence_packet": packet,
            "proposal_contract": {
                "required_synthesis_target_fields": contract.payload[
                    "required_synthesis_target_fields"
                ],
                "applicability_dimensions": contract.payload[
                    "applicability_dimensions"
                ],
                "effect_measures": contract.payload["effect_measures"],
                "synthesis_modes": contract.payload["synthesis_modes"],
                "instructions": [
                    (
                        "Preserve every PMID in source order; blocked "
                        "records stay visible and block terminal approval."
                    ),
                    (
                        "Use only confirmed dossier span IDs for target, "
                        "effect, and applicability evidence."
                    ),
                    (
                        "Do not vote-count statistical significance or "
                        "claim that a synthesis or GRADE assessment exists."
                    ),
                ],
            },
        }

    def submit_proposal(
        self,
        *,
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, contract = self._load_packet_and_contract(
            task_id,
            workflow_id,
        )
        _validate_proposal(proposal, packet=packet, contract=contract)
        proposal_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_assembly_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.BODY_EVIDENCE_ASSEMBLY_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        complete = sum(
            item["status"] == "COMPLETE" for item in proposal["records"]
        )
        blocked = len(proposal["records"]) - complete
        check = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "claim_id": packet["claim_id"],
            "status": "PASS" if blocked == 0 else "BLOCKED",
            "checks": [
                {"check_id": check_id, "status": "PASS"}
                for check_id in _CHECKS
            ],
            "record_count": len(proposal["records"]),
            "complete_record_count": complete,
            "blocked_record_count": blocked,
            "can_proceed_to_scientific_review": True,
        }
        _validate_check(check, proposal=proposal, packet=packet)
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_assembly_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.BODY_EVIDENCE_ASSEMBLY_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "BODY_EVIDENCE_SCIENTIFIC_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "body_evidence_assembly_check": check,
            "review_contract": {
                "review_dimensions": contract["review_dimensions"],
                "reviewed_pmids": [
                    item["pmid"] for item in packet["records"]
                ],
                "actions": ["AGREE", "REVISE", "BLOCK"],
                "instructions": (
                    "Review extraction accuracy against the quoted source "
                    "spans, applicability, synthesis-method suitability, "
                    "and conclusion boundaries. REVISE requires a complete "
                    "replacement proposal."
                ),
            },
        }

    def finalize_scientific_review(
        self,
        *,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, contract = self._load_packet_and_contract(
            task_id,
            workflow_id,
        )
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "body_evidence_assembly_proposal",
            RunStage.BODY_EVIDENCE_ASSEMBLY_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "body_evidence_assembly_check",
            RunStage.BODY_EVIDENCE_ASSEMBLY_CHECKED,
        )
        _validate_check(check, proposal=proposal, packet=packet)
        _validate_review(
            scientific_review,
            proposal=proposal,
            packet=packet,
            contract=contract,
        )
        review_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_assembly_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.BODY_EVIDENCE_ASSEMBLY_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_reference.sha256,
        )
        return {
            "status": "RESEARCHER_BODY_EVIDENCE_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "reviewed_pmids": [
                    item["pmid"] for item in packet["records"]
                ],
                "required_confirmations": [
                    "confirmed_synthesis_target",
                    "confirmed_effect_extractions",
                    "confirmed_applicability_mapping",
                    "confirmed_synthesis_plan",
                ],
                "instructions": (
                    "APPROVE confirms the exact target, every study "
                    "extraction, all applicability mappings, and the "
                    "synthesis plan. REVISE requires a complete "
                    "replacement proposal. This is not GRADE certainty."
                ),
            },
        }

    def confirm_researcher_decision(
        self,
        *,
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        result_id = _result_id(workflow_id)
        final_path = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / result_id
            / "body_evidence_assembly_manifest.json"
        )
        if final_path.is_file():
            existing_decision = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="body_evidence_researcher_decision",
            )
            if existing_decision != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Body-evidence terminal workflow already has a "
                    "different researcher decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                assembly_id=result_id,
            )
            return _terminal_result(
                manifest,
                self._events.state(
                    task_id=task_id,
                    workflow_id=workflow_id,
                ).to_dict(),
            )
        packet, contract = self._load_packet_and_contract(
            task_id,
            workflow_id,
        )
        source = _load_source_adjudication(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_adjudication_workflow_id"],
            adjudication_id=packet["source_adjudication_id"],
        )
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "body_evidence_assembly_proposal",
            RunStage.BODY_EVIDENCE_ASSEMBLY_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "body_evidence_assembly_check",
            RunStage.BODY_EVIDENCE_ASSEMBLY_CHECKED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "body_evidence_assembly_review",
            RunStage.BODY_EVIDENCE_ASSEMBLY_REVIEWED,
        )
        _validate_check(check, proposal=proposal, packet=packet)
        _validate_review(
            review,
            proposal=proposal,
            packet=packet,
            contract=contract,
        )
        _validate_researcher_decision(
            researcher_decision,
            review=review,
            proposal=proposal,
            packet=packet,
            contract=contract,
        )
        decision_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_BODY_EVIDENCE_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=decision_reference.sha256,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=researcher_decision,
        )
        blocked = sum(
            item["status"] == "BLOCKED" for item in chosen["records"]
        )
        approved = (
            researcher_decision["action"] in {"APPROVE", "REVISE"}
            and blocked == 0
            and (
                review["action"] != "BLOCK"
                or researcher_decision["action"] == "REVISE"
            )
        )
        status = "READY_FOR_SYNTHESIS" if approved else "BLOCKED"
        manifest = self._build_manifest(
            packet=packet,
            source=source,
            proposal=chosen,
            decision=researcher_decision,
            status=status,
            researcher_decided_at_utc=decision_event.occurred_at_utc,
            event_log_relative_path=self._events.state(
                task_id=task_id,
                workflow_id=workflow_id,
            ).event_log_relative_path,
        )
        manifest_reference = self._store.persist_manifest(manifest)
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=(
                RunStage.APPROVED if approved else RunStage.BLOCKED
            ),
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=manifest_reference.sha256,
        )
        self._store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            assembly_id=result_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_packet_and_contract(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise BodyEvidenceAssemblyError(
                "Invalid body-evidence workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="body_evidence_packet",
        )
        source = _load_source_adjudication(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_adjudication_workflow_id"],
            adjudication_id=packet["source_adjudication_id"],
        )
        contract = validate_contract_snapshot(
            packet["assembly_contract_snapshot"]
        )
        expected = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["assembly_contract_snapshot"],
        )
        if packet != expected:
            raise EvidenceArtifactIntegrityError(
                "Body-evidence packet source binding is stale"
            )
        current = self._registry.contract(
            source["adjudication_manifest"]["capability_id"],
            source["adjudication_manifest"]["capability_version"],
        )
        if (
            packet["assembly_contract_snapshot"]
            != self._registry.snapshot_payload(current)
        ):
            raise EvidenceArtifactIntegrityError(
                "Body-evidence contract snapshot differs from registry"
            )
        expected_workflow = _workflow_id(
            task_id,
            packet["source_adjudication_workflow_id"],
            packet["source_adjudication_id"],
            source["adjudication_reference"].sha256,
            packet["assembly_contract_snapshot"]["snapshot_sha256"],
        )
        if expected_workflow != workflow_id:
            raise EvidenceArtifactIntegrityError(
                "Body-evidence workflow identity is inconsistent"
            )
        self._verify_stage_binding(
            task_id,
            workflow_id,
            "body_evidence_packet",
            RunStage.DOMAIN_ADJUDICATION_APPROVED,
        )
        return packet, contract

    def _load_bound_stage(
        self,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        stage: RunStage,
    ) -> dict[str, Any]:
        payload = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        self._verify_stage_binding(
            task_id,
            workflow_id,
            artifact_type,
            stage,
        )
        return payload

    def _verify_stage_binding(
        self,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        stage: RunStage,
    ) -> None:
        reference = self._store.reference(
            self._store.stage_path(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type=artifact_type,
            ),
            artifact_type=artifact_type,
        )
        _verify_single_stage_event(
            self._events,
            task_id=task_id,
            workflow_id=workflow_id,
            stage=stage,
            expected_sha256=reference.sha256,
        )

    def _build_manifest(
        self,
        *,
        packet: Mapping[str, Any],
        source: Mapping[str, Any],
        proposal: Mapping[str, Any],
        decision: Mapping[str, Any],
        status: str,
        researcher_decided_at_utc: str,
        event_log_relative_path: str,
    ) -> dict[str, Any]:
        workflow_id = str(packet["workflow_id"])
        task_id = str(packet["task_id"])
        result_id = _result_id(workflow_id)
        complete = sum(
            item["status"] == "COMPLETE" for item in proposal["records"]
        )
        blocked = len(proposal["records"]) - complete
        source_artifacts = [
            _reference_to_dict(source["adjudication_reference"]),
            _reference_to_dict(source["domain_index_reference"]),
        ]
        stage_artifacts = [
            _reference_to_dict(
                self._store.reference(
                    self._store.stage_path(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        artifact_type=artifact_type,
                    ),
                    artifact_type=artifact_type,
                )
            )
            for artifact_type in self._store._STAGE_FILENAMES
        ]
        approved = status == "READY_FOR_SYNTHESIS"
        manifest = {
            "schema_version": "1.0.0",
            "capability_id": (
                "pca.evidence.body_of_evidence_assembly"
            ),
            "capability_version": "0.1.0",
            "assembly_id": result_id,
            "workflow_id": workflow_id,
            "task_id": task_id,
            "claim_id": packet["claim_id"],
            "target_claim": packet["target_claim"],
            "source_adjudication_workflow_id": (
                packet["source_adjudication_workflow_id"]
            ),
            "source_adjudication_id": (
                packet["source_adjudication_id"]
            ),
            "status": status,
            "record_count": len(proposal["records"]),
            "complete_record_count": complete,
            "blocked_record_count": blocked,
            "final_proposal": proposal,
            "source_artifacts": source_artifacts,
            "stage_artifacts": stage_artifacts,
            "artifact_index_relative_path": (
                Path(task_id)
                / "workflows"
                / workflow_id
                / "final"
                / result_id
                / "artifact_index.json"
            ).as_posix(),
            "run_event_log_relative_path": event_log_relative_path,
            "researcher_id": decision["researcher_id"],
            "researcher_action": decision["action"],
            "researcher_decided_at_utc": researcher_decided_at_utc,
            "body_of_evidence_assembly_completed": approved,
            "synthesis_target_confirmed": approved,
            "structured_effect_extraction_completed": approved,
            "applicability_mapping_completed": approved,
            "synthesis_plan_confirmed": approved,
            "risk_of_bias_assessed": True,
            "applicability_assessed": False,
            "grade_certainty_assessed": False,
            "body_of_evidence_synthesized": False,
            "can_proceed_to_body_of_evidence_synthesis": approved,
            "can_proceed_to_certainty_assessment": False,
            "can_enter_claim_ledger": False,
            "warnings": [
                (
                    "This Artifact assembles the complete approved E2c3 "
                    "batch and a researcher-confirmed synthesis plan; it "
                    "does not execute that synthesis."
                ),
                (
                    "Applicability mappings are structured preparation "
                    "for later indirectness assessment, not a completed "
                    "GRADE applicability or certainty judgement."
                ),
                (
                    "Numeric extractions are source-span linked and "
                    "scientifically reviewed; deterministic code checks "
                    "coherence but does not infer numbers from prose."
                ),
                (
                    "No body-level scientific conclusion or ClaimLedger "
                    "entry may be created from E2d0."
                ),
            ],
        }
        _validate_manifest_semantics(manifest)
        return manifest


def _load_source_adjudication(
    root: Path,
    *,
    task_id: str,
    workflow_id: str,
    adjudication_id: str,
) -> dict[str, Any]:
    if (
        not _TASK_ID_PATTERN.fullmatch(task_id)
        or not _SOURCE_WORKFLOW_PATTERN.fullmatch(workflow_id)
        or not _SOURCE_RESULT_PATTERN.fullmatch(adjudication_id)
    ):
        raise BodyEvidenceAssemblyError(
            "Invalid E2d0 source identity"
        )
    store = DomainAdjudicationWorkflowStore(root)
    manifest = store.load_manifest(
        task_id=task_id,
        workflow_id=workflow_id,
        adjudication_id=adjudication_id,
    )
    if (
        manifest["status"] != "APPROVED"
        or not manifest["human_domain_adjudication_completed"]
        or not manifest["risk_of_bias_assessed"]
        or not manifest["overall_judgement_generated"]
        or not manifest["can_proceed_to_body_of_evidence_synthesis"]
        or manifest["blocked_record_count"] != 0
        or manifest["grade_certainty_assessed"]
        or manifest["body_of_evidence_synthesized"]
        or manifest["can_enter_claim_ledger"]
    ):
        raise BodyEvidenceAssemblyError(
            "Only an approved, unsynthesized E2c3 batch may enter E2d0"
        )
    _require_body_evidence_source_methods(manifest)
    manifest_path = (
        root
        / task_id
        / "workflows"
        / workflow_id
        / "final"
        / adjudication_id
        / "domain_adjudication_manifest.json"
    )
    manifest_reference = store.reference(
        manifest_path,
        artifact_type="domain_adjudication_manifest",
    )
    packet = store.load_stage(
        task_id=task_id,
        workflow_id=workflow_id,
        artifact_type="domain_adjudication_packet",
    )
    domain_workflow_id = packet["source_domain_workflow_id"]
    domain_store = DomainAppraisalWorkflowStore(root)
    domain_index = domain_store.load_stage(
        task_id=task_id,
        workflow_id=domain_workflow_id,
        artifact_type="domain_appraisal_index",
    )
    domain_index_path = (
        root
        / task_id
        / "workflows"
        / domain_workflow_id
        / "domain_appraisal_index.json"
    )
    domain_index_reference = domain_store.reference(
        domain_index_path,
        artifact_type="domain_appraisal_index",
    )
    if (
        manifest["claim_id"] != domain_index["claim_id"]
        or manifest["target_claim"] != domain_index["target_claim"]
        or [item["pmid"] for item in manifest["final_records"]]
        != [item["pmid"] for item in domain_index["records"]]
    ):
        raise EvidenceArtifactIntegrityError(
            "E2c3 terminal records differ from verified E2c2 index"
        )
    return {
        "adjudication_manifest": manifest,
        "adjudication_reference": manifest_reference,
        "domain_index": domain_index,
        "domain_index_reference": domain_index_reference,
    }


def _require_body_evidence_source_methods(manifest: Mapping[str, Any]) -> None:
    """Fail closed before E2d0 consumes a method-confused appraisal Artifact."""

    try:
        records = manifest["final_records"]
        if not isinstance(records, list) or not records:
            raise KeyError("final_records")
        for record in records:
            artifact_method_id = f"{record['method_id']}@{record['method_version']}"
            require_method_aware_downstream(
                artifact_method_id=artifact_method_id,
                expected_method_id=_BODY_EVIDENCE_SOURCE_METHOD_ID,
            )
    except (KeyError, TypeError, ExternalAppraisalImportError) as error:
        raise BodyEvidenceAssemblyError(
            "E2d0 source method identity is missing or incompatible"
        ) from error


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = source["adjudication_manifest"]
    index_by_pmid = {
        item["pmid"]: item for item in source["domain_index"]["records"]
    }
    records = []
    for final_record in manifest["final_records"]:
        indexed = index_by_pmid[final_record["pmid"]]
        dossier_record = indexed["confirmed_dossier_record"]
        if (
            dossier_record["pmid"] != final_record["pmid"]
            or dossier_record["pmcid"] != final_record["pmcid"]
            or dossier_record["method_id"] != final_record["method_id"]
            or dossier_record["method_version"]
            != final_record["method_version"]
            or final_record["status"] != "COMPLETE"
        ):
            raise EvidenceArtifactIntegrityError(
                "E2d0 source study identity is inconsistent"
            )
        records.append(
            {
                "pmid": final_record["pmid"],
                "pmcid": final_record["pmcid"],
                "method_id": final_record["method_id"],
                "method_version": final_record["method_version"],
                "confirmed_dossier_record": dossier_record,
                "final_risk_of_bias_record": final_record,
            }
        )
    packet = {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "task_id": task_id,
        "claim_id": manifest["claim_id"],
        "target_claim": manifest["target_claim"],
        "source_adjudication_workflow_id": manifest["workflow_id"],
        "source_adjudication_id": manifest["adjudication_id"],
        "source_adjudication_manifest": _reference_to_dict(
            source["adjudication_reference"]
        ),
        "trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
        "source_selection_policy": (
            "COMPLETE_E2C3_BATCH_NO_SILENT_SUBSETTING"
        ),
        "assembly_contract_snapshot": dict(contract_snapshot),
        "records": records,
    }
    _validate_schema(packet, "body_evidence_packet.schema.json")
    return packet


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        proposal,
        "body_evidence_assembly_proposal.schema.json",
    )
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["claim_id"] != packet["claim_id"]
    ):
        raise BodyEvidenceAssemblyError(
            "Body-evidence proposal identity differs from packet"
        )
    target_fields = contract["required_synthesis_target_fields"]
    if set(proposal["synthesis_target"]) != set(target_fields):
        raise BodyEvidenceAssemblyError(
            "Synthesis target fields must match the contract"
        )
    span_sets = _span_sets(packet)
    for field in proposal["synthesis_target"].values():
        refs = field["evidence_refs"]
        if field["source"] != "RESEARCHER_DEFINED" and not refs:
            raise BodyEvidenceAssemblyError(
                "Non-researcher-defined synthesis targets require evidence"
            )
        _validate_cross_record_refs(refs, span_sets)
    records = proposal["records"]
    expected_pmids = [item["pmid"] for item in packet["records"]]
    if [item["pmid"] for item in records] != expected_pmids:
        raise BodyEvidenceAssemblyError(
            "Body-evidence proposal must preserve the exact PMID set"
        )
    packet_by_pmid = {item["pmid"]: item for item in packet["records"]}
    measure_contracts = {
        item["measure"]: item for item in contract["effect_measures"]
    }
    applicability_dimensions = contract["applicability_dimensions"]
    for record in records:
        source = packet_by_pmid[record["pmid"]]
        if record["pmcid"] != source["pmcid"]:
            raise BodyEvidenceAssemblyError(
                "Body-evidence record identity differs from packet"
            )
        if record["status"] == "BLOCKED":
            _validate_blocked_record(record)
            continue
        if record["blocking_reason"] is not None:
            raise BodyEvidenceAssemblyError(
                "Complete body-evidence records cannot have a block reason"
            )
        measure = record["effect_measure"]
        if measure not in measure_contracts:
            raise BodyEvidenceAssemblyError(
                "Body-evidence record uses an unknown effect measure"
            )
        _validate_effect_numbers(
            record,
            scale=measure_contracts[measure]["scale"],
            null_value=measure_contracts[measure]["null_value"],
        )
        if (
            record["adjustment_status"] == "ADJUSTED"
            and not record["adjusted_covariates"]
        ):
            raise BodyEvidenceAssemblyError(
                "Adjusted effect estimates require named covariates"
            )
        if (
            record["adjustment_status"] != "ADJUSTED"
            and record["adjusted_covariates"]
        ):
            raise BodyEvidenceAssemblyError(
                "Only adjusted effects may list adjusted covariates"
            )
        own_spans = span_sets[record["pmid"]]
        if not record["evidence_span_ids"] or any(
            span_id not in own_spans for span_id in record["evidence_span_ids"]
        ):
            raise BodyEvidenceAssemblyError(
                "Effect extraction must cite confirmed study spans"
            )
        source_spans = {
            item["span_id"]: item
            for item in source["confirmed_dossier_record"][
                "evidence_spans"
            ]
        }
        if any(
            source_spans[span_id]["source_type"]
            != "FULL_TEXT_SECTION"
            for span_id in record["evidence_span_ids"]
        ):
            raise BodyEvidenceAssemblyError(
                "Effect extraction must cite full-text spans"
            )
        applicability = record["applicability"]
        if [item["dimension"] for item in applicability] != (
            applicability_dimensions
        ):
            raise BodyEvidenceAssemblyError(
                "Applicability dimensions must match the contract in order"
            )
        for item in applicability:
            if any(
                span_id not in own_spans
                for span_id in item["evidence_span_ids"]
            ):
                raise BodyEvidenceAssemblyError(
                    "Applicability mapping cites an unknown span"
                )
            if any(
                source_spans[span_id]["source_type"]
                != "FULL_TEXT_SECTION"
                for span_id in item["evidence_span_ids"]
            ):
                raise BodyEvidenceAssemblyError(
                    "Applicability mapping must cite full-text spans"
                )
            if (
                item["judgement"] != "UNKNOWN"
                and not item["evidence_span_ids"]
            ):
                raise BodyEvidenceAssemblyError(
                    "Resolved applicability judgements require evidence"
                )
        eligibility = record["quantitative_synthesis_eligibility"]
        has_interval = record["lower_ci"] is not None
        if (
            eligibility == "ELIGIBLE"
            and (not has_interval or measure == "OTHER")
        ):
            raise BodyEvidenceAssemblyError(
                "Quantitative eligibility requires a supported estimate "
                "and complete interval"
            )
        if (
            eligibility == "ELIGIBLE"
            and record["quantitative_exclusion_reason"] is not None
        ):
            raise BodyEvidenceAssemblyError(
                "Eligible effects cannot have a quantitative exclusion reason"
            )
        if (
            eligibility != "ELIGIBLE"
            and record["quantitative_exclusion_reason"] is None
        ):
            raise BodyEvidenceAssemblyError(
                "Non-eligible effects require an exclusion reason"
            )
    _validate_synthesis_plan(
        proposal["synthesis_plan"],
        records=records,
        contract=contract,
    )


def _validate_blocked_record(record: Mapping[str, Any]) -> None:
    if not record["blocking_reason"]:
        raise BodyEvidenceAssemblyError(
            "Blocked body-evidence records require a reason"
        )
    null_fields = (
        "effect_measure",
        "estimate",
        "lower_ci",
        "upper_ci",
        "ci_level",
        "sample_size",
        "event_count",
        "adjustment_status",
        "effect_direction",
    )
    if any(record[field] is not None for field in null_fields):
        raise BodyEvidenceAssemblyError(
            "Blocked body-evidence records cannot claim extracted values"
        )
    if (
        record["adjusted_covariates"]
        or record["evidence_span_ids"]
        or record["applicability"]
        or record["quantitative_synthesis_eligibility"]
        != "UNRESOLVED"
        or record["quantitative_exclusion_reason"] is None
        or record["narrative_inclusion"] != "EXCLUDE"
    ):
        raise BodyEvidenceAssemblyError(
            "Blocked body-evidence record fields are inconsistent"
        )


def _validate_effect_numbers(
    record: Mapping[str, Any],
    *,
    scale: str,
    null_value: int | None,
) -> None:
    numeric_fields = (
        "estimate",
        "lower_ci",
        "upper_ci",
        "ci_level",
    )
    for field in numeric_fields:
        value = record[field]
        if value is not None and not math.isfinite(float(value)):
            raise BodyEvidenceAssemblyError(
                f"Effect field {field} must be finite"
            )
    estimate = record["estimate"]
    if estimate is None:
        raise BodyEvidenceAssemblyError(
            "Complete body-evidence records require an estimate"
        )
    interval = (
        record["lower_ci"],
        record["upper_ci"],
        record["ci_level"],
    )
    if any(value is None for value in interval) and not all(
        value is None for value in interval
    ):
        raise BodyEvidenceAssemblyError(
            "Confidence interval fields must be all present or all absent"
        )
    if interval[0] is not None and not (
        interval[0] <= estimate <= interval[1]
    ):
        raise BodyEvidenceAssemblyError(
            "Effect estimate must fall within its confidence interval"
        )
    if scale == "RATIO" and (
        estimate <= 0
        or (interval[0] is not None and interval[0] <= 0)
    ):
        raise BodyEvidenceAssemblyError(
            "Ratio effect estimates and intervals must be positive"
        )
    if scale == "CORRELATION" and (
        not -1 <= estimate <= 1
        or (
            interval[0] is not None
            and not (-1 <= interval[0] <= interval[1] <= 1)
        )
    ):
        raise BodyEvidenceAssemblyError(
            "Correlation estimates and intervals must be within [-1, 1]"
        )
    _validate_effect_direction(
        record,
        null_value=null_value,
    )
    if (
        record["event_count"] is not None
        and record["sample_size"] is not None
        and record["event_count"] > record["sample_size"]
    ):
        raise BodyEvidenceAssemblyError(
            "Event count cannot exceed sample size"
        )


def _validate_effect_direction(
    record: Mapping[str, Any],
    *,
    null_value: int | None,
) -> None:
    direction = record["effect_direction"]
    estimate = record["estimate"]
    if null_value is None:
        if direction != "NOT_INTERPRETABLE":
            raise BodyEvidenceAssemblyError(
                "Effects without a defined null must be NOT_INTERPRETABLE"
            )
        return
    if estimate == null_value:
        allowed = {"NULL_OR_NO_CLEAR_DIRECTION"}
    elif estimate > null_value:
        allowed = {"HIGHER_EXPOSURE_HIGHER_OUTCOME"}
    else:
        allowed = {"HIGHER_EXPOSURE_LOWER_OUTCOME"}
    lower_ci = record["lower_ci"]
    upper_ci = record["upper_ci"]
    if (
        lower_ci is not None
        and lower_ci <= null_value <= upper_ci
    ):
        allowed.add("NULL_OR_NO_CLEAR_DIRECTION")
    if direction not in allowed:
        raise BodyEvidenceAssemblyError(
            "Effect direction is inconsistent with the estimate and null"
        )


def _validate_synthesis_plan(
    plan: Mapping[str, Any],
    *,
    records: list[Mapping[str, Any]],
    contract: Mapping[str, Any],
) -> None:
    if plan["mode"] not in contract["synthesis_modes"]:
        raise BodyEvidenceAssemblyError(
            "Synthesis mode is not supported by the contract"
        )
    source_order = [item["pmid"] for item in records]
    included = plan["included_pmids"]
    if included != [pmid for pmid in source_order if pmid in set(included)]:
        raise BodyEvidenceAssemblyError(
            "Synthesis plan PMIDs must be unique and in source order"
        )
    by_pmid = {item["pmid"]: item for item in records}
    mode = plan["mode"]
    if mode == "META_ANALYSIS_CANDIDATE":
        measure = plan["planned_effect_measure"]
        eligible = [
            item["pmid"]
            for item in records
            if (
                item["status"] == "COMPLETE"
                and item["quantitative_synthesis_eligibility"] == "ELIGIBLE"
            )
        ]
        incompatible = [
            item["pmid"]
            for item in records
            if (
                item["status"] == "COMPLETE"
                and item["quantitative_synthesis_eligibility"] == "ELIGIBLE"
                and item["effect_measure"] != measure
            )
        ]
        if (
            len(included) < 2
            or included != eligible
            or incompatible
            or measure is None
            or plan["heterogeneity_plan"] is None
        ):
            raise BodyEvidenceAssemblyError(
                "Meta-analysis candidate requires at least two exact, "
                "compatible, interval-bearing effects"
            )
    elif mode == "STRUCTURED_TABULATION":
        expected = [
            item["pmid"]
            for item in records
            if (
                item["status"] == "COMPLETE"
                and item["narrative_inclusion"] == "INCLUDE"
            )
        ]
        if (
            not included
            or included != expected
            or plan["planned_effect_measure"] is not None
            or plan["heterogeneity_plan"] is not None
        ):
            raise BodyEvidenceAssemblyError(
                "Structured tabulation must include the exact narrative "
                "study set without claiming a pooled effect"
            )
    else:
        if (
            included
            or plan["planned_effect_measure"] is not None
            or plan["heterogeneity_plan"] is not None
        ):
            raise BodyEvidenceAssemblyError(
                "NO_SYNTHESIS cannot claim included or pooled effects"
            )
    if any(pmid not in by_pmid for pmid in included):
        raise BodyEvidenceAssemblyError(
            "Synthesis plan cites an unknown PMID"
        )


def _validate_check(
    check: Mapping[str, Any],
    *,
    proposal: Mapping[str, Any],
    packet: Mapping[str, Any],
) -> None:
    _validate_schema(
        check,
        "body_evidence_assembly_check.schema.json",
    )
    complete = sum(
        item["status"] == "COMPLETE" for item in proposal["records"]
    )
    blocked = len(proposal["records"]) - complete
    if (
        check["workflow_id"] != packet["workflow_id"]
        or check["claim_id"] != packet["claim_id"]
        or [item["check_id"] for item in check["checks"]]
        != list(_CHECKS)
        or check["record_count"] != len(proposal["records"])
        or check["complete_record_count"] != complete
        or check["blocked_record_count"] != blocked
        or check["status"] != ("PASS" if blocked == 0 else "BLOCKED")
        or not check["can_proceed_to_scientific_review"]
    ):
        raise BodyEvidenceAssemblyError(
            "Body-evidence deterministic check is inconsistent"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    proposal: Mapping[str, Any],
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        review,
        "body_evidence_assembly_review.schema.json",
    )
    expected_pmids = [item["pmid"] for item in packet["records"]]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["claim_id"] != packet["claim_id"]
        or review["reviewed_pmids"] != expected_pmids
        or [item["dimension_id"] for item in review["dimension_reviews"]]
        != contract["review_dimensions"]
        or review["reviewer_id"] == proposal["assembler_id"]
    ):
        raise BodyEvidenceAssemblyError(
            "Body-evidence scientific review identity or coverage is invalid"
        )
    statuses = [item["status"] for item in review["dimension_reviews"]]
    if review["action"] == "AGREE":
        if any(status != "PASS" for status in statuses) or (
            review["replacement_proposal"] is not None
        ) or any(
            item["status"] == "BLOCKED" for item in proposal["records"]
        ):
            raise BodyEvidenceAssemblyError(
                "AGREE review requires a complete proposal, all dimensions "
                "PASS, and no replacement"
            )
    elif review["action"] == "REVISE":
        replacement = review["replacement_proposal"]
        if replacement is None or "BLOCK" in statuses:
            raise BodyEvidenceAssemblyError(
                "REVISE review requires a replacement and no BLOCK dimension"
            )
        _validate_proposal(
            replacement,
            packet=packet,
            contract=contract,
        )
        if any(
            item["status"] == "BLOCKED"
            for item in replacement["records"]
        ):
            raise BodyEvidenceAssemblyError(
                "REVISE review replacement must resolve blocked records"
            )
    elif (
        review["replacement_proposal"] is not None
        or "BLOCK" not in statuses
    ):
        raise BodyEvidenceAssemblyError(
            "BLOCK review requires a BLOCK dimension and no replacement"
        )


def _validate_researcher_decision(
    decision: Mapping[str, Any],
    *,
    review: Mapping[str, Any],
    proposal: Mapping[str, Any],
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        decision,
        "body_evidence_researcher_decision.schema.json",
    )
    expected_pmids = [item["pmid"] for item in packet["records"]]
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["claim_id"] != packet["claim_id"]
        or decision["reviewed_pmids"] != expected_pmids
    ):
        raise BodyEvidenceAssemblyError(
            "Researcher body-evidence review set is incomplete"
        )
    confirmations = (
        decision["confirmed_synthesis_target"],
        decision["confirmed_effect_extractions"],
        decision["confirmed_applicability_mapping"],
        decision["confirmed_synthesis_plan"],
    )
    if decision["action"] in {"APPROVE", "REVISE"} and not all(
        confirmations
    ):
        raise BodyEvidenceAssemblyError(
            "Researcher approval requires all four confirmations"
        )
    if decision["action"] == "APPROVE":
        candidate = (
            review["replacement_proposal"]
            if review["action"] == "REVISE"
            else proposal
        )
        if (
            review["action"] == "BLOCK"
            or decision["replacement_proposal"] is not None
            or any(
                item["status"] == "BLOCKED"
                for item in candidate["records"]
            )
        ):
            raise BodyEvidenceAssemblyError(
                "APPROVE cannot accept blocked records, bypass a blocked "
                "review, or replace the proposal"
            )
    elif decision["action"] == "REVISE":
        replacement = decision["replacement_proposal"]
        if replacement is None:
            raise BodyEvidenceAssemblyError(
                "REVISE requires a complete replacement proposal"
            )
        _validate_proposal(
            replacement,
            packet=packet,
            contract=contract,
        )
        if any(
            item["status"] == "BLOCKED"
            for item in replacement["records"]
        ):
            raise BodyEvidenceAssemblyError(
                "REVISE researcher replacement must resolve blocked records"
            )
    else:
        if decision["replacement_proposal"] is not None or any(confirmations):
            raise BodyEvidenceAssemblyError(
                "BLOCK cannot include a replacement or positive confirmations"
            )


def _chosen_proposal(
    *,
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> Mapping[str, Any]:
    if decision["action"] == "REVISE":
        return decision["replacement_proposal"]
    if review["action"] == "REVISE":
        return review["replacement_proposal"]
    return proposal


def _span_sets(packet: Mapping[str, Any]) -> dict[str, set[str]]:
    return {
        item["pmid"]: {
            span["span_id"]
            for span in item["confirmed_dossier_record"]["evidence_spans"]
        }
        for item in packet["records"]
    }


def _validate_cross_record_refs(
    refs: list[Mapping[str, Any]],
    span_sets: Mapping[str, set[str]],
) -> None:
    for ref in refs:
        if (
            ref["pmid"] not in span_sets
            or ref["span_id"] not in span_sets[ref["pmid"]]
        ):
            raise BodyEvidenceAssemblyError(
                "Synthesis target cites an unknown source span"
            )


def _validate_manifest_semantics(
    manifest: Mapping[str, Any],
) -> None:
    _validate_schema(
        manifest,
        "body_evidence_assembly_manifest.schema.json",
    )
    approved = manifest["status"] == "READY_FOR_SYNTHESIS"
    gate_fields = (
        "body_of_evidence_assembly_completed",
        "synthesis_target_confirmed",
        "structured_effect_extraction_completed",
        "applicability_mapping_completed",
        "synthesis_plan_confirmed",
        "can_proceed_to_body_of_evidence_synthesis",
    )
    if any(manifest[field] is not approved for field in gate_fields):
        raise BodyEvidenceAssemblyError(
            "Body-evidence terminal gates differ from status"
        )
    if (
        manifest["complete_record_count"]
        + manifest["blocked_record_count"]
        != manifest["record_count"]
        or manifest["risk_of_bias_assessed"] is not True
        or manifest["applicability_assessed"]
        or manifest["grade_certainty_assessed"]
        or manifest["body_of_evidence_synthesized"]
        or manifest["can_proceed_to_certainty_assessment"]
        or manifest["can_enter_claim_ledger"]
    ):
        raise BodyEvidenceAssemblyError(
            "Body-evidence terminal counts or downstream gates are invalid"
        )


def _validate_schema(payload: Any, schema_name: str) -> None:
    schema = _read_json_object(_locate_schema(schema_name))
    try:
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (SchemaError, ValidationError) as error:
        raise BodyEvidenceAssemblyError(
            f"Body-evidence payload failed {schema_name}: "
            f"{error.message}"
        ) from error


def _locate_schema(schema_name: str) -> Path:
    candidates = [Path.cwd() / "schemas" / schema_name]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "schemas" / schema_name
        for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "schemas" / schema_name
    if candidate.is_file():
        return candidate
    raise BodyEvidenceAssemblyError(
        f"Could not locate schema {schema_name}"
    )


def _workflow_id(
    task_id: str,
    source_workflow_id: str,
    source_result_id: str,
    source_sha256: str,
    contract_snapshot_sha256: str,
) -> str:
    payload = {
        "task_id": task_id,
        "source_workflow_id": source_workflow_id,
        "source_result_id": source_result_id,
        "source_sha256": source_sha256,
        "contract_snapshot_sha256": contract_snapshot_sha256,
    }
    return "body_" + hashlib.sha256(
        _canonical_json_bytes(payload)
    ).hexdigest()[:16]


def _result_id(workflow_id: str) -> str:
    if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
        raise BodyEvidenceAssemblyError(
            "Invalid body-evidence workflow identity"
        )
    return "body_result_" + hashlib.sha256(
        workflow_id.encode()
    ).hexdigest()[:16]


def _terminal_result(
    manifest: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": dict(state),
        "body_evidence_assembly_manifest": dict(manifest),
    }
