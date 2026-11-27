"""Audited E2i consumption of ANALYSIS_RESULT ledger records into report blocks."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.result_admission import (
    AnalysisResultAdmissionWorkflowStore,
)
from pca_research_agent.evidence.artifacts import (
    SENSITIVE_FIELD_NAMES,
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
from pca_research_agent.evidence.domain_appraisal import (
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
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.reporting.analysis_result_contracts import (
    AnalysisResultReportContractError,
    AnalysisResultReportContractRegistry,
    validate_analysis_result_report_contract_snapshot,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_RECORD_PATTERN = re.compile(r"^claim_record_[0-9a-f]{16}$")
_WORKFLOW_PATTERN = re.compile(r"^analysis_result_consumption_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(
    r"^analysis_result_consumption_result_[0-9a-f]{16}$"
)
_CHECKS = (
    "LATEST_LEDGER_SNAPSHOT_HASH_CHAIN_VERIFIED",
    "ACTIVE_ANALYSIS_RESULT_RECORD_BOUND",
    "UNIQUE_VERIFIED_E2H_ADMISSION_BOUND",
    "NORMALIZATION_PROFILE_RETAINED",
    "EXACT_SOURCE_STATEMENT_AND_SCOPE_RETAINED",
    "COHORT_ANALYSIS_UNIT_AND_ENDPOINT_RETAINED",
    "PRIMARY_RESULT_AND_ROLE_RETAINED",
    "ACTUAL_SAMPLE_AND_EVENT_COUNTS_RETAINED",
    "SECONDARY_RESULT_ROLES_RETAINED",
    "QC_AND_METHOD_PROVENANCE_RETAINED",
    "FIGURES_AND_SOURCE_DATA_RETAINED",
    "ALL_LIMITATIONS_AND_CLAIM_BOUNDARY_RETAINED",
    "REPORT_PLACEMENT_RECALCULATED",
    "REQUIRED_DISCLOSURES_PRESENT",
    "PROHIBITED_SECTIONS_RETAINED",
    "NO_CAUSAL_OR_CLINICAL_AUTHORIZATION",
    "WHOLE_AND_CURRENT_EVIDENCE_ONLY_REPORT_ASSEMBLY_REMAIN_CLOSED",
)
_CONFIRMATIONS = (
    "confirmed_exact_statement_scope_and_profile",
    "confirmed_cohort_analysis_unit_and_endpoint",
    "confirmed_primary_result_sample_and_event_counts",
    "confirmed_secondary_result_roles",
    "confirmed_qc_and_method_provenance",
    "confirmed_figures_and_source_data",
    "confirmed_limitations_and_claim_boundary",
    "confirmed_ledger_and_admission_provenance",
    "confirmed_report_placement",
    "confirmed_no_causal_clinical_or_whole_report_claim",
)


class AnalysisResultReportConsumptionError(RuntimeError):
    """Raised when E2i cannot advance safely."""


class AnalysisResultReportConsumptionStore:
    """Persist immutable E2i stages and terminal bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "analysis_result_report_packet": "analysis_result_report_packet.json",
        "analysis_result_report_block_proposal": (
            "analysis_result_report_block_proposal.json"
        ),
        "analysis_result_report_block_check": (
            "analysis_result_report_block_check.json"
        ),
        "analysis_result_report_block_review": (
            "analysis_result_report_block_review.json"
        ),
        "analysis_result_report_block_researcher_decision": (
            "analysis_result_report_block_researcher_decision.json"
        ),
    }
    _STAGE_SCHEMAS: ClassVar[dict[str, str]] = {
        name: f"{name}.schema.json" for name in _STAGE_FILENAMES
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
            raise AnalysisResultReportConsumptionError(
                f"Unsupported E2i stage: {artifact_type}"
            ) from error
        _validate_schema(payload, schema_name)
        content = _canonical_json_bytes(payload)
        _reject_credentials(content)
        target = self.workflow_directory(task_id, workflow_id) / filename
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
            raise AnalysisResultReportConsumptionError(
                f"Unsupported E2i stage: {artifact_type}"
            ) from error
        payload = _read_json_object(
            self.workflow_directory(task_id, workflow_id) / filename
        )
        _validate_schema(payload, schema_name)
        return payload

    def stage_path(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> Path:
        return (
            self.workflow_directory(task_id, workflow_id)
            / self._STAGE_FILENAMES[artifact_type]
        )

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "E2i Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError("E2i Artifact is empty")
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )

    def verify_reference(self, reference: EvidenceArtifactReference) -> Path:
        target = self.resolve(reference.relative_path)
        if not target.is_file():
            raise EvidenceArtifactIntegrityError("E2i Artifact is missing")
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError("E2i Artifact integrity failed")
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "E2i Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "E2i Artifact path escapes run root"
            )
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        consumption_id = str(manifest["consumption_id"])
        final_directory = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise AnalysisResultReportConsumptionError(
                "E2i index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = (
            final_directory / "analysis_result_report_consumption_manifest.json"
        )
        manifest_reference = EvidenceArtifactReference(
            artifact_type="analysis_result_report_consumption_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        index = _artifact_index(
            manifest=manifest,
            manifest_reference=manifest_reference,
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)
        if final_directory.exists():
            if not manifest_path.is_file() or manifest_path.read_bytes() != content:
                raise EvidenceArtifactIntegrityError(
                    "Existing E2i manifest differs from immutable content"
                )
            self.verify_manifest(manifest)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{consumption_id}.",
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
            self.verify_manifest(manifest, require_terminal_event=False)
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
        consumption_id: str,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(consumption_id):
            raise AnalysisResultReportConsumptionError(
                "Invalid E2i result identity"
            )
        path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
            / "analysis_result_report_consumption_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("consumption_id") != consumption_id
        ):
            raise EvidenceArtifactIntegrityError(
                "E2i manifest identity differs from path"
            )
        self.verify_manifest(manifest)
        return manifest

    def verify_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        require_terminal_event: bool = True,
    ) -> None:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        ledger_reference = _reference_from_dict(manifest["source_artifacts"][0])
        admission_reference = _reference_from_dict(
            manifest["source_artifacts"][1]
        )
        ledger = ClaimLedgerStore(self._root)
        if ledger.latest(task_id=task_id) is None:
            raise EvidenceArtifactIntegrityError(
                "E2i source ClaimLedger no longer has a valid chain"
            )
        snapshot = ledger.load_reference(ledger_reference)
        matches = [
            item
            for item in snapshot["entries"]
            if item["record_id"] == manifest["source_record_id"]
        ]
        if (
            len(matches) != 1
            or snapshot["ledger_id"] != manifest["ledger_id"]
            or snapshot["version"] != manifest["source_snapshot_version"]
        ):
            raise EvidenceArtifactIntegrityError(
                "E2i source record or snapshot identity is invalid"
            )
        expected_ledger_path = (
            Path(task_id)
            / "claim_ledger"
            / "versions"
            / str(snapshot["snapshot_id"])
            / "claim_ledger_snapshot.json"
        ).as_posix()
        if ledger_reference.relative_path != expected_ledger_path:
            raise EvidenceArtifactIntegrityError(
                "E2i snapshot is not the referenced ledger-chain member"
            )
        admission_store = AnalysisResultAdmissionWorkflowStore(self._root)
        admission_path = admission_store.verify_reference(admission_reference)
        admission = _read_json_object(admission_path)
        verified_admission = admission_store.load_manifest(
            task_id=task_id,
            workflow_id=str(admission["workflow_id"]),
            admission_id=str(admission["admission_id"]),
        )
        if (
            verified_admission != admission
            or admission["status"] != "ADMITTED"
            or admission["claim_record"] != matches[0]
        ):
            raise EvidenceArtifactIntegrityError(
                "E2i E2h admission provenance is invalid"
            )
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_packet",
        )
        contract = validate_analysis_result_report_contract_snapshot(
            packet["contract_snapshot"]
        )
        active = AnalysisResultReportContractRegistry().contract()
        source = {
            "ledger_snapshot": snapshot,
            "ledger_reference": ledger_reference,
            "record": matches[0],
            "admission_manifest": admission,
            "admission_reference": admission_reference,
        }
        expected_packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        )
        if (
            packet != expected_packet
            or active.payload != contract
            or active.sha256 != packet["contract_snapshot"]["contract_sha256"]
        ):
            raise EvidenceArtifactIntegrityError(
                "E2i packet or contract differs from its verified source"
            )
        _validate_packet(packet)
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_researcher_decision",
        )
        _validate_proposal(proposal, packet=packet)
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(
            review,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        _validate_researcher_decision(
            decision,
            packet=packet,
            proposal=proposal,
            review=review,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=decision,
        )
        approved = _is_approved(review=review, decision=decision)
        expected_status = (
            "READY_FOR_ANALYSIS_RESULT_REPORT_ASSEMBLY"
            if approved
            else "BLOCKED"
        )
        if (
            manifest["final_proposal"] != chosen
            or manifest["status"] != expected_status
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "E2i terminal decision differs from reviewed stages"
            )
        expected_stages = [
            _reference_to_dict(
                self.reference(
                    self.stage_path(
                        task_id=task_id,
                        workflow_id=workflow_id,
                        artifact_type=artifact_type,
                    ),
                    artifact_type=artifact_type,
                )
            )
            for artifact_type in self._STAGE_FILENAMES
        ]
        if manifest["stage_artifacts"] != expected_stages:
            raise EvidenceArtifactIntegrityError(
                "E2i stage Artifact list is incomplete or reordered"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "analysis_result_report_packet": (
                RunStage.ANALYSIS_RESULT_LEDGER_SNAPSHOT_VERIFIED
            ),
            "analysis_result_report_block_proposal": (
                RunStage.ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED
            ),
            "analysis_result_report_block_check": (
                RunStage.ANALYSIS_RESULT_REPORT_BLOCK_CHECKED
            ),
            "analysis_result_report_block_review": (
                RunStage.ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED
            ),
            "analysis_result_report_block_researcher_decision": (
                RunStage.RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED
            ),
        }
        for raw in expected_stages:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=stage_map[raw["artifact_type"]],
                expected_sha256=raw["sha256"],
            )
        decision_event = next(
            event
            for event in events.events(task_id=task_id, workflow_id=workflow_id)
            if event.stage
            is RunStage.RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED
            and event.outcome is RunEventOutcome.PASS
        )
        if manifest["researcher_decided_at_utc"] != decision_event.occurred_at_utc:
            raise EvidenceArtifactIntegrityError(
                "E2i decision timestamp differs from its event"
            )
        manifest_path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / str(manifest["consumption_id"])
            / "analysis_result_report_consumption_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="analysis_result_report_consumption_manifest",
        )
        index = _read_json_object(
            self.resolve(str(manifest["artifact_index_relative_path"]))
        )
        if index != _artifact_index(
            manifest=manifest,
            manifest_reference=manifest_reference,
        ):
            raise EvidenceArtifactIntegrityError(
                "E2i Artifact index is invalid"
            )
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
                expected_sha256=manifest_reference.sha256,
            )

    def workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise AnalysisResultReportConsumptionError(
                "Invalid E2i task or workflow identity"
            )
        directory = (
            self._root / task_id / "workflows" / workflow_id
        ).resolve()
        if not directory.is_relative_to(self._root):
            raise AnalysisResultReportConsumptionError(
                "E2i workflow path escapes run root"
            )
        return directory


class AnalysisResultReportConsumptionWorkflow:
    """Create one exact reviewed report block from one ANALYSIS_RESULT record."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: AnalysisResultReportContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = AnalysisResultReportConsumptionStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = contract_registry or AnalysisResultReportContractRegistry()
        self._ledger = ClaimLedgerStore(self._root)

    def prepare(
        self,
        *,
        task_id: str,
        record_id: str,
    ) -> dict[str, Any]:
        source = self._load_latest_source(task_id=task_id, record_id=record_id)
        contract = self._registry.contract()
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            record_id=record_id,
            ledger_sha256=source["ledger_reference"].sha256,
            contract_snapshot_sha256=str(snapshot["snapshot_sha256"]),
        )
        consumption_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
            / "analysis_result_report_consumption_manifest.json"
        )
        if final_path.is_file():
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                consumption_id=consumption_id,
            )
            return _terminal_result(
                manifest,
                self._events.state(
                    task_id=task_id,
                    workflow_id=workflow_id,
                ).to_dict(),
            )
        packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=snapshot,
        )
        _validate_packet(packet)
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_LEDGER_SNAPSHOT_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "ANALYSIS_RESULT_REPORT_BLOCK_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "analysis_result_report_packet": packet,
            "proposal_contract": {
                "report_block_must_equal_expected": True,
                "primary_or_secondary_role_change_allowed": False,
                "sample_or_event_count_change_allowed": False,
                "omission_allowed": False,
                "whole_report_generation_allowed": False,
                "current_evidence_only_assembly_allowed": False,
                "researcher_approval_required": True,
            },
        }

    def submit_proposal(
        self,
        *,
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, _ = self._load_packet_and_contract(task_id, workflow_id)
        _validate_proposal(proposal, packet=packet)
        proposal_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(check, packet=packet, proposal=proposal)
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_REPORT_BLOCK_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "ANALYSIS_RESULT_REPORT_BLOCK_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "analysis_result_report_block_check": check,
        }

    def finalize_review(
        self,
        *,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, contract = self._load_packet_and_contract(task_id, workflow_id)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "analysis_result_report_block_proposal",
            RunStage.ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "analysis_result_report_block_check",
            RunStage.ANALYSIS_RESULT_REPORT_BLOCK_CHECKED,
        )
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(
            scientific_review,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        review_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_reference.sha256,
        )
        return {
            "status": "RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "required_confirmations": list(_CONFIRMATIONS),
            },
        }

    def confirm_researcher_decision(
        self,
        *,
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        consumption_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
            / "analysis_result_report_consumption_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type=(
                    "analysis_result_report_block_researcher_decision"
                ),
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal E2i workflow already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                consumption_id=consumption_id,
            )
            return _terminal_result(
                manifest,
                self._events.state(
                    task_id=task_id,
                    workflow_id=workflow_id,
                ).to_dict(),
            )
        packet, contract = self._load_packet_and_contract(task_id, workflow_id)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "analysis_result_report_block_proposal",
            RunStage.ANALYSIS_RESULT_REPORT_BLOCK_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "analysis_result_report_block_review",
            RunStage.ANALYSIS_RESULT_REPORT_BLOCK_REVIEWED,
        )
        _validate_review(
            review,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        _validate_researcher_decision(
            researcher_decision,
            packet=packet,
            proposal=proposal,
            review=review,
        )
        decision_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_block_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_ANALYSIS_RESULT_REPORT_BLOCK_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=decision_reference.sha256,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=researcher_decision,
        )
        approved = _is_approved(review=review, decision=researcher_decision)
        manifest = _manifest_payload(
            packet=packet,
            proposal=chosen,
            decision=researcher_decision,
            status=(
                "READY_FOR_ANALYSIS_RESULT_REPORT_ASSEMBLY"
                if approved
                else "BLOCKED"
            ),
            researcher_decided_at_utc=decision_event.occurred_at_utc,
            event_log_relative_path=self._events.state(
                task_id=task_id,
                workflow_id=workflow_id,
            ).event_log_relative_path,
            store=self._store,
        )
        manifest_reference = self._store.persist_manifest(manifest)
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=manifest_reference.sha256,
        )
        self._store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            consumption_id=consumption_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_latest_source(
        self,
        *,
        task_id: str,
        record_id: str,
    ) -> dict[str, Any]:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or not _RECORD_PATTERN.fullmatch(record_id)
        ):
            raise AnalysisResultReportConsumptionError(
                "Invalid E2i source identity"
            )
        latest = self._ledger.latest(task_id=task_id)
        if latest is None:
            raise AnalysisResultReportConsumptionError(
                "Task has no verified ClaimLedger snapshot"
            )
        snapshot, reference = latest
        matches = [
            item for item in snapshot["entries"] if item["record_id"] == record_id
        ]
        if len(matches) != 1:
            raise AnalysisResultReportConsumptionError(
                "ClaimLedger ANALYSIS_RESULT record is missing or duplicated"
            )
        record = matches[0]
        if record["status"] != "ACTIVE":
            raise AnalysisResultReportConsumptionError(
                "Only an ACTIVE ClaimLedger record may be consumed"
            )
        if record["claim_record_type"] != "ANALYSIS_RESULT":
            raise AnalysisResultReportConsumptionError(
                "E2i accepts only ANALYSIS_RESULT records"
            )
        eligibility = record["report_eligibility"]
        if (
            eligibility["eligibility"] != "ANALYSIS_RESULT_WITH_LIMITATIONS"
            or not eligibility["sample_size_disclosure_required"]
            or not eligibility["effect_estimate_disclosure_required"]
            or not eligibility["limitations_disclosure_required"]
            or not eligibility["figure_source_data_disclosure_required"]
            or eligibility["abstract_conclusion_eligible"]
        ):
            raise AnalysisResultReportConsumptionError(
                "ANALYSIS_RESULT report eligibility is inconsistent"
            )
        return {
            "ledger_snapshot": snapshot,
            "ledger_reference": reference,
            "record": record,
            **self._find_source_admission(task_id=task_id, record=record),
        }

    def _find_source_admission(
        self,
        *,
        task_id: str,
        record: Mapping[str, Any],
    ) -> dict[str, Any]:
        store = AnalysisResultAdmissionWorkflowStore(self._root)
        workflows = self._root / task_id / "workflows"
        candidates: list[
            tuple[dict[str, Any], EvidenceArtifactReference]
        ] = []
        if workflows.exists():
            for path in sorted(
                workflows.glob(
                    "analysis_result_admission_*/final/"
                    "analysis_result_admission_result_*/"
                    "analysis_result_admission_manifest.json"
                )
            ):
                raw = _read_json_object(path)
                if (
                    raw.get("status") != "ADMITTED"
                    or raw.get("claim_record") != dict(record)
                ):
                    continue
                manifest = store.load_manifest(
                    task_id=task_id,
                    workflow_id=str(raw["workflow_id"]),
                    admission_id=str(raw["admission_id"]),
                )
                candidates.append(
                    (
                        manifest,
                        store.reference(
                            path,
                            artifact_type="analysis_result_admission_manifest",
                        ),
                    )
                )
        if len(candidates) != 1:
            raise AnalysisResultReportConsumptionError(
                "ANALYSIS_RESULT lacks one unique verified E2h admission"
            )
        manifest, reference = candidates[0]
        return {
            "admission_manifest": manifest,
            "admission_reference": reference,
        }

    def _load_packet_and_contract(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise AnalysisResultReportConsumptionError(
                "Invalid E2i workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_report_packet",
        )
        source = self._load_latest_source(
            task_id=task_id,
            record_id=str(packet["source_record"]["record_id"]),
        )
        contract = validate_analysis_result_report_contract_snapshot(
            packet["contract_snapshot"]
        )
        expected = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        )
        if packet != expected:
            raise EvidenceArtifactIntegrityError(
                "E2i packet differs from the latest verified ledger"
            )
        active = self._registry.contract()
        if (
            active.sha256 != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise AnalysisResultReportContractError(
                "Active E2i contract differs from workflow snapshot"
            )
        _validate_packet(packet)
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
        return payload


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    snapshot = source["ledger_snapshot"]
    record = source["record"]
    contract = validate_analysis_result_report_contract_snapshot(
        contract_snapshot
    )
    block = _expected_report_block(
        record=record,
        snapshot=snapshot,
        ledger_reference=source["ledger_reference"],
        admission_reference=source["admission_reference"],
        contract=contract,
    )
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "workflow_id": workflow_id,
        "ledger_id": snapshot["ledger_id"],
        "snapshot_version": snapshot["version"],
        "source_ledger_snapshot": _reference_to_dict(
            source["ledger_reference"]
        ),
        "source_admission_manifest": _reference_to_dict(
            source["admission_reference"]
        ),
        "source_record": json.loads(json.dumps(record)),
        "expected_report_block": block,
        "prohibited_sections": list(contract["prohibited_sections"]),
        "required_disclosures": list(contract["required_disclosures"]),
        "contract_snapshot": json.loads(json.dumps(contract_snapshot)),
        "trust_boundary": (
            "LATEST_VERIFIED_ANALYSIS_RESULT_LEDGER_RECORD_ONLY"
        ),
    }


def _expected_report_block(
    *,
    record: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    ledger_reference: EvidenceArtifactReference,
    admission_reference: EvidenceArtifactReference,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    if (
        record["claim_record_type"] != contract["allowed_record_type"]
        or ledger_reference.artifact_type != "claim_ledger_snapshot"
        or admission_reference.artifact_type
        != "analysis_result_admission_manifest"
        or record["primary_result"].get("result_role") != "PRIMARY"
        or any(
            item.get("result_role") not in {"SENSITIVITY", "DESCRIPTIVE"}
            for item in record["secondary_results"]
        )
        or not record["association_only"]
        or record["causal_conclusion_authorized"]
        or record["clinical_utility_authorized"]
        or record["clinical_recommendation_authorized"]
    ):
        raise AnalysisResultReportConsumptionError(
            "ANALYSIS_RESULT is not safe for deterministic report consumption"
        )
    eligibility = record["report_eligibility"]["eligibility"]
    try:
        placement = contract["placement_policy"][eligibility]
    except KeyError as error:
        raise AnalysisResultReportConsumptionError(
            "ANALYSIS_RESULT has no permitted report placement"
        ) from error
    return {
        "schema_version": "1.0.0",
        "block_id": _block_id(
            record_id=str(record["record_id"]),
            ledger_sha256=ledger_reference.sha256,
        ),
        "claim_record_id": record["record_id"],
        "claim_id": record["claim_id"],
        "block_kind": placement["block_kind"],
        "target_section": placement["target_section"],
        "claim_record_type": "ANALYSIS_RESULT",
        "normalization_profile": json.loads(
            json.dumps(record["normalization_profile"])
        ),
        "statement": record["statement"],
        "scope": json.loads(json.dumps(record["scope"])),
        "cohort": json.loads(json.dumps(record["cohort"])),
        "endpoint_or_outcome": json.loads(
            json.dumps(record["endpoint_or_outcome"])
        ),
        "primary_result": json.loads(json.dumps(record["primary_result"])),
        "secondary_results": json.loads(
            json.dumps(record["secondary_results"])
        ),
        "qc_summary": json.loads(json.dumps(record["qc_summary"])),
        "figures": json.loads(json.dumps(record["figures"])),
        "source_data": json.loads(json.dumps(record["source_data"])),
        "method_provenance": json.loads(
            json.dumps(record["method_provenance"])
        ),
        "limitations": list(record["limitations"]),
        "claim_boundary": record["claim_boundary"],
        "report_eligibility": json.loads(
            json.dumps(record["report_eligibility"])
        ),
        "disclosures": {
            "required": list(contract["required_disclosures"]),
            "actual_sample_size_disclosed": True,
            "effect_estimate_disclosed": True,
            "secondary_roles_disclosed": True,
            "qc_and_method_disclosed": True,
            "figures_and_source_data_disclosed": True,
            "limitations_and_boundary_disclosed": True,
            "association_only": True,
        },
        "prohibited_sections": list(contract["prohibited_sections"]),
        "provenance": {
            "ledger_id": snapshot["ledger_id"],
            "ledger_snapshot_id": snapshot["snapshot_id"],
            "ledger_snapshot_version": snapshot["version"],
            "ledger_snapshot": _reference_to_dict(ledger_reference),
            "source_admission_manifest": _reference_to_dict(
                admission_reference
            ),
            "source_analysis_id": record["source_analysis_id"],
            "source_analysis_workflow_id": record[
                "source_analysis_workflow_id"
            ],
            "source_analysis_workflow_version": record[
                "source_analysis_workflow_version"
            ],
            "source_artifacts": json.loads(
                json.dumps(record["source_artifacts"])
            ),
        },
        "source_statement_rewritten": False,
        "primary_result_changed": False,
        "secondary_result_promoted": False,
        "sample_or_event_counts_changed": False,
        "whole_report_generated": False,
        "current_evidence_only_report_assembly_authorized": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }


def _validate_packet(packet: Mapping[str, Any]) -> None:
    _validate_schema(packet, "analysis_result_report_packet.schema.json")
    contract = validate_analysis_result_report_contract_snapshot(
        packet["contract_snapshot"]
    )
    record = packet["source_record"]
    expected = _expected_report_block(
        record=record,
        snapshot={
            "ledger_id": packet["ledger_id"],
            "snapshot_id": packet["expected_report_block"]["provenance"][
                "ledger_snapshot_id"
            ],
            "version": packet["snapshot_version"],
        },
        ledger_reference=_reference_from_dict(
            packet["source_ledger_snapshot"]
        ),
        admission_reference=_reference_from_dict(
            packet["source_admission_manifest"]
        ),
        contract=contract,
    )
    if (
        record["task_id"] != packet["task_id"]
        or record["status"] != "ACTIVE"
        or packet["expected_report_block"] != expected
        or packet["prohibited_sections"] != contract["prohibited_sections"]
        or packet["required_disclosures"] != contract["required_disclosures"]
    ):
        raise AnalysisResultReportConsumptionError(
            "E2i packet policy mapping is invalid"
        )


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
) -> None:
    _validate_schema(
        proposal,
        "analysis_result_report_block_proposal.schema.json",
    )
    false_fields = (
        "source_statement_rewritten",
        "scope_broadened",
        "primary_result_changed",
        "secondary_result_promoted",
        "sample_or_event_counts_changed",
        "qc_or_method_omitted",
        "figure_or_source_data_omitted",
        "limitations_or_boundary_omitted",
        "causal_conclusion_claimed",
        "clinical_utility_claimed",
        "clinical_recommendation_claimed",
        "whole_report_claimed",
    )
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["record_id"] != packet["source_record"]["record_id"]
        or proposal["report_block"] != packet["expected_report_block"]
        or any(proposal[field] for field in false_fields)
    ):
        raise AnalysisResultReportConsumptionError(
            "E2i proposal rewrites, promotes, changes, or omits source content"
        )


def _check_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    checked_at_utc: str | None = None,
) -> dict[str, Any]:
    block = proposal["report_block"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "record_id": packet["source_record"]["record_id"],
        "block_id": block["block_id"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "checked_block_kind": block["block_kind"],
        "checked_target_section": block["target_section"],
        "checked_at_utc": checked_at_utc or datetime.now(UTC).isoformat(),
    }


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> None:
    _validate_schema(check, "analysis_result_report_block_check.schema.json")
    _validate_proposal(proposal, packet=packet)
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=str(check["checked_at_utc"]),
    )
    if check != expected:
        raise AnalysisResultReportConsumptionError(
            "E2i deterministic check differs from recalculation"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "analysis_result_report_block_review.schema.json")
    dimensions = review["dimension_reviews"]
    judgements = [item["judgement"] for item in dimensions]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["record_id"] != packet["source_record"]["record_id"]
        or review["reviewer_id"] == proposal["proposer_id"]
        or not review["independent_review"]
        or [item["dimension"] for item in dimensions]
        != contract["review_dimensions"]
        or len({item["dimension"] for item in dimensions}) != len(dimensions)
    ):
        raise AnalysisResultReportConsumptionError(
            "E2i review identity, dimensions, or independence is invalid"
        )
    action = review["action"]
    replacement = review["replacement_proposal"]
    if action == "AGREE":
        if any(item != "PASS" for item in judgements) or replacement is not None:
            raise AnalysisResultReportConsumptionError(
                "E2i AGREE review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if (
            "CONCERN" not in judgements
            or "BLOCK" in judgements
            or replacement is None
        ):
            raise AnalysisResultReportConsumptionError(
                "E2i REVISE review requires concern and a full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif "BLOCK" not in judgements or replacement is not None:
        raise AnalysisResultReportConsumptionError(
            "E2i BLOCK review requires a blocking dimension"
        )


def _validate_researcher_decision(
    decision: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
) -> None:
    _validate_schema(
        decision,
        "analysis_result_report_block_researcher_decision.schema.json",
    )
    action = decision["action"]
    statements = {
        "APPROVE": "I_CONFIRM_THIS_ANALYSIS_RESULT_REPORT_BLOCK",
        "REVISE": "I_REQUEST_ANALYSIS_RESULT_REPORT_BLOCK_REVISION",
        "BLOCK": "I_BLOCK_THIS_ANALYSIS_RESULT_REPORT_BLOCK",
    }
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["record_id"] != packet["source_record"]["record_id"]
        or decision["confirmation_statement"] != statements[action]
    ):
        raise AnalysisResultReportConsumptionError(
            "E2i researcher decision identity is invalid"
        )
    confirmations = [bool(decision[field]) for field in _CONFIRMATIONS]
    replacement = decision["replacement_proposal"]
    if action in {"APPROVE", "REVISE"}:
        if not all(confirmations):
            raise AnalysisResultReportConsumptionError(
                "E2i positive decision lacks every confirmation"
            )
    elif any(confirmations) or replacement is not None:
        raise AnalysisResultReportConsumptionError(
            "E2i BLOCK decision cannot confirm or replace a report block"
        )
    if action == "REVISE":
        if replacement is None:
            raise AnalysisResultReportConsumptionError(
                "E2i REVISE decision requires a full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise AnalysisResultReportConsumptionError(
            "E2i APPROVE or BLOCK cannot include a replacement"
        )
    if review["action"] == "REVISE" and action == "APPROVE":
        raise AnalysisResultReportConsumptionError(
            "Researcher must revise or block an E2i review requiring revision"
        )
    if review["action"] == "BLOCK" and action != "BLOCK":
        raise AnalysisResultReportConsumptionError(
            "A blocked E2i review cannot be overridden"
        )
    _validate_proposal(proposal, packet=packet)


def _chosen_proposal(
    *,
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> dict[str, Any]:
    if decision["action"] == "REVISE":
        return json.loads(json.dumps(decision["replacement_proposal"]))
    if review["action"] == "REVISE":
        return json.loads(json.dumps(review["replacement_proposal"]))
    return json.loads(json.dumps(proposal))


def _is_approved(
    *,
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> bool:
    return (
        decision["action"] in {"APPROVE", "REVISE"}
        and review["action"] != "BLOCK"
    )


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: AnalysisResultReportConsumptionStore,
) -> dict[str, Any]:
    approved = status == "READY_FOR_ANALYSIS_RESULT_REPORT_ASSEMBLY"
    stage_artifacts = [
        _reference_to_dict(
            store.reference(
                store.stage_path(
                    task_id=str(packet["task_id"]),
                    workflow_id=str(packet["workflow_id"]),
                    artifact_type=artifact_type,
                ),
                artifact_type=artifact_type,
            )
        )
        for artifact_type in store._STAGE_FILENAMES
    ]
    consumption_id = _result_id(str(packet["workflow_id"]))
    manifest = {
        "schema_version": "1.0.0",
        "capability_id": (
            "pca.reporting.claim_ledger_analysis_result_consumption"
        ),
        "capability_version": "0.1.0",
        "consumption_id": consumption_id,
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "ledger_id": packet["ledger_id"],
        "source_snapshot_version": packet["snapshot_version"],
        "source_record_id": packet["source_record"]["record_id"],
        "status": status,
        "final_proposal": json.loads(json.dumps(proposal)),
        "analysis_result_report_block": (
            json.loads(json.dumps(proposal["report_block"]))
            if approved
            else None
        ),
        "source_artifacts": [
            packet["source_ledger_snapshot"],
            packet["source_admission_manifest"],
        ],
        "stage_artifacts": stage_artifacts,
        "artifact_index_relative_path": (
            Path(str(packet["task_id"]))
            / "workflows"
            / str(packet["workflow_id"])
            / "final"
            / consumption_id
            / "artifact_index.json"
        ).as_posix(),
        "run_event_log_relative_path": event_log_relative_path,
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": researcher_decided_at_utc,
        "analysis_result_report_block_created": approved,
        "can_proceed_to_analysis_result_report_assembly": approved,
        "can_proceed_to_current_evidence_only_report_assembly": False,
        "whole_report_generated": False,
        "research_task_completed": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            "This Artifact is one exact analysis-result block, not a complete report.",
            (
                "The current E2g evidence-only assembler cannot consume this block; "
                "combined report assembly requires a later contract."
            ),
            (
                "The result remains an association with exact sample size, endpoint, "
                "result roles, QC, provenance, and limitations."
            ),
            (
                "Causal conclusions, clinical utility, recommendations, abstract "
                "conclusions, and ResearchTask completion remain unauthorized."
            ),
        ],
    }
    _validate_manifest_semantics(manifest)
    return manifest


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    _validate_schema(
        manifest,
        "analysis_result_report_consumption_manifest.schema.json",
    )
    approved = manifest["status"] == "READY_FOR_ANALYSIS_RESULT_REPORT_ASSEMBLY"
    if (
        manifest["analysis_result_report_block_created"] is not approved
        or manifest["can_proceed_to_analysis_result_report_assembly"] is not approved
        or manifest["can_proceed_to_current_evidence_only_report_assembly"]
        or manifest["whole_report_generated"]
        or manifest["research_task_completed"]
        or manifest["abstract_conclusion_authorized"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise AnalysisResultReportConsumptionError(
            "E2i terminal gates are inconsistent"
        )
    if approved and (
        manifest["analysis_result_report_block"]
        != manifest["final_proposal"]["report_block"]
    ):
        raise AnalysisResultReportConsumptionError(
            "E2i terminal block differs from the approved proposal"
        )
    if not approved and manifest["analysis_result_report_block"] is not None:
        raise AnalysisResultReportConsumptionError(
            "Blocked E2i terminal cannot contain a report block"
        )


def _artifact_index(
    *,
    manifest: Mapping[str, Any],
    manifest_reference: EvidenceArtifactReference,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": f"index_{manifest['consumption_id']}",
        "task_id": manifest["task_id"],
        "manifest_id": manifest["consumption_id"],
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


def _workflow_id(
    *,
    task_id: str,
    record_id: str,
    ledger_sha256: str,
    contract_snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "task_id": task_id,
                "record_id": record_id,
                "ledger_sha256": ledger_sha256,
                "contract_snapshot_sha256": contract_snapshot_sha256,
            }
        )
    ).hexdigest()[:16]
    return f"analysis_result_consumption_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(workflow_id.encode()).hexdigest()[:16]
    return f"analysis_result_consumption_result_{digest}"


def _block_id(*, record_id: str, ledger_sha256: str) -> str:
    digest = hashlib.sha256(
        f"{record_id}:{ledger_sha256}".encode()
    ).hexdigest()[:16]
    return f"analysis_result_block_{digest}"


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": dict(run_state),
        "analysis_result_report_consumption_manifest": dict(manifest),
    }


def _validate_schema(
    payload: Mapping[str, Any],
    schema_name: str,
) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (project_root / "schemas" / schema_name).read_text(
                encoding="utf-8"
            )
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise AnalysisResultReportConsumptionError(
            f"E2i payload failed {schema_name}"
        ) from error


__all__ = [
    "AnalysisResultReportConsumptionError",
    "AnalysisResultReportConsumptionStore",
    "AnalysisResultReportConsumptionWorkflow",
]
