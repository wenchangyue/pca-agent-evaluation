"""Audited admission of approved Analysis results into ClaimLedger."""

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

from pca_research_agent.analysis.result_admission_contracts import (
    AnalysisResultAdmissionContractError,
    AnalysisResultAdmissionContractRegistry,
    validate_analysis_result_admission_contract_snapshot,
)
from pca_research_agent.analysis.result_bundle import (
    AnalysisResultBundleError,
    load_verified_analysis_result_bundle,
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
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_WORKFLOW_PATTERN = re.compile(r"^analysis_result_admission_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(
    r"^analysis_result_admission_result_[0-9a-f]{16}$"
)
_CHECKS = (
    "APPROVED_ANALYSIS_TERMINAL_BUNDLE_VERIFIED",
    "REGISTERED_NORMALIZATION_PROFILE_BOUND",
    "EXACT_APPROVED_INTERPRETATION_RETAINED",
    "COHORT_AND_ANALYSIS_UNIT_RETAINED",
    "ENDPOINT_OR_OUTCOME_RETAINED",
    "PRIMARY_ESTIMATE_SAMPLE_AND_EVENT_COUNTS_RETAINED",
    "SECONDARY_RESULTS_NOT_PROMOTED",
    "DETERMINISTIC_QC_AND_METHOD_PROVENANCE_RETAINED",
    "FIGURES_AND_SOURCE_DATA_RETAINED",
    "ALL_REVIEWED_LIMITATIONS_AND_BOUNDARY_RETAINED",
    "REPORT_ELIGIBILITY_RECALCULATED",
    "NO_CAUSAL_CLINICAL_OR_AUTOMATIC_APPROVAL",
)
_CONFIRMATIONS = (
    "confirmed_statement",
    "confirmed_scope_and_analysis_unit",
    "confirmed_endpoint_or_outcome",
    "confirmed_primary_and_secondary_roles",
    "confirmed_sample_and_event_counts",
    "confirmed_qc_and_provenance",
    "confirmed_figures_and_source_data",
    "confirmed_limitations_and_boundary",
    "confirmed_report_eligibility",
    "confirmed_no_causal_or_clinical_claim",
)


class AnalysisResultAdmissionError(RuntimeError):
    """Raised when E2h cannot advance safely."""


class AnalysisResultAdmissionWorkflowStore:
    """Persist immutable E2h stages and terminal bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "analysis_result_admission_packet": "analysis_result_admission_packet.json",
        "analysis_result_claim_proposal": "analysis_result_claim_proposal.json",
        "analysis_result_admission_check": "analysis_result_admission_check.json",
        "analysis_result_admission_review": "analysis_result_admission_review.json",
        "analysis_result_admission_researcher_decision": (
            "analysis_result_admission_researcher_decision.json"
        ),
    }
    _STAGE_SCHEMAS: ClassVar[dict[str, str]] = {
        name: f"{name}.schema.json" for name in _STAGE_FILENAMES
    }

    def __init__(self, root: Path) -> None:
        self._root = root.expanduser().resolve()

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
            raise AnalysisResultAdmissionError(
                f"Unsupported analysis-result admission stage: {artifact_type}"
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
            raise AnalysisResultAdmissionError(
                f"Unsupported analysis-result admission stage: {artifact_type}"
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
                "Analysis-result admission Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Analysis-result admission Artifact is empty"
            )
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
            raise EvidenceArtifactIntegrityError(
                "Analysis-result admission Artifact is missing"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "Analysis-result admission Artifact integrity failed"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Analysis-result admission Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Analysis-result admission Artifact path escapes run root"
            )
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        admission_id = str(manifest["admission_id"])
        final_directory = (
            self.workflow_directory(task_id, workflow_id) / "final" / admission_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise AnalysisResultAdmissionError(
                "Analysis-result admission index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = final_directory / "analysis_result_admission_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="analysis_result_admission_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        indexed = [*manifest["source_artifacts"], *manifest["stage_artifacts"]]
        if manifest["ledger_snapshot"] is not None:
            indexed.append(manifest["ledger_snapshot"])
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{admission_id}",
            "task_id": task_id,
            "manifest_id": admission_id,
            "created_at_utc": manifest["researcher_decided_at_utc"],
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": [*indexed, _reference_to_dict(manifest_reference)],
        }
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)
        if final_directory.exists():
            if not manifest_path.is_file() or manifest_path.read_bytes() != content:
                raise EvidenceArtifactIntegrityError(
                    "Existing analysis-result admission manifest differs"
                )
            self.verify_manifest(manifest, require_terminal_event=False)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(prefix=f".{admission_id}.", dir=final_directory.parent)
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
        admission_id: str,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(admission_id):
            raise AnalysisResultAdmissionError("Invalid E2h result identity")
        path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
            / "analysis_result_admission_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("admission_id") != admission_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Analysis-result admission manifest identity differs from path"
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
        source = load_verified_analysis_result_bundle(
            runs_root=self._root,
            task_id=task_id,
            analysis_id=str(manifest["source_analysis_id"]),
        )
        if manifest["source_artifacts"] != source["source_artifacts"]:
            raise EvidenceArtifactIntegrityError(
                "E2h terminal sources differ from the verified Analysis bundle"
            )
        for raw in manifest["stage_artifacts"]:
            self.verify_reference(_reference_from_dict(raw))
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
                "Analysis-result admission stages are incomplete or reordered"
            )
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_claim_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_researcher_decision",
        )
        contract = validate_analysis_result_admission_contract_snapshot(
            packet["contract_snapshot"]
        )
        expected_packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        )
        active_contract = AnalysisResultAdmissionContractRegistry().contract()
        if (
            packet != expected_packet
            or active_contract.payload != contract
            or active_contract.sha256
            != packet["contract_snapshot"]["contract_sha256"]
        ):
            raise EvidenceArtifactIntegrityError(
                "E2h packet or contract differs from the verified active source"
            )
        _validate_packet(packet, contract=contract)
        _validate_proposal(proposal, packet=packet)
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(review, packet=packet, proposal=proposal, contract=contract)
        _validate_researcher_decision(
            decision,
            packet=packet,
            proposal=proposal,
            review=review,
        )
        chosen = _chosen_proposal(proposal=proposal, review=review, decision=decision)
        admitted = _is_admitted(review=review, decision=decision)
        if (
            manifest["status"] != ("ADMITTED" if admitted else "BLOCKED")
            or manifest["final_proposal"] != chosen
            or manifest["claim_id"] != packet["claim_id"]
            or manifest["source_analysis_workflow_id"]
            != packet["source_analysis_workflow_id"]
            or manifest["source_analysis_workflow_version"]
            != packet["source_analysis_workflow_version"]
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Analysis-result terminal outcome differs from reviewed stages"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "analysis_result_admission_packet": RunStage.ANALYSIS_RESULT_SOURCE_VERIFIED,
            "analysis_result_claim_proposal": RunStage.ANALYSIS_RESULT_CLAIM_PROPOSED,
            "analysis_result_admission_check": RunStage.ANALYSIS_RESULT_ADMISSION_CHECKED,
            "analysis_result_admission_review": RunStage.ANALYSIS_RESULT_ADMISSION_REVIEWED,
            "analysis_result_admission_researcher_decision": (
                RunStage.RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED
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
            for event in events.events(task_id=task_id, workflow_id=workflow_id)
            if event.stage
            is RunStage.RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED
            and event.outcome is RunEventOutcome.PASS
        )
        if manifest["researcher_decided_at_utc"] != decision_event.occurred_at_utc:
            raise EvidenceArtifactIntegrityError(
                "Analysis-result decision timestamp differs from event"
            )
        if admitted:
            expected_record = _claim_record(
                packet=packet,
                proposal=chosen,
                decision=decision,
                admitted_at_utc=decision_event.occurred_at_utc,
            )
            if manifest["claim_record"] != expected_record:
                raise EvidenceArtifactIntegrityError(
                    "ANALYSIS_RESULT ClaimLedger record differs from reviewed content"
                )
            ledger_reference = _reference_from_dict(manifest["ledger_snapshot"])
            snapshot = ClaimLedgerStore(self._root).load_reference(ledger_reference)
            if [
                item
                for item in snapshot["entries"]
                if item["record_id"] == expected_record["record_id"]
            ] != [expected_record]:
                raise EvidenceArtifactIntegrityError(
                    "Referenced ClaimLedger lacks the exact ANALYSIS_RESULT record"
                )
        elif manifest["claim_record"] is not None or manifest["ledger_snapshot"] is not None:
            raise EvidenceArtifactIntegrityError(
                "Blocked analysis-result admission created ledger content"
            )
        manifest_path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / manifest["admission_id"]
            / "analysis_result_admission_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="analysis_result_admission_manifest",
        )
        index_path = self.resolve(str(manifest["artifact_index_relative_path"]))
        index = _read_json_object(index_path)
        indexed = [*manifest["source_artifacts"], *manifest["stage_artifacts"]]
        if manifest["ledger_snapshot"] is not None:
            indexed.append(manifest["ledger_snapshot"])
        expected_index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{manifest['admission_id']}",
            "task_id": task_id,
            "manifest_id": manifest["admission_id"],
            "created_at_utc": manifest["researcher_decided_at_utc"],
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": [*indexed, _reference_to_dict(manifest_reference)],
        }
        if index != expected_index:
            raise EvidenceArtifactIntegrityError(
                "Analysis-result admission Artifact index is invalid"
            )
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.APPROVED if admitted else RunStage.BLOCKED,
                expected_sha256=manifest_reference.sha256,
            )

    def workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise AnalysisResultAdmissionError("Invalid E2h workflow identity")
        resolved = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not resolved.is_relative_to(self._root):
            raise AnalysisResultAdmissionError("E2h workflow path escapes run root")
        return resolved


class AnalysisResultAdmissionWorkflow:
    """Admit one exact, approved Analysis result after explicit review."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: AnalysisResultAdmissionContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = AnalysisResultAdmissionWorkflowStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = contract_registry or AnalysisResultAdmissionContractRegistry()
        self._ledger = ClaimLedgerStore(self._root)

    def prepare(
        self,
        *,
        task_id: str,
        analysis_id: str,
    ) -> dict[str, Any]:
        source = load_verified_analysis_result_bundle(
            runs_root=self._root,
            task_id=task_id,
            analysis_id=analysis_id,
        )
        contract = self._registry.contract()
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            analysis_id=analysis_id,
            source_artifacts=source["source_artifacts"],
            snapshot_sha256=str(snapshot["snapshot_sha256"]),
        )
        admission_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
            / "analysis_result_admission_manifest.json"
        )
        if final_path.is_file():
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                admission_id=admission_id,
            )
            return _terminal_result(
                manifest,
                self._events.state(task_id=task_id, workflow_id=workflow_id).to_dict(),
            )
        packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=snapshot,
        )
        _validate_packet(packet, contract=contract.payload)
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_SOURCE_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "ANALYSIS_RESULT_CLAIM_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "analysis_result_admission_packet": packet,
            "proposal_contract": {
                "claim_record_type": "ANALYSIS_RESULT",
                "all_normalized_result_fields_must_equal_source": True,
                "secondary_result_promotion_allowed": False,
                "required_limitations": packet["normalized_result"]["limitations"],
                "causal_or_clinical_claim_allowed": False,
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
            artifact_type="analysis_result_claim_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_CLAIM_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(check, packet=packet, proposal=proposal)
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_ADMISSION_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "ANALYSIS_RESULT_ADMISSION_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "analysis_result_admission_check": check,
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
            "analysis_result_claim_proposal",
            RunStage.ANALYSIS_RESULT_CLAIM_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "analysis_result_admission_check",
            RunStage.ANALYSIS_RESULT_ADMISSION_CHECKED,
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
            artifact_type="analysis_result_admission_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.ANALYSIS_RESULT_ADMISSION_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_reference.sha256,
        )
        return {
            "status": "RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECISION_REQUIRED",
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
        admission_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
            / "analysis_result_admission_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="analysis_result_admission_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal E2h admission already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                admission_id=admission_id,
            )
            return _terminal_result(
                manifest,
                self._events.state(task_id=task_id, workflow_id=workflow_id).to_dict(),
            )
        packet, contract = self._load_packet_and_contract(task_id, workflow_id)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "analysis_result_claim_proposal",
            RunStage.ANALYSIS_RESULT_CLAIM_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "analysis_result_admission_review",
            RunStage.ANALYSIS_RESULT_ADMISSION_REVIEWED,
        )
        _validate_review(review, packet=packet, proposal=proposal, contract=contract)
        _validate_researcher_decision(
            researcher_decision,
            packet=packet,
            proposal=proposal,
            review=review,
        )
        decision_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_ANALYSIS_RESULT_ADMISSION_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=decision_reference.sha256,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=researcher_decision,
        )
        admitted = _is_admitted(review=review, decision=researcher_decision)
        claim_record = None
        ledger_reference = None
        if admitted:
            claim_record = _claim_record(
                packet=packet,
                proposal=chosen,
                decision=researcher_decision,
                admitted_at_utc=decision_event.occurred_at_utc,
            )
            _, ledger_reference = self._ledger.append(
                task_id=task_id,
                entry=claim_record,
            )
        manifest = _manifest_payload(
            packet=packet,
            proposal=chosen,
            decision=researcher_decision,
            status="ADMITTED" if admitted else "BLOCKED",
            claim_record=claim_record,
            ledger_reference=ledger_reference,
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
            stage=RunStage.APPROVED if admitted else RunStage.BLOCKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=manifest_reference.sha256,
        )
        self._store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            admission_id=admission_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_packet_and_contract(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise AnalysisResultAdmissionError("Invalid E2h workflow identity")
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="analysis_result_admission_packet",
        )
        source = load_verified_analysis_result_bundle(
            runs_root=self._root,
            task_id=task_id,
            analysis_id=str(packet["source_analysis_id"]),
        )
        contract = validate_analysis_result_admission_contract_snapshot(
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
                "E2h packet differs from the current verified source"
            )
        active = self._registry.contract()
        if (
            active.sha256 != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise AnalysisResultAdmissionError(
                "Active E2h contract differs from workflow snapshot"
            )
        _validate_packet(packet, contract=contract)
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
    stage = source["stage"]
    contract = validate_analysis_result_admission_contract_snapshot(contract_snapshot)
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "workflow_id": workflow_id,
        "claim_id": _claim_id(task_id=task_id, analysis_id=str(stage["analysis_id"])),
        "source_analysis_id": stage["analysis_id"],
        "source_analysis_workflow_id": stage["workflow_id"],
        "source_analysis_workflow_version": stage["workflow_version"],
        "source_artifacts": json.loads(json.dumps(source["source_artifacts"])),
        "normalized_result": json.loads(json.dumps(source["normalized_result"])),
        "expected_report_eligibility": json.loads(
            json.dumps(contract["report_policy"])
        ),
        "contract_snapshot": json.loads(json.dumps(contract_snapshot)),
        "trust_boundary": "VERIFIED_APPROVED_ANALYSIS_ARTIFACTS_ONLY",
    }


def _validate_packet(
    packet: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(packet, "analysis_result_admission_packet.schema.json")
    normalized = packet["normalized_result"]
    profile = normalized.get("normalization_profile")
    expected_profiles = [
        {
            "profile_id": item["profile_id"],
            "profile_version": item["profile_version"],
            "analysis_kind": item["analysis_kind"],
        }
        for item in contract["supported_source_profiles"]
        if item["workflow_id"] == packet["source_analysis_workflow_id"]
        and item["workflow_version"] == packet["source_analysis_workflow_version"]
    ]
    if (
        expected_profiles != [profile]
        or packet["expected_report_eligibility"] != contract["report_policy"]
        or [item["artifact_type"] for item in packet["source_artifacts"]]
        != contract["required_source_bundle_artifacts"]
        or packet["claim_id"]
        != _claim_id(
            task_id=str(packet["task_id"]),
            analysis_id=str(packet["source_analysis_id"]),
        )
    ):
        raise AnalysisResultAdmissionError("E2h packet identity or policy is invalid")


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
) -> None:
    _validate_schema(proposal, "analysis_result_claim_proposal.schema.json")
    normalized = packet["normalized_result"]
    fields = (
        "normalization_profile",
        "statement",
        "scope",
        "cohort",
        "endpoint_or_outcome",
        "primary_result",
        "secondary_results",
        "qc_summary",
        "figures",
        "source_data",
        "method_provenance",
        "limitations",
        "claim_boundary",
    )
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["claim_id"] != packet["claim_id"]
        or proposal["claim_record_type"] != "ANALYSIS_RESULT"
        or any(proposal[field] != normalized[field] for field in fields)
        or proposal["source_statement_rewritten"]
        or proposal["primary_result_changed"]
        or proposal["secondary_result_promoted"]
        or not proposal["required_limitations_acknowledged"]
        or proposal["report_eligibility"] != packet["expected_report_eligibility"]
        or not proposal["association_only"]
        or proposal["causal_conclusion_claimed"]
        or proposal["clinical_utility_claimed"]
        or proposal["clinical_recommendation_claimed"]
    ):
        raise AnalysisResultAdmissionError(
            "Analysis-result proposal differs from deterministic normalization"
        )


def _check_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    checked_at_utc: str | None = None,
) -> dict[str, Any]:
    normalized = packet["normalized_result"]
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "source_artifact_hashes": [
            item["sha256"] for item in packet["source_artifacts"]
        ],
        "normalized_result_sha256": _sha256(
            _canonical_json_bytes(normalized)
        ),
        "checked_primary_result_id": proposal["primary_result"]["result_id"],
        "checked_secondary_result_roles": [
            item["result_role"] for item in proposal["secondary_results"]
        ],
        "checked_n_total": proposal["cohort"]["n_total"],
        "checked_event_count": proposal["cohort"]["total_events"],
        "checked_report_eligibility": proposal["report_eligibility"],
        "checked_at_utc": checked_at_utc or datetime.now(UTC).isoformat(),
    }


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> None:
    _validate_schema(check, "analysis_result_admission_check.schema.json")
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=str(check["checked_at_utc"]),
    )
    if check != expected:
        raise AnalysisResultAdmissionError(
            "Analysis-result deterministic check differs from source"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "analysis_result_admission_review.schema.json")
    dimensions = review["dimension_reviews"]
    judgements = [item["judgement"] for item in dimensions]
    action = review["action"]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["claim_id"] != packet["claim_id"]
        or review["reviewer_id"] == proposal["proposer_id"]
        or [item["dimension"] for item in dimensions]
        != contract["review_dimensions"]
        or len({item["dimension"] for item in dimensions}) != len(dimensions)
    ):
        raise AnalysisResultAdmissionError(
            "Analysis-result review identity or independence is invalid"
        )
    replacement = review["replacement_proposal"]
    if action == "AGREE":
        if any(item != "PASS" for item in judgements) or replacement is not None:
            raise AnalysisResultAdmissionError("AGREE review must contain only PASS")
    elif action == "REVISE":
        if (
            not any(item == "CONCERN" for item in judgements)
            or any(item == "BLOCK" for item in judgements)
            or replacement is None
        ):
            raise AnalysisResultAdmissionError(
                "REVISE review requires a concern and replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif not any(item == "BLOCK" for item in judgements) or replacement is not None:
        raise AnalysisResultAdmissionError(
            "BLOCK review requires a blocking judgement and no replacement"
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
        "analysis_result_admission_researcher_decision.schema.json",
    )
    action = decision["action"]
    expected_statement = {
        "APPROVE": "I_CONFIRM_THIS_ANALYSIS_RESULT_ADMISSION",
        "REVISE": "I_REQUEST_ANALYSIS_RESULT_REVISION",
        "BLOCK": "I_BLOCK_THIS_ANALYSIS_RESULT_ADMISSION",
    }[action]
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["claim_id"] != packet["claim_id"]
        or decision["confirmation_statement"] != expected_statement
    ):
        raise AnalysisResultAdmissionError("Researcher decision identity is invalid")
    if action in {"APPROVE", "REVISE"} and not all(
        decision[field] for field in _CONFIRMATIONS
    ):
        raise AnalysisResultAdmissionError(
            "Admission requires every explicit researcher confirmation"
        )
    replacement = decision["replacement_proposal"]
    if action == "REVISE":
        if replacement is None:
            raise AnalysisResultAdmissionError(
                "Researcher REVISE requires a replacement proposal"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise AnalysisResultAdmissionError(
            "APPROVE or BLOCK cannot include a replacement proposal"
        )
    if review["action"] == "REVISE" and action == "APPROVE":
        raise AnalysisResultAdmissionError(
            "Researcher must revise or block a review requiring revision"
        )
    if review["action"] == "BLOCK" and action != "BLOCK":
        raise AnalysisResultAdmissionError(
            "A blocked review must return to the source analysis"
        )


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


def _is_admitted(
    *,
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> bool:
    return (
        decision["action"] in {"APPROVE", "REVISE"}
        and review["action"] != "BLOCK"
    )


def _claim_record(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    admitted_at_utc: str,
) -> dict[str, Any]:
    fields = (
        "normalization_profile",
        "statement",
        "scope",
        "cohort",
        "endpoint_or_outcome",
        "primary_result",
        "secondary_results",
        "qc_summary",
        "figures",
        "source_data",
        "method_provenance",
        "limitations",
        "claim_boundary",
        "report_eligibility",
    )
    record = {
        "schema_version": "1.0.0",
        "record_id": _record_id(workflow_id=str(packet["workflow_id"]), proposal=proposal),
        "revision": 1,
        "status": "ACTIVE",
        "task_id": packet["task_id"],
        "claim_id": packet["claim_id"],
        "claim_record_type": "ANALYSIS_RESULT",
        **{field: json.loads(json.dumps(proposal[field])) for field in fields},
        "source_analysis_id": packet["source_analysis_id"],
        "source_analysis_workflow_id": packet["source_analysis_workflow_id"],
        "source_analysis_workflow_version": packet[
            "source_analysis_workflow_version"
        ],
        "source_artifacts": json.loads(json.dumps(packet["source_artifacts"])),
        "researcher_id": decision["researcher_id"],
        "admitted_at_utc": admitted_at_utc,
        "association_only": True,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    return record


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    claim_record: Mapping[str, Any] | None,
    ledger_reference: EvidenceArtifactReference | None,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: AnalysisResultAdmissionWorkflowStore,
) -> dict[str, Any]:
    admitted = status == "ADMITTED"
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
    admission_id = _result_id(str(packet["workflow_id"]))
    manifest = {
        "schema_version": "1.0.0",
        "capability_id": "pca.claim_ledger.analysis_result_admission",
        "capability_version": "0.1.0",
        "admission_id": admission_id,
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "claim_id": packet["claim_id"],
        "source_analysis_id": packet["source_analysis_id"],
        "source_analysis_workflow_id": packet["source_analysis_workflow_id"],
        "source_analysis_workflow_version": packet[
            "source_analysis_workflow_version"
        ],
        "status": status,
        "final_proposal": json.loads(json.dumps(proposal)),
        "claim_record": (
            json.loads(json.dumps(claim_record)) if claim_record is not None else None
        ),
        "ledger_snapshot": (
            _reference_to_dict(ledger_reference)
            if ledger_reference is not None
            else None
        ),
        "source_artifacts": json.loads(json.dumps(packet["source_artifacts"])),
        "stage_artifacts": stage_artifacts,
        "artifact_index_relative_path": (
            Path(str(packet["task_id"]))
            / "workflows"
            / str(packet["workflow_id"])
            / "final"
            / admission_id
            / "artifact_index.json"
        ).as_posix(),
        "run_event_log_relative_path": event_log_relative_path,
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": researcher_decided_at_utc,
        "claim_ledger_entry_created": admitted,
        "can_enter_claim_ledger": admitted,
        "can_proceed_to_analysis_result_report_generation": admitted,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            "This is one reviewed analysis association, not a causal conclusion.",
            "Every report must retain n, endpoint, effect estimate, QC, and limitations.",
            "Clinical utility and recommendations require separate future evidence gates.",
        ],
    }
    _validate_manifest_semantics(manifest)
    return manifest


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    _validate_schema(manifest, "analysis_result_admission_manifest.schema.json")
    admitted = manifest["status"] == "ADMITTED"
    if (
        manifest["claim_ledger_entry_created"] is not admitted
        or manifest["can_enter_claim_ledger"] is not admitted
        or manifest["can_proceed_to_analysis_result_report_generation"] is not admitted
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise AnalysisResultAdmissionError("E2h terminal scientific gates conflict")


def _workflow_id(
    *,
    task_id: str,
    analysis_id: str,
    source_artifacts: list[Mapping[str, Any]],
    snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "task_id": task_id,
                "analysis_id": analysis_id,
                "source_sha256": [item["sha256"] for item in source_artifacts],
                "contract_snapshot_sha256": snapshot_sha256,
            }
        )
    ).hexdigest()[:16]
    return f"analysis_result_admission_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(f"{workflow_id}:result".encode()).hexdigest()[:16]
    return f"analysis_result_admission_result_{digest}"


def _claim_id(*, task_id: str, analysis_id: str) -> str:
    digest = hashlib.sha256(f"{task_id}:{analysis_id}:claim".encode()).hexdigest()[:16]
    return f"claim_{digest}"


def _record_id(
    *,
    workflow_id: str,
    proposal: Mapping[str, Any],
) -> str:
    digest = hashlib.sha256(
        b"|".join([workflow_id.encode(), _canonical_json_bytes(proposal)])
    ).hexdigest()[:16]
    return f"claim_record_{digest}"


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": run_state,
        "analysis_result_admission_manifest": manifest,
    }


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (project_root / "schemas" / schema_name).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise AnalysisResultAdmissionError(
            f"Analysis-result admission payload failed {schema_name}"
        ) from error


__all__ = [
    "AnalysisResultAdmissionContractError",
    "AnalysisResultAdmissionError",
    "AnalysisResultAdmissionWorkflow",
    "AnalysisResultAdmissionWorkflowStore",
    "AnalysisResultBundleError",
]
