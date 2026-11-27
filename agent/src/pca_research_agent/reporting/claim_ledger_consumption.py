"""Audited E2f consumption of ClaimLedger evidence into report blocks."""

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

from pca_research_agent.evidence.artifacts import (
    SENSITIVE_FIELD_NAMES,
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.claim_admission import (
    ClaimAdmissionWorkflowStore,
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
from pca_research_agent.reporting.claim_ledger_contracts import (
    ClaimLedgerReportContractError,
    ClaimLedgerReportContractRegistry,
    validate_claim_ledger_report_contract_snapshot,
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
_WORKFLOW_PATTERN = re.compile(r"^report_consumption_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(
    r"^report_consumption_result_[0-9a-f]{16}$"
)
_CHECKS = (
    "LATEST_LEDGER_SNAPSHOT_HASH_CHAIN_VERIFIED",
    "ACTIVE_LEDGER_RECORD_BOUND",
    "RECORD_TYPE_AND_REPORT_ELIGIBILITY_SUPPORTED",
    "EXACT_SOURCE_STATEMENT_RETAINED",
    "EXACT_SOURCE_SCOPE_RETAINED",
    "EXACT_CERTAINTY_RETAINED",
    "EXACT_EVIDENCE_CITATIONS_RETAINED",
    "ALL_LIMITATIONS_RETAINED",
    "REPORT_PLACEMENT_RECALCULATED",
    "REQUIRED_DISCLOSURES_PRESENT",
    "PROHIBITED_SECTIONS_RETAINED",
    "NO_CAUSAL_OR_CLINICAL_AUTHORIZATION",
    "WHOLE_REPORT_GENERATION_REMAINS_CLOSED",
)


class ClaimLedgerReportConsumptionError(RuntimeError):
    """Raised when E2f cannot advance safely."""


class ClaimLedgerReportConsumptionStore:
    """Persist immutable E2f stages and terminal bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "claim_ledger_report_packet": "claim_ledger_report_packet.json",
        "report_evidence_block_proposal": (
            "report_evidence_block_proposal.json"
        ),
        "report_evidence_block_check": "report_evidence_block_check.json",
        "report_evidence_block_review": "report_evidence_block_review.json",
        "report_evidence_block_researcher_decision": (
            "report_evidence_block_researcher_decision.json"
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
            raise ClaimLedgerReportConsumptionError(
                f"Unsupported report-consumption stage: {artifact_type}"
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
            raise ClaimLedgerReportConsumptionError(
                f"Unsupported report-consumption stage: {artifact_type}"
            ) from error
        payload = _read_json_object(
            self._workflow_directory(task_id, workflow_id) / filename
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
            self._workflow_directory(task_id, workflow_id)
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
                "Report-consumption Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Report-consumption Artifact is empty"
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
                "Report-consumption Artifact is missing"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "Report-consumption Artifact integrity failed"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Report-consumption Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Report-consumption Artifact path escapes run root"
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
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise ClaimLedgerReportConsumptionError(
                "Report-consumption index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = (
            final_directory
            / "claim_ledger_report_consumption_manifest.json"
        )
        manifest_reference = EvidenceArtifactReference(
            artifact_type="claim_ledger_report_consumption_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{consumption_id}",
            "task_id": task_id,
            "manifest_id": consumption_id,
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
                    "Existing report-consumption manifest differs from "
                    "immutable content"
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
            self.verify_manifest(
                manifest,
                require_terminal_event=False,
            )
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
            raise ClaimLedgerReportConsumptionError(
                "Invalid report-consumption result identity"
            )
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
            / "claim_ledger_report_consumption_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("consumption_id") != consumption_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Report-consumption manifest identity differs from path"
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
        source_reference = _reference_from_dict(
            manifest["source_artifacts"][0]
        )
        admission_reference = _reference_from_dict(
            manifest["source_artifacts"][1]
        )
        ledger = ClaimLedgerStore(self._root)
        latest = ledger.latest(task_id=task_id)
        if latest is None:
            raise EvidenceArtifactIntegrityError(
                "Source ClaimLedger no longer has a valid chain"
            )
        source_snapshot = ledger.load_reference(source_reference)
        matching = [
            item
            for item in source_snapshot["entries"]
            if item["record_id"] == manifest["source_record_id"]
        ]
        if (
            len(matching) != 1
            or source_snapshot["ledger_id"] != manifest["ledger_id"]
            or source_snapshot["version"]
            != manifest["source_snapshot_version"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Report-consumption source record or snapshot is invalid"
            )
        expected_source_path = (
            Path(task_id)
            / "claim_ledger"
            / "versions"
            / str(source_snapshot["snapshot_id"])
            / "claim_ledger_snapshot.json"
        ).as_posix()
        if source_reference.relative_path != expected_source_path:
            raise EvidenceArtifactIntegrityError(
                "Report-consumption snapshot is not a ledger-chain member"
            )
        admission_store = ClaimAdmissionWorkflowStore(self._root)
        admission_path = admission_store.verify_reference(
            admission_reference
        )
        admission = _read_json_object(admission_path)
        verified_admission = admission_store.load_manifest(
            task_id=task_id,
            workflow_id=str(admission["workflow_id"]),
            admission_id=str(admission["admission_id"]),
        )
        if (
            verified_admission != admission
            or admission["status"] != "ADMITTED"
            or admission["claim_record"] != matching[0]
        ):
            raise EvidenceArtifactIntegrityError(
                "Report-consumption E2e admission provenance is invalid"
            )
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_ledger_report_packet",
        )
        if (
            packet["source_ledger_snapshot"]
            != manifest["source_artifacts"][0]
            or packet["source_admission_manifest"]
            != manifest["source_artifacts"][1]
            or packet["source_record"] != matching[0]
        ):
            raise EvidenceArtifactIntegrityError(
                "Report-consumption packet differs from terminal source"
            )
        contract = validate_claim_ledger_report_contract_snapshot(
            packet["contract_snapshot"]
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="report_evidence_block_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="report_evidence_block_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="report_evidence_block_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="report_evidence_block_researcher_decision",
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
        approved = (
            decision["action"] in {"APPROVE", "REVISE"}
            and (
                review["action"] != "BLOCK"
                or decision["action"] == "REVISE"
            )
        )
        expected_status = (
            "READY_FOR_REPORT_ASSEMBLY" if approved else "BLOCKED"
        )
        if (
            manifest["final_proposal"] != chosen
            or manifest["status"] != expected_status
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Report-consumption terminal decision was not recalculated"
            )
        expected_stage_artifacts = [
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
        if manifest["stage_artifacts"] != expected_stage_artifacts:
            raise EvidenceArtifactIntegrityError(
                "Report-consumption stage Artifact list is invalid"
            )
        index_path = self.resolve(
            str(manifest["artifact_index_relative_path"])
        )
        index = _read_json_object(index_path)
        manifest_path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / str(manifest["consumption_id"])
            / "claim_ledger_report_consumption_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="claim_ledger_report_consumption_manifest",
        )
        expected_files = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
            _reference_to_dict(manifest_reference),
        ]
        if index.get("files") != expected_files:
            raise EvidenceArtifactIntegrityError(
                "Report-consumption Artifact index is invalid"
            )
        if require_terminal_event:
            terminal = (
                RunStage.APPROVED
                if manifest["status"] == "READY_FOR_REPORT_ASSEMBLY"
                else RunStage.BLOCKED
            )
            _verify_single_stage_event(
                RunEventStore(self._root),
                task_id=task_id,
                workflow_id=workflow_id,
                stage=terminal,
                expected_sha256=manifest_reference.sha256,
            )

    def _workflow_directory(
        self,
        task_id: str,
        workflow_id: str,
    ) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise ClaimLedgerReportConsumptionError(
                "Invalid report-consumption task or workflow identity"
            )
        directory = (
            self._root / task_id / "workflows" / workflow_id
        ).resolve()
        if not directory.is_relative_to(self._root):
            raise ClaimLedgerReportConsumptionError(
                "Report-consumption path escapes run root"
            )
        return directory


class ClaimLedgerReportConsumptionWorkflow:
    """Create one reviewed report block from one exact ledger record."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: ClaimLedgerReportContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = ClaimLedgerReportConsumptionStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = (
            contract_registry or ClaimLedgerReportContractRegistry()
        )
        self._ledger = ClaimLedgerStore(self._root)

    def prepare(
        self,
        *,
        task_id: str,
        record_id: str,
    ) -> dict[str, Any]:
        source = self._load_latest_source(
            task_id=task_id,
            record_id=record_id,
        )
        contract = self._registry.contract(
            "pca.claim_ledger.evidence_admission",
            "0.1.0",
        )
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            record_id=record_id,
            ledger_sha256=source["ledger_reference"].sha256,
            contract_snapshot_sha256=str(snapshot["snapshot_sha256"]),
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
            artifact_type="claim_ledger_report_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CLAIM_LEDGER_SNAPSHOT_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "REPORT_EVIDENCE_BLOCK_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "claim_ledger_report_packet": packet,
            "proposal_contract": {
                "report_block_must_equal_expected": True,
                "source_statement_rewrite_allowed": False,
                "scope_broadening_allowed": False,
                "certainty_regrading_allowed": False,
                "limitations_or_citations_may_be_omitted": False,
                "whole_report_generation_allowed": False,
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
        packet, contract = self._load_packet_and_contract(
            task_id,
            workflow_id,
        )
        _validate_proposal(proposal, packet=packet)
        proposal_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="report_evidence_block_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.REPORT_EVIDENCE_BLOCK_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(
            check,
            packet=packet,
            proposal=proposal,
        )
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="report_evidence_block_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.REPORT_EVIDENCE_BLOCK_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "REPORT_EVIDENCE_BLOCK_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "report_evidence_block_check": check,
            "review_dimensions": contract["review_dimensions"],
        }

    def finalize_review(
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
            "report_evidence_block_proposal",
            RunStage.REPORT_EVIDENCE_BLOCK_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "report_evidence_block_check",
            RunStage.REPORT_EVIDENCE_BLOCK_CHECKED,
        )
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(
            scientific_review,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="report_evidence_block_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.REPORT_EVIDENCE_BLOCK_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "RESEARCHER_REPORT_EVIDENCE_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "record_id": packet["source_record"]["record_id"],
                "target_section": packet["expected_report_block"][
                    "target_section"
                ],
                "required_confirmations": [
                    "confirmed_exact_statement_and_scope",
                    "confirmed_certainty_and_limitations",
                    "confirmed_evidence_and_provenance",
                    "confirmed_report_section",
                    "confirmed_no_causal_or_clinical_claim",
                ],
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
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / consumption_id
            / "claim_ledger_report_consumption_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="report_evidence_block_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal report consumption already has another decision"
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
        packet, contract = self._load_packet_and_contract(
            task_id,
            workflow_id,
        )
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "report_evidence_block_proposal",
            RunStage.REPORT_EVIDENCE_BLOCK_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "report_evidence_block_review",
            RunStage.REPORT_EVIDENCE_BLOCK_REVIEWED,
        )
        _validate_proposal(proposal, packet=packet)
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
            artifact_type="report_evidence_block_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_REPORT_EVIDENCE_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=decision_reference.sha256,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=researcher_decision,
        )
        approved = (
            researcher_decision["action"] in {"APPROVE", "REVISE"}
            and (
                review["action"] != "BLOCK"
                or researcher_decision["action"] == "REVISE"
            )
        )
        manifest = _manifest_payload(
            packet=packet,
            proposal=chosen,
            decision=researcher_decision,
            status=(
                "READY_FOR_REPORT_ASSEMBLY" if approved else "BLOCKED"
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
            raise ClaimLedgerReportConsumptionError(
                "Invalid report-consumption source identity"
            )
        latest = self._ledger.latest(task_id=task_id)
        if latest is None:
            raise ClaimLedgerReportConsumptionError(
                "Task has no verified ClaimLedger snapshot"
            )
        snapshot, reference = latest
        matches = [
            item
            for item in snapshot["entries"]
            if item["record_id"] == record_id
        ]
        if len(matches) != 1:
            raise ClaimLedgerReportConsumptionError(
                "ClaimLedger record is missing or duplicated"
            )
        record = matches[0]
        if record["status"] != "ACTIVE":
            raise ClaimLedgerReportConsumptionError(
                "Only an ACTIVE ClaimLedger record may be consumed"
            )
        if record["claim_record_type"] not in {"SOURCE_EVIDENCE", "UNANSWERED"}:
            raise ClaimLedgerReportConsumptionError(
                "This evidence-only report consumer does not accept the "
                "ClaimLedger record type"
            )
        return {
            "ledger_snapshot": snapshot,
            "ledger_reference": reference,
            "record": record,
            **self._find_source_admission(
                task_id=task_id,
                record=record,
            ),
        }

    def _find_source_admission(
        self,
        *,
        task_id: str,
        record: Mapping[str, Any],
    ) -> dict[str, Any]:
        store = ClaimAdmissionWorkflowStore(self._root)
        workflows = self._root / task_id / "workflows"
        candidates: list[
            tuple[dict[str, Any], EvidenceArtifactReference]
        ] = []
        if workflows.exists():
            for path in sorted(
                workflows.glob(
                    "claim_admission_*/final/"
                    "claim_admission_result_*/claim_admission_manifest.json"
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
                            artifact_type="claim_admission_manifest",
                        ),
                    )
                )
        if len(candidates) != 1:
            raise ClaimLedgerReportConsumptionError(
                "ClaimLedger record lacks one unique verified E2e admission"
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
            raise ClaimLedgerReportConsumptionError(
                "Invalid report-consumption workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_ledger_report_packet",
        )
        source = self._load_latest_source(
            task_id=task_id,
            record_id=str(packet["source_record"]["record_id"]),
        )
        contract = validate_claim_ledger_report_contract_snapshot(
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
                "Report-consumption packet differs from latest verified ledger"
            )
        active = self._registry.contract(
            "pca.claim_ledger.evidence_admission",
            "0.1.0",
        )
        if (
            active.sha256
            != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise ClaimLedgerReportContractError(
                "Active report-consumption contract differs from snapshot"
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
    contract = validate_claim_ledger_report_contract_snapshot(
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
        "trust_boundary": "LATEST_VERIFIED_IMMUTABLE_CLAIM_LEDGER_ONLY",
    }


def _expected_report_block(
    *,
    record: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    ledger_reference: EvidenceArtifactReference,
    admission_reference: EvidenceArtifactReference,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    record_type = str(record["claim_record_type"])
    report_eligibility = record["report_eligibility"]
    eligibility = str(report_eligibility["eligibility"])
    if record_type not in contract["allowed_record_types"]:
        raise ClaimLedgerReportConsumptionError(
            "ClaimLedger record type is not report-consumable"
        )
    if (
        ledger_reference.artifact_type != "claim_ledger_snapshot"
        or admission_reference.artifact_type
        != "claim_admission_manifest"
        or not report_eligibility["certainty_disclosure_required"]
        or not report_eligibility["limitations_disclosure_required"]
        or report_eligibility["abstract_conclusion_eligible"]
        or (
            record_type == "UNANSWERED"
            and (
                record["evidence_pattern"] != "INSUFFICIENT_EVIDENCE"
                or eligibility != "UNCERTAINTY_STATEMENT_ONLY"
            )
        )
        or (
            eligibility == "UNCERTAINTY_STATEMENT_ONLY"
            and record["certainty"] != "VERY_LOW"
            and record["evidence_pattern"] != "INSUFFICIENT_EVIDENCE"
        )
    ):
        raise ClaimLedgerReportConsumptionError(
            "ClaimLedger report eligibility is internally inconsistent"
        )
    try:
        placement = contract["placement_policy"][record_type][eligibility]
    except KeyError as error:
        raise ClaimLedgerReportConsumptionError(
            "Record report eligibility has no permitted placement"
        ) from error
    block_id = _block_id(
        record_id=str(record["record_id"]),
        ledger_sha256=ledger_reference.sha256,
    )
    return {
        "schema_version": "1.0.0",
        "block_id": block_id,
        "claim_record_id": record["record_id"],
        "claim_id": record["claim_id"],
        "block_kind": placement["block_kind"],
        "target_section": placement["target_section"],
        "statement": record["statement"],
        "scope": json.loads(json.dumps(record["scope"])),
        "claim_record_type": record_type,
        "evidence_pattern": record["evidence_pattern"],
        "certainty": record["certainty"],
        "evidence_citations": json.loads(
            json.dumps(record["record_evidence"])
        ),
        "limitations": list(record["limitations"]),
        "disclosures": {
            "required": list(contract["required_disclosures"]),
            "certainty_disclosed": True,
            "limitations_disclosed": True,
            "scope_disclosed": True,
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
            "source_certainty_workflow_id": record[
                "source_certainty_workflow_id"
            ],
            "source_certainty_id": record["source_certainty_id"],
            "source_artifacts": json.loads(
                json.dumps(record["source_artifacts"])
            ),
        },
        "source_statement_rewritten": False,
        "whole_report_generated": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }


def _validate_packet(packet: Mapping[str, Any]) -> None:
    _validate_schema(packet, "claim_ledger_report_packet.schema.json")
    contract = validate_claim_ledger_report_contract_snapshot(
        packet["contract_snapshot"]
    )
    record = packet["source_record"]
    reference = _reference_from_dict(packet["source_ledger_snapshot"])
    admission_reference = _reference_from_dict(
        packet["source_admission_manifest"]
    )
    expected = _expected_report_block(
        record=record,
        snapshot={
            "ledger_id": packet["ledger_id"],
            "snapshot_id": packet["expected_report_block"]["provenance"][
                "ledger_snapshot_id"
            ],
            "version": packet["snapshot_version"],
        },
        ledger_reference=reference,
        admission_reference=admission_reference,
        contract=contract,
    )
    if (
        record["task_id"] != packet["task_id"]
        or record["status"] != "ACTIVE"
        or packet["expected_report_block"] != expected
        or packet["prohibited_sections"]
        != contract["prohibited_sections"]
        or packet["required_disclosures"]
        != contract["required_disclosures"]
    ):
        raise ClaimLedgerReportConsumptionError(
            "Report-consumption packet policy mapping is invalid"
        )


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
) -> None:
    _validate_schema(
        proposal,
        "report_evidence_block_proposal.schema.json",
    )
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["record_id"]
        != packet["source_record"]["record_id"]
        or proposal["report_block"]
        != packet["expected_report_block"]
        or proposal["source_statement_rewritten"]
        or proposal["scope_broadened"]
        or proposal["certainty_regraded"]
        or proposal["limitations_omitted"]
        or proposal["citations_omitted"]
        or proposal["causal_conclusion_claimed"]
        or proposal["clinical_utility_claimed"]
        or proposal["clinical_recommendation_claimed"]
    ):
        raise ClaimLedgerReportConsumptionError(
            "Report evidence block rewrites, omits, or broadens ledger content"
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
    _validate_schema(check, "report_evidence_block_check.schema.json")
    _validate_proposal(proposal, packet=packet)
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=check["checked_at_utc"],
    )
    if check != expected:
        raise ClaimLedgerReportConsumptionError(
            "Report evidence block check differs from recalculation"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        review,
        "report_evidence_block_review.schema.json",
    )
    dimensions = review["dimension_reviews"]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["record_id"]
        != packet["source_record"]["record_id"]
        or review["reviewer_id"] == proposal["proposer_id"]
        or not review["independent_review"]
        or [item.get("dimension") for item in dimensions]
        != contract["review_dimensions"]
        or any(
            item.get("judgement") not in {"PASS", "CONCERN", "BLOCK"}
            or not isinstance(item.get("rationale"), str)
            or not item["rationale"].strip()
            for item in dimensions
        )
    ):
        raise ClaimLedgerReportConsumptionError(
            "Report evidence block review is invalid or nonindependent"
        )
    judgements = [item["judgement"] for item in dimensions]
    replacement = review["replacement_proposal"]
    action = review["action"]
    if action == "AGREE":
        if replacement is not None or any(
            item != "PASS" for item in judgements
        ):
            raise ClaimLedgerReportConsumptionError(
                "AGREE review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if (
            replacement is None
            or "CONCERN" not in judgements
            or "BLOCK" in judgements
        ):
            raise ClaimLedgerReportConsumptionError(
                "REVISE review requires concern and a full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None or "BLOCK" not in judgements:
        raise ClaimLedgerReportConsumptionError(
            "BLOCK review requires a blocking dimension"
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
        "report_evidence_block_researcher_decision.schema.json",
    )
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["record_id"]
        != packet["source_record"]["record_id"]
    ):
        raise ClaimLedgerReportConsumptionError(
            "Researcher report-block decision identity is invalid"
        )
    action = decision["action"]
    statements = {
        "APPROVE": "I_CONFIRM_THIS_REPORT_EVIDENCE_BLOCK",
        "REVISE": "I_REQUEST_REPORT_EVIDENCE_BLOCK_REVISION",
        "BLOCK": "I_BLOCK_THIS_REPORT_EVIDENCE_BLOCK",
    }
    if decision["confirmation_statement"] != statements[action]:
        raise ClaimLedgerReportConsumptionError(
            "Researcher report-block confirmation statement is invalid"
        )
    confirmations = (
        "confirmed_exact_statement_and_scope",
        "confirmed_certainty_and_limitations",
        "confirmed_evidence_and_provenance",
        "confirmed_report_section",
        "confirmed_no_causal_or_clinical_claim",
    )
    replacement = decision["replacement_proposal"]
    if action in {"APPROVE", "REVISE"}:
        if not all(decision[field] for field in confirmations):
            raise ClaimLedgerReportConsumptionError(
                "Positive researcher decision lacks confirmations"
            )
    elif any(decision[field] for field in confirmations) or replacement:
        raise ClaimLedgerReportConsumptionError(
            "BLOCK decision cannot confirm or replace a report block"
        )
    if action == "APPROVE":
        if review["action"] == "BLOCK" or replacement is not None:
            raise ClaimLedgerReportConsumptionError(
                "Researcher cannot directly approve a blocked review"
            )
    elif action == "REVISE":
        if replacement is None:
            raise ClaimLedgerReportConsumptionError(
                "REVISE decision requires a full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise ClaimLedgerReportConsumptionError(
            "BLOCK decision cannot include a replacement"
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


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: ClaimLedgerReportConsumptionStore,
) -> dict[str, Any]:
    approved = status == "READY_FOR_REPORT_ASSEMBLY"
    stage_artifacts = [
        _reference_to_dict(
            store.reference(
                store.stage_path(
                    task_id=packet["task_id"],
                    workflow_id=packet["workflow_id"],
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
            "pca.reporting.claim_ledger_evidence_consumption"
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
        "report_evidence_block": (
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
            Path(packet["task_id"])
            / "workflows"
            / packet["workflow_id"]
            / "final"
            / consumption_id
            / "artifact_index.json"
        ).as_posix(),
        "run_event_log_relative_path": event_log_relative_path,
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": researcher_decided_at_utc,
        "report_evidence_block_created": approved,
        "can_proceed_to_report_assembly": approved,
        "whole_report_generated": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            (
                "This Artifact is one structured evidence block, not a "
                "complete ResearchReport."
            ),
            (
                "The source statement, scope, certainty, citations, and "
                "limitations must remain exact during later assembly."
            ),
            (
                "Abstract conclusions, causal conclusions, clinical utility, "
                "and clinical recommendations remain unauthorized."
            ),
        ],
    }
    _validate_manifest_semantics(manifest)
    return manifest


def _validate_manifest_semantics(
    manifest: Mapping[str, Any],
) -> None:
    _validate_schema(
        manifest,
        "claim_ledger_report_consumption_manifest.schema.json",
    )
    approved = manifest["status"] == "READY_FOR_REPORT_ASSEMBLY"
    if (
        manifest["report_evidence_block_created"] is not approved
        or manifest["can_proceed_to_report_assembly"] is not approved
        or manifest["whole_report_generated"]
        or manifest["abstract_conclusion_authorized"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise ClaimLedgerReportConsumptionError(
            "Report-consumption manifest gates are inconsistent"
        )
    if approved and (
        manifest["report_evidence_block"]
        != manifest["final_proposal"]["report_block"]
    ):
        raise ClaimLedgerReportConsumptionError(
            "Terminal report block differs from approved proposal"
        )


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
    return f"report_consumption_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(workflow_id.encode()).hexdigest()[:16]
    return f"report_consumption_result_{digest}"


def _block_id(*, record_id: str, ledger_sha256: str) -> str:
    digest = hashlib.sha256(
        f"{record_id}:{ledger_sha256}".encode()
    ).hexdigest()[:16]
    return f"report_block_{digest}"


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": dict(run_state),
        "claim_ledger_report_consumption_manifest": dict(manifest),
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
        raise ClaimLedgerReportConsumptionError(
            f"Report-consumption payload failed {schema_name}"
        ) from error
