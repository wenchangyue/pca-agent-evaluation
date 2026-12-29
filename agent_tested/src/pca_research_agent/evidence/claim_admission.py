"""Audited E2e admission of reviewed evidence into ClaimLedger."""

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
from pca_research_agent.evidence.certainty import (
    EvidenceCertaintyWorkflowStore,
)
from pca_research_agent.evidence.claim_admission_contracts import (
    ClaimAdmissionContractError,
    ClaimAdmissionContractRegistry,
    validate_claim_admission_contract_snapshot,
)
from pca_research_agent.evidence.claim_ledger import (
    ClaimLedgerStore,
)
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

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SOURCE_WORKFLOW_PATTERN = re.compile(r"^certainty_[0-9a-f]{16}$")
_SOURCE_RESULT_PATTERN = re.compile(
    r"^certainty_result_[0-9a-f]{16}$"
)
_WORKFLOW_PATTERN = re.compile(r"^claim_admission_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(
    r"^claim_admission_result_[0-9a-f]{16}$"
)
_CHECKS = (
    "APPROVED_E2D2_MANIFEST_AND_TERMINAL_EVENT_BOUND",
    "EXACT_E2D1_STATEMENT_RETAINED",
    "SCOPE_EQUALS_CERTAINTY_ASSESSMENT_TARGET",
    "CONFLICT_TO_RECORD_POLICY_RECALCULATED",
    "EXACT_INCLUDED_PMID_PARTITION",
    "EVIDENCE_SPANS_BOUND_TO_STUDY_SUMMARIES",
    "FINAL_CERTAINTY_BOUND_WITHOUT_REGRADING",
    "ALL_UPSTREAM_LIMITATIONS_RETAINED",
    "REPORT_ELIGIBILITY_RECALCULATED",
    "NO_INFERENCE_HYPOTHESIS_OR_ANALYSIS_RESULT",
    "NO_CAUSAL_OR_CLINICAL_LANGUAGE_AUTHORIZATION",
    "RESEARCHER_APPROVAL_REQUIRED_BEFORE_LEDGER_APPEND",
)


class ClaimAdmissionError(RuntimeError):
    """Raised when E2e cannot advance safely."""


class ClaimAdmissionWorkflowStore:
    """Persist immutable E2e stages and terminal admission bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "claim_admission_packet": "claim_admission_packet.json",
        "claim_record_proposal": "claim_record_proposal.json",
        "claim_admission_check": "claim_admission_check.json",
        "claim_admission_review": "claim_admission_review.json",
        "claim_admission_researcher_decision": (
            "claim_admission_researcher_decision.json"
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
            raise ClaimAdmissionError(
                f"Unsupported claim-admission stage: {artifact_type}"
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
            raise ClaimAdmissionError(
                f"Unsupported claim-admission stage: {artifact_type}"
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
                "Claim-admission Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Claim-admission Artifact is empty"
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
                "Claim-admission Artifact is missing"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "Claim-admission Artifact integrity failed"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Claim-admission Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Claim-admission Artifact path escapes run root"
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
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise ClaimAdmissionError(
                "Claim-admission index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = (
            final_directory / "claim_admission_manifest.json"
        )
        manifest_reference = EvidenceArtifactReference(
            artifact_type="claim_admission_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        indexed = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]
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
            "files": [
                *indexed,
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
                    "Existing claim-admission manifest differs from "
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
                prefix=f".{admission_id}.",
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
        admission_id: str,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(admission_id):
            raise ClaimAdmissionError(
                "Invalid claim-admission result identity"
            )
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
            / "claim_admission_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("admission_id") != admission_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Claim-admission manifest identity differs from path"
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
        admission_id = str(manifest["admission_id"])
        source = _load_source_certainty(
            self._root,
            task_id=task_id,
            workflow_id=str(
                manifest["source_certainty_workflow_id"]
            ),
            certainty_id=str(manifest["source_certainty_id"]),
        )
        expected_source = [
            _reference_to_dict(source["certainty_reference"])
        ]
        if manifest["source_artifacts"] != expected_source:
            raise EvidenceArtifactIntegrityError(
                "Claim admission source differs from verified E2d2"
            )
        for raw in [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]:
            self.verify_reference(_reference_from_dict(raw))
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_packet",
        )
        contract = validate_claim_admission_contract_snapshot(
            packet["contract_snapshot"]
        )
        if packet != _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        ):
            raise EvidenceArtifactIntegrityError(
                "Claim-admission packet differs from verified E2d2"
            )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_record_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_researcher_decision",
        )
        _validate_proposal(proposal, packet=packet, contract=contract)
        _validate_check(
            check,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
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
            contract=contract,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=decision,
        )
        admitted = (
            decision["action"] in {"APPROVE", "REVISE"}
            and (
                review["action"] != "BLOCK"
                or decision["action"] == "REVISE"
            )
        )
        expected_status = "ADMITTED" if admitted else "BLOCKED"
        if (
            manifest["status"] != expected_status
            or manifest["claim_id"] != packet["claim_id"]
            or manifest["final_proposal"] != chosen
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Claim-admission terminal result differs from stages"
            )
        expected_stage_references = [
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
        if manifest["stage_artifacts"] != expected_stage_references:
            raise EvidenceArtifactIntegrityError(
                "Claim-admission stage references are incomplete or reordered"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "claim_admission_packet": (
                RunStage.CERTAINTY_ASSESSMENT_APPROVED
            ),
            "claim_record_proposal": RunStage.CLAIM_ADMISSION_PROPOSED,
            "claim_admission_check": RunStage.CLAIM_ADMISSION_CHECKED,
            "claim_admission_review": RunStage.CLAIM_ADMISSION_REVIEWED,
            "claim_admission_researcher_decision": (
                RunStage.RESEARCHER_CLAIM_ADMISSION_DECIDED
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
                is RunStage.RESEARCHER_CLAIM_ADMISSION_DECIDED
                and event.outcome is RunEventOutcome.PASS
            )
        )
        if (
            manifest["researcher_decided_at_utc"]
            != decision_event.occurred_at_utc
        ):
            raise EvidenceArtifactIntegrityError(
                "Claim-admission timestamp differs from event"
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
                    "Admitted ClaimLedger record differs from reviewed content"
                )
            ledger_reference = _reference_from_dict(
                manifest["ledger_snapshot"]
            )
            snapshot = ClaimLedgerStore(self._root).load_reference(
                ledger_reference
            )
            matches = [
                entry
                for entry in snapshot["entries"]
                if entry["record_id"] == expected_record["record_id"]
            ]
            if matches != [expected_record]:
                raise EvidenceArtifactIntegrityError(
                    "Referenced ClaimLedger snapshot lacks the exact record"
                )
        elif (
            manifest["claim_record"] is not None
            or manifest["ledger_snapshot"] is not None
        ):
            raise EvidenceArtifactIntegrityError(
                "Blocked admission cannot create ClaimLedger content"
            )
        manifest_path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
            / "claim_admission_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="claim_admission_manifest",
        )
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if admitted
                    else RunStage.BLOCKED
                ),
                expected_sha256=manifest_reference.sha256,
            )
        state = events.state(task_id=task_id, workflow_id=workflow_id)
        if (
            state.event_count != (6 if require_terminal_event else 5)
            or state.event_log_relative_path
            != manifest["run_event_log_relative_path"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Claim-admission terminal event chain is incomplete"
            )
        index = _read_json_object(
            self.resolve(str(manifest["artifact_index_relative_path"]))
        )
        indexed = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]
        if manifest["ledger_snapshot"] is not None:
            indexed.append(manifest["ledger_snapshot"])
        expected_files = [
            *indexed,
            _reference_to_dict(manifest_reference),
        ]
        if index.get("files") != expected_files:
            raise EvidenceArtifactIntegrityError(
                "Claim-admission Artifact index differs from terminal bundle"
            )

    def _workflow_directory(
        self,
        task_id: str,
        workflow_id: str,
    ) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or ".." in task_id
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise ClaimAdmissionError(
                "Invalid claim-admission task or workflow identity"
            )
        return self._root / task_id / "workflows" / workflow_id


class ClaimLedgerAdmissionWorkflow:
    """Admit one exact E2d1 statement with its reviewed E2d2 certainty."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: ClaimAdmissionContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = ClaimAdmissionWorkflowStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = (
            contract_registry or ClaimAdmissionContractRegistry()
        )
        self._ledger = ClaimLedgerStore(self._root)

    def prepare(
        self,
        *,
        task_id: str,
        certainty_workflow_id: str,
        certainty_id: str,
    ) -> dict[str, Any]:
        source = _load_source_certainty(
            self._root,
            task_id=task_id,
            workflow_id=certainty_workflow_id,
            certainty_id=certainty_id,
        )
        manifest = source["certainty_manifest"]
        contract = self._registry.contract(
            str(manifest["capability_id"]),
            str(manifest["capability_version"]),
        )
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            certainty_id=certainty_id,
            snapshot_sha256=str(snapshot["snapshot_sha256"]),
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
            artifact_type="claim_admission_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CERTAINTY_ASSESSMENT_APPROVED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "CLAIM_RECORD_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "claim_admission_packet": packet,
            "proposal_contract": {
                "claim_record_type": packet[
                    "expected_claim_record_type"
                ],
                "evidence_pattern": packet[
                    "expected_evidence_pattern"
                ],
                "statement_must_equal_source": True,
                "scope_must_equal_source": True,
                "certainty_must_equal_source": True,
                "required_limitations": packet[
                    "required_limitations"
                ],
                "allowed_evidence_classes": contract.payload[
                    "allowed_record_evidence_classes"
                ],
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
        packet, contract = self._load_packet_and_contract(
            task_id,
            workflow_id,
        )
        _validate_proposal(proposal, packet=packet, contract=contract)
        proposal_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_record_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CLAIM_ADMISSION_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(
            check,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CLAIM_ADMISSION_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "CLAIM_ADMISSION_SCIENTIFIC_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "claim_admission_check": check,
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
            "claim_record_proposal",
            RunStage.CLAIM_ADMISSION_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "claim_admission_check",
            RunStage.CLAIM_ADMISSION_CHECKED,
        )
        _validate_check(
            check,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        _validate_review(
            scientific_review,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CLAIM_ADMISSION_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "RESEARCHER_CLAIM_ADMISSION_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "included_pmids": packet["included_pmids"],
                "required_confirmations": [
                    "confirmed_statement",
                    "confirmed_scope",
                    "confirmed_evidence_partition",
                    "confirmed_certainty_and_limitations",
                    "confirmed_report_eligibility",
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
        admission_id = _result_id(workflow_id)
        final_path = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / admission_id
            / "claim_admission_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="claim_admission_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal claim admission already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                admission_id=admission_id,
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
            "claim_record_proposal",
            RunStage.CLAIM_ADMISSION_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "claim_admission_review",
            RunStage.CLAIM_ADMISSION_REVIEWED,
        )
        _validate_proposal(proposal, packet=packet, contract=contract)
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
            contract=contract,
        )
        decision_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_CLAIM_ADMISSION_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=decision_reference.sha256,
        )
        chosen = _chosen_proposal(
            proposal=proposal,
            review=review,
            decision=researcher_decision,
        )
        admitted = (
            researcher_decision["action"] in {"APPROVE", "REVISE"}
            and (
                review["action"] != "BLOCK"
                or researcher_decision["action"] == "REVISE"
            )
        )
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
            raise ClaimAdmissionError(
                "Invalid claim-admission workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="claim_admission_packet",
        )
        source = _load_source_certainty(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_certainty_workflow_id"],
            certainty_id=packet["source_certainty_id"],
        )
        contract = validate_claim_admission_contract_snapshot(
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
                "Claim-admission packet differs from current verified source"
            )
        active = self._registry.contract(
            str(source["certainty_manifest"]["capability_id"]),
            str(source["certainty_manifest"]["capability_version"]),
        )
        if (
            active.sha256
            != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise ClaimAdmissionError(
                "Active admission contract differs from workflow snapshot"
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


def _load_source_certainty(
    root: Path,
    *,
    task_id: str,
    workflow_id: str,
    certainty_id: str,
) -> dict[str, Any]:
    if (
        not _TASK_PATTERN.fullmatch(task_id)
        or ".." in task_id
        or not _SOURCE_WORKFLOW_PATTERN.fullmatch(workflow_id)
        or not _SOURCE_RESULT_PATTERN.fullmatch(certainty_id)
    ):
        raise ClaimAdmissionError("Invalid E2d2 source identity")
    store = EvidenceCertaintyWorkflowStore(root)
    manifest = store.load_manifest(
        task_id=task_id,
        workflow_id=workflow_id,
        certainty_id=certainty_id,
    )
    if (
        manifest["status"] != "CERTAINTY_ASSESSED"
        or not manifest["body_of_evidence_synthesized"]
        or not manifest["applicability_assessed"]
        or not manifest["grade_certainty_assessed"]
        or not manifest["can_proceed_to_claim_ledger_admission"]
        or manifest["can_enter_claim_ledger"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise ClaimAdmissionError(
            "E2d2 source is not eligible for ClaimLedger admission"
        )
    packet = store.load_stage(
        task_id=task_id,
        workflow_id=workflow_id,
        artifact_type="evidence_certainty_packet",
    )
    path = (
        root
        / task_id
        / "workflows"
        / workflow_id
        / "final"
        / certainty_id
        / "evidence_certainty_manifest.json"
    )
    reference = store.reference(
        path,
        artifact_type="evidence_certainty_manifest",
    )
    return {
        "certainty_manifest": manifest,
        "certainty_packet": packet,
        "certainty_reference": reference,
    }


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = source["certainty_manifest"]
    certainty_packet = source["certainty_packet"]
    interpretation = certainty_packet["final_interpretation"]
    conflict = str(interpretation["conflict_assessment"])
    contract = validate_claim_admission_contract_snapshot(
        contract_snapshot
    )
    policy = contract["conflict_to_record_policy"][conflict]
    final_certainty = str(manifest["final_proposal"]["final_certainty"])
    report = _report_eligibility(
        final_certainty=final_certainty,
        evidence_pattern=str(policy["evidence_pattern"]),
        contract=contract,
    )
    limitations = _dedupe_strings(
        [
            *interpretation["limitations"],
            interpretation["conclusion_boundary"],
            manifest["final_proposal"]["conclusion_boundary"],
            *manifest["warnings"],
        ]
    )
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "workflow_id": workflow_id,
        "claim_id": manifest["claim_id"],
        "source_certainty_workflow_id": manifest["workflow_id"],
        "source_certainty_id": manifest["certainty_id"],
        "source_certainty_reference": _reference_to_dict(
            source["certainty_reference"]
        ),
        "source_statement": interpretation["cross_study_summary"],
        "source_scope": json.loads(
            json.dumps(manifest["final_proposal"]["assessment_target"])
        ),
        "source_conflict_assessment": conflict,
        "expected_evidence_pattern": policy["evidence_pattern"],
        "expected_claim_record_type": policy["claim_record_type"],
        "included_pmids": manifest["included_pmids"],
        "final_certainty": final_certainty,
        "study_evidence": json.loads(
            json.dumps(interpretation["study_summaries"])
        ),
        "required_limitations": limitations,
        "expected_report_eligibility": report,
        "contract_snapshot": json.loads(json.dumps(contract_snapshot)),
        "trust_boundary": "VERIFIED_UPSTREAM_ARTIFACTS_ONLY",
    }


def _validate_packet(packet: Mapping[str, Any]) -> None:
    _validate_schema(packet, "claim_admission_packet.schema.json")
    contract = validate_claim_admission_contract_snapshot(
        packet["contract_snapshot"]
    )
    policy = contract["conflict_to_record_policy"][
        packet["source_conflict_assessment"]
    ]
    if (
        [item["pmid"] for item in packet["study_evidence"]]
        != packet["included_pmids"]
        or packet["expected_evidence_pattern"]
        != policy["evidence_pattern"]
        or packet["expected_claim_record_type"]
        != policy["claim_record_type"]
        or packet["expected_report_eligibility"]
        != _report_eligibility(
            final_certainty=str(packet["final_certainty"]),
            evidence_pattern=str(packet["expected_evidence_pattern"]),
            contract=contract,
        )
    ):
        raise ClaimAdmissionError(
            "Claim-admission packet identity or policy mapping is invalid"
        )


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(proposal, "claim_record_proposal.schema.json")
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["claim_id"] != packet["claim_id"]
        or proposal["claim_record_type"]
        != packet["expected_claim_record_type"]
        or proposal["statement"] != packet["source_statement"]
        or proposal["source_statement_rewritten"]
        or proposal["scope"] != packet["source_scope"]
        or proposal["evidence_pattern"]
        != packet["expected_evidence_pattern"]
        or proposal["certainty"] != packet["final_certainty"]
        or proposal["report_eligibility"]
        != packet["expected_report_eligibility"]
        or not proposal["required_limitations_acknowledged"]
        or not proposal["association_only"]
        or proposal["causal_conclusion_claimed"]
        or proposal["clinical_utility_claimed"]
        or proposal["clinical_recommendation_claimed"]
    ):
        raise ClaimAdmissionError(
            "Claim proposal rewrites or broadens verified evidence"
        )
    if not set(packet["required_limitations"]).issubset(
        proposal["limitations"]
    ):
        raise ClaimAdmissionError(
            "Claim proposal omits a required upstream limitation"
        )
    expected_by_pmid = {
        item["pmid"]: item for item in packet["study_evidence"]
    }
    proposed = proposal["record_evidence"]
    if [item["pmid"] for item in proposed] != packet["included_pmids"]:
        raise ClaimAdmissionError(
            "Claim evidence must preserve the exact ordered PMID set"
        )
    for item in proposed:
        source = expected_by_pmid[item["pmid"]]
        if (
            item["evidence_span_ids"] != source["evidence_span_ids"]
            or item["classification"]
            not in contract["allowed_record_evidence_classes"]
        ):
            raise ClaimAdmissionError(
                "Claim evidence differs from exact study-summary spans"
            )
    classes = [item["classification"] for item in proposed]
    pattern = packet["expected_evidence_pattern"]
    if (
        pattern == "DIRECTIONALLY_CONSISTENT_EVIDENCE"
        and set(classes) != {"CONCORDANT"}
    ):
        raise ClaimAdmissionError(
            "Consistent evidence requires every study to be concordant"
        )
    if (
        pattern == "INSUFFICIENT_EVIDENCE"
        and set(classes) != {"UNRESOLVED"}
    ):
        raise ClaimAdmissionError(
            "Insufficient evidence requires every study to be unresolved"
        )
    if pattern == "MIXED_EVIDENCE" and not (
        "CONCORDANT" in classes and "DISCORDANT" in classes
    ):
        raise ClaimAdmissionError(
            "Mixed evidence requires concordant and discordant studies"
        )


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(check, "claim_admission_check.schema.json")
    _validate_proposal(proposal, packet=packet, contract=contract)
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=check["checked_at_utc"],
    )
    if check != expected:
        raise ClaimAdmissionError(
            "Claim-admission deterministic check differs from recalculation"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "claim_admission_review.schema.json")
    dimensions = review["dimension_reviews"]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["claim_id"] != packet["claim_id"]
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
        raise ClaimAdmissionError(
            "Claim-admission review identity or dimension set is invalid"
        )
    judgements = [item["judgement"] for item in dimensions]
    replacement = review["replacement_proposal"]
    action = review["action"]
    if action == "AGREE":
        if replacement is not None or any(
            item != "PASS" for item in judgements
        ):
            raise ClaimAdmissionError(
                "AGREE review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if (
            replacement is None
            or "CONCERN" not in judgements
            or "BLOCK" in judgements
        ):
            raise ClaimAdmissionError(
                "REVISE review requires concern and a full replacement"
            )
        _validate_proposal(
            replacement,
            packet=packet,
            contract=contract,
        )
    elif replacement is not None or "BLOCK" not in judgements:
        raise ClaimAdmissionError(
            "BLOCK review requires a blocking dimension"
        )


def _validate_researcher_decision(
    decision: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        decision,
        "claim_admission_researcher_decision.schema.json",
    )
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["claim_id"] != packet["claim_id"]
    ):
        raise ClaimAdmissionError(
            "Researcher claim-admission decision identity is invalid"
        )
    action = decision["action"]
    statements = {
        "APPROVE": "I_CONFIRM_THIS_CLAIM_LEDGER_ADMISSION",
        "REVISE": "I_REQUEST_CLAIM_LEDGER_REVISION",
        "BLOCK": "I_BLOCK_THIS_CLAIM_LEDGER_ADMISSION",
    }
    if decision["confirmation_statement"] != statements[action]:
        raise ClaimAdmissionError(
            "Researcher claim-admission confirmation is invalid"
        )
    confirmation_fields = (
        "confirmed_statement",
        "confirmed_scope",
        "confirmed_evidence_partition",
        "confirmed_certainty_and_limitations",
        "confirmed_report_eligibility",
        "confirmed_no_causal_or_clinical_claim",
    )
    replacement = decision["replacement_proposal"]
    if action in {"APPROVE", "REVISE"}:
        if (
            decision["confirmed_pmids"] != packet["included_pmids"]
            or not all(decision[field] for field in confirmation_fields)
        ):
            raise ClaimAdmissionError(
                "Positive researcher admission lacks confirmations"
            )
    elif (
        decision["confirmed_pmids"]
        or any(decision[field] for field in confirmation_fields)
        or replacement is not None
    ):
        raise ClaimAdmissionError(
            "BLOCK decision cannot confirm or replace a claim"
        )
    if action == "APPROVE":
        if review["action"] == "BLOCK" or replacement is not None:
            raise ClaimAdmissionError(
                "Researcher cannot directly approve a blocked review"
            )
    elif action == "REVISE":
        if replacement is None:
            raise ClaimAdmissionError(
                "REVISE researcher decision requires a full replacement"
            )
        _validate_proposal(
            replacement,
            packet=packet,
            contract=contract,
        )
    elif replacement is not None:
        raise ClaimAdmissionError(
            "BLOCK researcher decision cannot include a replacement"
        )


def _check_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    checked_at_utc: str | None = None,
) -> dict[str, Any]:
    partition = {
        classification: [
            item["pmid"]
            for item in proposal["record_evidence"]
            if item["classification"] == classification
        ]
        for classification in (
            "CONCORDANT",
            "DISCORDANT",
            "UNRESOLVED",
        )
    }
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "included_pmids": packet["included_pmids"],
        "evidence_partition": partition,
        "checked_claim_record_type": proposal["claim_record_type"],
        "checked_evidence_pattern": proposal["evidence_pattern"],
        "checked_certainty": proposal["certainty"],
        "checked_report_eligibility": proposal["report_eligibility"],
        "checked_at_utc": checked_at_utc or datetime.now(UTC).isoformat(),
    }


def _report_eligibility(
    *,
    final_certainty: str,
    evidence_pattern: str,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    policy = contract["report_policy"]
    uncertainty_only = (
        final_certainty == "VERY_LOW"
        or evidence_pattern == "INSUFFICIENT_EVIDENCE"
    )
    return {
        "eligibility": (
            policy["very_low_or_insufficient"]
            if uncertainty_only
            else policy["otherwise"]
        ),
        "certainty_disclosure_required": True,
        "limitations_disclosure_required": True,
        "abstract_conclusion_eligible": False,
    }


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


def _claim_record(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    admitted_at_utc: str,
) -> dict[str, Any]:
    record_id = _record_id(
        workflow_id=str(packet["workflow_id"]),
        proposal=proposal,
    )
    return {
        "schema_version": "1.0.0",
        "record_id": record_id,
        "revision": 1,
        "status": "ACTIVE",
        "task_id": packet["task_id"],
        "claim_id": packet["claim_id"],
        "claim_record_type": proposal["claim_record_type"],
        "statement": proposal["statement"],
        "scope": json.loads(json.dumps(proposal["scope"])),
        "evidence_pattern": proposal["evidence_pattern"],
        "certainty": proposal["certainty"],
        "record_evidence": json.loads(
            json.dumps(proposal["record_evidence"])
        ),
        "limitations": list(proposal["limitations"]),
        "report_eligibility": json.loads(
            json.dumps(proposal["report_eligibility"])
        ),
        "source_certainty_workflow_id": packet[
            "source_certainty_workflow_id"
        ],
        "source_certainty_id": packet["source_certainty_id"],
        "source_artifacts": [packet["source_certainty_reference"]],
        "researcher_id": decision["researcher_id"],
        "admitted_at_utc": admitted_at_utc,
        "association_only": True,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }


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
    store: ClaimAdmissionWorkflowStore,
) -> dict[str, Any]:
    admitted = status == "ADMITTED"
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
    admission_id = _result_id(str(packet["workflow_id"]))
    manifest = {
        "schema_version": "1.0.0",
        "capability_id": "pca.claim_ledger.evidence_admission",
        "capability_version": "0.1.0",
        "admission_id": admission_id,
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "claim_id": packet["claim_id"],
        "source_certainty_workflow_id": packet[
            "source_certainty_workflow_id"
        ],
        "source_certainty_id": packet["source_certainty_id"],
        "status": status,
        "final_proposal": proposal,
        "claim_record": (
            json.loads(json.dumps(claim_record))
            if claim_record is not None
            else None
        ),
        "ledger_snapshot": (
            _reference_to_dict(ledger_reference)
            if ledger_reference is not None
            else None
        ),
        "source_artifacts": [packet["source_certainty_reference"]],
        "stage_artifacts": stage_artifacts,
        "artifact_index_relative_path": (
            Path(packet["task_id"])
            / "workflows"
            / packet["workflow_id"]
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
        "can_proceed_to_claim_ledger_report_generation": admitted,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            (
                "The ledger record preserves a reviewed evidence statement "
                "and certainty; it is not an independent causal conclusion."
            ),
            (
                "Any report must disclose certainty and all retained "
                "limitations under the bound report-eligibility policy."
            ),
            (
                "Clinical utility and clinical recommendations require "
                "separate future evidence and gates."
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
        "claim_admission_manifest.schema.json",
    )
    admitted = manifest["status"] == "ADMITTED"
    if (
        manifest["claim_ledger_entry_created"] is not admitted
        or manifest["can_enter_claim_ledger"] is not admitted
        or manifest[
            "can_proceed_to_claim_ledger_report_generation"
        ]
        is not admitted
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise ClaimAdmissionError(
            "Claim-admission manifest scientific gates are inconsistent"
        )


def _workflow_id(
    *,
    task_id: str,
    certainty_id: str,
    snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        f"{task_id}:{certainty_id}:{snapshot_sha256}".encode()
    ).hexdigest()[:16]
    return f"claim_admission_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(
        f"{workflow_id}:result".encode()
    ).hexdigest()[:16]
    return f"claim_admission_result_{digest}"


def _record_id(
    *,
    workflow_id: str,
    proposal: Mapping[str, Any],
) -> str:
    digest = hashlib.sha256(
        b"|".join(
            [
                workflow_id.encode(),
                _canonical_json_bytes(proposal),
            ]
        )
    ).hexdigest()[:16]
    return f"claim_record_{digest}"


def _dedupe_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": run_state,
        "claim_admission_manifest": manifest,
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
        raise ClaimAdmissionError(
            f"Claim-admission payload failed {schema_name}"
        ) from error
    except ClaimAdmissionContractError as error:
        raise ClaimAdmissionError(
            "Claim-admission contract snapshot is invalid"
        ) from error
