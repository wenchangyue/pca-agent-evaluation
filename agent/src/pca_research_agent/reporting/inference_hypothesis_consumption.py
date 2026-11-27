"""Audited E2l consumption of INFERENCE_HYPOTHESIS ledger records into report blocks."""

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
from pca_research_agent.inference.admission import CrossSourceInferenceAdmissionStore
from pca_research_agent.reporting.inference_hypothesis_contracts import (
    InferenceHypothesisReportContractError,
    InferenceHypothesisReportContractRegistry,
    validate_inference_hypothesis_report_contract_snapshot,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_PAIR_PATTERN = re.compile(r"^inference_hypothesis_pair_[0-9a-f]{16}$")
_WORKFLOW_PATTERN = re.compile(r"^inference_hypothesis_consumption_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^inference_hypothesis_consumption_result_[0-9a-f]{16}$")
_CHECKS = (
    "LATEST_LEDGER_SNAPSHOT_HASH_CHAIN_VERIFIED",
    "EXACT_ACTIVE_INFERENCE_HYPOTHESIS_PAIR_BOUND",
    "UNIQUE_VERIFIED_E2K_ADMISSION_BOUND",
    "E2K_PAIR_MATCHES_LEDGER_EXACTLY",
    "INFERENCE_AND_HYPOTHESIS_OBJECT_TYPES_RETAINED",
    "EXACT_STATEMENTS_AND_SHARED_SCOPE_RETAINED",
    "SOURCE_STATEMENTS_AND_CONFLICT_CONTEXT_RETAINED",
    "CONFLICT_ASSESSMENT_RETAINED",
    "ALL_LIMITATIONS_AND_BOUNDARIES_RETAINED",
    "FALSIFICATION_CONDITIONS_RETAINED",
    "UNCERTAINTY_AND_TESTABLE_PREDICTION_RETAINED",
    "VALIDATION_PLAN_AND_UNTESTED_STATUS_RETAINED",
    "REPORT_PLACEMENT_RECALCULATED",
    "REQUIRED_DISCLOSURES_PRESENT",
    "PROHIBITED_SECTIONS_RETAINED",
    "NO_CAUSAL_OR_CLINICAL_AUTHORIZATION",
    "WHOLE_REPORT_AND_TASK_COMPLETION_REMAIN_CLOSED",
    "INTEGRATED_REPORT_REQUIRES_LATER_GATE",
)
_CONFIRMATIONS = (
    "confirmed_pair_identity_and_object_separation",
    "confirmed_exact_statements_and_shared_scope",
    "confirmed_source_statements_and_conflict_context",
    "confirmed_conflict_assessment",
    "confirmed_limitations_and_boundaries",
    "confirmed_falsification_and_uncertainty",
    "confirmed_testable_prediction_and_validation_plan",
    "confirmed_ledger_and_e2k_provenance",
    "confirmed_report_placement",
    "confirmed_association_only_untested_and_no_downstream_claim",
)


class InferenceHypothesisReportConsumptionError(RuntimeError):
    """Raised when E2l cannot advance safely."""


class InferenceHypothesisReportConsumptionStore:
    """Persist immutable E2l stages and terminal bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "inference_hypothesis_report_packet": "inference_hypothesis_report_packet.json",
        "inference_hypothesis_report_block_proposal": (
            "inference_hypothesis_report_block_proposal.json"
        ),
        "inference_hypothesis_report_block_check": ("inference_hypothesis_report_block_check.json"),
        "inference_hypothesis_report_block_review": (
            "inference_hypothesis_report_block_review.json"
        ),
        "inference_hypothesis_report_block_researcher_decision": (
            "inference_hypothesis_report_block_researcher_decision.json"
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
            raise InferenceHypothesisReportConsumptionError(
                f"Unsupported E2l stage: {artifact_type}"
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
            raise InferenceHypothesisReportConsumptionError(
                f"Unsupported E2l stage: {artifact_type}"
            ) from error
        payload = _read_json_object(self.workflow_directory(task_id, workflow_id) / filename)
        _validate_schema(payload, schema_name)
        return payload

    def stage_path(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> Path:
        return self.workflow_directory(task_id, workflow_id) / self._STAGE_FILENAMES[artifact_type]

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError("E2l Artifact is outside run root or missing")
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError("E2l Artifact is empty")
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
            raise EvidenceArtifactIntegrityError("E2l Artifact is missing")
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError("E2l Artifact integrity failed")
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError("E2l Artifact path must be relative")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError("E2l Artifact path escapes run root")
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        consumption_id = str(manifest["consumption_id"])
        final_directory = self.workflow_directory(task_id, workflow_id) / "final" / consumption_id
        expected_index = (
            (final_directory / "artifact_index.json").relative_to(self._root).as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise InferenceHypothesisReportConsumptionError("E2l index path differs from identity")
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = final_directory / "inference_hypothesis_report_consumption_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="inference_hypothesis_report_consumption_manifest",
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
                    "Existing E2l manifest differs from immutable content"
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
        require_terminal_event: bool = True,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(consumption_id):
            raise InferenceHypothesisReportConsumptionError("Invalid E2l result identity")
        path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
            / "inference_hypothesis_report_consumption_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("consumption_id") != consumption_id
        ):
            raise EvidenceArtifactIntegrityError("E2l manifest identity differs from path")
        self.verify_manifest(manifest, require_terminal_event=require_terminal_event)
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
        admission_reference = _reference_from_dict(manifest["source_artifacts"][1])
        ledger = ClaimLedgerStore(self._root)
        if ledger.latest(task_id=task_id) is None:
            raise EvidenceArtifactIntegrityError(
                "E2l source ClaimLedger no longer has a valid chain"
            )
        snapshot = ledger.load_reference(ledger_reference)
        matches = [
            item
            for item in snapshot["entries"]
            if item.get("pair_id") == manifest["source_pair_id"]
        ]
        inference, hypothesis = _validated_pair(
            matches,
            pair_id=str(manifest["source_pair_id"]),
        )
        if (
            snapshot["ledger_id"] != manifest["ledger_id"]
            or snapshot["version"] != manifest["source_snapshot_version"]
        ):
            raise EvidenceArtifactIntegrityError(
                "E2l source record or snapshot identity is invalid"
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
                "E2l snapshot is not the referenced ledger-chain member"
            )
        admission_store = CrossSourceInferenceAdmissionStore(self._root)
        admission_path = admission_store.verify_reference(admission_reference)
        admission = _read_json_object(admission_path)
        verified_admission = admission_store.load_manifest(
            task_id=task_id,
            workflow_id=str(admission["workflow_id"]),
            admission_id=str(admission["admission_id"]),
        )
        if (
            verified_admission != admission
            or admission["status"] != "INFERENCE_HYPOTHESIS_ADMITTED"
            or admission["pair_id"] != manifest["source_pair_id"]
            or admission["inference_record"] != inference
            or admission["hypothesis_record"] != hypothesis
        ):
            raise EvidenceArtifactIntegrityError("E2l E2k admission provenance is invalid")
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="inference_hypothesis_report_packet",
        )
        contract = validate_inference_hypothesis_report_contract_snapshot(
            packet["contract_snapshot"]
        )
        active = InferenceHypothesisReportContractRegistry().contract()
        source = {
            "ledger_snapshot": snapshot,
            "ledger_reference": ledger_reference,
            "pair_id": manifest["source_pair_id"],
            "inference_record": inference,
            "hypothesis_record": hypothesis,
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
                "E2l packet or contract differs from its verified source"
            )
        _validate_packet(packet)
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="inference_hypothesis_report_block_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="inference_hypothesis_report_block_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="inference_hypothesis_report_block_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="inference_hypothesis_report_block_researcher_decision",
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
            "READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY" if approved else "BLOCKED"
        )
        if (
            manifest["final_proposal"] != chosen
            or manifest["status"] != expected_status
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "E2l terminal decision differs from reviewed stages"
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
                "E2l stage Artifact list is incomplete or reordered"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "inference_hypothesis_report_packet": (
                RunStage.INFERENCE_HYPOTHESIS_LEDGER_SNAPSHOT_VERIFIED
            ),
            "inference_hypothesis_report_block_proposal": (
                RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED
            ),
            "inference_hypothesis_report_block_check": (
                RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_CHECKED
            ),
            "inference_hypothesis_report_block_review": (
                RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEWED
            ),
            "inference_hypothesis_report_block_researcher_decision": (
                RunStage.RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECIDED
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
            if event.stage is RunStage.RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECIDED
            and event.outcome is RunEventOutcome.PASS
        )
        if manifest["researcher_decided_at_utc"] != decision_event.occurred_at_utc:
            raise EvidenceArtifactIntegrityError("E2l decision timestamp differs from its event")
        manifest_path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / str(manifest["consumption_id"])
            / "inference_hypothesis_report_consumption_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="inference_hypothesis_report_consumption_manifest",
        )
        index = _read_json_object(self.resolve(str(manifest["artifact_index_relative_path"])))
        if index != _artifact_index(
            manifest=manifest,
            manifest_reference=manifest_reference,
        ):
            raise EvidenceArtifactIntegrityError("E2l Artifact index is invalid")
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
                expected_sha256=manifest_reference.sha256,
            )

    def workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if not _TASK_PATTERN.fullmatch(task_id) or not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise InferenceHypothesisReportConsumptionError("Invalid E2l task or workflow identity")
        directory = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not directory.is_relative_to(self._root):
            raise InferenceHypothesisReportConsumptionError("E2l workflow path escapes run root")
        return directory


class InferenceHypothesisReportConsumptionWorkflow:
    """Create one exact reviewed report block from one INFERENCE_HYPOTHESIS record."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: InferenceHypothesisReportContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = InferenceHypothesisReportConsumptionStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = contract_registry or InferenceHypothesisReportContractRegistry()
        self._ledger = ClaimLedgerStore(self._root)

    def prepare(
        self,
        *,
        task_id: str,
        pair_id: str,
    ) -> dict[str, Any]:
        source = self._load_latest_source(task_id=task_id, pair_id=pair_id)
        contract = self._registry.contract()
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            pair_id=pair_id,
            ledger_sha256=source["ledger_reference"].sha256,
            contract_snapshot_sha256=str(snapshot["snapshot_sha256"]),
        )
        consumption_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / consumption_id
            / "inference_hypothesis_report_consumption_manifest.json"
        )
        if final_path.is_file():
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                consumption_id=consumption_id,
                require_terminal_event=False,
            )
            manifest_reference = self._store.reference(
                final_path,
                artifact_type="inference_hypothesis_report_consumption_manifest",
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if manifest["status"] == "READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY"
                    else RunStage.BLOCKED
                ),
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
            artifact_type="inference_hypothesis_report_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INFERENCE_HYPOTHESIS_LEDGER_SNAPSHOT_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "inference_hypothesis_report_packet": packet,
            "proposal_contract": {
                "report_block_must_equal_expected": True,
                "pair_or_scope_change_allowed": False,
                "conflict_or_validation_change_allowed": False,
                "omission_allowed": False,
                "whole_report_generation_allowed": False,
                "integrated_report_assembly_allowed": False,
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
            artifact_type="inference_hypothesis_report_block_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(check, packet=packet, proposal=proposal)
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="inference_hypothesis_report_block_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "inference_hypothesis_report_block_check": check,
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
            "inference_hypothesis_report_block_proposal",
            RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "inference_hypothesis_report_block_check",
            RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_CHECKED,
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
            artifact_type="inference_hypothesis_report_block_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_reference.sha256,
        )
        return {
            "status": "RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECISION_REQUIRED",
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
            / "inference_hypothesis_report_consumption_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type=("inference_hypothesis_report_block_researcher_decision"),
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal E2l workflow already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                consumption_id=consumption_id,
                require_terminal_event=False,
            )
            manifest_reference = self._store.reference(
                final_path,
                artifact_type="inference_hypothesis_report_consumption_manifest",
            )
            terminal_stage = (
                RunStage.APPROVED
                if manifest["status"] == "READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY"
                else RunStage.BLOCKED
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=terminal_stage,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:terminal",
                payload_sha256=manifest_reference.sha256,
            )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                consumption_id=consumption_id,
            )
            return _terminal_result(
                manifest,
                state.to_dict(),
            )
        packet, contract = self._load_packet_and_contract(task_id, workflow_id)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "inference_hypothesis_report_block_proposal",
            RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "inference_hypothesis_report_block_review",
            RunStage.INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVIEWED,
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
            artifact_type="inference_hypothesis_report_block_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_INFERENCE_HYPOTHESIS_REPORT_BLOCK_DECIDED,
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
            status=("READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY" if approved else "BLOCKED"),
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
        pair_id: str,
    ) -> dict[str, Any]:
        if not _TASK_PATTERN.fullmatch(task_id) or not _PAIR_PATTERN.fullmatch(pair_id):
            raise InferenceHypothesisReportConsumptionError("Invalid E2l source identity")
        latest = self._ledger.latest(task_id=task_id)
        if latest is None:
            raise InferenceHypothesisReportConsumptionError(
                "Task has no verified ClaimLedger snapshot"
            )
        snapshot, reference = latest
        matches = [item for item in snapshot["entries"] if item.get("pair_id") == pair_id]
        inference, hypothesis = _validated_pair(matches, pair_id=pair_id)
        return {
            "ledger_snapshot": snapshot,
            "ledger_reference": reference,
            "pair_id": pair_id,
            "inference_record": inference,
            "hypothesis_record": hypothesis,
            **self._find_source_admission(
                task_id=task_id,
                pair_id=pair_id,
                inference=inference,
                hypothesis=hypothesis,
            ),
        }

    def _find_source_admission(
        self,
        *,
        task_id: str,
        pair_id: str,
        inference: Mapping[str, Any],
        hypothesis: Mapping[str, Any],
    ) -> dict[str, Any]:
        store = CrossSourceInferenceAdmissionStore(self._root)
        workflows = self._root / task_id / "workflows"
        candidates: list[tuple[dict[str, Any], EvidenceArtifactReference]] = []
        if workflows.exists():
            for path in sorted(
                workflows.glob(
                    "cross_source_inference_admission_*/final/"
                    "cross_source_inference_admission_result_*/"
                    "cross_source_inference_admission_manifest.json"
                )
            ):
                raw = _read_json_object(path)
                if (
                    raw.get("status") != "INFERENCE_HYPOTHESIS_ADMITTED"
                    or raw.get("pair_id") != pair_id
                    or raw.get("inference_record") != dict(inference)
                    or raw.get("hypothesis_record") != dict(hypothesis)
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
                            artifact_type="cross_source_inference_admission_manifest",
                        ),
                    )
                )
        if len(candidates) != 1:
            raise InferenceHypothesisReportConsumptionError(
                "Inference-hypothesis pair lacks one unique verified E2k admission"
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
            raise InferenceHypothesisReportConsumptionError("Invalid E2l workflow identity")
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="inference_hypothesis_report_packet",
        )
        source = self._load_latest_source(
            task_id=task_id,
            pair_id=str(packet["source_pair"]["pair_id"]),
        )
        contract = validate_inference_hypothesis_report_contract_snapshot(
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
                "E2l packet differs from the latest verified ledger"
            )
        active = self._registry.contract()
        if (
            active.sha256 != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise InferenceHypothesisReportContractError(
                "Active E2l contract differs from workflow snapshot"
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


def _validated_pair(
    records: list[Mapping[str, Any]],
    *,
    pair_id: str,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    if len(records) != 2 or {item.get("claim_record_type") for item in records} != {
        "INFERENCE",
        "HYPOTHESIS",
    }:
        raise InferenceHypothesisReportConsumptionError(
            "ClaimLedger must contain exactly one INFERENCE and one HYPOTHESIS for the pair"
        )
    inference = next(item for item in records if item["claim_record_type"] == "INFERENCE")
    hypothesis = next(item for item in records if item["claim_record_type"] == "HYPOTHESIS")
    shared_fields = (
        "task_id",
        "pair_id",
        "scope",
        "scope_relation",
        "source_statements",
        "source_scope_content_units",
        "source_conflict_context_content_units",
        "source_limitation_content_units",
        "source_boundary_content_units",
        "conflict_assessment",
        "source_report_id",
        "source_report_workflow_id",
        "source_report_assembly_id",
        "source_artifacts",
        "researcher_id",
        "admitted_at_utc",
    )
    closed_permissions = (
        "causal_conclusion_authorized",
        "clinical_utility_authorized",
        "clinical_recommendation_authorized",
        "abstract_conclusion_eligible",
        "task_completion_authorized",
    )
    if (
        any(item["status"] != "ACTIVE" or item["pair_id"] != pair_id for item in records)
        or any(inference[field] != hypothesis[field] for field in shared_fields)
        or inference["source_object_type"] != "AGENT_DERIVED_INFERENCE"
        or inference["claim_strength"] != "ASSOCIATION_LEVEL"
        or hypothesis["source_object_type"] != "TESTABLE_HYPOTHESIS"
        or hypothesis["hypothesis_status"] != "UNTESTED"
        or hypothesis["rationale_inference_record_id"] != inference["record_id"]
        or not all(item["association_only"] for item in records)
        or any(item[field] for item in records for field in closed_permissions)
        or not inference["uncertainty_statement"]
        or not hypothesis["testable_prediction"]
        or not hypothesis["validation_plan"]
    ):
        raise InferenceHypothesisReportConsumptionError(
            "Inference-hypothesis pair identity, linkage, source boundary, or permissions differ"
        )
    return inference, hypothesis


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    snapshot = source["ledger_snapshot"]
    inference = source["inference_record"]
    hypothesis = source["hypothesis_record"]
    contract = validate_inference_hypothesis_report_contract_snapshot(contract_snapshot)
    block = _expected_report_block(
        pair_id=str(source["pair_id"]),
        inference=inference,
        hypothesis=hypothesis,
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
        "source_ledger_snapshot": _reference_to_dict(source["ledger_reference"]),
        "source_admission_manifest": _reference_to_dict(source["admission_reference"]),
        "source_pair": {
            "pair_id": source["pair_id"],
            "inference_record": json.loads(json.dumps(inference)),
            "hypothesis_record": json.loads(json.dumps(hypothesis)),
        },
        "expected_report_block": block,
        "prohibited_sections": list(contract["prohibited_sections"]),
        "required_disclosures": list(contract["required_disclosures"]),
        "contract_snapshot": json.loads(json.dumps(contract_snapshot)),
        "trust_boundary": ("LATEST_VERIFIED_LINKED_INFERENCE_HYPOTHESIS_PAIR_ONLY"),
    }


def _expected_report_block(
    *,
    pair_id: str,
    inference: Mapping[str, Any],
    hypothesis: Mapping[str, Any],
    snapshot: Mapping[str, Any],
    ledger_reference: EvidenceArtifactReference,
    admission_reference: EvidenceArtifactReference,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    checked_inference, checked_hypothesis = _validated_pair(
        [inference, hypothesis],
        pair_id=pair_id,
    )
    if (
        contract["allowed_record_types"] != ["INFERENCE", "HYPOTHESIS"]
        or ledger_reference.artifact_type != "claim_ledger_snapshot"
        or admission_reference.artifact_type != "cross_source_inference_admission_manifest"
    ):
        raise InferenceHypothesisReportConsumptionError(
            "Inference-hypothesis pair is not safe for deterministic report consumption"
        )
    placement = contract["placement_policy"]["SOURCE_BOUND_INFERENCE_AND_HYPOTHESIS"]
    return {
        "schema_version": "1.0.0",
        "block_id": _block_id(
            pair_id=pair_id,
            ledger_sha256=ledger_reference.sha256,
        ),
        "pair_id": pair_id,
        "block_kind": placement["block_kind"],
        "target_section": placement["target_section"],
        "inference_record": json.loads(json.dumps(checked_inference)),
        "hypothesis_record": json.loads(json.dumps(checked_hypothesis)),
        "disclosures": {
            "required": list(contract["required_disclosures"]),
            "source_statements_and_context_disclosed": True,
            "shared_scope_and_conflict_disclosed": True,
            "limitations_boundaries_and_falsification_disclosed": True,
            "uncertainty_prediction_and_validation_disclosed": True,
            "association_only": True,
            "hypothesis_untested": True,
        },
        "prohibited_sections": list(contract["prohibited_sections"]),
        "provenance": {
            "ledger_id": snapshot["ledger_id"],
            "ledger_snapshot_id": snapshot["snapshot_id"],
            "ledger_snapshot_version": snapshot["version"],
            "ledger_snapshot": _reference_to_dict(ledger_reference),
            "source_e2k_admission_manifest": _reference_to_dict(admission_reference),
            "source_report_id": inference["source_report_id"],
            "source_report_workflow_id": inference["source_report_workflow_id"],
            "source_report_assembly_id": inference["source_report_assembly_id"],
            "source_artifacts": json.loads(json.dumps(inference["source_artifacts"])),
        },
        "source_statement_rewritten": False,
        "scope_or_conflict_changed": False,
        "limitations_boundaries_or_falsification_omitted": False,
        "hypothesis_validation_changed": False,
        "whole_report_generated": False,
        "integrated_report_assembly_authorized": False,
        "research_task_completed": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }


def _validate_packet(packet: Mapping[str, Any]) -> None:
    _validate_schema(packet, "inference_hypothesis_report_packet.schema.json")
    contract = validate_inference_hypothesis_report_contract_snapshot(packet["contract_snapshot"])
    source_pair = packet["source_pair"]
    expected = _expected_report_block(
        pair_id=str(source_pair["pair_id"]),
        inference=source_pair["inference_record"],
        hypothesis=source_pair["hypothesis_record"],
        snapshot={
            "ledger_id": packet["ledger_id"],
            "snapshot_id": packet["expected_report_block"]["provenance"]["ledger_snapshot_id"],
            "version": packet["snapshot_version"],
        },
        ledger_reference=_reference_from_dict(packet["source_ledger_snapshot"]),
        admission_reference=_reference_from_dict(packet["source_admission_manifest"]),
        contract=contract,
    )
    if (
        source_pair["inference_record"]["task_id"] != packet["task_id"]
        or source_pair["hypothesis_record"]["task_id"] != packet["task_id"]
        or packet["expected_report_block"] != expected
        or packet["prohibited_sections"] != contract["prohibited_sections"]
        or packet["required_disclosures"] != contract["required_disclosures"]
    ):
        raise InferenceHypothesisReportConsumptionError("E2l packet policy mapping is invalid")


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
) -> None:
    _validate_schema(
        proposal,
        "inference_hypothesis_report_block_proposal.schema.json",
    )
    false_fields = (
        "pair_or_object_changed",
        "source_statement_rewritten",
        "scope_or_conflict_changed",
        "source_content_omitted",
        "limitations_boundaries_or_falsification_omitted",
        "hypothesis_validation_changed",
        "causal_conclusion_claimed",
        "clinical_claimed",
        "abstract_or_conclusion_claimed",
        "whole_report_or_task_completion_claimed",
    )
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["pair_id"] != packet["source_pair"]["pair_id"]
        or proposal["report_block"] != packet["expected_report_block"]
        or any(proposal[field] for field in false_fields)
    ):
        raise InferenceHypothesisReportConsumptionError(
            "E2l proposal rewrites, promotes, changes, or omits source content"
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
        "pair_id": packet["source_pair"]["pair_id"],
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
    _validate_schema(check, "inference_hypothesis_report_block_check.schema.json")
    _validate_proposal(proposal, packet=packet)
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=str(check["checked_at_utc"]),
    )
    if check != expected:
        raise InferenceHypothesisReportConsumptionError(
            "E2l deterministic check differs from recalculation"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "inference_hypothesis_report_block_review.schema.json")
    dimensions = review["dimension_reviews"]
    judgements = [item["judgement"] for item in dimensions]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["pair_id"] != packet["source_pair"]["pair_id"]
        or review["reviewer_id"] == proposal["proposer_id"]
        or not review["independent_review"]
        or [item["dimension"] for item in dimensions] != contract["review_dimensions"]
        or len({item["dimension"] for item in dimensions}) != len(dimensions)
    ):
        raise InferenceHypothesisReportConsumptionError(
            "E2l review identity, dimensions, or independence is invalid"
        )
    action = review["action"]
    replacement = review["replacement_proposal"]
    if action == "AGREE":
        if any(item != "PASS" for item in judgements) or replacement is not None:
            raise InferenceHypothesisReportConsumptionError(
                "E2l AGREE review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if "CONCERN" not in judgements or "BLOCK" in judgements or replacement is None:
            raise InferenceHypothesisReportConsumptionError(
                "E2l REVISE review requires concern and a full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif "BLOCK" not in judgements or replacement is not None:
        raise InferenceHypothesisReportConsumptionError(
            "E2l BLOCK review requires a blocking dimension"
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
        "inference_hypothesis_report_block_researcher_decision.schema.json",
    )
    action = decision["action"]
    statements = {
        "APPROVE": "I_CONFIRM_THIS_INFERENCE_HYPOTHESIS_REPORT_BLOCK",
        "REVISE": "I_REQUEST_INFERENCE_HYPOTHESIS_REPORT_BLOCK_REVISION",
        "BLOCK": "I_BLOCK_THIS_INFERENCE_HYPOTHESIS_REPORT_BLOCK",
    }
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["pair_id"] != packet["source_pair"]["pair_id"]
        or decision["confirmation_statement"] != statements[action]
    ):
        raise InferenceHypothesisReportConsumptionError(
            "E2l researcher decision identity is invalid"
        )
    confirmations = [bool(decision[field]) for field in _CONFIRMATIONS]
    replacement = decision["replacement_proposal"]
    if action in {"APPROVE", "REVISE"}:
        if not all(confirmations):
            raise InferenceHypothesisReportConsumptionError(
                "E2l positive decision lacks every confirmation"
            )
    elif any(confirmations) or replacement is not None:
        raise InferenceHypothesisReportConsumptionError(
            "E2l BLOCK decision cannot confirm or replace a report block"
        )
    if action == "REVISE":
        if replacement is None:
            raise InferenceHypothesisReportConsumptionError(
                "E2l REVISE decision requires a full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise InferenceHypothesisReportConsumptionError(
            "E2l APPROVE or BLOCK cannot include a replacement"
        )
    if review["action"] == "REVISE" and action == "APPROVE":
        raise InferenceHypothesisReportConsumptionError(
            "Researcher must revise or block an E2l review requiring revision"
        )
    if review["action"] == "BLOCK" and action != "BLOCK":
        raise InferenceHypothesisReportConsumptionError("A blocked E2l review cannot be overridden")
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
    return decision["action"] in {"APPROVE", "REVISE"} and review["action"] != "BLOCK"


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: InferenceHypothesisReportConsumptionStore,
) -> dict[str, Any]:
    approved = status == "READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY"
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
        "capability_id": ("pca.reporting.claim_ledger_inference_hypothesis_consumption"),
        "capability_version": "0.1.0",
        "consumption_id": consumption_id,
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "ledger_id": packet["ledger_id"],
        "source_snapshot_version": packet["snapshot_version"],
        "source_pair_id": packet["source_pair"]["pair_id"],
        "status": status,
        "final_proposal": json.loads(json.dumps(proposal)),
        "inference_hypothesis_report_block": (
            json.loads(json.dumps(proposal["report_block"])) if approved else None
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
        "inference_hypothesis_report_block_created": approved,
        "can_proceed_to_integrated_research_report_assembly": approved,
        "whole_report_generated": False,
        "research_task_completed": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            "This Artifact is one exact inference-hypothesis block, not a complete report.",
            (
                "No current report assembler may consume this block; integrated report "
                "assembly requires a later contract."
            ),
            (
                "The inference remains association-only and the hypothesis remains "
                "UNTESTED, with conflict, uncertainty, falsification, validation, "
                "provenance, and limitations unchanged."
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
        "inference_hypothesis_report_consumption_manifest.schema.json",
    )
    approved = manifest["status"] == "READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY"
    if (
        manifest["inference_hypothesis_report_block_created"] is not approved
        or manifest["can_proceed_to_integrated_research_report_assembly"] is not approved
        or manifest["whole_report_generated"]
        or manifest["research_task_completed"]
        or manifest["abstract_conclusion_authorized"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise InferenceHypothesisReportConsumptionError("E2l terminal gates are inconsistent")
    if approved and (
        manifest["inference_hypothesis_report_block"] != manifest["final_proposal"]["report_block"]
    ):
        raise InferenceHypothesisReportConsumptionError(
            "E2l terminal block differs from the approved proposal"
        )
    if not approved and manifest["inference_hypothesis_report_block"] is not None:
        raise InferenceHypothesisReportConsumptionError(
            "Blocked E2l terminal cannot contain a report block"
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
    pair_id: str,
    ledger_sha256: str,
    contract_snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "task_id": task_id,
                "pair_id": pair_id,
                "ledger_sha256": ledger_sha256,
                "contract_snapshot_sha256": contract_snapshot_sha256,
            }
        )
    ).hexdigest()[:16]
    return f"inference_hypothesis_consumption_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(workflow_id.encode()).hexdigest()[:16]
    return f"inference_hypothesis_consumption_result_{digest}"


def _block_id(*, pair_id: str, ledger_sha256: str) -> str:
    digest = hashlib.sha256(f"{pair_id}:{ledger_sha256}".encode()).hexdigest()[:16]
    return f"inference_hypothesis_block_{digest}"


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": dict(run_state),
        "inference_hypothesis_report_consumption_manifest": dict(manifest),
    }


def _validate_schema(
    payload: Mapping[str, Any],
    schema_name: str,
) -> None:
    project_root = resource_root()
    try:
        schema = json.loads((project_root / "schemas" / schema_name).read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise InferenceHypothesisReportConsumptionError(
            f"E2l payload failed {schema_name}"
        ) from error


__all__ = [
    "InferenceHypothesisReportConsumptionError",
    "InferenceHypothesisReportConsumptionStore",
    "InferenceHypothesisReportConsumptionWorkflow",
]
