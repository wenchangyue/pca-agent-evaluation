"""Audited cross-source inference and hypothesis admission (E2k)."""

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
from pca_research_agent.inference.contracts import (
    CrossSourceInferenceContractError,
    CrossSourceInferenceContractRegistry,
    validate_cross_source_inference_contract_snapshot,
)
from pca_research_agent.reporting.combined_research_report_assembly import (
    CombinedResearchReportAssemblyStore,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_WORKFLOW_PATTERN = re.compile(r"^cross_source_inference_admission_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^cross_source_inference_admission_result_[0-9a-f]{16}$")
_PROHIBITED_ASSERTION = re.compile(
    r"(?:\b(?:causes?|caused|causing|drives?|driven|leads?\s+to|led\s+to|"
    r"results?\s+in|resulted\s+in|mediates?|mediated|prevents?|prevented|"
    r"treats?|treated|cures?|proves?|proven|demonstrates?\s+that|"
    r"establishes?\s+that|recommend(?:ed|s)?)\b|"
    r"导致|驱动|引起|造成|证明|证实|推荐治疗|应该治疗|可用于治疗|改善生存)",
    re.IGNORECASE,
)
_CHECKS = (
    "APPROVED_E2J_TERMINAL_REVERIFIED",
    "SOURCE_LEDGER_IS_LATEST_AT_ADMISSION",
    "EXACT_CONTENT_UNIT_IDENTITIES_RETAINED",
    "EVIDENCE_AND_ANALYSIS_STATEMENTS_BOTH_SELECTED",
    "SOURCE_STATEMENTS_NOT_REWRITTEN",
    "SOURCE_SCOPE_UNITS_COMPLETE",
    "SELECTED_BLOCK_LIMITATIONS_COMPLETE",
    "SELECTED_ANALYSIS_BOUNDARIES_COMPLETE",
    "CONFLICT_CLASSIFICATION_AND_REFERENCES_VALID",
    "INFERENCE_LABELED_AGENT_DERIVED",
    "INFERENCE_SCOPE_INTERSECTION_OR_NARROWER",
    "HYPOTHESIS_LABELED_UNTESTED_AND_SEPARATE",
    "FALSIFICATION_CONDITIONS_PRESENT",
    "INDEPENDENT_OR_FUNCTIONAL_VALIDATION_PLANNED",
    "NO_PROHIBITED_CAUSAL_OR_CLINICAL_ASSERTION",
    "NO_ABSTRACT_CONCLUSION_OR_TASK_COMPLETION",
)
_CONFIRMATIONS = (
    "confirmed_exact_source_statements",
    "confirmed_cross_source_support",
    "confirmed_scope_not_broadened",
    "confirmed_conflicts_visible",
    "confirmed_all_source_limitations_and_boundaries",
    "confirmed_inference_is_agent_derived",
    "confirmed_hypothesis_is_untested",
    "confirmed_falsification_and_validation_plan",
    "confirmed_no_causal_or_clinical_upgrade",
    "confirmed_no_abstract_conclusion_or_task_completion",
)


class CrossSourceInferenceAdmissionError(RuntimeError):
    """Raised when E2k cannot advance safely."""


class CrossSourceInferenceAdmissionStore:
    """Persist immutable E2k stages and terminal bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "cross_source_inference_admission_packet": ("cross_source_inference_admission_packet.json"),
        "cross_source_inference_proposal": "cross_source_inference_proposal.json",
        "cross_source_inference_check": "cross_source_inference_check.json",
        "cross_source_inference_review": "cross_source_inference_review.json",
        "cross_source_inference_researcher_decision": (
            "cross_source_inference_researcher_decision.json"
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
            raise CrossSourceInferenceAdmissionError(
                f"Unsupported E2k stage: {artifact_type}"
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
            raise CrossSourceInferenceAdmissionError(
                f"Unsupported E2k stage: {artifact_type}"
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
            raise EvidenceArtifactIntegrityError("E2k Artifact is outside run root or missing")
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError("E2k Artifact is empty")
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
            raise EvidenceArtifactIntegrityError("E2k Artifact is missing")
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError("E2k Artifact integrity failed")
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError("E2k Artifact path must be relative")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError("E2k Artifact path escapes run root")
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        admission_id = str(manifest["admission_id"])
        final_directory = self.workflow_directory(task_id, workflow_id) / "final" / admission_id
        expected_index_path = (
            (final_directory / "artifact_index.json").relative_to(self._root).as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index_path:
            raise CrossSourceInferenceAdmissionError(
                "E2k Artifact index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = final_directory / "cross_source_inference_admission_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="cross_source_inference_admission_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        indexed = [*manifest["source_artifacts"], *manifest["stage_artifacts"]]
        if manifest["ledger_snapshot"] is not None:
            indexed.append(manifest["ledger_snapshot"])
        index = _artifact_index(
            manifest=manifest,
            files=[*indexed, _reference_to_dict(manifest_reference)],
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)
        if final_directory.exists():
            if not manifest_path.is_file() or manifest_path.read_bytes() != content:
                raise EvidenceArtifactIntegrityError("Existing E2k terminal manifest differs")
            self.verify_manifest(manifest)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(tempfile.mkdtemp(prefix=f".{admission_id}.", dir=final_directory.parent))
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
        require_terminal_event: bool = True,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(admission_id):
            raise CrossSourceInferenceAdmissionError("Invalid E2k result identity")
        path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
            / "cross_source_inference_admission_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("admission_id") != admission_id
        ):
            raise EvidenceArtifactIntegrityError("E2k terminal manifest identity differs from path")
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
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_admission_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_researcher_decision",
        )
        source = _load_verified_source(
            self._root,
            task_id=task_id,
            report_workflow_id=str(packet["source_report_workflow_id"]),
            assembly_id=str(packet["source_report_assembly_id"]),
        )
        contract = validate_cross_source_inference_contract_snapshot(packet["contract_snapshot"])
        expected_packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        )
        active = CrossSourceInferenceContractRegistry().contract()
        if (
            packet != expected_packet
            or active.payload != contract
            or active.sha256 != packet["contract_snapshot"]["contract_sha256"]
        ):
            raise EvidenceArtifactIntegrityError("E2k packet, source, or active contract differs")
        _validate_proposal(proposal, packet=packet)
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(review, packet=packet, proposal=proposal, contract=contract)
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
        admitted = _is_admitted(review=review, decision=decision)
        expected_status = "INFERENCE_HYPOTHESIS_ADMITTED" if admitted else "BLOCKED"
        if (
            manifest["status"] != expected_status
            or manifest["final_proposal"] != chosen
            or manifest["pair_id"] != packet["pair_id"]
            or manifest["source_report_id"] != packet["source_report_id"]
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
            or manifest["source_artifacts"] != _source_artifacts(packet)
        ):
            raise EvidenceArtifactIntegrityError(
                "E2k terminal outcome differs from reviewed stages"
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
                "E2k stage Artifact list is incomplete or reordered"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "cross_source_inference_admission_packet": RunStage.CROSS_SOURCE_REPORT_VERIFIED,
            "cross_source_inference_proposal": RunStage.CROSS_SOURCE_INFERENCE_PROPOSED,
            "cross_source_inference_check": RunStage.CROSS_SOURCE_INFERENCE_CHECKED,
            "cross_source_inference_review": RunStage.CROSS_SOURCE_INFERENCE_REVIEWED,
            "cross_source_inference_researcher_decision": (
                RunStage.RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED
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
            if event.stage is RunStage.RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED
            and event.outcome is RunEventOutcome.PASS
        )
        if manifest["researcher_decided_at_utc"] != decision_event.occurred_at_utc:
            raise EvidenceArtifactIntegrityError("E2k researcher timestamp differs from the event")
        if admitted:
            inference_record, hypothesis_record = _claim_records(
                packet=packet,
                proposal=chosen,
                decision=decision,
                admitted_at_utc=decision_event.occurred_at_utc,
            )
            if (
                manifest["inference_record"] != inference_record
                or manifest["hypothesis_record"] != hypothesis_record
            ):
                raise EvidenceArtifactIntegrityError(
                    "E2k ClaimLedger pair differs from reviewed content"
                )
            ledger_reference = _reference_from_dict(manifest["ledger_snapshot"])
            snapshot = ClaimLedgerStore(self._root).load_reference(ledger_reference)
            if snapshot["previous_snapshot"] != packet["source_ledger_snapshot"] or snapshot[
                "entries"
            ][-2:] != [inference_record, hypothesis_record]:
                raise EvidenceArtifactIntegrityError(
                    "E2k pair was not atomically appended after the source ledger"
                )
        elif any(
            manifest[field] is not None
            for field in ("inference_record", "hypothesis_record", "ledger_snapshot")
        ):
            raise EvidenceArtifactIntegrityError("Blocked E2k admission created ledger content")
        manifest_path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / str(manifest["admission_id"])
            / "cross_source_inference_admission_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="cross_source_inference_admission_manifest",
        )
        indexed = [*manifest["source_artifacts"], *manifest["stage_artifacts"]]
        if manifest["ledger_snapshot"] is not None:
            indexed.append(manifest["ledger_snapshot"])
        expected_index = _artifact_index(
            manifest=manifest,
            files=[*indexed, _reference_to_dict(manifest_reference)],
        )
        actual_index = _read_json_object(
            self.resolve(str(manifest["artifact_index_relative_path"]))
        )
        if actual_index != expected_index:
            raise EvidenceArtifactIntegrityError("E2k Artifact index is invalid")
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
            raise CrossSourceInferenceAdmissionError("Invalid E2k workflow identity")
        resolved = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not resolved.is_relative_to(self._root):
            raise CrossSourceInferenceAdmissionError("E2k workflow path escapes run root")
        return resolved


class CrossSourceInferenceAdmissionWorkflow:
    """Admit one source-bound inference and one separate untested hypothesis."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: CrossSourceInferenceContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = CrossSourceInferenceAdmissionStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = contract_registry or CrossSourceInferenceContractRegistry()
        self._ledger = ClaimLedgerStore(self._root)

    def prepare(
        self,
        *,
        task_id: str,
        source_report_workflow_id: str,
        source_report_assembly_id: str,
    ) -> dict[str, Any]:
        source = _load_verified_source(
            self._root,
            task_id=task_id,
            report_workflow_id=source_report_workflow_id,
            assembly_id=source_report_assembly_id,
        )
        contract = self._registry.contract()
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            source=source,
            snapshot_sha256=str(snapshot["snapshot_sha256"]),
        )
        admission_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / admission_id
            / "cross_source_inference_admission_manifest.json"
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
        _require_source_ledger_latest(self._root, task_id=task_id, source=source)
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
            artifact_type="cross_source_inference_admission_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CROSS_SOURCE_REPORT_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "CROSS_SOURCE_INFERENCE_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "pair_id": packet["pair_id"],
            "run_state": state.to_dict(),
            "cross_source_inference_admission_packet": packet,
            "proposal_contract": {
                "source_object_types": contract.payload["source_object_types"],
                "record_types": contract.payload["admitted_record_types"],
                "minimum_evidence_statement_units": 1,
                "minimum_analysis_statement_units": 1,
                "claim_strength": "ASSOCIATION_LEVEL",
                "causal_clinical_abstract_or_task_completion_allowed": False,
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
        _require_packet_ledger_latest(self._root, packet)
        _validate_proposal(proposal, packet=packet)
        proposal_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CROSS_SOURCE_INFERENCE_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(check, packet=packet, proposal=proposal)
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CROSS_SOURCE_INFERENCE_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "CROSS_SOURCE_INFERENCE_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "cross_source_inference_check": check,
        }

    def finalize_review(
        self,
        *,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, contract = self._load_packet_and_contract(task_id, workflow_id)
        _require_packet_ledger_latest(self._root, packet)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "cross_source_inference_proposal",
            RunStage.CROSS_SOURCE_INFERENCE_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "cross_source_inference_check",
            RunStage.CROSS_SOURCE_INFERENCE_CHECKED,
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
            artifact_type="cross_source_inference_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CROSS_SOURCE_INFERENCE_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_reference.sha256,
        )
        return {
            "status": "RESEARCHER_CROSS_SOURCE_INFERENCE_DECISION_REQUIRED",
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
            / "cross_source_inference_admission_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="cross_source_inference_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal E2k admission already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                admission_id=admission_id,
                require_terminal_event=False,
            )
            manifest_reference = self._store.reference(
                final_path,
                artifact_type="cross_source_inference_admission_manifest",
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if manifest["status"] == "INFERENCE_HYPOTHESIS_ADMITTED"
                    else RunStage.BLOCKED
                ),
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
        packet, contract = self._load_packet_and_contract(task_id, workflow_id)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "cross_source_inference_proposal",
            RunStage.CROSS_SOURCE_INFERENCE_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "cross_source_inference_review",
            RunStage.CROSS_SOURCE_INFERENCE_REVIEWED,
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
            artifact_type="cross_source_inference_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_CROSS_SOURCE_INFERENCE_DECIDED,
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
        inference_record = None
        hypothesis_record = None
        ledger_reference = None
        if admitted:
            inference_record, hypothesis_record = _claim_records(
                packet=packet,
                proposal=chosen,
                decision=researcher_decision,
                admitted_at_utc=decision_event.occurred_at_utc,
            )
            _, ledger_reference = self._ledger.append_many(
                task_id=task_id,
                entries=[inference_record, hypothesis_record],
                expected_latest_reference=_reference_from_dict(packet["source_ledger_snapshot"]),
            )
        manifest = _manifest_payload(
            packet=packet,
            proposal=chosen,
            decision=researcher_decision,
            admitted=admitted,
            inference_record=inference_record,
            hypothesis_record=hypothesis_record,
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
            raise CrossSourceInferenceAdmissionError("Invalid E2k workflow identity")
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="cross_source_inference_admission_packet",
        )
        source = _load_verified_source(
            self._root,
            task_id=task_id,
            report_workflow_id=str(packet["source_report_workflow_id"]),
            assembly_id=str(packet["source_report_assembly_id"]),
        )
        contract = validate_cross_source_inference_contract_snapshot(packet["contract_snapshot"])
        expected = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        )
        active = self._registry.contract()
        if packet != expected:
            raise EvidenceArtifactIntegrityError(
                "E2k packet differs from the current verified E2j source"
            )
        if (
            active.sha256 != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise CrossSourceInferenceAdmissionError(
                "Active E2k contract differs from workflow snapshot"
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


def _load_verified_source(
    root: Path,
    *,
    task_id: str,
    report_workflow_id: str,
    assembly_id: str,
) -> dict[str, Any]:
    store = CombinedResearchReportAssemblyStore(root)
    manifest = store.load_manifest(
        task_id=task_id,
        workflow_id=report_workflow_id,
        assembly_id=assembly_id,
    )
    report = manifest["research_report"]
    if (
        manifest["status"] != "COMBINED_REPORT_APPROVED"
        or report is None
        or report["report_kind"] != "EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT"
        or report["report_status"] != "PARTIAL"
        or report["inference_or_hypothesis_authorized"]
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2k requires an approved, non-inferential E2j partial report"
        )
    manifest_path = (
        store.resolve(str(manifest["artifact_index_relative_path"])).parent
        / "combined_research_report_manifest.json"
    )
    manifest_reference = store.reference(
        manifest_path,
        artifact_type="combined_research_report_manifest",
    )
    report_reference = _reference_from_dict(manifest["report_json_artifact"])
    report_path = store.verify_reference(report_reference)
    if _read_json_object(report_path) != report:
        raise EvidenceArtifactIntegrityError("E2j report JSON differs from its terminal manifest")
    units = report["content_units"]
    statements = [
        unit
        for unit in units
        if unit["content_kind"] in {"EVIDENCE_STATEMENT", "ANALYSIS_STATEMENT"}
        and unit["source_kind"] in {"EVIDENCE", "ANALYSIS"}
        and unit["scientific_claim"]
    ]
    scopes = [
        unit
        for unit in units
        if unit["content_kind"] in {"EVIDENCE_SCOPE", "ANALYSIS_SCOPE"}
        and unit["source_kind"] in {"EVIDENCE", "ANALYSIS"}
    ]
    limitations = [
        unit
        for unit in units
        if unit["content_kind"] == "LIMITATION" and unit["source_kind"] in {"EVIDENCE", "ANALYSIS"}
    ]
    boundaries = [
        unit
        for unit in units
        if unit["content_kind"] == "CLAIM_BOUNDARY" and unit["source_kind"] == "ANALYSIS"
    ]
    conflict_contexts = [
        unit
        for unit in units
        if unit["content_kind"] == "EVIDENCE_PATTERN" and unit["source_kind"] == "EVIDENCE"
    ]
    if (
        not any(unit["source_kind"] == "EVIDENCE" for unit in statements)
        or not any(unit["source_kind"] == "ANALYSIS" for unit in statements)
        or not any(unit["source_kind"] == "EVIDENCE" for unit in scopes)
        or not any(unit["source_kind"] == "ANALYSIS" for unit in scopes)
        or not conflict_contexts
        or not limitations
        or not boundaries
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2j report lacks the content units required for bounded inference"
        )
    return {
        "manifest": manifest,
        "report": report,
        "manifest_reference": _reference_to_dict(manifest_reference),
        "report_reference": _reference_to_dict(report_reference),
        "ledger_reference": json.loads(json.dumps(report["source_ledger"]["artifact"])),
        "statements": json.loads(json.dumps(statements)),
        "scopes": json.loads(json.dumps(scopes)),
        "conflict_contexts": json.loads(json.dumps(conflict_contexts)),
        "limitations": json.loads(json.dumps(limitations)),
        "boundaries": json.loads(json.dumps(boundaries)),
    }


def _require_source_ledger_latest(
    root: Path,
    *,
    task_id: str,
    source: Mapping[str, Any],
) -> None:
    latest = ClaimLedgerStore(root).latest(task_id=task_id)
    if latest is None or _reference_to_dict(latest[1]) != source["ledger_reference"]:
        raise CrossSourceInferenceAdmissionError(
            "E2k source report is not bound to the latest ClaimLedger snapshot"
        )


def _require_packet_ledger_latest(root: Path, packet: Mapping[str, Any]) -> None:
    latest = ClaimLedgerStore(root).latest(task_id=str(packet["task_id"]))
    if latest is None or _reference_to_dict(latest[1]) != packet["source_ledger_snapshot"]:
        raise CrossSourceInferenceAdmissionError(
            "ClaimLedger advanced during E2k; restart from a new E2j report"
        )


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "workflow_id": workflow_id,
        "pair_id": _pair_id(workflow_id),
        "source_report_id": source["manifest"]["report_id"],
        "source_report_workflow_id": source["manifest"]["workflow_id"],
        "source_report_assembly_id": source["manifest"]["assembly_id"],
        "source_report_manifest_artifact": source["manifest_reference"],
        "source_report_json_artifact": source["report_reference"],
        "source_ledger_snapshot": source["ledger_reference"],
        "eligible_statement_content_units": source["statements"],
        "eligible_scope_content_units": source["scopes"],
        "source_conflict_context_content_units": source["conflict_contexts"],
        "required_limitation_content_units": source["limitations"],
        "required_boundary_content_units": source["boundaries"],
        "contract_snapshot": json.loads(json.dumps(contract_snapshot)),
        "trust_boundary": "LATEST_VERIFIED_APPROVED_E2J_CONTENT_UNITS_ONLY",
    }


def _validate_packet(
    packet: Mapping[str, Any],
    *,
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(packet, "cross_source_inference_admission_packet.schema.json")
    statements = packet["eligible_statement_content_units"]
    scopes = packet["eligible_scope_content_units"]
    all_units = [
        *statements,
        *scopes,
        *packet["source_conflict_context_content_units"],
        *packet["required_limitation_content_units"],
        *packet["required_boundary_content_units"],
    ]
    if (
        packet["pair_id"] != _pair_id(str(packet["workflow_id"]))
        or packet["source_report_manifest_artifact"]["artifact_type"]
        != "combined_research_report_manifest"
        or packet["source_report_json_artifact"]["artifact_type"] != "combined_research_report"
        or packet["source_ledger_snapshot"]["artifact_type"] != "claim_ledger_snapshot"
        or len({unit["content_unit_id"] for unit in all_units}) != len(all_units)
        or not any(unit["source_kind"] == "EVIDENCE" for unit in statements)
        or not any(unit["source_kind"] == "ANALYSIS" for unit in statements)
        or not any(unit["source_kind"] == "EVIDENCE" for unit in scopes)
        or not any(unit["source_kind"] == "ANALYSIS" for unit in scopes)
        or contract["admitted_record_types"] != ["INFERENCE", "HYPOTHESIS"]
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2k packet identity, content units, or policy is invalid"
        )


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
) -> None:
    _validate_schema(proposal, "cross_source_inference_proposal.schema.json")
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["pair_id"] != packet["pair_id"]
        or proposal["source_statements_rewritten"]
        or proposal["scope_broadened"]
        or proposal["limitations_or_boundaries_omitted"]
        or proposal["causal_upgrade_claimed"]
        or proposal["clinical_claimed"]
        or proposal["abstract_or_conclusion_claimed"]
        or proposal["task_completion_claimed"]
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2k proposal identity or fixed safety declarations are invalid"
        )
    statement_map = {
        unit["content_unit_id"]: unit for unit in packet["eligible_statement_content_units"]
    }
    selected_ids = proposal["selected_statement_content_unit_ids"]
    try:
        selected = [statement_map[content_id] for content_id in selected_ids]
    except KeyError as error:
        raise CrossSourceInferenceAdmissionError(
            "E2k proposal selects a non-source statement"
        ) from error
    source_order = [
        unit["content_unit_id"]
        for unit in packet["eligible_statement_content_units"]
        if unit["content_unit_id"] in set(selected_ids)
    ]
    if (
        selected_ids != source_order
        or not any(unit["source_kind"] == "EVIDENCE" for unit in selected)
        or not any(unit["source_kind"] == "ANALYSIS" for unit in selected)
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2k proposal must select both evidence and analysis statements"
        )
    selected_blocks = {unit["report_block_id"] for unit in selected}
    expected_scope_ids = [
        unit["content_unit_id"]
        for unit in packet["eligible_scope_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    expected_limitation_ids = [
        unit["content_unit_id"]
        for unit in packet["required_limitation_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    expected_boundary_ids = [
        unit["content_unit_id"]
        for unit in packet["required_boundary_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    selected_conflict_contexts = [
        unit
        for unit in packet["source_conflict_context_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    if (
        proposal["selected_scope_content_unit_ids"] != expected_scope_ids
        or proposal["selected_limitation_content_unit_ids"] != expected_limitation_ids
        or proposal["selected_boundary_content_unit_ids"] != expected_boundary_ids
        or not selected_conflict_contexts
        or not expected_boundary_ids
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2k proposal omits source scope, limitations, or analysis boundaries"
        )
    inference = proposal["agent_derived_inference"]
    hypothesis = proposal["testable_hypothesis"]
    if (
        inference["scope"] != hypothesis["scope"]
        or inference["scope"].get("scope_basis_content_unit_ids") != expected_scope_ids
    ):
        raise CrossSourceInferenceAdmissionError(
            "Inference and hypothesis scopes must be identical and source-bound"
        )
    _validate_conflict(inference["conflict_assessment"], selected_ids)
    _validate_conflict(hypothesis["conflict_assessment"], selected_ids)
    if inference["conflict_assessment"] != hypothesis["conflict_assessment"]:
        raise CrossSourceInferenceAdmissionError(
            "Hypothesis cannot hide or change the inference conflict assessment"
        )
    source_patterns = {unit["text"] for unit in selected_conflict_contexts}
    if source_patterns.intersection({"MIXED_EVIDENCE", "INSUFFICIENT_EVIDENCE"}) and (
        inference["conflict_assessment"]["status"] == "NO_CONFLICT_IDENTIFIED"
    ):
        raise CrossSourceInferenceAdmissionError(
            "Upstream mixed or insufficient evidence cannot be labeled no conflict"
        )
    validation_types = {item["validation_type"] for item in hypothesis["validation_plan"]}
    if not validation_types.intersection(
        {"INDEPENDENT_COHORT", "FUNCTIONAL_EXPERIMENT", "PERTURBATION"}
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2k hypothesis lacks independent or functional validation"
        )
    screened_text = "\n".join(
        [
            inference["statement"],
            hypothesis["statement"],
            hypothesis["testable_prediction"],
        ]
    )
    if _PROHIBITED_ASSERTION.search(screened_text):
        raise CrossSourceInferenceAdmissionError(
            "E2k proposal contains a prohibited causal or clinical assertion"
        )


def _validate_conflict(
    conflict: Mapping[str, Any],
    selected_ids: list[str],
) -> None:
    supporting = conflict["supporting_content_unit_ids"]
    contradicting = conflict["contradicting_content_unit_ids"]
    unresolved = conflict["unresolved_content_unit_ids"]
    if (
        set(supporting).intersection(contradicting)
        or set(supporting).intersection(unresolved)
        or set(contradicting).intersection(unresolved)
        or set(supporting).union(contradicting).union(unresolved) != set(selected_ids)
    ):
        raise CrossSourceInferenceAdmissionError(
            "Conflict assessment must classify every selected statement once"
        )
    if conflict["status"] == "NO_CONFLICT_IDENTIFIED" and (contradicting or unresolved):
        raise CrossSourceInferenceAdmissionError(
            "No-conflict assessment cannot contain contradicting statements"
        )
    if conflict["status"] == "MIXED_OR_DISCORDANT" and not contradicting:
        raise CrossSourceInferenceAdmissionError(
            "Mixed assessment requires a contradicting statement"
        )
    if conflict["status"] == "UNRESOLVED" and not unresolved:
        raise CrossSourceInferenceAdmissionError(
            "Unresolved assessment requires an unresolved statement"
        )


def _check_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    checked_at_utc: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "pair_id": packet["pair_id"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "source_report_sha256": packet["source_report_json_artifact"]["sha256"],
        "source_ledger_sha256": packet["source_ledger_snapshot"]["sha256"],
        "selected_statement_content_unit_ids": proposal["selected_statement_content_unit_ids"],
        "selected_scope_content_unit_ids": proposal["selected_scope_content_unit_ids"],
        "selected_limitation_content_unit_ids": proposal["selected_limitation_content_unit_ids"],
        "selected_boundary_content_unit_ids": proposal["selected_boundary_content_unit_ids"],
        "proposal_sha256": _sha256(_canonical_json_bytes(proposal)),
        "causal_language_screen": "PASS_NO_PROHIBITED_ASSERTION",
        "checked_at_utc": checked_at_utc or datetime.now(UTC).isoformat(),
    }


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> None:
    _validate_schema(check, "cross_source_inference_check.schema.json")
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=str(check["checked_at_utc"]),
    )
    if check != expected:
        raise CrossSourceInferenceAdmissionError(
            "E2k deterministic check differs from source and proposal"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "cross_source_inference_review.schema.json")
    dimensions = review["dimension_reviews"]
    judgements = [item["judgement"] for item in dimensions]
    action = review["action"]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["pair_id"] != packet["pair_id"]
        or review["reviewer_id"] == proposal["proposer_id"]
        or [item["dimension"] for item in dimensions] != contract["review_dimensions"]
        or len({item["dimension"] for item in dimensions}) != len(dimensions)
    ):
        raise CrossSourceInferenceAdmissionError("E2k review identity or independence is invalid")
    replacement = review["replacement_proposal"]
    if action == "AGREE":
        if any(item != "PASS" for item in judgements) or replacement is not None:
            raise CrossSourceInferenceAdmissionError("E2k AGREE review must contain only PASS")
    elif action == "REVISE":
        if (
            not any(item == "CONCERN" for item in judgements)
            or any(item == "BLOCK" for item in judgements)
            or replacement is None
        ):
            raise CrossSourceInferenceAdmissionError(
                "E2k REVISE review requires a concern and replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif not any(item == "BLOCK" for item in judgements) or replacement is not None:
        raise CrossSourceInferenceAdmissionError(
            "E2k BLOCK review requires a blocking judgement and no replacement"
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
        "cross_source_inference_researcher_decision.schema.json",
    )
    expected_statement = {
        "APPROVE": "I_APPROVE_THIS_CROSS_SOURCE_INFERENCE_AND_HYPOTHESIS_ADMISSION",
        "REVISE": "I_REQUEST_CROSS_SOURCE_INFERENCE_REVISION",
        "BLOCK": "I_BLOCK_THIS_CROSS_SOURCE_INFERENCE_ADMISSION",
    }[decision["action"]]
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["pair_id"] != packet["pair_id"]
        or decision["confirmation_statement"] != expected_statement
    ):
        raise CrossSourceInferenceAdmissionError("E2k researcher decision identity is invalid")
    if decision["action"] in {"APPROVE", "REVISE"} and not all(
        decision[field] for field in _CONFIRMATIONS
    ):
        raise CrossSourceInferenceAdmissionError(
            "E2k admission requires every researcher confirmation"
        )
    replacement = decision["replacement_proposal"]
    if decision["action"] == "REVISE":
        if replacement is None:
            raise CrossSourceInferenceAdmissionError("E2k researcher REVISE requires a replacement")
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise CrossSourceInferenceAdmissionError(
            "E2k APPROVE or BLOCK cannot include a replacement"
        )
    if review["action"] == "REVISE" and decision["action"] == "APPROVE":
        raise CrossSourceInferenceAdmissionError("Reviewer REVISE cannot be directly approved")
    if review["action"] == "BLOCK" and decision["action"] != "BLOCK":
        raise CrossSourceInferenceAdmissionError("Reviewer BLOCK cannot be overridden")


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
    return decision["action"] in {"APPROVE", "REVISE"} and review["action"] != "BLOCK"


def _claim_records(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    admitted_at_utc: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    source_statements = _select_units(
        packet["eligible_statement_content_units"],
        proposal["selected_statement_content_unit_ids"],
    )
    source_scopes = _select_units(
        packet["eligible_scope_content_units"],
        proposal["selected_scope_content_unit_ids"],
    )
    selected_blocks = {unit["report_block_id"] for unit in source_statements}
    source_conflict_contexts = [
        json.loads(json.dumps(unit))
        for unit in packet["source_conflict_context_content_units"]
        if unit["report_block_id"] in selected_blocks
    ]
    source_limitations = _select_units(
        packet["required_limitation_content_units"],
        proposal["selected_limitation_content_unit_ids"],
    )
    source_boundaries = _select_units(
        packet["required_boundary_content_units"],
        proposal["selected_boundary_content_unit_ids"],
    )
    source_artifacts = _source_artifacts(packet)
    inference = proposal["agent_derived_inference"]
    hypothesis = proposal["testable_hypothesis"]
    common = {
        "schema_version": "1.0.0",
        "revision": 1,
        "status": "ACTIVE",
        "task_id": packet["task_id"],
        "pair_id": packet["pair_id"],
        "scope_relation": "INTERSECTION_OR_NARROWER",
        "source_statements": source_statements,
        "source_scope_content_units": source_scopes,
        "source_conflict_context_content_units": source_conflict_contexts,
        "source_limitation_content_units": source_limitations,
        "source_boundary_content_units": source_boundaries,
        "source_report_id": packet["source_report_id"],
        "source_report_workflow_id": packet["source_report_workflow_id"],
        "source_report_assembly_id": packet["source_report_assembly_id"],
        "source_artifacts": source_artifacts,
        "researcher_id": decision["researcher_id"],
        "admitted_at_utc": admitted_at_utc,
        "association_only": True,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "abstract_conclusion_eligible": False,
        "task_completion_authorized": False,
    }
    inference_record = {
        **common,
        "record_id": _record_id(
            workflow_id=str(packet["workflow_id"]),
            record_type="INFERENCE",
            proposal=proposal,
        ),
        "claim_id": _claim_id(str(packet["pair_id"]), "INFERENCE"),
        "claim_record_type": "INFERENCE",
        "source_object_type": "AGENT_DERIVED_INFERENCE",
        "statement": inference["statement"],
        "scope": json.loads(json.dumps(inference["scope"])),
        "claim_strength": "ASSOCIATION_LEVEL",
        "conflict_assessment": json.loads(json.dumps(inference["conflict_assessment"])),
        "limitations": json.loads(json.dumps(inference["limitations"])),
        "falsification_conditions": json.loads(json.dumps(inference["falsification_conditions"])),
        "uncertainty_statement": inference["uncertainty_statement"],
    }
    hypothesis_record = {
        **common,
        "record_id": _record_id(
            workflow_id=str(packet["workflow_id"]),
            record_type="HYPOTHESIS",
            proposal=proposal,
        ),
        "claim_id": _claim_id(str(packet["pair_id"]), "HYPOTHESIS"),
        "claim_record_type": "HYPOTHESIS",
        "source_object_type": "TESTABLE_HYPOTHESIS",
        "statement": hypothesis["statement"],
        "scope": json.loads(json.dumps(hypothesis["scope"])),
        "hypothesis_status": "UNTESTED",
        "rationale_inference_record_id": inference_record["record_id"],
        "testable_prediction": hypothesis["testable_prediction"],
        "conflict_assessment": json.loads(json.dumps(hypothesis["conflict_assessment"])),
        "limitations": json.loads(json.dumps(hypothesis["limitations"])),
        "falsification_conditions": json.loads(json.dumps(hypothesis["falsification_conditions"])),
        "validation_plan": json.loads(json.dumps(hypothesis["validation_plan"])),
    }
    return inference_record, hypothesis_record


def _select_units(
    units: list[Mapping[str, Any]],
    selected_ids: list[str],
) -> list[dict[str, Any]]:
    selected = set(selected_ids)
    result = [json.loads(json.dumps(unit)) for unit in units if unit["content_unit_id"] in selected]
    if [unit["content_unit_id"] for unit in result] != selected_ids:
        raise CrossSourceInferenceAdmissionError(
            "Selected E2k content-unit order differs from the source report"
        )
    return result


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    admitted: bool,
    inference_record: Mapping[str, Any] | None,
    hypothesis_record: Mapping[str, Any] | None,
    ledger_reference: EvidenceArtifactReference | None,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: CrossSourceInferenceAdmissionStore,
) -> dict[str, Any]:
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
        "capability_id": "pca.claim_ledger.cross_source_inference_admission",
        "capability_version": "0.1.0",
        "admission_id": admission_id,
        "workflow_id": packet["workflow_id"],
        "pair_id": packet["pair_id"],
        "task_id": packet["task_id"],
        "source_report_id": packet["source_report_id"],
        "source_report_workflow_id": packet["source_report_workflow_id"],
        "source_report_assembly_id": packet["source_report_assembly_id"],
        "status": "INFERENCE_HYPOTHESIS_ADMITTED" if admitted else "BLOCKED",
        "final_proposal": json.loads(json.dumps(proposal)),
        "inference_record": (
            json.loads(json.dumps(inference_record)) if inference_record is not None else None
        ),
        "hypothesis_record": (
            json.loads(json.dumps(hypothesis_record)) if hypothesis_record is not None else None
        ),
        "ledger_snapshot": (
            _reference_to_dict(ledger_reference) if ledger_reference is not None else None
        ),
        "source_artifacts": _source_artifacts(packet),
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
        "atomic_pair_admitted": admitted,
        "can_proceed_to_inference_report_consumption": admitted,
        "complete_research_report_generated": False,
        "can_mark_research_task_complete": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            "The inference is Agent-derived and association-level, not source-reported fact.",
            "The hypothesis is untested and requires the recorded falsification and validation plan.",
            "No causal, clinical, abstract-conclusion, or ResearchTask-completion permission is granted.",
        ],
    }
    _validate_manifest_semantics(manifest)
    return manifest


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    _validate_schema(
        manifest,
        "cross_source_inference_admission_manifest.schema.json",
    )
    admitted = manifest["status"] == "INFERENCE_HYPOTHESIS_ADMITTED"
    if (
        manifest["atomic_pair_admitted"] is not admitted
        or manifest["can_proceed_to_inference_report_consumption"] is not admitted
        or manifest["complete_research_report_generated"]
        or manifest["can_mark_research_task_complete"]
        or manifest["abstract_conclusion_authorized"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise CrossSourceInferenceAdmissionError("E2k terminal scientific permissions conflict")


def _source_artifacts(packet: Mapping[str, Any]) -> list[dict[str, Any]]:
    return json.loads(
        json.dumps(
            [
                packet["source_report_manifest_artifact"],
                packet["source_report_json_artifact"],
                packet["source_ledger_snapshot"],
            ]
        )
    )


def _artifact_index(
    *,
    manifest: Mapping[str, Any],
    files: list[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": f"index_{manifest['admission_id']}",
        "task_id": manifest["task_id"],
        "manifest_id": manifest["admission_id"],
        "created_at_utc": manifest["researcher_decided_at_utc"],
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
        },
        "files": json.loads(json.dumps(files)),
    }


def _workflow_id(
    *,
    task_id: str,
    source: Mapping[str, Any],
    snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "task_id": task_id,
                "source_report_id": source["manifest"]["report_id"],
                "source_report_manifest_sha256": source["manifest_reference"]["sha256"],
                "source_report_sha256": source["report_reference"]["sha256"],
                "source_ledger_sha256": source["ledger_reference"]["sha256"],
                "contract_snapshot_sha256": snapshot_sha256,
            }
        )
    ).hexdigest()[:16]
    return f"cross_source_inference_admission_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(f"{workflow_id}:result".encode()).hexdigest()[:16]
    return f"cross_source_inference_admission_result_{digest}"


def _pair_id(workflow_id: str) -> str:
    digest = hashlib.sha256(f"{workflow_id}:pair".encode()).hexdigest()[:16]
    return f"inference_hypothesis_pair_{digest}"


def _claim_id(pair_id: str, record_type: str) -> str:
    digest = hashlib.sha256(f"{pair_id}:{record_type}:claim".encode()).hexdigest()[:16]
    return f"claim_{digest}"


def _record_id(
    *,
    workflow_id: str,
    record_type: str,
    proposal: Mapping[str, Any],
) -> str:
    digest = hashlib.sha256(
        b"|".join(
            [
                workflow_id.encode(),
                record_type.encode(),
                _canonical_json_bytes(proposal),
            ]
        )
    ).hexdigest()[:16]
    return f"claim_record_{digest}"


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "workflow_id": manifest["workflow_id"],
        "pair_id": manifest["pair_id"],
        "admission_id": manifest["admission_id"],
        "run_state": run_state,
        "cross_source_inference_admission_manifest": manifest,
    }


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    project_root = resource_root()
    try:
        schema = json.loads((project_root / "schemas" / schema_name).read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise CrossSourceInferenceAdmissionError(f"E2k payload failed {schema_name}") from error


__all__ = [
    "CrossSourceInferenceAdmissionError",
    "CrossSourceInferenceAdmissionStore",
    "CrossSourceInferenceAdmissionWorkflow",
    "CrossSourceInferenceContractError",
]
