"""Audited outcome-level GRADE certainty assessment (E2d2)."""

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
from pca_research_agent.evidence.body_evidence import (
    BodyEvidenceWorkflowStore,
)
from pca_research_agent.evidence.certainty_contracts import (
    EvidenceCertaintyContractError,
    EvidenceCertaintyContractRegistry,
    validate_certainty_contract_snapshot,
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
from pca_research_agent.evidence.synthesis import (
    EvidenceSynthesisWorkflowStore,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SOURCE_WORKFLOW_PATTERN = re.compile(r"^synthesis_[0-9a-f]{16}$")
_SOURCE_RESULT_PATTERN = re.compile(r"^synthesis_result_[0-9a-f]{16}$")
_WORKFLOW_PATTERN = re.compile(r"^certainty_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^certainty_result_[0-9a-f]{16}$")
_CERTAINTY_LEVELS = ("VERY_LOW", "LOW", "MODERATE", "HIGH")
_RATIO_MEASURES = frozenset({"HR", "RR", "OR", "IRR"})
_IDENTITY_MEASURES = frozenset({"RD", "MD", "SMD", "BETA", "CORRELATION"})
_CHECKS = (
    "APPROVED_E2D1_MANIFEST_AND_TERMINAL_EVENT_BOUND",
    "APPROVED_E2D0_MANIFEST_AND_APPLICABILITY_BOUND",
    "EXACT_INCLUDED_PMID_SET_AND_ORDER",
    "ROBINS_E_METHOD_AND_STARTING_POLICY",
    "OUTCOME_LEVEL_TARGET_EXACT",
    "EFFECT_BASIS_EXPLICIT",
    "DECISION_THRESHOLDS_EXPLICIT_OR_STRUCTURED_EXCEPTION",
    "FIVE_DOWNGRADE_DOMAINS_COMPLETE",
    "THREE_UPGRADE_FACTORS_COMPLETE",
    "CERTAINTY_ARITHMETIC_RECALCULATED",
    "PARTICIPANT_OVERLAP_NOT_ASSUMED",
    "PUBLICATION_BIAS_LIMITS_ACKNOWLEDGED",
    "NO_AUTOMATIC_DOMAIN_JUDGEMENT",
    "NO_CAUSAL_CLINICAL_OR_CLAIMLEDGER_CLAIM",
)


class EvidenceCertaintyError(RuntimeError):
    """Raised when E2d2 cannot advance safely."""


class EvidenceCertaintyWorkflowStore:
    """Persist immutable E2d2 stages and terminal results."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "evidence_certainty_packet": "evidence_certainty_packet.json",
        "evidence_certainty_proposal": "evidence_certainty_proposal.json",
        "evidence_certainty_check": "evidence_certainty_check.json",
        "evidence_certainty_review": "evidence_certainty_review.json",
        "evidence_certainty_researcher_decision": (
            "evidence_certainty_researcher_decision.json"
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
            raise EvidenceCertaintyError(
                f"Unsupported certainty stage: {artifact_type}"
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
            raise EvidenceCertaintyError(
                f"Unsupported certainty stage: {artifact_type}"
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
                "Certainty Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Certainty Artifact is empty"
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
                "Certainty Artifact is missing"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "Certainty Artifact integrity failed"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Certainty Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Certainty Artifact path escapes run root"
            )
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        certainty_id = str(manifest["certainty_id"])
        final_directory = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / certainty_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise EvidenceCertaintyError(
                "Certainty index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = (
            final_directory / "evidence_certainty_manifest.json"
        )
        manifest_reference = EvidenceArtifactReference(
            artifact_type="evidence_certainty_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{certainty_id}",
            "task_id": task_id,
            "manifest_id": certainty_id,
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
                    "Existing certainty manifest differs from immutable content"
                )
            self.verify_manifest(manifest)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{certainty_id}.",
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
        certainty_id: str,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(certainty_id):
            raise EvidenceCertaintyError(
                "Invalid certainty result identity"
            )
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / certainty_id
            / "evidence_certainty_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("certainty_id") != certainty_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Certainty manifest identity differs from path"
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
        certainty_id = str(manifest["certainty_id"])
        source = _load_source_synthesis(
            self._root,
            task_id=task_id,
            workflow_id=str(manifest["source_synthesis_workflow_id"]),
            synthesis_id=str(manifest["source_synthesis_id"]),
        )
        expected_sources = [
            _reference_to_dict(source["synthesis_reference"]),
            _reference_to_dict(source["assembly_reference"]),
        ]
        if manifest["source_artifacts"] != expected_sources:
            raise EvidenceArtifactIntegrityError(
                "Certainty sources differ from verified E2d1 and E2d0"
            )
        for raw in [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]:
            self.verify_reference(_reference_from_dict(raw))
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_certainty_packet",
        )
        contract = validate_certainty_contract_snapshot(
            packet["contract_snapshot"]
        )
        if packet != _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        ):
            raise EvidenceArtifactIntegrityError(
                "Certainty packet differs from verified upstream artifacts"
            )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_certainty_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_certainty_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_certainty_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_certainty_researcher_decision",
        )
        _validate_proposal(proposal, packet=packet, contract=contract)
        _validate_check(check, packet=packet, proposal=proposal, contract=contract)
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
        approved = (
            decision["action"] in {"APPROVE", "REVISE"}
            and (
                review["action"] != "BLOCK"
                or decision["action"] == "REVISE"
            )
        )
        expected_status = "CERTAINTY_ASSESSED" if approved else "BLOCKED"
        if (
            manifest["claim_id"] != packet["claim_id"]
            or manifest["target_claim"] != packet["target_claim"]
            or manifest["status"] != expected_status
            or manifest["included_pmids"] != packet["included_pmids"]
            or manifest["final_proposal"] != chosen
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Certainty terminal result differs from verified stages"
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
                "Certainty stage references are incomplete or reordered"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "evidence_certainty_packet": RunStage.EVIDENCE_SYNTHESIS_APPROVED,
            "evidence_certainty_proposal": (
                RunStage.CERTAINTY_ASSESSMENT_PROPOSED
            ),
            "evidence_certainty_check": (
                RunStage.CERTAINTY_ASSESSMENT_CHECKED
            ),
            "evidence_certainty_review": (
                RunStage.CERTAINTY_ASSESSMENT_REVIEWED
            ),
            "evidence_certainty_researcher_decision": (
                RunStage.RESEARCHER_CERTAINTY_DECIDED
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
                event.stage is RunStage.RESEARCHER_CERTAINTY_DECIDED
                and event.outcome is RunEventOutcome.PASS
            )
        )
        if (
            manifest["researcher_decided_at_utc"]
            != decision_event.occurred_at_utc
        ):
            raise EvidenceArtifactIntegrityError(
                "Certainty researcher timestamp differs from event"
            )
        manifest_path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / certainty_id
            / "evidence_certainty_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="evidence_certainty_manifest",
        )
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
                expected_sha256=manifest_reference.sha256,
            )
        state = events.state(task_id=task_id, workflow_id=workflow_id)
        if (
            state.event_count != (6 if require_terminal_event else 5)
            or state.event_log_relative_path
            != manifest["run_event_log_relative_path"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Certainty terminal event chain is incomplete"
            )
        index = _read_json_object(
            self.resolve(str(manifest["artifact_index_relative_path"]))
        )
        expected_files = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
            _reference_to_dict(manifest_reference),
        ]
        if index.get("files") != expected_files:
            raise EvidenceArtifactIntegrityError(
                "Certainty Artifact index differs from terminal bundle"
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
            raise EvidenceCertaintyError(
                "Invalid certainty task or workflow identity"
            )
        return self._root / task_id / "workflows" / workflow_id


class EvidenceCertaintyWorkflow:
    """Assess and review certainty for one approved E2d1 synthesis."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: EvidenceCertaintyContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = EvidenceCertaintyWorkflowStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = (
            contract_registry or EvidenceCertaintyContractRegistry()
        )

    def prepare(
        self,
        *,
        task_id: str,
        synthesis_workflow_id: str,
        synthesis_id: str,
    ) -> dict[str, Any]:
        source = _load_source_synthesis(
            self._root,
            task_id=task_id,
            workflow_id=synthesis_workflow_id,
            synthesis_id=synthesis_id,
        )
        contract = self._registry.contract(
            str(source["synthesis_manifest"]["capability_id"]),
            str(source["synthesis_manifest"]["capability_version"]),
        )
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            synthesis_id=synthesis_id,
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
            artifact_type="evidence_certainty_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EVIDENCE_SYNTHESIS_APPROVED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "CERTAINTY_ASSESSMENT_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "evidence_certainty_packet": packet,
            "proposal_contract": {
                "starting_certainty": packet[
                    "starting_certainty_policy"
                ]["starting_certainty"],
                "downgrade_domains": contract.payload[
                    "downgrade_domains"
                ],
                "upgrade_factors": contract.payload["upgrade_factors"],
                "effect_basis_options": (
                    contract.payload["meta_analysis_effect_bases"]
                    if packet["synthesis_mode"]
                    == "META_ANALYSIS_CANDIDATE"
                    else [contract.payload["structured_effect_basis"]]
                ),
                "automatic_domain_judgement_allowed": False,
                "claimledger_still_closed": True,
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
            artifact_type="evidence_certainty_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CERTAINTY_ASSESSMENT_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        _validate_check(
            check,
            packet=packet,
            proposal=proposal,
            contract=contract,
        )
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_certainty_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CERTAINTY_ASSESSMENT_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "CERTAINTY_SCIENTIFIC_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "evidence_certainty_check": check,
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
            "evidence_certainty_proposal",
            RunStage.CERTAINTY_ASSESSMENT_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_certainty_check",
            RunStage.CERTAINTY_ASSESSMENT_CHECKED,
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
            artifact_type="evidence_certainty_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.CERTAINTY_ASSESSMENT_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "RESEARCHER_CERTAINTY_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "included_pmids": packet["included_pmids"],
                "required_confirmations": [
                    "confirmed_assessment_target",
                    "confirmed_effect_basis",
                    "confirmed_decision_thresholds",
                    "confirmed_domain_judgements",
                    "confirmed_upgrade_factors",
                    "confirmed_final_certainty",
                    "confirmed_no_causal_or_clinical_claim",
                    "confirmed_claimledger_still_closed",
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
        certainty_id = _result_id(workflow_id)
        final_path = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / certainty_id
            / "evidence_certainty_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="evidence_certainty_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal certainty workflow already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                certainty_id=certainty_id,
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
        source = _load_source_synthesis(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_synthesis_workflow_id"],
            synthesis_id=packet["source_synthesis_id"],
        )
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_certainty_proposal",
            RunStage.CERTAINTY_ASSESSMENT_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_certainty_review",
            RunStage.CERTAINTY_ASSESSMENT_REVIEWED,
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
            artifact_type="evidence_certainty_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_CERTAINTY_DECIDED,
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
            source=source,
            proposal=chosen,
            decision=researcher_decision,
            status="CERTAINTY_ASSESSED" if approved else "BLOCKED",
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
            certainty_id=certainty_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_packet_and_contract(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise EvidenceCertaintyError(
                "Invalid certainty workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_certainty_packet",
        )
        source = _load_source_synthesis(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_synthesis_workflow_id"],
            synthesis_id=packet["source_synthesis_id"],
        )
        contract = validate_certainty_contract_snapshot(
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
                "Certainty packet differs from current verified source"
            )
        active = self._registry.contract(
            str(source["synthesis_manifest"]["capability_id"]),
            str(source["synthesis_manifest"]["capability_version"]),
        )
        if (
            active.sha256 != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise EvidenceCertaintyError(
                "Active certainty contract differs from workflow snapshot"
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


def _load_source_synthesis(
    root: Path,
    *,
    task_id: str,
    workflow_id: str,
    synthesis_id: str,
) -> dict[str, Any]:
    if (
        not _TASK_PATTERN.fullmatch(task_id)
        or ".." in task_id
        or not _SOURCE_WORKFLOW_PATTERN.fullmatch(workflow_id)
        or not _SOURCE_RESULT_PATTERN.fullmatch(synthesis_id)
    ):
        raise EvidenceCertaintyError(
            "Invalid E2d1 source identity"
        )
    synthesis_store = EvidenceSynthesisWorkflowStore(root)
    manifest = synthesis_store.load_manifest(
        task_id=task_id,
        workflow_id=workflow_id,
        synthesis_id=synthesis_id,
    )
    if (
        manifest["status"] != "READY_FOR_CERTAINTY_ASSESSMENT"
        or not manifest["body_of_evidence_synthesized"]
        or not manifest["can_proceed_to_certainty_assessment"]
        or manifest["applicability_assessed"]
        or manifest["grade_certainty_assessed"]
        or manifest["can_enter_claim_ledger"]
    ):
        raise EvidenceCertaintyError(
            "E2d1 source is not eligible for certainty assessment"
        )
    synthesis_packet = synthesis_store.load_stage(
        task_id=task_id,
        workflow_id=workflow_id,
        artifact_type="evidence_synthesis_packet",
    )
    synthesis_execution = synthesis_store.load_stage(
        task_id=task_id,
        workflow_id=workflow_id,
        artifact_type="evidence_synthesis_execution",
    )
    synthesis_path = (
        root
        / task_id
        / "workflows"
        / workflow_id
        / "final"
        / synthesis_id
        / "evidence_synthesis_manifest.json"
    )
    synthesis_reference = synthesis_store.reference(
        synthesis_path,
        artifact_type="evidence_synthesis_manifest",
    )
    body_store = BodyEvidenceWorkflowStore(root)
    body_workflow_id = str(manifest["source_body_workflow_id"])
    assembly_id = str(manifest["source_assembly_id"])
    assembly_manifest = body_store.load_manifest(
        task_id=task_id,
        workflow_id=body_workflow_id,
        assembly_id=assembly_id,
    )
    body_packet = body_store.load_stage(
        task_id=task_id,
        workflow_id=body_workflow_id,
        artifact_type="body_evidence_packet",
    )
    assembly_path = (
        root
        / task_id
        / "workflows"
        / body_workflow_id
        / "final"
        / assembly_id
        / "body_evidence_assembly_manifest.json"
    )
    assembly_reference = body_store.reference(
        assembly_path,
        artifact_type="body_evidence_assembly_manifest",
    )
    if (
        assembly_manifest["status"] != "READY_FOR_SYNTHESIS"
        or assembly_manifest["claim_id"] != manifest["claim_id"]
        or assembly_manifest["final_proposal"]["synthesis_plan"][
            "included_pmids"
        ]
        != manifest["included_pmids"]
    ):
        raise EvidenceCertaintyError(
            "E2d0 source does not match the approved E2d1 synthesis"
        )
    return {
        "synthesis_manifest": manifest,
        "synthesis_packet": synthesis_packet,
        "synthesis_execution": synthesis_execution,
        "synthesis_reference": synthesis_reference,
        "assembly_manifest": assembly_manifest,
        "body_packet": body_packet,
        "assembly_reference": assembly_reference,
    }


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    synthesis = source["synthesis_manifest"]
    assembly = source["assembly_manifest"]
    proposal = assembly["final_proposal"]
    included = synthesis["included_pmids"]
    proposal_by_pmid = {
        item["pmid"]: item for item in proposal["records"]
    }
    source_by_pmid = {
        item["pmid"]: item for item in source["body_packet"]["records"]
    }
    study_context = []
    applicability_context = []
    methods = []
    per_study_information = []
    for pmid in included:
        record = proposal_by_pmid[pmid]
        source_record = source_by_pmid[pmid]
        method = {
            "method_id": source_record["method_id"],
            "method_version": source_record["method_version"],
        }
        methods.append(method)
        study_context.append(
            {
                "pmid": pmid,
                **method,
                "final_risk_of_bias": source_record[
                    "final_risk_of_bias_record"
                ],
                "effect": {
                    key: record[key]
                    for key in (
                        "effect_measure",
                        "estimate",
                        "lower_ci",
                        "upper_ci",
                        "ci_level",
                        "adjustment_status",
                        "effect_direction",
                    )
                },
                "sample_size": record["sample_size"],
                "event_count": record["event_count"],
                "evidence_span_ids": record["evidence_span_ids"],
            }
        )
        applicability_context.append(
            {
                "pmid": pmid,
                "dimensions": json.loads(
                    json.dumps(record["applicability"])
                ),
            }
        )
        per_study_information.append(
            {
                "pmid": pmid,
                "sample_size": record["sample_size"],
                "event_count": record["event_count"],
            }
        )
    unique_methods = {
        (item["method_id"], item["method_version"]) for item in methods
    }
    contract = validate_certainty_contract_snapshot(contract_snapshot)
    supported = {
        (item["method_id"], item["method_version"]): item
        for item in contract["supported_appraisal_methods"]
    }
    if len(unique_methods) != 1 or next(iter(unique_methods)) not in supported:
        raise EvidenceCertaintyError(
            "E2d2 v0.1 supports only one complete ROBINS-E method batch"
        )
    policy = supported[next(iter(unique_methods))]
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "workflow_id": workflow_id,
        "claim_id": synthesis["claim_id"],
        "target_claim": synthesis["target_claim"],
        "source_synthesis_workflow_id": synthesis["workflow_id"],
        "source_synthesis_id": synthesis["synthesis_id"],
        "source_synthesis_reference": _reference_to_dict(
            source["synthesis_reference"]
        ),
        "source_assembly_reference": _reference_to_dict(
            source["assembly_reference"]
        ),
        "synthesis_target": json.loads(
            json.dumps(proposal["synthesis_target"])
        ),
        "synthesis_mode": synthesis["mode"],
        "included_pmids": included,
        "synthesis_execution": json.loads(
            json.dumps(source["synthesis_execution"])
        ),
        "final_interpretation": json.loads(
            json.dumps(synthesis["final_interpretation"])
        ),
        "starting_certainty_policy": {
            "study_design_family": "OBSERVATIONAL_EXPOSURE",
            "appraisal_method_id": policy["method_id"],
            "appraisal_method_version": policy["method_version"],
            "starting_certainty": policy["starting_certainty"],
            "starting_policy": policy["starting_policy"],
            "observational_design_already_accounted_for": True,
            "automatic_additional_risk_of_bias_downgrade": False,
        },
        "study_context": study_context,
        "applicability_context": applicability_context,
        "missing_evidence_context": {
            "systematic_search_coverage_established": False,
            "trial_registry_coverage_established": False,
            "unpublished_evidence_coverage_established": False,
            "small_study_effect_test_performed": source[
                "synthesis_execution"
            ]["qc"]["small_study_effect_test_performed"],
            "participant_overlap_resolved": False,
            "information_size_status": "NOT_ESTABLISHED",
            "unique_participant_count": None,
            "per_study_information": per_study_information,
            "absence_of_test_automatically_forces_downgrade": False,
        },
        "contract_snapshot": json.loads(json.dumps(contract_snapshot)),
        "trust_boundary": "VERIFIED_UPSTREAM_ARTIFACTS_ONLY",
    }


def _validate_packet(packet: Mapping[str, Any]) -> None:
    _validate_schema(packet, "evidence_certainty_packet.schema.json")
    contract = validate_certainty_contract_snapshot(
        packet["contract_snapshot"]
    )
    if (
        [item["pmid"] for item in packet["study_context"]]
        != packet["included_pmids"]
        or [item["pmid"] for item in packet["applicability_context"]]
        != packet["included_pmids"]
        or packet["synthesis_execution"]["included_pmids"]
        != packet["included_pmids"]
        or packet["starting_certainty_policy"]["starting_certainty"]
        != "LOW"
        or not packet["starting_certainty_policy"][
            "observational_design_already_accounted_for"
        ]
        or packet["starting_certainty_policy"][
            "automatic_additional_risk_of_bias_downgrade"
        ]
        or packet["missing_evidence_context"][
            "participant_overlap_resolved"
        ]
        or packet["missing_evidence_context"]["unique_participant_count"]
        is not None
        or packet["missing_evidence_context"][
            "information_size_status"
        ]
        != "NOT_ESTABLISHED"
    ):
        raise EvidenceCertaintyError(
            "Certainty packet identity or safety facts are invalid"
        )
    supported = {
        (item["method_id"], item["method_version"])
        for item in contract["supported_appraisal_methods"]
    }
    methods = {
        (item["method_id"], item["method_version"])
        for item in packet["study_context"]
    }
    if len(methods) != 1 or not methods.issubset(supported):
        raise EvidenceCertaintyError(
            "Certainty packet contains an unsupported appraisal method"
        )


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        proposal,
        "evidence_certainty_proposal.schema.json",
    )
    policy = packet["starting_certainty_policy"]
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["claim_id"] != packet["claim_id"]
        or proposal["assessment_target"] != packet["synthesis_target"]
        or proposal["included_pmids"] != packet["included_pmids"]
        or proposal["starting_certainty"]
        != policy["starting_certainty"]
        or proposal["starting_policy"] != policy["starting_policy"]
        or proposal["causal_conclusion_claimed"]
        or proposal["clinical_recommendation_claimed"]
        or proposal["claim_ledger_admission_claimed"]
    ):
        raise EvidenceCertaintyError(
            "Certainty proposal identity, starting policy, or boundary is invalid"
        )
    _validate_effect_basis_and_thresholds(proposal, packet, contract)
    allowed_spans = _allowed_spans(packet)
    allowed_pmids = set(packet["included_pmids"])
    downgrades = proposal["downgrade_assessments"]
    if [item.get("domain") for item in downgrades] != contract[
        "downgrade_domains"
    ]:
        raise EvidenceCertaintyError(
            "Certainty proposal must contain all five ordered GRADE domains"
        )
    downgrade_values = contract["downgrade_values"]
    for item in downgrades:
        if (
            item.get("judgement") not in downgrade_values
            or item.get("downgrade")
            != downgrade_values[item["judgement"]]
            or not isinstance(item.get("rationale"), str)
            or not item["rationale"].strip()
            or not _valid_pmid_list(
                item.get("evidence_pmids"),
                allowed_pmids,
                require_nonempty=True,
            )
            or not _valid_span_list(item.get("evidence_span_ids"), allowed_spans)
        ):
            raise EvidenceCertaintyError(
                "A GRADE downgrade domain is incomplete or inconsistent"
            )
    risk = downgrades[0]
    if risk.get("observational_design_double_downgraded") is not False:
        raise EvidenceCertaintyError(
            "Risk of bias cannot double-downgrade observational design"
        )
    upgrades = proposal["upgrade_assessments"]
    if [item.get("factor") for item in upgrades] != contract[
        "upgrade_factors"
    ]:
        raise EvidenceCertaintyError(
            "Certainty proposal must contain all three ordered upgrade factors"
        )
    upgrade_values = contract["upgrade_values"]
    for item in upgrades:
        if (
            item.get("judgement") not in upgrade_values
            or item.get("upgrade") != upgrade_values[item["judgement"]]
            or not isinstance(item.get("rationale"), str)
            or not item["rationale"].strip()
            or not _valid_pmid_list(
                item.get("evidence_pmids"),
                allowed_pmids,
                require_nonempty=item.get("upgrade", 0) > 0,
            )
            or not _valid_span_list(item.get("evidence_span_ids"), allowed_spans)
        ):
            raise EvidenceCertaintyError(
                "A GRADE upgrade factor is incomplete or inconsistent"
            )
        if (
            item["factor"] != "LARGE_EFFECT"
            and item["judgement"] == "UPGRADE_TWO"
        ):
            raise EvidenceCertaintyError(
                "Only the large-effect factor can upgrade by two levels"
            )
        if (
            item["factor"]
            in {"DOSE_RESPONSE", "OPPOSING_PLAUSIBLE_CONFOUNDING"}
            and item["upgrade"] > 0
            and not item["evidence_span_ids"]
        ):
            raise EvidenceCertaintyError(
                "Non-numeric upgrading requires exact source evidence spans"
            )
    large_eligible = _large_effect_eligibility(proposal, packet, contract)
    if upgrades[0]["upgrade"] > large_eligible["maximum_upgrade"]:
        raise EvidenceCertaintyError(
            "Large-effect upgrade exceeds the verified confidence interval"
        )
    total_downgrade = sum(item["downgrade"] for item in downgrades)
    total_upgrade = sum(item["upgrade"] for item in upgrades)
    if total_downgrade > 0 and total_upgrade > 0:
        raise EvidenceCertaintyError(
            "Project safety policy forbids upgrading after any downgrade"
        )
    expected = _certainty_calculation(
        starting_certainty=str(proposal["starting_certainty"]),
        total_downgrade=total_downgrade,
        total_upgrade=total_upgrade,
    )
    if (
        proposal["calculation"] != expected
        or proposal["final_certainty"] != expected["final_certainty"]
    ):
        raise EvidenceCertaintyError(
            "Certainty arithmetic differs from deterministic calculation"
        )
    missing = proposal["missing_evidence_acknowledgement"]
    if missing != {
        "participant_overlap_unresolved_acknowledged": True,
        "information_size_not_established_acknowledged": True,
        "systematic_search_limits_acknowledged": True,
        "publication_bias_test_not_performed_acknowledged": True,
        "absence_of_test_not_used_as_automatic_downgrade": True,
    }:
        raise EvidenceCertaintyError(
            "Missing-evidence limitations are not fully acknowledged"
        )
    facts = _effect_interval_facts(proposal, packet)
    imprecision = next(
        item
        for item in downgrades
        if item["domain"] == "IMPRECISION"
    )
    if (
        facts["status"] == "CALCULATED"
        and facts["crosses_both_important_effect_thresholds"]
        and imprecision["judgement"] == "NOT_SERIOUS"
    ):
        raise EvidenceCertaintyError(
            "NOT_SERIOUS imprecision contradicts an interval spanning both "
            "important-effect directions"
        )


def _validate_effect_basis_and_thresholds(
    proposal: Mapping[str, Any],
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    basis = proposal["effect_basis"]
    thresholds = proposal["decision_thresholds"]
    if not isinstance(basis, dict) or not isinstance(thresholds, dict):
        raise EvidenceCertaintyError(
            "Effect basis and thresholds must be structured objects"
        )
    if packet["synthesis_mode"] == "META_ANALYSIS_CANDIDATE":
        name = basis.get("basis")
        if name not in contract["meta_analysis_effect_bases"]:
            raise EvidenceCertaintyError(
                "Meta-analysis certainty requires one explicit reported model"
            )
        meta_key = (
            "common_effect"
            if name == "COMMON_EFFECT_INVERSE_VARIANCE"
            else "random_effects"
        )
        model = packet["synthesis_execution"]["meta_analysis"][meta_key]
        expected_basis = {
            "basis": name,
            "effect_measure": packet["synthesis_execution"][
                "effect_measure"
            ],
            "estimate": model["estimate"],
            "lower_ci": model["lower_ci"],
            "upper_ci": model["upper_ci"],
            "rationale": basis.get("rationale"),
            "e2d1_primary_model_rewritten": False,
        }
        if (
            basis != expected_basis
            or not isinstance(basis.get("rationale"), str)
            or not basis["rationale"].strip()
        ):
            raise EvidenceCertaintyError(
                "Selected effect basis differs from the exact E2d1 model output"
            )
        measure = str(basis["effect_measure"])
        null_value = 1.0 if measure in _RATIO_MEASURES else 0.0
        required = {
            "status",
            "effect_measure",
            "scale",
            "lower_important_effect",
            "null_value",
            "upper_important_effect",
            "rationale",
        }
        if set(thresholds) != required or thresholds["status"] != "DEFINED":
            raise EvidenceCertaintyError(
                "Meta-analysis certainty requires explicit decision thresholds"
            )
        lower = thresholds["lower_important_effect"]
        upper = thresholds["upper_important_effect"]
        if (
            thresholds["effect_measure"] != measure
            or thresholds["scale"] != "NATURAL_EFFECT_SCALE"
            or thresholds["null_value"] != null_value
            or isinstance(lower, bool)
            or not isinstance(lower, (int, float))
            or isinstance(upper, bool)
            or not isinstance(upper, (int, float))
            or not lower < null_value < upper
            or not isinstance(thresholds["rationale"], str)
            or not thresholds["rationale"].strip()
        ):
            raise EvidenceCertaintyError(
                "Decision thresholds are not valid on the natural effect scale"
            )
    else:
        if basis != {
            "basis": contract["structured_effect_basis"],
            "rationale": basis.get("rationale"),
            "e2d1_primary_model_rewritten": False,
        } or not isinstance(basis.get("rationale"), str) or not basis[
            "rationale"
        ].strip():
            raise EvidenceCertaintyError(
                "Structured synthesis requires the structured effect basis"
            )
        if (
            set(thresholds) != {"status", "rationale"}
            or thresholds["status"]
            != "NOT_APPLICABLE_MIXED_OR_UNPOOLED"
            or not isinstance(thresholds["rationale"], str)
            or not thresholds["rationale"].strip()
        ):
            raise EvidenceCertaintyError(
                "Structured threshold exception must be explicit and justified"
            )


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(check, "evidence_certainty_check.schema.json")
    _validate_proposal(proposal, packet=packet, contract=contract)
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        contract=contract,
        checked_at_utc=check["checked_at_utc"],
    )
    if check != expected:
        raise EvidenceCertaintyError(
            "Certainty deterministic check differs from recalculation"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "evidence_certainty_review.schema.json")
    dimensions = review["dimension_reviews"]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["claim_id"] != packet["claim_id"]
        or review["reviewer_id"] == proposal["assessor_id"]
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
        raise EvidenceCertaintyError(
            "Certainty review identity or dimension set is invalid"
        )
    judgements = [item["judgement"] for item in dimensions]
    replacement = review["replacement_proposal"]
    action = review["action"]
    if action == "AGREE":
        if replacement is not None or any(
            item != "PASS" for item in judgements
        ):
            raise EvidenceCertaintyError(
                "AGREE review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if (
            replacement is None
            or "CONCERN" not in judgements
            or "BLOCK" in judgements
        ):
            raise EvidenceCertaintyError(
                "REVISE review requires concern and a full replacement"
            )
        _validate_proposal(replacement, packet=packet, contract=contract)
    elif replacement is not None or "BLOCK" not in judgements:
        raise EvidenceCertaintyError(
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
        "evidence_certainty_researcher_decision.schema.json",
    )
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["claim_id"] != packet["claim_id"]
    ):
        raise EvidenceCertaintyError(
            "Researcher certainty decision identity is invalid"
        )
    action = decision["action"]
    statements = {
        "APPROVE": "I_CONFIRM_THIS_GRADE_CERTAINTY_ASSESSMENT",
        "REVISE": "I_REQUEST_GRADE_CERTAINTY_REVISION",
        "BLOCK": "I_BLOCK_THIS_GRADE_CERTAINTY_ASSESSMENT",
    }
    if decision["confirmation_statement"] != statements[action]:
        raise EvidenceCertaintyError(
            "Researcher certainty confirmation statement is invalid"
        )
    confirmation_fields = (
        "confirmed_assessment_target",
        "confirmed_effect_basis",
        "confirmed_decision_thresholds",
        "confirmed_domain_judgements",
        "confirmed_upgrade_factors",
        "confirmed_final_certainty",
        "confirmed_no_causal_or_clinical_claim",
        "confirmed_claimledger_still_closed",
    )
    replacement = decision["replacement_proposal"]
    if action in {"APPROVE", "REVISE"}:
        if (
            decision["confirmed_pmids"] != packet["included_pmids"]
            or not all(decision[field] for field in confirmation_fields)
        ):
            raise EvidenceCertaintyError(
                "Positive researcher certainty decision lacks confirmations"
            )
    elif (
        decision["confirmed_pmids"]
        or any(decision[field] for field in confirmation_fields)
        or replacement is not None
    ):
        raise EvidenceCertaintyError(
            "BLOCK researcher decision cannot confirm certainty"
        )
    if action == "APPROVE":
        if review["action"] == "BLOCK" or replacement is not None:
            raise EvidenceCertaintyError(
                "Researcher cannot directly approve a blocked review"
            )
    elif action == "REVISE":
        if replacement is None:
            raise EvidenceCertaintyError(
                "REVISE researcher decision requires a full replacement"
            )
        _validate_proposal(replacement, packet=packet, contract=contract)
    elif replacement is not None:
        raise EvidenceCertaintyError(
            "BLOCK researcher decision cannot include a replacement"
        )


def _check_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
    checked_at_utc: str | None = None,
) -> dict[str, Any]:
    del contract
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "claim_id": packet["claim_id"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "included_pmids": packet["included_pmids"],
        "calculated_final_certainty": proposal["calculation"][
            "final_certainty"
        ],
        "effect_interval_facts": _effect_interval_facts(
            proposal,
            packet,
        ),
        "large_effect_eligibility": _large_effect_eligibility(
            proposal,
            packet,
            validate_certainty_contract_snapshot(
                packet["contract_snapshot"]
            ),
        ),
        "checked_at_utc": checked_at_utc or datetime.now(UTC).isoformat(),
    }


def _effect_interval_facts(
    proposal: Mapping[str, Any],
    packet: Mapping[str, Any],
) -> dict[str, Any]:
    if packet["synthesis_mode"] != "META_ANALYSIS_CANDIDATE":
        return {
            "status": "NOT_CALCULABLE_NO_POOLED_INTERVAL",
            "crosses_null": None,
            "crosses_lower_important_effect_threshold": None,
            "crosses_upper_important_effect_threshold": None,
            "crosses_both_important_effect_thresholds": None,
        }
    basis = proposal["effect_basis"]
    thresholds = proposal["decision_thresholds"]
    lower_ci = basis["lower_ci"]
    upper_ci = basis["upper_ci"]
    null = thresholds["null_value"]
    lower_threshold = thresholds["lower_important_effect"]
    upper_threshold = thresholds["upper_important_effect"]
    return {
        "status": "CALCULATED",
        "crosses_null": lower_ci <= null <= upper_ci,
        "crosses_lower_important_effect_threshold": (
            lower_ci <= lower_threshold <= upper_ci
        ),
        "crosses_upper_important_effect_threshold": (
            lower_ci <= upper_threshold <= upper_ci
        ),
        "crosses_both_important_effect_thresholds": (
            lower_ci <= lower_threshold and upper_ci >= upper_threshold
        ),
    }


def _large_effect_eligibility(
    proposal: Mapping[str, Any],
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    if packet["synthesis_mode"] != "META_ANALYSIS_CANDIDATE":
        return {
            "status": "NOT_ELIGIBLE_NO_POOLED_RATIO_INTERVAL",
            "maximum_upgrade": 0,
            "reason": "Structured synthesis has no selected pooled ratio interval.",
        }
    basis = proposal["effect_basis"]
    if basis["effect_measure"] not in _RATIO_MEASURES:
        return {
            "status": "NOT_ELIGIBLE_NON_RATIO_MEASURE",
            "maximum_upgrade": 0,
            "reason": "The selected effect is not a ratio measure.",
        }
    thresholds = contract["project_safety_policy"][
        "large_effect_ratio_thresholds"
    ]
    lower = basis["lower_ci"]
    upper = basis["upper_ci"]
    maximum = 0
    if (
        lower > thresholds["two_levels_above"]
        or upper < thresholds["two_levels_below"]
    ):
        maximum = 2
    elif (
        lower > thresholds["one_level_above"]
        or upper < thresholds["one_level_below"]
    ):
        maximum = 1
    return {
        "status": "ELIGIBLE" if maximum else "NOT_ELIGIBLE_INTERVAL",
        "maximum_upgrade": maximum,
        "reason": (
            "Maximum upgrade is derived from the entire selected confidence "
            "interval, not the point estimate."
        ),
    }


def _certainty_calculation(
    *,
    starting_certainty: str,
    total_downgrade: int,
    total_upgrade: int,
) -> dict[str, Any]:
    try:
        starting_score = _CERTAINTY_LEVELS.index(starting_certainty)
    except ValueError as error:
        raise EvidenceCertaintyError(
            "Unknown starting certainty"
        ) from error
    final_score = min(
        len(_CERTAINTY_LEVELS) - 1,
        max(0, starting_score - total_downgrade + total_upgrade),
    )
    return {
        "starting_certainty": starting_certainty,
        "starting_score": starting_score,
        "total_downgrade": total_downgrade,
        "total_upgrade": total_upgrade,
        "final_score": final_score,
        "final_certainty": _CERTAINTY_LEVELS[final_score],
    }


def _allowed_spans(packet: Mapping[str, Any]) -> set[str]:
    spans: set[str] = set()
    for item in packet["study_context"]:
        spans.update(item["evidence_span_ids"])
    for record in packet["applicability_context"]:
        for dimension in record["dimensions"]:
            spans.update(dimension["evidence_span_ids"])
    return spans


def _valid_span_list(value: Any, allowed: set[str]) -> bool:
    return (
        isinstance(value, list)
        and len(value) == len(set(value))
        and all(isinstance(item, str) and item in allowed for item in value)
    )


def _valid_pmid_list(
    value: Any,
    allowed: set[str],
    *,
    require_nonempty: bool,
) -> bool:
    return (
        isinstance(value, list)
        and (bool(value) or not require_nonempty)
        and len(value) == len(set(value))
        and all(isinstance(item, str) and item in allowed for item in value)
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


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    source: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: EvidenceCertaintyWorkflowStore,
) -> dict[str, Any]:
    approved = status == "CERTAINTY_ASSESSED"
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
    certainty_id = _result_id(str(packet["workflow_id"]))
    manifest = {
        "schema_version": "1.0.0",
        "capability_id": "pca.evidence.grade_certainty_assessment",
        "capability_version": "0.1.0",
        "certainty_id": certainty_id,
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "claim_id": packet["claim_id"],
        "target_claim": packet["target_claim"],
        "source_synthesis_workflow_id": packet[
            "source_synthesis_workflow_id"
        ],
        "source_synthesis_id": packet["source_synthesis_id"],
        "status": status,
        "included_pmids": packet["included_pmids"],
        "final_proposal": proposal,
        "source_artifacts": [
            _reference_to_dict(source["synthesis_reference"]),
            _reference_to_dict(source["assembly_reference"]),
        ],
        "stage_artifacts": stage_artifacts,
        "artifact_index_relative_path": (
            Path(packet["task_id"])
            / "workflows"
            / packet["workflow_id"]
            / "final"
            / certainty_id
            / "artifact_index.json"
        ).as_posix(),
        "run_event_log_relative_path": event_log_relative_path,
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": researcher_decided_at_utc,
        "body_of_evidence_synthesized": True,
        "applicability_assessed": approved,
        "grade_certainty_assessed": approved,
        "can_proceed_to_claim_ledger_admission": approved,
        "can_enter_claim_ledger": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            (
                "GRADE certainty is an outcome-level judgement and does not "
                "authorize a causal conclusion or clinical recommendation."
            ),
            (
                "Participant overlap and unique information size were not "
                "established; per-study counts were not summed as unique."
            ),
            (
                "ClaimLedger admission remains a separate future gate."
            ),
        ],
    }
    _validate_manifest_semantics(manifest)
    return manifest


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    _validate_schema(
        manifest,
        "evidence_certainty_manifest.schema.json",
    )
    approved = manifest["status"] == "CERTAINTY_ASSESSED"
    if (
        manifest["applicability_assessed"] is not approved
        or manifest["grade_certainty_assessed"] is not approved
        or manifest["can_proceed_to_claim_ledger_admission"] is not approved
        or manifest["can_enter_claim_ledger"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise EvidenceCertaintyError(
            "Certainty manifest scientific gates are inconsistent"
        )


def _workflow_id(
    *,
    task_id: str,
    synthesis_id: str,
    snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        f"{task_id}:{synthesis_id}:{snapshot_sha256}".encode()
    ).hexdigest()[:16]
    return f"certainty_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(
        f"{workflow_id}:result".encode()
    ).hexdigest()[:16]
    return f"certainty_result_{digest}"


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": run_state,
        "evidence_certainty_manifest": manifest,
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
        raise EvidenceCertaintyError(
            f"Certainty payload failed {schema_name}"
        ) from error
    except EvidenceCertaintyContractError as error:
        raise EvidenceCertaintyError(
            "Certainty contract snapshot is invalid"
        ) from error
