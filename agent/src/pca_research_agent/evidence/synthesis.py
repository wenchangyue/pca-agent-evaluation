"""Audited body-of-evidence synthesis execution (E2d1)."""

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
from typing import Any, ClassVar, Protocol

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.artifacts import (
    SENSITIVE_FIELD_NAMES,
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.body_evidence import (
    BodyEvidenceWorkflowStore,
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
from pca_research_agent.evidence.synthesis_contracts import (
    EvidenceSynthesisContractError,
    EvidenceSynthesisContractRegistry,
    validate_contract_snapshot,
)
from pca_research_agent.evidence.synthesis_engine import (
    MetaforSynthesisRunner,
    SynthesisEngineError,
    verify_meta_execution,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SOURCE_WORKFLOW_PATTERN = re.compile(r"^body_[0-9a-f]{16}$")
_SOURCE_RESULT_PATTERN = re.compile(r"^body_result_[0-9a-f]{16}$")
_WORKFLOW_PATTERN = re.compile(r"^synthesis_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^synthesis_result_[0-9a-f]{16}$")
_CHECKS = (
    "APPROVED_E2D0_MANIFEST_AND_TERMINAL_EVENT_BOUND",
    "EXACT_INCLUDED_PMID_SET_AND_ORDER",
    "EXECUTION_ARTIFACT_INTEGRITY",
    "EFFECT_VALUES_RESTATED_EXACTLY",
    "STUDY_SUMMARIES_USE_SOURCE_SPANS",
    "PAIRED_MODELS_NOT_AUTOMATICALLY_SELECTED",
    "HETEROGENEITY_BOUNDARY_PRESERVED",
    "NO_SIGNIFICANCE_VOTE_COUNTING",
    "NO_PREMATURE_CERTAINTY_OR_CAUSAL_CLAIM",
    "CONCLUSION_BOUNDARY_RECORDED",
)
_FORBIDDEN_MAJORITY_PHRASES = (
    "majority of studies",
    "most studies",
    "statistically significant studies",
    "多数研究",
    "大多数研究",
)


class EvidenceSynthesisError(RuntimeError):
    """Raised when E2d1 cannot advance safely."""


class SynthesisRunner(Protocol):
    def run(
        self,
        records: list[Mapping[str, Any]],
        *,
        effect_measure: str,
    ) -> dict[str, Any]: ...


class EvidenceSynthesisWorkflowStore:
    """Persist immutable E2d1 stages and terminal results."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "evidence_synthesis_packet": "evidence_synthesis_packet.json",
        "evidence_synthesis_execution": "evidence_synthesis_execution.json",
        "evidence_synthesis_interpretation": (
            "evidence_synthesis_interpretation.json"
        ),
        "evidence_synthesis_check": "evidence_synthesis_check.json",
        "evidence_synthesis_review": "evidence_synthesis_review.json",
        "evidence_synthesis_researcher_decision": (
            "evidence_synthesis_researcher_decision.json"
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
            schema = self._STAGE_SCHEMAS[artifact_type]
        except KeyError as error:
            raise EvidenceSynthesisError(
                f"Unsupported synthesis stage: {artifact_type}"
            ) from error
        _validate_schema(payload, schema)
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
            schema = self._STAGE_SCHEMAS[artifact_type]
        except KeyError as error:
            raise EvidenceSynthesisError(
                f"Unsupported synthesis stage: {artifact_type}"
            ) from error
        payload = _read_json_object(
            self._workflow_directory(task_id, workflow_id) / filename
        )
        _validate_schema(payload, schema)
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
                "Synthesis Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Synthesis Artifact is empty"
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
                "Synthesis Artifact is missing"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError(
                "Synthesis Artifact integrity failed"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Synthesis Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Synthesis Artifact path escapes run root"
            )
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        synthesis_id = str(manifest["synthesis_id"])
        final_directory = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / synthesis_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise EvidenceSynthesisError(
                "Synthesis index path differs from identity"
            )
        content = _canonical_json_bytes(manifest)
        _reject_credentials(content)
        manifest_path = final_directory / "evidence_synthesis_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="evidence_synthesis_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type="application/json",
        )
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{synthesis_id}",
            "task_id": task_id,
            "manifest_id": synthesis_id,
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
                    "Existing synthesis manifest differs from immutable "
                    "content"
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
                prefix=f".{synthesis_id}.",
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
        synthesis_id: str,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(synthesis_id):
            raise EvidenceSynthesisError(
                "Invalid synthesis result identity"
            )
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / synthesis_id
            / "evidence_synthesis_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("synthesis_id") != synthesis_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Synthesis manifest identity differs from path"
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
        synthesis_id = str(manifest["synthesis_id"])
        source = _load_source_assembly(
            self._root,
            task_id=task_id,
            workflow_id=str(manifest["source_body_workflow_id"]),
            assembly_id=str(manifest["source_assembly_id"]),
        )
        expected_source = _reference_to_dict(source["reference"])
        if manifest["source_artifacts"] != [expected_source]:
            raise EvidenceArtifactIntegrityError(
                "Synthesis source reference differs from verified E2d0"
            )
        for raw in [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]:
            self.verify_reference(_reference_from_dict(raw))
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_packet",
        )
        contract = validate_contract_snapshot(
            packet["contract_snapshot"]
        )
        expected_packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
        )
        if packet != expected_packet:
            raise EvidenceArtifactIntegrityError(
                "Synthesis packet differs from verified source"
            )
        execution = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_execution",
        )
        interpretation = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_interpretation",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_researcher_decision",
        )
        _validate_execution(execution, packet=packet, contract=contract)
        _validate_interpretation(
            interpretation,
            packet=packet,
            execution=execution,
        )
        _validate_check(
            check,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
        )
        _validate_review(
            review,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
            contract=contract,
        )
        _validate_researcher_decision(
            decision,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
            review=review,
        )
        chosen = _chosen_interpretation(
            interpretation=interpretation,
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
            "READY_FOR_CERTAINTY_ASSESSMENT"
            if approved
            else "BLOCKED"
        )
        if (
            manifest["claim_id"] != packet["claim_id"]
            or manifest["target_claim"] != packet["target_claim"]
            or manifest["status"] != expected_status
            or manifest["mode"] != packet["synthesis_mode"]
            or manifest["included_pmids"] != packet["included_pmids"]
            or manifest["final_interpretation"] != chosen
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Synthesis terminal result differs from verified stages"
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
                "Synthesis stage references are incomplete or reordered"
            )
        events = RunEventStore(self._root)
        stage_map = {
            "evidence_synthesis_packet": (
                RunStage.BODY_EVIDENCE_ASSEMBLY_APPROVED
            ),
            "evidence_synthesis_execution": (
                RunStage.EVIDENCE_SYNTHESIS_EXECUTED
            ),
            "evidence_synthesis_interpretation": (
                RunStage.SYNTHESIS_INTERPRETATION_PROPOSED
            ),
            "evidence_synthesis_check": (
                RunStage.SYNTHESIS_INTERPRETATION_CHECKED
            ),
            "evidence_synthesis_review": RunStage.SYNTHESIS_REVIEWED,
            "evidence_synthesis_researcher_decision": (
                RunStage.RESEARCHER_SYNTHESIS_DECIDED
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
                event.stage is RunStage.RESEARCHER_SYNTHESIS_DECIDED
                and event.outcome is RunEventOutcome.PASS
            )
        )
        if (
            manifest["researcher_decided_at_utc"]
            != decision_event.occurred_at_utc
        ):
            raise EvidenceArtifactIntegrityError(
                "Synthesis researcher timestamp differs from event"
            )
        manifest_path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / synthesis_id
            / "evidence_synthesis_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="evidence_synthesis_manifest",
        )
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED if approved else RunStage.BLOCKED
                ),
                expected_sha256=manifest_reference.sha256,
            )
        state = events.state(task_id=task_id, workflow_id=workflow_id)
        if (
            state.event_count
            != (7 if require_terminal_event else 6)
            or state.event_log_relative_path
            != manifest["run_event_log_relative_path"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Synthesis terminal event chain is incomplete"
            )
        index_path = self.resolve(
            str(manifest["artifact_index_relative_path"])
        )
        index = _read_json_object(index_path)
        expected_files = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
            _reference_to_dict(manifest_reference),
        ]
        if index.get("files") != expected_files:
            raise EvidenceArtifactIntegrityError(
                "Synthesis Artifact index differs from terminal bundle"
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
            raise EvidenceSynthesisError(
                "Invalid synthesis task or workflow identity"
            )
        return self._root / task_id / "workflows" / workflow_id


class EvidenceSynthesisWorkflow:
    """Execute and review one approved E2d0 synthesis plan."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: EvidenceSynthesisContractRegistry | None = None,
        meta_runner: SynthesisRunner | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = EvidenceSynthesisWorkflowStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = (
            contract_registry or EvidenceSynthesisContractRegistry()
        )
        self._meta_runner = meta_runner

    def prepare(
        self,
        *,
        task_id: str,
        body_workflow_id: str,
        assembly_id: str,
    ) -> dict[str, Any]:
        source = _load_source_assembly(
            self._root,
            task_id=task_id,
            workflow_id=body_workflow_id,
            assembly_id=assembly_id,
        )
        contract = self._registry.contract(
            str(source["manifest"]["capability_id"]),
            str(source["manifest"]["capability_version"]),
        )
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            assembly_id=assembly_id,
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
            artifact_type="evidence_synthesis_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.BODY_EVIDENCE_ASSEMBLY_APPROVED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:packet",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "EVIDENCE_SYNTHESIS_EXECUTION_REQUIRED",
            "workflow_id": workflow_id,
            "run_state": state.to_dict(),
            "evidence_synthesis_packet": packet,
            "execution_contract": {
                "mode": packet["synthesis_mode"],
                "included_pmids": packet["included_pmids"],
                "meta_analysis": contract.payload["meta_analysis"],
                "structured_tabulation": contract.payload[
                    "structured_tabulation"
                ],
            },
        }

    def execute(
        self,
        *,
        task_id: str,
        workflow_id: str,
    ) -> dict[str, Any]:
        packet, contract = self._load_packet_and_contract(
            task_id,
            workflow_id,
        )
        existing = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_execution",
        )
        if existing.is_file():
            execution = self._load_bound_stage(
                task_id,
                workflow_id,
                "evidence_synthesis_execution",
                RunStage.EVIDENCE_SYNTHESIS_EXECUTED,
            )
            _validate_execution(
                execution,
                packet=packet,
                contract=contract,
            )
            return _execution_result(
                execution,
                self._events.state(
                    task_id=task_id,
                    workflow_id=workflow_id,
                ).to_dict(),
            )
        if packet["synthesis_mode"] == "META_ANALYSIS_CANDIDATE":
            effect_measure = packet["effect_measure"]
            if effect_measure is None:
                raise EvidenceSynthesisError(
                    "Meta-analysis packet is missing an effect measure"
                )
            runner = self._meta_runner or MetaforSynthesisRunner()
            try:
                engine = runner.run(
                    packet["records"],
                    effect_measure=effect_measure,
                )
            except SynthesisEngineError as error:
                raise EvidenceSynthesisError(
                    "Meta-analysis execution failed closed"
                ) from error
            execution = {
                "schema_version": "1.0.0",
                "workflow_id": workflow_id,
                "claim_id": packet["claim_id"],
                "status": "COMPLETE",
                "mode": packet["synthesis_mode"],
                "included_pmids": packet["included_pmids"],
                "effect_measure": effect_measure,
                "input_effects": engine["input_effects"],
                "meta_analysis": engine["meta_analysis"],
                "structured_table": None,
                "engine_provenance": engine["engine_provenance"],
                "qc": engine["qc"],
                "warnings": engine["warnings"],
                "blocking_reason": None,
            }
        else:
            table = [
                {
                    key: record[key]
                    for key in (
                        "pmid",
                        "pmcid",
                        "effect_measure",
                        "estimate",
                        "lower_ci",
                        "upper_ci",
                        "ci_level",
                        "sample_size",
                        "event_count",
                        "adjustment_status",
                        "effect_direction",
                        "risk_of_bias",
                        "applicability",
                        "evidence_span_ids",
                        "limitations",
                    )
                }
                for record in packet["records"]
            ]
            execution = {
                "schema_version": "1.0.0",
                "workflow_id": workflow_id,
                "claim_id": packet["claim_id"],
                "status": "COMPLETE",
                "mode": packet["synthesis_mode"],
                "included_pmids": packet["included_pmids"],
                "effect_measure": None,
                "input_effects": [],
                "meta_analysis": None,
                "structured_table": table,
                "engine_provenance": {
                    "engine": "DETERMINISTIC_TABULATION",
                    "engine_version": "0.1.0",
                    "r_version": None,
                    "script_sha256": None,
                },
                "qc": {
                    "status": "PASS",
                    "checks": [
                        "EXACT_STUDY_SET_AND_ORDER",
                        "FULL_EFFECT_TABLE",
                        "RISK_OF_BIAS_PRESERVED",
                        "APPLICABILITY_MAPPING_PRESERVED",
                        "NO_POOLED_EFFECT",
                        "NO_DIRECTION_COUNT",
                        "NO_SIGNIFICANCE_VOTE_COUNTING",
                        "SOURCE_SPANS_PRESERVED",
                        "NO_SMALL_STUDY_EFFECT_TEST",
                        "FINITE_AVAILABLE_EFFECTS",
                    ],
                    "independent_common_effect_recalculated": False,
                    "exact_study_set_preserved": True,
                    "no_significance_vote_counting": True,
                    "small_study_effect_test_performed": False,
                },
                "warnings": [
                    (
                        "Structured tabulation preserves individual study "
                        "results and does not produce a pooled estimate."
                    )
                ],
                "blocking_reason": None,
            }
        _validate_execution(execution, packet=packet, contract=contract)
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_execution",
            payload=execution,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EVIDENCE_SYNTHESIS_EXECUTED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:execution",
            payload_sha256=reference.sha256,
        )
        return _execution_result(execution, state.to_dict())

    def submit_interpretation(
        self,
        *,
        task_id: str,
        workflow_id: str,
        interpretation: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, _ = self._load_packet_and_contract(task_id, workflow_id)
        execution = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_synthesis_execution",
            RunStage.EVIDENCE_SYNTHESIS_EXECUTED,
        )
        _validate_interpretation(
            interpretation,
            packet=packet,
            execution=execution,
        )
        proposal_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_interpretation",
            payload=interpretation,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.SYNTHESIS_INTERPRETATION_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:interpretation",
            payload_sha256=proposal_reference.sha256,
        )
        check = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "claim_id": packet["claim_id"],
            "status": "PASS",
            "checks": list(_CHECKS),
            "included_pmids": packet["included_pmids"],
            "checked_mode": packet["synthesis_mode"],
            "checked_at_utc": datetime.now(UTC).isoformat(),
        }
        _validate_check(
            check,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
        )
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.SYNTHESIS_INTERPRETATION_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "SYNTHESIS_SCIENTIFIC_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "evidence_synthesis_check": check,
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
        execution = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_synthesis_execution",
            RunStage.EVIDENCE_SYNTHESIS_EXECUTED,
        )
        interpretation = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_synthesis_interpretation",
            RunStage.SYNTHESIS_INTERPRETATION_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_synthesis_check",
            RunStage.SYNTHESIS_INTERPRETATION_CHECKED,
        )
        _validate_check(
            check,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
        )
        _validate_review(
            scientific_review,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
            contract=contract,
        )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.SYNTHESIS_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "RESEARCHER_SYNTHESIS_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "included_pmids": packet["included_pmids"],
                "required_confirmations": [
                    "confirmed_execution",
                    "confirmed_interpretation",
                    "confirmed_no_certainty_or_claimledger",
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
        synthesis_id = _result_id(workflow_id)
        final_path = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / synthesis_id
            / "evidence_synthesis_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="evidence_synthesis_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal synthesis already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                synthesis_id=synthesis_id,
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
        source = _load_source_assembly(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_body_workflow_id"],
            assembly_id=packet["source_assembly_id"],
        )
        execution = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_synthesis_execution",
            RunStage.EVIDENCE_SYNTHESIS_EXECUTED,
        )
        interpretation = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_synthesis_interpretation",
            RunStage.SYNTHESIS_INTERPRETATION_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "evidence_synthesis_review",
            RunStage.SYNTHESIS_REVIEWED,
        )
        _validate_execution(execution, packet=packet, contract=contract)
        _validate_interpretation(
            interpretation,
            packet=packet,
            execution=execution,
        )
        _validate_review(
            review,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
            contract=contract,
        )
        _validate_researcher_decision(
            researcher_decision,
            packet=packet,
            execution=execution,
            interpretation=interpretation,
            review=review,
        )
        decision_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_SYNTHESIS_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=decision_reference.sha256,
        )
        chosen = _chosen_interpretation(
            interpretation=interpretation,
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
        status = (
            "READY_FOR_CERTAINTY_ASSESSMENT"
            if approved
            else "BLOCKED"
        )
        manifest = _manifest_payload(
            packet=packet,
            source=source,
            execution=execution,
            interpretation=chosen,
            decision=researcher_decision,
            status=status,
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
            synthesis_id=synthesis_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_packet_and_contract(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise EvidenceSynthesisError(
                "Invalid synthesis workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="evidence_synthesis_packet",
        )
        source = _load_source_assembly(
            self._root,
            task_id=task_id,
            workflow_id=packet["source_body_workflow_id"],
            assembly_id=packet["source_assembly_id"],
        )
        contract = validate_contract_snapshot(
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
                "Synthesis packet differs from current verified source"
            )
        active = self._registry.contract(
            str(source["manifest"]["capability_id"]),
            str(source["manifest"]["capability_version"]),
        )
        if (
            active.sha256 != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise EvidenceSynthesisError(
                "Active synthesis contract differs from workflow snapshot"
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


def _load_source_assembly(
    root: Path,
    *,
    task_id: str,
    workflow_id: str,
    assembly_id: str,
) -> dict[str, Any]:
    if (
        not _TASK_PATTERN.fullmatch(task_id)
        or ".." in task_id
        or not _SOURCE_WORKFLOW_PATTERN.fullmatch(workflow_id)
        or not _SOURCE_RESULT_PATTERN.fullmatch(assembly_id)
    ):
        raise EvidenceSynthesisError(
            "Invalid E2d0 source identity"
        )
    store = BodyEvidenceWorkflowStore(root)
    manifest = store.load_manifest(
        task_id=task_id,
        workflow_id=workflow_id,
        assembly_id=assembly_id,
    )
    if (
        manifest["status"] != "READY_FOR_SYNTHESIS"
        or not manifest["body_of_evidence_assembly_completed"]
        or not manifest["synthesis_plan_confirmed"]
        or not manifest["can_proceed_to_body_of_evidence_synthesis"]
        or manifest["blocked_record_count"] != 0
        or manifest["body_of_evidence_synthesized"]
        or manifest["grade_certainty_assessed"]
        or manifest["can_enter_claim_ledger"]
    ):
        raise EvidenceSynthesisError(
            "E2d0 source is not eligible for synthesis execution"
        )
    packet = store.load_stage(
        task_id=task_id,
        workflow_id=workflow_id,
        artifact_type="body_evidence_packet",
    )
    path = (
        root
        / task_id
        / "workflows"
        / workflow_id
        / "final"
        / assembly_id
        / "body_evidence_assembly_manifest.json"
    )
    reference = store.reference(
        path,
        artifact_type="body_evidence_assembly_manifest",
    )
    return {
        "manifest": manifest,
        "packet": packet,
        "reference": reference,
    }


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    manifest = source["manifest"]
    proposal = manifest["final_proposal"]
    plan = proposal["synthesis_plan"]
    included = plan["included_pmids"]
    proposal_by_pmid = {
        item["pmid"]: item for item in proposal["records"]
    }
    source_by_pmid = {
        item["pmid"]: item for item in source["packet"]["records"]
    }
    records = []
    for pmid in included:
        record = proposal_by_pmid[pmid]
        source_record = source_by_pmid[pmid]
        risk = source_record["final_risk_of_bias_record"]
        records.append(
            {
                "pmid": pmid,
                "pmcid": record["pmcid"],
                "effect_measure": record["effect_measure"],
                "estimate": record["estimate"],
                "lower_ci": record["lower_ci"],
                "upper_ci": record["upper_ci"],
                "ci_level": record["ci_level"],
                "sample_size": record["sample_size"],
                "event_count": record["event_count"],
                "adjustment_status": record["adjustment_status"],
                "adjusted_covariates": record["adjusted_covariates"],
                "effect_direction": record["effect_direction"],
                "evidence_span_ids": record["evidence_span_ids"],
                "applicability": [
                    {
                        "dimension": item["dimension"],
                        "judgement": item["judgement"],
                        "rationale": item["rationale"],
                    }
                    for item in record["applicability"]
                ],
                "risk_of_bias": risk["overall_judgement"][
                    "final_overall_risk"
                ],
                "limitations": [
                    *record["limitations"],
                    *risk["limitations"],
                ],
            }
        )
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "workflow_id": workflow_id,
        "claim_id": manifest["claim_id"],
        "target_claim": manifest["target_claim"],
        "source_body_workflow_id": manifest["workflow_id"],
        "source_assembly_id": manifest["assembly_id"],
        "source_assembly_reference": _reference_to_dict(
            source["reference"]
        ),
        "synthesis_target": proposal["synthesis_target"],
        "synthesis_mode": plan["mode"],
        "included_pmids": included,
        "effect_measure": plan["planned_effect_measure"],
        "records": records,
        "contract_snapshot": json.loads(
            json.dumps(contract_snapshot)
        ),
        "trust_boundary": "VERIFIED_UPSTREAM_ARTIFACTS_ONLY",
    }


def _validate_packet(packet: Mapping[str, Any]) -> None:
    _validate_schema(packet, "evidence_synthesis_packet.schema.json")
    contract = validate_contract_snapshot(packet["contract_snapshot"])
    if packet["synthesis_mode"] not in contract["supported_modes"]:
        raise EvidenceSynthesisError("Unsupported synthesis mode")
    pmids = [item["pmid"] for item in packet["records"]]
    if pmids != packet["included_pmids"]:
        raise EvidenceSynthesisError(
            "Synthesis packet must preserve the exact included PMID order"
        )
    mode = packet["synthesis_mode"]
    if mode == "META_ANALYSIS_CANDIDATE":
        measure = packet["effect_measure"]
        if (
            len(pmids) < contract["meta_analysis"]["minimum_studies"]
            or measure
            not in contract["meta_analysis"][
                "supported_effect_measures"
            ]
            or any(
                item["effect_measure"] != measure
                or item["lower_ci"] is None
                or item["upper_ci"] is None
                or item["ci_level"] is None
                for item in packet["records"]
            )
        ):
            raise EvidenceSynthesisError(
                "Meta-analysis packet is not quantitatively compatible"
            )
    elif packet["effect_measure"] is not None:
        raise EvidenceSynthesisError(
            "Structured tabulation cannot claim one pooled effect measure"
        )


def _validate_execution(
    execution: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        execution,
        "evidence_synthesis_execution.schema.json",
    )
    if (
        execution["workflow_id"] != packet["workflow_id"]
        or execution["claim_id"] != packet["claim_id"]
        or execution["mode"] != packet["synthesis_mode"]
        or execution["included_pmids"] != packet["included_pmids"]
        or execution["status"] != "COMPLETE"
        or execution["blocking_reason"] is not None
        or execution["qc"]["status"] != "PASS"
        or not execution["qc"]["exact_study_set_preserved"]
        or not execution["qc"]["no_significance_vote_counting"]
        or execution["qc"]["small_study_effect_test_performed"]
    ):
        raise EvidenceSynthesisError(
            "Synthesis execution identity or QC is invalid"
        )
    if packet["synthesis_mode"] == "META_ANALYSIS_CANDIDATE":
        meta = execution["meta_analysis"]
        if (
            execution["effect_measure"] != packet["effect_measure"]
            or execution["structured_table"] is not None
            or len(execution["input_effects"])
            != len(packet["included_pmids"])
            or [item["pmid"] for item in execution["input_effects"]]
            != packet["included_pmids"]
            or meta is None
            or meta["primary_model_selected"]
            or not execution["qc"][
                "independent_common_effect_recalculated"
            ]
            or [
                meta["common_effect"]["model"],
                meta["random_effects"]["model"],
            ]
            != contract["meta_analysis"]["reported_models"]
        ):
            raise EvidenceSynthesisError(
                "Meta-analysis execution violates the paired-model contract"
            )
        try:
            verify_meta_execution(
                packet["records"],
                effect_measure=str(packet["effect_measure"]),
                input_effects=execution["input_effects"],
                meta_analysis=meta,
            )
        except SynthesisEngineError as error:
            raise EvidenceSynthesisError(
                "Persisted meta-analysis failed independent verification"
            ) from error
    else:
        expected = [
            {
                key: record[key]
                for key in (
                    "pmid",
                    "pmcid",
                    "effect_measure",
                    "estimate",
                    "lower_ci",
                    "upper_ci",
                    "ci_level",
                    "sample_size",
                    "event_count",
                    "adjustment_status",
                    "effect_direction",
                    "risk_of_bias",
                    "applicability",
                    "evidence_span_ids",
                    "limitations",
                )
            }
            for record in packet["records"]
        ]
        if (
            execution["effect_measure"] is not None
            or execution["input_effects"]
            or execution["meta_analysis"] is not None
            or execution["structured_table"] != expected
            or execution["qc"]["independent_common_effect_recalculated"]
            or execution["engine_provenance"]["engine"]
            != "DETERMINISTIC_TABULATION"
        ):
            raise EvidenceSynthesisError(
                "Structured tabulation differs from exact source records"
            )


def _validate_interpretation(
    interpretation: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    execution: Mapping[str, Any],
) -> None:
    _validate_schema(
        interpretation,
        "evidence_synthesis_interpretation.schema.json",
    )
    if (
        interpretation["workflow_id"] != packet["workflow_id"]
        or interpretation["claim_id"] != packet["claim_id"]
        or interpretation["mode"] != packet["synthesis_mode"]
        or interpretation["included_pmids"] != packet["included_pmids"]
        or [item["pmid"] for item in interpretation["study_summaries"]]
        != packet["included_pmids"]
        or interpretation["significance_vote_counting_used"]
        or interpretation["primary_model_selected"]
        or interpretation["grade_certainty_language_used"]
        or interpretation["causal_conclusion_claimed"]
        or interpretation["final_applicability_judgement_claimed"]
    ):
        raise EvidenceSynthesisError(
            "Synthesis interpretation identity or boundary is invalid"
        )
    records = {item["pmid"]: item for item in packet["records"]}
    for summary in interpretation["study_summaries"]:
        allowed = set(records[summary["pmid"]]["evidence_span_ids"])
        if not set(summary["evidence_span_ids"]).issubset(allowed):
            raise EvidenceSynthesisError(
                "Study summary cites a span outside its source study"
            )
    if packet["synthesis_mode"] == "META_ANALYSIS_CANDIDATE":
        meta = execution["meta_analysis"]
        expected = {
            "effect_measure": execution["effect_measure"],
            "k": len(packet["included_pmids"]),
            "common_effect": _model_restatement(meta["common_effect"]),
            "random_effects": _model_restatement(
                meta["random_effects"]
            ),
            "i_squared": meta["heterogeneity"]["i_squared"],
            "tau_squared": meta["heterogeneity"]["tau_squared"],
        }
        if (
            interpretation["numeric_restatement"] != expected
            or not interpretation["pooled_effect_claimed"]
            or interpretation["heterogeneity_interpretation"] is None
        ):
            raise EvidenceSynthesisError(
                "Meta-analysis interpretation misstates model output"
            )
    else:
        if (
            interpretation["numeric_restatement"] is not None
            or interpretation["pooled_effect_claimed"]
        ):
            raise EvidenceSynthesisError(
                "Structured interpretation cannot claim a pooled effect"
            )
        combined_text = " ".join(
            [
                interpretation["cross_study_summary"],
                *(
                    item["statement"]
                    for item in interpretation["study_summaries"]
                ),
            ]
        ).lower()
        if any(
            phrase in combined_text
            for phrase in _FORBIDDEN_MAJORITY_PHRASES
        ):
            raise EvidenceSynthesisError(
                "Structured interpretation uses informal vote counting"
            )


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    execution: Mapping[str, Any],
    interpretation: Mapping[str, Any],
) -> None:
    _validate_schema(check, "evidence_synthesis_check.schema.json")
    if (
        check["workflow_id"] != packet["workflow_id"]
        or check["claim_id"] != packet["claim_id"]
        or check["included_pmids"] != packet["included_pmids"]
        or check["checked_mode"] != packet["synthesis_mode"]
        or tuple(check["checks"]) != _CHECKS
        or check["status"] != "PASS"
    ):
        raise EvidenceSynthesisError(
            "Synthesis deterministic check is incomplete"
        )
    _validate_interpretation(
        interpretation,
        packet=packet,
        execution=execution,
    )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    execution: Mapping[str, Any],
    interpretation: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "evidence_synthesis_review.schema.json")
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["claim_id"] != packet["claim_id"]
        or review["reviewer_id"] == interpretation["interpreter_id"]
        or not review["independent_review"]
        or [item["dimension"] for item in review["dimension_reviews"]]
        != contract["review_dimensions"]
    ):
        raise EvidenceSynthesisError(
            "Synthesis review identity or dimension set is invalid"
        )
    judgements = [
        item["judgement"] for item in review["dimension_reviews"]
    ]
    replacement = review["replacement_interpretation"]
    action = review["action"]
    if action == "AGREE":
        if replacement is not None or any(
            item != "PASS" for item in judgements
        ):
            raise EvidenceSynthesisError(
                "AGREE review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if (
            replacement is None
            or "CONCERN" not in judgements
            or "BLOCK" in judgements
        ):
            raise EvidenceSynthesisError(
                "REVISE review requires concern and full replacement"
            )
        _validate_interpretation(
            replacement,
            packet=packet,
            execution=execution,
        )
    elif replacement is not None or "BLOCK" not in judgements:
        raise EvidenceSynthesisError(
            "BLOCK review requires a blocking dimension"
        )


def _validate_researcher_decision(
    decision: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    execution: Mapping[str, Any],
    interpretation: Mapping[str, Any],
    review: Mapping[str, Any],
) -> None:
    _validate_schema(
        decision,
        "evidence_synthesis_researcher_decision.schema.json",
    )
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["claim_id"] != packet["claim_id"]
    ):
        raise EvidenceSynthesisError(
            "Researcher synthesis decision identity is invalid"
        )
    action = decision["action"]
    statements = {
        "APPROVE": "I_CONFIRM_THIS_BODY_OF_EVIDENCE_SYNTHESIS",
        "REVISE": "I_REQUEST_SYNTHESIS_REVISION",
        "BLOCK": "I_BLOCK_THIS_BODY_OF_EVIDENCE_SYNTHESIS",
    }
    if decision["confirmation_statement"] != statements[action]:
        raise EvidenceSynthesisError(
            "Researcher synthesis confirmation statement is invalid"
        )
    replacement = decision["replacement_interpretation"]
    if action in {"APPROVE", "REVISE"}:
        if (
            decision["confirmed_pmids"] != packet["included_pmids"]
            or not decision["confirmed_execution"]
            or not decision["confirmed_interpretation"]
            or not decision["confirmed_no_certainty_or_claimledger"]
        ):
            raise EvidenceSynthesisError(
                "Positive researcher decision lacks confirmations"
            )
    else:
        if (
            decision["confirmed_pmids"]
            or decision["confirmed_execution"]
            or decision["confirmed_interpretation"]
            or decision["confirmed_no_certainty_or_claimledger"]
            or replacement is not None
        ):
            raise EvidenceSynthesisError(
                "BLOCK researcher decision cannot confirm synthesis"
            )
    if action == "APPROVE":
        if review["action"] == "BLOCK" or replacement is not None:
            raise EvidenceSynthesisError(
                "Researcher cannot directly approve a blocked review"
            )
    elif action == "REVISE":
        if replacement is None:
            raise EvidenceSynthesisError(
                "REVISE researcher decision requires full replacement"
            )
        _validate_interpretation(
            replacement,
            packet=packet,
            execution=execution,
        )
    elif replacement is not None:
        raise EvidenceSynthesisError(
            "BLOCK researcher decision cannot include a replacement"
        )


def _chosen_interpretation(
    *,
    interpretation: Mapping[str, Any],
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> dict[str, Any]:
    if decision["action"] == "REVISE":
        return json.loads(
            json.dumps(decision["replacement_interpretation"])
        )
    if review["action"] == "REVISE":
        return json.loads(
            json.dumps(review["replacement_interpretation"])
        )
    return json.loads(json.dumps(interpretation))


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    source: Mapping[str, Any],
    execution: Mapping[str, Any],
    interpretation: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: EvidenceSynthesisWorkflowStore,
) -> dict[str, Any]:
    approved = status == "READY_FOR_CERTAINTY_ASSESSMENT"
    mode = packet["synthesis_mode"]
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
    synthesis_id = _result_id(str(packet["workflow_id"]))
    manifest = {
        "schema_version": "1.0.0",
        "capability_id": "pca.evidence.synthesis_execution",
        "capability_version": "0.1.0",
        "synthesis_id": synthesis_id,
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "claim_id": packet["claim_id"],
        "target_claim": packet["target_claim"],
        "source_body_workflow_id": packet["source_body_workflow_id"],
        "source_assembly_id": packet["source_assembly_id"],
        "status": status,
        "mode": mode,
        "included_pmids": packet["included_pmids"],
        "final_interpretation": interpretation,
        "source_artifacts": [
            _reference_to_dict(source["reference"])
        ],
        "stage_artifacts": stage_artifacts,
        "artifact_index_relative_path": (
            Path(packet["task_id"])
            / "workflows"
            / packet["workflow_id"]
            / "final"
            / synthesis_id
            / "artifact_index.json"
        ).as_posix(),
        "run_event_log_relative_path": event_log_relative_path,
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": researcher_decided_at_utc,
        "body_of_evidence_assembly_completed": True,
        "body_of_evidence_synthesized": approved,
        "meta_analysis_executed": (
            approved and mode == "META_ANALYSIS_CANDIDATE"
        ),
        "structured_synthesis_completed": (
            approved and mode == "STRUCTURED_TABULATION"
        ),
        "applicability_assessed": False,
        "grade_certainty_assessed": False,
        "can_proceed_to_certainty_assessment": approved,
        "can_enter_claim_ledger": False,
        "warnings": [
            (
                "This Artifact records a reviewed body-of-evidence "
                "synthesis, not GRADE certainty."
            ),
            (
                "Applicability mappings remain inputs to E2d2 "
                "indirectness assessment."
            ),
            (
                "No causal conclusion or ClaimLedger admission is "
                "authorized by E2d1."
            ),
            *execution["warnings"],
        ],
    }
    _validate_manifest_semantics(manifest)
    return manifest


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    _validate_schema(
        manifest,
        "evidence_synthesis_manifest.schema.json",
    )
    approved = manifest["status"] == "READY_FOR_CERTAINTY_ASSESSMENT"
    if (
        manifest["body_of_evidence_synthesized"] is not approved
        or manifest["can_proceed_to_certainty_assessment"] is not approved
        or manifest["applicability_assessed"]
        or manifest["grade_certainty_assessed"]
        or manifest["can_enter_claim_ledger"]
    ):
        raise EvidenceSynthesisError(
            "Synthesis manifest scientific gates are inconsistent"
        )
    if approved:
        if manifest["mode"] == "META_ANALYSIS_CANDIDATE":
            if (
                not manifest["meta_analysis_executed"]
                or manifest["structured_synthesis_completed"]
            ):
                raise EvidenceSynthesisError(
                    "Meta-analysis terminal flags are inconsistent"
                )
        elif (
            manifest["meta_analysis_executed"]
            or not manifest["structured_synthesis_completed"]
        ):
            raise EvidenceSynthesisError(
                "Structured synthesis terminal flags are inconsistent"
            )


def _model_restatement(model: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "model": model["model"],
        "estimate": model["estimate"],
        "lower_ci": model["lower_ci"],
        "upper_ci": model["upper_ci"],
        "p_value": model["p_value"],
    }


def _workflow_id(
    *,
    task_id: str,
    assembly_id: str,
    snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        f"{task_id}:{assembly_id}:{snapshot_sha256}".encode()
    ).hexdigest()[:16]
    return f"synthesis_{digest}"


def _result_id(workflow_id: str) -> str:
    digest = hashlib.sha256(
        f"{workflow_id}:result".encode()
    ).hexdigest()[:16]
    return f"synthesis_result_{digest}"


def _execution_result(
    execution: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": "SYNTHESIS_INTERPRETATION_REQUIRED",
        "run_state": run_state,
        "evidence_synthesis_execution": execution,
        "interpretation_contract": {
            "included_pmids": execution["included_pmids"],
            "mode": execution["mode"],
            "no_significance_vote_counting": True,
            "no_grade_or_causal_conclusion": True,
        },
    }


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": run_state,
        "evidence_synthesis_manifest": manifest,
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
        raise EvidenceSynthesisError(
            f"Synthesis payload failed {schema_name}"
        ) from error
    except EvidenceSynthesisContractError as error:
        raise EvidenceSynthesisError(
            "Synthesis contract snapshot is invalid"
        ) from error
