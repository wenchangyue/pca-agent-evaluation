"""Audited E2m assembly of exact E2j and E2l outputs into a partial report."""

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
from pca_research_agent.reporting.combined_research_report_assembly import (
    CombinedResearchReportAssemblyStore,
)
from pca_research_agent.reporting.inference_hypothesis_consumption import (
    InferenceHypothesisReportConsumptionStore,
)
from pca_research_agent.reporting.integrated_report_contracts import (
    IntegratedResearchReportAssemblyContractRegistry,
    validate_integrated_research_report_assembly_contract_snapshot,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import RunEventOutcome, RunEventStore, RunStage
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_E2L_WORKFLOW_PATTERN = re.compile(r"^inference_hypothesis_consumption_[0-9a-f]{16}$")
_E2L_RESULT_PATTERN = re.compile(
    r"^inference_hypothesis_consumption_result_[0-9a-f]{16}$"
)
_WORKFLOW_PATTERN = re.compile(r"^integrated_research_report_assembly_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^integrated_research_report_result_[0-9a-f]{16}$")
_REPORT_PATTERN = re.compile(r"^integrated_research_report_[0-9a-f]{16}$")
_SECTION_ORDER = (
    "EVIDENCE_AND_ANALYSIS_BACKBONE",
    "INFERENCE_AND_HYPOTHESIS",
    "UNCOMPLETED_BRANCHES",
    "PROVENANCE",
)
_UNCOMPLETED_BRANCHES = (
    {
        "branch": "RESEARCH_PLAN_EXECUTION_ALIGNMENT",
        "status": "NOT_ASSESSED",
        "disclosure": "E2m does not assert that the ResearchPlan was fully executed.",
    },
    {
        "branch": "ABSTRACT_DISCUSSION_CONCLUSION",
        "status": "NOT_AUTHORIZED",
        "disclosure": "E2m does not generate an abstract, Discussion, or conclusion.",
    },
    {
        "branch": "CAUSAL_INFERENCE",
        "status": "NOT_AUTHORIZED",
        "disclosure": "Association-level inference is not upgraded to causation.",
    },
    {
        "branch": "CLINICAL_UTILITY_AND_RECOMMENDATION",
        "status": "NOT_AUTHORIZED",
        "disclosure": "E2m does not authorize clinical utility or recommendations.",
    },
    {
        "branch": "RESEARCH_TASK_COMPLETION_GATE",
        "status": "NOT_IMPLEMENTED",
        "disclosure": "E2m does not mark the ResearchTask complete.",
    },
)
_CHECKS = (
    "LATEST_LEDGER_HASH_CHAIN_VERIFIED",
    "E2L_TERMINAL_FULLY_REVERIFIED",
    "E2K_TERMINAL_FULLY_REVERIFIED",
    "E2J_TERMINAL_AND_REPORT_FULLY_REVERIFIED",
    "E2K_SOURCE_LEDGER_EQUALS_E2J_LEDGER",
    "E2K_OUTPUT_LEDGER_EQUALS_E2L_AND_LATEST_LEDGER",
    "E2K_OUTPUT_IS_ADJACENT_SUCCESSOR",
    "E2K_ADDS_EXACTLY_ONE_INFERENCE_HYPOTHESIS_PAIR",
    "ALL_ACTIVE_LEDGER_RECORDS_COVERED",
    "EXACT_E2J_REPORT_RETAINED",
    "EXACT_E2L_PAIR_BLOCK_RETAINED",
    "INFERENCE_AND_HYPOTHESIS_OBJECTS_REMAIN_DISTINCT",
    "ASSOCIATION_ONLY_AND_UNTESTED_STATUS_RETAINED",
    "SCOPE_CONFLICT_LIMITATION_AND_VALIDATION_RETAINED",
    "DETERMINISTIC_SECTION_ORDER_RECALCULATED",
    "UNCOMPLETED_BRANCHES_DISCLOSED",
    "PARTIAL_INTEGRATED_STATUS_RETAINED",
    "NO_ABSTRACT_DISCUSSION_OR_CONCLUSION",
    "NO_CAUSAL_OR_CLINICAL_AUTHORIZATION",
    "NO_RESEARCH_TASK_COMPLETION",
)
_CONFIRMATIONS = (
    "confirmed_latest_ledger_and_adjacent_lineage",
    "confirmed_exact_e2j_backbone",
    "confirmed_exact_e2l_pair_block",
    "confirmed_all_active_record_coverage",
    "confirmed_inference_hypothesis_object_separation",
    "confirmed_association_only_and_untested_status",
    "confirmed_scope_conflict_limitations_and_validation",
    "confirmed_partial_status_and_uncompleted_branches",
    "confirmed_no_abstract_discussion_conclusion",
    "confirmed_no_causal_clinical_or_task_completion_claim",
)


class IntegratedResearchReportAssemblyError(RuntimeError):
    """Raised when E2m cannot advance safely."""


class IntegratedResearchReportAssemblyStore:
    """Persist immutable E2m stages and terminal report bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "integrated_research_report_assembly_packet": (
            "integrated_research_report_assembly_packet.json"
        ),
        "integrated_research_report_draft_proposal": (
            "integrated_research_report_draft_proposal.json"
        ),
        "integrated_research_report_draft_check": (
            "integrated_research_report_draft_check.json"
        ),
        "integrated_research_report_review": "integrated_research_report_review.json",
        "integrated_research_report_researcher_decision": (
            "integrated_research_report_researcher_decision.json"
        ),
    }

    def __init__(self, root: Path) -> None:
        self._root = root.expanduser().resolve()

    @property
    def root(self) -> Path:
        return self._root

    def workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if not _TASK_PATTERN.fullmatch(task_id) or not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise IntegratedResearchReportAssemblyError("Invalid E2m task or workflow identity")
        directory = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not directory.is_relative_to(self._root):
            raise IntegratedResearchReportAssemblyError("E2m path escapes run root")
        return directory

    def stage_path(self, *, task_id: str, workflow_id: str, artifact_type: str) -> Path:
        try:
            filename = self._STAGE_FILENAMES[artifact_type]
        except KeyError as error:
            raise IntegratedResearchReportAssemblyError(
                f"Unsupported E2m stage: {artifact_type}"
            ) from error
        return self.workflow_directory(task_id, workflow_id) / filename

    def write_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        payload: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_schema(payload, f"{artifact_type}.schema.json")
        content = _canonical_json_bytes(payload)
        _reject_credentials(content)
        target = self.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        _write_immutable(target, content)
        return self.reference(target, artifact_type=artifact_type)

    def load_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        path = self.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        payload = _read_json_object(path)
        _validate_schema(payload, f"{artifact_type}.schema.json")
        return payload

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
        media_type: str = "application/json",
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError("E2m Artifact is outside run root or missing")
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError("E2m Artifact is empty")
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type=media_type,
        )

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError("E2m Artifact path must be relative")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError("E2m Artifact path escapes run root")
        return resolved

    def verify_reference(self, reference: EvidenceArtifactReference) -> Path:
        path = self.resolve(reference.relative_path)
        if not path.is_file():
            raise EvidenceArtifactIntegrityError("E2m Artifact is missing")
        content = path.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
            or path.suffix == ".json"
            and reference.media_type != "application/json"
        ):
            raise EvidenceArtifactIntegrityError("E2m Artifact integrity failed")
        return path

    def persist_manifest(self, manifest: Mapping[str, Any]) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        assembly_id = str(manifest["assembly_id"])
        final_directory = self.workflow_directory(task_id, workflow_id) / "final" / assembly_id
        manifest_path = final_directory / "integrated_research_report_manifest.json"
        expected_index_path = (final_directory / "artifact_index.json").relative_to(
            self._root
        ).as_posix()
        if manifest["artifact_index_relative_path"] != expected_index_path:
            raise IntegratedResearchReportAssemblyError("E2m index path differs from identity")
        manifest_content = _canonical_json_bytes(manifest)
        _reject_credentials(manifest_content)
        manifest_reference = _reference_for_content(
            manifest_path,
            root=self._root,
            artifact_type="integrated_research_report_manifest",
            media_type="application/json",
            content=manifest_content,
        )
        report_content: bytes | None = None
        markdown_content: bytes | None = None
        if manifest["status"] == "INTEGRATED_REPORT_APPROVED":
            report_content = _canonical_json_bytes(manifest["research_report"])
            markdown_content = _render_markdown(manifest["research_report"]).encode("utf-8")
            if manifest["report_json_artifact"] != _reference_to_dict(
                _reference_for_content(
                    final_directory / "research_report.json",
                    root=self._root,
                    artifact_type="integrated_research_report",
                    media_type="application/json",
                    content=report_content,
                )
            ) or manifest["report_markdown_artifact"] != _reference_to_dict(
                _reference_for_content(
                    final_directory / "research_report.md",
                    root=self._root,
                    artifact_type="integrated_research_report_markdown",
                    media_type="text/markdown",
                    content=markdown_content,
                )
            ):
                raise IntegratedResearchReportAssemblyError(
                    "E2m output references differ from content"
                )
        index = _artifact_index(manifest, manifest_reference)
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)
        if final_directory.exists():
            if not manifest_path.is_file() or manifest_path.read_bytes() != manifest_content:
                raise EvidenceArtifactIntegrityError("Existing E2m manifest differs")
            self.verify_manifest(manifest)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(tempfile.mkdtemp(prefix=f".{assembly_id}.", dir=final_directory.parent))
        os.chmod(staging, 0o700)
        try:
            if report_content is not None and markdown_content is not None:
                _write_private(staging / "research_report.json", report_content)
                _write_private(staging / "research_report.md", markdown_content)
            _write_private(staging / manifest_path.name, manifest_content)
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
        assembly_id: str,
        require_terminal_event: bool = True,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(assembly_id):
            raise IntegratedResearchReportAssemblyError("Invalid E2m result identity")
        path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / assembly_id
            / "integrated_research_report_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("assembly_id") != assembly_id
        ):
            raise EvidenceArtifactIntegrityError("E2m manifest identity differs from path")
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
            artifact_type="integrated_research_report_assembly_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_draft_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_draft_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_researcher_decision",
        )
        sources = _load_sources(
            root=self._root,
            task_id=task_id,
            e2l_workflow_id=str(packet["source_e2l_workflow_id"]),
            e2l_consumption_id=str(packet["source_e2l_consumption_id"]),
            require_latest=False,
        )
        contract = validate_integrated_research_report_assembly_contract_snapshot(
            packet["contract_snapshot"]
        )
        active = IntegratedResearchReportAssemblyContractRegistry().contract()
        expected_packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            sources=sources,
            contract_snapshot=packet["contract_snapshot"],
            prepared_at_utc=str(packet["prepared_at_utc"]),
        )
        if (
            packet != expected_packet
            or contract != active.payload
            or packet["contract_snapshot"]["contract_sha256"] != active.sha256
        ):
            raise EvidenceArtifactIntegrityError("E2m packet or contract changed")
        _validate_proposal(proposal, packet=packet)
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(review, packet=packet, proposal=proposal, contract=contract)
        _validate_decision(decision, packet=packet, proposal=proposal, review=review)
        chosen = _chosen_proposal(proposal, review, decision)
        approved = _is_approved(review, decision)
        expected_status = "INTEGRATED_REPORT_APPROVED" if approved else "BLOCKED"
        expected_manifest = _manifest_payload(
            packet=packet,
            proposal=chosen,
            decision=decision,
            status=expected_status,
            decided_at_utc=str(manifest["researcher_decided_at_utc"]),
            event_log_relative_path=str(manifest["run_event_log_relative_path"]),
            store=self,
        )
        if manifest != expected_manifest:
            raise EvidenceArtifactIntegrityError("E2m terminal was not recalculated")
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
            raise EvidenceArtifactIntegrityError("E2m stage Artifact list is invalid")
        if approved:
            if manifest["research_report"] != chosen["research_report"]:
                raise EvidenceArtifactIntegrityError("E2m report differs from proposal")
            report_path = self.verify_reference(
                _reference_from_dict(manifest["report_json_artifact"])
            )
            markdown_path = self.verify_reference(
                _reference_from_dict(manifest["report_markdown_artifact"])
            )
            if (
                _read_json_object(report_path) != manifest["research_report"]
                or markdown_path.read_text(encoding="utf-8")
                != _render_markdown(manifest["research_report"])
            ):
                raise EvidenceArtifactIntegrityError("E2m rendered outputs changed")
        manifest_path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / str(manifest["assembly_id"])
            / "integrated_research_report_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="integrated_research_report_manifest",
        )
        index = _read_json_object(self.resolve(str(manifest["artifact_index_relative_path"])))
        if index != _artifact_index(manifest, manifest_reference):
            raise EvidenceArtifactIntegrityError("E2m Artifact index is invalid")
        if require_terminal_event:
            _verify_single_stage_event(
                RunEventStore(self._root),
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
                expected_sha256=manifest_reference.sha256,
            )


class IntegratedResearchReportAssemblyWorkflow:
    """Assemble one verified E2j backbone and its exact E2l pair block."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: IntegratedResearchReportAssemblyContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = IntegratedResearchReportAssemblyStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = contract_registry or IntegratedResearchReportAssemblyContractRegistry()

    def prepare(
        self,
        *,
        task_id: str,
        source_e2l_workflow_id: str,
        source_e2l_consumption_id: str,
    ) -> dict[str, Any]:
        sources = _load_sources(
            root=self._root,
            task_id=task_id,
            e2l_workflow_id=source_e2l_workflow_id,
            e2l_consumption_id=source_e2l_consumption_id,
            require_latest=True,
        )
        contract = self._registry.contract()
        snapshot = self._registry.snapshot_payload(contract)
        workflow_id = _workflow_id(
            task_id=task_id,
            ledger_sha256=sources["latest_ledger_reference"].sha256,
            e2j_manifest_sha256=sources["e2j_manifest_reference"].sha256,
            e2l_manifest_sha256=sources["e2l_manifest_reference"].sha256,
            contract_snapshot_sha256=str(snapshot["snapshot_sha256"]),
        )
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / _result_id(workflow_id)
            / "integrated_research_report_manifest.json"
        )
        if final_path.is_file():
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                assembly_id=_result_id(workflow_id),
            )
            return _terminal_result(
                manifest,
                self._events.state(task_id=task_id, workflow_id=workflow_id).to_dict(),
            )
        packet_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_assembly_packet",
        )
        prepared_at = (
            str(_read_json_object(packet_path)["prepared_at_utc"])
            if packet_path.is_file()
            else datetime.now(UTC).isoformat()
        )
        packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            sources=sources,
            contract_snapshot=snapshot,
            prepared_at_utc=prepared_at,
        )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_assembly_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INTEGRATED_REPORT_ASSEMBLY_SOURCES_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:sources",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "report_id": packet["expected_research_report"]["report_id"],
            "run_state": state.to_dict(),
            "integrated_research_report_assembly_packet": packet,
        }

    def submit_proposal(
        self,
        *,
        task_id: str,
        workflow_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, contract = self._load_packet(task_id, workflow_id)
        _validate_proposal(proposal, packet=packet)
        proposal_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_draft_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_ref.sha256,
        )
        check = _check_payload(packet, proposal)
        _validate_check(check, packet=packet, proposal=proposal)
        check_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_draft_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_ref.sha256,
        )
        return {
            "status": "INTEGRATED_RESEARCH_REPORT_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "integrated_research_report_draft_check": check,
            "review_dimensions": contract["review_dimensions"],
        }

    def finalize_review(
        self,
        *,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        packet, contract = self._load_packet(task_id, workflow_id)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "integrated_research_report_draft_proposal",
            RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "integrated_research_report_draft_check",
            RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_CHECKED,
        )
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(scientific_review, packet=packet, proposal=proposal, contract=contract)
        review_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.INTEGRATED_RESEARCH_REPORT_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_ref.sha256,
        )
        return {
            "status": "RESEARCHER_INTEGRATED_RESEARCH_REPORT_DECISION_REQUIRED",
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
        assembly_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / assembly_id
            / "integrated_research_report_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="integrated_research_report_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError("E2m already has another decision")
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                assembly_id=assembly_id,
                require_terminal_event=False,
            )
            manifest_ref = self._store.reference(
                final_path,
                artifact_type="integrated_research_report_manifest",
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if manifest["status"] == "INTEGRATED_REPORT_APPROVED"
                    else RunStage.BLOCKED
                ),
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:terminal",
                payload_sha256=manifest_ref.sha256,
            )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                assembly_id=assembly_id,
            )
            return _terminal_result(manifest, state.to_dict())
        packet, _ = self._load_packet(task_id, workflow_id)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "integrated_research_report_draft_proposal",
            RunStage.INTEGRATED_RESEARCH_REPORT_DRAFT_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "integrated_research_report_review",
            RunStage.INTEGRATED_RESEARCH_REPORT_REVIEWED,
        )
        _validate_decision(
            researcher_decision,
            packet=packet,
            proposal=proposal,
            review=review,
        )
        decision_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_INTEGRATED_RESEARCH_REPORT_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=decision_ref.sha256,
        )
        chosen = _chosen_proposal(proposal, review, researcher_decision)
        approved = _is_approved(review, researcher_decision)
        manifest = _manifest_payload(
            packet=packet,
            proposal=chosen,
            decision=researcher_decision,
            status="INTEGRATED_REPORT_APPROVED" if approved else "BLOCKED",
            decided_at_utc=decision_event.occurred_at_utc,
            event_log_relative_path=self._events.state(
                task_id=task_id,
                workflow_id=workflow_id,
            ).event_log_relative_path,
            store=self._store,
        )
        manifest_ref = self._store.persist_manifest(manifest)
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=manifest_ref.sha256,
        )
        self._store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            assembly_id=assembly_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_packet(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="integrated_research_report_assembly_packet",
        )
        sources = _load_sources(
            root=self._root,
            task_id=task_id,
            e2l_workflow_id=str(packet["source_e2l_workflow_id"]),
            e2l_consumption_id=str(packet["source_e2l_consumption_id"]),
            require_latest=True,
        )
        contract = validate_integrated_research_report_assembly_contract_snapshot(
            packet["contract_snapshot"]
        )
        expected = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            sources=sources,
            contract_snapshot=packet["contract_snapshot"],
            prepared_at_utc=str(packet["prepared_at_utc"]),
        )
        active = self._registry.contract()
        if (
            packet != expected
            or contract != active.payload
            or packet["contract_snapshot"]["contract_sha256"] != active.sha256
        ):
            raise EvidenceArtifactIntegrityError("E2m packet differs from current sources")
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


def _load_sources(
    *,
    root: Path,
    task_id: str,
    e2l_workflow_id: str,
    e2l_consumption_id: str,
    require_latest: bool,
) -> dict[str, Any]:
    if (
        not _TASK_PATTERN.fullmatch(task_id)
        or not _E2L_WORKFLOW_PATTERN.fullmatch(e2l_workflow_id)
        or not _E2L_RESULT_PATTERN.fullmatch(e2l_consumption_id)
    ):
        raise IntegratedResearchReportAssemblyError("Invalid E2m source identity")
    e2l_store = InferenceHypothesisReportConsumptionStore(root)
    e2l = e2l_store.load_manifest(
        task_id=task_id,
        workflow_id=e2l_workflow_id,
        consumption_id=e2l_consumption_id,
    )
    if (
        e2l["status"] != "READY_FOR_INFERENCE_HYPOTHESIS_REPORT_ASSEMBLY"
        or e2l["inference_hypothesis_report_block"] is None
    ):
        raise IntegratedResearchReportAssemblyError("E2m requires one approved E2l block")
    e2l_path = (
        e2l_store.workflow_directory(task_id, e2l_workflow_id)
        / "final"
        / e2l_consumption_id
        / "inference_hypothesis_report_consumption_manifest.json"
    )
    e2l_reference = e2l_store.reference(
        e2l_path,
        artifact_type="inference_hypothesis_report_consumption_manifest",
    )
    e2k_reference = _reference_from_dict(e2l["source_artifacts"][1])
    e2k_store = CrossSourceInferenceAdmissionStore(root)
    e2k_path = e2k_store.verify_reference(e2k_reference)
    e2k_raw = _read_json_object(e2k_path)
    e2k = e2k_store.load_manifest(
        task_id=task_id,
        workflow_id=str(e2k_raw["workflow_id"]),
        admission_id=str(e2k_raw["admission_id"]),
    )
    if e2k != e2k_raw or e2k["status"] != "INFERENCE_HYPOTHESIS_ADMITTED":
        raise EvidenceArtifactIntegrityError("E2m E2k source is invalid")
    e2j_reference = _reference_from_dict(e2k["source_artifacts"][0])
    e2j_store = CombinedResearchReportAssemblyStore(root)
    e2j_path = e2j_store.verify_reference(e2j_reference)
    e2j_raw = _read_json_object(e2j_path)
    e2j = e2j_store.load_manifest(
        task_id=task_id,
        workflow_id=str(e2j_raw["workflow_id"]),
        assembly_id=str(e2j_raw["assembly_id"]),
    )
    if (
        e2j != e2j_raw
        or e2j["status"] != "COMBINED_REPORT_APPROVED"
        or e2j["research_report"] is None
    ):
        raise EvidenceArtifactIntegrityError("E2m E2j source is invalid")
    e2j_report_reference = _reference_from_dict(e2k["source_artifacts"][1])
    e2j_report_path = e2j_store.verify_reference(e2j_report_reference)
    e2j_report = _read_json_object(e2j_report_path)
    if e2j_report != e2j["research_report"]:
        raise EvidenceArtifactIntegrityError("E2m E2j report differs from terminal")
    source_ledger_reference = _reference_from_dict(e2k["source_artifacts"][2])
    output_ledger_reference = _reference_from_dict(e2k["ledger_snapshot"])
    if e2l["source_artifacts"][0] != _reference_to_dict(output_ledger_reference):
        raise EvidenceArtifactIntegrityError("E2m E2l and E2k output ledgers differ")
    ledger_store = ClaimLedgerStore(root)
    source_ledger = ledger_store.load_reference(source_ledger_reference)
    output_ledger = ledger_store.load_reference(output_ledger_reference)
    latest = ledger_store.latest(task_id=task_id)
    if latest is None or (
        require_latest and _reference_to_dict(latest[1]) != _reference_to_dict(output_ledger_reference)
    ):
        raise EvidenceArtifactIntegrityError("E2m source is not the latest ledger")
    if (
        output_ledger["version"] != source_ledger["version"] + 1
        or output_ledger["previous_snapshot"] != _reference_to_dict(source_ledger_reference)
        or output_ledger["entries"][: len(source_ledger["entries"])]
        != source_ledger["entries"]
        or output_ledger["entries"][len(source_ledger["entries"]) :]
        != [e2k["inference_record"], e2k["hypothesis_record"]]
    ):
        raise EvidenceArtifactIntegrityError("E2m E2k ledger lineage is not one atomic pair")
    block = e2l["inference_hypothesis_report_block"]
    if (
        block["inference_record"] != e2k["inference_record"]
        or block["hypothesis_record"] != e2k["hypothesis_record"]
        or block["inference_record"]["claim_strength"] != "ASSOCIATION_LEVEL"
        or block["hypothesis_record"]["hypothesis_status"] != "UNTESTED"
    ):
        raise EvidenceArtifactIntegrityError("E2m pair block differs from E2k records")
    expected_ids = [
        *e2j["selected_evidence_record_ids"],
        *e2j["selected_analysis_record_ids"],
        block["inference_record"]["record_id"],
        block["hypothesis_record"]["record_id"],
    ]
    active_ids = [
        item["record_id"] for item in output_ledger["entries"] if item["status"] == "ACTIVE"
    ]
    if len(active_ids) != len(expected_ids) or set(active_ids) != set(expected_ids):
        raise EvidenceArtifactIntegrityError("E2m does not cover all ACTIVE ledger records")
    return {
        "latest_ledger": output_ledger,
        "latest_ledger_reference": output_ledger_reference,
        "source_ledger": source_ledger,
        "source_ledger_reference": source_ledger_reference,
        "e2j_manifest": e2j,
        "e2j_manifest_reference": e2j_reference,
        "e2j_report": e2j_report,
        "e2j_report_reference": e2j_report_reference,
        "e2k_manifest": e2k,
        "e2k_manifest_reference": e2k_reference,
        "e2l_manifest": e2l,
        "e2l_manifest_reference": e2l_reference,
        "pair_block": block,
        "active_record_ids": active_ids,
    }


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    sources: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
    prepared_at_utc: str,
) -> dict[str, Any]:
    report = _report_payload(
        task_id=task_id,
        workflow_id=workflow_id,
        sources=sources,
        generated_at_utc=prepared_at_utc,
    )
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "workflow_id": workflow_id,
        "source_e2l_workflow_id": sources["e2l_manifest"]["workflow_id"],
        "source_e2l_consumption_id": sources["e2l_manifest"]["consumption_id"],
        "source_pair_id": sources["e2l_manifest"]["source_pair_id"],
        "source_ledger_version": sources["source_ledger"]["version"],
        "latest_ledger_version": sources["latest_ledger"]["version"],
        "active_record_ids": list(sources["active_record_ids"]),
        "source_artifacts": [
            _reference_to_dict(sources["latest_ledger_reference"]),
            _reference_to_dict(sources["e2l_manifest_reference"]),
            _reference_to_dict(sources["e2k_manifest_reference"]),
            _reference_to_dict(sources["e2j_manifest_reference"]),
            _reference_to_dict(sources["e2j_report_reference"]),
            _reference_to_dict(sources["source_ledger_reference"]),
        ],
        "contract_snapshot": _copy(contract_snapshot),
        "expected_research_report": report,
        "prepared_at_utc": prepared_at_utc,
    }


def _report_payload(
    *,
    task_id: str,
    workflow_id: str,
    sources: Mapping[str, Any],
    generated_at_utc: str,
) -> dict[str, Any]:
    e2j = sources["e2j_manifest"]
    block = sources["pair_block"]
    return {
        "schema_version": "1.0.0",
        "report_id": _report_id(workflow_id),
        "report_version": 1,
        "task_id": task_id,
        "report_kind": "INTEGRATED_EVIDENCE_ANALYSIS_INFERENCE_HYPOTHESIS_RESEARCH_REPORT",
        "report_status": "PARTIAL",
        "title": f"Integrated partial prostate-cancer ResearchReport for {task_id}",
        "generated_at_utc": generated_at_utc,
        "generated_by": "DETERMINISTIC_E2M_INTEGRATED_ASSEMBLER_V0.1",
        "source_ledger": {
            "ledger_id": sources["latest_ledger"]["ledger_id"],
            "snapshot_id": sources["latest_ledger"]["snapshot_id"],
            "version": sources["latest_ledger"]["version"],
            "artifact": _reference_to_dict(sources["latest_ledger_reference"]),
            "e2j_source_snapshot": _reference_to_dict(sources["source_ledger_reference"]),
            "lineage_relation": "E2K_ADJACENT_ATOMIC_PAIR_SUCCESSOR",
        },
        "source_record_ids": list(sources["active_record_ids"]),
        "source_evidence_record_ids": list(e2j["selected_evidence_record_ids"]),
        "source_analysis_record_ids": list(e2j["selected_analysis_record_ids"]),
        "source_inference_record_ids": [block["inference_record"]["record_id"]],
        "source_hypothesis_record_ids": [block["hypothesis_record"]["record_id"]],
        "source_combined_report_manifest": _reference_to_dict(
            sources["e2j_manifest_reference"]
        ),
        "source_inference_hypothesis_consumption_manifest": _reference_to_dict(
            sources["e2l_manifest_reference"]
        ),
        "combined_research_report": _copy(sources["e2j_report"]),
        "inference_hypothesis_blocks": [_copy(block)],
        "section_order": list(_SECTION_ORDER),
        "sections": [
            {
                "section_id": "EVIDENCE_AND_ANALYSIS_BACKBONE",
                "position": 1,
                "source_report_id": sources["e2j_report"]["report_id"],
                "report_block_ids": [
                    item["block_id"] for item in sources["e2j_report"]["report_blocks"]
                ],
            },
            {
                "section_id": "INFERENCE_AND_HYPOTHESIS",
                "position": 2,
                "pair_ids": [block["pair_id"]],
                "report_block_ids": [block["block_id"]],
            },
            {
                "section_id": "UNCOMPLETED_BRANCHES",
                "position": 3,
                "branches": [item["branch"] for item in _UNCOMPLETED_BRANCHES],
            },
            {
                "section_id": "PROVENANCE",
                "position": 4,
                "source_artifact_count": 6,
            },
        ],
        "uncompleted_branches": _copy(_UNCOMPLETED_BRANCHES),
        "coverage": {
            "active_record_count": len(sources["active_record_ids"]),
            "evidence_record_count": len(e2j["selected_evidence_record_ids"]),
            "analysis_record_count": len(e2j["selected_analysis_record_ids"]),
            "inference_record_count": 1,
            "hypothesis_record_count": 1,
            "all_active_records_covered": True,
        },
        "complete_research_report": False,
        "task_completion_asserted": False,
        "abstract_discussion_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "hypothesis_validated": False,
    }


def _validate_proposal(proposal: Mapping[str, Any], *, packet: Mapping[str, Any]) -> None:
    _validate_schema(proposal, "integrated_research_report_draft_proposal.schema.json")
    _validate_schema(proposal["research_report"], "integrated_research_report.schema.json")
    false_fields = (
        "e2j_backbone_rewritten",
        "e2l_pair_block_rewritten",
        "ledger_lineage_changed",
        "active_record_coverage_omitted",
        "scope_conflict_limitation_or_validation_changed",
        "hypothesis_validation_upgraded",
        "abstract_discussion_or_conclusion_added",
        "causal_or_clinical_claim_added",
        "task_completion_claim_added",
    )
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["report_id"] != packet["expected_research_report"]["report_id"]
        or proposal["research_report"] != packet["expected_research_report"]
        or any(proposal[field] for field in false_fields)
    ):
        raise IntegratedResearchReportAssemblyError(
            "E2m proposal rewrites, omits, changes, or upgrades deterministic content"
        )


def _check_payload(packet: Mapping[str, Any], proposal: Mapping[str, Any]) -> dict[str, Any]:
    report_bytes = _canonical_json_bytes(proposal["research_report"])
    markdown_bytes = _render_markdown(proposal["research_report"]).encode("utf-8")
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "report_id": proposal["report_id"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "active_record_count": len(packet["active_record_ids"]),
        "source_artifact_count": len(packet["source_artifacts"]),
        "integrated_research_report_sha256": _sha256(report_bytes),
        "rendered_markdown_sha256": _sha256(markdown_bytes),
        "rendered_markdown_byte_size": len(markdown_bytes),
        "checked_at_utc": datetime.now(UTC).isoformat(),
    }


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> None:
    _validate_schema(check, "integrated_research_report_draft_check.schema.json")
    expected = _check_payload(packet, proposal)
    expected["checked_at_utc"] = check["checked_at_utc"]
    if check != expected:
        raise IntegratedResearchReportAssemblyError("E2m deterministic check changed")


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "integrated_research_report_review.schema.json")
    dimensions = [item["dimension"] for item in review["dimension_reviews"]]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["report_id"] != proposal["report_id"]
        or review["reviewer_id"] == proposal["proposer_id"]
        or not review["independent_review"]
        or dimensions != contract["review_dimensions"]
    ):
        raise IntegratedResearchReportAssemblyError("E2m review is not independent or complete")
    expected_judgement = {
        "AGREE": "PASS",
        "REVISE": "CONCERN",
        "BLOCK": "BLOCK",
    }[review["action"]]
    if any(item["judgement"] != expected_judgement for item in review["dimension_reviews"]):
        raise IntegratedResearchReportAssemblyError("E2m review action conflicts with dimensions")
    replacement = review["replacement_proposal"]
    if review["action"] == "REVISE":
        if replacement is None:
            raise IntegratedResearchReportAssemblyError("E2m revision lacks replacement")
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise IntegratedResearchReportAssemblyError("E2m non-revision has replacement")


def _validate_decision(
    decision: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
) -> None:
    _validate_schema(
        decision,
        "integrated_research_report_researcher_decision.schema.json",
    )
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["report_id"] != proposal["report_id"]
    ):
        raise IntegratedResearchReportAssemblyError("E2m decision identity changed")
    if review["action"] == "BLOCK" and decision["action"] != "BLOCK":
        raise IntegratedResearchReportAssemblyError("Reviewer BLOCK cannot be overridden")
    if review["action"] == "REVISE" and decision["action"] == "APPROVE":
        raise IntegratedResearchReportAssemblyError("Researcher must revise or block")
    positive = decision["action"] != "BLOCK"
    if any(decision[field] is not positive for field in _CONFIRMATIONS):
        raise IntegratedResearchReportAssemblyError("E2m confirmations conflict with action")
    replacement = decision["replacement_proposal"]
    if decision["action"] == "REVISE":
        if replacement is None:
            raise IntegratedResearchReportAssemblyError("E2m researcher revision lacks proposal")
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise IntegratedResearchReportAssemblyError("E2m decision has unexpected replacement")


def _chosen_proposal(
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> dict[str, Any]:
    if decision["action"] == "REVISE":
        return _copy(decision["replacement_proposal"])
    if review["action"] == "REVISE":
        return _copy(review["replacement_proposal"])
    return _copy(proposal)


def _is_approved(review: Mapping[str, Any], decision: Mapping[str, Any]) -> bool:
    return decision["action"] in {"APPROVE", "REVISE"} and review["action"] != "BLOCK"


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    decided_at_utc: str,
    event_log_relative_path: str,
    store: IntegratedResearchReportAssemblyStore,
) -> dict[str, Any]:
    approved = status == "INTEGRATED_REPORT_APPROVED"
    assembly_id = _result_id(str(packet["workflow_id"]))
    final_directory = (
        store.workflow_directory(str(packet["task_id"]), str(packet["workflow_id"]))
        / "final"
        / assembly_id
    )
    report = _copy(proposal["research_report"]) if approved else None
    report_ref = None
    markdown_ref = None
    if report is not None:
        report_ref = _reference_for_content(
            final_directory / "research_report.json",
            root=store.root,
            artifact_type="integrated_research_report",
            media_type="application/json",
            content=_canonical_json_bytes(report),
        )
        markdown_ref = _reference_for_content(
            final_directory / "research_report.md",
            root=store.root,
            artifact_type="integrated_research_report_markdown",
            media_type="text/markdown",
            content=_render_markdown(report).encode("utf-8"),
        )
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
    manifest = {
        "schema_version": "1.0.0",
        "capability_id": "pca.reporting.integrated_research_report_assembly",
        "capability_version": "0.1.0",
        "assembly_id": assembly_id,
        "workflow_id": packet["workflow_id"],
        "report_id": packet["expected_research_report"]["report_id"],
        "task_id": packet["task_id"],
        "status": status,
        "report_kind": "INTEGRATED_EVIDENCE_ANALYSIS_INFERENCE_HYPOTHESIS_RESEARCH_REPORT",
        "report_status": "PARTIAL",
        "source_pair_id": packet["source_pair_id"],
        "active_record_ids": list(packet["active_record_ids"]),
        "final_proposal": _copy(proposal),
        "research_report": report,
        "source_artifacts": _copy(packet["source_artifacts"]),
        "stage_artifacts": stage_artifacts,
        "report_json_artifact": _reference_to_dict(report_ref) if report_ref else None,
        "report_markdown_artifact": _reference_to_dict(markdown_ref) if markdown_ref else None,
        "artifact_index_relative_path": (
            Path(str(packet["task_id"]))
            / "workflows"
            / str(packet["workflow_id"])
            / "final"
            / assembly_id
            / "artifact_index.json"
        ).as_posix(),
        "run_event_log_relative_path": event_log_relative_path,
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": decided_at_utc,
        "integrated_research_report_created": approved,
        "human_readable_report_created": approved,
        "can_release_to_researcher": approved,
        "all_active_records_covered": approved,
        "complete_research_report_generated": False,
        "can_mark_research_task_complete": False,
        "abstract_discussion_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "hypothesis_validated": False,
        "warnings": [
            "This is a PARTIAL integrated ResearchReport, not a complete task report.",
            "The inference remains association-level and the hypothesis remains untested.",
            "Abstract, Discussion, conclusion, causal, clinical, and task-completion permissions remain closed.",
        ],
    }
    _validate_manifest_semantics(manifest)
    return manifest


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    _validate_schema(manifest, "integrated_research_report_manifest.schema.json")
    approved = manifest["status"] == "INTEGRATED_REPORT_APPROVED"
    if (
        manifest["integrated_research_report_created"] is not approved
        or manifest["human_readable_report_created"] is not approved
        or manifest["can_release_to_researcher"] is not approved
        or manifest["all_active_records_covered"] is not approved
        or manifest["complete_research_report_generated"]
        or manifest["can_mark_research_task_complete"]
        or manifest["abstract_discussion_conclusion_authorized"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
        or manifest["hypothesis_validated"]
    ):
        raise IntegratedResearchReportAssemblyError("E2m terminal gates conflict")
    if approved:
        if (
            manifest["research_report"] != manifest["final_proposal"]["research_report"]
            or manifest["report_json_artifact"] is None
            or manifest["report_markdown_artifact"] is None
        ):
            raise IntegratedResearchReportAssemblyError(
                "Approved E2m report or output references are incomplete"
            )
    elif (
        manifest["research_report"] is not None
        or manifest["report_json_artifact"] is not None
        or manifest["report_markdown_artifact"] is not None
    ):
        raise IntegratedResearchReportAssemblyError("Blocked E2m cannot contain report outputs")


def _render_markdown(report: Mapping[str, Any]) -> str:
    source = report["combined_research_report"]
    lines = [
        f"# {_escape_markdown_text(str(report['title']))}",
        "",
        "Status: PARTIAL",
        "",
        "This report preserves an approved E2j evidence-and-analysis backbone and one approved E2l inference-hypothesis block.",
        "",
        "## Evidence and analysis backbone",
        "",
    ]
    units = {item["content_unit_id"]: item for item in source["content_units"]}
    for section in source["sections"]:
        if section["section_id"] in {"REPORT_SCOPE", "UNCOMPLETED_BRANCHES", "PROVENANCE"}:
            continue
        lines.extend(
            [
                f"### {_escape_markdown_text(str(section['section_id']).replace('_', ' ').title())}",
                "",
            ]
        )
        for unit_id in section["content_unit_ids"]:
            lines.append(f"- {_escape_markdown_text(str(units[unit_id]['text']))}")
        lines.append("")
    lines.extend(["## Inference and hypothesis", ""])
    for block in report["inference_hypothesis_blocks"]:
        inference = block["inference_record"]
        hypothesis = block["hypothesis_record"]
        lines.extend(
            [
                f"### Pair {_escape_markdown_text(str(block['pair_id']))}",
                "",
                f"- Inference ({_escape_markdown_text(str(inference['claim_strength']))}): {_escape_markdown_text(str(inference['statement']))}",
                f"- Hypothesis ({_escape_markdown_text(str(hypothesis['hypothesis_status']))}): {_escape_markdown_text(str(hypothesis['statement']))}",
                f"- Uncertainty: {_escape_markdown_text(str(inference['uncertainty_statement']))}",
                f"- Testable prediction: {_escape_markdown_text(str(hypothesis['testable_prediction']))}",
                "- Scope, conflict, limitations, falsification conditions, and validation plan are preserved in the structured JSON report.",
                "",
            ]
        )
    lines.extend(["## Uncompleted branches", ""])
    for item in report["uncompleted_branches"]:
        lines.append(
            f"- {_escape_markdown_text(str(item['branch']))}: "
            f"{_escape_markdown_text(str(item['status']))} — "
            f"{_escape_markdown_text(str(item['disclosure']))}"
        )
    lines.extend(["", "## Provenance", ""])
    lines.append(
        f"- Latest ClaimLedger snapshot: {_escape_markdown_text(str(report['source_ledger']['snapshot_id']))}"
    )
    lines.append(
        f"- E2j source report: {_escape_markdown_text(str(source['report_id']))}"
    )
    lines.append(
        f"- Active records covered: {report['coverage']['active_record_count']}"
    )
    return "\n".join(lines).rstrip() + "\n"


def _artifact_index(
    manifest: Mapping[str, Any],
    manifest_reference: EvidenceArtifactReference,
) -> dict[str, Any]:
    files = [*manifest["source_artifacts"], *manifest["stage_artifacts"]]
    if manifest["report_json_artifact"] is not None:
        files.extend([manifest["report_json_artifact"], manifest["report_markdown_artifact"]])
    files.append(_reference_to_dict(manifest_reference))
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": f"index_{manifest['assembly_id']}",
        "task_id": manifest["task_id"],
        "manifest_id": manifest["assembly_id"],
        "created_at_utc": manifest["researcher_decided_at_utc"],
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
        },
        "files": files,
    }


def _workflow_id(
    *,
    task_id: str,
    ledger_sha256: str,
    e2j_manifest_sha256: str,
    e2l_manifest_sha256: str,
    contract_snapshot_sha256: str,
) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "task_id": task_id,
                "ledger_sha256": ledger_sha256,
                "e2j_manifest_sha256": e2j_manifest_sha256,
                "e2l_manifest_sha256": e2l_manifest_sha256,
                "contract_snapshot_sha256": contract_snapshot_sha256,
            }
        )
    ).hexdigest()[:16]
    return f"integrated_research_report_assembly_{digest}"


def _result_id(workflow_id: str) -> str:
    return f"integrated_research_report_result_{hashlib.sha256(workflow_id.encode()).hexdigest()[:16]}"


def _report_id(workflow_id: str) -> str:
    return f"integrated_research_report_{hashlib.sha256((workflow_id + ':report').encode()).hexdigest()[:16]}"


def _reference_for_content(
    path: Path,
    *,
    root: Path,
    artifact_type: str,
    media_type: str,
    content: bytes,
) -> EvidenceArtifactReference:
    return EvidenceArtifactReference(
        artifact_type=artifact_type,
        relative_path=path.relative_to(root).as_posix(),
        sha256=_sha256(content),
        byte_size=len(content),
        media_type=media_type,
    )


def _terminal_result(manifest: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": dict(state),
        "integrated_research_report_manifest": _copy(manifest),
    }


def _escape_markdown_text(value: str) -> str:
    text = value.replace("\r", " ").replace("\n", " ")
    entities = {
        "&": "&amp;",
        "\\": "&#92;",
        "`": "&#96;",
        "*": "&#42;",
        "_": "&#95;",
        "[": "&#91;",
        "]": "&#93;",
        "<": "&lt;",
        ">": "&gt;",
        "#": "&#35;",
    }
    return "".join(entities.get(character, character) for character in text)


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    project_root = resource_root()
    try:
        schema = json.loads((project_root / "schemas" / schema_name).read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise IntegratedResearchReportAssemblyError(
            f"E2m payload failed {schema_name}"
        ) from error


__all__ = [
    "IntegratedResearchReportAssemblyError",
    "IntegratedResearchReportAssemblyStore",
    "IntegratedResearchReportAssemblyWorkflow",
]
