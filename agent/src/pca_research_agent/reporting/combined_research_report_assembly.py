"""Audited E2j assembly of exact E2f and E2i blocks into a partial combined ResearchReport."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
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
from pca_research_agent.reporting.analysis_result_consumption import (
    AnalysisResultReportConsumptionStore,
)
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionStore,
)
from pca_research_agent.reporting.combined_report_contracts import (
    CombinedResearchReportAssemblyContractError,
    CombinedResearchReportAssemblyContractRegistry,
    validate_combined_research_report_assembly_contract_snapshot,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_EVIDENCE_CONSUMPTION_PATTERN = re.compile(r"^report_consumption_result_[0-9a-f]{16}$")
_ANALYSIS_CONSUMPTION_PATTERN = re.compile(r"^analysis_result_consumption_result_[0-9a-f]{16}$")
_WORKFLOW_PATTERN = re.compile(r"^combined_research_report_assembly_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^combined_research_report_result_[0-9a-f]{16}$")
_REPORT_PATTERN = re.compile(r"^combined_research_report_[0-9a-f]{16}$")
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?%?"
)
_EVIDENCE_RECORD_TYPES = {"SOURCE_EVIDENCE", "UNANSWERED"}
_ANALYSIS_RECORD_TYPE = "ANALYSIS_RESULT"
_SECTION_ORDER = (
    "REPORT_SCOPE",
    "EVIDENCE_SYNTHESIS",
    "EVIDENCE_GAPS_AND_LIMITATIONS",
    "ANALYSIS_RESULTS",
    "UNCOMPLETED_BRANCHES",
    "PROVENANCE",
)
_UNCOMPLETED_BRANCHES = (
    (
        "INFERENCE_ADMISSION",
        "NOT_IMPLEMENTED",
        "INFERENCE admission is not implemented in E2j v0.1.",
    ),
    (
        "HYPOTHESIS_ADMISSION",
        "NOT_IMPLEMENTED",
        "HYPOTHESIS admission is not implemented in E2j v0.1.",
    ),
    (
        "RESEARCH_PLAN_EXECUTION_ALIGNMENT",
        "NOT_ASSESSED",
        "E2j v0.1 does not assert ResearchPlan execution or ResearchTask completion.",
    ),
    (
        "CROSS_SOURCE_INFERENCE",
        "NOT_AUTHORIZED",
        "E2j v0.1 keeps literature evidence and analysis results separate and does not generate a cross-source scientific inference.",
    ),
    (
        "RESEARCH_TASK_COMPLETION_GATE",
        "NOT_IMPLEMENTED",
        "E2j v0.1 does not mark the ResearchTask complete.",
    ),
)
_CHECKS = (
    "LATEST_LEDGER_HASH_CHAIN_VERIFIED_AT_ASSEMBLY",
    "ALL_ACTIVE_ELIGIBLE_RECORDS_SELECTED",
    "ONE_APPROVED_E2F_MANIFEST_PER_EVIDENCE_RECORD",
    "ONE_APPROVED_E2I_MANIFEST_PER_ANALYSIS_RECORD",
    "ALL_SOURCES_SHARE_ONE_LEDGER_SNAPSHOT",
    "AT_LEAST_ONE_EVIDENCE_AND_ONE_ANALYSIS_BLOCK",
    "DUPLICATE_WITHIN_RECORD_TYPE_STATEMENT_AND_SCOPE_REJECTED",
    "DETERMINISTIC_SECTION_AND_TYPE_ORDER_RECALCULATED",
    "EXACT_EVIDENCE_BLOCKS_RETAINED",
    "EXACT_ANALYSIS_RESULT_BLOCKS_RETAINED",
    "CLAIM_STATEMENTS_RETAINED_VERBATIM",
    "SCOPES_CERTAINTY_AND_EVIDENCE_PATTERN_RETAINED",
    "ANALYSIS_PROFILE_ENDPOINT_RESULTS_AND_ROLES_RETAINED",
    "ACTUAL_SAMPLE_EVENT_GROUP_COUNTS_RETAINED",
    "QC_FIGURES_SOURCE_DATA_METHOD_AND_BOUNDARY_RETAINED",
    "ALL_CITATIONS_AND_LIMITATIONS_RETAINED",
    "EVERY_RENDERED_CONTENT_UNIT_HAS_PROVENANCE",
    "CITATION_NUMERIC_AND_RESULT_ROLE_TRACEABILITY_RECALCULATED",
    "UNCOMPLETED_BRANCHES_DISCLOSED",
    "PARTIAL_COMBINED_STATUS_RETAINED",
    "NO_CROSS_SOURCE_NARRATIVE_ABSTRACT_OR_CONCLUSION",
    "NO_CAUSAL_CLINICAL_OR_TASK_COMPLETION_AUTHORIZATION",
)


class CombinedResearchReportAssemblyError(RuntimeError):
    """Raised when E2j cannot advance safely."""


class CombinedResearchReportAssemblyStore:
    """Persist immutable E2j stages and terminal report bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "combined_research_report_assembly_packet": (
            "combined_research_report_assembly_packet.json"
        ),
        "combined_research_report_draft_proposal": ("combined_research_report_draft_proposal.json"),
        "combined_research_report_draft_check": ("combined_research_report_draft_check.json"),
        "combined_research_report_review": "combined_research_report_review.json",
        "combined_research_report_researcher_decision": (
            "combined_research_report_researcher_decision.json"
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
            raise CombinedResearchReportAssemblyError(
                f"Unsupported report-assembly stage: {artifact_type}"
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
            raise CombinedResearchReportAssemblyError(
                f"Unsupported report-assembly stage: {artifact_type}"
            ) from error
        payload = _read_json_object(self._workflow_directory(task_id, workflow_id) / filename)
        _validate_schema(payload, schema_name)
        return payload

    def stage_path(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> Path:
        return self._workflow_directory(task_id, workflow_id) / self._STAGE_FILENAMES[artifact_type]

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
        media_type: str = "application/json",
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError("ResearchReport Artifact is empty")
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type=media_type,
        )

    def verify_reference(
        self,
        reference: EvidenceArtifactReference,
    ) -> Path:
        target = self.resolve(reference.relative_path)
        if not target.is_file():
            raise EvidenceArtifactIntegrityError("ResearchReport Artifact is missing")
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
        ):
            raise EvidenceArtifactIntegrityError("ResearchReport Artifact integrity failed")
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError("ResearchReport Artifact path must be relative")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError("ResearchReport Artifact path escapes run root")
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        assembly_id = str(manifest["assembly_id"])
        final_directory = self._workflow_directory(task_id, workflow_id) / "final" / assembly_id
        expected_index = (
            (final_directory / "artifact_index.json").relative_to(self._root).as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise CombinedResearchReportAssemblyError(
                "ResearchReport index path differs from identity"
            )
        manifest_content = _canonical_json_bytes(manifest)
        _reject_credentials(manifest_content)
        manifest_path = final_directory / "combined_research_report_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="combined_research_report_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(manifest_content),
            byte_size=len(manifest_content),
            media_type="application/json",
        )
        report_content: bytes | None = None
        markdown_content: bytes | None = None
        if manifest["status"] == "COMBINED_REPORT_APPROVED":
            report_content = _canonical_json_bytes(manifest["research_report"])
            markdown_content = _render_markdown(manifest["research_report"]).encode("utf-8")
            expected_report_reference = _reference_for_content(
                final_directory / "research_report.json",
                root=self._root,
                artifact_type="combined_research_report",
                media_type="application/json",
                content=report_content,
            )
            expected_markdown_reference = _reference_for_content(
                final_directory / "research_report.md",
                root=self._root,
                artifact_type="combined_research_report_markdown",
                media_type="text/markdown",
                content=markdown_content,
            )
            if manifest["report_json_artifact"] != _reference_to_dict(
                expected_report_reference
            ) or manifest["report_markdown_artifact"] != _reference_to_dict(
                expected_markdown_reference
            ):
                raise CombinedResearchReportAssemblyError(
                    "ResearchReport output references differ from content"
                )
        final_files = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]
        if manifest["report_json_artifact"] is not None:
            final_files.extend(
                [
                    manifest["report_json_artifact"],
                    manifest["report_markdown_artifact"],
                ]
            )
        final_files.append(_reference_to_dict(manifest_reference))
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{assembly_id}",
            "task_id": task_id,
            "manifest_id": assembly_id,
            "created_at_utc": manifest["researcher_decided_at_utc"],
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": final_files,
        }
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)
        if final_directory.exists():
            if not manifest_path.is_file() or manifest_path.read_bytes() != manifest_content:
                raise EvidenceArtifactIntegrityError(
                    "Existing ResearchReport manifest differs from immutable content"
                )
            self.verify_manifest(manifest)
            return manifest_reference
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{assembly_id}.",
                dir=final_directory.parent,
            )
        )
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
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(assembly_id):
            raise CombinedResearchReportAssemblyError(
                "Invalid ResearchReport assembly result identity"
            )
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / assembly_id
            / "combined_research_report_manifest.json"
        )
        manifest = _read_json_object(path)
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("assembly_id") != assembly_id
        ):
            raise EvidenceArtifactIntegrityError(
                "ResearchReport manifest identity differs from path"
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
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_assembly_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_draft_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_draft_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_researcher_decision",
        )
        contract = validate_combined_research_report_assembly_contract_snapshot(
            packet["contract_snapshot"]
        )
        sources = _verify_historical_sources(
            root=self._root,
            packet=packet,
        )
        _validate_packet(
            packet,
            evidence_manifests=sources["evidence_manifests"],
            evidence_references=sources["evidence_references"],
            analysis_manifests=sources["analysis_manifests"],
            analysis_references=sources["analysis_references"],
            ledger_snapshot=sources["ledger_snapshot"],
            contract=contract,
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
        approved = decision["action"] in {"APPROVE", "REVISE"} and review["action"] != "BLOCK"
        expected_status = "COMBINED_REPORT_APPROVED" if approved else "BLOCKED"
        if (
            manifest["final_proposal"] != chosen
            or manifest["status"] != expected_status
            or manifest["selected_evidence_record_ids"] != packet["eligible_evidence_record_ids"]
            or manifest["selected_analysis_record_ids"] != packet["eligible_analysis_record_ids"]
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "ResearchReport terminal decision was not recalculated"
            )
        expected_source_artifacts = [
            packet["source_ledger_snapshot"],
            *packet["source_evidence_consumption_manifests"],
            *packet["source_analysis_consumption_manifests"],
        ]
        if manifest["source_artifacts"] != expected_source_artifacts:
            raise EvidenceArtifactIntegrityError("ResearchReport source Artifact list is invalid")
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
            raise EvidenceArtifactIntegrityError("ResearchReport stage Artifact list is invalid")
        if approved:
            if manifest["research_report"] != chosen["research_report"]:
                raise EvidenceArtifactIntegrityError(
                    "ResearchReport differs from approved proposal"
                )
            report_reference = _reference_from_dict(manifest["report_json_artifact"])
            markdown_reference = _reference_from_dict(manifest["report_markdown_artifact"])
            report_path = self.verify_reference(report_reference)
            markdown_path = self.verify_reference(markdown_reference)
            if _read_json_object(report_path) != manifest[
                "research_report"
            ] or markdown_path.read_text(encoding="utf-8") != _render_markdown(
                manifest["research_report"]
            ):
                raise EvidenceArtifactIntegrityError(
                    "ResearchReport rendered outputs differ from approved content"
                )
        index_path = self.resolve(str(manifest["artifact_index_relative_path"]))
        index = _read_json_object(index_path)
        manifest_path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / str(manifest["assembly_id"])
            / "combined_research_report_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="combined_research_report_manifest",
        )
        expected_files = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
        ]
        if approved:
            expected_files.extend(
                [
                    manifest["report_json_artifact"],
                    manifest["report_markdown_artifact"],
                ]
            )
        expected_files.append(_reference_to_dict(manifest_reference))
        expected_index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{manifest['assembly_id']}",
            "task_id": task_id,
            "manifest_id": manifest["assembly_id"],
            "created_at_utc": manifest["researcher_decided_at_utc"],
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": expected_files,
        }
        if index != expected_index:
            raise EvidenceArtifactIntegrityError("ResearchReport Artifact index is invalid")
        if require_terminal_event:
            _verify_single_stage_event(
                RunEventStore(self._root),
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
                expected_sha256=manifest_reference.sha256,
            )

    def _workflow_directory(
        self,
        task_id: str,
        workflow_id: str,
    ) -> Path:
        if not _TASK_PATTERN.fullmatch(task_id) or not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise CombinedResearchReportAssemblyError(
                "Invalid ResearchReport task or workflow identity"
            )
        directory = (self._root / task_id / "workflows" / workflow_id).resolve()
        if not directory.is_relative_to(self._root):
            raise CombinedResearchReportAssemblyError("ResearchReport path escapes run root")
        return directory


class CombinedResearchReportAssemblyWorkflow:
    """Assemble all current approved E2f and E2i blocks into one report."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: CombinedResearchReportAssemblyContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = CombinedResearchReportAssemblyStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = contract_registry or CombinedResearchReportAssemblyContractRegistry()

    def prepare(
        self,
        *,
        task_id: str,
        evidence_consumption_ids: Sequence[str],
        analysis_consumption_ids: Sequence[str],
    ) -> dict[str, Any]:
        source = _load_current_sources(
            root=self._root,
            task_id=task_id,
            evidence_consumption_ids=evidence_consumption_ids,
            analysis_consumption_ids=analysis_consumption_ids,
        )
        contract = self._registry.contract(
            "pca.reporting.claim_ledger_evidence_consumption",
            "0.1.0",
            "pca.reporting.claim_ledger_analysis_result_consumption",
            "0.1.0",
        )
        snapshot = self._registry.snapshot_payload(contract)
        existing = _find_existing_packet(
            root=self._root,
            task_id=task_id,
            source=source,
            contract_snapshot=snapshot,
        )
        prepared_at_utc = (
            str(existing["prepared_at_utc"])
            if existing is not None
            else datetime.now(UTC).isoformat()
        )
        workflow_id = (
            str(existing["workflow_id"])
            if existing is not None
            else _workflow_id(
                task_id=task_id,
                ledger_sha256=source["ledger_reference"].sha256,
                source_manifest_sha256s=[
                    item.sha256
                    for item in [
                        *source["evidence_manifest_references"],
                        *source["analysis_manifest_references"],
                    ]
                ],
                contract_snapshot_sha256=str(snapshot["snapshot_sha256"]),
                prepared_at_utc=prepared_at_utc,
            )
        )
        packet = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=snapshot,
            prepared_at_utc=prepared_at_utc,
        )
        _validate_packet(
            packet,
            evidence_manifests=source["evidence_manifests"],
            evidence_references=source["evidence_manifest_references"],
            analysis_manifests=source["analysis_manifests"],
            analysis_references=source["analysis_manifest_references"],
            ledger_snapshot=source["ledger_snapshot"],
            contract=contract.payload,
        )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_assembly_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.COMBINED_REPORT_ASSEMBLY_SOURCES_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:sources",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "COMBINED_RESEARCH_REPORT_DRAFT_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "report_id": packet["expected_research_report"]["report_id"],
            "run_state": state.to_dict(),
            "combined_research_report_assembly_packet": packet,
            "proposal_contract": {
                "combined_research_report_must_equal_expected": True,
                "all_active_evidence_and_analysis_records_required": True,
                "evidence_or_analysis_block_rewrite_allowed": False,
                "cross_source_narrative_or_inference_allowed": False,
                "complete_report_or_task_completion_claim_allowed": False,
                "abstract_causal_or_clinical_claim_allowed": False,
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
            artifact_type="combined_research_report_draft_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(check, packet=packet, proposal=proposal)
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_draft_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.COMBINED_RESEARCH_REPORT_DRAFT_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "COMBINED_RESEARCH_REPORT_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "combined_research_report_draft_check": check,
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
            "combined_research_report_draft_proposal",
            RunStage.COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "combined_research_report_draft_check",
            RunStage.COMBINED_RESEARCH_REPORT_DRAFT_CHECKED,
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
            artifact_type="combined_research_report_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.COMBINED_RESEARCH_REPORT_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_reference.sha256,
        )
        return {
            "status": "RESEARCHER_COMBINED_RESEARCH_REPORT_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "report_id": packet["expected_research_report"]["report_id"],
                "report_kind": "EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT",
                "report_status": "PARTIAL",
                "required_confirmations": [
                    "confirmed_complete_latest_ledger_block_sets",
                    "confirmed_evidence_blocks_exact",
                    "confirmed_analysis_blocks_exact",
                    "confirmed_citations_numbers_roles_and_provenance",
                    "confirmed_qc_figures_methods_limitations_and_boundaries",
                    "confirmed_partial_scope_and_uncompleted_branches",
                    "confirmed_no_cross_source_inference",
                    "confirmed_no_causal_clinical_or_task_completion_claim",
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
        assembly_id = _result_id(workflow_id)
        final_path = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / "final"
            / assembly_id
            / "combined_research_report_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="combined_research_report_researcher_decision",
            )
            if existing != dict(researcher_decision):
                raise EvidenceArtifactIntegrityError(
                    "Terminal ResearchReport already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                assembly_id=assembly_id,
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
            "combined_research_report_draft_proposal",
            RunStage.COMBINED_RESEARCH_REPORT_DRAFT_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "combined_research_report_review",
            RunStage.COMBINED_RESEARCH_REPORT_REVIEWED,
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
            artifact_type="combined_research_report_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_COMBINED_RESEARCH_REPORT_DECIDED,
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
            researcher_decision["action"] in {"APPROVE", "REVISE"} and review["action"] != "BLOCK"
        )
        manifest = _manifest_payload(
            packet=packet,
            proposal=chosen,
            decision=researcher_decision,
            status=("COMBINED_REPORT_APPROVED" if approved else "BLOCKED"),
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
            assembly_id=assembly_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_packet_and_contract(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise CombinedResearchReportAssemblyError(
                "Invalid ResearchReport assembly workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_assembly_packet",
        )
        source = _load_current_sources(
            root=self._root,
            task_id=task_id,
            evidence_consumption_ids=(packet["source_evidence_consumption_ids"]),
            analysis_consumption_ids=(packet["source_analysis_consumption_ids"]),
        )
        contract = validate_combined_research_report_assembly_contract_snapshot(
            packet["contract_snapshot"]
        )
        expected = _packet_payload(
            task_id=task_id,
            workflow_id=workflow_id,
            source=source,
            contract_snapshot=packet["contract_snapshot"],
            prepared_at_utc=str(packet["prepared_at_utc"]),
        )
        if packet != expected:
            raise EvidenceArtifactIntegrityError(
                "ResearchReport packet differs from latest verified ledger"
            )
        active = self._registry.contract(
            "pca.reporting.claim_ledger_evidence_consumption",
            "0.1.0",
            "pca.reporting.claim_ledger_analysis_result_consumption",
            "0.1.0",
        )
        if (
            active.sha256 != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise CombinedResearchReportAssemblyContractError(
                "Active ResearchReport assembly contract differs from snapshot"
            )
        _validate_packet(
            packet,
            evidence_manifests=source["evidence_manifests"],
            evidence_references=source["evidence_manifest_references"],
            analysis_manifests=source["analysis_manifests"],
            analysis_references=source["analysis_manifest_references"],
            ledger_snapshot=source["ledger_snapshot"],
            contract=contract,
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


def _load_current_sources(
    *,
    root: Path,
    task_id: str,
    evidence_consumption_ids: Sequence[str],
    analysis_consumption_ids: Sequence[str],
) -> dict[str, Any]:
    if not _TASK_PATTERN.fullmatch(task_id):
        raise CombinedResearchReportAssemblyError("Invalid combined ResearchReport task identity")
    evidence_ids = [str(item) for item in evidence_consumption_ids]
    analysis_ids = [str(item) for item in analysis_consumption_ids]
    if (
        not evidence_ids
        or len(evidence_ids) != len(set(evidence_ids))
        or any(not _EVIDENCE_CONSUMPTION_PATTERN.fullmatch(item) for item in evidence_ids)
    ):
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport requires unique valid E2f identities"
        )
    if (
        not analysis_ids
        or len(analysis_ids) != len(set(analysis_ids))
        or any(not _ANALYSIS_CONSUMPTION_PATTERN.fullmatch(item) for item in analysis_ids)
    ):
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport requires unique valid E2i identities"
        )
    ledger = ClaimLedgerStore(root)
    latest = ledger.latest(task_id=task_id)
    if latest is None:
        raise CombinedResearchReportAssemblyError("Task has no verified ClaimLedger snapshot")
    ledger_snapshot, ledger_reference = latest
    eligible_evidence_records = [
        item
        for item in ledger_snapshot["entries"]
        if item["status"] == "ACTIVE" and item["claim_record_type"] in _EVIDENCE_RECORD_TYPES
    ]
    eligible_analysis_records = [
        item
        for item in ledger_snapshot["entries"]
        if item["status"] == "ACTIVE" and item["claim_record_type"] == _ANALYSIS_RECORD_TYPE
    ]
    if not eligible_evidence_records or not eligible_analysis_records:
        raise CombinedResearchReportAssemblyError(
            "Latest ClaimLedger must contain at least one ACTIVE evidence "
            "record and one ACTIVE ANALYSIS_RESULT"
        )
    workflows = root / task_id / "workflows"
    evidence_store = ClaimLedgerReportConsumptionStore(root)
    evidence_manifests: list[dict[str, Any]] = []
    evidence_references: list[EvidenceArtifactReference] = []
    for consumption_id in evidence_ids:
        candidates = sorted(
            workflows.glob(
                "report_consumption_*/final/"
                f"{consumption_id}/"
                "claim_ledger_report_consumption_manifest.json"
            )
        )
        if len(candidates) != 1:
            raise CombinedResearchReportAssemblyError(
                "E2f consumption identity does not resolve uniquely"
            )
        raw = _read_json_object(candidates[0])
        manifest = evidence_store.load_manifest(
            task_id=task_id,
            workflow_id=str(raw["workflow_id"]),
            consumption_id=consumption_id,
        )
        reference = evidence_store.reference(
            candidates[0],
            artifact_type="claim_ledger_report_consumption_manifest",
        )
        if (
            manifest["status"] != "READY_FOR_REPORT_ASSEMBLY"
            or not manifest["can_proceed_to_report_assembly"]
            or manifest["report_evidence_block"] is None
            or manifest["source_artifacts"][0] != _reference_to_dict(ledger_reference)
            or manifest["source_snapshot_version"] != ledger_snapshot["version"]
        ):
            raise CombinedResearchReportAssemblyError(
                "E2f source is not approved against the latest ClaimLedger"
            )
        evidence_manifests.append(manifest)
        evidence_references.append(reference)

    analysis_store = AnalysisResultReportConsumptionStore(root)
    analysis_manifests: list[dict[str, Any]] = []
    analysis_references: list[EvidenceArtifactReference] = []
    for consumption_id in analysis_ids:
        candidates = sorted(
            workflows.glob(
                "analysis_result_consumption_*/final/"
                f"{consumption_id}/"
                "analysis_result_report_consumption_manifest.json"
            )
        )
        if len(candidates) != 1:
            raise CombinedResearchReportAssemblyError(
                "E2i consumption identity does not resolve uniquely"
            )
        raw = _read_json_object(candidates[0])
        manifest = analysis_store.load_manifest(
            task_id=task_id,
            workflow_id=str(raw["workflow_id"]),
            consumption_id=consumption_id,
        )
        reference = analysis_store.reference(
            candidates[0],
            artifact_type="analysis_result_report_consumption_manifest",
        )
        if (
            manifest["status"] != "READY_FOR_ANALYSIS_RESULT_REPORT_ASSEMBLY"
            or not manifest["can_proceed_to_analysis_result_report_assembly"]
            or manifest["analysis_result_report_block"] is None
            or manifest["source_artifacts"][0] != _reference_to_dict(ledger_reference)
            or manifest["source_snapshot_version"] != ledger_snapshot["version"]
        ):
            raise CombinedResearchReportAssemblyError(
                "E2i source is not approved against the latest ClaimLedger"
            )
        analysis_manifests.append(manifest)
        analysis_references.append(reference)

    evidence_eligible_ids = {item["record_id"] for item in eligible_evidence_records}
    evidence_selected_ids = [item["source_record_id"] for item in evidence_manifests]
    if (
        len(evidence_selected_ids) != len(set(evidence_selected_ids))
        or set(evidence_selected_ids) != evidence_eligible_ids
    ):
        missing = sorted(evidence_eligible_ids - set(evidence_selected_ids))
        unexpected = sorted(set(evidence_selected_ids) - evidence_eligible_ids)
        raise CombinedResearchReportAssemblyError(
            "E2f sources must cover every ACTIVE evidence record exactly once; "
            f"missing={missing}, unexpected={unexpected}"
        )
    analysis_eligible_ids = {item["record_id"] for item in eligible_analysis_records}
    analysis_selected_ids = [item["source_record_id"] for item in analysis_manifests]
    if (
        len(analysis_selected_ids) != len(set(analysis_selected_ids))
        or set(analysis_selected_ids) != analysis_eligible_ids
    ):
        missing = sorted(analysis_eligible_ids - set(analysis_selected_ids))
        unexpected = sorted(set(analysis_selected_ids) - analysis_eligible_ids)
        raise CombinedResearchReportAssemblyError(
            "E2i sources must cover every ACTIVE ANALYSIS_RESULT exactly once; "
            f"missing={missing}, unexpected={unexpected}"
        )

    evidence_paired = sorted(
        zip(evidence_manifests, evidence_references, strict=True),
        key=lambda item: (
            _SECTION_ORDER.index(item[0]["report_evidence_block"]["target_section"]),
            item[0]["source_record_id"],
        ),
    )
    evidence_manifests = [item[0] for item in evidence_paired]
    evidence_references = [item[1] for item in evidence_paired]
    analysis_paired = sorted(
        zip(analysis_manifests, analysis_references, strict=True),
        key=lambda item: item[0]["source_record_id"],
    )
    analysis_manifests = [item[0] for item in analysis_paired]
    analysis_references = [item[1] for item in analysis_paired]

    for manifests, block_field, label in (
        (evidence_manifests, "report_evidence_block", "evidence"),
        (
            analysis_manifests,
            "analysis_result_report_block",
            "analysis-result",
        ),
    ):
        duplicate_keys: set[str] = set()
        for manifest in manifests:
            block_value = manifest[block_field]
            key = json.dumps(
                {
                    "statement": block_value["statement"],
                    "scope": block_value["scope"],
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            if key in duplicate_keys:
                raise CombinedResearchReportAssemblyError(
                    f"Duplicate {label} statement and scope require ClaimLedger resolution"
                )
            duplicate_keys.add(key)
    return {
        "ledger_snapshot": ledger_snapshot,
        "ledger_reference": ledger_reference,
        "eligible_evidence_records": eligible_evidence_records,
        "eligible_analysis_records": eligible_analysis_records,
        "evidence_manifests": evidence_manifests,
        "evidence_manifest_references": evidence_references,
        "analysis_manifests": analysis_manifests,
        "analysis_manifest_references": analysis_references,
    }


def _find_existing_packet(
    *,
    root: Path,
    task_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
) -> dict[str, Any] | None:
    workflows = root / task_id / "workflows"
    if not workflows.exists():
        return None
    expected_evidence_ids = [item["consumption_id"] for item in source["evidence_manifests"]]
    expected_analysis_ids = [item["consumption_id"] for item in source["analysis_manifests"]]
    expected_evidence_references = [
        _reference_to_dict(item) for item in source["evidence_manifest_references"]
    ]
    expected_analysis_references = [
        _reference_to_dict(item) for item in source["analysis_manifest_references"]
    ]
    expected_ledger = _reference_to_dict(source["ledger_reference"])
    candidates: list[dict[str, Any]] = []
    store = CombinedResearchReportAssemblyStore(root)
    for path in sorted(
        workflows.glob(
            "combined_research_report_assembly_*/combined_research_report_assembly_packet.json"
        )
    ):
        raw = _read_json_object(path)
        workflow_id = str(raw.get("workflow_id", ""))
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise EvidenceArtifactIntegrityError(
                "Existing combined ResearchReport packet has invalid identity"
            )
        packet = store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="combined_research_report_assembly_packet",
        )
        if (
            packet["source_evidence_consumption_ids"] == expected_evidence_ids
            and packet["source_analysis_consumption_ids"] == expected_analysis_ids
            and packet["source_evidence_consumption_manifests"] == expected_evidence_references
            and packet["source_analysis_consumption_manifests"] == expected_analysis_references
            and packet["source_ledger_snapshot"] == expected_ledger
            and packet["contract_snapshot"] == contract_snapshot
        ):
            candidates.append(packet)
    if len(candidates) > 1:
        raise EvidenceArtifactIntegrityError(
            "Multiple combined ResearchReport packets bind the same source set"
        )
    return candidates[0] if candidates else None


def _verify_historical_sources(
    *,
    root: Path,
    packet: Mapping[str, Any],
) -> dict[str, Any]:
    ledger = ClaimLedgerStore(root)
    ledger_reference = _reference_from_dict(packet["source_ledger_snapshot"])
    snapshot = ledger.load_reference(ledger_reference)
    latest = ledger.latest(task_id=str(packet["task_id"]))
    if latest is None:
        raise EvidenceArtifactIntegrityError(
            "Combined ResearchReport source ledger chain is missing"
        )
    latest_snapshot, _ = latest
    expected_path = (
        Path(str(packet["task_id"]))
        / "claim_ledger"
        / "versions"
        / str(snapshot["snapshot_id"])
        / "claim_ledger_snapshot.json"
    ).as_posix()
    if (
        ledger_reference.relative_path != expected_path
        or latest_snapshot["entries"][: len(snapshot["entries"])] != snapshot["entries"]
    ):
        raise EvidenceArtifactIntegrityError(
            "Combined ResearchReport source snapshot is not a ledger-chain member"
        )

    evidence_store = ClaimLedgerReportConsumptionStore(root)
    evidence_manifests: list[dict[str, Any]] = []
    evidence_references: list[EvidenceArtifactReference] = []
    for raw_reference in packet["source_evidence_consumption_manifests"]:
        reference = _reference_from_dict(raw_reference)
        path = evidence_store.verify_reference(reference)
        raw = _read_json_object(path)
        manifest = evidence_store.load_manifest(
            task_id=str(packet["task_id"]),
            workflow_id=str(raw["workflow_id"]),
            consumption_id=str(raw["consumption_id"]),
        )
        if (
            manifest["source_artifacts"][0] != packet["source_ledger_snapshot"]
            or manifest["status"] != "READY_FOR_REPORT_ASSEMBLY"
            or manifest["report_evidence_block"] is None
        ):
            raise EvidenceArtifactIntegrityError(
                "Combined ResearchReport historical E2f source is invalid"
            )
        evidence_manifests.append(manifest)
        evidence_references.append(reference)

    analysis_store = AnalysisResultReportConsumptionStore(root)
    analysis_manifests: list[dict[str, Any]] = []
    analysis_references: list[EvidenceArtifactReference] = []
    for raw_reference in packet["source_analysis_consumption_manifests"]:
        reference = _reference_from_dict(raw_reference)
        path = analysis_store.verify_reference(reference)
        raw = _read_json_object(path)
        manifest = analysis_store.load_manifest(
            task_id=str(packet["task_id"]),
            workflow_id=str(raw["workflow_id"]),
            consumption_id=str(raw["consumption_id"]),
        )
        if (
            manifest["source_artifacts"][0] != packet["source_ledger_snapshot"]
            or manifest["status"] != "READY_FOR_ANALYSIS_RESULT_REPORT_ASSEMBLY"
            or manifest["analysis_result_report_block"] is None
        ):
            raise EvidenceArtifactIntegrityError(
                "Combined ResearchReport historical E2i source is invalid"
            )
        analysis_manifests.append(manifest)
        analysis_references.append(reference)
    return {
        "ledger_snapshot": snapshot,
        "evidence_manifests": evidence_manifests,
        "evidence_references": evidence_references,
        "analysis_manifests": analysis_manifests,
        "analysis_references": analysis_references,
    }


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
    prepared_at_utc: str,
) -> dict[str, Any]:
    report = _combined_research_report_payload(
        task_id=task_id,
        workflow_id=workflow_id,
        ledger_snapshot=source["ledger_snapshot"],
        ledger_reference=source["ledger_reference"],
        evidence_manifests=source["evidence_manifests"],
        evidence_manifest_references=source["evidence_manifest_references"],
        analysis_manifests=source["analysis_manifests"],
        analysis_manifest_references=source["analysis_manifest_references"],
        generated_at_utc=prepared_at_utc,
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "task_id": task_id,
        "ledger_id": source["ledger_snapshot"]["ledger_id"],
        "snapshot_version": source["ledger_snapshot"]["version"],
        "source_ledger_snapshot": _reference_to_dict(source["ledger_reference"]),
        "eligible_evidence_record_ids": [
            item["source_record_id"] for item in source["evidence_manifests"]
        ],
        "eligible_analysis_record_ids": [
            item["source_record_id"] for item in source["analysis_manifests"]
        ],
        "source_evidence_consumption_manifests": [
            _reference_to_dict(item) for item in source["evidence_manifest_references"]
        ],
        "source_evidence_consumption_ids": [
            item["consumption_id"] for item in source["evidence_manifests"]
        ],
        "source_analysis_consumption_manifests": [
            _reference_to_dict(item) for item in source["analysis_manifest_references"]
        ],
        "source_analysis_consumption_ids": [
            item["consumption_id"] for item in source["analysis_manifests"]
        ],
        "contract_snapshot": packet_safe_copy(contract_snapshot),
        "expected_research_report": report,
        "prepared_at_utc": prepared_at_utc,
    }


def _validate_packet(
    packet: Mapping[str, Any],
    *,
    evidence_manifests: Sequence[Mapping[str, Any]],
    evidence_references: Sequence[EvidenceArtifactReference],
    analysis_manifests: Sequence[Mapping[str, Any]],
    analysis_references: Sequence[EvidenceArtifactReference],
    ledger_snapshot: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(
        packet,
        "combined_research_report_assembly_packet.schema.json",
    )
    _validate_schema(
        packet["expected_research_report"],
        "combined_research_report.schema.json",
    )
    if (
        packet["ledger_id"] != ledger_snapshot["ledger_id"]
        or packet["snapshot_version"] != ledger_snapshot["version"]
        or packet["eligible_evidence_record_ids"]
        != [item["source_record_id"] for item in evidence_manifests]
        or packet["eligible_analysis_record_ids"]
        != [item["source_record_id"] for item in analysis_manifests]
        or packet["source_evidence_consumption_ids"]
        != [item["consumption_id"] for item in evidence_manifests]
        or packet["source_analysis_consumption_ids"]
        != [item["consumption_id"] for item in analysis_manifests]
        or packet["source_evidence_consumption_manifests"]
        != [_reference_to_dict(item) for item in evidence_references]
        or packet["source_analysis_consumption_manifests"]
        != [_reference_to_dict(item) for item in analysis_references]
        or contract["required_sections"] != list(_SECTION_ORDER)
    ):
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport packet source mapping is invalid"
        )
    eligible_evidence_ids = {
        item["record_id"]
        for item in ledger_snapshot["entries"]
        if item["status"] == "ACTIVE" and item["claim_record_type"] in _EVIDENCE_RECORD_TYPES
    }
    eligible_analysis_ids = {
        item["record_id"]
        for item in ledger_snapshot["entries"]
        if item["status"] == "ACTIVE" and item["claim_record_type"] == _ANALYSIS_RECORD_TYPE
    }
    if (
        set(packet["eligible_evidence_record_ids"]) != eligible_evidence_ids
        or set(packet["eligible_analysis_record_ids"]) != eligible_analysis_ids
    ):
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport packet does not cover every eligible ledger record"
        )
    expected_evidence_order = sorted(
        evidence_manifests,
        key=lambda item: (
            _SECTION_ORDER.index(item["report_evidence_block"]["target_section"]),
            item["source_record_id"],
        ),
    )
    expected_analysis_order = sorted(
        analysis_manifests,
        key=lambda item: item["source_record_id"],
    )
    for manifests, block_field in (
        (evidence_manifests, "report_evidence_block"),
        (analysis_manifests, "analysis_result_report_block"),
    ):
        duplicate_keys = [
            json.dumps(
                {
                    "statement": item[block_field]["statement"],
                    "scope": item[block_field]["scope"],
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for item in manifests
        ]
        if len(duplicate_keys) != len(set(duplicate_keys)):
            raise CombinedResearchReportAssemblyError(
                "Combined ResearchReport duplicate-within-type policy is invalid"
            )
    if (
        list(evidence_manifests) != expected_evidence_order
        or list(analysis_manifests) != expected_analysis_order
    ):
        raise CombinedResearchReportAssemblyError("Combined ResearchReport source order is invalid")
    ledger_reference = _reference_from_dict(packet["source_ledger_snapshot"])
    all_references = [*evidence_references, *analysis_references]
    expected_workflow_id = _workflow_id(
        task_id=str(packet["task_id"]),
        ledger_sha256=ledger_reference.sha256,
        source_manifest_sha256s=[item.sha256 for item in all_references],
        contract_snapshot_sha256=str(packet["contract_snapshot"]["snapshot_sha256"]),
        prepared_at_utc=str(packet["prepared_at_utc"]),
    )
    if packet["workflow_id"] != expected_workflow_id:
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport workflow identity differs from inputs"
        )
    expected = _combined_research_report_payload(
        task_id=str(packet["task_id"]),
        workflow_id=str(packet["workflow_id"]),
        ledger_snapshot=ledger_snapshot,
        ledger_reference=ledger_reference,
        evidence_manifests=evidence_manifests,
        evidence_manifest_references=evidence_references,
        analysis_manifests=analysis_manifests,
        analysis_manifest_references=analysis_references,
        generated_at_utc=str(packet["prepared_at_utc"]),
    )
    if packet["expected_research_report"] != expected:
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport packet differs from deterministic assembly"
        )


def _combined_research_report_payload(
    *,
    task_id: str,
    workflow_id: str,
    ledger_snapshot: Mapping[str, Any],
    ledger_reference: EvidenceArtifactReference,
    evidence_manifests: Sequence[Mapping[str, Any]],
    evidence_manifest_references: Sequence[EvidenceArtifactReference],
    analysis_manifests: Sequence[Mapping[str, Any]],
    analysis_manifest_references: Sequence[EvidenceArtifactReference],
    generated_at_utc: str,
) -> dict[str, Any]:
    report_id = _report_id(workflow_id)
    evidence_blocks = [
        packet_safe_copy(item["report_evidence_block"]) for item in evidence_manifests
    ]
    analysis_blocks = [
        packet_safe_copy(item["analysis_result_report_block"]) for item in analysis_manifests
    ]
    report_blocks = [*evidence_blocks, *analysis_blocks]
    content_units: list[dict[str, Any]] = []
    scope_texts = (
        (f"This report is a PARTIAL ResearchReport for task {task_id}."),
        (
            "It includes every approved E2f literature-evidence block and "
            "every approved E2i analysis-result block for the ACTIVE eligible "
            "records in the bound ClaimLedger snapshot."
        ),
        (
            "Literature evidence and analysis results remain in separate "
            "deterministic sections; no cross-source inference, abstract, "
            "causal conclusion, clinical claim, or task-completion decision "
            "is generated."
        ),
    )
    for index, text in enumerate(scope_texts):
        content_units.append(
            _content_unit(
                report_id=report_id,
                section_id="REPORT_SCOPE",
                source_kind="SYSTEM",
                content_kind="SYSTEM_SCOPE_DISCLOSURE",
                text=text,
                ordinal=index,
                claim_record_id=None,
                report_block_id=None,
                source_artifacts=[],
                scientific_claim=False,
            )
        )

    citation_index: list[dict[str, Any]] = []
    provenance_entries: list[dict[str, Any]] = []
    unique_pmids: list[str] = []
    for block_index, (manifest, manifest_reference) in enumerate(
        zip(
            evidence_manifests,
            evidence_manifest_references,
            strict=True,
        )
    ):
        block_value = manifest["report_evidence_block"]
        source_artifacts = [
            _reference_to_dict(manifest_reference),
            *manifest["source_artifacts"],
            *block_value["provenance"]["source_artifacts"],
        ]
        base = 10000 + block_index * 1000
        content_units.extend(
            [
                _content_unit(
                    report_id=report_id,
                    section_id=str(block_value["target_section"]),
                    source_kind="EVIDENCE",
                    content_kind="EVIDENCE_STATEMENT",
                    text=str(block_value["statement"]),
                    ordinal=base,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block_value["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=True,
                ),
                _content_unit(
                    report_id=report_id,
                    section_id=str(block_value["target_section"]),
                    source_kind="EVIDENCE",
                    content_kind="EVIDENCE_SCOPE",
                    text=_json_text(block_value["scope"]),
                    ordinal=base + 1,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block_value["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                ),
                _content_unit(
                    report_id=report_id,
                    section_id=str(block_value["target_section"]),
                    source_kind="EVIDENCE",
                    content_kind="CERTAINTY",
                    text=str(block_value["certainty"]),
                    ordinal=base + 2,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block_value["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                ),
                _content_unit(
                    report_id=report_id,
                    section_id=str(block_value["target_section"]),
                    source_kind="EVIDENCE",
                    content_kind="EVIDENCE_PATTERN",
                    text=str(block_value["evidence_pattern"]),
                    ordinal=base + 3,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block_value["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                ),
            ]
        )
        for limitation_index, limitation in enumerate(block_value["limitations"]):
            content_units.append(
                _content_unit(
                    report_id=report_id,
                    section_id="EVIDENCE_GAPS_AND_LIMITATIONS",
                    source_kind="EVIDENCE",
                    content_kind="LIMITATION",
                    text=str(limitation),
                    ordinal=base + 100 + limitation_index,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block_value["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                )
            )
        for citation_position, citation in enumerate(block_value["evidence_citations"]):
            pmid = str(citation["pmid"])
            if pmid not in unique_pmids:
                unique_pmids.append(pmid)
            citation_index.append(
                {
                    "citation_id": _stable_id(
                        "combined_report_citation",
                        report_id,
                        str(block_value["block_id"]),
                        str(citation_position),
                        pmid,
                    ),
                    "claim_record_id": manifest["source_record_id"],
                    "report_block_id": block_value["block_id"],
                    "pmid": pmid,
                    "classification": citation["classification"],
                    "evidence_span_ids": list(citation["evidence_span_ids"]),
                    "rationale": citation["rationale"],
                    "source_artifacts": packet_safe_copy(source_artifacts),
                }
            )
        provenance_entries.append(
            {
                "source_kind": "EVIDENCE",
                "claim_record_id": manifest["source_record_id"],
                "report_block_id": block_value["block_id"],
                "consumption_id": manifest["consumption_id"],
                "consumption_manifest": _reference_to_dict(manifest_reference),
                "ledger_snapshot": packet_safe_copy(manifest["source_artifacts"][0]),
                "admission_manifest": packet_safe_copy(manifest["source_artifacts"][1]),
                "source_artifacts": packet_safe_copy(block_value["provenance"]["source_artifacts"]),
            }
        )

    analysis_result_trace_index: list[dict[str, Any]] = []
    for block_index, (manifest, manifest_reference) in enumerate(
        zip(
            analysis_manifests,
            analysis_manifest_references,
            strict=True,
        )
    ):
        block_value = manifest["analysis_result_report_block"]
        source_artifacts = [
            _reference_to_dict(manifest_reference),
            *manifest["source_artifacts"],
            *block_value["provenance"]["source_artifacts"],
        ]
        base = 50000 + block_index * 1000
        common = {
            "report_id": report_id,
            "section_id": "ANALYSIS_RESULTS",
            "source_kind": "ANALYSIS",
            "claim_record_id": str(manifest["source_record_id"]),
            "report_block_id": str(block_value["block_id"]),
            "source_artifacts": source_artifacts,
        }
        analysis_units: list[dict[str, Any]] = [
            _content_unit(
                **common,
                content_kind="ANALYSIS_STATEMENT",
                text=str(block_value["statement"]),
                ordinal=base,
                scientific_claim=True,
            ),
            _content_unit(
                **common,
                content_kind="ANALYSIS_SCOPE",
                text=_json_text(block_value["scope"]),
                ordinal=base + 1,
            ),
            _content_unit(
                **common,
                content_kind="NORMALIZATION_PROFILE",
                text=_json_text(block_value["normalization_profile"]),
                ordinal=base + 2,
            ),
            _content_unit(
                **common,
                content_kind="COHORT_AND_ANALYSIS_UNIT",
                text=_json_text(block_value["cohort"]),
                ordinal=base + 3,
            ),
            _content_unit(
                **common,
                content_kind="ENDPOINT_OR_OUTCOME",
                text=_json_text(block_value["endpoint_or_outcome"]),
                ordinal=base + 4,
            ),
            _content_unit(
                **common,
                content_kind="PRIMARY_RESULT",
                text=_json_text(block_value["primary_result"]),
                ordinal=base + 5,
            ),
        ]
        for result_index, result in enumerate(block_value["secondary_results"]):
            analysis_units.append(
                _content_unit(
                    **common,
                    content_kind="SECONDARY_RESULT",
                    text=_json_text(result),
                    ordinal=base + 10 + result_index,
                )
            )
        counts_payload = _analysis_count_payload(block_value)
        analysis_units.extend(
            [
                _content_unit(
                    **common,
                    content_kind="ACTUAL_SAMPLE_EVENT_GROUP_COUNTS",
                    text=_json_text(counts_payload),
                    ordinal=base + 100,
                ),
                _content_unit(
                    **common,
                    content_kind="QC_SUMMARY",
                    text=_json_text(block_value["qc_summary"]),
                    ordinal=base + 101,
                ),
                _content_unit(
                    **common,
                    content_kind="FIGURES_AND_SOURCE_DATA",
                    text=_json_text(
                        {
                            "figures": block_value["figures"],
                            "source_data": block_value["source_data"],
                        }
                    ),
                    ordinal=base + 102,
                ),
                _content_unit(
                    **common,
                    content_kind="METHOD_PROVENANCE",
                    text=_json_text(block_value["method_provenance"]),
                    ordinal=base + 103,
                ),
                _content_unit(
                    **common,
                    content_kind="CLAIM_BOUNDARY",
                    text=str(block_value["claim_boundary"]),
                    ordinal=base + 104,
                ),
            ]
        )
        for limitation_index, limitation in enumerate(block_value["limitations"]):
            analysis_units.append(
                _content_unit(
                    **common,
                    content_kind="LIMITATION",
                    text=str(limitation),
                    ordinal=base + 200 + limitation_index,
                )
            )
        content_units.extend(analysis_units)
        by_kind: dict[str, list[dict[str, Any]]] = {}
        for unit in analysis_units:
            by_kind.setdefault(str(unit["content_kind"]), []).append(unit)
        primary_unit = by_kind["PRIMARY_RESULT"][0]
        counts_unit = by_kind["ACTUAL_SAMPLE_EVENT_GROUP_COUNTS"][0]
        analysis_result_trace_index.append(
            _analysis_trace_entry(
                report_id=report_id,
                manifest=manifest,
                block=block_value,
                source_artifacts=source_artifacts,
                result_payload=block_value["primary_result"],
                result_position="PRIMARY",
                result_index=0,
                result_content_unit_id=str(primary_unit["content_unit_id"]),
                counts_content_unit_id=str(counts_unit["content_unit_id"]),
            )
        )
        secondary_units = by_kind.get("SECONDARY_RESULT", [])
        for result_index, (result, unit) in enumerate(
            zip(
                block_value["secondary_results"],
                secondary_units,
                strict=True,
            )
        ):
            analysis_result_trace_index.append(
                _analysis_trace_entry(
                    report_id=report_id,
                    manifest=manifest,
                    block=block_value,
                    source_artifacts=source_artifacts,
                    result_payload=result,
                    result_position="SECONDARY",
                    result_index=result_index,
                    result_content_unit_id=str(unit["content_unit_id"]),
                    counts_content_unit_id=str(counts_unit["content_unit_id"]),
                )
            )
        provenance_entries.append(
            {
                "source_kind": "ANALYSIS",
                "claim_record_id": manifest["source_record_id"],
                "report_block_id": block_value["block_id"],
                "consumption_id": manifest["consumption_id"],
                "consumption_manifest": _reference_to_dict(manifest_reference),
                "ledger_snapshot": packet_safe_copy(manifest["source_artifacts"][0]),
                "admission_manifest": packet_safe_copy(manifest["source_artifacts"][1]),
                "source_artifacts": packet_safe_copy(block_value["provenance"]["source_artifacts"]),
            }
        )

    uncompleted_branches: list[dict[str, Any]] = []
    for index, (branch_id, status, reason) in enumerate(_UNCOMPLETED_BRANCHES):
        unit = _content_unit(
            report_id=report_id,
            section_id="UNCOMPLETED_BRANCHES",
            source_kind="SYSTEM",
            content_kind="UNCOMPLETED_BRANCH_DISCLOSURE",
            text=f"{branch_id}: {status}. {reason}",
            ordinal=90000 + index,
            claim_record_id=None,
            report_block_id=None,
            source_artifacts=[],
            scientific_claim=False,
        )
        content_units.append(unit)
        uncompleted_branches.append(
            {
                "branch_id": branch_id,
                "status": status,
                "reason": reason,
                "content_unit_id": unit["content_unit_id"],
            }
        )
    numeric_token_index = _numeric_token_index(
        report_id=report_id,
        content_units=content_units,
        citations=citation_index,
    )
    sections = []
    for position, section_id in enumerate(_SECTION_ORDER, start=1):
        sections.append(
            {
                "section_id": section_id,
                "position": position,
                "report_block_ids": [
                    str(block_item["block_id"])
                    for block_item in report_blocks
                    if block_item["target_section"] == section_id
                ],
                "content_unit_ids": [
                    str(unit["content_unit_id"])
                    for unit in content_units
                    if unit["section_id"] == section_id
                ],
            }
        )
    evidence_record_ids = [str(item["source_record_id"]) for item in evidence_manifests]
    analysis_record_ids = [str(item["source_record_id"]) for item in analysis_manifests]
    report = {
        "schema_version": "1.0.0",
        "report_id": report_id,
        "report_version": 1,
        "task_id": task_id,
        "report_kind": "EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT",
        "report_status": "PARTIAL",
        "title": f"Combined ResearchReport for task {task_id}",
        "generated_at_utc": generated_at_utc,
        "generated_by": "DETERMINISTIC_E2J_COMBINED_ASSEMBLER_V0.1",
        "source_ledger": {
            "ledger_id": ledger_snapshot["ledger_id"],
            "snapshot_id": ledger_snapshot["snapshot_id"],
            "snapshot_version": ledger_snapshot["version"],
            "artifact": _reference_to_dict(ledger_reference),
        },
        "source_record_ids": [
            *evidence_record_ids,
            *analysis_record_ids,
        ],
        "source_evidence_record_ids": evidence_record_ids,
        "source_analysis_record_ids": analysis_record_ids,
        "source_evidence_consumption_manifests": [
            _reference_to_dict(item) for item in evidence_manifest_references
        ],
        "source_analysis_consumption_manifests": [
            _reference_to_dict(item) for item in analysis_manifest_references
        ],
        "section_order": list(_SECTION_ORDER),
        "sections": sections,
        "report_blocks": report_blocks,
        "content_units": content_units,
        "citation_index": citation_index,
        "numeric_token_index": numeric_token_index,
        "analysis_result_trace_index": analysis_result_trace_index,
        "provenance_entries": provenance_entries,
        "uncompleted_branches": uncompleted_branches,
        "input_evidence_block_count": len(evidence_blocks),
        "input_analysis_block_count": len(analysis_blocks),
        "evidence_claim_statement_count": len(evidence_blocks),
        "analysis_claim_statement_count": len(analysis_blocks),
        "limitation_sentence_count": sum(
            len(block_item["limitations"]) for block_item in report_blocks
        ),
        "unique_pmids": unique_pmids,
        "task_completion_asserted": False,
        "complete_research_report": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "inference_or_hypothesis_authorized": False,
    }
    _validate_schema(report, "combined_research_report.schema.json")
    return report


def _analysis_count_payload(
    block: Mapping[str, Any],
) -> dict[str, Any]:
    cohort = block["cohort"]
    keys = (
        "n_total",
        "event_count",
        "events",
        "group_counts",
        "groups",
        "analysis_sample_count",
        "complete_case_n",
    )
    return {
        "cohort": packet_safe_copy(cohort),
        "explicit_count_fields": {
            key: packet_safe_copy(cohort[key]) for key in keys if key in cohort
        },
    }


def _analysis_trace_entry(
    *,
    report_id: str,
    manifest: Mapping[str, Any],
    block: Mapping[str, Any],
    source_artifacts: Sequence[Mapping[str, Any]],
    result_payload: Mapping[str, Any],
    result_position: str,
    result_index: int,
    result_content_unit_id: str,
    counts_content_unit_id: str,
) -> dict[str, Any]:
    return {
        "trace_id": _stable_id(
            "analysis_result_trace",
            report_id,
            str(block["block_id"]),
            result_position,
            str(result_index),
            _json_text(result_payload),
        ),
        "claim_record_id": manifest["source_record_id"],
        "report_block_id": block["block_id"],
        "result_position": result_position,
        "result_index": result_index,
        "result_role": result_payload["result_role"],
        "result_payload": packet_safe_copy(result_payload),
        "cohort": packet_safe_copy(block["cohort"]),
        "endpoint_or_outcome": packet_safe_copy(block["endpoint_or_outcome"]),
        "result_content_unit_id": result_content_unit_id,
        "counts_content_unit_id": counts_content_unit_id,
        "source_artifacts": packet_safe_copy(source_artifacts),
    }


def _json_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _content_unit(
    *,
    report_id: str,
    section_id: str,
    source_kind: str,
    content_kind: str,
    text: str,
    ordinal: int,
    claim_record_id: str | None,
    report_block_id: str | None,
    source_artifacts: Sequence[Mapping[str, Any]],
    scientific_claim: bool = False,
) -> dict[str, Any]:
    return {
        "content_unit_id": _stable_id(
            "combined_report_content",
            report_id,
            section_id,
            source_kind,
            content_kind,
            str(ordinal),
            text,
        ),
        "section_id": section_id,
        "source_kind": source_kind,
        "content_kind": content_kind,
        "text": text,
        "claim_record_id": claim_record_id,
        "report_block_id": report_block_id,
        "source_artifacts": packet_safe_copy(source_artifacts),
        "scientific_claim": scientific_claim,
    }


def _numeric_token_index(
    *,
    report_id: str,
    content_units: Sequence[Mapping[str, Any]],
    citations: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for unit in content_units:
        if unit["claim_record_id"] is None:
            continue
        for occurrence, match in enumerate(_NUMBER_PATTERN.finditer(str(unit["text"]))):
            result.append(
                {
                    "numeric_token_id": _stable_id(
                        "numeric_token",
                        report_id,
                        str(unit["content_unit_id"]),
                        str(occurrence),
                        match.group(0),
                    ),
                    "numeric_text": match.group(0),
                    "numeric_kind": "SOURCE_TEXT_TOKEN",
                    "content_unit_id": unit["content_unit_id"],
                    "claim_record_id": unit["claim_record_id"],
                    "report_block_id": unit["report_block_id"],
                    "source_artifacts": packet_safe_copy(unit["source_artifacts"]),
                }
            )
    for citation in citations:
        result.append(
            {
                "numeric_token_id": _stable_id(
                    "numeric_token",
                    report_id,
                    str(citation["citation_id"]),
                    "PMID",
                    str(citation["pmid"]),
                ),
                "numeric_text": citation["pmid"],
                "numeric_kind": "CITATION_IDENTIFIER",
                "content_unit_id": None,
                "claim_record_id": citation["claim_record_id"],
                "report_block_id": citation["report_block_id"],
                "source_artifacts": packet_safe_copy(citation["source_artifacts"]),
            }
        )
    return result


def _validate_proposal(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
) -> None:
    _validate_schema(
        proposal,
        "combined_research_report_draft_proposal.schema.json",
    )
    _validate_schema(
        proposal["research_report"],
        "combined_research_report.schema.json",
    )
    expected = packet["expected_research_report"]
    prohibited_flags = (
        "source_blocks_rewritten",
        "source_scope_broadened",
        "certainty_regraded",
        "analysis_result_or_role_changed",
        "sample_event_or_group_counts_changed",
        "citations_or_limitations_omitted",
        "qc_figure_source_data_or_method_omitted",
        "uncompleted_branches_omitted",
        "cross_source_narrative_added",
        "inference_or_hypothesis_added",
        "abstract_or_conclusion_added",
        "causal_or_clinical_claim_added",
        "task_completion_claim_added",
    )
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["report_id"] != expected["report_id"]
        or proposal["research_report"] != expected
        or any(proposal[field] for field in prohibited_flags)
    ):
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport proposal rewrites, omits, changes, "
            "or broadens deterministic content"
        )


def _check_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    checked_at_utc: str | None = None,
) -> dict[str, Any]:
    report = proposal["research_report"]
    report_content = _canonical_json_bytes(report)
    markdown_content = _render_markdown(report).encode("utf-8")
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "report_id": report["report_id"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "evidence_block_count": report["input_evidence_block_count"],
        "analysis_block_count": report["input_analysis_block_count"],
        "content_unit_count": len(report["content_units"]),
        "citation_count": len(report["citation_index"]),
        "numeric_token_count": len(report["numeric_token_index"]),
        "analysis_result_trace_count": len(report["analysis_result_trace_index"]),
        "combined_research_report_sha256": _sha256(report_content),
        "rendered_markdown_sha256": _sha256(markdown_content),
        "rendered_markdown_byte_size": len(markdown_content),
        "checked_at_utc": checked_at_utc or datetime.now(UTC).isoformat(),
    }


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> None:
    _validate_schema(
        check,
        "combined_research_report_draft_check.schema.json",
    )
    _validate_proposal(proposal, packet=packet)
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=str(check["checked_at_utc"]),
    )
    if check != expected:
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport check differs from recalculation"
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
        "combined_research_report_review.schema.json",
    )
    dimensions = review["dimension_reviews"]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["report_id"] != packet["expected_research_report"]["report_id"]
        or review["reviewer_id"] == proposal["proposer_id"]
        or not review["independent_review"]
        or [item.get("dimension") for item in dimensions] != contract["review_dimensions"]
        or any(
            item.get("judgement") not in {"PASS", "CONCERN", "BLOCK"}
            or not isinstance(item.get("rationale"), str)
            or not item["rationale"].strip()
            for item in dimensions
        )
    ):
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport review is invalid or nonindependent"
        )
    judgements = [item["judgement"] for item in dimensions]
    replacement = review["replacement_proposal"]
    action = review["action"]
    if action == "AGREE":
        if replacement is not None or any(item != "PASS" for item in judgements):
            raise CombinedResearchReportAssemblyError(
                "AGREE combined review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if replacement is None or "CONCERN" not in judgements or "BLOCK" in judgements:
            raise CombinedResearchReportAssemblyError(
                "REVISE combined review requires concern and replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None or "BLOCK" not in judgements:
        raise CombinedResearchReportAssemblyError(
            "BLOCK combined review requires a blocking dimension"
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
        "combined_research_report_researcher_decision.schema.json",
    )
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["report_id"] != packet["expected_research_report"]["report_id"]
    ):
        raise CombinedResearchReportAssemblyError(
            "Researcher combined-report decision identity is invalid"
        )
    action = decision["action"]
    statements = {
        "APPROVE": ("I_APPROVE_THIS_PARTIAL_EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT"),
        "REVISE": "I_REQUEST_COMBINED_RESEARCH_REPORT_REVISION",
        "BLOCK": "I_BLOCK_THIS_COMBINED_RESEARCH_REPORT",
    }
    if decision["confirmation_statement"] != statements[action]:
        raise CombinedResearchReportAssemblyError(
            "Researcher combined-report confirmation statement is invalid"
        )
    confirmations = (
        "confirmed_complete_latest_ledger_block_sets",
        "confirmed_evidence_blocks_exact",
        "confirmed_analysis_blocks_exact",
        "confirmed_citations_numbers_roles_and_provenance",
        "confirmed_qc_figures_methods_limitations_and_boundaries",
        "confirmed_partial_scope_and_uncompleted_branches",
        "confirmed_no_cross_source_inference",
        "confirmed_no_causal_clinical_or_task_completion_claim",
    )
    replacement = decision["replacement_proposal"]
    if action in {"APPROVE", "REVISE"}:
        if not all(decision[field] for field in confirmations):
            raise CombinedResearchReportAssemblyError(
                "Positive combined-report decision lacks confirmations"
            )
    elif any(decision[field] for field in confirmations) or replacement:
        raise CombinedResearchReportAssemblyError(
            "BLOCK combined-report decision cannot confirm or replace"
        )
    if review["action"] == "BLOCK" and action != "BLOCK":
        raise CombinedResearchReportAssemblyError("Reviewer BLOCK cannot be overridden")
    if review["action"] == "REVISE" and action == "APPROVE":
        raise CombinedResearchReportAssemblyError("Reviewer REVISE cannot be directly approved")
    if action == "APPROVE":
        if replacement is not None:
            raise CombinedResearchReportAssemblyError(
                "APPROVE combined-report decision cannot replace the report"
            )
    elif action == "REVISE":
        if replacement is None:
            raise CombinedResearchReportAssemblyError(
                "REVISE combined-report decision requires replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise CombinedResearchReportAssemblyError(
            "BLOCK combined-report decision cannot include replacement"
        )
    _validate_proposal(proposal, packet=packet)


def _chosen_proposal(
    *,
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
) -> dict[str, Any]:
    if decision["action"] == "REVISE":
        return packet_safe_copy(decision["replacement_proposal"])
    if review["action"] == "REVISE":
        return packet_safe_copy(review["replacement_proposal"])
    return packet_safe_copy(proposal)


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    researcher_decided_at_utc: str,
    event_log_relative_path: str,
    store: CombinedResearchReportAssemblyStore,
) -> dict[str, Any]:
    approved = status == "COMBINED_REPORT_APPROVED"
    report = packet_safe_copy(proposal["research_report"]) if approved else None
    assembly_id = _result_id(str(packet["workflow_id"]))
    final_directory = (
        store.root
        / str(packet["task_id"])
        / "workflows"
        / str(packet["workflow_id"])
        / "final"
        / assembly_id
    )
    report_reference = None
    markdown_reference = None
    if approved and report is not None:
        report_reference = _reference_for_content(
            final_directory / "research_report.json",
            root=store.root,
            artifact_type="combined_research_report",
            media_type="application/json",
            content=_canonical_json_bytes(report),
        )
        markdown_reference = _reference_for_content(
            final_directory / "research_report.md",
            root=store.root,
            artifact_type="combined_research_report_markdown",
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
        "capability_id": "pca.reporting.combined_research_report_assembly",
        "capability_version": "0.1.0",
        "assembly_id": assembly_id,
        "workflow_id": packet["workflow_id"],
        "report_id": packet["expected_research_report"]["report_id"],
        "report_version": 1,
        "task_id": packet["task_id"],
        "ledger_id": packet["ledger_id"],
        "source_snapshot_version": packet["snapshot_version"],
        "status": status,
        "report_kind": "EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT",
        "report_status": "PARTIAL",
        "selected_evidence_record_ids": list(packet["eligible_evidence_record_ids"]),
        "selected_analysis_record_ids": list(packet["eligible_analysis_record_ids"]),
        "final_proposal": packet_safe_copy(proposal),
        "research_report": report,
        "source_artifacts": [
            packet_safe_copy(packet["source_ledger_snapshot"]),
            *packet_safe_copy(packet["source_evidence_consumption_manifests"]),
            *packet_safe_copy(packet["source_analysis_consumption_manifests"]),
        ],
        "stage_artifacts": stage_artifacts,
        "report_json_artifact": (
            _reference_to_dict(report_reference) if report_reference is not None else None
        ),
        "report_markdown_artifact": (
            _reference_to_dict(markdown_reference) if markdown_reference is not None else None
        ),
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
        "researcher_decided_at_utc": researcher_decided_at_utc,
        "combined_research_report_created": approved,
        "human_readable_report_created": approved,
        "can_release_to_researcher": approved,
        "complete_research_report_generated": False,
        "can_mark_research_task_complete": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "inference_or_hypothesis_authorized": False,
        "warnings": [
            (
                "This is a PARTIAL evidence-and-analysis ResearchReport; "
                "it is not a complete scientific task report."
            ),
            (
                "Literature evidence and analysis results remain in separate "
                "sections; E2j does not generate a cross-source inference."
            ),
            (
                "INFERENCE and HYPOTHESIS admission, ResearchPlan alignment, "
                "and ResearchTask completion remain unimplemented or unassessed."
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
        "combined_research_report_manifest.schema.json",
    )
    approved = manifest["status"] == "COMBINED_REPORT_APPROVED"
    if (
        manifest["combined_research_report_created"] is not approved
        or manifest["human_readable_report_created"] is not approved
        or manifest["can_release_to_researcher"] is not approved
        or manifest["complete_research_report_generated"]
        or manifest["can_mark_research_task_complete"]
        or manifest["abstract_conclusion_authorized"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
        or manifest["inference_or_hypothesis_authorized"]
    ):
        raise CombinedResearchReportAssemblyError(
            "Combined ResearchReport manifest gates are inconsistent"
        )
    if approved:
        report = manifest["research_report"]
        if (
            report != manifest["final_proposal"]["research_report"]
            or report["report_status"] != "PARTIAL"
            or report["report_kind"] != "EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT"
            or report["complete_research_report"]
            or report["task_completion_asserted"]
            or report["inference_or_hypothesis_authorized"]
        ):
            raise CombinedResearchReportAssemblyError(
                "Approved combined ResearchReport scope differs from proposal"
            )
        _validate_schema(
            report,
            "combined_research_report.schema.json",
        )
    elif (
        manifest["research_report"] is not None
        or manifest["report_json_artifact"] is not None
        or manifest["report_markdown_artifact"] is not None
    ):
        raise CombinedResearchReportAssemblyError(
            "Blocked combined ResearchReport cannot emit report files"
        )


def _render_markdown(report: Mapping[str, Any]) -> str:
    units = {str(item["content_unit_id"]): item for item in report["content_units"]}
    blocks = {str(item["block_id"]): item for item in report["report_blocks"]}
    citations_by_block: dict[str, list[Mapping[str, Any]]] = {}
    for citation in report["citation_index"]:
        citations_by_block.setdefault(
            str(citation["report_block_id"]),
            [],
        ).append(citation)
    lines = [
        f"# {report['title']}",
        "",
        f"- Report ID: {report['report_id']}",
        f"- Version: {report['report_version']}",
        f"- Status: {report['report_status']}",
        f"- Kind: {report['report_kind']}",
        f"- Task: {report['task_id']}",
        f"- Generated: {report['generated_at_utc']}",
        "",
    ]
    headings = {
        "REPORT_SCOPE": "Report scope",
        "EVIDENCE_SYNTHESIS": "Evidence synthesis",
        "EVIDENCE_GAPS_AND_LIMITATIONS": ("Evidence gaps and limitations"),
        "ANALYSIS_RESULTS": "Analysis results",
        "UNCOMPLETED_BRANCHES": "Uncompleted branches",
        "PROVENANCE": "Provenance",
    }
    for section in report["sections"]:
        section_id = str(section["section_id"])
        if section_id not in headings:
            raise CombinedResearchReportAssemblyError(
                f"Unsupported combined ResearchReport section: {section_id}"
            )
        lines.extend([f"## {headings[section_id]}", ""])
        if section_id == "REPORT_SCOPE":
            for unit_id in section["content_unit_ids"]:
                lines.extend([str(units[unit_id]["text"]), ""])
        elif section_id in {
            "EVIDENCE_SYNTHESIS",
            "EVIDENCE_GAPS_AND_LIMITATIONS",
        }:
            for block_id in section["report_block_ids"]:
                block_value = blocks[str(block_id)]
                block_units = [
                    units[item]
                    for item in section["content_unit_ids"]
                    if units[item]["report_block_id"] == block_id
                    and units[item]["content_kind"] != "LIMITATION"
                ]
                by_kind = {str(item["content_kind"]): item for item in block_units}
                statement = by_kind["EVIDENCE_STATEMENT"]
                lines.extend(
                    [
                        f"### Evidence block {block_id}",
                        "",
                        _escape_markdown_text(str(statement["text"])),
                        "",
                        f"- ClaimRecord: {statement['claim_record_id']}",
                        f"- Block kind: {block_value['block_kind']}",
                        f"- Certainty: {by_kind['CERTAINTY']['text']}",
                        (f"- Evidence pattern: {by_kind['EVIDENCE_PATTERN']['text']}"),
                    ]
                )
                _append_indented_json(
                    lines,
                    "Scope",
                    json.loads(str(by_kind["EVIDENCE_SCOPE"]["text"])),
                )
                lines.extend(["", "Citations:", ""])
                for citation in citations_by_block.get(str(block_id), []):
                    spans = ", ".join(citation["evidence_span_ids"])
                    lines.append(
                        f"- PMID {citation['pmid']}; {citation['classification']}; spans: {spans}"
                    )
                lines.append("")
            limitations = [
                units[item]
                for item in section["content_unit_ids"]
                if units[item]["content_kind"] == "LIMITATION"
                and units[item]["source_kind"] == "EVIDENCE"
            ]
            if limitations:
                lines.extend(["### Retained evidence limitations", ""])
                for unit in limitations:
                    lines.append(
                        f"- [{unit['claim_record_id']}] {_escape_markdown_text(str(unit['text']))}"
                    )
                lines.append("")
        elif section_id == "ANALYSIS_RESULTS":
            for block_id in section["report_block_ids"]:
                block_value = blocks[str(block_id)]
                lines.extend(
                    [
                        f"### Analysis block {block_id}",
                        "",
                        _escape_markdown_text(str(block_value["statement"])),
                        "",
                        f"- ClaimRecord: {block_value['claim_record_id']}",
                        f"- Block kind: {block_value['block_kind']}",
                        (
                            "- Result boundary: association only; no causal or "
                            "clinical authorization."
                        ),
                    ]
                )
                for label, value in (
                    ("Normalization profile", block_value["normalization_profile"]),
                    ("Scope", block_value["scope"]),
                    ("Cohort and analysis unit", block_value["cohort"]),
                    ("Endpoint or outcome", block_value["endpoint_or_outcome"]),
                    ("Primary result", block_value["primary_result"]),
                    ("Secondary results", block_value["secondary_results"]),
                    ("QC summary", block_value["qc_summary"]),
                    ("Figures", block_value["figures"]),
                    ("Source Data", block_value["source_data"]),
                    ("Method provenance", block_value["method_provenance"]),
                ):
                    _append_indented_json(lines, label, value)
                lines.extend(["", "Retained analysis limitations:", ""])
                for limitation in block_value["limitations"]:
                    lines.append(f"- {_escape_markdown_text(str(limitation))}")
                lines.extend(
                    [
                        "",
                        "Claim boundary:",
                        "",
                        _escape_markdown_text(str(block_value["claim_boundary"])),
                        "",
                    ]
                )
        elif section_id == "UNCOMPLETED_BRANCHES":
            for branch in report["uncompleted_branches"]:
                lines.append(f"- {branch['branch_id']} — {branch['status']}: {branch['reason']}")
            lines.append("")
        elif section_id == "PROVENANCE":
            for entry in report["provenance_entries"]:
                consumption_reference = entry["consumption_manifest"]
                ledger_reference = entry["ledger_snapshot"]
                admission_reference = entry["admission_manifest"]
                stage_label = "E2f/E2e" if entry["source_kind"] == "EVIDENCE" else "E2i/E2h"
                lines.extend(
                    [
                        (
                            f"- {entry['source_kind']} ClaimRecord "
                            f"{entry['claim_record_id']} to block "
                            f"{entry['report_block_id']} to {stage_label} "
                            f"consumption {entry['consumption_id']}"
                        ),
                        (
                            "  - Consumption manifest: "
                            f"{consumption_reference['relative_path']} "
                            f"(SHA-256 {consumption_reference['sha256']})"
                        ),
                        (
                            "  - ClaimLedger snapshot: "
                            f"{ledger_reference['relative_path']} "
                            f"(SHA-256 {ledger_reference['sha256']})"
                        ),
                        (
                            "  - Admission manifest: "
                            f"{admission_reference['relative_path']} "
                            f"(SHA-256 {admission_reference['sha256']})"
                        ),
                    ]
                )
                for source_reference in entry["source_artifacts"]:
                    lines.append(
                        "  - Upstream source Artifact: "
                        f"{source_reference['relative_path']} "
                        f"(SHA-256 {source_reference['sha256']})"
                    )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _append_indented_json(
    lines: list[str],
    label: str,
    value: Any,
) -> None:
    lines.extend(["", f"{label}:", ""])
    lines.extend(
        f"    {line}"
        for line in json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        ).splitlines()
    )
    lines.append("")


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


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "workflow_id": manifest["workflow_id"],
        "report_id": manifest["report_id"],
        "assembly_id": manifest["assembly_id"],
        "run_state": packet_safe_copy(run_state),
        "combined_research_report_manifest": packet_safe_copy(manifest),
    }


def _workflow_id(
    *,
    task_id: str,
    ledger_sha256: str,
    source_manifest_sha256s: Sequence[str],
    contract_snapshot_sha256: str,
    prepared_at_utc: str,
) -> str:
    return _stable_id(
        "combined_research_report_assembly",
        task_id,
        ledger_sha256,
        *source_manifest_sha256s,
        contract_snapshot_sha256,
        prepared_at_utc,
    )


def _result_id(workflow_id: str) -> str:
    return _stable_id("combined_research_report_result", workflow_id)


def _report_id(workflow_id: str) -> str:
    return _stable_id("combined_research_report", workflow_id)


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def _reference_for_content(
    target: Path,
    *,
    root: Path,
    artifact_type: str,
    media_type: str,
    content: bytes,
) -> EvidenceArtifactReference:
    resolved = target.expanduser().resolve()
    if not resolved.is_relative_to(root):
        raise EvidenceArtifactIntegrityError("Prospective ResearchReport Artifact escapes run root")
    return EvidenceArtifactReference(
        artifact_type=artifact_type,
        relative_path=resolved.relative_to(root).as_posix(),
        sha256=_sha256(content),
        byte_size=len(content),
        media_type=media_type,
    )


def packet_safe_copy(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _validate_schema(
    payload: Mapping[str, Any],
    schema_name: str,
) -> None:
    project_root = resource_root()
    try:
        schema = json.loads((project_root / "schemas" / schema_name).read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        ).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise CombinedResearchReportAssemblyError(
            f"ResearchReport Artifact failed schema validation: {schema_name}"
        ) from error
