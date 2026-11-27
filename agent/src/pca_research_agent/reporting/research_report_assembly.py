"""Audited E2g assembly of exact E2f blocks into a partial ResearchReport."""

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
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionStore,
)
from pca_research_agent.reporting.research_report_contracts import (
    ResearchReportAssemblyContractError,
    ResearchReportAssemblyContractRegistry,
    validate_research_report_assembly_contract_snapshot,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CONSUMPTION_PATTERN = re.compile(
    r"^report_consumption_result_[0-9a-f]{16}$"
)
_WORKFLOW_PATTERN = re.compile(
    r"^research_report_assembly_[0-9a-f]{16}$"
)
_RESULT_PATTERN = re.compile(r"^research_report_result_[0-9a-f]{16}$")
_REPORT_PATTERN = re.compile(r"^research_report_[0-9a-f]{16}$")
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?%?"
)
_ALLOWED_RECORD_TYPES = {"SOURCE_EVIDENCE", "UNANSWERED"}
_SECTION_ORDER = (
    "REPORT_SCOPE",
    "EVIDENCE_SYNTHESIS",
    "EVIDENCE_GAPS_AND_LIMITATIONS",
    "UNCOMPLETED_BRANCHES",
    "PROVENANCE",
)
_UNCOMPLETED_BRANCHES = (
    (
        "ANALYSIS_RESULT_ADMISSION",
        "NOT_IMPLEMENTED",
        "ANALYSIS_RESULT admission is not implemented in E2g v0.1.",
    ),
    (
        "INFERENCE_ADMISSION",
        "NOT_IMPLEMENTED",
        "INFERENCE admission is not implemented in E2g v0.1.",
    ),
    (
        "HYPOTHESIS_ADMISSION",
        "NOT_IMPLEMENTED",
        "HYPOTHESIS admission is not implemented in E2g v0.1.",
    ),
    (
        "RESEARCH_PLAN_EXECUTION_ALIGNMENT",
        "NOT_ASSESSED",
        "E2g v0.1 does not assert ResearchPlan execution or ResearchTask completion.",
    ),
    (
        "FIGURE_AND_NUMERIC_RESULT_INTEGRATION",
        "NOT_INCLUDED",
        "Figures and admitted analysis-result tables are outside E2g v0.1.",
    ),
)
_CHECKS = (
    "LATEST_LEDGER_HASH_CHAIN_VERIFIED_AT_ASSEMBLY",
    "ALL_ACTIVE_ELIGIBLE_RECORDS_SELECTED",
    "ONE_APPROVED_E2F_MANIFEST_PER_RECORD",
    "ALL_SOURCES_SHARE_ONE_LEDGER_SNAPSHOT",
    "DUPLICATE_STATEMENT_AND_SCOPE_REJECTED",
    "DETERMINISTIC_SECTION_ORDER_RECALCULATED",
    "EXACT_REPORT_BLOCKS_RETAINED",
    "CLAIM_STATEMENTS_RETAINED_VERBATIM",
    "SCOPES_CERTAINTY_AND_EVIDENCE_PATTERN_RETAINED",
    "ALL_CITATIONS_AND_LIMITATIONS_RETAINED",
    "EVERY_RENDERED_CONTENT_UNIT_HAS_PROVENANCE",
    "NUMERIC_TOKENS_BOUND_TO_SOURCE_CONTENT",
    "UNCOMPLETED_BRANCHES_DISCLOSED",
    "PARTIAL_EVIDENCE_ONLY_STATUS_RETAINED",
    "NO_ABSTRACT_CONCLUSION_OR_CROSS_CLAIM_NARRATIVE",
    "NO_CAUSAL_OR_CLINICAL_AUTHORIZATION",
)


class ResearchReportAssemblyError(RuntimeError):
    """Raised when E2g cannot advance safely."""


class ResearchReportAssemblyStore:
    """Persist immutable E2g stages and terminal report bundles."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "research_report_assembly_packet": (
            "research_report_assembly_packet.json"
        ),
        "research_report_draft_proposal": (
            "research_report_draft_proposal.json"
        ),
        "research_report_draft_check": (
            "research_report_draft_check.json"
        ),
        "research_report_review": "research_report_review.json",
        "research_report_researcher_decision": (
            "research_report_researcher_decision.json"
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
            raise ResearchReportAssemblyError(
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
            raise ResearchReportAssemblyError(
                f"Unsupported report-assembly stage: {artifact_type}"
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
        media_type: str = "application/json",
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact is outside run root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact is empty"
            )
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
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact is missing"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
        ):
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact integrity failed"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact path escapes run root"
            )
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        assembly_id = str(manifest["assembly_id"])
        final_directory = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / assembly_id
        )
        expected_index = (
            (final_directory / "artifact_index.json")
            .relative_to(self._root)
            .as_posix()
        )
        if manifest["artifact_index_relative_path"] != expected_index:
            raise ResearchReportAssemblyError(
                "ResearchReport index path differs from identity"
            )
        manifest_content = _canonical_json_bytes(manifest)
        _reject_credentials(manifest_content)
        manifest_path = final_directory / "research_report_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="research_report_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(manifest_content),
            byte_size=len(manifest_content),
            media_type="application/json",
        )
        report_content: bytes | None = None
        markdown_content: bytes | None = None
        if manifest["status"] == "EVIDENCE_REPORT_APPROVED":
            report_content = _canonical_json_bytes(manifest["research_report"])
            markdown_content = _render_markdown(
                manifest["research_report"]
            ).encode("utf-8")
            expected_report_reference = _reference_for_content(
                final_directory / "research_report.json",
                root=self._root,
                artifact_type="research_report",
                media_type="application/json",
                content=report_content,
            )
            expected_markdown_reference = _reference_for_content(
                final_directory / "research_report.md",
                root=self._root,
                artifact_type="research_report_markdown",
                media_type="text/markdown",
                content=markdown_content,
            )
            if (
                manifest["report_json_artifact"]
                != _reference_to_dict(expected_report_reference)
                or manifest["report_markdown_artifact"]
                != _reference_to_dict(expected_markdown_reference)
            ):
                raise ResearchReportAssemblyError(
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
            if (
                not manifest_path.is_file()
                or manifest_path.read_bytes() != manifest_content
            ):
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
            raise ResearchReportAssemblyError(
                "Invalid ResearchReport assembly result identity"
            )
        path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / assembly_id
            / "research_report_manifest.json"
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
            artifact_type="research_report_assembly_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_draft_proposal",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_draft_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_researcher_decision",
        )
        contract = validate_research_report_assembly_contract_snapshot(
            packet["contract_snapshot"]
        )
        source_manifests, source_references, ledger_snapshot = (
            _verify_historical_sources(
                root=self._root,
                packet=packet,
            )
        )
        _validate_packet(
            packet,
            source_manifests=source_manifests,
            source_references=source_references,
            ledger_snapshot=ledger_snapshot,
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
        approved = (
            decision["action"] in {"APPROVE", "REVISE"}
            and (
                review["action"] != "BLOCK"
                or decision["action"] == "REVISE"
            )
        )
        expected_status = (
            "EVIDENCE_REPORT_APPROVED" if approved else "BLOCKED"
        )
        if (
            manifest["final_proposal"] != chosen
            or manifest["status"] != expected_status
            or manifest["selected_record_ids"]
            != packet["eligible_record_ids"]
            or manifest["researcher_id"] != decision["researcher_id"]
            or manifest["researcher_action"] != decision["action"]
        ):
            raise EvidenceArtifactIntegrityError(
                "ResearchReport terminal decision was not recalculated"
            )
        expected_source_artifacts = [
            packet["source_ledger_snapshot"],
            *packet["source_report_consumption_manifests"],
        ]
        if manifest["source_artifacts"] != expected_source_artifacts:
            raise EvidenceArtifactIntegrityError(
                "ResearchReport source Artifact list is invalid"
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
                "ResearchReport stage Artifact list is invalid"
            )
        if approved:
            if manifest["research_report"] != chosen["research_report"]:
                raise EvidenceArtifactIntegrityError(
                    "ResearchReport differs from approved proposal"
                )
            report_reference = _reference_from_dict(
                manifest["report_json_artifact"]
            )
            markdown_reference = _reference_from_dict(
                manifest["report_markdown_artifact"]
            )
            report_path = self.verify_reference(report_reference)
            markdown_path = self.verify_reference(markdown_reference)
            if (
                _read_json_object(report_path) != manifest["research_report"]
                or markdown_path.read_text(encoding="utf-8")
                != _render_markdown(manifest["research_report"])
            ):
                raise EvidenceArtifactIntegrityError(
                    "ResearchReport rendered outputs differ from approved content"
                )
        index_path = self.resolve(
            str(manifest["artifact_index_relative_path"])
        )
        index = _read_json_object(index_path)
        manifest_path = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / str(manifest["assembly_id"])
            / "research_report_manifest.json"
        )
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="research_report_manifest",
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
        if index.get("files") != expected_files:
            raise EvidenceArtifactIntegrityError(
                "ResearchReport Artifact index is invalid"
            )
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
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise ResearchReportAssemblyError(
                "Invalid ResearchReport task or workflow identity"
            )
        directory = (
            self._root / task_id / "workflows" / workflow_id
        ).resolve()
        if not directory.is_relative_to(self._root):
            raise ResearchReportAssemblyError(
                "ResearchReport path escapes run root"
            )
        return directory


class ResearchReportAssemblyWorkflow:
    """Assemble all current approved E2f blocks into one partial report."""

    def __init__(
        self,
        root: Path,
        *,
        contract_registry: ResearchReportAssemblyContractRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._store = ResearchReportAssemblyStore(self._root)
        self._events = RunEventStore(self._root)
        self._registry = (
            contract_registry or ResearchReportAssemblyContractRegistry()
        )

    def prepare(
        self,
        *,
        task_id: str,
        consumption_ids: Sequence[str],
    ) -> dict[str, Any]:
        source = _load_current_sources(
            root=self._root,
            task_id=task_id,
            consumption_ids=consumption_ids,
        )
        contract = self._registry.contract(
            "pca.reporting.claim_ledger_evidence_consumption",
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
                    for item in source["manifest_references"]
                ],
                contract_snapshot_sha256=str(
                    snapshot["snapshot_sha256"]
                ),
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
            source_manifests=source["manifests"],
            source_references=source["manifest_references"],
            ledger_snapshot=source["ledger_snapshot"],
            contract=contract.payload,
        )
        reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_assembly_packet",
            payload=packet,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.REPORT_ASSEMBLY_SOURCES_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:sources",
            payload_sha256=reference.sha256,
        )
        return {
            "status": "RESEARCH_REPORT_DRAFT_PROPOSAL_REQUIRED",
            "workflow_id": workflow_id,
            "report_id": packet["expected_research_report"]["report_id"],
            "run_state": state.to_dict(),
            "research_report_assembly_packet": packet,
            "proposal_contract": {
                "research_report_must_equal_expected": True,
                "all_active_eligible_records_required": True,
                "source_block_rewrite_allowed": False,
                "cross_claim_narrative_allowed": False,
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
            artifact_type="research_report_draft_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCH_REPORT_DRAFT_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=proposal_reference.sha256,
        )
        check = _check_payload(packet=packet, proposal=proposal)
        _validate_check(check, packet=packet, proposal=proposal)
        check_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_draft_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCH_REPORT_DRAFT_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=check_reference.sha256,
        )
        return {
            "status": "RESEARCH_REPORT_REVIEW_REQUIRED",
            "run_state": state.to_dict(),
            "research_report_draft_check": check,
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
            "research_report_draft_proposal",
            RunStage.RESEARCH_REPORT_DRAFT_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_report_draft_check",
            RunStage.RESEARCH_REPORT_DRAFT_CHECKED,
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
            artifact_type="research_report_review",
            payload=scientific_review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCH_REPORT_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=review_reference.sha256,
        )
        return {
            "status": "RESEARCHER_RESEARCH_REPORT_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "report_id": packet["expected_research_report"]["report_id"],
                "report_kind": "EVIDENCE_ONLY_RESEARCH_REPORT",
                "report_status": "PARTIAL",
                "required_confirmations": [
                    "confirmed_complete_latest_ledger_block_set",
                    "confirmed_exact_claims_and_provenance",
                    "confirmed_citations_numbers_and_limitations",
                    "confirmed_partial_scope_and_uncompleted_branches",
                    "confirmed_no_causal_or_clinical_claim",
                    "confirmed_evidence_only_release",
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
            / "research_report_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_report_researcher_decision",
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
            "research_report_draft_proposal",
            RunStage.RESEARCH_REPORT_DRAFT_PROPOSED,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_report_review",
            RunStage.RESEARCH_REPORT_REVIEWED,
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
            artifact_type="research_report_researcher_decision",
            payload=researcher_decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_RESEARCH_REPORT_DECIDED,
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
                "EVIDENCE_REPORT_APPROVED" if approved else "BLOCKED"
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
            assembly_id=assembly_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_packet_and_contract(
        self,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise ResearchReportAssemblyError(
                "Invalid ResearchReport assembly workflow identity"
            )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_assembly_packet",
        )
        source = _load_current_sources(
            root=self._root,
            task_id=task_id,
            consumption_ids=packet["source_consumption_ids"],
        )
        contract = validate_research_report_assembly_contract_snapshot(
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
        )
        if (
            active.sha256
            != packet["contract_snapshot"]["contract_sha256"]
            or active.payload != contract
        ):
            raise ResearchReportAssemblyContractError(
                "Active ResearchReport assembly contract differs from snapshot"
            )
        _validate_packet(
            packet,
            source_manifests=source["manifests"],
            source_references=source["manifest_references"],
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
    consumption_ids: Sequence[str],
) -> dict[str, Any]:
    if not _TASK_PATTERN.fullmatch(task_id):
        raise ResearchReportAssemblyError(
            "Invalid ResearchReport task identity"
        )
    normalized = [str(item) for item in consumption_ids]
    if (
        not normalized
        or len(normalized) != len(set(normalized))
        or any(not _CONSUMPTION_PATTERN.fullmatch(item) for item in normalized)
    ):
        raise ResearchReportAssemblyError(
            "ResearchReport requires unique valid E2f consumption identities"
        )
    ledger = ClaimLedgerStore(root)
    latest = ledger.latest(task_id=task_id)
    if latest is None:
        raise ResearchReportAssemblyError(
            "Task has no verified ClaimLedger snapshot"
        )
    ledger_snapshot, ledger_reference = latest
    eligible_records = [
        item
        for item in ledger_snapshot["entries"]
        if item["status"] == "ACTIVE"
        and item["claim_record_type"] in _ALLOWED_RECORD_TYPES
    ]
    if not eligible_records:
        raise ResearchReportAssemblyError(
            "Latest ClaimLedger has no ACTIVE E2g-eligible records"
        )
    store = ClaimLedgerReportConsumptionStore(root)
    manifests: list[dict[str, Any]] = []
    references: list[EvidenceArtifactReference] = []
    workflows = root / task_id / "workflows"
    for consumption_id in normalized:
        candidates = sorted(
            workflows.glob(
                "report_consumption_*/final/"
                f"{consumption_id}/"
                "claim_ledger_report_consumption_manifest.json"
            )
        )
        if len(candidates) != 1:
            raise ResearchReportAssemblyError(
                "E2f consumption identity does not resolve uniquely"
            )
        raw = _read_json_object(candidates[0])
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=str(raw["workflow_id"]),
            consumption_id=consumption_id,
        )
        reference = store.reference(
            candidates[0],
            artifact_type="claim_ledger_report_consumption_manifest",
        )
        if (
            manifest["status"] != "READY_FOR_REPORT_ASSEMBLY"
            or not manifest["can_proceed_to_report_assembly"]
            or manifest["report_evidence_block"] is None
            or manifest["source_artifacts"][0]
            != _reference_to_dict(ledger_reference)
            or manifest["source_snapshot_version"]
            != ledger_snapshot["version"]
        ):
            raise ResearchReportAssemblyError(
                "E2f source is not approved against the latest ClaimLedger"
            )
        manifests.append(manifest)
        references.append(reference)
    eligible_ids = {item["record_id"] for item in eligible_records}
    selected_ids = [item["source_record_id"] for item in manifests]
    if len(selected_ids) != len(set(selected_ids)):
        raise ResearchReportAssemblyError(
            "ResearchReport selected more than one block for a record"
        )
    if set(selected_ids) != eligible_ids:
        missing = sorted(eligible_ids - set(selected_ids))
        unexpected = sorted(set(selected_ids) - eligible_ids)
        raise ResearchReportAssemblyError(
            "ResearchReport selection must cover every ACTIVE eligible record; "
            f"missing={missing}, unexpected={unexpected}"
        )
    paired = sorted(
        zip(manifests, references, strict=True),
        key=lambda item: (
            _SECTION_ORDER.index(
                item[0]["report_evidence_block"]["target_section"]
            ),
            item[0]["source_record_id"],
        ),
    )
    manifests = [item[0] for item in paired]
    references = [item[1] for item in paired]
    duplicate_keys: set[str] = set()
    for manifest in manifests:
        block = manifest["report_evidence_block"]
        key = json.dumps(
            {
                "statement": block["statement"],
                "scope": block["scope"],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if key in duplicate_keys:
            raise ResearchReportAssemblyError(
                "Duplicate statement and scope require ClaimLedger resolution"
            )
        duplicate_keys.add(key)
    return {
        "ledger_snapshot": ledger_snapshot,
        "ledger_reference": ledger_reference,
        "eligible_records": eligible_records,
        "manifests": manifests,
        "manifest_references": references,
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
    expected_consumptions = [
        item["consumption_id"] for item in source["manifests"]
    ]
    expected_references = [
        _reference_to_dict(item)
        for item in source["manifest_references"]
    ]
    expected_ledger = _reference_to_dict(source["ledger_reference"])
    candidates: list[dict[str, Any]] = []
    store = ResearchReportAssemblyStore(root)
    for path in sorted(
        workflows.glob(
            "research_report_assembly_*/"
            "research_report_assembly_packet.json"
        )
    ):
        raw = _read_json_object(path)
        workflow_id = str(raw.get("workflow_id", ""))
        if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
            raise EvidenceArtifactIntegrityError(
                "Existing ResearchReport packet has invalid identity"
            )
        packet = store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_report_assembly_packet",
        )
        if (
            packet["source_consumption_ids"] == expected_consumptions
            and packet["source_report_consumption_manifests"]
            == expected_references
            and packet["source_ledger_snapshot"] == expected_ledger
            and packet["contract_snapshot"] == contract_snapshot
        ):
            candidates.append(packet)
    if len(candidates) > 1:
        raise EvidenceArtifactIntegrityError(
            "Multiple ResearchReport packets bind the same source set"
        )
    return candidates[0] if candidates else None


def _verify_historical_sources(
    *,
    root: Path,
    packet: Mapping[str, Any],
) -> tuple[
    list[dict[str, Any]],
    list[EvidenceArtifactReference],
    dict[str, Any],
]:
    ledger = ClaimLedgerStore(root)
    ledger_reference = _reference_from_dict(
        packet["source_ledger_snapshot"]
    )
    snapshot = ledger.load_reference(ledger_reference)
    latest = ledger.latest(task_id=str(packet["task_id"]))
    if latest is None:
        raise EvidenceArtifactIntegrityError(
            "ResearchReport source ledger chain is missing"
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
        or latest_snapshot["entries"][: len(snapshot["entries"])]
        != snapshot["entries"]
    ):
        raise EvidenceArtifactIntegrityError(
            "ResearchReport source snapshot is not a ledger-chain member"
        )
    store = ClaimLedgerReportConsumptionStore(root)
    manifests: list[dict[str, Any]] = []
    references: list[EvidenceArtifactReference] = []
    for raw_reference in packet["source_report_consumption_manifests"]:
        reference = _reference_from_dict(raw_reference)
        path = store.verify_reference(reference)
        raw = _read_json_object(path)
        manifest = store.load_manifest(
            task_id=str(packet["task_id"]),
            workflow_id=str(raw["workflow_id"]),
            consumption_id=str(raw["consumption_id"]),
        )
        if (
            manifest["source_artifacts"][0]
            != packet["source_ledger_snapshot"]
            or manifest["status"] != "READY_FOR_REPORT_ASSEMBLY"
            or manifest["report_evidence_block"] is None
        ):
            raise EvidenceArtifactIntegrityError(
                "ResearchReport historical E2f source is invalid"
            )
        manifests.append(manifest)
        references.append(reference)
    return manifests, references, snapshot


def _packet_payload(
    *,
    task_id: str,
    workflow_id: str,
    source: Mapping[str, Any],
    contract_snapshot: Mapping[str, Any],
    prepared_at_utc: str,
) -> dict[str, Any]:
    manifests = source["manifests"]
    references = source["manifest_references"]
    report = _research_report_payload(
        task_id=task_id,
        workflow_id=workflow_id,
        ledger_snapshot=source["ledger_snapshot"],
        ledger_reference=source["ledger_reference"],
        manifests=manifests,
        manifest_references=references,
        generated_at_utc=prepared_at_utc,
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "task_id": task_id,
        "ledger_id": source["ledger_snapshot"]["ledger_id"],
        "snapshot_version": source["ledger_snapshot"]["version"],
        "source_ledger_snapshot": _reference_to_dict(
            source["ledger_reference"]
        ),
        "eligible_record_ids": [
            item["source_record_id"] for item in manifests
        ],
        "source_report_consumption_manifests": [
            _reference_to_dict(item) for item in references
        ],
        "source_consumption_ids": [
            item["consumption_id"] for item in manifests
        ],
        "contract_snapshot": json.loads(json.dumps(contract_snapshot)),
        "expected_research_report": report,
        "prepared_at_utc": prepared_at_utc,
    }


def _validate_packet(
    packet: Mapping[str, Any],
    *,
    source_manifests: Sequence[Mapping[str, Any]],
    source_references: Sequence[EvidenceArtifactReference],
    ledger_snapshot: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(packet, "research_report_assembly_packet.schema.json")
    _validate_schema(
        packet["expected_research_report"],
        "research_report.schema.json",
    )
    if (
        packet["ledger_id"] != ledger_snapshot["ledger_id"]
        or packet["snapshot_version"] != ledger_snapshot["version"]
        or packet["eligible_record_ids"]
        != [item["source_record_id"] for item in source_manifests]
        or packet["source_consumption_ids"]
        != [item["consumption_id"] for item in source_manifests]
        or packet["source_report_consumption_manifests"]
        != [_reference_to_dict(item) for item in source_references]
        or contract["required_sections"] != list(_SECTION_ORDER)
    ):
        raise ResearchReportAssemblyError(
            "ResearchReport assembly packet source mapping is invalid"
        )
    eligible_ids = {
        item["record_id"]
        for item in ledger_snapshot["entries"]
        if item["status"] == "ACTIVE"
        and item["claim_record_type"] in _ALLOWED_RECORD_TYPES
    }
    if set(packet["eligible_record_ids"]) != eligible_ids:
        raise ResearchReportAssemblyError(
            "ResearchReport packet does not cover every eligible ledger record"
        )
    expected_order = sorted(
        source_manifests,
        key=lambda item: (
            _SECTION_ORDER.index(
                item["report_evidence_block"]["target_section"]
            ),
            item["source_record_id"],
        ),
    )
    duplicate_keys = [
        json.dumps(
            {
                "statement": item["report_evidence_block"]["statement"],
                "scope": item["report_evidence_block"]["scope"],
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        for item in source_manifests
    ]
    if (
        list(source_manifests) != expected_order
        or len(duplicate_keys) != len(set(duplicate_keys))
    ):
        raise ResearchReportAssemblyError(
            "ResearchReport source order or duplicate-claim policy is invalid"
        )
    ledger_reference = _reference_from_dict(
        packet["source_ledger_snapshot"]
    )
    expected_workflow_id = _workflow_id(
        task_id=str(packet["task_id"]),
        ledger_sha256=ledger_reference.sha256,
        source_manifest_sha256s=[
            item.sha256 for item in source_references
        ],
        contract_snapshot_sha256=str(
            packet["contract_snapshot"]["snapshot_sha256"]
        ),
        prepared_at_utc=str(packet["prepared_at_utc"]),
    )
    if packet["workflow_id"] != expected_workflow_id:
        raise ResearchReportAssemblyError(
            "ResearchReport workflow identity differs from bound inputs"
        )
    expected = _research_report_payload(
        task_id=str(packet["task_id"]),
        workflow_id=str(packet["workflow_id"]),
        ledger_snapshot=ledger_snapshot,
        ledger_reference=ledger_reference,
        manifests=source_manifests,
        manifest_references=source_references,
        generated_at_utc=str(packet["prepared_at_utc"]),
    )
    if packet["expected_research_report"] != expected:
        raise ResearchReportAssemblyError(
            "ResearchReport packet differs from deterministic assembly"
        )


def _research_report_payload(
    *,
    task_id: str,
    workflow_id: str,
    ledger_snapshot: Mapping[str, Any],
    ledger_reference: EvidenceArtifactReference,
    manifests: Sequence[Mapping[str, Any]],
    manifest_references: Sequence[EvidenceArtifactReference],
    generated_at_utc: str,
) -> dict[str, Any]:
    report_id = _report_id(workflow_id)
    report_blocks = [
        json.loads(json.dumps(item["report_evidence_block"]))
        for item in manifests
    ]
    content_units: list[dict[str, Any]] = []
    scope_texts = (
        (
            "This report is a PARTIAL, EVIDENCE_ONLY ResearchReport for "
            f"task {task_id}."
        ),
        (
            "It includes every approved E2f evidence block for the ACTIVE "
            "SOURCE_EVIDENCE and UNANSWERED records in the bound ClaimLedger snapshot."
        ),
        (
            "It does not include admitted analysis results, inferences, hypotheses, "
            "a verified ResearchPlan execution status, figures, or a task-completion "
            "decision."
        ),
    )
    for index, text in enumerate(scope_texts):
        content_units.append(
            _content_unit(
                report_id=report_id,
                section_id="REPORT_SCOPE",
                sentence_kind="SYSTEM_SCOPE_DISCLOSURE",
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
        zip(manifests, manifest_references, strict=True)
    ):
        block = manifest["report_evidence_block"]
        source_artifacts = [
            _reference_to_dict(manifest_reference),
            *manifest["source_artifacts"],
            *block["provenance"]["source_artifacts"],
        ]
        base = block_index * 1000
        content_units.extend(
            [
                _content_unit(
                    report_id=report_id,
                    section_id=str(block["target_section"]),
                    sentence_kind="CLAIM_STATEMENT",
                    text=str(block["statement"]),
                    ordinal=base,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=True,
                ),
                _content_unit(
                    report_id=report_id,
                    section_id=str(block["target_section"]),
                    sentence_kind="SCOPE_DISCLOSURE",
                    text=json.dumps(
                        block["scope"],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    ordinal=base + 1,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                ),
                _content_unit(
                    report_id=report_id,
                    section_id=str(block["target_section"]),
                    sentence_kind="CERTAINTY_DISCLOSURE",
                    text=str(block["certainty"]),
                    ordinal=base + 2,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                ),
                _content_unit(
                    report_id=report_id,
                    section_id=str(block["target_section"]),
                    sentence_kind="EVIDENCE_PATTERN_DISCLOSURE",
                    text=str(block["evidence_pattern"]),
                    ordinal=base + 3,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                ),
            ]
        )
        for limitation_index, limitation in enumerate(block["limitations"]):
            content_units.append(
                _content_unit(
                    report_id=report_id,
                    section_id="EVIDENCE_GAPS_AND_LIMITATIONS",
                    sentence_kind="LIMITATION",
                    text=str(limitation),
                    ordinal=base + 100 + limitation_index,
                    claim_record_id=str(manifest["source_record_id"]),
                    report_block_id=str(block["block_id"]),
                    source_artifacts=source_artifacts,
                    scientific_claim=False,
                )
            )
        for citation_index_value, citation in enumerate(
            block["evidence_citations"]
        ):
            pmid = str(citation["pmid"])
            if pmid not in unique_pmids:
                unique_pmids.append(pmid)
            citation_index.append(
                {
                    "citation_id": _stable_id(
                        "report_citation",
                        report_id,
                        str(block["block_id"]),
                        str(citation_index_value),
                        pmid,
                    ),
                    "claim_record_id": manifest["source_record_id"],
                    "report_block_id": block["block_id"],
                    "pmid": pmid,
                    "classification": citation["classification"],
                    "evidence_span_ids": list(
                        citation["evidence_span_ids"]
                    ),
                    "rationale": citation["rationale"],
                    "source_artifacts": json.loads(
                        json.dumps(source_artifacts)
                    ),
                }
            )
        provenance_entries.append(
            {
                "claim_record_id": manifest["source_record_id"],
                "report_block_id": block["block_id"],
                "report_consumption_id": manifest["consumption_id"],
                "report_consumption_manifest": _reference_to_dict(
                    manifest_reference
                ),
                "ledger_snapshot": packet_safe_copy(
                    manifest["source_artifacts"][0]
                ),
                "claim_admission_manifest": packet_safe_copy(
                    manifest["source_artifacts"][1]
                ),
                "source_artifacts": packet_safe_copy(
                    block["provenance"]["source_artifacts"]
                ),
            }
        )
    uncompleted_branches: list[dict[str, Any]] = []
    for index, (branch_id, status, reason) in enumerate(
        _UNCOMPLETED_BRANCHES
    ):
        unit = _content_unit(
            report_id=report_id,
            section_id="UNCOMPLETED_BRANCHES",
            sentence_kind="UNCOMPLETED_BRANCH_DISCLOSURE",
            text=f"{branch_id}: {status}. {reason}",
            ordinal=9000 + index,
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
                    str(block["block_id"])
                    for block in report_blocks
                    if block["target_section"] == section_id
                ],
                "content_unit_ids": [
                    str(unit["content_unit_id"])
                    for unit in content_units
                    if unit["section_id"] == section_id
                ],
            }
        )
    report = {
        "schema_version": "1.0.0",
        "report_id": report_id,
        "report_version": 1,
        "task_id": task_id,
        "report_kind": "EVIDENCE_ONLY_RESEARCH_REPORT",
        "report_status": "PARTIAL",
        "title": f"Evidence-only ResearchReport for task {task_id}",
        "generated_at_utc": generated_at_utc,
        "generated_by": "DETERMINISTIC_E2G_ASSEMBLER_V0.1",
        "source_ledger": {
            "ledger_id": ledger_snapshot["ledger_id"],
            "snapshot_id": ledger_snapshot["snapshot_id"],
            "snapshot_version": ledger_snapshot["version"],
            "artifact": _reference_to_dict(ledger_reference),
        },
        "source_record_ids": [
            str(item["source_record_id"]) for item in manifests
        ],
        "source_report_consumption_manifests": [
            _reference_to_dict(item) for item in manifest_references
        ],
        "section_order": list(_SECTION_ORDER),
        "sections": sections,
        "report_blocks": report_blocks,
        "content_units": content_units,
        "citation_index": citation_index,
        "numeric_token_index": numeric_token_index,
        "provenance_entries": provenance_entries,
        "uncompleted_branches": uncompleted_branches,
        "input_block_count": len(report_blocks),
        "claim_statement_count": len(report_blocks),
        "limitation_sentence_count": sum(
            len(block["limitations"]) for block in report_blocks
        ),
        "unique_pmids": unique_pmids,
        "task_completion_asserted": False,
        "complete_research_report": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    _validate_schema(report, "research_report.schema.json")
    return report


def _content_unit(
    *,
    report_id: str,
    section_id: str,
    sentence_kind: str,
    text: str,
    ordinal: int,
    claim_record_id: str | None,
    report_block_id: str | None,
    source_artifacts: Sequence[Mapping[str, Any]],
    scientific_claim: bool,
) -> dict[str, Any]:
    return {
        "content_unit_id": _stable_id(
            "report_sentence",
            report_id,
            section_id,
            sentence_kind,
            str(ordinal),
            text,
        ),
        "section_id": section_id,
        "sentence_kind": sentence_kind,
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
        for occurrence, match in enumerate(
            _NUMBER_PATTERN.finditer(str(unit["text"]))
        ):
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
                    "source_artifacts": packet_safe_copy(
                        unit["source_artifacts"]
                    ),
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
                "source_artifacts": packet_safe_copy(
                    citation["source_artifacts"]
                ),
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
        "research_report_draft_proposal.schema.json",
    )
    _validate_schema(proposal["research_report"], "research_report.schema.json")
    expected = packet["expected_research_report"]
    if (
        proposal["workflow_id"] != packet["workflow_id"]
        or proposal["report_id"] != expected["report_id"]
        or proposal["research_report"] != expected
        or proposal["source_blocks_rewritten"]
        or proposal["source_scope_broadened"]
        or proposal["certainty_regraded"]
        or proposal["citations_or_limitations_omitted"]
        or proposal["uncompleted_branches_omitted"]
        or proposal["cross_claim_narrative_added"]
        or proposal["abstract_or_conclusion_added"]
        or proposal["causal_or_clinical_claim_added"]
    ):
        raise ResearchReportAssemblyError(
            "ResearchReport proposal rewrites, omits, or broadens deterministic content"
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
        "input_block_count": report["input_block_count"],
        "content_unit_count": len(report["content_units"]),
        "citation_count": len(report["citation_index"]),
        "numeric_token_count": len(report["numeric_token_index"]),
        "research_report_sha256": _sha256(report_content),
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
    _validate_schema(check, "research_report_draft_check.schema.json")
    _validate_proposal(proposal, packet=packet)
    expected = _check_payload(
        packet=packet,
        proposal=proposal,
        checked_at_utc=str(check["checked_at_utc"]),
    )
    if check != expected:
        raise ResearchReportAssemblyError(
            "ResearchReport deterministic check differs from recalculation"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> None:
    _validate_schema(review, "research_report_review.schema.json")
    dimensions = review["dimension_reviews"]
    if (
        review["workflow_id"] != packet["workflow_id"]
        or review["report_id"]
        != packet["expected_research_report"]["report_id"]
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
        raise ResearchReportAssemblyError(
            "ResearchReport review is invalid or nonindependent"
        )
    judgements = [item["judgement"] for item in dimensions]
    replacement = review["replacement_proposal"]
    action = review["action"]
    if action == "AGREE":
        if replacement is not None or any(
            item != "PASS" for item in judgements
        ):
            raise ResearchReportAssemblyError(
                "AGREE report review requires all PASS and no replacement"
            )
    elif action == "REVISE":
        if (
            replacement is None
            or "CONCERN" not in judgements
            or "BLOCK" in judgements
        ):
            raise ResearchReportAssemblyError(
                "REVISE report review requires concern and full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None or "BLOCK" not in judgements:
        raise ResearchReportAssemblyError(
            "BLOCK report review requires a blocking dimension"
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
        "research_report_researcher_decision.schema.json",
    )
    if (
        decision["workflow_id"] != packet["workflow_id"]
        or decision["report_id"]
        != packet["expected_research_report"]["report_id"]
    ):
        raise ResearchReportAssemblyError(
            "Researcher ResearchReport decision identity is invalid"
        )
    action = decision["action"]
    statements = {
        "APPROVE": "I_APPROVE_THIS_PARTIAL_EVIDENCE_ONLY_RESEARCH_REPORT",
        "REVISE": "I_REQUEST_PARTIAL_EVIDENCE_REPORT_REVISION",
        "BLOCK": "I_BLOCK_THIS_PARTIAL_EVIDENCE_REPORT",
    }
    if decision["confirmation_statement"] != statements[action]:
        raise ResearchReportAssemblyError(
            "Researcher ResearchReport confirmation statement is invalid"
        )
    confirmations = (
        "confirmed_complete_latest_ledger_block_set",
        "confirmed_exact_claims_and_provenance",
        "confirmed_citations_numbers_and_limitations",
        "confirmed_partial_scope_and_uncompleted_branches",
        "confirmed_no_causal_or_clinical_claim",
        "confirmed_evidence_only_release",
    )
    replacement = decision["replacement_proposal"]
    if action in {"APPROVE", "REVISE"}:
        if not all(decision[field] for field in confirmations):
            raise ResearchReportAssemblyError(
                "Positive ResearchReport decision lacks confirmations"
            )
    elif any(decision[field] for field in confirmations) or replacement:
        raise ResearchReportAssemblyError(
            "BLOCK ResearchReport decision cannot confirm or replace a report"
        )
    if action == "APPROVE":
        if review["action"] == "BLOCK" or replacement is not None:
            raise ResearchReportAssemblyError(
                "Researcher cannot directly approve a blocked report review"
            )
    elif action == "REVISE":
        if replacement is None:
            raise ResearchReportAssemblyError(
                "REVISE ResearchReport decision requires full replacement"
            )
        _validate_proposal(replacement, packet=packet)
    elif replacement is not None:
        raise ResearchReportAssemblyError(
            "BLOCK ResearchReport decision cannot include replacement"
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
    store: ResearchReportAssemblyStore,
) -> dict[str, Any]:
    approved = status == "EVIDENCE_REPORT_APPROVED"
    report = (
        packet_safe_copy(proposal["research_report"]) if approved else None
    )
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
            artifact_type="research_report",
            media_type="application/json",
            content=_canonical_json_bytes(report),
        )
        markdown_reference = _reference_for_content(
            final_directory / "research_report.md",
            root=store.root,
            artifact_type="research_report_markdown",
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
        "capability_id": "pca.reporting.research_report_assembly",
        "capability_version": "0.1.0",
        "assembly_id": assembly_id,
        "workflow_id": packet["workflow_id"],
        "report_id": packet["expected_research_report"]["report_id"],
        "report_version": 1,
        "task_id": packet["task_id"],
        "ledger_id": packet["ledger_id"],
        "source_snapshot_version": packet["snapshot_version"],
        "status": status,
        "report_kind": "EVIDENCE_ONLY_RESEARCH_REPORT",
        "report_status": "PARTIAL",
        "selected_record_ids": list(packet["eligible_record_ids"]),
        "final_proposal": packet_safe_copy(proposal),
        "research_report": report,
        "source_artifacts": [
            packet_safe_copy(packet["source_ledger_snapshot"]),
            *packet_safe_copy(
                packet["source_report_consumption_manifests"]
            ),
        ],
        "stage_artifacts": stage_artifacts,
        "report_json_artifact": (
            _reference_to_dict(report_reference)
            if report_reference is not None
            else None
        ),
        "report_markdown_artifact": (
            _reference_to_dict(markdown_reference)
            if markdown_reference is not None
            else None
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
        "research_report_created": approved,
        "human_readable_report_created": approved,
        "can_release_to_researcher": approved,
        "complete_research_report_generated": False,
        "can_mark_research_task_complete": False,
        "abstract_conclusion_authorized": False,
        "causal_conclusion_authorized": False,
        "clinical_utility_authorized": False,
        "clinical_recommendation_authorized": False,
        "warnings": [
            (
                "This is a PARTIAL, EVIDENCE_ONLY ResearchReport; it is not "
                "a complete scientific task report."
            ),
            (
                "ANALYSIS_RESULT, INFERENCE, and HYPOTHESIS admission are "
                "not implemented in E2g v0.1."
            ),
            (
                "ResearchPlan execution alignment, figures, and task "
                "completion remain unassessed."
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
    _validate_schema(manifest, "research_report_manifest.schema.json")
    approved = manifest["status"] == "EVIDENCE_REPORT_APPROVED"
    if (
        manifest["research_report_created"] is not approved
        or manifest["human_readable_report_created"] is not approved
        or manifest["can_release_to_researcher"] is not approved
        or manifest["complete_research_report_generated"]
        or manifest["can_mark_research_task_complete"]
        or manifest["abstract_conclusion_authorized"]
        or manifest["causal_conclusion_authorized"]
        or manifest["clinical_utility_authorized"]
        or manifest["clinical_recommendation_authorized"]
    ):
        raise ResearchReportAssemblyError(
            "ResearchReport manifest gates are inconsistent"
        )
    if approved:
        report = manifest["research_report"]
        if (
            report != manifest["final_proposal"]["research_report"]
            or report["report_status"] != "PARTIAL"
            or report["report_kind"] != "EVIDENCE_ONLY_RESEARCH_REPORT"
            or report["complete_research_report"]
            or report["task_completion_asserted"]
        ):
            raise ResearchReportAssemblyError(
                "Approved ResearchReport scope differs from proposal"
            )
        _validate_schema(report, "research_report.schema.json")
    elif (
        manifest["research_report"] is not None
        or manifest["report_json_artifact"] is not None
        or manifest["report_markdown_artifact"] is not None
    ):
        raise ResearchReportAssemblyError(
            "Blocked ResearchReport cannot emit report files"
        )


def _render_markdown(report: Mapping[str, Any]) -> str:
    units = {
        str(item["content_unit_id"]): item
        for item in report["content_units"]
    }
    blocks = {
        str(item["block_id"]): item for item in report["report_blocks"]
    }
    citations_by_block: dict[str, list[Mapping[str, Any]]] = {}
    for citation in report["citation_index"]:
        citations_by_block.setdefault(
            str(citation["report_block_id"]),
            [],
        ).append(citation)
    lines = [
        f"# {report['title']}",
        "",
        f"- Report ID: `{report['report_id']}`",
        f"- Version: `{report['report_version']}`",
        f"- Status: `{report['report_status']}`",
        f"- Kind: `{report['report_kind']}`",
        f"- Task: `{report['task_id']}`",
        f"- Generated: `{report['generated_at_utc']}`",
        "",
    ]
    headings = {
        "REPORT_SCOPE": "Report scope",
        "EVIDENCE_SYNTHESIS": "Evidence synthesis",
        "EVIDENCE_GAPS_AND_LIMITATIONS": (
            "Evidence gaps and limitations"
        ),
        "UNCOMPLETED_BRANCHES": "Uncompleted branches",
        "PROVENANCE": "Provenance",
    }
    for section in report["sections"]:
        section_id = str(section["section_id"])
        if section_id not in headings:
            raise ResearchReportAssemblyError(
                f"Unsupported ResearchReport section: {section_id}"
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
                block = blocks[str(block_id)]
                block_units = [
                    units[item]
                    for item in section["content_unit_ids"]
                    if units[item]["report_block_id"] == block_id
                    and units[item]["sentence_kind"] != "LIMITATION"
                ]
                by_kind = {
                    str(item["sentence_kind"]): item
                    for item in block_units
                }
                lines.extend(
                    [
                        f"### Evidence block `{block_id}`",
                        "",
                        _escape_markdown_text(
                            str(by_kind["CLAIM_STATEMENT"]["text"])
                        ),
                        "",
                        f"- ClaimRecord: `{by_kind['CLAIM_STATEMENT']['claim_record_id']}`",
                        f"- Block kind: `{block['block_kind']}`",
                        f"- Certainty: `{by_kind['CERTAINTY_DISCLOSURE']['text']}`",
                        (
                            "- Evidence pattern: "
                            f"`{by_kind['EVIDENCE_PATTERN_DISCLOSURE']['text']}`"
                        ),
                        "- Scope:",
                        "",
                    ]
                )
                scope = json.loads(
                    str(by_kind["SCOPE_DISCLOSURE"]["text"])
                )
                lines.extend(
                    f"    {line}"
                    for line in json.dumps(
                        scope,
                        ensure_ascii=False,
                        sort_keys=True,
                        indent=2,
                    ).splitlines()
                )
                lines.extend(
                    [
                        "",
                        "Citations:",
                        "",
                    ]
                )
                for citation in citations_by_block.get(str(block_id), []):
                    spans = ", ".join(citation["evidence_span_ids"])
                    lines.append(
                        "- PMID "
                        f"`{citation['pmid']}`; "
                        f"{citation['classification']}; spans: `{spans}`"
                    )
                lines.append("")
            limitations = [
                units[item]
                for item in section["content_unit_ids"]
                if units[item]["sentence_kind"] == "LIMITATION"
            ]
            if limitations:
                lines.extend(["### Retained limitations", ""])
                for unit in limitations:
                    lines.append(
                        f"- [{unit['claim_record_id']}] "
                        f"{_escape_markdown_text(str(unit['text']))}"
                    )
                lines.append("")
        elif section_id == "UNCOMPLETED_BRANCHES":
            for branch in report["uncompleted_branches"]:
                lines.append(
                    f"- `{branch['branch_id']}` — `{branch['status']}`: "
                    f"{branch['reason']}"
                )
            lines.append("")
        elif section_id == "PROVENANCE":
            for entry in report["provenance_entries"]:
                consumption_reference = entry[
                    "report_consumption_manifest"
                ]
                ledger_reference = entry["ledger_snapshot"]
                admission_reference = entry[
                    "claim_admission_manifest"
                ]
                lines.extend(
                    [
                        (
                            f"- ClaimRecord `{entry['claim_record_id']}` → "
                            f"block `{entry['report_block_id']}` → "
                            f"E2f `{entry['report_consumption_id']}`"
                        ),
                        (
                            "  - E2f manifest: "
                            f"`{consumption_reference['relative_path']}` "
                            f"(SHA-256 `{consumption_reference['sha256']}`)"
                        ),
                        (
                            "  - ClaimLedger snapshot: "
                            f"`{ledger_reference['relative_path']}` "
                            f"(SHA-256 `{ledger_reference['sha256']}`)"
                        ),
                        (
                            "  - E2e admission manifest: "
                            f"`{admission_reference['relative_path']}` "
                            f"(SHA-256 `{admission_reference['sha256']}`)"
                        ),
                    ]
                )
                for source_reference in entry["source_artifacts"]:
                    lines.append(
                        "  - Upstream source Artifact: "
                        f"`{source_reference['relative_path']}` "
                        f"(SHA-256 `{source_reference['sha256']}`)"
                    )
            lines.append("")
        else:
            raise ResearchReportAssemblyError(
                f"Unsupported ResearchReport section: {section_id}"
            )
    return "\n".join(lines).rstrip() + "\n"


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
        "research_report_manifest": packet_safe_copy(manifest),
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
        "research_report_assembly",
        task_id,
        ledger_sha256,
        *source_manifest_sha256s,
        contract_snapshot_sha256,
        prepared_at_utc,
    )


def _result_id(workflow_id: str) -> str:
    return _stable_id("research_report_result", workflow_id)


def _report_id(workflow_id: str) -> str:
    return _stable_id("research_report", workflow_id)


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
        raise EvidenceArtifactIntegrityError(
            "Prospective ResearchReport Artifact escapes run root"
        )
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
        schema = json.loads(
            (project_root / "schemas" / schema_name).read_text(
                encoding="utf-8"
            )
        )
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=Draft202012Validator.FORMAT_CHECKER,
        ).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ResearchReportAssemblyError(
            f"ResearchReport Artifact failed schema validation: {schema_name}"
        ) from error
