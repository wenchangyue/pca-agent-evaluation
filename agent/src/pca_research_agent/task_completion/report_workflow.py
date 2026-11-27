"""Immutable E2p-b2 workflow for one source-bound full ResearchTask report."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import SENSITIVE_FIELD_NAMES
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEvent,
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochError,
    _artifact_reference,
    _assert_no_symlink_components,
    _assert_private_regular_or_directory,
    _canonical_json_bytes,
    _fsync_directory,
    _fsync_tree_directories,
    _json_object,
    _reject_credentials,
    _write_private_bytes,
)
from pca_research_agent.task_completion.report_validation import (
    ResearchTaskReportSemanticError,
    ResearchTaskReportSemanticValidator,
    research_task_report_id,
)
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputBundle,
    ResearchTaskReportWritingInputError,
    ResearchTaskReportWritingInputStaleError,
    ResearchTaskReportWritingInputStore,
)

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_WORKFLOW_PATTERN = re.compile(r"^research_task_report_workflow_[0-9a-f]{16}$")
_RESULT_PATTERN = re.compile(r"^research_task_report_result_[0-9a-f]{16}$")
_PACKET_PATTERN = re.compile(r"^report_writing_packet_[0-9a-f]{16}$")
_MARKDOWN_CODE_PATTERN = re.compile(r"^[A-Za-z0-9.:+_-]+$")
_REVIEW_DIMENSIONS = (
    "SCOPE_AND_SOURCE_FIDELITY",
    "CLAIM_STRENGTH_AND_INFERENCE_BOUNDARY",
    "NUMERIC_AND_CITATION_TRACE",
    "METHOD_QC_LIMITATIONS_COMPLETENESS",
    "ABSTRACT_DISCUSSION_CONCLUSION_FIDELITY",
    "NO_CAUSAL_CLINICAL_OR_COMPLETION_OVERREACH",
)
_CONFIRMATIONS = (
    "confirmed_exact_report_and_packet",
    "confirmed_scope_and_source_fidelity",
    "confirmed_claim_strength_and_inference_boundary",
    "confirmed_numeric_citation_and_limitations",
    "confirmed_no_causal_clinical_or_hypothesis_upgrade",
    "confirmed_task_completion_remains_separate",
)
_AUTHORITY_WARNINGS = (
    "E2p approves the source-bound report body; E2q alone decides ResearchTask terminal status.",
    "Task completion, hypothesis validation, causal conclusions, clinical utility, and clinical recommendations remain closed.",
)
_STAGE_EVENT_BINDINGS = (
    (
        "research_task_report_workflow_packet",
        RunStage.REPORT_WRITING_INPUTS_VERIFIED,
    ),
    (
        "research_task_report_proposal",
        RunStage.FULL_RESEARCH_TASK_REPORT_PROPOSED,
    ),
    (
        "research_task_report_proposal_semantic_check",
        RunStage.FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED,
    ),
    (
        "research_task_report_independent_review",
        RunStage.FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED,
    ),
    (
        "research_task_report_researcher_decision",
        RunStage.RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED,
    ),
)
_SOURCE_LOADER = Callable[[str, str, bool], ResearchTaskReportWritingInputBundle]


class ResearchTaskReportWorkflowError(RuntimeError):
    """Raised when E2p-b2 cannot advance or verify one report workflow."""


class ResearchTaskReportWorkflowStore:
    """Persist immutable E2p-b2 stages and terminal report bundles."""

    _STAGE_SCHEMAS: ClassVar[dict[str, str]] = {
        "research_task_report_workflow_packet": (
            "research_task_report_workflow_packet.schema.json"
        ),
        "research_task_report_proposal": "research_task_report.schema.json",
        "research_task_report_proposal_semantic_check": (
            "research_task_report_semantic_check.schema.json"
        ),
        "research_task_report_independent_review": (
            "research_task_report_independent_review.schema.json"
        ),
        "research_task_report_researcher_decision": (
            "research_task_report_researcher_decision.schema.json"
        ),
    }

    def __init__(
        self,
        runs_root: Path,
        *,
        source_loader: _SOURCE_LOADER | None = None,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        self._source_store = ResearchTaskReportWritingInputStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._source_loader = source_loader or self._default_source_loader

    @property
    def root(self) -> Path:
        return self._root

    def _stage_schema(self, artifact_type: str) -> str:
        # Keep the legacy terminal inventory exact. Native abstract inputs are
        # supported by this store but are not required files of a legacy report.
        if artifact_type == "abstract_report_review_packet":
            return "abstract_report_review_packet.schema.json"
        if artifact_type == "abstract_report_scientific_review":
            return "abstract_report_scientific_review.schema.json"
        if artifact_type not in self._STAGE_SCHEMAS:
            raise ResearchTaskReportWorkflowError("Unsupported E2p-b2 stage")
        return self._STAGE_SCHEMAS[artifact_type]

    def workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise ResearchTaskReportWorkflowError("Invalid E2p-b2 workflow identity")
        candidate = self._root / task_id / "workflows" / workflow_id
        try:
            _assert_no_symlink_components(candidate, root=self._root)
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 workflow path contains a symlink"
            ) from error
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise ResearchTaskReportWorkflowError("E2p-b2 path escapes runs root")
        return resolved

    def stage_path(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> Path:
        self._stage_schema(artifact_type)
        return self.workflow_directory(task_id, workflow_id) / f"{artifact_type}.json"

    def write_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        schema_name = self._stage_schema(artifact_type)
        try:
            body = _json_object(payload)
        except ExecutionCoverageEpochError as error:
            raise ResearchTaskReportWorkflowError("E2p-b2 stage is not strict JSON") from error
        self._validate_schema(body, schema_name)
        if artifact_type == "abstract_report_review_packet":
            from pca_research_agent.task_completion.abstract_report_workflow import validate_packet

            if body["task_id"] != task_id or body["workflow_id"] != workflow_id:
                raise ResearchTaskReportWorkflowError("Abstract packet identity differs from its native path")
            validate_packet(self._root, body)
        if artifact_type == "abstract_report_scientific_review":
            from pca_research_agent.coordinator.abstract_report_review import verify_review_source

            verify_review_source(root=self._root, task_id=task_id, workflow_id=workflow_id, payload=body)
        content = _canonical_json_bytes(body)
        try:
            _reject_credentials(content)
        except ExecutionCoverageEpochError as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 stage failed credential scanning"
            ) from error
        target = self.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        self._ensure_private_workflow_parent(task_id)
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(target.parent, 0o700)
        if target.is_symlink() or target.exists():
            if target.is_symlink() or not target.is_file() or target.read_bytes() != content:
                raise ResearchTaskReportWorkflowError("Existing immutable E2p-b2 stage differs")
        else:
            _write_private_bytes(target, content)
            _fsync_directory(target.parent)
        return self.reference(target, artifact_type=artifact_type)

    def load_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        target = self.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        try:
            _assert_private_regular_or_directory(target)
            content = target.read_bytes()
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 stage is missing, linked, shared, or not private"
            ) from error
        payload = _load_canonical_object(content)
        self._validate_schema(payload, self._stage_schema(artifact_type))
        if artifact_type == "abstract_report_review_packet":
            from pca_research_agent.task_completion.abstract_report_workflow import validate_packet

            if payload["task_id"] != task_id or payload["workflow_id"] != workflow_id:
                raise ResearchTaskReportWorkflowError("Abstract packet identity differs from its native path")
            validate_packet(self._root, payload)
        if artifact_type == "abstract_report_scientific_review":
            from pca_research_agent.coordinator.abstract_report_review import verify_review_source

            verify_review_source(root=self._root, task_id=task_id, workflow_id=workflow_id, payload=payload)
        return payload

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
        media_type: str = "application/json",
    ) -> dict[str, Any]:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root):
            raise ResearchTaskReportWorkflowError("E2p-b2 Artifact escapes runs root")
        try:
            _assert_private_regular_or_directory(resolved)
            content = resolved.read_bytes()
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 Artifact is missing, linked, shared, or not private"
            ) from error
        if not content:
            raise ResearchTaskReportWorkflowError("E2p-b2 Artifact is empty")
        return _artifact_reference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            content=content,
            media_type=media_type,
        )

    def verify_reference(self, reference: Mapping[str, Any]) -> Path:
        expected = _strict_reference(reference)
        relative = Path(str(expected["relative_path"]))
        if relative.is_absolute():
            raise ResearchTaskReportWorkflowError("E2p-b2 Artifact path is absolute")
        candidate = self._root / relative
        try:
            _assert_no_symlink_components(candidate, root=self._root)
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 Artifact path contains a symlink"
            ) from error
        resolved = candidate.resolve()
        actual = self.reference(
            resolved,
            artifact_type=str(expected["artifact_type"]),
            media_type=str(expected["media_type"]),
        )
        if actual != expected:
            raise ResearchTaskReportWorkflowError("E2p-b2 Artifact integrity failed")
        return resolved

    def persist_manifest(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        payload = _strict_object(manifest, label="terminal manifest")
        _validate_manifest_semantics(payload, schema_root=self._schema_root)
        task_id = str(payload["task_id"])
        workflow_id = str(payload["workflow_id"])
        result_id = str(payload["result_id"])
        final_directory = self.workflow_directory(task_id, workflow_id) / "final" / result_id
        manifest_path = final_directory / "research_task_report_manifest.json"
        index_path = final_directory / "artifact_index.json"
        expected_index_relative = index_path.relative_to(self._root).as_posix()
        if payload["artifact_index_relative_path"] != expected_index_relative:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 Artifact Index path differs from identity"
            )

        report_content: bytes | None = None
        markdown_content: bytes | None = None
        check_content: bytes | None = None
        if payload["status"] == "FULL_RESEARCH_TASK_REPORT_APPROVED":
            report_content = _canonical_json_bytes(payload["final_report"])
            markdown_content = _render_markdown(payload["final_report"]).encode("utf-8")
            check_content = _canonical_json_bytes(payload["final_semantic_check"])
            expected_outputs = _output_references(
                root=self._root,
                final_directory=final_directory,
                report_content=report_content,
                markdown_content=markdown_content,
                check_content=check_content,
            )
            if (
                payload["report_json_artifact"] != expected_outputs[0]
                or payload["report_markdown_artifact"] != expected_outputs[1]
                or payload["final_semantic_check_artifact"] != expected_outputs[2]
            ):
                raise ResearchTaskReportWorkflowError(
                    "E2p-b2 output references differ from final content"
                )

        manifest_content = _canonical_json_bytes(payload)
        try:
            _reject_credentials(manifest_content)
        except ExecutionCoverageEpochError as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 terminal failed credential scanning"
            ) from error
        manifest_reference = _reference_for_content(
            root=self._root,
            path=manifest_path,
            artifact_type="research_task_report_manifest",
            media_type="application/json",
            content=manifest_content,
        )
        index = _artifact_index(payload, manifest_reference)
        self._validate_schema(index, "research_task_report_artifact_index.schema.json")
        index_content = _canonical_json_bytes(index)
        try:
            _reject_credentials(index_content)
        except ExecutionCoverageEpochError as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 Artifact Index failed credential scanning"
            ) from error

        if final_directory.exists():
            try:
                _assert_no_symlink_components(manifest_path, root=self._root)
                _assert_private_regular_or_directory(manifest_path)
                existing_manifest_content = manifest_path.read_bytes()
            except Exception as error:
                raise ResearchTaskReportWorkflowError(
                    "Existing E2p-b2 terminal is linked, shared, or unreadable"
                ) from error
            if existing_manifest_content != manifest_content:
                raise ResearchTaskReportWorkflowError("Existing E2p-b2 terminal differs")
            self.verify_manifest(payload, require_terminal_event=False)
            return manifest_reference

        self._ensure_private_workflow_parent(task_id)
        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(final_directory.parent, 0o700)
        orphaned_staging = sorted(final_directory.parent.glob(f".{result_id}.*"))
        if orphaned_staging:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 orphaned terminal staging requires explicit recovery"
            )
        staging = Path(tempfile.mkdtemp(prefix=f".{result_id}.", dir=final_directory.parent))
        os.chmod(staging, 0o700)
        try:
            if report_content is not None:
                _write_private_bytes(staging / "research_task_report.json", report_content)
                _write_private_bytes(staging / "research_task_report.md", markdown_content or b"")
                _write_private_bytes(
                    staging / "research_task_report_semantic_check.json",
                    check_content or b"",
                )
            _write_private_bytes(staging / manifest_path.name, manifest_content)
            _write_private_bytes(staging / index_path.name, index_content)
            _fsync_tree_directories(staging)
            os.rename(staging, final_directory)
            _fsync_directory(final_directory.parent)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        try:
            self.verify_manifest(payload, require_terminal_event=False)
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
        result_id: str,
        require_terminal_event: bool = True,
    ) -> dict[str, Any]:
        if not _RESULT_PATTERN.fullmatch(result_id):
            raise ResearchTaskReportWorkflowError("Invalid E2p-b2 result identity")
        path = (
            self.workflow_directory(task_id, workflow_id)
            / "final"
            / result_id
            / "research_task_report_manifest.json"
        )
        try:
            _assert_no_symlink_components(path, root=self._root)
            _assert_private_regular_or_directory(path)
            content = path.read_bytes()
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 terminal manifest is missing, linked, shared, or not private"
            ) from error
        payload = _load_canonical_object(content)
        if (
            payload.get("task_id") != task_id
            or payload.get("workflow_id") != workflow_id
            or payload.get("result_id") != result_id
        ):
            raise ResearchTaskReportWorkflowError("E2p-b2 terminal identity differs from path")
        self.verify_manifest(payload, require_terminal_event=require_terminal_event)
        return payload

    def verify_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        require_terminal_event: bool = True,
    ) -> None:
        payload = _strict_object(manifest, label="terminal manifest")
        _validate_manifest_semantics(payload, schema_root=self._schema_root)
        task_id = str(payload["task_id"])
        workflow_id = str(payload["workflow_id"])
        receipt = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_workflow_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_proposal",
        )
        proposal_check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_proposal_semantic_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_independent_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_researcher_decision",
        )
        bundle = self._load_source_bundle(
            task_id,
            str(receipt["source_report_writing_packet_id"]),
            current=False,
        )
        _validate_receipt(receipt, bundle=bundle, proposal=proposal)
        validator = ResearchTaskReportSemanticValidator()
        expected_check = validator.validate_proposal(
            report=proposal,
            packet=bundle.packet,
        )
        if proposal_check != expected_check:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 proposal semantic check was not recalculated"
            )
        _validate_review(
            review,
            receipt=receipt,
            semantic_check=proposal_check,
            schema_root=self._schema_root,
        )
        _validate_decision(
            decision,
            receipt=receipt,
            review=review,
            schema_root=self._schema_root,
        )
        approved = review["action"] == "APPROVE" and decision["action"] == "APPROVE"
        final_report = _approved_report(proposal) if approved else None
        final_check = (
            validator.validate_approved_final(
                report=final_report or {},
                packet=bundle.packet,
            )
            if approved
            else None
        )
        stages = self.stage_references(
            task_id=task_id,
            workflow_id=workflow_id,
        )
        expected_manifest = _manifest_payload(
            receipt=receipt,
            proposal=proposal,
            review=review,
            decision=decision,
            final_report=final_report,
            final_semantic_check=final_check,
            stage_artifacts=stages,
            run_event_log_relative_path=str(payload["run_event_log_relative_path"]),
            researcher_decided_at_utc=str(payload["researcher_decided_at_utc"]),
            root=self._root,
        )
        if payload != expected_manifest:
            raise ResearchTaskReportWorkflowError("E2p-b2 terminal was not recalculated")
        if payload["source_artifacts"] != [
            bundle.packet_artifact,
            bundle.artifact_index_artifact,
        ]:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 source Artifact list differs from verified packet"
            )
        for reference in [*payload["source_artifacts"], *payload["stage_artifacts"]]:
            self.verify_reference(reference)

        events = RunEventStore(self._root)
        researcher_decision_event: RunEvent | None = None
        for (artifact_type, stage), reference in zip(
            _STAGE_EVENT_BINDINGS,
            stages,
            strict=True,
        ):
            if reference["artifact_type"] != artifact_type:
                raise ResearchTaskReportWorkflowError("E2p-b2 stage Artifact order changed")
            event = _verify_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=stage,
                expected_sha256=str(reference["sha256"]),
            )
            if stage is RunStage.RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED:
                researcher_decision_event = event
        if (
            researcher_decision_event is None
            or payload["researcher_decided_at_utc"] != researcher_decision_event.occurred_at_utc
        ):
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 decision timestamp differs from its event"
            )
        if _parse_utc(researcher_decision_event.occurred_at_utc) < _parse_utc(
            str(decision["decided_at_utc"])
        ):
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 decision event precedes the signed decision"
            )
        if (
            events.state(task_id=task_id, workflow_id=workflow_id).event_log_relative_path
            != payload["run_event_log_relative_path"]
        ):
            raise ResearchTaskReportWorkflowError("E2p-b2 event-log identity changed")

        final_directory = (
            self.workflow_directory(task_id, workflow_id) / "final" / str(payload["result_id"])
        )
        manifest_path = final_directory / "research_task_report_manifest.json"
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="research_task_report_manifest",
        )
        if approved:
            report_path = self.verify_reference(payload["report_json_artifact"])
            markdown_path = self.verify_reference(payload["report_markdown_artifact"])
            check_path = self.verify_reference(payload["final_semantic_check_artifact"])
            if (
                _load_canonical_object(report_path.read_bytes()) != final_report
                or markdown_path.read_text(encoding="utf-8") != _render_markdown(final_report or {})
                or _load_canonical_object(check_path.read_bytes()) != final_check
            ):
                raise ResearchTaskReportWorkflowError("E2p-b2 rendered outputs changed")
        index_path = self._root / str(payload["artifact_index_relative_path"])
        try:
            _assert_no_symlink_components(index_path, root=self._root)
            _assert_private_regular_or_directory(index_path)
            index_content = index_path.read_bytes()
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 Artifact Index is missing, linked, shared, or unreadable"
            ) from error
        index = _load_canonical_object(index_content)
        self._validate_schema(index, "research_task_report_artifact_index.schema.json")
        if index != _artifact_index(payload, manifest_reference):
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 Artifact Index is not closed or canonical"
            )
        expected_files = [
            "artifact_index.json",
            "research_task_report_manifest.json",
        ]
        if approved:
            expected_files.extend(
                [
                    "research_task_report.json",
                    "research_task_report.md",
                    "research_task_report_semantic_check.json",
                ]
            )
        actual_files = sorted(
            item.relative_to(final_directory).as_posix()
            for item in final_directory.rglob("*")
            if item.is_file()
        )
        if actual_files != sorted(expected_files):
            raise ResearchTaskReportWorkflowError("E2p-b2 terminal contains an unexpected file set")
        for item in [final_directory, *final_directory.rglob("*")]:
            _assert_private_regular_or_directory(item)
        if list(final_directory.parent.glob(f".{payload['result_id']}.*")):
            raise ResearchTaskReportWorkflowError("E2p-b2 terminal has unindexed orphaned staging")
        if require_terminal_event:
            _verify_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
                expected_sha256=str(manifest_reference["sha256"]),
            )

    def verify_current_manifest(
        self,
        *,
        task_id: str,
        workflow_id: str,
        result_id: str,
    ) -> dict[str, Any]:
        payload = self.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            result_id=result_id,
        )
        self._load_source_bundle(
            task_id,
            str(payload["source_report_writing_packet_id"]),
            current=True,
        )
        return payload

    def current_terminals_for_matrix(
        self,
        *,
        task_id: str,
        coverage_matrix_id: str,
    ) -> tuple[dict[str, Any], ...]:
        """Return current closed E2p terminals sourced from one exact matrix."""

        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not re.fullmatch(r"coverage_matrix_[0-9a-f]{16}", coverage_matrix_id)
        ):
            raise ResearchTaskReportWorkflowError("Invalid E2p-b2 current-state lookup identity")
        workflows_root = self._root / task_id / "workflows"
        try:
            _assert_no_symlink_components(workflows_root, root=self._root)
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 workflow inventory path contains a symlink"
            ) from error
        if not workflows_root.exists():
            return ()
        try:
            _assert_read_only_inventory_directory(workflows_root)
            entries = tuple(workflows_root.iterdir())
        except Exception as error:
            raise ResearchTaskReportWorkflowError(
                "Cannot enumerate E2p-b2 workflow inventory"
            ) from error

        manifests: list[dict[str, Any]] = []
        packet_store = self._source_store
        for entry in sorted(entries, key=lambda path: path.name):
            if not _WORKFLOW_PATTERN.fullmatch(entry.name):
                continue
            if not entry.is_dir() or entry.is_symlink():
                raise ResearchTaskReportWorkflowError(
                    "E2p-b2 workflow inventory identity is not a directory"
                )
            result_id = _result_id(entry.name)
            final_root = entry / "final"
            if not final_root.exists():
                continue
            try:
                _assert_private_regular_or_directory(final_root)
                final_entries = tuple(final_root.iterdir())
            except Exception as error:
                raise ResearchTaskReportWorkflowError(
                    "Cannot enumerate E2p-b2 terminal inventory"
                ) from error
            if (
                len(final_entries) != 1
                or final_entries[0].name != result_id
                or not final_entries[0].is_dir()
                or final_entries[0].is_symlink()
            ):
                raise ResearchTaskReportWorkflowError(
                    "E2p-b2 terminal inventory differs from workflow identity"
                )
            manifest = self.load_manifest(
                task_id=task_id,
                workflow_id=entry.name,
                result_id=result_id,
            )
            try:
                packet = packet_store.load(
                    task_id=task_id,
                    report_writing_packet_id=str(manifest["source_report_writing_packet_id"]),
                )
            except ResearchTaskReportWritingInputError as error:
                raise ResearchTaskReportWorkflowError(
                    "E2p-b2 terminal source packet inventory failed verification"
                ) from error
            if packet.packet["coverage_matrix_id"] != coverage_matrix_id:
                continue
            manifests.append(
                self.verify_current_manifest(
                    task_id=task_id,
                    workflow_id=entry.name,
                    result_id=result_id,
                )
            )
        return tuple(manifests)

    def stage_references(self, *, task_id: str, workflow_id: str) -> list[dict[str, Any]]:
        return [
            self.reference(
                self.stage_path(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type=artifact_type,
                ),
                artifact_type=artifact_type,
            )
            for artifact_type in self._STAGE_SCHEMAS
        ]

    def _load_source_bundle(
        self,
        task_id: str,
        packet_id: str,
        *,
        current: bool,
    ) -> ResearchTaskReportWritingInputBundle:
        try:
            return self._source_loader(task_id, packet_id, current)
        except (
            ResearchTaskReportWritingInputError,
            ResearchTaskReportWritingInputStaleError,
        ) as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 requires a verified writing packet"
            ) from error

    def _default_source_loader(
        self,
        task_id: str,
        packet_id: str,
        current: bool,
    ) -> ResearchTaskReportWritingInputBundle:
        store = self._source_store
        if current:
            return store.verify_current(
                task_id=task_id,
                report_writing_packet_id=packet_id,
            )
        return store.load(
            task_id=task_id,
            report_writing_packet_id=packet_id,
        )

    def _ensure_private_workflow_parent(self, task_id: str) -> None:
        for directory in (
            self._root / task_id,
            self._root / task_id / "workflows",
        ):
            try:
                _assert_no_symlink_components(directory, root=self._root)
            except Exception as error:
                raise ResearchTaskReportWorkflowError(
                    "E2p-b2 ancestor path contains a symlink"
                ) from error
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(directory, 0o700)
            _assert_private_regular_or_directory(directory)

    def _validate_schema(self, payload: Any, schema_name: str) -> None:
        _validate_schema(payload, schema_name, schema_root=self._schema_root)


class ResearchTaskReportWorkflow:
    """Run proposal, deterministic check, independent review, and researcher gate."""

    def __init__(
        self,
        runs_root: Path,
        *,
        now: Callable[[], datetime] | None = None,
        source_loader: _SOURCE_LOADER | None = None,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._now = now or (lambda: datetime.now(UTC))
        self._store = ResearchTaskReportWorkflowStore(
            self._root,
            source_loader=source_loader,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._events = RunEventStore(self._root, now=self._now)
        self._validator = ResearchTaskReportSemanticValidator()

    @property
    def store(self) -> ResearchTaskReportWorkflowStore:
        return self._store

    def preview_abstract_report(self, *, task_id: str, plan_id: str) -> dict[str, Any]:
        """Read-only view of native abstract classifications, never E2p approval.

        This reuses the report workflow entry, without manufacturing a legacy
        certainty-based writing packet or creating parallel completion state.
        """
        from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore
        from pca_research_agent.reporting.abstract_claim_admission import (
            prepare_abstract_ledger_admission,
        )
        from pca_research_agent.reporting.abstract_report_view import (
            build_abstract_report_view,
            render_verified_abstract_report,
        )

        args = {"runs_root": self._root, "task_id": task_id, "plan_id": plan_id}
        admission = prepare_abstract_ledger_admission(**args)
        reference = None
        if admission["entries"]:
            latest = ClaimLedgerStore(self._root).latest(task_id=task_id)
            if latest is None:
                raise ResearchTaskReportWorkflowError(
                    "Report preview requires the source classifications to be admitted to ClaimLedger"
                )
            reference = latest[1]
        view = build_abstract_report_view(**args, ledger_reference=reference)
        markdown = render_verified_abstract_report(**args, view=view, explain_exclusions=True)
        return {"status": view["status"], "view": view, "markdown": markdown,
                "read_only": True, "report_authorized": False,
                "research_task_completed": False}

    def prepare_abstract_review(self, *, task_id: str, plan_id: str) -> dict[str, Any]:
        """Persist source-bound inputs; do not manufacture review or approval."""
        from pca_research_agent.task_completion.abstract_report_workflow import prepare_packet

        return prepare_packet(self, task_id=task_id, plan_id=plan_id)

    def load_abstract_review(self, *, task_id: str, workflow_id: str) -> dict[str, Any]:
        from pca_research_agent.task_completion.abstract_report_workflow import load_packet

        return load_packet(self, task_id=task_id, workflow_id=workflow_id)

    def submit_proposal(
        self,
        *,
        task_id: str,
        report_writing_packet_id: str,
        proposer_id: str,
        report: Mapping[str, Any],
    ) -> dict[str, Any]:
        proposal = _strict_object(report, label="report proposal")
        bundle = self._store._load_source_bundle(
            task_id,
            report_writing_packet_id,
            current=True,
        )
        proposal_check = self._validate_proposal(proposal, bundle=bundle)
        workflow_id = _workflow_id(
            bundle=bundle,
            proposal_report_id=str(proposal["report_id"]),
            proposer_id=proposer_id,
        )
        result_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / result_id
            / "research_task_report_manifest.json"
        )
        if final_path.is_file():
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                result_id=result_id,
            )
            return _terminal_result(
                manifest,
                self._events.state(task_id=task_id, workflow_id=workflow_id).to_dict(),
            )
        receipt_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_workflow_packet",
        )
        submitted_at = (
            str(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="research_task_report_workflow_packet",
                )["submitted_at_utc"]
            )
            if receipt_path.is_file()
            else _timestamp(self._now())
        )
        receipt = _receipt_payload(
            bundle=bundle,
            proposal=proposal,
            proposer_id=proposer_id,
            workflow_id=workflow_id,
            submitted_at_utc=submitted_at,
        )
        _validate_receipt(receipt, bundle=bundle, proposal=proposal)
        receipt_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_workflow_packet",
            payload=receipt,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.REPORT_WRITING_INPUTS_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:sources",
            payload_sha256=str(receipt_ref["sha256"]),
        )
        proposal_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_proposal",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.FULL_RESEARCH_TASK_REPORT_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=str(proposal_ref["sha256"]),
        )
        check_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_proposal_semantic_check",
            payload=proposal_check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:semantic-check",
            payload_sha256=str(check_ref["sha256"]),
        )
        return {
            "status": "FULL_RESEARCH_TASK_REPORT_INDEPENDENT_REVIEW_REQUIRED",
            "workflow_id": workflow_id,
            "proposal_report_id": proposal["report_id"],
            "run_state": state.to_dict(),
            "proposal_semantic_check": proposal_check,
            "review_contract": {
                "actions": ["APPROVE", "REVISE", "BLOCK"],
                "required_dimensions": list(_REVIEW_DIMENSIONS),
                "reviewer_must_differ_from_proposer": True,
            },
        }

    def finalize_review(
        self,
        *,
        task_id: str,
        workflow_id: str,
        scientific_review: Mapping[str, Any],
    ) -> dict[str, Any]:
        review_input = _exact_input(
            scientific_review,
            fields={
                "reviewer_id",
                "independent_review",
                "action",
                "dimension_reviews",
                "review_reason",
            },
            label="independent review input",
        )
        result_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / result_id
            / "research_task_report_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_report_independent_review",
            )
            if _review_input(existing) != review_input:
                raise ResearchTaskReportWorkflowError("E2p-b2 workflow already has another review")
            manifest = self._store.verify_current_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                result_id=result_id,
            )
            return _terminal_result(
                manifest,
                self._events.state(
                    task_id=task_id,
                    workflow_id=workflow_id,
                ).to_dict(),
            )
        receipt, proposal, semantic_check = self._load_active_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
        )
        review_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_independent_review",
        )
        reviewed_at = (
            str(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="research_task_report_independent_review",
                )["reviewed_at_utc"]
            )
            if review_path.is_file()
            else _timestamp(self._now())
        )
        review = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "task_id": task_id,
            "proposal_report_id": proposal["report_id"],
            "source_report_writing_packet_id": receipt["source_report_writing_packet_id"],
            "source_report_writing_packet_sha256": receipt["source_report_writing_packet_sha256"],
            "proposal_semantic_check_id": semantic_check["semantic_check_id"],
            "reviewer_id": review_input["reviewer_id"],
            "independent_review": review_input["independent_review"],
            "action": review_input["action"],
            "dimension_reviews": review_input["dimension_reviews"],
            "review_reason": review_input["review_reason"],
            "reviewed_at_utc": reviewed_at,
        }
        _validate_review(
            review,
            receipt=receipt,
            semantic_check=semantic_check,
            schema_root=self._store._schema_root,
        )
        review_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_independent_review",
            payload=review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=str(review_ref["sha256"]),
        )
        return {
            "status": "RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REJECT"],
                "required_confirmations": list(_CONFIRMATIONS),
                "researcher_must_differ_from_proposer_and_reviewer": True,
                "reviewer_action": review["action"],
                "revision_requires_new_proposal_workflow": True,
            },
        }

    def confirm_researcher_decision(
        self,
        *,
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        decision_input = _exact_input(
            researcher_decision,
            fields={"researcher_id", "action", *_CONFIRMATIONS, "decision_reason"},
            label="researcher decision input",
        )
        result_id = _result_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / result_id
            / "research_task_report_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_report_researcher_decision",
            )
            if _decision_input(existing) != decision_input:
                raise ResearchTaskReportWorkflowError(
                    "E2p-b2 workflow already has another decision"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                result_id=result_id,
                require_terminal_event=False,
            )
            self._store._load_source_bundle(
                task_id,
                str(manifest["source_report_writing_packet_id"]),
                current=True,
            )
            manifest_ref = self._store.reference(
                final_path,
                artifact_type="research_task_report_manifest",
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if manifest["status"] == "FULL_RESEARCH_TASK_REPORT_APPROVED"
                    else RunStage.BLOCKED
                ),
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:terminal",
                payload_sha256=str(manifest_ref["sha256"]),
            )
            manifest = self._store.verify_current_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                result_id=result_id,
            )
            return _terminal_result(manifest, state.to_dict())

        receipt, proposal, semantic_check = self._load_active_proposal(
            task_id=task_id,
            workflow_id=workflow_id,
        )
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_report_independent_review",
            RunStage.FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED,
        )
        _validate_review(
            review,
            receipt=receipt,
            semantic_check=semantic_check,
            schema_root=self._store._schema_root,
        )
        decision_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_researcher_decision",
        )
        decided_at = (
            str(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="research_task_report_researcher_decision",
                )["decided_at_utc"]
            )
            if decision_path.is_file()
            else _timestamp(self._now())
        )
        decision = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "task_id": task_id,
            "proposal_report_id": proposal["report_id"],
            "reviewer_action": review["action"],
            "researcher_id": decision_input["researcher_id"],
            "action": decision_input["action"],
            **{field: decision_input[field] for field in _CONFIRMATIONS},
            "decision_reason": decision_input["decision_reason"],
            "decided_at_utc": decided_at,
        }
        _validate_decision(
            decision,
            receipt=receipt,
            review=review,
            schema_root=self._store._schema_root,
        )
        decision_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_report_researcher_decision",
            payload=decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_FULL_RESEARCH_TASK_REPORT_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=str(decision_ref["sha256"]),
        )
        approved = review["action"] == "APPROVE" and decision["action"] == "APPROVE"
        final_report = _approved_report(proposal) if approved else None
        bundle = self._store._load_source_bundle(
            task_id,
            str(receipt["source_report_writing_packet_id"]),
            current=True,
        )
        final_check = (
            self._validator.validate_approved_final(
                report=final_report or {},
                packet=bundle.packet,
            )
            if approved
            else None
        )
        manifest = _manifest_payload(
            receipt=receipt,
            proposal=proposal,
            review=review,
            decision=decision,
            final_report=final_report,
            final_semantic_check=final_check,
            stage_artifacts=self._store.stage_references(
                task_id=task_id,
                workflow_id=workflow_id,
            ),
            run_event_log_relative_path=self._events.state(
                task_id=task_id,
                workflow_id=workflow_id,
            ).event_log_relative_path,
            researcher_decided_at_utc=decision_event.occurred_at_utc,
            root=self._root,
        )
        manifest_ref = self._store.persist_manifest(manifest)
        self._store._load_source_bundle(
            task_id,
            str(receipt["source_report_writing_packet_id"]),
            current=True,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=str(manifest_ref["sha256"]),
        )
        manifest = self._store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            result_id=result_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _validate_proposal(
        self,
        proposal: Mapping[str, Any],
        *,
        bundle: ResearchTaskReportWritingInputBundle,
    ) -> dict[str, Any]:
        if proposal.get("task_id") != bundle.packet["task_id"]:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 proposal task differs from its writing packet"
            )
        try:
            return self._validator.validate_proposal(
                report=proposal,
                packet=bundle.packet,
            )
        except ResearchTaskReportSemanticError as error:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 report proposal failed semantic validation"
            ) from error

    def _load_active_proposal(
        self,
        *,
        task_id: str,
        workflow_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        receipt = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_report_workflow_packet",
            RunStage.REPORT_WRITING_INPUTS_VERIFIED,
        )
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_report_proposal",
            RunStage.FULL_RESEARCH_TASK_REPORT_PROPOSED,
        )
        semantic_check = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_report_proposal_semantic_check",
            RunStage.FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED,
        )
        bundle = self._store._load_source_bundle(
            task_id,
            str(receipt["source_report_writing_packet_id"]),
            current=True,
        )
        _validate_receipt(receipt, bundle=bundle, proposal=proposal)
        expected = self._validate_proposal(proposal, bundle=bundle)
        if semantic_check != expected:
            raise ResearchTaskReportWorkflowError(
                "E2p-b2 semantic check differs from the current proposal"
            )
        return receipt, proposal, semantic_check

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
        _verify_stage_event(
            self._events,
            task_id=task_id,
            workflow_id=workflow_id,
            stage=stage,
            expected_sha256=str(reference["sha256"]),
        )
        return payload


def _receipt_payload(
    *,
    bundle: ResearchTaskReportWritingInputBundle,
    proposal: Mapping[str, Any],
    proposer_id: str,
    workflow_id: str,
    submitted_at_utc: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "task_id": bundle.packet["task_id"],
        "proposal_report_id": proposal["report_id"],
        "proposer_id": proposer_id,
        "source_report_writing_packet_id": bundle.report_writing_packet_id,
        "source_report_writing_packet_sha256": bundle.packet_artifact["sha256"],
        "source_packet_artifact": bundle.packet_artifact,
        "source_packet_artifact_index": bundle.artifact_index_artifact,
        "submitted_at_utc": submitted_at_utc,
    }


def _validate_receipt(
    receipt: Mapping[str, Any],
    *,
    bundle: ResearchTaskReportWritingInputBundle,
    proposal: Mapping[str, Any],
) -> None:
    schema_root = resource_root() / "schemas"
    _validate_schema(
        receipt,
        "research_task_report_workflow_packet.schema.json",
        schema_root=schema_root,
    )
    _validate_utc(str(receipt["submitted_at_utc"]), "submitted_at_utc")
    expected = _receipt_payload(
        bundle=bundle,
        proposal=proposal,
        proposer_id=str(receipt["proposer_id"]),
        workflow_id=_workflow_id(
            bundle=bundle,
            proposal_report_id=str(proposal["report_id"]),
            proposer_id=str(receipt["proposer_id"]),
        ),
        submitted_at_utc=str(receipt["submitted_at_utc"]),
    )
    if receipt != expected:
        raise ResearchTaskReportWorkflowError(
            "E2p-b2 source receipt differs from the verified writing packet"
        )
    if _parse_utc(str(receipt["submitted_at_utc"])) < max(
        _parse_utc(str(bundle.packet["captured_at_utc"])),
        _parse_utc(str(proposal["generated_at_utc"])),
    ):
        raise ResearchTaskReportWorkflowError(
            "E2p-b2 proposal submission precedes its report or packet"
        )


def _validate_review(
    review: Mapping[str, Any],
    *,
    receipt: Mapping[str, Any],
    semantic_check: Mapping[str, Any],
    schema_root: Path,
) -> None:
    _validate_schema(
        review,
        "research_task_report_independent_review.schema.json",
        schema_root=schema_root,
    )
    _validate_utc(str(review["reviewed_at_utc"]), "reviewed_at_utc")
    if (
        review["workflow_id"] != receipt["workflow_id"]
        or review["task_id"] != receipt["task_id"]
        or review["proposal_report_id"] != receipt["proposal_report_id"]
        or review["source_report_writing_packet_id"] != receipt["source_report_writing_packet_id"]
        or review["source_report_writing_packet_sha256"]
        != receipt["source_report_writing_packet_sha256"]
        or review["proposal_semantic_check_id"] != semantic_check["semantic_check_id"]
        or review["reviewer_id"] == receipt["proposer_id"]
        or review["independent_review"] is not True
        or _parse_utc(str(review["reviewed_at_utc"])) < _parse_utc(str(receipt["submitted_at_utc"]))
    ):
        raise ResearchTaskReportWorkflowError(
            "E2p-b2 independent review identity, timing, or binding is invalid"
        )
    dimensions = review["dimension_reviews"]
    if [item["dimension"] for item in dimensions] != list(_REVIEW_DIMENSIONS):
        raise ResearchTaskReportWorkflowError(
            "E2p-b2 review dimensions are incomplete or reordered"
        )
    judgements = [item["judgement"] for item in dimensions]
    action = review["action"]
    if (
        action == "APPROVE"
        and any(item != "PASS" for item in judgements)
        or action == "REVISE"
        and ("CONCERN" not in judgements or "BLOCK" in judgements)
        or action == "BLOCK"
        and "BLOCK" not in judgements
    ):
        raise ResearchTaskReportWorkflowError(
            "E2p-b2 review action conflicts with dimension judgements"
        )


def _validate_decision(
    decision: Mapping[str, Any],
    *,
    receipt: Mapping[str, Any],
    review: Mapping[str, Any],
    schema_root: Path,
) -> None:
    _validate_schema(
        decision,
        "research_task_report_researcher_decision.schema.json",
        schema_root=schema_root,
    )
    _validate_utc(str(decision["decided_at_utc"]), "decided_at_utc")
    if (
        decision["workflow_id"] != receipt["workflow_id"]
        or decision["task_id"] != receipt["task_id"]
        or decision["proposal_report_id"] != receipt["proposal_report_id"]
        or decision["reviewer_action"] != review["action"]
        or decision["researcher_id"] in {receipt["proposer_id"], review["reviewer_id"]}
        or _parse_utc(str(decision["decided_at_utc"])) < _parse_utc(str(review["reviewed_at_utc"]))
    ):
        raise ResearchTaskReportWorkflowError(
            "E2p-b2 researcher decision identity, timing, or binding is invalid"
        )
    if review["action"] != "APPROVE" and decision["action"] != "REJECT":
        raise ResearchTaskReportWorkflowError("E2p-b2 reviewer concern or block cannot be approved")
    positive = decision["action"] == "APPROVE"
    if any(decision[field] is not positive for field in _CONFIRMATIONS):
        raise ResearchTaskReportWorkflowError(
            "E2p-b2 researcher confirmations conflict with the action"
        )


def _approved_report(proposal: Mapping[str, Any]) -> dict[str, Any]:
    report = _strict_object(proposal, label="approved report derivation")
    for unit in report["narrative_units"]:
        unit["review_status"] = "APPROVED"
    for field in ("abstract", "discussion", "conclusion"):
        section = report[field]
        if section is None:
            continue
        section["subgate_status"] = "APPROVED"
        for unit in section["narrative_units"]:
            unit["review_status"] = "APPROVED"
    report["report_id"] = research_task_report_id(report)
    return report


def _manifest_payload(
    *,
    receipt: Mapping[str, Any],
    proposal: Mapping[str, Any],
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
    final_report: Mapping[str, Any] | None,
    final_semantic_check: Mapping[str, Any] | None,
    stage_artifacts: Sequence[Mapping[str, Any]],
    run_event_log_relative_path: str,
    researcher_decided_at_utc: str,
    root: Path,
) -> dict[str, Any]:
    approved = final_report is not None and final_semantic_check is not None
    workflow_id = str(receipt["workflow_id"])
    result_id = _result_id(workflow_id)
    final_directory = (
        root / str(receipt["task_id"]) / "workflows" / workflow_id / "final" / result_id
    )
    output_refs: tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
    if approved:
        output_refs = _output_references(
            root=root,
            final_directory=final_directory,
            report_content=_canonical_json_bytes(final_report),
            markdown_content=_render_markdown(final_report).encode("utf-8"),
            check_content=_canonical_json_bytes(final_semantic_check),
        )
    return {
        "schema_version": "1.0.0",
        "capability_id": "pca.task_completion.full_research_task_report",
        "capability_version": "0.1.0",
        "result_id": result_id,
        "workflow_id": workflow_id,
        "task_id": receipt["task_id"],
        "status": "FULL_RESEARCH_TASK_REPORT_APPROVED" if approved else "BLOCKED",
        "body_status": proposal["body_status"],
        "proposal_report_id": proposal["report_id"],
        "final_report_id": final_report["report_id"] if approved else None,
        "source_report_writing_packet_id": receipt["source_report_writing_packet_id"],
        "source_report_writing_packet_sha256": receipt["source_report_writing_packet_sha256"],
        "source_artifacts": [
            receipt["source_packet_artifact"],
            receipt["source_packet_artifact_index"],
        ],
        "stage_artifacts": [dict(item) for item in stage_artifacts],
        "final_report": dict(final_report) if approved else None,
        "final_semantic_check": dict(final_semantic_check) if approved else None,
        "report_json_artifact": output_refs[0] if output_refs else None,
        "report_markdown_artifact": output_refs[1] if output_refs else None,
        "final_semantic_check_artifact": output_refs[2] if output_refs else None,
        "artifact_index_relative_path": (final_directory / "artifact_index.json")
        .relative_to(root)
        .as_posix(),
        "run_event_log_relative_path": run_event_log_relative_path,
        "reviewer_id": review["reviewer_id"],
        "reviewer_action": review["action"],
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": researcher_decided_at_utc,
        "permissions": {
            "can_enter_e2q": approved,
            "research_task_completed": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
        "warnings": list(_AUTHORITY_WARNINGS),
    }


def _validate_manifest_semantics(payload: Mapping[str, Any], *, schema_root: Path) -> None:
    _validate_schema(
        payload,
        "research_task_report_manifest.schema.json",
        schema_root=schema_root,
    )
    approved = payload["status"] == "FULL_RESEARCH_TASK_REPORT_APPROVED"
    permissions = payload["permissions"]
    expected_event_log = (
        Path(str(payload["task_id"])) / "workflows" / str(payload["workflow_id"]) / "events.jsonl"
    ).as_posix()
    if (
        permissions["can_enter_e2q"] is not approved
        or permissions["research_task_completed"] is not False
        or permissions["hypothesis_validated"] is not False
        or permissions["causal_conclusion_authorized"] is not False
        or permissions["clinical_utility_authorized"] is not False
        or permissions["clinical_recommendation_authorized"] is not False
        or (payload["final_report_id"] is not None) is not approved
        or (payload["final_report"] is not None) is not approved
        or (payload["final_semantic_check"] is not None) is not approved
        or payload["run_event_log_relative_path"] != expected_event_log
    ):
        raise ResearchTaskReportWorkflowError("E2p-b2 terminal permissions or outputs conflict")
    if approved:
        _validate_schema(
            payload["final_report"],
            "research_task_report.schema.json",
            schema_root=schema_root,
        )
        _validate_schema(
            payload["final_semantic_check"],
            "research_task_report_semantic_check.schema.json",
            schema_root=schema_root,
        )


def _artifact_index(
    manifest: Mapping[str, Any],
    manifest_reference: Mapping[str, Any],
) -> dict[str, Any]:
    files = [*manifest["source_artifacts"], *manifest["stage_artifacts"]]
    if manifest["report_json_artifact"] is not None:
        files.extend(
            [
                manifest["report_json_artifact"],
                manifest["report_markdown_artifact"],
                manifest["final_semantic_check_artifact"],
            ]
        )
    files.append(dict(manifest_reference))
    index = {
        "schema_version": "1.0.0",
        "artifact_index_id": "research_task_report_index_0000000000000000",
        "task_id": manifest["task_id"],
        "workflow_id": manifest["workflow_id"],
        "result_id": manifest["result_id"],
        "terminal_status": manifest["status"],
        "created_at_utc": manifest["researcher_decided_at_utc"],
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
        },
        "files": [dict(item) for item in files],
    }
    digest_payload = dict(index)
    digest_payload.pop("artifact_index_id")
    index["artifact_index_id"] = (
        "research_task_report_index_"
        + hashlib.sha256(_canonical_json_bytes(digest_payload)).hexdigest()[:16]
    )
    return index


def _workflow_id(
    *,
    bundle: ResearchTaskReportWritingInputBundle,
    proposal_report_id: str,
    proposer_id: str,
) -> str:
    identity = {
        "task_id": bundle.packet["task_id"],
        "report_writing_packet_id": bundle.report_writing_packet_id,
        "report_writing_packet_sha256": bundle.packet_artifact["sha256"],
        "report_writing_packet_index_sha256": bundle.artifact_index_artifact["sha256"],
        "proposal_report_id": proposal_report_id,
        "proposer_id": proposer_id,
    }
    digest = hashlib.sha256(_canonical_json_bytes(identity)).hexdigest()[:16]
    return f"research_task_report_workflow_{digest}"


def _result_id(workflow_id: str) -> str:
    if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
        raise ResearchTaskReportWorkflowError("Invalid E2p-b2 workflow identity")
    return "research_task_report_result_" + hashlib.sha256(workflow_id.encode()).hexdigest()[:16]


def _output_references(
    *,
    root: Path,
    final_directory: Path,
    report_content: bytes,
    markdown_content: bytes,
    check_content: bytes,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        _reference_for_content(
            root=root,
            path=final_directory / "research_task_report.json",
            artifact_type="research_task_report",
            media_type="application/json",
            content=report_content,
        ),
        _reference_for_content(
            root=root,
            path=final_directory / "research_task_report.md",
            artifact_type="research_task_report_markdown",
            media_type="text/markdown",
            content=markdown_content,
        ),
        _reference_for_content(
            root=root,
            path=final_directory / "research_task_report_semantic_check.json",
            artifact_type="research_task_report_semantic_check",
            media_type="application/json",
            content=check_content,
        ),
    )


def _reference_for_content(
    *,
    root: Path,
    path: Path,
    artifact_type: str,
    media_type: str,
    content: bytes,
) -> dict[str, Any]:
    return _artifact_reference(
        artifact_type=artifact_type,
        relative_path=path.relative_to(root).as_posix(),
        content=content,
        media_type=media_type,
    )


def _render_markdown(report: Mapping[str, Any]) -> str:
    units = {item["narrative_unit_id"]: item for item in report["narrative_units"]}
    lines = [
        f"# {_escape_markdown_text(str(report['title']))}",
        "",
        f"- Report ID: {_markdown_code(report['report_id'])}",
        f"- Report version: {_markdown_code(report['report_version'])}",
        f"- Report kind: {_markdown_code(report['report_kind'])}",
        f"- Task: {_markdown_code(report['task_id'])}",
        f"- Source writing packet: {_markdown_code(report['source_report_writing_packet_id'])}",
        f"- Generated: {_markdown_code(report['generated_at_utc'])}",
        f"- Body status: {_markdown_code(report['body_status'])}",
        "",
        "## Authority boundary",
        "",
        *[f"- {_escape_markdown_text(warning)}" for warning in _AUTHORITY_WARNINGS],
        "",
    ]
    if report["abstract"] is not None:
        lines.extend(["## Abstract", ""])
        for unit in report["abstract"]["narrative_units"]:
            lines.append(f"- {_escape_markdown_text(str(unit['text']))}")
        lines.append("")
    for section in report["sections"]:
        lines.extend([f"## {_escape_markdown_text(str(section['heading']))}", ""])
        for unit_id in section["narrative_unit_ids"]:
            lines.append(f"- {_escape_markdown_text(str(units[unit_id]['text']))}")
        lines.append("")
    for field, heading in (("discussion", "Discussion"), ("conclusion", "Conclusion")):
        special = report[field]
        if special is None:
            continue
        lines.extend([f"## {heading}", ""])
        for unit in special["narrative_units"]:
            lines.append(f"- {_escape_markdown_text(str(unit['text']))}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _escape_markdown_text(value: str) -> str:
    text = value.replace("\r", " ").replace("\n", " ").replace("\t", " ")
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


def _markdown_code(value: Any) -> str:
    text = str(value)
    if not _MARKDOWN_CODE_PATTERN.fullmatch(text):
        raise ResearchTaskReportWorkflowError("E2p-b2 Markdown identity is not a controlled scalar")
    return f"`{text}`"


def _decision_input(decision: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "researcher_id": decision["researcher_id"],
        "action": decision["action"],
        **{field: decision[field] for field in _CONFIRMATIONS},
        "decision_reason": decision["decision_reason"],
    }


def _review_input(review: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "reviewer_id": review["reviewer_id"],
        "independent_review": review["independent_review"],
        "action": review["action"],
        "dimension_reviews": review["dimension_reviews"],
        "review_reason": review["review_reason"],
    }


def _exact_input(
    value: Mapping[str, Any],
    *,
    fields: set[str],
    label: str,
) -> dict[str, Any]:
    payload = _strict_object(value, label=label)
    if set(payload) != fields:
        raise ResearchTaskReportWorkflowError(f"E2p-b2 {label} fields are incomplete or unexpected")
    return payload


def _terminal_result(
    manifest: Mapping[str, Any],
    state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "run_state": dict(state),
        "research_task_report_manifest": _strict_object(
            manifest,
            label="terminal result",
        ),
    }


def _strict_object(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    try:
        return _json_object(value)
    except (ExecutionCoverageEpochError, TypeError, ValueError) as error:
        raise ResearchTaskReportWorkflowError(f"E2p-b2 {label} is not strict JSON") from error


def _strict_reference(value: Mapping[str, Any]) -> dict[str, Any]:
    reference = _strict_object(value, label="Artifact reference")
    if set(reference) != {
        "artifact_type",
        "relative_path",
        "sha256",
        "byte_size",
        "media_type",
    }:
        raise ResearchTaskReportWorkflowError("Invalid E2p-b2 Artifact reference")
    return reference


def _assert_read_only_inventory_directory(path: Path) -> None:
    """Accept a shared 755 inventory root, but never a link or writable root."""

    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or info.st_mode & 0o022:
        raise ResearchTaskReportWorkflowError("E2p-b2 workflow inventory root is unsafe")


def _load_canonical_object(content: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResearchTaskReportWorkflowError("E2p-b2 JSON Artifact is invalid") from error
    if not isinstance(payload, dict) or _canonical_json_bytes(payload) != content:
        raise ResearchTaskReportWorkflowError("E2p-b2 JSON Artifact is not a canonical object")
    return payload


def _verify_stage_event(
    events: RunEventStore,
    *,
    task_id: str,
    workflow_id: str,
    stage: RunStage,
    expected_sha256: str,
) -> RunEvent:
    matching = [
        event
        for event in events.events(task_id=task_id, workflow_id=workflow_id)
        if event.stage is stage and event.outcome is RunEventOutcome.PASS
    ]
    if len(matching) != 1 or matching[0].payload_sha256 != expected_sha256:
        raise ResearchTaskReportWorkflowError(f"E2p-b2 event does not bind {stage.value}")
    return matching[0]


def _validate_schema(payload: Any, schema_name: str, *, schema_root: Path) -> None:
    try:
        schema = json.loads((schema_root / schema_name).read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ResearchTaskReportWorkflowError(f"E2p-b2 failed {schema_name}") from error


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
        raise ResearchTaskReportWorkflowError("E2p-b2 runtime clock is not UTC")
    return value.isoformat()


def _validate_utc(value: str, field: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ResearchTaskReportWorkflowError(f"Invalid E2p-b2 {field}") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ResearchTaskReportWorkflowError(f"E2p-b2 {field} is not UTC")


def _parse_utc(value: str) -> datetime:
    _validate_utc(value, "timestamp")
    return datetime.fromisoformat(value)
