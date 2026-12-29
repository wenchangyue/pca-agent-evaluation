"""Immutable, scope-filtered inputs for E2p ResearchTask report writing."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicationError,
    ExecutionCoverageAdjudicationStaleError,
    ExecutionCoverageMatrixBundle,
    ExecutionCoverageMatrixStore,
    _read_reference_json,
    _resolve_reference,
    _sha256_value,
)
from pca_research_agent.task_completion.coverage import (
    _SENSITIVE_FIELD_NAMES,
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

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_PACKET_PATTERN = re.compile(r"^report_writing_packet_[0-9a-f]{16}$")
_BODY_SECTIONS = (
    "RESEARCH_QUESTION_AND_CONTEXT",
    "DELIVERY_SCOPE_AND_EXECUTION_COVERAGE",
    "LITERATURE_EVIDENCE",
    "DATA_COHORTS_AND_METHODS",
    "ANALYSIS_RESULTS_AND_SOURCE_DATA",
    "ADMITTED_INFERENCES_AND_UNTESTED_HYPOTHESES",
    "CONFLICTS_QC_AND_VALIDATION",
    "INCOMPLETE_FAILED_EXCLUDED_AND_UNANSWERED",
    "LIMITATIONS",
    "REPRODUCIBILITY_AND_PROVENANCE",
    "NEXT_RESEARCH_STEPS",
)
_NARRATIVE_ROLES = (
    "VERBATIM",
    "PARAPHRASE",
    "SYNTHESIS",
    "METHOD",
    "LIMITATION",
    "NEXT_STEP",
)
_CLAIM_STRENGTHS = (
    "NON_CLAIM",
    "EVIDENCE_CERTAINTY_BOUND",
    "UNANSWERED_ONLY",
    "ASSOCIATION_ONLY",
    "UNTESTED_HYPOTHESIS",
    "FUTURE_RESEARCH_ONLY",
)


class ResearchTaskReportWritingInputError(RuntimeError):
    """Raised when the E2p source packet cannot be derived or trusted."""


class ResearchTaskReportWritingInputStaleError(ResearchTaskReportWritingInputError):
    """Raised when an E2p packet no longer describes the current task epoch."""


@dataclass(frozen=True, slots=True)
class ResearchTaskReportWritingInputBundle:
    packet: dict[str, Any]
    packet_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]

    @property
    def report_writing_packet_id(self) -> str:
        return str(self.packet["report_writing_packet_id"])


class ResearchTaskReportWritingInputCapture:
    """Capture one source-filtered E2p packet from one current E2o matrix."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._now = now or (lambda: datetime.now(UTC))
        self._store = ResearchTaskReportWritingInputStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._matrices = ExecutionCoverageMatrixStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )

    def capture(
        self,
        *,
        task_id: str,
        coverage_matrix_id: str,
    ) -> ResearchTaskReportWritingInputBundle:
        try:
            matrix = self._matrices.verify_current(
                task_id=task_id,
                coverage_matrix_id=coverage_matrix_id,
            )
        except (
            ExecutionCoverageAdjudicationError,
            ExecutionCoverageAdjudicationStaleError,
        ) as error:
            raise ResearchTaskReportWritingInputError(
                "E2p input capture requires a current, verified E2o matrix"
            ) from error
        if matrix.matrix["status"] not in {
            "READY_FOR_COMPLETE_REPORT_WRITING",
            "READY_FOR_PARTIAL_REPORT_WRITING",
        }:
            raise ResearchTaskReportWritingInputError(
                "E2o matrix does not authorize report writing"
            )
        packet_id = _packet_id(matrix)
        if self._store.exists(task_id=task_id, report_writing_packet_id=packet_id):
            return self._store.verify_current(
                task_id=task_id,
                report_writing_packet_id=packet_id,
            )
        captured_at = _utc_timestamp(self._now)
        if _parse_utc(captured_at) < _parse_utc(str(matrix.matrix["evaluated_at_utc"])):
            raise ResearchTaskReportWritingInputError(
                "E2p input capture time precedes coverage adjudication"
            )
        packet = _derive_packet_or_raise(self._root, matrix=matrix, captured_at_utc=captured_at)
        bundle = self._store.persist(packet=packet)
        try:
            self._matrices.verify_current(
                task_id=task_id,
                coverage_matrix_id=coverage_matrix_id,
            )
        except (
            ExecutionCoverageAdjudicationError,
            ExecutionCoverageAdjudicationStaleError,
        ) as error:
            raise ResearchTaskReportWritingInputStaleError(
                "E2p source epoch changed during input capture. "
                f"Persisted report_writing_packet_id={bundle.report_writing_packet_id}."
            ) from error
        return bundle


class ResearchTaskReportWritingInputStore:
    """Persist and deeply rederive closed E2p source-packet bundles."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        self._matrices = ExecutionCoverageMatrixStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )

    def exists(self, *, task_id: str, report_writing_packet_id: str) -> bool:
        return self._packet_directory(task_id, report_writing_packet_id).exists()

    def persist(
        self,
        *,
        packet: Mapping[str, Any],
    ) -> ResearchTaskReportWritingInputBundle:
        try:
            payload = _json_object(packet)
        except ExecutionCoverageEpochError as error:
            raise ResearchTaskReportWritingInputError("E2p packet is not strict JSON") from error
        self._validate_schema(payload, "research_task_report_writing_packet.schema.json")
        _validate_packet_identity(payload)
        try:
            _reject_credentials(_canonical_json_bytes(payload))
        except ExecutionCoverageEpochError as error:
            raise ResearchTaskReportWritingInputError(
                "E2p packet failed credential scanning"
            ) from error
        task_id = str(payload["task_id"])
        packet_id = str(payload["report_writing_packet_id"])
        try:
            matrix = self._matrices.load(
                task_id=task_id,
                coverage_matrix_id=str(payload["coverage_matrix_id"]),
            )
        except ExecutionCoverageAdjudicationError as error:
            raise ResearchTaskReportWritingInputError(
                "E2p packet source matrix failed before persistence"
            ) from error
        expected = _derive_packet_or_raise(
            self._root,
            matrix=matrix,
            captured_at_utc=str(payload["captured_at_utc"]),
        )
        if payload != expected:
            raise ResearchTaskReportWritingInputError(
                "E2p packet differs from deterministic source filtering"
            )

        final_directory = self._packet_directory(task_id, packet_id)
        if final_directory.exists():
            existing = self.load(
                task_id=task_id,
                report_writing_packet_id=packet_id,
            )
            if _without_capture_time(existing.packet) != _without_capture_time(payload):
                raise ResearchTaskReportWritingInputError(
                    "Existing E2p packet differs from immutable source identity"
                )
            return existing

        packet_content = _canonical_json_bytes(payload)
        packet_path = final_directory / "research_task_report_writing_packet.json"
        packet_reference = _artifact_reference(
            artifact_type="research_task_report_writing_packet",
            relative_path=packet_path.relative_to(self._root).as_posix(),
            content=packet_content,
            media_type="application/json",
        )
        index = _artifact_index(payload, packet_reference=packet_reference)
        self._validate_schema(
            index,
            "research_task_report_writing_packet_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        try:
            _reject_credentials(index_content)
        except ExecutionCoverageEpochError as error:
            raise ResearchTaskReportWritingInputError(
                "E2p packet Artifact Index failed credential scanning"
            ) from error

        self._ensure_private_packet_parents(task_id)
        staging = Path(tempfile.mkdtemp(prefix=f".{packet_id}.", dir=final_directory.parent))
        os.chmod(staging, 0o700)
        try:
            _write_private_bytes(staging / packet_path.name, packet_content)
            _write_private_bytes(staging / "artifact_index.json", index_content)
            _fsync_tree_directories(staging)
            os.rename(staging, final_directory)
            _fsync_directory(final_directory.parent)
        except OSError as error:
            if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                existing = self.load(
                    task_id=task_id,
                    report_writing_packet_id=packet_id,
                )
                if _without_capture_time(existing.packet) != _without_capture_time(payload):
                    raise ResearchTaskReportWritingInputError(
                        "Concurrent E2p packet differs from immutable source identity"
                    ) from error
                return existing
            raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return self.load(task_id=task_id, report_writing_packet_id=packet_id)

    def load(
        self,
        *,
        task_id: str,
        report_writing_packet_id: str,
    ) -> ResearchTaskReportWritingInputBundle:
        directory = self._packet_directory(task_id, report_writing_packet_id)
        packet_path = directory / "research_task_report_writing_packet.json"
        index_path = directory / "artifact_index.json"
        try:
            for path in (
                self._root / task_id,
                self._root / task_id / "task_completion",
                directory.parent,
                directory,
                packet_path,
                index_path,
            ):
                _assert_private_regular_or_directory(path)
            packet_content = packet_path.read_bytes()
            index_content = index_path.read_bytes()
        except Exception as error:
            raise ResearchTaskReportWritingInputError(
                "E2p packet bundle is missing, linked, shared, or not private"
            ) from error
        packet = _load_canonical_object(packet_content)
        index = _load_canonical_object(index_content)
        self._validate_schema(packet, "research_task_report_writing_packet.schema.json")
        self._validate_schema(
            index,
            "research_task_report_writing_packet_artifact_index.schema.json",
        )
        _validate_packet_identity(packet)
        if (
            packet["task_id"] != task_id
            or packet["report_writing_packet_id"] != report_writing_packet_id
        ):
            raise ResearchTaskReportWritingInputError("E2p packet identity differs from its path")
        try:
            matrix = self._matrices.load(
                task_id=task_id,
                coverage_matrix_id=str(packet["coverage_matrix_id"]),
            )
        except ExecutionCoverageAdjudicationError as error:
            raise ResearchTaskReportWritingInputError(
                "E2p packet source matrix failed historical verification"
            ) from error
        expected = _derive_packet_or_raise(
            self._root,
            matrix=matrix,
            captured_at_utc=str(packet["captured_at_utc"]),
        )
        if packet != expected:
            raise ResearchTaskReportWritingInputError(
                "E2p packet differs from deterministic historical source filtering"
            )
        packet_reference = _artifact_reference(
            artifact_type="research_task_report_writing_packet",
            relative_path=packet_path.relative_to(self._root).as_posix(),
            content=packet_content,
            media_type="application/json",
        )
        expected_index = _artifact_index(packet, packet_reference=packet_reference)
        if index != expected_index:
            raise ResearchTaskReportWritingInputError(
                "E2p packet Artifact Index is not closed or canonical"
            )
        actual_files = sorted(
            path.relative_to(directory).as_posix()
            for path in directory.rglob("*")
            if path.is_file()
        )
        if actual_files != ["artifact_index.json", packet_path.name]:
            raise ResearchTaskReportWritingInputError(
                "E2p packet bundle contains an unexpected file set"
            )
        try:
            for path in [
                self._root / task_id,
                self._root / task_id / "task_completion",
                directory.parent,
                directory,
                *directory.rglob("*"),
            ]:
                _assert_private_regular_or_directory(path)
        except Exception as error:
            raise ResearchTaskReportWritingInputError(
                "E2p packet bundle is linked, shared, or not private"
            ) from error
        index_reference = _artifact_reference(
            artifact_type="research_task_report_writing_packet_artifact_index",
            relative_path=index_path.relative_to(self._root).as_posix(),
            content=index_content,
            media_type="application/json",
        )
        return ResearchTaskReportWritingInputBundle(
            packet=packet,
            packet_artifact=packet_reference,
            artifact_index=index,
            artifact_index_artifact=index_reference,
        )

    def verify_current(
        self,
        *,
        task_id: str,
        report_writing_packet_id: str,
    ) -> ResearchTaskReportWritingInputBundle:
        bundle = self.load(
            task_id=task_id,
            report_writing_packet_id=report_writing_packet_id,
        )
        try:
            self._matrices.verify_current(
                task_id=task_id,
                coverage_matrix_id=str(bundle.packet["coverage_matrix_id"]),
            )
        except (
            ExecutionCoverageAdjudicationError,
            ExecutionCoverageAdjudicationStaleError,
        ) as error:
            raise ResearchTaskReportWritingInputStaleError(
                "E2p packet source matrix is no longer current"
            ) from error
        return bundle

    def _packet_directory(self, task_id: str, packet_id: str) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _PACKET_PATTERN.fullmatch(packet_id)
        ):
            raise ResearchTaskReportWritingInputError("Invalid E2p packet identity")
        candidate = self._root / task_id / "task_completion" / "report_writing_inputs" / packet_id
        try:
            _assert_no_symlink_components(candidate, root=self._root)
        except Exception as error:
            raise ResearchTaskReportWritingInputError(
                "E2p packet path contains a symlink"
            ) from error
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise ResearchTaskReportWritingInputError("E2p packet path escapes runs root")
        return resolved

    def _ensure_private_packet_parents(self, task_id: str) -> None:
        directories = (
            self._root / task_id,
            self._root / task_id / "task_completion",
            self._root / task_id / "task_completion" / "report_writing_inputs",
        )
        for directory in directories:
            try:
                _assert_no_symlink_components(directory, root=self._root)
            except ExecutionCoverageEpochError as error:
                raise ResearchTaskReportWritingInputError(
                    "E2p packet ancestor path contains a symlink"
                ) from error
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(directory, 0o700)
            try:
                _assert_private_regular_or_directory(directory)
            except ExecutionCoverageEpochError as error:
                raise ResearchTaskReportWritingInputError(
                    "E2p packet ancestor directory is linked, shared, or not private"
                ) from error

    def _validate_schema(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise ResearchTaskReportWritingInputError(
                f"E2p source packet failed {schema_name}"
            ) from error


def _build_packet(
    root: Path,
    *,
    matrix: ExecutionCoverageMatrixBundle,
    captured_at_utc: str,
) -> dict[str, Any]:
    coverage = matrix.matrix
    if _parse_utc(captured_at_utc) < _parse_utc(str(coverage["evaluated_at_utc"])):
        raise ResearchTaskReportWritingInputError(
            "E2p input capture time precedes coverage adjudication"
        )
    if coverage["status"] not in {
        "READY_FOR_COMPLETE_REPORT_WRITING",
        "READY_FOR_PARTIAL_REPORT_WRITING",
    }:
        raise ResearchTaskReportWritingInputError(
            "E2p packet cannot be built from a closed writing gate"
        )
    epoch = _read_reference_json(root, coverage["coverage_epoch_artifact"])
    contract = _read_reference_json(root, epoch["delivery_scope"]["contract_artifact"])
    if (
        epoch["coverage_epoch_id"] != coverage["coverage_epoch_id"]
        or contract["delivery_scope_contract_id"] != coverage["delivery_scope_contract_id"]
        or contract["delivery_scope_version"] != coverage["delivery_scope_version"]
    ):
        raise ResearchTaskReportWritingInputError("E2p source identities are inconsistent")

    links_by_id = {str(link["scope_record_link_id"]): link for link in matrix.scope_record_links}
    link_refs_by_id = {
        Path(str(reference["relative_path"])).stem: reference
        for reference in matrix.scope_record_link_artifacts
    }
    expected_link_ids = {
        str(link_id)
        for row in coverage["scope_rows"]
        for binding in row["record_binding_assessments"]
        for link_id in binding["scope_record_link_ids"]
    }
    if set(links_by_id) != expected_link_ids or set(link_refs_by_id) != expected_link_ids:
        raise ResearchTaskReportWritingInputError(
            "E2p source matrix and ScopeRecordLink inventories differ"
        )

    ledger: dict[str, Any] | None = None
    ledger_reference = epoch["claim_ledger_artifact"]
    if ledger_reference is not None:
        ledger = _read_reference_json(root, ledger_reference)
    record_by_id = {
        str(item["record_id"]): item
        for item in (ledger["entries"] if ledger is not None else [])
        if item["status"] == "ACTIVE"
    }

    captured_e2m_source = epoch["e2m_source"]
    e2m_source = (
        captured_e2m_source
        if captured_e2m_source is not None and epoch["e2m_matches_captured_ledger"] is True
        else None
    )
    e2m_source_status = (
        "ABSENT"
        if captured_e2m_source is None
        else "CURRENT_LEDGER_MATCH"
        if e2m_source is not None
        else "STALE_LEDGER"
    )
    e2m_report: dict[str, Any] | None = None
    if e2m_source is not None:
        e2m_report = _read_reference_json(root, e2m_source["report_json_artifact"])
        if (
            e2m_report.get("task_id") != coverage["task_id"]
            or e2m_report.get("source_ledger", {}).get("snapshot_id")
            != epoch["claim_ledger_snapshot_id"]
        ):
            raise ResearchTaskReportWritingInputError(
                "E2p E2m report differs from the captured ClaimLedger"
            )

    scope_contract_by_id = {str(item["scope_item_id"]): item for item in contract["scope_items"]}
    scope_rows_by_id = {str(item["scope_item_id"]): item for item in coverage["scope_rows"]}
    if set(scope_contract_by_id) != set(scope_rows_by_id):
        raise ResearchTaskReportWritingInputError(
            "E2p contract and coverage scope inventories differ"
        )
    scope_ids = sorted(scope_rows_by_id)

    record_scope_ids: dict[str, set[str]] = {}
    record_link_ids: dict[str, set[str]] = {}
    link_ids_by_scope: dict[str, set[str]] = {scope_id: set() for scope_id in scope_ids}
    for link_id, link in links_by_id.items():
        scope_id = str(link["scope_item_id"])
        record_id = str(link["record_id"])
        if scope_id not in scope_rows_by_id:
            raise ResearchTaskReportWritingInputError("E2p link names an unknown scope")
        record = record_by_id.get(record_id)
        if record is None or _sha256_value(record) != link["record_sha256"]:
            raise ResearchTaskReportWritingInputError(
                "E2p ScopeRecordLink differs from its ClaimLedger record"
            )
        record_scope_ids.setdefault(record_id, set()).add(scope_id)
        record_link_ids.setdefault(record_id, set()).add(link_id)
        link_ids_by_scope[scope_id].add(link_id)

    linked_record_ids = set(record_scope_ids)
    content_by_id: dict[str, dict[str, Any]] = {}
    citation_by_id: dict[str, dict[str, Any]] = {}
    if e2m_report is not None:
        combined = e2m_report["combined_research_report"]
        content_by_id = {
            str(item["content_unit_id"]): item
            for item in combined["content_units"]
            if item["claim_record_id"] in linked_record_ids
        }
        citation_by_id = {
            str(item["citation_id"]): item
            for item in combined["citation_index"]
            if item["claim_record_id"] in linked_record_ids
        }
    allowed_content_by_scope: dict[str, set[str]] = {item: set() for item in scope_ids}
    for link in links_by_id.values():
        scope_id = str(link["scope_item_id"])
        index = link["record_content_index"]
        if index is None:
            continue
        for content_id in index["content_unit_ids"]:
            if (
                content_id not in content_by_id
                or content_by_id[str(content_id)]["claim_record_id"] != link["record_id"]
            ):
                raise ResearchTaskReportWritingInputError(
                    "E2p linked content is absent from E2m or belongs to another record"
                )
            allowed_content_by_scope[scope_id].add(str(content_id))

    allowed_citations_by_scope: dict[str, set[str]] = {item: set() for item in scope_ids}
    for citation_id, citation in citation_by_id.items():
        for scope_id in record_scope_ids[str(citation["claim_record_id"])]:
            allowed_citations_by_scope[scope_id].add(citation_id)

    artifact_sources: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}

    def add_artifact(
        artifact: Mapping[str, Any] | None,
        *,
        artifact_role: str,
        allowed_scopes: Sequence[str],
        record_ids: Sequence[str] = (),
    ) -> None:
        if artifact is None:
            return
        reference = _json_object(artifact)
        try:
            _resolve_reference(root, reference)
        except ExecutionCoverageAdjudicationError as error:
            raise ResearchTaskReportWritingInputError(
                "E2p source Artifact failed integrity verification"
            ) from error
        if artifact_role not in {"SCOPE_EVIDENCE", "DELIVERY_PROOF"}:
            raise ResearchTaskReportWritingInputError("Unsupported E2p Artifact role")
        key = _artifact_key(reference)
        row = artifact_sources.setdefault(
            key,
            {
                "artifact": reference,
                "artifact_role": artifact_role,
                "allowed_scope_item_ids": set(),
                "source_claim_record_ids": set(),
            },
        )
        if row["artifact_role"] != artifact_role:
            row["artifact_role"] = "SCOPE_EVIDENCE"
        row["allowed_scope_item_ids"].update(allowed_scopes)
        row["source_claim_record_ids"].update(record_ids)

    for scope_id in scope_ids:
        for work_node in scope_rows_by_id[scope_id]["work_node_evidence"]:
            add_artifact(
                work_node["completion_artifact"],
                artifact_role="SCOPE_EVIDENCE",
                allowed_scopes=(scope_id,),
            )
        for link_id in link_ids_by_scope[scope_id]:
            link = links_by_id[link_id]
            record_id = str(link["record_id"])
            add_artifact(
                link_refs_by_id[link_id],
                artifact_role="SCOPE_EVIDENCE",
                allowed_scopes=(scope_id,),
                record_ids=(record_id,),
            )
            proof = link["producer_proof"]
            add_artifact(
                proof["producer_manifest_artifact"],
                artifact_role="SCOPE_EVIDENCE",
                allowed_scopes=(scope_id,),
                record_ids=(record_id,),
            )
            add_artifact(
                proof["work_node_completion_artifact"],
                artifact_role="SCOPE_EVIDENCE",
                allowed_scopes=(scope_id,),
                record_ids=(record_id,),
            )
            for artifact in record_by_id[record_id].get("source_artifacts", []):
                add_artifact(
                    artifact,
                    artifact_role="SCOPE_EVIDENCE",
                    allowed_scopes=(scope_id,),
                    record_ids=(record_id,),
                )
        for content_id in allowed_content_by_scope[scope_id]:
            unit = content_by_id[content_id]
            record_id = str(unit["claim_record_id"])
            for artifact in unit["source_artifacts"]:
                add_artifact(
                    artifact,
                    artifact_role="SCOPE_EVIDENCE",
                    allowed_scopes=(scope_id,),
                    record_ids=(record_id,),
                )
        for citation_id in allowed_citations_by_scope[scope_id]:
            citation = citation_by_id[citation_id]
            record_id = str(citation["claim_record_id"])
            for artifact in citation["source_artifacts"]:
                add_artifact(
                    artifact,
                    artifact_role="SCOPE_EVIDENCE",
                    allowed_scopes=(scope_id,),
                    record_ids=(record_id,),
                )

    for row in coverage["delivery_rows"]:
        delivery_scopes = [str(item) for item in row["source_scope_item_ids"]]
        for assessment in row["artifact_assessments"]:
            for artifact in assessment["proof_artifacts"]:
                add_artifact(
                    artifact,
                    artifact_role="DELIVERY_PROOF",
                    allowed_scopes=delivery_scopes,
                )
        for assessment in row["validator_assessments"]:
            for artifact in assessment["proof_artifacts"]:
                add_artifact(
                    artifact,
                    artifact_role="DELIVERY_PROOF",
                    allowed_scopes=delivery_scopes,
                )
        for artifact in row["review_outcome_assessment"]["proof_artifacts"]:
            add_artifact(
                artifact,
                artifact_role="DELIVERY_PROOF",
                allowed_scopes=delivery_scopes,
            )

    source_artifact_catalog: list[dict[str, Any]] = []
    artifact_id_by_key: dict[tuple[str, str, str, int, str], str] = {}
    for key in sorted(artifact_sources):
        source_id = _source_artifact_id(artifact_sources[key]["artifact"])
        if source_id in artifact_id_by_key.values():
            raise ResearchTaskReportWritingInputError("E2p source Artifact ID collision")
        artifact_id_by_key[key] = source_id
        source_artifact_catalog.append(
            {
                "source_artifact_id": source_id,
                "artifact_role": artifact_sources[key]["artifact_role"],
                "allowed_scope_item_ids": sorted(artifact_sources[key]["allowed_scope_item_ids"]),
                "source_claim_record_ids": sorted(artifact_sources[key]["source_claim_record_ids"]),
                "artifact": artifact_sources[key]["artifact"],
            }
        )
    source_artifact_catalog.sort(key=lambda item: item["source_artifact_id"])
    artifact_ids_by_scope: dict[str, list[str]] = {item: [] for item in scope_ids}
    for row in source_artifact_catalog:
        for scope_id in row["allowed_scope_item_ids"]:
            artifact_ids_by_scope[scope_id].append(str(row["source_artifact_id"]))

    claim_catalog = [
        {
            "claim_record_id": record_id,
            "claim_record_type": record_by_id[record_id]["claim_record_type"],
            "allowed_scope_item_ids": sorted(record_scope_ids[record_id]),
            "scope_record_link_ids": sorted(record_link_ids[record_id]),
            "allowed_claim_strength": _record_claim_strength(record_by_id[record_id]),
            "record": record_by_id[record_id],
        }
        for record_id in sorted(record_scope_ids)
    ]
    content_catalog = [
        {
            "content_unit_id": content_id,
            "claim_record_id": content_by_id[content_id]["claim_record_id"],
            "allowed_scope_item_ids": sorted(
                record_scope_ids[str(content_by_id[content_id]["claim_record_id"])]
                & {
                    scope_id
                    for scope_id in scope_ids
                    if content_id in allowed_content_by_scope[scope_id]
                }
            ),
            "content_unit": content_by_id[content_id],
        }
        for content_id in sorted(
            {item for values in allowed_content_by_scope.values() for item in values}
        )
    ]
    citation_catalog = [
        {
            "citation_id": citation_id,
            "citation_marker": _citation_marker(position),
            "claim_record_id": citation_by_id[citation_id]["claim_record_id"],
            "allowed_scope_item_ids": sorted(
                scope_id
                for scope_id in scope_ids
                if citation_id in allowed_citations_by_scope[scope_id]
            ),
            "citation": citation_by_id[citation_id],
        }
        for position, citation_id in enumerate(
            sorted({item for values in allowed_citations_by_scope.values() for item in values})
        )
    ]
    scope_catalog = []
    for scope_id in scope_ids:
        scope = scope_contract_by_id[scope_id]
        row = scope_rows_by_id[scope_id]
        allowed_records = sorted(
            record_id for record_id, ids in record_scope_ids.items() if scope_id in ids
        )
        scope_catalog.append(
            {
                "scope_item_id": scope_id,
                "question_node_id": scope["question_node_id"],
                "question": scope["question"],
                "priority": scope["priority"],
                "disposition": scope["disposition"],
                "required_for_completion": row["required_for_completion"],
                "coverage_judgement": row["judgement"],
                "scope_record_link_ids": sorted(link_ids_by_scope[scope_id]),
                "allowed_claim_record_ids": allowed_records,
                "allowed_content_unit_ids": sorted(allowed_content_by_scope[scope_id]),
                "allowed_citation_ids": sorted(allowed_citations_by_scope[scope_id]),
                "allowed_source_artifact_ids": sorted(artifact_ids_by_scope[scope_id]),
                "inclusion_or_exclusion_reason": scope["inclusion_or_exclusion_reason"],
                "required_capability_classes": list(scope["required_capability_classes"]),
                "required_delivery_item_ids": list(scope["required_delivery_item_ids"]),
                "expected_record_bindings": list(scope["expected_record_bindings"]),
                "researcher_confirmation_required": scope["researcher_confirmation_required"],
                "work_node_context": _safe_work_node_context(row),
                "record_binding_context": _safe_record_binding_context(row),
                "coverage_reason_codes": list(row["reason_codes"]),
                "coverage_next_actions": list(row["next_actions"]),
            }
        )

    complete = coverage["status"] == "READY_FOR_COMPLETE_REPORT_WRITING"
    gaps = list(coverage["gaps"])
    required_gaps = _required_coverage_gaps(coverage)
    if complete and required_gaps:
        raise ResearchTaskReportWritingInputError(
            "Complete-ready E2o matrix contains a required coverage gap"
        )
    if complete and (ledger_reference is None or e2m_source is None):
        raise ResearchTaskReportWritingInputError(
            "Complete E2p writing requires ClaimLedger and E2m sources"
        )

    packet = {
        "schema_version": "1.0.0",
        "report_writing_packet_id": _packet_id(matrix),
        "task_id": coverage["task_id"],
        "coverage_matrix_id": coverage["coverage_matrix_id"],
        "coverage_epoch_id": coverage["coverage_epoch_id"],
        "delivery_scope_contract_id": coverage["delivery_scope_contract_id"],
        "delivery_scope_version": coverage["delivery_scope_version"],
        "writing_mode": "COMPLETE_BODY" if complete else "PARTIAL",
        "e2m_source_status": e2m_source_status,
        "source_artifacts": {
            "coverage_matrix_artifact": matrix.matrix_artifact,
            "coverage_matrix_artifact_index": matrix.artifact_index_artifact,
            "coverage_epoch_artifact": coverage["coverage_epoch_artifact"],
            "coverage_epoch_artifact_index": coverage["coverage_epoch_artifact_index"],
            "delivery_scope_contract_artifact": epoch["delivery_scope"]["contract_artifact"],
            "delivery_scope_contract_artifact_index": epoch["delivery_scope"][
                "contract_artifact_index"
            ],
            "delivery_scope_approval_artifact": epoch["delivery_scope"]["approval_artifact"],
            "claim_ledger_artifact": ledger_reference,
            "e2m_manifest_artifact": (
                e2m_source["manifest_artifact"] if e2m_source is not None else None
            ),
            "e2m_report_artifact": (
                e2m_source["report_json_artifact"] if e2m_source is not None else None
            ),
        },
        "scope_source_catalog": scope_catalog,
        "claim_record_catalog": claim_catalog,
        "content_unit_catalog": content_catalog,
        "citation_catalog": citation_catalog,
        "source_artifact_catalog": source_artifact_catalog,
        "delivery_context": [
            _safe_delivery_context(row, artifact_id_by_key=artifact_id_by_key)
            for row in coverage["delivery_rows"]
        ],
        "coverage_gaps": gaps,
        "required_coverage_gaps": required_gaps,
        "writing_mode_reason_codes": _writing_mode_reason_codes(
            coverage,
            complete=complete,
            required_gaps=required_gaps,
        ),
        "writing_policy": _writing_policy(),
        "captured_at_utc": captured_at_utc,
        "permissions": {
            "can_propose_complete_body": complete,
            "can_propose_partial_report": not complete,
            "can_mark_research_task_complete": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    return _json_object(packet)


def _writing_policy() -> dict[str, Any]:
    return {
        "policy_id": "pca.reporting.research_task_report_writing_v1",
        "policy_version": "0.1.0",
        "required_body_sections": list(_BODY_SECTIONS),
        "narrative_unit_roles": list(_NARRATIVE_ROLES),
        "allowed_claim_strengths": list(_CLAIM_STRENGTHS),
        "exact_source_binding_required": True,
        "all_numeric_tokens_require_trace": True,
        "all_citation_markers_require_trace": True,
        "new_synthesis_requires_admitted_inference": True,
        "unlinked_e2m_content_allowed": False,
        "abstract_discussion_conclusion_require_subgates": True,
        "independent_review_required": True,
        "researcher_confirmation_required": True,
        "task_completion_allowed": False,
        "hypothesis_validation_upgrade_allowed": False,
        "causal_conclusion_allowed": False,
        "clinical_utility_claim_allowed": False,
        "clinical_recommendation_allowed": False,
    }


def _derive_packet_or_raise(
    root: Path,
    *,
    matrix: ExecutionCoverageMatrixBundle,
    captured_at_utc: str,
) -> dict[str, Any]:
    try:
        return _build_packet(
            root,
            matrix=matrix,
            captured_at_utc=captured_at_utc,
        )
    except ResearchTaskReportWritingInputError:
        raise
    except (
        ExecutionCoverageEpochError,
        ExecutionCoverageAdjudicationError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ) as error:
        raise ResearchTaskReportWritingInputError(
            "E2p packet source derivation failed closed"
        ) from error


def _safe_work_node_context(scope_row: Mapping[str, Any]) -> list[dict[str, Any]]:
    fields = (
        "work_node_id",
        "question_node_id",
        "capability_class",
        "capability_id",
        "capability_version",
        "runtime_status",
        "source_plan_id",
        "source_plan_version",
        "analysis_id",
        "inherited_completion",
        "judgement",
        "reason_codes",
    )
    return [
        {field: json.loads(json.dumps(node[field])) for field in fields}
        for node in scope_row["work_node_evidence"]
    ]


def _safe_record_binding_context(scope_row: Mapping[str, Any]) -> list[dict[str, Any]]:
    fields = (
        "claim_record_type",
        "producer_type",
        "question_node_id",
        "required_min_count",
        "linked_record_ids",
        "scope_record_link_ids",
        "matched_count",
        "e2m_content_record_ids",
        "judgement",
        "reason_codes",
        "next_actions",
    )
    return [
        {field: json.loads(json.dumps(binding[field])) for field in fields}
        for binding in scope_row["record_binding_assessments"]
    ]


def _safe_delivery_context(
    delivery_row: Mapping[str, Any],
    *,
    artifact_id_by_key: Mapping[tuple[str, str, str, int, str], str],
) -> dict[str, Any]:
    def source_ids(artifacts: Sequence[Mapping[str, Any]]) -> list[str]:
        try:
            return sorted(artifact_id_by_key[_artifact_key(item)] for item in artifacts)
        except KeyError as error:
            raise ResearchTaskReportWritingInputError(
                "E2p delivery proof is absent from the scope Artifact catalog"
            ) from error

    return {
        "delivery_item_id": delivery_row["delivery_item_id"],
        "delivery_key": delivery_row["delivery_key"],
        "delivery_type": delivery_row["delivery_type"],
        "required_for_completion": delivery_row["required_for_completion"],
        "source_scope_item_ids": list(delivery_row["source_scope_item_ids"]),
        "artifact_assessments": [
            {
                "artifact_type": item["artifact_type"],
                "status": item["status"],
                "source_artifact_ids": source_ids(item["proof_artifacts"]),
                "reason_code": item["reason_code"],
            }
            for item in delivery_row["artifact_assessments"]
        ],
        "validator_assessments": [
            {
                "validator_id": item["validator_id"],
                "status": item["status"],
                "source_artifact_ids": source_ids(item["proof_artifacts"]),
                "reason_code": item["reason_code"],
            }
            for item in delivery_row["validator_assessments"]
        ],
        "review_outcome_assessment": {
            "required_outcome": delivery_row["review_outcome_assessment"]["required_outcome"],
            "status": delivery_row["review_outcome_assessment"]["status"],
            "source_artifact_ids": source_ids(
                delivery_row["review_outcome_assessment"]["proof_artifacts"]
            ),
            "reason_code": delivery_row["review_outcome_assessment"]["reason_code"],
        },
        "criterion_assessments": json.loads(json.dumps(delivery_row["criterion_assessments"])),
        "human_acceptance_required": delivery_row["human_acceptance_required"],
        "judgement": delivery_row["judgement"],
        "reason_codes": list(delivery_row["reason_codes"]),
        "next_actions": list(delivery_row["next_actions"]),
    }


def _required_coverage_gaps(coverage: Mapping[str, Any]) -> list[str]:
    return sorted(
        {
            f"scope:{row['scope_item_id']}:{reason}"
            for row in coverage["scope_rows"]
            if row["required_for_completion"] and row["judgement"] != "SATISFIED"
            for reason in row["reason_codes"]
        }
        | {
            f"delivery:{row['delivery_item_id']}:{reason}"
            for row in coverage["delivery_rows"]
            if row["required_for_completion"] and row["judgement"] != "SATISFIED"
            for reason in row["reason_codes"]
        }
    )


def _writing_mode_reason_codes(
    coverage: Mapping[str, Any],
    *,
    complete: bool,
    required_gaps: Sequence[str],
) -> list[str]:
    if complete:
        return ["ALL_REQUIRED_SCOPE_AND_DELIVERY_SATISFIED"]
    reasons: list[str] = []
    if required_gaps:
        reasons.append("REQUIRED_SCOPE_OR_DELIVERY_NOT_SATISFIED")
    if not any(row["required_for_completion"] for row in coverage["scope_rows"]):
        reasons.append("NO_REQUIRED_SCOPE_ITEMS")
    if not any(row["required_for_completion"] for row in coverage["delivery_rows"]):
        reasons.append("NO_REQUIRED_DELIVERY_ITEMS")
    if not reasons:
        raise ResearchTaskReportWritingInputError(
            "Partial-ready E2o matrix lacks a deterministic writing-mode reason"
        )
    return reasons


def _artifact_key(artifact: Mapping[str, Any]) -> tuple[str, str, str, int, str]:
    return (
        str(artifact["artifact_type"]),
        str(artifact["relative_path"]),
        str(artifact["sha256"]),
        int(artifact["byte_size"]),
        str(artifact["media_type"]),
    )


def _record_claim_strength(record: Mapping[str, Any]) -> str:
    record_type = str(record["claim_record_type"])
    if record_type == "SOURCE_EVIDENCE":
        return "EVIDENCE_CERTAINTY_BOUND"
    if record_type == "UNANSWERED":
        return "UNANSWERED_ONLY"
    if record_type in {"ANALYSIS_RESULT", "INFERENCE"}:
        return "ASSOCIATION_ONLY"
    if record_type == "HYPOTHESIS":
        return "UNTESTED_HYPOTHESIS"
    raise ResearchTaskReportWritingInputError("Unsupported E2p ClaimLedger record type")


def _packet_id(matrix: ExecutionCoverageMatrixBundle) -> str:
    digest = hashlib.sha256(
        _canonical_json_bytes(
            {
                "task_id": matrix.matrix["task_id"],
                "coverage_matrix_id": matrix.matrix["coverage_matrix_id"],
                "coverage_matrix_sha256": matrix.matrix_artifact["sha256"],
                "coverage_matrix_index_sha256": matrix.artifact_index_artifact["sha256"],
                "writing_policy": _writing_policy(),
            }
        )
    ).hexdigest()[:16]
    return f"report_writing_packet_{digest}"


def _source_artifact_id(artifact: Mapping[str, Any]) -> str:
    digest = hashlib.sha256(_canonical_json_bytes(artifact)).hexdigest()[:16]
    return f"source_artifact_{digest}"


def _citation_marker(position: int) -> str:
    value = position + 1
    letters = ""
    while value:
        value, remainder = divmod(value - 1, 26)
        letters = chr(65 + remainder) + letters
    return f"[@{letters}]"


def _packet_identity_payload(packet: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "task_id": packet["task_id"],
        "coverage_matrix_id": packet["coverage_matrix_id"],
        "coverage_matrix_sha256": packet["source_artifacts"]["coverage_matrix_artifact"]["sha256"],
        "coverage_matrix_index_sha256": packet["source_artifacts"][
            "coverage_matrix_artifact_index"
        ]["sha256"],
        "writing_policy": packet["writing_policy"],
    }


def _validate_packet_identity(packet: Mapping[str, Any]) -> None:
    packet_id = str(packet.get("report_writing_packet_id", ""))
    expected = (
        "report_writing_packet_"
        + hashlib.sha256(_canonical_json_bytes(_packet_identity_payload(packet))).hexdigest()[:16]
    )
    if not _PACKET_PATTERN.fullmatch(packet_id) or packet_id != expected:
        raise ResearchTaskReportWritingInputError(
            "E2p packet content does not match its immutable identity"
        )
    scope_ids = [str(item["scope_item_id"]) for item in packet["scope_source_catalog"]]
    if scope_ids != sorted(set(scope_ids)):
        raise ResearchTaskReportWritingInputError("E2p scope catalog is not canonical")
    for key, id_field in (
        ("claim_record_catalog", "claim_record_id"),
        ("content_unit_catalog", "content_unit_id"),
        ("citation_catalog", "citation_id"),
        ("source_artifact_catalog", "source_artifact_id"),
    ):
        identifiers = [str(item[id_field]) for item in packet[key]]
        if identifiers != sorted(set(identifiers)):
            raise ResearchTaskReportWritingInputError(f"E2p {key} is not canonical")
    markers = [str(item["citation_marker"]) for item in packet["citation_catalog"]]
    if markers != [_citation_marker(index) for index in range(len(markers))]:
        raise ResearchTaskReportWritingInputError("E2p citation markers are not canonical")


def _artifact_index(
    packet: Mapping[str, Any],
    *,
    packet_reference: Mapping[str, Any],
) -> dict[str, Any]:
    artifacts = [item for item in packet["source_artifacts"].values() if item is not None]
    artifacts.extend(item["artifact"] for item in packet["source_artifact_catalog"])
    artifacts.append(dict(packet_reference))
    unique: dict[tuple[str, str, str, int, str], dict[str, Any]] = {}
    for artifact in artifacts:
        key = (
            str(artifact["artifact_type"]),
            str(artifact["relative_path"]),
            str(artifact["sha256"]),
            int(artifact["byte_size"]),
            str(artifact["media_type"]),
        )
        unique[key] = dict(artifact)
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": f"index_{packet['report_writing_packet_id']}",
        "task_id": packet["task_id"],
        "report_writing_packet_id": packet["report_writing_packet_id"],
        "coverage_matrix_id": packet["coverage_matrix_id"],
        "created_at_utc": packet["captured_at_utc"],
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": sorted(_SENSITIVE_FIELD_NAMES),
        },
        "files": [unique[key] for key in sorted(unique)],
    }


def _without_capture_time(packet: Mapping[str, Any]) -> dict[str, Any]:
    try:
        payload = _json_object(packet)
    except ExecutionCoverageEpochError as error:
        raise ResearchTaskReportWritingInputError(
            "E2p packet identity is not strict JSON"
        ) from error
    payload.pop("captured_at_utc", None)
    return payload


def _load_canonical_object(content: bytes) -> dict[str, Any]:
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResearchTaskReportWritingInputError(
            "E2p packet bundle contains invalid JSON"
        ) from error
    if not isinstance(payload, dict) or content != _canonical_json_bytes(payload):
        raise ResearchTaskReportWritingInputError("E2p packet bundle is not canonical JSON")
    try:
        _reject_credentials(content)
    except ExecutionCoverageEpochError as error:
        raise ResearchTaskReportWritingInputError(
            "E2p packet bundle failed credential scanning"
        ) from error
    return payload


def _utc_timestamp(now: Callable[[], datetime]) -> str:
    value = now()
    if value.tzinfo is None or value.utcoffset() is None:
        raise ResearchTaskReportWritingInputError("E2p clock must be timezone-aware")
    return value.astimezone(UTC).isoformat()


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ResearchTaskReportWritingInputError("E2p timestamp is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ResearchTaskReportWritingInputError("E2p timestamp must use UTC offset")
    return parsed
