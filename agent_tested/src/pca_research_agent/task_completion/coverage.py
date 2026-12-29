"""Immutable source epochs for E2o execution-coverage adjudication."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
from pca_research_agent.evidence.claim_ledger import (
    ClaimLedgerError,
    ClaimLedgerStore,
)
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.planning.models import (
    ResearchPlanGraph,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.runtime import (
    LockedPlanHistory,
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeEvent,
)
from pca_research_agent.planning.scope_binding import (
    ApprovedDeliveryScope,
    PlanScopeBindingError,
    load_approved_delivery_scope,
    validate_plan_delivery_scope_identity,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.reporting.integrated_research_report_assembly import (
    IntegratedResearchReportAssemblyError,
    IntegratedResearchReportAssemblyStore,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import reject_sensitive_json_fields, write_private
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_EPOCH_PATTERN = re.compile(r"^coverage_epoch_[0-9a-f]{16}$")
_E2M_WORKFLOW_PATTERN = re.compile(r"^integrated_research_report_assembly_[0-9a-f]{16}$")
_E2M_ASSEMBLY_PATTERN = re.compile(r"^integrated_research_report_result_[0-9a-f]{16}$")
_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "email",
        "ncbi_api_key",
        "ncbi_email",
        "secret",
        "token",
    }
)


class ExecutionCoverageEpochError(RuntimeError):
    """Raised when an E2o source epoch cannot be captured or trusted."""


class ExecutionCoverageEpochStaleError(ExecutionCoverageEpochError):
    """Raised when an immutable epoch no longer equals the current task state."""


class ExecutionCoverageEpochRecoveryRequiredError(ExecutionCoverageEpochError):
    """Raised when a published epoch directory is incomplete or corrupt."""


@dataclass(frozen=True, slots=True)
class ExecutionCoverageEpochBundle:
    epoch: dict[str, Any]
    epoch_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]

    @property
    def coverage_epoch_id(self) -> str:
        return str(self.epoch["coverage_epoch_id"])


class ExecutionCoverageEpochStore:
    """Persist and deeply verify closed E2o epoch bundles."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        self._capability_registry = capability_registry
        self._workflow_registry = workflow_registry

    @property
    def root(self) -> Path:
        return self._root

    def persist(
        self,
        *,
        epoch: Mapping[str, Any],
        event_log_snapshots: Mapping[str, bytes],
    ) -> ExecutionCoverageEpochBundle:
        payload = _json_object(epoch)
        self._validate_persist_input(
            payload,
            event_log_snapshots=event_log_snapshots,
        )
        task_id = str(payload.get("task_id", ""))
        if not _TASK_PATTERN.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
            raise ExecutionCoverageEpochError("Invalid coverage epoch task identity")
        try:
            with ClaimLedgerStore(self._root).locked_chain(task_id=task_id):
                return self._persist_locked(
                    epoch=payload,
                    event_log_snapshots=event_log_snapshots,
                )
        except (ClaimLedgerError, EvidenceArtifactIntegrityError) as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch ClaimLedger lock failed before persistence"
            ) from error

    def _persist_locked(
        self,
        *,
        epoch: dict[str, Any],
        event_log_snapshots: Mapping[str, bytes],
    ) -> ExecutionCoverageEpochBundle:
        payload = epoch
        task_id = str(payload["task_id"])
        epoch_id = str(payload["coverage_epoch_id"])
        self._verify_current_payload(
            payload,
            event_log_snapshots=event_log_snapshots,
        )
        epoch_content = _canonical_json_bytes(payload)
        final_directory = self._epoch_directory(task_id, epoch_id)
        epoch_path = final_directory / "research_task_execution_coverage_epoch.json"
        epoch_reference = _artifact_reference(
            artifact_type="research_task_execution_coverage_epoch",
            relative_path=epoch_path.relative_to(self._root).as_posix(),
            content=epoch_content,
            media_type="application/json",
        )
        snapshot_references = [
            dict(row["event_log_snapshot_artifact"]) for row in payload["plan_lineage"]
        ]
        index = _artifact_index(payload, snapshot_references, epoch_reference)
        self._validate_schema(
            index,
            "research_task_execution_coverage_epoch_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        if final_directory.exists():
            existing = self._load_existing_or_recovery_required(
                task_id=task_id,
                epoch_id=epoch_id,
            )
            if existing.epoch != payload:
                raise ExecutionCoverageEpochError(
                    "Existing coverage epoch differs from immutable content"
                )
            return existing

        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(final_directory.parent, 0o700)
        staging = Path(tempfile.mkdtemp(prefix=f".{epoch_id}.", dir=final_directory.parent))
        os.chmod(staging, 0o700)
        try:
            for row in payload["plan_lineage"]:
                reference = row["event_log_snapshot_artifact"]
                relative = Path(str(reference["relative_path"]))
                destination = staging / relative.relative_to(
                    final_directory.relative_to(self._root)
                )
                _write_private_bytes(
                    destination,
                    event_log_snapshots[str(row["plan_id"])],
                )
            _write_private_bytes(staging / epoch_path.name, epoch_content)
            _write_private_bytes(staging / "artifact_index.json", index_content)
            _fsync_tree_directories(staging)
            os.rename(staging, final_directory)
            _fsync_directory(final_directory.parent)
        except OSError as error:
            if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                existing = self._load_existing_or_recovery_required(
                    task_id=task_id,
                    epoch_id=epoch_id,
                )
                if existing.epoch != payload:
                    raise ExecutionCoverageEpochError(
                        "Concurrent coverage epoch differs from immutable content"
                    ) from error
                return existing
            raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return self.load(task_id=task_id, coverage_epoch_id=epoch_id)

    def _validate_persist_input(
        self,
        payload: Mapping[str, Any],
        *,
        event_log_snapshots: Mapping[str, bytes],
    ) -> None:
        self._validate_schema(
            payload,
            "research_task_execution_coverage_epoch.schema.json",
        )
        _validate_epoch_identity(payload)
        _reject_credentials(_canonical_json_bytes(payload))
        task_id = str(payload["task_id"])
        epoch_id = str(payload["coverage_epoch_id"])
        expected_plan_ids = [str(item["plan_id"]) for item in payload["plan_lineage"]]
        if set(event_log_snapshots) != set(expected_plan_ids):
            raise ExecutionCoverageEpochError(
                "Coverage epoch event snapshots do not cover the exact plan lineage"
            )
        for row in payload["plan_lineage"]:
            plan_id = str(row["plan_id"])
            content = event_log_snapshots[plan_id]
            expected = _event_snapshot_reference(
                task_id=task_id,
                epoch_id=epoch_id,
                lineage_position=int(row["lineage_position"]),
                plan_id=plan_id,
                content=content,
            )
            if row["event_log_snapshot_artifact"] != expected:
                raise ExecutionCoverageEpochError(
                    "Coverage epoch event snapshot reference differs from content"
                )

    def _load_existing_or_recovery_required(
        self,
        *,
        task_id: str,
        epoch_id: str,
    ) -> ExecutionCoverageEpochBundle:
        directory = self._epoch_directory(task_id, epoch_id)
        epoch_path = directory / "research_task_execution_coverage_epoch.json"
        index_path = directory / "artifact_index.json"
        missing = [
            path for path in (epoch_path, index_path) if not path.exists() and not path.is_symlink()
        ]
        if missing:
            raise ExecutionCoverageEpochRecoveryRequiredError(
                "Existing coverage epoch is missing a required published file; "
                "quarantine the exact epoch directory before retry"
            )
        epoch, _ = _read_canonical_private_json(epoch_path)
        self._validate_schema(
            epoch,
            "research_task_execution_coverage_epoch.schema.json",
        )
        _validate_epoch_identity(epoch)
        bundle_relative = directory.relative_to(self._root)
        for row in epoch["plan_lineage"]:
            relative = _bundle_snapshot_relative_path(
                row["event_log_snapshot_artifact"],
                bundle_relative=bundle_relative,
            )
            path = directory / relative
            if not path.exists() and not path.is_symlink():
                raise ExecutionCoverageEpochRecoveryRequiredError(
                    "Existing coverage epoch is missing an event snapshot; "
                    "quarantine the exact epoch directory before retry"
                )
        return self.load(task_id=task_id, coverage_epoch_id=epoch_id)

    def load(
        self,
        *,
        task_id: str,
        coverage_epoch_id: str,
    ) -> ExecutionCoverageEpochBundle:
        final_directory = self._epoch_directory(task_id, coverage_epoch_id)
        epoch_path = final_directory / "research_task_execution_coverage_epoch.json"
        index_path = final_directory / "artifact_index.json"
        epoch, epoch_content = _read_canonical_private_json(epoch_path)
        index, index_content = _read_canonical_private_json(index_path)
        self._validate_schema(
            epoch,
            "research_task_execution_coverage_epoch.schema.json",
        )
        self._validate_schema(
            index,
            "research_task_execution_coverage_epoch_artifact_index.schema.json",
        )
        _validate_epoch_identity(epoch)
        if epoch.get("task_id") != task_id or epoch.get("coverage_epoch_id") != coverage_epoch_id:
            raise ExecutionCoverageEpochError("Coverage epoch identity differs from its path")
        epoch_reference = _artifact_reference(
            artifact_type="research_task_execution_coverage_epoch",
            relative_path=epoch_path.relative_to(self._root).as_posix(),
            content=epoch_content,
            media_type="application/json",
        )
        expected_snapshots = [
            dict(row["event_log_snapshot_artifact"]) for row in epoch["plan_lineage"]
        ]
        expected_index = _artifact_index(epoch, expected_snapshots, epoch_reference)
        if index != expected_index:
            raise ExecutionCoverageEpochError(
                "Coverage epoch Artifact Index is not closed or canonical"
            )
        actual_files = sorted(
            path.relative_to(final_directory).as_posix()
            for path in final_directory.rglob("*")
            if path.is_file()
        )
        expected_files = sorted(
            [
                "artifact_index.json",
                epoch_path.name,
                *[
                    _bundle_snapshot_relative_path(
                        item,
                        bundle_relative=final_directory.relative_to(self._root),
                    )
                    for item in expected_snapshots
                ],
            ]
        )
        if actual_files != expected_files:
            raise ExecutionCoverageEpochError(
                "Coverage epoch bundle contains an unexpected file set"
            )
        for path in [final_directory, *final_directory.rglob("*")]:
            _assert_private_regular_or_directory(path)
        self._verify_historical_sources(epoch)
        index_reference = _artifact_reference(
            artifact_type="research_task_execution_coverage_epoch_artifact_index",
            relative_path=index_path.relative_to(self._root).as_posix(),
            content=index_content,
            media_type="application/json",
        )
        return ExecutionCoverageEpochBundle(
            epoch=epoch,
            epoch_artifact=epoch_reference,
            artifact_index=index,
            artifact_index_artifact=index_reference,
        )

    def verify_current(
        self,
        *,
        task_id: str,
        coverage_epoch_id: str,
    ) -> ExecutionCoverageEpochBundle:
        bundle = self.load(task_id=task_id, coverage_epoch_id=coverage_epoch_id)
        epoch = bundle.epoch
        approved = _load_approved(
            self._root,
            task_id=task_id,
            contract_id=str(epoch["delivery_scope_contract_id"]),
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            read_only_verification=True,
        )
        plan_store = ResearchPlanStore(self._root)
        execution = PlanExecutionStore(
            self._root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        try:
            with plan_store.lineage_read_lock(task_id=task_id):
                lineage = _resolve_plan_lineage(
                    plans=plan_store.plans(task_id=task_id),
                    approved=approved,
                )
                plan_ids = tuple(plan.plan_id for plan in lineage)
                if plan_ids != tuple(str(item["plan_id"]) for item in epoch["plan_lineage"]):
                    raise ExecutionCoverageEpochStaleError(
                        "Coverage epoch plan head or lineage changed"
                    )
                with execution.read_locked_lineage_histories(
                    task_id=task_id,
                    plan_ids=plan_ids,
                ) as histories:
                    for history, captured in zip(
                        histories,
                        epoch["plan_lineage"],
                        strict=True,
                    ):
                        current_content = _event_log_content(
                            self._root,
                            history,
                        )
                        if (
                            len(history.events) != captured["event_count"]
                            or history.state.last_event_id != captured["last_event_id"]
                            or hashlib.sha256(current_content).hexdigest()
                            != captured["source_event_log_sha256"]
                            or len(current_content) != captured["source_event_log_byte_size"]
                        ):
                            raise ExecutionCoverageEpochStaleError(
                                "Coverage epoch plan event history changed"
                            )
        except (ResearchPlanStoreError, PlanExecutionError) as error:
            raise ExecutionCoverageEpochStaleError(
                "Coverage epoch plan lineage can no longer be verified"
            ) from error
        try:
            latest = ClaimLedgerStore(self._root).latest(task_id=task_id)
        except (ClaimLedgerError, EvidenceArtifactIntegrityError) as error:
            raise ExecutionCoverageEpochStaleError(
                "Coverage epoch current ClaimLedger can no longer be verified"
            ) from error
        latest_reference = latest[1] if latest is not None else None
        if _reference_or_none(latest_reference) != epoch["claim_ledger_artifact"]:
            raise ExecutionCoverageEpochStaleError("Coverage epoch ClaimLedger snapshot changed")
        if epoch["e2m_source"] is not None:
            source = _load_e2m_source(
                self._root,
                task_id=task_id,
                workflow_id=str(epoch["e2m_source"]["workflow_id"]),
                assembly_id=str(epoch["e2m_source"]["assembly_id"]),
            )
            if source != epoch["e2m_source"]:
                raise ExecutionCoverageEpochStaleError("Coverage epoch E2m source changed")
        return bundle

    def current_for_contract(
        self,
        *,
        task_id: str,
        delivery_scope_contract_id: str,
    ) -> tuple[ExecutionCoverageEpochBundle, ...]:
        """Return all point-in-time current epochs for one exact contract."""

        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not re.fullmatch(
                r"delivery_scope_contract_[0-9a-f]{16}",
                delivery_scope_contract_id,
            )
        ):
            raise ExecutionCoverageEpochError("Invalid current coverage-epoch lookup identity")
        epochs_root = self._epoch_directory(
            task_id,
            "coverage_epoch_0000000000000000",
        ).parent
        if not epochs_root.exists():
            return ()
        try:
            _assert_no_symlink_components(epochs_root, root=self._root)
            _assert_private_regular_or_directory(epochs_root)
            entries = tuple(epochs_root.iterdir())
        except Exception as error:
            raise ExecutionCoverageEpochError(
                "Cannot enumerate current coverage-epoch inventory"
            ) from error
        if any(
            not entry.is_dir() or entry.is_symlink() or not _EPOCH_PATTERN.fullmatch(entry.name)
            for entry in entries
        ):
            raise ExecutionCoverageEpochError(
                "Coverage-epoch inventory contains an unexpected entry"
            )

        current: list[ExecutionCoverageEpochBundle] = []
        for entry in sorted(entries, key=lambda path: path.name):
            bundle = self.load(
                task_id=task_id,
                coverage_epoch_id=entry.name,
            )
            if bundle.epoch["delivery_scope_contract_id"] != delivery_scope_contract_id:
                continue
            try:
                verified = self.verify_current(
                    task_id=task_id,
                    coverage_epoch_id=entry.name,
                )
            except ExecutionCoverageEpochStaleError:
                continue
            current.append(verified)
        return tuple(current)

    def _verify_current_payload(
        self,
        epoch: Mapping[str, Any],
        *,
        event_log_snapshots: Mapping[str, bytes],
    ) -> None:
        task_id = str(epoch["task_id"])
        approved = _load_approved(
            self._root,
            task_id=task_id,
            contract_id=str(epoch["delivery_scope_contract_id"]),
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        if _approved_identity(approved) != epoch["delivery_scope"]:
            raise ExecutionCoverageEpochError(
                "Coverage epoch delivery-scope source differs before persistence"
            )
        contract = approved.bundle.contract
        if (
            epoch["delivery_scope_version"] != contract["delivery_scope_version"]
            or epoch["plan_series_id"] != contract["plan_series_id"]
            or epoch["root_plan_id"] != contract["root_plan_id"]
        ):
            raise ExecutionCoverageEpochError(
                "Coverage epoch contract lineage differs before persistence"
            )
        plan_store = ResearchPlanStore(self._root)
        execution = PlanExecutionStore(
            self._root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        try:
            with plan_store.lineage_lock(task_id=task_id):
                lineage = _resolve_plan_lineage(
                    plans=plan_store.plans(task_id=task_id),
                    approved=approved,
                )
                plan_ids = tuple(plan.plan_id for plan in lineage)
                if plan_ids != tuple(str(item["plan_id"]) for item in epoch["plan_lineage"]):
                    raise ExecutionCoverageEpochError(
                        "Coverage epoch plan head changed before persistence"
                    )
                with execution.locked_lineage_histories(
                    task_id=task_id,
                    plan_ids=plan_ids,
                ) as histories:
                    expected_alignment = _head_scope_alignment(
                        self._root,
                        approved=approved,
                        head=lineage[-1],
                        head_history=histories[-1],
                        capability_registry=self._capability_registry,
                        workflow_registry=self._workflow_registry,
                    )
                    if expected_alignment != epoch["head_delivery_scope_alignment"]:
                        raise ExecutionCoverageEpochError(
                            "Coverage epoch head contract alignment changed"
                        )
                    for history, captured in zip(
                        histories,
                        epoch["plan_lineage"],
                        strict=True,
                    ):
                        plan_id = history.plan.plan_id
                        current_content = _event_log_content(self._root, history)
                        if current_content != event_log_snapshots[plan_id]:
                            raise ExecutionCoverageEpochError(
                                "Coverage epoch event history changed before persistence"
                            )
                        if (
                            _history_summary(
                                history.plan,
                                history.state,
                                history.events,
                            )
                            != _history_summary_from_row(captured)
                            or _plan_artifact(self._root, history.plan) != captured["plan_artifact"]
                        ):
                            raise ExecutionCoverageEpochError(
                                "Coverage epoch plan history differs before persistence"
                            )
        except (ResearchPlanStoreError, PlanExecutionError) as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch plan source failed before persistence"
            ) from error
        try:
            latest = ClaimLedgerStore(self._root).latest(task_id=task_id)
        except (ClaimLedgerError, EvidenceArtifactIntegrityError) as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch ClaimLedger failed before persistence"
            ) from error
        latest_snapshot = latest[0] if latest is not None else None
        latest_reference = latest[1] if latest is not None else None
        if (
            _reference_or_none(latest_reference) != epoch["claim_ledger_artifact"]
            or (latest_snapshot["snapshot_id"] if latest_snapshot is not None else None)
            != epoch["claim_ledger_snapshot_id"]
            or (int(latest_snapshot["version"]) if latest_snapshot is not None else None)
            != epoch["claim_ledger_version"]
            or (latest_snapshot["created_at_utc"] if latest_snapshot is not None else None)
            != epoch["claim_ledger_created_at_utc"]
        ):
            raise ExecutionCoverageEpochError(
                "Coverage epoch ClaimLedger changed before persistence"
            )
        if epoch["e2m_source"] is not None:
            current_e2m = _load_e2m_source(
                self._root,
                task_id=task_id,
                workflow_id=str(epoch["e2m_source"]["workflow_id"]),
                assembly_id=str(epoch["e2m_source"]["assembly_id"]),
            )
            if (
                current_e2m != epoch["e2m_source"]
                or _e2m_matches_ledger(current_e2m, latest_reference)
                is not epoch["e2m_matches_captured_ledger"]
            ):
                raise ExecutionCoverageEpochError(
                    "Coverage epoch E2m source changed before persistence"
                )

    def _verify_historical_sources(self, epoch: Mapping[str, Any]) -> None:
        task_id = str(epoch["task_id"])
        approved = _load_approved(
            self._root,
            task_id=task_id,
            contract_id=str(epoch["delivery_scope_contract_id"]),
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            read_only_verification=True,
        )
        if _approved_identity(approved) != epoch["delivery_scope"]:
            raise ExecutionCoverageEpochError("Coverage epoch delivery-scope source changed")
        contract = approved.bundle.contract
        if (
            epoch["delivery_scope_version"] != contract["delivery_scope_version"]
            or epoch["plan_series_id"] != contract["plan_series_id"]
            or epoch["root_plan_id"] != contract["root_plan_id"]
        ):
            raise ExecutionCoverageEpochError("Coverage epoch contract lineage changed")
        plan_store = ResearchPlanStore(self._root)
        execution = PlanExecutionStore(
            self._root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        recorded_plan_ids = tuple(str(row["plan_id"]) for row in epoch["plan_lineage"])
        histories: list[LockedPlanHistory] = []
        try:
            with plan_store.lineage_read_lock(task_id=task_id):
                current_lineage = _resolve_plan_lineage(
                    plans=plan_store.plans(task_id=task_id),
                    approved=approved,
                )
                current_plan_ids = tuple(plan.plan_id for plan in current_lineage)
                if current_plan_ids[: len(recorded_plan_ids)] != recorded_plan_ids:
                    raise ExecutionCoverageEpochError(
                        "Coverage epoch is not a fork-free prefix of the plan lineage"
                    )
                for row in epoch["plan_lineage"]:
                    plan = plan_store.load(
                        task_id=task_id,
                        plan_id=str(row["plan_id"]),
                    )
                    if (
                        plan.task_id != task_id
                        or plan.plan_version != row["plan_version"]
                        or plan.parent_plan_id != row["parent_plan_id"]
                        or plan.parent_plan_version != row["parent_plan_version"]
                        or plan.schema_version != row["schema_version"]
                        or plan.plan_series_id not in {None, str(epoch["plan_series_id"])}
                    ):
                        raise ExecutionCoverageEpochError(
                            "Coverage epoch lineage row differs from its Plan Artifact"
                        )
                    if _plan_artifact(self._root, plan) != row["plan_artifact"]:
                        raise ExecutionCoverageEpochError("Coverage epoch plan Artifact changed")
                    snapshot_reference = row["event_log_snapshot_artifact"]
                    snapshot_path = self._resolve_artifact(snapshot_reference)
                    snapshot_content = snapshot_path.read_bytes()
                    expected_snapshot = _event_snapshot_reference(
                        task_id=task_id,
                        epoch_id=str(epoch["coverage_epoch_id"]),
                        lineage_position=int(row["lineage_position"]),
                        plan_id=plan.plan_id,
                        content=snapshot_content,
                    )
                    if snapshot_reference != expected_snapshot or not _reference_matches(
                        snapshot_reference, snapshot_path
                    ):
                        raise ExecutionCoverageEpochError(
                            "Coverage epoch event snapshot integrity failed"
                        )
                    events = _parse_event_snapshot(snapshot_content)
                    if (
                        len(events) != row["event_count"]
                        or (events[-1].event_id if events else None) != row["last_event_id"]
                        or any(event.plan_id != plan.plan_id for event in events)
                    ):
                        raise ExecutionCoverageEpochError(
                            "Coverage epoch event snapshot identity is invalid"
                        )
                    state = execution.derive_state(
                        plan,
                        events,
                        _read_only_verification=True,
                    )
                    expected_event_path = state.event_log_relative_path
                    if row["source_event_log_relative_path"] != expected_event_path:
                        raise ExecutionCoverageEpochError(
                            "Coverage epoch source event-log path differs from its plan"
                        )
                    current_path = self._root / expected_event_path
                    current_content = current_path.read_bytes() if current_path.is_file() else b""
                    if not current_content.startswith(snapshot_content):
                        raise ExecutionCoverageEpochError(
                            "Coverage epoch source event history was rewritten"
                        )
                    if _history_summary(plan, state, events) != _history_summary_from_row(row):
                        raise ExecutionCoverageEpochError(
                            "Coverage epoch runtime summary was not recalculated"
                        )
                    histories.append(
                        LockedPlanHistory(
                            plan=plan,
                            state=state,
                            events=events,
                        )
                    )
                expected_alignment = _head_scope_alignment(
                    self._root,
                    approved=approved,
                    head=histories[-1].plan,
                    head_history=histories[-1],
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                    _read_only_verification=True,
                )
                if expected_alignment != epoch["head_delivery_scope_alignment"]:
                    raise ExecutionCoverageEpochError(
                        "Coverage epoch head contract alignment was forged"
                    )
        except (ResearchPlanStoreError, PlanExecutionError) as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch historical plan sources failed verification"
            ) from error
        ledger_raw = epoch["claim_ledger_artifact"]
        if ledger_raw is not None:
            reference = _evidence_reference(ledger_raw)
            try:
                snapshot = ClaimLedgerStore(self._root).load_reference(reference)
            except (ClaimLedgerError, EvidenceArtifactIntegrityError) as error:
                raise ExecutionCoverageEpochError(
                    "Coverage epoch ClaimLedger source failed verification"
                ) from error
            if (
                snapshot["snapshot_id"] != epoch["claim_ledger_snapshot_id"]
                or snapshot["version"] != epoch["claim_ledger_version"]
                or snapshot["created_at_utc"] != epoch["claim_ledger_created_at_utc"]
            ):
                raise ExecutionCoverageEpochError("Coverage epoch ClaimLedger identity changed")
        if epoch["e2m_source"] is not None:
            source = _load_e2m_source(
                self._root,
                task_id=task_id,
                workflow_id=str(epoch["e2m_source"]["workflow_id"]),
                assembly_id=str(epoch["e2m_source"]["assembly_id"]),
            )
            if source != epoch["e2m_source"]:
                raise ExecutionCoverageEpochError(
                    "Coverage epoch E2m source differs from its terminal"
                )

    def _resolve_artifact(self, reference: Mapping[str, Any]) -> Path:
        candidate = Path(str(reference["relative_path"]))
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ExecutionCoverageEpochError("Coverage epoch Artifact path is unsafe")
        path = (self._root / candidate).resolve()
        if not path.is_relative_to(self._root) or not path.is_file():
            raise ExecutionCoverageEpochError(
                "Coverage epoch Artifact is outside the run root or missing"
            )
        return path

    def _epoch_directory(self, task_id: str, epoch_id: str) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _EPOCH_PATTERN.fullmatch(epoch_id)
        ):
            raise ExecutionCoverageEpochError("Invalid coverage epoch identity")
        candidate = self._root / task_id / "task_completion" / "coverage_epochs" / epoch_id
        _assert_no_symlink_components(candidate, root=self._root)
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise ExecutionCoverageEpochError("Coverage epoch path escapes the run root")
        return resolved

    def _validate_schema(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise ExecutionCoverageEpochError(
                f"Coverage epoch payload failed {schema_name}"
            ) from error


class ExecutionCoverageEpochCapture:
    """Capture one exact plan/ledger/E2m source epoch under fixed locks."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry
        self._workflow_registry = workflow_registry
        self._plans = ResearchPlanStore(self._root)
        self._execution = PlanExecutionStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._ledger = ClaimLedgerStore(self._root)
        self._store = ExecutionCoverageEpochStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._now = now or (lambda: datetime.now(UTC))

    def capture(
        self,
        *,
        task_id: str,
        delivery_scope_contract_id: str,
        e2m_workflow_id: str | None = None,
        e2m_assembly_id: str | None = None,
    ) -> ExecutionCoverageEpochBundle:
        if (e2m_workflow_id is None) != (e2m_assembly_id is None):
            raise ExecutionCoverageEpochError(
                "E2m workflow and assembly identities must be supplied together"
            )
        approved = _load_approved(
            self._root,
            task_id=task_id,
            contract_id=delivery_scope_contract_id,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        event_snapshots: dict[str, bytes] = {}
        try:
            with (
                self._ledger.locked_chain(task_id=task_id),
                self._plans.lineage_lock(task_id=task_id),
            ):
                lineage = _resolve_plan_lineage(
                    plans=self._plans.plans(task_id=task_id),
                    approved=approved,
                )
                plan_ids = tuple(plan.plan_id for plan in lineage)
                with self._execution.locked_lineage_histories(
                    task_id=task_id,
                    plan_ids=plan_ids,
                ) as histories:
                    latest_before = self._ledger.latest(task_id=task_id)
                    e2m_source = (
                        _load_e2m_source(
                            self._root,
                            task_id=task_id,
                            workflow_id=str(e2m_workflow_id),
                            assembly_id=str(e2m_assembly_id),
                        )
                        if e2m_workflow_id is not None
                        else None
                    )
                    captured_at = _utc_timestamp(self._now())
                    latest_after = self._ledger.latest(task_id=task_id)
                    if _ledger_identity(latest_before) != _ledger_identity(latest_after):
                        raise ExecutionCoverageEpochError(
                            "ClaimLedger changed while the coverage epoch was captured"
                        )
                    core_lineage: list[dict[str, Any]] = []
                    for position, history in enumerate(histories, start=1):
                        content = _event_log_content(self._root, history)
                        event_snapshots[history.plan.plan_id] = content
                        core_lineage.append(
                            _history_capture_row(
                                self._root,
                                history=history,
                                lineage_position=position,
                                event_log_content=content,
                            )
                        )
                    latest_snapshot = latest_after[0] if latest_after is not None else None
                    latest_reference = latest_after[1] if latest_after is not None else None
                    epoch = {
                        "schema_version": "1.0.0",
                        "coverage_epoch_id": "",
                        "task_id": task_id,
                        "delivery_scope_contract_id": delivery_scope_contract_id,
                        "delivery_scope_version": int(
                            approved.bundle.contract["delivery_scope_version"]
                        ),
                        "delivery_scope": _approved_identity(approved),
                        "plan_series_id": str(approved.bundle.contract["plan_series_id"]),
                        "root_plan_id": lineage[0].plan_id,
                        "head_plan_id": lineage[-1].plan_id,
                        "head_plan_version": lineage[-1].plan_version,
                        "head_delivery_scope_alignment": _head_scope_alignment(
                            self._root,
                            approved=approved,
                            head=lineage[-1],
                            head_history=histories[-1],
                            capability_registry=self._capability_registry,
                            workflow_registry=self._workflow_registry,
                        ),
                        "plan_lineage": core_lineage,
                        "claim_ledger_artifact": _reference_or_none(latest_reference),
                        "claim_ledger_snapshot_id": (
                            latest_snapshot["snapshot_id"] if latest_snapshot is not None else None
                        ),
                        "claim_ledger_version": (
                            int(latest_snapshot["version"]) if latest_snapshot is not None else None
                        ),
                        "claim_ledger_created_at_utc": (
                            str(latest_snapshot["created_at_utc"])
                            if latest_snapshot is not None
                            else None
                        ),
                        "e2m_source": e2m_source,
                        "e2m_matches_captured_ledger": (
                            _e2m_matches_ledger(e2m_source, latest_reference)
                            if e2m_source is not None
                            else None
                        ),
                        "captured_at_utc": captured_at,
                        "permissions": {
                            "can_build_execution_coverage_matrix": True,
                            "ready_for_complete_report_writing": False,
                            "ready_for_partial_report_writing": False,
                            "can_mark_research_task_complete": False,
                            "hypothesis_validated": False,
                            "causal_conclusion_authorized": False,
                            "clinical_utility_authorized": False,
                            "clinical_recommendation_authorized": False,
                        },
                    }
                    epoch_id = _epoch_id(epoch)
                    epoch["coverage_epoch_id"] = epoch_id
                    for row in epoch["plan_lineage"]:
                        row["event_log_snapshot_artifact"] = _event_snapshot_reference(
                            task_id=task_id,
                            epoch_id=epoch_id,
                            lineage_position=int(row["lineage_position"]),
                            plan_id=str(row["plan_id"]),
                            content=event_snapshots[str(row["plan_id"])],
                        )
                    bundle = self._store.persist(
                        epoch=epoch,
                        event_log_snapshots=event_snapshots,
                    )
                    return bundle
        except (
            ResearchPlanStoreError,
            PlanExecutionError,
            ClaimLedgerError,
            EvidenceArtifactIntegrityError,
        ) as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch source capture failed closed"
            ) from error


def _resolve_plan_lineage(
    *,
    plans: Sequence[ResearchPlanGraph],
    approved: ApprovedDeliveryScope,
) -> tuple[ResearchPlanGraph, ...]:
    contract = approved.bundle.contract
    task_id = str(contract["task_id"])
    root_id = str(contract["root_plan_id"])
    series_id = str(contract["plan_series_id"])
    by_id = {plan.plan_id: plan for plan in plans}
    if len(by_id) != len(plans) or root_id not in by_id:
        raise ExecutionCoverageEpochError("Coverage epoch root plan is absent or duplicated")
    root = by_id[root_id]
    expected_graph_id = contract.get("execution_graph_id", contract["graph_id"])
    expected_review_id = contract.get(
        "execution_review_id",
        contract["review_id"],
    )
    expected_series = derive_root_plan_series_id(
        task_id=task_id,
        root_plan_id=root_id,
    )
    if (
        root.task_id != task_id
        or root.parent_plan_id is not None
        or root.plan_version != 1
        or root.graph_id != expected_graph_id
        or root.review_id != expected_review_id
        or series_id != expected_series
        or root.plan_series_id not in {None, series_id}
    ):
        raise ExecutionCoverageEpochError(
            "Coverage epoch root plan differs from the approved contract"
        )
    lineage = [root]
    seen = {root.plan_id}
    cursor = root
    while True:
        children = [plan for plan in plans if plan.parent_plan_id == cursor.plan_id]
        if len(children) > 1:
            raise ExecutionCoverageEpochError("Coverage epoch plan lineage is forked")
        if not children:
            break
        child = children[0]
        if (
            child.plan_id in seen
            or child.task_id != task_id
            or child.parent_plan_version != cursor.plan_version
            or child.plan_version != cursor.plan_version + 1
            or child.plan_series_id != series_id
            or child.graph_id != expected_graph_id
            or child.review_id != expected_review_id
        ):
            raise ExecutionCoverageEpochError(
                "Coverage epoch plan lineage is discontinuous or inconsistent"
            )
        lineage.append(child)
        seen.add(child.plan_id)
        cursor = child
    stray = [
        plan.plan_id
        for plan in plans
        if plan.plan_series_id == series_id and plan.plan_id not in seen
    ]
    if stray:
        raise ExecutionCoverageEpochError("Coverage epoch plan series contains a disconnected plan")
    return tuple(lineage)


def _history_capture_row(
    root: Path,
    *,
    history: LockedPlanHistory,
    lineage_position: int,
    event_log_content: bytes,
) -> dict[str, Any]:
    plan = history.plan
    summary = _history_summary(plan, history.state, history.events)
    return {
        "lineage_position": lineage_position,
        "plan_id": plan.plan_id,
        "plan_version": plan.plan_version,
        "parent_plan_id": plan.parent_plan_id,
        "parent_plan_version": plan.parent_plan_version,
        "schema_version": plan.schema_version,
        "plan_artifact": _plan_artifact(root, plan),
        "runtime_status": summary["runtime_status"],
        "event_count": summary["event_count"],
        "last_event_id": summary["last_event_id"],
        "last_event_occurred_at_utc": summary["last_event_occurred_at_utc"],
        "source_event_log_relative_path": history.state.event_log_relative_path,
        "source_event_log_sha256": hashlib.sha256(event_log_content).hexdigest(),
        "source_event_log_byte_size": len(event_log_content),
        "event_log_snapshot_artifact": None,
        "work_nodes": summary["work_nodes"],
    }


def _history_summary(
    plan: ResearchPlanGraph,
    state: Any,
    events: Sequence[WorkNodeEvent],
) -> dict[str, Any]:
    inherited_by_node = {item.work_node_id: item for item in plan.inherited_completion_records}
    work_nodes: list[dict[str, Any]] = []
    for node in plan.nodes:
        runtime = state.node(node.work_node_id)
        inherited = inherited_by_node.get(node.work_node_id)
        work_nodes.append(
            {
                "work_node_id": node.work_node_id,
                "question_node_id": node.question_node_id,
                "capability_id": node.capability_id,
                "capability_version": node.capability_version,
                "runtime_status": runtime.status.value,
                "attempt_count": runtime.attempt_count,
                "completion_artifact": (
                    runtime.completion_artifact.to_dict()
                    if runtime.completion_artifact is not None
                    else None
                ),
                "completion_source_plan_id": (
                    inherited.ancestor_plan_id
                    if inherited is not None
                    else plan.plan_id
                    if runtime.completion_artifact is not None
                    else None
                ),
                "inherited_completion": inherited is not None,
            }
        )
    return {
        "runtime_status": state.status.value,
        "event_count": len(events),
        "last_event_id": events[-1].event_id if events else None,
        "last_event_occurred_at_utc": (events[-1].occurred_at_utc if events else None),
        "work_nodes": work_nodes,
    }


def _history_summary_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "runtime_status": row["runtime_status"],
        "event_count": row["event_count"],
        "last_event_id": row["last_event_id"],
        "last_event_occurred_at_utc": row["last_event_occurred_at_utc"],
        "work_nodes": row["work_nodes"],
    }


def _head_scope_alignment(
    root: Path,
    *,
    approved: ApprovedDeliveryScope,
    head: ResearchPlanGraph,
    head_history: LockedPlanHistory,
    capability_registry: CapabilityRegistry | None = None,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
    _read_only_verification: bool = False,
) -> str:
    contract_id = approved.bundle.delivery_scope_contract_id
    if head.schema_version == "3.0.0":
        try:
            bound = validate_plan_delivery_scope_identity(
                root,
                plan=head,
                capability_registry=capability_registry,
                workflow_registry=workflow_registry,
                _read_only_verification=_read_only_verification,
            )
        except PlanScopeBindingError as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch head delivery-scope identity is invalid"
            ) from error
        return (
            "EXACT_PLAN_IDENTITY"
            if bound.bundle.delivery_scope_contract_id == contract_id
            else "DIFFERENT_APPROVED_CONTRACT"
        )
    contract_ids = {
        str(event.scope_binding["delivery_scope_contract_id"])
        for event in head_history.events
        if event.scope_binding is not None
    }
    if not contract_ids:
        return "UNBOUND_LEGACY_HEAD"
    if contract_ids == {contract_id}:
        return "EXACT_EVENT_BINDING"
    return "DIFFERENT_APPROVED_CONTRACT"


def _load_e2m_source(
    root: Path,
    *,
    task_id: str,
    workflow_id: str,
    assembly_id: str,
) -> dict[str, Any]:
    if not _E2M_WORKFLOW_PATTERN.fullmatch(workflow_id) or not _E2M_ASSEMBLY_PATTERN.fullmatch(
        assembly_id
    ):
        raise ExecutionCoverageEpochError("Invalid E2m source identity")
    store = IntegratedResearchReportAssemblyStore(root)
    try:
        manifest = store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            assembly_id=assembly_id,
        )
    except (
        IntegratedResearchReportAssemblyError,
        EvidenceArtifactIntegrityError,
        ClaimLedgerError,
        OSError,
        ValueError,
    ) as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch E2m source failed deep verification"
        ) from error
    if manifest["status"] != "INTEGRATED_REPORT_APPROVED" or manifest["research_report"] is None:
        raise ExecutionCoverageEpochError("Coverage epoch requires an approved E2m terminal")
    manifest_path = (
        store.workflow_directory(task_id, workflow_id)
        / "final"
        / assembly_id
        / "integrated_research_report_manifest.json"
    )
    try:
        manifest_reference = store.reference(
            manifest_path,
            artifact_type="integrated_research_report_manifest",
        )
    except (EvidenceArtifactIntegrityError, OSError) as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch E2m manifest reference failed verification"
        ) from error
    try:
        return _e2m_source_payload(
            root=root,
            workflow_id=workflow_id,
            assembly_id=assembly_id,
            manifest=manifest,
            manifest_reference=manifest_reference,
        )
    except (KeyError, TypeError) as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch E2m payload shape changed after verification"
        ) from error


def _e2m_source_payload(
    *,
    root: Path,
    workflow_id: str,
    assembly_id: str,
    manifest: Mapping[str, Any],
    manifest_reference: EvidenceArtifactReference,
) -> dict[str, Any]:
    report = manifest["research_report"]
    source_ledger = report["source_ledger"]["artifact"]
    try:
        source_snapshot = ClaimLedgerStore(root).load_reference(_evidence_reference(source_ledger))
    except (ClaimLedgerError, EvidenceArtifactIntegrityError) as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch E2m ClaimLedger source failed verification"
        ) from error
    entries = {
        str(item["record_id"]): item
        for item in source_snapshot["entries"]
        if item["status"] == "ACTIVE"
    }
    combined = report["combined_research_report"]
    content_by_record: dict[str, set[str]] = {}
    block_by_record: dict[str, set[str]] = {}
    for unit in combined["content_units"]:
        record_id = unit["claim_record_id"]
        if record_id is None:
            continue
        content_by_record.setdefault(str(record_id), set()).add(str(unit["content_unit_id"]))
        block_id = unit["report_block_id"]
        if block_id is not None:
            block_by_record.setdefault(str(record_id), set()).add(str(block_id))
    for block in report["inference_hypothesis_blocks"]:
        block_id = str(block["block_id"])
        for key in ("inference_record", "hypothesis_record"):
            record_id = str(block[key]["record_id"])
            block_by_record.setdefault(record_id, set()).add(block_id)
    index = []
    for record_id in report["source_record_ids"]:
        record = entries.get(str(record_id))
        if record is None:
            raise ExecutionCoverageEpochError(
                "E2m source record is absent from its bound ClaimLedger"
            )
        index.append(
            {
                "record_id": record_id,
                "claim_record_type": record["claim_record_type"],
                "content_unit_ids": sorted(content_by_record.get(str(record_id), set())),
                "report_block_ids": sorted(block_by_record.get(str(record_id), set())),
            }
        )
    return {
        "workflow_id": workflow_id,
        "assembly_id": assembly_id,
        "status": manifest["status"],
        "researcher_decided_at_utc": manifest["researcher_decided_at_utc"],
        "manifest_artifact": asdict(manifest_reference),
        "report_json_artifact": manifest["report_json_artifact"],
        "report_markdown_artifact": manifest["report_markdown_artifact"],
        "source_ledger_artifact": source_ledger,
        "source_ledger_snapshot_id": source_snapshot["snapshot_id"],
        "source_ledger_created_at_utc": source_snapshot["created_at_utc"],
        "source_record_ids": list(report["source_record_ids"]),
        "record_content_index": index,
    }


def _approved_identity(approved: ApprovedDeliveryScope) -> dict[str, Any]:
    return {
        "contract_artifact": approved.bundle.contract_artifact,
        "contract_artifact_index": approved.bundle.artifact_index_artifact,
        "approval_id": approved.approval_manifest["approval_id"],
        "approval_artifact": approved.approval_artifact,
        "approved_at_utc": approved.approval_manifest["approved_at_utc"],
    }


def _load_approved(
    root: Path,
    *,
    task_id: str,
    contract_id: str,
    capability_registry: CapabilityRegistry | None = None,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
    read_only_verification: bool = False,
) -> ApprovedDeliveryScope:
    try:
        return load_approved_delivery_scope(
            root,
            task_id=task_id,
            delivery_scope_contract_id=contract_id,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
            _read_only_verification=read_only_verification,
        )
    except PlanScopeBindingError as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch requires an exact approved delivery scope"
        ) from error


def _plan_artifact(root: Path, plan: ResearchPlanGraph) -> dict[str, Any]:
    path = root / plan.task_id / "plans" / plan.plan_id / "research_plan_graph.json"
    if not path.is_file():
        raise ExecutionCoverageEpochError("Coverage epoch plan Artifact is missing")
    content = path.read_bytes()
    return _artifact_reference(
        artifact_type="research_plan_graph",
        relative_path=path.relative_to(root).as_posix(),
        content=content,
        media_type="application/json",
    )


def _event_log_content(root: Path, history: LockedPlanHistory) -> bytes:
    path = root / history.state.event_log_relative_path
    if path.is_file():
        return path.read_bytes()
    if history.events:
        raise ExecutionCoverageEpochError(
            "Coverage epoch event log is missing despite persisted events"
        )
    return b""


def _event_snapshot_reference(
    *,
    task_id: str,
    epoch_id: str,
    lineage_position: int,
    plan_id: str,
    content: bytes,
) -> dict[str, Any]:
    relative = (
        Path(task_id)
        / "task_completion"
        / "coverage_epochs"
        / epoch_id
        / "event_logs"
        / f"{lineage_position:04d}_{plan_id}.jsonl"
    ).as_posix()
    return _artifact_reference(
        artifact_type="plan_event_log_snapshot",
        relative_path=relative,
        content=content,
        media_type="application/x-ndjson",
    )


def _bundle_snapshot_relative_path(
    reference: Mapping[str, Any],
    *,
    bundle_relative: Path,
) -> str:
    try:
        return Path(str(reference["relative_path"])).relative_to(bundle_relative).as_posix()
    except ValueError as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch event snapshot path escapes its bundle"
        ) from error


def _epoch_id(epoch: Mapping[str, Any]) -> str:
    basis = _json_object(epoch)
    basis["coverage_epoch_id"] = ""
    for row in basis["plan_lineage"]:
        snapshot = row.get("event_log_snapshot_artifact")
        if isinstance(snapshot, Mapping):
            snapshot = dict(snapshot)
            snapshot.pop("relative_path", None)
            row["event_log_snapshot_artifact"] = snapshot
        else:
            row["event_log_snapshot_artifact"] = {
                "artifact_type": "plan_event_log_snapshot",
                "sha256": row["source_event_log_sha256"],
                "byte_size": row["source_event_log_byte_size"],
                "media_type": "application/x-ndjson",
            }
    return f"coverage_epoch_{hashlib.sha256(_canonical_json_bytes(basis)).hexdigest()[:16]}"


def _validate_epoch_identity(epoch: Mapping[str, Any]) -> None:
    epoch_id = str(epoch.get("coverage_epoch_id", ""))
    if not _EPOCH_PATTERN.fullmatch(epoch_id) or _epoch_id(epoch) != epoch_id:
        raise ExecutionCoverageEpochError("Coverage epoch content hash is invalid")
    lineage = epoch["plan_lineage"]
    if (
        not lineage
        or [item["lineage_position"] for item in lineage] != list(range(1, len(lineage) + 1))
        or lineage[0]["plan_id"] != epoch["root_plan_id"]
        or lineage[-1]["plan_id"] != epoch["head_plan_id"]
        or lineage[-1]["plan_version"] != epoch["head_plan_version"]
    ):
        raise ExecutionCoverageEpochError("Coverage epoch lineage summary is invalid")
    if epoch["plan_series_id"] != derive_root_plan_series_id(
        task_id=str(epoch["task_id"]),
        root_plan_id=str(epoch["root_plan_id"]),
    ):
        raise ExecutionCoverageEpochError("Coverage epoch plan-series identity is invalid")
    for previous, current in pairwise(lineage):
        if (
            current["parent_plan_id"] != previous["plan_id"]
            or current["parent_plan_version"] != previous["plan_version"]
            or current["plan_version"] != previous["plan_version"] + 1
        ):
            raise ExecutionCoverageEpochError("Coverage epoch lineage is not continuous")
    permissions = epoch["permissions"]
    if permissions["can_build_execution_coverage_matrix"] is not True or any(
        permissions[key] for key in permissions if key != "can_build_execution_coverage_matrix"
    ):
        raise ExecutionCoverageEpochError("Coverage epoch opens a downstream permission")
    claim_ledger_identity = (
        epoch["claim_ledger_snapshot_id"],
        epoch["claim_ledger_version"],
        epoch["claim_ledger_created_at_utc"],
    )
    if (
        epoch["claim_ledger_artifact"] is None
        and any(value is not None for value in claim_ledger_identity)
    ) or (
        epoch["claim_ledger_artifact"] is not None
        and any(value is None for value in claim_ledger_identity)
    ):
        raise ExecutionCoverageEpochError("Coverage epoch ClaimLedger identity is incomplete")
    if (epoch["e2m_source"] is None) != (epoch["e2m_matches_captured_ledger"] is None):
        raise ExecutionCoverageEpochError("Coverage epoch E2m alignment is incomplete")
    captured_at = _parse_utc(str(epoch["captured_at_utc"]))
    source_times = [
        str(epoch["delivery_scope"]["approved_at_utc"]),
        *[
            str(row["last_event_occurred_at_utc"])
            for row in lineage
            if row["last_event_occurred_at_utc"] is not None
        ],
    ]
    if epoch["claim_ledger_created_at_utc"] is not None:
        source_times.append(str(epoch["claim_ledger_created_at_utc"]))
    if epoch["e2m_source"] is not None:
        source_times.extend(
            (
                str(epoch["e2m_source"]["researcher_decided_at_utc"]),
                str(epoch["e2m_source"]["source_ledger_created_at_utc"]),
            )
        )
    if any(_parse_utc(value) > captured_at for value in source_times):
        raise ExecutionCoverageEpochError("Coverage epoch capture time precedes one of its sources")


def _artifact_index(
    epoch: Mapping[str, Any],
    snapshots: Sequence[Mapping[str, Any]],
    epoch_reference: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "artifact_index_id": f"index_{epoch['coverage_epoch_id']}",
        "task_id": epoch["task_id"],
        "coverage_epoch_id": epoch["coverage_epoch_id"],
        "created_at_utc": epoch["captured_at_utc"],
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": sorted(_SENSITIVE_FIELD_NAMES),
        },
        "files": [*snapshots, dict(epoch_reference)],
    }


def _parse_event_snapshot(content: bytes) -> tuple[WorkNodeEvent, ...]:
    if not content:
        return ()
    if not content.endswith(b"\n"):
        raise ExecutionCoverageEpochError("Coverage epoch event snapshot is not newline terminated")
    events: list[WorkNodeEvent] = []
    for line in content.splitlines():
        try:
            payload = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch event snapshot contains invalid JSON"
            ) from error
        if not isinstance(payload, dict):
            raise ExecutionCoverageEpochError("Coverage epoch event snapshot line is not an object")
        try:
            events.append(WorkNodeEvent.from_dict(payload))
        except PlanExecutionError as error:
            raise ExecutionCoverageEpochError(
                "Coverage epoch event snapshot contains an invalid event"
            ) from error
    return tuple(events)


def _ledger_identity(
    latest: tuple[dict[str, Any], EvidenceArtifactReference] | None,
) -> tuple[str, str] | None:
    if latest is None:
        return None
    return str(latest[0]["snapshot_id"]), latest[1].sha256


def _e2m_matches_ledger(
    e2m_source: Mapping[str, Any],
    ledger_reference: EvidenceArtifactReference | None,
) -> bool:
    return ledger_reference is not None and e2m_source["source_ledger_artifact"] == (
        asdict(ledger_reference)
    )


def _reference_or_none(
    reference: EvidenceArtifactReference | None,
) -> dict[str, Any] | None:
    return asdict(reference) if reference is not None else None


def _evidence_reference(raw: Mapping[str, Any]) -> EvidenceArtifactReference:
    try:
        return EvidenceArtifactReference(
            artifact_type=str(raw["artifact_type"]),
            relative_path=str(raw["relative_path"]),
            sha256=str(raw["sha256"]),
            byte_size=int(raw["byte_size"]),
            media_type=str(raw["media_type"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch contains an invalid external Artifact"
        ) from error


def _reference_matches(reference: Mapping[str, Any], path: Path) -> bool:
    content = path.read_bytes()
    return (
        reference.get("byte_size") == len(content)
        and reference.get("sha256") == hashlib.sha256(content).hexdigest()
    )


def _artifact_reference(
    *,
    artifact_type: str,
    relative_path: str,
    content: bytes,
    media_type: str,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": media_type,
    }


def _json_object(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        normalized = json.loads(
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
    except (RecursionError, TypeError, ValueError) as error:
        raise ExecutionCoverageEpochError("Coverage epoch payload is not strict JSON") from error
    if not isinstance(normalized, dict):
        raise ExecutionCoverageEpochError("Coverage epoch payload must be an object")
    return normalized


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _read_canonical_private_json(path: Path) -> tuple[dict[str, Any], bytes]:
    _assert_private_regular_file(path)
    content = path.read_bytes()
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExecutionCoverageEpochError("Coverage epoch file is not valid JSON") from error
    if not isinstance(payload, dict) or content != _canonical_json_bytes(payload):
        raise ExecutionCoverageEpochError("Coverage epoch file is not canonical JSON")
    _reject_credentials(content)
    return payload, content


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ExecutionCoverageEpochError,
        invalid_json_message="Coverage epoch credential scan received invalid JSON",
        sensitive_field_message="Coverage epoch contains a credential-like field",
        nesting_message="Coverage epoch credential scan exceeds nesting limit",
    )


def _write_private_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    if path.exists():
        if path.read_bytes() != content:
            raise ExecutionCoverageEpochError("Immutable coverage epoch file already differs")
        return
    write_private(path, content, cleanup_on_error=True)


def _assert_private_regular_file(path: Path) -> None:
    try:
        info = path.lstat()
    except OSError as error:
        raise ExecutionCoverageEpochError("Coverage epoch file is missing") from error
    if (
        not stat.S_ISREG(info.st_mode)
        or stat.S_ISLNK(info.st_mode)
        or info.st_nlink != 1
        or info.st_mode & 0o077
    ):
        raise ExecutionCoverageEpochError("Coverage epoch file is linked, shared, or not private")


def _assert_private_regular_or_directory(path: Path) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode):
        raise ExecutionCoverageEpochError("Coverage epoch bundle contains a symlink")
    if stat.S_ISDIR(info.st_mode):
        if info.st_mode & 0o077:
            raise ExecutionCoverageEpochError("Coverage epoch directory is not private")
        return
    _assert_private_regular_file(path)


def _assert_no_symlink_components(path: Path, *, root: Path) -> None:
    candidate = path.expanduser()
    try:
        relative = candidate.relative_to(root)
    except ValueError as error:
        raise ExecutionCoverageEpochError("Coverage epoch path is outside the run root") from error
    cursor = root
    for part in relative.parts:
        cursor = cursor / part
        if cursor.exists() and cursor.is_symlink():
            raise ExecutionCoverageEpochError("Coverage epoch path contains a symlink")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree_directories(root: Path) -> None:
    directories = [path for path in root.rglob("*") if path.is_dir()]
    for path in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        _fsync_directory(path)
    _fsync_directory(root)


def _utc_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
        raise ExecutionCoverageEpochError("Coverage epoch capture time must be timezone-aware UTC")
    return value.astimezone(UTC).isoformat()


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ExecutionCoverageEpochError(
            "Coverage epoch contains an invalid UTC timestamp"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ExecutionCoverageEpochError("Coverage epoch timestamp is not UTC")
    return parsed.astimezone(UTC)
