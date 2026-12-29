"""Auditable runtime state for immutable ResearchPlanGraph WorkNodes."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import stat
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, BinaryIO, Self

from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.planning.dependent_protocol import (
    DependentProtocolError,
    DependentProtocolStore,
    validate_context_predecessor,
)
from pca_research_agent.planning.models import (
    InheritedCompletionRecord,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
    derive_plan_change_summary,
    derive_root_plan_series_id,
    work_node_sha256,
)
from pca_research_agent.planning.store import (
    PLAN_ID_PATTERN,
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.runtime.store_primitives import write_private

if TYPE_CHECKING:
    from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
    from pca_research_agent.capabilities.registry import CapabilityRegistry

WORK_NODE_ID_PATTERN = re.compile(r"^work_[0-9a-f]{16}$")
ATTEMPT_ID_PATTERN = re.compile(r"^attempt_[0-9a-f]{16}$")
EVENT_ID_PATTERN = re.compile(r"^plan_event_[0-9a-f]{16}$")
COMPLETION_ID_PATTERN = re.compile(r"^completion_[0-9a-f]{16}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_MAX_ATTEMPTS = 3
_PLAN_LOCK_REGISTRY_GUARD = threading.Lock()
_PLAN_LOCK_REGISTRY: dict[str, threading.RLock] = {}
_PLAN_LOCK_LOCAL = threading.local()


class WorkNodeEventType(StrEnum):
    EXECUTION_STARTED = "EXECUTION_STARTED"
    EXECUTION_SUCCEEDED = "EXECUTION_SUCCEEDED"
    EXECUTION_FAILED = "EXECUTION_FAILED"
    TERMINAL_PROTOCOL_COMPLETED = "TERMINAL_PROTOCOL_COMPLETED"
    TERMINAL_PROTOCOL_BLOCKED = "TERMINAL_PROTOCOL_BLOCKED"
    REVIEW_APPROVED = "REVIEW_APPROVED"
    REVIEW_REVISION_REQUIRED = "REVIEW_REVISION_REQUIRED"
    REVIEW_BLOCKED = "REVIEW_BLOCKED"


class WorkNodeRuntimeStatus(StrEnum):
    WAITING_DEPENDENCIES = "WAITING_DEPENDENCIES"
    READY = "READY"
    RUNNING = "RUNNING"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    FAILED_RETRYABLE = "FAILED_RETRYABLE"
    REVISION_REQUIRED = "REVISION_REQUIRED"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"
    BLOCKED_BY_DEPENDENCY = "BLOCKED_BY_DEPENDENCY"


class PlanRuntimeStatus(StrEnum):
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"


class PlanExecutionError(RuntimeError):
    """Raised when plan execution history or an attached Artifact is invalid."""


@dataclass(frozen=True, slots=True)
class RuntimeArtifactReference:
    artifact_type: str
    relative_path: str
    sha256: str
    byte_size: int
    media_type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RuntimeArtifactReference:
        required = {
            "artifact_type",
            "relative_path",
            "sha256",
            "byte_size",
            "media_type",
        }
        if set(payload) != required:
            raise PlanExecutionError("Runtime Artifact reference fields are invalid")
        reference = cls(
            artifact_type=str(payload["artifact_type"]),
            relative_path=str(payload["relative_path"]),
            sha256=str(payload["sha256"]),
            byte_size=int(payload["byte_size"]),
            media_type=str(payload["media_type"]),
        )
        if (
            not reference.artifact_type
            or not reference.relative_path
            or not SHA256_PATTERN.fullmatch(reference.sha256)
            or reference.byte_size < 0
            or not reference.media_type
        ):
            raise PlanExecutionError("Runtime Artifact reference is invalid")
        return reference


@dataclass(frozen=True, slots=True)
class WorkNodeEvent:
    schema_version: str
    event_id: str
    task_id: str
    plan_id: str
    plan_version: int
    work_node_id: str
    sequence: int
    event_type: WorkNodeEventType
    attempt_id: str
    attempt_number: int
    max_attempts: int
    idempotency_key: str
    artifact: RuntimeArtifactReference | None
    error_code: str | None
    error_message: str | None
    previous_event_id: str | None
    occurred_at_utc: str
    scope_binding: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["event_type"] = self.event_type.value
        if self.schema_version == "1.0.0":
            payload.pop("scope_binding")
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WorkNodeEvent:
        required = {
            "schema_version",
            "event_id",
            "task_id",
            "plan_id",
            "plan_version",
            "work_node_id",
            "sequence",
            "event_type",
            "attempt_id",
            "attempt_number",
            "max_attempts",
            "idempotency_key",
            "artifact",
            "error_code",
            "error_message",
            "previous_event_id",
            "occurred_at_utc",
        }
        schema_version = str(payload.get("schema_version", ""))
        if schema_version == "2.0.0":
            required.add("scope_binding")
        if set(payload) != required:
            raise PlanExecutionError("WorkNode event fields do not match schema")
        artifact_payload = payload["artifact"]
        if artifact_payload is not None and not isinstance(artifact_payload, Mapping):
            raise PlanExecutionError("WorkNode event Artifact must be an object")
        try:
            event = cls(
                schema_version=schema_version,
                event_id=str(payload["event_id"]),
                task_id=str(payload["task_id"]),
                plan_id=str(payload["plan_id"]),
                plan_version=int(payload["plan_version"]),
                work_node_id=str(payload["work_node_id"]),
                sequence=int(payload["sequence"]),
                event_type=WorkNodeEventType(str(payload["event_type"])),
                attempt_id=str(payload["attempt_id"]),
                attempt_number=int(payload["attempt_number"]),
                max_attempts=int(payload["max_attempts"]),
                idempotency_key=str(payload["idempotency_key"]),
                artifact=(
                    RuntimeArtifactReference.from_dict(artifact_payload)
                    if isinstance(artifact_payload, Mapping)
                    else None
                ),
                error_code=(
                    str(payload["error_code"]) if payload["error_code"] is not None else None
                ),
                error_message=(
                    str(payload["error_message"]) if payload["error_message"] is not None else None
                ),
                previous_event_id=(
                    str(payload["previous_event_id"])
                    if payload["previous_event_id"] is not None
                    else None
                ),
                occurred_at_utc=str(payload["occurred_at_utc"]),
                scope_binding=(
                    dict(payload["scope_binding"])
                    if isinstance(payload.get("scope_binding"), Mapping)
                    else None
                ),
            )
        except (TypeError, ValueError) as error:
            raise PlanExecutionError("Invalid WorkNode event payload") from error
        _validate_event_fields(event)
        if _event_id(event) != event.event_id:
            raise PlanExecutionError("WorkNode event content hash does not match event_id")
        return event


@dataclass(frozen=True, slots=True)
class WorkNodeRuntimeState:
    work_node_id: str
    status: WorkNodeRuntimeStatus
    attempt_count: int
    max_attempts: int
    active_attempt_id: str | None
    dependencies: tuple[str, ...]
    completed_dependencies: tuple[str, ...]
    blocking_dependencies: tuple[str, ...]
    completion_artifact: RuntimeArtifactReference | None
    last_event_id: str | None
    can_execute: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload


@dataclass(frozen=True, slots=True)
class PlanExecutionState:
    schema_version: str
    task_id: str
    plan_id: str
    plan_version: int
    status: PlanRuntimeStatus
    event_count: int
    last_event_id: str | None
    event_log_relative_path: str
    nodes: tuple[WorkNodeRuntimeState, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        for node, serialized in zip(self.nodes, payload["nodes"], strict=True):
            serialized["status"] = node.status.value
        return payload

    def node(self, work_node_id: str) -> WorkNodeRuntimeState:
        matches = [item for item in self.nodes if item.work_node_id == work_node_id]
        if len(matches) != 1:
            raise PlanExecutionError("WorkNode runtime state is absent or duplicated; work_node_id must identify exactly "
                                     "one node returned for the selected plan_id")
        return matches[0]


@dataclass(frozen=True, slots=True)
class LockedPlanHistory:
    """One integrity-checked plan history held inside a lineage epoch lock."""

    plan: ResearchPlanGraph
    state: PlanExecutionState
    events: tuple[WorkNodeEvent, ...]


class PlanExecutionStore:
    """Append plan-level WorkNode events and derive dependency-aware state."""

    def __init__(
        self,
        runs_root: Path,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        now: Callable[[], datetime] | None = None,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self._max_attempts = max_attempts
        self._now = now or (lambda: datetime.now(UTC))
        self._capability_registry = capability_registry
        self._workflow_registry = workflow_registry

    def state(self, *, task_id: str, plan_id: str) -> PlanExecutionState:
        with self.locked_history(task_id=task_id, plan_id=plan_id) as snapshot:
            _, state, _ = snapshot
            return state

    def events(self, *, task_id: str, plan_id: str) -> tuple[WorkNodeEvent, ...]:
        with self.locked_history(task_id=task_id, plan_id=plan_id) as snapshot:
            _, _, events = snapshot
            return events

    def derive_state(
        self,
        plan: ResearchPlanGraph,
        events: Sequence[WorkNodeEvent],
        *,
        validate_scope_bindings: bool = True,
        _read_only_verification: bool = False,
    ) -> PlanExecutionState:
        """Recalculate runtime state from an integrity-checked event sequence."""

        return self._derive_state(
            plan,
            list(events),
            validate_scope_bindings=validate_scope_bindings,
            _read_only_verification=_read_only_verification,
        )

    def start_attempt(
        self,
        *,
        plan: ResearchPlanGraph,
        work_node_id: str,
        delivery_scope_contract_id: str | None = None,
        execution_release: Mapping[str, Any] | None = None,
    ) -> tuple[WorkNodeEvent, WorkNodeRuntimeState]:
        if plan.schema_version in {"6.0.0", "6.1.0"}:
            raise PlanExecutionError("Task literature plans cannot start AnalysisAttempts")
        self._assert_persisted_plan(plan)
        node = _find_node(plan, work_node_id)
        scope_binding = self._scope_binding_for_start(
            plan=plan,
            node=node,
            delivery_scope_contract_id=delivery_scope_contract_id,
        )
        store = ResearchPlanStore(self._runs_root)
        try:
            with store.lineage_lock(task_id=plan.task_id):
                if store.is_superseded(
                    task_id=plan.task_id,
                    plan_id=plan.plan_id,
                ):
                    raise PlanExecutionError(
                        "ResearchPlanGraph is superseded by a newer plan version"
                    )
                with self._locked(plan):
                    events = self._load_events(plan)
                    state = self._derive_state(plan, events).node(work_node_id)
                    if execution_release is not None:
                        _validate_execution_release_for_start(
                            release=execution_release,
                            plan=plan,
                            plan_artifact=store.artifact_reference(
                                task_id=plan.task_id,
                                plan_id=plan.plan_id,
                            ),
                            node=node,
                            events=events,
                            state=state,
                            scope_binding=scope_binding,
                        )
                    if not state.can_execute:
                        raise PlanExecutionError(
                            f"WorkNode cannot execute while runtime status is {state.status.value}"
                        )
                    attempt_number = state.attempt_count + 1
                    attempt_id = f"attempt_{uuid.uuid4().hex[:16]}"
                    event = self._append_event_locked(
                        plan=plan,
                        events=events,
                        node=node,
                        event_type=WorkNodeEventType.EXECUTION_STARTED,
                        attempt_id=attempt_id,
                        attempt_number=attempt_number,
                        idempotency_key=f"start:{attempt_id}",
                        artifact=None,
                        error_code=None,
                        error_message=None,
                        scope_binding=scope_binding,
                    )
                    updated = self._derive_state(plan, [*events, event]).node(work_node_id)
                    return event, updated
        except ResearchPlanStoreError as error:
            raise PlanExecutionError(str(error)) from error

    @contextmanager
    def locked_state(
        self,
        *,
        task_id: str,
        plan_id: str,
    ) -> Iterator[tuple[ResearchPlanGraph, PlanExecutionState]]:
        """Yield an integrity-checked plan snapshot while its event log is locked."""
        with self.locked_history(task_id=task_id, plan_id=plan_id) as snapshot:
            plan, state, _ = snapshot
            yield plan, state

    @contextmanager
    def locked_history(
        self,
        *,
        task_id: str,
        plan_id: str,
        _validate_scope_bindings: bool = True,
    ) -> Iterator[tuple[ResearchPlanGraph, PlanExecutionState, tuple[WorkNodeEvent, ...]]]:
        """Yield one plan, derived state, and exact events under its log lock."""
        plan = self._load_plan(task_id, plan_id)
        lineage = ResearchPlanStore(self._runs_root).lineage_lock(task_id=task_id)
        with lineage, self._locked(plan):
            events = self._load_events(
                plan,
                validate_scope_bindings=_validate_scope_bindings,
            )
            yield (
                plan,
                self._derive_state(
                    plan,
                    events,
                    validate_scope_bindings=_validate_scope_bindings,
                ),
                tuple(events),
            )

    @contextmanager
    def read_locked_history(
        self,
        *,
        task_id: str,
        plan_id: str,
        _validate_scope_bindings: bool = True,
    ) -> Iterator[tuple[ResearchPlanGraph, PlanExecutionState, tuple[WorkNodeEvent, ...]]]:
        """Yield one exact history under existing shared coordination locks."""

        plan = self._load_plan(task_id, plan_id)
        lineage = ResearchPlanStore(self._runs_root).lineage_read_lock(task_id=task_id)
        with lineage:
            events = self._load_events(
                plan,
                validate_scope_bindings=_validate_scope_bindings,
                _read_only_verification=True,
            )
            yield (
                plan,
                self._derive_state(
                    plan,
                    events,
                    validate_scope_bindings=_validate_scope_bindings,
                    _read_only_verification=True,
                ),
                tuple(events),
            )

    @contextmanager
    def locked_lineage_histories(
        self,
        *,
        task_id: str,
        plan_ids: tuple[str, ...],
        _validate_scope_bindings: bool = True,
    ) -> Iterator[tuple[LockedPlanHistory, ...]]:
        """Freeze root-to-head plan histories under one fixed lock order."""

        if not plan_ids or len(plan_ids) != len(set(plan_ids)):
            raise PlanExecutionError("Plan lineage epoch requires a non-empty unique plan order")
        store = ResearchPlanStore(self._runs_root)
        lineage = store.lineage_lock(task_id=task_id)
        with lineage:
            plans = tuple(store.load(task_id=task_id, plan_id=plan_id) for plan_id in plan_ids)
            with ExitStack() as locks:
                for plan in plans:
                    locks.enter_context(self._locked(plan))
                snapshots: list[LockedPlanHistory] = []
                for plan in plans:
                    events = self._load_events(
                        plan,
                        validate_scope_bindings=_validate_scope_bindings,
                    )
                    snapshots.append(
                        LockedPlanHistory(
                            plan=plan,
                            state=self._derive_state(
                                plan,
                                events,
                                validate_scope_bindings=_validate_scope_bindings,
                            ),
                            events=tuple(events),
                        )
                    )
                yield tuple(snapshots)

    @contextmanager
    def read_locked_lineage_histories(
        self,
        *,
        task_id: str,
        plan_ids: tuple[str, ...],
        _validate_scope_bindings: bool = True,
    ) -> Iterator[tuple[LockedPlanHistory, ...]]:
        """Read exact lineage histories under existing shared coordination locks."""

        if not plan_ids or len(plan_ids) != len(set(plan_ids)):
            raise PlanExecutionError("Plan lineage read requires a non-empty unique plan order")
        store = ResearchPlanStore(self._runs_root)
        lineage = store.lineage_read_lock(task_id=task_id)
        with lineage:
            plans = tuple(store.load(task_id=task_id, plan_id=plan_id) for plan_id in plan_ids)
            snapshots: list[LockedPlanHistory] = []
            for plan in plans:
                events = self._load_events(
                    plan,
                    validate_scope_bindings=_validate_scope_bindings,
                    _read_only_verification=True,
                )
                snapshots.append(
                    LockedPlanHistory(
                        plan=plan,
                        state=self._derive_state(
                            plan,
                            events,
                            validate_scope_bindings=_validate_scope_bindings,
                            _read_only_verification=True,
                        ),
                        events=tuple(events),
                    )
                )
            yield tuple(snapshots)

    def build_inherited_completion_records(
        self,
        *,
        source_plan: ResearchPlanGraph,
        candidate_plan: ResearchPlanGraph,
        source_state: PlanExecutionState,
        source_events: tuple[WorkNodeEvent, ...],
        target_scope: Any,
    ) -> tuple[InheritedCompletionRecord, ...]:
        """Carry forward only exact, scope-stable, dependency-closed completions."""

        from pca_research_agent.planning.scope_binding import (
            PlanScopeBindingError,
            build_work_node_scope_binding,
        )

        if candidate_plan.schema_version != "3.0.0":
            raise PlanExecutionError(
                "Inherited completions require a ResearchPlanGraph v3 candidate"
            )
        if candidate_plan.change_summary is None:
            raise PlanExecutionError("Plan v3 candidate has no change summary")
        retained = set(candidate_plan.change_summary.retained_work_node_ids)
        inherited_source = self.validate_inherited_completion_records(source_plan)
        source_nodes = {node.work_node_id: node for node in source_plan.nodes}
        candidate_nodes = {node.work_node_id: node for node in candidate_plan.nodes}
        selected: dict[str, InheritedCompletionRecord] = {}
        visiting: set[str] = set()

        def select(work_node_id: str) -> bool:
            if work_node_id in selected:
                return True
            if work_node_id in visiting:
                raise PlanExecutionError("ResearchPlanGraph dependencies contain a cycle")
            source_node = source_nodes.get(work_node_id)
            candidate_node = candidate_nodes.get(work_node_id)
            if (
                work_node_id not in retained
                or source_node is None
                or candidate_node is None
                or source_node != candidate_node
                or source_state.node(work_node_id).status is not WorkNodeRuntimeStatus.COMPLETED
            ):
                return False
            visiting.add(work_node_id)
            if any(not select(dependency) for dependency in candidate_node.dependencies):
                visiting.remove(work_node_id)
                return False

            inherited = inherited_source.get(work_node_id)
            if inherited is not None:
                reference, prior_record = inherited
                ancestor_plan_id = prior_record.ancestor_plan_id
                ancestor_plan_version = prior_record.ancestor_plan_version
                ancestor_completion_event_id = prior_record.ancestor_completion_event_id
                ancestor_digest = prior_record.ancestor_work_node_sha256
                source_binding = prior_record.source_scope_binding
            else:
                approved_event = next(
                    (
                        event
                        for event in reversed(source_events)
                        if event.work_node_id == work_node_id
                        and event.event_type is WorkNodeEventType.REVIEW_APPROVED
                    ),
                    None,
                )
                if approved_event is None or approved_event.artifact is None:
                    visiting.remove(work_node_id)
                    return False
                reference = approved_event.artifact
                completion = self._validate_completion(
                    source_plan,
                    source_node,
                    reference,
                )
                binding = completion.get("scope_binding")
                if completion.get("schema_version") != "2.0.0" or not isinstance(binding, Mapping):
                    visiting.remove(work_node_id)
                    return False
                ancestor_plan_id = source_plan.plan_id
                ancestor_plan_version = source_plan.plan_version
                ancestor_completion_event_id = approved_event.event_id
                ancestor_digest = work_node_sha256(
                    source_node,
                    plan_schema_version=source_plan.schema_version,
                )
                source_binding = dict(binding)

            try:
                target_binding = build_work_node_scope_binding(
                    target_scope,
                    plan=candidate_plan,
                    node=candidate_node,
                )
            except PlanScopeBindingError:
                visiting.remove(work_node_id)
                return False
            if _inheritance_scope_signature(source_binding) != (
                _inheritance_scope_signature(target_binding)
            ):
                visiting.remove(work_node_id)
                return False
            selected[work_node_id] = InheritedCompletionRecord(
                schema_version="1.0.0",
                work_node_id=work_node_id,
                ancestor_plan_id=ancestor_plan_id,
                ancestor_plan_version=ancestor_plan_version,
                ancestor_completion_event_id=ancestor_completion_event_id,
                ancestor_work_node_sha256=ancestor_digest,
                current_work_node_sha256=work_node_sha256(
                    candidate_node,
                    plan_schema_version=candidate_plan.schema_version,
                ),
                work_node_completion_artifact=reference.to_dict(),
                source_scope_binding=dict(source_binding),
            )
            visiting.remove(work_node_id)
            return True

        for node in candidate_plan.nodes:
            select(node.work_node_id)
        return tuple(selected[node_id] for node_id in sorted(selected))

    def record_execution_succeeded(
        self,
        *,
        plan: ResearchPlanGraph,
        work_node_id: str,
        attempt_id: str,
        stage_manifest: Mapping[str, Any],
        expected_plan_context: Mapping[str, Any] | None = None,
    ) -> tuple[WorkNodeEvent, WorkNodeRuntimeState]:
        self._assert_persisted_plan(plan)
        node = _find_node(plan, work_node_id)
        reference = self._stage_reference(
            plan,
            node,
            attempt_id,
            stage_manifest,
            expected_plan_context=expected_plan_context,
        )
        with self._lineage_and_plan_lock(plan):
            events = self._load_events(plan)
            started = _active_started_event(events, node.work_node_id, attempt_id)
            event = self._append_event_locked(
                plan=plan,
                events=events,
                node=node,
                event_type=WorkNodeEventType.EXECUTION_SUCCEEDED,
                attempt_id=attempt_id,
                attempt_number=started.attempt_number,
                idempotency_key=f"success:{attempt_id}:{reference.sha256}",
                artifact=reference,
                error_code=None,
                error_message=None,
                scope_binding=started.scope_binding,
            )
            replay_events = events if event in events else [*events, event]
            updated = self._derive_state(plan, replay_events).node(work_node_id)
            return event, updated

    def record_execution_failed(
        self,
        *,
        plan: ResearchPlanGraph,
        work_node_id: str,
        attempt_id: str,
        error_code: str,
        error_message: str,
    ) -> tuple[WorkNodeEvent, WorkNodeRuntimeState]:
        self._assert_persisted_plan(plan)
        node = _find_node(plan, work_node_id)
        normalized_code = _required_text(error_code, "error_code", max_length=120)
        normalized_message = _required_text(
            error_message,
            "error_message",
            max_length=2000,
        )
        with self._lineage_and_plan_lock(plan):
            events = self._load_events(plan)
            started = _active_started_event(events, node.work_node_id, attempt_id)
            error_digest = hashlib.sha256(
                f"{normalized_code}\n{normalized_message}".encode()
            ).hexdigest()[:16]
            event = self._append_event_locked(
                plan=plan,
                events=events,
                node=node,
                event_type=WorkNodeEventType.EXECUTION_FAILED,
                attempt_id=attempt_id,
                attempt_number=started.attempt_number,
                idempotency_key=f"failure:{attempt_id}:{error_digest}",
                artifact=None,
                error_code=normalized_code,
                error_message=normalized_message,
                scope_binding=started.scope_binding,
            )
            updated = self._derive_state(plan, [*events, event]).node(work_node_id)
            return event, updated

    def record_terminal_protocol(
        self,
        *,
        plan: ResearchPlanGraph,
        work_node_id: str,
        attempt_id: str,
        terminal_record: Mapping[str, Any],
    ) -> tuple[WorkNodeEvent, WorkNodeRuntimeState]:
        """Record one native optional-verifier terminal without scientific review."""

        self._assert_persisted_plan(plan)
        node = _find_node(plan, work_node_id)
        try:
            persisted, artifact = DependentProtocolStore(self._runs_root).persist_terminal(
                terminal_record
            )
        except DependentProtocolError as error:
            raise PlanExecutionError(str(error)) from error
        if (
            persisted.get("task_id") != plan.task_id
            or persisted.get("plan_id") != plan.plan_id
            or persisted.get("plan_version") != plan.plan_version
            or persisted.get("work_node_id") != node.work_node_id
            or persisted.get("attempt_id") != attempt_id
        ):
            raise PlanExecutionError("WorkNode terminal record does not match its Plan attempt")
        terminal_status = str(persisted.get("terminal_status", ""))
        event_type = {
            "PASS": WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            "BLOCKED": WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
        }.get(terminal_status)
        if event_type is None:
            raise PlanExecutionError("WorkNode terminal record status is unsupported")
        reference = RuntimeArtifactReference.from_dict(artifact)
        with self._lineage_and_plan_lock(plan):
            events = self._load_events(plan)
            starts = [
                item
                for item in events
                if item.work_node_id == node.work_node_id
                and item.attempt_id == attempt_id
                and item.event_type is WorkNodeEventType.EXECUTION_STARTED
            ]
            if len(starts) != 1:
                raise PlanExecutionError(
                    "WorkNode terminal record has no unique source start event"
                )
            started = starts[0]
            if persisted.get("attempt_number") != started.attempt_number:
                raise PlanExecutionError("WorkNode terminal record attempt number is inconsistent")
            event = self._append_event_locked(
                plan=plan,
                events=events,
                node=node,
                event_type=event_type,
                attempt_id=attempt_id,
                attempt_number=started.attempt_number,
                idempotency_key=(f"terminal:{attempt_id}:{event_type.value}:{reference.sha256}"),
                artifact=reference,
                error_code=None,
                error_message=None,
                scope_binding=started.scope_binding,
            )
            replay_events = events if event in events else [*events, event]
            updated = self._derive_state(plan, replay_events).node(work_node_id)
            return event, updated

    def verify_approved_completion_artifact(
        self,
        *,
        task_id: str,
        plan_id: str,
        work_node_id: str,
        completion_artifact: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Replay one approved producer bundle after an additive verifier write."""

        plan = self._load_plan(task_id, plan_id)
        node = _find_node(plan, work_node_id)
        reference = RuntimeArtifactReference.from_dict(completion_artifact)
        completion = self._validate_completion(plan, node, reference)
        if completion.get("outcome") != "APPROVED":
            raise PlanExecutionError("Producer completion is no longer APPROVED")
        return dict(completion)

    def recover_interrupted_attempt(
        self,
        *,
        task_id: str,
        plan_id: str,
        work_node_id: str,
        reason: str,
    ) -> WorkNodeRuntimeState:
        plan = self._load_plan(task_id, plan_id)
        state = self.state(task_id=task_id, plan_id=plan_id).node(work_node_id)
        if state.status is not WorkNodeRuntimeStatus.RUNNING or state.active_attempt_id is None:
            raise PlanExecutionError("WorkNode has no interrupted RUNNING attempt")
        _, updated = self.record_execution_failed(
            plan=plan,
            work_node_id=work_node_id,
            attempt_id=state.active_attempt_id,
            error_code="INTERRUPTED_EXECUTION",
            error_message=reason,
        )
        return updated

    def reconcile_analysis_review(
        self,
        *,
        task_id: str,
        analysis_id: str,
        expected_plan_id: str | None = None,
    ) -> WorkNodeRuntimeState:
        stage, final, final_reference, final_index_reference = self._load_review_bundle(
            task_id,
            analysis_id,
        )
        context = stage.get("plan_context")
        if not isinstance(context, Mapping):
            raise PlanExecutionError("Analysis stage has no ResearchPlanGraph context")
        plan_id = str(context.get("plan_id", ""))
        if expected_plan_id is not None and plan_id != expected_plan_id:
            raise PlanExecutionError("Analysis review belongs to another plan")
        plan = self._load_plan(task_id, plan_id)
        node = _find_node(plan, str(context.get("work_node_id", "")))
        _validate_stage_identity(plan, node, stage)

        with self._lineage_and_plan_lock(plan):
            events = self._load_events(plan)
            success = _latest_node_event(events, node.work_node_id)
            if (
                success is None
                or success.event_type is not WorkNodeEventType.EXECUTION_SUCCEEDED
                or success.artifact is None
                or success.artifact.sha256 != str(final.get("stage_manifest_sha256", ""))
            ):
                existing = _latest_review_event_for_analysis(
                    events,
                    node.work_node_id,
                    analysis_id,
                    self._runs_root,
                )
                if existing is not None and existing.artifact is not None:
                    return self._derive_state(plan, events).node(node.work_node_id)
                raise PlanExecutionError(
                    "Final review does not follow the active WorkNode stage Artifact"
                )
            _validate_stage_attempt_context(stage, success)

            final_status = str(final.get("status", ""))
            event_type = {
                "APPROVED": WorkNodeEventType.REVIEW_APPROVED,
                "REVISION_REQUIRED": WorkNodeEventType.REVIEW_REVISION_REQUIRED,
                "BLOCKED": WorkNodeEventType.REVIEW_BLOCKED,
            }.get(final_status)
            if event_type is None:
                raise PlanExecutionError("Analysis final status is invalid")

            event_artifact = final_reference
            if event_type is WorkNodeEventType.REVIEW_APPROVED:
                event_artifact = self._persist_completion_locked(
                    plan=plan,
                    node=node,
                    success_event=success,
                    stage=stage,
                    final=final,
                    final_reference=final_reference,
                    final_index_reference=final_index_reference,
                )
            event = self._append_event_locked(
                plan=plan,
                events=events,
                node=node,
                event_type=event_type,
                attempt_id=success.attempt_id,
                attempt_number=success.attempt_number,
                idempotency_key=f"review:{success.attempt_id}:{final_reference.sha256}",
                artifact=event_artifact,
                error_code=None,
                error_message=None,
                scope_binding=success.scope_binding,
            )
            return self._derive_state(plan, [*events, event]).node(node.work_node_id)

    def _append_event_locked(
        self,
        *,
        plan: ResearchPlanGraph,
        events: list[WorkNodeEvent],
        node: WorkNode,
        event_type: WorkNodeEventType,
        attempt_id: str,
        attempt_number: int,
        idempotency_key: str,
        artifact: RuntimeArtifactReference | None,
        error_code: str | None,
        error_message: str | None,
        scope_binding: Mapping[str, Any] | None,
    ) -> WorkNodeEvent:
        normalized_scope_binding = dict(scope_binding) if scope_binding is not None else None
        existing = next(
            (item for item in events if item.idempotency_key == idempotency_key),
            None,
        )
        if existing is not None:
            candidate = (
                existing.event_type is event_type
                and existing.work_node_id == node.work_node_id
                and existing.attempt_id == attempt_id
                and existing.attempt_number == attempt_number
                and existing.artifact == artifact
                and existing.error_code == error_code
                and existing.error_message == error_message
                and existing.scope_binding == normalized_scope_binding
            )
            if not candidate:
                raise PlanExecutionError(
                    "Idempotency key was already used for different WorkNode event content"
                )
            return existing
        event = WorkNodeEvent(
            schema_version=("2.0.0" if normalized_scope_binding is not None else "1.0.0"),
            event_id="",
            task_id=plan.task_id,
            plan_id=plan.plan_id,
            plan_version=plan.plan_version,
            work_node_id=node.work_node_id,
            sequence=len(events) + 1,
            event_type=event_type,
            attempt_id=attempt_id,
            attempt_number=attempt_number,
            max_attempts=(events[0].max_attempts if events else self._max_attempts),
            idempotency_key=idempotency_key,
            artifact=artifact,
            error_code=error_code,
            error_message=error_message,
            previous_event_id=events[-1].event_id if events else None,
            occurred_at_utc=_runtime_timestamp(self._now()),
            scope_binding=normalized_scope_binding,
        )
        event = replace(event, event_id=_event_id(event))
        self._validate_new_event(plan, events, event)
        if event.artifact is not None:
            self._verify_reference(event.artifact)
            self._validate_event_artifact(plan, events, event)
        _append_private_json_line(self._event_log_path(plan), event.to_dict())
        return event

    def _load_events(
        self,
        plan: ResearchPlanGraph,
        *,
        validate_scope_bindings: bool = True,
        _read_only_verification: bool = False,
    ) -> list[WorkNodeEvent]:
        path = self._event_log_path(plan)
        if not path.exists():
            return []
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            raise PlanExecutionError("Cannot read plan execution event log") from error
        events: list[WorkNodeEvent] = []
        idempotency_keys: set[str] = set()
        for index, line in enumerate(lines, start=1):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise PlanExecutionError(
                    "Plan execution event log contains invalid JSON"
                ) from error
            if not isinstance(payload, Mapping):
                raise PlanExecutionError("Plan execution event lines must be objects")
            event = WorkNodeEvent.from_dict(payload)
            if (
                event.task_id != plan.task_id
                or event.plan_id != plan.plan_id
                or event.plan_version != plan.plan_version
            ):
                raise PlanExecutionError("WorkNode event identity does not match its plan")
            if event.sequence != index:
                raise PlanExecutionError("WorkNode event sequence is not contiguous")
            expected_previous = events[-1].event_id if events else None
            if event.previous_event_id != expected_previous:
                raise PlanExecutionError("WorkNode event hash chain is broken")
            if event.idempotency_key in idempotency_keys:
                raise PlanExecutionError("WorkNode event log repeats an idempotency key")
            idempotency_keys.add(event.idempotency_key)
            self._validate_new_event(
                plan,
                events,
                event,
                validate_scope_bindings=validate_scope_bindings,
                _read_only_verification=_read_only_verification,
            )
            if event.artifact is not None:
                self._verify_reference(event.artifact)
                self._validate_event_artifact(
                    plan,
                    events,
                    event,
                    validate_scope_bindings=validate_scope_bindings,
                    _read_only_verification=_read_only_verification,
                )
            events.append(event)
        return events

    def _validate_new_event(
        self,
        plan: ResearchPlanGraph,
        events: list[WorkNodeEvent],
        event: WorkNodeEvent,
        *,
        validate_scope_bindings: bool = True,
        _read_only_verification: bool = False,
    ) -> None:
        node = _find_node(plan, event.work_node_id)
        if plan.schema_version == "3.0.0" and event.scope_binding is None:
            raise PlanExecutionError("Plan v3 WorkNode events require a delivery-scope binding")
        event_contract_id = (
            str(event.scope_binding.get("delivery_scope_contract_id", ""))
            if event.scope_binding is not None
            else None
        )
        prior_contract_ids = {
            str(item.scope_binding.get("delivery_scope_contract_id", ""))
            for item in events
            if item.scope_binding is not None
        }
        if (
            event_contract_id is not None
            and prior_contract_ids
            and prior_contract_ids != {event_contract_id}
        ):
            raise PlanExecutionError(
                "WorkNode events in one plan use different delivery-scope contracts"
            )
        if events and event.max_attempts != events[0].max_attempts:
            raise PlanExecutionError("WorkNode event changed the plan retry boundary")
        expected_artifact_type = {
            WorkNodeEventType.EXECUTION_STARTED: None,
            WorkNodeEventType.EXECUTION_SUCCEEDED: "analysis_stage_manifest",
            WorkNodeEventType.EXECUTION_FAILED: None,
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED: "work_node_terminal_record",
            WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED: "work_node_terminal_record",
            WorkNodeEventType.REVIEW_APPROVED: "work_node_completion",
            WorkNodeEventType.REVIEW_REVISION_REQUIRED: "analysis_final_manifest",
            WorkNodeEventType.REVIEW_BLOCKED: "analysis_final_manifest",
        }[event.event_type]
        observed_artifact_type = (
            event.artifact.artifact_type if event.artifact is not None else None
        )
        if observed_artifact_type != expected_artifact_type:
            raise PlanExecutionError(
                "WorkNode event has the wrong Artifact type for its event type"
            )
        local = [item for item in events if item.work_node_id == node.work_node_id]
        latest = local[-1] if local else None
        attempt_count = sum(
            item.event_type is WorkNodeEventType.EXECUTION_STARTED for item in local
        )
        if event.event_type is WorkNodeEventType.EXECUTION_STARTED:
            if event.scope_binding is not None and validate_scope_bindings:
                from pca_research_agent.planning.scope_binding import (
                    PlanScopeBindingError,
                    validate_work_node_scope_binding,
                )

                try:
                    validate_work_node_scope_binding(
                        self._runs_root,
                        plan=plan,
                        node=node,
                        binding=event.scope_binding,
                        capability_registry=self._capability_registry,
                        workflow_registry=self._workflow_registry,
                        _read_only_verification=_read_only_verification,
                    )
                except PlanScopeBindingError as error:
                    raise PlanExecutionError(str(error)) from error
            state = self._derive_state(
                plan,
                events,
                validate_scope_bindings=validate_scope_bindings,
                _read_only_verification=_read_only_verification,
            ).node(node.work_node_id)
            if not state.can_execute:
                raise PlanExecutionError(
                    f"EXECUTION_STARTED cannot follow runtime status {state.status.value}"
                )
            if event.attempt_number != attempt_count + 1:
                raise PlanExecutionError("WorkNode attempt number is not contiguous")
        elif event.event_type in {
            WorkNodeEventType.EXECUTION_SUCCEEDED,
            WorkNodeEventType.EXECUTION_FAILED,
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
        }:
            if (
                latest is None
                or latest.event_type is not WorkNodeEventType.EXECUTION_STARTED
                or latest.attempt_id != event.attempt_id
                or latest.attempt_number != event.attempt_number
                or latest.scope_binding != event.scope_binding
            ):
                raise PlanExecutionError(
                    f"{event.event_type.value} must follow its EXECUTION_STARTED event"
                )
        elif event.event_type in {
            WorkNodeEventType.REVIEW_APPROVED,
            WorkNodeEventType.REVIEW_REVISION_REQUIRED,
            WorkNodeEventType.REVIEW_BLOCKED,
        }:
            if (
                latest is None
                or latest.event_type is not WorkNodeEventType.EXECUTION_SUCCEEDED
                or latest.attempt_id != event.attempt_id
                or latest.attempt_number != event.attempt_number
                or latest.scope_binding != event.scope_binding
            ):
                raise PlanExecutionError(
                    f"{event.event_type.value} must follow EXECUTION_SUCCEEDED"
                )

    def _derive_state(
        self,
        plan: ResearchPlanGraph,
        events: list[WorkNodeEvent],
        *,
        validate_scope_bindings: bool = True,
        _read_only_verification: bool = False,
    ) -> PlanExecutionState:
        if validate_scope_bindings:
            inherited = self.validate_inherited_completion_records(
                plan,
                _read_only_verification=_read_only_verification,
            )
        else:
            inherited = {
                record.work_node_id: (
                    RuntimeArtifactReference.from_dict(record.work_node_completion_artifact),
                    record,
                )
                for record in plan.inherited_completion_records
            }
        by_node = {
            node.work_node_id: [
                event for event in events if event.work_node_id == node.work_node_id
            ]
            for node in plan.nodes
        }
        resolved: dict[str, WorkNodeRuntimeState] = {}
        visiting: set[str] = set()
        max_attempts = events[0].max_attempts if events else self._max_attempts

        def resolve(node: WorkNode) -> WorkNodeRuntimeState:
            if node.work_node_id in resolved:
                return resolved[node.work_node_id]
            if node.work_node_id in visiting:
                raise PlanExecutionError("ResearchPlanGraph dependencies contain a cycle")
            visiting.add(node.work_node_id)
            dependency_states = [
                resolve(_find_node(plan, dependency)) for dependency in node.dependencies
            ]
            local = by_node[node.work_node_id]
            attempts = sum(
                event.event_type is WorkNodeEventType.EXECUTION_STARTED for event in local
            )
            latest = local[-1] if local else None
            completion = (
                latest.artifact
                if latest is not None and latest.event_type is WorkNodeEventType.REVIEW_APPROVED
                else None
            )
            inherited_completion = inherited.get(node.work_node_id)
            if inherited_completion is not None:
                if local:
                    raise PlanExecutionError(
                        "Inherited WorkNode completion conflicts with local events"
                    )
                completion = inherited_completion[0]
            completed_dependencies = tuple(
                state.work_node_id
                for state in dependency_states
                if state.status is WorkNodeRuntimeStatus.COMPLETED
            )
            blocking_dependencies = tuple(
                state.work_node_id
                for state in dependency_states
                if state.status
                in {
                    WorkNodeRuntimeStatus.BLOCKED,
                    WorkNodeRuntimeStatus.BLOCKED_BY_DEPENDENCY,
                }
            )
            status = (
                WorkNodeRuntimeStatus.COMPLETED
                if inherited_completion is not None
                else _local_runtime_status(node, latest, attempts, max_attempts)
            )
            if (
                inherited_completion is None
                and latest is None
                and node.status is WorkNodeStatus.READY
            ):
                if blocking_dependencies:
                    status = WorkNodeRuntimeStatus.BLOCKED_BY_DEPENDENCY
                elif len(completed_dependencies) != len(dependency_states):
                    status = WorkNodeRuntimeStatus.WAITING_DEPENDENCIES
            active_attempt = (
                latest.attempt_id
                if latest is not None and latest.event_type is WorkNodeEventType.EXECUTION_STARTED
                else None
            )
            can_execute = status in {
                WorkNodeRuntimeStatus.READY,
                WorkNodeRuntimeStatus.FAILED_RETRYABLE,
                WorkNodeRuntimeStatus.REVISION_REQUIRED,
            }
            if plan.schema_version in {"6.0.0", "6.1.0"}:
                can_execute = False  # Dedicated task receipts, never analysis execution.
            result = WorkNodeRuntimeState(
                work_node_id=node.work_node_id,
                status=status,
                attempt_count=attempts,
                max_attempts=max_attempts,
                active_attempt_id=active_attempt,
                dependencies=node.dependencies,
                completed_dependencies=completed_dependencies,
                blocking_dependencies=blocking_dependencies,
                completion_artifact=completion,
                last_event_id=latest.event_id if latest is not None else None,
                can_execute=can_execute,
            )
            visiting.remove(node.work_node_id)
            resolved[node.work_node_id] = result
            return result

        nodes = tuple(resolve(node) for node in plan.nodes)
        if nodes and all(node.status is WorkNodeRuntimeStatus.COMPLETED for node in nodes):
            status = PlanRuntimeStatus.COMPLETED
        elif any(
            node.status
            in {
                WorkNodeRuntimeStatus.BLOCKED,
                WorkNodeRuntimeStatus.BLOCKED_BY_DEPENDENCY,
            }
            for node in nodes
        ):
            status = PlanRuntimeStatus.BLOCKED
        else:
            status = PlanRuntimeStatus.ACTIVE
        return PlanExecutionState(
            schema_version="1.0.0",
            task_id=plan.task_id,
            plan_id=plan.plan_id,
            plan_version=plan.plan_version,
            status=status,
            event_count=len(events),
            last_event_id=events[-1].event_id if events else None,
            event_log_relative_path=self._event_log_path(plan)
            .relative_to(self._runs_root)
            .as_posix(),
            nodes=nodes,
        )

    def validate_inherited_completion_records(
        self,
        plan: ResearchPlanGraph,
        *,
        _read_only_verification: bool = False,
    ) -> dict[
        str,
        tuple[RuntimeArtifactReference, InheritedCompletionRecord],
    ]:
        records = plan.inherited_completion_records
        if plan.schema_version != "3.0.0":
            if records:
                raise PlanExecutionError(
                    "Only ResearchPlanGraph v3 may inherit WorkNode completions"
                )
            return {}

        from pca_research_agent.planning.scope_binding import (
            PlanScopeBindingError,
            build_work_node_scope_binding,
            validate_plan_delivery_scope_identity,
        )

        try:
            target_scope = validate_plan_delivery_scope_identity(
                self._runs_root,
                plan=plan,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
                _read_only_verification=_read_only_verification,
            )
        except PlanScopeBindingError as error:
            raise PlanExecutionError(str(error)) from error

        if plan.change_summary is None:
            raise PlanExecutionError("Plan v3 has no change summary")
        retained_ids = set(plan.change_summary.retained_work_node_ids)
        record_ids = [record.work_node_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            raise PlanExecutionError("Inherited completion records repeat a WorkNode")
        if not set(record_ids).issubset(retained_ids):
            raise PlanExecutionError("Inherited completion records include a non-retained WorkNode")

        validated: dict[
            str,
            tuple[RuntimeArtifactReference, InheritedCompletionRecord],
        ] = {}
        for record in records:
            if (
                record.schema_version != "1.0.0"
                or not WORK_NODE_ID_PATTERN.fullmatch(record.work_node_id)
                or not PLAN_ID_PATTERN.fullmatch(record.ancestor_plan_id)
                or record.ancestor_plan_version < 1
                or not EVENT_ID_PATTERN.fullmatch(record.ancestor_completion_event_id)
                or not SHA256_PATTERN.fullmatch(record.ancestor_work_node_sha256)
                or not SHA256_PATTERN.fullmatch(record.current_work_node_sha256)
            ):
                raise PlanExecutionError("Inherited completion record is invalid")
            node = _find_node(plan, record.work_node_id)
            current_digest = work_node_sha256(
                node,
                plan_schema_version=plan.schema_version,
            )
            if record.current_work_node_sha256 != current_digest:
                raise PlanExecutionError("Inherited completion current WorkNode digest changed")

            ancestor = self._load_plan(plan.task_id, record.ancestor_plan_id)
            if (
                ancestor.plan_version != record.ancestor_plan_version
                or ancestor.plan_version >= plan.plan_version
            ):
                raise PlanExecutionError("Inherited completion ancestor version changed")
            ancestor_node = _find_node(ancestor, record.work_node_id)
            if (
                work_node_sha256(
                    ancestor_node,
                    plan_schema_version=ancestor.schema_version,
                )
                != record.ancestor_work_node_sha256
            ):
                raise PlanExecutionError("Inherited completion ancestor WorkNode digest changed")
            self._validate_retained_lineage(
                current=plan,
                ancestor=ancestor,
                work_node_id=record.work_node_id,
                work_node_digest=current_digest,
            )

            reference = RuntimeArtifactReference.from_dict(record.work_node_completion_artifact)
            if reference.artifact_type != "work_node_completion":
                raise PlanExecutionError("Inherited completion has the wrong Artifact type")
            completion = self._validate_completion(
                ancestor,
                ancestor_node,
                reference,
                _read_only_verification=_read_only_verification,
            )
            coordination = (
                ResearchPlanStore(self._runs_root).lineage_read_lock(task_id=ancestor.task_id)
                if _read_only_verification
                else self._lineage_and_plan_lock(ancestor)
            )
            with coordination:
                ancestor_events = self._load_events(
                    ancestor,
                    validate_scope_bindings=False,
                    _read_only_verification=_read_only_verification,
                )
            approved_event = _latest_node_event(
                ancestor_events,
                record.work_node_id,
            )
            if (
                approved_event is None
                or approved_event.event_id != record.ancestor_completion_event_id
                or approved_event.event_type is not WorkNodeEventType.REVIEW_APPROVED
                or approved_event.artifact != reference
            ):
                raise PlanExecutionError(
                    "Inherited completion is not the ancestor's current approval"
                )
            source_binding = completion.get("scope_binding")
            if (
                completion.get("schema_version") != "2.0.0"
                or not isinstance(source_binding, Mapping)
                or dict(source_binding) != record.source_scope_binding
            ):
                raise PlanExecutionError(
                    "Inherited completion lacks its exact source scope binding"
                )
            try:
                target_binding = build_work_node_scope_binding(
                    target_scope,
                    plan=plan,
                    node=node,
                )
            except PlanScopeBindingError as error:
                raise PlanExecutionError(str(error)) from error
            if _inheritance_scope_signature(record.source_scope_binding) != (
                _inheritance_scope_signature(target_binding)
            ):
                raise PlanExecutionError(
                    "Inherited completion delivery scope differs from the current plan"
                )
            validated[node.work_node_id] = (reference, record)

        for work_node_id in record_ids:
            node = _find_node(plan, work_node_id)
            if any(dependency not in validated for dependency in node.dependencies):
                raise PlanExecutionError("Inherited completion has a dependency that must be rerun")
        return validated

    def validate_plan_revision_for_persistence(
        self,
        plan: ResearchPlanGraph,
    ) -> None:
        """Validate one v3 revision completely before its immutable write."""

        if (
            plan.schema_version != "3.0.0"
            or plan.parent_plan_id is None
            or plan.parent_plan_version is None
            or plan.plan_series_id is None
            or plan.change_summary is None
        ):
            raise PlanExecutionError("Plan v3 lineage metadata is incomplete")
        parent = self._load_plan(plan.task_id, plan.parent_plan_id)
        expected_series = parent.plan_series_id or derive_root_plan_series_id(
            task_id=parent.task_id,
            root_plan_id=parent.plan_id,
        )
        if (
            parent.plan_version != plan.parent_plan_version
            or plan.plan_version != parent.plan_version + 1
            or plan.plan_series_id != expected_series
            or plan.change_summary != derive_plan_change_summary(parent.nodes, plan.nodes)
        ):
            raise PlanExecutionError("Plan v3 lineage metadata is inconsistent")
        with self._lineage_and_plan_lock(parent):
            parent_events = tuple(
                self._load_events(
                    parent,
                    validate_scope_bindings=False,
                )
            )
            parent_state = self._derive_state(
                parent,
                list(parent_events),
                validate_scope_bindings=False,
            )
        if plan.source_last_event_id != parent_state.last_event_id:
            raise PlanExecutionError("Plan v3 source event snapshot differs from its parent")

        from pca_research_agent.planning.scope_binding import (
            PlanScopeBindingError,
            validate_delivery_scope_transition,
            validate_plan_delivery_scope_identity,
        )

        try:
            target_scope = validate_plan_delivery_scope_identity(
                self._runs_root,
                plan=plan,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
            validate_delivery_scope_transition(
                self._runs_root,
                source_plan=parent,
                target=target_scope,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
            )
        except PlanScopeBindingError as error:
            raise PlanExecutionError(str(error)) from error
        expected_records = self.build_inherited_completion_records(
            source_plan=parent,
            candidate_plan=plan,
            source_state=parent_state,
            source_events=parent_events,
            target_scope=target_scope,
        )
        if plan.inherited_completion_records != expected_records:
            raise PlanExecutionError(
                "Plan v3 inherited completions were not deterministically derived"
            )
        self.validate_inherited_completion_records(plan)

    def _validate_retained_lineage(
        self,
        *,
        current: ResearchPlanGraph,
        ancestor: ResearchPlanGraph,
        work_node_id: str,
        work_node_digest: str,
    ) -> None:
        cursor = current
        visited: set[str] = set()
        while cursor.plan_id != ancestor.plan_id:
            if cursor.plan_id in visited:
                raise PlanExecutionError("ResearchPlanGraph lineage contains a cycle")
            visited.add(cursor.plan_id)
            summary = cursor.change_summary
            if (
                cursor.parent_plan_id is None
                or cursor.parent_plan_version is None
                or summary is None
                or work_node_id not in summary.retained_work_node_ids
                or work_node_id in summary.modified_work_node_ids
                or work_node_id in summary.removed_work_node_ids
            ):
                raise PlanExecutionError(
                    "Inherited WorkNode was not exactly retained through its lineage"
                )
            parent = self._load_plan(cursor.task_id, cursor.parent_plan_id)
            if (
                parent.plan_version != cursor.parent_plan_version
                or parent.plan_version + 1 != cursor.plan_version
                or parent.task_id != cursor.task_id
                or (
                    cursor.plan_series_id is not None
                    and parent.plan_series_id is not None
                    and cursor.plan_series_id != parent.plan_series_id
                )
                or work_node_sha256(
                    _find_node(parent, work_node_id),
                    plan_schema_version=parent.schema_version,
                )
                != work_node_digest
            ):
                raise PlanExecutionError("Inherited WorkNode lineage is inconsistent")
            cursor = parent
        if cursor.plan_version != ancestor.plan_version:
            raise PlanExecutionError("Inherited completion ancestor is not in lineage")

    def _scope_binding_for_start(
        self,
        *,
        plan: ResearchPlanGraph,
        node: WorkNode,
        delivery_scope_contract_id: str | None,
    ) -> dict[str, Any] | None:
        from pca_research_agent.planning.scope_binding import (
            PlanScopeBindingError,
            build_work_node_scope_binding,
            load_approved_delivery_scope,
            validate_plan_delivery_scope_identity,
        )

        try:
            if plan.schema_version == "3.0.0":
                approved = validate_plan_delivery_scope_identity(
                    self._runs_root,
                    plan=plan,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                )
                if (
                    delivery_scope_contract_id is not None
                    and delivery_scope_contract_id != approved.bundle.delivery_scope_contract_id
                ):
                    raise PlanExecutionError(
                        "Execution contract differs from ResearchPlanGraph contract"
                    )
            elif delivery_scope_contract_id is not None:
                approved = load_approved_delivery_scope(
                    self._runs_root,
                    task_id=plan.task_id,
                    delivery_scope_contract_id=delivery_scope_contract_id,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                )
            else:
                return None
            return build_work_node_scope_binding(
                approved,
                plan=plan,
                node=node,
            )
        except PlanScopeBindingError as error:
            raise PlanExecutionError(str(error)) from error

    def _stage_reference(
        self,
        plan: ResearchPlanGraph,
        node: WorkNode,
        attempt_id: str,
        stage: Mapping[str, Any],
        *,
        expected_plan_context: Mapping[str, Any] | None = None,
    ) -> RuntimeArtifactReference:
        if not ATTEMPT_ID_PATTERN.fullmatch(attempt_id):
            raise PlanExecutionError("Invalid attempt_id")
        _validate_stage_identity(
            plan,
            node,
            stage,
            expected_plan_context=expected_plan_context,
        )
        analysis_id = str(stage.get("analysis_id", ""))
        path = self._analysis_path(plan.task_id, analysis_id) / "stage_manifest.json"
        if not path.is_file():
            raise PlanExecutionError("Workflow did not persist its stage manifest")
        persisted = _load_json_object(path)
        if dict(persisted) != dict(stage):
            raise PlanExecutionError("Returned stage manifest differs from persisted Artifact")
        return self._reference(
            path,
            artifact_type="analysis_stage_manifest",
            media_type="application/json",
        )

    def _load_review_bundle(
        self,
        task_id: str,
        analysis_id: str,
    ) -> tuple[
        Mapping[str, Any],
        Mapping[str, Any],
        RuntimeArtifactReference,
        RuntimeArtifactReference,
    ]:
        bundle = self._analysis_path(task_id, analysis_id)
        stage_path = bundle / "stage_manifest.json"
        final_path = bundle / "final_manifest.json"
        index_path = bundle / "final_artifact_index.json"
        stage = _load_json_object(stage_path)
        final = _load_json_object(final_path)
        index = _load_json_object(index_path)
        if (
            stage.get("task_id") != task_id
            or stage.get("analysis_id") != analysis_id
            or final.get("task_id") != task_id
            or final.get("analysis_id") != analysis_id
            or index.get("task_id") != task_id
            or index.get("analysis_id") != analysis_id
        ):
            raise PlanExecutionError("Analysis review bundle identity is invalid")
        stage_hash = sha256_file(stage_path)
        if (
            final.get("stage_manifest_relative_path")
            != stage_path.relative_to(self._runs_root).as_posix()
            or final.get("stage_manifest_sha256") != stage_hash
            or index.get("stage_manifest_sha256") != stage_hash
        ):
            raise PlanExecutionError("Analysis review is not bound to its stage manifest")
        files = index.get("files")
        if not isinstance(files, list) or len(files) != 2:
            raise PlanExecutionError("Analysis final Artifact index is invalid")
        references = [
            RuntimeArtifactReference.from_dict(item) for item in files if isinstance(item, Mapping)
        ]
        if len(references) != 2:
            raise PlanExecutionError("Analysis final Artifact references are invalid")
        for reference in references:
            self._verify_reference(reference)
        scientific_review_payload = final.get("scientific_review")
        if not isinstance(scientific_review_payload, Mapping):
            raise PlanExecutionError("Analysis final scientific review reference is invalid")
        scientific_review_reference = RuntimeArtifactReference.from_dict(scientific_review_payload)
        if scientific_review_reference not in references:
            raise PlanExecutionError(
                "Analysis final scientific review differs from its Artifact index"
            )
        final_reference = next(
            (
                reference
                for reference in references
                if reference.artifact_type == "analysis_final_manifest"
            ),
            None,
        )
        if (
            final_reference is None
            or final_reference.relative_path != final_path.relative_to(self._runs_root).as_posix()
        ):
            raise PlanExecutionError("Analysis final manifest is absent from its index")
        final_index_reference = self._reference(
            index_path,
            artifact_type="analysis_final_artifact_index",
            media_type="application/json",
        )
        return stage, final, final_reference, final_index_reference

    def _persist_completion_locked(
        self,
        *,
        plan: ResearchPlanGraph,
        node: WorkNode,
        success_event: WorkNodeEvent,
        stage: Mapping[str, Any],
        final: Mapping[str, Any],
        final_reference: RuntimeArtifactReference,
        final_index_reference: RuntimeArtifactReference,
    ) -> RuntimeArtifactReference:
        if final.get("status") != "APPROVED":
            raise PlanExecutionError("Only APPROVED analyses can complete a WorkNode")
        stage_reference = success_event.artifact
        if stage_reference is None:
            raise PlanExecutionError("Successful WorkNode event lacks stage Artifact")
        base = {
            "schema_version": ("2.0.0" if success_event.scope_binding is not None else "1.0.0"),
            "completion_id": "",
            "task_id": plan.task_id,
            "plan_id": plan.plan_id,
            "plan_version": plan.plan_version,
            "work_node_id": node.work_node_id,
            "question_node_id": node.question_node_id,
            "capability_id": node.capability_id,
            "capability_version": node.capability_version,
            "attempt_id": success_event.attempt_id,
            "attempt_number": success_event.attempt_number,
            "analysis_id": str(stage["analysis_id"]),
            "stage_manifest": stage_reference.to_dict(),
            "final_manifest": final_reference.to_dict(),
            "final_artifact_index": final_index_reference.to_dict(),
            "outcome": "APPROVED",
            "completed_at_utc": str(final["finalized_at_utc"]),
            "releases_dependents": True,
        }
        if success_event.scope_binding is not None:
            base["scope_binding"] = success_event.scope_binding
        completion_id = _completion_id(base)
        completion = {**base, "completion_id": completion_id}
        content = _canonical_json_bytes(completion)
        path = (
            self._execution_directory(plan)
            / "completions"
            / node.work_node_id
            / "work_node_completion.json"
        )
        if path.exists():
            existing = path.read_bytes()
            if existing != content:
                raise PlanExecutionError("WorkNode completion Artifact already differs")
        else:
            _write_private(path, content)
        reference = self._reference(
            path,
            artifact_type="work_node_completion",
            media_type="application/json",
        )
        self._validate_completion(plan, node, reference)
        return reference

    def _validate_completion(
        self,
        plan: ResearchPlanGraph,
        node: WorkNode,
        reference: RuntimeArtifactReference,
        *,
        validate_scope_bindings: bool = True,
        _read_only_verification: bool = False,
    ) -> Mapping[str, Any]:
        path = self._verify_reference(reference)
        expected_path = (
            self._execution_directory(plan)
            / "completions"
            / node.work_node_id
            / "work_node_completion.json"
        )
        if path != expected_path:
            raise PlanExecutionError("WorkNode completion Artifact path is non-canonical")
        completion = _load_json_object(path)
        required = {
            "schema_version",
            "completion_id",
            "task_id",
            "plan_id",
            "plan_version",
            "work_node_id",
            "question_node_id",
            "capability_id",
            "capability_version",
            "attempt_id",
            "attempt_number",
            "analysis_id",
            "stage_manifest",
            "final_manifest",
            "final_artifact_index",
            "outcome",
            "completed_at_utc",
            "releases_dependents",
        }
        schema_version = completion.get("schema_version")
        if schema_version == "2.0.0":
            required.add("scope_binding")
        if set(completion) != required:
            raise PlanExecutionError("WorkNode completion fields do not match schema")
        if (
            schema_version not in {"1.0.0", "2.0.0"}
            or completion.get("task_id") != plan.task_id
            or completion.get("plan_id") != plan.plan_id
            or completion.get("plan_version") != plan.plan_version
            or completion.get("work_node_id") != node.work_node_id
            or completion.get("question_node_id") != node.question_node_id
            or completion.get("capability_id") != node.capability_id
            or completion.get("capability_version") != node.capability_version
            or completion.get("outcome") != "APPROVED"
            or completion.get("releases_dependents") is not True
        ):
            raise PlanExecutionError("WorkNode completion identity or outcome is invalid")
        if schema_version == "2.0.0":
            binding = completion.get("scope_binding")
            if not isinstance(binding, Mapping):
                raise PlanExecutionError("WorkNode completion scope binding is invalid")
            if validate_scope_bindings:
                from pca_research_agent.planning.scope_binding import (
                    PlanScopeBindingError,
                    validate_work_node_scope_binding,
                )

                try:
                    validate_work_node_scope_binding(
                        self._runs_root,
                        plan=plan,
                        node=node,
                        binding=binding,
                        capability_registry=self._capability_registry,
                        workflow_registry=self._workflow_registry,
                        _read_only_verification=_read_only_verification,
                    )
                except PlanScopeBindingError as error:
                    raise PlanExecutionError(str(error)) from error
        if not COMPLETION_ID_PATTERN.fullmatch(
            str(completion.get("completion_id", ""))
        ) or _completion_id(dict(completion)) != completion.get("completion_id"):
            raise PlanExecutionError("WorkNode completion content hash is invalid")
        stage_payload = completion.get("stage_manifest")
        final_payload = completion.get("final_manifest")
        final_index_payload = completion.get("final_artifact_index")
        if (
            not isinstance(stage_payload, Mapping)
            or not isinstance(final_payload, Mapping)
            or not isinstance(final_index_payload, Mapping)
        ):
            raise PlanExecutionError("WorkNode completion source Artifacts are invalid")
        stage_reference = RuntimeArtifactReference.from_dict(stage_payload)
        final_reference = RuntimeArtifactReference.from_dict(final_payload)
        final_index_reference = RuntimeArtifactReference.from_dict(final_index_payload)
        stage_path = self._verify_reference(stage_reference)
        final_path = self._verify_reference(final_reference)
        stage = _load_json_object(stage_path)
        final = _load_json_object(final_path)
        _validate_stage_identity(plan, node, stage)
        _, _, bundled_final_reference, bundled_index_reference = self._load_review_bundle(
            plan.task_id, str(stage.get("analysis_id", ""))
        )
        if (
            completion.get("analysis_id") != stage.get("analysis_id")
            or final.get("analysis_id") != stage.get("analysis_id")
            or final.get("status") != "APPROVED"
            or final.get("stage_manifest_sha256") != stage_reference.sha256
            or final.get("workflow_id") != node.capability_id
            or final.get("workflow_version") != node.capability_version
            or final_reference != bundled_final_reference
            or final_index_reference != bundled_index_reference
        ):
            raise PlanExecutionError("WorkNode completion sources are inconsistent")
        return completion

    def _validate_event_artifact(
        self,
        plan: ResearchPlanGraph,
        preceding_events: list[WorkNodeEvent],
        event: WorkNodeEvent,
        *,
        validate_scope_bindings: bool = True,
        _read_only_verification: bool = False,
    ) -> None:
        if event.artifact is None:
            return
        node = _find_node(plan, event.work_node_id)
        artifact_path = self._verify_reference(event.artifact)
        if event.event_type is WorkNodeEventType.EXECUTION_SUCCEEDED:
            stage = _load_json_object(artifact_path)
            _validate_stage_identity(plan, node, stage)
            _validate_stage_attempt_context(stage, event)
            expected_path = (
                self._analysis_path(plan.task_id, str(stage.get("analysis_id", "")))
                / "stage_manifest.json"
            )
            if artifact_path != expected_path:
                raise PlanExecutionError("WorkNode stage Artifact path is non-canonical")
            return
        if event.event_type in {
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
        }:
            terminal = _load_json_object(artifact_path)
            self._validate_terminal_record(
                plan=plan,
                node=node,
                event=event,
                preceding_events=preceding_events,
                terminal=terminal,
                artifact_path=artifact_path,
            )
            return
        preceding = _latest_node_event(preceding_events, node.work_node_id)
        if (
            preceding is None
            or preceding.event_type is not WorkNodeEventType.EXECUTION_SUCCEEDED
            or preceding.artifact is None
        ):
            raise PlanExecutionError("WorkNode review Artifact lacks its stage event")
        if event.event_type is WorkNodeEventType.REVIEW_APPROVED:
            completion = self._validate_completion(
                plan,
                node,
                event.artifact,
                validate_scope_bindings=validate_scope_bindings,
                _read_only_verification=_read_only_verification,
            )
            if (
                completion.get("attempt_id") != event.attempt_id
                or completion.get("attempt_number") != event.attempt_number
                or completion.get("stage_manifest") != preceding.artifact.to_dict()
                or completion.get("scope_binding") != event.scope_binding
            ):
                raise PlanExecutionError("WorkNode completion does not match its execution attempt")
            return
        final = _load_json_object(artifact_path)
        expected_status = {
            WorkNodeEventType.REVIEW_REVISION_REQUIRED: "REVISION_REQUIRED",
            WorkNodeEventType.REVIEW_BLOCKED: "BLOCKED",
        }[event.event_type]
        analysis_id = str(final.get("analysis_id", ""))
        stage, bundled_final, bundled_reference, _ = self._load_review_bundle(
            plan.task_id,
            analysis_id,
        )
        _validate_stage_identity(plan, node, stage)
        if (
            dict(final) != dict(bundled_final)
            or event.artifact != bundled_reference
            or final.get("status") != expected_status
            or final.get("stage_manifest_sha256") != preceding.artifact.sha256
        ):
            raise PlanExecutionError("WorkNode review Artifact is inconsistent")

    def _validate_terminal_record(
        self,
        *,
        plan: ResearchPlanGraph,
        node: WorkNode,
        event: WorkNodeEvent,
        preceding_events: list[WorkNodeEvent],
        terminal: Mapping[str, Any],
        artifact_path: Path,
    ) -> None:
        terminal_id = str(terminal.get("terminal_record_id", ""))
        try:
            persisted, terminal_reference = DependentProtocolStore(self._runs_root).load_terminal(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                terminal_record_id=terminal_id,
            )
        except DependentProtocolError as error:
            raise PlanExecutionError(str(error)) from error
        expected_terminal_path = (
            self._execution_directory(plan)
            / "dependent_terminals"
            / terminal_id
            / "terminal_record.json"
        )
        if (
            dict(terminal) != persisted
            or artifact_path != expected_terminal_path
            or event.artifact is None
            or event.artifact.to_dict() != terminal_reference
            or any(node.work_node_id in item.dependencies for item in plan.nodes)
            or terminal.get("task_id") != plan.task_id
            or terminal.get("plan_id") != plan.plan_id
            or terminal.get("plan_version") != plan.plan_version
            or terminal.get("work_node_id") != node.work_node_id
            or terminal.get("question_node_id") != node.question_node_id
            or terminal.get("capability_id") != node.capability_id
            or terminal.get("capability_version") != node.capability_version
            or terminal.get("attempt_id") != event.attempt_id
            or terminal.get("attempt_number") != event.attempt_number
            or terminal.get("scope_binding") != event.scope_binding
            or terminal.get("terminal_protocol") != "OPTIONAL_VERIFIER"
            or terminal.get("releases_dependents") is not False
            or terminal.get("can_change_primary_result") is not False
            or terminal.get("can_enter_claim_ledger") is not False
        ):
            raise PlanExecutionError("WorkNode terminal record authority is inconsistent")
        expected_event = {
            "PASS": WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            "BLOCKED": WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
        }.get(str(terminal.get("terminal_status", "")))
        if expected_event is not event.event_type:
            raise PlanExecutionError("WorkNode terminal status and event type disagree")

        started = _latest_node_event(preceding_events, node.work_node_id)
        if started is None or started.event_type is not WorkNodeEventType.EXECUTION_STARTED:
            raise PlanExecutionError("WorkNode terminal lacks its exact start event")
        context_reference = RuntimeArtifactReference.from_dict(
            _mapping_field(terminal, "attempt_context_artifact")
        )
        context_path = self._verify_reference(context_reference)
        try:
            context, authoritative_context_reference = DependentProtocolStore(
                self._runs_root
            ).load_context(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
                attempt_context_id=str(terminal["attempt_context_id"]),
            )
        except DependentProtocolError as error:
            raise PlanExecutionError(str(error)) from error
        if (
            context_reference.to_dict() != authoritative_context_reference
            or context_path
            != self._execution_directory(plan)
            / "dependent_contexts"
            / str(terminal["attempt_context_id"])
            / "attempt_context.json"
        ):
            raise PlanExecutionError("Dependent attempt context path is non-canonical")

        release_reference = RuntimeArtifactReference.from_dict(
            _mapping_field(terminal, "execution_release_artifact")
        )
        binding_reference = RuntimeArtifactReference.from_dict(
            _mapping_field(terminal, "work_node_input_binding_artifact")
        )
        self._verify_reference(release_reference)
        self._verify_reference(binding_reference)
        from pca_research_agent.coordinator.execution import (
            CoordinatorExecutionError,
            WorkNodeExecutionReleaseStore,
        )
        from pca_research_agent.coordinator.input_binding import (
            WorkNodeInputBindingError,
            WorkNodeInputBindingStore,
        )

        try:
            release, authoritative_release_reference = WorkNodeExecutionReleaseStore(
                self._runs_root
            ).load(
                task_id=plan.task_id,
                execution_release_id=str(terminal["execution_release_id"]),
            )
            binding, authoritative_binding_reference = WorkNodeInputBindingStore(
                self._runs_root
            ).load(
                task_id=plan.task_id,
                binding_id=str(terminal["work_node_input_binding_id"]),
            )
        except (CoordinatorExecutionError, WorkNodeInputBindingError) as error:
            raise PlanExecutionError(str(error)) from error
        if (
            release_reference.to_dict() != authoritative_release_reference
            or binding_reference.to_dict() != authoritative_binding_reference
        ):
            raise PlanExecutionError("Dependent release or binding Artifact is non-authoritative")
        try:
            validate_context_predecessor(
                context=context,
                release=release,
                release_artifact=release_reference.to_dict(),
                binding=binding,
                started_event=started.to_dict(),
            )
        except DependentProtocolError as error:
            raise PlanExecutionError(str(error)) from error
        if (
            release.get("schema_version") != "3.0.0"
            or release.get("status") != "READY_FOR_DEPENDENT_EXECUTION"
            or release.get("dependent_execution_enabled") is not True
            or terminal.get("execution_release_id") != release.get("execution_release_id")
            or terminal.get("work_node_input_binding_id")
            != binding.get("work_node_input_binding_id")
            or terminal.get("io_contract_id") != release.get("io_contract_id")
            or terminal.get("io_contract_version") != release.get("io_contract_version")
            or terminal.get("io_contract_sha256") != release.get("io_contract_sha256")
            or terminal.get("dependent_invocation_registry_sha256")
            != release.get("dependent_invocation_registry_sha256")
            or terminal.get("invocation_registration_id")
            != release.get("invocation_registration_id")
            or terminal.get("invocation_registration_sha256")
            != release.get("invocation_registration_sha256")
        ):
            raise PlanExecutionError("Dependent release or binding authority changed")

        manifest_reference = RuntimeArtifactReference.from_dict(
            _mapping_field(terminal, "verifier_manifest_artifact")
        )
        index_reference = RuntimeArtifactReference.from_dict(
            _mapping_field(terminal, "verifier_artifact_index_artifact")
        )
        snapshot_reference = RuntimeArtifactReference.from_dict(
            _mapping_field(terminal, "attempt_context_snapshot_artifact")
        )
        manifest_path = self._verify_reference(manifest_reference)
        index_path = self._verify_reference(index_reference)
        snapshot_path = self._verify_reference(snapshot_reference)
        manifest = _load_json_object(manifest_path)
        index = _load_json_object(index_path)
        if (
            manifest_path.name != "optional_verifier_manifest.json"
            or index_path.name != "artifact_index.json"
            or snapshot_path.name != "dependent_attempt_context.json"
            or snapshot_path.read_bytes() != context_path.read_bytes()
            or manifest.get("task_id") != plan.task_id
            or manifest.get("analysis_id")
            != context.get("adapter_projection", {}).get("analysis_id")
            or manifest.get("verification_id") != context.get("verification_id")
            or manifest.get("verification_id") != terminal.get("verification_id")
            or manifest.get("capability_id") != node.capability_id
            or manifest.get("capability_version") != node.capability_version
            or manifest.get("status") != terminal.get("terminal_status")
            or manifest.get("completed_at_utc") != terminal.get("completed_at_utc")
            or manifest.get("is_optional_cross_implementation_check") is not True
            or manifest.get("can_change_primary_result") is not False
            or manifest.get("can_enter_claim_ledger") is not False
            or index.get("task_id") != plan.task_id
            or index.get("analysis_id") != manifest.get("analysis_id")
            or index.get("verification_id") != manifest.get("verification_id")
        ):
            raise PlanExecutionError("Optional verifier bundle identity is inconsistent")
        manifest_artifacts = manifest.get("artifacts")
        index_files = index.get("files")
        if (
            not isinstance(manifest_artifacts, list)
            or not isinstance(index_files, list)
            or snapshot_reference.to_dict() not in manifest_artifacts
            or snapshot_reference.to_dict() not in index_files
            or manifest_reference.to_dict() not in index_files
        ):
            raise PlanExecutionError("Optional verifier bundle inventory is incomplete")
        from pca_research_agent.analysis.lifelines_verifier_v1_1 import (
            load_context_bound_lifelines_verifier_result_v1_1,
        )
        from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError

        try:
            authoritative_manifest = load_context_bound_lifelines_verifier_result_v1_1(
                task_id=plan.task_id,
                analysis_id=str(context["adapter_projection"]["analysis_id"]),
                runs_root=self._runs_root,
                verification_id=str(context["verification_id"]),
                attempt_context=context,
            )
        except AnalysisWorkflowError as error:
            raise PlanExecutionError(
                "Optional verifier bundle failed deterministic replay"
            ) from error
        if authoritative_manifest != manifest:
            raise PlanExecutionError(
                "Optional verifier manifest differs from its authoritative bundle"
            )
        _validate_manifest_sources_against_binding(manifest=manifest, binding=binding)

    def _verify_reference(self, reference: RuntimeArtifactReference) -> Path:
        relative = Path(reference.relative_path)
        if (
            not relative.parts
            or relative.is_absolute()
            or any(part in {"", ".", ".."} for part in relative.parts)
        ):
            raise PlanExecutionError("Runtime Artifact path escapes runs root")
        path = self._runs_root
        try:
            for component in relative.parts:
                path = path / component
                metadata = path.lstat()
                if stat.S_ISLNK(metadata.st_mode):
                    raise PlanExecutionError("Runtime Artifact path contains a symlink")
        except OSError as error:
            raise PlanExecutionError(f"Runtime Artifact is missing: {path}") from error
        if not stat.S_ISREG(metadata.st_mode):
            raise PlanExecutionError(f"Runtime Artifact is missing: {path}")
        if metadata.st_size != reference.byte_size:
            raise PlanExecutionError(f"Runtime Artifact size changed: {path}")
        if sha256_file(path) != reference.sha256:
            raise PlanExecutionError(f"Runtime Artifact hash changed: {path}")
        return path

    def _reference(
        self,
        path: Path,
        *,
        artifact_type: str,
        media_type: str,
    ) -> RuntimeArtifactReference:
        resolved = path.expanduser().resolve()
        try:
            relative = resolved.relative_to(self._runs_root).as_posix()
        except ValueError as error:
            raise PlanExecutionError("Runtime Artifact path escapes runs root") from error
        return RuntimeArtifactReference(
            artifact_type=artifact_type,
            relative_path=relative,
            sha256=sha256_file(resolved),
            byte_size=resolved.stat().st_size,
            media_type=media_type,
        )

    def _load_plan(self, task_id: str, plan_id: str) -> ResearchPlanGraph:
        """Load any immutable plan for inspection; execution gates live in start paths."""
        try:
            plan = ResearchPlanStore(self._runs_root).load(
                task_id=task_id,
                plan_id=plan_id,
            )
        except ResearchPlanStoreError as error:
            raise PlanExecutionError(str(error)) from error
        return plan

    def _assert_persisted_plan(self, plan: ResearchPlanGraph) -> None:
        persisted = self._load_plan(plan.task_id, plan.plan_id)
        if persisted != plan:
            raise PlanExecutionError(
                "In-memory ResearchPlanGraph differs from its immutable Artifact"
            )
        if plan.status is not PlanStatus.READY or not plan.can_execute:
            raise PlanExecutionError("ResearchPlanGraph is not executable")

    def _analysis_path(self, task_id: str, analysis_id: str) -> Path:
        if not re.fullmatch(r"analysis_[0-9a-f]{16}", analysis_id):
            raise PlanExecutionError("Invalid analysis_id")
        path = (self._runs_root / task_id / "analyses" / analysis_id).resolve()
        try:
            path.relative_to(self._runs_root)
        except ValueError as error:
            raise PlanExecutionError("Analysis path escapes runs root") from error
        return path

    def _execution_directory(self, plan: ResearchPlanGraph) -> Path:
        path = (self._runs_root / plan.task_id / "plans" / plan.plan_id / "execution").resolve()
        try:
            path.relative_to(self._runs_root)
        except ValueError as error:
            raise PlanExecutionError("Plan execution path escapes runs root") from error
        return path

    def _event_log_path(self, plan: ResearchPlanGraph) -> Path:
        return self._execution_directory(plan) / "events.jsonl"

    def _locked(self, plan: ResearchPlanGraph) -> _PlanLock:
        return _PlanLock(self._execution_directory(plan) / "execution.lock")

    @contextmanager
    def _lineage_and_plan_lock(
        self,
        plan: ResearchPlanGraph,
    ) -> Iterator[None]:
        lineage = ResearchPlanStore(self._runs_root).lineage_lock(task_id=plan.task_id)
        with lineage, self._locked(plan):
            yield


class _PlanLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: BinaryIO | None = None
        self._thread_lock: threading.RLock | None = None
        self._key = str(path.expanduser().resolve())
        self._nested = False

    def __enter__(self) -> Self:
        with _PLAN_LOCK_REGISTRY_GUARD:
            self._thread_lock = _PLAN_LOCK_REGISTRY.setdefault(
                self._key,
                threading.RLock(),
            )
        self._thread_lock.acquire()
        depths = getattr(_PLAN_LOCK_LOCAL, "depths", None)
        if depths is None:
            depths = {}
            _PLAN_LOCK_LOCAL.depths = depths
        depth = int(depths.get(self._key, 0))
        depths[self._key] = depth + 1
        if depth > 0:
            self._nested = True
            return self
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            descriptor = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
            self._handle = os.fdopen(descriptor, "r+b", closefd=True)
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
            return self
        except BaseException:
            if self._handle is not None:
                self._handle.close()
            depths[self._key] = depth
            self._thread_lock.release()
            raise

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        depths = getattr(_PLAN_LOCK_LOCAL, "depths", {})
        try:
            if not self._nested and self._handle is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
                self._handle.close()
        finally:
            depth = int(depths.get(self._key, 0))
            if depth <= 1:
                depths.pop(self._key, None)
            else:
                depths[self._key] = depth - 1
            if self._thread_lock is not None:
                self._thread_lock.release()


def _local_runtime_status(
    node: WorkNode,
    latest: WorkNodeEvent | None,
    attempts: int,
    max_attempts: int,
) -> WorkNodeRuntimeStatus:
    if node.status is WorkNodeStatus.BLOCKED:
        return WorkNodeRuntimeStatus.BLOCKED
    if latest is None:
        return WorkNodeRuntimeStatus.READY
    if latest.event_type is WorkNodeEventType.EXECUTION_STARTED:
        return WorkNodeRuntimeStatus.RUNNING
    if latest.event_type is WorkNodeEventType.EXECUTION_SUCCEEDED:
        return WorkNodeRuntimeStatus.REVIEW_REQUIRED
    if latest.event_type is WorkNodeEventType.EXECUTION_FAILED:
        return (
            WorkNodeRuntimeStatus.FAILED_RETRYABLE
            if attempts < max_attempts
            else WorkNodeRuntimeStatus.BLOCKED
        )
    if latest.event_type is WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED:
        return WorkNodeRuntimeStatus.COMPLETED
    if latest.event_type is WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED:
        return WorkNodeRuntimeStatus.BLOCKED
    if latest.event_type is WorkNodeEventType.REVIEW_REVISION_REQUIRED:
        return (
            WorkNodeRuntimeStatus.REVISION_REQUIRED
            if attempts < max_attempts
            else WorkNodeRuntimeStatus.BLOCKED
        )
    if latest.event_type is WorkNodeEventType.REVIEW_APPROVED:
        return WorkNodeRuntimeStatus.COMPLETED
    return WorkNodeRuntimeStatus.BLOCKED


def _runtime_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise PlanExecutionError("Plan Runtime clock must return an aware UTC time")
    if value.utcoffset() != UTC.utcoffset(value):
        raise PlanExecutionError("Plan Runtime clock must return UTC")
    return value.astimezone(UTC).isoformat()


def _validate_event_fields(event: WorkNodeEvent) -> None:
    if event.schema_version not in {"1.0.0", "2.0.0"}:
        raise PlanExecutionError("Unsupported WorkNode event schema")
    if (event.schema_version == "2.0.0") is not (event.scope_binding is not None):
        raise PlanExecutionError("WorkNode event schema and delivery-scope binding disagree")
    if not EVENT_ID_PATTERN.fullmatch(event.event_id):
        raise PlanExecutionError("Invalid WorkNode event_id")
    if not PLAN_ID_PATTERN.fullmatch(event.plan_id):
        raise PlanExecutionError("Invalid WorkNode event plan_id")
    if not WORK_NODE_ID_PATTERN.fullmatch(event.work_node_id):
        raise PlanExecutionError("Invalid WorkNode event work_node_id")
    if not ATTEMPT_ID_PATTERN.fullmatch(event.attempt_id):
        raise PlanExecutionError("Invalid WorkNode event attempt_id")
    if (
        event.plan_version < 1
        or event.sequence < 1
        or event.attempt_number < 1
        or event.max_attempts < 1
    ):
        raise PlanExecutionError("WorkNode event numeric fields must be positive")
    if not event.idempotency_key or len(event.idempotency_key) > 240:
        raise PlanExecutionError("Invalid WorkNode event idempotency_key")
    if event.previous_event_id is not None and not EVENT_ID_PATTERN.fullmatch(
        event.previous_event_id
    ):
        raise PlanExecutionError("Invalid previous WorkNode event_id")
    try:
        occurred_at = datetime.fromisoformat(event.occurred_at_utc)
    except ValueError as error:
        raise PlanExecutionError("WorkNode event occurred_at_utc is invalid") from error
    if (
        "T" not in event.occurred_at_utc
        or occurred_at.utcoffset() is None
        or occurred_at.utcoffset().total_seconds() != 0
    ):
        raise PlanExecutionError("WorkNode event occurred_at_utc must be UTC")
    requires_artifact = event.event_type in {
        WorkNodeEventType.EXECUTION_SUCCEEDED,
        WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
        WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
        WorkNodeEventType.REVIEW_APPROVED,
        WorkNodeEventType.REVIEW_REVISION_REQUIRED,
        WorkNodeEventType.REVIEW_BLOCKED,
    }
    if requires_artifact != (event.artifact is not None):
        raise PlanExecutionError("WorkNode event Artifact does not match event type")
    is_failure = event.event_type is WorkNodeEventType.EXECUTION_FAILED
    if is_failure != (event.error_code is not None and event.error_message is not None):
        raise PlanExecutionError("WorkNode failure fields do not match event type")


def _validate_stage_identity(
    plan: ResearchPlanGraph,
    node: WorkNode,
    stage: Mapping[str, Any],
    *,
    expected_plan_context: Mapping[str, Any] | None = None,
) -> None:
    context = stage.get("plan_context")
    expected_base = {
        "plan_id": plan.plan_id,
        "plan_version": str(plan.plan_version),
        "work_node_id": node.work_node_id,
        "question_node_id": node.question_node_id,
        "capability_id": node.capability_id,
        "capability_version": node.capability_version,
    }
    context_matches = False
    if isinstance(context, Mapping):
        if expected_plan_context is not None:
            context_matches = dict(context) == dict(expected_plan_context)
        elif context.get("plan_context_version") is None:
            context_matches = dict(context) == expected_base
        else:
            v2_keys = {
                "plan_context_version",
                *expected_base,
                "attempt_id",
                "attempt_number",
                "execution_release_id",
                "execution_release_sha256",
                "delivery_scope_contract_id",
                "input_disposition_id",
            }
            context_matches = (
                set(context) == v2_keys
                and context.get("plan_context_version") == "2.0.0"
                and all(context.get(key) == value for key, value in expected_base.items())
                and isinstance(context.get("attempt_number"), int)
                and not isinstance(context.get("attempt_number"), bool)
                and int(context["attempt_number"]) >= 1
                and ATTEMPT_ID_PATTERN.fullmatch(str(context.get("attempt_id", ""))) is not None
                and SHA256_PATTERN.fullmatch(str(context.get("execution_release_sha256", "")))
                is not None
                and re.fullmatch(
                    r"execution_release_[0-9a-f]{16}",
                    str(context.get("execution_release_id", "")),
                )
                is not None
                and re.fullmatch(
                    r"delivery_scope_contract_[0-9a-f]{16}",
                    str(context.get("delivery_scope_contract_id", "")),
                )
                is not None
                and re.fullmatch(
                    r"input_disposition_[0-9a-f]{16}",
                    str(context.get("input_disposition_id", "")),
                )
                is not None
            )
    if (
        stage.get("task_id") != plan.task_id
        or stage.get("workflow_id") != node.capability_id
        or stage.get("workflow_version") != node.capability_version
        or stage.get("status") != "SCIENTIFIC_REVIEW_REQUIRED"
        or not context_matches
    ):
        raise PlanExecutionError("Analysis stage identity does not match its WorkNode")


def _validate_execution_release_for_start(
    *,
    release: Mapping[str, Any],
    plan: ResearchPlanGraph,
    plan_artifact: Mapping[str, Any],
    node: WorkNode,
    events: Sequence[WorkNodeEvent],
    state: WorkNodeRuntimeState,
    scope_binding: Mapping[str, Any] | None,
) -> None:
    event_head = events[-1] if events else None
    expected_head_sha256 = (
        hashlib.sha256(_canonical_json_bytes(event_head.to_dict())).hexdigest()
        if event_head is not None
        else None
    )
    release_pair = (
        release.get("schema_version", "1.0.0"),
        release.get("status"),
    )
    if release_pair not in {
        ("1.0.0", "READY_FOR_ROOT_EXECUTION"),
        ("3.0.0", "READY_FOR_DEPENDENT_EXECUTION"),
    }:
        raise PlanExecutionError("WorkNode execution release is not an executable version")
    if (
        release.get("task_id") != plan.task_id
        or release.get("plan_id") != plan.plan_id
        or release.get("plan_version") != plan.plan_version
        or release.get("plan_artifact") != dict(plan_artifact)
        or release.get("work_node_id") != node.work_node_id
        or release.get("work_node_sha256")
        != work_node_sha256(node, plan_schema_version=plan.schema_version)
        or release.get("execution_event_count") != len(events)
        or release.get("execution_event_head_id")
        != (event_head.event_id if event_head is not None else None)
        or release.get("execution_event_head_sha256") != expected_head_sha256
        or release.get("attempt_number_to_claim") != state.attempt_count + 1
        or release.get("scope_binding")
        != (dict(scope_binding) if scope_binding is not None else None)
        or not isinstance(release.get("input_disposition"), Mapping)
    ):
        raise PlanExecutionError(
            "WorkNode execution release differs from the exact locked start state"
        )
    if release_pair == ("1.0.0", "READY_FOR_ROOT_EXECUTION"):
        if (
            release.get("dependency_completion_artifacts") != []
            or release["input_disposition"].get("status") != "ROOT_EXTERNAL_INPUTS"
        ):
            raise PlanExecutionError("Root execution release has dependent input authority")
        return
    if (
        not node.dependencies
        or any(node.work_node_id in item.dependencies for item in plan.nodes)
        or not isinstance(release.get("dependency_completion_artifacts"), list)
        or len(release["dependency_completion_artifacts"]) != len(node.dependencies)
        or release["input_disposition"].get("status") != "DEPENDENCY_INPUTS_BOUND"
        or release.get("terminal_protocol") != "OPTIONAL_VERIFIER"
        or release.get("dependent_execution_enabled") is not True
        or release.get("requires_leaf") is not True
        or not isinstance(release.get("work_node_input_binding_artifact"), Mapping)
    ):
        raise PlanExecutionError(
            "Dependent execution release violates the M4d bounded start contract"
        )


def _validate_stage_attempt_context(
    stage: Mapping[str, Any],
    event: WorkNodeEvent,
) -> None:
    context = stage.get("plan_context")
    if not isinstance(context, Mapping) or context.get("plan_context_version") is None:
        return
    scope_contract_id = (
        event.scope_binding.get("delivery_scope_contract_id")
        if event.scope_binding is not None
        else None
    )
    if (
        context.get("plan_context_version") != "2.0.0"
        or context.get("attempt_id") != event.attempt_id
        or context.get("attempt_number") != event.attempt_number
        or context.get("delivery_scope_contract_id") != scope_contract_id
    ):
        raise PlanExecutionError("Analysis stage v2 context differs from its WorkNode attempt")


def _find_node(plan: ResearchPlanGraph, work_node_id: str) -> WorkNode:
    matches = [node for node in plan.nodes if node.work_node_id == work_node_id]
    if len(matches) != 1:
        raise PlanExecutionError("WorkNode is absent or duplicated")
    return matches[0]


def _mapping_field(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    value = payload.get(field)
    if not isinstance(value, Mapping):
        raise PlanExecutionError(f"WorkNode terminal {field} is not an Artifact object")
    return dict(value)


def _validate_manifest_sources_against_binding(
    *,
    manifest: Mapping[str, Any],
    binding: Mapping[str, Any],
) -> None:
    sources = binding.get("source_bundle_bindings")
    if not isinstance(sources, list) or len(sources) != 1 or not isinstance(sources[0], Mapping):
        raise PlanExecutionError("WorkNode terminal binding source is ambiguous")
    source = sources[0]
    selected = source.get("selected_artifacts")
    if not isinstance(selected, list) or any(
        not isinstance(item, Mapping) or not isinstance(item.get("artifact"), Mapping)
        for item in selected
    ):
        raise PlanExecutionError("WorkNode terminal selected source Artifacts are invalid")
    by_type = {
        str(item["artifact"].get("artifact_type", "")): dict(item["artifact"]) for item in selected
    }
    if (
        manifest.get("source_final_manifest") != source.get("final_manifest")
        or manifest.get("source_stage_manifest") != source.get("stage_manifest")
        or manifest.get("source_input") != by_type.get("survival_analysis_input_matrix")
        or manifest.get("source_statistics") != by_type.get("analysis_statistics")
    ):
        raise PlanExecutionError(
            "Optional verifier source references differ from the frozen binding"
        )


def _inheritance_scope_signature(binding: Mapping[str, Any]) -> tuple[Any, ...]:
    required = binding.get("required_delivery_item_digests")
    if not isinstance(required, list) or any(not isinstance(item, Mapping) for item in required):
        raise PlanExecutionError("Inherited completion delivery-item digests are invalid")
    normalized = tuple(
        sorted(
            (
                str(item.get("delivery_item_id", "")),
                str(item.get("sha256", "")),
            )
            for item in required
        )
    )
    if any(
        not delivery_id or not SHA256_PATTERN.fullmatch(digest)
        for delivery_id, digest in normalized
    ):
        raise PlanExecutionError("Inherited completion delivery-item digests are invalid")
    scope_id = str(binding.get("scope_item_id", ""))
    scope_digest = str(binding.get("scope_item_sha256", ""))
    if not scope_id or not SHA256_PATTERN.fullmatch(scope_digest):
        raise PlanExecutionError("Inherited completion scope digest is invalid")
    return scope_id, scope_digest, normalized


def _latest_node_event(
    events: list[WorkNodeEvent],
    work_node_id: str,
) -> WorkNodeEvent | None:
    return next(
        (event for event in reversed(events) if event.work_node_id == work_node_id),
        None,
    )


def _active_started_event(
    events: list[WorkNodeEvent],
    work_node_id: str,
    attempt_id: str,
) -> WorkNodeEvent:
    latest = _latest_node_event(events, work_node_id)
    if (
        latest is None
        or latest.event_type is not WorkNodeEventType.EXECUTION_STARTED
        or latest.attempt_id != attempt_id
    ):
        raise PlanExecutionError("WorkNode attempt is not the active RUNNING attempt")
    return latest


def _latest_review_event_for_analysis(
    events: list[WorkNodeEvent],
    work_node_id: str,
    analysis_id: str,
    runs_root: Path,
) -> WorkNodeEvent | None:
    for event in reversed(events):
        if (
            event.work_node_id != work_node_id
            or event.event_type
            not in {
                WorkNodeEventType.REVIEW_APPROVED,
                WorkNodeEventType.REVIEW_REVISION_REQUIRED,
                WorkNodeEventType.REVIEW_BLOCKED,
            }
            or event.artifact is None
        ):
            continue
        path = (runs_root / event.artifact.relative_path).resolve()
        payload = _load_json_object(path)
        if payload.get("analysis_id") == analysis_id:
            return event
    return None


def _event_id(event: WorkNodeEvent) -> str:
    payload = event.to_dict()
    payload.pop("event_id", None)
    digest = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()[:16]
    return f"plan_event_{digest}"


def _completion_id(payload: dict[str, Any]) -> str:
    normalized = dict(payload)
    normalized.pop("completion_id", None)
    digest = hashlib.sha256(_canonical_json_bytes(normalized)).hexdigest()[:16]
    return f"completion_{digest}"


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _append_private_json_line(path: Path, payload: Mapping[str, Any]) -> None:
    content = _canonical_json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descriptor, "ab") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _write_private(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_private(path, content)


def _load_json_object(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise PlanExecutionError(f"Cannot read JSON object: {path}") from error
    if not isinstance(payload, Mapping):
        raise PlanExecutionError(f"JSON file must contain an object: {path}")
    return payload


def _required_text(value: str, field: str, *, max_length: int) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise PlanExecutionError(f"{field} is required")
    return normalized[:max_length]
