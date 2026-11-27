"""Fail-closed E2q ResearchTask terminal decision workflow."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import get_ident
from typing import Any, ClassVar

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEvent,
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicationError,
    ExecutionCoverageAdjudicationStaleError,
    ExecutionCoverageMatrixBundle,
    ExecutionCoverageMatrixStore,
)
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochBundle,
    ExecutionCoverageEpochError,
    ExecutionCoverageEpochStore,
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
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflowError,
    ResearchTaskReportWorkflowStore,
)
from pca_research_agent.task_completion.report_writing import (
    ResearchTaskReportWritingInputError,
    ResearchTaskReportWritingInputStaleError,
    ResearchTaskReportWritingInputStore,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)

_NATIVE_TERMINAL_LOCKS = ContextVar("native_terminal_locks", default=frozenset())


def _reject_linked_terminal_path(candidate: Path, root: Path) -> None:
    """Reject dangling links too, before resolve or mkdir can follow them."""
    candidate.relative_to(root)
    for path in (candidate, *candidate.parents):
        if path == root:
            break
        if path.is_symlink():
            raise ValueError("Terminal path contains a symlink")


_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_WORKFLOW_PATTERN = re.compile(r"^research_task_completion_workflow_[0-9a-f]{16}$")
_PACKET_PATTERN = re.compile(r"^research_task_completion_packet_[0-9a-f]{16}$")
_TERMINAL_PATTERN = re.compile(r"^research_task_terminal_[0-9a-f]{16}$")
_REPORT_WORKFLOW_PATTERN = re.compile(r"^research_task_report_workflow_[0-9a-f]{16}$")
_REPORT_RESULT_PATTERN = re.compile(r"^research_task_report_result_[0-9a-f]{16}$")

_ACTION_TO_STATUS = {
    "APPROVE_COMPLETE": "COMPLETED",
    "ACCEPT_PARTIAL_AND_CLOSE": "PARTIAL",
    "CONFIRM_FAILED": "FAILED",
    "CANCEL_TASK": "CANCELLED",
}
_ACTION_TO_ELIGIBILITY = {
    "APPROVE_COMPLETE": "approve_complete",
    "ACCEPT_PARTIAL_AND_CLOSE": "accept_partial_and_close",
    "CONFIRM_FAILED": "confirm_failed",
    "CANCEL_TASK": "cancel_task",
    "CONTINUE_OR_REPLAN": "continue_or_replan",
}
_STATUS_TO_STAGE = {
    "COMPLETED": RunStage.RESEARCH_TASK_COMPLETED,
    "PARTIAL": RunStage.RESEARCH_TASK_PARTIAL,
    "FAILED": RunStage.RESEARCH_TASK_FAILED,
    "CANCELLED": RunStage.RESEARCH_TASK_CANCELLED,
}
_DECISION_FIELDS = {
    "researcher_id",
    "action",
    "confirmed_exact_sources_and_contract",
    "confirmed_effect_for_this_contract_version",
    "confirmed_report_status_gaps_and_limits",
    "confirmed_retry_exhausted",
    "confirmed_no_viable_alternative",
    "confirmed_no_acceptable_partial_deliverable",
    "decision_reason",
}
_AUTHORITY_WARNINGS = (
    "This terminal applies only to the bound delivery contract version.",
    "ResearchTask completion does not validate an UNTESTED hypothesis.",
    "Causal conclusions, clinical utility, and clinical recommendations remain behind separate gates.",
)


class ResearchTaskTerminalDecisionError(RuntimeError):
    """Raised when E2q cannot prepare, decide, persist, or verify safely."""


@dataclass(frozen=True, slots=True)
class _VerifiedSources:
    matrix: ExecutionCoverageMatrixBundle
    epoch: ExecutionCoverageEpochBundle
    report_manifest: dict[str, Any] | None
    report_manifest_artifact: dict[str, Any] | None
    report_index_artifact: dict[str, Any] | None
    report_json_artifact: dict[str, Any] | None
    source_artifacts: tuple[dict[str, Any], ...]


class ResearchTaskTerminalDecisionStore:
    """Persist E2q stages, terminals, and the last verified terminal pointer.

    The pointer is intentionally not the live ACTIVE/BLOCKED task status. Those
    nonterminal states are returned by ``prepare``/``CONTINUE_OR_REPLAN`` and live
    in their workflow event log until a later contract version reaches E2q terminal.
    """

    _STAGE_SCHEMAS: ClassVar[dict[str, str]] = {
        "abstract_completion_packet": "abstract_task_terminal_v2.schema.json",
        "abstract_terminal_decision": "abstract_task_terminal_v2.schema.json",
        "research_task_completion_packet": "research_task_completion_packet.schema.json",
        "research_task_terminal_decision": "research_task_terminal_decision.schema.json",
    }

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"

    @property
    def root(self) -> Path:
        return self._root

    def workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        _validate_task_and_workflow(task_id, workflow_id)
        candidate = self._root / task_id / "workflows" / workflow_id
        try:
            _assert_no_symlink_components(candidate, root=self._root)
        except Exception as error:
            raise ResearchTaskTerminalDecisionError(
                "E2q workflow path contains a symlink"
            ) from error
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise ResearchTaskTerminalDecisionError("E2q workflow path escapes runs root")
        return resolved

    def stage_path(self, *, task_id: str, workflow_id: str, artifact_type: str) -> Path:
        if artifact_type not in self._STAGE_SCHEMAS:
            raise ResearchTaskTerminalDecisionError(
                f"Unsupported E2q stage: {artifact_type}"
            )
        return self.workflow_directory(task_id, workflow_id) / f"{artifact_type}.json"

    def write_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        normalized = _json_object(payload)
        self._validate_schema(normalized, self._STAGE_SCHEMAS[artifact_type])
        if artifact_type in {"abstract_completion_packet", "abstract_terminal_decision"}:
            from pca_research_agent.task_completion.abstract_terminal import validate_stage

            validate_stage(self, task_id=task_id, workflow_id=workflow_id, artifact_type=artifact_type, payload=normalized)
        content = _canonical_json_bytes(normalized)
        _scan_credentials(content)
        target = self.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        self._ensure_private_workflow_parent(task_id)
        try:
            if target.exists():
                _assert_private_regular_or_directory(target)
                if target.read_bytes() != content:
                    raise ResearchTaskTerminalDecisionError(
                        "Existing immutable E2q stage differs"
                    )
            else:
                _write_private_bytes(target, content)
                _fsync_directory(target.parent)
        except ResearchTaskTerminalDecisionError:
            raise
        except Exception as error:
            raise ResearchTaskTerminalDecisionError(
                "Cannot persist immutable E2q stage"
            ) from error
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
        payload = self._read_canonical_private_json(target, label="E2q stage")
        self._validate_schema(payload, self._STAGE_SCHEMAS[artifact_type])
        if artifact_type in {"abstract_completion_packet", "abstract_terminal_decision"}:
            from pca_research_agent.task_completion.abstract_terminal import validate_stage

            validate_stage(self, task_id=task_id, workflow_id=workflow_id, artifact_type=artifact_type, payload=payload)
        return payload

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
        media_type: str = "application/json",
    ) -> dict[str, Any]:
        try:
            _assert_no_symlink_components(target, root=self._root)
            resolved = target.resolve()
            if not resolved.is_relative_to(self._root):
                raise ResearchTaskTerminalDecisionError("E2q Artifact escapes runs root")
            _assert_private_regular_or_directory(resolved)
            content = resolved.read_bytes()
        except ResearchTaskTerminalDecisionError:
            raise
        except Exception as error:
            raise ResearchTaskTerminalDecisionError(
                "E2q Artifact is missing, linked, shared, or not private"
            ) from error
        if not content:
            raise ResearchTaskTerminalDecisionError("E2q Artifact is empty")
        return _artifact_reference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            content=content,
            media_type=media_type,
        )

    def verify_reference(self, reference: Mapping[str, Any]) -> Path:
        expected = _strict_reference(reference)
        relative = Path(str(expected["relative_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ResearchTaskTerminalDecisionError("E2q Artifact path is unsafe")
        candidate = self._root / relative
        actual = self.reference(
            candidate,
            artifact_type=str(expected["artifact_type"]),
            media_type=str(expected["media_type"]),
        )
        if actual != expected:
            raise ResearchTaskTerminalDecisionError("E2q Artifact integrity failed")
        return candidate.resolve()

    def persist_terminal(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        if manifest.get("schema_version") == "2.0.0":
            from pca_research_agent.task_completion.abstract_terminal import persist

            return persist(self, manifest)
        payload = _json_object(manifest)
        self._validate_schema(payload, "research_task_terminal_manifest.schema.json")
        _validate_terminal_semantics(payload)
        task_id = str(payload["task_id"])
        terminal_id = str(payload["terminal_decision_id"])
        final_directory = self._terminal_directory(task_id, terminal_id)
        manifest_path = final_directory / "research_task_terminal_manifest.json"
        index_path = final_directory / "artifact_index.json"
        expected_index_path = index_path.relative_to(self._root).as_posix()
        if payload["artifact_index_relative_path"] != expected_index_path:
            raise ResearchTaskTerminalDecisionError(
                "E2q Artifact Index path differs from terminal identity"
            )
        manifest_content = _canonical_json_bytes(payload)
        _scan_credentials(manifest_content)
        manifest_reference = _reference_for_content(
            root=self._root,
            path=manifest_path,
            artifact_type="research_task_terminal_manifest",
            content=manifest_content,
        )
        index = _terminal_index(payload, manifest_reference)
        self._validate_schema(index, "research_task_terminal_artifact_index.schema.json")
        index_content = _canonical_json_bytes(index)
        _scan_credentials(index_content)

        self._assert_contract_terminal_unique(payload)
        if final_directory.exists():
            existing = self._read_canonical_private_json(
                manifest_path, label="E2q terminal manifest"
            )
            if existing != payload or manifest_path.read_bytes() != manifest_content:
                raise ResearchTaskTerminalDecisionError("Existing E2q terminal differs")
            self.verify_manifest(payload, require_terminal_event=False, current_sources=False)
            return manifest_reference

        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(final_directory.parent, 0o700)
        orphaned = list(final_directory.parent.glob(f".{terminal_id}.*"))
        if orphaned:
            raise ResearchTaskTerminalDecisionError(
                "E2q orphaned terminal staging requires explicit recovery"
            )
        staging = Path(
            tempfile.mkdtemp(prefix=f".{terminal_id}.", dir=final_directory.parent)
        )
        os.chmod(staging, 0o700)
        try:
            _write_private_bytes(staging / manifest_path.name, manifest_content)
            _write_private_bytes(staging / index_path.name, index_content)
            _fsync_tree_directories(staging)
            os.rename(staging, final_directory)
            _fsync_directory(final_directory.parent)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        try:
            self.verify_manifest(payload, require_terminal_event=False, current_sources=False)
        except Exception:
            if final_directory.exists():
                shutil.rmtree(final_directory)
            raise
        return manifest_reference

    def load_manifest(
        self,
        *,
        task_id: str,
        terminal_decision_id: str,
        require_terminal_event: bool = True,
        current_sources: bool = False,
    ) -> dict[str, Any]:
        target = (
            self._terminal_directory(task_id, terminal_decision_id)
            / "research_task_terminal_manifest.json"
        )
        payload = self._read_canonical_private_json(target, label="E2q terminal manifest")
        if (
            payload.get("task_id") != task_id
            or payload.get("terminal_decision_id") != terminal_decision_id
        ):
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal identity differs from its path"
            )
        self.verify_manifest(
            payload,
            require_terminal_event=require_terminal_event,
            current_sources=current_sources,
        )
        return payload

    def verify_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        require_terminal_event: bool = True,
        current_sources: bool = False,
    ) -> None:
        if manifest.get("schema_version") == "2.0.0":
            from pca_research_agent.task_completion.abstract_terminal import verify

            return verify(self, manifest, require_terminal_event=require_terminal_event, current_sources=current_sources)
        payload = _json_object(manifest)
        self._validate_schema(payload, "research_task_terminal_manifest.schema.json")
        _validate_terminal_semantics(payload)
        task_id = str(payload["task_id"])
        workflow_id = str(payload["workflow_id"])
        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_completion_packet",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_terminal_decision",
        )
        sources = _load_sources_from_packet(
            self._root,
            packet=packet,
            current=current_sources,
        )
        expected_packet = _packet_payload(
            sources=sources,
            prepared_at_utc=str(packet["prepared_at_utc"]),
        )
        if packet != expected_packet:
            raise ResearchTaskTerminalDecisionError("E2q source packet changed")
        _validate_decision(decision, packet=packet, schema_root=self._schema_root)
        if decision["action"] == "CONTINUE_OR_REPLAN":
            raise ResearchTaskTerminalDecisionError(
                "A continue/replan action cannot produce an E2q terminal"
            )
        packet_reference = self.reference(
            self.stage_path(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_completion_packet",
            ),
            artifact_type="research_task_completion_packet",
        )
        decision_reference = self.reference(
            self.stage_path(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_terminal_decision",
            ),
            artifact_type="research_task_terminal_decision",
        )
        if payload["stage_artifacts"] != [packet_reference, decision_reference]:
            raise ResearchTaskTerminalDecisionError("E2q stage Artifact list changed")
        if payload["source_artifacts"] != packet["source_artifacts"]:
            raise ResearchTaskTerminalDecisionError("E2q terminal source list changed")
        for reference in [*payload["source_artifacts"], *payload["stage_artifacts"]]:
            self.verify_reference(reference)

        terminal_id = _terminal_id(workflow_id)
        if payload["terminal_decision_id"] != terminal_id:
            raise ResearchTaskTerminalDecisionError("E2q terminal ID was not recalculated")
        expected_status = _ACTION_TO_STATUS[str(decision["action"])]
        report_artifact = (
            packet["report_source"]["report_json_artifact"]
            if expected_status in {"COMPLETED", "PARTIAL"}
            else None
        )
        expected = _terminal_manifest_payload(
            packet=packet,
            decision=decision,
            status=expected_status,
            stage_artifacts=[packet_reference, decision_reference],
            previous_terminal=payload["previous_terminal"],
            run_event_log_relative_path=str(payload["run_event_log_relative_path"]),
            researcher_decision_event_at_utc=str(
                payload["researcher_decision_event_at_utc"]
            ),
            report_artifact=report_artifact,
            root=self._root,
        )
        if payload != expected:
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal manifest was not recalculated"
            )
        self._verify_previous_terminal(payload)

        events = RunEventStore(self._root)
        source_event = _verify_single_stage_event(
            events,
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED,
            expected_sha256=str(packet_reference["sha256"]),
        )
        decision_event = _verify_single_stage_event(
            events,
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED,
            expected_sha256=str(decision_reference["sha256"]),
        )
        if (
            payload["researcher_decision_event_at_utc"] != decision_event.occurred_at_utc
            or _parse_utc(decision_event.occurred_at_utc)
            < _parse_utc(str(decision["decided_at_utc"]))
            or _parse_utc(decision_event.occurred_at_utc)
            < _parse_utc(source_event.occurred_at_utc)
        ):
            raise ResearchTaskTerminalDecisionError(
                "E2q researcher decision event time is invalid"
            )
        if (
            events.state(task_id=task_id, workflow_id=workflow_id)
            .event_log_relative_path
            != payload["run_event_log_relative_path"]
        ):
            raise ResearchTaskTerminalDecisionError("E2q event-log identity changed")

        final_directory = self._terminal_directory(
            task_id, str(payload["terminal_decision_id"])
        )
        manifest_path = final_directory / "research_task_terminal_manifest.json"
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="research_task_terminal_manifest",
        )
        index_path = final_directory / "artifact_index.json"
        index = self._read_canonical_private_json(index_path, label="E2q Artifact Index")
        self._validate_schema(index, "research_task_terminal_artifact_index.schema.json")
        if index != _terminal_index(payload, manifest_reference):
            raise ResearchTaskTerminalDecisionError(
                "E2q Artifact Index is not closed or canonical"
            )
        actual_files = sorted(
            path.relative_to(final_directory).as_posix()
            for path in final_directory.rglob("*")
            if path.is_file()
        )
        if actual_files != ["artifact_index.json", "research_task_terminal_manifest.json"]:
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal contains an unexpected file set"
            )
        for path in [final_directory, *final_directory.rglob("*")]:
            _assert_private_regular_or_directory(path)
        if list(final_directory.parent.glob(f".{payload['terminal_decision_id']}.*")):
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal has unindexed orphaned staging"
            )
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=_STATUS_TO_STAGE[str(payload["task_status"])],
                expected_sha256=str(manifest_reference["sha256"]),
            )

    def update_current(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        if manifest.get("schema_version") == "2.0.0":
            from pca_research_agent.task_completion.abstract_terminal import update_current

            return update_current(self, manifest)
        payload = _json_object(manifest)
        self.verify_manifest(payload, current_sources=True)
        task_id = str(payload["task_id"])
        state_directory = self._state_directory(task_id)
        state_directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(state_directory, 0o700)
        lock_path = state_directory / "current.lock"
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            with os.fdopen(descriptor, "r+b", closefd=True) as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                current = self._load_current_unlocked(task_id, missing_ok=True)
                previous = payload["previous_terminal"]
                if current is not None:
                    if current["current_terminal_decision_id"] == payload[
                        "terminal_decision_id"
                    ]:
                        return current
                    if previous is None or previous["terminal_decision_id"] != current[
                        "current_terminal_decision_id"
                    ]:
                        raise ResearchTaskTerminalDecisionError(
                            "E2q current pointer advanced from another terminal"
                        )
                    if int(payload["delivery_scope_version"]) <= int(
                        current["delivery_scope_version"]
                    ):
                        raise ResearchTaskTerminalDecisionError(
                            "E2q current pointer cannot move backward or sideways"
                        )
                elif previous is not None:
                    raise ResearchTaskTerminalDecisionError(
                        "E2q first current pointer cannot claim an unavailable predecessor"
                    )
                terminal_path = (
                    self._terminal_directory(task_id, str(payload["terminal_decision_id"]))
                    / "research_task_terminal_manifest.json"
                )
                terminal_reference = self.reference(
                    terminal_path,
                    artifact_type="research_task_terminal_manifest",
                )
                state = {
                    "schema_version": "1.0.0",
                    "task_id": task_id,
                    "current_terminal_decision_id": payload["terminal_decision_id"],
                    "delivery_scope_contract_id": payload["delivery_scope_contract_id"],
                    "delivery_scope_version": payload["delivery_scope_version"],
                    "task_status": payload["task_status"],
                    "terminal_manifest_artifact": terminal_reference,
                    "previous_terminal_decision_id": (
                        previous["terminal_decision_id"] if previous is not None else None
                    ),
                    "updated_at_utc": payload["researcher_decision_event_at_utc"],
                }
                self._validate_schema(state, "research_task_current_state.schema.json")
                content = _canonical_json_bytes(state)
                _scan_credentials(content)
                current_path = state_directory / "current.json"
                temporary = state_directory / ".current.json.tmp"
                if temporary.exists():
                    raise ResearchTaskTerminalDecisionError(
                        "E2q current pointer staging requires explicit recovery"
                    )
                _write_private_bytes(temporary, content)
                os.replace(temporary, current_path)
                os.chmod(current_path, 0o600)
                _fsync_directory(state_directory)
                return self._load_current_unlocked(task_id, missing_ok=False) or {}
        except Exception:
            try:
                os.close(descriptor)
            except OSError:
                pass
            raise

    @contextmanager
    def execution_lock(self, *, task_id: str):
        """Serialize native closure and new reservations using the existing pointer lock."""
        folder = self._state_directory(task_id)
        key = (os.getpid(), get_ident(), str(folder))
        held = _NATIVE_TERMINAL_LOCKS.get()
        if key in held:
            yield
            return
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        _assert_private_regular_or_directory(folder)
        descriptor = os.open(folder / "current.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "a+b") as lock:
            _assert_private_regular_or_directory(folder / "current.lock")
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            token = _NATIVE_TERMINAL_LOCKS.set(held | {key})
            try:
                yield
            finally:
                _NATIVE_TERMINAL_LOCKS.reset(token)

    def load_current(self, *, task_id: str) -> dict[str, Any] | None:
        """Return the last terminal pointer, not a live orchestration status."""
        _validate_task(task_id)
        state = self._load_current_unlocked(task_id, missing_ok=True)
        if state is None:
            return None
        manifest = self.load_manifest(
            task_id=task_id,
            terminal_decision_id=str(state["current_terminal_decision_id"]),
        )
        self._validate_current_pointer(state, manifest)
        return state

    def _validate_current_pointer(
        self,
        state: Mapping[str, Any],
        manifest: Mapping[str, Any],
    ) -> None:
        if manifest.get("schema_version") == "2.0.0":
            from pca_research_agent.task_completion.abstract_terminal import verify_pointer

            return verify_pointer(self, state, manifest)
        task_id = str(state["task_id"])
        terminal_path = (
            self._terminal_directory(task_id, str(manifest["terminal_decision_id"]))
            / "research_task_terminal_manifest.json"
        )
        expected_reference = self.reference(
            terminal_path,
            artifact_type="research_task_terminal_manifest",
        )
        if (
            state["terminal_manifest_artifact"] != expected_reference
            or state["delivery_scope_contract_id"]
            != manifest["delivery_scope_contract_id"]
            or state["delivery_scope_version"] != manifest["delivery_scope_version"]
            or state["task_status"] != manifest["task_status"]
            or state["updated_at_utc"] != manifest["researcher_decision_event_at_utc"]
        ):
            raise ResearchTaskTerminalDecisionError(
                "E2q current pointer differs from its terminal manifest"
            )
        previous = manifest["previous_terminal"]
        if state["previous_terminal_decision_id"] != (
            previous["terminal_decision_id"] if previous is not None else None
        ):
            raise ResearchTaskTerminalDecisionError(
                "E2q current pointer predecessor changed"
            )

    def previous_terminal_for_new_decision(self, *, task_id: str) -> dict[str, Any] | None:
        current, _inventory = self._validated_terminal_inventory(task_id)
        if current is None:
            return None
        manifest = self.load_manifest(
            task_id=task_id,
            terminal_decision_id=str(current["current_terminal_decision_id"]),
        )
        path = (
            self._terminal_directory(task_id, str(manifest["terminal_decision_id"]))
            / "research_task_terminal_manifest.json"
        )
        return {
            "terminal_decision_id": manifest["terminal_decision_id"],
            "delivery_scope_contract_id": manifest["delivery_scope_contract_id"],
            "delivery_scope_version": manifest["delivery_scope_version"],
            "task_status": manifest["task_status"],
            "terminal_manifest_artifact": self.reference(
                path, artifact_type="research_task_terminal_manifest"
            ),
        }

    def ensure_terminal_inventory_consistent(self, *, task_id: str) -> None:
        """Require every published terminal to be reachable from the pointer."""

        self._validated_terminal_inventory(task_id)

    def validated_terminal_inventory(
        self,
        *,
        task_id: str,
    ) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
        """Deep-verify and return one reusable terminal-inventory snapshot."""

        return self._validated_terminal_inventory(task_id)

    def _validated_terminal_inventory(
        self, task_id: str
    ) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
        """Deep-verify the full terminal chain; intentionally not an O(1) lookup."""

        _validate_task(task_id)
        current = self._load_current_unlocked(task_id, missing_ok=True)
        current_id = (
            str(current["current_terminal_decision_id"])
            if current is not None
            else None
        )
        root = self._terminal_root(task_id)
        inventory: dict[str, dict[str, Any]] = {}
        if root.exists():
            try:
                _assert_no_symlink_components(root, root=self._root)
                _assert_private_regular_or_directory(root)
                children = list(root.iterdir())
            except Exception as error:
                raise ResearchTaskTerminalDecisionError(
                    "E2q terminal inventory is linked, non-private, or unreadable"
                ) from error
            for child in children:
                if not child.is_dir() or not _TERMINAL_PATTERN.fullmatch(child.name):
                    raise ResearchTaskTerminalDecisionError(
                        "E2q terminal inventory contains an unexpected entry"
                    )
                inventory[child.name] = self.load_manifest(
                    task_id=task_id,
                    terminal_decision_id=child.name,
                    require_terminal_event=child.name == current_id,
                    current_sources=False,
                )
        if current is None:
            if inventory:
                raise ResearchTaskTerminalDecisionError(
                    "E2q terminal exists without a current pointer; recover it before a new decision"
                )
            return None, inventory

        try:
            current_manifest = inventory[str(current_id)]
        except KeyError as error:
            raise ResearchTaskTerminalDecisionError(
                "E2q current terminal chain is missing from the terminal inventory"
            ) from error
        self._validate_current_pointer(current, current_manifest)

        chain_ids: set[str] = set()
        cursor_id: str | None = current_id
        while cursor_id is not None:
            if cursor_id in chain_ids:
                raise ResearchTaskTerminalDecisionError(
                    "E2q terminal predecessor chain contains a cycle"
                )
            try:
                cursor = inventory[cursor_id]
            except KeyError as error:
                raise ResearchTaskTerminalDecisionError(
                    "E2q current terminal chain is missing from the terminal inventory"
                ) from error
            chain_ids.add(cursor_id)
            previous = cursor["previous_terminal"]
            cursor_id = (
                str(previous["terminal_decision_id"])
                if previous is not None
                else None
            )
        if chain_ids != set(inventory):
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal inventory contains an orphan outside the current pointer chain"
            )
        return current, inventory

    def _verify_previous_terminal(self, manifest: Mapping[str, Any]) -> None:
        previous = manifest["previous_terminal"]
        if previous is None:
            return
        task_id = str(manifest["task_id"])
        prior = self.load_manifest(
            task_id=task_id,
            terminal_decision_id=str(previous["terminal_decision_id"]),
        )
        prior_path = (
            self._terminal_directory(task_id, str(prior["terminal_decision_id"]))
            / "research_task_terminal_manifest.json"
        )
        expected = {
            "terminal_decision_id": prior["terminal_decision_id"],
            "delivery_scope_contract_id": prior["delivery_scope_contract_id"],
            "delivery_scope_version": prior["delivery_scope_version"],
            "task_status": prior["task_status"],
            "terminal_manifest_artifact": self.reference(
                prior_path, artifact_type="research_task_terminal_manifest"
            ),
        }
        if previous != expected:
            raise ResearchTaskTerminalDecisionError("E2q previous terminal changed")
        if int(prior["delivery_scope_version"]) >= int(manifest["delivery_scope_version"]):
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal history is not version-increasing"
            )
        if not _contract_descends_from(
            self._root,
            task_id=task_id,
            descendant_contract_id=str(manifest["delivery_scope_contract_id"]),
            ancestor_contract_id=str(prior["delivery_scope_contract_id"]),
        ):
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal contract is not descended from its predecessor"
            )

    def _assert_contract_terminal_unique(self, manifest: Mapping[str, Any]) -> None:
        # This inventory check is advisory under the documented single-writer model;
        # cross-store uniqueness is not a CAS until multi-writer support is designed.
        task_id = str(manifest["task_id"])
        contract_id = str(manifest["delivery_scope_contract_id"])
        terminal_id = str(manifest["terminal_decision_id"])
        root = self._terminal_root(task_id)
        if not root.exists():
            return
        for candidate in root.iterdir():
            if not candidate.is_dir() or not _TERMINAL_PATTERN.fullmatch(candidate.name):
                continue
            path = candidate / "research_task_terminal_manifest.json"
            if not path.is_file():
                continue
            existing = self._read_canonical_private_json(
                path, label="existing E2q terminal manifest"
            )
            if (
                existing.get("delivery_scope_contract_id") == contract_id
                and existing.get("terminal_decision_id") != terminal_id
            ):
                raise ResearchTaskTerminalDecisionError(
                    "One delivery contract already has another E2q terminal"
                )

    def _load_current_unlocked(
        self, task_id: str, *, missing_ok: bool
    ) -> dict[str, Any] | None:
        path = self._state_directory(task_id) / "current.json"
        if not path.exists() and not path.is_symlink():
            if missing_ok:
                return None
            raise ResearchTaskTerminalDecisionError("E2q current pointer is missing")
        payload = self._read_canonical_private_json(path, label="E2q current pointer")
        self._validate_schema(payload, "abstract_task_terminal_v2.schema.json"
                              if payload.get("schema_version") == "2.0.0" else "research_task_current_state.schema.json")
        if payload["task_id"] != task_id:
            raise ResearchTaskTerminalDecisionError(
                "E2q current pointer task differs from its path"
            )
        return payload

    def _read_canonical_private_json(self, path: Path, *, label: str) -> dict[str, Any]:
        try:
            _assert_no_symlink_components(path, root=self._root)
            _assert_private_regular_or_directory(path)
            content = path.read_bytes()
            payload = json.loads(content)
        except Exception as error:
            raise ResearchTaskTerminalDecisionError(
                f"{label} is missing, linked, shared, non-private, or invalid"
            ) from error
        if not isinstance(payload, dict) or _canonical_json_bytes(payload) != content:
            raise ResearchTaskTerminalDecisionError(f"{label} is not canonical JSON")
        _scan_credentials(content)
        return payload

    def _terminal_root(self, task_id: str) -> Path:
        _validate_task(task_id)
        return self._root / task_id / "task_completion" / "terminals"

    def _terminal_directory(self, task_id: str, terminal_id: str) -> Path:
        _validate_task(task_id)
        if not _TERMINAL_PATTERN.fullmatch(terminal_id):
            raise ResearchTaskTerminalDecisionError("Invalid E2q terminal identity")
        candidate = self._terminal_root(task_id) / terminal_id
        _reject_linked_terminal_path(candidate, self._root)
        try:
            _assert_no_symlink_components(candidate, root=self._root)
        except Exception as error:
            raise ResearchTaskTerminalDecisionError(
                "E2q terminal path contains a symlink"
            ) from error
        return candidate.resolve()

    def _state_directory(self, task_id: str) -> Path:
        _validate_task(task_id)
        candidate = self._root / task_id / "task_completion" / "state"
        _reject_linked_terminal_path(candidate, self._root)
        try:
            _assert_no_symlink_components(candidate, root=self._root)
        except Exception as error:
            raise ResearchTaskTerminalDecisionError(
                "E2q state path contains a symlink"
            ) from error
        return candidate.resolve()

    def _ensure_private_workflow_parent(self, task_id: str) -> None:
        for directory in (
            self._root / task_id,
            self._root / task_id / "workflows",
            self._root / task_id / "task_completion",
        ):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(directory, 0o700)

    def _validate_schema(self, payload: Any, schema_name: str) -> None:
        _validate_schema(payload, schema_name, schema_root=self._schema_root)


class ResearchTaskTerminalDecisionWorkflow:
    """Prepare one exact E2q source packet and record one researcher action."""

    def __init__(
        self,
        runs_root: Path,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._now = now or (lambda: datetime.now(UTC))
        self._store = ResearchTaskTerminalDecisionStore(self._root)
        self._events = RunEventStore(self._root, now=self._now)

    @property
    def store(self) -> ResearchTaskTerminalDecisionStore:
        return self._store

    def prepare_abstract(self, *, task_id: str, report_workflow_id: str):
        from pca_research_agent.task_completion.abstract_terminal import prepare

        return prepare(self, task_id=task_id, report_workflow_id=report_workflow_id)

    def decide_abstract(self, *, task_id: str, workflow_id: str, researcher_input: dict):
        from pca_research_agent.task_completion.abstract_terminal import decide

        return decide(self, task_id=task_id, workflow_id=workflow_id, researcher_input=researcher_input)

    def prepare(
        self,
        *,
        task_id: str,
        coverage_matrix_id: str,
        report_workflow_id: str | None = None,
        report_result_id: str | None = None,
    ) -> dict[str, Any]:
        if (report_workflow_id is None) != (report_result_id is None):
            raise ResearchTaskTerminalDecisionError(
                "E2q report workflow and result identities must be supplied together"
            )
        self._store.ensure_terminal_inventory_consistent(task_id=task_id)
        sources = _load_sources(
            self._root,
            task_id=task_id,
            coverage_matrix_id=coverage_matrix_id,
            report_workflow_id=report_workflow_id,
            report_result_id=report_result_id,
            current=True,
        )
        prepared_at = _timestamp(self._now())
        latest_source_time = _latest_source_time(sources)
        if _parse_utc(prepared_at) < latest_source_time:
            raise ResearchTaskTerminalDecisionError(
                "E2q preparation time precedes a verified source"
            )
        packet = _packet_payload(sources=sources, prepared_at_utc=prepared_at)
        workflow_id = str(packet["workflow_id"])
        packet_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_completion_packet",
        )
        if packet_path.exists():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_completion_packet",
            )
            _load_sources_from_packet(self._root, packet=existing, current=True)
            if _packet_payload(
                sources=sources,
                prepared_at_utc=str(existing["prepared_at_utc"]),
            ) != existing:
                raise ResearchTaskTerminalDecisionError(
                    "Existing E2q source packet differs from current verified sources"
                )
            packet = existing
        packet_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_completion_packet",
            payload=packet,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCH_TASK_COMPLETION_SOURCES_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:sources",
            payload_sha256=str(packet_reference["sha256"]),
        )
        return _prepared_result(packet)

    def decide(
        self,
        *,
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        decision_input = _exact_input(
            researcher_decision,
            fields=_DECISION_FIELDS,
            label="E2q researcher decision input",
        )
        packet = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_completion_packet",
        )
        _load_sources_from_packet(self._root, packet=packet, current=True)
        terminal_id = _terminal_id(workflow_id)
        terminal_path = (
            self._store._terminal_directory(task_id, terminal_id)
            / "research_task_terminal_manifest.json"
        )
        if terminal_path.exists():
            stored_decision = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_terminal_decision",
            )
            if _decision_input(stored_decision) != decision_input:
                raise ResearchTaskTerminalDecisionError(
                    "E2q workflow already has another researcher action"
                )
            manifest = self._store.load_manifest(
                task_id=task_id,
                terminal_decision_id=terminal_id,
                require_terminal_event=False,
                current_sources=True,
            )
            manifest_reference = self._store.reference(
                terminal_path,
                artifact_type="research_task_terminal_manifest",
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=_STATUS_TO_STAGE[str(manifest["task_status"])],
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:terminal",
                payload_sha256=str(manifest_reference["sha256"]),
            )
            manifest = self._store.load_manifest(
                task_id=task_id,
                terminal_decision_id=terminal_id,
                current_sources=True,
            )
            current = self._store.update_current(manifest)
            return _terminal_result(manifest, state.to_dict(), current)

        decision_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_terminal_decision",
        )
        decided_at = (
            str(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="research_task_terminal_decision",
                )["decided_at_utc"]
            )
            if decision_path.exists()
            else _timestamp(self._now())
        )
        decision = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "completion_packet_id": packet["completion_packet_id"],
            "task_id": task_id,
            "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
            "delivery_scope_version": packet["delivery_scope_version"],
            **decision_input,
            "decided_at_utc": decided_at,
        }
        _validate_decision(decision, packet=packet, schema_root=self._store._schema_root)
        decision_reference = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_terminal_decision",
            payload=decision,
        )
        decision_event, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_RESEARCH_TASK_TERMINAL_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=str(decision_reference["sha256"]),
        )
        if decision["action"] == "CONTINUE_OR_REPLAN":
            # One researcher action closes this exact source-bound decision round.
            # A later terminal decision must bind a changed source packet/workflow.
            return {
                "status": packet["nonterminal_status"],
                "terminal_created": False,
                "researcher_action": "CONTINUE_OR_REPLAN",
                "workflow_closed_for_this_source_snapshot": True,
                "new_source_snapshot_required_for_another_action": True,
                "completion_packet_id": packet["completion_packet_id"],
                "workflow_id": workflow_id,
                "decision_workflow_state": state.to_dict(),
                "next_action": (
                    "REPLAN_OR_CONTINUE_EXECUTION"
                    if packet["nonterminal_status"] == "ACTIVE"
                    else "RESOLVE_BLOCKING_CONDITION_OR_CREATE_NEW_CONTRACT_VERSION"
                ),
            }

        previous = self._store.previous_terminal_for_new_decision(task_id=task_id)
        _validate_terminal_predecessor(packet, previous=previous, root=self._root)
        status = _ACTION_TO_STATUS[str(decision["action"])]
        packet_reference = self._store.reference(
            self._store.stage_path(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_completion_packet",
            ),
            artifact_type="research_task_completion_packet",
        )
        report_artifact = (
            packet["report_source"]["report_json_artifact"]
            if status in {"COMPLETED", "PARTIAL"}
            else None
        )
        manifest = _terminal_manifest_payload(
            packet=packet,
            decision=decision,
            status=status,
            stage_artifacts=[packet_reference, decision_reference],
            previous_terminal=previous,
            run_event_log_relative_path=self._events.state(
                task_id=task_id, workflow_id=workflow_id
            ).event_log_relative_path,
            researcher_decision_event_at_utc=decision_event.occurred_at_utc,
            report_artifact=report_artifact,
            root=self._root,
        )
        manifest_reference = self._store.persist_terminal(manifest)
        _load_sources_from_packet(self._root, packet=packet, current=True)
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=_STATUS_TO_STAGE[status],
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=str(manifest_reference["sha256"]),
        )
        manifest = self._store.load_manifest(
            task_id=task_id,
            terminal_decision_id=terminal_id,
            current_sources=True,
        )
        current = self._store.update_current(manifest)
        return _terminal_result(manifest, state.to_dict(), current)


def _load_sources(
    root: Path,
    *,
    task_id: str,
    coverage_matrix_id: str,
    report_workflow_id: str | None,
    report_result_id: str | None,
    current: bool,
) -> _VerifiedSources:
    try:
        matrix_store = ExecutionCoverageMatrixStore(root)
        matrix = (
            matrix_store.verify_current(
                task_id=task_id, coverage_matrix_id=coverage_matrix_id
            )
            if current
            else matrix_store.load(
                task_id=task_id, coverage_matrix_id=coverage_matrix_id
            )
        )
        epoch_store = ExecutionCoverageEpochStore(root)
        epoch_id = str(matrix.matrix["coverage_epoch_id"])
        epoch = (
            epoch_store.verify_current(task_id=task_id, coverage_epoch_id=epoch_id)
            if current
            else epoch_store.load(task_id=task_id, coverage_epoch_id=epoch_id)
        )
    except (
        ExecutionCoverageAdjudicationError,
        ExecutionCoverageAdjudicationStaleError,
        ExecutionCoverageEpochError,
    ) as error:
        raise ResearchTaskTerminalDecisionError(
            "E2q requires a verified execution coverage matrix and epoch"
        ) from error

    report_manifest: dict[str, Any] | None = None
    report_manifest_artifact: dict[str, Any] | None = None
    report_index_artifact: dict[str, Any] | None = None
    report_json_artifact: dict[str, Any] | None = None
    if report_workflow_id is not None and report_result_id is not None:
        if (
            not _REPORT_WORKFLOW_PATTERN.fullmatch(report_workflow_id)
            or not _REPORT_RESULT_PATTERN.fullmatch(report_result_id)
        ):
            raise ResearchTaskTerminalDecisionError("Invalid E2p report identity for E2q")
        try:
            report_store = ResearchTaskReportWorkflowStore(root)
            report_manifest = (
                report_store.verify_current_manifest(
                    task_id=task_id,
                    workflow_id=report_workflow_id,
                    result_id=report_result_id,
                )
                if current
                else report_store.load_manifest(
                    task_id=task_id,
                    workflow_id=report_workflow_id,
                    result_id=report_result_id,
                )
            )
            writing_bundle = (
                ResearchTaskReportWritingInputStore(root).verify_current(
                    task_id=task_id,
                    report_writing_packet_id=str(
                        report_manifest["source_report_writing_packet_id"]
                    ),
                )
                if current
                else ResearchTaskReportWritingInputStore(root).load(
                    task_id=task_id,
                    report_writing_packet_id=str(
                        report_manifest["source_report_writing_packet_id"]
                    ),
                )
            )
            if (
                report_manifest["status"] != "FULL_RESEARCH_TASK_REPORT_APPROVED"
                or report_manifest["permissions"]["can_enter_e2q"] is not True
                or writing_bundle.packet["coverage_matrix_id"]
                != matrix.matrix["coverage_matrix_id"]
                or writing_bundle.packet["coverage_epoch_id"]
                != epoch.epoch["coverage_epoch_id"]
                or writing_bundle.packet["delivery_scope_contract_id"]
                != matrix.matrix["delivery_scope_contract_id"]
            ):
                raise ResearchTaskTerminalDecisionError(
                    "E2q report is not approved against the exact coverage sources"
                )
        except ResearchTaskTerminalDecisionError:
            raise
        except (
            ResearchTaskReportWorkflowError,
            ResearchTaskReportWritingInputError,
            ResearchTaskReportWritingInputStaleError,
            KeyError,
            TypeError,
        ) as error:
            raise ResearchTaskTerminalDecisionError(
                "E2q report source failed E2p deep verification"
            ) from error
        report_manifest_path = (
            root
            / task_id
            / "workflows"
            / report_workflow_id
            / "final"
            / report_result_id
            / "research_task_report_manifest.json"
        )
        report_manifest_artifact = _reference_existing(
            root,
            report_manifest_path,
            artifact_type="research_task_report_manifest",
        )
        report_index_artifact = _reference_existing(
            root,
            root / str(report_manifest["artifact_index_relative_path"]),
            artifact_type="research_task_report_artifact_index",
        )
        report_json_artifact = _strict_reference(report_manifest["report_json_artifact"])

    try:
        source_artifacts = _source_artifacts(
            root,
            matrix=matrix,
            epoch=epoch,
            report_manifest=report_manifest,
            report_manifest_artifact=report_manifest_artifact,
            report_index_artifact=report_index_artifact,
            report_json_artifact=report_json_artifact,
        )
    except ResearchTaskTerminalDecisionError:
        raise
    except (KeyError, TypeError) as error:
        raise ResearchTaskTerminalDecisionError(
            "E2q upstream source Artifact structure changed"
        ) from error
    return _VerifiedSources(
        matrix=matrix,
        epoch=epoch,
        report_manifest=report_manifest,
        report_manifest_artifact=report_manifest_artifact,
        report_index_artifact=report_index_artifact,
        report_json_artifact=report_json_artifact,
        source_artifacts=tuple(source_artifacts),
    )


def _load_sources_from_packet(
    root: Path,
    *,
    packet: Mapping[str, Any],
    current: bool,
) -> _VerifiedSources:
    report = packet["report_source"]
    sources = _load_sources(
        root,
        task_id=str(packet["task_id"]),
        coverage_matrix_id=str(packet["coverage_matrix_id"]),
        report_workflow_id=(str(report["workflow_id"]) if report is not None else None),
        report_result_id=(str(report["result_id"]) if report is not None else None),
        current=current,
    )
    if list(sources.source_artifacts) != packet["source_artifacts"]:
        raise ResearchTaskTerminalDecisionError(
            "E2q source Artifact inventory differs from its packet"
        )
    if _packet_payload(
        sources=sources,
        prepared_at_utc=str(packet["prepared_at_utc"]),
    ) != packet:
        raise ResearchTaskTerminalDecisionError(
            "E2q verified sources no longer reproduce the completion packet"
        )
    return sources


def _source_artifacts(
    root: Path,
    *,
    matrix: ExecutionCoverageMatrixBundle,
    epoch: ExecutionCoverageEpochBundle,
    report_manifest: Mapping[str, Any] | None,
    report_manifest_artifact: Mapping[str, Any] | None,
    report_index_artifact: Mapping[str, Any] | None,
    report_json_artifact: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    approval_artifact = _strict_reference(epoch.epoch["delivery_scope"]["approval_artifact"])
    approval_manifest = _read_reference_json(root, approval_artifact)
    approval_index = _reference_existing(
        root,
        root / str(approval_manifest["artifact_index_relative_path"]),
        artifact_type="research_task_delivery_scope_approval_artifact_index",
    )
    artifacts = [
        _strict_reference(matrix.matrix_artifact),
        _strict_reference(matrix.artifact_index_artifact),
        _strict_reference(epoch.epoch_artifact),
        _strict_reference(epoch.artifact_index_artifact),
        _strict_reference(epoch.epoch["delivery_scope"]["contract_artifact"]),
        _strict_reference(epoch.epoch["delivery_scope"]["contract_artifact_index"]),
        approval_artifact,
        approval_index,
    ]
    if epoch.epoch["claim_ledger_artifact"] is not None:
        artifacts.append(_strict_reference(epoch.epoch["claim_ledger_artifact"]))
    e2m = epoch.epoch["e2m_source"]
    if e2m is not None:
        e2m_manifest_artifact = _strict_reference(e2m["manifest_artifact"])
        e2m_manifest = _read_reference_json(root, e2m_manifest_artifact)
        artifacts.extend(
            [
                e2m_manifest_artifact,
                _reference_existing(
                    root,
                    root / str(e2m_manifest["artifact_index_relative_path"]),
                    artifact_type="integrated_research_report_artifact_index",
                ),
                _strict_reference(e2m["report_json_artifact"]),
            ]
        )
    if report_manifest is not None:
        if (
            report_manifest_artifact is None
            or report_index_artifact is None
            or report_json_artifact is None
        ):
            raise ResearchTaskTerminalDecisionError("E2q report Artifact set is incomplete")
        artifacts.extend(
            [
                _strict_reference(report_manifest_artifact),
                _strict_reference(report_index_artifact),
                _strict_reference(report_json_artifact),
            ]
        )
    seen: set[tuple[str, str]] = set()
    output: list[dict[str, Any]] = []
    for artifact in artifacts:
        key = (str(artifact["relative_path"]), str(artifact["sha256"]))
        if key in seen:
            continue
        _verify_existing_reference(root, artifact)
        seen.add(key)
        output.append(artifact)
    return output


def _packet_payload(
    *,
    sources: _VerifiedSources,
    prepared_at_utc: str,
) -> dict[str, Any]:
    matrix = sources.matrix.matrix
    epoch = sources.epoch.epoch
    report = sources.report_manifest
    report_source = (
        {
            "workflow_id": report["workflow_id"],
            "result_id": report["result_id"],
            "status": report["status"],
            "body_status": report["body_status"],
            "final_report_id": report["final_report_id"],
            "manifest_artifact": sources.report_manifest_artifact,
            "artifact_index_artifact": sources.report_index_artifact,
            "report_json_artifact": sources.report_json_artifact,
        }
        if report is not None
        else None
    )
    complete = bool(
        matrix["status"] == "READY_FOR_COMPLETE_REPORT_WRITING"
        and report_source is not None
        and report_source["body_status"] == "COMPLETE_BODY"
    )
    partial = bool(
        matrix["status"] == "READY_FOR_PARTIAL_REPORT_WRITING"
        and report_source is not None
        and report_source["body_status"] == "PARTIAL"
    )
    failed = bool(matrix["status"] == "BLOCKED" and report_source is None)
    reasons = []
    if complete:
        reasons.append("COMPLETE_COVERAGE_AND_APPROVED_COMPLETE_BODY")
    if partial:
        reasons.append("PARTIAL_COVERAGE_AND_APPROVED_GAP_DISCLOSING_REPORT")
    if failed:
        reasons.append("HEAD_RUNTIME_BLOCKED_RETRY_EXHAUSTION_REQUIRES_RESEARCHER_ATTESTATIONS")
    if report_source is None:
        reasons.append("NO_APPROVED_E2P_REPORT_BOUND")
    base = {
        "schema_version": "1.0.0",
        "capability_id": "pca.task_completion.research_task_terminal_decision",
        "capability_version": "0.1.0",
        "completion_packet_id": "",
        "workflow_id": "",
        "task_id": matrix["task_id"],
        "delivery_scope_contract_id": matrix["delivery_scope_contract_id"],
        "delivery_scope_version": matrix["delivery_scope_version"],
        "coverage_matrix_id": matrix["coverage_matrix_id"],
        "coverage_epoch_id": matrix["coverage_epoch_id"],
        "head_plan_id": matrix["head_plan_id"],
        "head_plan_version": matrix["head_plan_version"],
        "coverage_status": matrix["status"],
        "coverage_summary": matrix["summary"],
        "coverage_gaps": list(matrix["gaps"]),
        "plan_event_bindings": [
            {
                key: row[key]
                for key in (
                    "lineage_position",
                    "plan_id",
                    "plan_version",
                    "event_count",
                    "last_event_id",
                    "event_log_snapshot_artifact",
                )
            }
            for row in epoch["plan_lineage"]
        ],
        "claim_ledger_snapshot_id": epoch["claim_ledger_snapshot_id"],
        "claim_ledger_version": epoch["claim_ledger_version"],
        "e2m_source": epoch["e2m_source"],
        "report_source": report_source,
        "source_artifacts": list(sources.source_artifacts),
        "terminal_eligibility": {
            "approve_complete": complete,
            "accept_partial_and_close": partial,
            "confirm_failed": failed,
            "cancel_task": True,
            "continue_or_replan": True,
            "reason_codes": sorted(reasons),
        },
        "nonterminal_status": "BLOCKED" if matrix["status"] == "BLOCKED" else "ACTIVE",
        "prepared_at_utc": prepared_at_utc,
        "permissions": {
            "can_request_terminal_decision": True,
            "research_task_completed": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
    }
    packet_id = _completion_packet_id(base)
    base["completion_packet_id"] = packet_id
    base["workflow_id"] = _workflow_id(packet_id)
    return _json_object(base)


def _validate_decision(
    decision: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    schema_root: Path,
) -> None:
    payload = _json_object(decision)
    _validate_schema(
        payload,
        "research_task_terminal_decision.schema.json",
        schema_root=schema_root,
    )
    if any(
        payload[key] != packet[key]
        for key in (
            "workflow_id",
            "completion_packet_id",
            "task_id",
            "delivery_scope_contract_id",
            "delivery_scope_version",
        )
    ):
        raise ResearchTaskTerminalDecisionError("E2q decision identity changed")
    action = str(payload["action"])
    eligibility = _ACTION_TO_ELIGIBILITY[action]
    if packet["terminal_eligibility"][eligibility] is not True:
        raise ResearchTaskTerminalDecisionError(
            f"E2q action {action} is not eligible for the verified sources"
        )
    if (
        payload["confirmed_exact_sources_and_contract"] is not True
        or payload["confirmed_effect_for_this_contract_version"] is not True
    ):
        raise ResearchTaskTerminalDecisionError(
            "E2q researcher did not confirm the exact sources and contract effect"
        )
    report_confirmation_expected = action in {
        "APPROVE_COMPLETE",
        "ACCEPT_PARTIAL_AND_CLOSE",
    }
    if payload["confirmed_report_status_gaps_and_limits"] is not report_confirmation_expected:
        raise ResearchTaskTerminalDecisionError(
            "E2q report confirmation conflicts with the selected action"
        )
    failure_fields = (
        "confirmed_retry_exhausted",
        "confirmed_no_viable_alternative",
        "confirmed_no_acceptable_partial_deliverable",
    )
    failure_expected = action == "CONFIRM_FAILED"
    if any(payload[field] is not failure_expected for field in failure_fields):
        raise ResearchTaskTerminalDecisionError(
            "E2q failure attestations conflict with the selected action"
        )
    if _parse_utc(str(payload["decided_at_utc"])) < _parse_utc(
        str(packet["prepared_at_utc"])
    ):
        raise ResearchTaskTerminalDecisionError(
            "E2q researcher decision precedes the source packet"
        )


def _terminal_manifest_payload(
    *,
    packet: Mapping[str, Any],
    decision: Mapping[str, Any],
    status: str,
    stage_artifacts: list[dict[str, Any]],
    previous_terminal: Mapping[str, Any] | None,
    run_event_log_relative_path: str,
    researcher_decision_event_at_utc: str,
    report_artifact: Mapping[str, Any] | None,
    root: Path,
) -> dict[str, Any]:
    terminal_id = _terminal_id(str(packet["workflow_id"]))
    warnings = [*_AUTHORITY_WARNINGS]
    if status == "PARTIAL":
        warnings.append("The researcher accepted disclosed gaps and closed this contract as PARTIAL.")
    elif status == "FAILED":
        warnings.append("FAILED records exhaustion and attestations; it does not validate a scientific conclusion.")
    elif status == "CANCELLED":
        warnings.append("CANCELLED records task closure and does not validate any report or claim.")
    index_path = (
        root
        / str(packet["task_id"])
        / "task_completion"
        / "terminals"
        / terminal_id
        / "artifact_index.json"
    )
    return {
        "schema_version": "1.0.0",
        "capability_id": "pca.task_completion.research_task_terminal_decision",
        "capability_version": "0.1.0",
        "terminal_decision_id": terminal_id,
        "workflow_id": packet["workflow_id"],
        "completion_packet_id": packet["completion_packet_id"],
        "task_id": packet["task_id"],
        "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
        "delivery_scope_version": packet["delivery_scope_version"],
        "task_status": status,
        "researcher_action": decision["action"],
        "source_artifacts": packet["source_artifacts"],
        "stage_artifacts": stage_artifacts,
        "report_artifact": _json_object(report_artifact) if report_artifact is not None else None,
        "previous_terminal": (
            _json_object(previous_terminal) if previous_terminal is not None else None
        ),
        "artifact_index_relative_path": index_path.relative_to(root).as_posix(),
        "run_event_log_relative_path": run_event_log_relative_path,
        "researcher_id": decision["researcher_id"],
        "researcher_decided_at_utc": decision["decided_at_utc"],
        "researcher_decision_event_at_utc": researcher_decision_event_at_utc,
        "permissions": {
            "research_task_completed": status == "COMPLETED",
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
        "warnings": warnings,
    }


def _validate_terminal_semantics(manifest: Mapping[str, Any]) -> None:
    action = str(manifest["researcher_action"])
    status = str(manifest["task_status"])
    if _ACTION_TO_STATUS.get(action) != status:
        raise ResearchTaskTerminalDecisionError(
            "E2q terminal status conflicts with the researcher action"
        )
    report_expected = status in {"COMPLETED", "PARTIAL"}
    if (manifest["report_artifact"] is not None) is not report_expected:
        raise ResearchTaskTerminalDecisionError(
            "E2q terminal report binding conflicts with status"
        )
    if manifest["permissions"]["research_task_completed"] is not (status == "COMPLETED"):
        raise ResearchTaskTerminalDecisionError(
            "E2q terminal completion permission conflicts with status"
        )


def _validate_terminal_predecessor(
    packet: Mapping[str, Any],
    *,
    previous: Mapping[str, Any] | None,
    root: Path,
) -> None:
    if previous is None:
        return
    if int(previous["delivery_scope_version"]) >= int(packet["delivery_scope_version"]):
        raise ResearchTaskTerminalDecisionError(
            "A terminal already exists for this or a later delivery contract version"
        )
    if not _contract_descends_from(
        root,
        task_id=str(packet["task_id"]),
        descendant_contract_id=str(packet["delivery_scope_contract_id"]),
        ancestor_contract_id=str(previous["delivery_scope_contract_id"]),
    ):
        raise ResearchTaskTerminalDecisionError(
            "New E2q contract is not descended from the current terminal contract"
        )


def _contract_descends_from(
    root: Path,
    *,
    task_id: str,
    descendant_contract_id: str,
    ancestor_contract_id: str,
) -> bool:
    store = DeliveryScopeContractStore(root)
    current_id: str | None = descendant_contract_id
    seen: set[str] = set()
    try:
        while current_id is not None and current_id not in seen:
            if current_id == ancestor_contract_id:
                return True
            seen.add(current_id)
            bundle = store.load(
                task_id=task_id,
                delivery_scope_contract_id=current_id,
            )
            parent = bundle.contract["parent_delivery_scope_contract_id"]
            current_id = str(parent) if parent is not None else None
    except DeliveryScopeContractStoreError as error:
        raise ResearchTaskTerminalDecisionError(
            "E2q delivery contract ancestry failed verification"
        ) from error
    return False


def _terminal_index(
    manifest: Mapping[str, Any], manifest_reference: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "terminal_decision_id": manifest["terminal_decision_id"],
        "task_id": manifest["task_id"],
        "delivery_scope_contract_id": manifest["delivery_scope_contract_id"],
        "delivery_scope_version": manifest["delivery_scope_version"],
        "task_status": manifest["task_status"],
        "terminal_manifest_artifact": dict(manifest_reference),
        "source_artifacts": manifest["source_artifacts"],
        "stage_artifacts": manifest["stage_artifacts"],
        "report_artifact": manifest["report_artifact"],
    }


def _completion_packet_id(packet: Mapping[str, Any]) -> str:
    basis = _json_object(packet)
    basis["completion_packet_id"] = ""
    basis["workflow_id"] = ""
    basis["prepared_at_utc"] = ""
    digest = hashlib.sha256(_canonical_json_bytes(basis)).hexdigest()[:16]
    return f"research_task_completion_packet_{digest}"


def _workflow_id(packet_id: str) -> str:
    digest = hashlib.sha256(packet_id.encode("utf-8")).hexdigest()[:16]
    return f"research_task_completion_workflow_{digest}"


def _terminal_id(workflow_id: str) -> str:
    if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
        raise ResearchTaskTerminalDecisionError("Invalid E2q workflow identity")
    digest = hashlib.sha256(workflow_id.encode("utf-8")).hexdigest()[:16]
    return f"research_task_terminal_{digest}"


def _prepared_result(packet: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": "RESEARCH_TASK_TERMINAL_DECISION_REQUIRED",
        "workflow_id": packet["workflow_id"],
        "completion_packet_id": packet["completion_packet_id"],
        "nonterminal_status": packet["nonterminal_status"],
        "eligible_actions": [
            action
            for action, field in _ACTION_TO_ELIGIBILITY.items()
            if packet["terminal_eligibility"][field]
        ],
        "completion_packet": _json_object(packet),
    }


def _terminal_result(
    manifest: Mapping[str, Any],
    run_state: Mapping[str, Any],
    current_state: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": manifest["task_status"],
        "terminal_created": True,
        "terminal_decision_id": manifest["terminal_decision_id"],
        "research_task_terminal_manifest": _json_object(manifest),
        "decision_workflow_state": _json_object(run_state),
        "current_research_task_terminal_pointer": _json_object(current_state),
    }


def _latest_source_time(sources: _VerifiedSources) -> datetime:
    values = [
        str(sources.matrix.matrix["evaluated_at_utc"]),
        str(sources.epoch.epoch["captured_at_utc"]),
    ]
    if sources.report_manifest is not None:
        values.append(str(sources.report_manifest["researcher_decided_at_utc"]))
    return max(_parse_utc(value) for value in values)


def _verify_single_stage_event(
    events: RunEventStore,
    *,
    task_id: str,
    workflow_id: str,
    stage: RunStage,
    expected_sha256: str,
) -> RunEvent:
    matches = [
        event
        for event in events.events(task_id=task_id, workflow_id=workflow_id)
        if event.stage is stage and event.outcome is RunEventOutcome.PASS
    ]
    if len(matches) != 1 or matches[0].payload_sha256 != expected_sha256:
        raise ResearchTaskTerminalDecisionError(
            f"E2q event {stage.value} is missing, repeated, or bound to another Artifact"
        )
    return matches[0]


def _reference_existing(
    root: Path,
    path: Path,
    *,
    artifact_type: str,
    media_type: str = "application/json",
) -> dict[str, Any]:
    try:
        _assert_no_symlink_components(path, root=root)
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ResearchTaskTerminalDecisionError("Source Artifact escapes runs root")
        _assert_private_regular_or_directory(resolved)
        content = resolved.read_bytes()
    except ResearchTaskTerminalDecisionError:
        raise
    except Exception as error:
        raise ResearchTaskTerminalDecisionError(
            "Source Artifact is missing, linked, shared, or non-private"
        ) from error
    if not content:
        raise ResearchTaskTerminalDecisionError("Source Artifact is empty")
    return _artifact_reference(
        artifact_type=artifact_type,
        relative_path=resolved.relative_to(root).as_posix(),
        content=content,
        media_type=media_type,
    )


def _reference_for_content(
    *,
    root: Path,
    path: Path,
    artifact_type: str,
    content: bytes,
) -> dict[str, Any]:
    return _artifact_reference(
        artifact_type=artifact_type,
        relative_path=path.relative_to(root).as_posix(),
        content=content,
        media_type="application/json",
    )


def _strict_reference(value: Mapping[str, Any]) -> dict[str, Any]:
    payload = _json_object(value)
    required = {"artifact_type", "relative_path", "sha256", "byte_size", "media_type"}
    if set(payload) != required:
        raise ResearchTaskTerminalDecisionError("Artifact reference fields changed")
    if (
        not isinstance(payload["byte_size"], int)
        or isinstance(payload["byte_size"], bool)
        or payload["byte_size"] < 1
        or not re.fullmatch(r"[0-9a-f]{64}", str(payload["sha256"]))
    ):
        raise ResearchTaskTerminalDecisionError("Artifact reference is invalid")
    return payload


def _verify_existing_reference(root: Path, reference: Mapping[str, Any]) -> Path:
    expected = _strict_reference(reference)
    relative = Path(str(expected["relative_path"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise ResearchTaskTerminalDecisionError("Source Artifact path is unsafe")
    actual = _reference_existing(
        root,
        root / relative,
        artifact_type=str(expected["artifact_type"]),
        media_type=str(expected["media_type"]),
    )
    if actual != expected:
        raise ResearchTaskTerminalDecisionError("Source Artifact reference changed")
    return (root / relative).resolve()


def _read_reference_json(root: Path, reference: Mapping[str, Any]) -> dict[str, Any]:
    path = _verify_existing_reference(root, reference)
    try:
        payload = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResearchTaskTerminalDecisionError("Referenced JSON is invalid") from error
    if not isinstance(payload, dict) or _canonical_json_bytes(payload) != path.read_bytes():
        raise ResearchTaskTerminalDecisionError("Referenced JSON is not canonical")
    return payload


def _decision_input(decision: Mapping[str, Any]) -> dict[str, Any]:
    return {field: decision[field] for field in _DECISION_FIELDS}


def _exact_input(
    value: Mapping[str, Any],
    *,
    fields: set[str],
    label: str,
) -> dict[str, Any]:
    payload = _json_object(value)
    if set(payload) != fields:
        raise ResearchTaskTerminalDecisionError(f"{label} fields do not match contract")
    return payload


def _validate_schema(payload: Any, schema_name: str, *, schema_root: Path) -> None:
    try:
        schema = json.loads((schema_root / schema_name).read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema, format_checker=FormatChecker()
        ).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ResearchTaskTerminalDecisionError(
            f"E2q payload failed {schema_name}"
        ) from error


def _scan_credentials(content: bytes) -> None:
    try:
        _reject_credentials(content)
    except ExecutionCoverageEpochError as error:
        raise ResearchTaskTerminalDecisionError(
            "E2q payload failed credential scanning"
        ) from error


def _validate_task(task_id: str) -> None:
    if (
        not _TASK_PATTERN.fullmatch(task_id)
        or task_id in {".", ".."}
        or ".." in task_id
    ):
        raise ResearchTaskTerminalDecisionError("Invalid E2q task identity")


def _validate_task_and_workflow(task_id: str, workflow_id: str) -> None:
    _validate_task(task_id)
    if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
        raise ResearchTaskTerminalDecisionError("Invalid E2q workflow identity")


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
        raise ResearchTaskTerminalDecisionError(
            "E2q clock must return an aware zero-offset UTC date-time"
        )
    return value.astimezone(UTC).isoformat()


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ResearchTaskTerminalDecisionError("E2q UTC date-time is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ResearchTaskTerminalDecisionError(
            "E2q date-time must use a zero-offset UTC timezone"
        )
    return parsed.astimezone(UTC)
