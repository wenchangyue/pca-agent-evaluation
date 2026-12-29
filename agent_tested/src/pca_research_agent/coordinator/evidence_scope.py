"""Evidence source capture inside the existing Coordinator transaction.

The immutable packet is an action input, not a second task state machine. A
pending proposal is verified against the exact pre-intent event prefix; the
adapter's no-pending-action rule is never disabled.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import replace
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from pca_research_agent.coordinator.models import ControlAction, ControlEventKind
from pca_research_agent.coordinator.task_completion_actions import (
    M5_EVIDENCE_COMPLETION_CONTRACT_VERSION,
    TaskCompletionActionError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.task_completion.evidence_delivery_scope import (
    EvidenceDeliveryScopeAdapter,
)


class EvidenceScopeControlBridge:
    def __init__(self, coordinator: Any) -> None:
        self._coordinator = coordinator
        self._adapter = EvidenceDeliveryScopeAdapter(coordinator)

    @staticmethod
    def _content(packet: dict[str, Any]) -> bytes:
        content = canonical_json_bytes(
            packet, error_type=TaskCompletionActionError,
            error_message="Cannot canonicalize Evidence authoring packet",
        )
        reject_sensitive_json_fields(
            content, error_type=TaskCompletionActionError,
            invalid_json_message="Invalid Evidence packet JSON",
            sensitive_field_message="Evidence packet contains credential-like fields",
            nesting_message="Evidence packet exceeds nesting limit",
        )
        return content

    def _path(self, task_id: str, packet_id: str, *, create: bool) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", task_id):
            raise TaskCompletionActionError("Invalid Evidence task ID")
        if not re.fullmatch(r"delivery_scope_authoring_packet_[0-9a-f]{16}", packet_id):
            raise TaskCompletionActionError("Invalid Evidence packet ID")
        root = self._coordinator._runs_root
        directory = root / task_id / "coordinator/task_completion/evidence_delivery_scope_authoring"
        ensure_private_directory_chain(
            root, directory, create=create, error_type=TaskCompletionActionError,
            invalid_directory_message="Unsafe Evidence packet directory",
        )
        return directory / f"{packet_id}.json"

    def _load(self, task_id: str, packet_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        path = self._path(task_id, packet_id, create=False)
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            metadata = os.fstat(handle.fileno())
            if (not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1
                    or stat.S_IMODE(metadata.st_mode) & 0o077):
                raise TaskCompletionActionError("Unsafe Evidence packet file")
            content = handle.read()
        packet = json.loads(content)
        schema = json.loads((resource_root() / "schemas"
                             / "evidence_delivery_scope_authoring_packet.schema.json").read_text())
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(packet)
        if (content != self._content(packet) or packet["task_id"] != task_id
                or packet_id != "delivery_scope_authoring_packet_"
                + hashlib.sha256(content).hexdigest()[:16]):
            raise TaskCompletionActionError("Evidence authoring packet identity drifted")
        return packet, artifact_reference(
            artifact_type="evidence_delivery_scope_authoring_packet",
            relative_path=path.relative_to(self._coordinator._runs_root).as_posix(),
            content=content,
        )

    def context(self, state: Any, *, executor_identity: str) -> dict[str, Any]:
        if state.session.coordinator_contract_version != M5_EVIDENCE_COMPLETION_CONTRACT_VERSION:
            raise TaskCompletionActionError("Evidence scope requires explicit m5-0.4.0 session")
        pending = state.pending_action_intent
        if pending is None:
            prepared = self._adapter._prepare_authoring_from_state(
                state, proposer_id=executor_identity,
            )
            packet = prepared["packet"]
            content = self._content(packet)
            packet_id = "delivery_scope_authoring_packet_" + hashlib.sha256(content).hexdigest()[:16]
            path = self._path(state.session.task_id, packet_id, create=True)
            if not path.exists():
                write_private(path, content)
                fsync_directory(path.parent)
            prefix = state
        else:
            if (pending.action_type is not ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL
                    or pending.model_executor_identity_sha256 != executor_identity):
                raise TaskCompletionActionError("Evidence source belongs to a different intent")
            packet_id = str(pending.delivery_scope_authoring_packet_id)
            packet, _ = self._load(state.session.task_id, packet_id)
            revision = packet["context"]["control_revision"]
            if revision != pending.control_revision - 1:
                raise TaskCompletionActionError("Evidence source is not the exact pre-intent revision")
            events = tuple(event for event in state.events if event.control_revision <= revision)
            if not events or events[-1].control_revision != revision:
                raise TaskCompletionActionError("Evidence source revision is absent")
            bindings = [event for event in events if event.event_kind is ControlEventKind.ACTION_BINDING]
            prefix = replace(state, events=events, control_revision=revision,
                             pending_action_intent=None, latest_binding=bindings[-1] if bindings else None)
        packet, artifact = self._load(state.session.task_id, packet_id)
        expected = self._adapter._prepare_authoring_from_state(
            prefix, proposer_id=executor_identity,
        )["packet"]
        if self._content(packet) != self._content(expected):
            raise TaskCompletionActionError("Evidence source or proposer changed after capture")
        return {
            "context_id": packet_id, "context_artifact": artifact,
            "context_packet": packet, "task_completion_route": "NORMAL",
            "focused_plan_compilation_id": None,
            "delivery_scope_authoring_packet_id": packet_id,
            "delivery_scope_contract_id": None,
            "task_completion_replan_decision_id": None,
            "independence_predecessor": None,
            "source_state": prefix,
        }

    def compile(self, state: Any, *, executor_identity: str, proposal: dict[str, Any]) -> Any:
        context = self.context(state, executor_identity=executor_identity)
        if proposal.get("proposed_by") != executor_identity:
            raise TaskCompletionActionError("Evidence proposal proposer differs from its executor")
        return self._adapter._compile_contract_from_state(
            context["source_state"], task_id=state.session.task_id,
            source_sha256=context["context_packet"]["source_sha256"], proposal=proposal,
            created_at_utc=state.pending_action_intent.occurred_at_utc,
        )["contract"]
