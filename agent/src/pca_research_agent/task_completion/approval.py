"""Audited six-stage approval of immutable E2n delivery-scope contracts."""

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
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEvent,
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractBundle,
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_WORKFLOW_PATTERN = re.compile(r"^delivery_scope_approval_[0-9a-f]{16}$")
_APPROVAL_PATTERN = re.compile(r"^delivery_scope_decision_[0-9a-f]{16}$")
_UTC_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?\+00:00$"
)
_CHECKS = (
    "CONTRACT_BUNDLE_DEEP_VERIFIED",
    "CONTRACT_CANONICAL_ID_RECALCULATED",
    "DECOMPOSITION_BUNDLE_DEEP_VERIFIED",
    "ROOT_PLAN_AND_SERIES_VERIFIED",
    "TIMING_EVIDENCE_VERIFIED",
    "SCOPE_AND_DELIVERY_BINDINGS_RECALCULATED",
    "PRIVATE_CLOSED_FILE_SET_VERIFIED",
)
_REVIEW_DIMENSIONS = (
    "RESEARCH_SCOPE_COVERAGE",
    "DELIVERY_ITEM_COMPLETENESS",
    "ACCEPTANCE_CRITERIA_TESTABILITY",
    "ROOT_PLAN_ALIGNMENT",
    "TIMING_AND_CHANGE_DISCLOSURE",
    "SAFETY_AND_PERMISSION_BOUNDARIES",
)
_CONFIRMATIONS = (
    "confirmed_scope_and_exclusions",
    "confirmed_delivery_and_acceptance_criteria",
    "confirmed_timing_and_change_disclosure",
    "confirmed_e2n_only_not_task_completion",
)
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
_FINAL_FILENAMES = frozenset(
    {"delivery_scope_approval_manifest.json", "artifact_index.json"}
)


class DeliveryScopeApprovalError(RuntimeError):
    """Raised when a delivery-scope approval cannot advance safely."""


class DeliveryScopeApprovalStore:
    """Persist immutable approval stages and a closed terminal bundle."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "research_task_delivery_scope_approval_packet": (
            "research_task_delivery_scope_approval_packet.json"
        ),
        "research_task_delivery_scope_proposal_binding": (
            "research_task_delivery_scope_proposal_binding.json"
        ),
        "research_task_delivery_scope_deterministic_check": (
            "research_task_delivery_scope_deterministic_check.json"
        ),
        "research_task_delivery_scope_independent_review": (
            "research_task_delivery_scope_independent_review.json"
        ),
        "research_task_delivery_scope_researcher_decision": (
            "research_task_delivery_scope_researcher_decision.json"
        ),
    }

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._contracts = DeliveryScopeContractStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._schema_root = resource_root() / "schemas"

    @property
    def root(self) -> Path:
        return self._root

    def workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if (
            not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _WORKFLOW_PATTERN.fullmatch(workflow_id)
        ):
            raise DeliveryScopeApprovalError("Invalid delivery-scope approval identity")
        candidate = self._root / task_id / "workflows" / workflow_id
        _assert_no_symlink_components(candidate, root=self._root)
        directory = candidate.resolve()
        if not directory.is_relative_to(self._root):
            raise DeliveryScopeApprovalError("Delivery-scope approval path escapes run root")
        return directory

    def stage_path(self, *, task_id: str, workflow_id: str, artifact_type: str) -> Path:
        try:
            filename = self._STAGE_FILENAMES[artifact_type]
        except KeyError as error:
            raise DeliveryScopeApprovalError(
                f"Unsupported delivery-scope approval stage: {artifact_type}"
            ) from error
        return self.workflow_directory(task_id, workflow_id) / filename

    def write_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        self._validate_schema(payload, f"{artifact_type}.schema.json")
        content = _canonical_json_bytes(payload)
        _reject_credentials(content)
        path = self.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        _write_immutable(path, content)
        return self.reference(path, artifact_type=artifact_type)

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
        payload, content = _read_canonical_private_json(path)
        self._validate_schema(payload, f"{artifact_type}.schema.json")
        _reject_credentials(content)
        return payload

    def reference(self, path: Path, *, artifact_type: str) -> dict[str, Any]:
        resolved = path.expanduser().resolve()
        if not resolved.is_relative_to(self._root):
            raise DeliveryScopeApprovalError("Approval Artifact is outside run root")
        _assert_private_regular_file(path)
        content = path.read_bytes()
        if not content:
            raise DeliveryScopeApprovalError("Approval Artifact is empty")
        return _artifact_reference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            content=content,
        )

    def persist_manifest(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        payload = _json_object(manifest)
        self._validate_schema(
            payload,
            "research_task_delivery_scope_approval_manifest.schema.json",
        )
        _validate_manifest_semantics(payload)
        task_id = str(payload["task_id"])
        workflow_id = str(payload["workflow_id"])
        approval_id = str(payload["approval_id"])
        final_directory = self._final_directory(task_id, workflow_id, approval_id)
        manifest_path = final_directory / "delivery_scope_approval_manifest.json"
        manifest_content = _canonical_json_bytes(payload)
        _reject_credentials(manifest_content)
        manifest_reference = _artifact_reference(
            artifact_type="research_task_delivery_scope_approval_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            content=manifest_content,
        )
        index = _artifact_index(payload, manifest_reference)
        self._validate_schema(
            index,
            "research_task_delivery_scope_approval_artifact_index.schema.json",
        )
        index_content = _canonical_json_bytes(index)
        _reject_credentials(index_content)

        if final_directory.exists():
            existing, existing_content = _read_canonical_private_json(manifest_path)
            if existing != payload or existing_content != manifest_content:
                raise DeliveryScopeApprovalError("Existing approval manifest differs")
            self.verify_manifest(payload, require_terminal_event=False)
            return manifest_reference

        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(final_directory.parent, 0o700)
        staging = Path(
            tempfile.mkdtemp(prefix=f".{approval_id}.", dir=final_directory.parent)
        )
        os.chmod(staging, 0o700)
        try:
            _write_private(staging / manifest_path.name, manifest_content)
            _write_private(staging / "artifact_index.json", index_content)
            _fsync_directory(staging)
            os.rename(staging, final_directory)
            _fsync_directory(final_directory.parent)
        except OSError as error:
            if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
                existing = self.load_manifest(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    approval_id=approval_id,
                    require_terminal_event=False,
                )
                if existing != payload:
                    raise DeliveryScopeApprovalError(
                        "Approval manifest identity collision"
                    )
                return self.reference(
                    manifest_path,
                    artifact_type="research_task_delivery_scope_approval_manifest",
                )
            raise DeliveryScopeApprovalError("Cannot persist approval manifest") from error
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
        approval_id: str,
        require_terminal_event: bool = True,
        _verified_contract_bundle: DeliveryScopeContractBundle | None = None,
    ) -> dict[str, Any]:
        final_directory = self._final_directory(task_id, workflow_id, approval_id)
        _assert_private_directory(final_directory)
        try:
            names = {path.name for path in final_directory.iterdir()}
        except OSError as error:
            raise DeliveryScopeApprovalError("Cannot enumerate approval bundle") from error
        if names != _FINAL_FILENAMES:
            raise DeliveryScopeApprovalError(
                "Approval bundle contains unindexed or missing files"
            )
        manifest, _ = _read_canonical_private_json(
            final_directory / "delivery_scope_approval_manifest.json"
        )
        if (
            manifest.get("task_id") != task_id
            or manifest.get("workflow_id") != workflow_id
            or manifest.get("approval_id") != approval_id
        ):
            raise DeliveryScopeApprovalError("Approval manifest identity differs from path")
        self.verify_manifest(
            manifest,
            require_terminal_event=require_terminal_event,
            _verified_contract_bundle=_verified_contract_bundle,
        )
        return manifest

    def verify_manifest(
        self,
        manifest: Mapping[str, Any],
        *,
        require_terminal_event: bool = True,
        _verified_contract_bundle: DeliveryScopeContractBundle | None = None,
    ) -> None:
        payload = _json_object(manifest)
        self._validate_schema(
            payload,
            "research_task_delivery_scope_approval_manifest.schema.json",
        )
        _validate_manifest_semantics(payload)
        task_id = str(payload["task_id"])
        workflow_id = str(payload["workflow_id"])
        approval_id = str(payload["approval_id"])
        contract_id = str(payload["delivery_scope_contract_id"])
        bundle = _verified_contract_bundle
        if bundle is None:
            bundle = self._load_contract(
                task_id=task_id,
                contract_id=contract_id,
            )
        elif (
            bundle.task_id != task_id
            or bundle.delivery_scope_contract_id != contract_id
        ):
            raise DeliveryScopeApprovalError(
                "Preverified approval contract identity differs from manifest"
            )
        if workflow_id != _workflow_id(bundle) or approval_id != _approval_id(workflow_id):
            raise DeliveryScopeApprovalError("Approval identity was not recalculated")

        packet = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_approval_packet",
        )
        proposal = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_proposal_binding",
        )
        check = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_deterministic_check",
        )
        review = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_independent_review",
        )
        decision = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_researcher_decision",
        )
        expected_packet = _packet_payload(
            bundle=bundle,
            workflow_id=workflow_id,
            prepared_at_utc=str(packet["prepared_at_utc"]),
        )
        if packet != expected_packet:
            raise DeliveryScopeApprovalError("Approval packet changed")
        _validate_proposal_binding(proposal, packet=packet)
        _validate_check(check, packet=packet, proposal=proposal)
        _validate_review(review, packet=packet)
        _validate_decision(decision, packet=packet, review=review)

        stages = self._stage_references(task_id=task_id, workflow_id=workflow_id)
        expected_manifest = _manifest_payload(
            packet=packet,
            review=review,
            decision=decision,
            stage_artifacts=stages,
            event_log_relative_path=str(payload["run_event_log_relative_path"]),
            decided_at_utc=str(payload["researcher_decided_at_utc"]),
        )
        if payload != expected_manifest:
            raise DeliveryScopeApprovalError("Approval terminal was not recalculated")

        events = RunEventStore(self._root)
        expected_stage_events = (
            (RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED, stages[0]["sha256"]),
            (RunStage.DELIVERY_SCOPE_PROPOSED, stages[1]["sha256"]),
            (
                RunStage.DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED,
                stages[2]["sha256"],
            ),
            (
                RunStage.DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED,
                stages[3]["sha256"],
            ),
            (RunStage.RESEARCHER_DELIVERY_SCOPE_DECIDED, stages[4]["sha256"]),
        )
        researcher_decision_event: RunEvent | None = None
        for stage, expected_sha256 in expected_stage_events:
            event = _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=stage,
                expected_sha256=expected_sha256,
            )
            if stage is RunStage.RESEARCHER_DELIVERY_SCOPE_DECIDED:
                researcher_decision_event = event
        if (
            researcher_decision_event is None
            or payload["researcher_decided_at_utc"]
            != researcher_decision_event.occurred_at_utc
        ):
            raise DeliveryScopeApprovalError(
                "Approval timestamp differs from researcher-decision event"
            )
        state = events.state(task_id=task_id, workflow_id=workflow_id)
        if state.event_log_relative_path != payload["run_event_log_relative_path"]:
            raise DeliveryScopeApprovalError("Approval event-log identity changed")

        final_directory = self._final_directory(task_id, workflow_id, approval_id)
        manifest_path = final_directory / "delivery_scope_approval_manifest.json"
        manifest_reference = self.reference(
            manifest_path,
            artifact_type="research_task_delivery_scope_approval_manifest",
        )
        index, _ = _read_canonical_private_json(final_directory / "artifact_index.json")
        self._validate_schema(
            index,
            "research_task_delivery_scope_approval_artifact_index.schema.json",
        )
        if index != _artifact_index(payload, manifest_reference):
            raise DeliveryScopeApprovalError("Approval Artifact Index changed")
        if require_terminal_event:
            _verify_single_stage_event(
                events,
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if payload["status"] == "DELIVERY_SCOPE_APPROVED"
                    else RunStage.BLOCKED
                ),
                expected_sha256=manifest_reference["sha256"],
            )

    def _stage_references(self, *, task_id: str, workflow_id: str) -> list[dict[str, Any]]:
        return [
            self.reference(
                self.stage_path(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type=artifact_type,
                ),
                artifact_type=artifact_type,
            )
            for artifact_type in self._STAGE_FILENAMES
        ]

    def _load_contract(
        self,
        *,
        task_id: str,
        contract_id: str,
    ) -> DeliveryScopeContractBundle:
        try:
            return self._contracts.load(
                task_id=task_id,
                delivery_scope_contract_id=contract_id,
            )
        except DeliveryScopeContractStoreError as error:
            raise DeliveryScopeApprovalError(str(error)) from error

    def _final_directory(self, task_id: str, workflow_id: str, approval_id: str) -> Path:
        if not _APPROVAL_PATTERN.fullmatch(approval_id):
            raise DeliveryScopeApprovalError("Invalid delivery-scope approval result identity")
        candidate = self.workflow_directory(task_id, workflow_id) / "final" / approval_id
        _assert_no_symlink_components(candidate, root=self._root)
        return candidate

    def _validate_schema(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise DeliveryScopeApprovalError(
                f"Delivery-scope approval failed schema validation: {schema_name}"
            ) from error


class DeliveryScopeApprovalWorkflow:
    """Approve or block one exact immutable delivery-scope proposal."""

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
        self._store = DeliveryScopeApprovalStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._events = RunEventStore(self._root, now=self._now)
        self._contracts = DeliveryScopeContractStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )

    def prepare(
        self,
        *,
        task_id: str,
        delivery_scope_contract_id: str,
    ) -> dict[str, Any]:
        bundle = self._load_contract(
            task_id,
            delivery_scope_contract_id,
        )
        workflow_id = _workflow_id(bundle)
        approval_id = _approval_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / approval_id
            / "delivery_scope_approval_manifest.json"
        )
        if final_path.is_file():
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                approval_id=approval_id,
                require_terminal_event=False,
            )
            reference = self._store.reference(
                final_path,
                artifact_type="research_task_delivery_scope_approval_manifest",
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if manifest["status"] == "DELIVERY_SCOPE_APPROVED"
                    else RunStage.BLOCKED
                ),
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:terminal",
                payload_sha256=str(reference["sha256"]),
            )
            self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                approval_id=approval_id,
            )
            return _terminal_result(manifest, state.to_dict())

        bundle = self._load_contract(
            task_id,
            delivery_scope_contract_id,
            enforce_current_root_inventory=True,
        )

        packet_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_approval_packet",
        )
        prepared_at = (
            str(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="research_task_delivery_scope_approval_packet",
                )["prepared_at_utc"]
            )
            if packet_path.is_file()
            else _runtime_timestamp(self._now())
        )
        packet = _packet_payload(
            bundle=bundle,
            workflow_id=workflow_id,
            prepared_at_utc=prepared_at,
        )
        packet_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_approval_packet",
            payload=packet,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:sources",
            payload_sha256=str(packet_ref["sha256"]),
        )

        proposal = _proposal_binding_payload(packet)
        proposal_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_proposal_binding",
            payload=proposal,
        )
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.DELIVERY_SCOPE_PROPOSED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:proposal",
            payload_sha256=str(proposal_ref["sha256"]),
        )

        check = _check_payload(packet, proposal)
        check_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_deterministic_check",
            payload=check,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:check",
            payload_sha256=str(check_ref["sha256"]),
        )
        return {
            "status": "DELIVERY_SCOPE_INDEPENDENT_REVIEW_REQUIRED",
            "workflow_id": workflow_id,
            "approval_id": approval_id,
            "run_state": state.to_dict(),
            "approval_packet": packet,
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
        packet = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_delivery_scope_approval_packet",
            RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED,
        )
        self._assert_current_contract_sources(packet)
        proposal = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_delivery_scope_proposal_binding",
            RunStage.DELIVERY_SCOPE_PROPOSED,
        )
        check = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_delivery_scope_deterministic_check",
            RunStage.DELIVERY_SCOPE_DETERMINISTICALLY_CHECKED,
        )
        _validate_proposal_binding(proposal, packet=packet)
        _validate_check(check, packet=packet, proposal=proposal)
        review_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_independent_review",
        )
        reviewed_at = (
            str(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="research_task_delivery_scope_independent_review",
                )["reviewed_at_utc"]
            )
            if review_path.is_file()
            else _runtime_timestamp(self._now())
        )
        review = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
            "reviewer_id": scientific_review.get("reviewer_id"),
            "independent_review": scientific_review.get("independent_review"),
            "action": scientific_review.get("action"),
            "dimension_reviews": _json_array(scientific_review.get("dimension_reviews")),
            "review_reason": scientific_review.get("review_reason"),
            "reviewed_at_utc": reviewed_at,
        }
        _validate_review(review, packet=packet)
        review_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_independent_review",
            payload=review,
        )
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:review",
            payload_sha256=str(review_ref["sha256"]),
        )
        return {
            "status": "RESEARCHER_DELIVERY_SCOPE_DECISION_REQUIRED",
            "run_state": state.to_dict(),
            "researcher_decision_contract": {
                "actions": ["APPROVE", "REJECT"],
                "required_confirmations": list(_CONFIRMATIONS),
                "researcher_must_differ_from_proposer_and_reviewer": True,
                "reviewer_action": review["action"],
            },
        }

    def confirm_researcher_decision(
        self,
        *,
        task_id: str,
        workflow_id: str,
        researcher_decision: Mapping[str, Any],
    ) -> dict[str, Any]:
        approval_id = _approval_id(workflow_id)
        final_path = (
            self._store.workflow_directory(task_id, workflow_id)
            / "final"
            / approval_id
            / "delivery_scope_approval_manifest.json"
        )
        if final_path.is_file():
            existing = self._store.load_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="research_task_delivery_scope_researcher_decision",
            )
            if _decision_input(existing) != _json_object(researcher_decision):
                raise DeliveryScopeApprovalError("Approval already has another decision")
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                approval_id=approval_id,
                require_terminal_event=False,
            )
            reference = self._store.reference(
                final_path,
                artifact_type="research_task_delivery_scope_approval_manifest",
            )
            _, state = self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=(
                    RunStage.APPROVED
                    if manifest["status"] == "DELIVERY_SCOPE_APPROVED"
                    else RunStage.BLOCKED
                ),
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:terminal",
                payload_sha256=str(reference["sha256"]),
            )
            self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                approval_id=approval_id,
            )
            return _terminal_result(manifest, state.to_dict())

        packet = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_delivery_scope_approval_packet",
            RunStage.DELIVERY_SCOPE_SOURCES_VERIFIED,
        )
        self._assert_current_contract_sources(packet)
        review = self._load_bound_stage(
            task_id,
            workflow_id,
            "research_task_delivery_scope_independent_review",
            RunStage.DELIVERY_SCOPE_INDEPENDENTLY_REVIEWED,
        )
        decision_path = self._store.stage_path(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_researcher_decision",
        )
        decided_at = (
            str(
                self._store.load_stage(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    artifact_type="research_task_delivery_scope_researcher_decision",
                )["decided_at_utc"]
            )
            if decision_path.is_file()
            else _runtime_timestamp(self._now())
        )
        decision = {
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
            "researcher_id": researcher_decision.get("researcher_id"),
            "action": researcher_decision.get("action"),
            **{
                field: researcher_decision.get(field)
                for field in _CONFIRMATIONS
            },
            "decision_reason": researcher_decision.get("decision_reason"),
            "decided_at_utc": decided_at,
        }
        _validate_decision(decision, packet=packet, review=review)
        decision_ref = self._store.write_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="research_task_delivery_scope_researcher_decision",
            payload=decision,
        )
        decision_event, _ = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.RESEARCHER_DELIVERY_SCOPE_DECIDED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:researcher",
            payload_sha256=str(decision_ref["sha256"]),
        )
        approved = review["action"] == "APPROVE" and decision["action"] == "APPROVE"
        manifest = _manifest_payload(
            packet=packet,
            review=review,
            decision=decision,
            stage_artifacts=self._store._stage_references(
                task_id=task_id,
                workflow_id=workflow_id,
            ),
            event_log_relative_path=self._events.state(
                task_id=task_id,
                workflow_id=workflow_id,
            ).event_log_relative_path,
            decided_at_utc=decision_event.occurred_at_utc,
        )
        if (manifest["status"] == "DELIVERY_SCOPE_APPROVED") is not approved:
            raise DeliveryScopeApprovalError("Approval terminal status conflicts")
        manifest_ref = self._store.persist_manifest(manifest)
        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.APPROVED if approved else RunStage.BLOCKED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=str(manifest_ref["sha256"]),
        )
        self._store.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            approval_id=approval_id,
        )
        return _terminal_result(manifest, state.to_dict())

    def _load_contract(
        self,
        task_id: str,
        contract_id: str,
        *,
        enforce_current_root_inventory: bool = False,
    ) -> DeliveryScopeContractBundle:
        try:
            return self._contracts.load(
                task_id=task_id,
                delivery_scope_contract_id=contract_id,
                enforce_current_root_inventory=enforce_current_root_inventory,
            )
        except DeliveryScopeContractStoreError as error:
            raise DeliveryScopeApprovalError(str(error)) from error

    def _assert_current_contract_sources(self, packet: Mapping[str, Any]) -> None:
        bundle = self._load_contract(
            str(packet["task_id"]),
            str(packet["delivery_scope_contract_id"]),
            enforce_current_root_inventory=True,
        )
        if (
            _workflow_id(bundle) != packet["workflow_id"]
            or bundle.contract_artifact != packet["contract_artifact"]
            or bundle.artifact_index_artifact != packet["contract_artifact_index"]
        ):
            raise DeliveryScopeApprovalError(
                "Current contract sources differ from approval packet"
            )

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
            expected_sha256=str(reference["sha256"]),
        )
        return payload


def _packet_payload(
    *,
    bundle: DeliveryScopeContractBundle,
    workflow_id: str,
    prepared_at_utc: str,
) -> dict[str, Any]:
    contract = bundle.contract
    payload = {
        "schema_version": "1.0.0",
        "workflow_id": workflow_id,
        "task_id": bundle.task_id,
        "delivery_scope_contract_id": bundle.delivery_scope_contract_id,
        "delivery_scope_version": contract["delivery_scope_version"],
        "contract_status": contract["status"],
        "contract_artifact": bundle.contract_artifact,
        "contract_artifact_index": bundle.artifact_index_artifact,
        "proposer_id": contract["changed_by"],
        "contract_timing": contract["contract_timing"],
        "change_classification": contract["change_classification"],
        "post_execution_scope_change": contract["post_execution_scope_change"],
        "prepared_at_utc": prepared_at_utc,
    }
    _validate_utc(prepared_at_utc, "prepared_at_utc")
    if _parse_utc(prepared_at_utc) < _parse_utc(
        str(bundle.artifact_index["persisted_at_utc"])
    ):
        raise DeliveryScopeApprovalError(
            "Approval preparation precedes contract persistence"
        )
    return payload


def _proposal_binding_payload(packet: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
        "delivery_scope_version": packet["delivery_scope_version"],
        "proposal_artifact": packet["contract_artifact"],
        "proposed_by": packet["proposer_id"],
        "bound_at_utc": packet["prepared_at_utc"],
    }


def _validate_proposal_binding(
    proposal: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
) -> None:
    if proposal != _proposal_binding_payload(packet):
        raise DeliveryScopeApprovalError("Proposal binding changed the immutable contract")


def _check_payload(
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": packet["workflow_id"],
        "task_id": packet["task_id"],
        "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
        "proposal_artifact_sha256": proposal["proposal_artifact"]["sha256"],
        "status": "PASS",
        "checks": list(_CHECKS),
        "checked_at_utc": packet["prepared_at_utc"],
    }


def _validate_check(
    check: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> None:
    if check != _check_payload(packet, proposal):
        raise DeliveryScopeApprovalError("Deterministic scope check changed")


def _validate_review(review: Mapping[str, Any], *, packet: Mapping[str, Any]) -> None:
    _validate_utc(str(review.get("reviewed_at_utc")), "reviewed_at_utc")
    if _parse_utc(str(review["reviewed_at_utc"])) < _parse_utc(
        str(packet["prepared_at_utc"])
    ):
        raise DeliveryScopeApprovalError("Independent review precedes approval preparation")
    if (
        review.get("workflow_id") != packet["workflow_id"]
        or review.get("delivery_scope_contract_id")
        != packet["delivery_scope_contract_id"]
        or review.get("reviewer_id") == packet["proposer_id"]
        or review.get("independent_review") is not True
    ):
        raise DeliveryScopeApprovalError("Delivery-scope review is not independent")
    dimensions = review.get("dimension_reviews")
    if (
        not isinstance(dimensions, list)
        or not all(isinstance(item, dict) for item in dimensions)
        or [item.get("dimension") for item in dimensions]
        != list(_REVIEW_DIMENSIONS)
    ):
        raise DeliveryScopeApprovalError("Delivery-scope review dimensions are incomplete")
    judgements = [item.get("judgement") for item in dimensions]
    action = review.get("action")
    if (
        action == "APPROVE"
        and any(judgement != "PASS" for judgement in judgements)
        or action == "REVISE"
        and (
            "CONCERN" not in judgements
            or "BLOCK" in judgements
        )
        or action == "BLOCK"
        and "BLOCK" not in judgements
        or action not in {"APPROVE", "REVISE", "BLOCK"}
    ):
        raise DeliveryScopeApprovalError("Review action conflicts with dimension judgements")


def _validate_decision(
    decision: Mapping[str, Any],
    *,
    packet: Mapping[str, Any],
    review: Mapping[str, Any],
) -> None:
    _validate_utc(str(decision.get("decided_at_utc")), "decided_at_utc")
    if _parse_utc(str(decision["decided_at_utc"])) < _parse_utc(
        str(review["reviewed_at_utc"])
    ):
        raise DeliveryScopeApprovalError("Researcher decision precedes independent review")
    researcher_id = decision.get("researcher_id")
    if (
        decision.get("workflow_id") != packet["workflow_id"]
        or decision.get("delivery_scope_contract_id")
        != packet["delivery_scope_contract_id"]
        or researcher_id in {packet["proposer_id"], review["reviewer_id"]}
    ):
        raise DeliveryScopeApprovalError(
            "Researcher identity must differ from proposer and reviewer"
        )
    action = decision.get("action")
    if action not in {"APPROVE", "REJECT"}:
        raise DeliveryScopeApprovalError("Unsupported researcher action")
    if review["action"] in {"REVISE", "BLOCK"} and action != "REJECT":
        raise DeliveryScopeApprovalError(
            "Reviewer REVISE or BLOCK cannot approve the original proposal"
        )
    positive = action == "APPROVE"
    if any(decision.get(field) is not positive for field in _CONFIRMATIONS):
        raise DeliveryScopeApprovalError(
            "Researcher confirmations conflict with decision action"
        )


def _manifest_payload(
    *,
    packet: Mapping[str, Any],
    review: Mapping[str, Any],
    decision: Mapping[str, Any],
    stage_artifacts: Sequence[Mapping[str, Any]],
    event_log_relative_path: str,
    decided_at_utc: str,
) -> dict[str, Any]:
    _validate_utc(decided_at_utc, "researcher_decided_at_utc")
    if _parse_utc(decided_at_utc) < _parse_utc(str(decision["decided_at_utc"])):
        raise DeliveryScopeApprovalError(
            "Terminal decision event precedes researcher decision Artifact"
        )
    approved = review["action"] == "APPROVE" and decision["action"] == "APPROVE"
    workflow_id = str(packet["workflow_id"])
    approval_id = _approval_id(workflow_id)
    status = "DELIVERY_SCOPE_APPROVED" if approved else "BLOCKED"
    return {
        "schema_version": "1.0.0",
        "capability_id": "pca.task_completion.delivery_scope_approval",
        "capability_version": "0.1.0",
        "approval_id": approval_id,
        "workflow_id": workflow_id,
        "task_id": packet["task_id"],
        "delivery_scope_contract_id": packet["delivery_scope_contract_id"],
        "delivery_scope_version": packet["delivery_scope_version"],
        "status": status,
        "proposal_contract_status": packet["contract_status"],
        "contract_artifact": packet["contract_artifact"],
        "contract_artifact_index": packet["contract_artifact_index"],
        "stage_artifacts": [dict(item) for item in stage_artifacts],
        "artifact_index_relative_path": (
            Path(str(packet["task_id"]))
            / "workflows"
            / workflow_id
            / "final"
            / approval_id
            / "artifact_index.json"
        ).as_posix(),
        "run_event_log_relative_path": event_log_relative_path,
        "reviewer_id": review["reviewer_id"],
        "review_action": review["action"],
        "researcher_id": decision["researcher_id"],
        "researcher_action": decision["action"],
        "researcher_decided_at_utc": decided_at_utc,
        "approved_by": decision["researcher_id"] if approved else None,
        "approved_at_utc": decided_at_utc if approved else None,
        "permissions": {
            "can_enter_e2o": approved,
            "plan_execution_coverage_approved": False,
            "full_research_task_report_authorized": False,
            "research_task_completed": False,
            "hypothesis_validated": False,
            "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False,
            "clinical_recommendation_authorized": False,
        },
        "warnings": [
            "This terminal approves only the delivery-scope contract for E2o consumption.",
            "Plan coverage, full-report writing, task completion, causal, and clinical gates remain closed.",
            "The immutable proposal contract remains PROPOSED; approval is recorded by this terminal manifest.",
        ],
    }


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    approved = manifest.get("status") == "DELIVERY_SCOPE_APPROVED"
    permissions = manifest.get("permissions")
    if not isinstance(permissions, dict):
        raise DeliveryScopeApprovalError("Approval permissions are absent")
    if (
        manifest.get("proposal_contract_status") != "PROPOSED"
        or permissions.get("can_enter_e2o") is not approved
        or permissions.get("plan_execution_coverage_approved") is not False
        or permissions.get("full_research_task_report_authorized") is not False
        or permissions.get("research_task_completed") is not False
        or permissions.get("hypothesis_validated") is not False
        or permissions.get("causal_conclusion_authorized") is not False
        or permissions.get("clinical_utility_authorized") is not False
        or permissions.get("clinical_recommendation_authorized") is not False
        or (manifest.get("approved_by") is not None) is not approved
        or (manifest.get("approved_at_utc") is not None) is not approved
    ):
        raise DeliveryScopeApprovalError("Approval terminal gates conflict")


def _artifact_index(
    manifest: Mapping[str, Any],
    manifest_reference: Mapping[str, Any],
) -> dict[str, Any]:
    index = {
        "schema_version": "1.0.0",
        "artifact_index_id": "",
        "task_id": manifest["task_id"],
        "workflow_id": manifest["workflow_id"],
        "approval_id": manifest["approval_id"],
        "delivery_scope_contract_id": manifest["delivery_scope_contract_id"],
        "terminal_status": manifest["status"],
        "created_at_utc": manifest["researcher_decided_at_utc"],
        "credential_scan": {
            "status": "PASS",
            "rejected_field_names": sorted(_SENSITIVE_FIELD_NAMES),
        },
        "files": [dict(manifest_reference)],
    }
    index["artifact_index_id"] = (
        f"delivery_scope_approval_index_{_sha256(_canonical_json_bytes(index))[:16]}"
    )
    return index


def _workflow_id(bundle: DeliveryScopeContractBundle) -> str:
    identity = {
        "task_id": bundle.task_id,
        "delivery_scope_contract_id": bundle.delivery_scope_contract_id,
        "contract_sha256": bundle.contract_artifact["sha256"],
        "artifact_index_sha256": bundle.artifact_index_artifact["sha256"],
    }
    return f"delivery_scope_approval_{_sha256(_canonical_json_bytes(identity))[:16]}"


def derive_delivery_scope_approval_workflow_id(
    bundle: DeliveryScopeContractBundle,
) -> str:
    """Return the stable approval workflow identity for one exact contract bundle."""

    return _workflow_id(bundle)


def _approval_id(workflow_id: str) -> str:
    if not _WORKFLOW_PATTERN.fullmatch(workflow_id):
        raise DeliveryScopeApprovalError("Invalid delivery-scope approval workflow identity")
    return f"delivery_scope_decision_{_sha256(workflow_id.encode())[:16]}"


def derive_delivery_scope_approval_id(workflow_id: str) -> str:
    """Return the stable terminal decision identity for an approval workflow."""

    return _approval_id(workflow_id)


def _artifact_reference(
    *,
    artifact_type: str,
    relative_path: str,
    content: bytes,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": _sha256(content),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def _verify_single_stage_event(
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
        raise DeliveryScopeApprovalError(f"Approval event does not bind {stage.value}")
    return matching[0]


def _terminal_result(manifest: Mapping[str, Any], run_state: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": manifest["status"],
        "approval_id": manifest["approval_id"],
        "delivery_scope_contract_id": manifest["delivery_scope_contract_id"],
        "can_enter_e2o": manifest["permissions"]["can_enter_e2o"],
        "can_mark_research_task_complete": False,
        "run_state": dict(run_state),
        "approval_manifest": dict(manifest),
    }


def _decision_input(decision: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "researcher_id": decision["researcher_id"],
        "action": decision["action"],
        **{field: decision[field] for field in _CONFIRMATIONS},
        "decision_reason": decision["decision_reason"],
    }


def _runtime_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise DeliveryScopeApprovalError("Runtime clock must return an aware date-time")
    return value.astimezone(UTC).isoformat()


def _validate_utc(value: str, field: str) -> None:
    if not _UTC_PATTERN.fullmatch(value):
        raise DeliveryScopeApprovalError(f"{field} must be an ISO-8601 UTC date-time")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise DeliveryScopeApprovalError(f"{field} is invalid") from error
    if parsed.utcoffset() != UTC.utcoffset(parsed):
        raise DeliveryScopeApprovalError(f"{field} must use +00:00")


def _parse_utc(value: str) -> datetime:
    _validate_utc(value, "date-time")
    return datetime.fromisoformat(value)


def _json_object(payload: Mapping[str, Any]) -> dict[str, Any]:
    try:
        normalized = json.loads(json.dumps(payload, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise DeliveryScopeApprovalError("Approval payload is not strict JSON") from error
    if not isinstance(normalized, dict):
        raise DeliveryScopeApprovalError("Approval payload must be an object")
    return normalized


def _json_array(payload: Any) -> list[Any]:
    try:
        normalized = json.loads(json.dumps(payload, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise DeliveryScopeApprovalError("Review dimensions are not strict JSON") from error
    if not isinstance(normalized, list):
        raise DeliveryScopeApprovalError("Review dimensions must be an array")
    return normalized


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
    except (TypeError, ValueError) as error:
        raise DeliveryScopeApprovalError("Approval payload is not canonical JSON") from error


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _reject_credentials(content: bytes) -> None:
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DeliveryScopeApprovalError("Approval Artifact is not JSON") from error

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in _SENSITIVE_FIELD_NAMES:
                    raise DeliveryScopeApprovalError(
                        "Approval Artifact contains a sensitive field"
                    )
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(payload)


def _read_canonical_private_json(path: Path) -> tuple[dict[str, Any], bytes]:
    _assert_private_regular_file(path)
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DeliveryScopeApprovalError("Cannot read approval JSON Artifact") from error
    if not isinstance(payload, dict) or content != _canonical_json_bytes(payload):
        raise DeliveryScopeApprovalError("Approval Artifact is not canonical JSON")
    return payload, content


def _assert_private_regular_file(path: Path) -> None:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise DeliveryScopeApprovalError("Approval Artifact is missing") from error
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise DeliveryScopeApprovalError("Approval Artifact is not a private regular file")


def _assert_private_directory(path: Path) -> None:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise DeliveryScopeApprovalError("Approval directory is missing") from error
    if (
        stat.S_ISLNK(metadata.st_mode)
        or not stat.S_ISDIR(metadata.st_mode)
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise DeliveryScopeApprovalError("Approval directory is not private")


def _assert_no_symlink_components(path: Path, *, root: Path) -> None:
    candidate = path if path.is_absolute() else root / path
    try:
        relative = candidate.relative_to(root)
    except ValueError as error:
        raise DeliveryScopeApprovalError("Approval path escapes run root") from error
    current = root
    for part in relative.parts:
        current = current / part
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            continue
        except OSError as error:
            raise DeliveryScopeApprovalError("Cannot inspect approval path") from error
        if stat.S_ISLNK(metadata.st_mode):
            raise DeliveryScopeApprovalError("Approval path contains a symlink")


def _write_immutable(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    if path.exists() or path.is_symlink():
        existing, existing_content = _read_canonical_private_json(path)
        del existing
        if existing_content != content:
            raise DeliveryScopeApprovalError("Existing immutable approval Artifact differs")
        return
    _write_private(path, content)


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content, cleanup_on_error=True)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
