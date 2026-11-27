"""Recoverable, read-only Provider routing for ResearchPlan replanning."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionInFlightUnknownError,
    OpenAIDecompositionOrchestrationError,
    _FileLock,
    _ResumableStageClient,
)
from pca_research_agent.planning.models import ReplanTrigger
from pca_research_agent.planning.replan_prompts import (
    replan_recommendation_provider_input_payload,
    replan_recommendation_request_payload,
)
from pca_research_agent.planning.replanner import (
    ReplanRequest,
    ResearchPlanReplanError,
    ResearchPlanReplanner,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.providers import (
    OpenAIProviderCallError,
    OpenAIProviderConfig,
    OpenAIProviderConfigurationError,
    OpenAIReplanRecommendationClient,
    ProviderCallStore,
    ProviderCallStoreError,
)

_SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_ATTEMPT_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_OPERATION = "replan_recommendation"
_MARKER_DIRECTORY = "replan_recommendations"
_ACTIONS = frozenset(
    {
        "RETRY_CURRENT_PLAN",
        "REQUEST_RESEARCHER_INPUT",
        "AUTHOR_NEW_PLAN_CANDIDATE",
        "STOP_OR_CANCEL_TASK",
    }
)
_NEXT_STAGES = {
    "RETRY_CURRENT_PLAN": "RESEARCHER_RETRY_DECISION_REQUIRED",
    "REQUEST_RESEARCHER_INPUT": "RESEARCHER_INPUT_REQUIRED",
    "AUTHOR_NEW_PLAN_CANDIDATE": "REPLAN_CANDIDATE_AUTHORING_NOT_IMPLEMENTED",
    "STOP_OR_CANCEL_TASK": "RESEARCHER_STOP_DECISION_REQUIRED",
}

ClientFactory = Callable[..., Any]


class OpenAIReplanRecommendationError(RuntimeError):
    """Raised when recommendation identity or persisted state is untrusted."""


class ReplanRecommendationNotReadyError(OpenAIReplanRecommendationError):
    """Raised before a Provider call when no safe snapshot can be formed."""


def replan_denied_authority() -> dict[str, bool]:
    """Return the uniform authority envelope for every recommendation outcome."""

    return {
        "can_author_plan": False,
        "can_create_successor": False,
        "can_approve_capability_substitution": False,
        "can_change_delivery_scope": False,
        "can_execute": False,
        "can_complete_task": False,
    }


class ReplanRecommendationSnapshotBuilder:
    """Freeze the exact plan/event state needed for one routing recommendation."""

    def __init__(self, runs_root: Path) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._plans = ResearchPlanStore(self._runs_root)
        self._execution = PlanExecutionStore(self._runs_root)

    def build(
        self,
        *,
        task_id: str,
        source_plan_id: str,
        trigger: ReplanTrigger,
        reason: str,
        source_work_node_id: str | None,
    ) -> dict[str, Any]:
        normalized_reason = _required_text(reason, "reason")
        request = ReplanRequest(
            task_id=task_id,
            source_plan_id=source_plan_id,
            trigger=trigger,
            reason=normalized_reason,
            requested_by="replan-recommendation-request",
            source_work_node_id=source_work_node_id,
        )
        try:
            with self._execution.read_locked_history(
                task_id=task_id,
                plan_id=source_plan_id,
            ) as (plan, state, events):
                if self._plans.is_superseded(
                    task_id=task_id,
                    plan_id=source_plan_id,
                ):
                    raise ReplanRecommendationNotReadyError(
                        "Source plan is already superseded"
                    )
                if any(
                    node.status is WorkNodeRuntimeStatus.RUNNING
                    for node in state.nodes
                ):
                    raise ReplanRecommendationNotReadyError(
                        "Cannot recommend replanning while a WorkNode is RUNNING"
                    )
                try:
                    ResearchPlanReplanner.validate_trigger(request, plan, state)
                except ResearchPlanReplanError as error:
                    raise ReplanRecommendationNotReadyError(str(error)) from error

                trigger_runtime = (
                    state.node(source_work_node_id)
                    if source_work_node_id is not None
                    else None
                )
                trigger_events = [
                    event
                    for event in events
                    if event.work_node_id == source_work_node_id
                ]
                trigger_event = (
                    _event_summary(trigger_events[-1])
                    if trigger_events
                    else None
                )
                allowed_actions = [
                    "REQUEST_RESEARCHER_INPUT",
                    "AUTHOR_NEW_PLAN_CANDIDATE",
                    "STOP_OR_CANCEL_TASK",
                ]
                if (
                    trigger_runtime is not None
                    and trigger_runtime.status
                    is WorkNodeRuntimeStatus.FAILED_RETRYABLE
                    and trigger_runtime.can_execute
                ):
                    allowed_actions.insert(0, "RETRY_CURRENT_PLAN")

                source_plan_path = (
                    self._runs_root
                    / task_id
                    / "plans"
                    / source_plan_id
                    / "research_plan_graph.json"
                )
                source_plan_content = _read_verified_plan_content(
                    source_plan_path,
                    runs_root=self._runs_root,
                    expected_plan=plan.to_dict(),
                )
                evidence_refs = [source_plan_id]
                if source_work_node_id is not None:
                    evidence_refs.append(source_work_node_id)
                if state.last_event_id is not None:
                    evidence_refs.append(state.last_event_id)
                base = {
                    "schema_version": "1.0.0",
                    "task_id": task_id,
                    "source_plan_id": source_plan_id,
                    "source_plan_version": plan.plan_version,
                    "source_plan_sha256": hashlib.sha256(
                        source_plan_content
                    ).hexdigest(),
                    "source_last_event_id": state.last_event_id,
                    "source_work_node_id": source_work_node_id,
                    "trigger": trigger.value,
                    "reason": normalized_reason,
                    "plan_summary": {
                        "schema_version": plan.schema_version,
                        "plan_series_id": plan.plan_series_id,
                        "parent_plan_id": plan.parent_plan_id,
                        "status": plan.status.value,
                        "next_stage": plan.next_stage,
                        "can_execute": plan.can_execute,
                        "coverage_budget": {
                            "question_node_count": (
                                plan.coverage_budget.question_node_count
                            ),
                            "covered_question_node_count": (
                                plan.coverage_budget.covered_question_node_count
                            ),
                            "requested_capability_class_count": (
                                plan.coverage_budget.requested_capability_class_count
                            ),
                            "covered_capability_class_count": (
                                plan.coverage_budget.covered_capability_class_count
                            ),
                        },
                        "nodes": [_plan_node_summary(node) for node in plan.nodes],
                    },
                    "runtime_summary": {
                        "status": state.status.value,
                        "event_count": state.event_count,
                        "last_event_id": state.last_event_id,
                        "nodes": [
                            _runtime_node_summary(node) for node in state.nodes
                        ],
                    },
                    "trigger_event": trigger_event,
                    "allowed_actions": allowed_actions,
                    "allowed_evidence_refs": evidence_refs,
                    "authority_constraints": replan_denied_authority(),
                }
        except ReplanRecommendationNotReadyError:
            raise
        except (OSError, PlanExecutionError, ResearchPlanStoreError) as error:
            raise OpenAIReplanRecommendationError(
                "Cannot verify the source plan and event snapshot"
            ) from error

        snapshot_id = "replan_snapshot_" + hashlib.sha256(
            _canonical_json(base)
        ).hexdigest()[:20]
        return {
            "schema_version": base["schema_version"],
            "replan_snapshot_id": snapshot_id,
            **{key: value for key, value in base.items() if key != "schema_version"},
        }


class OpenAIReplanRecommendationOrchestrator:
    """Run or resume one recommendation without mutating plan state."""

    def __init__(
        self,
        *,
        runs_root: Path,
        client_factory: ClientFactory = OpenAIReplanRecommendationClient,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._client_factory = client_factory

    def run(
        self,
        *,
        task_id: str,
        source_plan_id: str,
        trigger: ReplanTrigger,
        reason: str,
        source_work_node_id: str | None,
        attempt_label: str,
        config: OpenAIProviderConfig,
    ) -> dict[str, Any]:
        _validate_identity(task_id, attempt_label)
        snapshot = ReplanRecommendationSnapshotBuilder(self._runs_root).build(
            task_id=task_id,
            source_plan_id=source_plan_id,
            trigger=trigger,
            reason=reason,
            source_work_node_id=source_work_node_id,
        )
        orchestration_id = _orchestration_id(
            snapshot=snapshot,
            attempt_label=attempt_label,
            config=config,
        )
        call_id = _call_id(orchestration_id)
        with _FileLock(self._lock_path(task_id)):
            return self._run_locked(
                task_id=task_id,
                source_plan_id=source_plan_id,
                attempt_label=attempt_label,
                orchestration_id=orchestration_id,
                call_id=call_id,
                config=config,
                snapshot=snapshot,
            )

    def _run_locked(
        self,
        *,
        task_id: str,
        source_plan_id: str,
        attempt_label: str,
        orchestration_id: str,
        call_id: str,
        config: OpenAIProviderConfig,
        snapshot: Mapping[str, Any],
    ) -> dict[str, Any]:
        client = _ResumableReplanRecommendationClient(
            task_id=task_id,
            call_id=call_id,
            runs_root=self._runs_root,
            config=config,
            factory=self._client_factory,
            delegate=None,
            marker_directory=_MARKER_DIRECTORY,
        )
        base = {
            "schema_version": "1.0.0",
            "task_id": task_id,
            "source_plan_id": source_plan_id,
            "source_plan_version": snapshot["source_plan_version"],
            "source_plan_sha256": snapshot["source_plan_sha256"],
            "source_last_event_id": snapshot["source_last_event_id"],
            "source_work_node_id": snapshot["source_work_node_id"],
            "replan_snapshot_id": snapshot["replan_snapshot_id"],
            "orchestration_id": orchestration_id,
            "attempt_label": attempt_label,
            **replan_denied_authority(),
        }
        try:
            if not ProviderCallStore(self._runs_root).exists(
                task_id=task_id,
                call_id=call_id,
            ):
                self._reject_foreign_inflight_marker(
                    task_id=task_id,
                    call_id=call_id,
                )
            try:
                request = replan_recommendation_request_payload(snapshot)
            except (TypeError, ValueError) as error:
                raise OpenAIReplanRecommendationError(
                    "Replan recommendation input contract is invalid"
                ) from error
            candidate = client.recommend_replan(request)
            recommendation = validate_replan_recommendation_candidate(
                snapshot,
                candidate,
            )
        except OpenAIProviderConfigurationError as error:
            return _failure(
                base,
                client,
                "OPENAI_REPLAN_RECOMMENDATION_CONFIGURATION_ERROR",
                error,
            )
        except OpenAIProviderCallError as error:
            return {
                **_failure_base(base, client),
                "status": "OPENAI_REPLAN_RECOMMENDATION_PROVIDER_CALL_FAILED",
                "call_id": error.call_id,
                "receipt_path": error.receipt_path,
                "error": str(error),
                "instructions": (
                    "This terminal failed receipt will not be called again under "
                    "the same snapshot, model, reasoning, and attempt_label."
                ),
            }
        except OpenAIDecompositionInFlightUnknownError as error:
            return {
                **_failure_base(base, client),
                "status": "OPENAI_REPLAN_RECOMMENDATION_INFLIGHT_UNKNOWN",
                "error": str(error),
                "instructions": (
                    "Do not call this attempt again. Reconcile Provider status, "
                    "then use a new attempt_label only if another paid call is accepted."
                ),
            }
        except (TypeError, ValueError) as error:
            return _failure(
                base,
                client,
                "OPENAI_REPLAN_RECOMMENDATION_CANDIDATE_REJECTED",
                error,
            )
        except (
            OpenAIDecompositionOrchestrationError,
            OpenAIReplanRecommendationError,
            ProviderCallStoreError,
        ) as error:
            return _failure(
                base,
                client,
                "OPENAI_REPLAN_RECOMMENDATION_ARTIFACT_REJECTED",
                error,
            )

        receipt = client.required_receipt()
        action = str(recommendation["action"])
        snapshot_still_current = self._snapshot_still_current(snapshot)
        return {
            **base,
            "status": (
                "OPENAI_REPLAN_RECOMMENDATION_COMPLETED"
                if snapshot_still_current
                else "OPENAI_REPLAN_RECOMMENDATION_STALE"
            ),
            "resumed": client.resumed,
            "provider_call": receipt.to_dict(),
            "recommendation": recommendation,
            "snapshot_still_current": snapshot_still_current,
            "next_stage": (
                _NEXT_STAGES[action]
                if snapshot_still_current
                else "REPLAN_RECOMMENDATION_REFRESH_REQUIRED"
            ),
            "instructions": (
                (
                    "This is a read-only routing recommendation. A separate validated "
                    "candidate, independent review, and researcher decision are required "
                    "before any plan successor or execution change. Reverify the exact "
                    "source_last_event_id immediately before any later authorized action."
                )
                if snapshot_still_current
                else (
                    "The Provider receipt remains auditable, but the source plan or event "
                    "head changed before return. Do not act on this recommendation; form "
                    "a new verified snapshot after reconciling any in-flight attempt."
                )
            ),
        }

    def _lock_path(self, task_id: str) -> Path:
        task_root = self._runs_root / task_id
        if not task_root.is_dir() or task_root.is_symlink():
            raise OpenAIReplanRecommendationError(
                "Replan recommendation task root is absent or unsafe"
            )
        root = task_root / _MARKER_DIRECTORY
        if root.exists() and (root.is_symlink() or not root.is_dir()):
            raise OpenAIReplanRecommendationError(
                "Replan recommendation root is unsafe"
            )
        root.mkdir(exist_ok=True, mode=0o700)
        os.chmod(root, 0o700)
        return root / ".replan_recommendation.lock"

    def _reject_foreign_inflight_marker(
        self,
        *,
        task_id: str,
        call_id: str,
    ) -> None:
        root = self._runs_root / task_id / _MARKER_DIRECTORY
        expected_name = f".{call_id}.inflight.json"
        try:
            foreign = [
                path
                for path in root.iterdir()
                if path.name.startswith(".provider_call_")
                and path.name.endswith(".inflight.json")
                and path.name != expected_name
            ]
        except OSError as error:
            raise OpenAIReplanRecommendationError(
                "Cannot inspect replan recommendation in-flight state"
            ) from error
        if foreign:
            raise OpenAIDecompositionInFlightUnknownError(
                "Another replan snapshot has an unresolved in-flight Provider call"
            )

    def _snapshot_still_current(self, snapshot: Mapping[str, Any]) -> bool:
        try:
            current = ReplanRecommendationSnapshotBuilder(self._runs_root).build(
                task_id=str(snapshot["task_id"]),
                source_plan_id=str(snapshot["source_plan_id"]),
                trigger=ReplanTrigger(str(snapshot["trigger"])),
                reason=str(snapshot["reason"]),
                source_work_node_id=(
                    str(snapshot["source_work_node_id"])
                    if snapshot["source_work_node_id"] is not None
                    else None
                ),
            )
        except (OpenAIReplanRecommendationError, ValueError):
            return False
        return current["replan_snapshot_id"] == snapshot["replan_snapshot_id"]


class _ResumableReplanRecommendationClient(_ResumableStageClient):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(operation=_OPERATION, **kwargs)

    def recommend_replan(
        self,
        payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        snapshot = payload.get("replan_snapshot")
        if not isinstance(snapshot, Mapping):
            raise OpenAIReplanRecommendationError(
                "Replan recommendation orchestration input is invalid"
            )
        try:
            expected = replan_recommendation_provider_input_payload(snapshot)
        except (TypeError, ValueError) as error:
            raise OpenAIReplanRecommendationError(
                "Replan recommendation Provider input is invalid"
            ) from error
        return self._resume_or_call(
            expected_input=expected,
            invoke=lambda client: client.recommend_replan(payload),
        )


def validate_replan_recommendation_candidate(
    snapshot: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Revalidate one Provider outcome against its exact source snapshot."""

    required = {
        "replan_snapshot_id",
        "source_plan_id",
        "source_last_event_id",
        "source_work_node_id",
        "trigger",
        "action",
        "rationale",
        "evidence_refs",
        "unresolved_requirements",
    }
    if set(candidate) != required:
        raise ValueError("Replan recommendation candidate fields are invalid")
    for field in (
        "replan_snapshot_id",
        "source_plan_id",
        "source_last_event_id",
        "source_work_node_id",
        "trigger",
    ):
        if candidate.get(field) != snapshot.get(field):
            raise ValueError(f"Replan recommendation changed source identity: {field}")
    action = candidate.get("action")
    if action not in _ACTIONS or action not in snapshot["allowed_actions"]:
        raise ValueError("Replan recommendation selected a disallowed action")
    rationale = candidate.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Replan recommendation rationale is required")
    evidence = candidate.get("evidence_refs")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("Replan recommendation evidence_refs are required")
    allowed_evidence = set(snapshot["allowed_evidence_refs"])
    if (
        len(evidence) != len(set(evidence))
        or any(not isinstance(item, str) or item not in allowed_evidence for item in evidence)
        or snapshot["source_plan_id"] not in evidence
        or (
            snapshot["source_work_node_id"] is not None
            and snapshot["source_work_node_id"] not in evidence
        )
        or (
            snapshot["source_last_event_id"] is not None
            and snapshot["source_last_event_id"] not in evidence
        )
    ):
        raise ValueError("Replan recommendation evidence_refs are incomplete or invalid")
    unresolved = candidate.get("unresolved_requirements")
    if not isinstance(unresolved, list) or any(
        not isinstance(item, str) or not item.strip() for item in unresolved
    ):
        raise ValueError("Replan unresolved_requirements are invalid")
    return {
        **dict(candidate),
        "rationale": rationale.strip(),
        "unresolved_requirements": [item.strip() for item in unresolved],
    }


def _failure(
    base: Mapping[str, Any],
    client: _ResumableReplanRecommendationClient,
    status: str,
    error: Exception,
) -> dict[str, Any]:
    return {
        **_failure_base(base, client),
        "status": status,
        "error": str(error),
        "instructions": (
            "No plan mutation is allowed. Repair the recommendation input, output, "
            "or persisted Provider Artifact before continuing."
        ),
    }


def _failure_base(
    base: Mapping[str, Any],
    client: _ResumableReplanRecommendationClient,
) -> dict[str, Any]:
    return {
        **dict(base),
        "resumed": client.resumed,
        "provider_call": (
            client.last_receipt.to_dict()
            if client.last_receipt is not None
            else None
        ),
        "recommendation": None,
        "next_stage": "REPLAN_RECOMMENDATION_REPAIR_REQUIRED",
    }


def _plan_node_summary(node: Any) -> dict[str, Any]:
    return {
        "work_node_id": node.work_node_id,
        "question_node_id": node.question_node_id,
        "question": node.question,
        "capability_class": node.capability_class,
        "capability_id": node.capability_id,
        "capability_version": node.capability_version,
        "maturity": node.maturity,
        "dependencies": list(node.dependencies),
        "approval_status": node.approval_status,
        "status": node.status.value,
    }


def _runtime_node_summary(node: Any) -> dict[str, Any]:
    return {
        "work_node_id": node.work_node_id,
        "status": node.status.value,
        "attempt_count": node.attempt_count,
        "max_attempts": node.max_attempts,
        "dependencies": list(node.dependencies),
        "completed_dependencies": list(node.completed_dependencies),
        "blocking_dependencies": list(node.blocking_dependencies),
        "last_event_id": node.last_event_id,
        "can_execute": node.can_execute,
    }


def _event_summary(event: Any) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "work_node_id": event.work_node_id,
        "event_type": event.event_type.value,
        "attempt_id": event.attempt_id,
        "attempt_number": event.attempt_number,
        "error_code": event.error_code,
        "error_message": event.error_message,
        "previous_event_id": event.previous_event_id,
        "occurred_at_utc": event.occurred_at_utc,
    }


def _read_verified_plan_content(
    path: Path,
    *,
    runs_root: Path,
    expected_plan: Mapping[str, Any],
) -> bytes:
    try:
        relative = path.absolute().relative_to(runs_root)
    except ValueError as error:
        raise OpenAIReplanRecommendationError(
            "ResearchPlanGraph path escapes the runs root"
        ) from error
    current = runs_root
    try:
        for component in relative.parts:
            current /= component
            if stat.S_ISLNK(current.lstat().st_mode):
                raise OpenAIReplanRecommendationError(
                    "ResearchPlanGraph path contains a symlink"
                )
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags)
    except OpenAIReplanRecommendationError:
        raise
    except OSError as error:
        raise OpenAIReplanRecommendationError(
            "Cannot inspect the persisted ResearchPlanGraph"
        ) from error
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_mode & 0o077
        ):
            raise OpenAIReplanRecommendationError(
                "ResearchPlanGraph must be one private regular file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = -1
            content = handle.read()
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    expected = _canonical_json(expected_plan) + b"\n"
    if content != expected:
        raise OpenAIReplanRecommendationError(
            "ResearchPlanGraph is not the canonical plan loaded for this snapshot"
        )
    return content


def _required_text(value: str, field: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ReplanRecommendationNotReadyError(f"{field} must not be empty")
    if len(normalized) > 2000:
        raise ReplanRecommendationNotReadyError(f"{field} is too long")
    return normalized


def _validate_identity(task_id: str, attempt_label: str) -> None:
    if not _SAFE_TASK_ID.fullmatch(task_id):
        raise OpenAIReplanRecommendationError("Invalid recommendation task_id")
    if not _SAFE_ATTEMPT_LABEL.fullmatch(attempt_label):
        raise OpenAIReplanRecommendationError("Invalid recommendation attempt_label")


def _orchestration_id(
    *,
    snapshot: Mapping[str, Any],
    attempt_label: str,
    config: OpenAIProviderConfig,
) -> str:
    payload = {
        "schema_version": "1.0.0",
        "replan_snapshot_id": snapshot["replan_snapshot_id"],
        "attempt_label": attempt_label,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "max_output_tokens": config.max_output_tokens,
    }
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()[:20]
    return f"replan_recommendation_{digest}"


def _call_id(orchestration_id: str) -> str:
    digest = hashlib.sha256(orchestration_id.encode()).hexdigest()[:24]
    return f"provider_call_{digest}"


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
