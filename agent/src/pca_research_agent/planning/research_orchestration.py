"""Compose the recoverable decomposition and focused-plan provider chains."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from pca_research_agent.decomposition.orchestration import (
    OpenAIDecompositionOrchestrator,
)
from pca_research_agent.dispatcher.models import DispatchDecision, DispatchRequest
from pca_research_agent.planning.focus_orchestration import (
    OpenAIFocusedPlanOrchestrationError,
    OpenAIFocusedPlanOrchestrator,
)
from pca_research_agent.providers import OpenAIProviderConfig

_SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_ATTEMPT_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_DECOMPOSITION_BUNDLE_ID = re.compile(r"^decomposition_[0-9a-f]{16}$")

OrchestratorFactory = Callable[..., Any]


class OpenAIResearchPlanningOrchestrationError(RuntimeError):
    """Raised when a child orchestration result cannot be trusted."""


class OpenAIResearchPlanningOrchestrator:
    """Run or resume natural input through approved focused-plan review.

    This class deliberately owns no paid-call receipt or in-flight state. The
    decomposition and focused-plan orchestrators retain those responsibilities.
    An explicit approved decomposition bundle lets an intentional focused retry
    skip the first three stages even when its Provider configuration changes.
    """

    def __init__(
        self,
        *,
        runs_root: Path,
        registry_path: Path | None = None,
        decomposition_orchestrator_factory: OrchestratorFactory = (
            OpenAIDecompositionOrchestrator
        ),
        focused_plan_orchestrator_factory: OrchestratorFactory = (
            OpenAIFocusedPlanOrchestrator
        ),
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._registry_path = registry_path
        self._decomposition_orchestrator_factory = (
            decomposition_orchestrator_factory
        )
        self._focused_plan_orchestrator_factory = focused_plan_orchestrator_factory

    def run(
        self,
        *,
        request: DispatchRequest,
        dispatch: DispatchDecision,
        task_id: str,
        decomposition_attempt_label: str,
        focused_plan_attempt_label: str,
        config: OpenAIProviderConfig,
        decomposition_bundle_id: str | None = None,
    ) -> dict[str, Any]:
        """Run or reuse bounded Provider stages; stop before researcher decision."""

        _validate_identity(
            task_id,
            decomposition_attempt_label,
            focused_plan_attempt_label,
            decomposition_bundle_id,
        )
        if decomposition_bundle_id is None:
            decomposition = self._decomposition_orchestrator_factory(
                runs_root=self._runs_root,
                registry_path=self._registry_path,
            ).run(
                request=request,
                dispatch=dispatch,
                task_id=task_id,
                attempt_label=decomposition_attempt_label,
                config=config,
            )
            decomposition = _require_result(decomposition, "decomposition")
            _require_matching_string(decomposition, "task_id", task_id)
            _require_matching_string(
                decomposition,
                "attempt_label",
                decomposition_attempt_label,
            )
            decomposition_source_id = _required_string(
                decomposition,
                "orchestration_id",
            )
            planning_orchestration_id = _planning_orchestration_id(
                request=request,
                dispatch=dispatch,
                task_id=task_id,
                decomposition_attempt_label=decomposition_attempt_label,
                focused_plan_attempt_label=focused_plan_attempt_label,
                config=config,
                decomposition_source_id=decomposition_source_id,
            )
            decomposition_completed = (
                decomposition.get("status") == "OPENAI_DECOMPOSITION_COMPLETED"
            )
            decomposition_summary = _compact_result(
                decomposition,
                include_diagnostics=not decomposition_completed,
            )
            if not decomposition_completed:
                return {
                    **_base_result(
                        planning_orchestration_id=planning_orchestration_id,
                        task_id=task_id,
                        decomposition_attempt_label=decomposition_attempt_label,
                        focused_plan_attempt_label=focused_plan_attempt_label,
                        stopped_after="decomposition",
                    ),
                    "status": "OPENAI_RESEARCH_PLANNING_DECOMPOSITION_STOPPED",
                    "child_status": decomposition.get("status"),
                    "decomposition": decomposition_summary,
                    "can_enter_researcher_decision": False,
                    "can_execute": False,
                    "instructions": (
                        "Resolve or intentionally retry the decomposition stage "
                        "first. No focused-plan Provider stage ran."
                    ),
                }
            try:
                decomposition_bundle = _required_mapping(
                    decomposition,
                    "decomposition_bundle",
                )
                decomposition_bundle_id = _required_string(
                    decomposition_bundle,
                    "decomposition_bundle_id",
                )
            except OpenAIResearchPlanningOrchestrationError as error:
                return _decomposition_artifact_stop(
                    planning_orchestration_id=planning_orchestration_id,
                    task_id=task_id,
                    decomposition_attempt_label=decomposition_attempt_label,
                    focused_plan_attempt_label=focused_plan_attempt_label,
                    decomposition_summary=decomposition_summary,
                    error=error,
                )
        else:
            decomposition_bundle_id = decomposition_bundle_id.strip()
            decomposition_summary = {
                "status": "OPENAI_DECOMPOSITION_BUNDLE_REUSED",
                "decomposition_bundle_id": decomposition_bundle_id,
                "source": "provided_verified_bundle",
                "provider_calls": {},
            }
            planning_orchestration_id = _planning_orchestration_id(
                request=request,
                dispatch=dispatch,
                task_id=task_id,
                decomposition_attempt_label=decomposition_attempt_label,
                focused_plan_attempt_label=focused_plan_attempt_label,
                config=config,
                decomposition_source_id=decomposition_bundle_id,
            )

        try:
            focused = self._focused_plan_orchestrator_factory(
                runs_root=self._runs_root,
            ).run(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
                attempt_label=focused_plan_attempt_label,
                config=config,
            )
            focused = _require_result(focused, "focused-plan")
            _require_matching_string(focused, "task_id", task_id)
            _require_matching_string(
                focused,
                "decomposition_bundle_id",
                decomposition_bundle_id,
            )
            if "attempt_label" in focused:
                _require_matching_string(
                    focused,
                    "attempt_label",
                    focused_plan_attempt_label,
                )
            elif focused.get("status") not in {
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_NOT_READY",
                "OPENAI_FOCUSED_PLAN_ORCHESTRATION_BLOCKED_BY_EXECUTION_CONSTRAINTS",
            }:
                raise OpenAIResearchPlanningOrchestrationError(
                    "focused-plan orchestration result has no attempt_label"
                )
        except (
            OpenAIFocusedPlanOrchestrationError,
            OpenAIResearchPlanningOrchestrationError,
        ) as error:
            return _focused_artifact_stop(
                planning_orchestration_id=planning_orchestration_id,
                task_id=task_id,
                decomposition_attempt_label=decomposition_attempt_label,
                focused_plan_attempt_label=focused_plan_attempt_label,
                decomposition_bundle_id=decomposition_bundle_id,
                decomposition_summary=decomposition_summary,
                error=error,
            )
        focused_completed = (
            focused.get("status")
            == "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED"
        )
        focused_summary = _compact_result(
            focused,
            include_diagnostics=not focused_completed,
        )
        if not focused_completed:
            return {
                **_base_result(
                    planning_orchestration_id=planning_orchestration_id,
                    task_id=task_id,
                    decomposition_attempt_label=decomposition_attempt_label,
                    focused_plan_attempt_label=focused_plan_attempt_label,
                    stopped_after="focused_plan",
                ),
                "status": "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
                "child_status": focused.get("status"),
                "decomposition_bundle_id": decomposition_bundle_id,
                "decomposition": decomposition_summary,
                "focused_plan": focused_summary,
                "can_enter_researcher_decision": False,
                "can_execute": False,
                "instructions": (
                    "Keep the exact decomposition_bundle_id unchanged. Resolve or "
                    "intentionally retry only the focused-plan attempt; no researcher "
                    "decision or execution is authorized."
                ),
            }

        try:
            candidate_id = _required_string(focused, "focused_plan_candidate_id")
            review_receipt_id = _required_string(
                focused,
                "focused_plan_review_receipt_id",
            )
            decision_contract = _required_mapping(
                focused,
                "researcher_decision_contract",
            )
        except OpenAIResearchPlanningOrchestrationError as error:
            return _focused_artifact_stop(
                planning_orchestration_id=planning_orchestration_id,
                task_id=task_id,
                decomposition_attempt_label=decomposition_attempt_label,
                focused_plan_attempt_label=focused_plan_attempt_label,
                decomposition_bundle_id=decomposition_bundle_id,
                decomposition_summary=decomposition_summary,
                focused_summary=focused_summary,
                error=error,
            )
        return {
            **_base_result(
                planning_orchestration_id=planning_orchestration_id,
                task_id=task_id,
                decomposition_attempt_label=decomposition_attempt_label,
                focused_plan_attempt_label=focused_plan_attempt_label,
                stopped_after="approved_focused_review",
            ),
            "status": "OPENAI_RESEARCH_PLANNING_COMPLETED",
            "decomposition_bundle_id": decomposition_bundle_id,
            "focused_plan_candidate_id": candidate_id,
            "focused_plan_review_receipt_id": review_receipt_id,
            "decomposition": decomposition_summary,
            "focused_plan": focused_summary,
            "researcher_decision_contract": dict(decision_contract),
            "can_enter_researcher_decision": True,
            "can_execute": False,
            "next_stage": "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED",
            "instructions": (
                "Five Provider stages are verified and persisted. An independent "
                "researcher must inspect all omissions and explicitly approve any "
                "EXPERIMENTAL Capability before a plan can be compiled or executed."
            ),
        }


def _base_result(
    *,
    planning_orchestration_id: str,
    task_id: str,
    decomposition_attempt_label: str,
    focused_plan_attempt_label: str,
    stopped_after: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "planning_orchestration_id": planning_orchestration_id,
        "task_id": task_id,
        "decomposition_attempt_label": decomposition_attempt_label,
        "focused_plan_attempt_label": focused_plan_attempt_label,
        "stopped_after": stopped_after,
    }


def _compact_result(
    result: Mapping[str, Any],
    *,
    include_diagnostics: bool = False,
) -> dict[str, Any]:
    summary = {
        key: result[key]
        for key in (
            "status",
            "orchestration_id",
            "attempt_label",
            "stopped_after",
            "resumed_stages",
            "call_id",
            "receipt_path",
            "error",
            "instructions",
            "disposition",
            "execution_constraints",
            "dataset_audit_verification_status",
            "source_retrieval_id",
            "decomposition_bundle_id",
            "focused_plan_candidate_id",
            "focused_plan_review_receipt_id",
            "candidate_artifact",
            "candidate_index_artifact",
            "review_receipt_artifact",
            "review_index_artifact",
            "researcher_decision_contract",
        )
        if key in result
    }
    bundle = result.get("decomposition_bundle")
    if isinstance(bundle, Mapping):
        summary["decomposition_bundle"] = dict(bundle)
    if include_diagnostics:
        for key in (
            "research_intent",
            "research_question_graph",
            "scientific_review",
            "capability_retrieval",
        ):
            value = result.get(key)
            if isinstance(value, Mapping):
                summary[key] = dict(value)
    provider_calls = result.get("provider_calls")
    if isinstance(provider_calls, Mapping):
        summary["provider_calls"] = {
            str(stage): _compact_provider_receipt(receipt)
            for stage, receipt in provider_calls.items()
            if isinstance(receipt, Mapping)
        }
    return summary


def _compact_provider_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: receipt[key]
        for key in (
            "call_id",
            "operation",
            "status",
            "model_requested",
            "model_returned",
            "reasoning_effort",
            "prompt_version",
            "response_id",
            "request_id",
            "usage",
            "request_artifact",
            "outcome_artifact",
            "error",
            "started_at_utc",
            "completed_at_utc",
            "duration_ms",
        )
        if key in receipt
    }


def _require_result(value: object, stage: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise OpenAIResearchPlanningOrchestrationError(
            f"{stage} orchestration returned a non-object result"
        )
    status = value.get("status")
    if not isinstance(status, str) or not status.strip():
        raise OpenAIResearchPlanningOrchestrationError(
            f"{stage} orchestration result has no status"
        )
    return value


def _required_mapping(payload: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    value = payload.get(field)
    if not isinstance(value, Mapping):
        raise OpenAIResearchPlanningOrchestrationError(
            f"Research planning result field must be an object: {field}"
        )
    return value


def _required_string(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise OpenAIResearchPlanningOrchestrationError(
            f"Research planning result field is required: {field}"
        )
    return value.strip()


def _require_matching_string(
    payload: Mapping[str, Any],
    field: str,
    expected: str,
) -> None:
    if _required_string(payload, field) != expected:
        raise OpenAIResearchPlanningOrchestrationError(
            f"Research planning child identity mismatch: {field}"
        )


def _validate_identity(
    task_id: str,
    decomposition_attempt_label: str,
    focused_plan_attempt_label: str,
    decomposition_bundle_id: str | None,
) -> None:
    if not _SAFE_TASK_ID.fullmatch(task_id):
        raise OpenAIResearchPlanningOrchestrationError(
            "Invalid research planning task_id"
        )
    if not _SAFE_ATTEMPT_LABEL.fullmatch(decomposition_attempt_label):
        raise OpenAIResearchPlanningOrchestrationError(
            "Invalid decomposition attempt label"
        )
    if not _SAFE_ATTEMPT_LABEL.fullmatch(focused_plan_attempt_label):
        raise OpenAIResearchPlanningOrchestrationError(
            "Invalid focused-plan attempt label"
        )
    if (
        decomposition_bundle_id is not None
        and not _SAFE_DECOMPOSITION_BUNDLE_ID.fullmatch(
            decomposition_bundle_id.strip()
        )
    ):
        raise OpenAIResearchPlanningOrchestrationError(
            "Invalid decomposition_bundle_id"
        )


def _planning_orchestration_id(
    *,
    request: DispatchRequest,
    dispatch: DispatchDecision,
    task_id: str,
    decomposition_attempt_label: str,
    focused_plan_attempt_label: str,
    config: OpenAIProviderConfig,
    decomposition_source_id: str,
) -> str:
    payload = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "request": {
            "raw_text": request.raw_text,
            "input_mode": request.input_mode.value,
            "context": request.context.value,
        },
        "dispatch": dispatch.to_dict(),
        "decomposition_attempt_label": decomposition_attempt_label,
        "focused_plan_attempt_label": focused_plan_attempt_label,
        "decomposition_source_id": decomposition_source_id,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "max_output_tokens": config.max_output_tokens,
    }
    digest = hashlib.sha256(_canonical_json(payload)).hexdigest()[:20]
    return f"research_planning_orchestration_{digest}"


def _decomposition_artifact_stop(
    *,
    planning_orchestration_id: str,
    task_id: str,
    decomposition_attempt_label: str,
    focused_plan_attempt_label: str,
    decomposition_summary: Mapping[str, Any],
    error: Exception,
) -> dict[str, Any]:
    return {
        **_base_result(
            planning_orchestration_id=planning_orchestration_id,
            task_id=task_id,
            decomposition_attempt_label=decomposition_attempt_label,
            focused_plan_attempt_label=focused_plan_attempt_label,
            stopped_after="decomposition",
        ),
        "status": "OPENAI_RESEARCH_PLANNING_DECOMPOSITION_STOPPED",
        "child_status": "OPENAI_DECOMPOSITION_ARTIFACT_REJECTED",
        "decomposition": dict(decomposition_summary),
        "error": str(error),
        "can_enter_researcher_decision": False,
        "can_execute": False,
        "instructions": (
            "The completed decomposition result could not be verified. No "
            "focused-plan Provider stage ran."
        ),
    }


def _focused_artifact_stop(
    *,
    planning_orchestration_id: str,
    task_id: str,
    decomposition_attempt_label: str,
    focused_plan_attempt_label: str,
    decomposition_bundle_id: str,
    decomposition_summary: Mapping[str, Any],
    error: Exception,
    focused_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        **_base_result(
            planning_orchestration_id=planning_orchestration_id,
            task_id=task_id,
            decomposition_attempt_label=decomposition_attempt_label,
            focused_plan_attempt_label=focused_plan_attempt_label,
            stopped_after="focused_plan",
        ),
        "status": "OPENAI_RESEARCH_PLANNING_FOCUSED_PLAN_STOPPED",
        "child_status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_ARTIFACT_REJECTED",
        "decomposition_bundle_id": decomposition_bundle_id,
        "decomposition": dict(decomposition_summary),
        "error": str(error),
        "can_enter_researcher_decision": False,
        "can_execute": False,
        "instructions": (
            "The approved decomposition remains available. Repair the focused-plan "
            "artifact or identity error before retrying; no researcher decision or "
            "execution is authorized."
        ),
    }
    if focused_summary is not None:
        result["focused_plan"] = dict(focused_summary)
    return result


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
