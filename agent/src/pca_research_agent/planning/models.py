"""Typed objects for an executable research plan."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class PlanStatus(StrEnum):
    READY = "READY"
    BLOCKED = "BLOCKED"


class WorkNodeStatus(StrEnum):
    READY = "READY"
    BLOCKED = "BLOCKED"


class ReplanTrigger(StrEnum):
    USER_CHANGE = "USER_CHANGE"
    WORK_NODE_FAILURE = "WORK_NODE_FAILURE"
    SCIENTIFIC_REVIEW_REVISION = "SCIENTIFIC_REVIEW_REVISION"
    CAPABILITY_SUBSTITUTION = "CAPABILITY_SUBSTITUTION"
    NEW_EVIDENCE = "NEW_EVIDENCE"


def derive_root_plan_series_id(*, task_id: str, root_plan_id: str) -> str:
    """Derive the stable identity shared by every plan in one root lineage."""
    identity = f"{task_id}|{root_plan_id}".encode()
    return f"series_{hashlib.sha256(identity).hexdigest()[:16]}"


@dataclass(frozen=True, slots=True)
class WorkNode:
    work_node_id: str
    question_node_id: str
    question: str
    capability_class: str
    capability_id: str
    capability_version: str
    maturity: str
    execution_mode: str
    adapter: str | None
    workflow: str | None
    dependencies: tuple[str, ...]
    input_types: tuple[str, ...]
    output_types: tuple[str, ...]
    prerequisites: tuple[str, ...]
    validator_ids: tuple[str, ...]
    guardrail_ids: tuple[str, ...]
    network_required: bool | None
    approval_status: str
    status: WorkNodeStatus
    on_success: str = "RELEASE_DEPENDENTS"
    on_failure: str = "STOP_DEPENDENTS"
    work_node_kind: str = "ANALYSIS_EXECUTION"
    contract_version: str | None = None
    work_unit_binding_id: str | None = None
    work_unit_identity_sha256: str | None = None
    work_node_identity_sha256: str | None = None
    runtime_status: str | None = None
    runtime_action: str | None = None
    analysis_attempt_allowed: bool | None = None
    completion_source_kind: str | None = None
    requires_experimental_approval: bool | None = None
    source_work_unit_binding: dict[str, Any] | None = None
    work_node_candidate_sha256: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> WorkNode:
        return cls(
            work_node_id=str(payload["work_node_id"]),
            question_node_id=str(payload["question_node_id"]),
            question=str(payload["question"]),
            capability_class=str(payload["capability_class"]),
            capability_id=str(payload["capability_id"]),
            capability_version=str(payload["capability_version"]),
            maturity=str(payload["maturity"]),
            execution_mode=str(payload["execution_mode"]),
            adapter=_optional_string(payload.get("adapter")),
            workflow=_optional_string(payload.get("workflow")),
            dependencies=tuple(str(item) for item in payload.get("dependencies", ())),
            input_types=tuple(str(item) for item in payload.get("input_types", ())),
            output_types=tuple(str(item) for item in payload.get("output_types", ())),
            prerequisites=tuple(str(item) for item in payload.get("prerequisites", ())),
            validator_ids=tuple(str(item) for item in payload.get("validator_ids", ())),
            guardrail_ids=tuple(str(item) for item in payload.get("guardrail_ids", ())),
            network_required=payload.get("network_required"),
            approval_status=str(payload["approval_status"]),
            status=WorkNodeStatus(str(payload["status"])),
            on_success=str(payload.get("on_success", "RELEASE_DEPENDENTS")),
            on_failure=str(payload.get("on_failure", "STOP_DEPENDENTS")),
            work_node_kind=str(payload.get("work_node_kind", "ANALYSIS_EXECUTION")),
            contract_version=_optional_string(payload.get("contract_version")),
            work_unit_binding_id=_optional_string(payload.get("work_unit_binding_id")),
            work_unit_identity_sha256=_optional_string(payload.get("work_unit_identity_sha256")),
            work_node_identity_sha256=_optional_string(payload.get("work_node_identity_sha256")),
            runtime_status=_optional_string(payload.get("runtime_status")),
            runtime_action=_optional_string(payload.get("runtime_action")),
            analysis_attempt_allowed=payload.get("analysis_attempt_allowed"),
            completion_source_kind=_optional_string(payload.get("completion_source_kind")),
            requires_experimental_approval=payload.get("requires_experimental_approval"),
            source_work_unit_binding=_optional_object(payload.get("source_work_unit_binding")),
            work_node_candidate_sha256=_optional_string(payload.get("work_node_candidate_sha256")),
        )


@dataclass(frozen=True, slots=True)
class PlanEdge:
    source: str
    target: str
    relation: str = "DEPENDS_ON"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PlanEdge:
        return cls(
            source=str(payload["source"]),
            target=str(payload["target"]),
            relation=str(payload.get("relation", "DEPENDS_ON")),
        )


@dataclass(frozen=True, slots=True)
class CoverageBudget:
    question_node_count: int
    covered_question_node_count: int
    requested_capability_class_count: int
    covered_capability_class_count: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CoverageBudget:
        return cls(
            question_node_count=int(payload["question_node_count"]),
            covered_question_node_count=int(payload["covered_question_node_count"]),
            requested_capability_class_count=int(payload["requested_capability_class_count"]),
            covered_capability_class_count=int(payload["covered_capability_class_count"]),
        )


@dataclass(frozen=True, slots=True)
class PlanChangeSummary:
    added_work_node_ids: tuple[str, ...]
    removed_work_node_ids: tuple[str, ...]
    modified_work_node_ids: tuple[str, ...]
    retained_work_node_ids: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PlanChangeSummary:
        return cls(
            added_work_node_ids=tuple(str(item) for item in payload["added_work_node_ids"]),
            removed_work_node_ids=tuple(str(item) for item in payload["removed_work_node_ids"]),
            modified_work_node_ids=tuple(str(item) for item in payload["modified_work_node_ids"]),
            retained_work_node_ids=tuple(str(item) for item in payload["retained_work_node_ids"]),
        )


@dataclass(frozen=True, slots=True)
class InheritedCompletionRecord:
    schema_version: str
    work_node_id: str
    ancestor_plan_id: str
    ancestor_plan_version: int
    ancestor_completion_event_id: str
    ancestor_work_node_sha256: str
    current_work_node_sha256: str
    work_node_completion_artifact: dict[str, Any]
    source_scope_binding: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return _json_value(asdict(self))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> InheritedCompletionRecord:
        completion = payload.get("work_node_completion_artifact")
        binding = payload.get("source_scope_binding")
        if not isinstance(completion, Mapping) or not isinstance(binding, Mapping):
            raise TypeError("Inherited completion references must be objects")
        return cls(
            schema_version=str(payload["schema_version"]),
            work_node_id=str(payload["work_node_id"]),
            ancestor_plan_id=str(payload["ancestor_plan_id"]),
            ancestor_plan_version=int(payload["ancestor_plan_version"]),
            ancestor_completion_event_id=str(payload["ancestor_completion_event_id"]),
            ancestor_work_node_sha256=str(payload["ancestor_work_node_sha256"]),
            current_work_node_sha256=str(payload["current_work_node_sha256"]),
            work_node_completion_artifact=dict(completion),
            source_scope_binding=dict(binding),
        )


@dataclass(frozen=True, slots=True)
class ResearchPlanGraph:
    schema_version: str
    task_id: str
    plan_id: str
    plan_version: int
    graph_id: str
    review_id: str
    retrieval_id: str
    registry_version: str
    status: PlanStatus
    next_stage: str
    nodes: tuple[WorkNode, ...]
    edges: tuple[PlanEdge, ...]
    global_stop_conditions: tuple[str, ...]
    coverage_budget: CoverageBudget
    warnings: tuple[str, ...]
    can_execute: bool
    plan_series_id: str | None = None
    parent_plan_id: str | None = None
    parent_plan_version: int | None = None
    replan_trigger: ReplanTrigger | None = None
    replan_reason: str | None = None
    replanned_by: str | None = None
    source_work_node_id: str | None = None
    source_last_event_id: str | None = None
    change_summary: PlanChangeSummary | None = None
    delivery_scope_contract_id: str | None = None
    delivery_scope_version: int | None = None
    delivery_scope_contract_artifact: dict[str, Any] | None = None
    delivery_scope_approval_id: str | None = None
    delivery_scope_approval_artifact: dict[str, Any] | None = None
    inherited_completion_records: tuple[InheritedCompletionRecord, ...] = ()
    replan_authorization: dict[str, Any] | None = None
    evidence_plan_authorization: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        if self.replan_trigger is not None:
            payload["replan_trigger"] = self.replan_trigger.value
        for node, serialized in zip(self.nodes, payload["nodes"], strict=True):
            serialized["status"] = node.status.value
            if self.schema_version not in {"5.0.0", "6.0.0", "6.1.0"}:
                _strip_v5_work_node_fields(serialized)
        if self.schema_version == "1.0.0":
            for key in (
                "plan_series_id",
                "parent_plan_id",
                "parent_plan_version",
                "replan_trigger",
                "replan_reason",
                "replanned_by",
                "source_work_node_id",
                "source_last_event_id",
                "change_summary",
                "delivery_scope_contract_id",
                "delivery_scope_version",
                "delivery_scope_contract_artifact",
                "delivery_scope_approval_id",
                "delivery_scope_approval_artifact",
                "inherited_completion_records",
                "replan_authorization",
                "evidence_plan_authorization",
            ):
                payload.pop(key)
        elif self.schema_version == "2.0.0":
            for key in (
                "delivery_scope_contract_id",
                "delivery_scope_version",
                "delivery_scope_contract_artifact",
                "delivery_scope_approval_id",
                "delivery_scope_approval_artifact",
                "inherited_completion_records",
                "replan_authorization",
                "evidence_plan_authorization",
            ):
                payload.pop(key)
        elif self.schema_version == "3.0.0":
            payload.pop("replan_authorization")
            payload.pop("evidence_plan_authorization")
        elif self.schema_version == "4.0.0":
            for key in (
                "delivery_scope_contract_id",
                "delivery_scope_version",
                "delivery_scope_contract_artifact",
                "delivery_scope_approval_id",
                "delivery_scope_approval_artifact",
                "inherited_completion_records",
                "evidence_plan_authorization",
            ):
                payload.pop(key)
        elif self.schema_version in {"5.0.0", "6.0.0", "6.1.0"}:
            for key in (
                "parent_plan_id",
                "parent_plan_version",
                "replan_trigger",
                "replan_reason",
                "replanned_by",
                "source_work_node_id",
                "source_last_event_id",
                "change_summary",
                "delivery_scope_contract_id",
                "delivery_scope_version",
                "delivery_scope_contract_artifact",
                "delivery_scope_approval_id",
                "delivery_scope_approval_artifact",
                "inherited_completion_records",
                "replan_authorization",
            ):
                payload.pop(key)
        return _json_value(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ResearchPlanGraph:
        return cls(
            schema_version=str(payload["schema_version"]),
            task_id=str(payload["task_id"]),
            plan_id=str(payload["plan_id"]),
            plan_version=int(payload["plan_version"]),
            graph_id=str(payload["graph_id"]),
            review_id=str(payload["review_id"]),
            retrieval_id=str(payload["retrieval_id"]),
            registry_version=str(payload["registry_version"]),
            status=PlanStatus(str(payload["status"])),
            next_stage=str(payload["next_stage"]),
            nodes=tuple(WorkNode.from_dict(dict(item)) for item in payload["nodes"]),
            edges=tuple(PlanEdge.from_dict(dict(item)) for item in payload["edges"]),
            global_stop_conditions=tuple(str(item) for item in payload["global_stop_conditions"]),
            coverage_budget=CoverageBudget.from_dict(dict(payload["coverage_budget"])),
            warnings=tuple(str(item) for item in payload["warnings"]),
            can_execute=bool(payload["can_execute"]),
            plan_series_id=_optional_string(payload.get("plan_series_id")),
            parent_plan_id=_optional_string(payload.get("parent_plan_id")),
            parent_plan_version=(
                int(payload["parent_plan_version"])
                if payload.get("parent_plan_version") is not None
                else None
            ),
            replan_trigger=(
                ReplanTrigger(str(payload["replan_trigger"]))
                if payload.get("replan_trigger") is not None
                else None
            ),
            replan_reason=_optional_string(payload.get("replan_reason")),
            replanned_by=_optional_string(payload.get("replanned_by")),
            source_work_node_id=_optional_string(payload.get("source_work_node_id")),
            source_last_event_id=_optional_string(payload.get("source_last_event_id")),
            change_summary=(
                PlanChangeSummary.from_dict(dict(payload["change_summary"]))
                if payload.get("change_summary") is not None
                else None
            ),
            delivery_scope_contract_id=_optional_string(payload.get("delivery_scope_contract_id")),
            delivery_scope_version=(
                int(payload["delivery_scope_version"])
                if payload.get("delivery_scope_version") is not None
                else None
            ),
            delivery_scope_contract_artifact=_optional_object(
                payload.get("delivery_scope_contract_artifact")
            ),
            delivery_scope_approval_id=_optional_string(payload.get("delivery_scope_approval_id")),
            delivery_scope_approval_artifact=_optional_object(
                payload.get("delivery_scope_approval_artifact")
            ),
            inherited_completion_records=_inherited_completion_records(
                payload.get("inherited_completion_records", ())
            ),
            replan_authorization=_optional_object(payload.get("replan_authorization")),
            evidence_plan_authorization=_optional_object(
                payload.get("evidence_plan_authorization")
            ),
        )


def work_node_sha256(
    node: WorkNode,
    *,
    plan_schema_version: str | None = None,
) -> str:
    payload = asdict(node)
    payload["status"] = node.status.value
    if (
        plan_schema_version not in {"5.0.0", "6.0.0", "6.1.0"}
        if plan_schema_version is not None
        else node.work_node_kind == "ANALYSIS_EXECUTION"
    ):
        _strip_v5_work_node_fields(payload)
    content = json.dumps(
        _json_value(payload),
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def derive_evidence_plan_v5_id(plan: ResearchPlanGraph) -> str:
    """Derive a root v5 Plan ID without a circular series dependency."""

    if plan.schema_version != "5.0.0":
        raise ValueError("Evidence Plan identity requires schema_version 5.0.0")
    payload = plan.to_dict()
    payload["plan_id"] = ""
    payload["plan_series_id"] = ""
    content = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"plan_{hashlib.sha256(content).hexdigest()[:16]}"


_V5_WORK_NODE_FIELDS = (
    "work_node_kind",
    "contract_version",
    "work_unit_binding_id",
    "work_unit_identity_sha256",
    "work_node_identity_sha256",
    "runtime_status",
    "runtime_action",
    "analysis_attempt_allowed",
    "completion_source_kind",
    "requires_experimental_approval",
    "source_work_unit_binding",
    "work_node_candidate_sha256",
)


def _strip_v5_work_node_fields(payload: dict[str, Any]) -> None:
    for key in _V5_WORK_NODE_FIELDS:
        payload.pop(key, None)


def derive_revision_plan_id(plan: ResearchPlanGraph) -> str:
    """Bind every revision field, including inheritance, into its immutable ID."""

    payload = plan.to_dict()
    payload["plan_id"] = ""
    content = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"plan_{hashlib.sha256(content).hexdigest()[:16]}"


def derive_plan_change_summary(
    source_nodes: tuple[WorkNode, ...],
    candidate_nodes: tuple[WorkNode, ...],
) -> PlanChangeSummary:
    source = {node.work_node_id: node for node in source_nodes}
    candidate = {node.work_node_id: node for node in candidate_nodes}
    shared = set(source) & set(candidate)
    return PlanChangeSummary(
        added_work_node_ids=tuple(sorted(set(candidate) - set(source))),
        removed_work_node_ids=tuple(sorted(set(source) - set(candidate))),
        modified_work_node_ids=tuple(
            sorted(node_id for node_id in shared if source[node_id] != candidate[node_id])
        ),
        retained_work_node_ids=tuple(
            sorted(node_id for node_id in shared if source[node_id] == candidate[node_id])
        ),
    )


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_object(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("Expected an object")
    return dict(value)


def _inherited_completion_records(
    value: Any,
) -> tuple[InheritedCompletionRecord, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("Inherited completion records must be an array")
    if any(not isinstance(item, Mapping) for item in value):
        raise TypeError("Inherited completion records must contain objects")
    return tuple(InheritedCompletionRecord.from_dict(item) for item in value)


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value
