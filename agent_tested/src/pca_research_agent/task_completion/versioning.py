"""Compile immutable successor versions of approved delivery-scope contracts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalError,
    DeliveryScopeApprovalStore,
    derive_delivery_scope_approval_id,
    derive_delivery_scope_approval_workflow_id,
)
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
    DeliveryScopeContractError,
    _contract_id,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractBundle,
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)

_MISSING = object()
_SOURCE_IDENTITY_FIELDS = (
    "task_id",
    "decomposition_bundle_id",
    "decomposition_bundle_artifact",
    "intent_id",
    "graph_id",
    "review_id",
    "root_plan_id",
    "root_plan_artifact",
    "plan_series_id",
    "focused_plan_compilation_id",
    "focused_plan_compilation_artifact",
    "execution_graph_id",
    "execution_review_id",
)


class DeliveryScopeContractVersionError(RuntimeError):
    """Raised when an immutable delivery-scope successor is unsafe."""


class DeliveryScopeContractVersionCompiler:
    """Compile one N+1 proposal from an approved parent contract."""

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
        self._contracts = DeliveryScopeContractStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._approvals = DeliveryScopeApprovalStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._initial = DeliveryScopeContractCompiler(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
            now=self._now,
        )
        self._schema_root = resource_root() / "schemas"

    def compile_change(
        self,
        *,
        task_id: str,
        parent_delivery_scope_contract_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        parent = self._load_parent(task_id, parent_delivery_scope_contract_id)
        parent_manifest, parent_manifest_artifact = self._load_parent_approval(parent)
        try:
            candidate = self._initial.compile_initial(
                task_id=task_id,
                decomposition_bundle_id=str(
                    parent.contract["decomposition_bundle_id"]
                ),
                proposal=proposal,
                focused_plan_compilation_id=parent.contract.get(
                    "focused_plan_compilation_id"
                ),
            )
        except DeliveryScopeContractError as error:
            raise DeliveryScopeContractVersionError(str(error)) from error
        for field in _SOURCE_IDENTITY_FIELDS:
            if candidate.get(field) != parent.contract.get(field):
                raise DeliveryScopeContractVersionError(
                    f"Delivery-scope successor changed immutable source field: {field}"
                )
        version = int(parent.contract["delivery_scope_version"]) + 1
        summary = classify_delivery_scope_change(
            parent_contract=parent.contract,
            candidate_contract=candidate,
            delivery_scope_version=version,
        )
        created_at = _parse_utc(str(candidate["created_at_utc"]))
        if created_at <= _parse_utc(str(parent.contract["created_at_utc"])):
            raise DeliveryScopeContractVersionError(
                "Successor contract must be created after its parent"
            )
        if created_at <= _parse_utc(str(parent_manifest["researcher_decided_at_utc"])):
            raise DeliveryScopeContractVersionError(
                "Successor contract must be created after parent approval"
            )
        contract = {
            **candidate,
            "delivery_scope_contract_id": "",
            "delivery_scope_version": version,
            "parent_delivery_scope_contract_id": parent.delivery_scope_contract_id,
            "parent_delivery_scope_contract_artifact": parent.contract_artifact,
            "parent_delivery_scope_approval_id": parent_manifest["approval_id"],
            "parent_delivery_scope_approval_artifact": parent_manifest_artifact,
            "fieldwise_change_summary": summary,
            "change_classification": _classification(summary),
            "post_execution_scope_change": (
                summary["has_scope_reduction"]
                and candidate["contract_timing"] == "RETROSPECTIVE_MIGRATION"
            ),
        }
        contract["delivery_scope_contract_id"] = _contract_id(contract)
        self._validate_schema(contract)
        return contract

    def _load_parent(
        self,
        task_id: str,
        parent_contract_id: str,
    ) -> DeliveryScopeContractBundle:
        try:
            return self._contracts.load(
                task_id=task_id,
                delivery_scope_contract_id=parent_contract_id,
            )
        except DeliveryScopeContractStoreError as error:
            raise DeliveryScopeContractVersionError(str(error)) from error

    def _load_parent_approval(
        self,
        parent: DeliveryScopeContractBundle,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        workflow_id = derive_delivery_scope_approval_workflow_id(parent)
        approval_id = derive_delivery_scope_approval_id(workflow_id)
        try:
            manifest = self._approvals.load_manifest(
                task_id=parent.task_id,
                workflow_id=workflow_id,
                approval_id=approval_id,
                _verified_contract_bundle=parent,
            )
            path = (
                self._approvals.workflow_directory(parent.task_id, workflow_id)
                / "final"
                / approval_id
                / "delivery_scope_approval_manifest.json"
            )
            reference = self._approvals.reference(
                path,
                artifact_type="research_task_delivery_scope_approval_manifest",
            )
        except (DeliveryScopeApprovalError, OSError) as error:
            raise DeliveryScopeContractVersionError(
                "Parent delivery-scope contract lacks a valid approval terminal"
            ) from error
        if (
            manifest["status"] != "DELIVERY_SCOPE_APPROVED"
            or manifest["permissions"]["can_enter_e2o"] is not True
            or manifest["contract_artifact"] != parent.contract_artifact
            or manifest["contract_artifact_index"]
            != parent.artifact_index_artifact
        ):
            raise DeliveryScopeContractVersionError(
                "Parent approval terminal does not approve the exact contract"
            )
        return manifest, reference

    def _validate_schema(self, contract: Mapping[str, Any]) -> None:
        try:
            schema = json.loads(
                (
                    self._schema_root
                    / "research_task_delivery_scope_contract.schema.json"
                ).read_text(encoding="utf-8")
            )
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(contract)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise DeliveryScopeContractVersionError(
                "Delivery-scope successor failed contract schema"
            ) from error


def classify_delivery_scope_change(
    *,
    parent_contract: Mapping[str, Any],
    candidate_contract: Mapping[str, Any],
    delivery_scope_version: int,
) -> dict[str, Any]:
    """Return deterministic fieldwise changes using stable scientific keys."""

    if delivery_scope_version < 2:
        raise DeliveryScopeContractVersionError(
            "Successor delivery-scope version must be at least 2"
        )
    changes: list[dict[str, Any]] = []
    _compare_value(
        changes,
        "/root_plan_selection_reason",
        parent_contract.get("root_plan_selection_reason"),
        candidate_contract.get("root_plan_selection_reason"),
        effect="NEUTRAL",
    )
    _compare_set_field(
        changes,
        "/non_selected_root_plan_ids",
        parent_contract.get("non_selected_root_plan_ids", []),
        candidate_contract.get("non_selected_root_plan_ids", []),
        effect="NEUTRAL",
    )
    parent_scopes = _logical_scopes(parent_contract)
    child_scopes = _logical_scopes(candidate_contract)
    for node_id in sorted(set(parent_scopes) | set(child_scopes)):
        path = f"/scope_items/{_pointer(node_id)}"
        before = parent_scopes.get(node_id, _MISSING)
        after = child_scopes.get(node_id, _MISSING)
        if before is _MISSING:
            _append_change(
                changes,
                path,
                before,
                after,
                "STRENGTHENING" if _required_included(after) else "NEUTRAL",
            )
            continue
        if after is _MISSING:
            _append_change(
                changes,
                path,
                before,
                after,
                "REDUCTION" if _required_included(before) else "NEUTRAL",
            )
            continue
        _compare_scope(changes, path, before, after)

    parent_deliveries = _logical_deliveries(parent_contract)
    child_deliveries = _logical_deliveries(candidate_contract)
    for delivery_key in sorted(set(parent_deliveries) | set(child_deliveries)):
        path = f"/delivery_items/{_pointer(delivery_key)}"
        before = parent_deliveries.get(delivery_key, _MISSING)
        after = child_deliveries.get(delivery_key, _MISSING)
        if before is _MISSING:
            _append_change(
                changes,
                path,
                before,
                after,
                "STRENGTHENING"
                if after["required_for_task_completion"]
                else "NEUTRAL",
            )
            continue
        if after is _MISSING:
            _append_change(
                changes,
                path,
                before,
                after,
                "REDUCTION"
                if before["required_for_task_completion"]
                else "NEUTRAL",
            )
            continue
        _compare_delivery(changes, path, before, after)

    changes.sort(key=lambda item: item["path"])
    scientific_changes = [
        item
        for item in changes
        if item["path"].startswith(("/scope_items/", "/delivery_items/"))
    ]
    if not scientific_changes:
        raise DeliveryScopeContractVersionError(
            "Delivery-scope successor proposal is a semantic no-op"
        )
    has_reduction = any(
        item["effect"] in {"REDUCTION", "MIXED"} for item in changes
    )
    has_strengthening = any(
        item["effect"] in {"STRENGTHENING", "MIXED"} for item in changes
    )
    summary = {
        "schema_version": "1.0.0",
        "change_summary_id": "",
        "parent_delivery_scope_contract_id": parent_contract[
            "delivery_scope_contract_id"
        ],
        "delivery_scope_version": delivery_scope_version,
        "changes": changes,
        "has_scope_reduction": has_reduction,
        "has_scope_expansion_or_strengthening": has_strengthening,
        "requires_prior_execution_revalidation": any(
            item["effect"] != "NEUTRAL" for item in changes
        ),
        "historical_terminal_status_preserved": True,
    }
    summary["change_summary_id"] = (
        f"scope_change_{_digest({**summary, 'change_summary_id': ''})[:16]}"
    )
    return summary


def _logical_scopes(contract: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    delivery_by_id = {
        item["delivery_item_id"]: item["delivery_key"]
        for item in contract["delivery_items"]
    }
    return {
        item["question_node_id"]: {
            "question": item["question"],
            "priority": item["priority"],
            "disposition": item["disposition"],
            "inclusion_or_exclusion_reason": item[
                "inclusion_or_exclusion_reason"
            ],
            "required_capability_classes": sorted(
                item["required_capability_classes"]
            ),
            "required_delivery_keys": sorted(
                delivery_by_id[delivery_id]
                for delivery_id in item["required_delivery_item_ids"]
            ),
            "expected_record_bindings": sorted(
                item["expected_record_bindings"],
                key=_canonical_bytes,
            ),
            "researcher_confirmation_required": item[
                "researcher_confirmation_required"
            ],
        }
        for item in contract["scope_items"]
    }


def _logical_deliveries(contract: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    scope_by_id = {
        item["scope_item_id"]: item["question_node_id"]
        for item in contract["scope_items"]
    }
    return {
        item["delivery_key"]: {
            "delivery_type": item["delivery_type"],
            "description": item["description"],
            "required_for_task_completion": item[
                "required_for_task_completion"
            ],
            "source_question_node_ids": sorted(
                scope_by_id[scope_id] for scope_id in item["source_scope_item_ids"]
            ),
            "required_artifact_types": sorted(item["required_artifact_types"]),
            "required_validator_ids": sorted(item["required_validator_ids"]),
            "required_review_outcome": item["required_review_outcome"],
            "acceptance_criteria": {
                criterion["criterion_key"]: {
                    key: value
                    for key, value in criterion.items()
                    if key != "criterion_id"
                }
                for criterion in item["acceptance_criteria"]
            },
            "human_acceptance_required": item["human_acceptance_required"],
        }
        for item in contract["delivery_items"]
    }


def _compare_scope(
    changes: list[dict[str, Any]],
    path: str,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> None:
    _compare_value(changes, f"{path}/question", before["question"], after["question"])
    _compare_value(
        changes,
        f"{path}/inclusion_or_exclusion_reason",
        before["inclusion_or_exclusion_reason"],
        after["inclusion_or_exclusion_reason"],
    )
    _compare_ordered(
        changes,
        f"{path}/priority",
        before["priority"],
        after["priority"],
        stronger="REQUIRED",
    )
    _compare_ordered(
        changes,
        f"{path}/disposition",
        before["disposition"],
        after["disposition"],
        stronger="INCLUDED",
    )
    _compare_ordered(
        changes,
        f"{path}/researcher_confirmation_required",
        before["researcher_confirmation_required"],
        after["researcher_confirmation_required"],
        stronger=True,
    )
    for field in ("required_capability_classes", "required_delivery_keys"):
        _compare_set_field(
            changes,
            f"{path}/{field}",
            before[field],
            after[field],
        )
    _compare_record_bindings(
        changes,
        f"{path}/expected_record_bindings",
        before["expected_record_bindings"],
        after["expected_record_bindings"],
    )


def _compare_delivery(
    changes: list[dict[str, Any]],
    path: str,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> None:
    _compare_value(
        changes,
        f"{path}/delivery_type",
        before["delivery_type"],
        after["delivery_type"],
        effect="MIXED",
    )
    _compare_value(
        changes,
        f"{path}/description",
        before["description"],
        after["description"],
        effect="MIXED",
    )
    _compare_ordered(
        changes,
        f"{path}/required_for_task_completion",
        before["required_for_task_completion"],
        after["required_for_task_completion"],
        stronger=True,
    )
    _compare_ordered(
        changes,
        f"{path}/human_acceptance_required",
        before["human_acceptance_required"],
        after["human_acceptance_required"],
        stronger=True,
    )
    for field in (
        "source_question_node_ids",
        "required_artifact_types",
        "required_validator_ids",
    ):
        _compare_set_field(
            changes,
            f"{path}/{field}",
            before[field],
            after[field],
        )
    _compare_value(
        changes,
        f"{path}/required_review_outcome",
        before["required_review_outcome"],
        after["required_review_outcome"],
        effect="MIXED",
    )
    before_criteria = before["acceptance_criteria"]
    after_criteria = after["acceptance_criteria"]
    for criterion_key in sorted(set(before_criteria) | set(after_criteria)):
        criterion_path = f"{path}/acceptance_criteria/{_pointer(criterion_key)}"
        old = before_criteria.get(criterion_key, _MISSING)
        new = after_criteria.get(criterion_key, _MISSING)
        if old is _MISSING:
            _append_change(changes, criterion_path, old, new, "STRENGTHENING")
        elif new is _MISSING:
            _append_change(changes, criterion_path, old, new, "REDUCTION")
        else:
            for field in (
                "criterion_type",
                "target",
                "operator",
                "expected_value",
            ):
                effect = "MIXED"
                if (
                    field == "expected_value"
                    and old["criterion_type"] == "MINIMUM_COUNT"
                    and new["criterion_type"] == "MINIMUM_COUNT"
                ):
                    effect = (
                        "STRENGTHENING"
                        if new[field] > old[field]
                        else "REDUCTION"
                    )
                _compare_value(
                    changes,
                    f"{criterion_path}/{field}",
                    old[field],
                    new[field],
                    effect=effect,
                )


def _compare_ordered(
    changes: list[dict[str, Any]],
    path: str,
    before: Any,
    after: Any,
    *,
    stronger: Any,
) -> None:
    if before == after:
        return
    _append_change(
        changes,
        path,
        before,
        after,
        "STRENGTHENING" if after == stronger else "REDUCTION",
    )


def _compare_set_field(
    changes: list[dict[str, Any]],
    path: str,
    before: Any,
    after: Any,
    *,
    effect: str | None = None,
) -> None:
    old = {_canonical_bytes(item) for item in before}
    new = {_canonical_bytes(item) for item in after}
    if old == new:
        return
    removed = old - new
    added = new - old
    derived_effect = (
        effect
        if effect is not None
        else "MIXED"
        if removed and added
        else "REDUCTION"
        if removed
        else "STRENGTHENING"
    )
    _append_change(changes, path, before, after, derived_effect)


def _compare_record_bindings(
    changes: list[dict[str, Any]],
    path: str,
    before: Any,
    after: Any,
) -> None:
    old = _record_binding_map(before)
    new = _record_binding_map(after)
    if old is None or new is None:
        _compare_set_field(changes, path, before, after)
        return
    for identity_key in sorted(set(old) | set(new)):
        binding_path = f"{path}/{_digest(json.loads(identity_key))[:16]}"
        previous = old.get(identity_key, _MISSING)
        current = new.get(identity_key, _MISSING)
        if previous is _MISSING:
            _append_change(
                changes,
                binding_path,
                previous,
                current,
                "STRENGTHENING",
            )
        elif current is _MISSING:
            _append_change(
                changes,
                binding_path,
                previous,
                current,
                "REDUCTION",
            )
        elif previous["required_min_count"] != current["required_min_count"]:
            _append_change(
                changes,
                f"{binding_path}/required_min_count",
                previous["required_min_count"],
                current["required_min_count"],
                "STRENGTHENING"
                if current["required_min_count"]
                > previous["required_min_count"]
                else "REDUCTION",
            )


def _record_binding_map(
    bindings: Any,
) -> dict[str, Mapping[str, Any]] | None:
    result: dict[str, Mapping[str, Any]] = {}
    for binding in bindings:
        identity = {
            key: value
            for key, value in binding.items()
            if key != "required_min_count"
        }
        key = _canonical_bytes(identity).decode("utf-8")
        if key in result:
            return None
        result[key] = binding
    return result


def _compare_value(
    changes: list[dict[str, Any]],
    path: str,
    before: Any,
    after: Any,
    *,
    effect: str = "NEUTRAL",
) -> None:
    if before != after:
        _append_change(changes, path, before, after, effect)


def _append_change(
    changes: list[dict[str, Any]],
    path: str,
    before: Any,
    after: Any,
    effect: str,
) -> None:
    changes.append(
        {
            "path": path,
            "change_type": (
                "ADDED"
                if before is _MISSING
                else "REMOVED"
                if after is _MISSING
                else "MODIFIED"
            ),
            "effect": effect,
            "before_sha256": None if before is _MISSING else _digest(before),
            "after_sha256": None if after is _MISSING else _digest(after),
        }
    )


def _required_included(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and item.get("priority") == "REQUIRED"
        and item.get("disposition") == "INCLUDED"
    )


def _classification(summary: Mapping[str, Any]) -> str:
    reduction = bool(summary["has_scope_reduction"])
    strengthening = bool(summary["has_scope_expansion_or_strengthening"])
    if reduction and strengthening:
        return "MIXED_SCOPE_CHANGE"
    if reduction:
        return "SCOPE_REDUCTION"
    if strengthening:
        return "SCOPE_EXPANSION_OR_CRITERIA_STRENGTHENING"
    return "NON_SCOPE_CHANGE"


def _pointer(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _canonical_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (RecursionError, TypeError, ValueError) as error:
        raise DeliveryScopeContractVersionError(
            "Delivery-scope change value is not strict JSON"
        ) from error


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _parse_utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise DeliveryScopeContractVersionError(
            "Delivery-scope change contains an invalid date-time"
        ) from error
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise DeliveryScopeContractVersionError(
            "Delivery-scope change date-time must use UTC"
        )
    return parsed
