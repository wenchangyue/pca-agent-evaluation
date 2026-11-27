"""Bind plan execution to one exact approved E2n delivery-scope contract."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.planning.models import ResearchPlanGraph, WorkNode
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalError,
    DeliveryScopeApprovalStore,
    derive_delivery_scope_approval_id,
    derive_delivery_scope_approval_workflow_id,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractBundle,
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)


class PlanScopeBindingError(RuntimeError):
    """Raised when execution cannot bind an approved delivery scope exactly."""


@dataclass(frozen=True, slots=True)
class ApprovedDeliveryScope:
    bundle: DeliveryScopeContractBundle
    approval_manifest: dict[str, Any]
    approval_artifact: dict[str, Any]


def load_approved_delivery_scope(
    runs_root: Path,
    *,
    task_id: str,
    delivery_scope_contract_id: str,
    capability_registry: CapabilityRegistry | None = None,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
    _read_only_verification: bool = False,
) -> ApprovedDeliveryScope:
    """Deeply verify one exact contract and its positive terminal approval."""

    root = runs_root.expanduser().resolve()
    contracts = DeliveryScopeContractStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )
    try:
        bundle = contracts.load(
            task_id=task_id,
            delivery_scope_contract_id=delivery_scope_contract_id,
            _read_only_verification=_read_only_verification,
        )
        workflow_id = derive_delivery_scope_approval_workflow_id(bundle)
        approval_id = derive_delivery_scope_approval_id(workflow_id)
        approvals = DeliveryScopeApprovalStore(
            root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        manifest = approvals.load_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            approval_id=approval_id,
            _verified_contract_bundle=bundle,
        )
        manifest_path = (
            approvals.workflow_directory(task_id, workflow_id)
            / "final"
            / approval_id
            / "delivery_scope_approval_manifest.json"
        )
        approval_artifact = approvals.reference(
            manifest_path,
            artifact_type="research_task_delivery_scope_approval_manifest",
        )
    except (DeliveryScopeContractStoreError, DeliveryScopeApprovalError) as error:
        raise PlanScopeBindingError(
            "Delivery-scope contract lacks a valid positive approval"
        ) from error
    if (
        manifest["status"] != "DELIVERY_SCOPE_APPROVED"
        or manifest["permissions"]["can_enter_e2o"] is not True
        or manifest["contract_artifact"] != bundle.contract_artifact
        or manifest["contract_artifact_index"] != bundle.artifact_index_artifact
    ):
        raise PlanScopeBindingError("Delivery-scope terminal does not approve the exact contract")
    return ApprovedDeliveryScope(
        bundle=bundle,
        approval_manifest=manifest,
        approval_artifact=approval_artifact,
    )


def build_work_node_scope_binding(
    approved: ApprovedDeliveryScope,
    *,
    plan: ResearchPlanGraph,
    node: WorkNode,
) -> dict[str, Any]:
    """Return the deterministic contract slice governing one WorkNode."""

    contract = approved.bundle.contract
    _assert_plan_contract_compatible(plan, contract)
    scopes = [
        item
        for item in contract["scope_items"]
        if item["question_node_id"] == node.question_node_id
    ]
    if len(scopes) != 1:
        raise PlanScopeBindingError("WorkNode does not map to exactly one delivery-scope item")
    scope = scopes[0]
    if scope["disposition"] != "INCLUDED":
        raise PlanScopeBindingError("Excluded delivery scope cannot execute")
    delivery_by_id = {item["delivery_item_id"]: item for item in contract["delivery_items"]}
    try:
        required_deliveries = sorted(
            (
                delivery_by_id[item_id]
                for item_id in scope["required_delivery_item_ids"]
                if delivery_by_id[item_id]["required_for_task_completion"]
            ),
            key=lambda item: item["delivery_item_id"],
        )
    except KeyError as error:
        raise PlanScopeBindingError(
            "Delivery-scope item references an absent delivery item"
        ) from error
    return {
        "schema_version": "1.0.0",
        "delivery_scope_contract_id": approved.bundle.delivery_scope_contract_id,
        "delivery_scope_version": contract["delivery_scope_version"],
        "delivery_scope_contract_artifact": approved.bundle.contract_artifact,
        "delivery_scope_approval_id": approved.approval_manifest["approval_id"],
        "delivery_scope_approval_artifact": approved.approval_artifact,
        "scope_item_id": scope["scope_item_id"],
        "scope_item_sha256": canonical_sha256(scope),
        "required_delivery_item_digests": [
            {
                "delivery_item_id": item["delivery_item_id"],
                "sha256": canonical_sha256(item),
            }
            for item in required_deliveries
        ],
    }


def validate_work_node_scope_binding(
    runs_root: Path,
    *,
    plan: ResearchPlanGraph,
    node: WorkNode,
    binding: Mapping[str, Any],
    capability_registry: CapabilityRegistry | None = None,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
    _read_only_verification: bool = False,
) -> ApprovedDeliveryScope:
    """Recompute one WorkNode binding from immutable source Artifacts."""

    if not isinstance(binding, Mapping):
        raise PlanScopeBindingError("WorkNode scope binding must be an object")
    try:
        contract_id = str(binding["delivery_scope_contract_id"])
    except KeyError as error:
        raise PlanScopeBindingError("WorkNode scope binding has no contract identity") from error
    approved = load_approved_delivery_scope(
        runs_root,
        task_id=plan.task_id,
        delivery_scope_contract_id=contract_id,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        _read_only_verification=_read_only_verification,
    )
    expected = build_work_node_scope_binding(
        approved,
        plan=plan,
        node=node,
    )
    if dict(binding) != expected:
        raise PlanScopeBindingError("WorkNode scope binding differs from its approved contract")
    return approved


def plan_delivery_scope_identity(
    approved: ApprovedDeliveryScope,
) -> dict[str, Any]:
    """Return the exact approved contract identity stored by a v3 plan."""

    return {
        "delivery_scope_contract_id": approved.bundle.delivery_scope_contract_id,
        "delivery_scope_version": approved.bundle.contract["delivery_scope_version"],
        "delivery_scope_contract_artifact": approved.bundle.contract_artifact,
        "delivery_scope_approval_id": approved.approval_manifest["approval_id"],
        "delivery_scope_approval_artifact": approved.approval_artifact,
    }


def validate_plan_delivery_scope_identity(
    runs_root: Path,
    *,
    plan: ResearchPlanGraph,
    capability_registry: CapabilityRegistry | None = None,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
    _read_only_verification: bool = False,
) -> ApprovedDeliveryScope:
    """Deeply verify the approved contract embedded in a v3 plan."""

    contract_id = plan.delivery_scope_contract_id
    if not contract_id:
        raise PlanScopeBindingError("ResearchPlanGraph has no delivery-scope identity")
    approved = load_approved_delivery_scope(
        runs_root,
        task_id=plan.task_id,
        delivery_scope_contract_id=contract_id,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        _read_only_verification=_read_only_verification,
    )
    _assert_plan_contract_compatible(plan, approved.bundle.contract)
    expected = plan_delivery_scope_identity(approved)
    actual = {key: getattr(plan, key) for key in expected}
    if actual != expected:
        raise PlanScopeBindingError("ResearchPlanGraph delivery-scope identity changed")
    return approved


def validate_delivery_scope_transition(
    runs_root: Path,
    *,
    source_plan: ResearchPlanGraph,
    target: ApprovedDeliveryScope,
    capability_registry: CapabilityRegistry | None = None,
    workflow_registry: AnalysisWorkflowRegistry | None = None,
) -> None:
    """Reject contract rollback or cross-lineage switching during replanning."""

    source_contract_id = source_plan.delivery_scope_contract_id
    source_version = source_plan.delivery_scope_version
    if source_contract_id is None:
        return
    if source_version is None:
        raise PlanScopeBindingError("Contract-bound source plan has no delivery-scope version")
    target_contract = target.bundle.contract
    target_id = target.bundle.delivery_scope_contract_id
    target_version = int(target_contract["delivery_scope_version"])
    if target_version < source_version:
        raise PlanScopeBindingError("Delivery-scope contract rollback is not allowed")
    if target_id == source_contract_id:
        if target_version != source_version:
            raise PlanScopeBindingError("Delivery-scope contract identity and version disagree")
        return

    contracts = DeliveryScopeContractStore(
        runs_root.expanduser().resolve(),
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )
    cursor = target.bundle
    visited: set[str] = set()
    while cursor.delivery_scope_contract_id != source_contract_id:
        cursor_id = cursor.delivery_scope_contract_id
        if cursor_id in visited:
            raise PlanScopeBindingError("Delivery-scope contract lineage contains a cycle")
        visited.add(cursor_id)
        parent_id = cursor.contract.get("parent_delivery_scope_contract_id")
        if not isinstance(parent_id, str):
            raise PlanScopeBindingError(
                "Target delivery-scope contract is not a descendant of the source"
            )
        try:
            cursor = contracts.load(
                task_id=source_plan.task_id,
                delivery_scope_contract_id=parent_id,
            )
        except DeliveryScopeContractStoreError as error:
            raise PlanScopeBindingError("Cannot verify delivery-scope contract ancestry") from error
    if int(cursor.contract["delivery_scope_version"]) != source_version:
        raise PlanScopeBindingError("Source delivery-scope contract version changed")


def canonical_sha256(value: Any) -> str:
    try:
        content = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (RecursionError, TypeError, ValueError) as error:
        raise PlanScopeBindingError("Scope-bound value is not strict JSON") from error
    return hashlib.sha256(content).hexdigest()


def _assert_plan_contract_compatible(
    plan: ResearchPlanGraph,
    contract: Mapping[str, Any],
) -> None:
    expected_graph_id = contract.get("execution_graph_id", contract["graph_id"])
    expected_review_id = contract.get(
        "execution_review_id",
        contract["review_id"],
    )
    if (
        plan.task_id != contract["task_id"]
        or plan.graph_id != expected_graph_id
        or plan.review_id != expected_review_id
    ):
        raise PlanScopeBindingError("ResearchPlanGraph is incompatible with delivery-scope sources")
    if plan.parent_plan_id is None:
        if plan.plan_id != contract["root_plan_id"]:
            raise PlanScopeBindingError(
                "Root ResearchPlanGraph differs from delivery-scope contract"
            )
        return
    if plan.plan_series_id != contract["plan_series_id"]:
        raise PlanScopeBindingError("ResearchPlanGraph series differs from delivery-scope contract")
