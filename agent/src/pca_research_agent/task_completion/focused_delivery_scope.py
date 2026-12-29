"""Adapt one approved focused compilation into a full-scope E2n proposal."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationBundle,
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.delivery_scope import (
    DeliveryScopeContractCompiler,
    DeliveryScopeContractError,
)
from pca_research_agent.task_completion.versioning import (
    DeliveryScopeContractVersionCompiler,
    DeliveryScopeContractVersionError,
)


class FocusedDeliveryScopeAdapterError(RuntimeError):
    """Raised when a focused compilation cannot safely enter E2n."""


class FocusedDeliveryScopeAdapter:
    """Keep full reviewed scope while binding execution to one focused plan."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        capability_registry = capability_registry or CapabilityRegistry()
        workflow_registry = workflow_registry or AnalysisWorkflowRegistry(capability_registry)
        self._capability_registry = capability_registry
        self._workflow_registry = workflow_registry
        self._focused = FocusedPlanCompilationStore(
            self._runs_root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._bundles = TaskDecompositionBundleStore(self._runs_root)
        self._schema_root = resource_root() / "schemas"

    def prepare(
        self,
        *,
        task_id: str,
        focused_plan_compilation_id: str,
    ) -> dict[str, Any]:
        """Return the exact locked scope seed and restricted authoring contract."""

        focused = self._load_current(task_id, focused_plan_compilation_id)
        manifest = focused.result.manifest
        try:
            source = self._bundles.load(
                task_id=task_id,
                decomposition_bundle_id=manifest.source_decomposition_bundle_id,
            )
        except TaskDecompositionBundleStoreError as error:
            raise FocusedDeliveryScopeAdapterError(str(error)) from error
        if source.question_graph["graph_id"] != manifest.source_graph_id:
            raise FocusedDeliveryScopeAdapterError(
                "Focused compilation source graph differs from its decomposition bundle"
            )
        node_by_id = {str(node["node_id"]): node for node in source.question_graph["nodes"]}
        scope_seed = [
            {
                "source_question_node_id": item.source_question_node_id,
                "priority": item.priority,
                "delivery_scope_disposition": (item.delivery_scope_disposition.value),
                "execution_focus_disposition": (item.execution_focus_disposition.value),
                "coverage_state": item.coverage_state.value,
                "delivery_scope_reason": item.delivery_scope_reason,
                "execution_focus_reason": item.execution_focus_reason,
                "included_capability_classes": list(item.included_capability_classes),
                "excluded_capability_classes": list(item.excluded_capability_classes),
            }
            for item in manifest.e2n_scope_seed
        ]
        if {item["source_question_node_id"] for item in scope_seed} != set(node_by_id):
            raise FocusedDeliveryScopeAdapterError(
                "Focused E2n scope seed does not cover every source question"
            )
        authoring_schema = self._load_schema("focused_delivery_scope_authoring.schema.json")
        return {
            "status": "FOCUSED_DELIVERY_SCOPE_AUTHORING_REQUIRED",
            "task_id": task_id,
            "focused_plan_compilation_id": focused.focused_plan_compilation_id,
            "focused_plan_compilation_artifact": (focused.artifact_index_artifact),
            "source_decomposition_bundle_id": (manifest.source_decomposition_bundle_id),
            "source_graph_id": manifest.source_graph_id,
            "execution_graph_id": manifest.focused_graph_id,
            "execution_review_id": manifest.focused_review_id,
            "root_plan_id": manifest.plan_id,
            "locked_scope_seed": scope_seed,
            "model_request": {
                "task_id": task_id,
                "focused_plan_compilation_id": (focused.focused_plan_compilation_id),
                "source_questions": [
                    {
                        "question_node_id": node_id,
                        "question": node_by_id[node_id]["question"],
                        "required_capability_classes": sorted(
                            set(node_by_id[node_id]["candidate_capability_classes"])
                        ),
                        "locked_scope": next(
                            item
                            for item in scope_seed
                            if item["source_question_node_id"] == node_id
                        ),
                    }
                    for node_id in sorted(node_by_id)
                ],
                "execution_plan": focused.result.plan.to_dict(),
                "authoring_rules": [
                    "Author one scope_items entry for every source question exactly once.",
                    "Do not add priority, disposition, root-plan, graph, review, or provenance fields.",
                    "Every source question remains REQUIRED and INCLUDED even when its execution coverage is UNCOVERED.",
                    "For an UNCOVERED source question, use an explicit UNANSWERED record binding with producer_type CERTAINTY_WORKFLOW and a limitations/unanswered delivery; never invent an analysis result.",
                    "Do not claim that the focused execution covers the full ResearchTask.",
                ],
                "json_schema": authoring_schema,
            },
            "instructions": (
                "Author only the fields allowed by model_request.json_schema, then "
                "submit the result with this exact task_id and focused compilation ID. "
                "The adapter will restore locked source and scope identities before E2n."
            ),
        }

    def compile_contract(
        self,
        *,
        task_id: str,
        focused_plan_compilation_id: str,
        authoring: Mapping[str, Any],
        created_at_utc: str | None = None,
        parent_delivery_scope_contract_id: str | None = None,
    ) -> dict[str, Any]:
        """Compile a normal PROPOSED E2n contract from restricted authoring."""

        focused = self._load_current(task_id, focused_plan_compilation_id)
        payload = _json_object(authoring)
        self._validate_schema(
            payload,
            "focused_delivery_scope_authoring.schema.json",
        )
        seed = {
            item.source_question_node_id: item for item in focused.result.manifest.e2n_scope_seed
        }
        authored_node_ids = [str(item["question_node_id"]) for item in payload["scope_items"]]
        if len(authored_node_ids) != len(set(authored_node_ids)) or set(authored_node_ids) != set(
            seed
        ):
            raise FocusedDeliveryScopeAdapterError(
                "Focused authoring must contain every locked source question exactly once"
            )
        proposal = {
            "schema_version": "1.0.0",
            "root_plan_id": focused.result.manifest.plan_id,
            "root_plan_selection_reason": (
                "Selected by the exact researcher-approved focused compilation; "
                "ResearchTask delivery scope remains the complete reviewed source graph."
            ),
            "proposed_by": payload["proposed_by"],
            "proposal_reason": payload["proposal_reason"],
            "scope_items": [
                {
                    "question_node_id": item["question_node_id"],
                    "priority": seed[item["question_node_id"]].priority,
                    "disposition": seed[item["question_node_id"]].delivery_scope_disposition.value,
                    "inclusion_or_exclusion_reason": seed[
                        item["question_node_id"]
                    ].delivery_scope_reason,
                    "required_delivery_keys": item["required_delivery_keys"],
                    "expected_record_bindings": item["expected_record_bindings"],
                    "researcher_confirmation_required": item["researcher_confirmation_required"],
                }
                for item in payload["scope_items"]
            ],
            "delivery_items": payload["delivery_items"],
        }
        now = (
            (lambda: datetime.fromisoformat(created_at_utc)) if created_at_utc is not None else None
        )
        try:
            if parent_delivery_scope_contract_id is not None:
                return DeliveryScopeContractVersionCompiler(
                    self._runs_root,
                    capability_registry=self._capability_registry,
                    workflow_registry=self._workflow_registry,
                    now=now,
                ).compile_change(
                    task_id=task_id,
                    parent_delivery_scope_contract_id=(parent_delivery_scope_contract_id),
                    proposal=proposal,
                )
            return DeliveryScopeContractCompiler(
                self._runs_root,
                capability_registry=self._capability_registry,
                workflow_registry=self._workflow_registry,
                now=now,
            ).compile_initial(
                task_id=task_id,
                decomposition_bundle_id=(focused.result.manifest.source_decomposition_bundle_id),
                proposal=proposal,
                focused_plan_compilation_id=focused.focused_plan_compilation_id,
            )
        except (DeliveryScopeContractError, DeliveryScopeContractVersionError) as error:
            raise FocusedDeliveryScopeAdapterError(str(error)) from error

    def _load_current(
        self,
        task_id: str,
        focused_plan_compilation_id: str,
    ) -> FocusedPlanCompilationBundle:
        try:
            bundle = self._focused.load(
                task_id=task_id,
                focused_plan_compilation_id=focused_plan_compilation_id,
            )
            return self._focused.verify_current(bundle)
        except FocusedPlanCompilationStoreError as error:
            raise FocusedDeliveryScopeAdapterError(str(error)) from error

    def _load_schema(self, schema_name: str) -> dict[str, Any]:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
        except (OSError, json.JSONDecodeError, SchemaError) as error:
            raise FocusedDeliveryScopeAdapterError(
                f"Focused delivery-scope schema is invalid: {schema_name}"
            ) from error
        return schema

    def _validate_schema(
        self,
        payload: Mapping[str, Any],
        schema_name: str,
    ) -> None:
        schema = self._load_schema(schema_name)
        try:
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except ValidationError as error:
            raise FocusedDeliveryScopeAdapterError(
                f"Focused delivery-scope payload failed schema validation: {schema_name}"
            ) from error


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
        raise FocusedDeliveryScopeAdapterError(
            "Focused delivery-scope authoring is not strict JSON"
        ) from error
    if not isinstance(normalized, dict):
        raise FocusedDeliveryScopeAdapterError("Focused delivery-scope authoring must be an object")
    return normalized
