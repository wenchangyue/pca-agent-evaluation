"""Read-only M4b Plan-head resolution and WorkNode execution release."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.capabilities.registry import (
    CapabilityRegistry,
    CapabilityRegistryError,
)
from pca_research_agent.coordinator.dependent_invocation import (
    DependentInvocationError,
    DependentInvocationRegistration,
    DependentWorkNodeInvocationRegistry,
)
from pca_research_agent.coordinator.input_binding import (
    WorkNodeInputBindingBuilder,
    WorkNodeInputBindingError,
    WorkNodeInputBindingStore,
    WorkNodeIOContractCatalog,
)
from pca_research_agent.coordinator.models import (
    ControlAction,
    ControlEvent,
    ControlEventKind,
    ControlState,
)
from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from pca_research_agent.decomposition.execution_constraints import (
    blocking_execution_constraints,
    capability_execution_scope,
    requires_dataset_passport_verification,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.planning.models import (
    ResearchPlanGraph,
    WorkNode,
    derive_root_plan_series_id,
    work_node_sha256,
)
from pca_research_agent.planning.runtime import (
    LockedPlanHistory,
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.scope_binding import (
    ApprovedDeliveryScope,
    PlanScopeBindingError,
    build_work_node_scope_binding,
    load_approved_delivery_scope,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.current_state import (
    ResearchTaskCompletionStateError,
    ResearchTaskCompletionStateResolver,
)

_BOOTSTRAP_ACTIONS = (
    ControlAction.DECOMPOSE,
    ControlAction.FOCUS_SELECT,
    ControlAction.COMPILE_FOCUSED_PLAN,
)
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_RELEASE_ID_PATTERN = re.compile(r"^execution_release_[0-9a-f]{16}$")


class CoordinatorExecutionError(RuntimeError):
    """Raised when M4b cannot trust or release the exact execution frontier."""

    def __init__(self, code: str, message: str | None = None) -> None:
        if message is None:
            message = code
            code = "COORDINATOR_EXECUTION_ERROR"
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ExactCurrentPlanSnapshot:
    """One immutable, read-only projection of the approved current Plan head."""

    delegated_state: dict[str, Any]
    approved_scope: ApprovedDeliveryScope
    root_plan: ResearchPlanGraph
    root_plan_artifact: dict[str, Any]
    current_plan: ResearchPlanGraph
    current_plan_artifact: dict[str, Any]
    lineage_plan_ids: tuple[str, ...]
    histories: tuple[LockedPlanHistory, ...]

    @property
    def current_history(self) -> LockedPlanHistory:
        return self.histories[-1]


class WorkNodeExecutionReleaseBuilder:
    """Freeze one exact release candidate without running or persisting analysis."""

    def __init__(
        self,
        runs_root: Path,
        *,
        control_store: ResearchTaskControlStore | None = None,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        completion_resolver: ResearchTaskCompletionStateResolver | None = None,
        focused_compilation_store: FocusedPlanCompilationStore | None = None,
        io_contract_catalog: WorkNodeIOContractCatalog | None = None,
        input_binding_builder: WorkNodeInputBindingBuilder | None = None,
        input_binding_store: WorkNodeInputBindingStore | None = None,
        dependent_invocation_registry: DependentWorkNodeInvocationRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._control = control_store or ResearchTaskControlStore(self._root)
        self._capabilities = capability_registry or CapabilityRegistry()
        self._workflows = workflow_registry or AnalysisWorkflowRegistry(
            self._capabilities
        )
        self._completion = completion_resolver or ResearchTaskCompletionStateResolver(
            self._root,
            capability_registry=self._capabilities,
            workflow_registry=self._workflows,
        )
        self._focused = focused_compilation_store or FocusedPlanCompilationStore(
            self._root,
            capability_registry=self._capabilities,
            workflow_registry=self._workflows,
        )
        self._plans = ResearchPlanStore(self._root)
        self._execution = PlanExecutionStore(self._root)
        self._io_contracts = io_contract_catalog
        self._input_bindings = input_binding_builder
        self._input_binding_store = input_binding_store or WorkNodeInputBindingStore(
            self._root
        )
        self._dependent_invocations = (
            dependent_invocation_registry or DependentWorkNodeInvocationRegistry()
        )
        self._schema_path = (
            resource_root()
            / "schemas"
            / "work_node_execution_release.schema.json"
        )

    def resolve(
        self,
        *,
        state: ControlState,
        allow_existing_coverage_epoch: bool = False,
    ) -> ExactCurrentPlanSnapshot:
        """Resolve the unique approved Analysis Plan head and freeze its histories."""

        task_id = state.session.task_id
        compile_binding = _bootstrap_binding(
            state,
            ControlAction.COMPILE_FOCUSED_PLAN,
        )
        if compile_binding is None:
            raise CoordinatorExecutionError(
                "FOCUSED_PLAN_NOT_BOUND",
                "M4b requires the exact bound focused Plan compilation",
            )
        try:
            index = self._control.verify_child_artifact(
                task_id=task_id,
                artifact=_required_artifact(compile_binding.child_artifact),
            )
            if compile_binding.child_result_type != "focused_plan_compilation_bundle":
                raise CoordinatorExecutionError(
                    "FOCUSED_PLAN_BINDING_MISMATCH",
                    "The focused Plan binding has the wrong result type",
                )
            compilation_id = str(index["focused_plan_compilation_id"])
            if compile_binding.child_result_id != compilation_id:
                raise CoordinatorExecutionError(
                    "FOCUSED_PLAN_BINDING_MISMATCH",
                    "The focused Plan binding differs from its Artifact Index",
                )
            compilation = self._focused.verify_current(
                self._focused.load(
                    task_id=task_id,
                    focused_plan_compilation_id=compilation_id,
                )
            )
            if compilation.artifact_index_artifact != compile_binding.child_artifact:
                raise CoordinatorExecutionError(
                    "FOCUSED_PLAN_BINDING_MISMATCH",
                    "The control-bound compilation is not the authoritative bundle",
                )
            delegated = self._completion.discover(task_id=task_id)
            if (
                delegated.get("status") != "COVERAGE_EPOCH_REQUIRED"
                and not allow_existing_coverage_epoch
            ):
                raise CoordinatorExecutionError(
                    "M4B_INTERPOSITION_NOT_ALLOWED",
                    "M4b may interpose only at the approved E2n coverage-epoch boundary",
                )
            delivery = delegated.get("delivery_scope")
            if not isinstance(delivery, Mapping):
                raise CoordinatorExecutionError(
                    "E2N_APPROVAL_UNTRUSTED",
                    "The approved E2n state omitted its delivery-scope identity",
                )
            approved = load_approved_delivery_scope(
                self._root,
                task_id=task_id,
                delivery_scope_contract_id=str(
                    delivery["delivery_scope_contract_id"]
                ),
                capability_registry=self._capabilities,
                workflow_registry=self._workflows,
                _read_only_verification=True,
            )
        except CoordinatorExecutionError:
            raise
        except (
            KeyError,
            ResearchTaskControlStoreError,
            FocusedPlanCompilationStoreError,
            ResearchTaskCompletionStateError,
            PlanScopeBindingError,
        ) as error:
            raise CoordinatorExecutionError(
                "APPROVED_PLAN_SOURCE_UNTRUSTED",
                "The control-bound compilation or approved E2n source is untrusted",
            ) from error

        contract = approved.bundle.contract
        root_id = compilation.result.plan.plan_id
        expected_series = derive_root_plan_series_id(
            task_id=task_id,
            root_plan_id=root_id,
        )
        if (
            contract.get("root_plan_id") != root_id
            or contract.get("root_plan_artifact")
            != compilation.persisted_plan_artifact
            or contract.get("plan_series_id") != expected_series
            or contract.get("focused_plan_compilation_id") != compilation_id
            or contract.get("focused_plan_compilation_artifact")
            != compilation.artifact_index_artifact
        ):
            raise CoordinatorExecutionError(
                "APPROVED_PLAN_SOURCE_MISMATCH",
                "The approved E2n head does not govern the control-bound root Plan",
            )

        try:
            lineage = self._resolve_unique_lineage(
                task_id=task_id,
                root_plan_id=root_id,
                expected_series_id=expected_series,
            )
            plan_ids = tuple(plan.plan_id for plan in lineage)
            with self._execution.read_locked_lineage_histories(
                task_id=task_id,
                plan_ids=plan_ids,
            ) as histories:
                locked_lineage = self._resolve_unique_lineage(
                    task_id=task_id,
                    root_plan_id=root_id,
                    expected_series_id=expected_series,
                )
                if tuple(plan.plan_id for plan in locked_lineage) != plan_ids:
                    raise CoordinatorExecutionError(
                        "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                        "The current Plan lineage changed during read-only resolution",
                    )
                if tuple(item.plan for item in histories) != locked_lineage:
                    raise CoordinatorExecutionError(
                        "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                        "The execution histories do not bind the resolved Plan lineage",
                    )
                root_plan, root_artifact = self._plans.load_with_artifact(
                    task_id=task_id,
                    plan_id=root_id,
                )
                current_plan, current_artifact = self._plans.load_with_artifact(
                    task_id=task_id,
                    plan_id=plan_ids[-1],
                )
                if (
                    root_plan != compilation.result.plan
                    or root_artifact != compilation.persisted_plan_artifact
                    or root_artifact != contract["root_plan_artifact"]
                ):
                    raise CoordinatorExecutionError(
                        "APPROVED_PLAN_SOURCE_MISMATCH",
                        "The resolved root Plan differs from the approved source",
                    )
                frozen_histories = tuple(histories)
        except CoordinatorExecutionError:
            raise
        except (ResearchPlanStoreError, PlanExecutionError) as error:
            raise CoordinatorExecutionError(
                "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                "The current Analysis Plan lineage cannot be resolved uniquely",
            ) from error

        return ExactCurrentPlanSnapshot(
            delegated_state=dict(delegated),
            approved_scope=approved,
            root_plan=root_plan,
            root_plan_artifact=dict(root_artifact),
            current_plan=current_plan,
            current_plan_artifact=dict(current_artifact),
            lineage_plan_ids=plan_ids,
            histories=frozen_histories,
        )

    def build(
        self,
        *,
        state: ControlState,
        work_node_id: str,
        retry_authorization: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build and validate one deterministic release for a READY WorkNode."""

        snapshot = self.resolve(state=state)
        plan = snapshot.current_plan
        history = snapshot.current_history
        nodes = [node for node in plan.nodes if node.work_node_id == work_node_id]
        if len(nodes) != 1:
            raise CoordinatorExecutionError(
                "WORK_NODE_NOT_UNIQUE",
                "The selected WorkNode is absent or duplicated in the current Plan",
            )
        node = nodes[0]
        runtime = history.state.node(work_node_id)
        retrying = runtime.status is WorkNodeRuntimeStatus.FAILED_RETRYABLE
        if (
            runtime.status
            not in {
                WorkNodeRuntimeStatus.READY,
                WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            }
            or not runtime.can_execute
            or retrying != (retry_authorization is not None)
        ):
            raise CoordinatorExecutionError(
                "WORK_NODE_NOT_READY",
                "Only a READY WorkNode or an explicitly authorized retry can receive a release",
            )
        try:
            descriptors = [
                descriptor
                for descriptor in self._capabilities.capabilities()
                if descriptor.capability_id == node.capability_id
                and descriptor.version == node.capability_version
            ]
        except CapabilityRegistryError as error:
            raise CoordinatorExecutionError(
                "WORK_NODE_REGISTRATION_UNTRUSTED",
                "The WorkNode Capability cannot be resolved exactly",
            ) from error
        if len(descriptors) != 1:
            raise CoordinatorExecutionError(
                "WORK_NODE_REGISTRATION_UNTRUSTED",
                "The WorkNode Capability descriptor is absent or duplicated",
            )
        descriptor = descriptors[0]
        if descriptor.adapter != node.adapter:
            raise CoordinatorExecutionError(
                "WORK_NODE_REGISTRATION_UNTRUSTED",
                "The Plan and Capability adapter identities differ",
            )

        try:
            scope_binding = build_work_node_scope_binding(
                snapshot.approved_scope,
                plan=plan,
                node=node,
            )
        except PlanScopeBindingError as error:
            raise CoordinatorExecutionError(
                "WORK_NODE_SCOPE_UNTRUSTED",
                "The WorkNode is not admitted by the exact approved scope",
            ) from error

        dependencies = _dependency_completion_artifacts(
            node=node,
            history=history,
        )
        io_contract: dict[str, Any] | None = None
        dependent_registration: DependentInvocationRegistration | None = None
        if dependencies:
            try:
                io_contracts, _ = self._binding_components()
                io_contract = io_contracts.for_consumer(
                    node.capability_id,
                    node.capability_version,
                )
            except WorkNodeInputBindingError as error:
                raise CoordinatorExecutionError(error.code, str(error)) from error
            adapter = descriptor.adapter
        else:
            try:
                registration = self._workflows.by_capability(
                    node.capability_id,
                    node.capability_version,
                )
            except AnalysisWorkflowRegistryError as error:
                raise CoordinatorExecutionError(
                    "WORK_NODE_REGISTRATION_UNTRUSTED",
                    "The root WorkNode workflow registration is absent or ambiguous",
                ) from error
            if (
                registration.adapter != node.adapter
                or registration.workflow_id != node.capability_id
                or registration.workflow_version != node.capability_version
            ):
                raise CoordinatorExecutionError(
                    "WORK_NODE_REGISTRATION_UNTRUSTED",
                    "The Plan, Capability and workflow adapter identities differ",
                )
            adapter = registration.adapter
        execution_scope = capability_execution_scope(
            capability_class=descriptor.capability_class,
            network_required=descriptor.network_required,
            resource_ids=descriptor.resource_ids,
        )
        constraints = tuple(
            blocking_execution_constraints(
                (),
                is_data_analysis=execution_scope.is_data_analysis,
                requires_download=execution_scope.requires_data_download,
                uses_registered_dataset=execution_scope.uses_registered_dataset,
            )
        )
        passport_required = requires_dataset_passport_verification(constraints)
        passport_admission = {
            "status": (
                "REQUIRED_BUT_UNAVAILABLE" if passport_required else "NOT_REQUIRED"
            ),
            "intended_use": None,
            "dataset_passport_artifact": None,
        }
        blocker_codes: list[str] = []
        binding: dict[str, Any] | None = None
        binding_artifact: dict[str, Any] | None = None
        binding_is_current = False
        binding_candidate: dict[str, Any] | None = None
        if dependencies:
            try:
                _, input_bindings = self._binding_components()
                binding_candidate = input_bindings.build(
                    snapshot=snapshot,
                    consumer_node=node,
                    scope_binding=scope_binding,
                )
                binding, binding_artifact = self._latest_bound_input_binding(
                    state=state,
                    work_node_id=node.work_node_id,
                )
            except WorkNodeInputBindingError as error:
                raise CoordinatorExecutionError(error.code, str(error)) from error
            passport_admission = dict(
                binding_candidate["dataset_passport_admission"]
            )
            binding_is_current = (
                binding is not None
                and binding == binding_candidate
            )

        if (
            dependencies
            and binding_is_current
            and binding is not None
            and binding["binding_status"] == "PASS"
            and isinstance(binding.get("provenance"), Mapping)
            and binding["provenance"].get("classification") == "LOCAL_TEST"
            and isinstance(binding.get("dataset_passport_admission"), Mapping)
            and binding["dataset_passport_admission"].get("status") == "NOT_REQUIRED"
            and not descriptor.resource_ids
        ):
            constraints = tuple(
                blocking_execution_constraints(
                    (),
                    is_data_analysis=execution_scope.is_data_analysis,
                    requires_download=False,
                    uses_registered_dataset=False,
                )
            )

        if dependencies and not binding_is_current:
            blocker_codes.append("TYPED_ARTIFACT_BINDING_REQUIRED")
            if binding is not None:
                blocker_codes.append("WORK_NODE_INPUT_BINDING_STALE")
            status = "TYPED_ARTIFACT_BINDING_REQUIRED"
            input_status = "DEPENDENCY_BINDING_REQUIRED"
        elif dependencies and binding is not None:
            passport_admission = dict(binding["dataset_passport_admission"])
            binding_blockers = list(binding["validation_receipt"]["blocker_codes"])
            admission_blockers: list[str] = []
            if passport_admission["status"] != "NOT_REQUIRED":
                admission_blockers.append(
                    "DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED"
                )
            elif constraints:
                admission_blockers.append(
                    "DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED"
                    if passport_required
                    else "EXECUTION_CONSTRAINTS_UNRESOLVED"
                )
            if binding["binding_status"] == "BLOCKED":
                blocker_codes.extend(binding_blockers)
                blocker_codes.extend(
                    code for code in admission_blockers if code not in blocker_codes
                )
                status = "BLOCKED"
                input_status = "BLOCKED"
            elif admission_blockers:
                blocker_codes.extend(admission_blockers)
                status = "BLOCKED"
                input_status = "BLOCKED"
            else:
                if any(
                    node.work_node_id in candidate.dependencies
                    for candidate in plan.nodes
                ):
                    blocker_codes.append("DEPENDENT_VERIFIER_MUST_BE_LEAF")
                try:
                    if io_contract is None:
                        raise DependentInvocationError(
                            "DEPENDENT_INVOCATION_UNTRUSTED"
                        )
                    dependent_registration = self._dependent_invocations.resolve(
                        capability_id=node.capability_id,
                        capability_version=node.capability_version,
                        adapter=str(node.adapter),
                        io_contract=io_contract,
                        terminal_protocol=str(io_contract["terminal_protocol"]),
                    )
                except DependentInvocationError as error:
                    blocker_codes.append(error.code)
                if dependent_registration is not None:
                    _validate_dependent_descriptor(node=node, descriptor=descriptor)
                if blocker_codes:
                    status = "BLOCKED"
                    input_status = "BLOCKED"
                else:
                    status = "READY_FOR_DEPENDENT_EXECUTION"
                    input_status = "DEPENDENCY_INPUTS_BOUND"
        elif constraints:
            blocker_codes.append(
                "DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED"
                if passport_required
                else "EXECUTION_CONSTRAINTS_UNRESOLVED"
            )
            status = "BLOCKED"
            input_status = "BLOCKED"
        else:
            status = "READY_FOR_ROOT_EXECUTION"
            input_status = "ROOT_EXTERNAL_INPUTS"

        completed_dependency_ids = [
            dependency_id
            for dependency_id in node.dependencies
            if dependency_id in runtime.completed_dependencies
        ]
        disposition_identity = {
            "completed_dependency_work_node_ids": completed_dependency_ids,
            "status": input_status,
        }
        input_disposition = {
            "input_disposition_id": (
                "input_disposition_"
                f"{_sha256(disposition_identity)[:16]}"
            ),
            **disposition_identity,
        }
        authorization_input_disposition = input_disposition
        if retrying and dependencies:
            authorization_identity = {
                "completed_dependency_work_node_ids": completed_dependency_ids,
                "status": "DEPENDENCY_INPUTS_BOUND",
            }
            authorization_input_disposition = {
                "input_disposition_id": (
                    "input_disposition_"
                    f"{_sha256(authorization_identity)[:16]}"
                ),
                **authorization_identity,
            }
        event_head = history.events[-1] if history.events else None
        normalized_retry_authorization = self._validate_retry_authorization(
            state=state,
            plan=plan,
            node=node,
            runtime=runtime,
            event_head=event_head,
            retry_authorization=retry_authorization,
            scope_binding=scope_binding,
            input_disposition=authorization_input_disposition,
        )
        payload: dict[str, Any] = {
            "schema_version": (
                "3.0.0"
                if status == "READY_FOR_DEPENDENT_EXECUTION"
                else "2.0.0" if binding_is_current else "1.0.0"
            ),
            "execution_release_id": "",
            "status": status,
            "blocker_codes": blocker_codes,
            "task_id": plan.task_id,
            "plan_id": plan.plan_id,
            "plan_version": plan.plan_version,
            "plan_artifact": snapshot.current_plan_artifact,
            "lineage_plan_ids": list(snapshot.lineage_plan_ids),
            "execution_event_count": len(history.events),
            "execution_event_head_id": (
                event_head.event_id if event_head is not None else None
            ),
            "execution_event_head_sha256": (
                _sha256(event_head.to_dict()) if event_head is not None else None
            ),
            "work_node_id": node.work_node_id,
            "work_node_sha256": _work_node_sha256(plan, node),
            "capability_id": node.capability_id,
            "capability_version": node.capability_version,
            "adapter": adapter,
            "capability_registry_sha256": self._capabilities.registry_sha256,
            "analysis_workflow_registry_sha256": _workflow_registry_sha256(
                self._workflows
            ),
            "scope_binding": scope_binding,
            "attempt_number_to_claim": runtime.attempt_count + 1,
            "dependency_completion_artifacts": dependencies,
            "input_types": list(node.input_types),
            "output_types": list(node.output_types),
            "execution_constraints": list(constraints),
            "dataset_passport_admission": passport_admission,
            "input_disposition": input_disposition,
            "retry_authorization": normalized_retry_authorization,
        }
        if binding_is_current:
            if binding is None or binding_artifact is None or io_contract is None:
                raise CoordinatorExecutionError(
                    "INPUT_BINDING_UNTRUSTED",
                    "The current binding preview omitted its frozen authority",
                )
            payload.update(
                {
                    "work_node_input_binding_id": binding[
                        "work_node_input_binding_id"
                    ],
                    "work_node_input_binding_artifact": binding_artifact,
                    "io_contract_id": io_contract["io_contract_id"],
                    "io_contract_version": io_contract["io_contract_version"],
                    "io_contract_sha256": io_contract["io_contract_sha256"],
                    "terminal_protocol": io_contract["terminal_protocol"],
                    "dependent_execution_enabled": (
                        status == "READY_FOR_DEPENDENT_EXECUTION"
                    ),
                }
            )
        if status == "READY_FOR_DEPENDENT_EXECUTION":
            if dependent_registration is None:
                raise CoordinatorExecutionError(
                    "DEPENDENT_INVOCATION_UNTRUSTED",
                    "Executable dependent release omitted its registration",
                )
            payload.update(
                {
                    "dependent_invocation_registry_sha256": (
                        self._dependent_invocations.registry_sha256
                    ),
                    "invocation_registration_id": (
                        dependent_registration.registration_id
                    ),
                    "invocation_registration_sha256": (
                        dependent_registration.registration_sha256
                    ),
                    "invocation_kind": dependent_registration.invocation_kind,
                    "result_artifact_type": (
                        dependent_registration.result_artifact_type
                    ),
                    "result_schema_version": (
                        dependent_registration.result_schema_version
                    ),
                    "requires_leaf": dependent_registration.requires_leaf,
                }
            )
        payload["execution_release_id"] = (
            "execution_release_" f"{_sha256(payload)[:16]}"
        )
        self._validate_release(payload)
        validate_execution_release_identity(payload)
        return payload

    def build_input_binding_candidate(
        self,
        *,
        state: ControlState,
        work_node_id: str,
        retry_authorization: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build one current dependent-input candidate without persisting it."""

        snapshot = self.resolve(state=state)
        plan = snapshot.current_plan
        nodes = [node for node in plan.nodes if node.work_node_id == work_node_id]
        if len(nodes) != 1 or not nodes[0].dependencies:
            raise CoordinatorExecutionError(
                "DEPENDENT_WORK_NODE_REQUIRED",
                "M4c input binding requires one dependent WorkNode",
            )
        node = nodes[0]
        history = snapshot.current_history
        runtime = history.state.node(work_node_id)
        retrying = runtime.status is WorkNodeRuntimeStatus.FAILED_RETRYABLE
        if (
            runtime.status
            not in {
                WorkNodeRuntimeStatus.READY,
                WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            }
            or not runtime.can_execute
            or retrying != (retry_authorization is not None)
        ):
            raise CoordinatorExecutionError(
                "WORK_NODE_NOT_READY",
                "Only a READY dependent WorkNode or an explicitly authorized retry can receive an input binding",
            )
        try:
            _, input_bindings = self._binding_components()
            scope_binding = build_work_node_scope_binding(
                snapshot.approved_scope,
                plan=plan,
                node=node,
            )
            candidate = input_bindings.build(
                snapshot=snapshot,
                consumer_node=node,
                scope_binding=scope_binding,
            )
            if retrying:
                event_head = history.events[-1] if history.events else None
                completed_dependency_ids = [
                    dependency_id
                    for dependency_id in node.dependencies
                    if dependency_id in runtime.completed_dependencies
                ]
                disposition_identity = {
                    "completed_dependency_work_node_ids": completed_dependency_ids,
                    "status": "DEPENDENCY_INPUTS_BOUND",
                }
                input_disposition = {
                    "input_disposition_id": (
                        "input_disposition_"
                        f"{_sha256(disposition_identity)[:16]}"
                    ),
                    **disposition_identity,
                }
                self._validate_retry_authorization(
                    state=state,
                    plan=plan,
                    node=node,
                    runtime=runtime,
                    event_head=event_head,
                    retry_authorization=retry_authorization,
                    scope_binding=scope_binding,
                    input_disposition=input_disposition,
                )
            return candidate
        except PlanScopeBindingError as error:
            raise CoordinatorExecutionError(
                "WORK_NODE_SCOPE_UNTRUSTED",
                "The dependent WorkNode is not admitted by the exact scope",
            ) from error
        except WorkNodeInputBindingError as error:
            raise CoordinatorExecutionError(error.code, str(error)) from error

    def _binding_components(
        self,
    ) -> tuple[WorkNodeIOContractCatalog, WorkNodeInputBindingBuilder]:
        """Load M4c metadata only after a dependent frontier is selected."""

        try:
            if self._io_contracts is None:
                self._io_contracts = WorkNodeIOContractCatalog(self._capabilities)
            if self._input_bindings is None:
                self._input_bindings = WorkNodeInputBindingBuilder(
                    self._root,
                    capability_registry=self._capabilities,
                    io_catalog=self._io_contracts,
                )
        except WorkNodeInputBindingError as error:
            raise CoordinatorExecutionError(error.code, str(error)) from error
        return self._io_contracts, self._input_bindings

    def _latest_bound_input_binding(
        self,
        *,
        state: ControlState,
        work_node_id: str,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        intents = {event.event_id: event for event in state.events}
        matches: list[ControlEvent] = []
        for event in state.events:
            if (
                event.event_kind is ControlEventKind.ACTION_BINDING
                and event.child_result_type == "work_node_input_binding"
            ):
                intent = intents.get(str(event.source_action_intent_event_id))
                if (
                    intent is not None
                    and intent.action_type
                    is ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS
                    and intent.work_node_id == work_node_id
                ):
                    matches.append(event)
        if not matches:
            return None, None
        event = matches[-1]
        if event.child_artifact is None or event.child_result_id is None:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "The control-bound input binding omitted its identity",
            )
        binding, artifact = self._input_binding_store.load(
            task_id=state.session.task_id,
            binding_id=event.child_result_id,
        )
        if artifact != event.child_artifact:
            raise WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "The control binding differs from the immutable input binding",
            )
        return binding, artifact

    def _validate_retry_authorization(
        self,
        *,
        state: ControlState,
        plan: ResearchPlanGraph,
        node: WorkNode,
        runtime: Any,
        event_head: Any,
        retry_authorization: Mapping[str, Any] | None,
        scope_binding: Mapping[str, Any],
        input_disposition: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if retry_authorization is None:
            return None
        required = {
            "prior_outcome_id",
            "prior_outcome_artifact",
            "retry_decision_id",
            "retry_decision_artifact",
            "failed_work_node_event_id",
            "failed_work_node_event_sha256",
        }
        authorization = dict(retry_authorization)
        if set(authorization) != required or event_head is None:
            raise CoordinatorExecutionError(
                "RETRY_AUTHORIZATION_UNTRUSTED",
                "Retry authorization fields or failed event are absent",
            )
        outcome_artifact = authorization["prior_outcome_artifact"]
        decision_artifact = authorization["retry_decision_artifact"]
        if not isinstance(outcome_artifact, Mapping) or not isinstance(
            decision_artifact, Mapping
        ):
            raise CoordinatorExecutionError(
                "RETRY_AUTHORIZATION_UNTRUSTED",
                "Retry authorization Artifacts are invalid",
            )
        outcome = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=outcome_artifact,
        )
        decision = self._control.verify_child_artifact(
            task_id=state.session.task_id,
            artifact=decision_artifact,
        )
        bound = any(
            event.event_kind is ControlEventKind.ACTION_BINDING
            and event.child_result_type == "research_task_action_outcome"
            and event.child_result_id == authorization["prior_outcome_id"]
            and event.child_artifact == dict(outcome_artifact)
            for event in state.events
        )
        if (
            not bound
            or outcome.get("action_outcome_id")
            != authorization["prior_outcome_id"]
            or outcome.get("outcome_class") != "RETRY_AUTHORIZED"
            or outcome.get("plan_id") != plan.plan_id
            or outcome.get("work_node_id") != node.work_node_id
            or outcome.get("attempt_number") != runtime.attempt_count
            or outcome.get("source_work_node_event_id") != event_head.event_id
            or outcome.get("source_work_node_event_sha256")
            != _sha256(event_head.to_dict())
            or outcome.get("retry_decision_id")
            != authorization["retry_decision_id"]
            or outcome.get("retry_decision_artifact")
            != dict(decision_artifact)
            or decision.get("retry_decision_id")
            != authorization["retry_decision_id"]
            or decision.get("decision") != "RETRY_UNCHANGED_WORK_NODE"
            or outcome.get("prior_outcome_id")
            != decision.get("failed_action_outcome_id")
            or event_head.event_type.value != "EXECUTION_FAILED"
            or decision.get("task_id") != plan.task_id
            or decision.get("plan_id") != plan.plan_id
            or decision.get("work_node_id") != node.work_node_id
            or decision.get("failed_attempt_number") != runtime.attempt_count
            or decision.get("retry_attempt_number") != runtime.attempt_count + 1
            or decision.get("source_work_node_sha256")
            != _work_node_sha256(plan, node)
            or decision.get("source_capability_id") != node.capability_id
            or decision.get("source_capability_version")
            != node.capability_version
            or decision.get("source_scope_binding") != dict(scope_binding)
            or decision.get("source_input_disposition_id")
            != input_disposition["input_disposition_id"]
            or authorization["failed_work_node_event_id"]
            != event_head.event_id
            or authorization["failed_work_node_event_sha256"]
            != _sha256(event_head.to_dict())
            or decision.get("failed_work_node_event_id") != event_head.event_id
            or decision.get("failed_work_node_event_sha256")
            != _sha256(event_head.to_dict())
        ):
            raise CoordinatorExecutionError(
                "RETRY_AUTHORIZATION_UNTRUSTED",
                "Retry authorization differs from its bound failure, decision, scope, or inputs",
            )
        return authorization

    def _resolve_unique_lineage(
        self,
        *,
        task_id: str,
        root_plan_id: str,
        expected_series_id: str,
    ) -> tuple[ResearchPlanGraph, ...]:
        with self._plans.lineage_read_lock(task_id=task_id):
            plans = self._plans.plans(task_id=task_id)
            roots = [
                plan
                for plan in plans
                if plan.plan_id == root_plan_id and plan.parent_plan_id is None
            ]
            if len(roots) != 1:
                raise CoordinatorExecutionError(
                    "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                    "The approved root Plan is absent or duplicated",
                )
            lineage = [roots[0]]
            seen = {root_plan_id}
            while True:
                parent = lineage[-1]
                children = [
                    plan
                    for plan in plans
                    if plan.parent_plan_id == parent.plan_id
                    and plan.parent_plan_version == parent.plan_version
                ]
                if not children:
                    break
                if len(children) != 1 or children[0].plan_id in seen:
                    raise CoordinatorExecutionError(
                        "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                        "The approved Plan lineage is branched or cyclic",
                    )
                lineage.append(children[0])
                seen.add(children[0].plan_id)
            for index, plan in enumerate(lineage):
                expected_series = (
                    plan.plan_series_id
                    or derive_root_plan_series_id(
                        task_id=task_id,
                        root_plan_id=root_plan_id,
                    )
                )
                if expected_series != expected_series_id:
                    raise CoordinatorExecutionError(
                        "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                        "A Plan descendant belongs to a different series",
                    )
                if index < len(lineage) - 1 and not self._plans.is_superseded(
                    task_id=task_id,
                    plan_id=plan.plan_id,
                ):
                    raise CoordinatorExecutionError(
                        "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                        "A non-leaf Plan is not marked superseded by its descendant",
                    )
            if self._plans.is_superseded(
                task_id=task_id,
                plan_id=lineage[-1].plan_id,
            ):
                raise CoordinatorExecutionError(
                    "PLAN_LINEAGE_HEAD_AMBIGUOUS",
                    "The selected current Plan leaf is superseded",
                )
            return tuple(lineage)

    def _validate_release(self, payload: Mapping[str, Any]) -> None:
        _validate_release_schema(self._schema_path, payload)


class WorkNodeExecutionReleaseStore:
    """Persist and replay-verify content-addressed execution releases."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_path = (
            resource_root()
            / "schemas"
            / "work_node_execution_release.schema.json"
        )

    def persist(self, release: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(release)
        _validate_release_schema(self._schema_path, payload)
        validate_execution_release_identity(payload)
        task_id = str(payload["task_id"])
        release_id = str(payload["execution_release_id"])
        _validate_release_path_identity(task_id, release_id)
        content = _canonical_release_bytes(payload)
        _reject_release_credentials(content)
        task_root = self._root / task_id
        _assert_private_directory(task_root, "task root")
        releases_root = task_root / "execution_releases"
        releases_root_existed = releases_root.exists()
        try:
            releases_root.mkdir(mode=0o700, exist_ok=True)
            if not releases_root_existed:
                os.chmod(releases_root, 0o700)
        except OSError as error:
            raise CoordinatorExecutionError(
                "EXECUTION_RELEASE_STORAGE_UNSAFE",
                "Cannot create the execution-release root",
            ) from error
        _assert_private_directory(releases_root, "execution-release root")
        target = releases_root / release_id
        with FileLock(
            releases_root / ".execution_releases.lock",
            error_type=CoordinatorExecutionError,
            invalid_lock_message="The execution-release lock is unsafe",
        ):
            if target.exists():
                stored, reference = self.load(
                    task_id=task_id,
                    execution_release_id=release_id,
                )
                if stored != payload:
                    raise CoordinatorExecutionError(
                        "EXECUTION_RELEASE_ID_COLLISION",
                        "The execution release ID already binds different content",
                    )
                return reference
            staging = Path(
                tempfile.mkdtemp(prefix=".release_staging_", dir=releases_root)
            )
            os.chmod(staging, 0o700)
            try:
                write_private(
                    staging / "work_node_execution_release.json",
                    content,
                )
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(releases_root)
            except CoordinatorExecutionError:
                raise
            except OSError as error:
                raise CoordinatorExecutionError(
                    "EXECUTION_RELEASE_PERSISTENCE_FAILED",
                    "Cannot atomically persist the execution release",
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return artifact_reference(
            artifact_type="work_node_execution_release",
            relative_path=(target / "work_node_execution_release.json")
            .relative_to(self._root)
            .as_posix(),
            content=content,
        )

    def load(
        self,
        *,
        task_id: str,
        execution_release_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        _validate_release_path_identity(task_id, execution_release_id)
        task_root = self._root / task_id
        _assert_private_directory(task_root, "task root")
        releases_root = task_root / "execution_releases"
        _assert_private_directory(releases_root, "execution-release root")
        target = releases_root / execution_release_id
        _assert_private_directory(target, "execution release bundle")
        try:
            names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise CoordinatorExecutionError(
                "EXECUTION_RELEASE_UNTRUSTED",
                "Cannot enumerate the execution release bundle",
            ) from error
        if names != {"work_node_execution_release.json"}:
            raise CoordinatorExecutionError(
                "EXECUTION_RELEASE_UNTRUSTED",
                "The execution release bundle has unexpected files",
            )
        path = target / "work_node_execution_release.json"
        _assert_private_regular_file(path, "execution release")
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CoordinatorExecutionError(
                "EXECUTION_RELEASE_UNTRUSTED",
                "Cannot read the execution release",
            ) from error
        if not isinstance(payload, dict) or content != _canonical_release_bytes(payload):
            raise CoordinatorExecutionError(
                "EXECUTION_RELEASE_UNTRUSTED",
                "The execution release is not canonical JSON",
            )
        _reject_release_credentials(content)
        _validate_release_schema(self._schema_path, payload)
        validate_execution_release_identity(payload)
        if (
            payload["task_id"] != task_id
            or payload["execution_release_id"] != execution_release_id
        ):
            raise CoordinatorExecutionError(
                "EXECUTION_RELEASE_UNTRUSTED",
                "The execution release identity differs from its path",
            )
        return payload, artifact_reference(
            artifact_type="work_node_execution_release",
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )


def validate_execution_release_identity(payload: Mapping[str, Any]) -> None:
    """Recompute the content-derived release identity."""

    identity = dict(payload)
    stored_id = identity.get("execution_release_id")
    identity["execution_release_id"] = ""
    expected = "execution_release_" f"{_sha256(identity)[:16]}"
    if stored_id != expected:
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_IDENTITY_MISMATCH",
            "The WorkNode execution release identity failed deterministic replay",
        )


def _validate_release_schema(
    schema_path: Path,
    payload: Mapping[str, Any],
) -> None:
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(dict(payload))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, SchemaError) as error:
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_SCHEMA_UNAVAILABLE",
            "The WorkNode execution release Schema cannot be loaded",
        ) from error
    except ValidationError as error:
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_INVALID",
            f"The WorkNode execution release is invalid: {error.message}",
        ) from error


def _validate_release_path_identity(task_id: str, release_id: str) -> None:
    if (
        not _TASK_ID_PATTERN.fullmatch(task_id)
        or ".." in task_id
        or not _RELEASE_ID_PATTERN.fullmatch(release_id)
    ):
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_IDENTITY_INVALID",
            "The execution release path identity is invalid",
        )


def _canonical_release_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return canonical_json_bytes(
            payload,
            error_type=ValueError,
            error_message="Cannot canonicalize execution release",
        )
    except ValueError as error:
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_INVALID",
            "Cannot canonicalize execution release",
        ) from error


def _reject_release_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=CoordinatorExecutionError,
        invalid_json_message="The execution release is not valid JSON",
        sensitive_field_message="The execution release contains a credential field",
        nesting_message="The execution release nesting is too deep",
    )


def _assert_private_directory(path: Path, label: str) -> None:
    if path.is_symlink():
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_STORAGE_UNSAFE",
            f"The {label} cannot be a symlink",
        )
    try:
        metadata = path.stat()
    except OSError as error:
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_STORAGE_UNSAFE",
            f"The {label} is absent",
        ) from error
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_STORAGE_UNSAFE",
            f"The {label} is not a private directory",
        )


def _assert_private_regular_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_STORAGE_UNSAFE",
            f"The {label} cannot be a symlink",
        )
    try:
        metadata = path.stat()
    except OSError as error:
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_STORAGE_UNSAFE",
            f"The {label} is absent",
        ) from error
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise CoordinatorExecutionError(
            "EXECUTION_RELEASE_STORAGE_UNSAFE",
            f"The {label} is not a private regular file",
        )


def _bootstrap_binding(
    state: ControlState,
    action: ControlAction,
) -> ControlEvent | None:
    pending: ControlEvent | None = None
    bindings: dict[ControlAction, ControlEvent] = {}
    for event in state.events:
        if event.event_kind is ControlEventKind.ACTION_INTENT:
            pending = event
        elif event.event_kind is ControlEventKind.ACTION_BINDING and pending is not None:
            if pending.action_type in _BOOTSTRAP_ACTIONS:
                bindings[pending.action_type] = event
            pending = None
        if len(bindings) == len(_BOOTSTRAP_ACTIONS):
            break
    return bindings.get(action)


def _required_artifact(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise CoordinatorExecutionError(
            "FOCUSED_PLAN_BINDING_MISMATCH",
            "The focused Plan binding omitted its Artifact",
        )
    return dict(value)


def _dependency_completion_artifacts(
    *,
    node: WorkNode,
    history: LockedPlanHistory,
) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for dependency_id in node.dependencies:
        dependency = history.state.node(dependency_id)
        if dependency.status is not WorkNodeRuntimeStatus.COMPLETED:
            continue
        if dependency.completion_artifact is None:
            raise CoordinatorExecutionError(
                "DEPENDENCY_COMPLETION_UNTRUSTED",
                "A completed dependency omitted its WorkNodeCompletion Artifact",
            )
        artifacts.append(dependency.completion_artifact.to_dict())
    return artifacts


def _validate_dependent_descriptor(*, node: WorkNode, descriptor: Any) -> None:
    """Reject any post-approval drift before a dependent factory can be selected."""

    if (
        node.capability_class != descriptor.capability_class
        or node.maturity != descriptor.maturity.value
        or node.execution_mode != descriptor.execution_mode.value
        or node.adapter != descriptor.adapter
        or node.workflow != descriptor.workflow
        or node.input_types != descriptor.input_types
        or node.output_types != descriptor.output_types
        or node.prerequisites != descriptor.prerequisites
        or node.validator_ids != descriptor.validator_ids
        or node.guardrail_ids != descriptor.guardrail_ids
        or node.network_required != descriptor.network_required
        or node.approval_status != "APPROVED"
        or (
            descriptor.maturity.value == "EXPERIMENTAL"
            and node.requires_experimental_approval is False
        )
    ):
        raise CoordinatorExecutionError(
            "DEPENDENT_WORK_NODE_APPROVAL_UNTRUSTED",
            "The dependent WorkNode no longer matches its approved Capability metadata",
        )


def _work_node_sha256(plan: ResearchPlanGraph, node: WorkNode) -> str:
    serialized = [
        item
        for item in plan.to_dict()["nodes"]
        if item["work_node_id"] == node.work_node_id
    ]
    if len(serialized) != 1:
        raise CoordinatorExecutionError(
            "WORK_NODE_NOT_UNIQUE",
            "The WorkNode cannot be serialized uniquely",
        )
    return work_node_sha256(
        node,
        plan_schema_version=plan.schema_version,
    )


def _workflow_registry_sha256(registry: AnalysisWorkflowRegistry) -> str:
    registrations = []
    for cli_name in registry.cli_names():
        item = registry.by_cli_name(cli_name)
        registrations.append(
            {
                "adapter": item.adapter,
                "capability_id": item.capability_id,
                "capability_version": item.capability_version,
                "cli_name": item.cli_name,
                "workflow_id": item.workflow_id,
                "workflow_version": item.workflow_version,
            }
        )
    return _sha256(registrations)


def _sha256(payload: object) -> str:
    if not isinstance(payload, Mapping | list):
        raise TypeError("Canonical hash payload must be a JSON object or array")
    try:
        content = canonical_json_bytes(
            payload,
            error_type=ValueError,
            error_message="Cannot canonicalize M4b execution identity",
        )
    except ValueError as error:
        raise CoordinatorExecutionError(
            "M4B_IDENTITY_NOT_CANONICAL",
            "Cannot canonicalize M4b execution identity",
        ) from error
    return hashlib.sha256(content).hexdigest()
