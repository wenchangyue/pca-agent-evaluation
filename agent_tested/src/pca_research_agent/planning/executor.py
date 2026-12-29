"""Execute one READY WorkNode through the registered workflow adapter."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pca_research_agent.analysis import recipe_runner
from pca_research_agent.analysis.dataset_passport import (
    DatasetAdmissionBlocked,
    require_native_recipe_admission,
)
from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.execution_constraints import (
    blocking_execution_constraints,
    capability_execution_scope,
    execution_constraint_block_message,
)
from pca_research_agent.planning.dependent_protocol import (
    DependentProtocolError,
    DependentProtocolStore,
    build_dependent_attempt_context,
    build_terminal_record,
    validate_context_predecessor,
)
from pca_research_agent.planning.models import (
    PlanStatus,
    ResearchPlanGraph,
    WorkNodeStatus,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionState,
    PlanExecutionStore,
    WorkNodeEvent,
    WorkNodeRuntimeState,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.store import ResearchPlanStore

if TYPE_CHECKING:
    from pca_research_agent.coordinator.dependent_invocation import (
        DependentWorkNodeInvocationRegistry,
    )
    from pca_research_agent.coordinator.execution import WorkNodeExecutionReleaseBuilder
    from pca_research_agent.coordinator.models import ControlState


class AnalysisPlanExecutionError(PlanExecutionError):
    """Raised when a persisted plan cannot safely release a workflow."""

    def __init__(self, message: str, *, code: str = "ANALYSIS_PLAN_EXECUTION_ERROR") -> None:
        super().__init__(message)
        self.code = code


class AnalysisPlanExecutor:
    def __init__(
        self,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        capability_registry: CapabilityRegistry | None = None,
        dependent_invocation_registry: DependentWorkNodeInvocationRegistry | None = None,
        dependent_release_builder_factory: (
            Callable[[Path], WorkNodeExecutionReleaseBuilder] | None
        ) = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        from pca_research_agent.coordinator.dependent_invocation import (
            DependentWorkNodeInvocationRegistry,
        )

        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry()
        if capability_registry is not None:
            self._capability_registry = capability_registry
        elif workflow_registry is not None and callable(
            getattr(workflow_registry, "capabilities", None)
        ):
            raise AnalysisPlanExecutionError(
                "A custom workflow registry with Capability authority requires an explicit "
                "capability_registry"
            )
        else:
            self._capability_registry = CapabilityRegistry()
        self._dependent_invocations = (
            dependent_invocation_registry or DependentWorkNodeInvocationRegistry()
        )
        self._dependent_release_builder_factory = dependent_release_builder_factory
        self._now = now

    def _execution_store(self, runs_root: Path) -> PlanExecutionStore:
        kwargs: dict[str, Any] = {
            "capability_registry": self._capability_registry,
            "workflow_registry": self._workflow_registry,
        }
        if self._now is not None:
            kwargs["now"] = self._now
        return PlanExecutionStore(runs_root, **kwargs)

    def execute(
        self,
        *,
        runs_root: Path,
        task_id: str,
        plan_id: str,
        work_node_id: str,
        delivery_scope_contract_id: str | None = None,
    ) -> Mapping[str, Any]:
        plan = ResearchPlanStore(runs_root).load(
            task_id=task_id,
            plan_id=plan_id,
        )
        if plan.status is not PlanStatus.READY or not plan.can_execute:
            raise AnalysisPlanExecutionError("ResearchPlanGraph is not executable")
        matches = [item for item in plan.nodes if item.work_node_id == work_node_id]
        if len(matches) != 1:
            raise AnalysisPlanExecutionError("WorkNode is absent or duplicated")
        node = matches[0]
        if node.status is not WorkNodeStatus.READY:
            raise AnalysisPlanExecutionError("WorkNode is not READY")
        registration = self._workflow_registry.by_capability(
            node.capability_id,
            node.capability_version,
        )
        if (
            registration.workflow_id != node.capability_id
            or registration.workflow_version != node.capability_version
        ):
            raise AnalysisPlanExecutionError(
                "WorkNode capability does not match its workflow registration"
            )
        descriptors = [
            item
            for item in self._capability_registry.capabilities()
            if item.capability_id == node.capability_id and item.version == node.capability_version
        ]
        if len(descriptors) != 1:
            raise AnalysisPlanExecutionError(
                "WorkNode capability descriptor is absent or duplicated"
            )
        descriptor = descriptors[0]
        execution_scope = capability_execution_scope(
            capability_class=descriptor.capability_class,
            network_required=descriptor.network_required,
            resource_ids=descriptor.resource_ids,
        )
        execution_constraints = blocking_execution_constraints(
            (),
            is_data_analysis=execution_scope.is_data_analysis,
            requires_download=execution_scope.requires_data_download,
            uses_registered_dataset=execution_scope.uses_registered_dataset,
        )
        if execution_constraints:
            raise AnalysisPlanExecutionError(
                execution_constraint_block_message(execution_constraints)
            )
        execution_store = self._execution_store(runs_root)
        try:
            started, _ = execution_store.start_attempt(
                plan=plan,
                work_node_id=node.work_node_id,
                delivery_scope_contract_id=delivery_scope_contract_id,
            )
        except PlanExecutionError as error:
            raise AnalysisPlanExecutionError(str(error)) from error
        try:
            workflow = registration.factory()
            manifest = workflow.run(
                task_id=task_id,
                runs_root=runs_root,
                plan_context={
                    "plan_id": plan.plan_id,
                    "plan_version": str(plan.plan_version),
                    "work_node_id": node.work_node_id,
                    "question_node_id": node.question_node_id,
                    "capability_id": node.capability_id,
                    "capability_version": node.capability_version,
                },
            )
            if not isinstance(manifest, Mapping):
                raise AnalysisPlanExecutionError(
                    "Registered workflow did not return a stage manifest object"
                )
            execution_store.record_execution_succeeded(
                plan=plan,
                work_node_id=node.work_node_id,
                attempt_id=started.attempt_id,
                stage_manifest=manifest,
            )
            return manifest
        except Exception as error:
            self._record_failure_if_running(
                execution_store=execution_store,
                plan=plan,
                work_node_id=node.work_node_id,
                attempt_id=started.attempt_id,
                error=error,
            )
            if isinstance(error, AnalysisPlanExecutionError):
                raise
            raise AnalysisPlanExecutionError(
                f"WorkNode execution failed: {type(error).__name__}: {error}"
            ) from error

    def execute_recipe(
        self,
        *,
        runs_root: Path,
        task_id: str,
        plan_id: str,
        work_node_id: str,
        decomposition_bundle_id: str,
        method: str,
        parameters: dict,
        inputs: dict,
        statistical_unit: str,
    ) -> Mapping[str, Any]:
        """Run an admitted recipe under the native lineage and attempt authority."""
        from pca_research_agent.coordinator.input_binding import WorkNodeInputBindingError
        from pca_research_agent.decomposition.execution_constraints import (
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
            DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
        )

        root = runs_root.expanduser().resolve()
        store = ResearchPlanStore(root)
        with store.lineage_lock(task_id=task_id):
            # Freeze caller-owned objects so the request matches the admitted binding.
            parameters, inputs = copy.deepcopy((parameters, inputs))
            try:
                plan = store.load(task_id=task_id, plan_id=plan_id)
                matches = [item for item in plan.nodes if item.work_node_id == work_node_id]
                if len(matches) != 1 or matches[0].capability_id != f"pca.recipe.{method}":
                    raise ValueError("WorkNode capability does not match the requested recipe")
                if method == "survival_cox":
                    from pca_research_agent.decomposition.intake_grounding import endpoint_mismatch
                    from pca_research_agent.decomposition.store import TaskDecompositionBundleStore

                    bundle = TaskDecompositionBundleStore(root).load(
                        task_id=task_id, decomposition_bundle_id=decomposition_bundle_id)
                    values = bundle.question_graph["intent"]["context"]["clinical_endpoint"]["values"]
                    mismatch = endpoint_mismatch(
                        [parameters.get("endpoint", "")], " ".join(values),
                        source="plan clinical_endpoint")
                    if mismatch:
                        raise AnalysisPlanExecutionError(mismatch, code="HOST_REPAIR")
                assessment = require_native_recipe_admission(
                    runs_root=root, task_id=task_id, plan_id=plan_id,
                    work_node_id=work_node_id, decomposition_bundle_id=decomposition_bundle_id,
                    method=method, parameters=parameters, inputs=inputs,
                    statistical_unit=statistical_unit,
                )
            except DatasetAdmissionBlocked as error:
                blocked = AnalysisPlanExecutionError(str(error), code="DATASET_ADMISSION_BLOCKED")
                blocked.assessment = error.assessment
                raise blocked from error
            except (ValueError, WorkNodeInputBindingError) as error:
                raise AnalysisPlanExecutionError(str(error), code="RECIPE_SOURCE_INVALID") from error
            plan = store.load(task_id=task_id, plan_id=plan_id)
            node = next(item for item in plan.nodes if item.work_node_id == work_node_id)
            registration = self._workflow_registry.by_capability(
                node.capability_id,
                node.capability_version,
            )
            if (
                registration.workflow_id != node.capability_id
                or registration.workflow_version != node.capability_version
            ):
                raise AnalysisPlanExecutionError(
                    "WorkNode capability does not match its workflow registration"
                )
            descriptors = [
                item
                for item in self._capability_registry.capabilities()
                if item.capability_id == node.capability_id and item.version == node.capability_version
            ]
            if len(descriptors) != 1:
                raise AnalysisPlanExecutionError(
                    "WorkNode capability descriptor is absent or duplicated"
                )
            descriptor = descriptors[0]
            execution_scope = capability_execution_scope(
                capability_class=descriptor.capability_class,
                network_required=descriptor.network_required,
                resource_ids=descriptor.resource_ids,
            )
            execution_constraints = blocking_execution_constraints(
                (),
                is_data_analysis=execution_scope.is_data_analysis,
                requires_download=execution_scope.requires_data_download,
                uses_registered_dataset=execution_scope.uses_registered_dataset,
            )
            if assessment["passport_verified"] is True:
                passport_prerequisites = {
                    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
                }
                execution_constraints = tuple(
                    code for code in execution_constraints
                    if code not in passport_prerequisites
                )
            if execution_constraints:
                raise AnalysisPlanExecutionError(
                    execution_constraint_block_message(execution_constraints)
                )
            execution_store = self._execution_store(root)
            try:
                started, _ = execution_store.start_attempt(plan=plan, work_node_id=work_node_id)
            except PlanExecutionError as error:
                raise AnalysisPlanExecutionError(str(error)) from error
            analysis_id = "analysis_" + hashlib.sha256(started.attempt_id.encode()).hexdigest()[:16]
            analysis_dir = root / task_id / "analyses" / analysis_id
            output_dir = analysis_dir / "outputs"
            try:
                analysis_dir.mkdir(parents=True, exist_ok=False)
                request_path = analysis_dir / "request.json"
                request_path.write_text(json.dumps({
                    "method": method, "parameters": parameters,
                    "inputs": {role: str((root / item["artifact"]["relative_path"]).resolve())
                               for role, item in inputs.items()},
                }), encoding="utf-8")
                completed = recipe_runner.run_recipe_kernel(request_path, output_dir)
                if completed.returncode != 0:
                    raise ValueError(f"R kernel exited with status {completed.returncode}: "
                                     f"{completed.stderr}")
                result = json.loads((output_dir / "result.json").read_text(encoding="utf-8"))
                if result.get("status") != "SCIENTIFIC_REVIEW_REQUIRED":
                    raise ValueError("R kernel did not return SCIENTIFIC_REVIEW_REQUIRED")
                manifest = {
                    "schema_version": "recipe_stage_manifest.v1",
                    "task_id": task_id, "analysis_id": analysis_id,
                    "workflow_id": node.capability_id,
                    "workflow_version": node.capability_version,
                    "status": result["status"], "result_status": result["status"],
                    "plan_context": {
                        "plan_id": plan.plan_id, "plan_version": str(plan.plan_version),
                        "work_node_id": node.work_node_id,
                        "question_node_id": node.question_node_id,
                        "capability_id": node.capability_id,
                        "capability_version": node.capability_version,
                    },
                    "method": method,
                    "recipe_sha256": assessment["binding"]["recipe_sha256"],
                    "admission_binding_sha256": assessment["binding_sha256"],
                    "admission_binding": assessment["binding"],
                    "admission_decision": assessment["decision"],
                    "inputs": {role: item["sha256"]
                               for role, item in assessment["binding"]["inputs"].items()},
                    "outputs": {path.relative_to(output_dir).as_posix(): sha256_file(path)
                                for path in sorted(output_dir.rglob("*")) if path.is_file()},
                }
                (analysis_dir / "stage_manifest.json").write_text(
                    json.dumps(manifest), encoding="utf-8")
            except Exception as error:
                output_dir.mkdir(parents=True, exist_ok=True)
                failure_path = output_dir / "failure.json"
                if not failure_path.exists():
                    failure_path.write_text(json.dumps({
                        "status": "FAILED", "error_code": "RECIPE_KERNEL_FAILED",
                        "error": str(error),
                    }), encoding="utf-8")
                execution_store.record_execution_failed(
                    plan=plan, work_node_id=work_node_id, attempt_id=started.attempt_id,
                    error_code="RECIPE_KERNEL_FAILED", error_message=str(error)[:2000],
                )
                raise AnalysisPlanExecutionError(
                    str(error), code="RECIPE_KERNEL_FAILED") from error
            try:
                execution_store.record_execution_succeeded(
                    plan=plan, work_node_id=work_node_id, attempt_id=started.attempt_id,
                    stage_manifest=manifest,
                )
            except Exception as error:
                self._record_failure_if_running(
                    execution_store=execution_store, plan=plan, work_node_id=work_node_id,
                    attempt_id=started.attempt_id, error=error,
                )
                raise AnalysisPlanExecutionError(str(error)) from error
            return manifest

    def state(
        self,
        *,
        runs_root: Path,
        task_id: str,
        plan_id: str,
    ) -> PlanExecutionState:
        return self._execution_store(runs_root).state(
            task_id=task_id,
            plan_id=plan_id,
        )

    def execute_released(
        self,
        *,
        runs_root: Path,
        control_state: ControlState,
        execution_release_id: str,
        execution_release_artifact: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Execute one exact M4b root release with attempt-bound Plan context v2."""

        from pca_research_agent.coordinator.execution import (
            WorkNodeExecutionReleaseBuilder,
            WorkNodeExecutionReleaseStore,
        )
        from pca_research_agent.coordinator.store import ResearchTaskControlStore

        root = runs_root.expanduser().resolve()
        release, authoritative_artifact = WorkNodeExecutionReleaseStore(root).load(
            task_id=control_state.session.task_id,
            execution_release_id=execution_release_id,
        )
        if (
            dict(execution_release_artifact) != authoritative_artifact
            or authoritative_artifact["artifact_type"] != "work_node_execution_release"
            or release["status"] != "READY_FOR_ROOT_EXECUTION"
        ):
            raise AnalysisPlanExecutionError(
                "Execution release Artifact is absent, changed, or not executable"
            )
        control = ResearchTaskControlStore(root)
        current_release = WorkNodeExecutionReleaseBuilder(
            root,
            control_store=control,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        ).build(
            state=control_state,
            work_node_id=str(release["work_node_id"]),
            retry_authorization=(
                dict(release["retry_authorization"])
                if isinstance(release.get("retry_authorization"), Mapping)
                else None
            ),
        )
        if current_release != release:
            raise AnalysisPlanExecutionError(
                "Execution release differs from the current verified frontier"
            )

        plan = ResearchPlanStore(root).load(
            task_id=control_state.session.task_id,
            plan_id=str(release["plan_id"]),
        )
        if plan.status is not PlanStatus.READY or not plan.can_execute:
            raise AnalysisPlanExecutionError("ResearchPlanGraph is not executable")
        matches = [item for item in plan.nodes if item.work_node_id == release["work_node_id"]]
        if len(matches) != 1:
            raise AnalysisPlanExecutionError("WorkNode is absent or duplicated")
        node = matches[0]
        registration = self._workflow_registry.by_capability(
            node.capability_id,
            node.capability_version,
        )
        execution_store = self._execution_store(root)
        try:
            started, _ = execution_store.start_attempt(
                plan=plan,
                work_node_id=node.work_node_id,
                delivery_scope_contract_id=str(
                    release["scope_binding"]["delivery_scope_contract_id"]
                ),
                execution_release=release,
            )
        except PlanExecutionError as error:
            raise AnalysisPlanExecutionError(str(error)) from error
        plan_context = {
            "plan_context_version": "2.0.0",
            "plan_id": plan.plan_id,
            "plan_version": str(plan.plan_version),
            "work_node_id": node.work_node_id,
            "question_node_id": node.question_node_id,
            "capability_id": node.capability_id,
            "capability_version": node.capability_version,
            "attempt_id": started.attempt_id,
            "attempt_number": started.attempt_number,
            "execution_release_id": release["execution_release_id"],
            "execution_release_sha256": authoritative_artifact["sha256"],
            "delivery_scope_contract_id": release["scope_binding"]["delivery_scope_contract_id"],
            "input_disposition_id": release["input_disposition"]["input_disposition_id"],
        }
        try:
            workflow = registration.factory()
            manifest = workflow.run(
                task_id=plan.task_id,
                runs_root=root,
                plan_context=plan_context,
            )
            if not isinstance(manifest, Mapping):
                raise AnalysisPlanExecutionError(
                    "Registered workflow did not return a stage manifest object"
                )
            execution_store.record_execution_succeeded(
                plan=plan,
                work_node_id=node.work_node_id,
                attempt_id=started.attempt_id,
                stage_manifest=manifest,
                expected_plan_context=plan_context,
            )
            return manifest
        except Exception as error:
            self._record_failure_if_running(
                execution_store=execution_store,
                plan=plan,
                work_node_id=node.work_node_id,
                attempt_id=started.attempt_id,
                error=error,
            )
            if isinstance(error, AnalysisPlanExecutionError):
                raise
            raise AnalysisPlanExecutionError(
                f"WorkNode execution failed: {type(error).__name__}: {error}"
            ) from error

    def execute_dependent_released(
        self,
        *,
        runs_root: Path,
        control_state: ControlState,
        execution_release_id: str,
        execution_release_artifact: Mapping[str, Any],
        _adoption_probe_only: bool = False,
    ) -> Mapping[str, Any]:
        """Execute or adopt one exact M4d leaf optional-verifier release."""

        from pca_research_agent.coordinator.dependent_invocation import (
            DependentInvocationError,
            adopt_source_analysis_verifier,
            invoke_source_analysis_verifier,
        )
        from pca_research_agent.coordinator.execution import WorkNodeExecutionReleaseStore
        from pca_research_agent.coordinator.input_binding import WorkNodeInputBindingStore

        root = runs_root.expanduser().resolve()
        release, authoritative_artifact = WorkNodeExecutionReleaseStore(root).load(
            task_id=control_state.session.task_id,
            execution_release_id=execution_release_id,
        )
        if (
            dict(execution_release_artifact) != authoritative_artifact
            or authoritative_artifact.get("artifact_type") != "work_node_execution_release"
            or (release.get("schema_version"), release.get("status"))
            != ("3.0.0", "READY_FOR_DEPENDENT_EXECUTION")
        ):
            raise AnalysisPlanExecutionError(
                "Dependent execution release is absent, changed, or not executable"
            )
        if (
            release.get("dependent_invocation_registry_sha256")
            != self._dependent_invocations.registry_sha256
        ):
            raise AnalysisPlanExecutionError(
                "Dependent invocation Registry differs from the frozen release"
            )
        try:
            registration = self._dependent_invocations.exact(
                registry_sha256=str(release["dependent_invocation_registry_sha256"]),
                registration_id=str(release["invocation_registration_id"]),
                registration_sha256=str(release["invocation_registration_sha256"]),
            )
        except DependentInvocationError as error:
            raise AnalysisPlanExecutionError(str(error)) from error

        plan = ResearchPlanStore(root).load(
            task_id=control_state.session.task_id,
            plan_id=str(release["plan_id"]),
        )
        if plan.status is not PlanStatus.READY or not plan.can_execute:
            raise AnalysisPlanExecutionError("ResearchPlanGraph is not executable")
        nodes = [item for item in plan.nodes if item.work_node_id == release["work_node_id"]]
        if len(nodes) != 1:
            raise AnalysisPlanExecutionError("WorkNode is absent or duplicated")
        node = nodes[0]
        if any(node.work_node_id in item.dependencies for item in plan.nodes):
            raise AnalysisPlanExecutionError("M4d optional verifier must be a leaf")
        if (
            registration.capability_id != node.capability_id
            or registration.capability_version != node.capability_version
            or registration.adapter != node.adapter
            or registration.io_contract_id != release.get("io_contract_id")
            or registration.io_contract_version != release.get("io_contract_version")
            or registration.io_contract_sha256 != release.get("io_contract_sha256")
            or registration.terminal_protocol != release.get("terminal_protocol")
        ):
            raise AnalysisPlanExecutionError(
                "Dependent registration differs from the Plan or release"
            )

        binding, binding_artifact = WorkNodeInputBindingStore(root).load(
            task_id=plan.task_id,
            binding_id=str(release["work_node_input_binding_id"]),
        )
        if (
            binding_artifact != release.get("work_node_input_binding_artifact")
            or binding.get("binding_status") != "PASS"
            or binding.get("work_node_input_binding_id")
            != release.get("work_node_input_binding_id")
        ):
            raise AnalysisPlanExecutionError(
                "Dependent input binding differs from the frozen release"
            )

        execution_store = self._execution_store(root)
        starts = _attributable_dependent_starts(
            events=execution_store.events(task_id=plan.task_id, plan_id=plan.plan_id),
            release=release,
            work_node_id=node.work_node_id,
        )
        if len(starts) > 1:
            raise AnalysisPlanExecutionError(
                "More than one start event is attributable to the dependent release"
            )
        fresh = not starts
        if fresh and _adoption_probe_only:
            raise AnalysisPlanExecutionError(
                "Dependent terminal probe has no attributable started attempt",
                code="DEPENDENT_RELEASE_PREDECESSOR_MISMATCH",
            )
        if fresh:
            current_release = self._dependent_release_builder(root).build(
                state=control_state,
                work_node_id=node.work_node_id,
                retry_authorization=(
                    dict(release["retry_authorization"])
                    if isinstance(release.get("retry_authorization"), Mapping)
                    else None
                ),
            )
            if current_release != release:
                raise AnalysisPlanExecutionError(
                    "Dependent release differs from the current verified frontier"
                )
            try:
                started, _ = execution_store.start_attempt(
                    plan=plan,
                    work_node_id=node.work_node_id,
                    delivery_scope_contract_id=str(
                        release["scope_binding"]["delivery_scope_contract_id"]
                    ),
                    execution_release=release,
                )
            except PlanExecutionError as error:
                raise AnalysisPlanExecutionError(str(error)) from error
        else:
            started = starts[0]

        try:
            context = build_dependent_attempt_context(
                release=release,
                release_artifact=authoritative_artifact,
                binding=binding,
                started_event=started.to_dict(),
                question_node_id=node.question_node_id,
            )
            validate_context_predecessor(
                context=context,
                release=release,
                release_artifact=authoritative_artifact,
                binding=binding,
                started_event=started.to_dict(),
            )
            context, context_artifact = DependentProtocolStore(root).persist_context(context)
        except Exception as error:
            if fresh:
                self._record_failure_if_running(
                    execution_store=execution_store,
                    plan=plan,
                    work_node_id=node.work_node_id,
                    attempt_id=started.attempt_id,
                    error=error,
                )
            if isinstance(error, AnalysisPlanExecutionError):
                raise
            if isinstance(error, DependentProtocolError):
                raise AnalysisPlanExecutionError(
                    str(error),
                    code=error.code,
                ) from error
            raise AnalysisPlanExecutionError(
                f"Dependent attempt context failed: {type(error).__name__}: {error}",
                code="DEPENDENT_CONTEXT_PERSISTENCE_FAILED",
            ) from error

        analysis_id = str(context["adapter_projection"]["analysis_id"])
        try:
            if fresh:
                invoke_source_analysis_verifier(
                    registration=registration,
                    task_id=plan.task_id,
                    runs_root=root,
                    analysis_id=analysis_id,
                    verification_id=str(context["verification_id"]),
                    attempt_context=context,
                )
            manifest = adopt_source_analysis_verifier(
                registration=registration,
                task_id=plan.task_id,
                runs_root=root,
                analysis_id=analysis_id,
                verification_id=str(context["verification_id"]),
                attempt_context=context,
            )
            if _adoption_probe_only:
                return dict(manifest)
            return self._finalize_dependent_terminal_checked(
                root=root,
                plan=plan,
                node_work_node_id=node.work_node_id,
                started=started,
                release=release,
                binding=binding,
                binding_artifact=binding_artifact,
                context=context,
                context_artifact=context_artifact,
                manifest=manifest,
                execution_store=execution_store,
            )
        except Exception as error:
            if not fresh:
                if isinstance(error, AnalysisPlanExecutionError):
                    raise
                if isinstance(error, DependentInvocationError):
                    raise AnalysisPlanExecutionError(
                        str(error),
                        code=error.code,
                    ) from error
                raise AnalysisPlanExecutionError(
                    f"Dependent terminal adoption failed: {type(error).__name__}: {error}",
                    code="DEPENDENT_TERMINAL_TRUST_FAILURE",
                ) from error
            try:
                manifest = adopt_source_analysis_verifier(
                    registration=registration,
                    task_id=plan.task_id,
                    runs_root=root,
                    analysis_id=analysis_id,
                    verification_id=str(context["verification_id"]),
                    attempt_context=context,
                )
            except DependentInvocationError as adoption_error:
                if adoption_error.code != "DEPENDENT_TERMINAL_NOT_AVAILABLE":
                    raise AnalysisPlanExecutionError(
                        str(adoption_error),
                        code=adoption_error.code,
                    ) from adoption_error
                self._record_failure_if_running(
                    execution_store=execution_store,
                    plan=plan,
                    work_node_id=node.work_node_id,
                    attempt_id=started.attempt_id,
                    error=error,
                )
            except Exception as adoption_error:
                raise AnalysisPlanExecutionError(
                    "Dependent terminal adoption could not establish absence",
                    code="DEPENDENT_TERMINAL_TRUST_FAILURE",
                ) from adoption_error
            else:
                return self._finalize_dependent_terminal_checked(
                    root=root,
                    plan=plan,
                    node_work_node_id=node.work_node_id,
                    started=started,
                    release=release,
                    binding=binding,
                    binding_artifact=binding_artifact,
                    context=context,
                    context_artifact=context_artifact,
                    manifest=manifest,
                    execution_store=execution_store,
                )
            if isinstance(error, AnalysisPlanExecutionError):
                raise
            raise AnalysisPlanExecutionError(
                f"Dependent WorkNode execution failed: {type(error).__name__}: {error}"
            ) from error

    def inspect_dependent_terminal(
        self,
        *,
        runs_root: Path,
        control_state: ControlState,
        execution_release_id: str,
        execution_release_artifact: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Verify only the exact interrupted target without invoking or finalizing it."""

        return self.execute_dependent_released(
            runs_root=runs_root,
            control_state=control_state,
            execution_release_id=execution_release_id,
            execution_release_artifact=execution_release_artifact,
            _adoption_probe_only=True,
        )

    def _dependent_release_builder(self, root: Path) -> WorkNodeExecutionReleaseBuilder:
        from pca_research_agent.coordinator.execution import WorkNodeExecutionReleaseBuilder

        if self._dependent_release_builder_factory is not None:
            return self._dependent_release_builder_factory(root)
        return WorkNodeExecutionReleaseBuilder(
            root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
            dependent_invocation_registry=self._dependent_invocations,
        )

    def _finalize_dependent_terminal_checked(self, **kwargs: Any) -> Mapping[str, Any]:
        """Normalize finalization failures while preserving an adoptable RUNNING attempt."""

        try:
            return self._finalize_dependent_terminal(**kwargs)
        except AnalysisPlanExecutionError:
            raise
        except Exception as error:
            raise AnalysisPlanExecutionError(
                f"Dependent terminal finalization failed: {type(error).__name__}: {error}",
                code="DEPENDENT_TERMINAL_FINALIZATION_FAILED",
            ) from error

    @staticmethod
    def _finalize_dependent_terminal(
        *,
        root: Path,
        plan: ResearchPlanGraph,
        node_work_node_id: str,
        started: WorkNodeEvent,
        release: Mapping[str, Any],
        binding: Mapping[str, Any],
        binding_artifact: Mapping[str, Any],
        context: Mapping[str, Any],
        context_artifact: Mapping[str, Any],
        manifest: Mapping[str, Any],
        execution_store: PlanExecutionStore,
    ) -> Mapping[str, Any]:
        analysis_id = str(context["adapter_projection"]["analysis_id"])
        target = (
            root
            / plan.task_id
            / "analyses"
            / analysis_id
            / "optional_verifiers"
            / "lifelines"
            / str(context["verification_id"])
        )
        manifest_reference = _json_artifact_reference(
            root=root,
            path=target / "optional_verifier_manifest.json",
            artifact_type="optional_cox_verifier_manifest",
        )
        index_reference = _json_artifact_reference(
            root=root,
            path=target / "artifact_index.json",
            artifact_type="optional_cox_verifier_artifact_index",
        )
        snapshots = [
            dict(item)
            for item in manifest.get("artifacts", [])
            if isinstance(item, Mapping)
            and item.get("artifact_type") == "dependent_work_node_attempt_context"
        ]
        if len(snapshots) != 1:
            raise AnalysisPlanExecutionError(
                "Dependent verifier bundle lacks one exact context snapshot"
            )
        snapshot_reference = snapshots[0]
        source_bundles = binding.get("source_bundle_bindings")
        if (
            not isinstance(source_bundles, list)
            or len(source_bundles) != 1
            or not isinstance(source_bundles[0], Mapping)
        ):
            raise AnalysisPlanExecutionError("Dependent verifier binding source is ambiguous")
        source = source_bundles[0]
        execution_store.verify_approved_completion_artifact(
            task_id=plan.task_id,
            plan_id=str(source["producer_plan_id"]),
            work_node_id=str(source["producer_work_node_id"]),
            completion_artifact=dict(source["completion"]),
        )
        terminal = build_terminal_record(
            context=context,
            context_artifact=context_artifact,
            binding_artifact=binding_artifact,
            verifier_manifest=manifest,
            verifier_manifest_artifact=manifest_reference,
            verifier_index_artifact=index_reference,
            context_snapshot_artifact=snapshot_reference,
        )
        execution_store.record_terminal_protocol(
            plan=plan,
            work_node_id=node_work_node_id,
            attempt_id=started.attempt_id,
            terminal_record=terminal,
        )
        return dict(manifest)

    def reconcile_analysis_review(
        self,
        *,
        runs_root: Path,
        task_id: str,
        analysis_id: str,
    ) -> WorkNodeRuntimeState:
        try:
            return self._execution_store(runs_root).reconcile_analysis_review(
                task_id=task_id,
                analysis_id=analysis_id,
            )
        except PlanExecutionError as error:
            raise AnalysisPlanExecutionError(str(error)) from error

    def recover_interrupted_attempt(
        self,
        *,
        runs_root: Path,
        task_id: str,
        plan_id: str,
        work_node_id: str,
        reason: str,
    ) -> WorkNodeRuntimeState:
        try:
            return self._execution_store(runs_root).recover_interrupted_attempt(
                task_id=task_id,
                plan_id=plan_id,
                work_node_id=work_node_id,
                reason=reason,
            )
        except PlanExecutionError as error:
            raise AnalysisPlanExecutionError(str(error)) from error

    @staticmethod
    def _record_failure_if_running(
        *,
        execution_store: PlanExecutionStore,
        plan: ResearchPlanGraph,
        work_node_id: str,
        attempt_id: str,
        error: Exception,
    ) -> None:
        try:
            state = execution_store.state(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            ).node(work_node_id)
            if (
                state.status is WorkNodeRuntimeStatus.RUNNING
                and state.active_attempt_id == attempt_id
            ):
                execution_store.record_execution_failed(
                    plan=plan,
                    work_node_id=work_node_id,
                    attempt_id=attempt_id,
                    error_code=type(error).__name__,
                    error_message=str(error) or type(error).__name__,
                )
        except PlanExecutionError as audit_error:
            raise AnalysisPlanExecutionError(
                "WorkNode failed and its failure event could not be persisted"
            ) from audit_error


def _attributable_dependent_starts(
    *,
    events: tuple[WorkNodeEvent, ...],
    release: Mapping[str, Any],
    work_node_id: str,
) -> tuple[WorkNodeEvent, ...]:
    return tuple(
        event
        for event in events
        if event.event_type.value == "EXECUTION_STARTED"
        and event.work_node_id == work_node_id
        and event.attempt_number == release.get("attempt_number_to_claim")
        and event.sequence == int(release.get("execution_event_count", -1)) + 1
        and event.previous_event_id == release.get("execution_event_head_id")
        and event.scope_binding == release.get("scope_binding")
    )


def _json_artifact_reference(
    *,
    root: Path,
    path: Path,
    artifact_type: str,
) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as error:
        raise AnalysisPlanExecutionError("Dependent verifier Artifact escapes runs root") from error
    if path.is_symlink() or not resolved.is_file():
        raise AnalysisPlanExecutionError("Dependent verifier Artifact is missing or untrusted")
    return {
        "artifact_type": artifact_type,
        "relative_path": relative.as_posix(),
        "sha256": sha256_file(resolved),
        "byte_size": resolved.stat().st_size,
        "media_type": "application/json",
    }
