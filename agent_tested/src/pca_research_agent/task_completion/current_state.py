"""Read-only discovery of the verified E2c0 or E2n-E2q task frontier."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.method_materials import (
    MethodMaterialCatalog,
    MethodMaterialError,
    MethodMaterialWorkflowStore,
)
from pca_research_agent.evidence.method_registry import MethodRegistryError
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.task_completion.adjudication import (
    ExecutionCoverageAdjudicationError,
    ExecutionCoverageAdjudicationStaleError,
    ExecutionCoverageMatrixBundle,
    ExecutionCoverageMatrixStore,
)
from pca_research_agent.task_completion.approval import (
    DeliveryScopeApprovalError,
    DeliveryScopeApprovalStore,
    derive_delivery_scope_approval_id,
    derive_delivery_scope_approval_workflow_id,
)
from pca_research_agent.task_completion.coverage import (
    ExecutionCoverageEpochBundle,
    ExecutionCoverageEpochError,
    ExecutionCoverageEpochStore,
)
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflowError,
    ResearchTaskReportWorkflowStore,
)
from pca_research_agent.task_completion.store import (
    DeliveryScopeContractBundle,
    DeliveryScopeContractStore,
    DeliveryScopeContractStoreError,
)
from pca_research_agent.task_completion.terminal import (
    ResearchTaskTerminalDecisionError,
    ResearchTaskTerminalDecisionStore,
)

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_READY_MATRIX_STATUSES = frozenset(
    {
        "READY_FOR_COMPLETE_REPORT_WRITING",
        "READY_FOR_PARTIAL_REPORT_WRITING",
    }
)


class ResearchTaskCompletionStateError(RuntimeError):
    """Raised when the read-only task-completion frontier is not trustworthy."""


class ResearchTaskCompletionStateResolver:
    """Discover exact current identities without publishing or changing state."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        method_material_catalog: MethodMaterialCatalog | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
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
        self._epochs = ExecutionCoverageEpochStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._matrices = ExecutionCoverageMatrixStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._reports = ResearchTaskReportWorkflowStore(
            self._root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._terminals = ResearchTaskTerminalDecisionStore(self._root)
        self._method_materials = MethodMaterialWorkflowStore(self._root)
        self._method_material_catalog = method_material_catalog

    def discover(self, *, task_id: str) -> dict[str, Any]:
        if (
            not isinstance(task_id, str)
            or not _TASK_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
        ):
            raise ResearchTaskCompletionStateError("Invalid ResearchTask identity")
        try:
            terminal_pointer, terminal_inventory = self._terminals.validated_terminal_inventory(
                task_id=task_id
            )
            lineage = self._contracts.lineage(task_id=task_id)
            if terminal_pointer is not None:
                terminal_decision_id = str(terminal_pointer["current_terminal_decision_id"])
                terminal_contract_id = str(terminal_pointer["delivery_scope_contract_id"])
                terminal_contracts = tuple(
                    bundle
                    for bundle in lineage
                    if bundle.delivery_scope_contract_id == terminal_contract_id
                )
                if len(terminal_contracts) != 1:
                    raise ResearchTaskCompletionStateError(
                        "Current terminal contract is absent from the delivery-scope lineage"
                    )
                terminal_contract = terminal_contracts[0]
                if int(terminal_contract.contract["delivery_scope_version"]) != int(
                    terminal_pointer["delivery_scope_version"]
                ):
                    raise ResearchTaskCompletionStateError(
                        "Current terminal contract version differs from its lineage"
                    )
                head = lineage[-1]
                if head.delivery_scope_contract_id == terminal_contract_id:
                    try:
                        terminal_manifest = terminal_inventory[terminal_decision_id]
                    except KeyError as error:
                        raise ResearchTaskCompletionStateError(
                            "Verified terminal inventory omitted its current terminal"
                        ) from error
                    return self._terminal_state(
                        task_id,
                        terminal_pointer,
                        terminal_manifest=terminal_manifest,
                    )
                if int(head.contract["delivery_scope_version"]) <= int(
                    terminal_pointer["delivery_scope_version"]
                ):
                    raise ResearchTaskCompletionStateError(
                        "Delivery-scope head does not succeed the current terminal contract"
                    )

            if not lineage:
                upstream = self._upstream_evidence_frontier(task_id)
                if upstream is not None:
                    stale = not upstream["current_catalog_match"]
                    blocked = upstream["status"] == "BLOCKED"
                    return self._result(
                        task_id=task_id,
                        status=(
                            "UPSTREAM_EVIDENCE_STALE"
                            if stale
                            else (
                                "UPSTREAM_EVIDENCE_BLOCKED"
                                if blocked
                                else "UPSTREAM_EVIDENCE_READY"
                            )
                        ),
                        upstream_frontier=upstream,
                        next_action=(
                            "RERUN_METHOD_MATERIAL_RESOLUTION"
                            if stale
                            else (
                                "RESOLVE_METHOD_MATERIAL"
                                if blocked
                                else "PREPARE_APPRAISAL_DOSSIER"
                            )
                        ),
                        instructions=(
                            "The verified upstream evidence frontier is E2c0. "
                            + (
                                "Its Catalog binding is stale; rerun E2c0 against the current "
                                "Catalog before any downstream work."
                                if stale
                                else (
                                    "Method material is blocked; do not start E2n or "
                                    "downstream appraisal until the exact material gate is resolved."
                                    if blocked
                                    else "All method material is verified; prepare the exact E2c1 "
                                    "appraisal dossier before any E2n task-completion work."
                                )
                            )
                        ),
                    )
                return self._result(
                    task_id=task_id,
                    status="NOT_STARTED",
                    next_action="PROPOSE_INITIAL_DELIVERY_SCOPE",
                    instructions=(
                        "No delivery-scope contract exists. Persist the reviewed "
                        "decomposition and propose the initial E2n contract."
                    ),
                )

            head = lineage[-1]
            delivery = self._delivery_scope_state(head)
            if delivery["approval_status"] != "APPROVED":
                blocked = delivery["approval_status"] == "BLOCKED"
                return self._result(
                    task_id=task_id,
                    status="DELIVERY_SCOPE_APPROVAL_REQUIRED",
                    delivery_scope=delivery,
                    next_action=(
                        "RESOLVE_DELIVERY_SCOPE" if blocked else "COMPLETE_DELIVERY_SCOPE_APPROVAL"
                    ),
                    instructions=(
                        "The root-to-head delivery-scope chain is closed, but its head "
                        + (
                            "has a BLOCKED approval terminal. Resolve or replan the "
                            "scope before downstream task-completion work."
                            if blocked
                            else "does not yet have a positive researcher approval."
                        )
                    ),
                )

            current_epochs = self._epochs.current_for_contract(
                task_id=task_id,
                delivery_scope_contract_id=head.delivery_scope_contract_id,
            )
            if not current_epochs:
                return self._result(
                    task_id=task_id,
                    status="COVERAGE_EPOCH_REQUIRED",
                    delivery_scope=delivery,
                    next_action="CAPTURE_EXECUTION_COVERAGE_EPOCH",
                    can_capture_coverage_epoch=True,
                    instructions=(
                        "The exact approved delivery-scope head has no current E2o "
                        "source epoch. Capture one before coverage adjudication."
                    ),
                )
            if len(current_epochs) > 1:
                return self._result(
                    task_id=task_id,
                    status="COVERAGE_EPOCH_REVIEW_REQUIRED",
                    delivery_scope=delivery,
                    candidate_ids=sorted(bundle.coverage_epoch_id for bundle in current_epochs),
                    next_action="SELECT_COVERAGE_EPOCH",
                    instructions=(
                        "More than one source epoch is still current for the approved "
                        "contract. Do not guess; select the intended exact epoch."
                    ),
                )

            epoch = current_epochs[0]
            epoch_state = _coverage_epoch_state(epoch)
            matrix = self._matrices.for_epoch(
                task_id=task_id,
                coverage_epoch_id=epoch.coverage_epoch_id,
            )
            if matrix is None:
                return self._result(
                    task_id=task_id,
                    status="COVERAGE_ADJUDICATION_REQUIRED",
                    delivery_scope=delivery,
                    coverage_epoch=epoch_state,
                    next_action="ADJUDICATE_EXECUTION_COVERAGE",
                    can_adjudicate_execution_coverage=True,
                    instructions=(
                        "The current source epoch has no published matrix. Adjudicate "
                        "that exact epoch before report writing."
                    ),
                )
            matrix = self._matrices.verify_current(
                task_id=task_id,
                coverage_matrix_id=matrix.coverage_matrix_id,
            )
            matrix_state = _coverage_matrix_state(matrix)
            matrix_status = str(matrix.matrix["status"])
            if matrix_status == "REPLAN_REQUIRED":
                return self._result(
                    task_id=task_id,
                    status="REPLAN_REQUIRED",
                    delivery_scope=delivery,
                    coverage_epoch=epoch_state,
                    coverage_matrix=matrix_state,
                    next_action="REPLAN_OR_RESOLVE_EXECUTION",
                    instructions=(
                        "The current E2o matrix requires replanning. It cannot enter "
                        "report writing or a successful E2q terminal."
                    ),
                )
            if matrix_status == "BLOCKED":
                return self._result(
                    task_id=task_id,
                    status="TERMINAL_DECISION_REQUIRED",
                    delivery_scope=delivery,
                    coverage_epoch=epoch_state,
                    coverage_matrix=matrix_state,
                    next_action="PREPARE_RESEARCH_TASK_TERMINAL_DECISION",
                    can_prepare_terminal_decision=True,
                    instructions=(
                        "The current E2o matrix is BLOCKED. E2q may be prepared only "
                        "with the explicit no-approved-report mode."
                    ),
                )
            if matrix_status not in _READY_MATRIX_STATUSES:
                raise ResearchTaskCompletionStateError(
                    "Current coverage matrix has an unsupported status"
                )

            report_terminals = self._reports.current_terminals_for_matrix(
                task_id=task_id,
                coverage_matrix_id=matrix.coverage_matrix_id,
            )
            approved_reports = tuple(
                manifest
                for manifest in report_terminals
                if manifest["status"] == "FULL_RESEARCH_TASK_REPORT_APPROVED"
            )
            if not approved_reports:
                return self._result(
                    task_id=task_id,
                    status="REPORT_REQUIRED",
                    delivery_scope=delivery,
                    coverage_epoch=epoch_state,
                    coverage_matrix=matrix_state,
                    next_action="CAPTURE_REPORT_WRITING_INPUTS",
                    can_capture_report_writing_inputs=True,
                    instructions=(
                        "The current matrix has no approved E2p report. Capture a "
                        "current writing packet and submit a source-bound proposal."
                    ),
                )
            if len(approved_reports) > 1:
                return self._result(
                    task_id=task_id,
                    status="REPORT_REVIEW_REQUIRED",
                    delivery_scope=delivery,
                    coverage_epoch=epoch_state,
                    coverage_matrix=matrix_state,
                    candidate_ids=sorted(
                        str(manifest["result_id"]) for manifest in approved_reports
                    ),
                    next_action="SELECT_APPROVED_REPORT",
                    instructions=(
                        "More than one approved E2p report is current for this matrix. "
                        "Do not guess which exact report E2q should bind."
                    ),
                )

            report_state = self._report_state(approved_reports[0])
            return self._result(
                task_id=task_id,
                status="TERMINAL_DECISION_REQUIRED",
                delivery_scope=delivery,
                coverage_epoch=epoch_state,
                coverage_matrix=matrix_state,
                report=report_state,
                next_action="PREPARE_RESEARCH_TASK_TERMINAL_DECISION",
                can_prepare_terminal_decision=True,
                instructions=(
                    "The exact current E2n, E2o, and approved E2p identities are "
                    "available. Prepare E2q; only the researcher may choose a terminal action."
                ),
            )
        except ResearchTaskCompletionStateError:
            raise
        except (
            DeliveryScopeContractStoreError,
            DeliveryScopeApprovalError,
            ExecutionCoverageEpochError,
            ExecutionCoverageAdjudicationError,
            ExecutionCoverageAdjudicationStaleError,
            ResearchTaskReportWorkflowError,
            ResearchTaskTerminalDecisionError,
            MethodMaterialError,
        ) as error:
            raise ResearchTaskCompletionStateError(
                "ResearchTask current-state inventory failed closed: " + str(error)
            ) from error

    def _upstream_evidence_frontier(
        self,
        task_id: str,
    ) -> dict[str, Any] | None:
        inventory = self._method_materials.terminal_inventory(task_id=task_id)
        if not inventory:
            return None
        try:
            current_catalog = self._method_material_catalog or MethodMaterialCatalog()
        except MethodRegistryError as error:
            raise MethodMaterialError(
                "Current Method Registry is invalid for E2c0 discovery"
            ) from error
        current_catalog_version = current_catalog.catalog_version
        current_catalog_sha256 = current_catalog.snapshot_sha256
        source_identities = {
            (
                str(item[0]["source_full_text_workflow_id"]),
                str(item[0]["source_full_text_materialization_id"]),
            )
            for item in inventory
        }
        if len(source_identities) != 1:
            raise ResearchTaskCompletionStateError(
                "Verified E2c0 terminals bind more than one E2b source; current "
                "upstream evidence frontier is ambiguous"
            )
        matching = tuple(
            item
            for item in inventory
            if item[0]["catalog_version"] == current_catalog_version
            and item[0]["catalog_sha256"] == current_catalog_sha256
        )
        candidates = matching or inventory
        manifest, reference = max(
            candidates,
            key=lambda item: (
                str(item[0]["retrieval_date_utc"]),
                str(item[0]["resolved_at_utc"]),
                str(item[0]["workflow_id"]),
            ),
        )
        return {
            "stage": "E2C0_METHOD_MATERIAL",
            "status": manifest["status"],
            "workflow_id": manifest["workflow_id"],
            "result_id": manifest["resolution_id"],
            "source_e2b_workflow_id": manifest["source_full_text_workflow_id"],
            "source_e2b_result_id": manifest["source_full_text_materialization_id"],
            "verified_material_count": manifest["verified_material_count"],
            "unavailable_material_count": manifest["unavailable_material_count"],
            "can_proceed_to_appraisal_dossier": manifest["can_proceed_to_appraisal_dossier"],
            "catalog_version": manifest["catalog_version"],
            "catalog_sha256": manifest["catalog_sha256"],
            "current_catalog_version": current_catalog_version,
            "current_catalog_sha256": current_catalog_sha256,
            "current_catalog_match": bool(matching),
            "terminal_count": len(inventory),
            "manifest_artifact": {
                "artifact_type": reference.artifact_type,
                "relative_path": reference.relative_path,
                "sha256": reference.sha256,
                "byte_size": reference.byte_size,
                "media_type": reference.media_type,
            },
        }

    def _delivery_scope_state(
        self,
        bundle: DeliveryScopeContractBundle,
    ) -> dict[str, Any]:
        workflow_id = derive_delivery_scope_approval_workflow_id(bundle)
        approval_id = derive_delivery_scope_approval_id(workflow_id)
        final_directory = (
            self._approvals.workflow_directory(bundle.task_id, workflow_id) / "final" / approval_id
        )
        manifest_artifact: dict[str, Any] | None = None
        approval_status = "PENDING"
        if final_directory.exists():
            manifest = self._approvals.load_manifest(
                task_id=bundle.task_id,
                workflow_id=workflow_id,
                approval_id=approval_id,
                _verified_contract_bundle=bundle,
            )
            approval_status = (
                "APPROVED" if manifest["status"] == "DELIVERY_SCOPE_APPROVED" else "BLOCKED"
            )
            manifest_artifact = self._approvals.reference(
                final_directory / "delivery_scope_approval_manifest.json",
                artifact_type="research_task_delivery_scope_approval_manifest",
            )
        return {
            "delivery_scope_contract_id": bundle.delivery_scope_contract_id,
            "delivery_scope_version": bundle.contract["delivery_scope_version"],
            "approval_status": approval_status,
            "approval_workflow_id": workflow_id,
            "approval_id": approval_id,
            "contract_artifact": bundle.contract_artifact,
            "approval_manifest_artifact": manifest_artifact,
        }

    def _report_state(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        workflow_id = str(manifest["workflow_id"])
        result_id = str(manifest["result_id"])
        path = (
            self._reports.workflow_directory(str(manifest["task_id"]), workflow_id)
            / "final"
            / result_id
            / "research_task_report_manifest.json"
        )
        return {
            "workflow_id": workflow_id,
            "result_id": result_id,
            "report_writing_packet_id": manifest["source_report_writing_packet_id"],
            "status": manifest["status"],
            "body_status": manifest["body_status"],
            "final_report_id": manifest["final_report_id"],
            "manifest_artifact": self._reports.reference(
                path,
                artifact_type="research_task_report_manifest",
            ),
        }

    def _terminal_state(
        self,
        task_id: str,
        pointer: Mapping[str, Any],
        *,
        terminal_manifest: Mapping[str, Any],
    ) -> dict[str, Any]:
        manifest = terminal_manifest
        packet = self._terminals.load_stage(
            task_id=task_id,
            workflow_id=str(manifest["workflow_id"]),
            artifact_type="research_task_completion_packet",
        )
        contract = self._contracts.load(
            task_id=task_id,
            delivery_scope_contract_id=str(manifest["delivery_scope_contract_id"]),
            _read_only_verification=True,
        )
        delivery = self._delivery_scope_state(contract)
        if delivery["approval_status"] != "APPROVED":
            raise ResearchTaskCompletionStateError(
                "Current terminal no longer has an approved delivery-scope source"
            )
        epoch = self._epochs.load(
            task_id=task_id,
            coverage_epoch_id=str(packet["coverage_epoch_id"]),
        )
        matrix = self._matrices.load(
            task_id=task_id,
            coverage_matrix_id=str(packet["coverage_matrix_id"]),
        )
        report_source = packet["report_source"]
        report_state = None
        if report_source is not None:
            report_manifest = self._reports.load_manifest(
                task_id=task_id,
                workflow_id=str(report_source["workflow_id"]),
                result_id=str(report_source["result_id"]),
            )
            report_state = self._report_state(report_manifest)
        terminal = {
            "terminal_decision_id": manifest["terminal_decision_id"],
            "workflow_id": manifest["workflow_id"],
            "completion_packet_id": manifest["completion_packet_id"],
            "task_status": manifest["task_status"],
            "coverage_epoch_id": packet["coverage_epoch_id"],
            "coverage_matrix_id": packet["coverage_matrix_id"],
            "report_workflow_id": (
                report_source["workflow_id"] if report_source is not None else None
            ),
            "report_result_id": (report_source["result_id"] if report_source is not None else None),
            "terminal_manifest_artifact": pointer["terminal_manifest_artifact"],
        }
        return self._result(
            task_id=task_id,
            status="TERMINAL",
            delivery_scope=delivery,
            coverage_epoch=_coverage_epoch_state(epoch),
            coverage_matrix=_coverage_matrix_state(matrix),
            report=report_state,
            terminal=terminal,
            next_action="NONE",
            research_task_terminal=True,
            instructions=(
                "The E2q current pointer and complete predecessor inventory verify. "
                "This task already has an immutable terminal status."
            ),
        )

    def _result(
        self,
        *,
        task_id: str,
        status: str,
        next_action: str,
        instructions: str,
        delivery_scope: Mapping[str, Any] | None = None,
        coverage_epoch: Mapping[str, Any] | None = None,
        coverage_matrix: Mapping[str, Any] | None = None,
        report: Mapping[str, Any] | None = None,
        terminal: Mapping[str, Any] | None = None,
        upstream_frontier: Mapping[str, Any] | None = None,
        candidate_ids: list[str] | None = None,
        can_capture_coverage_epoch: bool = False,
        can_adjudicate_execution_coverage: bool = False,
        can_capture_report_writing_inputs: bool = False,
        can_prepare_terminal_decision: bool = False,
        research_task_terminal: bool = False,
    ) -> dict[str, Any]:
        payload = {
            "schema_version": "1.1.0",
            "task_id": task_id,
            "status": status,
            "upstream_frontier": (dict(upstream_frontier) if upstream_frontier else None),
            "delivery_scope": dict(delivery_scope) if delivery_scope else None,
            "coverage_epoch": dict(coverage_epoch) if coverage_epoch else None,
            "coverage_matrix": dict(coverage_matrix) if coverage_matrix else None,
            "report": dict(report) if report else None,
            "terminal": dict(terminal) if terminal else None,
            "candidate_ids": list(candidate_ids or []),
            "next_action": next_action,
            "permissions": {
                "can_capture_coverage_epoch": can_capture_coverage_epoch,
                "can_adjudicate_execution_coverage": (can_adjudicate_execution_coverage),
                "can_capture_report_writing_inputs": (can_capture_report_writing_inputs),
                "can_prepare_terminal_decision": can_prepare_terminal_decision,
                "research_task_terminal": research_task_terminal,
                "hypothesis_validated": False,
                "causal_conclusion_authorized": False,
                "clinical_utility_authorized": False,
                "clinical_recommendation_authorized": False,
            },
            "instructions": instructions,
        }
        self._validate_schema(payload)
        return payload

    def _validate_schema(self, payload: Mapping[str, Any]) -> None:
        try:
            schema = json.loads(
                (self._schema_root / "research_task_completion_discovery.schema.json").read_text(
                    encoding="utf-8"
                )
            )
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise ResearchTaskCompletionStateError(
                "ResearchTask current-state output failed schema validation"
            ) from error


def _coverage_epoch_state(bundle: ExecutionCoverageEpochBundle) -> dict[str, Any]:
    return {
        "coverage_epoch_id": bundle.coverage_epoch_id,
        "delivery_scope_contract_id": bundle.epoch["delivery_scope_contract_id"],
        "coverage_epoch_artifact": bundle.epoch_artifact,
    }


def _coverage_matrix_state(bundle: ExecutionCoverageMatrixBundle) -> dict[str, Any]:
    return {
        "coverage_matrix_id": bundle.coverage_matrix_id,
        "coverage_epoch_id": bundle.matrix["coverage_epoch_id"],
        "status": bundle.matrix["status"],
        "coverage_matrix_artifact": bundle.matrix_artifact,
    }
