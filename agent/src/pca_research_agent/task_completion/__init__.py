"""ResearchTask delivery-scope and completion gates.

Public symbols are loaded lazily so importing one task-completion submodule does not
eagerly initialize the approval/store/planning dependency cycle.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MODULES = {
    "DeliveryScopeApprovalError": "pca_research_agent.task_completion.approval",
    "DeliveryScopeApprovalStore": "pca_research_agent.task_completion.approval",
    "DeliveryScopeApprovalWorkflow": "pca_research_agent.task_completion.approval",
    "derive_delivery_scope_approval_id": "pca_research_agent.task_completion.approval",
    "derive_delivery_scope_approval_workflow_id": "pca_research_agent.task_completion.approval",
    "DeliveryScopeContractCompiler": "pca_research_agent.task_completion.delivery_scope",
    "DeliveryScopeContractError": "pca_research_agent.task_completion.delivery_scope",
    "DeliveryScopeContractBundle": "pca_research_agent.task_completion.store",
    "DeliveryScopeContractStore": "pca_research_agent.task_completion.store",
    "DeliveryScopeContractStoreError": "pca_research_agent.task_completion.store",
    "DeliveryScopeContractVersionCompiler": "pca_research_agent.task_completion.versioning",
    "DeliveryScopeContractVersionError": "pca_research_agent.task_completion.versioning",
    "classify_delivery_scope_change": "pca_research_agent.task_completion.versioning",
    "ResearchTaskReportSemanticError": "pca_research_agent.task_completion.report_validation",
    "ResearchTaskReportSemanticValidator": "pca_research_agent.task_completion.report_validation",
    "research_task_report_id": "pca_research_agent.task_completion.report_validation",
    "ResearchTaskReportWorkflow": "pca_research_agent.task_completion.report_workflow",
    "ResearchTaskReportWorkflowError": "pca_research_agent.task_completion.report_workflow",
    "ResearchTaskReportWorkflowStore": "pca_research_agent.task_completion.report_workflow",
    "ResearchTaskTerminalDecisionError": "pca_research_agent.task_completion.terminal",
    "ResearchTaskTerminalDecisionStore": "pca_research_agent.task_completion.terminal",
    "ResearchTaskTerminalDecisionWorkflow": "pca_research_agent.task_completion.terminal",
}

__all__ = [
    "DeliveryScopeApprovalError",
    "DeliveryScopeApprovalStore",
    "DeliveryScopeApprovalWorkflow",
    "DeliveryScopeContractBundle",
    "DeliveryScopeContractCompiler",
    "DeliveryScopeContractError",
    "DeliveryScopeContractStore",
    "DeliveryScopeContractStoreError",
    "DeliveryScopeContractVersionCompiler",
    "DeliveryScopeContractVersionError",
    "ResearchTaskReportSemanticError",
    "ResearchTaskReportSemanticValidator",
    "ResearchTaskReportWorkflow",
    "ResearchTaskReportWorkflowError",
    "ResearchTaskReportWorkflowStore",
    "ResearchTaskTerminalDecisionError",
    "ResearchTaskTerminalDecisionStore",
    "ResearchTaskTerminalDecisionWorkflow",
    "classify_delivery_scope_change",
    "derive_delivery_scope_approval_id",
    "derive_delivery_scope_approval_workflow_id",
    "research_task_report_id",
]


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
