"""Registry linking Capability descriptors to executable analysis workflows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

from pca_research_agent.analysis.recipe_runner import RecipeWorkflow
from pca_research_agent.analysis.recipes import RECIPES
from pca_research_agent.analysis.spop_erg import SpopErgMutualExclusivityWorkflow
from pca_research_agent.analysis.tp53_pfs import Tp53PfsSurvivalWorkflow
from pca_research_agent.capabilities.registry import CapabilityRegistry


class AnalysisWorkflowRegistryError(ValueError):
    """Raised when workflow and Capability registrations disagree."""


@dataclass(frozen=True, slots=True)
class AnalysisWorkflowRegistration:
    cli_name: str
    workflow_id: str
    workflow_version: str
    capability_id: str
    capability_version: str
    adapter: str
    factory: Callable[[], Any]


class AnalysisWorkflowRegistry:
    def __init__(self, capability_registry: CapabilityRegistry | None = None) -> None:
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._registrations = (
            AnalysisWorkflowRegistration(
                cli_name="spop-erg-mutual-exclusivity",
                workflow_id="pca.genomics.spop_erg_mutual_exclusivity",
                workflow_version="0.1.0",
                capability_id="pca.genomics.spop_erg_mutual_exclusivity",
                capability_version="0.1.0",
                adapter=(
                    "pca_research_agent.analysis.spop_erg."
                    "SpopErgMutualExclusivityWorkflow"
                ),
                factory=SpopErgMutualExclusivityWorkflow,
            ),
            AnalysisWorkflowRegistration(
                cli_name="tp53-pfs-survival",
                workflow_id="pca.survival.tp53_pfs",
                workflow_version="0.1.0",
                capability_id="pca.survival.tp53_pfs",
                capability_version="0.1.0",
                adapter=(
                    "pca_research_agent.analysis.tp53_pfs."
                    "Tp53PfsSurvivalWorkflow"
                ),
                factory=Tp53PfsSurvivalWorkflow,
            ),
        ) + tuple(
            AnalysisWorkflowRegistration(
                cli_name="recipe-" + method.replace("_", "-"),
                workflow_id=f"pca.recipe.{method}",
                workflow_version="0.1.0",
                capability_id=f"pca.recipe.{method}",
                capability_version="0.1.0",
                adapter="pca_research_agent.analysis.recipe_runner.RecipeWorkflow",
                factory=partial(RecipeWorkflow, method),
            )
            for method in RECIPES
        )
        self._validate()

    def cli_names(self) -> tuple[str, ...]:
        return tuple(item.cli_name for item in self._registrations)

    def by_cli_name(self, cli_name: str) -> AnalysisWorkflowRegistration:
        return self._find("cli_name", cli_name)

    def by_capability(
        self,
        capability_id: str,
        capability_version: str,
    ) -> AnalysisWorkflowRegistration:
        matches = [
            item
            for item in self._registrations
            if item.capability_id == capability_id
            and item.capability_version == capability_version
        ]
        if len(matches) != 1:
            raise AnalysisWorkflowRegistryError(
                "No unique registered analysis workflow for "
                f"{capability_id}@{capability_version}"
            )
        return matches[0]

    def requires_native_admission(self, capability_id: str, version: str) -> bool:
        """Identify recipes by their registered adapter, not capability naming."""
        return any(
            item.capability_id == capability_id
            and item.capability_version == version
            and item.adapter == f"{RecipeWorkflow.__module__}.{RecipeWorkflow.__qualname__}"
            for item in self._registrations
        )

    def _find(self, field: str, value: str) -> AnalysisWorkflowRegistration:
        matches = [
            item for item in self._registrations if getattr(item, field) == value
        ]
        if len(matches) != 1:
            raise AnalysisWorkflowRegistryError(
                f"No unique analysis workflow where {field}={value!r}"
            )
        return matches[0]

    def _validate(self) -> None:
        if len(set(self.cli_names())) != len(self._registrations):
            raise AnalysisWorkflowRegistryError("Duplicate analysis workflow CLI name")
        descriptors = {
            (item.capability_id, item.version): item
            for item in self._capability_registry.capabilities()
        }
        for registration in self._registrations:
            descriptor = descriptors.get(
                (
                    registration.capability_id,
                    registration.capability_version,
                )
            )
            if descriptor is None:
                raise AnalysisWorkflowRegistryError(
                    "Workflow registration lacks an exact Capability descriptor: "
                    f"{registration.capability_id}@"
                    f"{registration.capability_version}"
                )
            if descriptor.adapter != registration.adapter:
                raise AnalysisWorkflowRegistryError(
                    f"Adapter mismatch for {registration.capability_id}"
                )
            if (
                registration.workflow_id != registration.capability_id
                or registration.workflow_version
                != registration.capability_version
            ):
                raise AnalysisWorkflowRegistryError(
                    "Plan Runtime requires workflow ID/version to match the exact "
                    f"Capability: {registration.capability_id}@"
                    f"{registration.capability_version}"
                )
