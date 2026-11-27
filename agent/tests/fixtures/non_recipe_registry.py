"""Test-only pre-recipe registry view for fixtures requiring missing analyses."""

import json
import threading
from functools import cache
from pathlib import Path

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry


class _NonRecipeWorkflowRegistry(AnalysisWorkflowRegistry):
    def __init__(self, source, subset):
        super().__init__(source)
        self._capability_registry = subset
        self._registrations = tuple(
            item for item in self._registrations
            if not item.capability_id.startswith("pca.recipe.")
        )
        self._validate()


def non_recipe_registries(root: Path, source: CapabilityRegistry | None = None):
    """Load a consistent subset without modifying the source registry."""
    source = source or CapabilityRegistry()
    target = root / "non_recipe_capabilities"
    target.mkdir()
    retained_classes = set()
    excluded = set()
    for path in source.registry_path.glob("*.json"):
        if path.name == "classes.json":
            continue
        payload = json.loads(path.read_text())
        if payload["capability_id"].startswith("pca.recipe."):
            excluded.add(payload["capability_id"])
            continue
        if payload["maturity"] != "DEPRECATED":
            retained_classes.add(payload["capability_class"])
        (target / path.name).write_text(json.dumps(payload))
    assert len(excluded) == 6
    catalog = json.loads((source.registry_path / "classes.json").read_text())
    for item in catalog["classes"]:
        item["implementation_status"] = (
            "REGISTERED_IMPLEMENTATION" if item["class_id"] in retained_classes
            else "NO_REGISTERED_IMPLEMENTATION"
        )
    (target / "classes.json").write_text(json.dumps(catalog))
    policy = json.loads(source.selection_policy_registry_path.read_text())
    for key in ("policies", "unconstrained_capabilities"):
        policy[key] = [
            item for item in policy[key] if item["capability_id"] not in excluded
        ]
    policy_path = root / "non_recipe_selection.json"
    policy_path.write_text(json.dumps(policy))
    subset = CapabilityRegistry(
        registry_path=target,
        playbook_registry_path=source.playbook_registry_path,
        selection_policy_registry_path=policy_path,
    )
    return subset, _NonRecipeWorkflowRegistry(source, subset)


_LEGACY_REGISTRY_LOCK = threading.Lock()


@cache
def _legacy_registries(root: Path, synthetic: bool):
    source = None
    if synthetic:
        from tests.fixtures.synthetic_analysis_registry import synthetic_analysis_registries

        source, _ = synthetic_analysis_registries(root)
    fixture_root = root / (".legacy_synthetic_registry" if synthetic else ".legacy_registry")
    fixture_root.mkdir(parents=True, exist_ok=True)
    return non_recipe_registries(fixture_root, source)


def legacy_registries(root: Path, *, synthetic: bool = False):
    """Reuse one pre-recipe view across restart and concurrent test clients."""
    with _LEGACY_REGISTRY_LOCK:
        return _legacy_registries(root, synthetic)


def legacy_registry_kwargs(root: Path):
    """Constructor arguments for legacy bridge/coordinator fixtures."""
    capabilities, workflows = legacy_registries(root)
    return {"capability_registry": capabilities, "workflow_registry": workflows}
