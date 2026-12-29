"""Explicit synthetic-data registries for execution-mechanics tests only.

The production Registry intentionally identifies the two analysis workflows as
public-data workflows and therefore requires DatasetPassport admission. Tests that
exercise downstream compiler or persistence mechanics use copied descriptors whose
resource IDs are visibly synthetic and local. This fixture is not a production gate
override and never changes the checked-in Registry.
"""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ANALYSIS_CAPABILITY_FILES = (
    "spop_erg_mutual_exclusivity.json",
    "tp53_pfs_survival.json",
)
_FIXTURE_LOCK = threading.Lock()


def synthetic_analysis_registries(
    root: Path,
) -> tuple[CapabilityRegistry, AnalysisWorkflowRegistry]:
    """Return exact copied registries bound to synthetic, non-public test data."""

    fixture_root = root / ".synthetic_analysis_registry"
    capability_root = fixture_root / "capabilities"
    playbook_root = fixture_root / "research_playbooks"
    policy_root = fixture_root / "capability_policies"
    with _FIXTURE_LOCK:
        if not fixture_root.exists():
            shutil.copytree(
                PROJECT_ROOT / "registry" / "capabilities",
                capability_root,
            )
            shutil.copytree(
                PROJECT_ROOT / "registry" / "research_playbooks",
                playbook_root,
            )
            policy_root.mkdir(parents=True)
            shutil.copy2(
                PROJECT_ROOT / "registry" / "capability_policies" / "selection.json",
                policy_root / "selection.json",
            )
            for filename in _ANALYSIS_CAPABILITY_FILES:
                path = capability_root / filename
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["resource_ids"] = ["pca.test_fixture.synthetic_local_data"]
                path.write_text(
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

    capability_registry = CapabilityRegistry(
        registry_path=capability_root,
        playbook_registry_path=playbook_root,
        selection_policy_registry_path=policy_root / "selection.json",
    )
    return capability_registry, AnalysisWorkflowRegistry(capability_registry)
