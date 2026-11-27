"""Planning-only matching of curated tools; availability never grants execution."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, date, datetime
from importlib import metadata
from pathlib import Path

from pca_research_agent.decomposition.playbooks import locate_default_registry


def _availability(tool_id):
    # Fixed probes, never execute registry-provided commands or import third-party code.
    if tool_id == "python.base":
        return {"status": "PRESENT_VERSION_ONLY", "version": sys.version.split()[0],
                "executable": sys.executable}
    if tool_id in {"python.lifelines", "python.scanpy"}:
        try:
            version = metadata.version(tool_id.split(".", 1)[1])
        except metadata.PackageNotFoundError:
            return {"status": "NOT_INSTALLED_IN_CURRENT_PYTHON"}
        return {"status": "PRESENT_REQUIRES_ISOLATED_VERIFIER_CHECK" if tool_id == "python.lifelines"
                else "PRESENT_VERSION_ONLY", "version": version, "executable": sys.executable}
    packages = {"r.ggplot2": "ggplot2", "r.survival": "survival",
                "r.DESeq2": "DESeq2", "r.fgsea": "fgsea", "r.Seurat": "Seurat"}
    if tool_id not in {"r.base", *packages}:
        return {"status": "REMOTE_NOT_PROBED" if tool_id in
                {"ncbi.eutilities", "cbioportal.public_api"} else "NO_REGISTERED_PROBE"}
    executable = shutil.which("Rscript")
    if not executable:
        return {"status": "NOT_INSTALLED"}
    expression = ("cat(R.version.string)" if tool_id == "r.base" else
                  f"cat(as.character(utils::packageVersion('{packages[tool_id]}')))")
    try:
        result = subprocess.run([executable, "--vanilla", "-e", expression],
                                capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {"status": "PROBE_FAILED"}
    return {"status": "PRESENT_VERSION_ONLY" if result.returncode == 0 else "PROBE_FAILED",
            "version": result.stdout.strip()[:200] if result.returncode == 0 else None,
            "executable": executable}


def select_tools(tasks, *, input_type=None, task_inputs=None, probe_local=False, registry_path=None):
    """Host supplies explicit tasks/data type; do not infer intent from keywords."""
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(t, str) or not t.strip() for t in tasks)):
        raise ValueError("tasks must be a nonempty list of task names")
    if input_type is not None and (not isinstance(input_type, str) or not input_type.strip()):
        raise ValueError("input_type must be a nonempty string or null")
    if not isinstance(probe_local, bool):
        raise TypeError("probe_local must be boolean")
    task_inputs = {} if task_inputs is None else task_inputs
    if (not isinstance(task_inputs, dict) or any(k not in tasks for k in task_inputs)
            or any(not isinstance(v, str) or not v.strip() for v in task_inputs.values())):
        raise ValueError("task_inputs must map requested tasks to nonempty input types")
    root = Path(registry_path) if registry_path else locate_default_registry().parent / "tools"
    entries = {}
    for path in sorted(root.glob("*.json")):
        raw = path.read_bytes()
        entry = json.loads(raw)
        selection = entry.get("selection")
        if selection is None:
            continue
        for field in ("tasks", "input_types", "dependencies", "limits", "outputs"):
            value = selection.get(field)
            if not isinstance(value, list) or any(not isinstance(x, str) or not x for x in value):
                raise ValueError(f"Invalid {field}: {path.name}")
        tool_id = entry["tool_id"]
        if tool_id in entries:
            raise ValueError("Duplicate tool ID")
        entries[tool_id] = (entry, hashlib.sha256(raw).hexdigest())
    chosen, gaps, mismatches, unspecified = {}, [], [], []

    def add(tool_id, reason, trail=()):
        if tool_id in trail:
            raise ValueError("Cyclic tool dependencies")
        if tool_id not in entries:
            raise ValueError(f"Unregistered dependency: {tool_id}")
        entry, digest = entries[tool_id]
        if tool_id in chosen:
            chosen[tool_id]["reasons"].append(reason)
            return
        for dependency in entry["selection"]["dependencies"]:
            add(dependency, f"dependency of {tool_id}", (*trail, tool_id))
        chosen[tool_id] = {
            "tool": entry, "entry_sha256": digest, "reasons": [reason],
            "availability": _availability(tool_id) if probe_local else {"status": "NOT_CHECKED"},
            "compatibility": "REQUIRES_TASK_AND_VERSION_VALIDATION",
            "execution_authorized": False, "installation_authorized": False,
            "refresh_required": ((datetime.now(UTC).date() - date.fromisoformat(entry["checked_on"])).days
                                 not in range(entry.get("refresh_after_days", 180) + 1))
            if entry.get("checked_on") else None,
            "acquisition": {"status": "PLAN_ONLY_REQUIRES_AUTHORIZATION",
                            "instructions": entry.get("installation", "Use the official documentation; do not auto-install.")},
        }

    for task in dict.fromkeys(tasks):
        requested_input = task_inputs.get(task, input_type)
        if requested_input is None:
            unspecified.append(task)
        matched = []
        for tool_id, (entry, _) in entries.items():
            selection = entry["selection"]
            if task not in selection["tasks"]:
                continue
            if requested_input and requested_input not in selection["input_types"]:
                mismatches.append({"tool_id": tool_id, "task": task, "input_type": requested_input})
                continue
            matched.append(tool_id)
            add(tool_id, task)
        if not matched:
            gaps.append(task)
    return {
        "status": "CATALOG_GAP" if gaps else "INPUT_DETAILS_REQUIRED" if unspecified else "TOOLS_FOR_REVIEW",
        "tools": list(chosen.values()), "uncovered_tasks": gaps, "input_mismatches": mismatches,
        "tasks_needing_input_type": unspecified,
        "input_type_verified": False,
        "instructions": "Host chooses explicit task and input type after research_task_intake. "
        "Candidates are not executable Capabilities. Missing dependencies require a separately "
        "authorized isolated installation; never auto-install. Version presence is not a smoke "
        "test or compatibility proof. Data downloads/analysis still require verified Passport "
        "and a task-scoped execution contract. Unknown tasks stay gaps; do not substitute a "
        "fixed gene workflow or the optional lifelines verifier for a primary analysis.",
    }
