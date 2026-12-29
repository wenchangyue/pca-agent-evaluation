"""Compose independently verified admission components; never trust host verdicts.

This module has no MCP-facing approval argument. Production verifiers are code
registrations, not names or success flags supplied by a language model. Until
all component implementations exist, assessment remains blocked.
"""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pca_research_agent.contract_errors import key_error
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

COMPONENTS = (
    "identity_and_reuse", "access_and_license", "cohort_and_endpoint",
    "measurement_and_processing", "method_and_statistical_unit",
)
DECISIONS = frozenset({"ACCEPT", "ACCEPT_WITH_CONTROLS", "REVIEW_REQUIRED", "REJECT_FOR_THIS_USE"})


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(
        value, error_type=ValueError, error_message="Admission inputs must be finite JSON"
    )).hexdigest()


def validate_binding(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Bind evidence to exact native execution identity, recipe and input bytes."""
    import json
    fields = {"task_id", "plan_id", "work_node_id", "question_node_id", "recipe_sha256",
              "intended_use", "statistical_unit", "inputs", "parameters"}
    if not isinstance(binding, Mapping) or set(binding) != fields:
        raise ValueError(key_error("execution admission binding", binding, fields))
    value = json.loads(canonical_json_bytes(dict(binding), error_type=ValueError,
                                          error_message="Invalid admission binding"))
    if not isinstance(value["parameters"], dict):
        raise TypeError("Recipe parameters must be an object")
    for key in fields - {"inputs", "parameters"}:
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    def sha(text):
        return isinstance(text, str) and len(text) == 64 and all(c in "0123456789abcdef" for c in text)
    if not sha(value["recipe_sha256"]):
        raise ValueError("recipe_sha256 must be a string of 64 lowercase hexadecimal characters")
    if value["statistical_unit"] not in {"PATIENT", "SPECIMEN", "SAMPLE_RECORD", "SAMPLE", "CELL", "CELL→SAMPLE", "GENE"}:
        raise ValueError("statistical_unit must be one of: PATIENT, SPECIMEN, SAMPLE_RECORD, SAMPLE, CELL, CELL→SAMPLE, GENE")
    if not isinstance(value["inputs"], dict) or not value["inputs"]:
        raise ValueError("inputs must be a nonempty object keyed by the recipe input roles")
    for role, item in value["inputs"].items():
        if (not role or not isinstance(item, dict)
                or not {"dataset_id", "release_id", "sha256"} <= set(item)
                or set(item) - {"dataset_id", "release_id", "sha256", "source_type", "relative_path"}):
            raise ValueError("Each input role must be nonempty; " + key_error("input role", item, {"dataset_id", "release_id", "sha256"}, optional={"source_type", "relative_path"}))
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ("dataset_id", "release_id")):
            raise ValueError("dataset_id and release_id must each be a nonempty string")
        if "source_type" in item and item["source_type"] not in {"LOCAL_RESEARCHER_TABLE", "PUBLIC_RELEASE"}:
            raise ValueError("source_type must be LOCAL_RESEARCHER_TABLE or PUBLIC_RELEASE")
        if "relative_path" in item:
            relative = item["relative_path"]
            if (not isinstance(relative, str) or Path(relative).is_absolute()
                    or ".." in Path(relative).parts or len(Path(relative).parts) < 2
                    or Path(relative).parts[0] != value["task_id"]
                    or Path(relative).as_posix() != relative):
                raise ValueError("Input path must remain within the task")
        if not sha(item["sha256"]):
            raise ValueError("inputs role sha256 must be a string of 64 lowercase hexadecimal characters")
    return value


@dataclass(frozen=True)
class ComponentVerification:
    """Return value of a code-owned verifier, not an accepted external payload."""
    component: str
    binding_sha256: str
    decision: str
    evidence_sha256: tuple[str, ...]
    controls_verified: bool = False
    limitations: tuple[str, ...] = ()


# No runtime host override; tests may replace this map with synthetic verifiers.
def _dispatch_verifier(component):
    def verify(binding):
        from pca_research_agent.analysis.local_admission import VERIFIERS as local
        from pca_research_agent.analysis.public_admission import VERIFIERS as public

        sources = {item.get("source_type") for item in binding["inputs"].values()}
        if sources == {"LOCAL_RESEARCHER_TABLE"}:
            return local[component](binding)
        if sources == {"PUBLIC_RELEASE"}:
            return public[component](binding)
        return ComponentVerification(
            component, _digest(binding), "REVIEW_REQUIRED", (),
            limitations=("PUBLIC_OR_UNDECLARED_DATA_REQUIRES_UPSTREAM_ASSESSMENT",),
        )
    return verify


_VERIFIERS: dict[str, Callable[[dict[str, Any]], ComponentVerification]] = {
    component: _dispatch_verifier(component) for component in COMPONENTS
}


def _focused_compilation_for_plan(root: Path, task_id: str, plan_id: str):
    from pca_research_agent.planning.focus_store import (
        FocusedPlanCompilationStore,
        FocusedPlanCompilationStoreError,
    )

    store = FocusedPlanCompilationStore(root)
    matches = []
    try:
        # Directory names locate candidates only; load verifies the entire bundle
        # and its persisted plan before any identity is used for admission.
        for path in (root / task_id / "focused_plans").iterdir():
            if not path.name.startswith("focused_compilation_"):
                continue
            compilation = store.load(task_id=task_id, focused_plan_compilation_id=path.name)
            if compilation.result.plan.plan_id == plan_id:
                matches.append(compilation.result)
    except (OSError, FocusedPlanCompilationStoreError) as error:
        raise ValueError("Cannot verify focused compilation for native plan") from error
    if len(matches) != 1:
        raise ValueError("Native plan requires one verified focused compilation")
    return matches[0]


def verify_plan_source_binding(*, root: Path, plan, decomposition_bundle_id: str,
                               question_graph: dict, scientific_review: dict,
                               question_node_ids: tuple[str, ...] = ()) -> None:
    """Verify full or persisted focused plan identity without granting admission."""
    if plan.graph_id == question_graph["graph_id"]:
        if plan.review_id != scientific_review["review_id"]:
            raise ValueError("Native plan and input source review differ")
        return
    compilation = _focused_compilation_for_plan(root, plan.task_id, plan.plan_id)
    manifest = compilation.manifest
    if (
        compilation.plan != plan
        or manifest.source_decomposition_bundle_id != decomposition_bundle_id
        or manifest.source_graph_id != question_graph["graph_id"]
        or manifest.focused_graph_id != plan.graph_id
        or manifest.focused_review_id != plan.review_id
        or any(node_id not in {item["node_id"] for item in question_graph["nodes"]}
               for node_id in question_node_ids)
    ):
        raise ValueError("Focused plan and native source binding differ")


def ready_recipe_node(store, task_id: str, plan_id: str, work_node_id: str, method: str):
    """Shared READY-plan checks, called under the native lineage lock."""
    from pca_research_agent.analysis.input_preparation import METHOD_CLASSES
    from pca_research_agent.planning.models import PlanStatus, WorkNodeStatus

    plan = store.load(task_id=task_id, plan_id=plan_id)
    if store.is_superseded(task_id=task_id, plan_id=plan_id):
        raise ValueError("Superseded plan cannot use recipe admission")
    if plan.status is not PlanStatus.READY or not plan.can_execute:
        raise ValueError("Recipe admission requires a READY native plan")
    nodes = [node for node in plan.nodes if node.work_node_id == work_node_id]
    if len(nodes) != 1 or nodes[0].status is not WorkNodeStatus.READY:
        raise ValueError("work_node_id must identify exactly one READY node in the selected plan")
    node = nodes[0]
    if node.capability_class not in METHOD_CLASSES.get(method, set()):
        raise ValueError("method must name a recipe supported by the selected WorkNode capability_class; use the recipe matched to this node")
    return plan, node


def prepare_native_recipe_binding(*, runs_root: Path, task_id: str, plan_id: str,
                                    work_node_id: str, decomposition_bundle_id: str,
                                    method: str, parameters: dict, inputs: dict,
                                    statistical_unit: str) -> dict[str, Any]:
    """Rebuild native scope and exact bytes for admission or local confirmation.

    This binding grants nothing. Execution must retain the native lineage/attempt
    lock and independently satisfy scope, registration and runtime start rules.
    """
    from pca_research_agent.analysis.input_preparation import prepare_task_inputs
    from pca_research_agent.decomposition.execution_constraints import (
        DATA_ANALYSIS_PROHIBITED,
        canonical_execution_constraints,
    )
    from pca_research_agent.decomposition.store import (
        TaskDecompositionBundleStore,
        TaskDecompositionBundleStoreError,
    )
    from pca_research_agent.planning.store import ResearchPlanStore

    root = runs_root.expanduser().resolve()
    store = ResearchPlanStore(root)
    with store.lineage_lock(task_id=task_id):
        plan, node = ready_recipe_node(store, task_id, plan_id, work_node_id, method)
        try:
            bundle = TaskDecompositionBundleStore(root).load(
                task_id=task_id, decomposition_bundle_id=decomposition_bundle_id)
        except TaskDecompositionBundleStoreError as error:
            raise ValueError("Cannot verify native source bundle") from error
        source_graph_id = bundle.question_graph["graph_id"]
        verify_plan_source_binding(
            root=root, plan=plan, decomposition_bundle_id=decomposition_bundle_id,
            question_graph=bundle.question_graph, scientific_review=bundle.scientific_review,
            question_node_ids=(node.question_node_id,),
        )
        source_review_id = bundle.scientific_review["review_id"]
        prepared = prepare_task_inputs(
            runs_root=root, task_id=task_id, decomposition_bundle_id=decomposition_bundle_id,
            expected_graph_id=source_graph_id, question_node_id=node.question_node_id,
            method=method, parameters=parameters, inputs=inputs)
        record = prepared["record"]
        if record["review_id"] != source_review_id:
            raise ValueError("Native plan and input source review differ")
        if DATA_ANALYSIS_PROHIBITED in canonical_execution_constraints(record["execution_constraints"]):
            raise ValueError("Researcher prohibits analysis; admission cannot override this")
        return validate_binding({
            "task_id": task_id, "plan_id": plan_id, "work_node_id": work_node_id,
            "question_node_id": node.question_node_id, "recipe_sha256": record["recipe_sha256"],
            "intended_use": method, "statistical_unit": statistical_unit,
            "parameters": record["parameters"],
            "inputs": {role: {"dataset_id": item["dataset_id"], "release_id": item["release_id"],
                              "sha256": item["artifact"]["sha256"],
                              "relative_path": item["artifact"]["relative_path"],
                              **({"source_type": item["source_type"]} if "source_type" in item else {})}
                       for role, item in record["inputs"].items()},
        })


def require_native_recipe_admission(*, runs_root: Path, task_id: str, plan_id: str,
                                    work_node_id: str, decomposition_bundle_id: str,
                                    method: str, parameters: dict, inputs: dict,
                                    statistical_unit: str) -> dict[str, Any]:
    """Reverify native scope and input bytes, then require all production components."""
    binding = prepare_native_recipe_binding(
        runs_root=runs_root, task_id=task_id, plan_id=plan_id, work_node_id=work_node_id,
        decomposition_bundle_id=decomposition_bundle_id, method=method,
        parameters=parameters, inputs=inputs, statistical_unit=statistical_unit,
    )
    assessment = assess_dataset_admission(binding, runs_root=runs_root)
    if not assessment["passport_verified"]:
        raise DatasetAdmissionBlocked(assessment)
    return assessment


class DatasetAdmissionBlocked(ValueError):
    """Keep the exact missing or rejecting evidence visible to the native caller."""

    def __init__(self, assessment: dict[str, Any]):
        super().__init__("Dataset admission blocked: " + "; ".join(assessment["blockers"]))
        self.assessment = assessment


def assess_dataset_admission(binding: Mapping[str, Any], *, runs_root: Path | None = None) -> dict[str, Any]:
    """Supply a code-owned filesystem context, never a caller-provided verdict."""
    from pca_research_agent.analysis.local_admission import RUNS_ROOT

    token = RUNS_ROOT.set(runs_root.expanduser().resolve() if runs_root is not None else None)
    try:
        return _assess_dataset_admission(binding)
    finally:
        RUNS_ROOT.reset(token)


def _assess_dataset_admission(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute components for this binding; return missing evidence explicitly.

No persisted user-written passport or supplied verdict is consumed. This is a
composition check, not verification of actual input bytes/current native plan;
the executor must verify those before using it and retain absolute prohibitions.
"""
    value = validate_binding(binding)
    binding_hash = _digest(value)
    records, blockers = [], []
    for component in COMPONENTS:
        verifier = _VERIFIERS.get(component)
        if verifier is None:
            records.append({"component": component, "status": "NO_REGISTERED_IMPLEMENTATION",
                            "decision": "REVIEW_REQUIRED", "evidence_sha256": [], "limitations": []})
            blockers.append(component + ":NO_REGISTERED_IMPLEMENTATION")
            continue
        # Independent detached input prevents one verifier from changing another's scope.
        result = verifier(validate_binding(value))
        if not isinstance(result, ComponentVerification) or result.component != component:
            raise ValueError("Verifier returned the wrong component")
        if result.binding_sha256 != binding_hash or result.decision not in DECISIONS:
            raise ValueError("Verifier binding or decision mismatch")
        if type(result.controls_verified) is not bool:
            raise ValueError("Control verification must be explicit")
        if any(not isinstance(h, str) or len(h) != 64 or any(c not in "0123456789abcdef" for c in h)
               for h in result.evidence_sha256):
            raise ValueError("Invalid evidence hash")
        if result.decision in {"ACCEPT", "ACCEPT_WITH_CONTROLS"} and not result.evidence_sha256:
            raise ValueError("Positive component lacks verified evidence")
        if result.decision == "ACCEPT_WITH_CONTROLS" and not result.controls_verified:
            raise ValueError("Unverified controls cannot support admission")
        records.append({"component": component, "status": "VERIFIED_COMPONENT",
                        "decision": result.decision, "evidence_sha256": list(result.evidence_sha256),
                        "limitations": list(result.limitations)})
        if result.decision in {"REVIEW_REQUIRED", "REJECT_FOR_THIS_USE"}:
            blockers.append(component + ":" + result.decision)
    decisions = {r["decision"] for r in records}
    decision = ("REJECT_FOR_THIS_USE" if "REJECT_FOR_THIS_USE" in decisions else
                "REVIEW_REQUIRED" if blockers else
                "ACCEPT_WITH_CONTROLS" if "ACCEPT_WITH_CONTROLS" in decisions else "ACCEPT")
    return {"schema_version": "dataset_admission.v1", "binding": value,
            "binding_sha256": binding_hash, "decision": decision, "components": records,
            "blockers": blockers, "passport_verified": not blockers,
            "execution_authorized": False}
