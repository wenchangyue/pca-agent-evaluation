"""Bind recipe inputs to verified native planning sources without executing them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pca_research_agent.analysis.recipes import prepare_recipe
from pca_research_agent.contract_errors import key_error
from pca_research_agent.coordinator.input_binding import _verify_reference
from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

METHOD_CLASSES = {
    "cohort_selection": {"cohort_validation", "dataset_discovery"},
    "genomic_association": {"genomic_analysis"},
    "survival_cox": {"survival_analysis"},
    "differential_expression": {"bulk_analysis", "pseudobulk_analysis"},
    "preranked_enrichment": {"enrichment_analysis"},
    "single_cell_preprocess": {"single_cell_analysis"},
}
MAX_INPUT_BYTES = 32 * 1024 * 1024


def verify_task_recipe_source(*, runs_root: Path, task_id: str, decomposition_bundle_id: str,
                              expected_graph_id: str, question_node_id: str,
                              method: str, parameters: dict):
    """Verify planning sources and parameters without requiring downloaded files."""
    recipe = prepare_recipe(method, parameters)
    if recipe["status"] != "RECIPE_PREPARED_NOT_AUTHORIZED":
        raise ValueError(
            "Complete valid recipe parameters are required; missing keys: "
            f"{recipe['missing_parameters']}; parameter errors: {recipe['parameter_errors']}; "
            f"required keys: {recipe['parameter_schema']['required']}"
        )
    root = runs_root.expanduser().resolve()
    bundle = TaskDecompositionBundleStore(root).load(
        task_id=task_id, decomposition_bundle_id=decomposition_bundle_id)
    graph, review = bundle.question_graph, bundle.scientific_review
    if graph["graph_id"] != expected_graph_id:
        raise ValueError("expected_graph_id must equal question_graph.graph_id from the selected decomposition bundle")
    matches = [n for n in graph["nodes"] if n["node_id"] == question_node_id]
    if len(matches) != 1:
        raise ValueError("question_node_id must identify exactly one node in the selected bundle question_graph.nodes")
    node = matches[0]
    if not METHOD_CLASSES[method].intersection(node["candidate_capability_classes"]):
        raise ValueError("Recipe does not match the question's candidate capability classes")
    node_reviews = [n for n in review["node_reviews"] if n["node_id"] == question_node_id]
    if review["status"] != "APPROVED" or len(node_reviews) != 1 or node_reviews[0]["verdict"] != "KEEP":
        raise ValueError("Question requires an approved native review with KEEP verdict")
    return recipe, bundle, node


def prepare_task_inputs(*, runs_root: Path, task_id: str, decomposition_bundle_id: str,
                        expected_graph_id: str, question_node_id: str, method: str,
                        parameters: dict, inputs: dict) -> dict:
    """Hash already-local bounded artifacts; do not parse tables or issue a Passport.

    The caller receives a detached preparation record, not a stored WorkNode binding.
    A future executor must reverify it under native execution authority.
    """
    root = runs_root.expanduser().resolve()
    recipe, bundle, node = verify_task_recipe_source(
        runs_root=root, task_id=task_id, decomposition_bundle_id=decomposition_bundle_id,
        expected_graph_id=expected_graph_id, question_node_id=question_node_id,
        method=method, parameters=parameters,
    )
    graph, review = bundle.question_graph, bundle.scientific_review
    if not isinstance(inputs, dict) or set(inputs) != set(recipe["input_roles"]):
        raise ValueError(key_error("inputs", inputs, recipe["input_roles"]))
    content = canonical_json_bytes(inputs, error_type=ValueError, error_message="Invalid inputs")
    inputs = json.loads(content)
    for item in inputs.values():
        if (not isinstance(item, dict) or not {"artifact", "dataset_id", "release_id"} <= set(item)
                or set(item) - {"artifact", "dataset_id", "release_id", "source_type"}):
            raise ValueError(key_error("inputs role", item, {"artifact", "dataset_id", "release_id"}, optional={"source_type"}))
        if any(not isinstance(item[k], str) or not item[k].strip() for k in ("dataset_id", "release_id")):
            raise ValueError("Each input dataset_id and release_id must be a nonempty string; this binding does not verify these declarations")
        if "source_type" in item and item["source_type"] not in {"LOCAL_RESEARCHER_TABLE", "PUBLIC_RELEASE"}:
            raise ValueError("source_type must be LOCAL_RESEARCHER_TABLE or PUBLIC_RELEASE")
        ref = item["artifact"]
        if not isinstance(ref, dict) or not isinstance(ref.get("relative_path"), str):
            raise TypeError("artifact must be an object with relative_path as a string; required keys: artifact_type, relative_path, sha256, byte_size, media_type")
        path = Path(ref["relative_path"])
        if path.is_absolute() or ".." in path.parts or len(path.parts) < 2 or path.parts[0] != task_id:
            raise ValueError("Input artifact must remain within the same task")
        if (type(ref.get("byte_size")) is not int or not 0 < ref["byte_size"] <= MAX_INPUT_BYTES
                or (root / path).stat().st_size > MAX_INPUT_BYTES):
            raise ValueError("artifact.byte_size must be an integer from 1 through 33554432; the file must also be at most 32 MiB")
        if ref.get("media_type") != "text/tab-separated-values":
            raise ValueError("artifact.media_type must be text/tab-separated-values")
        _verify_reference(root, ref)  # Native path/symlink, private-file and hash checks.
    record = {
        "task_id": task_id, "decomposition_bundle_id": decomposition_bundle_id,
        "source_manifest": bundle.manifest_artifact, "graph_id": expected_graph_id,
        "question_node_id": question_node_id, "review_id": review["review_id"],
        "question": node["question"], "intent_id": graph["intent"]["intent_id"],
        "execution_constraints": graph["intent"]["constraints"],
        "recipe_sha256": recipe["recipe_sha256"], "method": method,
        "parameters": recipe["parameters"], "inputs": inputs,
    }
    digest = hashlib.sha256(canonical_json_bytes(
        record, error_type=ValueError, error_message="Invalid preparation record")).hexdigest()
    return {"status": "TASK_INPUTS_PREPARED_NOT_AUTHORIZED", "preparation_sha256": digest,
            "record": record, "input_bytes_verified": True, "input_semantics_verified": False,
            "dataset_identity_verified": False, "passport_verified": False,
            "execution_authorized": False, "native_work_node_binding_persisted": False,
            "missing_dependencies": ["NATIVE_ANALYSIS_EXECUTION_CONTRACT_REQUIRED",
                                     "VERIFIED_USE_MATCHED_DATASET_PASSPORT_REQUIRED"],
            "limitations": "Class compatibility is not scientific method approval. Dataset/release "
            "labels are declarations. This hashes existing local files only; no analysis or download. "
            "Do not use this record as a native WorkNode input binding or execution release."}
