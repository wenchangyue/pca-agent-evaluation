"""Exact literature delivery proposal for a one-time task boundary.

This is scope accounting, not an executable plan or scientific approval. Original
question dependencies remain obligations until the native plan accounts for them.
"""

import json
from graphlib import CycleError, TopologicalSorter

from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.task_boundary import graph_payload_sha256
from pca_research_agent.evidence.provenance import capability_descriptor_sha256
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

PIPELINE = (
    ("SEARCH", "pca.evidence.pubmed_search", "0.2.0"),
    ("CITATION", "pca.evidence.pubmed_citation_verification", "0.1.0"),
    ("RELEVANCE", "pca.evidence.pubmed_relevance_screening", "0.1.0"),
    ("CLAIM_DIRECTION", "pca.evidence.pubmed_claim_direction_screening", "0.1.0"),
)


def _validate_dependencies(graph):
    nodes = graph["nodes"]
    ids = [node["node_id"] for node in nodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Repeated question node")
    dependencies = {}
    pairs = set()
    for node in nodes:
        requested = node["candidate_capability_classes"]
        if len(requested) != len(set(requested)):
            raise ValueError("Repeated requested capability class")
        parents = node["dependencies"]
        if (len(parents) != len(set(parents)) or node["node_id"] in parents
                or set(parents) - set(ids)):
            raise ValueError("Invalid question dependency")
        dependencies[node["node_id"]] = parents
        pairs.update((parent, node["node_id"]) for parent in parents)
    edges = [(edge["source"], edge["target"]) for edge in graph["edges"]]
    if len(edges) != len(set(edges)) or set(edges) != pairs:
        raise ValueError("Question edges differ from dependencies")
    try:
        tuple(TopologicalSorter(dependencies).static_order())
    except CycleError as error:
        raise ValueError("Cyclic question dependencies") from error


def draft_literature_scope(graph, *, registry=None, explicit_screening=False, qualitative=False):
    if qualitative and not explicit_screening:
        raise ValueError("Qualitative admission requires an explicit screening scope")
    root = resource_root()
    schema = json.loads((root / "schemas/research_question_graph.schema.json").read_text())
    check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(graph)
    if graph["status"] != "CANDIDATE":
        raise ValueError("Literature scope requires a clarified candidate graph")
    _validate_dependencies(graph)
    registry = registry or CapabilityRegistry()
    descriptors = {(d.capability_id, d.version): d for d in registry.capabilities()}
    operations = []
    for stage, capability_id, version in PIPELINE:
        descriptor = descriptors.get((capability_id, version))
        if descriptor is None:
            raise ValueError("Exact literature pipeline capability is absent")
        if descriptor.maturity.value not in {"AVAILABLE", "EXPERIMENTAL"}:
            raise ValueError("Literature pipeline capability is not executable")
        operations.append({
            "stage": stage, "capability_id": capability_id, "capability_version": version,
            "capability_class": descriptor.capability_class, "maturity": descriptor.maturity.value,
            "descriptor_sha256": capability_descriptor_sha256(descriptor),
            "approval_status": "RESEARCHER_CONFIRMATION_REQUIRED",
            "applicability_status": "NOT_YET_VALIDATED",
        })
    implemented = {o["capability_class"] for o in operations}
    nodes = []
    total_classes, matched_classes = 0, 0
    for node in graph["nodes"]:
        requested = node["candidate_capability_classes"]
        included = "evidence_search" in requested
        matched = sorted(set(requested) & implemented) if included else []
        missing = []
        for capability_class in requested:
            status = registry.get_class(capability_class).implementation_status.value
            if capability_class not in matched:
                missing.append({"capability_class": capability_class, "implementation_status": status,
                                "reason": "NOT_DELIVERED_BY_ABSTRACT_SCREENING"})
        nodes.append({
            "question_node_id": node["node_id"], "axis": node["axis"],
            "question": node["question"], "allowed_claim_level": node["allowed_claim_level"],
            "original_dependencies": list(node["dependencies"]),
            "delivery_disposition": "ABSTRACT_SCREENING_ONLY" if included else "OUTSIDE_V0_1_DELIVERY",
            "matched_requested_classes": matched, "unfulfilled_requested_classes": missing,
            "original_question_completed": False,
        })
        total_classes += len(set(requested))
        matched_classes += len(matched)
    included = [n["question_node_id"] for n in nodes if n["delivery_disposition"] == "ABSTRACT_SCREENING_ONLY"]
    dependency_obligations = [{
        "prerequisite_question_node_id": edge["source"],
        "dependent_question_node_id": edge["target"],
        "prerequisite_in_literature_scope": edge["source"] in included,
        "dependent_in_literature_scope": edge["target"] in included,
        "status": "UNSATISFIED_NOT_WAIVED",
    } for edge in graph["edges"]]
    result = {
        "schema_version": "0.2.0" if explicit_screening else "0.1.0", "status": "DRAFT_REQUIRES_RESEARCHER_CONFIRMATION",
        "graph_id": graph["graph_id"], "graph_sha256": graph_payload_sha256(graph),
        "registry_sha256": registry.registry_sha256,
        "selection_policy_registry_sha256": registry.selection_policy_registry_sha256,
        "playbook_registry_sha256": registry.playbook_registry_sha256,
        "delivery_kind": "ABSTRACT_LITERATURE_SCREENING_REPORT",
        "experimental_capability_policy": "CONFIRMATION_ALLOWS_EXACT_LIST_WITHIN_TASK_BOUNDARY",
        "capability_scope": operations, "included_literature_nodes": included,
        "original_question_scope": nodes,
        "original_dependency_obligations": dependency_obligations,
        "requested_class_count": total_classes, "matched_requested_class_count": matched_classes,
        "full_scope_claim": False, "unfulfilled_scope_must_remain_visible": True,
        "execution_authorized": False, "report_authorized": False,
        "has_literature_lane": bool(included),
        "limitations": [
            "Auxiliary relevance/direction stages do not add coverage of originally requested classes.",
            "Selection is not execution or completion, and no clinical or causal claim is authorized.",
            "The native plan must preserve original dependencies and explicit unfulfilled scope.",
        ],
    }
    if explicit_screening:
        result["screening_questions"] = [{
            "source_question_node_id": n["question_node_id"],
            "original_question": n["question"],
            "question": (
                "Within the confirmed retrieval limits, which identity/status-verified PubMed records "
                "are relevant to the original question below, and what direction or limitation does "
                "each available abstract explicitly report? Keep patient associations and experimental "
                "perturbations, species/models, exposure definitions, endpoints and counting units "
                "separate; record missing information as unknown. Classify sources only; do not infer "
                "causality, evidence strength, cross-species validity or completion of the original question. "
                "Original question (context, not a promised deliverable): " + n["question"]),
            "claim_level": "DESCRIPTIVE_SOURCE_CLASSIFICATION",
            "original_question_completed": False,
            "original_dependencies_waived": False,
        } for n in nodes if n["question_node_id"] in included]
    if qualitative:
        from pca_research_agent.reporting.abstract_admission_policy import qualitative_policy

        result.update(schema_version="0.3.0", admission_policy=qualitative_policy())
    return result
