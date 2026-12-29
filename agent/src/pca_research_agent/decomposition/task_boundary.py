"""Derive a non-executing literature-only boundary from native question nodes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from pca_research_agent.decomposition.models import GraphStatus, ResearchQuestionGraph
from pca_research_agent.decomposition.playbooks import PlaybookRegistry
from pca_research_agent.schema_validation import check_schema


def graph_sha256(graph: ResearchQuestionGraph) -> str:
    return graph_payload_sha256(graph.to_dict())


def graph_payload_sha256(payload: dict[str, Any]) -> str:
    """Preserve the front-door graph identity encoding when reading JSON back."""
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode()).hexdigest()


def draft_task_boundary(
    graph: ResearchQuestionGraph, *, cost_ceiling_usd: float = 0.0, max_attempts: int = 2,
    registry_path: Path | None = None,
) -> dict[str, Any]:
    if graph.status is not GraphStatus.CANDIDATE or not graph.nodes:
        raise ValueError("Boundary requires a clarified candidate graph")
    if (isinstance(cost_ceiling_usd, bool) or not math.isfinite(cost_ceiling_usd)
            or cost_ceiling_usd < 0):
        raise ValueError("Cost ceiling must be a finite nonnegative number")
    if type(max_attempts) is not int or not 1 <= max_attempts <= 2:
        raise ValueError("max_attempts must be 1 or 2")
    registry = PlaybookRegistry(registry_path)
    for node in graph.nodes:
        playbook = registry.get(node.source_playbook.playbook_id)
        axes = [axis for axis in playbook.axes if axis.axis_id == node.axis]
        if (len(axes) != 1 or playbook.version != node.source_playbook.version
                or axes[0].allowed_claim_level != node.allowed_claim_level):
            raise ValueError("Question node claim ceiling differs from Registry")
    return {
        "schema_version": "1.0.0", "status": "DRAFT_REQUIRES_RESEARCHER_CONFIRMATION",
        "graph_id": graph.graph_id, "graph_sha256": graph_sha256(graph),
        "cost_ceiling_usd": float(cost_ceiling_usd), "network_scope": ["NCBI_EUTILS"],
        "data_scope": {
            "allowed_sources": ["PUBMED_METADATA_AND_ABSTRACTS"],
            "public_dataset_download": False, "public_dataset_analysis": False,
            "dataset_passport_required": False,
        },
        "claim_ceilings": [
            {"node_id": node.node_id, "axis": node.axis,
             "playbook_id": node.source_playbook.playbook_id,
             "playbook_version": node.source_playbook.version,
             "allowed_claim_level": node.allowed_claim_level}
            for node in graph.nodes
        ],
        "retrieval_limits": {"retmax": 20, "maximum_unbounded_total_count": 20, "max_records": 20},
        "max_attempts": max_attempts,
        "stop_conditions": ["BOUNDARY_EXCEEDED", "PROVENANCE_INTEGRITY_FAILURE",
                            "NO_ADMISSIBLE_CLAIMS", "RESEARCHER_ABANDONED"],
        "network_authorized": False, "model_execution_authorized": False,
        "scientific_review_required": True,
    }


def validate_task_boundary(
    boundary: dict[str, Any], graph: ResearchQuestionGraph, *, schema_path: Path,
    registry_path: Path | None = None,
) -> None:
    schema = json.loads(schema_path.read_text())
    check_schema(schema)
    Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(
        boundary,
    )
    expected = draft_task_boundary(
        graph, cost_ceiling_usd=boundary["cost_ceiling_usd"],
        max_attempts=boundary["max_attempts"],
        registry_path=registry_path,
    )
    # Do not accept schema-valid rewrites of ceilings, graph bindings or stops.
    if boundary != expected:
        raise ValueError("Boundary differs from the native graph-derived draft")
