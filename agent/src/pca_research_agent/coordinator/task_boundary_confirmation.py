"""One explicit task-boundary confirmation, not per-action permission packets.

A confirmed candidate still needs independent scientific review before research
execution. This module does not assert that review or grant report completion.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

from jsonschema import Draft202012Validator, FormatChecker

from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
from pca_research_agent.decomposition.front_door import prepare_research
from pca_research_agent.decomposition.playbooks import PlaybookRegistry, locate_default_registry
from pca_research_agent.decomposition.task_boundary import graph_payload_sha256
from pca_research_agent.planning.task_literature_scope import draft_literature_scope
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.model_budget import TaskModelEnvelope
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from pca_research_agent.schema_validation import check_schema


def literature_review_policy():
    return {"contract": "literature_scope_review.v1", "review_target": "EXECUTABLE_LITERATURE_SCOPE_ONLY",
            "full_question_approval_granted": False, "original_dependencies_waived": False}


def packet_sha256(value: dict) -> str:
    return hashlib.sha256(canonical_json_bytes(
        value, error_type=ValueError, error_message="Invalid boundary packet",
    )).hexdigest()


def _plain(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _schema(name, payload):
    schema = json.loads((resource_root() / "schemas" / name).read_text())
    check_schema(schema)
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)


def envelope_from_packet(packet: dict) -> TaskModelEnvelope:
    values = dict(packet["model_envelope"])
    values["stages"] = tuple(values["stages"])
    return TaskModelEnvelope(**values)


def validate_confirmation_packet(packet: dict, *, runs_root=None) -> None:
    """Recheck source bindings and current Registry, without network access."""
    version = packet.get("schema_version")
    fields = {"schema_version", "task_id", "front_door", "model_envelope"}
    if version in {"1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}:
        fields.add("delivery_scope")
    if version == "1.7.0":
        fields.add("review_policy")
        if packet.get("review_policy") != literature_review_policy():
            raise ValueError("Invalid literature-only review policy")
    if set(packet) != fields or version not in {"1.0.0", "1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}:
        raise ValueError("Invalid task-boundary packet")
    draft = packet["front_door"]
    semantic = version in {"1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}
    if semantic:
        from pca_research_agent.coordinator.semantic_confirmation import validate_semantic_draft

        if draft["preparation"]["task_id"] == packet["task_id"]:
            raise ValueError("Research and preparation require distinct native tasks")
        validate_semantic_draft(draft, runs_root=runs_root)
    if (draft["status"] != "AWAITING_TASK_BOUNDARY_CONFIRMATION"
            or draft["mode"] != ("RECORDED_SEMANTIC_PREPARATION_NOT_AUTHORIZATION" if semantic
                                 else "OFFLINE_PREPARATION_NOT_AUTHORIZATION")
            or draft["semantic_source"] != ("STRUCTURED_MODEL" if semantic else "PLAYBOOK_FALLBACK")
            or draft["scientific_review_required"] is not True
            or draft["permissions"] != {
                "network_authorized": False, "model_execution_authorized": False,
                "report_authorized": False, "research_task_completed": False,
            } or draft["unverified_symbols"] or draft["clarification_slots"]):
        raise ValueError("Front door is not ready for boundary confirmation")
    graph, boundary = draft["research_question_graph"], draft["task_boundary"]
    _schema("research_question_graph.schema.json", graph)
    _schema("task_boundary_draft.schema.json", boundary)
    if (graph["status"] != "CANDIDATE" or not graph["nodes"]
            or graph["graph_id"] != boundary["graph_id"]
            or graph_payload_sha256(graph) != boundary["graph_sha256"]):
        raise ValueError("Candidate graph does not match the boundary")
    registry_root = locate_default_registry()
    current = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted(registry_root.glob("*.json"))}
    if draft["registry_files_sha256"] != current:
        raise ValueError("Boundary Registry snapshot is stale")
    registry = PlaybookRegistry(registry_root)
    ceilings = []
    for node in graph["nodes"]:
        source = node["source_playbook"]
        playbook = registry.get(source["playbook_id"])
        axes = [axis for axis in playbook.axes if axis.axis_id == node["axis"]]
        if (len(axes) != 1 or playbook.version != source["version"]
                or axes[0].allowed_claim_level != node["allowed_claim_level"]):
            raise ValueError("Candidate claim ceiling differs from Registry")
        ceilings.append({"node_id": node["node_id"], "axis": node["axis"],
                         "playbook_id": source["playbook_id"], "playbook_version": source["version"],
                         "allowed_claim_level": node["allowed_claim_level"]})
    if ceilings != boundary["claim_ceilings"]:
        raise ValueError("Boundary does not cover the exact candidate nodes")
    if version in {"1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}:
        expected_scope = draft_literature_scope(graph, explicit_screening=version in {"1.5.0", "1.6.0", "1.7.0"},
                                               qualitative=version in {"1.6.0", "1.7.0"})
        if packet_sha256(packet["delivery_scope"]) != packet_sha256(expected_scope):
            raise ValueError("Boundary delivery scope differs from its exact graph and Registry")
        if not expected_scope["has_literature_lane"]:
            raise ValueError("Boundary has no supported literature delivery lane")
    envelope = envelope_from_packet(packet)
    if version == "1.7.0" and ("literature_scope_review" not in envelope.stages
                              or "scientific_review" in envelope.stages):
        raise ValueError("Literature-only boundary requires its distinct review operation")
    if (envelope.task_id != packet["task_id"]
            or envelope.boundary_sha256 != packet_sha256(boundary)
            or envelope.cost_ceiling_usd != boundary["cost_ceiling_usd"]
            or envelope.max_attempts != boundary["max_attempts"]):
        raise ValueError("Model envelope differs from the confirmed task limits")


def prepare_confirmation_packet(
    draft: dict, envelope: TaskModelEnvelope, *, symbols: HGNCApprovedSymbols,
    schema_version: str = "1.1.0", runs_root=None,
) -> dict:
    """Replay the actual structured answers; never replace them with demo answers.

    The caller must resolve symbols from its verified HGNC installation. A user-
    supplied hash without verified origin is not a reference installation.
    """
    boundary = draft["task_boundary"]
    if schema_version in {"1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}:
        from pca_research_agent.coordinator.semantic_confirmation import recorded_semantic_draft

        if runs_root is None:
            raise ValueError("Semantic confirmation requires native preparation receipts")
        replay = recorded_semantic_draft(runs_root=runs_root, preparation=draft["preparation"],
            symbols=symbols, cost_ceiling_usd=boundary["cost_ceiling_usd"],
            max_attempts=boundary["max_attempts"])
    else:
        replay = prepare_research(
            draft["dispatch"]["raw_text"], symbols=symbols,
            answer_rounds=[row["answers"] for row in draft["answer_transcript"]],
            cost_ceiling_usd=boundary["cost_ceiling_usd"], max_attempts=boundary["max_attempts"],
        )
    if packet_sha256(_plain(replay)) != packet_sha256(_plain(draft)):
        raise ValueError("Front-door replay differs from the supplied draft")
    packet = {"schema_version": schema_version, "task_id": envelope.task_id,
              "front_door": _plain(draft), "model_envelope": _plain(asdict(envelope))}
    if schema_version in {"1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}:
        packet["delivery_scope"] = draft_literature_scope(packet["front_door"]["research_question_graph"],
                                                        explicit_screening=schema_version in {"1.5.0", "1.6.0", "1.7.0"},
                                                        qualitative=schema_version in {"1.6.0", "1.7.0"})
    if schema_version == "1.7.0":
        packet["review_policy"] = literature_review_policy()
    validate_confirmation_packet(packet, runs_root=runs_root)
    return packet


def confirm_packet(packet: dict, *, expected_sha256: str, researcher_id: str, runs_root=None) -> dict:
    """Record explicit operator attestation, not cryptographic human identity.

    Only the researcher-facing confirmation handler should invoke this method.
    The task loop must not synthesize its own researcher confirmation.
    """
    validate_confirmation_packet(packet, runs_root=runs_root)
    if packet_sha256(packet) != expected_sha256:
        raise ValueError("Researcher confirmation targets a different packet")
    if not isinstance(researcher_id, str) or not researcher_id.strip():
        raise ValueError("Researcher identity is required")
    return {"schema_version": "1.0.0", "task_id": packet["task_id"],
            "packet": packet, "packet_sha256": expected_sha256,
            "researcher_id": researcher_id, "decision": "CONFIRM_TASK_BOUNDARY",
            "authority_source": "EXPLICIT_RESEARCHER_ATTESTATION",
            "scientific_review_required": True, "report_authorized": False}


def validate_confirmation(record: dict, *, runs_root=None) -> None:
    expected = confirm_packet(record["packet"], expected_sha256=record["packet_sha256"],
                              researcher_id=record["researcher_id"], runs_root=runs_root)
    if record != expected:
        raise ValueError("Invalid or broadened boundary confirmation")
