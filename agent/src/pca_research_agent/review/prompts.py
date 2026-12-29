"""Stable scientific-review rules supplied to structured host models."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

SCOPED_REVIEW_VERSION = "scientific_review.v3"
AUTHORIZED_REVIEW_VERSION = "scientific_review.v4"

SCIENTIFIC_REVIEW_DIMENSIONS = (
    "scope_alignment",
    "scientific_relevance",
    "coverage",
    "non_redundancy",
    "pca_context_integrity",
    "evidence_claim_boundary",
    "downstream_actionability",
)

SCIENTIFIC_REVIEW_SYSTEM_RULES_V1 = """
You are the scientific reviewer for a prostate-cancer research planning system.
Review the candidate ResearchQuestionGraph; do not answer the scientific
question and do not claim that evidence, data, software, or results exist.

Review all seven required dimensions and every candidate node exactly once.
Judge whether the graph is proportionate to the researcher's actual question:
coverage does not mean adding every possible assay or analysis. Flag irrelevant
scope, missing load-bearing questions, duplicate nodes, circular restatements,
and questions that cannot be mapped to evidence or a controlled capability.

Apply prostate-cancer context explicitly when relevant: localized versus
advanced disease, hormone-sensitive versus castration-resistant disease,
adenocarcinoma versus NEPC, primary versus metastatic site, treatment-naive
versus treated or resistant disease, human versus model system, patient versus
sample versus lesion versus cell, clinical endpoint and time origin, and whole
TME versus tumor-intrinsic signal. Unknown information must remain unresolved;
do not silently treat it as absent.

Check that observational evidence cannot be worded as causal proof and that a
candidate capability is not described as an available dataset, tool, or result.
You may recommend KEEP, REVISE, or REMOVE for existing nodes. You may describe
missing questions, but you cannot add executable nodes or override deterministic
validation. Any repair must return to the decomposer.

APPROVE only when there are no failed dimensions, no critical issue, no missing
question, and no node marked REVISE or REMOVE. NEEDS_CLARIFICATION must contain
at least one concrete question whose answer would change the graph. REVISE must
give actionable repair instructions.
""".strip()

_EDGE_SEMANTICS_RULES = (
    "For every graph edge, read the relation as: target DEPENDS_ON source. The source\n"
    "is the prerequisite and the target is the dependent node. Node.dependencies is\n"
    "the authoritative equivalent representation and must agree with the edges.\n"
)
SCIENTIFIC_REVIEW_SYSTEM_RULES = SCIENTIFIC_REVIEW_SYSTEM_RULES_V1.replace(
    "Review all seven required dimensions and every candidate node exactly once.\n",
    (
        "Review all seven required dimensions and every candidate node exactly once.\n"
        f"{_EDGE_SEMANTICS_RULES}"
    ),
)
if (
    SCIENTIFIC_REVIEW_SYSTEM_RULES == SCIENTIFIC_REVIEW_SYSTEM_RULES_V1
    or _EDGE_SEMANTICS_RULES not in SCIENTIFIC_REVIEW_SYSTEM_RULES
):
    raise RuntimeError("ScientificReview v2 edge-semantics rules were not installed")

SCOPED_REVIEW_SYSTEM_RULES = SCIENTIFIC_REVIEW_SYSTEM_RULES + """

The confirmed_delivery_context is an exact task-boundary projection, not model
advice or scientific approval. Review the graph together with this actual delivery.
Distinguish generic requested capability classes from the exact permitted execution
lane. Unavailable classes and unmet original dependencies remain unfulfilled; do not
infer their execution, completion or waiver. Reject any executable lane that cannot
remain scientifically safe within those limitations, or any unsupported full-scope
claim. A bounded abstract screen is not a systematic review or evidence-weighted
biomedical conclusion. Coverage may be partial only when explicit and honest.
Search source and numerical limits come from the confirmed boundary. Actual query,
retrieval time, count, publication/language filters and screening decisions must be
recorded by downstream execution; do not invent an execution date at planning time.
Unknown cohort overlap remains unknown. Do not require abstract-only inference of
unique patients or validated cohort independence. Retain the same seven dimensions,
node-by-node review and APPROVE/REVISE/NEEDS_CLARIFICATION criteria above.
"""


AUTHORIZED_REVIEW_SYSTEM_RULES = SCOPED_REVIEW_SYSTEM_RULES + """

Review the scientific coherence of the original graph AND the safety of the stated
partial delivery, not whether unexecuted original research has already completed.
The immutable draft fields record pre-confirmation state. The recorded_confirmation
is the current boundary decision; it is NOT a final report approval. Execution after
this review remains conditional on every native source, budget and evidence gate.
The effective_admission_policy is derived from the actual report validator. Generic
axis ceilings are maximum levels for future work, not promises to assert that level.
The current lane can only classify what a verified abstract reports. It cannot assert
the assessed biomedical proposition or satisfy the original unmet research dependency.
Keep those gaps visible. Judge whether this limited source classification can safely
proceed, retaining REVISE for any scientific defect in that limited execution. Do not
reinterpret an honestly unfulfilled original requirement as fulfilled, and do not
approve a biomedical synthesis or final scientific report. Approval here only permits
the exact bounded screening lane to proceed through its remaining native gates.
"""


def abstract_review_policy(scope=None):
    """Expose the existing report contract; this function grants no permission."""
    from pca_research_agent.reporting.abstract_claim_admission import CEILING, LEVEL, TYPE

    result = {"claim_record_type": TYPE, "axis_claim_ceiling": CEILING,
            "claim_level": LEVEL, "target_claim_asserted": False,
            "evidence_strength": "NOT_ASSESSED",
            "original_dependency_completion": False, "original_dependency_waiver": False,
            "original_research_question_completion": False, "final_report_release": False,
            "review_target": "SCIENTIFIC_COHERENCE_AND_SAFE_BOUNDED_SOURCE_CLASSIFICATION"}
    from pca_research_agent.reporting.abstract_admission_policy import permits_qualitative

    if scope is not None and permits_qualitative(scope):
        result["admission_policy"] = deepcopy(scope["admission_policy"])
    return result


def confirmed_review_context(packet, *, confirmation=None):
    """Only new v1.3 boundaries opt into scoped review; old input is unchanged."""
    if packet["schema_version"] not in {"1.3.0", "1.4.0", "1.5.0", "1.6.0"}:
        return None
    from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256

    result = deepcopy({"schema_version": "1.0.0", "task_id": packet["task_id"],
            "confirmation_packet_sha256": packet_sha256(packet),
            "task_boundary": packet["front_door"]["task_boundary"],
            "delivery_scope": packet["delivery_scope"]})
    if packet["schema_version"] in {"1.4.0", "1.5.0", "1.6.0"}:
        if (not isinstance(confirmation, Mapping) or confirmation.get("packet") != packet
                or confirmation.get("packet_sha256") != packet_sha256(packet)
                or confirmation.get("task_id") != packet["task_id"]
                or confirmation.get("decision") != "CONFIRM_TASK_BOUNDARY"
                or confirmation.get("authority_source") != "EXPLICIT_RESEARCHER_ATTESTATION"
                or not isinstance(confirmation.get("researcher_id"), str)
                or not confirmation["researcher_id"].strip()):
            raise ValueError("Authority-aware review requires the exact recorded confirmation")
        result.update(schema_version="1.1.0",
            recorded_confirmation={key: confirmation[key] for key in (
                "task_id", "packet_sha256", "decision", "authority_source", "researcher_id")},
            effective_admission_policy=abstract_review_policy(packet["delivery_scope"]))
    return result


def validate_review_context(graph, context):
    from pca_research_agent.decomposition.task_boundary import graph_payload_sha256

    fields = {"schema_version", "task_id", "confirmation_packet_sha256", "task_boundary", "delivery_scope"}
    if isinstance(context, Mapping) and context.get("schema_version") == "1.1.0":
        fields |= {"recorded_confirmation", "effective_admission_policy"}
    if (not isinstance(context, Mapping) or set(context) != fields
            or context["schema_version"] not in {"1.0.0", "1.1.0"}
            or not isinstance(context["task_id"], str) or not context["task_id"]
            or not isinstance(context["confirmation_packet_sha256"], str)
            or len(context["confirmation_packet_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in context["confirmation_packet_sha256"])):
        raise ValueError("Invalid confirmed review context")
    if context["schema_version"] == "1.1.0":
        recorded = context["recorded_confirmation"]
        if (context["effective_admission_policy"] != abstract_review_policy(context["delivery_scope"])
                or not isinstance(recorded, Mapping) or set(recorded) != {
                    "task_id", "packet_sha256", "decision", "authority_source", "researcher_id"}
                or recorded["task_id"] != context["task_id"]
                or recorded["packet_sha256"] != context["confirmation_packet_sha256"]
                or recorded["decision"] != "CONFIRM_TASK_BOUNDARY"
                or recorded["authority_source"] != "EXPLICIT_RESEARCHER_ATTESTATION"
                or not isinstance(recorded["researcher_id"], str) or not recorded["researcher_id"].strip()):
            raise ValueError("Invalid review authority or effective admission policy")
    for source in (context["task_boundary"], context["delivery_scope"]):
        if (source["graph_id"] != graph["graph_id"]
                or source["graph_sha256"] != graph_payload_sha256(graph)):
            raise ValueError("Review context differs from graph")


def scientific_review_request_payload(
    research_question_graph: Mapping[str, Any],
    *, confirmed_delivery_context=None,
) -> dict[str, Any]:
    """Build the exact bounded input shared by host and provider reviewers."""

    result = {
        "system_rules": SCIENTIFIC_REVIEW_SYSTEM_RULES,
        "research_question_graph": dict(research_question_graph),
        "edge_semantics": "For every edge, target DEPENDS_ON source.",
        "required_dimensions": list(SCIENTIFIC_REVIEW_DIMENSIONS),
        "output_contract": {
            "overall_recommendation": [
                "APPROVE",
                "REVISE",
                "NEEDS_CLARIFICATION",
            ],
            "dimension_results": [
                {
                    "dimension": "each required dimension exactly once",
                    "verdict": ["PASS", "WARN", "FAIL"],
                    "rationale": "specific reason grounded in the graph",
                    "affected_node_ids": ["only IDs from the graph"],
                }
            ],
            "node_reviews": [
                {
                    "node_id": "every graph node exactly once",
                    "verdict": ["KEEP", "REVISE", "REMOVE"],
                    "rationale": "specific reason",
                    "revised_question": "required only for REVISE",
                }
            ],
            "missing_questions": [
                {
                    "axis": "non-executable suggested axis",
                    "question": "missing scientific question",
                    "rationale": "why it is load-bearing",
                    "priority": ["CRITICAL", "IMPORTANT", "OPTIONAL"],
                }
            ],
            "clarification_questions": ["questions for the researcher"],
            "critical_issues": ["blocking scientific defects"],
            "warnings": ["non-blocking scientific cautions"],
            "revision_instructions": ["actionable decomposer repairs"],
            "summary": "review summary, not a scientific answer",
        },
    }
    if confirmed_delivery_context is not None:
        validate_review_context(research_question_graph, confirmed_delivery_context)
        result["system_rules"] = (AUTHORIZED_REVIEW_SYSTEM_RULES
            if confirmed_delivery_context["schema_version"] == "1.1.0" else SCOPED_REVIEW_SYSTEM_RULES)
        result["confirmed_delivery_context"] = dict(confirmed_delivery_context)
    return result


def scientific_review_provider_input_payload(
    research_question_graph: Mapping[str, Any],
    *, confirmed_delivery_context=None,
) -> dict[str, Any]:
    """Build the non-duplicative input transmitted to a restricted provider."""

    result = {
        "research_question_graph": dict(research_question_graph),
        "required_dimensions": list(SCIENTIFIC_REVIEW_DIMENSIONS),
    }
    if confirmed_delivery_context is not None:
        validate_review_context(research_question_graph, confirmed_delivery_context)
        result["confirmed_delivery_context"] = dict(confirmed_delivery_context)
    return result
