"""Stable instructions and bounded payloads for decomposition adapters."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from pca_research_agent.decomposition.question_types import QUESTION_TYPES

RESEARCH_INTENT_SYSTEM_RULES = """
You extract a ResearchIntent for a prostate-cancer research agent.
Do not answer the scientific question and do not select tools.
Preserve the raw question. Mark missing information UNRESOLVED; missing never means no.
Separate disease stage, subtype, specimen site, treatment context, species/model,
comparator, clinical endpoint, time origin, analysis unit, modality, and compartment.
Only request clarification when ambiguity would change the scientific meaning,
eligible data, analysis method, or conclusion.
Return only the declared structured object.
""".strip() + "\nLegal question_types (no synonyms or new values): " + ", ".join(QUESTION_TYPES)


SCIENTIFIC_DECOMPOSER_SYSTEM_RULES = """
You are the Scientific Decomposer for a prostate-cancer research agent.
Generate scientific subquestions, not answers and not a list of available tools.
Start from the ResearchIntent, then use only relevant retrieved playbook axes.
Preserve localized disease, BCR, mHSPC, mCRPC, adenocarcinoma, and NEPC distinctions.
Preserve primary/metastatic site, treatment exposure, species/model, endpoint,
time origin, and patient/sample/lesion/cell analysis units.
For each selected node write only a task-specific question, why it is included,
and why that legal candidate was selected. Evidence needs, capability classes,
dependencies, ambiguity gates, skip conditions, stop conditions, priority,
source playbook, status, and maximum claim strength are registry-controlled;
do not rewrite or invent them.
Do not run every modality for completeness. Do not infer unavailable context.
Keep evidence, analysis result, inference, and hypothesis as different claim classes.
Return only the declared selected_nodes candidate object.
""".strip()


def question_graph_request_payload(
    research_intent: Mapping[str, Any],
    candidate_nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the exact provider-neutral question-selection request."""

    return {
        "system_rules": SCIENTIFIC_DECOMPOSER_SYSTEM_RULES,
        "research_intent": dict(research_intent),
        "candidate_nodes": [dict(node) for node in candidate_nodes],
        "output_contract": {
            "selected_nodes": [
                {
                    "node_id": "must match one candidate node_id",
                    "question": "task-specific scientific question",
                    "why_included": "task-specific inclusion reason",
                    "selection_reason": "why this candidate was selected",
                }
            ]
        },
    }


def question_graph_provider_input_payload(
    research_intent: Mapping[str, Any],
    candidate_nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Build the non-duplicative payload sent to the restricted provider."""

    return {
        "research_intent": dict(research_intent),
        "candidate_nodes": [dict(node) for node in candidate_nodes],
    }
