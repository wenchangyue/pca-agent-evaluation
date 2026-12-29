"""Structured clarification of unresolved slots; never append answers to raw text."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace

from pca_research_agent.decomposition.models import (
    ContextValue,
    InformationStatus,
    ResearchIntent,
)

RESEARCH_GOALS = {
    "prognostic_association": ("prognosis", "evidence_landscape"),
    "mechanism": ("mechanism", "evidence_landscape"),
    "evidence_landscape": ("evidence_landscape",),
}


def apply_clarification(
    intent: ResearchIntent,
    answers: Mapping[str, Sequence[str]],
    *,
    expected_intent_id: str,
) -> ResearchIntent:
    """Fill only currently unresolved, explicitly requested slots.

    The caller retains the original text and the ordered answer transcript.
    Re-answering a resolved slot or replying to an old intent is an error.
    """
    if expected_intent_id != intent.intent_id:
        raise ValueError("Stale clarification intent: expected_intent_id must match intent_id from the current intake result")
    if not isinstance(answers, Mapping) or not answers:
        raise ValueError("Clarification answers must be a nonempty object")
    pending = {item.field for item in intent.critical_ambiguities}
    if set(answers) - pending:
        raise ValueError(
            f"Answers contain unexpected keys: {sorted(set(answers) - pending)}; "
            f"allowed keys are pending clarification slots: {sorted(pending)}"
        )
    context = intent.context
    question_types = intent.question_types
    notes = intent.notes
    for name, raw in answers.items():
        if (not isinstance(raw, (list, tuple)) or not raw
                or any(not isinstance(v, str) or not v.strip() for v in raw)):
            raise ValueError("Each clarification answer must be a nonempty string list")
        values = tuple(raw)
        if len(values) != len(set(values)):
            raise ValueError("Duplicate clarification values")
        if name == "research_goal":
            if len(values) != 1 or values[0] not in RESEARCH_GOALS:
                raise ValueError(
                    "research_goal must be a list containing exactly one allowed value: "
                    f"{sorted(RESEARCH_GOALS)}"
                )
            # Clarification may refine the scientific goal, never silently drop
            # the requested computation. Other clarification fields do not
            # change question_types at all.
            # A goal answer refines the existing request, not an authorization
            # to erase expression, treatment or other already requested work.
            question_types = tuple(dict.fromkeys((*question_types, *RESEARCH_GOALS[values[0]])))
        elif name == "exposure_definition":
            # Exposure refinements are not a new endpoint, stage or modality.
            # Keep the exact supplied answer in the intent and its transcript;
            # only the already-pending ambiguity is resolved.
            notes = (*notes, "researcher_exposure_definition: " + json.dumps(
                list(values), ensure_ascii=False))
        else:
            slot = getattr(context, name, None)
            if not isinstance(slot, ContextValue) or slot.status is not InformationStatus.UNRESOLVED:
                raise ValueError("Clarification cannot overwrite known context")
            context = replace(context, **{name: ContextValue(
                values=values, status=InformationStatus.EXPLICIT,
                evidence=("researcher_structured_clarification",),
            )})
    refined = replace(
        intent, context=context, question_types=question_types, notes=notes,
        critical_ambiguities=tuple(a for a in intent.critical_ambiguities if a.field not in answers),
    )
    digest = hashlib.sha256(json.dumps(
        refined.to_dict(), ensure_ascii=False, sort_keys=True,
    ).encode()).hexdigest()[:16]
    return replace(refined, intent_id=f"intent_{digest}")
