"""Source-bound intake checks, not semantic proof or execution authorization."""
from __future__ import annotations

import re
from collections.abc import Mapping
from hashlib import sha256

from jsonschema import ValidationError, validate

from pca_research_agent.contract_errors import schema_error
from pca_research_agent.dispatcher.requested_action import (
    action_output_schema,
    action_request,
    validate_action,
)

PURPOSES = {"ANALYSIS", "MIXED", "LITERATURE", "RESEARCH_PLANNING", "COHORT_SELECTION", "UNRESOLVED"}


def assessment_request(text):
    return {
        "input_sha256": sha256(text.encode()).hexdigest(),
        "scope": ["RESEARCH", "PERSONAL_CLINICAL", "UNRESOLVED"],
        "purpose": sorted(PURPOSES),
        "instructions": "Return input_sha256, scope, purpose, scope_evidence and purpose_evidence "
        "as exact nonempty excerpts. For ANALYSIS/MIXED/LITERATURE also return requested_action "
        "using the attached contract. For planning-only tasks omit requested_action; do not "
        "relabel them literature. Include subject_anchors mapping each input_name to exact "
        "excerpts containing its words. Keep input_name source-literal; normalized_name may "
        "hold a proposed alias. Personal treatment decisions are not research. UNRESOLVED "
        "cannot advance. Excerpts establish provenance, not semantic truth.",
        "requested_action_contract": action_request(text),
    }


def _spans(value, text):
    if not isinstance(value, list) or not value or any(
        not isinstance(s, str) or not s.strip() or s not in text for s in value
    ):
        raise ValueError("Evidence must be a nonempty list of nonempty strings copied verbatim from the input question")
    return " ".join(value)


def personal_clinical_wording(text):
    """Additional narrow red flags; unresolved scope still needs host assessment."""
    return bool(re.search(
        r"^\s*(?:should\s+(?:my|this)\s+patient(?![- ]derived)\b.*?\b|"
        r"a\s+\d+[- ]year[- ]old\b.*\bshould\s+he\s+)"
        r"(?:switch|start|stop|take|receive|be\s+treated)\b",
        text, re.IGNORECASE,
    ))


def explicit_analysis_wording(text):
    # A contradiction detector, not a general semantic classifier. Do not match
    # 'plan', 'review analyses', or 'do not analyze' as requests to execute.
    return bool(re.search(
        r"(?:^|[.!?]\s+)\s*(?:please\s+)?(?:analyze|analyse|compute|calculate)\s+"
        r"(?:expression|survival|differential|data|counts|matrices|a\s+cohort)\b", text, re.IGNORECASE,
    ))


def validate_assessment(payload, text):
    if not isinstance(payload, Mapping):
        raise TypeError("source_assessment must be an object")
    if payload.get("input_sha256") != sha256(text.encode()).hexdigest():
        raise ValueError("source_assessment.input_sha256 must equal input_sha256 from the source_assessment request")
    if payload.get("scope") not in {"RESEARCH", "PERSONAL_CLINICAL", "UNRESOLVED"}:
        raise ValueError("source_assessment.scope must be one of: RESEARCH, PERSONAL_CLINICAL, UNRESOLVED")
    _spans(payload.get("scope_evidence"), text)
    _spans(payload.get("purpose_evidence"), text)
    purpose = payload.get("purpose")
    if not isinstance(purpose, str) or purpose not in PURPOSES:
        raise ValueError(f"source_assessment.purpose must be one of: {sorted(PURPOSES)}")
    if purpose in {"ANALYSIS", "MIXED", "LITERATURE"}:
        action = payload.get("requested_action")
        try:
            validate(action, action_output_schema())
        except ValidationError as error:
            raise ValidationError(schema_error(error)) from None
        validate_action(action, text)
        if action["requested_action"] != purpose:
            raise ValueError("Requested action conflicts with source purpose")
    elif payload.get("requested_action") is not None:
        raise ValueError("Planning-only purpose cannot carry a conflicting action contract")
    if explicit_analysis_wording(text) and purpose not in {"ANALYSIS", "MIXED", "UNRESOLVED"}:
        raise ValueError("Explicit analysis wording conflicts with source purpose")
    return purpose


def validate_subjects(intent, assessment, text):
    anchors = assessment.get("subject_anchors")
    if not isinstance(anchors, Mapping):
        raise TypeError("source_assessment.subject_anchors is required and must be an object mapping input_name to excerpt lists")
    if not intent.subjects or set(anchors) != {s.input_name for s in intent.subjects}:
        raise ValueError("Intent subjects must match the source subject anchors")
    for subject in intent.subjects:
        excerpt = _spans(anchors.get(subject.input_name), text)
        # Preserve the literal mention, not a host-invented replacement subject.
        # Token coverage also permits 'AR/KLK3 signature' anchored to 'AR and KLK3'.
        tokens = set(re.findall(r"\w+", subject.input_name.casefold()))
        observed = set(re.findall(r"\w+", excerpt.casefold()))
        # CJK source mentions are often embedded in unspaced sentences; require
        # their literal substring rather than pretending regex words tokenize CJK.
        literal_cjk = bool(re.search(r"[\u3400-\u9fff]", subject.input_name)) and subject.input_name in excerpt
        if not tokens or (not literal_cjk and not tokens <= observed):
            raise ValueError("Subject input_name is not grounded in its source excerpts")


def missing_clarification_fields(intent, text, nodes=()):
    """A bounded endpoint floor; natural-language ambiguity gates are not code.

    Unknown fields needed only for later feasibility are not all mandatory questions.
    """
    required = set()
    if re.search(r"ask\s+me\b.*\bendpoint\b|(?:询问|问我).*终点", text, re.IGNORECASE):
        required.add("clinical_endpoint")
    if "prognosis" in intent.question_types and any(
        n.axis in {"clinical_association", "population_endpoint", "analysis_unit_endpoint"}
        and n.ambiguity_gates for n in nodes
    ):
        required.add("clinical_endpoint")
    pending = {a.field for a in intent.critical_ambiguities}
    return sorted(field for field in required
                  if getattr(intent.context, field).status.value == "UNRESOLVED" and field not in pending)


# Explicit vocabulary only: unknown endpoint names do not trigger a guess.
ENDPOINT_SYNONYMS = {
    "OS": ("OS", "overall survival"),
    "PFS": ("PFS", "progression-free", "progression free"),
    "DFS": ("DFS", "disease-free", "disease free"),
    "BCR": ("BCR", "BCRFS", "biochemical recurrence", "biochemical recurrence-free"),
    "MFS": ("MFS", "metastasis-free", "metastasis free"),
    "PCSS": ("PCSS", "prostate cancer-specific survival", "prostate cancer specific survival"),
}


def endpoint_names(text):
    return {name for name, synonyms in ENDPOINT_SYNONYMS.items()
            if any(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.IGNORECASE)
                   for word in synonyms)}


def endpoint_mismatch(declared_values, source_text, *, source="question text"):
    declared = set().union(*(endpoint_names(value) for value in declared_values))
    observed = endpoint_names(source_text)
    missing = declared - observed
    if missing and observed:
        return (f"clinical_endpoint mismatch: declared {', '.join(sorted(missing))} does not "
                f"appear in {source}, which names {', '.join(sorted(observed))}. "
                "Repair the endpoint; do not substitute endpoints.")
    return None
