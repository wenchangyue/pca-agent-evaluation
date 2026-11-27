"""Opt-in semantic candidate preparation, without execution or approval authority.

Injected clients must be supplied by the caller; this module has no transport
default. Recorded subscription access and boundary binding remain caller-owned.
"""
from __future__ import annotations

from dataclasses import replace

from pca_research_agent.decomposition.clarification import apply_clarification
from pca_research_agent.decomposition.front_door import _ResolvedIntent
from pca_research_agent.decomposition.models import GraphStatus
from pca_research_agent.decomposition.preparation_profiles import (
    normalize_profile_context,
    validate_preparation_profile,
)
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.strict_composition import (
    StrictStructuredIntentExtractor,
    StrictStructuredQuestionGraphComposer,
    validate_context_roles,
)
from pca_research_agent.dispatcher.gates import normalize_input
from pca_research_agent.dispatcher.models import DispatchRequest, DispatchRoute, DispatchStatus
from pca_research_agent.dispatcher.service import Dispatcher


def prepare_strict_research(text, *, intent_client, graph_client, answer_rounds=None,
                            symbols=None, registry_path=None, preparation_profile=None,
                            action_client=None):
    """Return a candidate only; never masquerade as the replayable offline draft."""
    validate_preparation_profile(preparation_profile)
    request = DispatchRequest(raw_text=text)
    from pca_research_agent.dispatcher.classifier import StructuredSemanticClassifier

    dispatch = Dispatcher(StructuredSemanticClassifier(action_client, action_aware=True)
                          if action_client is not None else None).dispatch(request)
    base = {
        "preparation_version": "strict_semantic_v2",
        "mode": "SEMANTIC_CANDIDATE_NOT_AUTHORIZATION",
        "semantic_source": "STRUCTURED_MODEL",
        "scientific_review_required": True,
        "permissions": {"network_authorized": False, "model_execution_authorized": False,
                        "report_authorized": False, "research_task_completed": False},
        "task_boundary": None,
        "dispatch": dispatch.to_dict(),
    }
    if dispatch.status in {DispatchStatus.OUT_OF_SCOPE, DispatchStatus.NEEDS_CLARIFICATION,
                           DispatchStatus.NEEDS_MODEL_CLASSIFICATION}:
        return {**base, "status": "DISPATCH_BLOCKED"}
    if dispatch.route is DispatchRoute.ANALYSIS_PLANNING or (
            action_client is not None and dispatch.route is DispatchRoute.END_TO_END_RESEARCH):
        return {**base, "status": "V01_SCOPE_REVIEW_REQUIRED", "requested_text": text,
                "scope_explanation": (
                    "The dispatcher identified an analysis request, not an authorized literature task. "
                    "Review the requested action before selecting a route; do not silently replace it. "
                    "Public-data execution requires the appropriate DatasetPassport.")}
    intent = StrictStructuredIntentExtractor(intent_client).extract(
        request, normalize_input(text), dispatch)
    if not any(s.subject_type == "gene_or_protein" for s in intent.subjects):
        return {**base, "status": "OUT_OF_V01_GENE_SCOPE"}
    rounds = [] if answer_rounds is None else answer_rounds
    if not isinstance(rounds, list) or any(not isinstance(a, dict) for a in rounds):
        raise TypeError("answers must be an ordered list of clarification objects")
    transcript = []
    for index, answers in enumerate(rounds):
        if answers == {"abandon": True}:
            if index != len(rounds) - 1:
                raise ValueError("Abandonment must be the final clarification round")
            return {**base, "status": "RESEARCHER_ABANDONED_DRAFT",
                    "answer_transcript": [*transcript, {"answers": answers}]}
        prior = intent.intent_id
        intent = apply_clarification(intent, answers, expected_intent_id=prior)
        transcript.append({"source_intent_id": prior, "answers": answers,
                           "result_intent_id": intent.intent_id})
    intent = normalize_profile_context(intent, preparation_profile)
    validate_context_roles(intent)
    if symbols is not None:
        intent = replace(intent, subjects=tuple(symbols.normalize(s) for s in intent.subjects))
    common = {**base, "research_intent": intent.to_dict(), "answer_transcript": transcript,
              "hgnc_snapshot_sha256": symbols.sha256 if symbols else None,
              "clarification_slots": [a.field for a in intent.critical_ambiguities]}
    if intent.critical_ambiguities:
        return {**common, "status": "NEEDS_CLARIFICATION"}
    unverified = [s.input_name for s in intent.subjects if s.subject_type == "gene_or_protein"
                  and s.identity_status != "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"]
    if unverified:
        return {**common, "status": "ENTITY_REFERENCE_REQUIRED",
                "unverified_symbols": unverified}
    graph = ScientificDecomposer(
        intent_extractor=_ResolvedIntent(intent),
        question_composer=StrictStructuredQuestionGraphComposer(
            graph_client, preparation_profile=preparation_profile),
        registry_path=registry_path,
    ).decompose(request, dispatch)
    status = ("SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
              if graph.status is GraphStatus.CANDIDATE else "INVALID_QUESTION_GRAPH")
    return {**common, "status": status,
            "graph_status": graph.status.value, "research_question_graph": graph.to_dict(),
            "limitations": ["Not a confirmed boundary or independent scientific approval.",
                            "Model receipts must be verified by the execution owner before binding."]}
