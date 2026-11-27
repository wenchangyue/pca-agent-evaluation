"""Offline research entry: deterministic pilot, not a live semantic agent.

Reuses the native dispatcher, question composer, dependency closure and validators.
Answers are an ordered structured transcript. No approval, provider, transport,
legacy action event, execution coverage or report is created here.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from pca_research_agent.decomposition.clarification import RESEARCH_GOALS, apply_clarification
from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
from pca_research_agent.decomposition.intent import HeuristicResearchIntentExtractor
from pca_research_agent.decomposition.models import (
    CriticalAmbiguity,
    GraphStatus,
    InformationStatus,
    ResearchIntent,
)
from pca_research_agent.decomposition.playbooks import locate_default_registry
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.task_boundary import draft_task_boundary
from pca_research_agent.dispatcher.gates import normalize_input
from pca_research_agent.dispatcher.models import DispatchRequest, DispatchRoute, DispatchStatus
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.runtime.store_primitives import (
    canonical_json_bytes,
    ensure_private_directory_chain,
    write_private,
)


class _ResolvedIntent:
    def __init__(self, intent: ResearchIntent) -> None:
        self.intent = intent

    def extract(self, request, normalized_text, dispatch):
        return self.intent


def prepare_research(
    text: str, *, answer_rounds: list[dict[str, Any]] | None = None,
    symbols: HGNCApprovedSymbols | None = None, registry_path: Path | None = None,
    cost_ceiling_usd: float = 0.0, max_attempts: int = 2,
) -> dict[str, Any]:
    request = DispatchRequest(raw_text=text)
    dispatch = Dispatcher().dispatch(request)
    closed = {"network_authorized": False, "model_execution_authorized": False,
              "report_authorized": False, "research_task_completed": False}
    base = {"schema_version": "1.0.0", "mode": "OFFLINE_PREPARATION_NOT_AUTHORIZATION",
            "dispatch": dispatch.to_dict(), "permissions": closed,
            "semantic_source": "PLAYBOOK_FALLBACK", "scientific_review_required": True}
    if dispatch.status in {DispatchStatus.OUT_OF_SCOPE, DispatchStatus.NEEDS_CLARIFICATION,
                           DispatchStatus.NEEDS_MODEL_CLASSIFICATION}:
        return {**base, "status": "DISPATCH_BLOCKED", "task_boundary": None}
    if dispatch.route is DispatchRoute.ANALYSIS_PLANNING:
        return {**base, "status": "V01_SCOPE_REVIEW_REQUIRED", "task_boundary": None,
                "requested_text": text,
                "scope_explanation": (
                    "The dispatcher identified an analysis request. This v0.1 entry only executes literature tasks; "
                    "it cannot replace the requested analysis with a literature-only boundary. "
                    "Confirm a separate literature task or retain this request for a supported analysis route. "
                    "Public-data execution still requires the appropriate DatasetPassport."
                )}
    intent = HeuristicResearchIntentExtractor().extract(request, normalize_input(text), dispatch)
    if not any(s.subject_type == "gene_or_protein" for s in intent.subjects):
        return {**base, "status": "OUT_OF_V01_GENE_SCOPE", "task_boundary": None}

    # A narrowly explicit recurrence phrase was missed by the legacy fallback.
    # Preserve endpoint ambiguity: recurrence is not automatically BCR/PFS/OS.
    qtypes = intent.question_types
    if re.search(r"复发|recurr|relaps", text, re.IGNORECASE):
        qtypes = tuple(dict.fromkeys((*qtypes, "prognosis")))
    # The legacy heuristic treats "A 是否与 B 相关" as "A vs B".
    # In this front door B is an outcome, not a comparison population. Keep
    # the historical extractor unchanged, but require an explicit comparator.
    if re.search(r"是否\s*(?:与|和)[^，。；;?？]*(?:相关|关联|关系)", text):
        from pca_research_agent.decomposition.models import ContextValue

        intent = replace(intent, context=replace(intent.context, comparator=ContextValue()))
    ambiguities = {a.field: a for a in intent.critical_ambiguities}
    if {"prognosis", "biomarker"} & set(qtypes):
        for field, question in (
            ("clinical_endpoint", "Which endpoint: BCR, clinical recurrence, PFS, MFS, PCSS or OS?"),
            ("comparator", "What is the explicit comparison group?"),
        ):
            if getattr(intent.context, field).status is InformationStatus.UNRESOLVED:
                ambiguities[field] = CriticalAmbiguity(
                    field=field, reason="This changes the scientific comparison.", question=question,
                )
    if re.search(r"值得|深挖|worth|investigat", text, re.IGNORECASE):
        ambiguities["research_goal"] = CriticalAmbiguity(
            field="research_goal", reason="Clinical association is not a mechanism claim.",
            question="Choose research_goal: " + ", ".join(RESEARCH_GOALS),
        )
    intent = replace(intent, question_types=qtypes, critical_ambiguities=tuple(ambiguities.values()))
    if symbols is not None:
        intent = replace(intent, subjects=tuple(symbols.normalize(s) for s in intent.subjects))
    rounds = [] if answer_rounds is None else answer_rounds
    if not isinstance(rounds, list):
        raise TypeError("answers must be an ordered list of clarification rounds")
    transcript: list[dict[str, Any]] = []
    for round_index, answers in enumerate(rounds):
        if not isinstance(answers, dict):
            raise TypeError("Each clarification round must be an object")
        if answers == {"abandon": True}:
            if round_index != len(rounds) - 1:
                raise ValueError("Abandonment must be the final clarification round")
            return {**base, "status": "RESEARCHER_ABANDONED_DRAFT", "task_boundary": None,
                    "answer_transcript": [*transcript, {"answers": answers}]}
        prior = intent.intent_id
        intent = apply_clarification(intent, answers, expected_intent_id=prior)
        transcript.append({"source_intent_id": prior, "answers": answers,
                           "result_intent_id": intent.intent_id})

    graph = ScientificDecomposer(
        intent_extractor=_ResolvedIntent(intent), registry_path=registry_path,
    ).decompose(request, dispatch)
    boundary = (draft_task_boundary(graph, cost_ceiling_usd=cost_ceiling_usd,
                                    max_attempts=max_attempts, registry_path=registry_path)
                if graph.status is GraphStatus.CANDIDATE else None)
    unverified = [s.input_name for s in intent.subjects
                  if s.subject_type == "gene_or_protein"
                  and s.identity_status != "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"]
    if graph.status is GraphStatus.NEEDS_CLARIFICATION:
        status = "NEEDS_CLARIFICATION"
    elif graph.status is GraphStatus.INVALID:
        status = "INVALID_QUESTION_GRAPH"
    elif unverified:
        status = "ENTITY_REFERENCE_REQUIRED"
    else:
        status = "AWAITING_TASK_BOUNDARY_CONFIRMATION"
    return {**base, "status": status, "research_question_graph": graph.to_dict(),
            "clarification_slots": [a.field for a in intent.critical_ambiguities],
            "answer_transcript": transcript, "task_boundary": boundary,
            "unverified_symbols": unverified,
            "hgnc_snapshot_sha256": symbols.sha256 if symbols else None,
            "registry_files_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted((registry_path or locate_default_registry()).glob("*.json"))
            },
            "limitations": [
                "Offline fallback, not live LLM interpretation or independent scientific review.",
                "A candidate graph is frozen as bytes, not scientifically approved.",
                "No boundary confirmation or execution handler is implemented in Phase 1.",
                "v0.1 covers literature only; no public dataset downloads or analyses.",
            ]}


def save_draft(root: Path, draft: dict[str, Any]) -> Path:
    """Persist immutable preparation evidence, never execution state/approval."""
    root = root.absolute()
    ensure_private_directory_chain(
        root.parent, root, create=True, error_type=ValueError,
        invalid_directory_message="Unsafe front-door draft directory",
    )
    # Normalize tuple-bearing native dataclasses before canonical serialization.
    data = json.loads(json.dumps(draft, ensure_ascii=False, allow_nan=False))
    content = canonical_json_bytes(data, error_type=ValueError, error_message="Invalid draft")
    path = root / f"research_draft_{hashlib.sha256(content).hexdigest()}.json"
    try:
        write_private(path, content, cleanup_on_error=True)
    except FileExistsError:
        if (path.is_symlink() or path.stat().st_nlink != 1
                or path.stat().st_mode & 0o077 or path.read_bytes() != content):
            raise ValueError("Existing draft integrity mismatch") from None
    return path
