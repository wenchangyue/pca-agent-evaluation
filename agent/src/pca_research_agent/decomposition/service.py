"""Scientific-decomposition service."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from pca_research_agent.decomposition.composer import (
    PlaybookQuestionComposer,
    QuestionComposer,
)
from pca_research_agent.decomposition.intent import (
    HeuristicResearchIntentExtractor,
    IntentExtractionError,
    ResearchIntentExtractor,
)
from pca_research_agent.decomposition.models import (
    GraphStatus,
    PlaybookReference,
    QuestionGraphEdge,
    ResearchQuestionGraph,
    ValidationSeverity,
)
from pca_research_agent.decomposition.playbooks import PlaybookRegistry
from pca_research_agent.decomposition.question_types import QUESTION_TYPES
from pca_research_agent.decomposition.validator import QuestionGraphValidator
from pca_research_agent.dispatcher.gates import normalize_input
from pca_research_agent.dispatcher.models import DispatchDecision, DispatchRequest


class ScientificDecomposer:
    def __init__(
        self,
        *,
        intent_extractor: ResearchIntentExtractor | None = None,
        question_composer: QuestionComposer | None = None,
        registry_path: Path | None = None,
    ) -> None:
        self._intent_extractor = intent_extractor or HeuristicResearchIntentExtractor()
        self._registry = PlaybookRegistry(registry_path)
        self._composer = question_composer or PlaybookQuestionComposer()
        self._validator = QuestionGraphValidator()

    def decompose(
        self,
        request: DispatchRequest,
        dispatch: DispatchDecision,
    ) -> ResearchQuestionGraph:
        normalized_text = normalize_input(request.raw_text)
        intent = self._intent_extractor.extract(request, normalized_text, dispatch)
        unknown = set(intent.question_types) - set(QUESTION_TYPES)
        if unknown:
            raise IntentExtractionError(f"Unknown question_types: {sorted(unknown)}")
        playbooks = self._registry.select(intent, dispatch.suggested_playbooks)
        nodes = self._composer.compose(intent, playbooks)
        validation = self._validator.validate(intent, nodes, self._composer.source)
        references = tuple(
            PlaybookReference(
                playbook_id=playbook.playbook_id,
                version=playbook.version,
                status=playbook.status,
            )
            for playbook in playbooks
        )
        edges = tuple(
            QuestionGraphEdge(source=dependency, target=node.node_id)
            for node in nodes
            for dependency in node.dependencies
        )

        has_error = any(item.severity is ValidationSeverity.ERROR for item in validation)
        if has_error:
            status = GraphStatus.INVALID
            next_stage = "DECOMPOSITION_REPAIR"
        elif intent.critical_ambiguities:
            status = GraphStatus.NEEDS_CLARIFICATION
            next_stage = "USER_CLARIFICATION"
        else:
            status = GraphStatus.CANDIDATE
            next_stage = "SCIENTIFIC_REVIEW"

        warnings = tuple(
            item.message for item in validation if item.severity is ValidationSeverity.WARNING
        )
        source = self._composer.source
        graph_key = json.dumps(
            {
                "intent": intent.to_dict(),
                "selected_playbooks": [asdict(item) for item in references],
                "nodes": [asdict(node) for node in nodes],
                "source": self._composer.source.value,
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        graph_id = f"rqg_{hashlib.sha256(graph_key.encode('utf-8')).hexdigest()[:16]}"
        return ResearchQuestionGraph(
            schema_version="1.0.0",
            graph_id=graph_id,
            status=status,
            next_stage=next_stage,
            intent=intent,
            selected_playbooks=references,
            nodes=nodes,
            edges=edges,
            clarification_questions=tuple(
                ambiguity.question for ambiguity in intent.critical_ambiguities
            ),
            validation_results=validation,
            warnings=warnings,
            source=source,
            requires_scientific_review=True,
        )
