"""Compose candidate scientific questions from intent and selected playbooks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
from typing import Any, Protocol

from pca_research_agent.decomposition.models import (
    DecompositionSource,
    PlaybookReference,
    ResearchIntent,
    ResearchQuestionNode,
)
from pca_research_agent.decomposition.playbooks import PlaybookAxis, ResearchPlaybook
from pca_research_agent.decomposition.prompts import question_graph_request_payload


class QuestionGraphCompositionError(ValueError):
    """Raised when model-composed question nodes violate the contract."""


class StructuredQuestionGraphClient(Protocol):
    def compose_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return structured nodes without selecting real tools or giving answers."""


class QuestionComposer(Protocol):
    source: DecompositionSource

    def compose(
        self,
        intent: ResearchIntent,
        playbooks: tuple[ResearchPlaybook, ...],
    ) -> tuple[ResearchQuestionNode, ...]:
        """Select and compose scientific question nodes."""


class PlaybookQuestionComposer:
    """Deterministic fallback that turns selected playbook axes into candidate nodes."""

    source = DecompositionSource.PLAYBOOK_FALLBACK

    def compose(
        self,
        intent: ResearchIntent,
        playbooks: tuple[ResearchPlaybook, ...],
    ) -> tuple[ResearchQuestionNode, ...]:
        broad = intent.task_mode in {"BROAD_RESEARCH", "END_TO_END_RESEARCH"}
        selected: dict[str, tuple[ResearchPlaybook, PlaybookAxis, str]] = {}

        for playbook in playbooks:
            for axis in playbook.axes:
                overlap = set(axis.question_types) & set(intent.question_types)
                if not broad and axis.question_types and not overlap:
                    continue
                reason = (
                    "Broad or end-to-end task includes the playbook's core research axis."
                    if broad
                    else f"Axis matches question types: {', '.join(sorted(overlap))}."
                )
                current = selected.get(axis.dedupe_key)
                if current is None or axis.priority > current[1].priority:
                    selected[axis.dedupe_key] = (playbook, axis, reason)

        if not selected:
            for playbook in playbooks:
                for axis in playbook.axes:
                    selected.setdefault(
                        axis.dedupe_key,
                        (
                            playbook,
                            axis,
                            "No focused axis matched; retained as a playbook fallback.",
                        ),
                    )

        axis_to_node: dict[tuple[str, str], str] = {}
        dedupe_key_to_node: dict[str, str] = {}
        for playbook, axis, _ in selected.values():
            node_id = _node_id(playbook.playbook_id, axis.axis_id)
            if axis.dedupe_key in dedupe_key_to_node:
                raise QuestionGraphCompositionError(
                    f"Multiple selected axes survived dedupe key {axis.dedupe_key}"
                )
            axis_to_node[(playbook.playbook_id, axis.axis_id)] = node_id
            dedupe_key_to_node[axis.dedupe_key] = node_id

        variables = _template_variables(intent)
        nodes: list[ResearchQuestionNode] = []
        ordered = sorted(
            selected.values(),
            key=lambda item: (-item[1].priority, item[0].playbook_id, item[1].axis_id),
        )
        for playbook, axis, selection_reason in ordered:
            language = intent.language if intent.language in axis.question_templates else "en"
            reference = PlaybookReference(
                playbook_id=playbook.playbook_id,
                version=playbook.version,
                status=playbook.status,
            )
            local_dependencies = tuple(
                axis_to_node[(playbook.playbook_id, dependency)]
                for dependency in axis.dependencies
                if (playbook.playbook_id, dependency) in axis_to_node
            )
            cross_playbook_dependencies = tuple(
                dedupe_key_to_node[dedupe_key]
                for dedupe_key in axis.dependency_dedupe_keys
                if dedupe_key in dedupe_key_to_node
                and dedupe_key_to_node[dedupe_key]
                != axis_to_node[(playbook.playbook_id, axis.axis_id)]
            )
            dependencies = tuple(
                dict.fromkeys((*local_dependencies, *cross_playbook_dependencies))
            )
            evidence_needs = axis.evidence_needs
            candidate_capability_classes = axis.candidate_capability_classes
            if _is_human_only_without_cross_species_scope(intent):
                pruned_evidence_needs = tuple(
                    item for item in evidence_needs if item != "orthology_records"
                )
                if pruned_evidence_needs:
                    evidence_needs = pruned_evidence_needs
                    candidate_capability_classes = tuple(
                        item
                        for item in candidate_capability_classes
                        if item != "orthology_resolution"
                    )
            nodes.append(
                ResearchQuestionNode(
                    node_id=_node_id(playbook.playbook_id, axis.axis_id),
                    axis=axis.axis_id,
                    question=_format(axis.question_templates[language], variables),
                    why_included=_format(axis.why_templates[language], variables),
                    selection_reason=selection_reason,
                    priority=axis.priority,
                    source_playbook=reference,
                    evidence_needs=evidence_needs,
                    candidate_capability_classes=candidate_capability_classes,
                    pca_context_requirements=axis.pca_context_requirements,
                    dependencies=dependencies,
                    ambiguity_gates=axis.ambiguity_gates,
                    skip_conditions=tuple(
                        dict.fromkeys(playbook.global_skip_conditions + axis.skip_conditions)
                    ),
                    stop_conditions=tuple(
                        dict.fromkeys(playbook.global_stop_conditions + axis.stop_conditions)
                    ),
                    allowed_claim_level=axis.allowed_claim_level,
                )
            )
        return tuple(nodes)


class StructuredQuestionGraphComposer:
    """Let a structured model select and refine retrieved playbook candidates.

    Evidence needs, capabilities, guardrails, and stopping conditions remain
    registry-controlled. The model selects relevant candidate nodes and writes
    task-specific scientific questions and reasons.
    """

    source = DecompositionSource.STRUCTURED_MODEL

    def __init__(self, client: StructuredQuestionGraphClient, *, candidate_composer=None) -> None:
        self._client = client
        self._fallback = candidate_composer or PlaybookQuestionComposer()

    def compose(
        self,
        intent: ResearchIntent,
        playbooks: tuple[ResearchPlaybook, ...],
    ) -> tuple[ResearchQuestionNode, ...]:
        candidates = self._fallback.compose(intent, playbooks)
        candidate_by_id = {node.node_id: node for node in candidates}
        payload = self._client.compose_question_graph(
            question_graph_request_payload(
                intent.to_dict(),
                [asdict(node) for node in candidates],
            )
        )
        if not isinstance(payload, Mapping):
            raise QuestionGraphCompositionError("Question composer output must be an object")
        selected_raw = payload.get("selected_nodes")
        if not isinstance(selected_raw, list) or not selected_raw:
            raise QuestionGraphCompositionError("selected_nodes must be a non-empty list")

        selected: dict[str, ResearchQuestionNode] = {}
        for item in selected_raw:
            if not isinstance(item, Mapping):
                raise QuestionGraphCompositionError("Each selected node must be an object")
            try:
                node_id = str(item["node_id"])
                question = str(item["question"]).strip()
                why_included = str(item["why_included"]).strip()
                selection_reason = str(item["selection_reason"]).strip()
            except KeyError as error:
                raise QuestionGraphCompositionError(
                    "Selected node missing keys: "
                    f"{sorted({'node_id', 'question', 'why_included', 'selection_reason'} - set(item))}; "
                    "required keys: ['node_id', 'question', 'selection_reason', 'why_included']"
                ) from error
            if node_id not in candidate_by_id:
                raise QuestionGraphCompositionError(
                    f"Selected node {node_id!r} is outside retrieved playbooks; "
                    "selected_nodes.node_id must be an ID from the returned candidates; "
                    f"allowed IDs: {sorted(candidate_by_id)}"
                )
            if node_id in selected:
                raise QuestionGraphCompositionError(
                    f"Model selected the same node more than once: {node_id}"
                )
            if not question or not why_included or not selection_reason:
                raise QuestionGraphCompositionError(
                    "Selected node fields question, why_included, and selection_reason "
                    "must each contain nonempty text"
                )
            selected[node_id] = replace(
                candidate_by_id[node_id],
                question=question,
                why_included=why_included,
                selection_reason=selection_reason,
            )

        def include_dependencies(node_id: str) -> None:
            node = candidate_by_id[node_id]
            for dependency in node.dependencies:
                if dependency not in selected:
                    selected[dependency] = candidate_by_id[dependency]
                    include_dependencies(dependency)

        for node_id in tuple(selected):
            include_dependencies(node_id)

        return tuple(
            sorted(
                selected.values(),
                key=lambda node: (-node.priority, node.node_id),
            )
        )


def _template_variables(intent: ResearchIntent) -> dict[str, str]:
    subject = intent.subjects[0].input_name if intent.subjects else "the research subject"
    stage = (
        ", ".join(intent.context.disease_stage.values)
        if intent.context.disease_stage.values
        else "unspecified disease stage"
    )
    treatment = (
        ", ".join(intent.context.treatment_context.values)
        if intent.context.treatment_context.values
        else "unspecified treatment context"
    )
    endpoint = (
        ", ".join(intent.context.clinical_endpoint.values)
        if intent.context.clinical_endpoint.values
        else "unspecified clinical endpoint"
    )
    return {
        "subject": subject,
        "stage": stage,
        "treatment": treatment,
        "endpoint": endpoint,
    }


def _is_human_only_without_cross_species_scope(intent: ResearchIntent) -> bool:
    species = {
        value.strip().casefold()
        for value in intent.context.species_model.values
        if value.strip()
    }
    return (
        species == {"human"}
        and "cross_species_translation" not in intent.question_types
    )


def _format(template: str, variables: Mapping[str, str]) -> str:
    try:
        return template.format_map(variables)
    except KeyError as error:
        raise QuestionGraphCompositionError(
            f"Unknown playbook template variable: {error.args[0]}"
        ) from error


def _node_id(playbook_id: str, axis_id: str) -> str:
    prefix = playbook_id.removeprefix("pca.").replace(".", "_")
    return f"{prefix}__{axis_id}"
