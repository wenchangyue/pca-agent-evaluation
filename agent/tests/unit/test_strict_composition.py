"""Synthetic semantic-preparation contracts; no network or model invocation."""
from dataclasses import asdict, replace

import pytest
from jsonschema import ValidationError

from pca_research_agent.decomposition.composer import (
    PlaybookQuestionComposer,
    QuestionGraphCompositionError,
)
from pca_research_agent.decomposition.front_door import prepare_research
from pca_research_agent.decomposition.models import ContextValue, InformationStatus
from pca_research_agent.decomposition.playbooks import PlaybookRegistry
from pca_research_agent.decomposition.strict_composition import (
    StrictStructuredQuestionGraphComposer,
    validate_context_roles,
)
from pca_research_agent.planning.focus import research_question_graph_from_payload


def fixture(gene="SPOP"):
    draft = prepare_research(
        f"请检索已发表文献：{gene} 突变是否与前列腺癌根治术后的生化复发相关？",
        answer_rounds=[{"comparator": [f"{gene} wild-type patients after radical prostatectomy"]}],
    )
    graph = research_question_graph_from_payload(draft["research_question_graph"])
    # Explicitly synthetic corrected input, not a claimed model extraction.
    intent = replace(graph.intent, context=replace(graph.intent.context, disease_stage=ContextValue()))
    registry = PlaybookRegistry()
    playbooks = tuple(registry.get(ref.playbook_id) for ref in graph.selected_playbooks)
    candidates = PlaybookQuestionComposer().compose(intent, playbooks)
    by_id = {node.node_id: node for node in candidates}
    selected = set()
    def include(node_id):
        if node_id in selected:
            return
        selected.add(node_id)
        for dep in by_id[node_id].dependencies:
            include(dep)
    include("single_gene_or_protein__evidence_landscape")
    payload = {"selected_nodes": [
        {"node_id": node_id,
         "question": f"Synthetic question for {gene} mutation/BCR: {node_id}",
         "why_included": "Synthetic prerequisite or literature association question",
         "selection_reason": "Synthetic task-specific selection"}
        for node_id in sorted(selected)]}
    return graph.intent, intent, playbooks, candidates, payload


class Client:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def compose_question_graph(self, request):
        self.calls.append(request)
        return self.payload


@pytest.mark.parametrize("gene", ["SPOP", "TP53"])
def test_focused_selection_preserves_registry_contracts(gene):
    _, intent, playbooks, candidates, payload = fixture(gene)
    client = Client(payload)
    nodes = StrictStructuredQuestionGraphComposer(client).compose(intent, playbooks)
    assert len(nodes) == 4
    assert len(client.calls) == 1
    assert client.calls[0]["research_intent"]["raw_text"] == intent.raw_text
    by_id = {n.node_id: n for n in candidates}
    for node in nodes:
        assert gene in node.question and "mutation/BCR" in node.question
        before, after = asdict(by_id[node.node_id]), asdict(node)
        for key in ("question", "why_included", "selection_reason"):
            before.pop(key); after.pop(key)
        assert before == after
    assert not any(n.axis in {"model_performance", "external_validation", "human_disease_distribution"}
                   for n in nodes)


def test_missing_dependency_does_not_silently_restore_generic_template():
    _, intent, playbooks, _, payload = fixture()
    payload["selected_nodes"] = [row for row in payload["selected_nodes"]
                                 if row["node_id"].endswith("evidence_landscape")]
    with pytest.raises(QuestionGraphCompositionError, match="Every dependency"):
        StrictStructuredQuestionGraphComposer(Client(payload)).compose(intent, playbooks)


@pytest.mark.parametrize("mutation", ["extra_root", "extra_node", "nonstring", "blank", "duplicate", "unknown"])
def test_untrusted_selection_is_rejected(mutation):
    _, intent, playbooks, _, payload = fixture()
    row = payload["selected_nodes"][0]
    if mutation == "extra_root":
        payload["approved"] = True
    elif mutation == "extra_node":
        row["allowed_claim_level"] = "CAUSAL_PROOF"
    elif mutation == "nonstring":
        row["question"] = ["not", "a string"]
    elif mutation == "blank":
        row["question"] = "  "
    elif mutation == "duplicate":
        payload["selected_nodes"].append(dict(row))
    else:
        row["node_id"] = "invented_axis"
    with pytest.raises((ValidationError, QuestionGraphCompositionError)):
        StrictStructuredQuestionGraphComposer(Client(payload)).compose(intent, playbooks)


def test_endpoint_stage_conflict_stops_before_model_call_without_mutating_source():
    original, _, playbooks, _, payload = fixture()
    before = original.to_dict()
    client = Client(payload)
    with pytest.raises(QuestionGraphCompositionError, match="roles"):
        StrictStructuredQuestionGraphComposer(client).compose(original, playbooks)
    assert client.calls == [] and original.to_dict() == before


def test_recurrence_population_not_unconditionally_forbidden():
    _, intent, _, _, _ = fixture()
    intent = replace(intent, context=replace(intent.context,
        disease_stage=ContextValue(values=("biochemical_recurrence",),
                                   status=InformationStatus.EXPLICIT,
                                   evidence=("patients already experiencing recurrence",)),
        clinical_endpoint=ContextValue(values=("OS",), status=InformationStatus.EXPLICIT,
                                       evidence=("overall survival",))))
    validate_context_roles(intent)
