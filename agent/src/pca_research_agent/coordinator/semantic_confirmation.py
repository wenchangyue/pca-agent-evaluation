"""Receipt-derived front door for version 1.2 research boundaries.

Preparation and research have distinct native task IDs and envelopes. The
research packet pins preparation evidence; neither phase rewrites the other.
"""
import json

from pca_research_agent.coordinator.scientific_calls import _bytes
from pca_research_agent.decomposition.task_boundary import draft_task_boundary
from pca_research_agent.planning.focus import research_question_graph_from_payload


def recorded_semantic_draft(*, runs_root, preparation, symbols, cost_ceiling_usd, max_attempts):
    from pca_research_agent.coordinator.preparation_scope import SourceBoundPreparationScope
    from pca_research_agent.coordinator.subscription_preparation import replay_recorded_preparation
    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore

    if set(preparation) != {"task_id", "scope"}:
        raise ValueError("Invalid semantic preparation reference")
    task_id, scope = preparation["task_id"], preparation["scope"]
    control = TaskBudgetControlStore(runs_root)
    guard = SourceBoundPreparationScope(runs_root=runs_root, task_id=task_id,
                                       scope=scope, symbols=symbols)
    context = {"mode": "PREPARATION_NOT_BOUNDARY_CONFIRMATION", "task_id": task_id,
               "envelope_sha256": control.budget(task_id).envelope.sha256}
    for row in control.model_calls(task_id):
        guard(context, row["request"]["operation"], row["request"]["input_payload"])
    binding = replay_recorded_preparation(runs_root=runs_root, task_id=task_id,
                                         symbols=symbols, answer_rounds=scope["answer_rounds"],
                                         preparation_profile=scope.get("preparation_profile"),
                                         action_aware=scope.get("action_aware", False))
    draft = dict(binding["candidate"])
    graph = research_question_graph_from_payload(draft["research_question_graph"])
    draft.update({
        "status": "AWAITING_TASK_BOUNDARY_CONFIRMATION",
        "mode": "RECORDED_SEMANTIC_PREPARATION_NOT_AUTHORIZATION",
        "task_boundary": draft_task_boundary(graph, cost_ceiling_usd=cost_ceiling_usd,
                                             max_attempts=max_attempts),
        "unverified_symbols": [], "registry_files_sha256": scope["registry_files_sha256"],
        "preparation": preparation, "preparation_receipts": binding["receipts"],
        "preparation_envelope_sha256": binding["envelope_sha256"],
    })
    return json.loads(_bytes(draft))


def validate_semantic_draft(draft, *, runs_root):
    """Runtime replay of an already identity-attested boundary, without I/O to HGNC.

    Initial confirmation must call recorded_semantic_draft with the real pinned
    HGNC object. Here the immutable boundary supplies that attested identity map,
    just as legacy boundary replay does not redownload the reference.
    """
    from dataclasses import replace

    if runs_root is None:
        raise ValueError("Semantic boundary validation requires its native runs root")
    subjects = draft["research_intent"]["subjects"]
    verified = {row["input_name"]: row["normalized_name"] for row in subjects
                if row["identity_status"] == "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"}
    class AttestedSymbols:
        sha256 = draft["hgnc_snapshot_sha256"]

        def normalize(self, subject):
            if subject.input_name not in verified or verified[subject.input_name] != subject.input_name:
                raise ValueError("Missing attested gene identity")
            return replace(subject, normalized_name=subject.input_name,
                           identity_status="VERIFIED_IN_PINNED_HGNC_SNAPSHOT")
    boundary = draft["task_boundary"]
    replay = recorded_semantic_draft(runs_root=runs_root, preparation=draft["preparation"],
        symbols=AttestedSymbols(), cost_ceiling_usd=boundary["cost_ceiling_usd"],
        max_attempts=boundary["max_attempts"])
    if _bytes(replay) != _bytes(draft):
        raise ValueError("Semantic boundary differs from its recorded preparation")
