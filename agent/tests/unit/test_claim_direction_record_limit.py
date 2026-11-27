"""Native context and entry cardinality, not scientific record admission."""

import json
from dataclasses import replace

import pytest

from pca_research_agent.evidence.claim_direction_models import ClaimDirectionContext
from pca_research_agent.evidence.managed_claim_direction import (
    ClaimDirectionPreparationStore,
    build_managed_claim_direction_entry,
    inspect_claim_direction_inner_state,
)
from pca_research_agent.runtime.store_primitives import artifact_reference, canonical_json_bytes
from tests.unit.test_research_task_coordinator_m4k import _accepted_m4j_source


@pytest.mark.parametrize("record_count", [20, 21])
def test_native_claim_direction_admission_refuses_more_than_twenty_records(tmp_path, record_count):
    task = "offline-cardinality-boundary"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task)
    prepared = coordinator.prepare_research_task_claim_direction_entry(task_id=task)
    entry = prepared["delegated_state"]["claim_direction_entry"]
    result = coordinator._explicit_claim_bundles.load_result(
        task_id=task, bundle_id=entry["explicit_claim_result_bundle_id"],
    )
    decision = coordinator._explicit_claim_bundles.load_decision(
        result_bundle=result, decision_id=entry["explicit_claim_result_decision_id"],
    )
    contexts, references = [], []
    for claim in entry["claims"]:
        context = ClaimDirectionContext.from_dict(json.loads(
            (tmp_path / claim["inner_context_artifact"]["relative_path"]).read_text()
        ))
        first = context.records[0]
        # Synthetic unit inputs only: these added records are never persisted or
        # passed off as new Relevance results. The test isolates the size guard.
        records = (first, *(replace(first, pmid=str(10000 + n))
                            for n in range(record_count - 1)))
        context = replace(context, records=records)
        contexts.append(context)
        content = canonical_json_bytes(context.to_dict(), error_type=ValueError,
                                       error_message="Invalid test context")
        references.append(artifact_reference(
            artifact_type="claim_direction_context",
            relative_path=claim["inner_context_artifact"]["relative_path"], content=content,
        ))
    inventory_root = tmp_path / "candidate-inventory"
    inventory_root.mkdir(mode=0o700)
    if record_count == 21:
        # The typed context rejects this before an inventory/entry can be written.
        with pytest.raises(ValueError, match="abstract records are invalid"):
            inspect_claim_direction_inner_state(runs_root=inventory_root, contexts=contexts)
        assert not list(inventory_root.iterdir())
        return
    inventory = ClaimDirectionPreparationStore(inventory_root).persist_or_load(
        task_id=task,
        explicit_claim_result_decision_id=entry["explicit_claim_result_decision_id"],
        inventory_items=inspect_claim_direction_inner_state(
            runs_root=inventory_root, contexts=contexts,
        ),
    )
    arguments = {key: entry[key] for key in (
        "task_id", "source_control_revision", "control_session_id", "control_head_event_id",
        "control_head_event_sha256",
    )}
    arguments.update(
        explicit_claim_result_bundle=result, explicit_claim_result_decision_bundle=decision,
        contexts=contexts, context_artifacts=references, prewrite_inventory_bundle=inventory,
    )
    candidate = build_managed_claim_direction_entry(**arguments)
    assert candidate["record_count"] == 20
    assert not candidate["model_access_authorized"]
    assert not candidate["can_enter_claim_ledger"]
