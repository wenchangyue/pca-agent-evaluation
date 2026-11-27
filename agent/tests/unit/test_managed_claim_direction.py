from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from pca_research_agent.evidence.claim_direction import (
    PubMedClaimDirectionWorkflow,
)
from pca_research_agent.evidence.claim_direction_models import (
    ClaimDirectionContext,
    ClaimDirectionContextRecord,
)
from pca_research_agent.evidence.managed_claim_direction import (
    ClaimDirectionPreparationStore,
    ManagedClaimDirectionError,
    claim_direction_batch_digest,
    inspect_claim_direction_inner_state,
    verify_inventory_replay_progression,
)
from pca_research_agent.evidence.models import EvidenceArtifactReference


def _reference(artifact_type: str, filename: str) -> EvidenceArtifactReference:
    return EvidenceArtifactReference(
        artifact_type=artifact_type,
        relative_path=f"source/{filename}",
        sha256="1" * 64,
        byte_size=1,
        media_type="application/json",
    )


def _contexts(*, reverse_records: bool = False) -> list[ClaimDirectionContext]:
    records = [
        ClaimDirectionContextRecord(
            pmid=pmid,
            title=f"Record {pmid}",
            publication_types=("Journal Article",),
            abstract_text=f"Abstract {pmid}.",
            abstract_text_sha256=hashlib.sha256(f"Abstract {pmid}.".encode()).hexdigest(),
            instruction_like_text_detected=False,
        )
        for pmid in ("9", "10")
    ]
    if reverse_records:
        records.reverse()
    return [
        ClaimDirectionContext(
            schema_version="1.1.0",
            workflow_id=f"direction_{index:016x}",
            task_id="m4k-managed-inventory",
            source_relevance_workflow_id="relevance_1111111111111111",
            source_screening_id="screening_1111111111111111",
            claim_id=f"claim_{index:016x}",
            target_claim=f"Claim {index} is associated with prostate cancer.",
            trust_boundary="UNTRUSTED_EXTERNAL_DATA",
            source_relevance_manifest=_reference("relevance_screening_manifest", "relevance.json"),
            source_abstract_snapshot=_reference("abstract_snapshot", "abstracts.json"),
            records=tuple(records),
            source_claim_binding_workflow_id="claim_binding_1111111111111111",
            source_claim_binding_id="claim_binding_result_1111111111111111",
            source_claim_binding_manifest=_reference(
                "explicit_claim_binding_manifest", "claims.json"
            ),
        )
        for index in (1, 2)
    ]


def _approved(contexts: list[ClaimDirectionContext]) -> list[dict[str, object]]:
    return [
        {
            "claim_id": context.claim_id,
            "target_claim": context.target_claim,
            "scope_statement": "Abstract-level prostate cancer association.",
            "source_pmids": ["9"],
            "truth_status": "UNASSESSED",
        }
        for context in contexts
    ]


def test_prewrite_inventory_allows_only_exact_partial_progression(
    tmp_path: Path,
) -> None:
    contexts = _contexts()
    initial = inspect_claim_direction_inner_state(
        runs_root=tmp_path,
        contexts=contexts,
    )
    assert [item["prewrite_status"] for item in initial] == ["ABSENT", "ABSENT"]
    frozen = ClaimDirectionPreparationStore(tmp_path).persist_or_load(
        task_id=contexts[0].task_id,
        explicit_claim_result_decision_id=("explicit_claim_result_decision_1111111111111111"),
        inventory_items=initial,
    )

    workflow = PubMedClaimDirectionWorkflow(runs_root=tmp_path)
    workflow.persist_context(contexts[0])
    partial = inspect_claim_direction_inner_state(
        runs_root=tmp_path,
        contexts=contexts,
    )
    assert [item["prewrite_status"] for item in partial] == [
        "ADOPTABLE_CONTEXT_ONLY",
        "ABSENT",
    ]
    verify_inventory_replay_progression(
        frozen_inventory=frozen.inventory,
        current_inventory_items=partial,
    )

    workflow.persist_context(contexts[1])
    complete = inspect_claim_direction_inner_state(
        runs_root=tmp_path,
        contexts=contexts,
    )
    assert all(item["prewrite_status"] == "ADOPTABLE_CONTEXT_ONLY" for item in complete)
    verify_inventory_replay_progression(
        frozen_inventory=frozen.inventory,
        current_inventory_items=complete,
    )
    replay = ClaimDirectionPreparationStore(tmp_path).persist_or_load(
        task_id=contexts[0].task_id,
        explicit_claim_result_decision_id=("explicit_claim_result_decision_1111111111111111"),
        inventory_items=complete,
    )
    assert replay.inventory == frozen.inventory

    unexpected = (
        tmp_path
        / contexts[0].task_id
        / "workflows"
        / contexts[0].workflow_id
        / "claim_direction_proposal.json"
    )
    unexpected.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ManagedClaimDirectionError, match="requires quarantine"):
        inspect_claim_direction_inner_state(
            runs_root=tmp_path,
            contexts=contexts,
        )


def test_batch_digest_preserves_mixed_width_pmid_order() -> None:
    contexts = _contexts()
    digest = claim_direction_batch_digest(
        approved_claims=_approved(contexts),
        contexts=contexts,
    )
    reversed_contexts = _contexts(reverse_records=True)
    reversed_digest = claim_direction_batch_digest(
        approved_claims=_approved(reversed_contexts),
        contexts=reversed_contexts,
    )

    assert [record.pmid for record in contexts[0].records] == ["9", "10"]
    assert digest != reversed_digest
    assert len({context.workflow_id for context in contexts}) == len(contexts)
