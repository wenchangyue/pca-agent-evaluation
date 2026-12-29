"""Synthetic source projection; not real scientific/report acceptance."""

import pytest

import tests.unit.test_claim_direction_screening as direction_fixture
import tests.unit.test_scientific_literature_flow as scientific_fixture
import tests.unit.test_task_literature_admission as admission_fixture
from pca_research_agent.reporting.abstract_direction_candidate import (
    prepare_abstract_direction_candidate,
)
from tests.unit.test_task_literature_outcomes import setup_outcome


@pytest.mark.parametrize(("all_bad", "quantified"), [(False, True), (False, False), (True, False)])
def test_source_candidates_keep_exclusions_and_never_invent_certainty(tmp_path, monkeypatch, all_bad, quantified):
    if quantified:
        span = direction_fixture.SUPPORT_SPAN + " In n = 494 tumors, P < 0.001."
        for module in (direction_fixture, scientific_fixture, admission_fixture):
            monkeypatch.setattr(module, "SUPPORT_SPAN", span)
    flow, _, plan, ref, result = setup_outcome(tmp_path, all_bad=all_bad)
    control, task = flow.caller.control, flow.caller.task_id
    with pytest.raises(ValueError, match="all selected literature outcomes"):
        prepare_abstract_direction_candidate(runs_root=flow.root, task_id=task, plan_id=plan.plan_id)
    control.bind_literature_outcome(task, plan_artifact=ref, flow_result=result)
    candidate = prepare_abstract_direction_candidate(runs_root=flow.root, task_id=task, plan_id=plan.plan_id)
    assert not candidate["can_enter_claim_ledger"] and not candidate["report_authorized"]
    assert not candidate["task_completion_authorized"]
    assert any(e["stage"] == "CITATION" for e in candidate["exclusions"])
    if all_bad or not quantified:
        assert candidate["status"] == "NO_REPORT_CANDIDATES" and not candidate["candidates"]
        if not all_bad:
            assert any(e.get("reason") == "QUANTITY_GATE_NOT_PASSED" for e in candidate["exclusions"])
    else:
        assert candidate["status"] == "CANDIDATE_REQUIRES_ADMISSION"
        assert len(candidate["candidates"]) == 1
        row = candidate["candidates"][0]
        assert row["pmid"] == "111" and row["evidence_strength"] == "NOT_ASSESSED"
        assert not row["target_claim_asserted"] and row["source_outcome"]["sha256"]
        assert row["claim_ceiling_assessment"] == "REQUIRED_BEFORE_LEDGER_ADMISSION"
