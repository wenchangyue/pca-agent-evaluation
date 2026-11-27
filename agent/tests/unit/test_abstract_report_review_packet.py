"""Synthetic native preparation, not an independent scientific review."""

from copy import deepcopy

import pytest

from pca_research_agent.reporting.abstract_claim_admission import admit_abstract_direction_claims
from pca_research_agent.runtime.events import RunStage
from pca_research_agent.task_completion.abstract_report_review import (
    build_review_request,
    validate_review_candidate,
    validate_review_request,
)
from pca_research_agent.task_completion.abstract_report_workflow import ARTIFACT
from pca_research_agent.task_completion.report_workflow import ResearchTaskReportWorkflow
from tests.unit.test_abstract_claim_admission import setup


@pytest.mark.parametrize("quantified", [True, False])
def test_native_review_packet_preserves_sources_and_does_not_approve(tmp_path, monkeypatch, quantified):
    caller, plan, sdk, network = setup(tmp_path, monkeypatch, quantified=quantified)
    kwargs = {"task_id": caller.task_id, "plan_id": plan.plan_id}
    admit_abstract_direction_claims(runs_root=caller.root, **kwargs)
    owner = ResearchTaskReportWorkflow(caller.root)
    if quantified:
        append = owner._events.append
        count = 0
        def interrupted(**kwargs):
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError("synthetic interruption after first report event")
            return append(**kwargs)
        monkeypatch.setattr(owner._events, "append", interrupted)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            owner.prepare_abstract_review(**kwargs)
        monkeypatch.setattr(owner._events, "append", append)
    result = owner.prepare_abstract_review(**kwargs)
    packet = result["packet"]
    assert not result["report_authorized"] and not result["research_task_completed"]
    assert result["status"] == ("AWAITING_INDEPENDENT_REPORT_REVIEW" if quantified else "NO_REPORT_AWAITING_RESEARCHER_REVIEW")
    assert owner.prepare_abstract_review(**kwargs) == result
    assert owner.load_abstract_review(task_id=caller.task_id, workflow_id=packet["workflow_id"]) == result
    events = owner._events.events(task_id=caller.task_id, workflow_id=packet["workflow_id"])
    assert len(events) == (3 if quantified else 1)
    assert events[-1].stage == (RunStage.FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED
                               if quantified else RunStage.REPORT_WRITING_INPUTS_VERIFIED)
    assert all("RESEARCHER" not in event.stage.value for event in events)
    review_args = {"task_id": caller.task_id, "workflow_id": packet["workflow_id"]}
    if quantified:
        request = build_review_request(owner, **review_args)
        validate_review_request(owner, request=request, **review_args)
        forged_request = deepcopy(request)
        forged_request["external_data"]["rendered_markdown"] = "Invented conclusion"
        with pytest.raises(ValueError, match="differs"):
            validate_review_request(owner, request=forged_request, **review_args)
        candidate = {"schema_version": "1.0.0", "workflow_id": packet["workflow_id"],
                     "source_packet_sha256": result["packet_artifact"]["sha256"],
                     "action": "APPROVE", "review_reason": "Synthetic review fixture only",
                     "dimension_reviews": [{"dimension": name, "judgement": "PASS", "rationale": "Fixture"}
                                           for name in request["output_contract"]["required_dimensions"]]}
        checked = validate_review_candidate(owner, candidate=candidate, **review_args)
        assert checked == {"candidate_valid": True, "provider_provenance_verified": False,
                           "report_authorized": False, "task_completion_authorized": False}
        for key, value in (("independent_review", True), ("source_packet_sha256", "0" * 64),
                           ("action", "REVISE"), ("review_reason", " "), ("dimension_reviews", [])):
            forged = deepcopy(candidate)
            forged[key] = value
            with pytest.raises(ValueError):
                validate_review_candidate(owner, candidate=forged, **review_args)
        for judgement, action in (("CONCERN", "REVISE"), ("BLOCK", "BLOCK")):
            revised = deepcopy(candidate)
            revised["dimension_reviews"][0]["judgement"] = judgement
            with pytest.raises(ValueError, match="conflicts"):
                validate_review_candidate(owner, candidate=revised, **review_args)
            revised["action"] = action
            assert validate_review_candidate(owner, candidate=revised, **review_args)["candidate_valid"]
        assert owner._events.events(**review_args) == events
    else:
        with pytest.raises(ValueError, match="No-report"):
            build_review_request(owner, **review_args)
    with pytest.raises(RuntimeError, match="identity differs"):
        owner.store.write_stage(task_id="foreign-task", workflow_id=packet["workflow_id"],
                                 artifact_type=ARTIFACT, payload=packet)
    assert not (caller.root / "foreign-task").exists()
    for field, value in (("markdown", "An invented conclusion"), ("deterministic_checks", []),
                         ("prepared_at_utc", "2000-01-01T00:00:00+00:00")):
        forged = deepcopy(packet)
        forged[field] = value
        with pytest.raises((ValueError, RuntimeError)):
            owner.store.write_stage(task_id=caller.task_id, workflow_id=packet["workflow_id"],
                                     artifact_type=ARTIFACT, payload=forged)
    source = caller.root / packet["view"]["coverage"]["outcome_sources"][0]["artifact"]["relative_path"]
    original = source.read_bytes()
    source.write_bytes(original + b" ")
    with pytest.raises((ValueError, RuntimeError)):
        owner.load_abstract_review(task_id=caller.task_id, workflow_id=packet["workflow_id"])
    with pytest.raises((ValueError, RuntimeError)):
        build_review_request(owner, **review_args)
    source.write_bytes(original)
    assert len(network.calls) == 3 and len(sdk.calls) == 8
