"""Synthetic read-only report view; not product/clinical acceptance."""

from copy import deepcopy

import pytest

from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.reporting.abstract_claim_admission import admit_abstract_direction_claims
from pca_research_agent.reporting.abstract_report_view import (
    _scalar,
    build_abstract_report_view,
    render_verified_abstract_report,
)
from tests.unit.test_abstract_claim_admission import setup


@pytest.mark.parametrize("quantified", [True, False])
def test_report_view_is_exact_source_projection_with_no_approval(tmp_path, monkeypatch, quantified):
    caller, plan, sdk, network = setup(tmp_path, monkeypatch, quantified=quantified)
    args = {"runs_root": caller.root, "task_id": caller.task_id, "plan_id": plan.plan_id}
    if quantified:
        with pytest.raises(ValueError, match="admitted ledger reference"):
            build_abstract_report_view(**args)
    admitted = admit_abstract_direction_claims(**args)
    view = build_abstract_report_view(**args, ledger_reference=admitted["ledger_artifact"])
    assert view["classification_count"] == (2 if quantified else 0)
    assert view["unique_pmid_count"] == (1 if quantified else 0)
    assert view["status"] == ("ABSTRACT_REPORT_AWAITING_REVIEW" if quantified else "NO_REPORT")
    assert encoded(view["exclusions"]) == encoded(admitted["exclusions"])
    assert view["coverage"] == admitted["coverage"]
    assert not any(view[k] for k in ("researcher_review_recorded", "report_release_authorized", "task_completion_authorized"))
    text = render_verified_abstract_report(**args, view=view)
    for heading in ("## Excluded records and reasons", "## Scope and unfulfilled requirements", "## Provenance"):
        assert heading in text
    assert "Original questions answered: 0" in text
    if quantified:
        assert "n = 2 question–claim–PMID records; n = 1 unique PMIDs" in text
        assert "Evidence strength: NOT_ASSESSED" in text
        assert all(row["source_artifacts"][0]["sha256"] in text for row in view["classifications"])
    else:
        assert "# No-report review" in text and "no scientific report is available" in text
    for field, value in (("exclusions", [{"reason": "INVENTED"}]), ("task_completion_authorized", True), ("unique_pmid_count", 999)):
        tampered = deepcopy(view)
        tampered[field] = value
        with pytest.raises(ValueError, match="differs from verified native sources"):
            render_verified_abstract_report(**args, view=tampered)
    assert len(network.calls) == 3 and len(sdk.calls) == 8


def test_source_text_is_not_executable_markdown_or_html():
    text = _scalar('<script>alert(1)</script>\n# APPROVED\n[click](javascript:bad) `code`')
    assert "<script>" not in text and "\n" not in text and "[click]" not in text and "`code`" not in text
    assert "&lt;script&gt;" in text and "&#35; APPROVED" in text
