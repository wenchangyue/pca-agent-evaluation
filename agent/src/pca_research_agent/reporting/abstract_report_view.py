"""Read-only, source-reconstructed abstract report view for the final reviewer.

This is a report-body adapter, not a second report workflow or terminal store.
It cannot record approval or completion. Native report review/terminal wiring
must preserve these source and scope constraints before release.
"""

import hashlib
import json
from collections import Counter
from dataclasses import asdict

from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.reporting.abstract_claim_admission import (
    prepare_abstract_ledger_admission,
    verify_abstract_ledger_source,
)
from pca_research_agent.task_completion.report_workflow import _escape_markdown_text

WARNINGS = (
    "Abstract-only source classifications, not an established biomedical conclusion.",
    "The assessed proposition is shown for context and is not asserted as true.",
    "Evidence strength is NOT_ASSESSED; full text and risk of bias were not appraised.",
    "No pooled effect, causal inference, clinical utility or treatment recommendation is authorized.",
    "Execution coverage is not original-question completion. Final researcher review remains required.",
)


def build_abstract_report_view(*, runs_root, task_id, plan_id, ledger_reference=None):
    """Require complete verified ledger admission, or an honest no-report view."""
    args = {"runs_root": runs_root, "task_id": task_id, "plan_id": plan_id}
    if ledger_reference is None:
        source = prepare_abstract_ledger_admission(**args)
        if source["entries"]:
            raise ValueError("Eligible abstract classifications require their admitted ledger reference")
    else:
        if isinstance(ledger_reference, dict):
            ledger_reference = EvidenceArtifactReference(**ledger_reference)
        source = verify_abstract_ledger_source(**args, reference=ledger_reference)
    rows = source["entries"]
    body = {
        "schema_version": "0.1.0", "task_id": task_id, "plan_id": plan_id,
        "status": "ABSTRACT_REPORT_AWAITING_REVIEW" if rows else "NO_REPORT",
        "count_unit": "QUESTION_CLAIM_PMID", "classification_count": len(rows),
        "unique_pmid_count": len({row["pmid"] for row in rows}),
        "exclusion_record_count": len(source["exclusions"]),
        "ledger_artifact": None if ledger_reference is None else asdict(ledger_reference), "classifications": rows,
        "exclusions": source["exclusions"], "coverage": source["coverage"],
        "limitations": list(WARNINGS), "researcher_review_recorded": False,
        "report_release_authorized": False, "task_completion_authorized": False,
    }
    # Normalize dataclass-derived tuple/enum values; retain every exclusion byte.
    body = json.loads(encoded(body))
    return {**body, "view_id": "abstract_report_view_" + hashlib.sha256(encoded(body)).hexdigest()[:16]}


def render_verified_abstract_report(*, runs_root, task_id, plan_id, view, explain_exclusions=False):
    """Rebuild before display; a self-consistent local view hash is insufficient."""
    expected = build_abstract_report_view(
        runs_root=runs_root, task_id=task_id, plan_id=plan_id,
        ledger_reference=view.get("ledger_artifact"),
    )
    if encoded(view) != encoded(expected):
        raise ValueError("Abstract report view differs from verified native sources")
    text = _render(expected)
    # Historical review packets retain their exact default rendering.
    return text + _exclusion_explanation(expected) if explain_exclusions else text


def _exclusion_explanation(view):
    """Explain verified exclusions without new inference or admission."""
    rows = view["exclusions"]
    counts = Counter(row.get("stage", "UNSPECIFIED") for row in rows)
    pmids = {str(row.get("pmid") or row.get("record", {}).get("pmid")) for row in rows
             if row.get("pmid") or row.get("record", {}).get("pmid")}
    lines = ["", "## Exclusion reading guide", "",
             "Read-only explanation; no classification or scientific conclusion is added.", "",
             (f"n = {len(rows)} exclusion records involving n = {len(pmids)} unique PMIDs. "
              "One PMID may occur in several claims or search rounds; these are not independent cohorts."), ""]
    lines.extend(f"- {_scalar(stage)}: n = {count} records" for stage, count in sorted(counts.items()))
    lines.extend(["", "### What the quantity labels mean", "",
        ("QUANTITY_NOT_IN_ABSTRACT means the detector did not find its required cohort-number pattern. "
         "It does not establish that the abstract or full paper contains no numbers."), "",
        ("INCOMPLETE_IN_EVIDENCE_SPANS means the current numeric-presence rule was not satisfied. "
         "The source may lack a recognized result statistic, or the selected spans may omit recognized quantities."), "",
        ("A number elsewhere in an abstract may concern another endpoint, exposure or population. "
         "Adding that number cannot validate the requested comparison. P values alone do not give effect magnitude."), "",
        ("SUPPORTS, where present in source records, refers to the assessed proposition; "
         "it may support a limitation statement rather than a biomedical effect."), "",
        "### Source-by-source exclusion inventory", ""])
    for index, row in enumerate(rows, 1):
        record = row.get("record", {})
        pmid = row.get("pmid") or record.get("pmid") or "NOT_RECORDED"
        reason = row.get("reason") or record.get("final_decision") or "See exact source record"
        lines.append(f"{index}. PMID {_scalar(pmid)} — {_scalar(row.get('stage', 'UNSPECIFIED'))}: "
                     f"{_scalar(reason)}.")
        if row.get("claim_id"):
            lines.append(f"   Claim: {_scalar(row['claim_id'])}.")
        if record.get("review_rationale"):
            lines.append(f"   Recorded review explanation (not a new finding): {_scalar(record['review_rationale'])}")
        audit = row.get("quantity_audit")
        if audit and row.get("reason") == "QUANTITY_GATE_NOT_PASSED":
            lines.append(f"   Detector status: {_scalar(audit['status'])}. "
                         "Check the source and exact comparison before any new extraction; admission remains blocked.")
    lines.extend(["", ("Exact exclusion records and native outcome hashes above remain authoritative. "
                       "This guide does not authorize a retry, full-text access or a changed research boundary."), ""])
    return "\n".join(lines)


def _scalar(value):
    """Display untrusted source text only as escaped data, never Markdown/HTML."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True)
    return _escape_markdown_text(text)


def _render(view):
    lines = ["# Abstract evidence review" if view["classifications"] else "# No-report review", "",
             f"Status: {_scalar(view['status'])}", "",
             f"Task: {_scalar(view['task_id'])}; plan: {_scalar(view['plan_id'])}", "",
             "## Limits", "", *[f"- {_scalar(item)}" for item in view["limitations"]], "",
             "## Source classifications", "",
             (f"n = {view['classification_count']} question–claim–PMID records; "
              f"n = {view['unique_pmid_count']} unique PMIDs. These are not independent studies or patients."), ""]
    if not view["classifications"]:
        lines.extend(["No classification passed report admission; no scientific report is available.", ""])
    for row in view["classifications"]:
        if row.get("classification_mode") == "QUALITATIVE_SOURCE_CLASSIFICATION_V1":
            lines.extend(["", "**Qualitative classification only; no effect magnitude is admitted.**",
                          "Source quotations may contain numbers; they are not validated estimates in this report.", ""])
        lines.extend([f"### PMID {row['pmid']}", "", _scalar(row["statement"]), "",
                      f"Assessed proposition (not asserted): {_scalar(row['assessed_target_claim'])}", "",
                      f"Question: {_scalar(row['question_node_id'])}; claim: {_scalar(row['claim_id'])}", "",
                      "Evidence strength: NOT_ASSESSED", "", "Source evidence spans (quoted data):", ""])
        lines.extend(f"- {_scalar(span)}" for span in row["evidence_spans"])
        lines.extend(["", f"Quantity audit: {_scalar(row['quantity_audit'])}", "",
                      f"Source artifacts: {_scalar(row['source_artifacts'])}", "",
                      f"Source event: {_scalar(row['source_event_id'])}", "",
                      f"Direction workflow: {_scalar(row['source_direction_workflow_id'])}", "",
                      f"Direction screening: {_scalar(row['source_direction_screening_id'])}", "",
                      *[f"- {_scalar(item)}" for item in row["limitations"]], ""])
    lines.extend(["## Excluded records and reasons", "",
                  f"n = {view['exclusion_record_count']} exclusion records; this is not a unique-patient count.", ""])
    lines.extend(f"- {_scalar(row)}" for row in view["exclusions"])
    coverage = view["coverage"]
    lines.extend(["", "## Scope and unfulfilled requirements", "",
                  f"Execution accounting: {_scalar(coverage['status'])}", "",
                  "Original questions answered: 0. Literature execution does not establish question completion.", "",
                  f"Original question scope: {_scalar(coverage['original_question_scope'])}", "",
                  f"Original dependencies: {_scalar(coverage['original_dependency_obligations'])}", "",
                  f"Work-node execution coverage: {_scalar(coverage['work_nodes'])}", "",
                  "## Provenance", "", f"View: {_scalar(view['view_id'])}", "",
                  f"Ledger: {_scalar(view['ledger_artifact'])}", "",
                  f"Coverage hash: {_scalar(coverage['coverage_sha256'])}", "",
                  f"Native outcome sources: {_scalar(coverage['outcome_sources'])}", "",
                  "Researcher approval, report release and task completion have not been recorded.", ""])
    return "\n".join(lines)
