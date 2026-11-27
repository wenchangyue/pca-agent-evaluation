"""Versioned admission of source classifications, never affirmed target truth.

The v0.1 gene evidence-landscape axis permits a descriptive account of verified
abstract direction. Other axes are not silently assigned a guessed ordering.
Legacy certainty-based SOURCE_EVIDENCE admission remains unchanged.
"""

import hashlib
import json
from copy import deepcopy
from datetime import datetime

from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.evidence.claim_direction_models import _quantity_audit_from_dict
from pca_research_agent.reporting.abstract_admission_policy import QUALITATIVE_POLICY
from pca_research_agent.reporting.abstract_direction_candidate import (
    prepare_abstract_direction_candidate,
)

TYPE = "ABSTRACT_DIRECTION_ASSESSMENT"
LEVEL = "DESCRIPTIVE_SOURCE_CLASSIFICATION"
CEILING = "EVIDENCE_WEIGHTED_ASSOCIATION"


def classification_statement(pmid, direction, *, qualitative=False):
    # No model-authored biomedical proposition is inserted as an assertion.
    if qualitative:
        return (f"The abstract for PMID {pmid} received the qualitative direction label {direction}. "
                "This source classification does not establish the assessed proposition, effect magnitude, "
                "causality, mechanism or evidence strength.")
    return (f"The abstract for PMID {pmid} was classified as {direction} for the assessed proposition. "
            "This classification does not establish that proposition or its evidence strength.")


def _record_id(entry):
    content = {k: v for k, v in entry.items() if k != "record_id"}
    return "claim_record_" + hashlib.sha256(encoded(content)).hexdigest()[:16]


def validate_abstract_entry(entry):
    """Closed representation/ceiling checks; source admission is reconstructed separately."""
    if entry["schema_version"] not in {"1.1.0", "1.2.0"}:
        raise ValueError("Unsupported abstract classification version")
    qualitative = entry["schema_version"] == "1.2.0"
    if qualitative and (entry.get("classification_mode") != QUALITATIVE_POLICY
                        or entry.get("magnitude_claim_authorized") is not False):
        raise ValueError("Qualitative classification cannot authorize magnitude")
    if not qualitative and any(k in entry for k in ("classification_mode", "magnitude_claim_authorized")):
        raise ValueError("Historical classification cannot acquire qualitative permissions")
    if (entry["claim_record_type"] != TYPE or entry["axis_claim_ceiling"] != CEILING
            or entry["claim_level"] != LEVEL or entry["target_claim_asserted"] is not False
            or entry["evidence_strength"] != "NOT_ASSESSED"
            or entry["report_eligibility"] != "CONTROLLED_ABSTRACT_CLASSIFICATION_ONLY"
            or entry["statement"] != classification_statement(entry["pmid"], entry["abstract_direction"], qualitative=qualitative)
            or entry["record_id"] != _record_id(entry)):
        raise ValueError("Abstract entry exceeds its closed source-classification contract")
    audit = _quantity_audit_from_dict(entry["quantity_audit"])
    if not qualitative and (audit.status.value != "COMPLETE_IN_EVIDENCE_SPANS" or not audit.can_state_magnitude):
        raise ValueError("Abstract entry requires complete native quantity evidence")
    if len(entry["source_artifacts"]) != 1 or entry["source_artifacts"][0]["artifact_type"] != "task_literature_outcome":
        raise ValueError("Abstract entry requires its exact native outcome source")


def prepare_abstract_ledger_admission(*, runs_root, task_id, plan_id):
    """Rebuild every proposed entry from journal-verified original sources."""
    candidate = prepare_abstract_direction_candidate(runs_root=runs_root, task_id=task_id, plan_id=plan_id)
    eligible, exclusions = [], deepcopy(candidate["exclusions"])
    for row in candidate["candidates"]:
        if row["axis_claim_ceiling"] != CEILING:
            exclusions.append({"stage": "CLAIM_CEILING", "question_node_id": row["question_node_id"],
                               "claim_id": row["claim_id"], "pmid": row["pmid"],
                               "reason": "NO_MATCHING_ABSTRACT_CLASSIFICATION_CONTRACT",
                               "axis_claim_ceiling": row["axis_claim_ceiling"]})
        else:
            eligible.append(row)
    admitted_at = max((r["source_reviewed_at_utc"] for r in eligible),
                      key=datetime.fromisoformat, default=None)
    entries = []
    for row in eligible:
        qualitative = row.get("classification_mode") == QUALITATIVE_POLICY
        entry = {
            "schema_version": "1.2.0" if qualitative else "1.1.0", "record_id": "", "revision": 1, "status": "ACTIVE",
            "task_id": task_id, "plan_id": plan_id, "question_node_id": row["question_node_id"],
            "claim_id": row["claim_id"], "pmid": row["pmid"], "claim_record_type": TYPE,
            "statement": classification_statement(row["pmid"], row["abstract_direction"], qualitative=qualitative),
            "assessed_target_claim": row["assessed_target_claim"], "abstract_direction": row["abstract_direction"],
            "axis_claim_ceiling": CEILING, "claim_level": LEVEL, "target_claim_asserted": False,
            "evidence_strength": "NOT_ASSESSED", "evidence_spans": row["evidence_spans"],
            "quantity_audit": row["quantity_audit"], "limitations": row["limitations"],
            "source_artifacts": [row["source_outcome"]], "source_event_id": row["source_event_id"],
            "source_direction_workflow_id": row["source_direction_workflow_id"],
            "source_direction_screening_id": row["source_direction_screening_id"],
            "admitted_at_utc": admitted_at, "admission_actor": "RUNTIME_CONFIRMED_TASK_BOUNDARY",
            "report_eligibility": "CONTROLLED_ABSTRACT_CLASSIFICATION_ONLY",
            "association_only": True, "causal_conclusion_authorized": False,
            "clinical_utility_authorized": False, "clinical_recommendation_authorized": False,
        }
        if qualitative:
            entry.update(classification_mode=QUALITATIVE_POLICY, magnitude_claim_authorized=False)
        entry = json.loads(encoded(entry))
        entry["record_id"] = _record_id(entry)
        validate_abstract_entry(entry)
        entries.append(entry)
    return {"schema_version": "1.0.0", "task_id": task_id, "plan_id": plan_id,
            "status": "ABSTRACT_ENTRIES_ELIGIBLE" if entries else "NO_REPORT",
            "entries": entries, "exclusions": exclusions, "coverage": candidate["coverage"],
            "report_authorized": False, "task_completion_authorized": False}


def admit_abstract_direction_claims(*, runs_root, task_id, plan_id):
    """Append the whole eligible set atomically; never create a certainty grade."""
    from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore

    prepared = prepare_abstract_ledger_admission(runs_root=runs_root, task_id=task_id, plan_id=plan_id)
    if not prepared["entries"]:
        return {**prepared, "ledger_snapshot": None, "ledger_artifact": None}
    ledger = ClaimLedgerStore(runs_root)
    with ledger.locked_chain(task_id=task_id):
        latest = ledger.latest(task_id=task_id)
        snapshot, ref = ledger.append_many(
            task_id=task_id, entries=prepared["entries"],
            expected_latest_reference=None if latest is None else latest[1],
        )
    return {**prepared, "ledger_snapshot": snapshot, "ledger_artifact": ref}


def verify_abstract_ledger_source(*, runs_root, task_id, plan_id, reference):
    """Consumers must rederive entries, not trust an ACTIVE label or a local hash."""
    from pca_research_agent.evidence.claim_ledger import ClaimLedgerStore

    expected = prepare_abstract_ledger_admission(runs_root=runs_root, task_id=task_id, plan_id=plan_id)
    snapshot = ClaimLedgerStore(runs_root).load_reference(reference)
    entries = [r for r in snapshot["entries"] if r["claim_record_type"] == TYPE and r["plan_id"] == plan_id]
    if not expected["entries"] or encoded(entries) != encoded(expected["entries"]):
        raise ValueError("Ledger classifications differ from complete native source admission")
    return expected


def verify_abstract_entries_against_sources(*, runs_root, task_id, entries):
    """Store-level admission/read validation: a typed local record is not authority."""
    rows = [e for e in entries if e["claim_record_type"] == TYPE]
    for plan_id in sorted({e["plan_id"] for e in rows}):
        prepared = prepare_abstract_ledger_admission(runs_root=runs_root, task_id=task_id, plan_id=plan_id)
        expected = {e["record_id"]: e for e in prepared["entries"]}
        for entry in (e for e in rows if e["plan_id"] == plan_id):
            if entry["record_id"] not in expected or encoded(entry) != encoded(expected[entry["record_id"]]):
                raise ValueError("Abstract ledger entry differs from verified native source content")
