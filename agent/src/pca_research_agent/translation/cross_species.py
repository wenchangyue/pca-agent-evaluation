"""Deterministic, reference-only cross-species claim ceiling.

The evaluator accepts structured assessment facts. It does not derive those
facts, resolve orthology, judge raw experiments, authorize Runtime execution,
or write scientific claims.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema


class CrossSpeciesTranslationError(ValueError):
    """Raised when an assessment or policy violates the closed M0 contract."""


_EXPECTED_DECISIONS = {
    "ACCEPT_FOR_MODEL_SPECIFIC_USE",
    "ACCEPT_FOR_CROSS_MODEL_TRIANGULATION",
    "REVIEW_REQUIRED",
    "REJECT_FOR_THIS_USE",
}
_EXPECTED_CLAIM_CEILINGS = {
    "MODEL_SPECIFIC_MECHANISM_ONLY",
    "CROSS_MODEL_CONCORDANCE_ONLY",
    "TRANSLATIONAL_HYPOTHESIS_ONLY",
}
_EXPECTED_INTENDED_USES = {
    "MODEL_SPECIFIC_MECHANISM",
    "CROSS_MODEL_TRIANGULATION",
    "TRANSLATIONAL_HYPOTHESIS",
}
_EXPECTED_CLAIM_CEILING_STRENGTH = {
    "TRANSLATIONAL_HYPOTHESIS_ONLY": 1,
    "MODEL_SPECIFIC_MECHANISM_ONLY": 2,
    "CROSS_MODEL_CONCORDANCE_ONLY": 3,
}


def evaluate_cross_species_translation(
    assessment: Mapping[str, Any],
    *,
    schema_path: Path | None = None,
    policy_path: Path | None = None,
) -> dict[str, Any]:
    """Return a fail-closed policy result without granting production authority."""

    schema = _read_json(
        schema_path or _default_path("schemas", "cross_species_translation_assessment.schema.json")
    )
    policy = _read_json(
        policy_path or _default_path("registry", "translation", "cross_species_translation_v1.json")
    )
    try:
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(assessment))
    except (SchemaError, ValidationError) as error:
        raise CrossSpeciesTranslationError(
            f"Cross-species assessment violates its closed schema: {error.message}"
        ) from error

    _validate_assessment_consistency(dict(assessment))
    _validate_reference_policy(policy)

    disposition, claim_ceiling, evidence_claim_ceiling, reason_codes = _decide(dict(assessment))
    claim_ceiling_strength = None
    if claim_ceiling is not None:
        claim_ceiling_strength = policy["claim_ceiling_strength"][claim_ceiling]
        evidence_strength = policy["claim_ceiling_strength"][evidence_claim_ceiling]
        if claim_ceiling_strength > evidence_strength:
            raise CrossSpeciesTranslationError(
                "intended_use cannot raise a claim above the evidence claim ceiling"
            )
    return {
        "schema_version": "1.0.0",
        "policy_id": policy["policy_id"],
        "policy_version": policy["version"],
        "assessment_id": assessment["assessment_id"],
        "disposition": disposition,
        "claim_ceiling": claim_ceiling,
        "evidence_claim_ceiling": evidence_claim_ceiling,
        "claim_ceiling_strength": claim_ceiling_strength,
        "clinical_claim_allowed": False,
        "production_authorized": False,
        "requires_reviewed_artifact_binding": True,
        "reason_codes": sorted(reason_codes),
    }


def _decide(
    assessment: dict[str, Any],
) -> tuple[str, str | None, str | None, set[str]]:
    reasons: set[str] = set()

    rejection_checks = (
        (assessment["resource_identity_status"] == "FAIL", "RESOURCE_IDENTITY_FAILED"),
        (assessment["provenance_status"] == "FAIL", "PROVENANCE_FAILED"),
        (assessment["model_fidelity_status"] == "INCOMPATIBLE", "MODEL_FIDELITY_INCOMPATIBLE"),
        (assessment["biological_replicate_status"] == "INVALID", "BIOLOGICAL_REPLICATION_INVALID"),
        (assessment["endpoint_context_status"] == "INCOMPATIBLE", "ENDPOINT_CONTEXT_INCOMPATIBLE"),
        (
            assessment["analysis_separation_status"] == "POOLED_ACROSS_MODELS",
            "MODELS_POOLED_AS_ONE_COHORT",
        ),
        (assessment["dataset_passport_status"] == "REJECTED", "DATASET_PASSPORT_REJECTED"),
    )
    reasons.update(code for failed, code in rejection_checks if failed)
    if reasons:
        return "REJECT_FOR_THIS_USE", None, None, reasons

    review_checks = (
        (assessment["resource_identity_status"] == "UNRESOLVED", "RESOURCE_IDENTITY_UNRESOLVED"),
        (assessment["provenance_status"] == "UNRESOLVED", "PROVENANCE_UNRESOLVED"),
        (assessment["model_fidelity_status"] == "UNRESOLVED", "MODEL_FIDELITY_UNRESOLVED"),
        (
            assessment["biological_replicate_status"] == "UNRESOLVED",
            "BIOLOGICAL_REPLICATION_UNRESOLVED",
        ),
        (
            assessment["analysis_separation_status"] == "UNRESOLVED",
            "ANALYSIS_SEPARATION_UNRESOLVED",
        ),
        (
            assessment["contradiction_status"] in {"UNRESOLVED", "SUPPRESSED_OR_UNASSESSED"},
            "CONTRADICTION_UNRESOLVED_OR_SUPPRESSED",
        ),
        (
            assessment["contradiction_status"] == "RESOLVED"
            and not assessment["contradiction_resolution_sha256"],
            "CONTRADICTION_RESOLUTION_PROVENANCE_REQUIRED",
        ),
    )
    reasons.update(code for failed, code in review_checks if failed)

    access_classes = {record["access_class"] for record in assessment["resource_access_records"]}
    if access_classes & {"PUBLIC", "UNKNOWN"}:
        if assessment["dataset_passport_status"] != "VERIFIED":
            reasons.add("PURPOSE_MATCHED_DATASET_PASSPORT_MISSING")
        elif assessment["dataset_passport_intended_use"] != assessment["intended_use"]:
            reasons.add("DATASET_PASSPORT_INTENDED_USE_MISMATCH")
    if "CONTROLLED" in access_classes:
        reasons.add("CONTROLLED_DATA_REQUIRES_SEPARATE_ADMISSION")

    intended_use = assessment["intended_use"]
    cross_model_reasons = _cross_model_reason_codes(assessment)
    if intended_use != "MODEL_SPECIFIC_MECHANISM":
        reasons.update(cross_model_reasons)

    if reasons:
        return "REVIEW_REQUIRED", None, None, reasons

    evidence_claim_ceiling = (
        "CROSS_MODEL_CONCORDANCE_ONLY"
        if not cross_model_reasons
        else "MODEL_SPECIFIC_MECHANISM_ONLY"
    )

    if intended_use == "MODEL_SPECIFIC_MECHANISM":
        return (
            "ACCEPT_FOR_MODEL_SPECIFIC_USE",
            "MODEL_SPECIFIC_MECHANISM_ONLY",
            evidence_claim_ceiling,
            {"MODEL_SPECIFIC_REQUIREMENTS_SATISFIED"},
        )
    if intended_use == "CROSS_MODEL_TRIANGULATION":
        return (
            "ACCEPT_FOR_CROSS_MODEL_TRIANGULATION",
            "CROSS_MODEL_CONCORDANCE_ONLY",
            evidence_claim_ceiling,
            {"CROSS_MODEL_REQUIREMENTS_SATISFIED"},
        )
    return (
        "ACCEPT_FOR_CROSS_MODEL_TRIANGULATION",
        "TRANSLATIONAL_HYPOTHESIS_ONLY",
        evidence_claim_ceiling,
        {"TRANSLATIONAL_HYPOTHESIS_REQUIREMENTS_SATISFIED"},
    )


def _cross_model_reason_codes(assessment: Mapping[str, Any]) -> set[str]:
    checks = (
        (
            assessment["evidence_scope"] != "HUMAN_AND_MODEL",
            "HUMAN_AND_MODEL_EVIDENCE_REQUIRED",
        ),
        (assessment["orthology_status"] != "ONE_TO_ONE", "ONE_TO_ONE_ORTHOLOGY_REQUIRED"),
        (not assessment["orthology_provenance_sha256"], "ORTHOLOGY_PROVENANCE_REQUIRED"),
        (
            assessment["endpoint_context_status"] != "COMPATIBLE",
            "ENDPOINT_CONTEXT_NOT_COMPARABLE",
        ),
        (assessment["direction_status"] != "CONCORDANT", "DIRECTION_NOT_CONCORDANT"),
    )
    return {code for failed, code in checks if failed}


def _validate_reference_policy(policy: Mapping[str, Any]) -> None:
    required = {
        "policy_id",
        "version",
        "status",
        "production_reachable",
        "registered_capability",
        "clinical_claim_allowed",
        "decisions",
        "claim_ceilings",
        "claim_ceiling_strength",
        "intended_uses",
    }
    missing = required - set(policy)
    if missing:
        raise CrossSpeciesTranslationError(
            f"Cross-species policy is missing required fields: {sorted(missing)}"
        )
    if (
        policy["status"] != "REFERENCE_ONLY"
        or policy["production_reachable"] is not False
        or policy["registered_capability"] is not False
        or policy["clinical_claim_allowed"] is not False
    ):
        raise CrossSpeciesTranslationError(
            "M0 cross-species policy must remain reference-only and non-clinical"
        )
    closed_sets = (
        ("decisions", _EXPECTED_DECISIONS),
        ("claim_ceilings", _EXPECTED_CLAIM_CEILINGS),
        ("intended_uses", _EXPECTED_INTENDED_USES),
    )
    for field, expected in closed_sets:
        values = policy[field]
        if not isinstance(values, list) or len(values) != len(set(values)):
            raise CrossSpeciesTranslationError(
                f"Cross-species policy {field} must be a unique list"
            )
        if set(values) != expected:
            raise CrossSpeciesTranslationError(
                f"Cross-species policy {field} does not match the closed M0 contract"
            )
    if policy["claim_ceiling_strength"] != _EXPECTED_CLAIM_CEILING_STRENGTH:
        raise CrossSpeciesTranslationError(
            "Cross-species policy claim_ceiling_strength does not match the closed M0 contract"
        )


def _validate_assessment_consistency(assessment: Mapping[str, Any]) -> None:
    resource_ids = list(assessment["resource_ids"])
    access_ids = [record["resource_id"] for record in assessment["resource_access_records"]]
    if len(access_ids) != len(set(access_ids)) or set(access_ids) != set(resource_ids):
        raise CrossSpeciesTranslationError(
            "resource_access_records must classify every resource_id exactly once"
        )

    passport_fields = (
        assessment["dataset_passport_artifact_id"],
        assessment["dataset_passport_sha256"],
        assessment["dataset_passport_intended_use"],
    )
    if assessment["dataset_passport_status"] == "VERIFIED":
        if any(value is None for value in passport_fields):
            raise CrossSpeciesTranslationError(
                "VERIFIED DatasetPassport requires artifact id, SHA-256, and intended use"
            )
    elif any(value is not None for value in passport_fields):
        raise CrossSpeciesTranslationError(
            "Non-VERIFIED DatasetPassport status cannot carry verification binding fields"
        )

    if (
        assessment["contradiction_status"] != "RESOLVED"
        and assessment["contradiction_resolution_sha256"] is not None
    ):
        raise CrossSpeciesTranslationError(
            "contradiction resolution provenance is only valid for RESOLVED status"
        )


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CrossSpeciesTranslationError(f"Cannot read {path}: {error}") from error
    if not isinstance(payload, dict):
        raise CrossSpeciesTranslationError(f"Expected a JSON object in {path}")
    return payload


def _default_path(*parts: str) -> Path:
    module_path = Path(__file__).resolve()
    for parent in (Path.cwd(), *module_path.parents):
        candidate = parent.joinpath(*parts)
        if candidate.is_file():
            return candidate
    candidate = resource_root().joinpath(*parts)
    if candidate.is_file():
        return candidate
    raise CrossSpeciesTranslationError(f"Cannot locate project resource: {'/'.join(parts)}")
