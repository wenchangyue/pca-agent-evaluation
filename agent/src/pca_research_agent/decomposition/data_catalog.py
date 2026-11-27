"""Read the existing dataset registry for planning, never data admission."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path

from pca_research_agent.decomposition.playbooks import locate_default_registry


def resources_for_intent(intent, registry_path=None):
    """Use resolved context only; unsupported explicit values produce a gap."""
    def one(field, aliases):
        values = getattr(intent.context, field).values
        if len(values) != 1:
            return None
        value = values[0].casefold()
        return aliases.get(value, value)
    species_or_model = one("species_model", {})
    species = species_or_model if species_or_model in {"human", "mouse", "rat"} else None
    result = find_resources(
        stage=one("disease_stage", {"localized": "primary"}),
        modality=one("data_modality", {"rna-seq": "bulk_rna", "bulk_rna_seq": "bulk_rna",
                                       "spatial_transcriptomics": "spatial", "scrna-seq": "single_cell"}),
        model=None if species else species_or_model,
        species=species,
        intended_use="survival_analysis" if "prognosis" in intent.question_types else None,
        registry_path=registry_path,
    )
    result["unapplied_multi_value_context"] = {
        field: list(getattr(intent.context, field).values)
        for field in ("disease_stage", "data_modality", "species_model")
        if len(getattr(intent.context, field).values) > 1
    }
    result["requires_context_split"] = bool(result["unapplied_multi_value_context"])
    return result


def find_resources(*, stage=None, modality=None, model=None, species=None, intended_use=None,
                   local_inventory=None,
                   registry_path=None, today=None):
    root = Path(registry_path) if registry_path else locate_default_registry().parent / "datasets"
    today = today or datetime.now(UTC).date()
    inventory = local_inventory or {}
    for value in (stage, modality, model, species, intended_use):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("Catalog filters must be nonempty strings or null")
    if not isinstance(inventory, dict):
        raise TypeError("local_inventory must map resource IDs to release/path objects")
    candidates, excluded = [], []
    seen = set()
    for path in sorted(root.glob("*.json")):
        raw = path.read_bytes()
        entry = json.loads(raw)
        catalog = entry.get("catalog")
        if catalog is None:  # Legacy/bibliographic entries are not silently upgraded.
            continue
        required = {"checked_on", "refresh_after_days", "release", "species", "model", "stages",
                    "modalities", "units", "endpoints", "license", "limitations",
                    "verification_url", "acquisition_route"}
        if not required <= catalog.keys() or not entry.get("resource_id"):
            raise ValueError(f"Incomplete catalog entry: {path.name}")
        if (not isinstance(catalog["refresh_after_days"], int)
                or isinstance(catalog["refresh_after_days"], bool)
                or catalog["refresh_after_days"] <= 0
                or not isinstance(catalog["stages"], list)
                or not isinstance(catalog["modalities"], list)
                or not catalog["modalities"]
                or any(not isinstance(v, str) or not v.strip()
                       for v in catalog["stages"] + catalog["modalities"])):
            raise ValueError(f"Invalid catalog types or refresh policy: {path.name}")
        if entry["resource_id"] in seen:
            raise ValueError("Duplicate resource_id in catalog")
        seen.add(entry["resource_id"])
        mismatches = []
        for label, request, available in (
            ("stage", stage, catalog["stages"]),
            ("modality", modality, catalog["modalities"]),
            ("model", model, [catalog["model"]]),
            ("species", species, [catalog["species"]]),
        ):
            if request and request.strip().casefold() not in available:
                mismatches.append(f"{label}={request} is not registered")
        if intended_use == "survival_analysis" and catalog["model"] != "patient":
            mismatches.append("Patient survival requires patient-level outcomes, not a model system")
        if mismatches:
            excluded.append({"resource_id": entry["resource_id"], "reasons": mismatches})
            continue
        age = (today - date.fromisoformat(catalog["checked_on"])).days
        local = inventory.get(entry["resource_id"], {})
        if not isinstance(local, dict) or (local.get("path") is not None and not isinstance(local["path"], str)):
            raise ValueError("Local resource must contain a string path and release")
        local_match = bool(local.get("release") == catalog["release"]
                           and local.get("path") and Path(local["path"]).is_file())
        candidates.append({
            "resource": entry, "entry_sha256": hashlib.sha256(raw).hexdigest(),
            "match_reasons": [f"{k}={v}" for k, v in
                              (("stage", stage), ("modality", modality), ("model", model),
                               ("species", species)) if v],
            "intended_use": intended_use or "UNSPECIFIED",
            "suitability_checks_remaining": ["License and access terms", "Patient/sample identity and overlap",
                                             "Selected file units, design and endpoint compatibility"],
            "refresh_required": age < 0 or age > catalog["refresh_after_days"],
            "local_status": "LOCAL_CANDIDATE_VERIFY_HASH_AND_FORMAT" if local_match else
                            "NO_MATCHING_LOCAL_RELEASE",
            "next_action": "VERIFY_LOCAL_MANIFEST" if local_match else "REVIEW_OFFICIAL_ROUTE",
            "passport_verified": False, "execution_authorized": False,
        })
    return {
        "status": "CANDIDATES_FOR_REVIEW" if candidates else "CATALOG_GAP",
        "candidates": candidates, "excluded": excluded,
        "instructions": "No runtime network or downloads. Prefer an explicitly supplied matching "
        "local release, but verify its hash, format and use-matched Passport before execution. "
        "Refresh only stale, changed or missing metadata using the recorded official route. "
        "Matching is metadata suitability, not independence, license clearance or admission.",
    }
