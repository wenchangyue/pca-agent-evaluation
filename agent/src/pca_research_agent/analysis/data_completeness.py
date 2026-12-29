"""Discovery counts: aggregate cBioPortal responses and already fetched GDC bytes."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import httpx

from pca_research_agent.analysis import gdc_biotab
from pca_research_agent.analysis.cbioportal import CBIOPORTAL_API_BASE
from pca_research_agent.analysis.public_fetch import _missing

UNKNOWN = "unknown (computed at first fetch)"
UNAVAILABLE = "unavailable"
COUNTS_URL = CBIOPORTAL_API_BASE + "/clinical-data-counts/fetch"


@cache
def _packaged():
    """Aggregate counts shipped with the package, so a first lookup needs no network; each keeps its retrieval time."""
    path = Path(__file__).resolve().parents[1] / "dataset_evidence/completeness.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _present(value):
    return not _missing(value) and str(value).strip().upper() not in {
        "UNKNOWN", "[UNKNOWN]", "[NOT EVALUATED]", "NOT AVAILABLE", "NOT APPLICABLE"}


def _summary(n, total, source, retrieved_at, **extra):
    return {"non_missing": n, "total": total, "unit": "patient",
            "source": source, "retrieved_at": retrieved_at, **extra}


def _aggregate(root, trusted, attribute):
    from pca_research_agent.analysis.public_admission import primary_samples
    study = trusted.assessment["study_id"]
    selection = (trusted.assessment.get("identity_and_reuse") or {}).get("sample_selection")
    admitted = primary_samples(trusted.samples, trusted.assessment) if selection else trusted.samples
    total = len({s["patientId"] for s in admitted})
    # Bound to the exact counting scope; whole-study caches never serve a pinned selection (R24-2).
    scope = (hashlib.sha256("\n".join(sorted(s["sampleId"] for s in admitted)).encode()).hexdigest()
             if selection else "whole_study")
    key = hashlib.sha256(json.dumps([study, attribute, "scope_v2", scope]).encode()).hexdigest()
    path = root / "data_completeness" / (key + ".json")
    try:
        cached = json.loads(path.read_text()) if path.is_file() else _packaged()[key]
        if (cached["study"] != study or cached["attribute"] != attribute
                or cached.get("scope") != scope
                or cached["evidence_sha256"] != list(trusted.evidence_sha256)):
            raise ValueError("Stale count context")
        counts, retrieved = cached["counts"], cached["retrieved_at"]
    except (OSError, ValueError, KeyError, TypeError):
        with httpx.Client(follow_redirects=False) as client:
            response = client.post(COUNTS_URL, json={
                "attributes": [{"attributeId": attribute}],
                # A pinned selection counts admitted samples only (R24-1: SU2C 414, not 429).
                "studyViewFilter": ({"sampleIdentifiers": [{"studyId": study, "sampleId": s["sampleId"]}
                                                           for s in admitted]} if selection
                                    else {"studyIds": [study]})}, timeout=15)
            response.raise_for_status()
            items = response.json()
        if not isinstance(items, list):
            raise TypeError("Invalid aggregate response")
        matches = [item for item in items if isinstance(item, dict) and item.get("attributeId") == attribute]
        if len(matches) != 1:
            raise ValueError("Missing aggregate attribute")
        counts, retrieved = matches[0]["counts"], datetime.now(UTC).isoformat()
    if (not isinstance(counts, list) or any(
            not isinstance(c, dict) or not isinstance(c.get("value"), str)
            or type(c.get("count")) is not int or c["count"] < 0 for c in counts)
            or len({c["value"] for c in counts}) != len(counts)
            or sum(c["count"] for c in counts) > total):
        raise ValueError("Invalid aggregate counts")
    counts = [{"value": c["value"], "count": c["count"]} for c in counts]
    # Persist only aggregate categories, never patient or sample records.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"study": study, "attribute": attribute, "scope": scope,
        "evidence_sha256": list(trusted.evidence_sha256), "counts": counts, "retrieved_at": retrieved}))
    present = [c for c in counts if _present(c["value"])]
    result = _summary(sum(c["count"] for c in present), total,
                      {"url": COUNTS_URL, "study": study, "attribute": attribute}, retrieved)
    if attribute.endswith("_STATUS"):
        result["event_count"] = (sum(c["count"] for c in present if c["value"].split(":")[0] == "1")
            if all(c["value"].split(":")[0] in {"0", "1"} for c in present) else UNAVAILABLE)
    return result


def _biotab(root, trusted):
    """Choose newest matching manifest whose saved source bytes still match trusted MD5s."""
    candidates = []
    for path in root.glob("*/public_fetch/*/fetch_manifest.json"):
        try:
            m = json.loads(path.read_text())
            if (m["assessment_id"] in {"UA-0002", "UA-0003"}
                    and m["files"]["patient"] == {
                        **trusted.assessment["files"]["patient"], "md5_verified": True}):
                stamp = datetime.fromisoformat(m["retrieved_at_utc"])
                if stamp.tzinfo is not None:
                    candidates.append((stamp, path, m))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    latest_fields = {}
    for _, path, m in sorted(candidates, key=lambda item: item[0], reverse=True):
        try:
            parsed = {}
            for role, pin in m["files"].items():
                if role not in {"patient", "follow_up"} or role not in trusted.assessment["files"]:
                    continue
                if pin.get("md5_verified") is not True or pin != {
                        **trusted.assessment["files"][role], "md5_verified": True}:
                    raise ValueError("Unverified file")
                source_path = path.parent / (role + ".txt")
                if not source_path.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Source outside runs root")
                raw = source_path.read_bytes()
                gdc_biotab.verify_bytes(raw, trusted.assessment["files"][role])
                parsed[role] = gdc_biotab.parse_biotab(raw)
            headers, patients = parsed["patient"]
            if len({p["bcr_patient_barcode"] for p in patients}) != len(patients):
                raise ValueError("Duplicate patient")
            total, timestamp = len(patients), m["retrieved_at_utc"]
            source = {"manifest": str(path), "verification": "trusted file size and MD5"}
            fields = {field: _summary(sum(_present(p[field]) for p in patients), total,
                       source, timestamp) for field in headers}
            if not latest_fields:
                latest_fields = fields
            endpoints = {}
            if "follow_up" in parsed:
                rows, _, counts = gdc_biotab.derive(patients, parsed["follow_up"][1])
                endpoints["BCR"] = _summary({"time": len(rows), "status": len(rows)}, total,
                    source, timestamp, event_count=counts["event"],
                    definition="Derived BCR endpoint, patient_and_follow_up; before linkage or exposure exclusions")
            if endpoints or trusted.assessment["assessment_id"] == "UA-0003":
                return latest_fields, endpoints
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return latest_fields, {}


def annotate(entries, trusted_by_entry, root):
    root = Path(root)
    cbio = {t.assessment["assessment_id"]: t for t in trusted_by_entry.values()
            if t.assessment.get("repository") == "cBioPortal"}
    aggregates = {}

    def aggregate(attribute, assessment_id):
        key = (assessment_id, attribute)
        if key not in aggregates:
            try:
                aggregates[key] = _aggregate(root, cbio[assessment_id], attribute) if assessment_id in cbio else UNAVAILABLE
            except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
                aggregates[key] = UNAVAILABLE
        return aggregates[key]

    for entry in entries:
        trusted = trusted_by_entry[entry["assessment_id"]]
        is_cbio = entry["dataset_id"].startswith("cbioportal:")
        if entry["dataset_id"].startswith("geo:"):
            # Counts the researcher recorded from the pinned series matrix (use assessment).
            counts = trusted.assessment["cohort_and_endpoint"].get("endpoint_counts", {})
            fields = {}
            admitted = len(trusted.assessment["identity_and_reuse"]["sample_selection"]["included_sample_ids"])
            endpoints = {name: _summary(c["n"], admitted, "Pinned GEO series matrix (use assessment)", None,
                                        event_count=c["events"]) for name, c in counts.items()}
        else:
            fields, endpoints = ({}, {}) if is_cbio else _biotab(root, trusted)
        for field in entry["exposure_sources"]:
            name = field.get("field")
            if not name:
                continue
            if field["kind"] == "clinical":
                field["completeness"] = aggregate(name, field["assessment_id"])
            elif field["kind"] == "sample_metadata":
                field["completeness"] = _summary(
                    sum(_present(s.get("sampleType")) for s in trusted.samples), len(trusted.samples),
                    "Pinned samples.json; one sample per patient", None)
            else:
                field["completeness"] = fields.get(field.get("source_field", name), UNKNOWN)
        for name, endpoint in entry["endpoints"].items():
            if not is_cbio:
                endpoint["completeness"] = endpoints.get(name, UNKNOWN)
                continue
            time, status = aggregate(endpoint["time"], entry["assessment_id"]), aggregate(endpoint["event"], entry["assessment_id"])
            endpoint["completeness"] = (_summary(
                {"time": time["non_missing"], "status": status["non_missing"]}, time["total"],
                {"time": time["source"], "status": status["source"]},
                {"time": time["retrieved_at"], "status": status["retrieved_at"]},
                event_count=status.get("event_count", UNAVAILABLE))
                if isinstance(time, dict) and isinstance(status, dict) else UNAVAILABLE)
    _preferences(entries)
    endpoint_candidates = {}
    for entry in entries:
        if entry["dataset_id"].startswith("cbioportal:"):
            for name, endpoint in entry["endpoints"].items():
                endpoint_candidates.setdefault(name, []).append((entry, endpoint))
    for name, candidates in endpoint_candidates.items():
        if len({entry["dataset_id"] for entry, _ in candidates}) < 2:
            continue
        parts = []
        for entry, endpoint in candidates:
            counts = endpoint["completeness"]
            coverage = (f'time {counts["non_missing"]["time"]}/{counts["total"]}, '
                        f'status {counts["non_missing"]["status"]}/{counts["total"]} patients'
                        if isinstance(counts, dict) else str(counts))
            parts.append(f'{entry["dataset_id"]}: {coverage}; time origin: {endpoint["time_origin"] or "unavailable"}')
        note = (f'Compare {name}: ' + '; '.join(parts) +
                '. These releases describe the same patients and must not be pooled. '
                'Prefer the release named in the question; otherwise choose by endpoint definition and completeness and state why.')
        for _, endpoint in candidates:
            endpoint["prefer"] = note


def _preferences(entries):
    concepts = {}
    for entry in entries:
        for field in entry["exposure_sources"]:
            if field.get("field") and not field.get("via_linkage"):
                concepts.setdefault(field["field"].casefold(), []).append((entry, field))
    for candidates in concepts.values():
        known = [(e, f) for e, f in candidates if isinstance(f["completeness"], dict)
                 and f["completeness"]["total"] > 0]
        if len(known) < 2:
            continue
        def rate(item):
            c = item[1]["completeness"]
            return c["non_missing"] / c["total"]
        best = max(known, key=rate)
        if not any(rate(other) < rate(best) for other in known):
            continue
        e, f = best
        counts = "; ".join(f'{a["assessment_id"]} {b["field"]}: '
            f'{b["completeness"]["non_missing"]}/{b["completeness"]["total"]} patients' for a, b in known)
        note = f'Prefer {e["dataset_id"]} ({e["assessment_id"]}) {f["field"]} for completeness. {counts}. Coverage only; definitions and admitted uses still apply.'
        for _, field in candidates:
            field["prefer"] = note
