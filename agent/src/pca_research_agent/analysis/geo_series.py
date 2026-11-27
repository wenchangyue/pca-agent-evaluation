"""GEO series-matrix adapter for researcher-assessed expression cohorts (D-269).

A GEO cohort is admitted only by a researcher-confirmed use assessment that pins the series
matrix and platform annotation by sha256, lists the included GSM samples (one tumour sample per
patient), and states how each endpoint is derived from the sample characteristics. Files are
downloaded at run time from NCBI, verified against those hashes, and never pooled across series.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx

GEO_PREFIX = "geo:"
SERIES = re.compile(r"GSE\d{1,7}")
MAX_BYTES = 400_000_000
MISSING = {"", "n/a", "na", "null", "unknown", "none"}
NCBI = ("https://ftp.ncbi.nlm.nih.gov/geo/",)


def is_geo(dataset_id) -> bool:
    return isinstance(dataset_id, str) and dataset_id.startswith(GEO_PREFIX) and bool(
        SERIES.fullmatch(dataset_id.removeprefix(GEO_PREFIX)))


def validate_assessment(assessment):
    """Fail closed unless every field the adapter relies on is present and well formed."""
    def need(condition, field):
        if not condition:
            raise ValueError(f"GEO_ASSESSMENT_INVALID: {field}")
    need(assessment.get("repository") == "GEO" and SERIES.fullmatch(str(assessment.get("study_id"))), "study_id")
    for key in ("series_matrix", "platform_annotation"):
        pin = assessment.get(key) or {}
        need(isinstance(pin.get("url"), str) and pin["url"].startswith(NCBI), key + ".url")
        need(re.fullmatch(r"[0-9a-f]{64}", str(pin.get("sha256"))), key + ".sha256")
    annotation = assessment["platform_annotation"]
    need(annotation.get("format") in {"annot", "soft_family"} and isinstance(annotation.get("symbol_column"), str),
         "platform_annotation.format/symbol_column")
    expression = assessment.get("expression") or {}
    need(expression.get("probe_rule") == "highest_mean_unique_probe" and isinstance(expression.get("scale"), str),
         "expression")
    selection = (assessment.get("identity_and_reuse") or {}).get("sample_selection") or {}
    ids = selection.get("included_sample_ids")
    need(isinstance(ids, list) and ids and all(re.fullmatch(r"GSM\d+", str(i)) for i in ids)
         and len(set(ids)) == len(ids), "sample_selection.included_sample_ids")
    endpoints = (assessment.get("cohort_and_endpoint") or {}).get("endpoints") or {}
    rules = assessment.get("endpoint_derivation") or {}
    for name, columns in endpoints.items():
        need(columns == [name + "_MONTHS", name + "_STATUS"], f"endpoints.{name}")
        rule = rules.get(name) or {}
        need(isinstance(rule.get("event_field"), str) and set(rule.get("event_values") or {}) == {"1", "0"},
             f"endpoint_derivation.{name}.event")
        need(isinstance(rule.get("time_field"), str) or (
            isinstance(rule.get("time_if_event"), str) and isinstance(rule.get("time_if_censored"), str)),
            f"endpoint_derivation.{name}.time")


def _download(url, sha256, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / sha256
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return path.read_bytes()
    chunks, size = [], 0
    with httpx.Client(follow_redirects=False, timeout=120) as client, client.stream("GET", url) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > MAX_BYTES:
                raise ValueError("GEO_FILE_TOO_LARGE")
            chunks.append(chunk)
    raw = b"".join(chunks)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("GEO_FILE_HASH_MISMATCH: the NCBI file differs from the assessed version")
    path.write_bytes(raw)
    return raw


def _rows(raw):
    for line in gzip.decompress(raw).decode("utf-8", "replace").splitlines():
        row = next(csv.reader([line], delimiter="\t"), [])
        if row:
            yield row


def parse_matrix(raw, probes=None):
    """Return (sample ids, {gsm: {characteristic: value}}, {probe: {gsm: float}})."""
    ids, characteristics, values, in_table, header = [], {}, {}, False, None
    for row in _rows(raw):
        tag = row[0]
        if tag == "!Sample_geo_accession":
            ids = row[1:]
            characteristics = {gsm: {} for gsm in ids}
        elif tag == "!Sample_characteristics_ch1":
            for gsm, cell in zip(ids, row[1:]):
                if ":" in cell:
                    key, value = cell.split(":", 1)
                    characteristics[gsm][key.strip().lower()] = value.strip()
        elif tag == "!series_matrix_table_begin":
            in_table = True
        elif tag == "!series_matrix_table_end":
            break
        elif in_table and header is None:
            header = row
            if header[1:] != ids:
                raise ValueError("GEO_MATRIX_COLUMNS_DIFFER_FROM_SAMPLES")
        elif in_table and (probes is None or row[0] in probes):
            values[row[0]] = {gsm: _float(v) for gsm, v in zip(ids, row[1:])}
    return ids, characteristics, values


def _float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def gene_probes(raw, annotation, gene):
    """Probes mapped to exactly one symbol equal to gene, after the assessment's probe filter."""
    rows, header, inside = [], None, annotation["format"] == "annot"
    for row in _rows(raw):
        if annotation["format"] == "soft_family":
            if row[0] == "!platform_table_begin":
                inside = True
                continue
            if row[0] == "!platform_table_end":
                break
        if not inside or row[0].startswith(("#", "!", "^")):
            continue
        if header is None:
            header = row
            continue
        rows.append(dict(zip(header, row)))
    if header is None or annotation["symbol_column"] not in header:
        raise ValueError("GEO_ANNOTATION_COLUMN_MISSING")
    keep = annotation.get("probe_filter")
    found = []
    for r in rows:
        symbols = [s.strip() for s in re.split(r"///|//", r.get(annotation["symbol_column"], "")) if s.strip()]
        if symbols != [gene]:
            continue
        if keep and not r.get(keep["column"], "").startswith(keep["prefix"]):
            continue
        found.append(r["ID"])
    return found


def _endpoint(chars, rule):
    raw_event = chars.get(rule["event_field"], "")
    event = next((code for code, accepted in rule["event_values"].items() if raw_event in accepted), None)
    if event is None:
        return None, "Endpoint status missing or not in the assessed values"
    field = rule.get("time_field") or (rule["time_if_event"] if event == "1" else rule["time_if_censored"])
    time = _float(chars.get(field)) if chars.get(field, "").strip().lower() not in MISSING else None
    if time is None:
        return None, "Endpoint time missing"
    if time <= 0:
        return None, "Time <= 0"
    return (time, int(event)), None


def fetch_tables(trusted, method, p, cache=None):
    assessment = trusted.assessment
    validate_assessment(assessment)
    if method != "survival_cox":
        raise ValueError("PUBLIC_USE_NOT_COVERED: GEO cohorts are admitted for survival_cox only")
    source = p.get("exposure_source")
    if not (isinstance(source, dict) and source.get("kind") == "expression"):
        raise ValueError("PUBLIC_USE_NOT_COVERED: GEO survival requires exposure_source kind 'expression'")
    gene, endpoint = source["gene"], p["endpoint"]
    rule = assessment["endpoint_derivation"][endpoint]
    cache = cache or Path.home() / ".cache" / "pca_research_agent" / "geo"
    annotation_raw = _download(assessment["platform_annotation"]["url"],
                               assessment["platform_annotation"]["sha256"], cache)
    probes = gene_probes(annotation_raw, assessment["platform_annotation"], gene)
    if not probes:
        raise ValueError(f"GENE_NOT_ON_PLATFORM: {gene} has no uniquely mapped probe on this array")
    matrix_raw = _download(assessment["series_matrix"]["url"], assessment["series_matrix"]["sha256"], cache)
    ids, chars, values = parse_matrix(matrix_raw, set(probes))
    included = assessment["identity_and_reuse"]["sample_selection"]["included_sample_ids"]
    if set(included) - set(ids):
        raise ValueError("SAMPLE_SELECTION_DIFFERS_FROM_PINNED_COHORT")
    # Pre-specified, outcome-blind probe choice: highest mean over the admitted samples.
    means = {}
    for probe in probes:
        observed = [values.get(probe, {}).get(g) for g in included]
        observed = [v for v in observed if v is not None]
        if observed:
            means[probe] = sum(observed) / len(observed)
    if not means:
        raise ValueError(f"GENE_NOT_MEASURED: no values for {gene} probes in the admitted samples")
    probe = max(sorted(means), key=means.get)
    dropped, rows = {}, []
    for gsm in included:
        outcome, reason = _endpoint(chars[gsm], rule)
        value = values[probe].get(gsm)
        if outcome is None or value is None:
            reason = reason or "Expression value missing"
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        rows.append({"patient_id": gsm, p["time"]: outcome[0], p["event"]: outcome[1], "_raw": value})
    if len(rows) < 2:
        raise ValueError("NO_COMPLETE_PUBLIC_RECIPE_ROWS")
    raw_values = [r.pop("_raw") for r in rows]
    mean = sum(raw_values) / len(raw_values)
    sd = math.sqrt(sum((v - mean) ** 2 for v in raw_values) / (len(raw_values) - 1))
    if sd == 0:
        raise ValueError("EXPRESSION_HAS_NO_VARIANCE")
    for row, value in zip(rows, raw_values):
        row[p["exposure"]] = round((value - mean) / sd, 6)
    columns = ["patient_id", p["time"], p["event"], p["exposure"]]
    manifest = {
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "calls": [{"url": assessment["series_matrix"]["url"], "method": "GET",
                   "sha256": assessment["series_matrix"]["sha256"]},
                  {"url": assessment["platform_annotation"]["url"], "method": "GET",
                   "sha256": assessment["platform_annotation"]["sha256"]}],
        # GSM ids are specimens: patient flow starts at the admitted patients; specimen selection
        # (e.g. GSE70768 matched benign and CRPC samples) is reported separately (R25-2).
        "source_patient_count": len(included), "primary_patient_count": len(included),
        "specimens_outside_selection": len(ids) - len(included),
        "source_sample_count": len(ids),
        "sample_selection_controls": list(assessment["identity_and_reuse"].get("controls") or []),
        "sample_exclusion_reason": "Outside the assessment's pinned sample selection",
        "row_counts": {"table": len(rows)},
        "dropped_counts": {"not_assayed": 0, "missing_required_values": 0, **dropped},
        "expression_exposure": {
            "gene": gene, "probe": probe, "candidate_probes": len(probes),
            "probe_rule": "highest mean over admitted samples (outcome-blind)",
            "scale": assessment["expression"]["scale"],
            "standardisation": "z-score over analysed patients; hazard ratio is per 1 SD",
            "raw_mean": round(mean, 6), "raw_sd": round(sd, 6)},
        "endpoint_derivation": rule,
    }
    return {"table": (columns, rows)}, manifest


def verify_tables(trusted, method, parameters, tables):
    """Rebuild the table from the hash-verified NCBI files and require an exact match (R25-1):
    the download hash alone does not protect a table that was rewritten after the fetch."""
    expected, _ = fetch_tables(trusted, method, parameters)
    columns, rows = expected["table"]
    submitted = tables.get("table")
    if (submitted is None or list(submitted[0]) != columns
            or [{c: str(r[c]) for c in columns} for r in rows]
            != [{c: str(r[c]) for c in columns} for r in submitted[1]]):
        raise ValueError("GEO_TABLE_DIFFERS_FROM_PINNED_SOURCE")
