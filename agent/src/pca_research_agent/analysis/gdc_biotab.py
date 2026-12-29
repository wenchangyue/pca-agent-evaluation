"""Bounded patient-level Biotab BCR and recorded-race inputs."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

import httpx

BARCODE = re.compile(r"^TCGA-..-....$")
MISSING = {"", "[Not Available]", "[Not Applicable]", "[Unknown]", "[Not Evaluated]", "[Discrepancy]"}
EXCLUSIONS = ("BCR without date", "No follow-up time", "BCR status unknown", "Time <= 0",
              "Conflicting BCR records", "Not in linked cohort", "missing_required_values")
INDICATORS = ("biochemical_recurrence_indicator", "biochemical_recurrence")


def validate_assessment(assessment, evidence):
    if (assessment["assessment_id"] not in {"UA-0002", "UA-0003"}
            or assessment["cohort_and_endpoint"]["decision"] != "ACCEPT_WITH_CONTROLS"):
        raise ValueError("INVALID_GDC_ASSESSMENT")
    if (assessment["assessment_id"] == "UA-0003"
            and (assessment.get("extends") != "UA-0002"
                 or not group_controls(assessment, {"mode": "gene_by_group", "group_column": "race"}))):
        raise ValueError("INVALID_GDC_GROUP_CONTROLS")
    endpoint = assessment["cohort_and_endpoint"]["endpoints"]["BCR"]
    if not all(endpoint.get(key) for key in ("time_origin", "event_fields", "censor_field", "derivation")):
        raise ValueError("INCOMPLETE_BCR_CONTROLS")
    margin = assessment["cohort_and_endpoint"]["exposures"]["surgical_margin"]
    if margin["field"] != "residual_tumor" or not margin["values"]:
        raise ValueError("INVALID_MARGIN_CONTROLS")
    for role in ("patient", "follow_up", "biospecimen_sample"):
        pin = assessment["files"][role]
        UUID(pin["file_id"])
        if (not pin["file_name"] or not re.fullmatch(r"[0-9a-f]{32}", pin["md5sum"])
                or type(pin["file_size"]) is not int or pin["file_size"] <= 0
                or f"gdc_file_{pin['file_id']}.json" not in evidence):
            raise ValueError("INVALID_GDC_FILE_PIN")


def group_controls(assessment, p):
    groups = assessment.get("cohort_and_endpoint", {}).get("group_fields", {})
    race = groups.get("race", {})
    return (assessment.get("assessment_id") == "UA-0003"
            and p.get("mode") == "gene_by_group" and p.get("group_column") == "race"
            and race.get("field") == "race" and bool(race.get("control")))


def fetch_race_tables(trusted, p):
    from pca_research_agent.analysis.cbioportal import CBIOPORTAL_API_BASE, CbioPortalAdapter
    from pca_research_agent.analysis.public_admission import primary_samples
    from pca_research_agent.analysis.public_fetch import _genomic_rows, _missing

    assessment = trusted.assessment
    if not group_controls(assessment, p):
        raise ValueError("GDC_GROUP_NOT_COVERED")
    linked = linked_assessment(assessment, "genomic_association")
    samples = {s["sampleId"]: s for s in linked.samples}
    linked_patients = {s["patientId"] for s in primary_samples(linked.samples, linked.assessment)}
    pin = assessment["files"]["patient"]
    url = "https://api.gdc.cancer.gov/data/" + pin["file_id"]
    calls = []
    with httpx.Client(follow_redirects=False) as client:
        response = client.get(url, timeout=60)
        response.raise_for_status()
        raw = response.content
        verify_bytes(raw, pin)
        headers, patients = parse_biotab(raw)
        if "race" not in headers:
            raise ValueError("MISSING_BIOTAB_GROUP_COLUMN")
        by_patient = {r["bcr_patient_barcode"]: r for r in patients}
        if len(by_patient) != len(patients):
            raise ValueError("DUPLICATE_BIOTAB_PATIENT")
        source = {"kind": p.get("kind", "mutation"), "gene": p["gene"],
                  "variant_classes": p.get("variant_classes", "non_silent"),
                  "cna_states": p.get("cna_states", [])}
        genomic, metadata, column = _genomic_rows(
            CbioPortalAdapter(), client, calls, samples, source, {}, carrier=True, assessment=linked.assessment)
    eligible = by_patient.keys() & genomic.keys()
    dropped = {"Not in linked cohort": len(by_patient.keys() - linked_patients),
               "not_assayed": len((by_patient.keys() & linked_patients) - genomic.keys()),
               "missing_group": 0, "excluded_group": 0}
    columns = ["patient_id", column]
    if source["kind"] in {"cna", "alteration"}:
        columns.append(p["gene"] + "_CNA")
    columns.append("race")
    output = []
    for patient in sorted(eligible):
        race = by_patient[patient]["race"]
        if _missing(race):
            dropped["missing_group"] += 1
        elif "groups" in p and race not in p["groups"]:
            dropped["excluded_group"] += 1
        else:
            # Preserve raw labels; the recipe applies group_map just as for UA-0001.
            output.append({c: race if c == "race" else genomic[patient][c] for c in columns})
    if not output:
        raise ValueError("NO_COMPLETE_PUBLIC_RECIPE_ROWS")
    key = "analyzed_mutated_n" if source["kind"] == "mutation" else "analyzed_altered_n"
    metadata[key] = sum(row[column] for row in output)
    manifest = {"retrieved_at_utc": datetime.now(UTC).isoformat(),
                "calls": [{"url": url, "method": "GET"}, *[
                    {"url": CBIOPORTAL_API_BASE + c.endpoint, "method": c.method,
                     "request_parameters": dict(c.request_parameters),
                     "retrieved_at_utc": c.retrieved_at_utc} for c in calls]],
                "files": {"patient": {**pin, "md5_verified": True}},
                "source_patient_count": len(patients), "row_counts": {"table": len(output)},
                "dropped_counts": dropped, "assessment_ids": ["UA-0003", "UA-0001"],
                "group_definition": assessment["cohort_and_endpoint"]["group_fields"]["race"],
                "linkage": {"linked_n": len(eligible), "unmatched_n": len(by_patient) - len(eligible),
                            "assessment_id": "UA-0001", "evidence_sha256": list(linked.evidence_sha256)},
                "verified_patient_barcodes": sorted(by_patient), "_source_bytes": {"patient.txt": raw},
                source["kind"] + "_frequency": metadata}
    return {"table": (columns, output)}, manifest


def verify_bytes(raw, pin):
    # Must precede decoding, TSV parsing, and endpoint derivation.
    if len(raw) != pin["file_size"] or hashlib.md5(raw).hexdigest() != pin["md5sum"]:
        raise ValueError("GDC_FILE_SIZE_OR_MD5_MISMATCH")


def parse_biotab(raw):
    records = list(csv.reader(io.StringIO(raw.decode("utf-8-sig")), delimiter="\t", strict=True))
    if (len(records) < 4 or not all(records[0]) or len(set(records[0])) != len(records[0])
            or any(len(row) != len(records[0]) for row in records[1:])
            or "bcr_patient_barcode" not in records[0]):
        raise ValueError("INVALID_BIOTAB_LAYOUT")
    barcode = records[0].index("bcr_patient_barcode")
    # Header, then two metadata label rows. Third row AFTER the header must be data.
    if (any(BARCODE.fullmatch(row[barcode]) for row in records[1:3])
            or any(not BARCODE.fullmatch(row[barcode]) for row in records[3:])):
        raise ValueError("INVALID_BIOTAB_METADATA_ROWS")
    return records[0], [dict(zip(records[0], ["" if v in MISSING else v for v in row], strict=True))
                        for row in records[3:]]


def _day(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _status(row):
    values = {row.get(field, "").strip().upper() for field in INDICATORS} - {""}
    event_type = row.get("new_tumor_event_type", "").strip()
    if event_type.casefold() == "biochemical evidence of disease":
        values.add("YES")
    if not values:
        return "UNKNOWN"
    if not values <= {"YES", "NO"} or len(values) != 1:
        return "CONFLICT"
    return values.pop()


def derive(patient_rows, follow_rows, bcr_event_source="patient_and_follow_up"):
    if bcr_event_source not in {"patient_and_follow_up", "patient_table_only"}:
        raise ValueError("INVALID_BCR_EVENT_SOURCE")
    if bcr_event_source == "patient_table_only":
        follow_rows = []
    patients = {r["bcr_patient_barcode"]: r for r in patient_rows}
    if len(patients) != len(patient_rows):
        raise ValueError("DUPLICATE_BIOTAB_PATIENT")
    histories = defaultdict(list)
    for row in follow_rows:
        patient = row["bcr_patient_barcode"]
        if patient not in patients:
            raise ValueError("FOLLOW_UP_PATIENT_NOT_IN_PATIENT_TABLE")
        histories[patient].append(row)
    dropped = dict.fromkeys(EXCLUSIONS, 0)
    counts = dict.fromkeys(("patient_yes_with_day", "follow_up_yes_with_day", "earliest_yes_wins",
                            "event_after_last_contact", "event", "censored"), 0)
    result = {}
    for patient, record in patients.items():
        rows = [record, *histories[patient]]
        states = [_status(row) for row in rows]
        events = [(i, _day(row.get("days_to_biochemical_recurrence_first")))
                  for i, row in enumerate(rows) if states[i] == "YES"]
        valid = [(i, day) for i, day in events if day is not None]
        contacts = [d for row in rows if (d := _day(row.get("last_contact_days_to"))) is not None]
        # Censor only at contacts from rows that assessed BCR as NO; rows silent on BCR
        # (common in follow-up tables) neither exclude the patient nor extend follow-up.
        no_contacts = [d for i, row in enumerate(rows) if states[i] == "NO"
                       and (d := _day(row.get("last_contact_days_to"))) is not None]
        reason = None
        if "CONFLICT" in states:
            reason = "Conflicting BCR records"
        elif valid:
            day = min(d for _, d in valid)
            status = 1
            counts["patient_yes_with_day"] += int(any(i == 0 for i, _ in valid))
            counts["follow_up_yes_with_day"] += int(any(i > 0 for i, _ in valid))
            counts["earliest_yes_wins"] += int(any(s == "NO" for s in states) or len(valid) > 1)
            counts["event_after_last_contact"] += int(bool(contacts) and day > max(contacts))
        elif events:
            reason = "BCR without date"
        elif all(s == "UNKNOWN" for s in states):
            reason = "BCR status unknown"
        elif not no_contacts:
            reason = "No follow-up time"
        else:
            day, status = max(no_contacts), 0
        if reason is None and day <= 0:
            reason = "Time <= 0"
        if reason:
            dropped[reason] += 1
        else:
            result[patient] = {"patient_id": patient, "BCR_MONTHS": day / 30.4375, "BCR_STATUS": status}
            counts["event" if status else "censored"] += 1
    counts.update(source_patients=len(patients), endpoint_eligible=len(result))
    return result, dropped, counts


def _columns(method, p):
    return (list(dict.fromkeys(["BCR_MONTHS", "BCR_STATUS", p["exposure"], *p["covariates"]]))
            if method == "survival_cox" else list(p["filters"]))


def column_sources(headers, method, p):
    result = {}
    if "SURGICAL_MARGIN" in _columns(method, p) and "residual_tumor" not in headers:
        raise ValueError("MISSING_BIOTAB_MARGIN_COLUMN")
    mutation = p.get("exposure_source")
    for column in _columns(method, p):
        if column in {"BCR_MONTHS", "BCR_STATUS", "patient_id"}:
            result[column] = "derived"
        elif isinstance(mutation, dict) and column == p.get("exposure"):
            result[column] = "UA-0001"
        elif ("residual_tumor" if column == "SURGICAL_MARGIN" else column) in headers:
            result[column] = "patient"
        else:
            result[column] = "UA-0001"
    return result


def linked_assessment(assessment, method):
    from pca_research_agent.analysis.public_admission import DATASET_ID, trusted_assessment
    linkage = assessment.get("linkage", {})
    if "UA-0001" not in linkage.get("allowed_with", []) or not linkage.get("key"):
        raise ValueError("GDC_LINKAGE_NOT_ALLOWED")
    trusted = trusted_assessment(DATASET_ID, method)
    if trusted.assessment["assessment_id"] != "UA-0001":
        raise ValueError("TRUSTED_UA_0001_REQUIRED")
    return trusted


def fetch_tables(trusted, method, p):
    if method == "genomic_association":
        return fetch_race_tables(trusted, p)
    from pca_research_agent.analysis.cbioportal import CBIOPORTAL_API_BASE, CbioPortalAdapter
    from pca_research_agent.analysis.public_admission import primary_samples
    from pca_research_agent.analysis.public_fetch import _clinical, _genomic_rows, _missing

    assessment = trusted.assessment
    raw_files, files, calls = {}, {}, []
    with httpx.Client(follow_redirects=False) as client:
        for role in ("patient", "follow_up"):
            pin = assessment["files"][role]
            url = "https://api.gdc.cancer.gov/data/" + pin["file_id"]
            response = client.get(url, timeout=60)
            response.raise_for_status()
            raw = response.content
            verify_bytes(raw, pin)
            raw_files[role + ".txt"] = raw
            files[role] = {**pin, "md5_verified": True}
            calls.append({"url": url, "method": "GET"})
        headers, patients = parse_biotab(raw_files["patient.txt"])
        follow_headers, follow = parse_biotab(raw_files["follow_up.txt"])
        if (not {"biochemical_recurrence_indicator", "days_to_biochemical_recurrence_first",
                 "last_contact_days_to"} <= set(headers)
                or not {"days_to_biochemical_recurrence_first", "last_contact_days_to"} <= set(follow_headers)
                or not (set(INDICATORS) | {"new_tumor_event_type"}) & set(follow_headers)):
            raise ValueError("MISSING_BIOTAB_ENDPOINT_COLUMNS")
        rows, dropped, counts = derive(patients, follow, p.get("bcr_event_source", "patient_and_follow_up"))
        origins = column_sources(headers, method, p)
        external = [c for c, source in origins.items() if source == "UA-0001"]
        linked = None
        linkage = {"linked_n": 0, "unmatched_n": 0, "columns": external}
        mutation_metadata = None
        if external:
            linked = linked_assessment(assessment, method)
            samples = {s["sampleId"]: s for s in linked.samples}
            by_patient = {s["patientId"]: s for s in primary_samples(linked.samples, linked.assessment)}
            adapter, cbio_calls = CbioPortalAdapter(), []
            eligible = set(by_patient)
            source = p.get("exposure_source")
            mutation_col = p["exposure"] if isinstance(source, dict) and p["exposure"] in external else None
            if mutation_col:
                mutations, mutation_metadata, source_column = _genomic_rows(
                    adapter, client, cbio_calls, samples, source, {}, assessment=linked.assessment,
                )
                dropped["not_assayed"] = len(rows.keys() & eligible - mutations.keys())
                eligible &= mutations.keys()
            selected = rows.keys() & eligible
            linkage.update(linked_n=len(selected), unmatched_n=len(rows) - len(selected),
                           assessment_id="UA-0001", evidence_sha256=list(linked.evidence_sha256))
            dropped["Not in linked cohort"] = linkage["unmatched_n"] - dropped.get("not_assayed", 0)
            rows = {patient: row for patient, row in rows.items() if patient in selected}
            fields = {"sample_id": "sampleId", "sample_type": "sampleType", "study_id": "studyId"}
            clinical_columns = [c for c in external if c not in fields and c != mutation_col]
            clinical = _clinical(adapter, client, cbio_calls, selected, clinical_columns, assessment=linked.assessment) if clinical_columns else {}
            for patient, row in rows.items():
                for column in external:
                    row[column] = (mutations[patient][source_column] if column == mutation_col
                                   else by_patient[patient].get(fields[column]) if column in fields
                                   else clinical[patient].get(column))
            calls.extend({"url": CBIOPORTAL_API_BASE + c.endpoint, "method": c.method,
                          "request_parameters": dict(c.request_parameters),
                          "retrieved_at_utc": c.retrieved_at_utc} for c in cbio_calls)
        by_patient = {r["bcr_patient_barcode"]: r for r in patients}
        columns = list(origins)
        output = []
        for patient, row in sorted(rows.items()):
            for column, source in origins.items():
                if source == "patient":
                    field = "residual_tumor" if column == "SURGICAL_MARGIN" else column
                    row[column] = by_patient[patient][field]
            if "SURGICAL_MARGIN" in columns and row.get("SURGICAL_MARGIN") not in {"R0", "R1", "R2", "RX", "", None}:
                raise ValueError("UNSUPPORTED_SURGICAL_MARGIN")
            for column in columns:
                dropped["missing:" + column] = dropped.get("missing:" + column, 0) + int(_missing(row.get(column)))
            if any(_missing(row.get(c)) for c in columns):
                dropped["missing_required_values"] += 1
                continue
            output.append({"patient_id": patient, **{c: row[c] for c in columns}})
    if not output:
        raise ValueError("NO_COMPLETE_PUBLIC_RECIPE_ROWS")
    role = "table" if method == "survival_cox" else "metadata"
    manifest = {"retrieved_at_utc": datetime.now(UTC).isoformat(), "calls": calls, "files": files,
                "source_patient_count": len(patients),
                "bcr_event_source": p.get("bcr_event_source", "patient_and_follow_up"),
                "row_counts": {role: len(output)}, "dropped_counts": dropped, "derivation_counts": counts,
                "linkage": linkage, "column_sources": origins,
                "assessment_ids": ["UA-0002", "UA-0001"] if linked else ["UA-0002"],
                "bcr_definition": assessment["cohort_and_endpoint"]["endpoints"]["BCR"],
                "verified_patient_barcodes": sorted(by_patient), "_source_bytes": raw_files}
    if mutation_metadata:
        kind = p["exposure_source"]["kind"]
        if kind == "cna":
            mutation_metadata["analyzed_counts_per_state"] = {
                state: sum(row[p["exposure"]] == state for row in output)
                for state in ["-2", "-1", "0", "1", "2"]}
        else:
            key = "analyzed_mutated_n" if kind == "mutation" else "analyzed_altered_n"
            mutation_metadata[key] = sum(row[p["exposure"]] for row in output)
        manifest[kind + "_exposure"] = mutation_metadata
    return {role: (["patient_id", *[c for c in columns if c != "patient_id"]], output)}, manifest


def verify_fetch(root, binding, trusted, tables):
    """Recheck source bytes and the barcode sidecar, never trust a claimed md5 flag."""
    from pca_research_agent.analysis.admission_checks import _read_private
    items = binding["inputs"]
    directories = {Path(i["relative_path"]).parent for i in items.values()}
    if len(directories) != 1:
        raise ValueError("GDC_FETCH_CONTEXT_REQUIRED")
    directory = directories.pop()
    def read(name):
        return _read_private(root, (directory / name).as_posix(), binding["task_id"])
    manifest = json.loads(read("fetch_manifest.json"))
    grouped = binding["intended_use"] == "genomic_association"
    if grouped and not group_controls(trusted.assessment, binding["parameters"]):
        raise ValueError("GDC_GROUP_NOT_COVERED")
    if (manifest["assessment_id"] != trusted.assessment["assessment_id"]
            or (not grouped and manifest["bcr_definition"] != trusted.assessment["cohort_and_endpoint"]["endpoints"]["BCR"])
            or manifest["evidence_sha256"] != list(trusted.evidence_sha256)):
        raise ValueError("GDC_ASSESSMENT_BINDING_MISMATCH")
    for role, item in items.items():
        if (item["release_id"] != trusted.assessment["assessment_id"]
                or manifest["inputs"][role]["artifact"]["sha256"] != item["sha256"]
                or manifest["parameters"] != binding["parameters"]
                or manifest["method"] != binding["intended_use"]):
            raise ValueError("GDC_FETCH_BINDING_MISMATCH")
    parsed = {}
    for role in (("patient",) if grouped else ("patient", "follow_up")):
        raw = read(role + ".txt")
        verify_bytes(raw, trusted.assessment["files"][role])
        parsed[role] = parse_biotab(raw)
    headers, patient_rows = parsed["patient"]
    patients = {r["bcr_patient_barcode"] for r in patient_rows}
    recorded = json.loads(read("verified_patient_barcodes.json"))
    if recorded != sorted(patients):
        raise ValueError("GDC_PATIENT_LIST_MISMATCH")
    if grouped:
        p = binding["parameters"]
        linked = linked_assessment(trusted.assessment, "genomic_association")
        if (manifest["assessment_ids"] != ["UA-0003", "UA-0001"]
                or manifest["linkage"].get("evidence_sha256") != list(linked.evidence_sha256)
                or manifest["group_definition"] != trusted.assessment["cohort_and_endpoint"]["group_fields"]["race"]):
            raise ValueError("GDC_LINKED_ASSESSMENT_BINDING_MISMATCH")
        by_patient = {r["bcr_patient_barcode"]: r for r in patient_rows}
        if len(by_patient) != len(patient_rows) or "race" not in headers:
            raise ValueError("INVALID_BIOTAB_GROUP_TABLE")
        linked_patients = {s["patientId"] for s in linked.samples}
        expected = {"patient_id", "race", p["gene"]}
        if p.get("kind") in {"cna", "alteration"}:
            expected = {"patient_id", "race", p["gene"] + "_CNA", p["gene"] + "_ALTERED"}
        for columns, rows in tables.values():
            if set(columns) != expected:
                raise ValueError("GDC_UNBOUND_COLUMNS")
            for row in rows:
                patient = row["patient_id"]
                if patient not in patients or patient not in linked_patients:
                    raise ValueError("PATIENT_NOT_IN_VERIFIED_BIOTAB")
                race = by_patient[patient]["race"]
                if (not race or row["race"] != race
                        or ("groups" in p and race not in p["groups"])):
                    raise ValueError("BIOTAB_VALUE_MISMATCH")
        return patients, linked.evidence_sha256
    origins = column_sources(headers, binding["intended_use"], binding["parameters"])
    source = binding["parameters"].get("bcr_event_source", "patient_and_follow_up")
    if manifest.get("bcr_event_source", "patient_and_follow_up") != source:
        raise ValueError("GDC_BCR_EVENT_SOURCE_MISMATCH")
    derived, _, _ = derive(patient_rows, parsed["follow_up"][1], source)
    by_patient = {r["bcr_patient_barcode"]: r for r in patient_rows}
    linked = linked_assessment(trusted.assessment, binding["intended_use"]) if "UA-0001" in origins.values() else None
    if linked and manifest["linkage"].get("evidence_sha256") != list(linked.evidence_sha256):
        raise ValueError("GDC_LINKED_ASSESSMENT_BINDING_MISMATCH")
    linked_patients = {s["patientId"] for s in linked.samples} if linked else set()
    for columns, rows in tables.values():
        if set(columns) != {"patient_id", *origins}:
            raise ValueError("GDC_UNBOUND_COLUMNS")
        for row in rows:
            patient = row["patient_id"]
            if patient not in patients or patient not in derived:
                raise ValueError("PATIENT_NOT_IN_VERIFIED_BIOTAB")
            if linked and patient not in linked_patients:
                raise ValueError("PATIENT_NOT_IN_PINNED_SAMPLES")
            for column, source in origins.items():
                if source == "derived" and column != "patient_id":
                    if float(row[column]) != derived[patient][column]:
                        raise ValueError("BCR_DERIVATION_MISMATCH")
                elif source == "patient":
                    field = "residual_tumor" if column == "SURGICAL_MARGIN" else column
                    if row[column] != by_patient[patient][field]:
                        raise ValueError("BIOTAB_VALUE_MISMATCH")
    return patients, linked.evidence_sha256 if linked else ()
