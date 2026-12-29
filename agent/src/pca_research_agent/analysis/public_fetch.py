"""Bounded public recipe slices; trust and native scope are checked before HTTP."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx

from pca_research_agent.analysis.admission_checks import recipe_unit
from pca_research_agent.analysis.cbioportal import (
    CBIOPORTAL_API_BASE,
    CbioPortalAdapter,
    CbioPortalTransportError,
    _object_tuple,
    _required_positive_int,
    _validate_gene_symbol,
    _validate_identifier,
)
from pca_research_agent.analysis.dataset_passport import (
    _focused_compilation_for_plan,
    ready_recipe_node,
    verify_plan_source_binding,
)
from pca_research_agent.analysis.input_preparation import verify_task_recipe_source
from pca_research_agent.analysis.public_admission import (
    GDC_STUDY_ID,
    PUBLIC_SOURCE,
    endpoint_controls,
    endpoint_hint,
    primary_samples,
    trusted_assessment,
    validate_release_selection,
)
from pca_research_agent.decomposition.execution_constraints import (
    DATA_ANALYSIS_PROHIBITED,
    canonical_execution_constraints,
)
from pca_research_agent.decomposition.store import (
    DECOMPOSITION_BUNDLE_ID_PATTERN,
    TaskDecompositionBundleStore,
)
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    write_private,
)



def _gene_identity(adapter, client, gene, calls):
    """Resolve the exact symbol. An alias is reported with its official symbol, never
    substituted: the researcher-approved gene stays as approved (v10 Q19, CSN5 -> COPS5)."""
    try:
        identity = adapter._get(client, f"/genes/{gene}", {}, "gene_" + gene, calls)
    except CbioPortalTransportError as error:
        if "HTTP 404" not in str(error):
            raise
        try:
            matches = adapter._get(client, "/genes", {"alias": gene}, "gene_alias_" + gene, calls)
        except CbioPortalTransportError:
            matches = []
        official = sorted({m["hugoGeneSymbol"] for m in matches if isinstance(m, dict)
                           and isinstance(m.get("hugoGeneSymbol"), str)} if isinstance(matches, list) else set())
        if official:
            raise ValueError(f"GENE_SYMBOL_NOT_OFFICIAL: {gene} is an alias of {', '.join(official)}; "
                             "resubmit with the official HGNC symbol after confirming it is the intended gene") from error
        raise ValueError(f"GENE_SYMBOL_NOT_FOUND: {gene}; use the official HGNC symbol") from error
    if not isinstance(identity, dict) or identity.get("hugoGeneSymbol") != gene:
        raise ValueError("GENE_IDENTITY_MISMATCH")
    return identity

def _source_bundle(root, plan):
    store = TaskDecompositionBundleStore(root)
    matches = []
    for path in (root / plan.task_id / "decomposition").iterdir():
        if not DECOMPOSITION_BUNDLE_ID_PATTERN.fullmatch(path.name):
            continue
        bundle = store.load(task_id=plan.task_id, decomposition_bundle_id=path.name)
        if (bundle.question_graph["graph_id"] == plan.graph_id
                and bundle.scientific_review["review_id"] == plan.review_id):
            matches.append(bundle)
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError("AMBIGUOUS_NATIVE_SOURCE")
    compilation = _focused_compilation_for_plan(root, plan.task_id, plan.plan_id)
    return store.load(task_id=plan.task_id,
                      decomposition_bundle_id=compilation.manifest.source_decomposition_bundle_id)


def _precheck(root, task_id, plan_id, work_node_id, dataset_id, method, parameters):
    validate_release_selection(dataset_id, method, parameters)
    trusted = trusted_assessment(dataset_id, method)
    store = ResearchPlanStore(root)
    with store.lineage_lock(task_id=task_id):
        plan, node = ready_recipe_node(store, task_id, plan_id, work_node_id, method)
        if node.capability_id != f"pca.recipe.{method}":
            raise ValueError("work_node_id must identify a node whose capability_id equals pca.recipe.<method> in the selected plan")
        bundle = _source_bundle(root, plan)
        verify_plan_source_binding(
            root=root, plan=plan, decomposition_bundle_id=bundle.decomposition_bundle_id,
            question_graph=bundle.question_graph, scientific_review=bundle.scientific_review,
            question_node_ids=(node.question_node_id,),
        )
        recipe, _, _ = verify_task_recipe_source(
            runs_root=root, task_id=task_id, decomposition_bundle_id=bundle.decomposition_bundle_id,
            expected_graph_id=bundle.question_graph["graph_id"], question_node_id=node.question_node_id,
            method=method, parameters=parameters,
        )
        if DATA_ANALYSIS_PROHIBITED in canonical_execution_constraints(bundle.question_graph["intent"]["constraints"]):
            raise ValueError("Researcher prohibits analysis; assessment cannot override this")
        p = recipe["parameters"]
        if recipe_unit(method, p) != "PATIENT":
            raise ValueError("PUBLIC_USE_REQUIRES_PATIENT_UNIT")
        if not endpoint_controls(trusted.assessment, method, p):
            raise ValueError("ENDPOINT_CONTROLS_NOT_VERIFIED: " + endpoint_hint(p.get("endpoint")))
        if method == "survival_cox":
            if [p["time"], p["event"]] != [p["endpoint"] + "_MONTHS", p["endpoint"] + "_STATUS"]:
                raise ValueError("UNSUPPORTED_PUBLIC_ENDPOINT_COLUMNS: parameters.time must equal <endpoint>_MONTHS and parameters.event must equal <endpoint>_STATUS")
            for column in [p["time"], p["event"], p["exposure"], *p["covariates"]]:
                _validate_identifier(column)
            if "patient_id" in [p["time"], p["event"], p["exposure"], *p["covariates"]]:
                raise ValueError("PATIENT_ID_IS_NOT_A_CLINICAL_ATTRIBUTE")
        elif method == "genomic_association":
            if p.get("mode") in {"gene_by_group", "gene_frequency"}:
                _validate_gene_symbol(p["gene"])
                if p.get("mode") == "gene_by_group":
                    _validate_identifier(p["group_column"])
            else:
                for key in ("feature_a", "feature_b"):
                    if key + "_source" in p:
                        _validate_identifier(p[key])
                        _validate_gene_symbol(p[key + "_source"]["gene"])
                    else:
                        _validate_gene_symbol(p[key])
        else:
            for column in p["filters"]:
                _validate_identifier(column)
    return trusted, bundle, node, p


def _clinical(adapter, client, calls, patients, columns, *, assessment):
    study = assessment["study_id"]
    rows = _object_tuple(adapter._post(
        client, f"/studies/{study}/clinical-data/fetch?clinicalDataType=PATIENT&projection=DETAILED",
        {"ids": sorted(patients), "attributeIds": columns}, "patient_clinical_data", calls,
    ), "patient_clinical_data")
    values = {patient: {} for patient in patients}
    for row in rows:
        patient, attribute = row.get("patientId"), row.get("clinicalAttributeId")
        if (row.get("studyId") != study or patient not in values or attribute not in columns
                or attribute in values[patient] or not isinstance(row.get("value"), str)):
            raise ValueError("UNEXPECTED_OR_DUPLICATE_CLINICAL_RECORD")
        values[patient][attribute] = row["value"]
    return values


def _missing(value):
    return value is None or str(value).strip().upper() in {"", "NA", "N/A", "NAN", "NULL", "[NOT AVAILABLE]", "[NOT APPLICABLE]"}


NON_SILENT_EXCLUDED = ("Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA")


def _assay_ids(assessment, kind):
    study = assessment["study_id"]
    suffix = "gistic" if kind == "cna" else "mutations"
    profile = (assessment["molecular_profiles"].get(kind) if "molecular_profiles" in assessment
               else study + "_" + suffix)
    default_list = study + ("_cna" if kind == "cna" else "_sequenced")
    lists = assessment.get("sample_lists")
    if lists is None:
        sample_list = default_list
    elif isinstance(lists, dict):
        # Upstream assessments list sample-list IDs with their aggregate counts.
        sample_list = lists.get(kind) if isinstance(lists.get(kind), str) else default_list if default_list in lists else None
    elif isinstance(lists, list):
        sample_list = default_list if default_list in lists else None
    else:
        sample_list = None
    if not isinstance(profile, str) or not isinstance(sample_list, str):
        raise ValueError("ASSESSMENT_ASSAY_IDS_REQUIRED")  # noqa: TRY004 - admission refusal vocabulary
    _validate_identifier(profile)
    _validate_identifier(sample_list)
    return profile, sample_list


def _mutation_rows(adapter, client, calls, samples, genes, dropped, variant_classes=None, *, assessment, frequency=False):
    study = assessment["study_id"]
    metadata = []
    profiles = _object_tuple(adapter._get(
        client, f"/studies/{study}/molecular-profiles", {}, "profiles", calls,
    ), "profiles")
    profile_id, sample_list = _assay_ids(assessment, "mutation")
    profiles = [v for v in profiles if v.get("molecularAlterationType") == "MUTATION_EXTENDED"
                and v.get("molecularProfileId") == profile_id]
    if len(profiles) != 1 or profiles[0].get("studyId") != study:
        raise ValueError("ONE_STUDY_MUTATION_PROFILE_REQUIRED")
    profile = profiles[0]["molecularProfileId"]
    _validate_identifier(profile)
    sequenced = adapter._get(client, f"/sample-lists/{sample_list}/sample-ids", {}, "sequenced", calls)
    if (not isinstance(sequenced, list) or any(not isinstance(s, str) for s in sequenced)
            or len(set(sequenced)) != len(sequenced) or not set(sequenced) <= samples.keys()):
        raise ValueError("SEQUENCED_SAMPLES_DIFFER_FROM_PINNED_COHORT")
    sequenced = set(sequenced)
    primary = {s["sampleId"] for s in primary_samples(list(samples.values()), assessment)}
    entrez_ids = {gene: _required_positive_int(_gene_identity(adapter, client, gene, calls), "entrezGeneId")
                  for gene in genes}
    covered, coverage = _panel_coverage(adapter, client, calls, profile, sample_list, sequenced & primary,
                                        set(entrez_ids.values()))
    dropped["not_assayed"] = len(primary - covered)
    rows = {samples[s]["patientId"]: {"patient_id": samples[s]["patientId"]} for s in covered}
    for gene in genes:
        entrez = entrez_ids[gene]
        mutations = _object_tuple(adapter._get(
            client, f"/molecular-profiles/{profile}/mutations",
            {"sampleListId": sample_list, "entrezGeneId": entrez,
             "projection": "DETAILED", "pageSize": 10000}, "mutations_" + gene, calls,
        ), "mutations")
        if len(mutations) >= 10000:
            raise ValueError("MUTATION_SLICE_MAY_BE_TRUNCATED")
        for row in rows.values():
            row[gene] = 0
            if frequency:
                row[gene + "_CLASSES"] = ""
        for mutation in mutations:
            sample = mutation.get("sampleId")
            if (sample not in sequenced or mutation.get("molecularProfileId") != profile
                    or mutation.get("entrezGeneId") != entrez
                    or mutation.get("patientId") != samples[sample]["patientId"]):
                raise ValueError("MUTATION_IDENTITY_MISMATCH")
            if sample not in covered:
                continue
            if variant_classes is not None:
                kind = mutation.get("mutationType")
                if not isinstance(kind, str) or not kind.strip():
                    raise ValueError("MUTATION_TYPE_REQUIRED")
                if variant_classes == "non_silent":
                    if kind in NON_SILENT_EXCLUDED:
                        continue
                elif kind not in variant_classes:
                    continue
            rows[samples[sample]["patientId"]][gene] = 1
            if frequency:
                row = rows[samples[sample]["patientId"]]
                classes = set(filter(None, row[gene + "_CLASSES"].split(";")))
                classes.add(mutation["mutationType"])
                row[gene + "_CLASSES"] = ";".join(sorted(classes))
        metadata.append({
            "gene": gene, "entrez_id": entrez, "profile_id": profile,
            "sample_list_id": sample_list,
            "variant_classes": variant_classes,
            "variant_classes_used": {"exclude": list(NON_SILENT_EXCLUDED)}
            if variant_classes == "non_silent" else {"include": variant_classes},
            "mutated_n": sum(row[gene] for row in rows.values()),
            "coverage": coverage,
        })
    return rows, metadata


def _panel_coverage(adapter, client, calls, profile, sample_list, candidates, entrez_ids):
    """Samples whose sequencing covered every requested gene.

    Whole-exome studies record no gene panel for any sample. In a study that uses targeted
    panels (prad_mskcc: two Sequenom panels, 135 genes) a gene off a sample's panel, or a sample
    with no recorded panel, is not assayed for that gene: never wild-type by default.
    """
    records = _object_tuple(adapter._post(
        client, f"/molecular-profiles/{profile}/gene-panel-data/fetch", {"sampleListId": sample_list},
        "gene_panels", calls,
    ), "gene_panels")
    panel_of = {r.get("sampleId"): r.get("genePanelId") for r in records if r.get("profiled") is True}
    recorded = candidates & panel_of.keys()
    if not recorded:
        # No coverage record cannot establish that the gene was sequenced (R24-2).
        raise ValueError("MUTATION_COVERAGE_UNKNOWN: cBioPortal returned no sequencing-coverage record for the "
                         "admitted samples; mutation status cannot be treated as wild-type")
    if not any(panel_of.values()):
        # cBioPortal records profiled samples without a panel for whole-exome/genome studies.
        return recorded, {"assay": "whole exome or genome (profiled, no gene panel recorded)",
                          "covered_n": len(recorded), "no_coverage_record_n": len(candidates - recorded)}
    genes_of = {}
    for panel in sorted({v for v in panel_of.values() if v}):
        _validate_identifier(panel)
        record = adapter._get(client, f"/gene-panels/{panel}", {}, "gene_panel_" + panel, calls)
        genes_of[panel] = {g.get("entrezGeneId") for g in (record or {}).get("genes", [])
                           if isinstance(g, dict)}
    covered = {s for s in candidates if panel_of.get(s) and entrez_ids <= genes_of[panel_of[s]]}
    if candidates and not covered:
        raise ValueError(f"GENE_NOT_ON_SEQUENCING_PANEL: the requested gene(s) are not on this study's targeted "
                         f"panels {sorted(genes_of)}; mutation status is unknown, not wild-type")
    return covered, {"assay": "targeted gene panels", "panels": sorted(genes_of),
                     "covered_n": len(covered), "not_covered_n": len(candidates - covered),
                     "unknown_panel_n": sum(1 for s in candidates if not panel_of.get(s))}


def _cna_rows(adapter, client, calls, samples, gene, dropped, *, assessment, frequency=False):
    study = assessment["study_id"]
    profile_id, sample_list = _assay_ids(assessment, "cna")
    profiles = _object_tuple(adapter._get(
        client, f"/studies/{study}/molecular-profiles", {}, "profiles", calls,
    ), "profiles")
    profiles = [v for v in profiles if v.get("molecularAlterationType") == "COPY_NUMBER_ALTERATION"
                and v.get("datatype") == "DISCRETE" and v.get("molecularProfileId") == profile_id]
    if len(profiles) != 1 or profiles[0].get("studyId") != study:
        raise ValueError("ONE_STUDY_DISCRETE_CNA_PROFILE_REQUIRED")
    profile = profiles[0]["molecularProfileId"]
    _validate_identifier(profile)
    profiled = adapter._get(client, f"/sample-lists/{sample_list}/sample-ids", {}, "cna_samples", calls)
    if (not isinstance(profiled, list) or any(not isinstance(v, str) for v in profiled)
            or len(set(profiled)) != len(profiled) or not set(profiled) <= samples.keys()):
        raise ValueError("CNA_SAMPLES_DIFFER_FROM_PINNED_COHORT")
    profiled = set(profiled)
    primary = {s["sampleId"] for s in primary_samples(list(samples.values()), assessment)}
    identity = _gene_identity(adapter, client, gene, calls)
    entrez = _required_positive_int(identity, "entrezGeneId")
    records = _object_tuple(adapter._get(
        client, f"/molecular-profiles/{profile}/molecular-data",
        {"sampleListId": sample_list, "entrezGeneId": entrez, "projection": "DETAILED"},
        "cna_" + gene, calls,
    ), "cna")
    seen, rows = set(), {}
    counts = dict.fromkeys(["-2", "-1", "0", "1", "2"], 0)
    for record in records:
        sample = record.get("sampleId")
        if (sample not in profiled or sample in seen or record.get("molecularProfileId") != profile
                or record.get("entrezGeneId") != entrez
                or record.get("patientId") != samples[sample]["patientId"]):
            raise ValueError("CNA_IDENTITY_MISMATCH_OR_DUPLICATE")
        value = record.get("value")
        if isinstance(value, bool) or value not in (-2, -1, 0, 1, 2, "-2", "-1", "0", "1", "2"):
            raise ValueError("INVALID_DISCRETE_CNA_STATE")
        seen.add(sample)
        if sample not in primary:
            continue
        value = str(int(value))
        patient = samples[sample]["patientId"]
        rows[patient] = {"patient_id": patient, gene + "_CNA": value}
        counts[value] += 1
    # A sparse response cannot establish neutral status for an omitted admitted sample; samples
    # outside the admitted selection (e.g. prad_mskcc cell lines) are never analysed.
    missing = (profiled & primary) - seen
    if missing and not frequency:
        raise ValueError("CNA_PROFILED_SAMPLES_MISSING_VALUES")
    if missing:
        dropped["profiled_without_gene_call"] = len(missing)
    dropped["not_assayed"] = len(primary - profiled)
    return rows, {"kind": "cna", "gene": gene, "entrez_id": entrez,
                  "profile_id": profile, "sample_list_id": sample_list,
                  "profiled_n": len(primary & profiled), "counts_per_state": counts}


def _genomic_rows(adapter, client, calls, samples, source, dropped, *, carrier=False, assessment, frequency=False):
    if source.get("kind") not in {"mutation", "cna", "alteration"}:
        raise ValueError("PUBLIC_USE_NOT_COVERED: exposure kind " + str(source.get("kind"))
                         + " is not available from cBioPortal or GDC in this agent")
    gene, kind = source["gene"], source["kind"]
    if kind == "mutation":
        rows, metadata = _mutation_rows(adapter, client, calls, samples, [gene], dropped,
                                        source["variant_classes"], assessment=assessment, frequency=frequency)
        return rows, metadata[0], gene
    rows, metadata = _cna_rows(adapter, client, calls, samples, gene, dropped, assessment=assessment, frequency=frequency)
    column = gene + "_CNA"
    if kind == "alteration":
        mutations, mutation_meta = _mutation_rows(
            adapter, client, calls, samples, [gene], {}, source["variant_classes"], assessment=assessment, frequency=frequency,
        )
        metadata = {"kind": kind, "gene": gene, "cna": metadata, "mutation": mutation_meta[0]}
        rows = {patient: row for patient, row in rows.items() if patient in mutations}
        # Mutually exclusive: profiled-without-call patients are not also counted as unassayed (R24-2).
        dropped["not_assayed"] = (len(primary_samples(list(samples.values()), assessment)) - len(rows)
                                  - dropped.get("profiled_without_gene_call", 0))
        metadata["both_profiled_n"] = len(rows)
        if frequency:
            for patient, row in rows.items():
                row[gene + "_CLASSES"] = mutations[patient][gene + "_CLASSES"]
    if kind == "alteration" or carrier:
        for patient, row in rows.items():
            row[gene + "_ALTERED"] = int(row[column] in {str(state) for state in source["cna_states"]} or
                                        (kind == "alteration" and mutations[patient][gene] == 1))
        column = gene + "_ALTERED"
        metadata["cna_states"] = source["cna_states"]
        metadata["altered_n"] = sum(row[column] for row in rows.values())
    return rows, metadata, column


def _fetch_tables(trusted, method, p):
    dataset = ("gdc_biotab:TCGA-PRAD" if trusted.assessment.get("study_id") == GDC_STUDY_ID
               else ("geo:" if trusted.assessment.get("repository") == "GEO" else "cbioportal:")
               + trusted.assessment["study_id"])
    validate_release_selection(dataset, method, p)
    if trusted.assessment.get("repository") == "GEO":
        from pca_research_agent.analysis.geo_series import fetch_tables as fetch_geo
        return fetch_geo(trusted, method, p)
    if trusted.assessment.get("study_id") == GDC_STUDY_ID:
        from pca_research_agent.analysis.gdc_biotab import fetch_tables
        return fetch_tables(trusted, method, p)
    samples = {s["sampleId"]: s for s in trusted.samples}
    assessment = trusted.assessment
    study = assessment["study_id"]
    primary = primary_samples(trusted.samples, assessment)
    patients = {s["patientId"] for s in primary}
    primary_ids = {s["sampleId"] for s in primary}
    adapter, calls = CbioPortalAdapter(), []
    dropped = {"not_assayed": 0, "missing_required_values": 0}
    if len(primary) != len(samples):
        dropped["Non-primary sample excluded"] = len(samples) - len(primary)
    mutation_source = None
    source_kind = "mutation"
    with httpx.Client(headers={"Accept": "application/json"}, follow_redirects=False) as client:
        if method == "survival_cox":
            columns = [p["time"], p["event"], p["exposure"], *p["covariates"]]
            source = p.get("exposure_source", "clinical")
            eligible = patients
            clinical_columns = columns
            if isinstance(source, dict):
                clinical_columns = [c for c in columns if c != p["exposure"]]
                mutations, mutation_source, source_column = _genomic_rows(
                    adapter, client, calls, samples, source, dropped, assessment=assessment,
                )
                source_kind = source["kind"]
                eligible = set(mutations)
            clinical = _clinical(adapter, client, calls, eligible, clinical_columns, assessment=assessment)
            if mutation_source is not None:
                for patient in eligible:
                    clinical[patient][p["exposure"]] = mutations[patient][source_column]
            rows = []
            for patient in sorted(eligible):
                values = clinical[patient]
                status = values.get(p["event"])
                # Any supplied status must be 0/1 or digit:description; never guess labels.
                if not _missing(status) and not re.fullmatch(r"[01](?::[^\r\n]+)?", status):
                    raise ValueError("UNSUPPORTED_SURVIVAL_STATUS")
                for column in columns:
                    key = "missing:" + column
                    dropped[key] = dropped.get(key, 0) + int(_missing(values.get(column)))
                if any(_missing(values.get(c)) for c in columns):
                    dropped["missing_required_values"] += 1
                    continue
                values[p["event"]] = int(status[0])
                rows.append({"patient_id": patient, **values})
            tables = {"table": (["patient_id", *columns], rows)}
        elif method == "genomic_association":
            grouped = p.get("mode") == "gene_by_group"
            frequency = p.get("mode") == "gene_frequency"
            genes = [p["gene"]] if grouped or frequency else [p["feature_a"], p["feature_b"]]
            if grouped or frequency:
                source = {"kind": p.get("kind", "mutation"), "gene": p["gene"],
                          "variant_classes": p.get("variant_classes", "non_silent"),
                          "cna_states": p.get("cna_states", [])}
                rows, mutation_source, source_column = _genomic_rows(
                    adapter, client, calls, samples, source, dropped, carrier=True, assessment=assessment, frequency=frequency,
                )
                source_kind = source["kind"]
                columns = ["patient_id", source_column]
                if source_kind in {"cna", "alteration"}:
                    columns.append(p["gene"] + "_CNA")
                if frequency and source_kind in {"mutation", "alteration"}:
                    columns.append(p["gene"] + "_CLASSES")
            elif "feature_a_source" in p:
                features = {}
                feature_metadata = {}
                for feature in ("feature_a", "feature_b"):
                    values, metadata, column = _genomic_rows(
                        adapter, client, calls, samples, p[feature + "_source"], {},
                        carrier=True, assessment=assessment,
                    )
                    features[feature] = {patient: row[column] for patient, row in values.items()}
                    feature_metadata[feature] = metadata
                eligible = features["feature_a"].keys() & features["feature_b"].keys()
                rows = {patient: {"patient_id": patient, **{
                    p[feature]: features[feature][patient] for feature in features}} for patient in eligible}
                dropped["not_assayed"] = len(patients) - len(rows)
                columns = ["patient_id", *genes]
            else:
                rows, _metadata = _mutation_rows(
                    adapter, client, calls, samples, genes, dropped, p.get("variant_classes"), assessment=assessment,
                )
                columns = ["patient_id", *genes]
            if grouped:
                column = p["group_column"]
                columns.append(column)
                clinical = _clinical(adapter, client, calls, set(rows), [column], assessment=assessment)
                dropped.update(missing_group=0, excluded_group=0)
                for patient in list(rows):
                    value = clinical[patient].get(column)
                    if _missing(value):
                        dropped["missing_group"] += 1
                        del rows[patient]
                    elif "groups" in p and value not in p["groups"]:
                        dropped["excluded_group"] += 1
                        del rows[patient]
                    else:
                        rows[patient][column] = value
            tables = {"table": (columns, [rows[patient] for patient in sorted(rows)])}
        else:
            live = _object_tuple(adapter._get(
                client, f"/studies/{study}/samples", {"projection": "DETAILED", "pageSize": 10000},
                "samples", calls,
            ), "samples")
            if (len(live) != len(samples) or len({s.get("sampleId") for s in live}) != len(samples)
                    or any(s.get("studyId") != study or s.get("sampleId") not in samples
                           or s.get("patientId") != samples[s["sampleId"]]["patientId"]
                           or s.get("sampleType") != samples[s["sampleId"]].get("sampleType") for s in live)):
                raise ValueError("LIVE_SAMPLES_DIFFER_FROM_PINNED_COHORT")
            fields = {"sample_id": "sampleId", "patient_id": "patientId", "sample_type": "sampleType", "study_id": "studyId"}
            columns = list(dict.fromkeys(["patient_id", "sample_id", *p["filters"]]))
            extra = [c for c in columns if c not in fields]
            clinical = _clinical(adapter, client, calls, patients, extra, assessment=assessment) if extra else {}
            rows = []
            for sample in sorted(live, key=lambda s: s["patientId"]):
                if sample["sampleId"] not in primary_ids:
                    continue
                row = {c: sample.get(fields[c]) if c in fields else clinical[sample["patientId"]].get(c)
                       for c in columns}
                for column, value in row.items():
                    key = "missing:" + column
                    dropped[key] = dropped.get(key, 0) + int(_missing(value))
                if any(_missing(v) for v in row.values()):
                    dropped["missing_required_values"] += 1
                    continue
                rows.append(row)
            tables = {"metadata": (columns, rows)}
    if any(not rows for _, rows in tables.values()):
        raise ValueError("NO_COMPLETE_PUBLIC_RECIPE_ROWS")
    # Keep the bounded API responses (re-serialised as sorted, compact JSON, not the raw HTTP bytes) so the
    # tables can be rebuilt offline from what was received.
    responses = [json.dumps(call.response_payload, sort_keys=True, separators=(",", ":"), default=list).encode()
                 for call in calls]
    response_bundle = b"[" + b",".join(responses) + b"]"
    manifest = {
        "retrieved_at_utc": datetime.now(UTC).isoformat(),
        "calls": [{"url": CBIOPORTAL_API_BASE + call.endpoint, "method": call.method,
                   "request_parameters": dict(call.request_parameters),
                   "retrieved_at_utc": call.retrieved_at_utc,
                   "response_rows": len(call.response_payload),
                   "response_sha256": hashlib.sha256(raw).hexdigest()} for call, raw in zip(calls, responses)],
        "api_responses": {"file": "api_responses.json", "sha256": hashlib.sha256(response_bundle).hexdigest(),
                          "order": "same as calls",
                          "serialisation": "parsed payloads re-serialised as sorted compact JSON; not raw HTTP bytes"},
        "_source_bytes": {"api_responses.json": response_bundle},
        "source_patient_count": len({s["patientId"] for s in trusted.samples}),
        "primary_patient_count": len(patients), "source_sample_count": len(samples),
        # A pinned sample selection (UA-0005/0006) excludes more than non-primary samples.
        "sample_selection_controls": (list((assessment.get("identity_and_reuse") or {}).get("controls") or [])
                                      if (assessment.get("identity_and_reuse") or {}).get("sample_selection") else []),
        "sample_exclusion_reason": ("Outside the assessment's pinned sample selection"
                                    if (assessment.get("identity_and_reuse") or {}).get("sample_selection")
                                    else "Non-primary sample excluded"),
        "row_counts": {role: len(rows) for role, (_, rows) in tables.items()},
        "dropped_counts": dropped,
    }
    if method == "genomic_association" and "feature_a_source" in p:
        manifest["feature_sources"] = feature_metadata
        manifest["both_profiled_n"] = len(tables["table"][1])
    if mutation_source is not None:
        column = p["exposure"] if method == "survival_cox" else source_column
        if source_kind == "cna" and method == "survival_cox":
            mutation_source["analyzed_counts_per_state"] = {
                state: sum(row[column] == state for row in tables["table"][1])
                for state in ["-2", "-1", "0", "1", "2"]}
        else:
            key = "analyzed_mutated_n" if source_kind == "mutation" else "analyzed_altered_n"
            mutation_source[key] = sum(row[column] for row in tables["table"][1])
        manifest[source_kind + ("_exposure" if method == "survival_cox" else "_frequency")] = mutation_source
    return tables, manifest


def fetch_public_recipe_inputs(*, runs_root: Path, task_id: str, plan_id: str,
                               work_node_id: str, dataset_id: str, method: str,
                               parameters: dict) -> dict:
    root = runs_root.expanduser().resolve()
    trusted, bundle, node, p = _precheck(root, task_id, plan_id, work_node_id, dataset_id, method, parameters)
    tables, manifest = _fetch_tables(trusted, method, p)
    directory = root / task_id / "public_fetch" / uuid4().hex
    ensure_private_directory_chain(root, directory, error_type=ValueError,
                                   invalid_directory_message="Unsafe public fetch directory", create=True)
    for name, raw in manifest.pop("_source_bytes", {}).items():
        write_private(directory / name, raw, cleanup_on_error=True)
    if "verified_patient_barcodes" in manifest:
        write_private(directory / "verified_patient_barcodes.json",
                      canonical_json_bytes(manifest["verified_patient_barcodes"], error_type=ValueError,
                                           error_message="Invalid patient list"), cleanup_on_error=True)
    inputs = {}
    for role, (columns, rows) in tables.items():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        content = stream.getvalue().encode("utf-8")
        path = directory / (role + ".tsv")
        write_private(path, content, cleanup_on_error=True)
        inputs[role] = {
            "dataset_id": dataset_id, "release_id": trusted.assessment["assessment_id"],
            "source_type": PUBLIC_SOURCE,
            "artifact": {**artifact_reference(artifact_type="public_recipe_" + role,
                                              relative_path=path.relative_to(root).as_posix(), content=content),
                         "media_type": "text/tab-separated-values"},
        }
    manifest.update(task_id=task_id, plan_id=plan_id, work_node_id=work_node_id,
                    dataset_id=dataset_id, method=method, parameters=p,
                    assessment_id=trusted.assessment["assessment_id"],
                    evidence_sha256=list(trusted.evidence_sha256), inputs=inputs)
    content = canonical_json_bytes(manifest, error_type=ValueError, error_message="Invalid fetch manifest")
    path = directory / "fetch_manifest.json"
    write_private(path, content, cleanup_on_error=True)
    fsync_directory(directory)
    return {"status": "PUBLIC_INPUTS_FETCHED_NOT_AUTHORIZED", "inputs": inputs,
            "fetch_manifest": manifest,
            "fetch_manifest_artifact": artifact_reference(
                artifact_type="public_fetch_manifest", relative_path=path.relative_to(root).as_posix(), content=content),
            "decomposition_bundle_id": bundle.decomposition_bundle_id,
            "expected_graph_id": bundle.question_graph["graph_id"], "question_node_id": node.question_node_id,
            "parameters": p, "passport_verified": False, "execution_authorized": False}
