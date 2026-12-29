"""Read-only discovery of exactly the uses accepted by pinned public admission."""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

from pca_research_agent.analysis import public_admission as admission

UNDOCUMENTED = "UNDOCUMENTED_IN_PINNED_EVIDENCE — proceed with the source label and state this as a limitation"
NO_MATCH_MESSAGE = (
    "No admitted dataset matches. This means the agent cannot execute it, not that the question cannot be answered. "
    "If the data are public (see pca_skills(name='data_not_available')), the host may compute the result and must "
    "label it 'host-computed, not agent-verified'. If the question names a cohort or dataset, "
    "inspect and answer for that one; an admitted TCGA analysis is a labelled supplement, never a "
    "replacement. Do not silently substitute a different endpoint or data type; if you substitute, say so. "
    "The agent's analyses are patient-level on admitted cohorts: for sample-level counts, other studies or "
    "API-defined quantities, compute directly from the public API now instead of searching further agent "
    "tools."
)  # PCa-Bench v1: agent-arm hosts timed out searching the tools for sample-level counts.
NOT_AVAILABLE = [
    {"data_type": kind, "agent_executable": False, "public_sources": sources,
     "host_compute_allowed": allowed, "note": note}
    for kind, sources, allowed, note in [
        ("expression", ["cBioPortal mRNA expression profiles for the same studies", "GDC open-access files"], True,
         "Host computation must be labelled 'host-computed, not agent-verified'; verify profile coverage and units."),
        ("methylation", ["cBioPortal methylation profiles for the same studies", "GDC open-access files"], True,
         "Host computation must be labelled 'host-computed, not agent-verified'; verify profile coverage and units."),
        ("structural_variants", ["prad_tcga_pan_can_atlas_2018_structural_variants"], True,
         "Verify the requested definition and label host computation 'host-computed, not agent-verified'."),
        ("fusion", ["prad_tcga_pan_can_atlas_2018_structural_variants"], True,
         "Verify fusion fields and label host computation 'host-computed, not agent-verified'."),
        ("germline", [], False, "Controlled access; public somatic calls cannot establish germline status."),
        ("composite_recurrence", [], False,
         "A source-supported composite definition is required; BCR, DFS and PFS are not interchangeable."),
    ]
]


def _clinical_fields(trusted):
    """Use bytes already rehashed by trusted_assessment, never reopen an unbound file."""
    raw = dict(trusted.evidence_files).get("clinical_attributes.json")
    if raw is None:
        return []
    try:
        attributes = json.loads(raw)
    except (ValueError, TypeError):
        return []
    if not isinstance(attributes, list):
        return []
    fields = []
    for item in attributes:
        if not isinstance(item, dict) or not isinstance(item.get("clinicalAttributeId"), str):
            continue
        # The public fetch route requests PATIENT clinical data only.
        if item.get("patientAttribute") is False:
            continue
        fields.append({"kind": "clinical", "field": item["clinicalAttributeId"],
                       "display_name": item.get("displayName", item["clinicalAttributeId"]),
                       "description": item.get("description"),
                       "assessment_id": trusted.assessment["assessment_id"]})
    return sorted(fields, key=lambda field: field["field"])


def _endpoints(assessment, methods, clinical_fields=()):
    if "survival_cox" not in methods:
        return {}
    controls = assessment["cohort_and_endpoint"]
    result = {}
    for name, value in sorted(controls.get("endpoints", {}).items()):
        details = value if isinstance(value, dict) else {}
        columns = value if isinstance(value, list) else [name + "_MONTHS", name + "_STATUS"]
        result[name] = {"time": columns[0], "event": columns[1], "time_unit": "months",
                        "definition": details.get("definition", controls.get("definition")),
                        "time_origin": controls.get("endpoint_definitions", assessment.get("endpoint_definitions", {})).get(
                            columns[0], details.get("time_origin", controls.get("time_origin"))),
                        "controls": controls.get("controls", []),
                        "unverified": controls.get("unverified")}
        for key in ("definition", "time_origin"):
            if result[name][key] is None:
                result[name][key] = UNDOCUMENTED
        result[name]["source_attributes"] = [
            {key: field[key] for key in ("field", "display_name", "description")}
            for field in clinical_fields if field["field"] in columns
        ]
        for key in ("event_fields", "censor_field", "derivation"):
            if key in details:
                result[name][key] = details[key]
    return result


def _examples(entry, gene, endpoint_filter=None, field_filter=None):
    methods, sources = entry["methods"], entry["exposure_sources"]
    fields = {source.get("field") for source in sources}
    symbol = gene or "SPOP"
    result = {}
    if "survival_cox" in methods and entry["endpoints"]:
        endpoint = next((name for name in entry["endpoints"]
                         if name.casefold() == str(endpoint_filter).casefold()), next(iter(entry["endpoints"])))
        e = entry["endpoints"][endpoint]
        exposure = "SURGICAL_MARGIN" if "SURGICAL_MARGIN" in fields else "AGE" if "AGE" in fields else None
        requested_field = next((s.get("field") for s in sources
                                if s.get("field") and str(field_filter).casefold() in {
                                    str(s.get(key, "")).casefold() for key in ("field", "source_field", "display_name")}), None)
        exposure = None if gene else requested_field or exposure
        if entry["dataset_id"].startswith("geo:"):
            exposure = (gene or "AR") + "_EXPR_Z"
        p = {"endpoint": endpoint, "time": e["time"], "event": e["event"],
             "time_unit": e["time_unit"],
             "time_origin": e["time_origin"],
             "exposure": exposure or symbol + "_MUTATED", "covariates": [], "competing_events": False}
        if entry["dataset_id"].startswith("geo:"):
            p["exposure_source"] = {"kind": "expression", "gene": gene or "AR"}
        elif exposure is None:
            p["exposure_source"] = {"kind": "mutation", "gene": symbol, "variant_classes": "non_silent"}
        if exposure == "SURGICAL_MARGIN":
            p["exposure_groups"] = {"kind": "map", "reference": "R0", "groups": {"R0": ["R0"], "R1": ["R1"]}}
        result["survival_cox"] = p
    if "genomic_association" in methods:
        if "race" in fields:
            result["genomic_association"] = {"mode": "gene_by_group", "gene": symbol,
                "group_column": "race", "variant_classes": "non_silent",
                "groups": ["BLACK OR AFRICAN AMERICAN", "WHITE"]}
        else:
            result["genomic_association"] = {"mode": "gene_frequency", "gene": gene or "PPP2R2A",
                "kind": "cna", "cna_states": [-1]}
    if "cohort_selection" in methods:
        result["cohort_selection"] = {"unit": "patient_id", "filters": (
            {"SURGICAL_MARGIN": ["R0", "R1"]} if "SURGICAL_MARGIN" in fields
            else {"sample_type": ["Primary Solid Tumor"]})}
    return result


def _entries(runs_root, counts=True):
    trusted_uses = {}
    # Enumerate the implemented public adapters, not arbitrary config entries.
    for dataset_id in admission.candidate_datasets():
        for method in sorted(admission.USES):
            try:
                trusted_uses[dataset_id, method] = admission.trusted_assessment(dataset_id, method)
            except ValueError:
                continue
    entries = {}
    for (dataset_id, method), trusted in trusted_uses.items():
        a = trusted.assessment
        key = dataset_id, a["assessment_id"]
        if key not in entries:
            entries[key] = {"dataset_id": dataset_id, "assessment_id": a["assessment_id"],
                "methods": [], "endpoints": {}, "exposure_sources": [],
                "linkage": copy.deepcopy(a.get("linkage", {})),
                "study_name": a.get("study_name", a["study_id"]),
                "source_release": a.get("source_release"),
                "release_aliases": {"prad_tcga": ["TCGA Provisional", "Firehose Legacy", "GDAC Firehose 2016-01-28"],
                    "prad_tcga_pan_can_atlas_2018": ["PanCancer Atlas", "TCGA-CDR"]}.get(a["study_id"], []),
                "statistical_unit": a["statistical_unit"],
                "evidence_sha256": list(trusted.evidence_sha256)}
            if trusted.recorded_only:
                entries[key]["evidence_not_rechecked_here"] = list(trusted.recorded_only)
        entries[key]["methods"].append(method)
    for (dataset_id, _), entry in entries.items():
        trusted = trusted_uses[dataset_id, entry["methods"][0]]
        a = trusted.assessment
        entry["endpoints"] = _endpoints(a, entry["methods"], _clinical_fields(trusted))
        sources = entry["exposure_sources"]
        if dataset_id.startswith("geo:"):
            sources.append({"kind": "expression", "methods": ["survival_cox"],
                            "assessment_id": a["assessment_id"], "scale": a.get("expression", {}).get("scale"),
                            "gene_coverage": "Uniquely mapped platform probes, checked at fetch; "
                                             "z-scored within the cohort (hazard ratio per 1 SD)."})
        elif dataset_id.startswith("cbioportal:"):
            sources.extend(_clinical_fields(trusted))
            if "cohort_selection" in entry["methods"]:
                sources.append({"kind": "sample_metadata", "field": "sample_type",
                                "display_name": "Sample type", "methods": ["cohort_selection"]})
        else:
            controls = a["cohort_and_endpoint"]
            if set(entry["methods"]) & {"survival_cox", "cohort_selection"}:
                for name, details in sorted(controls.get("exposures", {}).items()):
                    sources.append({"kind": "biotab", "field": "SURGICAL_MARGIN" if name == "surgical_margin" else details["field"],
                                    "display_name": name.replace("_", " "), **details,
                                    "source_field": details["field"]})
                    if name == "surgical_margin":
                        sources[-1]["field"] = "SURGICAL_MARGIN"
            if "genomic_association" in entry["methods"]:
                for name, details in sorted(controls.get("group_fields", {}).items()):
                    sources.append({"kind": "group", "display_name": name, **details})
        # Linked clinical/genomic sources are advertised only with a currently trusted
        # use-matched assessment. A linkage declaration alone grants no admission.
        genomic_methods = set(entry["methods"]) & {"survival_cox", "genomic_association"}
        for method in entry["methods"]:
            links = [t for (dataset, use), t in trusted_uses.items()
                     if dataset.startswith("cbioportal:") and use == method
                     and t.assessment["assessment_id"] in entry["linkage"].get("allowed_with", [])]
            linked = links[0] if len(links) == 1 else None
            allowed = linked is not None and entry["linkage"].get("key")
            if dataset_id == admission.GDC_DATASET_ID and allowed and method != "genomic_association":
                for source in _clinical_fields(linked):
                    item = {**source, "via_linkage": True, "methods": [method]}
                    sources.append(item)
            if method in genomic_methods and (dataset_id.startswith("cbioportal:") or allowed):
                for kind in ("mutation", "cna", "alteration"):
                    sources.append({"kind": kind, "methods": [method],
                        "assessment_id": a["assessment_id"] if dataset_id.startswith("cbioportal:") else linked.assessment["assessment_id"],
                        "via_linkage": not dataset_id.startswith("cbioportal:"),
                        "gene_coverage": "Requested symbol and assay coverage checked at fetch; no per-gene availability asserted."})
        # Merge identical sources across methods without repeating long display text.
        merged = {}
        for source in sources:
            source_methods = source.pop("methods", entry["methods"])
            raw = json.dumps(source, sort_keys=True)
            merged.setdefault(raw, set()).update(source_methods)
        entry["exposure_sources"] = [{**json.loads(raw), "methods": sorted(merged[raw])}
                                     for raw in sorted(merged)]
    result = [entries[key] for key in sorted(entries)]
    if not counts:
        return result
    from pca_research_agent.analysis.data_completeness import annotate

    annotate(result, {entry["assessment_id"]: trusted_uses[entry["dataset_id"], entry["methods"][0]]
                      for entry in result}, runs_root)
    return result


ENDPOINT_SYNONYMS = {
    "biochemical recurrence": "BCR", "psa recurrence": "BCR", "bcr": "BCR",
    "overall survival": "OS", "os": "OS",
    "progression-free survival": "PFS", "progression free survival": "PFS", "pfs": "PFS",
    "disease-free survival": "DFS", "disease free survival": "DFS", "dfs": "DFS",
    "metastasis-free survival": "MFS", "metastasis free survival": "MFS", "mfs": "MFS",
}
METHOD_WORDS = [("survival_cox", ("cox", "hazard", "survival", "kaplan", "time-to-event", "time to event")),
                ("cohort_selection", ("cohort selection", "select cohort", "cohort_selection")),
                ("genomic_association", ("genomic_association", "co-occurrence", "mutual exclusivity",
                                         "alteration frequency", "mutation frequency"))]
ACCESSION = re.compile(r"\b(GSE\d+|prad_[a-z0-9_]+|tcga[-_]prad)\b", re.IGNORECASE)
FULL_DETAIL_LIMIT = 3  # PCa-Bench final test: unfiltered/NO_MATCH replies averaged ~200 KB and buried weak hosts
CATALOG_SCOPE = (
    "This catalog lists only datasets the agent can execute; it is not the set of suitable data. An admitted "
    "match runs with the agent's tools. If the question needs other data (for example a paper's own "
    "supplement), do not substitute a catalog dataset: follow pca_skills(name='data_not_available')."
)
GENERIC_ENDPOINT_WORDS = {"survival", "outcome", "outcomes", "prognosis", "time", "event", "events"}


def admitted_summaries():
    """Trusted admitted uses as short rows, without completeness counts or any network request."""
    return [_summary(entry) for entry in _entries(Path(os.getenv("PCA_RUNS_ROOT", "runs")), counts=False)]


def _card_accessions(name):
    """Accessions listed by a database skill card, when a host passes the card name as a dataset."""
    if not isinstance(name, str) or not re.fullmatch(r"(cohort_)?cohort\d+", name.strip(), re.IGNORECASE):
        return None
    from pca_research_agent.skill_library import retrieve_skills

    card = name.strip().lower()
    card = card if card.startswith("cohort_") else "cohort_" + card
    try:
        keywords = retrieve_skills(name=card)["keywords"]
    except ValueError:
        return None
    return [k for k in keywords if ACCESSION.fullmatch(k) or re.fullmatch(r"(GSE|phs|EGAS)\w+", k)]


def _normalise_endpoint(value):
    """Whole supported phrases only, optionally as "time to <phrase>" or "<phrase> (<acronym>)";
    "biochemical recurrence or death" stays unmatched (a composite is not BCR)."""
    text = re.sub(r"\s+", " ", str(value).strip().casefold())
    text = re.sub(r"^time to ", "", text)
    text = re.sub(r" \((bcr|os|pfs|dfs|mfs)\)$", "", text)
    return ENDPOINT_SYNONYMS.get(text, str(value))


def _normalise_method(value):
    if value in admission.USES:
        return value
    text = str(value).casefold()
    # Whole words only: "Wilcoxon" must not read as "Cox" (Codex review 2026-11-02).
    hits = [name for name, words in METHOD_WORDS
            if any(re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text) for word in words)]
    return hits[0] if len(hits) == 1 else value


def _summary(entry):
    """A short index row; full fields and example parameters come with a narrowed query."""
    return {"dataset_id": entry["dataset_id"], "assessment_id": entry["assessment_id"],
            "study_name": entry["study_name"], "source_release": entry["source_release"],
            "statistical_unit": entry["statistical_unit"], "methods": entry["methods"],
            **({"evidence_not_rechecked_here": len(entry["evidence_not_rechecked_here"])}
               if entry.get("evidence_not_rechecked_here") else {}),
            "endpoints": {name: {key: e[key] for key in ("time", "event", "time_origin", "definition")}
                          for name, e in entry["endpoints"].items()}}


def _dataset_matches(entry, dataset):
    wanted = str(dataset).strip().casefold().removeprefix("cbioportal:").removeprefix("geo:")
    names = {entry["dataset_id"].casefold(), entry["dataset_id"].split(":", 1)[-1].casefold(),
             str(entry["study_name"]).casefold(), *(a.casefold() for a in entry.get("release_aliases", []))}
    return wanted in names or (wanted in {"tcga-prad", "tcga_prad"} and "tcga" in entry["dataset_id"].casefold())


def find_data(endpoint=None, field=None, gene=None, method=None, dataset=None, *, runs_root=None, compact=False):
    """Find admitted uses with cached aggregate completeness, never downloading patient rows.

    Accessions written into any filter (e.g. endpoint="GSE70768") are read as the dataset filter; endpoint
    and method phrases ("biochemical recurrence", "Cox") are normalised. With compact=True (the MCP tool),
    replies with no match, no filter or more than FULL_DETAIL_LIMIT datasets carry short summaries only.
    """
    entries = _entries(Path(runs_root or os.getenv("PCA_RUNS_ROOT", "runs")))
    filters = {"endpoint": endpoint, "field": field, "method": method, "gene": gene}
    def canonical(value):
        return str(value).strip().casefold().removeprefix("cbioportal:").removeprefix("geo:")

    ignored, accessions = [], {canonical(dataset)} if dataset else set()
    for key, value in list(filters.items()):
        if isinstance(value, str) and ACCESSION.search(value):
            accessions.update(canonical(m) for m in ACCESSION.findall(value))
            dataset = dataset or ACCESSION.search(value).group(1)
            rest = ACCESSION.sub("", value).strip(" ,;:/-")
            # Remaining words still filter, so an unsupported constraint gives NO_MATCH; only a bare
            # generic word next to an endpoint accession ("GSE70768 survival") is dropped.
            if key == "endpoint" and rest.casefold() in GENERIC_ENDPOINT_WORDS:
                ignored.append(f"{key}={rest!r}")
                rest = ""
            filters[key] = rest or None
    conflict = len(accessions) > 1
    endpoint, field, method, gene = filters["endpoint"], filters["field"], filters["method"], filters["gene"]
    endpoint = None if endpoint is None else _normalise_endpoint(endpoint)
    method = None if method is None else _normalise_method(method)
    valid_gene = gene is None or bool(isinstance(gene, str) and re.fullmatch(r"[A-Z][A-Z0-9]{0,29}", gene))
    for entry in entries:
        entry["example_parameters"] = _examples(entry, gene if gene and valid_gene else None, endpoint, field)
    def matches(entry):
        if conflict:
            return False
        if dataset is not None and not _dataset_matches(entry, dataset):
            return False
        if method is not None and method not in entry["methods"]:
            return False
        if endpoint is not None and str(endpoint).casefold() not in {e.casefold() for e in entry["endpoints"]}:
            return False
        if field is not None and not any(str(field).casefold() in {
                str(s.get(k, "")).casefold() for k in ("field", "source_field", "display_name", "kind")}
                for s in entry["exposure_sources"] if method is None or method in s.get("methods", entry["methods"])):
            return False
        return gene is None or (valid_gene and any(s["kind"] in {"mutation", "cna", "alteration", "expression"}
                and (method is None or method in s.get("methods", [])) for s in entry["exposure_sources"]))
    selected = [entry for entry in entries if matches(entry)]
    narrowed = any(v is not None for v in (endpoint, field, gene, method, dataset))
    full = bool(selected) and (not compact or (narrowed and len(selected) <= FULL_DETAIL_LIMIT))
    if selected and not full:
        message = ("Admitted uses (summaries). Call again with dataset=<dataset_id> or narrower filters for "
                   "fields and example parameters. " + CATALOG_SCOPE)
    elif selected:
        message = "Admitted uses; parameters and actual input bytes still require validation. " + CATALOG_SCOPE
    else:
        message = NO_MATCH_MESSAGE + " " + CATALOG_SCOPE
        card = _card_accessions(dataset)
        if card is not None:
            # Pilot on S-26 development tasks (2026-11-02): hosts passed skill-card names ("cohort_cohort006") as datasets.
            message = (f"{dataset!r} is a skill card name, not a dataset. Its listed accessions are "
                       f"{', '.join(card) or 'none'}; call pca_find_data(dataset=<accession>). " + message)
    return {"status": "MATCHES_FOUND" if selected else "NO_MATCH",
            "datasets": selected if full else [_summary(e) for e in selected],
            "alternatives": [] if selected else [_summary(e) if compact else e for e in entries],
            "interpreted_filters": {"dataset": dataset, "endpoint": endpoint, "field": field, "gene": gene,
                                    "method": method, "ignored_words": ignored,
                                    "conflicting_datasets": sorted(accessions) if conflict else []},
            "message": message,
            "not_available": copy.deepcopy(NOT_AVAILABLE)}
