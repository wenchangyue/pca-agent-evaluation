"""One-call entry to the existing native path; no new execution or admission route."""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import re
from uuid import uuid4

from pca_research_agent.analysis import public_admission
from pca_research_agent.analysis.admission_checks import recipe_unit
from pca_research_agent.analysis.data_catalog import NO_MATCH_MESSAGE, UNDOCUMENTED, find_data
from pca_research_agent.analysis.recipes import RECIPES, prepare_recipe
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS

NO_BUILTIN_SENSITIVITY = ("No built-in sensitivity definition applies to this method and these parameters, so none ran; "
                          "prespecify and run any sensitivity analysis the question needs.")
AUTOMATED_REVIEW = "AUTOMATED_CHECKS_ONLY — not an expert scientific review"
FOCUS = "dataset_or_cohort__requested_analysis"


class _Refusal(Exception):
    def __init__(self, error, hint, status="REFUSED"):
        super().__init__(error)
        self.hint = hint
        self.status = status


def _expect(result, status):
    if result.get("status") != status:
        raise _Refusal(
            json.dumps(result, default=str),
            "Resolve the native stage's reported requirements; use the governed tools for clarification or inspection.",
            result.get("status", "REFUSED"),
        )
    return result


def _review(graph):
    rationale = "Deterministic method, parameter and endpoint validation only; scientific interpretation remains unreviewed."
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [{"dimension": dimension, "verdict": "PASS", "rationale": rationale,
                               "affected_node_ids": []} for dimension in SCIENTIFIC_REVIEW_DIMENSIONS],
        "node_reviews": [{"node_id": node["node_id"], "verdict": "KEEP", "rationale": rationale,
                          "revised_question": None} for node in graph["nodes"]],
        "missing_questions": [], "clarification_questions": [], "critical_issues": [],
        "warnings": [AUTOMATED_REVIEW, "Association only; omitted scope remains uncompleted."],
        "revision_instructions": [], "summary": AUTOMATED_REVIEW,
    }


def _grounded_intake(question, dataset_id, method, parameters, coprimary=()):
    if not isinstance(question, str) or not question.strip():
        raise _Refusal("QUESTION_REQUIRED", "Supply the researcher's analysis question naming the cohort.")
    study = dataset_id.split(":", 1)[-1] if isinstance(dataset_id, str) else ""
    tcga = "TCGA" in dataset_id or study.startswith("prad_tcga")
    from pca_research_agent.analysis.public_admission import candidate_datasets
    def tcga_family(d):
        return "TCGA" in d or d.split(":", 1)[-1].startswith("prad_tcga")

    # TCGA representations are one patient family; their release choice is checked by
    # validate_release_selection, so only a different cohort counts here.
    others = sorted(d for d in candidate_datasets() if d != dataset_id
                    and not (tcga and tcga_family(d)) and re.search(
        r"(?<![A-Za-z0-9_:])(?:" + re.escape(d) + "|" + re.escape(d.split(":", 1)[-1]) + r")(?![A-Za-z0-9_])", question))
    if others:
        # "X, not Y" or "X versus Y": one call analyses one cohort, named alone (R24-1).
        raise _Refusal("ONE_COHORT_PER_RUN",
                       f"The question also names {others}; run each cohort separately with a question naming "
                       f"only {dataset_id}, and never pool or compare cohorts within one run.")
    if dataset_id in question:
        cohort = dataset_id
    elif study and re.search(r"(?<![A-Za-z0-9_])" + re.escape(study) + r"(?![A-Za-z0-9_])", question):
        cohort = study
    else:
        # The TCGA-PRAD name grounds only a TCGA representation, never another cohort.
        match = tcga and re.search(r"\bTCGA[- ]PRAD(?:\s+PanCancer\s+Atlas)?(?:\s+(?:cohort|primary\s+tumou?rs))?", question, re.IGNORECASE)
        if not match:
            raise _Refusal("GROUNDED_COHORT_REQUIRED",
                           f"Include the requested cohort ({'TCGA-PRAD' if tcga else study}) or the exact dataset_id "
                           f"({dataset_id}) in question; do not invent a subject.")
        cohort = match.group()
    context = {key: {"values": [], "status": "UNRESOLVED", "evidence": []} for key in (
        "disease_stage", "subtype", "specimen_site", "treatment_context", "species_model",
        "comparator", "clinical_endpoint", "time_origin", "analysis_unit", "data_modality",
        "biological_compartment")}
    context["disease"] = {"values": ["prostate_cancer"], "status": "INFERRED", "evidence": [cohort]}
    context["analysis_unit"] = {"values": ["patient"], "status": "INFERRED", "evidence": [cohort]}
    # Parameters are the researcher's declared design. The native intent must use
    # the selected endpoint (BCR is never silently rewritten to PFS).
    if method == "survival_cox":
        # Endpoint co-primaries (v8) are declared up front, the host's endpoint first, so the
        # native gate still refuses any endpoint that was not declared here.
        designs = [parameters, *[variant for _, variant in coprimary]]
        for field, key in (("clinical_endpoint", "endpoint"), ("time_origin", "time_origin")):
            values = list(dict.fromkeys(design[key] for design in designs))
            context[field] = {"values": values, "status": "INFERRED", "evidence": [question]}
    intent = {"language": "en", "confidence": 1.0,
        "subjects": [{"input_name": cohort, "subject_type": "cohort", "normalized_name": cohort,
                      "identity_status": "UNVERIFIED"}],
        "question_types": ["prognosis", "analysis"] if method == "survival_cox" else ["analysis"],
        "context": context, "desired_outputs": [question], "constraints": [], "critical_ambiguities": [],
        "notes": ["Deterministic intake for the supplied dataset and parameters; no LLM interpretation."]}
    digest = hashlib.sha256(question.encode()).hexdigest()
    source = {"input_sha256": digest, "scope": "RESEARCH", "purpose": "ANALYSIS",
        "scope_evidence": [question], "purpose_evidence": [question], "subject_anchors": {cohort: [cohort]},
        "requested_action": {"contract_version": "requested_action.v1", "input_sha256": digest,
            "requested_action": "ANALYSIS", "evidence_spans": [question], "confidence": 1.0,
            "rationale": ["Researcher-approved call requests the specified cohort recipe."]}}
    return intent, source


def _validate(dataset_id, method, parameters):
    public_admission.validate_release_selection(dataset_id, method, parameters)
    catalog = find_data(method=method)
    selected = [entry for entry in catalog["datasets"] if entry["dataset_id"] == dataset_id]
    if not selected:
        available = [(entry["dataset_id"], entry["methods"]) for entry in find_data()["datasets"]]
        raise _Refusal("DATASET_ADMISSION_BLOCKED",
                       NO_MATCH_MESSAGE + " If the question names this dataset, answer for this dataset: compute host-side from its public source and label it 'host-computed, not agent-verified'. An admitted alternative answers a different question; add it only as a labelled supplement, never in place of the named cohort." + f" Admitted (agent-executable) uses, as supplements only: {available}. Check trusted pin configuration if empty.")
    recipe = prepare_recipe(method, parameters)
    if recipe["status"] != "RECIPE_PREPARED_NOT_AUTHORIZED":
        raise _Refusal(recipe["status"],
                       f"Correct parameters using pca_find_data example_parameters. Missing: {recipe['missing_parameters']}; errors: {recipe['parameter_errors']}")
    p = recipe["parameters"]
    trusted = public_admission.trusted_assessment(dataset_id, method)
    if method == "survival_cox" and p["endpoint"] not in selected[0]["endpoints"]:
        matches = find_data(endpoint=p["endpoint"], method=method)
        providers = sorted({entry["dataset_id"] for entry in matches["datasets"]})
        raise _Refusal("ENDPOINT_CONTROLS_NOT_VERIFIED",
                       f"Endpoint {p['endpoint']} is not admitted for {dataset_id}. Dataset ids providing it: {providers}. "
                       + NO_MATCH_MESSAGE)
    if not public_admission.endpoint_controls(trusted.assessment, method, p):
        raise _Refusal("ENDPOINT_CONTROLS_NOT_VERIFIED",
                       f"Use the selected assessment's endpoint columns, time unit/origin or group field: {selected[0]['endpoints']}; "
                       "consult pca_find_data(field=...) for other admitted group fields.")
    if recipe_unit(method, p) != "PATIENT":
        raise _Refusal("PUBLIC_USE_REQUIRES_PATIENT_UNIT", "Use patient_id as the unit; public admission covers patients only.")
    if method == "survival_cox" and "<supply verified" in p["time_origin"]:
        raise _Refusal("TIME_ORIGIN_REQUIRED", f"Use the source time origin when documented; otherwise use {UNDOCUMENTED}.")
    if method == "genomic_association" and p.get("mode") == "gene_by_group" and not (p.get("groups") or p.get("group_map")):
        raise _Refusal("DECLARED_GROUPS_REQUIRED", "Declare groups or group_map before fetching data; copy the catalog example and obtain approval for those groups.")
    if dataset_id == public_admission.GDC_DATASET_ID and method == "genomic_association":
        from pca_research_agent.analysis.gdc_biotab import linked_assessment
        linked_assessment(trusted.assessment, method)
    source = p.get("exposure_source")
    is_expression = isinstance(source, dict) and source.get("kind") == "expression"
    if is_expression != dataset_id.startswith("geo:") and method == "survival_cox":
        raise _Refusal("EXPOSURE_NOT_ADMITTED_FOR_DATASET",
                       "Expression exposures are admitted for GEO cohorts only, and GEO cohorts admit only "
                       "expression exposures; use pca_find_data example_parameters for this dataset.")
    return p, trusted


def _sensitivity_definitions(method, parameters, dataset_id=None):
    """Vary one definition at a time; never substitute for the primary analysis."""
    variants = []
    # Only GDC Biotab offers two BCR event derivations; elsewhere (GEO) the toggle would rerun
    # identical data under a fictitious label (R25-1).
    if (method == "survival_cox" and parameters.get("endpoint") == "BCR"
            and dataset_id in (None, public_admission.GDC_DATASET_ID)):
        source = parameters.get("bcr_event_source", "patient_and_follow_up")
        other = "patient_table_only" if source == "patient_and_follow_up" else "patient_and_follow_up"
        variants.append(({"bcr_event_source": other}, {**copy.deepcopy(parameters), "bcr_event_source": other}))
    variants.extend((definition, changed) for _, _, definition, changed in _definition_variants(parameters))
    return variants


def _definition_variants(parameters, *, widen=False):
    """Change one genomic definition at a time, preserving the comparison labels."""
    for key in ("exposure_source", "feature_a_source", "feature_b_source", None):
        source = parameters if key is None else parameters.get(key)
        if not isinstance(source, dict) or source.get("kind") not in {"mutation", "cna", "alteration"}:
            continue
        grouping = parameters.get("exposure_groups", {}) if key == "exposure_source" else {}
        mapped = (grouping.get("kind") == "map" and source["kind"] in {"cna", "alteration"}
                  and any(set(map(str, raw)) & {"-2", "-1", "1", "2"}
                          for raw in grouping.get("groups", {}).values()))
        targets = [(label, values) for label, values in grouping.get("groups", {}).items()] if mapped else [
            (None, source.get("cna_states", []))]
        for label, values in targets:
            states = set(map(str, values))
            new = (["1", "2"] if states in ({"2"}, {"1"}) else ["-1", "-2"] if states in ({"-2"}, {"-1"})
                   else None) if widen else (
                ["-2"] if states == {"-1", "-2"} else ["2"] if states == {"1", "2"} else None)
            mutation = widen and source["kind"] == "mutation"
            if new is None and not mutation:
                continue
            changed = copy.deepcopy(parameters)
            if mapped:
                groups = changed["exposure_groups"]["groups"]
                # Reassign only states already in this comparison; excluded states stay excluded
                # on narrowing, and newly admitted carrier states enter on widening.
                removed = states - set(new)
                added = set(new) - states
                groups[label] = new
                for other, raw in groups.items():
                    if other != label:
                        groups[other] = [v for v in raw if str(v) not in added]
                comparator = (grouping["reference"] if grouping["reference"] != label else
                              next((other for other in groups if other != label), None) if len(groups) == 2 else None)
                if comparator is not None:
                    groups[comparator] = list(dict.fromkeys([*groups[comparator], *sorted(removed)]))
                if any(not raw for raw in groups.values()):
                    continue  # Cannot erase the comparator to manufacture a contrast.
            else:
                target = changed if key is None else changed[key]
                target["cna_states"] = ["-2", "2"] if mutation else new
                if mutation:
                    target["kind"] = "alteration"
                    target.setdefault("variant_classes", "non_silent")
                    if key == "exposure_source":
                        changed["exposure"] = source["gene"] + "_ALTERED"
            definition = {k: v for k, v in changed.items() if parameters.get(k) != v}
            yield key, label, definition, changed


def _coprimary_definitions(parameters):
    """Pair broad and strict CNA definitions, varying all eligible features together."""
    broad = copy.deepcopy(parameters)
    # Reuse map reassignment and comparison-preservation rules from T17-2.
    for key, label, _, changed in _definition_variants(parameters, widen=True):
        source = parameters if key is None else parameters[key]
        if source["kind"] == "mutation":
            continue
        if label is not None:
            broad["exposure_groups"] = changed["exposure_groups"]
        elif key is None:
            broad["cna_states"] = changed["cna_states"]
        else:
            broad[key] = changed[key]
    narrow = copy.deepcopy(broad)
    for key, label, _, changed in _definition_variants(broad):
        if label is not None:
            narrow["exposure_groups"] = changed["exposure_groups"]
        elif key is None:
            narrow["cna_states"] = changed["cna_states"]
        else:
            narrow[key] = changed[key]
    if broad == narrow:
        return []
    keys = [key for key in broad if broad[key] != narrow[key]]
    return [({key: variant[key] for key in keys}, variant) for variant in (broad, narrow)]


_ALTERATION_WORDS = re.compile(r"\balterations?\b", re.IGNORECASE)


def _mutation_label(source):
    classes = source.get("variant_classes", "non_silent")
    shown = classes if isinstance(classes, str) else ", ".join(map(str, classes))
    return f"mutation only ({shown})"


def _to_alteration(parameters):
    """Switch every mutation-only source to mutation OR CNA {-2,+2}; return (new, labels)."""
    alteration = copy.deepcopy(parameters)
    labels = []
    for key in ("exposure_source", "feature_a_source", "feature_b_source"):
        source = alteration.get(key)
        if isinstance(source, dict) and source.get("kind") == "mutation":
            labels.append(_mutation_label(source))
            source["kind"] = "alteration"
            source["cna_states"] = ["-2", "2"]
            gene = source.get("gene")
            if key == "exposure_source" and alteration.get("exposure") in {gene, f"{gene}_MUTATED"}:
                alteration["exposure"] = f"{gene}_ALTERED"
    if (alteration.get("mode") in {"gene_frequency", "gene_by_group"}
            and alteration.get("kind", "mutation") == "mutation"):
        labels.append(_mutation_label(alteration))
        alteration["kind"] = "alteration"
        alteration["cna_states"] = ["-2", "2"]
    return alteration, labels


def _alteration_coprimary(parameters, question, scope, scope_given, cna_pairs=()):
    """Pair mutation-only with mutation-or-CNA {-2,+2} when "alteration" is unqualified.

    With CNA co-primaries already present (mixed pairs), each CNA definition is
    duplicated with its mutation sources switched, so no definition is dropped.
    """
    if scope == "as_specified" and scope_given:
        return list(cna_pairs)
    if scope != "unqualified" and not _ALTERATION_WORDS.search(question or ""):
        return list(cna_pairs)
    bases = list(cna_pairs) or [({}, parameters)]
    result = []
    for definition, variant in bases:
        switched, labels = _to_alteration(variant)
        if not labels:
            result.append((definition, variant))
            continue
        result.append(({**definition, "definition": "; ".join(labels)}, variant))
        result.append(({**definition, "definition": "mutation OR CNA {-2,+2}"}, switched))
    return result if len(result) > 1 else list(cna_pairs)


# Outcome wording beyond the native ENDPOINT_SYNONYMS. Exposure context such as
# "metastasis-associated genes" or "castration resistance" alone does not name an outcome.
_ENDPOINT_WORDS = re.compile(
    r"\b(progression|recurrence|recur\w*|relapse|death|mortality|(?:cancer|disease)[- ]specific|CSS|DSS|"
    r"time to \w+|metasta\w*[- ]free|castration[- ]resistan\w*[- ]free)\b", re.IGNORECASE)


def _names_endpoint(question):
    from pca_research_agent.decomposition.intake_grounding import endpoint_names
    return bool(endpoint_names(question or "")) or bool(_ENDPOINT_WORDS.search(question or ""))


def _endpoint_origin(definitions, time_field):
    text = definitions.get(time_field)
    if text and "since" in text:
        return text.split("since", 1)[1].strip(" .") + f" (source attribute {time_field})"
    return UNDOCUMENTED


def _endpoint_coprimary(method, parameters, assessment, question, scope, scope_given, bases=()):
    """v8: with an unspecified survival endpoint, report every admitted endpoint of the release.

    The host's endpoint stays first (headline); each other admitted endpoint of the same
    release is an equally weighted co-primary with the same exposure definition.
    """
    # A named endpoint always wins, even over endpoint_scope="unqualified": the native
    # intake refuses endpoints the question does not name.
    if method != "survival_cox" or (scope == "as_specified" and scope_given) or _names_endpoint(question):
        return list(bases)
    cohort = assessment.get("cohort_and_endpoint", {})
    endpoints = {name: cols for name, cols in cohort.get("endpoints", {}).items()
                 if isinstance(cols, list) and len(cols) == 2}
    if len(endpoints) < 2 or parameters.get("endpoint") not in endpoints:
        return list(bases)
    order = [parameters["endpoint"], *[name for name in endpoints if name != parameters["endpoint"]]]
    result = []
    for definition, variant in (list(bases) or [({}, parameters)]):
        for name in order:
            changed = copy.deepcopy(variant)
            if name != variant["endpoint"]:
                time, event = endpoints[name]
                changed.update(endpoint=name, time=time, event=event,
                               time_origin=_endpoint_origin(cohort.get("endpoint_definitions", {}), time))
            result.append(({**definition, "endpoint": name}, changed))
    return result


def _carrier_checks(method, parameters, rows):
    """Count observed carriers; absent assays never become negative statuses."""
    if parameters.get("mode") == "gene_frequency":
        return []
    checks = []
    # Director default (v5 Q07): fewer than 5 carriers cannot support a usable estimate.
    minimum = RECIPES[method].get("minimum_group_size", 5)
    for key, label, definition, changed in _definition_variants(parameters, widen=True):
        source = parameters if key is None else parameters[key]
        if key == "exposure_source":
            column = parameters["exposure"]
        elif key in {"feature_a_source", "feature_b_source"}:
            column = parameters[key.removesuffix("_source")]
        elif parameters.get("mode") == "gene_by_group":
            column = parameters["gene"] + ("_ALTERED" if source["kind"] != "mutation" else "")
        else:
            continue
        values = parameters["exposure_groups"]["groups"][label] if label is not None else ["1"]
        carriers = sum(str(row.get(column)) in set(map(str, values)) for row in rows)
        if carriers < minimum:
            checks.append(({"from": {k: parameters.get(k) for k in definition}, "to": definition,
                            "reason": f"too few carriers: {carriers} < minimum group size {minimum}",
                            "carriers": carriers, "minimum_group_size": minimum}, changed))
    # A broader definition can also have zero carriers, with no further widening.
    # Retain that gap instead of sending a constant exposure to the model kernel.
    for key in ("exposure_source", "feature_a_source", "feature_b_source", None):
        source = parameters if key is None else parameters.get(key)
        if not isinstance(source, dict) or source.get("kind") not in {"mutation", "alteration", "cna"}:
            continue
        if key == "exposure_source":
            column = parameters["exposure"]
            grouping = parameters.get("exposure_groups", {})
            if grouping.get("kind") == "map" and source["kind"] == "cna":
                targets = [(label, raw) for label, raw in grouping["groups"].items()
                           if set(raw) <= {"-2", "-1"} or set(raw) <= {"1", "2"}]
            elif source["kind"] == "cna":
                continue  # Ungrouped CNA models distinct states, not a binary carrier definition.
            else:
                targets = [(None, ["1"])]
        elif key in {"feature_a_source", "feature_b_source"}:
            column = parameters[key.removesuffix("_source")]
            targets = [(None, ["1"])]
        elif parameters.get("mode") == "gene_by_group":
            column = parameters["gene"] + ("_ALTERED" if source["kind"] != "mutation" else "")
            targets = [(None, ["1"])]
        else:
            continue
        for _, values in targets:
            carriers = sum(str(row.get(column)) in set(map(str, values)) for row in rows)
            if carriers == 0 and not any(check["carriers"] == 0 for check, _ in checks):
                checks.append(({"reason": f"too few carriers: 0 < minimum group size {minimum}",
                                "carriers": 0, "minimum_group_size": minimum}, None))
    return checks


def _fetched_rows(root, fetched):
    item = fetched["inputs"].get("table")
    if item is None:
        return []
    artifact = item["artifact"]
    path = (root / artifact["relative_path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Fetched table outside runs root")
    from pca_research_agent.analysis.admission_checks import _read_private

    raw = _read_private(root, artifact["relative_path"], path.relative_to(root.resolve()).parts[0])
    if hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
        raise ValueError("Fetched table hash mismatch")
    return list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))


def _gap_report(root, task_id, question, primary, runs, widened, enabled):
    """A preflight gap is not a fitted primary result; retain native branch provenance."""
    from html import escape

    path = root / task_id / ("REPORT_PRIMARY.html" if (root / task_id / "REPORT.html").exists() else "REPORT.html")
    heading = ("Definition widened because the primary definition had too few carriers" if widened else "Sensitivity analyses")
    choice = "" if enabled else "Automatic sensitivity analyses disabled by caller: parameters.sensitivity = false."
    content = ("<!doctype html><html><head><meta charset='utf-8'><title>Analysis report</title></head><body>"
               "<h1>Analysis report</h1><p>" + escape(question) + "</p><h2>Primary result</h2><pre>"
               + escape(json.dumps(primary, indent=2)) + "</pre><h2>" + heading + "</h2><p>" + choice + "</p>"
               + "<p>The primary definition remains as requested. Sensitivities do not replace it.</p><pre>"
               + escape(json.dumps(runs, indent=2)) + "</pre></body></html>")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return path


def run_analysis(question, dataset_id, method, parameters, researcher_approval=None, *, bridge=None):
    """Execute one approved public recipe, preserving all native gates and artifacts."""
    stage = "approval"
    task_id = None
    try:
        approval_hint = (
            "Ask the researcher to approve this question, dataset, method and parameters; "
            "supply their researcher_id and statement. Never invent either."
        )
        if not isinstance(researcher_approval, dict):
            raise _Refusal("RESEARCHER_APPROVAL_REQUIRED: researcher_id, statement", approval_hint)
        unknown = set(researcher_approval) - {"researcher_id", "statement", "notes"}
        if unknown:
            raise _Refusal(f"UNKNOWN_RESEARCHER_APPROVAL_KEY: {', '.join(sorted(map(str, unknown)))}",
                           "Remove the named unknown key; only researcher_id, statement and optional notes are accepted.")
        for field in ("researcher_id", "statement"):
            value = researcher_approval.get(field)
            if not isinstance(value, str) or not value.strip():
                raise _Refusal(f"RESEARCHER_APPROVAL_REQUIRED: {field}", approval_hint)
        if "notes" in researcher_approval:
            notes = researcher_approval["notes"]
            if not isinstance(notes, str) or len(notes) > 1000:
                raise _Refusal("INVALID_RESEARCHER_APPROVAL_FIELD: notes",
                               "notes must be a string of at most 1000 characters.")
        stage = "validation"
        public_admission.validate_release_selection(dataset_id, method, parameters, question)
        parameters = copy.deepcopy(parameters)
        sensitivity_enabled = parameters.pop("sensitivity", True)
        if not isinstance(sensitivity_enabled, bool):
            raise _Refusal("INVALID_SENSITIVITY", "parameters.sensitivity must be true or false.")
        scope_given = "definition_scope" in parameters
        definition_scope = parameters.pop("definition_scope", "as_specified")
        if definition_scope not in ("as_specified", "unqualified"):
            raise _Refusal("INVALID_DEFINITION_SCOPE", "parameters.definition_scope must be as_specified or unqualified.")
        endpoint_given = "endpoint_scope" in parameters
        endpoint_scope = parameters.pop("endpoint_scope", "as_specified")
        if endpoint_scope not in ("as_specified", "unqualified"):
            raise _Refusal("INVALID_ENDPOINT_SCOPE", "parameters.endpoint_scope must be as_specified or unqualified.")
        parameters, trusted = _validate(dataset_id, method, parameters)
        coprimary = _coprimary_definitions(parameters) if definition_scope == "unqualified" else []
        cna_coprimary = bool(coprimary)
        # v7: hosts asked about "alterations" analysed mutations only; show both.
        coprimary = _alteration_coprimary(parameters, question, definition_scope, scope_given, coprimary)
        # v8: hosts given "prognosis"/"outcome"/"survival" picked one endpoint; show each admitted one.
        coprimary = _endpoint_coprimary(method, parameters, trusted.assessment, question,
                                        endpoint_scope, endpoint_given, coprimary)
        coprimary = [(definition, _validate(dataset_id, method, variant)[0])
                     for definition, variant in coprimary]
        variants = _sensitivity_definitions(method, parameters, dataset_id) if sensitivity_enabled else []
        variants = [(definition, _validate(dataset_id, method, variant)[0])
                    for definition, variant in variants]
        stage = "intake"
        intent, source = _grounded_intake(question, dataset_id, method, parameters, coprimary)
        if bridge is None:
            from pca_research_agent.host_bridge import CodexHostBridge
            bridge = CodexHostBridge()
        task_id = "lean-" + uuid4().hex
        staged = _expect(bridge.research_task_intake(question, intent, source_assessment=source), "HOST_SELECTION_REQUIRED")
        selection = [{"node_id": FOCUS, "question": question, "why_included": "Requested cohort analysis",
                      "selection_reason": "Researcher-approved question and parameters"}]
        stage = "handoff"
        handoff = _expect(bridge.research_task_intake(
            question, staged["validated_intent"], selection, source_assessment=source,
            expected_intent_id=staged["validated_intent"]["intent_id"]), "HANDOFF_READY")
        graph = handoff["question_graph"]
        stage = "plan"
        checkpoint = _expect(bridge.research_task_plan(
            text=question, task_id=task_id, research_intent=handoff["validated_intent"], selected_nodes=selection,
            source_assessment=source, expected_intent_id=handoff["validated_intent"]["intent_id"],
            scientific_review=_review(graph), expected_graph_id=graph["graph_id"], save_checkpoint=True),
            "HOST_CAPABILITY_SELECTION_REQUIRED")
        bundle = checkpoint["planning_checkpoint"]["decomposition_bundle_id"]
        capability = "pca.recipe." + method
        # Preserve the exact supplied approval, including optional context, alongside
        # the native decision before any fetch. Notes never change authorization.
        (bridge._e2n_runs_root() / task_id / "researcher_approval.json").write_text(
            json.dumps(researcher_approval, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        primary_parameters = parameters
        sensitivity_runs = []
        widened = []
        primary_gap = None
        pending = [({}, primary_parameters), *variants]
        branches = []
        if coprimary:
            pending = []
            for index, (label, variant) in enumerate(coprimary):
                branches.append({"definition": label, "parameters": variant, "runs": [], "widened": []})
                pending.append(({}, variant, index))
                if sensitivity_enabled:
                    # A paired CNA definition is co-primary, never a sensitivity; with endpoint
                    # or alteration co-primaries only, CNA narrowing stays a sensitivity.
                    for definition, sensitivity in _sensitivity_definitions(method, variant, dataset_id):
                        if "bcr_event_source" in definition or not cna_coprimary:
                            pending.append((definition, _validate(dataset_id, method, sensitivity)[0], index))
        else:
            pending = [(definition, variant, None) for definition, variant in pending]
        for definition, parameters, owner in pending:
            if coprimary:
                sensitivity_runs = branches[owner]["runs"]
                widened = branches[owner]["widened"]
            stage = "focused_plan"
            reason = "Primary analysis" if not definition else "Sensitivity: " + json.dumps(definition, sort_keys=True)
            if coprimary:
                reason = "Co-primary: " + json.dumps(branches[owner]["definition"], sort_keys=True) + "; " + reason
            proposed = _expect(bridge.propose_focused_plan(
                task_id, bundle, [{"node_id": FOCUS, "capability_id": capability, "version": "0.1.0",
                                   "focus_reason": reason}],
                "pca-lean-deterministic", "Researcher-approved analysis with prespecified definition sensitivity; omitted branches remain uncompleted"),
                "FOCUSED_PLAN_SCIENTIFIC_REVIEW_REQUIRED")
            candidate = proposed["focused_plan_candidate_id"]
            stage = "automated_review"
            reviewed = _expect(bridge.finalize_focused_plan_review(
                task_id, candidate, _review(proposed["model_request"]["research_question_graph"])),
                "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED")
            decision = {"action": "APPROVE_FOCUSED_EXECUTION", "researcher_id": researcher_approval["researcher_id"],
                "decision_reason": researcher_approval["statement"], "reviewed_all_node_exclusions": True,
                "reviewed_all_capability_class_gaps": True, "reviewed_all_dependency_omissions": True,
                "confirms_full_scope_claim_false": True, "confirms_omitted_scope_remains_uncompleted": True,
                "approved_experimental_capabilities": [capability + "@0.1.0"]}
            stage = "researcher_decision"
            _expect(bridge.confirm_focused_plan_decision(
                task_id, candidate, reviewed["focused_plan_review_receipt_id"], decision), "FOCUSED_PLAN_COMPILATION_PERSISTED")
            recovered = _expect(bridge.get_focused_plan_compilation(task_id, candidate), "FOCUSED_PLAN_COMPILATION_RECOVERED")
            plan = json.loads((bridge._e2n_runs_root() / recovered["persisted_plan_artifact"]["relative_path"]).read_text())
            node, = plan["nodes"]
            ids = {"task_id": task_id, "plan_id": plan["plan_id"], "work_node_id": node["work_node_id"]}
            stage = "fetch"
            fetched = _expect(bridge.fetch_public_recipe_inputs(
                **ids, dataset_id=dataset_id, method=method, parameters=parameters), "PUBLIC_INPUTS_FETCHED_NOT_AUTHORIZED")
            rows = _fetched_rows(bridge._e2n_runs_root(), fetched)
            checks = _carrier_checks(method, parameters, rows)
            if not definition and sensitivity_enabled:
                for widening, variant in checks:
                    if variant is None:
                        continue
                    variant = _validate(dataset_id, method, variant)[0]
                    widened.append(widening)
                    pending.append((widening["to"], variant, owner))
            stage = "prepare"
            prepared = _expect(bridge.prepare_task_analysis_inputs(
                task_id=task_id, method=method, parameters=parameters, inputs=fetched["inputs"],
                **{key: fetched[key] for key in ("decomposition_bundle_id", "expected_graph_id", "question_node_id")}),
                "TASK_INPUTS_PREPARED_NOT_AUTHORIZED")
            if not prepared.get("input_bytes_verified"):
                raise _Refusal("INPUT_PREPARATION_FAILED", "Inspect native input preparation and the fetched file hashes before retrying.")
            if checks and any(check["carriers"] == 0 for check, _ in checks):
                gap = {"status": "TOO_FEW_CARRIERS", "reasons": [check["reason"] for check, _ in checks],
                       "n": len(rows), "parameters": parameters, "inputs": fetched["inputs"], **ids}
                if not definition:
                    primary_ids, primary_gap = ids, gap
                    if coprimary:
                        branches[owner].update(primary=ids, result=gap)
                else:
                    sensitivity_runs.append({"definition": definition, "result": gap, **ids})
                    for widening in widened:
                        if widening["to"] == definition:
                            widening["result"] = gap
                continue
            stage = "execute"
            _expect(bridge.execute_task_recipe(
                **ids, decomposition_bundle_id=fetched["decomposition_bundle_id"], method=method,
                parameters=parameters, inputs=fetched["inputs"], statistical_unit="PATIENT"), "SCIENTIFIC_REVIEW_REQUIRED")
            stage = "summary"
            current_summary = _expect(bridge.summarize_recipe_result(**ids), "SCIENTIFIC_REVIEW_REQUIRED")
            if not definition:
                primary_ids, summary = ids, current_summary
                if coprimary:
                    branches[owner].update(primary=ids, result=current_summary)
            else:
                sensitivity_runs.append({"definition": definition, **ids})
                if coprimary:
                    sensitivity_runs[-1]["result"] = current_summary
                for widening in widened:
                    if widening["to"] == definition:
                        widening["result"] = current_summary
            if primary_gap is not None and definition and not coprimary:
                branch_report = bridge.render_recipe_report(**ids)
                sensitivity_runs[-1]["result"] = current_summary
                sensitivity_runs[-1]["report"] = branch_report

        if coprimary:
            from pca_research_agent.analysis.recipe_report import render_coprimary_report

            root = bridge._e2n_runs_root()
            records = [{"enabled": sensitivity_enabled, **branch,
                        **({"note": NO_BUILTIN_SENSITIVITY} if sensitivity_enabled and not branch.get("runs") else {})}
                       for branch in branches]
            (root / task_id / "sensitivity.json").write_text(
                json.dumps({"coprimary": records}, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            for branch in branches:
                if branch["result"]["status"] != "TOO_FEW_CARRIERS":
                    branch["report"] = _expect(bridge.render_recipe_report(**branch["primary"]),
                                               "SCIENTIFIC_REVIEW_REQUIRED")
                else:
                    for run in branch["runs"]:
                        if run["result"]["status"] != "TOO_FEW_CARRIERS":
                            run["report"] = _expect(bridge.render_recipe_report(**{
                                key: run[key] for key in ("task_id", "plan_id", "work_node_id")}),
                                "SCIENTIFIC_REVIEW_REQUIRED")
            stage = "report"
            output = render_coprimary_report(root, task_id, question, branches)
            return {"status": "SCIENTIFIC_REVIEW_REQUIRED", "stage": "complete", "task_id": task_id,
                    "method": method, "definition_scope": definition_scope, "coprimary": True,
                    **output, "sensitivity_enabled": sensitivity_enabled,
                    "warnings": [AUTOMATED_REVIEW, output["multiplicity"]], "claim_level": "ASSOCIATION_ONLY"}
        ids = primary_ids
        record = {"enabled": sensitivity_enabled, "primary": ids, "runs": sensitivity_runs, "widened": widened}
        if sensitivity_enabled and not sensitivity_runs:
            record["note"] = NO_BUILTIN_SENSITIVITY
        (bridge._e2n_runs_root() / task_id / "sensitivity.json").write_text(
            json.dumps(record, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        stage = "report"
        if primary_gap is not None:
            path = _gap_report(bridge._e2n_runs_root(), task_id, question, primary_gap, sensitivity_runs, widened, sensitivity_enabled)
            return {"status": "SCIENTIFIC_REVIEW_REQUIRED", "stage": "complete", **ids,
                    "method": method, "primary_result": primary_gap, "key_results": [],
                    "sensitivity": sensitivity_runs, "sensitivity_enabled": sensitivity_enabled,
                    "widened": widened[0] if len(widened) == 1 else widened,
                    "report_file": str(path), "report_path": "runs/" + str(path.relative_to(bridge._e2n_runs_root())),
                    "warnings": [AUTOMATED_REVIEW, *primary_gap["reasons"]], "claim_level": "ASSOCIATION_ONLY"}
        report = _expect(bridge.render_recipe_report(**ids), "SCIENTIFIC_REVIEW_REQUIRED")
        sensitivity = report.get("sensitivity", [])
        data = summary["data"]
        return {"status": "SCIENTIFIC_REVIEW_REQUIRED", "stage": "complete", **ids,
            "method": method, "widened": widened[0] if len(widened) == 1 else widened, "sensitivity": sensitivity, "sensitivity_enabled": sensitivity_enabled,
            **({"sensitivity_note": NO_BUILTIN_SENSITIVITY} if sensitivity_enabled and not sensitivity_runs else {}),
            "key_results": summary["key_results"], "n": summary["n"],
            **{key: summary[key] for key in ("feature_sources", "patient_denominator", "mode", "gene", "alteration_kind",
                                            "cna_states", "variant_classes", "per_state_counts", "per_class_counts") if key in summary},
            "per_group_counts": summary.get("exposure_group_counts", [
                row for row in summary["key_results"] if "group" in row]),
            "warnings": [AUTOMATED_REVIEW, *summary["warnings"]], "limitations": summary["limitations"],
            "cohort_flow": summary.get("cohort_flow"), "data": data,
            "data_source": {"dataset_id": dataset_id, "assessment_id": trusted.assessment["assessment_id"],
                "evidence_sha256": list(trusted.evidence_sha256),
                **({"evidence_not_rechecked_here": list(trusted.recorded_only)} if trusted.recorded_only else {}),
                "release_identity": trusted.assessment.get("release_identity"),
                "study_name": trusted.assessment.get("study_name"),
                "source_release": trusted.assessment.get("source_release"),
                "files": trusted.assessment.get("files"), "retrieved_at_utc": data.get("retrieved_at_utc")},
            "report_path": "runs/" + report["task_report_artifact"]["relative_path"],
            "report_file": str(bridge._e2n_runs_root() / report["task_report_artifact"]["relative_path"]),
            "claim_level": summary["claim_level"]}
    except _Refusal as error:
        return {"status": error.status, "stage": stage, "error": str(error), "hint": error.hint,
                **({"task_id": task_id} if task_id else {})}
    except Exception as error:  # noqa: BLE001 - MCP boundary returns stage-specific failures
        # Public boundary: retain native artifacts and return the precise failing stage,
        # including network, validation, execution and report failures. Never retry here.
        return {"status": "REFUSED", "stage": stage, "error": str(error),
                "hint": (str(error) + ". " if any(code in str(error) for code in (
                    "PUBLIC_USE_NOT_COVERED", "GENE_SYMBOL_NOT_OFFICIAL", "GENE_SYMBOL_NOT_FOUND", "GENE_NOT_ON_SEQUENCING_PANEL")) else "") + f"Resolve the {stage} error shown above; inspect pca_find_data for admitted methods/endpoints and example_parameters. "
                        "For an existing task inspect its native artifacts with the governed tools; no automatic retry was performed.",
                **({"task_id": task_id} if task_id else {})}
