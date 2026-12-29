"""Parameterized kernel preparation; deliberately not a public-data executor."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from pca_research_agent.contract_errors import key_error, schema_error
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

RECIPES = {
    "cohort_selection": {
        "inputs": ["metadata"], "parameters": ["filters", "unit"],
        "tool": "r.base", "outputs": ["selected_metadata.tsv", "selection_audit.tsv"],
        "limits": "Filters existing metadata only; does not establish patient independence or download data.",
    },
    "genomic_association": {
        "inputs": ["table"], "parameters": ["feature_a", "feature_b"],
        "tool": "r.base", "outputs": ["contingency.tsv", "association.tsv"],
        "limits": "Two prespecified binary assayed features; one row per patient; no causal or exclusivity-mechanism claim.",
    },
    "survival_cox": {
        "inputs": ["table"],
        "parameters": ["time", "event", "exposure", "covariates", "endpoint", "time_unit", "time_origin", "competing_events"],
        "tool": "r.survival", "outputs": ["cox.tsv", "ph_diagnostics.tsv", "cox_model.rds"],
        "limits": "Baseline Cox association only; no repeated patients, competing risks, prediction model or data-driven cutoff.",
    },
    "differential_expression": {
        "inputs": ["counts", "metadata"],
        "parameters": ["condition", "reference", "contrast", "covariates", "pair_by", "alpha"],
        "tool": "r.DESeq2",
        "outputs": ["differential_expression.tsv", "rank_statistics.tsv", "normalization.tsv"],
        "limits": "Integer counts; two specified groups; independent patients or complete patient-blocked pairs; unshrunk LFC explicitly labeled.",
    },
    "preranked_enrichment": {
        "inputs": ["ranks", "gene_sets"],
        "parameters": ["min_size", "max_size", "gene_set_release", "rank_definition"],
        "tool": "r.fgsea", "outputs": ["enrichment.tsv", "gene_set_overlap.tsv"],
        "limits": "Unique gene IDs, signed finite ranks and explicit gene sets; no automatic ID conversion or pathway-activity claim.",
    },
    "single_cell_preprocess": {
        "inputs": ["counts", "metadata"],
        "parameters": ["min_features", "max_features", "max_mt_percent", "mitochondrial_genes", "n_features", "n_pcs", "doublet_review", "ambient_review"],
        "tool": "r.Seurat", "outputs": ["cell_qc.tsv", "cell_pca.tsv", "cells_per_sample.tsv", "preprocessed_seurat.rds"],
        "limits": "Explicit tissue-specific QC, LogNormalize, HVG and PCA only; upstream doublet/ambient review required. No annotation or donor-level inference.",
    },
}


def parameter_schema(method: str) -> dict:
    """Describe only supported kernel inputs; never infer a scientific design."""
    column = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]*$"}
    text = {"type": "string", "minLength": 1, "pattern": "\\S"}
    columns = {"type": "array", "items": column, "uniqueItems": True}
    gene = {"type": "string", "pattern": "^[A-Z][A-Z0-9]{0,29}$"}
    variants = {"oneOf": [{"const": "non_silent"},
                {"type": "array", "minItems": 1, "uniqueItems": True,
                 "items": {"type": "string", "pattern": "^[A-Za-z0-9_'-]+$"}}]}
    states = {"type": "array", "minItems": 1, "uniqueItems": True,
              "items": {"enum": ["-2", "-1", "0", "1", "2"]}}
    genomic_source = {"oneOf": [
        {"type": "object", "additionalProperties": False,
         "required": ["kind", "gene", *required],
         "properties": {"kind": {"const": kind}, "gene": gene, **extra}}
        for kind, required, extra in [
            ("mutation", ["variant_classes"], {"variant_classes": variants}),
            ("cna", [], {}),
            ("alteration", ["variant_classes", "cna_states"],
             {"variant_classes": variants, "cna_states": states})]]}
    # Pair features share survival's source grammar, with explicit CNA carrier states.
    carrier_source = json.loads(json.dumps(genomic_source))
    cna_source = carrier_source["oneOf"][1]
    cna_source["properties"]["cna_states"] = states
    cna_source["required"].append("cna_states")
    fields = {
        "cohort_selection": {
            "unit": {"enum": ["patient_id", "sample_id"]},
            "filters": {"type": "object", "minProperties": 1,
                        "propertyNames": text,
                        "additionalProperties": {"type": "array", "minItems": 1,
                                                 "uniqueItems": True,
                                                 "items": {"type": ["string", "number", "boolean"]}}},
        },
        "genomic_association": {
            "mode": {"enum": ["gene_pair", "gene_by_group", "gene_frequency"]},
            "kind": {"enum": ["mutation", "cna", "alteration"]},
            "cna_states": states,
            "feature_a": text, "feature_b": text,
            "feature_a_source": carrier_source, "feature_b_source": carrier_source,
            "gene": {"type": "string", "pattern": "^[A-Z][A-Z0-9]{0,29}$"},
            "group_column": column,
            "group_map": {"type": "object", "minProperties": 1, "propertyNames": text,
                          "additionalProperties": {"type": "array", "minItems": 1,
                                                   "uniqueItems": True, "items": text}},
            "groups": {"type": "array", "minItems": 1, "uniqueItems": True, "items": text},
            "variant_classes": {"oneOf": [
                {"const": "non_silent"},
                {"type": "array", "minItems": 1, "uniqueItems": True,
                 "items": {"type": "string", "pattern": "^[A-Za-z0-9_'-]+$"}},
            ]},
        },
        "survival_cox": {
            "time": column, "event": column, "exposure": column, "covariates": columns,
            "endpoint": text, "time_unit": text, "time_origin": text,
            "bcr_event_source": {"enum": ["patient_and_follow_up", "patient_table_only"],
                                 "default": "patient_and_follow_up"},
            "competing_events": {"const": False, "type": "boolean"},
            # "expression": a GEO cohort's z-scored gene expression (D-269), survival only.
            "exposure_source": {"oneOf": [{"const": "clinical"}, genomic_source, {
                "type": "object", "additionalProperties": False, "required": ["kind", "gene"],
                "properties": {"kind": {"const": "expression"}, "gene": gene}}]},
            "exposure_groups": {"oneOf": [
                {"type": "object", "additionalProperties": False,
                 "required": ["kind", "reference", "groups"],
                 "properties": {"kind": {"const": "map"}, "reference": text,
                                "groups": {"type": "object", "minProperties": 2,
                                           "maxProperties": 4, "propertyNames": text,
                                           "additionalProperties": {"type": "array", "minItems": 1,
                                                                    "uniqueItems": True,
                                                                    "items": {"type": "string"}}}}},
                {"type": "object", "additionalProperties": False,
                 "required": ["kind", "cut", "above_label", "at_or_below_label", "reference"],
                 "properties": {"kind": {"const": "threshold"}, "cut": {"type": "number"},
                                "above_label": text, "at_or_below_label": text,
                                "reference": text}},
            ]},
        },
        "differential_expression": {
            "condition": column, "reference": text, "contrast": text,
            "covariates": columns, "pair_by": {"enum": [None, "patient_id"]},
            "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        },
        "preranked_enrichment": {
            "min_size": {"type": "integer", "minimum": 1},
            "max_size": {"type": "integer", "minimum": 1},
            "gene_set_release": text, "rank_definition": text,
        },
        "single_cell_preprocess": {
            "min_features": {"type": "integer", "minimum": 1},
            "max_features": {"type": "integer", "minimum": 1},
            "max_mt_percent": {"type": "number", "minimum": 0, "maximum": 100},
            "mitochondrial_genes": {"type": "array", "items": text,
                                    "uniqueItems": True, "minItems": 1},
            "n_features": {"type": "integer", "minimum": 3},
            "n_pcs": {"type": "integer", "minimum": 2},
            "doublet_review": {"enum": ["REVIEWED", "NOT_APPLICABLE"]},
            "ambient_review": {"enum": ["REVIEWED", "NOT_APPLICABLE"]},
        },
    }
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object", "properties": fields[method],
            "required": RECIPES[method]["parameters"], "additionalProperties": False}
    if method == "genomic_association":
        schema["required"] = []
        schema["if"] = {"properties": {"mode": {"const": "gene_by_group"}}, "required": ["mode"]}
        schema["then"] = {"required": ["gene", "group_column"],
                          "properties": {"feature_a": False, "feature_b": False,
                                         "feature_a_source": False, "feature_b_source": False},
                          "not": {"required": ["groups", "group_map"]},
                          "allOf": [{"if": {"properties": {"kind": {"enum": ["cna", "alteration"]}},
                                            "required": ["kind"]},
                                     "then": {"required": ["cna_states"]},
                                     "else": {"properties": {"cna_states": False}}},
                                    {"if": {"properties": {"kind": {"const": "cna"}}, "required": ["kind"]},
                                     "then": {"properties": {"variant_classes": False}}}]}
        schema["else"] = {"required": ["feature_a", "feature_b"],
                          "properties": {"gene": False, "group_column": False, "groups": False, "group_map": False, "kind": False, "cna_states": False}}
        legacy = {key: schema.pop(key) for key in ("if", "then", "else")}
        schema["properties"]["cna_states"] = {**states, "items": {"enum": ["-2", "-1", "0", "1", "2", -2, -1, 0, 1, 2]}}
        schema["if"] = {"properties": {"mode": {"const": "gene_frequency"}}, "required": ["mode"]}
        schema["then"] = {
            "required": ["gene", "kind"],
            "properties": {key: False for key in ("groups", "group_map", "group_column",
                           "feature_a", "feature_b", "feature_a_source", "feature_b_source")},
            "allOf": [{"if": {"properties": {"kind": {"enum": ["cna", "alteration"]}}, "required": ["kind"]},
                       "then": {"required": ["cna_states"]},
                       "else": {"properties": {"cna_states": False}}}]}
        schema["else"] = {**legacy, "properties": {"cna_states": states}}
    return schema


def _parameter_errors(method: str, parameters: dict, schema: dict) -> list[dict]:
    errors = [{"field": ".".join(map(str, error.absolute_path)), "message": schema_error(error)}
              for error in Draft202012Validator(
                  schema, format_checker=Draft202012Validator.FORMAT_CHECKER,
              ).iter_errors(parameters)
              if error.validator != "required"]
    if errors:  # Do not compare malformed values or coerce strings to numbers.
        return errors

    def distinct(names):
        values = [parameters[n] for n in names if n in parameters]
        if len(values) != len(set(values)):
            errors.append({"field": ",".join(names), "message": "Fields must be distinct"})

    if method == "genomic_association":
        if parameters.get("mode") == "gene_frequency":
            if parameters.get("kind") in {"cna", "alteration"} and not parameters.get("cna_states"):
                errors.append({"field": "cna_states", "message": "CNA carrier states required"})
            return errors
        grouped = parameters.get("mode", "gene_pair") == "gene_by_group"
        distinct(["gene", "group_column"] if grouped else ["feature_a", "feature_b"])
        forbidden = ["feature_a", "feature_b"] if grouped else ["gene", "group_column", "groups", "group_map"]
        for name in forbidden:
            if name in parameters:
                errors.append({"field": name, "message": "Parameter does not apply to this mode"})
        if not grouped and any(k in parameters for k in ("feature_a_source", "feature_b_source")):
            for feature in ("feature_a", "feature_b"):
                source = parameters.get(feature + "_source")
                if source is None:
                    errors.append({"field": feature + "_source", "message": "Declare sources for both features"})
                    continue
                if source["kind"] == "cna" and not source.get("cna_states"):
                    errors.append({"field": feature + "_source.cna_states", "message": "CNA carrier states required"})
                label = parameters.get(feature, "")
                if label and (not label.isascii() or not label[0].isalpha() or
                              not label.replace("_", "").isalnum() or label == "patient_id"):
                    errors.append({"field": feature, "message": "Feature label must be a column identifier other than patient_id"})
        if grouped:
            kind = parameters.get("kind", "mutation")
            if kind in {"cna", "alteration"} and not parameters.get("cna_states"):
                errors.append({"field": "cna_states", "message": "CNA carrier states required"})
            if kind == "cna" and "variant_classes" in parameters:
                errors.append({"field": "variant_classes", "message": "Not applicable to CNA"})
            if kind == "mutation" and "cna_states" in parameters:
                errors.append({"field": "cna_states", "message": "Not applicable to mutation"})
            if kind in {"cna", "alteration"} and parameters.get("group_column") in {
                    parameters.get("gene", "") + "_ALTERED", parameters.get("gene", "") + "_CNA"}:
                errors.append({"field": "group_column", "message": "Group cannot be the derived carrier column"})
        if grouped and "group_map" in parameters:
            raw = [v for values in parameters["group_map"].values() for v in values]
            if len(raw) != len(set(raw)):
                errors.append({"field": "group_map", "message": "Raw values overlap"})
        if grouped and parameters.get("group_column") == "patient_id":
            errors.append({"field": "group_column", "message": "Patient ID is not a clinical attribute"})
    elif method == "survival_cox":
        source = parameters.get("exposure_source", "clinical")
        if isinstance(source, dict):
            suffix = {"mutation": "_MUTATED", "cna": "_CNA", "alteration": "_ALTERED",
                      "expression": "_EXPR_Z"}[source["kind"]]
            if parameters.get("exposure") != source["gene"] + suffix:
                errors.append({"field": "exposure", "message": "Exposure must be <GENE>" + suffix})
        grouping = parameters.get("exposure_groups")
        if grouping:
            if grouping["kind"] == "map":
                labels = list(grouping["groups"])
                raw = [value for values in grouping["groups"].values() for value in values]
                if len(raw) != len(set(raw)):
                    errors.append({"field": "exposure_groups.groups", "message": "Raw values overlap"})
            else:
                labels = [grouping["above_label"], grouping["at_or_below_label"]]
            if not 2 <= len(set(labels)) <= 4 or grouping["reference"] not in labels:
                errors.append({"field": "exposure_groups", "message": "Two to four distinct labels and a declared reference required"})
        names = ["time", "event", "exposure"]
        distinct(names)
        if set(parameters.get("covariates", [])) & {parameters[n] for n in names if n in parameters}:
            errors.append({"field": "covariates", "message": "Cannot repeat time, event or exposure"})
    elif method == "differential_expression":
        distinct(["reference", "contrast"])
        terms = parameters.get("covariates", [])
        if parameters.get("condition") in terms or (
            parameters.get("pair_by") == "patient_id" and
            ("patient_id" in terms or parameters.get("condition") == "patient_id")
        ):
            errors.append({"field": "covariates", "message": "Duplicate condition or patient block"})
    for low, high in (("min_size", "max_size"), ("min_features", "max_features")):
        if low in parameters and high in parameters and parameters[low] > parameters[high]:
            errors.append({"field": high, "message": f"Must be at least {low}"})
    if "n_pcs" in parameters and "n_features" in parameters and parameters["n_pcs"] >= parameters["n_features"]:
        errors.append({"field": "n_pcs", "message": "Must be less than n_features"})
    return errors


def prepare_recipe(method: str, parameters: dict) -> dict:
    if method not in RECIPES:
        raise ValueError(f"Unknown recipe method; allowed values: {sorted(RECIPES)}; "
                         "do not substitute a fixed-gene workflow")
    if not isinstance(parameters, dict):
        raise TypeError("parameters must be an object")
    recipe = RECIPES[method]
    required = recipe["parameters"]
    if method == "genomic_association" and parameters.get("mode") == "gene_by_group":
        required = ["gene", "group_column"]
    if method == "genomic_association" and parameters.get("mode") == "gene_frequency":
        required = ["gene", "kind"]
    missing = sorted(set(required) - parameters.keys())
    extra = sorted(parameters.keys() - set(parameter_schema(method)["properties"]))
    if extra:
        raise ValueError(key_error("Unknown parameters", parameters, required,
                                   set(parameter_schema(method)["properties"]) - set(required)))
    # Detach caller-owned values; reject non-JSON/nonfinite parameters before hashing.
    content = canonical_json_bytes(parameters, error_type=ValueError,
                                   error_message="Parameters must be finite JSON values")
    parameters = json.loads(content)
    schema = parameter_schema(method)
    errors = _parameter_errors(method, parameters, schema)
    script = Path(__file__).parent / "r" / "first_release.R"
    script_hash = hashlib.sha256(script.read_bytes()).hexdigest()
    identity = {"method": method, "parameters": parameters, "parameter_schema": schema,
                "script_sha256": script_hash}
    request_hash = hashlib.sha256(canonical_json_bytes(
        identity, error_type=ValueError, error_message="Invalid recipe identity")).hexdigest()
    return {
        "status": "INVALID_PARAMETERS" if errors else "PARAMETERS_REQUIRED" if missing else "RECIPE_PREPARED_NOT_AUTHORIZED",
        "method": method, "parameters": parameters, "missing_parameters": missing,
        "parameter_schema": schema, "parameter_errors": errors,
        "recipe_sha256": request_hash if not errors and not missing else None,
        "input_data_validated": False,
        "input_roles": recipe["inputs"], "tool_id": recipe["tool"],
        "expected_outputs": [*recipe["outputs"], "result.json", "sessionInfo.txt"],
        "script_path": str(script), "script_sha256": script_hash,
        "execution_authorized": False, "native_capability_registered": False,
        "limits": recipe["limits"],
        "next_action": "Review parameter values and actual input design/units. Public data "
        "need verified DatasetPassport and a task-bound native adapter before invocation. "
        "This preparation does not read input tables, attest metadata or execute the script.",
    }
