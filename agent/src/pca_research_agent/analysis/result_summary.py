"""Read-only summaries of native recipe output artifacts; no statistical fitting."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from pca_research_agent.analysis.recipes import RECIPES
from pca_research_agent.planning.runtime import WorkNodeEventType


def _count(value, unit, denominator, population):
    return {"value": value, "unit": unit, "denominator": denominator,
            "population": population, "label": f"n = {value if value is not None else 'unavailable'} {unit}"}


def _number(value):
    if value in (None, "NA", "NaN", ""):
        return None
    number = float(value)
    # Preserve infinite estimates as explicit strings, not invalid JSON numbers.
    return number if math.isfinite(number) else str(value)


def _flag(value):
    if value not in ("TRUE", "FALSE"):
        raise ValueError("Invalid kernel boolean")
    return value == "TRUE"


@contextmanager
def verified_recipe_result(root, runtime, task_id, plan_id, work_node_id):
    """Hold native history locked while resolving and verifying recorded outputs."""
    root = Path(root).resolve()
    with runtime.read_locked_history(task_id=task_id, plan_id=plan_id) as (plan, state, events):
        state.node(work_node_id)  # Reject nodes outside this native plan.
        successes = [event for event in events if event.work_node_id == work_node_id
                     and event.event_type is WorkNodeEventType.EXECUTION_SUCCEEDED]
        if not successes:
            raise ValueError("No recorded recipe result for this WorkNode")
        reference = successes[-1].artifact
        path = (root / reference.relative_path).resolve()
        if not path.is_relative_to(root / task_id):
            raise ValueError("Stage manifest outside task")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != reference.sha256:
            raise ValueError("Stage manifest hash mismatch")
        manifest = json.loads(data)
        node = next(n for n in plan.nodes if n.work_node_id == work_node_id)
        if (manifest.get("schema_version") != "recipe_stage_manifest.v1"
                or manifest.get("task_id") != task_id
                or manifest.get("plan_context", {}).get("plan_id") != plan_id
                or manifest["plan_context"].get("work_node_id") != work_node_id
                or manifest.get("workflow_id") != node.capability_id
                or manifest.get("method") not in RECIPES
                or manifest["workflow_id"] != "pca.recipe." + manifest["method"]):
            raise ValueError("Recorded stage is not this node's recipe result")
        outputs = manifest["outputs"]
        expected = set(RECIPES[manifest["method"]]["outputs"]) | {"result.json"}
        if not expected <= outputs.keys():
            raise ValueError("Missing recorded kernel outputs")
        directory = path.parent / "outputs"
        contents = {}
        for name, digest in outputs.items():
            target = (directory / name).resolve()
            if Path(name).is_absolute() or not target.is_relative_to(directory.resolve()):
                raise ValueError("Output path outside kernel directory")
            # Binary model files are verified too, but never deserialized.
            checksum = hashlib.sha256()
            chunks = [] if name in expected and not name.endswith(".rds") else None
            with target.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
                    if chunks is not None:
                        chunks.append(chunk)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Output hash mismatch: {name}")
            if chunks is not None:
                contents[name] = b"".join(chunks)
        yield manifest, directory, contents


def summarize_recipe_result(root, runtime, task_id, plan_id, work_node_id):
    """Resolve the stage artifact exclusively from verified native history."""
    with verified_recipe_result(root, runtime, task_id, plan_id, work_node_id) as loaded:
        manifest, directory, contents = loaded
        return summarize_loaded(root, manifest, directory, contents)


def _list_parameters(parameters):
    """R auto-unboxes length-1 vectors in result.json; restore list-valued fields."""
    parameters = dict(parameters)
    for key in ("covariates", "filters"):
        if isinstance(parameters.get(key), str):
            parameters[key] = [parameters[key]]
    return parameters


def _summarize(method, contents, outputs):
    result = json.loads(contents["result.json"])
    if result.get("method") != method or result.get("status") != "SCIENTIFIC_REVIEW_REQUIRED":
        raise ValueError("Kernel result identity/status mismatch")
    warnings = result.get("warnings", [])
    if isinstance(warnings, str):  # R auto-unboxes a single warning
        warnings = [warnings]
    if isinstance(warnings, str):  # jsonlite auto_unbox for a single R warning
        warnings = [warnings]
    if not isinstance(warnings, list) or any(not isinstance(w, str) for w in warnings):
        raise ValueError("Invalid kernel warnings")
    warnings = list(warnings)
    n, rows = {}, []
    parameters = _list_parameters(result.get("parameters", {}))
    comparison = {}

    def table(name):
        return list(csv.DictReader(io.StringIO(contents[name].decode("utf-8")), delimiter="\t"))

    def total(key, unit, population):
        value = result[key]
        n[key] = _count(value, unit, value, population)
        return value

    if method == "cohort_selection":
        audit = table("selection_audit.tsv")
        selected = table("selected_metadata.tsv")
        kept = sum(_flag(row["selected"]) for row in audit)
        patient_only = bool(audit) and "patient_id" in audit[0] and "sample_id" not in audit[0]
        unit = "patients" if patient_only else "samples"
        if patient_only:
            n["selected_patients"] = _count(kept, "patients", len(audit), "input patients")
            n["excluded_patients"] = _count(len(audit) - kept, "patients", len(audit), "input patients")
        else:
            n["selected_samples"] = _count(kept, "samples", len(audit), "input samples")
            n["excluded_samples"] = _count(len(audit) - kept, "samples", len(audit), "input samples")
            n["selected_patients"] = _count(len({r["patient_id"] for r in selected}),
                                               "patients", None, "input patients not recorded")
            n["excluded_patients"] = _count(None, "patients", None, "input patients not recorded")
            warnings.append("Excluded patient counts and input patient denominator are unavailable: "
                            "selection_audit.tsv records sample_id only.")
        reasons = Counter(reason for row in audit if not _flag(row["selected"])
                          for reason in row["reason"].split(";") if reason)
        rows = [{"exclusion_reason": reason,
                 "n": _count(count, unit, len(audit) - kept, "excluded " + unit)}
                for reason, count in sorted(reasons.items())]
    elif method == "genomic_association":
        patients = total("n_patients", "patients", "analyzed patients")
        if parameters.get("mode") == "gene_frequency":
            comparison.update(mode="gene_frequency", gene=parameters["gene"],
                              alteration_kind=parameters["kind"],
                              cna_states=parameters.get("cna_states"),
                              variant_classes=parameters.get("variant_classes", "non_silent"),
                              patient_denominator="Primary-tumor patients assayed for the requested kind; "
                              "CNA requires a gene call, mutation requires sequencing, alteration requires both.")
            rows = [{**result["frequency"], "n": n["n_patients"]}]
            comparison["per_state_counts"] = [
                {"state": int(row["label"]), "n": int(row["n"])}
                for row in table("contingency.tsv") if row["category"] == "cna_state"]
            comparison["per_class_counts"] = [
                {"variant_class": row["label"], "n": int(row["n"])}
                for row in table("contingency.tsv") if row["category"] == "mutation_class"]
        elif parameters.get("mode") == "gene_by_group":
            comparison.update(mode="gene_by_group", gene=parameters["gene"],
                              group_column=parameters["group_column"], comparison=result["comparison"],
                              alteration_kind=parameters.get("kind", "mutation"))
            if "group_map" in parameters:
                comparison["group_map"] = parameters["group_map"]
            rows = [{"group": row["group"], "n": _count(int(row["n"]), "patients", patients, "analyzed patients"),
                     "carriers": int(row["carriers"]), "proportion": _number(row["proportion"]),
                     "ci_low": _number(row["ci_low"]), "ci_high": _number(row["ci_high"])}
                    for row in table("contingency.tsv")]
        else:
            comparison["comparison"] = (
                f"feature_a `{parameters['feature_a']}` (1 vs 0) and "
                f"feature_b `{parameters['feature_b']}` (1 vs 0); "
                "OR > 1 means co-occurrence beyond independence "
                "(2×2 rows = feature_a 1, 0; columns = feature_b 1, 0)"
            )
            denominator = "patients with calls for both features"
            if "feature_a_source" in parameters:
                comparison["feature_sources"] = {
                    key: parameters[key + "_source"] for key in ("feature_a", "feature_b")}
                comparison["patient_denominator"] = denominator
            rows = [{"feature_a": row["feature_a"], "feature_b": row["feature_b"],
                     "n": _count(int(row["n"]), "patients", patients, denominator
                                 if "feature_a_source" in parameters else "analyzed patients")}
                    for row in table("contingency.tsv")]
        rows += [{"odds_ratio": _number(row["odds_ratio"]),
                  "ci_low": _number(row["ci_low"]), "ci_high": _number(row["ci_high"]),
                  "p_value": _number(row["p_value"]), "estimate_unit": "odds ratio",
                  "confidence_level": "95%", "n": n["n_patients"], **comparison}
                 for row in table("association.tsv")]
    elif method == "survival_cox":
        for key in ("exposure_grouping", "exposure_group_counts", "exposure_group_exclusions"):
            if key in result:
                comparison[key] = result[key]
        patients = total("n_patients", "patients", "analyzed patients")
        n["n_events"] = _count(result["n_events"], "events", patients, "analyzed patients")
        def hr_comparison(term):
            coding = result.get("exposure_coding", {}).get(term)
            exposure = parameters["exposure"]
            if coding is None:
                if result.get("exposure_coding") or term in parameters["covariates"]:
                    return "adjusted covariate"
                return f"exposure `{exposure}`: comparison unavailable in kernel outputs"
            if coding["kind"] in {"binary", "categorical"} and "exposure_grouping" in result:
                return f"{exposure}: {coding['level']} vs {coding['reference']}"
            if coding["kind"] in {"binary", "categorical"}:
                return (f"exposure `{exposure}` = {coding['level']} vs {coding['reference']} "
                        f"(reference {coding['reference']})")
            if coding["kind"] == "continuous":
                return f"exposure `{exposure}`: per 1-unit increase"
            return f"exposure `{exposure}`: comparison unavailable in kernel outputs"

        rows = [{"term": row["term"], "comparison": hr_comparison(row["term"]), "hr": _number(row["exp(coef)"]),
                 "ci_low": _number(row["ci_low"]), "ci_high": _number(row["ci_high"]),
                 "p_value": _number(row["Pr(>|z|)"]), "estimate_unit": "hazard ratio",
                 "confidence_level": "95%", "n": n["n_patients"]}
                for row in table("cox.tsv")]
        for row in rows:
            code = result.get("exposure_coding", {}).get(row["term"])
            if code and code["kind"] == "continuous":
                row["display_label"] = parameters["exposure"] + ", per 1-unit increase"
            elif code and code["kind"] in {"binary", "categorical"}:
                separator = ": " if "exposure_grouping" in result else ", "
                row["display_label"] = f"{parameters['exposure']}{separator}{code['level']} vs {code['reference']}"
            else:
                row["display_label"] = row["term"] + " (adjusted)"
        rows += [{"ph_term": row["term"], "p_value": _number(row["p"]),
                  "review_required": _number(row["p"]) is None or float(row["p"]) < 0.05,
                  "threshold": "p < 0.05", "n": n["n_patients"]}
                 for row in table("ph_diagnostics.tsv")]
        if "log_rank" in result:
            rows.append({"test": "Log-rank (KM)", **result["log_rank"], "n": n["n_patients"]})
        for flag in ("constant_hr_review_required", "low_information_review_required"):
            if result[flag]:
                warnings.append(flag)
    elif method in {"differential_expression", "preranked_enrichment"}:
        de = method == "differential_expression"
        data = table("differential_expression.tsv" if de else "enrichment.tsv")
        unit = "genes" if de else "pathways"
        alpha = result["parameters"]["alpha"] if de else 0.05
        n["tested"] = _count(len(data), unit, len(data), "kernel output rows")
        n["below_alpha"] = _count(sum(_number(r["padj"]) is not None
                                            and float(r["padj"]) < alpha for r in data),
                                  unit, len(data), "kernel output rows")
        valid = [r for r in data if _number(r["padj"]) is not None
                 and math.isfinite(float(r["padj"]))]
        fields = (["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"] if de
                  else ["NES", "pval", "padj"])
        rows = [{("gene_id" if de else "pathway"): row["gene_id" if de else "pathway"],
                 **{field: _number(row[field]) for field in fields},
                 "estimate_unit": "log2 fold change" if de else "normalized enrichment score",
                 "threshold": f"padj < {alpha}", "n": n["tested"]}
                for row in sorted(valid, key=lambda r: float(r["padj"]))[:10]]
        if de:
            comparison["comparison"] = (
                f"`{parameters['contrast']}` vs `{parameters['reference']}` on "
                f"`{parameters['condition']}`; positive log2FoldChange = higher in `{parameters['contrast']}`"
            )
            # jsonlite can serialize an R NULL parameter as an empty object.
            pair_by = parameters["pair_by"]
            if pair_by in ([], {}):
                pair_by = None
            comparison["paired"] = pair_by is not None
            comparison["pair_by"] = pair_by
            total("n_samples", "samples", "analyzed samples")
            total("n_patients", "patients", "analyzed patients")
            n["na_reasons"] = {reason: _count(count, "genes", len(data), "kernel output rows")
                              for reason, count in sorted(Counter(r["na_reason"] for r in data).items())}
            warnings.append("Genes tested counts all kernel rows, including unavailable p values; "
                            "see na_reasons. Log2 fold changes are unshrunk estimates.")
        else:
            comparison["comparison"] = (
                f"rank_definition = `{parameters['rank_definition']}`; "
                "positive NES = enrichment at the top of the ranking as defined "
                "(highest rank statistic first)"
            )
            total("n_ranked_genes", "genes", "ranked gene universe")
    elif method == "single_cell_preprocess":
        qc = table("cell_qc.tsv")
        kept = sum(_flag(row["retained"]) for row in qc)
        n["input_cells"] = _count(len(qc), "cells", len(qc), "input cells")
        n["kept_cells"] = _count(kept, "cells", len(qc), "input cells")
        n["removed_cells"] = _count(len(qc) - kept, "cells", len(qc), "input cells")
        total("n_patients", "patients", "patients with retained cells")
        rows = [{"sample_id": row["sample_id"],
                 "n": _count(int(row["n_cells"]), "cells", kept, "all retained cells")}
                for row in table("cells_per_sample.tsv")]
        warnings.append("Cells per sample describes retained cells; removed cells per sample "
                        "are unavailable in kernel outputs.")
    limitations = RECIPES[method]["limits"]
    if method == "genomic_association" and parameters.get("mode") == "gene_by_group":
        # Descriptor text is version-locked; mode-specific limits are added here.
        limitations += (" Mode gene_by_group: group frequencies of one assayed gene are unadjusted "
                        "descriptive associations, not ancestry or causal effects.")
    if method == "genomic_association" and parameters.get("mode") == "gene_frequency":
        limitations = ("Single-gene descriptive frequency among assayed patients of the admitted cohort "
                       "(primary tumours unless the cohort's assessment states otherwise). "
                       "Two-sided 95% Wilson CI; no comparator or null hypothesis, so p is not applicable. "
                       "Mutation-class counts are patients carrying a selected class; classes may overlap. "
                       "Unassayed patients are excluded, never negative; no causal claim.")
    limitations += "".join(" " + warning for warning in warnings if warning.startswith(("FEW_EVENTS:", "SMALL_GROUPS:")))
    return {"status": "SCIENTIFIC_REVIEW_REQUIRED", "method": method, "n": n,
            "key_results": rows, **comparison, "warnings": warnings, "limitations": limitations,
            "outputs": dict(outputs), "claim_level": "ASSOCIATION_ONLY", "execution_authorized": False}


def verified_inputs(root, manifest, directory):
    """Resolve locations only from request; verify bytes against the stage manifest."""
    root = Path(root).resolve()
    locations = json.loads((directory.parent / "request.json").read_text())["inputs"]
    if set(locations) != set(manifest["inputs"]):
        raise ValueError("Bound input roles mismatch")
    paths = {}
    for role, digest in manifest["inputs"].items():
        path = Path(locations[role])
        if not path.is_absolute() or not path.resolve().is_relative_to(root / manifest["task_id"]):
            raise ValueError("Bound input path outside task")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Input hash mismatch: {role}")
        paths[role] = path.resolve()
    return paths



def _add_per_sd(summary, result, table_path, contents):
    """Rescale recorded Cox estimates using the verified complete-case sample SD."""
    continuous = {term for term, code in result.get("exposure_coding", {}).items()
                  if code["kind"] == "continuous"}
    if not continuous:
        return
    p = _list_parameters(result["parameters"])
    fields = [p["time"], p["event"], p["exposure"], *p["covariates"]]
    with table_path.open() as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if not set(fields) <= set(reader.fieldnames or []):
            raise ValueError("Missing model columns for exposure SD")
        values = [float(row[p["exposure"]]) for row in reader
                  if all(row[field] is not None and row[field].strip() not in {"", "NA", "NaN"}
                         for field in fields)]
    if len(values) < 2 or any(not math.isfinite(value) for value in values):
        raise ValueError("Sample SD requires at least two finite complete-case exposures")
    sd = statistics.stdev(values)
    coefficients = {row["term"]: row for row in
                    csv.DictReader(io.StringIO(contents["cox.tsv"].decode()), delimiter="\t")}
    additions = []
    for row in summary["key_results"]:
        if row.get("term") not in continuous:
            continue
        coef = coefficients[row["term"]].get("coef")
        def scaled(value, log_value=None):
            if value is None:
                return None
            exponent = float(log_value) * sd if log_value is not None else math.log(float(value)) * sd
            try:
                estimate = math.exp(exponent)
            except OverflowError:
                return "Inf"
            return estimate if math.isfinite(estimate) else "Inf"
        comparison = f"per 1 SD increase (SD = {sd:.3g}); sample SD"
        additions.append({**row, "comparison": comparison,
                          "display_label": p["exposure"] + ", " + comparison,
                          "hr": scaled(row["hr"], coef),
                          "ci_low": scaled(row["ci_low"]), "ci_high": scaled(row["ci_high"]),
                          "exposure_sd": sd, "sd_ddof": 1, "sd_n": len(values)})
    summary["key_results"].extend(additions)


def summarize_loaded(root, manifest, directory, contents):
    summary = _summarize(manifest["method"], contents, manifest["outputs"])
    paths = verified_inputs(root, manifest, directory)
    binding = manifest.get("admission_binding", {})
    if binding:
        from pca_research_agent.analysis.dataset_passport import _digest
        if _digest(binding) != manifest["admission_binding_sha256"]:
            raise ValueError("Admission binding hash mismatch")
    summary["data"] = {"inputs": binding.get("inputs", {}),
                       "statistical_unit": binding.get("statistical_unit", "unavailable"),
                       "retrieved_at_utc": "unavailable"}
    result = json.loads(contents["result.json"])
    if manifest["method"] == "survival_cox":
        _add_per_sd(summary, result, paths["table"], contents)
    if "events_per_coefficient" in result:
        summary["events_per_coefficient"] = result["events_per_coefficient"]
    method = manifest["method"]
    role = "table" if "table" in paths else "metadata" if "metadata" in paths else None
    if role is None:
        summary["limitations"] += " Cohort flow unavailable: no row-based cohort input table."
        return summary
    with paths[role].open() as stream:
        source = sum(1 for _ in csv.DictReader(stream, delimiter="\t"))
    unit = "patients" if method in {"survival_cox", "genomic_association"} else "samples"
    if method == "cohort_selection" and any(
            i.get("dataset_id") == "gdc_biotab:TCGA-PRAD" for i in binding.get("inputs", {}).values()):
        unit = "patients"
    excluded = list(result.get("exposure_group_exclusions", [])) if method == "survival_cox" else []
    if method == "genomic_association" and result.get("parameters", {}).get("mode") == "gene_by_group":
        excluded = list(result.get("group_exclusions", []))
    if method == "cohort_selection":
        count_unit = "samples" if "selected_samples" in summary["n"] else "patients"
        analyzed = summary["n"]["selected_" + count_unit]["value"]
        excluded = [{"reason": "kernel selection (any reason)",
                     "n": summary["n"]["excluded_" + count_unit]["value"]}]
    elif method == "single_cell_preprocess":
        unit = "cells"
        analyzed = summary["n"]["kept_cells"]["value"]
        excluded = [{"reason": "kernel QC (any reason)",
                     "n": summary["n"]["removed_cells"]["value"]}]
    else:
        analyzed = result.get("n_patients" if unit == "patients" else "n_samples")
    item = binding.get("inputs", {}).get(role, {})
    fetch_path = paths[role].parent / "fetch_manifest.json"
    public = item.get("source_type") == "PUBLIC_RELEASE" or (not binding and fetch_path.exists())
    if public:
        try:
            raw = fetch_path.read_bytes()
            fetch = json.loads(raw)
            recorded = manifest.get("fetch_manifest_artifact", {}).get("sha256")
            if recorded and hashlib.sha256(raw).hexdigest() != recorded:
                raise ValueError("fetch manifest hash mismatch")
            if fetch["inputs"][role]["artifact"]["sha256"] != manifest["inputs"][role]:
                raise ValueError("fetch manifest input hash mismatch")
            if fetch["row_counts"][role] != source:
                raise ValueError("fetch manifest row count mismatch")
            source = fetch["source_patient_count" if unit == "patients" else "source_sample_count"]
            nonprimary_samples = fetch.get("dropped_counts", {}).get("Non-primary sample excluded", 0)
            nonprimary_patients = source - fetch.get("primary_patient_count", source) if unit == "patients" else nonprimary_samples
            if nonprimary_patients:
                excluded = [{"reason": fetch.get("sample_exclusion_reason", "Outside the pinned sample selection"),
                             "n": nonprimary_patients}] + excluded
            drops = fetch["dropped_counts"]
            # missing:<column> are overlapping diagnostics, not additive exclusions.
            excluded = [{"reason": key, "n": drops[key]}
                        for key in ("not_assayed", "profiled_without_gene_call", "missing_required_values", "missing_group", "excluded_group",
                                    "BCR without date", "No follow-up time", "BCR status unknown", "Time <= 0",
                                    "Conflicting BCR records", "Not in linked cohort",
                                    "Endpoint time missing", "Endpoint status missing or not in the assessed values",
                                    "Expression value missing") if drops.get(key)] + excluded
            if source - sum(row["n"] for row in excluded) != analyzed:
                raise ValueError("fetch manifest cohort counts do not reconcile")
            summary["data"].update(retrieved_at_utc=fetch["retrieved_at_utc"],
                                   assessment_id=fetch.get("assessment_id", "unavailable"))
            for key in ("assessment_ids", "bcr_definition", "bcr_event_source", "derivation_counts", "linkage"):
                if key in fetch:
                    summary["data"][key] = fetch[key]
            for key in ("cna_exposure", "alteration_exposure", "cna_frequency", "alteration_frequency",
                        "expression_exposure", "endpoint_derivation"):
                if key in fetch:
                    summary["data"][key] = fetch[key]
            if method == "survival_cox" and fetch.get("mutation_exposure"):
                summary["data"]["mutation_exposure"] = fetch["mutation_exposure"]
            if method == "genomic_association" and fetch.get("mutation_frequency"):
                summary["data"]["mutation_frequency"] = fetch["mutation_frequency"]
            if not binding:
                summary["data"].update(inputs=fetch["inputs"], statistical_unit=unit)
            summary["missing_counts"] = {k: v for k, v in drops.items() if k.startswith("missing:")}
        except (OSError, ValueError, KeyError, TypeError) as error:
            summary["limitations"] += f" Cohort flow omitted: {error}."
            return summary
    elif item.get("source_type") != "LOCAL_RESEARCHER_TABLE":
        summary["limitations"] += " Cohort flow unavailable: input source type was not recorded."
        return summary
    summary["cohort_flow"] = {"source_n": {"value": source, "unit": unit},
                              "excluded": excluded, "analyzed_n": analyzed}
    if public and nonprimary_samples:
        # Neutral name: the pinned selection can drop primary tumours too (e.g. flat CNA profiles).
        summary["cohort_flow"]["pinned_selection_samples_excluded"] = nonprimary_samples
        summary["cohort_flow"]["sample_exclusion_reason"] = fetch.get("sample_exclusion_reason", "Outside the pinned sample selection")
    if public and fetch.get("sample_selection_controls"):
        # Assessment-stated cohort definition (e.g. SU2C mCRPC biopsies, 15 repeated-biopsy patients excluded).
        summary["cohort_flow"]["selection_controls"] = fetch["sample_selection_controls"]
        summary["limitations"] += " Cohort selection: " + " ".join(fetch["sample_selection_controls"])
    if method == "survival_cox":
        summary["cohort_flow"]["events"] = result["n_events"]
    return summary
