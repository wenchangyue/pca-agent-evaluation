"""Researcher-readable reports from verified recipe artifacts, without refitting."""

import base64
import copy
import hashlib
import json
import math
from html import escape
from pathlib import Path

from pca_research_agent.analysis.recipe_figures import render_recipe_figures
from pca_research_agent.analysis.result_summary import summarize_loaded, verified_recipe_result
from pca_research_agent.runtime.store_primitives import artifact_reference, write_private


def _cell(value):
    if value is None:
        return "unavailable"
    if isinstance(value, dict):
        return value.get("label", str(value))
    return str(value).replace("|", "\\|").replace("\n", " ")


def _number(value, p=False, ci=False):
    if value is None or isinstance(value, str):
        return _cell(value)
    if p and value < 0.001:
        return "< 0.001"
    return format(value, ".2g" if p else "#.3g" if ci else ".3g")


def _table(headers, rows):
    return "\n".join(["| " + " | ".join(map(_cell, headers)) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(_cell, row)) + " |" for row in rows)])


class _HTML(str):
    """Markup produced only by the formatter, never by input values."""


def report_text(question, summary, manifest, figures, *, image_bytes=None):
    """Format only; quantities are sourced from the verified summary and manifest."""
    html = image_bytes is not None

    def table(headers, rows):
        if not html:
            return _table(headers, rows)
        def cells(values, tag):
            return "".join(f"<{tag}>{escape(_cell(value))}</{tag}>" for value in values)
        return _HTML("<div class='table'><table><thead><tr>" + cells(headers, "th")
                     + "</tr></thead><tbody>"
                     + "".join("<tr>" + cells(row, "td") + "</tr>" for row in rows)
                     + "</tbody></table></div>")

    parts = ["# Recipe result report", "## Question", question, "## Data"]
    data = summary["data"]
    parts.append(table(["Input", "Dataset ID", "Assessment / release ID", "Statistical unit"], [
        [role, item["dataset_id"], item["release_id"], data["statistical_unit"]]
        for role, item in data["inputs"].items()]))
    parts.append("Retrieval time (UTC): " + data["retrieved_at_utc"])
    if data.get("bcr_event_source"):
        parts.append("BCR events counted from: " + data["bcr_event_source"])
    if data.get("bcr_definition"):
        definition = data["bcr_definition"]
        parts.append("Assessments: " + ", ".join(data["assessment_ids"]))
        parts.append("BCR definition: " + _cell(definition["derivation"]))
        parts.append("Time origin: " + _cell(definition["time_origin"]))
        parts.append("Censoring rule: " + _cell(definition.get("censoring_rule", definition["censor_field"]))
                     + "; when all indicators are NO, use the maximum valid last_contact_days_to. "
                     "Days are divided by 30.4375; no imputation.")
    mutation = data.get("mutation_exposure") or data.get("mutation_frequency")
    if mutation:
        classes = mutation["variant_classes_used"]
        description = ("non_silent; excluding " + ", ".join(classes["exclude"])
                       if "exclude" in classes else ", ".join(classes["include"]))
        parts.append(f"Exposure: {mutation['gene']} somatic mutation (variant classes {description}), "
                     f"derived from {mutation['profile_id']}")
    expression = data.get("expression_exposure")
    if expression:
        parts.append(f"Exposure: {expression['gene']} expression, probe {expression['probe']} "
                     f"({expression['candidate_probes']} uniquely mapped; {expression['probe_rule']}); "
                     f"{expression['scale']}; {expression['standardisation']}")
    if data.get("endpoint_derivation"):
        parts.append("Endpoint derivation (pinned GEO series matrix): "
                     + json.dumps(data["endpoint_derivation"], ensure_ascii=False))
    for key in ("cna_exposure", "alteration_exposure", "cna_frequency", "alteration_frequency"):
        if key in data:
            parts.append(key.replace("_", " ").capitalize() + ": " + json.dumps(data[key], ensure_ascii=False))
    if summary.get("feature_sources"):
        parts.append("Feature definitions: " + json.dumps(summary["feature_sources"], ensure_ascii=False))
        parts.append("Patient denominator: " + summary["patient_denominator"])
    parts.append("## Cohort flow")
    flow = summary.get("cohort_flow")
    if flow:
        unit = flow["source_n"]["unit"]
        rows = [["Source", flow["source_n"]["value"], unit]]
        rows.extend(["Excluded: " + {"missing_required_values": "Missing a required value (see per-variable counts)",
                                      "not_assayed": "Not profiled by the assay",
                                      "profiled_without_gene_call": "Profiled, but no call for this gene",
                                      "missing_group": "Missing clinical group",
                                      "excluded_group": "Clinical group not requested"}.get(row["reason"], row["reason"]), row["n"], unit] for row in flow["excluded"])
        # Sample count beside patient-level exclusions; when the unit is already samples that row is listed above.
        if flow.get("pinned_selection_samples_excluded") and unit != "samples":
            rows.append([flow.get("sample_exclusion_reason", "Outside the pinned sample selection") + " (samples)",
                         flow["pinned_selection_samples_excluded"], "samples"])
        rows.append(["Analyzed", flow["analyzed_n"], unit])
        if "events" in flow:
            rows.append(["Events", flow["events"], "events"])
        parts.append(table(["Stage", "n", "Unit"], rows))
    else:
        parts.append("Cohort flow unavailable; see limitations below.")
    if data.get("derivation_counts"):
        parts.append("BCR derivation diagnostics (overlapping rule counts; not additive exclusions).")
        parts.append(table(["Rule", "Patient n"], list(data["derivation_counts"].items())))
        parts.append(table(["Linkage", "Patient n"], [[key, data["linkage"][key]]
                                                    for key in ("linked_n", "unmatched_n")]))
    if summary.get("missing_counts"):
        parts.append("Per-column missing counts overlap and must not be added to total exclusions.")
        parts.append(table(["Column", "Missing n"], [["Missing " + key.removeprefix("missing:"), value]
                                                 for key, value in summary["missing_counts"].items()]))
    grouping = summary.get("exposure_grouping")
    if grouping:
        parts.append("Declared exposure groups (reference: " + grouping["reference"] + ")")
        def definition(label):
            if grouping["kind"] == "map":
                return json.dumps(grouping["groups"][label], ensure_ascii=False)
            operator = ">" if label == grouping["above_label"] else "≤"
            return f"{operator} {grouping['cut']}"
        parts.append(table(["Declared group", "Raw values / threshold", "n", "Events"], [
            [row["label"], definition(row["label"]), row["n"], row["events"]]
            for row in summary["exposure_group_counts"]]))
    elif summary.get("exposure_group_counts"):
        parts.append(table(["Exposure level", "n", "Events"], [
            [row["label"], row["n"], row["events"]] for row in summary["exposure_group_counts"]]))
    if summary.get("group_map"):
        parts.append("Declared group map")
        parts.append(table(["Group", "Raw values"], [
            [label, json.dumps(values, ensure_ascii=False)]
            for label, values in summary["group_map"].items()]))
    parts.append("## Main result")
    results = summary["key_results"]
    if summary["method"] == "survival_cox":
        parts.append(table(["Term / comparison", "HR", "95% CI", "p", "n"], [
            [row.get("display_label", row["term"] + ": " + row["comparison"]), _number(row["hr"]),
             f"{_number(row['ci_low'], ci=True)}–{_number(row['ci_high'], ci=True)}",
             _number(row["p_value"], p=True), row["n"]["label"]]
            for row in results if "hr" in row]))
        tests = [row for row in results if row.get("test") == "Log-rank (KM)"]
        if tests:
            parts.append(table(["Test", "Chi-square", "df", "p", "n"], [
                [row["test"], _number(row["chi_square"]), row["df"],
                 _number(row["p_value"], p=True), row["n"]["label"]] for row in tests]))
    elif summary.get("mode") == "gene_frequency":
        parts.append(summary["gene"] + " " + summary["alteration_kind"] + " frequency")
        parts.append(summary["patient_denominator"])
        if summary.get("cna_states") is not None:
            parts.append("Carrier CNA states: " + json.dumps(summary["cna_states"]))
        if summary["alteration_kind"] in {"mutation", "alteration"}:
            parts.append("Selected variant classes: " + json.dumps(summary["variant_classes"]))
        parts.append(table(["n (patients)", "Carriers", "Proportion", "Two-sided 95% Wilson CI", "p"], [
            [row["n"]["label"], row["carriers"], _number(row["proportion"]),
             f"{_number(row['ci_low'], ci=True)}–{_number(row['ci_high'], ci=True)}",
             row["p_value_reason"]] for row in results]))
        if summary["per_state_counts"]:
            parts.append(table(["CNA state", "n (patients)"], [
                [row["state"], row["n"]] for row in summary["per_state_counts"]]))
        if summary["alteration_kind"] in {"mutation", "alteration"}:
            parts.append("Mutation-class patient counts (selected classes; patients may occur in multiple classes).")
            parts.append(table(["Variant class", "n (patients)"], [
                [row["variant_class"], row["n"]] for row in summary["per_class_counts"]]))
    elif summary.get("mode") == "gene_by_group":
        parts.append(summary["gene"] + (" mutation" if summary.get("alteration_kind", "mutation") == "mutation" else " alteration") + " frequency by " + summary["group_column"])
        def percent(value, ci=False):
            return _number(100 * value, ci=ci) if isinstance(value, (int, float)) else "unavailable"
        parts.append(table(["Group", "n", "Carriers", "%", "95% CI (%)"], [
            [row["group"], row["n"]["label"], row["carriers"], percent(row["proportion"]),
             f"{percent(row['ci_low'], ci=True)}–{percent(row['ci_high'], ci=True)}"]
            for row in results if "group" in row]))
        parts.append("Exact Clopper–Pearson 95% confidence intervals. " + summary["comparison"])
        for row in results:
            if "odds_ratio" in row:
                parts.append(f"Fisher's exact test: OR = {_number(row['odds_ratio'])} "
                             f"(95% CI {_number(row['ci_low'], ci=True)}–{_number(row['ci_high'], ci=True)}), "
                             f"p = {_number(row['p_value'], p=True)}; {row['n']['label']}.")
    else:
        if summary.get("comparison"):
            parts.append(summary["comparison"])
        keys = list(dict.fromkeys(key for row in results for key in row))
        parts.append(table(keys, [[_number(row.get(key), p=key in {"p_value", "pvalue", "padj", "pval"}, ci=key in {"ci_low", "ci_high"})
                                   if isinstance(row.get(key), float) else row.get(key)
                                   for key in keys] for row in results]))
    parts.append("## Figure(s)")
    for figure in figures["figures"]:
        if html:
            encoded = base64.b64encode(image_bytes[figure["file"]]).decode("ascii")
            parts.append(_HTML('<img alt="' + escape(summary["method"], quote=True)
                               + '" src="data:image/png;base64,' + encoded + '">'))
            parts.append(figure["caption"])
        else:
            parts.extend([f"![{summary['method']}](figures/{figure['file']})", figure["caption"]])
    parts.extend(figures.get("notes", []))
    if "sensitivity" in summary:
        sensitivity = summary["sensitivity"]
        parts.append("## Sensitivity analyses")
        if not sensitivity["enabled"]:
            parts.append("Automatic sensitivity analyses disabled by caller: parameters.sensitivity = false.")
        else:
            parts.append("The primary result uses the requested or default definition; sensitivity results do not replace it.")
        parts.append(table(["Definition", "Term", "Estimate", "95% CI", "p", "n = patients", "Events"], [
            [json.dumps(row["definition"], sort_keys=True), row["term"], _number(row["estimate"]),
             " to ".join(_number(v, ci=True) for v in row["ci"]), _number(row["p"], p=True), row["n"], row["events"]]
            for row in sensitivity["results"]]))
        parts.extend(sensitivity["messages"] or [
            sensitivity.get("note") or
            "Conclusion change at 0.05 and direction was not assessed because no sensitivity analysis was run."])
        if sensitivity.get("widened"):
            parts.append("## Definition widened because the primary definition had too few carriers")
            for widening in sensitivity["widened"]:
                parts.append(widening["reason"])
                parts.append(json.dumps({key: widening[key] for key in ("from", "to")}, sort_keys=True))
        parts.append("Sensitivity provenance SHA256: " + sensitivity["provenance_sha256"])
    parts.append("## Checks")
    ph = [row for row in results if "ph_term" in row]
    if ph:
        parts.append(table(["PH term", "p", "Review required"], [
            [row["ph_term"], _number(row["p_value"], p=True), row["review_required"]] for row in ph]))
        parts.append("Events per coefficient: " + _number(summary.get("events_per_coefficient")))
    parts.extend(summary["warnings"] or ["No kernel warnings recorded."])
    parts.extend(["## What this does not show", "Claim level: ASSOCIATION_ONLY. These results are not causal.",
                  summary["limitations"], "## Provenance"])
    parts.append(table(["Artifact", "SHA256"], [
        *[["Input: " + role, digest] for role, digest in manifest["inputs"].items()],
        *[["outputs/" + name, digest] for name, digest in manifest["outputs"].items()],
        *[["figures/" + fig["file"], fig["sha256"]] for fig in figures["figures"]],
    ]))
    parts.append("R sessionInfo: [outputs/sessionInfo.txt](outputs/sessionInfo.txt)")
    parts.append("Status: SCIENTIFIC_REVIEW_REQUIRED. This report grants no new execution authority "
                 "(execution_authorized: false); the approval for this run is kept with the task's native artifacts (e.g. researcher_approval.json).")
    if html:
        blocks = []
        for part in parts:
            if isinstance(part, _HTML):
                blocks.append(part)
            elif part in ["# Recipe result report", *["## " + heading for heading in
                    ("Question", "Data", "Cohort flow", "Main result", "Figure(s)", "Checks",
                     "What this does not show", "Provenance", "Sensitivity analyses")]]:
                level = 2 if part.startswith("## ") else 1
                blocks.append(f"<h{level}>" + escape(part.lstrip("# ")) + f"</h{level}>")
            else:
                blocks.append("<p>" + escape(str(part)) + "</p>")
        return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>Recipe result report</title><style>'
                'body{font:16px/1.5 Arial,sans-serif;color:#171717;background:white;'
                'max-width:1100px;margin:32px auto;padding:0 24px}'
                'h1{font-size:28px}h2{font-size:22px}table{border-collapse:collapse;width:100%}'
                'th,td{padding:9px;border:1px solid #bbb;text-align:left;overflow-wrap:anywhere}'
                '.table{overflow-x:auto}img{max-width:100%;height:auto}p{white-space:pre-wrap}'
                '</style></head><body>' + "\n".join(blocks) + '</body></html>\n')
    return "\n\n".join(parts) + "\n"


def _effect_rows(summary, parameters):
    rows = summary["key_results"]
    if summary["method"] == "survival_cox":
        return [r for r in rows if "hr" in r and "exposure_sd" not in r and r["term"].startswith(parameters["exposure"])
                and r["term"] not in parameters.get("covariates", [])]
    return [r for r in rows if "odds_ratio" in r or "proportion" in r]


def _conclusion(row):
    estimate = row.get("hr", row.get("odds_ratio"))
    p = row.get("p_value")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (estimate, p)):
        return None
    return p < 0.05, "positive" if estimate > 1 else "negative" if estimate < 1 else "null"


def sensitivity_results(root, runtime, task_id, plan_id, work_node_id):
    """Reverify all native recipe artifacts before including sensitivity results."""
    path = root / task_id / "sensitivity.json"
    if path.is_symlink():
        raise ValueError("Invalid sensitivity provenance path")
    if not path.exists():
        return None
    content = path.read_bytes()
    record = json.loads(content)
    ids = {"task_id": task_id, "plan_id": plan_id, "work_node_id": work_node_id}
    if "coprimary" in record:
        record = next((branch for branch in record["coprimary"] if branch["primary"] == ids), {})
        if not record:
            return None
    if record["primary"] != ids:
        return None
    with verified_recipe_result(root, runtime, **ids) as loaded:
        manifest, directory, contents = loaded
        primary = summarize_loaded(root, manifest, directory, contents)
        parameters = manifest["admission_binding"]["parameters"]
        primary_inputs = manifest["admission_binding"]["inputs"]
        primary_rows = _effect_rows(primary, parameters)
    if not isinstance(record["enabled"], bool) or (not record["enabled"] and record["runs"]):
        raise ValueError("Invalid sensitivity selection")
    rows, messages = [], []
    for run in record["runs"]:
        if run["task_id"] != task_id:
            raise ValueError("Sensitivity analysis outside primary task")
        run_ids = {key: run[key] for key in ids}
        if run.get("result", {}).get("status") == "TOO_FEW_CARRIERS":
            from pca_research_agent.analysis.lean_run import _carrier_checks, _fetched_rows

            gap = run["result"]
            fetched_rows = _fetched_rows(root, {"inputs": gap["inputs"]})
            checks = _carrier_checks(primary["method"], gap["parameters"], fetched_rows)
            if not checks or not any(check["carriers"] == 0 for check, _ in checks):
                raise ValueError("Sensitivity carrier gap does not match fetched inputs")
            rows.append({"definition": run["definition"], "estimate": None, "ci": [None, None],
                         "p": None, "n": len(fetched_rows), "events": None, "term": None,
                         "plan_id": run["plan_id"], "work_node_id": run["work_node_id"], "status": "TOO_FEW_CARRIERS"})
            messages.extend(check["reason"] for check, _ in checks)
            continue
        with verified_recipe_result(root, runtime, **run_ids) as loaded:
            manifest, directory, contents = loaded
            summary = summarize_loaded(root, manifest, directory, contents)
            variant = manifest["admission_binding"]["parameters"]
            expected = copy.deepcopy(parameters)
            for key, value in run["definition"].items():
                if isinstance(value, dict):
                    expected[key].update(value)
                else:
                    expected[key] = value
            if variant != expected:
                raise ValueError("Sensitivity definition does not match verified parameters")
            inputs = manifest["admission_binding"]["inputs"]
            for role, item in inputs.items():
                if any(item.get(key) != primary_inputs.get(role, {}).get(key)
                       for key in ("dataset_id", "release_id")):
                    raise ValueError("Sensitivity dataset or release differs from primary")
            if summary["method"] != primary["method"]:
                raise ValueError("Sensitivity recipe differs from primary")
            for result in _effect_rows(summary, variant):
                row = {"definition": run["definition"],
                       "estimate": result.get("hr", result.get("odds_ratio", result.get("proportion"))),
                       "ci": [result.get("ci_low"), result.get("ci_high")],
                       "p": result.get("p_value"), "n": summary["n"].get("n_patients", {}).get("value"),
                       "events": summary["n"].get("n_events", {}).get("value"),
                       "term": result.get("term"), "plan_id": run["plan_id"],
                       "work_node_id": run["work_node_id"]}
                rows.append(row)
                matches = [r for r in primary_rows if r.get("term") == result.get("term")]
                before = _conclusion(matches[0]) if len(matches) == 1 else None
                after = _conclusion(result)
                label = json.dumps(run["definition"], sort_keys=True)
                if result.get("term"):
                    label += " (" + result["term"] + ")"
                if before is None or after is None:
                    messages.append(label + ": conclusion change at 0.05 and direction cannot be assessed from available estimates and p values.")
                else:
                    significant = "significant" if after[0] else "not significant"
                    messages.append(label + ": conclusion " + ("changes" if before != after else "does not change")
                                    + f" (significant at 0.05 or not, and direction); sensitivity is {significant} at 0.05 with {after[1]} direction.")
    return {"enabled": record["enabled"], "results": rows, "messages": messages, "widened": record.get("widened", []),
            **({"note": record["note"]} if record.get("note") else {}),
            "provenance_sha256": hashlib.sha256(content).hexdigest()}


def render_recipe_report(root, runtime, task_id, plan_id, work_node_id):
    root = Path(root).resolve()
    sensitivity = sensitivity_results(root, runtime, task_id, plan_id, work_node_id)
    # Inspect existing artifacts under the verifier; release before rendering
    # to avoid nested lineage locks.
    with verified_recipe_result(root, runtime, task_id, plan_id, work_node_id) as loaded:
        _, directory, _ = loaded
        report_path = directory.parent / "report.md"
        if report_path.exists() or report_path.is_symlink():
            raise ValueError("report.md already exists; no overwrite")
        folder = directory.parent / "figures"
        index = folder / "figures.json"
        if folder.is_symlink() or index.is_symlink():
            raise ValueError("Invalid figure path")
        figures = json.loads(index.read_text()) if index.exists() else None
        if figures is not None:
            hashes_path = folder / "figure_hashes.json"
            if hashes_path.is_symlink():
                raise ValueError("Invalid figure hash path")
            hashes = json.loads(hashes_path.read_text()) if hashes_path.exists() else {}
            legacy = False
            for figure in figures["figures"]:
                path = folder / figure["file"]
                if (path.suffix != ".png" or path.parent != folder
                        or path.is_symlink() or not path.is_file()):
                    raise ValueError("Invalid or missing figure file")
                recorded = [digest for digest in
                            (figure.get("sha256"), hashes.get(figure["file"]))
                            if digest is not None]
                if not recorded:
                    legacy = True
                    continue
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
                if any(digest != actual for digest in recorded):
                    raise ValueError("Figure hash mismatch")
                figure["sha256"] = recorded[0]
            if legacy:
                figures = {"figures": [], "notes": [], "limitation":
                           "Figures rendered before hash recording; not included"}
    if figures is None:
        figures = render_recipe_figures(root, runtime, task_id, plan_id, work_node_id)
    with runtime.read_locked_history(task_id=task_id, plan_id=plan_id) as (plan, _, _):
        question = next(n.question for n in plan.nodes if n.work_node_id == work_node_id)
    with verified_recipe_result(root, runtime, task_id, plan_id, work_node_id) as loaded:
        manifest, directory, contents = loaded
        summary = summarize_loaded(root, manifest, directory, contents)
        if sensitivity is not None:
            summary["sensitivity"] = sensitivity
        if figures.get("limitation"):
            summary["limitations"] += "\n" + figures["limitation"]
        images = {}
        for figure in figures["figures"]:
            path = directory.parent / "figures" / figure["file"]
            images[figure["file"]] = path.read_bytes()
            if hashlib.sha256(images[figure["file"]]).hexdigest() != figure["sha256"]:
                raise ValueError("Figure hash mismatch")
        content = report_text(question, summary, manifest, figures).encode()
        path = directory.parent / "report.md"
        html_content = report_text(question, summary, manifest, figures, image_bytes=images).encode()
        html_path = directory.parent / "report.html"
        if html_path.exists() or html_path.is_symlink():
            raise ValueError("report.html already exists; no overwrite")
        task_path = root / task_id / "REPORT.html"
        sensitivity_path = root / task_id / "sensitivity.json"
        coprimary = sensitivity_path.exists() and "coprimary" in json.loads(sensitivity_path.read_text())
        if coprimary or task_path.exists() or task_path.is_symlink():
            task_path = root / task_id / f"REPORT_{directory.parent.name}.html"
        if task_path.exists() or task_path.is_symlink():
            raise ValueError("Task report already exists; no overwrite")
        write_private(path, content, cleanup_on_error=True)
        write_private(html_path, html_content, cleanup_on_error=True)
        write_private(task_path, html_content, cleanup_on_error=True)

        def reference(target, data, media_type):
            return {**artifact_reference(artifact_type="recipe_report",
                     relative_path=target.relative_to(root).as_posix(), content=data),
                    "media_type": media_type}

        return {"status": "SCIENTIFIC_REVIEW_REQUIRED", "execution_authorized": False,
                "report_artifact": reference(path, content, "text/markdown"),
                "report_html_artifact": reference(html_path, html_content, "text/html"),
                "task_report_artifact": reference(task_path, html_content, "text/html"),
                "figures": figures["figures"],
                "sensitivity": sensitivity["results"] if sensitivity is not None else []}


def render_coprimary_report(root, task_id, question, branches):
    """Give both native analyses equal prominence, retaining their complete reports."""
    results, descriptions, conclusions, bodies, sensitivities = [], [], [], [], []
    outcomes = []
    for branch in branches:
        summary = branch["result"]
        definition = branch["definition"]
        label = json.dumps(definition, sort_keys=True)
        result = {**summary, "definition": definition, "label": label, "coprimary": True,
                  "key_results": summary.get("key_results", []), "n": summary.get("n"),
                  "status": summary["status"], **branch["primary"]}
        parameters = branch["parameters"]
        if "endpoint" in parameters:
            # Endpoint co-primaries (T21-1) differ in time origin; return it with each result.
            result["endpoint"] = {key: parameters.get(key) for key in ("endpoint", "time", "event", "time_origin")}
        results.append(result)
        effects = _effect_rows(summary, parameters) if "key_results" in summary else []
        conclusion = [_conclusion(row) for row in effects]
        if effects and all("proportion" in row for row in effects):
            conclusion = [("frequency", row["proportion"]) for row in effects]
            description = "; ".join(f"frequency {row['proportion']:.6g} ({row['carriers']} carriers)" for row in effects)
        elif conclusion and all(value is not None for value in conclusion):
            description = "; ".join(("significant" if value[0] else "not significant")
                                    + " at 0.05, " + value[1] + " direction" for value in conclusion)
        else:
            description = "direction/significance unavailable"
            conclusion = None
        outcomes.append(description)
        conclusions.append(conclusion)
        descriptions.append(label + ": " + description)
        report = branch.get("report")
        if report:
            artifact = report["task_report_artifact"]
            raw = (root / artifact["relative_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != artifact["sha256"]:
                raise ValueError("Co-primary report hash mismatch")
            body = raw.decode().split("<body>", 1)[1].rsplit("</body>", 1)[0]
            bodies.append("<section><h2>Definition: " + escape(label) + "</h2>" + body + "</section>")
            sensitivities.extend({**row, "coprimary_definition": definition} for row in report["sensitivity"])
            result["report"] = artifact
        else:
            bodies.append("<section><h2>Definition: " + escape(label) + "</h2><pre>"
                          + escape(json.dumps(summary, indent=2)) + "</pre><h3>Sensitivity analyses</h3><pre>"
                          + escape(json.dumps(branch["runs"], indent=2)) + "</pre></section>")
            sensitivities.extend({**row, "coprimary_definition": definition} for row in branch["runs"])
        result["widened"] = branch["widened"]
    # Compare every branch: endpoint x definition co-primaries can have three or more.
    concordant = conclusions[0] is not None and all(value == conclusions[0] for value in conclusions)
    if len(branches) == 2:
        agreement = ("Both definitions agree: " + outcomes[0] + "." if concordant else
                     "Definitions disagree: " + " vs ".join(descriptions)
                     + "; the question's wording does not decide between them.")
    else:
        agreement = (f"All {len(branches)} co-primary analyses agree: " + outcomes[0] + "." if concordant else
                     f"Co-primary analyses disagree ({len(branches)} analyses): " + " vs ".join(descriptions)
                     + "; the question's wording does not decide between them.")
    multiplicity = (f"{len(branches)} co-primary analyses; p-values are nominal (two-sided, 0.05) and not "
                    "adjusted across them. Report all of them; do not select one by its p-value.")
    rows = "".join("<tr><td>" + escape(row["label"]) + "</td><td>"
                   + escape(json.dumps(row.get("endpoint", "")) if row.get("endpoint") else "") + "</td><td>"
                   + escape(json.dumps(row["n"])) + "</td><td><pre>"
                   + escape(json.dumps(row["key_results"], indent=2)) + "</pre></td></tr>" for row in results)
    content = ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Co-primary analysis</title>"
               "<style>body{font:16px/1.5 Arial;color:#171717;max-width:1100px;margin:32px auto}"
               "table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:9px}"
               "pre{white-space:pre-wrap}img{max-width:100%}</style></head><body><h1>Analysis report</h1><p>"
               + escape(question) + "</p><h2>Co-primary definitions</h2><p>" + escape(agreement)
               + "</p><p>" + escape(multiplicity)
               + "</p><table><thead><tr><th>Definition</th><th>Endpoint, time origin</th><th>n</th><th>Results</th></tr></thead><tbody>"
               + rows + "</tbody></table>" + "".join(bodies) + "</body></html>\n")
    path = root / task_id / "REPORT.html"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)
    return {"key_results": results, "agreement": agreement, "multiplicity": multiplicity, "sensitivity": sensitivities,
            "report_file": str(path), "report_path": "runs/" + str(path.relative_to(root))}
