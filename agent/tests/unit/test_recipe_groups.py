"""Declared survival exposure grouping validation; no observed data required."""
import copy
import os

import pytest

from pca_research_agent.analysis.recipes import prepare_recipe

PARAMETERS = {"time": "months", "event": "event", "exposure": "stage", "covariates": [],
              "endpoint": "synthetic", "time_unit": "months", "time_origin": "baseline",
              "competing_events": False}
MAP = {"kind": "map", "reference": "pT2", "groups": {"pT2": ["T2A", "T2B"], "pT3–T4": ["T3A", "T4"]}}
THRESHOLD = {"kind": "threshold", "cut": 60, "above_label": "older", "at_or_below_label": "younger",
             "reference": "younger"}


@pytest.mark.parametrize("grouping", [
    {**MAP, "reference": "absent"},
    {**MAP, "groups": {"pT2": ["T2A"], "pT3–T4": ["T2A"]}},
    {**MAP, "groups": {str(i): [str(i)] for i in range(5)}},
    {**MAP, "groups": {" ": ["T2A"], "pT3–T4": ["T4"]}},
    {**MAP, "groups": {"pT2": [2], "pT3–T4": [3]}},
    {**THRESHOLD, "above_label": "younger"},
    {**THRESHOLD, "reference": "absent"},
    {**THRESHOLD, "above_label": ""},
    {**THRESHOLD, "cut": "60"},
])
def test_recipe_group_validation(grouping):
    result = prepare_recipe("survival_cox", {**PARAMETERS, "exposure_groups": grouping})
    assert result["status"] == "INVALID_PARAMETERS"
    assert result["recipe_sha256"] is None


@pytest.mark.parametrize("cut", [float("inf"), float("-inf"), float("nan")])
def test_recipe_group_nonfinite_cut(cut):
    with pytest.raises(ValueError, match="finite JSON"):
        prepare_recipe("survival_cox", {**PARAMETERS, "exposure_groups": {**THRESHOLD, "cut": cut}})


@pytest.mark.parametrize("grouping", [MAP, THRESHOLD])
def test_recipe_group_hash_and_declaration(grouping):
    parameters = {**PARAMETERS, "exposure_groups": copy.deepcopy(grouping)}
    result = prepare_recipe("survival_cox", parameters)
    assert result["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
    assert result["parameters"] == parameters
    assert result["recipe_sha256"] != prepare_recipe("survival_cox", PARAMETERS)["recipe_sha256"]
    other = copy.deepcopy(parameters)
    other["exposure_groups"]["reference"] = next(
        label for label in (grouping["groups"] if grouping["kind"] == "map" else
                            [grouping["above_label"], grouping["at_or_below_label"]])
        if label != grouping["reference"])
    assert result["recipe_sha256"] != prepare_recipe("survival_cox", other)["recipe_sha256"]
    with pytest.raises(ValueError, match="Unknown parameters"):
        prepare_recipe("cohort_selection", {"unit": "patient_id", "filters": {"stage": ["T2"]},
                                            "exposure_groups": grouping})


GROUP_FREQUENCY = {"mode": "gene_by_group", "gene": "SPOP", "group_column": "RACE"}


@pytest.mark.parametrize("patch", [
    {"gene": "spop"}, {"group_column": "patient_id"}, {"group_column": "SPOP"},
    {"groups": []}, {"groups": ["Asian", "Asian"]}, {"groups": [1]},
    {"variant_classes": "all"}, {"variant_classes": []}, {"feature_a": "TP53"},
    {"mode": "unknown"},
])
def test_gene_by_group_validation(patch):
    result = prepare_recipe("genomic_association", {**GROUP_FREQUENCY, **patch})
    assert result["status"] == "INVALID_PARAMETERS"
    assert result["recipe_sha256"] is None


def test_gene_by_group_required_fields_schema_and_hash():
    from jsonschema import Draft202012Validator

    base = prepare_recipe("genomic_association", GROUP_FREQUENCY)
    validator = Draft202012Validator(base["parameter_schema"])
    assert base["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
    assert validator.is_valid(GROUP_FREQUENCY)
    assert not validator.is_valid({"mode": "gene_by_group", "gene": "SPOP"})
    assert not validator.is_valid({"mode": "gene_pair", "gene": "SPOP", "group_column": "RACE"})
    assert prepare_recipe("genomic_association", {"mode": "gene_by_group"})["missing_parameters"] == ["gene", "group_column"]
    for patch in ({"gene": "FOXA1"}, {"groups": ["Asian"]}, {"group_column": "ANCESTRY"},
                  {"variant_classes": "non_silent"}, {"variant_classes": ["Missense_Mutation"]}):
        changed = prepare_recipe("genomic_association", {**GROUP_FREQUENCY, **patch})
        assert changed["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
        assert changed["recipe_sha256"] != base["recipe_sha256"]


@pytest.mark.parametrize("patch", [
    {"group_map": {"AA": ["AFR"], "EA": ["AFR"]}},
    {"group_map": {"AA": ["AFR"]}, "groups": ["AA"]},
    {"group_map": {}}, {"group_map": {"AA": []}},
])
def test_group_map_invalid(patch):
    assert prepare_recipe("genomic_association", {**GROUP_FREQUENCY, **patch})["status"] == "INVALID_PARAMETERS"


def test_group_map_and_bcr_source_hashes():
    base = prepare_recipe("genomic_association", GROUP_FREQUENCY)
    mapped = prepare_recipe("genomic_association", {**GROUP_FREQUENCY,
        "group_map": {"AA": ["AFR", "AFR_ADMIX"], "EA": ["EUR", "EUR_ADMIX"]}})
    assert mapped["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
    assert mapped["recipe_sha256"] != base["recipe_sha256"]
    both = prepare_recipe("survival_cox", {**PARAMETERS, "bcr_event_source": "patient_and_follow_up"})
    patient = prepare_recipe("survival_cox", {**PARAMETERS, "bcr_event_source": "patient_table_only"})
    assert both["recipe_sha256"] != patient["recipe_sha256"]
    assert prepare_recipe("survival_cox", {**PARAMETERS, "bcr_event_source": "unknown"})["status"] == "INVALID_PARAMETERS"


@pytest.mark.parametrize("n", [2, 3, 4])
def test_declared_two_to_four_groups(n):
    declaration = {"kind": "map", "reference": "0", "groups": {str(i): [str(i)] for i in range(n)}}
    assert prepare_recipe("survival_cox", {**PARAMETERS, "exposure_groups": declaration})["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"


@pytest.mark.parametrize("source, suffix", [
    ({"kind": "cna", "gene": "PTEN"}, "CNA"),
    ({"kind": "alteration", "gene": "PTEN", "variant_classes": "non_silent", "cna_states": ["-2", "2"]}, "ALTERED"),
])
def test_genomic_source_validation(source, suffix):
    p = {**PARAMETERS, "exposure": "PTEN_" + suffix, "exposure_source": source}
    assert prepare_recipe("survival_cox", p)["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
    assert prepare_recipe("survival_cox", {**p, "exposure": "wrong"})["status"] == "INVALID_PARAMETERS"
    for patch in ({"gene": "pten"}, {"cna_states": [3]}, {"kind": "unknown"}):
        assert prepare_recipe("survival_cox", {**p, "exposure_source": {**source, **patch}})["status"] == "INVALID_PARAMETERS"
    grouped = {**GROUP_FREQUENCY, "kind": source["kind"], "cna_states": ["-2", "2"]}
    assert prepare_recipe("genomic_association", grouped)["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
    del grouped["cna_states"]
    assert prepare_recipe("genomic_association", grouped)["status"] == "INVALID_PARAMETERS"


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_three_declared_groups_and_binary_labels(tmp_path):
    import json
    import random
    import subprocess

    from pca_research_agent.analysis import recipe_figures
    from pca_research_agent.analysis.recipe_report import report_text
    from pca_research_agent.analysis.result_summary import _summarize
    from tests.integration.test_first_release_kernels import execute, read_table, write_table

    for kind in ("three", "mutation", "alteration"):
        root = tmp_path / kind
        root.mkdir()
        rng = random.Random(42)
        groups = {"neutral": ["0"], "loss": ["-2"], "gain": ["2"]}
        exposure = "PTEN_CNA" if kind == "three" else "PTEN_" + ("MUTATED" if kind == "mutation" else "ALTERED")
        p = {**PARAMETERS, "exposure": exposure}
        if kind == "three":
            p.update(exposure_source={"kind": "cna", "gene": "PTEN"},
                     exposure_groups={"kind": "map", "reference": "neutral", "groups": groups})
            values = ["0", "-2", "2"]
            labels = list(groups)
        else:
            p["exposure_source"] = {"kind": kind, "gene": "PTEN", "variant_classes": "non_silent"}
            if kind == "alteration":
                p["exposure_source"]["cna_states"] = ["-2", "2"]
            values = [0, 1]
            labels = ["wild type", "mutated"] if kind == "mutation" else ["not altered", "altered"]
        rows = [[f"p{g}_{i}", rng.uniform(1, 80), int(i < 20 + g), value]
                for g, value in enumerate(values) for i in range(40)]
        table = write_table(root, "data.tsv", ["patient_id", "months", "event", exposure], rows)
        output, result = execute(root, "survival_cox", {"table": table}, p)
        assert result["log_rank"]["df"] == len(values) - 1
        assert result["exposure_group_counts"] == [
            {"label": label, "n": 40, "events": 20 + i} for i, label in enumerate(labels)]
        assert len(read_table(output / "cox.tsv")) == len(values) - 1
        reference = subprocess.run(["Rscript", "--vanilla", "-e",
            ('x <- read.delim(commandArgs(TRUE)[1]); x$g <- factor(x[[4]]); '
            'f <- survival::survdiff(survival::Surv(months,event) ~ g,x); '
            'cat(jsonlite::toJSON(c(unname(f$chisq),pchisq(f$chisq,length(f$n)-1,lower.tail=FALSE)),digits=16))'), table],
            capture_output=True, text=True, check=True)
        assert [result["log_rank"]["chi_square"], result["log_rank"]["p_value"]] == pytest.approx(json.loads(reference.stdout))
        contents = {name: (output / name).read_bytes() for name in ("result.json", "cox.tsv", "ph_diagnostics.tsv")}
        summary = _summarize("survival_cox", contents, {})
        summary["data"] = {"inputs": {}, "statistical_unit": "PATIENT", "retrieved_at_utc": "unavailable"}
        rendered = recipe_figures.run_figure_script({"method": "survival_cox", "parameters": p,
            "inputs": {"table": table}, "outputs_dir": str(output), "summary": summary})
        assert rendered.returncode == 0, rendered.stderr
        figures = json.loads((root / "figures/figures.json").read_text())
        for figure in figures["figures"]:
            figure["sha256"] = "test"
        text = report_text("Synthetic association", summary, {"inputs": {}, "outputs": {}}, figures)
        assert all(label in text for label in labels)
        caption = figures["figures"][0]["caption"]
        assert all(f"{label}: n = 40 patients, n = {20 + i} events" in caption for i, label in enumerate(labels))
        if kind == "three":
            assert all(code["reference"] == "neutral" for code in result["exposure_coding"].values())
            assert "df = 2" in caption
        else:
            assert f"{labels[1]} vs {labels[0]}" in text


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_small_group_thresholds_and_cna_carriers(tmp_path):
    from pca_research_agent.analysis.recipe_report import report_text
    from pca_research_agent.analysis.result_summary import _summarize
    from tests.integration.test_first_release_kernels import execute, read_table, write_table

    # At n=20 and expected=5 there is no warning; either strict threshold triggers it.
    cases = [("boundary", (5, 15, 5, 15), False), ("n19", (10, 9, 10, 10), True),
             ("expected4", (4, 16, 4, 16), True)]
    for mode in ("gene_pair", "gene_by_group"):
        for label, cells, warn in cases:
            root = tmp_path / (mode + label)
            root.mkdir()
            if mode == "gene_pair":
                cells = {"boundary": (5, 15, 15, 45), "n19": (10, 9, 30, 31),
                         "expected4": (1, 19, 19, 61)}[label]
            rows = []
            for (a, b), count in zip([(1, 1), (1, 0), (0, 1), (0, 0)], cells, strict=True):
                rows.extend([[f"p{len(rows)}_{i}", a, b] for i in range(count)])
            if mode == "gene_pair":
                p = {"feature_a": "A", "feature_b": "B"}
                fields = ["patient_id", "A", "B"]
            else:
                p = {"mode": mode, "gene": "PTEN", "kind": "cna", "cna_states": ["-2", "2"], "group_column": "GROUP"}
                fields = ["patient_id", "GROUP", "PTEN_ALTERED"]
            table = write_table(root, "data.tsv", fields, rows)
            output, result = execute(root, "genomic_association", {"table": table}, p)
            warnings = result["warnings"]
            if isinstance(warnings, str):
                warnings = [warnings]
            small = [w for w in warnings if w.startswith("SMALL_GROUPS:")]
            assert bool(small) == warn
            if small:
                assert "group n = " in small[0] and "expected counts = " in small[0]
                contents = {name: (output / name).read_bytes() for name in ("result.json", "contingency.tsv", "association.tsv")}
                summary = _summarize("genomic_association", contents, {})
                summary["data"] = {"inputs": {}, "statistical_unit": "PATIENT", "retrieved_at_utc": "unavailable"}
                text = report_text("Synthetic frequency", summary, {"inputs": {}, "outputs": {}}, {"figures": []})
                assert "SMALL_GROUPS:" in text.split("## Checks")[1].split("## What this does not show")[0]
                assert "SMALL_GROUPS:" in text.split("## What this does not show")[1]
            if mode == "gene_by_group":
                assert sum(int(r["carriers"]) for r in read_table(output / "contingency.tsv")) == cells[0] + cells[2]
