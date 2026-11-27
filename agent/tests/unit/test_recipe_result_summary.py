"""Native result summaries preserve kernel values and require intact artifacts."""

import csv
import hashlib
import json
import os
import random
import subprocess

import pytest

from pca_research_agent.analysis import recipe_runner
from pca_research_agent.analysis.recipes import RECIPES
from pca_research_agent.analysis.result_summary import _summarize
from tests.unit.test_local_recipe_paths import _focused_path
from tests.unit.test_recipe_task_path import (
    _declare_local,
    _focused_cohort_inputs,
    _local_confirmation,
)

METHODS = ("cohort_selection", "survival_cox", "differential_expression")
BANNED = ("causes", "drives", "induces", "proves", "mechanism")
TABLES = {
    "selected_metadata.tsv": "sample_id\tpatient_id\ns1\tp1\ns2\tp2\n",
    "selection_audit.tsv": "sample_id\tselected\treason\ns1\tTRUE\t\ns2\tTRUE\t\ns3\tFALSE\tstage;\n",
    "contingency.tsv": "feature_a\tfeature_b\tn\n1\t1\t2\n1\t0\t3\n0\t1\t4\n0\t0\t5\n",
    "association.tsv": "odds_ratio\tci_low\tci_high\tp_value\tn\n0.8\t0.2\t2.5\t0.7\t14\n",
    "cox.tsv": "term\texp(coef)\tci_low\tci_high\tPr(>|z|)\ngroup\t1.5\t1.1\t2.1\t0.02\n",
    "ph_diagnostics.tsv": "term\tchisq\tdf\tp\ngroup\t4.2\t1\t0.04\nGLOBAL\t4.2\t1\t0.04\n",
    "differential_expression.tsv": (
        "gene_id\tbaseMean\tlog2FoldChange\tlfcSE\tstat\tpvalue\tpadj\tna_reason\n"
        "g1\t12\t1.5\t0.2\t3\t0.001\t0.01\tNONE\n"
        "g2\t10\t-1\t0.5\t-2\t0.1\t0.2\tNONE\n"
        "g3\t0\tNA\tNA\tNA\tNA\tNA\tALL_ZERO\n"),
    "enrichment.tsv": "pathway\tNES\tpval\tpadj\nset1\t1.8\t0.01\t0.03\nset2\t-1.2\t0.2\t0.4\n",
    "cell_qc.tsv": "cell_id\tretained\nc1\tTRUE\nc2\tFALSE\nc3\tTRUE\n",
    "cells_per_sample.tsv": "sample_id\tn_cells\ns1\t1\ns2\t1\n",
}


def _payload(method):
    return {"method": method, "status": "SCIENTIFIC_REVIEW_REQUIRED",
            "warnings": ["Recorded R warning"],
            "parameters": {"alpha": 0.05, "exposure": "group", "covariates": ["age"],
                           "feature_a": "AR", "feature_b": "PTEN", "condition": "condition",
                           "reference": "A", "contrast": "B", "pair_by": None,
                           "rank_definition": "DESeq2 Wald statistic"},
            "exposure_coding": {"group": {"kind": "binary", "level": "1", "reference": "0"}},
            "n_patients": 14 if method == "genomic_association" else 2,
            "n_samples": 2, "n_events": 1, "n_ranked_genes": 20,
            "constant_hr_review_required": True, "low_information_review_required": True}


def _runner(request_path, output_dir):
    method = json.loads(request_path.read_text())["method"]
    output_dir.mkdir()
    for name in RECIPES[method]["outputs"]:
        (output_dir / name).write_text(TABLES.get(name, "fixture\n"))
    (output_dir / "result.json").write_text(json.dumps(_payload(method)))
    (output_dir / "sessionInfo.txt").write_text("synthetic session")
    return subprocess.CompletedProcess([], 0, "", "")


def _path(root, method):
    if method != "cohort_selection":
        return _focused_path(root, method)
    bridge, call = _focused_cohort_inputs(root)
    _declare_local(call)
    bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    return bridge, call


def _args(call):
    return {key: call[key] for key in ("task_id", "plan_id", "work_node_id")}


def _inspect(bridge, call):
    return bridge.inspect_research_task_execution(
        call["task_id"], call["plan_id"], call["decomposition_bundle_id"])


def _read(directory, name):
    with (directory / name).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def _assert_summary(summary, directory, method):
    assert summary["status"] == "SCIENTIFIC_REVIEW_REQUIRED"
    assert summary["method"] == method
    assert summary["claim_level"] == "ASSOCIATION_ONLY"
    assert summary["execution_authorized"] is False
    assert summary["limitations"] == RECIPES[method]["limits"]
    assert summary["n"]
    assert not any(word in json.dumps(summary).lower() for word in BANNED)
    result = json.loads((directory / "result.json").read_text())
    warnings = result["warnings"]
    if isinstance(warnings, str):
        warnings = [warnings]
    assert all(w in summary["warnings"] for w in warnings)
    for name, digest in summary["outputs"].items():
        assert digest == hashlib.sha256((directory / name).read_bytes()).hexdigest()
    if method == "cohort_selection":
        selected = _read(directory, "selected_metadata.tsv")
        audit = _read(directory, "selection_audit.tsv")
        assert summary["n"]["selected_samples"]["value"] == len(selected)
        assert summary["n"]["selected_patients"]["value"] == len({r["patient_id"] for r in selected})
        assert summary["n"]["excluded_samples"]["value"] == sum(r["selected"] == "FALSE" for r in audit)
        assert summary["n"]["excluded_patients"]["value"] is None
    elif method == "survival_cox":
        assert summary["n"]["n_patients"]["value"] == result["n_patients"]
        assert summary["n"]["n_events"]["value"] == result["n_events"]
        terms = _read(directory, "cox.tsv")
        for actual, row in zip(summary["key_results"], terms, strict=False):
            for target, source in (("hr", "exp(coef)"), ("ci_low", "ci_low"),
                                   ("ci_high", "ci_high"), ("p_value", "Pr(>|z|)")):
                assert actual[target] == float(row[source])
        for actual, row in zip([r for r in summary["key_results"] if "ph_term" in r],
                               _read(directory, "ph_diagnostics.tsv"), strict=True):
            assert actual["p_value"] == float(row["p"])
            assert actual["review_required"] == (float(row["p"]) < 0.05)
    else:
        data = _read(directory, "differential_expression.tsv")
        valid = sorted([r for r in data if r["padj"] != "NA"], key=lambda r: float(r["padj"]))
        assert summary["n"]["tested"]["value"] == len(data)
        assert summary["n"]["below_alpha"]["value"] == sum(float(r["padj"]) < result["parameters"]["alpha"] for r in valid)
        for actual, row in zip(summary["key_results"], valid[:10], strict=True):
            assert actual["gene_id"] == row["gene_id"]
            assert actual["padj"] == float(row["padj"])
            assert actual["log2FoldChange"] == float(row["log2FoldChange"])
        for reason, count in summary["n"]["na_reasons"].items():
            assert count["value"] == sum(r["na_reason"] == reason for r in data)


@pytest.mark.parametrize("method", METHODS)
def test_fake_native_summary_and_inspection(tmp_path, monkeypatch, method):
    bridge, call = _path(tmp_path, method)
    before = _inspect(bridge, call)
    assert before["status"] == "EXECUTION_STATE_INSPECTED"
    assert before["nodes"][0]["next_action"] == "EXECUTE_TASK_RECIPE_AFTER_ADMISSION"
    with pytest.raises(ValueError, match="No recorded"):
        bridge.summarize_recipe_result(**_args(call))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    executed = bridge.execute_task_recipe(**call)
    assert executed["status"] == "SCIENTIFIC_REVIEW_REQUIRED", executed
    after = _inspect(bridge, call)
    assert after["status"] == "EXECUTION_STATE_INSPECTED"
    assert after["nodes"][0]["next_action"] == "SUMMARIZE_AND_REVIEW_RECIPE_RESULT"
    directory = tmp_path / call["task_id"] / "analyses" / executed["stage_manifest"]["analysis_id"] / "outputs"
    before_files = {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    summary = bridge.summarize_recipe_result(**_args(call))
    _assert_summary(summary, directory, method)
    assert {str(p): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before_files
    assert summary["warnings"][0] == "Recorded R warning"
    if method == "cohort_selection":
        assert summary["n"]["selected_samples"] == {
            "value": 2, "unit": "samples", "denominator": 3,
            "population": "input samples", "label": "n = 2 samples"}
        assert summary["key_results"][0]["exclusion_reason"] == "stage"
    elif method == "survival_cox":
        assert summary["key_results"][0]["hr"] == 1.5
    else:
        assert summary["n"]["below_alpha"]["value"] == 1


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
@pytest.mark.parametrize("method", METHODS)
def test_real_r_summary(tmp_path, method):
    bridge, call = _path(tmp_path, method)
    executed = bridge.execute_task_recipe(**call)
    assert executed["status"] == "SCIENTIFIC_REVIEW_REQUIRED", executed
    directory = tmp_path / call["task_id"] / "analyses" / executed["stage_manifest"]["analysis_id"] / "outputs"
    _assert_summary(bridge.summarize_recipe_result(**_args(call)), directory, method)


@pytest.mark.parametrize("name", ["cox.tsv", "cox_model.rds", "sessionInfo.txt", "result.json"])
def test_tampered_output_rejected(tmp_path, monkeypatch, name):
    bridge, call = _path(tmp_path, "survival_cox")
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    executed = bridge.execute_task_recipe(**call)
    directory = tmp_path / call["task_id"] / "analyses" / executed["stage_manifest"]["analysis_id"] / "outputs"
    (directory / name).write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        bridge.summarize_recipe_result(**_args(call))


def test_tampered_focused_compilation_rejected(tmp_path):
    bridge, call = _path(tmp_path, "cohort_selection")
    files = list((tmp_path / call["task_id"] / "focused_plans").glob("focused_compilation_*/*.json"))
    assert files
    files[0].write_text("{}")
    with pytest.raises(ValueError, match="focused compilation"):
        _inspect(bridge, call)


@pytest.mark.parametrize("method", list(RECIPES))
def test_all_method_known_output_fields(method):
    contents = {name: TABLES.get(name, "fixture\n").encode() for name in RECIPES[method]["outputs"]}
    contents["result.json"] = json.dumps(_payload(method)).encode()
    summary = _summarize(method, contents, {})
    assert summary["limitations"] == RECIPES[method]["limits"]
    assert summary["warnings"][0] == "Recorded R warning"
    assert summary["n"]
    if method == "genomic_association":
        assert [r["n"]["value"] for r in summary["key_results"][:4]] == [2, 3, 4, 5]
        assert summary["key_results"][4]["odds_ratio"] == 0.8
        assert summary["key_results"][4]["ci_low"] == 0.2
        assert summary["key_results"][4]["ci_high"] == 2.5
        assert summary["key_results"][4]["p_value"] == 0.7
    elif method == "preranked_enrichment":
        assert summary["n"]["tested"]["value"] == 2
        assert summary["n"]["below_alpha"]["value"] == 1
        assert summary["key_results"][0]["NES"] == 1.8
    elif method == "single_cell_preprocess":
        assert summary["n"]["input_cells"]["value"] == 3
        assert summary["n"]["kept_cells"]["value"] == 2
        assert summary["n"]["removed_cells"]["value"] == 1
        assert [r["n"]["value"] for r in summary["key_results"]] == [1, 1]


def test_mcp_summary_is_thin_forwarder(monkeypatch):
    from pca_research_agent import mcp_server

    calls = []
    monkeypatch.setattr(mcp_server.bridge, "summarize_recipe_result",
                        lambda *args: calls.append(args) or {"sentinel": True})
    assert mcp_server.summarize_recipe_result("task", "plan", "node") == {"sentinel": True}
    assert calls == [("task", "plan", "node")]


def test_exact_cohort_summary_and_scalar_warning():
    payload = _payload("cohort_selection")
    payload["warnings"] = "One verbatim warning"
    contents = {name: TABLES[name].encode() for name in RECIPES["cohort_selection"]["outputs"]}
    contents["result.json"] = json.dumps(payload).encode()
    outputs = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    assert _summarize("cohort_selection", contents, outputs) == {
        "status": "SCIENTIFIC_REVIEW_REQUIRED", "method": "cohort_selection",
        "n": {
            "selected_samples": {"value": 2, "unit": "samples", "denominator": 3,
                                 "population": "input samples", "label": "n = 2 samples"},
            "excluded_samples": {"value": 1, "unit": "samples", "denominator": 3,
                                 "population": "input samples", "label": "n = 1 samples"},
            "selected_patients": {"value": 2, "unit": "patients", "denominator": None,
                                  "population": "input patients not recorded", "label": "n = 2 patients"},
            "excluded_patients": {"value": None, "unit": "patients", "denominator": None,
                                  "population": "input patients not recorded", "label": "n = unavailable patients"},
        },
        "key_results": [{"exclusion_reason": "stage", "n": {
            "value": 1, "unit": "samples", "denominator": 1,
            "population": "excluded samples", "label": "n = 1 samples"}}],
        "warnings": ["One verbatim warning", ("Excluded patient counts and input patient denominator are unavailable: "
                     "selection_audit.tsv records sample_id only.")],
        "limitations": RECIPES["cohort_selection"]["limits"], "outputs": outputs,
        "claim_level": "ASSOCIATION_ONLY", "execution_authorized": False,
    }


def test_de_top_ten_and_configured_alpha():
    payload = _payload("differential_expression")
    payload["parameters"]["alpha"] = 0.1
    header = TABLES["differential_expression.tsv"].splitlines()[0]
    data = header + "\n" + "".join(
        f"g{i}\t10\t1\t0.2\t2\t0.01\t{i / 100}\tNONE\n" for i in reversed(range(1, 13)))
    summary = _summarize("differential_expression", {
        "result.json": json.dumps(payload).encode(), "differential_expression.tsv": data.encode(),
    }, {})
    assert summary["n"]["tested"]["value"] == 12
    assert summary["n"]["below_alpha"]["value"] == 9
    assert [r["gene_id"] for r in summary["key_results"]] == [f"g{i}" for i in range(1, 11)]


COMPARISONS = {
    "survival_cox": "exposure `group` = 1 vs 0 (reference 0)",
    "genomic_association": (
        "feature_a `AR` (1 vs 0) and feature_b `PTEN` (1 vs 0); "
        "OR > 1 means co-occurrence beyond independence "
        "(2×2 rows = feature_a 1, 0; columns = feature_b 1, 0)"),
    "differential_expression": (
        "`B` vs `A` on `condition`; positive log2FoldChange = higher in `B`"),
    "preranked_enrichment": (
        "rank_definition = `DESeq2 Wald statistic`; positive NES = enrichment at the top "
        "of the ranking as defined (highest rank statistic first)"),
}


@pytest.mark.parametrize("method", COMPARISONS)
def test_exact_comparisons(method):
    contents = {name: TABLES.get(name, "fixture\n").encode() for name in RECIPES[method]["outputs"]}
    contents["result.json"] = json.dumps(_payload(method)).encode()
    summary = _summarize(method, contents, {})
    if method == "survival_cox":
        assert summary["key_results"][0]["comparison"] == COMPARISONS[method]
    else:
        assert summary["comparison"] == COMPARISONS[method]
    if method == "genomic_association":
        assert summary["key_results"][4]["comparison"] == COMPARISONS[method]
    if method == "differential_expression":
        assert summary["paired"] is False and summary["pair_by"] is None


@pytest.mark.parametrize("kind,expected", [
    ("categorical", "exposure `group` = treated vs control (reference control)"),
    ("continuous", "exposure `group`: per 1-unit increase"),
    ("missing", "exposure `group`: comparison unavailable in kernel outputs"),
])
def test_cox_coding_and_covariate_comparisons(kind, expected):
    payload = _payload("survival_cox")
    payload["exposure_coding"] = ({} if kind == "missing" else {
        "group": {"kind": kind, "level": "treated", "reference": "control"}})
    contents = {"result.json": json.dumps(payload).encode(),
                "cox.tsv": (TABLES["cox.tsv"] + "age\t1.1\t1.0\t1.2\t0.04\n").encode(),
                "ph_diagnostics.tsv": TABLES["ph_diagnostics.tsv"].encode()}
    rows = _summarize("survival_cox", contents, {})["key_results"]
    assert rows[0]["comparison"] == expected
    assert rows[1]["comparison"] == "adjusted covariate"


@pytest.mark.parametrize("pair_by", [None, [], {}, "patient_id"])
def test_fake_de_pairing(pair_by):
    payload = _payload("differential_expression")
    payload["parameters"].update(reference="B", contrast="A", pair_by=pair_by)
    summary = _summarize("differential_expression", {
        "result.json": json.dumps(payload).encode(),
        "differential_expression.tsv": TABLES["differential_expression.tsv"].encode(),
    }, {})
    assert summary["comparison"] == "`A` vs `B` on `condition`; positive log2FoldChange = higher in `A`"
    assert summary["paired"] == bool(pair_by)
    assert summary["pair_by"] == (pair_by or None)


def _summarize_real_output(method, output):
    contents = {name: (output / name).read_bytes() for name in RECIPES[method]["outputs"]}
    contents["result.json"] = (output / "result.json").read_bytes()
    summary = _summarize(method, contents, {})
    assert not any("colClasses" in w for w in summary["warnings"])
    return summary


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
@pytest.mark.parametrize("kind", ["binary", "categorical", "continuous", "logical"])
def test_real_r_cox_comparisons(tmp_path, kind):
    from tests.integration.test_first_release_kernels import execute, write_table

    rng = random.Random(42)
    rows = []
    for i in range(120):
        group = i % 3 if kind == "categorical" else i % 2
        value = ["zeta", "alpha", "middle"][group] if kind == "categorical" else group
        if kind == "logical":
            value = "TRUE" if group else "FALSE"
        if kind == "continuous":
            value = rng.gauss(0, 1)
        rows.append([f"{i:04d}", rng.expovariate(0.1), 1, value, rng.uniform(40, 80)])
    table = write_table(tmp_path, "survival.tsv", ["patient_id", "t", "event", "group", "age"], rows)
    output, _ = execute(tmp_path, "survival_cox", {"table": table}, {
        "time": "t", "event": "event", "exposure": "group", "covariates": ["age"],
        "endpoint": "synthetic", "time_unit": "days", "time_origin": "baseline",
        "competing_events": False})
    summary = _summarize_real_output("survival_cox", output)
    comparisons = {r["term"]: r["comparison"] for r in summary["key_results"] if "hr" in r}
    expected = {"age": "adjusted covariate"}
    if kind == "categorical":
        expected.update(groupmiddle="exposure `group` = middle vs alpha (reference alpha)",
                        groupzeta="exposure `group` = zeta vs alpha (reference alpha)")
    elif kind == "logical":
        expected["groupTRUE"] = "exposure `group` = TRUE vs FALSE (reference FALSE)"
    else:
        expected["group"] = (COMPARISONS["survival_cox"] if kind == "binary"
                             else "exposure `group`: per 1-unit increase")
    assert comparisons == expected


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
@pytest.mark.parametrize("paired", [False, True])
def test_real_r_de_comparison_and_pairing(tmp_path, paired):
    from tests.integration.test_first_release_kernels import count_fixture, execute, write_table

    counts, meta = count_fixture(tmp_path)
    if paired:
        meta = write_table(tmp_path, "pairs.tsv", ["sample_id", "patient_id", "condition"],
                           [[f"s{i}", f"p{i % 4}", "A" if i < 4 else "B"] for i in range(8)])
    output, _ = execute(tmp_path, "differential_expression", {"counts": counts, "metadata": meta}, {
        "condition": "condition", "reference": "B", "contrast": "A", "covariates": [],
        "pair_by": "patient_id" if paired else None, "alpha": 0.05})
    summary = _summarize_real_output("differential_expression", output)
    assert summary["comparison"] == "`A` vs `B` on `condition`; positive log2FoldChange = higher in `A`"
    assert summary["paired"] is paired
    assert summary["pair_by"] == ("patient_id" if paired else None)


def test_single_covariate_survives_r_auto_unboxing():
    # R's jsonlite writes ["AGE"] as "AGE"; never iterate it as characters.
    from pca_research_agent.analysis.result_summary import _list_parameters

    assert _list_parameters({"covariates": "AGE"})["covariates"] == ["AGE"]
    assert _list_parameters({"covariates": ["AGE", "SEX"]})["covariates"] == ["AGE", "SEX"]
    assert _list_parameters({"covariates": []})["covariates"] == []


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_gene_frequency_wilson_and_distributions(tmp_path):
    from pca_research_agent.analysis.recipe_figures import run_figure_script
    from pca_research_agent.analysis.result_summary import _summarize
    from tests.integration.test_first_release_kernels import execute, write_table

    for kind in ("cna", "mutation", "alteration"):
        root = tmp_path / kind
        root.mkdir()
        p = {"mode": "gene_frequency", "gene": "PPP2R2A", "kind": kind}
        if kind != "mutation":
            p["cna_states"] = [-1]
        fields = ["patient_id", "PPP2R2A" if kind == "mutation" else "PPP2R2A_ALTERED"]
        if kind != "mutation":
            fields.append("PPP2R2A_CNA")
        if kind != "cna":
            fields.append("PPP2R2A_CLASSES")
        rows = [[f"p{i}", int(i < 205), *([-1 if i < 205 else 0] if kind != "mutation" else []),
                 *(["Missense_Mutation;Nonsense_Mutation" if i < 205 else ""] if kind != "cna" else [])]
                for i in range(492)]
        table = write_table(root, "data.tsv", fields, rows)
        output, result = execute(root, "genomic_association", {"table": table}, p)
        f = result["frequency"]
        assert f["n"] == 492 and f["carriers"] == 205
        assert f["proportion"] == pytest.approx(205/492)
        assert round(f["ci_low"], 4) == 0.3739
        assert round(f["ci_high"], 4) == 0.4607
        assert f["p_value"] is None
        contents = {name: (output / name).read_bytes() for name in ("result.json", "association.tsv", "contingency.tsv")}
        summary = _summarize("genomic_association", contents, {})
        if kind != "mutation":
            assert summary["per_state_counts"] == [
                {"state": state, "n": 205 if state == -1 else 287 if state == 0 else 0} for state in range(-2, 3)]
        if kind != "cna":
            assert summary["per_class_counts"] == [
                {"variant_class": c, "n": 205} for c in ("Missense_Mutation", "Nonsense_Mutation")]
        figure = run_figure_script({"method": "genomic_association", "parameters": p, "outputs_dir": str(output)})
        assert figure.returncode == 0, figure.stderr
        figures = json.loads((root / "figures/figures.json").read_text())
        assert "n = 492" in figures["figures"][0]["caption"]
        assert (root / "figures/genomic_association.png").stat().st_size > 1000

    for carriers in (0, 1):
        root = tmp_path / f"boundary{carriers}"
        root.mkdir()
        p = {"mode": "gene_frequency", "gene": "TP53", "kind": "mutation"}
        table = write_table(root, "data.tsv", ["patient_id", "TP53", "TP53_CLASSES"],
                            [["p0", carriers, "Missense_Mutation" if carriers else ""]])
        output, result = execute(root, "genomic_association", {"table": table}, p)
        f = result["frequency"]
        assert f["carriers"] == carriers and f["n"] == 1
        assert 0 <= f["ci_low"] <= f["proportion"] <= f["ci_high"] <= 1
        figure = run_figure_script({"method": "genomic_association", "parameters": p, "outputs_dir": str(output)})
        assert figure.returncode == 0, figure.stderr
