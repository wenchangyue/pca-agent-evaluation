"""One readable report from verified outputs, including continuous Cox exposure."""

import hashlib
import json
import math
import os
import statistics

import pytest

from pca_research_agent.analysis import recipe_figures, recipe_runner
from pca_research_agent.analysis.dataset_passport import _digest
from pca_research_agent.analysis.recipe_report import report_text
from pca_research_agent.analysis.result_summary import _summarize, summarize_loaded
from tests.unit.test_recipe_figures import _assert_png, _execute
from tests.unit.test_recipe_result_summary import METHODS, TABLES, _args, _path, _payload, _runner
from tests.unit.test_recipe_task_path import _local_confirmation

HEADINGS = ["Question", "Data", "Cohort flow", "Main result", "Figure(s)", "Checks",
            "What this does not show", "Provenance"]


def _fake_figures(request):
    from pathlib import Path
    from subprocess import CompletedProcess

    figures = Path(request["outputs_dir"]).parent / "figures"
    figures.mkdir()
    (figures / "figures.json").write_text(json.dumps({"figures": [], "notes": []}))
    return CompletedProcess([], 0, "", "")


@pytest.mark.parametrize("method", METHODS)
def test_native_report(tmp_path, monkeypatch, method):
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    monkeypatch.setattr(recipe_figures, "run_figure_script", _fake_figures)
    bridge, call, directory = _execute(tmp_path, method)
    report = bridge.render_recipe_report(**_args(call))
    path = directory / "report.md"
    text = path.read_text()
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == HEADINGS
    assert report["status"] == "SCIENTIFIC_REVIEW_REQUIRED"
    assert report["execution_authorized"] is False
    assert report["report_artifact"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.stat().st_mode & 0o777 == 0o600
    assert report["report_artifact"]["media_type"] == "text/markdown"
    html_path = directory / "report.html"
    task_path = tmp_path / call["task_id"] / "REPORT.html"
    html = html_path.read_text()
    assert html_path.read_bytes() == task_path.read_bytes()
    assert 'src="http' not in html and "<script" not in html
    for key, target in [("report_html_artifact", html_path), ("task_report_artifact", task_path)]:
        assert report[key]["media_type"] == "text/html"
        assert report[key]["relative_path"] == target.relative_to(tmp_path).as_posix()
        assert report[key]["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
        assert target.stat().st_mode & 0o777 == 0o600

    assert "owned-synthetic-study" in text or method == "cohort_selection"
    assert "not causal" in text and "ASSOCIATION_ONLY" in text
    assert "outputs/sessionInfo.txt" in text
    with pytest.raises(ValueError, match="already exists"):
        bridge.render_recipe_report(**_args(call))


@pytest.mark.parametrize("name", ["cox.tsv", "result.json", "sessionInfo.txt", "cox_model.rds"])
def test_report_refuses_tampered_output(tmp_path, monkeypatch, name):
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    monkeypatch.setattr(recipe_figures, "run_figure_script", _fake_figures)
    bridge, call, directory = _execute(tmp_path, "survival_cox")
    (directory / "outputs" / name).write_text("tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        bridge.render_recipe_report(**_args(call))
    assert not (directory / "report.md").exists()
    assert not (directory / "figures").exists()


def _public_summary_fixture(tmp_path):
    directory = tmp_path / "task" / "analyses" / "run" / "outputs"
    directory.mkdir(parents=True)
    table = tmp_path / "task" / "table.tsv"
    table.write_text("patient_id\ttime\tevent\tgroup\np1\t1\t1\t2\np2\t2\t0\t3\n")
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    (directory.parent / "request.json").write_text(json.dumps({"inputs": {"table": str(table)}}))
    item = {"dataset_id": "public-study", "release_id": "UA-test", "source_type": "PUBLIC_RELEASE",
            "sha256": digest}
    binding = {"inputs": {"table": item}, "statistical_unit": "PATIENT"}
    manifest = {"method": "survival_cox", "task_id": "task", "inputs": {"table": digest},
                "outputs": {}, "admission_binding": binding, "admission_binding_sha256": _digest(binding)}
    fetch = {"inputs": {"table": {"artifact": {"sha256": digest}}}, "source_patient_count": 5,
             "row_counts": {"table": 2}, "retrieved_at_utc": "2026-10-15T00:00:00Z",
             "assessment_id": "UA-test", "dropped_counts": {
                 "not_assayed": 1, "missing_required_values": 2, "missing:group": 2, "missing:time": 1}}
    fetch_path = table.parent / "fetch_manifest.json"
    fetch_path.write_text(json.dumps(fetch))
    contents = {"result.json": json.dumps(_payload("survival_cox")).encode(),
                "cox.tsv": TABLES["cox.tsv"].encode(),
                "ph_diagnostics.tsv": TABLES["ph_diagnostics.tsv"].encode()}
    return directory, manifest, contents, fetch_path


@pytest.mark.parametrize("pin", [False, True])
def test_public_flow_counts_and_hash_mismatch(tmp_path, pin):
    directory, manifest, contents, path = _public_summary_fixture(tmp_path)
    if pin:
        manifest["fetch_manifest_artifact"] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    flow = summary["cohort_flow"]
    assert flow["source_n"] == {"value": 5, "unit": "patients"}
    assert flow["source_n"]["value"] - sum(r["n"] for r in flow["excluded"]) == flow["analyzed_n"] == 2
    assert flow["events"] == 1
    assert summary["missing_counts"]["missing:group"] == 2
    fetch = json.loads(path.read_text())
    if pin:
        fetch["source_patient_count"] = 9
    else:
        fetch["inputs"]["table"]["artifact"]["sha256"] = "0" * 64
    path.write_text(json.dumps(fetch))
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    assert "cohort_flow" not in summary
    assert "hash mismatch" in summary["limitations"]


def test_mcp_report_forwarder(monkeypatch):
    from pca_research_agent import mcp_server
    calls = []
    monkeypatch.setattr(mcp_server.bridge, "render_recipe_report",
                        lambda *args: calls.append(args) or {"sentinel": True})
    assert mcp_server.render_recipe_report("task", "plan", "node") == {"sentinel": True}
    assert calls == [("task", "plan", "node")]


@pytest.mark.parametrize("method", ["genomic_association", "preranked_enrichment", "single_cell_preprocess"])
def test_other_report_sections(method):
    from pca_research_agent.analysis.recipes import RECIPES
    contents = {name: TABLES.get(name, "fixture\n").encode() for name in RECIPES[method]["outputs"]}
    contents["result.json"] = json.dumps(_payload(method)).encode()
    summary = _summarize(method, contents, {})
    summary["data"] = {"inputs": {}, "statistical_unit": "unavailable", "retrieved_at_utc": "unavailable"}
    text = report_text("Synthetic question", summary, {"inputs": {}, "outputs": {}}, {"figures": []})
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == HEADINGS
    assert "forest" not in text


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_continuous_report(tmp_path):
    bridge, call = _path(tmp_path, "survival_cox")
    item = call["inputs"]["table"]["artifact"]
    path = tmp_path / item["relative_path"]
    lines = path.read_text().splitlines()
    rows = [line.split("\t") for line in lines[1:]]
    # Deterministic continuous synthetic exposure, without changing the recipe.
    for i, row in enumerate(rows):
        row[-1] = str((i * 17 % 83) / 10)
    path.write_text(lines[0] + "\n" + "\n".join("\t".join(row) for row in rows) + "\n")
    item.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), byte_size=path.stat().st_size)
    bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    executed = bridge.execute_task_recipe(**call)
    assert executed["status"] == "SCIENTIFIC_REVIEW_REQUIRED", executed
    rendered = bridge.render_recipe_figures(**_args(call))
    report = bridge.render_recipe_report(**_args(call))
    assert report["figures"] == rendered["figures"]
    report_path = tmp_path / report["report_artifact"]["relative_path"]
    text = report_path.read_text()
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == HEADINGS
    assert "per 1-unit increase" in text
    assert "per 1 SD increase (SD = " in text and "sample SD" in text
    html = report_path.with_suffix(".html").read_text()
    assert "data:image/png;base64," in html
    assert "per 1 SD increase (SD = " in html
    summary = bridge.summarize_recipe_result(**_args(call))
    unit_row, sd_row = [row for row in summary["key_results"] if "hr" in row]
    sd = statistics.stdev(float(row[-1]) for row in rows)
    assert sd_row["exposure_sd"] == pytest.approx(sd)
    assert sd_row["hr"] == pytest.approx(unit_row["hr"] ** sd)
    assert sd_row["ci_low"] == pytest.approx(unit_row["ci_low"] ** sd)
    assert sd_row["ci_high"] == pytest.approx(unit_row["ci_high"] ** sd)
    assert sd_row["p_value"] == unit_row["p_value"]

    assert "No Kaplan-Meier" in text
    assert len(report["figures"]) == 1
    _assert_png(report_path.parent / "figures" / "survival_cox_forest.png")
    flow = bridge.summarize_recipe_result(**_args(call))["cohort_flow"]
    assert flow["source_n"]["value"] - sum(row["n"] for row in flow["excluded"]) == flow["analyzed_n"] == 80
    assert f"n = {flow['events']} events" in text


@pytest.mark.parametrize("change", ["unchanged", "tampered", "missing", "legacy", "inline"])
def test_report_reuses_recorded_figures(tmp_path, monkeypatch, change):
    from subprocess import CompletedProcess

    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    bridge, call, directory = _execute(tmp_path, "survival_cox")
    folder = directory / "figures"

    def render(request):
        folder.mkdir()
        (folder / "test.png").write_bytes(b"fixture figure bytes")
        (folder / "figures.json").write_text(json.dumps({
            "figures": [{"file": "test.png", "caption": "Synthetic figure; n = 80"}],
            "notes": [],
        }))
        return CompletedProcess([], 0, "", "")

    monkeypatch.setattr(recipe_figures, "run_figure_script", render)
    rendered = bridge.render_recipe_figures(**_args(call))
    hashes_path = folder / "figure_hashes.json"
    hashes = json.loads(hashes_path.read_text())
    assert hashes == {"test.png": rendered["figures"][0]["sha256"]}
    assert hashes_path.stat().st_mode & 0o777 == 0o600
    if change == "tampered":
        (folder / "test.png").write_bytes(b"tampered")
    elif change == "missing":
        (folder / "test.png").unlink()
    elif change in {"legacy", "inline"}:
        hashes_path.unlink()
        if change == "inline":
            (folder / "figures.json").write_text(json.dumps(rendered))
    before = {p: p.read_bytes() for p in folder.iterdir()}

    def unexpected_render(request):
        pytest.fail("Existing figures must never be rendered again")

    monkeypatch.setattr(recipe_figures, "run_figure_script", unexpected_render)
    if change in {"tampered", "missing"}:
        with pytest.raises(ValueError, match="hash mismatch|missing figure"):
            bridge.render_recipe_report(**_args(call))
        assert not (directory / "report.md").exists()
    else:
        report = bridge.render_recipe_report(**_args(call))
        text = (directory / "report.md").read_text()
        if change == "legacy":
            assert report["figures"] == []
            assert "Figures rendered before hash recording; not included" in text
            assert "![" not in text
        else:
            assert report["figures"] == rendered["figures"]
            assert hashes["test.png"] in text
    assert {p: p.read_bytes() for p in folder.iterdir()} == before


def test_task_report_collision(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    monkeypatch.setattr(recipe_figures, "run_figure_script", _fake_figures)
    bridge, call, directory = _execute(tmp_path, "survival_cox")
    first = tmp_path / call["task_id"] / "REPORT.html"
    first.write_text("Existing first report")
    report = bridge.render_recipe_report(**_args(call))
    second = first.with_name(f"REPORT_{directory.name}.html")
    assert first.read_text() == "Existing first report"
    assert second.read_bytes() == (directory / "report.html").read_bytes()
    assert report["task_report_artifact"]["relative_path"] == second.relative_to(tmp_path).as_posix()
    assert second.stat().st_mode & 0o777 == 0o600


def test_continuous_sd_complete_cases_and_html_escaping(tmp_path):
    directory, manifest, contents, _ = _public_summary_fixture(tmp_path)
    table = tmp_path / "task" / "table.tsv"
    table.write_text("patient_id\ttime\tevent\tgroup\tage\n"
                     "p1\t1\t1\t2\t50\np2\t2\t0\t4\t60\n"
                     "p3\t3\t1\t100\tNA\np4\tNA\t1\t200\t70\n"
                     "p5\t3\t\t300\t70\np6\t3\t1\tNaN\t70\n")
    manifest["inputs"]["table"] = hashlib.sha256(table.read_bytes()).hexdigest()
    payload = _payload("survival_cox")
    payload["parameters"].update(time="time", event="event")
    payload["exposure_coding"] = {"group": {"kind": "continuous"}}
    contents["result.json"] = json.dumps(payload).encode()
    contents["cox.tsv"] = (TABLES["cox.tsv"] + "age<b>\t1.1\t1.01\t1.2\t0.03\n").encode()
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    unit, adjusted, sd = [row for row in summary["key_results"] if "hr" in row]
    assert sd["exposure_sd"] == pytest.approx(math.sqrt(2))
    assert sd["sd_n"] == 2 and sd["sd_ddof"] == 1
    for key in ("hr", "ci_low", "ci_high"):
        assert sd[key] == pytest.approx(unit[key] ** math.sqrt(2))
    assert sd["p_value"] == unit["p_value"]
    assert unit["display_label"] == "group, per 1-unit increase"
    assert adjusted["display_label"] == "age<b> (adjusted)"
    figures = {"figures": [{"file": "test.png", "caption": "Figure <b>; n = 2", "sha256": "abc"}]}
    html = report_text('<script>alert("x")</script>', summary, manifest, figures,
                       image_bytes={"test.png": b"test image"})
    assert "age&lt;b&gt; (adjusted)" in html and "age<b>" not in html
    assert "&lt;script&gt;" in html and "<script" not in html
    assert "data:image/png;base64," in html and 'src="http' not in html
    assert "per 1 SD increase (SD = " in html and "sample SD" in html
    table.write_text("tampered")
    with pytest.raises(ValueError, match="Input hash mismatch"):
        summarize_loaded(tmp_path, manifest, directory, contents)


def test_exclusion_display(tmp_path):
    directory, manifest, contents, _ = _public_summary_fixture(tmp_path)
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    text = report_text("Question", summary, manifest, {"figures": []})
    assert "Missing a required value (see per-variable counts)" in text
    assert "Not profiled by the assay" in text
    assert "Missing group" in text and "Missing time" in text
    assert "missing_required_values" not in text and "not_assayed" not in text


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_declared_exposure_groups_report(tmp_path):
    import csv
    import random

    from tests.unit.test_recipe_groups import MAP, THRESHOLD

    for kind, declaration in [("map", MAP), ("threshold", THRESHOLD)]:
        root = tmp_path / kind
        root.mkdir()
        bridge, call = _path(root, "survival_cox")
        call["parameters"]["exposure_groups"] = declaration
        item = call["inputs"]["table"]["artifact"]
        path = root / item["relative_path"]
        rng = random.Random(42)
        labels = list(declaration["groups"]) if kind == "map" else ["younger", "older"]
        expected = {label: {"label": label, "n": 0, "events": 0} for label in labels}
        with path.open("w") as stream:
            writer = csv.writer(stream, delimiter="\t")
            p = call["parameters"]
            writer.writerow(["patient_id", p["time"], p["event"], p["exposure"], *p["covariates"]])
            for i in range(160):
                high = i % 2
                raw = ("T3A" if high else "T2A") if kind == "map" else ("61" if high else "60")
                time = rng.expovariate((4 if high else 1) / 15)
                event = int(time < 25)
                expected[labels[high]]["n"] += 1
                expected[labels[high]]["events"] += event
                writer.writerow([f"p{i}", min(time, 25), event, raw, *[rng.uniform(40, 80) for _ in p["covariates"]]])
            # Case/whitespace must not silently match; non-numeric thresholds are excluded.
            bad_values = ["t2a", " T2A", "unknown"] if kind == "map" else ["unknown", "sixty", "bad"]
            for i, raw in enumerate(bad_values):
                writer.writerow([f"bad{i}", 12, 1, raw, *[60 for _ in p["covariates"]]])
        item.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), byte_size=path.stat().st_size)
        bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
        executed = bridge.execute_task_recipe(**call)
        assert executed["status"] == "SCIENTIFIC_REVIEW_REQUIRED", executed
        summary = bridge.summarize_recipe_result(**_args(call))
        assert summary["exposure_grouping"] == declaration
        assert summary["exposure_group_counts"] == list(expected.values())
        flow = summary["cohort_flow"]
        assert flow["source_n"]["value"] == 163 and flow["analyzed_n"] == 160
        reason = "Exposure value not in a declared group" if kind == "map" else "Exposure value is not a finite number"
        assert flow["excluded"] == [{"reason": reason, "n": 3}]
        exposure = next(row for row in summary["key_results"] if row.get("comparison", "").startswith(p["exposure"] + ":"))
        assert exposure["comparison"] == f"{p['exposure']}: {labels[1]} vs {labels[0]}"
        assert exposure["hr"] > 2
        report = bridge.render_recipe_report(**_args(call))
        report_path = root / report["report_artifact"]["relative_path"]
        for text in (report_path.read_text(), report_path.with_suffix(".html").read_text()):
            assert reason in text and "Declared exposure groups" in text
            assert labels[0] in text and labels[1] in text
            assert "T2B" in text if kind == "map" else "60" in text
        assert len(report["figures"]) == 2
        km_caption = report["figures"][0]["caption"]
        assert f"{p['exposure']}: {labels[1]} vs {labels[0]}" in km_caption
        assert p["exposure"] + labels[1] not in km_caption
        assert "Log-rank (KM)" in report_path.read_text()
        assert "Log-rank (KM)" in report["figures"][0]["caption"]
        logrank = next(row for row in summary["key_results"] if row.get("test") == "Log-rank (KM)")
        assert logrank["n"]["value"] == 160
        assert "No Kaplan-Meier" not in report_path.read_text()
        payload = json.loads((report_path.parent / "outputs/result.json").read_text())
        assert list(payload["exposure_coding"].values()) == [
            {"kind": "categorical", "level": labels[1], "reference": labels[0]}]


def test_grouping_summary_report_public_flow(tmp_path):
    directory, manifest, contents, _ = _public_summary_fixture(tmp_path)
    payload = json.loads(contents["result.json"])
    grouping = {"kind": "map", "reference": "low", "groups": {"low": ["2"], "high": ["4", "5"]}}
    payload.update(exposure_grouping=grouping,
                   exposure_group_counts=[{"label": "low", "n": 1, "events": 1},
                                          {"label": "high", "n": 0, "events": 0}],
                   exposure_group_exclusions=[{"reason": "Exposure value not in a declared group", "n": 1}],
                   n_patients=1,
                   exposure_coding={"group": {"kind": "categorical", "level": "high", "reference": "low"}})
    payload["parameters"]["exposure_groups"] = grouping
    contents["result.json"] = json.dumps(payload).encode()
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    assert summary["exposure_grouping"] == grouping
    flow = summary["cohort_flow"]
    assert flow["source_n"]["value"] == 5
    assert sum(row["n"] for row in flow["excluded"]) == 4
    assert flow["analyzed_n"] == 1
    assert summary["key_results"][0]["comparison"] == "group: high vs low"
    text = report_text("Synthetic grouping", summary, manifest, {"figures": []})
    assert '| low | ["2"] | 1 | 1 |' in text
    assert '| high | ["4", "5"] | 0 | 0 |' in text
    assert "Exposure value not in a declared group" in text
    assert "group: high vs low" in text


@pytest.mark.parametrize("classes,description", [
    ({"exclude": ["Silent", "Intron"]}, "non_silent; excluding Silent, Intron"),
    ({"include": ["Missense_Mutation"]}, "Missense_Mutation"),
])
def test_mutation_exposure_report_provenance(tmp_path, classes, description):
    directory, manifest, contents, fetch_path = _public_summary_fixture(tmp_path)
    fetch = json.loads(fetch_path.read_text())
    fetch["mutation_exposure"] = {"gene": "TP53", "profile_id": "study_mutations",
                                  "variant_classes_used": classes}
    fetch_path.write_text(json.dumps(fetch))
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    assert summary["data"]["mutation_exposure"] == fetch["mutation_exposure"]
    for images in (None, {}):
        text = report_text("Mutation association?", summary, manifest, {"figures": []}, image_bytes=images)
        assert f"Exposure: TP53 somatic mutation (variant classes {description}), derived from study_mutations" in text
        assert "Not profiled by the assay" in text


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_gene_by_group_report(tmp_path):
    import subprocess

    from tests.integration.test_first_release_kernels import execute, read_table, write_table

    parameters = {"mode": "gene_by_group", "gene": "SPOP", "group_column": "RACE",
                  "groups": ["Asian", "White"], "variant_classes": "non_silent"}
    # 0/10 has the analytic two-sided exact upper bound 1 - 0.025**(1/10).
    rows = [[f"p{i}", int(i >= 10 and i < 15), "Asian" if i < 10 else "White"] for i in range(20)]
    rows += [["excluded", 1, "Other"]]
    table = write_table(tmp_path, "groups.tsv", ["patient_id", "SPOP", "RACE"], rows)
    output, result = execute(tmp_path, "genomic_association", {"table": table}, parameters)
    counts = read_table(output / "contingency.tsv")
    assert [(r["group"], int(r["n"]), int(r["carriers"])) for r in counts] == [("Asian", 10, 0), ("White", 10, 5)]
    assert float(counts[0]["ci_low"]) == 0
    assert float(counts[0]["ci_high"]) == pytest.approx(1 - 0.025 ** 0.1)
    assert float(counts[1]["ci_low"]) == pytest.approx(0.1870860284473985)
    assert float(counts[1]["ci_high"]) == pytest.approx(0.8129139715526015)
    reference = subprocess.run(["Rscript", "--vanilla", "-e",
        ('f <- fisher.test(matrix(c(0,10,5,5),nrow=2,byrow=TRUE)); '
        'cat(jsonlite::toJSON(c(unname(f$estimate),f$conf.int,f$p.value),digits=16))')],
        capture_output=True, text=True, check=True)
    association = read_table(output / "association.tsv")[0]
    assert [float(association[k]) for k in ("odds_ratio", "ci_low", "ci_high", "p_value")] == pytest.approx(json.loads(reference.stdout))
    assert result["n_patients"] == 20 and result["group_exclusions"][0]["n"] == 1
    contents = {name: (output / name).read_bytes() for name in ("result.json", "contingency.tsv", "association.tsv")}
    summary = _summarize("genomic_association", contents, {})
    summary["data"] = {"inputs": {}, "statistical_unit": "PATIENT", "retrieved_at_utc": "unavailable"}
    summary["cohort_flow"] = {"source_n": {"value": 21, "unit": "patients"}, "analyzed_n": 20,
                              "excluded": result["group_exclusions"]}
    rendered = recipe_figures.run_figure_script({"method": "genomic_association", "parameters": parameters,
        "inputs": {"table": table}, "outputs_dir": str(output), "summary": summary})
    assert rendered.returncode == 0, rendered.stderr
    figures = json.loads((tmp_path / "figures/figures.json").read_text())
    for figure in figures["figures"]:
        png = tmp_path / "figures" / figure["file"]
        _assert_png(png)
        figure["sha256"] = hashlib.sha256(png.read_bytes()).hexdigest()
    text = report_text("Mutation frequency?", summary, {"inputs": {}, "outputs": {}}, figures)
    assert "95% CI (%)" in text and "Clopper" in text and "Fisher's exact test" in text
    assert "Asian vs White" in text and "ASSOCIATION_ONLY" in text
    merged = {k: v for k, v in parameters.items() if k != "groups"}
    merged["group_map"] = {"AA": ["Asian", "Other"], "EA": ["White"]}
    other, payload = execute(tmp_path, "genomic_association", {"table": table}, merged, label="mapped")
    counts = read_table(other / "contingency.tsv")
    assert [(row["group"], int(row["n"])) for row in counts] == [("AA", 11), ("EA", 10)]
    assert len(read_table(other / "association.tsv")) == 1
    assert payload["group_exclusions"] == [{"reason": "Group not requested", "n": 0}]
    merged["group_map"] = {"AA": ["Asian", "asian"], "EA": ["White", "WHITE"]}
    other, payload = execute(tmp_path, "genomic_association", {"table": table}, merged, label="unmapped")
    assert payload["group_exclusions"] == [{"reason": "Group not requested", "n": 1}]
    assert read_table(other / "association.tsv") == read_table(output / "association.tsv")
    mapped_contents = {name: (other / name).read_bytes() for name in contents}
    mapped_summary = _summarize("genomic_association", mapped_contents, {})
    mapped_summary["data"] = summary["data"]
    mapped_text = report_text("Mutation frequency?", mapped_summary, {"inputs": {}, "outputs": {}}, {"figures": []})
    assert "Declared group map" in mapped_text and '"asian"' in mapped_text
    # One / three groups and an absent declared group remain descriptive, with no Fisher test.
    for label, groups in [("single", ["Asian"]), ("three", ["Asian", "White", "Other"]),
                          ("empty", ["Asian", "Absent"])]:
        other, payload = execute(tmp_path, "genomic_association", {"table": table},
                                  {**parameters, "groups": groups}, label=label)
        assert not read_table(other / "association.tsv")
        assert len(read_table(other / "contingency.tsv")) == len(groups)
        assert "requires exactly two nonempty groups" in payload["comparison"]


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_logrank_and_few_event_thresholds(tmp_path):
    import random
    import subprocess

    from tests.integration.test_first_release_kernels import execute, write_table

    # Boundary cases: 19 vs 20 total; 4 vs 5 in the smaller group.
    for label, events, categorical in [("total19", (9, 10), False), ("total20", (10, 10), False),
                                       ("group4", (4, 20), True), ("group5", (5, 20), True),
                                       ("three", (6, 7, 8), True)]:
        root = tmp_path / label
        root.mkdir()
        rng = random.Random(42)
        rows = [[f"p{group}_{i}", rng.uniform(1, 50), int(i < events[group]),
                 chr(65 + group) if categorical else group]
                for group in range(len(events)) for i in range(30)]
        table = write_table(root, "survival.tsv", ["patient_id", "time", "event", "exposure"], rows)
        p = {"time": "time", "event": "event", "exposure": "exposure", "covariates": [],
             "endpoint": "synthetic", "time_unit": "months", "time_origin": "baseline", "competing_events": False}
        output, result = execute(root, "survival_cox", {"table": table}, p)
        reference = subprocess.run(["Rscript", "--vanilla", "-e",
            ('x <- read.delim(commandArgs(TRUE)[1]); f <- survival::survdiff(survival::Surv(time,event) ~ exposure,x); '
            'cat(jsonlite::toJSON(list(chi_square=unname(f$chisq),df=length(f$n)-1,'
            'p_value=pchisq(f$chisq,length(f$n)-1,lower.tail=FALSE)),auto_unbox=TRUE,digits=16))'), table],
            capture_output=True, text=True, check=True)
        expected = json.loads(reference.stdout)
        assert result["log_rank"] == pytest.approx({**expected, "n": 30 * len(events)})
        warnings = result["warnings"]
        if isinstance(warnings, str):
            warnings = [warnings]
        few = [w for w in warnings if w.startswith("FEW_EVENTS:")]
        assert bool(few) == (label in {"total19", "group4"})
        assert result["event_counts"]["total"] == sum(events)
        assert list(result["event_counts"]["by_group"].values()) == list(events)
        if len(events) == 2:
            assert result["exposure_group_counts"] == [
                {"label": chr(65 + i) if categorical else str(i), "n": 30, "events": value}
                for i, value in enumerate(events)]
        contents = {name: (output / name).read_bytes() for name in ("result.json", "cox.tsv", "ph_diagnostics.tsv")}
        summary = _summarize("survival_cox", contents, {})
        summary["data"] = {"inputs": {}, "statistical_unit": "PATIENT", "retrieved_at_utc": "unavailable"}
        text = report_text("Survival?", summary, {"inputs": {}, "outputs": {}}, {"figures": []})
        assert "Log-rank (KM)" in text and "Chi-square" in text
        if len(events) == 2:
            assert summary["exposure_group_counts"] == result["exposure_group_counts"]
            assert "Exposure level" in text
        if few:
            assert text.count("FEW_EVENTS:") == 2
            assert f"total events = {sum(events)}" in text
            assert f": {events[0]}" in text and f": {events[1]}" in text
        rendered = recipe_figures.run_figure_script({"method": "survival_cox", "parameters": p,
            "inputs": {"table": table}, "outputs_dir": str(output), "summary": summary})
        assert rendered.returncode == 0, rendered.stderr
        figures = json.loads((root / "figures/figures.json").read_text())
        assert "Log-rank (KM)" in figures["figures"][0]["caption"]


def test_gene_by_group_public_flow_and_known_binomial_summary(tmp_path):
    directory, manifest, _, fetch_path = _public_summary_fixture(tmp_path)
    table = tmp_path / "task" / "table.tsv"
    table.write_text("patient_id\tSPOP\tRACE\np1\t0\tAsian\np2\t1\tWhite\n")
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    manifest["method"] = "genomic_association"
    manifest["inputs"]["table"] = digest
    manifest["admission_binding"]["inputs"]["table"]["sha256"] = digest
    manifest["admission_binding_sha256"] = _digest(manifest["admission_binding"])
    fetch = json.loads(fetch_path.read_text())
    fetch["inputs"]["table"]["artifact"]["sha256"] = digest
    fetch["dropped_counts"] = {"not_assayed": 1, "missing_group": 1, "excluded_group": 1}
    fetch_path.write_text(json.dumps(fetch))
    # Exact n=1 binomial intervals: 0/1 -> [0, .975], 1/1 -> [.025, 1].
    payload = {"method": "genomic_association", "status": "SCIENTIFIC_REVIEW_REQUIRED",
               "parameters": {"mode": "gene_by_group", "gene": "SPOP", "group_column": "RACE"},
               "n_patients": 2, "comparison": "Asian vs White; unadjusted", "warnings": []}
    contents = {"result.json": json.dumps(payload).encode(),
                "contingency.tsv": b"group\tn\tcarriers\tproportion\tci_low\tci_high\nAsian\t1\t0\t0\t0\t0.975\nWhite\t1\t1\t1\t0.025\t1\n",
                "association.tsv": b"odds_ratio\tci_low\tci_high\tp_value\tn\n0\t0\t39\t1\t2\n"}
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    assert summary["cohort_flow"] == {"source_n": {"value": 5, "unit": "patients"},
        "excluded": [{"reason": r, "n": 1} for r in ("not_assayed", "missing_group", "excluded_group")],
        "analyzed_n": 2}
    assert summary["key_results"][0]["ci_high"] == 0.975
    assert summary["key_results"][1]["ci_low"] == 0.025
    text = report_text("SPOP by race", summary, manifest, {"figures": []})
    assert "Missing clinical group" in text and "Clinical group not requested" in text
    assert "0.00–97.5" in text and "2.50–100." in text and "n = 1 patients" in text


def test_ci_significant_figures_keep_trailing_zeros():
    from pca_research_agent.analysis.recipe_report import _number
    assert [_number(v, ci=True) for v in (2.1, 0.021, 10.0, 0.0)] == ["2.10", "0.0210", "10.0", "0.00"]


def test_pinned_selection_row_not_duplicated_for_sample_unit():
    # MSKCC demonstration (2026-11-01): with samples as the unit the pinned-selection exclusion is already a flow
    # row; it must not be listed a second time.
    from pca_research_agent.analysis.recipes import RECIPES
    method = "genomic_association"
    contents = {name: TABLES.get(name, "fixture\n").encode() for name in RECIPES[method]["outputs"]}
    contents["result.json"] = json.dumps(_payload(method)).encode()
    summary = _summarize(method, contents, {})
    summary["data"] = {"inputs": {}, "statistical_unit": "samples", "retrieved_at_utc": "unavailable"}
    reason = "Outside the assessment's pinned sample selection"
    flow = {"source_n": {"value": 240, "unit": "samples"}, "excluded": [{"reason": reason, "n": 83}],
            "analyzed_n": 157, "pinned_selection_samples_excluded": 83, "sample_exclusion_reason": reason}
    summary["cohort_flow"] = flow
    assert report_text("Q", summary, {"inputs": {}, "outputs": {}}, {"figures": []}).count(reason) == 1
    flow["source_n"]["unit"] = "patients"
    assert report_text("Q", summary, {"inputs": {}, "outputs": {}}, {"figures": []}).count(reason + " (samples)") == 1
