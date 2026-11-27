"""Real R package execution on generated synthetic data, never public datasets."""
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from pca_research_agent.analysis.recipes import RECIPES, prepare_recipe

SCRIPT = Path(__file__).parents[2] / "src/pca_research_agent/analysis/r/first_release.R"
pytestmark = pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1",
                                reason="Opt-in real local R package fixture checks")


def write_table(root, name, fields, rows):
    path = root / name
    with path.open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(fields)
        writer.writerows(rows)
    return str(path)


def execute(root, method, inputs, parameters, label="result", succeeds=True):
    request = root / f"{label}.json"
    request.write_text(json.dumps({"method": method, "parameters": parameters, "inputs": inputs}))
    output = root / label
    result = subprocess.run([shutil.which("Rscript") or "Rscript", "--vanilla", str(SCRIPT),
                             str(request), str(output)], capture_output=True, text=True, timeout=90, check=False)
    if succeeds:
        failure = output / "failure.json"
        assert result.returncode == 0, failure.read_text() if failure.exists() else result.stderr
        assert set(prepare_recipe(method, parameters)["expected_outputs"]) <= {p.name for p in output.iterdir()}
        report = json.loads((output / "result.json").read_text())
        assert report["status"] == "SCIENTIFIC_REVIEW_REQUIRED"
    else:
        assert result.returncode != 0
        report = json.loads((output / "failure.json").read_text())
        assert report["status"] == "FAILED"
    return output, report


def read_table(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def test_cohort_selection_and_duplicate_patient_guard(tmp_path):
    table = write_table(tmp_path,"metadata.tsv",["sample_id","patient_id","stage"],
                        [["s1","p1","primary"],["s2","p2","mcrpc"],["s3","p1","primary"]])
    params = {"filters":{"stage":["primary"]},"unit":"patient_id"}
    _, fail = execute(tmp_path,"cohort_selection",{"metadata":table},params,succeeds=False)
    assert "repeated samples" in fail["error"]
    params["unit"] = "sample_id"
    _, report = execute(tmp_path,"cohort_selection",{"metadata":table},params,label="sample_selection")
    assert report["n_samples"] == 2 and report["n_patients"] == 1
    assert not report["independence_verified"]


def test_generic_genomics_matches_independent_exact_probability(tmp_path):
    rows = []
    for a,b,n in [(1,1,1),(1,0,9),(0,1,9),(0,0,1)]:
        rows.extend([[f"p{len(rows)+i}",a,b] for i in range(n)])
    table = write_table(tmp_path,"genomics.tsv",["patient_id","feature_X","feature_Y"],rows)
    output, report = execute(tmp_path,"genomic_association",{"table":table},
                              {"feature_a":"feature_X","feature_b":"feature_Y"})
    result = read_table(output/"association.tsv")[0]
    expected = 2 * sum(math.comb(10,k)**2 / math.comb(20,10) for k in (0,1))
    assert float(result["p_value"]) == pytest.approx(expected, rel=1e-9)
    assert float(result["odds_ratio"]) < 1 and report["n_patients"] == 20


def test_cox_parameterized_exposure_and_duplicate_guard(tmp_path):
    rng = random.Random(42)
    rows=[]
    for i in range(160):
        exposure=rng.gauss(0,1); age=rng.uniform(45,80)
        event_time=rng.expovariate(math.exp(0.7*exposure+0.01*(age-60))/15)
        censor=rng.uniform(10,45)
        rows.append([f"p{i}",min(event_time,censor),int(event_time<censor),exposure,age])
    table=write_table(tmp_path,"survival.tsv",["patient_id","months","event","score","age"],rows)
    params={"time":"months","event":"event","exposure":"score","covariates":["age"],
            "endpoint":"synthetic event","time_unit":"months","time_origin":"simulation baseline","competing_events":False}
    output,report=execute(tmp_path,"survival_cox",{"table":table},params)
    # Frozen from this existing fixture before adding optional exposure grouping.
    assert hashlib.sha256((output / "cox.tsv").read_bytes()).hexdigest() == (
        "f159d63c673f7cbc7c66ea838bba62839bd67f031df1293ab900eddcc4572671")
    result=next(r for r in read_table(output/"cox.tsv") if r["term"]=="score")
    assert 0.3<float(result["coef"])<1.2 and report["n_patients"]==160
    rows[-1][0]=rows[0][0]
    table=write_table(tmp_path,"duplicates.tsv",["patient_id","months","event","score","age"],rows)
    _,report=execute(tmp_path,"survival_cox",{"table":table},params,label="duplicate",succeeds=False)
    assert "Repeated statistical unit" in report["error"]


def count_fixture(root, cells=False):
    rng=random.Random(42); n=60 if cells else 8; samples=[f"s{i}" for i in range(n)]
    rows=[]
    for g in range(240):
        values=[int(rng.gammavariate(8,10))*(5 if g<20 and i>=n//2 else 1) for i in range(n)]
        rows.append(["MT1" if g==239 else f"G{g:03d}",*values])
    counts=write_table(root,"counts.tsv",["gene_id",*samples],rows)
    if cells:
        meta=write_table(root,"cells.tsv",["cell_id","patient_id","sample_id"],
                         [[s,f"p{i//15}",f"sample{i//15}"] for i,s in enumerate(samples)])
    else:
        meta=write_table(root,"samples.tsv",["sample_id","patient_id","condition"],
                         [[s,f"p{i}","B" if i>=4 else "A"] for i,s in enumerate(samples)])
    return counts,meta


def test_count_de_and_ranked_pathway_chain(tmp_path):
    counts,meta=count_fixture(tmp_path)
    params={"condition":"condition","reference":"A","contrast":"B","covariates":[],"pair_by":None,"alpha":0.05}
    output,_=execute(tmp_path,"differential_expression",{"counts":counts,"metadata":meta},params)
    table=read_table(output/"differential_expression.tsv")
    assert sum(float(r["log2FoldChange"])>1 for r in table[:20])>=18
    sets=write_table(tmp_path,"sets.tsv",["pathway","gene_id"],
                     [["planted",f"G{g:03d}"] for g in range(20)]+[["background",f"G{g:03d}"] for g in range(100,130)])
    enriched,_=execute(tmp_path,"preranked_enrichment",{"ranks":str(output/"rank_statistics.tsv"),"gene_sets":sets},
                        {"min_size":10,"max_size":100,"gene_set_release":"synthetic-v1","rank_definition":"DESeq2 Wald statistic"},label="enrichment")
    planted=next(r for r in read_table(enriched/"enrichment.tsv") if r["pathway"]=="planted")
    assert float(planted["NES"])>0 and float(planted["padj"])<0.05


def test_single_cell_preprocessing_preserves_donor_counts(tmp_path):
    counts,meta=count_fixture(tmp_path,cells=True)
    output,report=execute(tmp_path,"single_cell_preprocess",{"counts":counts,"metadata":meta},
                           {"min_features":10,"max_features":500,"max_mt_percent":90,
                            "mitochondrial_genes":["MT1"],"n_features":100,"n_pcs":5,
                            "doublet_review":"NOT_APPLICABLE","ambient_review":"NOT_APPLICABLE"})
    assert report["n_input_cells"]==60 and report["n_retained_cells"]==60 and report["n_patients"]==4
    assert len(read_table(output/"cell_pca.tsv"))==60


def test_registry_exposes_all_six_recipe_contracts():
    assert len(RECIPES)==6


@pytest.mark.parametrize("fault,expected", [
    ("fractional_counts", "nonnegative integers"),
    ("metadata_mismatch", "identifiers differ"),
    ("repeated_patient", "Repeated statistical unit"),
    ("nested_covariates", "array of column names"),
])
def test_de_invalid_inputs_fail_closed(tmp_path, fault, expected):
    counts, meta = count_fixture(tmp_path)
    params = {"condition": "condition", "reference": "A", "contrast": "B",
              "covariates": [], "pair_by": None, "alpha": 0.05}
    if fault == "fractional_counts":
        rows = read_table(counts)
        rows[0]["s0"] = "0.5"
        counts = write_table(tmp_path, "bad_counts.tsv", list(rows[0]), [list(r.values()) for r in rows])
    elif fault in {"metadata_mismatch", "repeated_patient"}:
        rows = read_table(meta)
        field = "sample_id" if fault == "metadata_mismatch" else "patient_id"
        rows[-1][field] = "missing" if fault == "metadata_mismatch" else rows[0][field]
        meta = write_table(tmp_path, "bad_meta.tsv", list(rows[0]), [list(r.values()) for r in rows])
    else:
        params["covariates"] = {"bad": "condition"}
    _, report = execute(tmp_path, "differential_expression", {"counts": counts, "metadata": meta},
                        params, succeeds=False)
    assert expected in report["error"]


def test_paired_de_preserves_patient_block(tmp_path):
    counts, _ = count_fixture(tmp_path)
    meta = write_table(tmp_path, "pairs.tsv", ["sample_id", "patient_id", "condition"],
                       [[f"s{i}", f"p{i % 4}", "A" if i < 4 else "B"] for i in range(8)])
    _, report = execute(tmp_path, "differential_expression", {"counts": counts, "metadata": meta},
                        {"condition": "condition", "reference": "A", "contrast": "B",
                         "covariates": [], "pair_by": "patient_id", "alpha": 0.05})
    assert report["n_patients"] == 4 and "patient_id" in report["design"]


def test_rank_duplicates_are_not_silently_collapsed(tmp_path):
    ranks = write_table(tmp_path, "ranks.tsv", ["gene_id", "stat"], [["G1", 1], ["G1", 2]])
    sets = write_table(tmp_path, "sets.tsv", ["pathway", "gene_id"], [["P1", "G1"]])
    _, report = execute(tmp_path, "preranked_enrichment", {"ranks": ranks, "gene_sets": sets},
                        {"min_size": 1, "max_size": 5, "gene_set_release": "synthetic",
                         "rank_definition": "synthetic signed statistic"}, succeeds=False)
    assert "Repeated statistical unit" in report["error"]


def test_cox_without_covariates_and_unsafe_model_column(tmp_path):
    rng = random.Random(42)
    data = write_table(tmp_path, "table.tsv", ["patient_id", "t", "event", "x"],
                       [[f"p{i}", rng.expovariate(0.1), 1, rng.gauss(0, 1)] for i in range(50)])
    params = {"time": "t", "event": "event", "exposure": "x", "covariates": [],
              "endpoint": "synthetic", "time_unit": "days", "time_origin": "baseline",
              "competing_events": False}
    _, report = execute(tmp_path, "survival_cox", {"table": data}, params)
    assert report["n_patients"] == 50
    params["exposure"] = "x);system('false')"
    _, report = execute(tmp_path, "survival_cox", {"table": data}, params,
                        label="unsafe", succeeds=False)
    assert "Invalid or duplicate model columns" in report["error"]
