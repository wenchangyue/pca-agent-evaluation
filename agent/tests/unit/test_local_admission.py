"""Production local-table verifiers; no substitution of the verifier registry."""
import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.analysis import dataset_passport as admission
from pca_research_agent.analysis.local_admission import LOCAL_SOURCE, PUBLIC_LIMITATION, recipe_unit
from pca_research_agent.analysis.recipes import prepare_recipe
from tests.unit.test_task_analysis_inputs import snapshot

PARAMETERS = {
    "cohort_selection": {"unit": "patient_id", "filters": {"stage": ["primary"]}},
    "survival_cox": {"time": "time", "event": "event", "exposure": "group", "covariates": [],
                     "endpoint": "OS", "time_unit": "months", "time_origin": "enrollment",
                     "competing_events": False},
    "genomic_association": {"feature_a": "A", "feature_b": "B"},
    "differential_expression": {"condition": "group", "reference": "a", "contrast": "b",
                                "covariates": [], "pair_by": "patient_id", "alpha": 0.05},
    "single_cell_preprocess": {"min_features": 1, "max_features": 100, "max_mt_percent": 20,
                               "mitochondrial_genes": ["MT"], "n_features": 4, "n_pcs": 2,
                               "doublet_review": "REVIEWED", "ambient_review": "REVIEWED"},
    "preranked_enrichment": {"min_size": 1, "max_size": 10, "gene_set_release": "local-v1",
                             "rank_definition": "signed statistic"},
}
TABLES = {
    "cohort_selection": {"metadata": "sample_id\tpatient_id\tstage\ns1\tp1\tprimary\n"},
    "survival_cox": {"table": "patient_id\ttime\tevent\tgroup\np1\t2\t1\ta\np2\t3\t0\tb\n"},
    "genomic_association": {"table": "patient_id\tA\tB\np1\t1\t0\np2\t0\t1\n"},
    "differential_expression": {
        "counts": "gene_id\ts1\ts2\nG1\t3\t2\n",
        "metadata": "sample_id\tpatient_id\tgroup\ns1\tp1\ta\ns2\tp1\tb\n",
    },
    "single_cell_preprocess": {
        "counts": "gene_id\tc1\tc2\nG1\t3\t2\n",
        "metadata": "cell_id\tsample_id\tpatient_id\nc1\ts1\tp1\nc2\ts1\tp1\n",
    },
    "preranked_enrichment": {
        "ranks": "gene_id\tstat\nG1\t1.5\nG2\t-2\n",
        "gene_sets": "pathway\tgene_id\nset1\tG1\nset1\tG2\n",
    },
}


def local_binding(tmp_path, method="cohort_selection", *, tables=None, parameters=None):
    p = copy.deepcopy(parameters if parameters is not None else PARAMETERS[method])
    task_dir = tmp_path / "local-task"
    task_dir.mkdir(exist_ok=True, mode=0o700)
    bound = {}
    for role, content in (tables if tables is not None else TABLES[method]).items():
        path = task_dir / f"{role}.tsv"
        path.write_text(content)
        path.chmod(0o600)
        bound[role] = {"dataset_id": "owned-study", "release_id": "v1", "source_type": LOCAL_SOURCE,
                       "relative_path": path.relative_to(tmp_path).as_posix(),
                       "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"task_id": "local-task", "plan_id": "plan", "work_node_id": "work",
            "question_node_id": "question", "intended_use": method, "parameters": p,
            "recipe_sha256": prepare_recipe(method, p)["recipe_sha256"],
            "statistical_unit": recipe_unit(method, p), "inputs": bound}


def components(tmp_path, binding):
    before = snapshot(tmp_path)
    result = admission.assess_dataset_admission(binding, runs_root=tmp_path)
    assert snapshot(tmp_path) == before  # All five verifiers are read-only.
    return {item["component"]: item for item in result["components"]}


@pytest.mark.parametrize("method", PARAMETERS)
def test_each_recipe_checks_its_units_format_and_endpoint(tmp_path, method):
    binding = local_binding(tmp_path, method)
    checked = components(tmp_path, binding)
    for component, result in checked.items():
        assert result["decision"] == ("REVIEW_REQUIRED" if component == "access_and_license" else "ACCEPT"), result
        assert set(result["evidence_sha256"]) == {i["sha256"] for i in binding["inputs"].values()}


@pytest.mark.parametrize("dataset_id", [
    "GSE123", "gsm1", "GDS1", "SRP1", "srr1", "SRX1", "PRJNA1", "PRJEB1", "ERP1",
    "EGA1", "phs123", "TCGA-PRAD", "cBioPortal-study", "study-cbio", "PanCan1", "ICGC1", "GTEx1",
    "local-copy-of-gse123",
])
def test_every_component_blocks_public_names_before_reading(tmp_path, dataset_id):
    binding = local_binding(tmp_path)
    binding["inputs"]["metadata"]["dataset_id"] = dataset_id
    (tmp_path / binding["inputs"]["metadata"]["relative_path"]).unlink()
    for result in components(tmp_path, binding).values():
        assert result["decision"] == "REVIEW_REQUIRED"
        assert result["limitations"] == [PUBLIC_LIMITATION]
        assert result["evidence_sha256"] == []


@pytest.mark.parametrize("header", ["MRN", "Medical-Record Number", "patient_name", "Date Of Birth"])
def test_identifier_headers_rejected(tmp_path, header):
    binding = local_binding(tmp_path, tables={"metadata": TABLES["cohort_selection"]["metadata"].replace("stage", header)})
    result = components(tmp_path, binding)["access_and_license"]
    assert result["decision"] == "REJECT_FOR_THIS_USE"
    assert result["limitations"] == ["IDENTIFYING_HEADER"]


@pytest.mark.parametrize("accession", [
    "TCGA-2A-A8VL-01", "GSM1234567", "SRR1234567", "SAMN01234567",
    "EGAS00001000001", "phs000178",
])
@pytest.mark.parametrize("location", ["header", "cell"])
@pytest.mark.parametrize("lowercase", [False, True])
def test_public_samples_require_upstream_review_in_every_component(tmp_path, accession, location, lowercase):
    value = accession.lower() if lowercase else accession
    table = TABLES["cohort_selection"]["metadata"].replace(
        "stage" if location == "header" else "primary", value,
    )
    binding = local_binding(tmp_path, tables={"metadata": table})
    for result in components(tmp_path, binding).values():
        assert result["decision"] == "REVIEW_REQUIRED"
        assert result["limitations"] == [PUBLIC_LIMITATION]
        assert result["evidence_sha256"] == [binding["inputs"]["metadata"]["sha256"]]
        assert value not in json.dumps(result)
    assert not list(tmp_path.rglob("analyses"))


@pytest.mark.parametrize("cell", [
    "0.123456789", "12345.678901", "3.14159265358979", "1.2e-05", "-0.5",
    "P001-2019-0034", "S-0001-0002-03", "ENSG00000141510", "AR",
])
def test_nonidentifying_cells_pass_identifier_screen(tmp_path, cell):
    binding = local_binding(tmp_path, tables={"metadata": TABLES["cohort_selection"]["metadata"].replace("primary", cell)})
    result = components(tmp_path, binding)["access_and_license"]
    assert result["decision"] == "REVIEW_REQUIRED"
    assert result["limitations"] == ["LOCAL_DATA_USE_CONFIRMATION_REQUIRED"]


@pytest.mark.parametrize("cell", ["a@example.org", "(212) 555-1234", "+1-212-555-1234",
                                 "123-45-6789", "2020-01-03", "03/01/2020",
                                 "555-123-4567", "+1 (555) 123-4567", "+14155550123",
                                 "2019-03-04", "03/04/2019", "a@b.org"])
def test_identifier_cells_rejected_without_echoing_them(tmp_path, cell):
    binding = local_binding(tmp_path, tables={"metadata": TABLES["cohort_selection"]["metadata"].replace("primary", cell)})
    result = components(tmp_path, binding)["access_and_license"]
    assert result["decision"] == "REJECT_FOR_THIS_USE"
    assert result["limitations"] == ["IDENTIFYING_CELL"]
    assert cell not in json.dumps(result)


@pytest.mark.parametrize("method,role,before,after,component", [
    ("survival_cox", "table", "p2", "p1", "identity_and_reuse"),
    ("survival_cox", "table", "\t3\t0", "\t0\t0", "cohort_and_endpoint"),
    ("survival_cox", "table", "\t3\t0", "\t3\t2", "cohort_and_endpoint"),
    ("survival_cox", "table", "\t3\t0", "\tInf\t0", "measurement_and_processing"),
    ("survival_cox", "table", "event", "missing", "cohort_and_endpoint"),
    ("differential_expression", "counts", "\t3\t", "\t3.5\t", "measurement_and_processing"),
    ("differential_expression", "metadata", "\tp1\tb", "\tp2\tb", "identity_and_reuse"),
    ("differential_expression", "counts", "s2", "s3", "identity_and_reuse"),
    ("single_cell_preprocess", "metadata", "c2", "c1", "identity_and_reuse"),
    ("single_cell_preprocess", "metadata", "c2\ts1\tp1", "c2\ts1\tp2", "identity_and_reuse"),
    ("single_cell_preprocess", "counts", "\t3\t", "\t-1\t", "measurement_and_processing"),
    ("preranked_enrichment", "ranks", "G2", "G1", "measurement_and_processing"),
    ("preranked_enrichment", "ranks", "-2", "NaN", "measurement_and_processing"),
])
def test_recipe_failures_block_without_writes(tmp_path, method, role, before, after, component):
    tables = copy.deepcopy(TABLES[method])
    tables[role] = tables[role].replace(before, after)
    binding = local_binding(tmp_path, method, tables=tables)
    result = components(tmp_path, binding)
    assert result[component]["decision"] == "REJECT_FOR_THIS_USE", result
    assert not list(tmp_path.rglob("analyses"))


def test_mixed_local_datasets_rejected(tmp_path):
    binding = local_binding(tmp_path, "differential_expression")
    binding["inputs"]["counts"]["dataset_id"] = "another-owned-study"
    assert components(tmp_path, binding)["identity_and_reuse"]["decision"] == "REJECT_FOR_THIS_USE"


@pytest.mark.parametrize("method", PARAMETERS)
def test_wrong_statistical_unit_rejected(tmp_path, method):
    binding = local_binding(tmp_path, method)
    binding["statistical_unit"] = "SPECIMEN"
    assert components(tmp_path, binding)["method_and_statistical_unit"]["decision"] == "REJECT_FOR_THIS_USE"


@pytest.mark.parametrize("fault", ["bytes", "missing_path", "symlink"])
def test_bound_file_required_and_rechecked_by_every_component(tmp_path, fault):
    binding = local_binding(tmp_path)
    item = binding["inputs"]["metadata"]
    source = tmp_path / item["relative_path"]
    if fault == "bytes":
        source.write_text(source.read_text() + "s2\tp2\tprimary\n")
    elif fault == "missing_path":
        del item["relative_path"]
    else:
        source.rename(source.with_suffix(".original"))
        source.symlink_to(source.with_suffix(".original"))
    for result in components(tmp_path, binding).values():
        assert result["decision"] == "REJECT_FOR_THIS_USE"


def test_binding_schema_covers_source_path_parameters_and_new_units(tmp_path):
    validator = Draft202012Validator(json.loads(
        (Path(__file__).parents[2] / "schemas/dataset_admission.v1.schema.json").read_text()))
    for method in PARAMETERS:
        binding = local_binding(tmp_path, method)
        result = admission.assess_dataset_admission(binding, runs_root=tmp_path)
        validator.validate(result)
    binding = local_binding(tmp_path)
    digest = admission._digest(binding)
    for key, value in [("source_type", None), ("relative_path", "local-task/other.tsv")]:
        changed = copy.deepcopy(binding)
        if value is None:
            del changed["inputs"]["metadata"][key]
        else:
            changed["inputs"]["metadata"][key] = value
        assert admission._digest(admission.validate_binding(changed)) != digest
    changed = copy.deepcopy(binding)
    changed["parameters"]["filters"]["stage"] = ["mcrpc"]
    assert admission._digest(admission.validate_binding(changed)) != digest
    for value in ["PUBLIC", None, ""]:
        forged = copy.deepcopy(result)
        next(iter(forged["binding"]["inputs"].values()))["source_type"] = value
        assert list(validator.iter_errors(forged))
        with pytest.raises(ValueError, match="source_type"):
            admission.validate_binding(forged["binding"])


def test_mcp_confirmation_is_a_thin_bridge(monkeypatch):
    from pca_research_agent import mcp_server

    confirm = Mock(return_value={"execution_authorized": False})
    monkeypatch.setattr(mcp_server.bridge, "confirm_local_data_use", confirm)
    args = ("task", "plan", "work", {}, "researcher", True, "stated exemption", True)
    assert mcp_server.confirm_local_data_use(*args) == {"execution_authorized": False}
    confirm.assert_called_once_with(*args)


def test_duplicate_survival_patients_block_native_execution(tmp_path, monkeypatch):
    """Exercise the executor with the existing synthetic native survival graph."""
    from dataclasses import replace

    from pca_research_agent.analysis import recipe_runner
    from pca_research_agent.decomposition.store import (
        DecompositionBundleSourceType,
        TaskDecompositionBundleStore,
    )
    from pca_research_agent.host_bridge import CodexHostBridge
    from pca_research_agent.planning.builder import CapabilitySelection, ResearchPlanBuilder
    from pca_research_agent.planning.store import ResearchPlanStore
    from pca_research_agent.review.service import ScientificReviewer
    from tests.unit.test_research_planning import _focused_survival_graph, _ReviewClient

    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    graph = _focused_survival_graph()
    graph = replace(graph, nodes=(replace(graph.nodes[0], question="Synthetic local survival association."),))
    review = ScientificReviewer(_ReviewClient()).review(graph)
    task_id = "local-survival-block-test"
    bundle = TaskDecompositionBundleStore(tmp_path).persist(
        task_id=task_id, intent=graph.intent, question_graph=graph, scientific_review=review,
        source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
    )
    plan = ResearchPlanBuilder().build(
        task_id=task_id, graph=graph, review=review,
        selections=(CapabilitySelection(node_id=graph.nodes[0].node_id,
                                        capability_id="pca.recipe.survival_cox", version="0.1.0"),),
        experimental_approvals=("pca.recipe.survival_cox@0.1.0",),
    )
    ResearchPlanStore(tmp_path).persist(plan)
    path = tmp_path / task_id / "survival.tsv"
    path.write_text(TABLES["survival_cox"]["table"].replace("p2", "p1"))
    path.chmod(0o600)
    bound = {"table": {"source_type": LOCAL_SOURCE, "dataset_id": "owned-study", "release_id": "v1",
                       "artifact": {"artifact_type": "synthetic_survival",
                                    "relative_path": path.relative_to(tmp_path).as_posix(),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "byte_size": path.stat().st_size,
                                    "media_type": "text/tab-separated-values"}}}
    # Endpoint must match the synthetic graph's PFS question (T12-2 consistency check).
    parameters = {**PARAMETERS["survival_cox"], "endpoint": "PFS"}
    prepared = bridge.prepare_task_analysis_inputs(
        task_id, bundle.decomposition_bundle_id, graph.graph_id, graph.nodes[0].node_id,
        "survival_cox", parameters, bound,
    )
    bridge.confirm_local_data_use(task_id, plan.plan_id, plan.nodes[0].work_node_id,
                                  prepared["record"], "synthetic-researcher", True,
                                  "Synthetic fixture exemption", True)
    runner = Mock(side_effect=AssertionError("Duplicate patients must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(
        task_id, plan.plan_id, plan.nodes[0].work_node_id, bundle.decomposition_bundle_id,
        "survival_cox", parameters, bound, "PATIENT",
    )
    assert result["status"] == "DATASET_ADMISSION_BLOCKED", result
    identity = next(c for c in result["assessment"]["components"] if c["component"] == "identity_and_reuse")
    assert identity["decision"] == "REJECT_FOR_THIS_USE"
    assert identity["limitations"] == ["DUPLICATE_UNIT_OR_GENE_ID"]
    assert not list(tmp_path.rglob("analyses"))
    runner.assert_not_called()
