"""Pinned public-data route: offline HTTP fixtures and an opt-in fetch-only probe."""
import copy
import hashlib
import json
import os
import stat
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.analysis import dataset_passport as admission
from pca_research_agent.analysis import public_admission as public
from pca_research_agent.analysis import public_fetch, recipe_runner
from pca_research_agent.analysis.recipes import prepare_recipe
from pca_research_agent.planning.store import ResearchPlanStoreError
from tests.unit.test_local_admission import components, local_binding
from tests.unit.test_local_recipe_paths import _focused_path
from tests.unit.test_native_recipe_execution import successful_runner

PFS = {"time": "PFS_MONTHS", "event": "PFS_STATUS", "endpoint": "PFS",
       "time_unit": "months", "time_origin": "diagnosis", "exposure": "AGE",
       "covariates": [], "competing_events": False}


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    metadata = tmp_path / "source_metadata"
    metadata.mkdir()
    samples = [{"sampleId": f"s{i}", "patientId": f"p{i}", "studyId": public.STUDY_ID,
                "sampleType": "Primary Solid Tumor"} for i in range(4)]
    (metadata / "samples.json").write_text(json.dumps(samples))
    (metadata / "access.txt").write_text("Synthetic access evidence; not a real use assessment.")
    document = {
        "status": "RESEARCHER_CONFIRMED_DRAFT",
        "positive_assessments": [{
            "assessment_id": "UA-TEST", "repository": "cBioPortal", "study_id": public.STUDY_ID,
            "intended_uses": ["cohort_selection", "genomic_association", "survival_cox"],
            "use_scope": "single_cohort", "statistical_unit": "PATIENT",
            "identity_and_reuse": {"decision": "ACCEPT"},
            "access_and_license": {"decision": "ACCEPT"},
            "cohort_and_endpoint": {"decision": "ACCEPT_WITH_CONTROLS",
                                    "endpoints": {"PFS": ["PFS_MONTHS", "PFS_STATUS"]}},
        }],
        "source_files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in metadata.iterdir()},
    }
    path = tmp_path / "assessment.json"
    config = tmp_path / "pins.json"

    def repin():
        path.write_text(json.dumps(document))
        config.write_text(json.dumps({"assessments": [{
            "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_metadata_dir": str(metadata),
        }]}))

    repin()
    monkeypatch.setattr(public, "CONFIG_PATH", config)
    return {"path": path, "config": config, "metadata": metadata, "samples": samples,
            "document": document, "repin": repin}


@pytest.fixture
def fake_http(monkeypatch, pinned):
    calls = []
    faults = {}

    def handler(request):
        calls.append(request)
        path = request.url.path
        if path.endswith("/clinical-data/fetch"):
            body = json.loads(request.content)
            rows = []
            for patient in body["ids"]:
                for attribute in body["attributeIds"]:
                    if patient == "p3" and attribute == "AGE":
                        continue
                    if attribute in faults.get("clinical", {}):
                        value = faults["clinical"][attribute].get(patient)
                        if value is not None:
                            rows.append({"studyId": public.STUDY_ID, "patientId": patient,
                                         "clinicalAttributeId": attribute, "value": value})
                        continue
                    value = {"PFS_MONTHS": "12", "PFS_STATUS": "1:PROGRESSION" if patient == "p0" else "0:CENSORED",
                             "AGE": "60", "SEX": "Male"}[attribute]
                    if attribute == "PFS_STATUS" and faults.get("status"):
                        value = faults["status"]
                    rows.append({"studyId": public.STUDY_ID, "patientId": patient,
                                 "clinicalAttributeId": attribute, "value": value})
            return httpx.Response(200, json=rows)
        if path.endswith("/samples"):
            return httpx.Response(200, json=pinned["samples"])
        if path.endswith("/molecular-profiles"):
            return httpx.Response(200, json=[{"studyId": public.STUDY_ID,
                                             "molecularProfileId": public.STUDY_ID + "_mutations",
                                             "molecularAlterationType": "MUTATION_EXTENDED"},
                *faults.get("cna_profiles", [{"studyId": public.STUDY_ID,
                    "molecularProfileId": public.STUDY_ID + "_gistic",
                    "molecularAlterationType": "COPY_NUMBER_ALTERATION", "datatype": "DISCRETE"}])])
        if path.endswith("_cna/sample-ids"):
            return httpx.Response(200, json=faults.get("cna_samples", ["s0", "s1", "s3"]))
        if path.endswith("/sample-ids"):
            return httpx.Response(200, json=["s0", "s1", "s2"])
        if path.endswith("/molecular-data"):
            assert request.url.params["sampleListId"] == public.STUDY_ID + "_cna"
            return httpx.Response(200, json=faults.get("cna_records", [
                {"sampleId": f"s{i}", "patientId": f"p{i}", "value": v,
                 "entrezGeneId": int(request.url.params["entrezGeneId"]),
                 "molecularProfileId": public.STUDY_ID + "_gistic"}
                for i, v in [(0, 0), (1, -2), (3, 2)]]))
        if "/genes/" in path:
            gene = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"hugoGeneSymbol": gene, "entrezGeneId": {"TP53": 7157, "SPOP": 8405, "PTEN": 5728}[gene]})
        if path.endswith("/mutations"):
            entrez = int(request.url.params["entrezGeneId"])
            index = 0 if entrez == 7157 else 1
            rows = [{"sampleId": f"s{index}", "patientId": f"p{index}",
                     "entrezGeneId": entrez, "mutationType": "Missense_Mutation",
                     "molecularProfileId": public.STUDY_ID + "_mutations"}]
            if faults.get("mutations") is not None:
                rows = faults["mutations"]
            return httpx.Response(200, json=rows)
        if path.endswith("/gene-panel-data/fetch"):
            return httpx.Response(200, json=faults.get("gene_panels", [  # profiled, no panel = whole exome
                {"sampleId": s, "profiled": True, "genePanelId": None} for s in ("s0", "s1", "s2")]))
        if "/gene-panels/" in path:
            return httpx.Response(200, json=faults["panel_genes"][path.rsplit("/", 1)[-1]])
        raise AssertionError(f"Unexpected network call: {request.url}")

    client = httpx.Client
    monkeypatch.setattr(public_fetch.httpx, "Client", lambda **kwargs: client(
        **kwargs, transport=httpx.MockTransport(handler)))
    return calls, faults


def public_binding(tmp_path, method="survival_cox", **kwargs):
    if method == "survival_cox":
        kwargs.setdefault("parameters", copy.deepcopy(PFS))
        kwargs.setdefault("tables", {"table": "patient_id\tPFS_MONTHS\tPFS_STATUS\tAGE\np1\t12\t1\t60\np2\t20\t0\t70\n"})
    binding = local_binding(tmp_path, method, **kwargs)
    for item in binding["inputs"].values():
        item.update(dataset_id=public.DATASET_ID, source_type=public.PUBLIC_SOURCE)
    return binding


def fetch_call(call):
    return {**{k: call[k] for k in ("task_id", "plan_id", "work_node_id", "method")},
            "dataset_id": public.DATASET_ID, "parameters": copy.deepcopy(PFS)}


@pytest.mark.parametrize("fault", ["missing_pin", "other_study", "other_use"])
def test_precheck_refuses_uncovered_before_network(tmp_path, pinned, fake_http, fault):
    from pca_research_agent.host_bridge import CodexHostBridge

    args = {"task_id": "task", "plan_id": "plan", "work_node_id": "node", "dataset_id": public.DATASET_ID,
            "method": "survival_cox", "parameters": PFS}
    if fault == "missing_pin":
        pinned["config"].write_text('{"assessments": []}')
    elif fault == "other_study":
        args["dataset_id"] = "cbioportal:another_study"
    else:
        args["method"] = "differential_expression"
    with pytest.raises(ValueError, match="PUBLIC_USE_NOT_COVERED|TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        CodexHostBridge(e2n_runs_root=tmp_path).fetch_public_recipe_inputs(**args)
    assert fake_http[0] == []
    assert not list(tmp_path.rglob("public_fetch"))


@pytest.mark.parametrize("fault", ["assessment", "samples.json", "access.txt"])
def test_tampered_assessment_or_any_evidence_is_untrusted(tmp_path, pinned, fake_http, fault):
    binding = public_binding(tmp_path)
    path = pinned["path"] if fault == "assessment" else pinned["metadata"] / fault
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        public_fetch.fetch_public_recipe_inputs(
            runs_root=tmp_path, task_id="task", plan_id="plan", work_node_id="node",
            dataset_id=public.DATASET_ID, method="survival_cox", parameters=PFS,
        )
    assert all(r["decision"] == "REVIEW_REQUIRED" for r in components(tmp_path, binding).values())
    assert fake_http[0] == []


@pytest.mark.parametrize("field,value", [
    ("study_id", "other"), ("intended_uses", ["cohort_selection"]), ("use_scope", "pooled"),
    ("statistical_unit", "SAMPLE"), ("repository", "GEO"),
    ("access_and_license", {"decision": "REVIEW_REQUIRED"}),
    ("identity_and_reuse", {"decision": "REJECT_FOR_THIS_USE"}),
])
def test_pinned_assessment_must_cover_exact_use(pinned, field, value):
    pinned["document"]["positive_assessments"][0][field] = value
    pinned["repin"]()
    with pytest.raises(ValueError, match="TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        public.trusted_assessment(public.DATASET_ID, "survival_cox")


def test_public_survival_components_and_schema(tmp_path, pinned):
    binding = public_binding(tmp_path)
    checked = components(tmp_path, binding)
    assert all(r["decision"] == ("ACCEPT_WITH_CONTROLS" if c == "cohort_and_endpoint" else "ACCEPT")
               for c, r in checked.items())
    token = public.RUNS_ROOT.set(tmp_path)
    try:
        assert public.verify_cohort_and_endpoint(binding).controls_verified is True
    finally:
        public.RUNS_ROOT.reset(token)
    result = admission.assess_dataset_admission(binding, runs_root=tmp_path)
    schema = json.loads((Path(__file__).resolve().parents[2]
                         / "schemas/dataset_admission.v1.schema.json").read_text())
    Draft202012Validator(schema).validate(result)
    assert result["passport_verified"] is True


@pytest.mark.parametrize("patient", ["outside", "p1"])
def test_unknown_or_duplicate_patient_rejected(tmp_path, pinned, patient):
    binding = public_binding(tmp_path, tables={
        "table": f"patient_id\tPFS_MONTHS\tPFS_STATUS\tAGE\np1\t12\t1\t60\n{patient}\t20\t0\t70\n"})
    assert components(tmp_path, binding)["identity_and_reuse"]["decision"] == "REJECT_FOR_THIS_USE"


@pytest.mark.parametrize("change", [{"endpoint": "OS"}, {"time_unit": "days"},
                                    {"time_origin": " "}, {"time": "OS_MONTHS"}])
def test_endpoint_controls_require_review(tmp_path, pinned, change):
    binding = public_binding(tmp_path)
    binding["parameters"].update(change)
    recipe = prepare_recipe("survival_cox", binding["parameters"])
    if recipe["recipe_sha256"] is not None:
        binding["recipe_sha256"] = recipe["recipe_sha256"]
    assert components(tmp_path, binding)["cohort_and_endpoint"]["decision"] == "REVIEW_REQUIRED"


def test_mixed_sources_and_multiple_public_datasets_require_review(tmp_path, pinned):
    binding = public_binding(tmp_path, "differential_expression")
    binding["inputs"]["counts"]["source_type"] = "LOCAL_RESEARCHER_TABLE"
    assert all(r["decision"] == "REVIEW_REQUIRED" for r in components(tmp_path, binding).values())
    binding["inputs"]["counts"].update(source_type=public.PUBLIC_SOURCE, dataset_id="cbioportal:other")
    assert all(r["decision"] == "REVIEW_REQUIRED" for r in components(tmp_path, binding).values())


@pytest.mark.parametrize("fault", ["hash", "unit", "nonfinite"])
def test_public_checks_bound_bytes_measurement_and_unit(tmp_path, pinned, fault):
    binding = public_binding(tmp_path)
    if fault == "hash":
        path = tmp_path / binding["inputs"]["table"]["relative_path"]
        path.write_text(path.read_text() + "\n")
        assert all(r["decision"] == "REJECT_FOR_THIS_USE" for r in components(tmp_path, binding).values())
    elif fault == "unit":
        binding["statistical_unit"] = "SAMPLE"
        assert components(tmp_path, binding)["method_and_statistical_unit"]["decision"] == "REJECT_FOR_THIS_USE"
    else:
        binding = public_binding(tmp_path, tables={"table": "patient_id\tPFS_MONTHS\tPFS_STATUS\tAGE\np1\t12\t1\tInf\n"})
        assert components(tmp_path, binding)["measurement_and_processing"]["decision"] == "REJECT_FOR_THIS_USE"


def test_focused_survival_fetch_prepare_admit_recipe(tmp_path, pinned, fake_http, monkeypatch):
    bridge, call = _focused_path(tmp_path, "survival_cox")
    fetched = bridge.fetch_public_recipe_inputs(**fetch_call(call))
    assert fetched["status"] == "PUBLIC_INPUTS_FETCHED_NOT_AUTHORIZED"
    assert fetched["fetch_manifest"]["row_counts"] == {"table": 3}
    assert fetched["fetch_manifest"]["dropped_counts"]["missing_required_values"] == 1
    assert fetched["fetch_manifest"]["dropped_counts"]["missing:AGE"] == 1
    request = json.loads(fake_http[0][0].content)
    assert request["attributeIds"] == ["PFS_MONTHS", "PFS_STATUS", "AGE"]
    for item in fetched["inputs"].values():
        ref = item["artifact"]
        assert set(ref) == {"artifact_type", "relative_path", "sha256", "byte_size", "media_type"}
        path = tmp_path / ref["relative_path"]
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert "1:PROGRESSION" not in path.read_text()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
    prepared = bridge.prepare_task_analysis_inputs(
        task_id=call["task_id"], method="survival_cox", parameters=PFS, inputs=fetched["inputs"],
        **{k: fetched[k] for k in ("decomposition_bundle_id", "expected_graph_id", "question_node_id")},
    )
    assert prepared["input_bytes_verified"] is True
    call.update(inputs=fetched["inputs"], parameters=PFS)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    assert result["stage_manifest"]["admission_decision"] == "ACCEPT_WITH_CONTROLS"
    runner.assert_called_once()


@pytest.mark.parametrize("fault", ["method", "work_node", "plan", "endpoint", "focused_source"])
def test_native_precheck_blocks_before_http(tmp_path, pinned, fake_http, fault):
    bridge, call = _focused_path(tmp_path, "survival_cox")
    args = fetch_call(call)
    if fault == "method":
        args.update(method="genomic_association", parameters={"feature_a": "TP53", "feature_b": "SPOP"})
    elif fault == "work_node":
        args["work_node_id"] = "unknown"
    elif fault == "plan":
        args["plan_id"] = "unknown"
    elif fault == "endpoint":
        args["parameters"]["endpoint"] = "OS"
    else:
        # Remove the compilation proving this READY plan's relation to its source.
        directory = tmp_path / call["task_id"] / "focused_plans"
        directory.rename(directory.with_name("held_focused_plans"))
    with pytest.raises((ValueError, ResearchPlanStoreError)):
        bridge.fetch_public_recipe_inputs(**args)
    assert fake_http[0] == []
    assert not list(tmp_path.rglob("public_fetch"))


@pytest.mark.parametrize("status", ["PROGRESSION", "2:DEATH", "10:BAD", "1oops"])
def test_fetch_refuses_unrecognized_status(tmp_path, pinned, fake_http, status):
    bridge, call = _focused_path(tmp_path, "survival_cox")
    fake_http[1]["status"] = status
    with pytest.raises(ValueError, match="UNSUPPORTED_SURVIVAL_STATUS"):
        bridge.fetch_public_recipe_inputs(**fetch_call(call))
    assert not list(tmp_path.rglob("public_fetch"))


def test_genomic_slice_drops_unassayed_patients(pinned, fake_http):
    trusted = public.trusted_assessment(public.DATASET_ID, "genomic_association")
    tables, manifest = public_fetch._fetch_tables(trusted, "genomic_association", {"feature_a": "TP53", "feature_b": "SPOP"})
    columns, rows = tables["table"]
    assert columns == ["patient_id", "TP53", "SPOP"]
    assert rows == [{"patient_id": "p0", "TP53": 1, "SPOP": 0},
                    {"patient_id": "p1", "TP53": 0, "SPOP": 1},
                    {"patient_id": "p2", "TP53": 0, "SPOP": 0}]
    assert manifest["dropped_counts"]["not_assayed"] == 1
    assert all("clinical-data" not in str(call.url) for call in fake_http[0])


def test_cohort_slice_only_requested_metadata(pinned, fake_http):
    trusted = public.trusted_assessment(public.DATASET_ID, "cohort_selection")
    tables, manifest = public_fetch._fetch_tables(
        trusted, "cohort_selection", {"unit": "patient_id", "filters": {"sample_type": ["Primary Solid Tumor"]}})
    assert tables["metadata"][0] == ["patient_id", "sample_id", "sample_type"]
    assert manifest["row_counts"] == {"metadata": 4}
    assert len(fake_http[0]) == 1


def test_mcp_fetch_is_a_thin_bridge(monkeypatch):
    from pca_research_agent import mcp_server

    fetch = Mock(return_value={"execution_authorized": False})
    monkeypatch.setattr(mcp_server.bridge, "fetch_public_recipe_inputs", fetch)
    args = ("task", "plan", "node", public.DATASET_ID, "survival_cox", PFS)
    assert mcp_server.fetch_public_recipe_inputs(*args) == {"execution_authorized": False}
    fetch.assert_called_once_with(*args)


@pytest.mark.skipif(os.environ.get("PCA_RUN_LIVE_CBIOPORTAL") != "1", reason="Opt-in real cBioPortal fetch")
def test_live_cbioportal_pfs_fetch(tmp_path):
    # Uses the real director-installed pin; never substitutes a synthetic assessment.
    trusted = public.trusted_assessment(public.DATASET_ID, "survival_cox")
    bridge, call = _focused_path(tmp_path, "survival_cox")
    fetched = bridge.fetch_public_recipe_inputs(**fetch_call(call))
    manifest = fetched["fetch_manifest"]
    assert manifest["source_patient_count"] == len({s["patientId"] for s in trusted.samples}) == 494
    assert 0 < manifest["row_counts"]["table"] <= 494
    assert manifest["row_counts"]["table"] + sum(v for k, v in manifest["dropped_counts"].items() if not k.startswith("missing:")) == 494
    assert not list(tmp_path.rglob("analyses"))


@pytest.mark.parametrize("declaration", [
    {"kind": "map", "reference": "ref", "groups": {"ref": ["60"], "other": ["70"]}},
    {"kind": "threshold", "cut": 60, "above_label": "older", "at_or_below_label": "younger",
     "reference": "younger"},
])
def test_public_fetch_recipe_groups_preserves_raw_values(tmp_path, pinned, fake_http, declaration):
    bridge, call = _focused_path(tmp_path, "survival_cox")
    args = fetch_call(call)
    args["parameters"]["exposure_groups"] = declaration
    before = copy.deepcopy(args["parameters"])
    fetched = bridge.fetch_public_recipe_inputs(**args)
    assert fetched["parameters"] == before == fetched["fetch_manifest"]["parameters"]
    assert args["parameters"] == before
    artifact = fetched["inputs"]["table"]["artifact"]
    lines = (tmp_path / artifact["relative_path"]).read_text().splitlines()
    assert lines[0] == "patient_id\tPFS_MONTHS\tPFS_STATUS\tAGE"
    assert len(lines) == 4
    assert all(line.split("\t")[-1] == "60" for line in lines[1:])


MUTATION_PFS = {**PFS, "exposure": "TP53_MUTATED", "exposure_source": {
    "kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}}


def mutation_record(index, kind):
    return {"sampleId": f"s{index}", "patientId": f"p{index}", "entrezGeneId": 7157,
            "molecularProfileId": public.STUDY_ID + "_mutations", "mutationType": kind}


@pytest.mark.parametrize("classes,expected", [
    ("non_silent", [1, 0, 0]), (["Silent"], [0, 1, 0]),
    (["Missense_Mutation", "Silent"], [1, 1, 0]),
])
def test_mutation_survival_derived_status_and_assay_exclusions(pinned, fake_http, classes, expected):
    fake_http[1]["mutations"] = [mutation_record(0, "Missense_Mutation"), mutation_record(1, "Silent")]
    params = copy.deepcopy(MUTATION_PFS)
    params["exposure_source"]["variant_classes"] = classes
    tables, manifest = public_fetch._fetch_tables(
        public.trusted_assessment(public.DATASET_ID, "survival_cox"), "survival_cox", params)
    columns, rows = tables["table"]
    assert columns == ["patient_id", "PFS_MONTHS", "PFS_STATUS", "TP53_MUTATED"]
    assert [r["patient_id"] for r in rows] == ["p0", "p1", "p2"]
    assert [r["TP53_MUTATED"] for r in rows] == expected
    assert manifest["dropped_counts"]["not_assayed"] == 1
    assert manifest["dropped_counts"]["missing_required_values"] == 0
    assert manifest["source_patient_count"] == len(rows) + 1
    source = manifest["mutation_exposure"]
    assert source["gene"] == "TP53" and source["entrez_id"] == 7157
    assert source["profile_id"] == public.STUDY_ID + "_mutations"
    assert source["sample_list_id"] == public.STUDY_ID + "_sequenced"
    assert source["mutated_n"] == source["analyzed_mutated_n"] == sum(expected)
    assert source["variant_classes_used"] == (
        {"exclude": list(public_fetch.NON_SILENT_EXCLUDED)} if classes == "non_silent" else {"include": classes})
    request = json.loads(fake_http[0][-1].content)
    assert request["attributeIds"] == ["PFS_MONTHS", "PFS_STATUS"]
    assert request["ids"] == ["p0", "p1", "p2"]


@pytest.mark.parametrize("kind", public_fetch.NON_SILENT_EXCLUDED)
def test_non_silent_excludes_each_declared_class(pinned, fake_http, kind):
    fake_http[1]["mutations"] = [mutation_record(0, kind)]
    tables, _ = public_fetch._fetch_tables(
        public.trusted_assessment(public.DATASET_ID, "survival_cox"), "survival_cox", MUTATION_PFS)
    assert all(row["TP53_MUTATED"] == 0 for row in tables["table"][1])


@pytest.mark.parametrize("fault,error", [
    ("truncated", "MUTATION_SLICE_MAY_BE_TRUNCATED"),
    ("identity", "MUTATION_IDENTITY_MISMATCH"),
    ("missing_type", "MUTATION_TYPE_REQUIRED"),
])
def test_mutation_survival_fetch_guards(pinned, fake_http, fault, error):
    row = mutation_record(0, "Missense_Mutation")
    if fault == "identity":
        row["entrezGeneId"] = 999
    elif fault == "missing_type":
        del row["mutationType"]
    fake_http[1]["mutations"] = [row] * (10000 if fault == "truncated" else 1)
    with pytest.raises(ValueError, match=error):
        public_fetch._fetch_tables(public.trusted_assessment(public.DATASET_ID, "survival_cox"),
                                   "survival_cox", MUTATION_PFS)


@pytest.mark.parametrize("gene", ["../TP53", "tp53", "TP53;bad", "", "TP53\n"])
def test_invalid_mutation_gene_refused_before_http(tmp_path, pinned, fake_http, gene):
    bridge, call = _focused_path(tmp_path, "survival_cox")
    args = fetch_call(call)
    args["parameters"] = copy.deepcopy(MUTATION_PFS)
    args["parameters"]["exposure_source"]["gene"] = gene
    with pytest.raises(ValueError):
        bridge.fetch_public_recipe_inputs(**args)
    assert fake_http[0] == []


@pytest.mark.parametrize("source,suffix", [
    ({"kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}, "MUTATED"),
    ({"kind": "cna", "gene": "TP53"}, "CNA"),
    ({"kind": "alteration", "gene": "TP53", "variant_classes": "non_silent", "cna_states": ["-2", "2"]}, "ALTERED"),
])
def test_focused_mutation_survival_public_path(tmp_path, pinned, fake_http, monkeypatch, source, suffix):
    parameters = {**PFS, "exposure": "TP53_" + suffix, "exposure_source": source}
    bridge, call = _focused_path(tmp_path, "survival_cox")
    args = {**fetch_call(call), "parameters": parameters}
    fetched = bridge.fetch_public_recipe_inputs(**args)
    prepared = bridge.prepare_task_analysis_inputs(
        task_id=call["task_id"], method="survival_cox", parameters=parameters, inputs=fetched["inputs"],
        **{k: fetched[k] for k in ("decomposition_bundle_id", "expected_graph_id", "question_node_id")})
    assert prepared["input_bytes_verified"]
    call.update(inputs=fetched["inputs"], parameters=parameters)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    assert result["stage_manifest"]["admission_decision"] == "ACCEPT_WITH_CONTROLS"
    runner.assert_called_once()


def test_mutation_public_identity_still_checks_pinned_patients(tmp_path, pinned):
    binding = public_binding(tmp_path, parameters=MUTATION_PFS, tables={"table":
        "patient_id\tPFS_MONTHS\tPFS_STATUS\tTP53_MUTATED\np0\t12\t1\t1\noutsider\t20\t0\t0\n"})
    assert components(tmp_path, binding)["identity_and_reuse"]["decision"] == "REJECT_FOR_THIS_USE"


def test_explicit_clinical_source_unchanged(pinned, fake_http):
    trusted = public.trusted_assessment(public.DATASET_ID, "survival_cox")
    implicit, _ = public_fetch._fetch_tables(trusted, "survival_cox", PFS)
    explicit, manifest = public_fetch._fetch_tables(trusted, "survival_cox", {**PFS, "exposure_source": "clinical"})
    assert implicit == explicit
    assert "mutation_exposure" not in manifest
    assert len(fake_http[0]) == 2


@pytest.mark.skipif(os.environ.get("PCA_RUN_LIVE_CBIOPORTAL") != "1", reason="Opt-in real cBioPortal fetch")
def test_live_cbioportal_tp53_pfs_fetch(tmp_path):
    import csv

    trusted = public.trusted_assessment(public.DATASET_ID, "survival_cox")
    bridge, call = _focused_path(tmp_path, "survival_cox")
    fetched = bridge.fetch_public_recipe_inputs(**{**fetch_call(call), "parameters": MUTATION_PFS})
    manifest = fetched["fetch_manifest"]
    count = len({s["patientId"] for s in trusted.samples})
    assert manifest["source_patient_count"] == count
    assert 0 < manifest["row_counts"]["table"] <= count
    assert manifest["row_counts"]["table"] + sum(
        v for k, v in manifest["dropped_counts"].items() if not k.startswith("missing:")) == count
    with (tmp_path / fetched["inputs"]["table"]["artifact"]["relative_path"]).open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == manifest["row_counts"]["table"]
    assert {r["TP53_MUTATED"] for r in rows} <= {"0", "1"}
    assert sum(int(r["TP53_MUTATED"]) for r in rows) == manifest["mutation_exposure"]["analyzed_mutated_n"]
    assert manifest["mutation_exposure"]["analyzed_mutated_n"] <= manifest["mutation_exposure"]["mutated_n"]
    assert not list(tmp_path.rglob("analyses"))


@pytest.mark.parametrize("groups,expected,excluded", [
    (None, ["p0", "p1"], 0), (["Asian"], ["p0"], 1),
])
def test_gene_by_group_mocked_fetch(pinned, fake_http, groups, expected, excluded):
    fake_http[1]["clinical"] = {"RACE": {"p0": "Asian", "p1": "White", "p2": "NA"}}
    p = {"mode": "gene_by_group", "gene": "TP53", "group_column": "RACE"}
    if groups is not None:
        p["groups"] = groups
    fake_http[1]["mutations"] = [mutation_record(0, "Missense_Mutation"), mutation_record(1, "Silent")]
    trusted = public.trusted_assessment(public.DATASET_ID, "genomic_association")
    tables, manifest = public_fetch._fetch_tables(trusted, "genomic_association", p)
    columns, rows = tables["table"]
    assert columns == ["patient_id", "TP53", "RACE"]
    assert [r["patient_id"] for r in rows] == expected
    assert [r["TP53"] for r in rows] == [1, 0][:len(expected)]
    assert manifest["dropped_counts"] == {"not_assayed": 1, "missing_required_values": 0,
                                           "missing_group": 1, "excluded_group": excluded}
    assert manifest["source_patient_count"] == len(rows) + 2 + excluded
    assert manifest["mutation_frequency"]["variant_classes"] == "non_silent"
    clinical_call = next(c for c in fake_http[0] if c.url.path.endswith("/clinical-data/fetch"))
    assert json.loads(clinical_call.content) == {"ids": ["p0", "p1", "p2"], "attributeIds": ["RACE"]}


def test_gene_by_group_public_admission_checks(pinned, tmp_path):
    parameters = {"mode": "gene_by_group", "gene": "SPOP", "group_column": "RACE"}
    binding = public_binding(tmp_path, "genomic_association", parameters=parameters,
                             tables={"table": "patient_id\tSPOP\tRACE\np0\t1\tAsian\np1\t0\tWhite\n"})
    from pca_research_agent.analysis.admission_checks import _cohort
    _cohort(binding, {"table": (["patient_id", "SPOP", "RACE"], [
        {"patient_id": "p0", "SPOP": "1", "RACE": "Asian"}])})
    with pytest.raises(ValueError, match="FEATURES_MUST_BE_BINARY"):
        _cohort(binding, {"table": (["patient_id", "SPOP", "RACE"], [
            {"patient_id": "p0", "SPOP": "2", "RACE": "Asian"}])})


CNA = {**PFS, "exposure": "PTEN_CNA", "exposure_source": {"kind": "cna", "gene": "PTEN"}}


def test_cna_fetch_states_and_profiled_counts(pinned, fake_http):
    trusted = public.trusted_assessment(public.DATASET_ID, "survival_cox")
    tables, manifest = public_fetch._fetch_tables(trusted, "survival_cox", CNA)
    assert [(r["patient_id"], r["PTEN_CNA"]) for r in tables["table"][1]] == [("p0", "0"), ("p1", "-2"), ("p3", "2")]
    assert manifest["dropped_counts"]["not_assayed"] == 1
    meta = manifest["cna_exposure"]
    assert meta["profile_id"] == public.STUDY_ID + "_gistic"
    assert meta["sample_list_id"] == public.STUDY_ID + "_cna"
    assert meta["counts_per_state"] == {"-2": 1, "-1": 0, "0": 1, "1": 0, "2": 1}
    assert meta["analyzed_counts_per_state"] == meta["counts_per_state"]


@pytest.mark.parametrize("fault, error", [
    ({"cna_profiles": []}, "ONE_STUDY_DISCRETE_CNA_PROFILE_REQUIRED"),
    ({"cna_samples": ["s0", "unknown"]}, "CNA_SAMPLES_DIFFER_FROM_PINNED_COHORT"),
    ({"cna_samples": ["s0", "s0"]}, "CNA_SAMPLES_DIFFER_FROM_PINNED_COHORT"),
    ({"cna_records": []}, "CNA_PROFILED_SAMPLES_MISSING_VALUES"),
])
def test_cna_refuses_ambiguous_or_incomplete_assay(pinned, fake_http, fault, error):
    fake_http[1].update(fault)
    with pytest.raises(ValueError, match=error):
        public_fetch._fetch_tables(public.trusted_assessment(public.DATASET_ID, "survival_cox"), "survival_cox", CNA)


def test_cna_profile_and_record_guards(pinned, fake_http):
    profile = {"studyId": public.STUDY_ID, "molecularProfileId": public.STUDY_ID + "_gistic",
               "molecularAlterationType": "COPY_NUMBER_ALTERATION", "datatype": "DISCRETE"}
    trusted = public.trusted_assessment(public.DATASET_ID, "survival_cox")
    for profiles in ([profile, profile], [{**profile, "datatype": "CONTINUOUS"}], [{**profile, "studyId": "other"}]):
        fake_http[1]["cna_profiles"] = profiles
        with pytest.raises(ValueError, match="ONE_STUDY_DISCRETE_CNA_PROFILE_REQUIRED"):
            public_fetch._fetch_tables(trusted, "survival_cox", CNA)
    fake_http[1].clear()
    record = {"sampleId": "s0", "patientId": "p0", "entrezGeneId": 5728,
              "molecularProfileId": public.STUDY_ID + "_gistic", "value": 0}
    for records, error in [([record], "MISSING_VALUES"), ([record, record], "DUPLICATE"),
                           ([{**record, "patientId": "p1"}], "IDENTITY"),
                           ([{**record, "value": 0.5}], "INVALID_DISCRETE"),
                           ([{**record, "value": True}], "INVALID_DISCRETE")]:
        fake_http[1]["cna_records"] = records
        with pytest.raises(ValueError, match=error):
            public_fetch._fetch_tables(trusted, "survival_cox", CNA)


def test_alteration_union_requires_both_assays_and_group_carrier(pinned, fake_http):
    trusted = public.trusted_assessment(public.DATASET_ID, "survival_cox")
    source = {"kind": "alteration", "gene": "TP53", "variant_classes": "non_silent", "cna_states": ["-2", "2"]}
    p = {**PFS, "exposure": "TP53_ALTERED", "exposure_source": source}
    tables, manifest = public_fetch._fetch_tables(trusted, "survival_cox", p)
    # p0 mutation only, p1 CNA only; p2 lacks CNA, p3 lacks mutation profiling.
    assert [(r["patient_id"], r["TP53_ALTERED"]) for r in tables["table"][1]] == [("p0", 1), ("p1", 1)]
    assert manifest["dropped_counts"]["not_assayed"] == 2
    assert manifest["alteration_exposure"]["both_profiled_n"] == 2
    fake_http[1]["mutations"] = [mutation_record(0, "Silent")]
    tables, _ = public_fetch._fetch_tables(trusted, "survival_cox", p)
    assert [r["TP53_ALTERED"] for r in tables["table"][1]] == [0, 1]
    for kind, expected_n in [("cna", 3), ("alteration", 2)]:
        params = {"mode": "gene_by_group", "kind": kind, "gene": "TP53",
                  "group_column": "SEX", "cna_states": ["-2", "2"]}
        tables, manifest = public_fetch._fetch_tables(trusted, "genomic_association", params)
        assert len(tables["table"][1]) == expected_n
        assert tables["table"][0] == ["patient_id", "TP53_ALTERED", "TP53_CNA", "SEX"]
        assert [r["TP53_ALTERED"] for r in tables["table"][1]] == ([0, 1, 1] if kind == "cna" else [0, 1])


@pytest.mark.skipif(os.environ.get("PCA_RUN_LIVE_CBIOPORTAL") != "1", reason="Opt-in real cBioPortal fetch")
def test_live_cbioportal_pten_cna_counts():
    trusted = public.trusted_assessment(public.DATASET_ID, "survival_cox")
    tables, manifest = public_fetch._fetch_tables(trusted, "survival_cox", CNA)
    counts = manifest["cna_exposure"]["counts_per_state"]
    assert sum(counts.values()) == manifest["cna_exposure"]["profiled_n"]
    assert sum(manifest["cna_exposure"]["analyzed_counts_per_state"].values()) == len(tables["table"][1])
    assert set(counts) == {"-2", "-1", "0", "1", "2"}
    print(json.dumps(manifest["cna_exposure"], sort_keys=True))


@pytest.mark.parametrize("kind,patients,carriers", [
    ("mutation", ["p0", "p1", "p2"], [1, 0, 0]),
    ("cna", ["p0", "p1", "p3"], [0, 1, 0]),
    ("alteration", ["p0", "p1"], [1, 1]),
])
def test_gene_frequency_fetch_denominators(pinned, fake_http, kind, patients, carriers):
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": kind}
    if kind != "mutation":
        p["cna_states"] = [-2]
    tables, manifest = public_fetch._fetch_tables(
        public.trusted_assessment(public.DATASET_ID, "genomic_association"), "genomic_association", p)
    rows = tables["table"][1]
    assert [r["patient_id"] for r in rows] == patients
    column = "TP53" if kind == "mutation" else "TP53_ALTERED"
    assert [r[column] for r in rows] == carriers
    assert manifest["dropped_counts"]["not_assayed"] == 4 - len(patients)
    assert not any(c.url.path.endswith("clinical-data/fetch") for c in fake_http[0])


def test_gene_frequency_missing_cna_call_excluded(pinned, fake_http):
    fake_http[1]["cna_records"] = [{"sampleId": "s0", "patientId": "p0", "entrezGeneId": 7157,
        "molecularProfileId": public.STUDY_ID + "_gistic", "value": -1}]
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": "cna", "cna_states": [-1]}
    tables, manifest = public_fetch._fetch_tables(
        public.trusted_assessment(public.DATASET_ID, "genomic_association"), "genomic_association", p)
    assert len(tables["table"][1]) == 1
    # R24-1: s2 was never profiled; s1 and s3 were profiled but returned no call for the gene.
    assert manifest["dropped_counts"]["not_assayed"] == 1
    assert manifest["dropped_counts"]["profiled_without_gene_call"] == 2


def test_gene_frequency_classes_count_patients_once(pinned, fake_http):
    fake_http[1]["mutations"] = [mutation_record(0, "Missense_Mutation"),
        mutation_record(0, "Missense_Mutation"), mutation_record(0, "Nonsense_Mutation"),
        mutation_record(1, "Silent"), mutation_record(2, "Missense_Mutation")]
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": "alteration", "cna_states": [-1]}
    tables, _ = public_fetch._fetch_tables(
        public.trusted_assessment(public.DATASET_ID, "genomic_association"), "genomic_association", p)
    assert [(r["patient_id"], r["TP53_CLASSES"]) for r in tables["table"][1]] == [
        ("p0", "Missense_Mutation;Nonsense_Mutation"), ("p1", "")]


class _AliasAdapter:
    """Minimal adapter double: the exact symbol 404s and the alias endpoint answers."""

    def __init__(self, alias_matches):
        self.alias_matches = alias_matches

    def _get(self, client, endpoint, parameters, label, calls):
        from pca_research_agent.analysis.cbioportal import CbioPortalTransportError
        calls.append(endpoint)
        if endpoint == "/genes":
            return self.alias_matches
        raise CbioPortalTransportError("cBioPortal request failed after 3 attempts: HTTP 404")


@pytest.mark.parametrize("matches, code", [
    ([{"entrezGeneId": 10987, "hugoGeneSymbol": "COPS5"}], "GENE_SYMBOL_NOT_OFFICIAL: CSN5 is an alias of COPS5"),
    ([], "GENE_SYMBOL_NOT_FOUND: CSN5"),
])
def test_gene_alias_is_reported_not_substituted(matches, code):
    # v10 Q19: hosts passed CSN5; the 404 gave no route to the official symbol COPS5.
    from pca_research_agent.analysis.public_fetch import _gene_identity
    calls = []
    with pytest.raises(ValueError, match=code):
        _gene_identity(_AliasAdapter(matches), None, "CSN5", calls)
    assert calls == ["/genes/CSN5", "/genes"]


def test_pinned_sample_selection_overrides_unreliable_labels():
    from pca_research_agent.analysis.public_admission import primary_samples
    samples = [{"sampleId": "P1", "patientId": "A", "sampleType": "Primary Solid Tumor"},
               {"sampleId": "M1", "patientId": "B", "sampleType": "Primary Solid Tumor"},  # mislabelled metastasis
               {"sampleId": "C1", "patientId": "C", "sampleType": "Primary Solid Tumor"}]  # cell line
    assert len(primary_samples(samples)) == 3  # label rule cannot separate them
    pinned = {"identity_and_reuse": {"sample_selection": {"included_sample_ids": ["P1"]}}}
    assert [s["sampleId"] for s in primary_samples(samples, pinned)] == ["P1"]
    with pytest.raises(ValueError, match="SAMPLE_SELECTION_DIFFERS_FROM_PINNED_COHORT"):
        primary_samples(samples, {"identity_and_reuse": {"sample_selection": {"included_sample_ids": ["P1", "X9"]}}})
    with pytest.raises(ValueError, match="INVALID_PINNED_SAMPLE_SELECTION"):
        primary_samples(samples, {"identity_and_reuse": {"sample_selection": {"included_sample_ids": []}}})
    two = samples + [{"sampleId": "P2", "patientId": "A", "sampleType": "Primary Solid Tumor"}]
    with pytest.raises(ValueError, match="ONE_SAMPLE_PER_PATIENT"):
        primary_samples(two, {"identity_and_reuse": {"sample_selection": {"included_sample_ids": ["P1", "P2"]}}})


def test_targeted_panel_gene_off_panel_is_not_assayed_not_wild_type(pinned, fake_http):
    # R24-1: prad_mskcc sequenced 135 genes on two panels; an off-panel gene must not become 0/n.
    calls, faults = fake_http
    faults["gene_panels"] = [{"sampleId": "s0", "profiled": True, "genePanelId": "panelA"},
                             {"sampleId": "s1", "profiled": True, "genePanelId": "panelB"},
                             {"sampleId": "s2", "profiled": True, "genePanelId": None}]
    faults["panel_genes"] = {"panelA": {"genes": [{"entrezGeneId": 7157}]},
                             "panelB": {"genes": [{"entrezGeneId": 8405}]}}
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": "mutation"}
    tables, _ = public_fetch._fetch_tables(
        public.trusted_assessment(public.DATASET_ID, "genomic_association"), "genomic_association", p)
    # only s0 (panelA carries TP53) is assayed; s1 off-panel and s2 unknown panel are excluded
    assert [r["patient_id"] for r in tables["table"][1]] == ["p0"]


def test_gene_absent_from_every_panel_is_refused_not_zero(pinned, fake_http):
    calls, faults = fake_http
    faults["gene_panels"] = [{"sampleId": s, "profiled": True, "genePanelId": "panelB"} for s in ("s0", "s1", "s2")]
    faults["panel_genes"] = {"panelB": {"genes": [{"entrezGeneId": 8405}]}}
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": "mutation"}
    with pytest.raises(ValueError, match="GENE_NOT_ON_SEQUENCING_PANEL"):
        public_fetch._fetch_tables(
            public.trusted_assessment(public.DATASET_ID, "genomic_association"), "genomic_association", p)


def test_missing_coverage_record_is_refused_not_wild_type(pinned, fake_http):
    calls, faults = fake_http
    faults["gene_panels"] = []
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": "mutation"}
    with pytest.raises(ValueError, match="MUTATION_COVERAGE_UNKNOWN"):
        public_fetch._fetch_tables(
            public.trusted_assessment(public.DATASET_ID, "genomic_association"), "genomic_association", p)


def test_alteration_frequency_exclusions_reconcile(pinned, fake_http):
    calls, faults = fake_http
    faults["cna_records"] = [{"sampleId": "s0", "patientId": "p0", "entrezGeneId": 7157,
                              "molecularProfileId": public.STUDY_ID + "_gistic", "value": -1}]
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": "alteration", "cna_states": [-1]}
    tables, manifest = public_fetch._fetch_tables(
        public.trusted_assessment(public.DATASET_ID, "genomic_association"), "genomic_association", p)
    d = manifest["dropped_counts"]
    analyzed = len(tables["table"][1])
    assert analyzed + d["not_assayed"] + d.get("profiled_without_gene_call", 0) == 4


def test_bare_release_ids_are_recognised(monkeypatch):
    monkeypatch.setattr(public, "candidate_datasets", lambda: [
        "cbioportal:prad_tcga", "cbioportal:prad_tcga_pan_can_atlas_2018", "gdc_biotab:TCGA-PRAD"])
    with pytest.raises(ValueError, match="do not mix cBioPortal releases"):
        public.validate_release_selection("cbioportal:prad_tcga_pan_can_atlas_2018", "genomic_association", {},
                                          question="TP53 frequency in prad_tcga, not prad_tcga_pan_can_atlas_2018?")
