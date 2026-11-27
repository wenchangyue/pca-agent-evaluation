"""Offline UA-0002 fixtures; synthetic pins never stand in for a live assessment."""
import copy
import csv
import hashlib
import io
import json
import os
from unittest.mock import Mock

import httpx
import pytest

from pca_research_agent.analysis import gdc_biotab as gdc
from pca_research_agent.analysis import public_admission as public
from pca_research_agent.analysis import public_fetch, recipe_runner
from pca_research_agent.analysis.recipe_report import report_text
from pca_research_agent.analysis.recipes import prepare_recipe
from tests.unit.test_local_admission import components
from tests.unit.test_local_recipe_paths import _focused_path
from tests.unit.test_native_recipe_execution import successful_runner

BCR = {"endpoint": "BCR", "time": "BCR_MONTHS", "event": "BCR_STATUS", "time_unit": "months",
       "time_origin": "diagnosis", "exposure": "SURGICAL_MARGIN", "covariates": [], "competing_events": False}
MUTATION = {**BCR, "exposure": "TP53_MUTATED", "exposure_source": {
    "kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}}


def barcode(i):
    return f"TCGA-AA-{i:04d}"


def biotab(headers, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
    writer.writerows([headers, ["label"] * len(headers), ["CDE"] * len(headers), *rows])
    return stream.getvalue().encode()


@pytest.fixture
def gdc_pin(tmp_path, monkeypatch):
    monkeypatch.delenv("PCA_UPSTREAM_ASSESSMENTS", raising=False)
    headers = ["bcr_patient_barcode", "biochemical_recurrence_indicator",
               "days_to_biochemical_recurrence_first", "last_contact_days_to", "residual_tumor", "AGE"]
    rows = [[barcode(i), *r] for i, r in enumerate([
        ["YES", "60", "30", "R0", "60"],
        ["NO", "", "100", "R1", "61"],
        ["NO", "", "90", "R2", "62"],
        ["YES", "[Not Available]", "90", "RX", "63"],
        ["[Unknown]", "", "90", "R0", "64"],
        ["NO", "", "", "R0", "65"],
        ["YES", "0", "90", "R1", "66"],
        ["NO", "", "90", "RX", "67"],
        ["NO", "", "90", "[Not Evaluated]", "68"],
    ])]
    follow_headers = [*headers[:4], "new_tumor_event_type"]
    follow_rows = [[barcode(1), "YES", "20", "80", "Biochemical Evidence of Disease"],
                   [barcode(2), "NO", "", "120", ""],
                   [barcode(0), "YES", "45", "30", ""]]
    files = {"patient": biotab(headers, rows), "follow_up": biotab(follow_headers, follow_rows)}
    metadata = tmp_path / "gdc_metadata"
    metadata.mkdir()
    pins = {}
    for i, role in enumerate(("patient", "follow_up", "biospecimen_sample")):
        raw = files.get(role, b"not downloaded")
        file_id = f"00000000-0000-0000-0000-{i:012d}"
        pins[role] = {"file_id": file_id, "file_name": role + ".txt",
                      "md5sum": hashlib.md5(raw).hexdigest(), "file_size": len(raw)}
        (metadata / f"gdc_file_{file_id}.json").write_text(json.dumps(pins[role]))
    assessment = {"assessment_id": "UA-0002", "repository": "GDC", "study_id": public.GDC_STUDY_ID,
                  "files": pins, "intended_uses": ["survival_cox", "cohort_selection"],
                  "use_scope": "single_cohort", "statistical_unit": "PATIENT",
                  "linkage": {"allowed_with": ["UA-0001"], "key": "TCGA patient barcode"},
                  "identity_and_reuse": {"decision": "ACCEPT"},
                  "access_and_license": {"decision": "ACCEPT"},
                  "cohort_and_endpoint": {"decision": "ACCEPT_WITH_CONTROLS", "endpoints": {"BCR": {
                      "time_origin": "diagnosis", "event_fields": ["biochemical_recurrence_indicator",
                          "days_to_biochemical_recurrence_first"], "censor_field": "last_contact_days_to",
                      "derivation": "Earliest dated YES across patient and follow-up; all NO censored at last contact."}},
                      "exposures": {"surgical_margin": {"field": "residual_tumor", "values": ["R0", "R1", "R2", "RX"]}}}}
    cbio_metadata = tmp_path / "cbio_metadata"
    cbio_metadata.mkdir()
    samples = [{"sampleId": f"s{i}", "patientId": barcode(i), "studyId": public.STUDY_ID,
                "sampleType": "Primary Solid Tumor"} for i in range(3)]
    (cbio_metadata / "samples.json").write_text(json.dumps(samples))
    cbio = {"assessment_id": "UA-0001", "repository": "cBioPortal", "study_id": public.STUDY_ID,
            "intended_uses": ["survival_cox", "cohort_selection"], "use_scope": "single_cohort",
            "statistical_unit": "PATIENT", "identity_and_reuse": {"decision": "ACCEPT"},
            "access_and_license": {"decision": "ACCEPT"},
            "cohort_and_endpoint": {"decision": "ACCEPT_WITH_CONTROLS", "endpoints": {"PFS": ["PFS_MONTHS", "PFS_STATUS"]}}}
    config = tmp_path / "gdc_pins.json"
    def repin():
        entries = []
        for label, a, directory in (("gdc", assessment, metadata), ("cbio", cbio, cbio_metadata)):
            doc = {"status": "RESEARCHER_CONFIRMED_DRAFT", "positive_assessments": [a],
                   "source_files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}}
            path = tmp_path / (label + "_assessment.json")
            path.write_text(json.dumps(doc))
            entries.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "source_metadata_dir": str(directory)})
        config.write_text(json.dumps({"assessments": entries}))
    repin()
    monkeypatch.setattr(public, "CONFIG_PATH", config)
    return {"files": files, "assessment": assessment, "repin": repin, "config": config,
            "metadata": metadata, "samples": samples, "cbio": cbio}


@pytest.fixture
def gdc_http(gdc_pin, monkeypatch):
    calls = []
    def handler(request):
        calls.append(request)
        path = request.url.path
        if request.url.host == "api.gdc.cancer.gov":
            role = next(role for role, pin in gdc_pin["assessment"]["files"].items() if path.endswith(pin["file_id"]))
            assert role in {"patient", "follow_up"}
            return httpx.Response(200, content=gdc_pin["files"][role])
        if path.endswith("/molecular-profiles"):
            return httpx.Response(200, json=[{"studyId": public.STUDY_ID,
                "molecularProfileId": public.STUDY_ID + "_mutations", "molecularAlterationType": "MUTATION_EXTENDED"},
                {"studyId": public.STUDY_ID, "molecularProfileId": public.STUDY_ID + "_gistic",
                 "molecularAlterationType": "COPY_NUMBER_ALTERATION", "datatype": "DISCRETE"}])
        if path.endswith("_cna/sample-ids"):
            return httpx.Response(200, json=["s0", "s1"])
        if path.endswith("/molecular-data"):
            return httpx.Response(200, json=[{
                "sampleId": f"s{i}", "patientId": barcode(i), "entrezGeneId": 7157,
                "molecularProfileId": public.STUDY_ID + "_gistic", "value": value}
                for i, value in [(0, 0), (1, -2)]])
        if path.endswith("/sample-ids"):
            return httpx.Response(200, json=gdc_pin.get("sequenced", [s["sampleId"] for s in gdc_pin["samples"]]))
        if path.endswith("/genes/TP53"):
            return httpx.Response(200, json={"hugoGeneSymbol": "TP53", "entrezGeneId": 7157})
        if path.endswith("/mutations"):
            return httpx.Response(200, json=[{"sampleId": "s0", "patientId": barcode(0), "entrezGeneId": 7157,
                "molecularProfileId": public.STUDY_ID + "_mutations", "mutationType": "Missense_Mutation"}])
        if path.endswith("/clinical-data/fetch"):
            body = json.loads(request.content)
            assert body["attributeIds"] == ["EXTERNAL"]
            return httpx.Response(200, json=[{"studyId": public.STUDY_ID, "patientId": patient,
                "clinicalAttributeId": "EXTERNAL", "value": "7"} for patient in body["ids"]])
        if path.endswith("/gene-panel-data/fetch"):
            return httpx.Response(200, json=[{"sampleId": s["sampleId"], "profiled": True, "genePanelId": None}
                                             for s in gdc_pin["samples"]])  # whole exome
        raise AssertionError(str(request.url))
    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(**kw, transport=httpx.MockTransport(handler)))
    return calls


def fetch(p=BCR, method="survival_cox"):
    return public_fetch._fetch_tables(public.trusted_assessment(public.GDC_DATASET_ID, method), method, p)


def test_bcr_derivation_and_margin_raw(gdc_pin, gdc_http):
    tables, manifest = fetch()
    rows = {r["patient_id"]: r for r in tables["table"][1]}
    assert set(rows) == {barcode(i) for i in (0, 1, 2, 7)}
    assert [rows[barcode(i)]["SURGICAL_MARGIN"] for i in (0, 1, 2, 7)] == ["R0", "R1", "R2", "RX"]
    assert rows[barcode(0)]["BCR_MONTHS"] == 45 / 30.4375
    assert rows[barcode(1)]["BCR_MONTHS"] == 20 / 30.4375
    assert rows[barcode(1)]["BCR_STATUS"] == 1
    assert rows[barcode(2)]["BCR_MONTHS"] == 120 / 30.4375
    assert rows[barcode(2)]["BCR_STATUS"] == 0
    drops = manifest["dropped_counts"]
    assert {key: drops[key] for key in gdc.EXCLUSIONS} == {
        "BCR without date": 1, "No follow-up time": 1, "BCR status unknown": 1, "Time <= 0": 1,
        "Conflicting BCR records": 0, "Not in linked cohort": 0, "missing_required_values": 1}
    assert manifest["derivation_counts"]["event_after_last_contact"] == 1
    assert len(rows) + sum(drops[k] for k in gdc.EXCLUSIONS) == 9
    assert all(f["md5_verified"] for f in manifest["files"].values())
    assert len(gdc_http) == 2


@pytest.mark.parametrize("kind", ["size", "md5"])
def test_gdc_bad_hash_refuses_before_parse(gdc_pin, gdc_http, monkeypatch, kind):
    raw = gdc_pin["files"]["patient"]
    gdc_pin["files"]["patient"] = raw + b"x" if kind == "size" else b"x" * len(raw)
    parser = Mock(side_effect=AssertionError("must not parse"))
    monkeypatch.setattr(gdc, "parse_biotab", parser)
    with pytest.raises(ValueError, match="MD5_MISMATCH"):
        fetch()
    parser.assert_not_called()


@pytest.mark.parametrize("fault", ["missing_label", "extra_label", "bad_barcode"])
def test_biotab_metadata_rows_fail_closed(gdc_pin, fault):
    lines = gdc_pin["files"]["patient"].decode().splitlines()
    if fault == "missing_label":
        del lines[1]
    elif fault == "extra_label":
        lines.insert(3, lines[2])
    else:
        lines[3] = lines[3].replace(barcode(0), "unknown")
    with pytest.raises(ValueError, match="METADATA_ROWS"):
        gdc.parse_biotab("\n".join(lines).encode())


def test_bcr_mutation_linkage(gdc_pin, gdc_http):
    tables, manifest = fetch(MUTATION)
    assert [r["TP53_MUTATED"] for r in tables["table"][1]] == [1, 0, 0]
    assert manifest["linkage"]["linked_n"] == 3
    assert manifest["linkage"]["unmatched_n"] == 2
    assert manifest["dropped_counts"]["Not in linked cohort"] == 2
    assert manifest["assessment_ids"] == ["UA-0002", "UA-0001"]
    assert manifest["mutation_exposure"]["analyzed_mutated_n"] == 1


def test_bcr_patient_columns_precede_linked_clinical(gdc_pin, gdc_http):
    tables, manifest = fetch({**BCR, "exposure": "AGE", "covariates": ["EXTERNAL"]})
    assert [r["AGE"] for r in tables["table"][1]] == ["60", "61", "62"]
    assert all(r["EXTERNAL"] == "7" for r in tables["table"][1])
    assert manifest["linkage"]["columns"] == ["EXTERNAL"]


@pytest.mark.parametrize("fault", ["not_allowed", "untrusted", "duplicate", "evidence"])
def test_gdc_linkage_requires_one_trusted_ua0001(gdc_pin, gdc_http, fault):
    if fault == "not_allowed":
        gdc_pin["assessment"]["linkage"]["allowed_with"] = []
        gdc_pin["repin"]()
    else:
        config = json.loads(gdc_pin["config"].read_text())
        if fault == "untrusted":
            config["assessments"] = config["assessments"][:1]
        elif fault == "duplicate":
            config["assessments"].append(config["assessments"][1])
        else:
            from pathlib import Path
            path = Path(config["assessments"][1]["source_metadata_dir"]) / "samples.json"
            path.write_text(path.read_text() + " ")
        gdc_pin["config"].write_text(json.dumps(config))
    with pytest.raises(ValueError, match="LINKAGE_NOT_ALLOWED|TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        fetch(MUTATION)


def fetched_binding(tmp_path, monkeypatch, p=BCR, method="survival_cox"):
    from types import SimpleNamespace
    trusted = public.trusted_assessment(public.GDC_DATASET_ID, method)
    monkeypatch.setattr(public_fetch, "_precheck", lambda *a: (
        trusted, SimpleNamespace(decomposition_bundle_id="bundle", question_graph={"graph_id": "graph"}),
        SimpleNamespace(question_node_id="node"), p))
    result = public_fetch.fetch_public_recipe_inputs(runs_root=tmp_path, task_id="task", plan_id="plan",
        work_node_id="node", dataset_id=public.GDC_DATASET_ID, method=method, parameters=p)
    binding = {"task_id": "task", "plan_id": "plan", "work_node_id": "node", "question_node_id": "question", "intended_use": method, "statistical_unit": "PATIENT", "parameters": p,
               "recipe_sha256": prepare_recipe(method, p)["recipe_sha256"], "inputs": {}}
    for role, item in result["inputs"].items():
        binding["inputs"][role] = {**{k: item[k] for k in ("dataset_id", "source_type", "release_id")},
                                   **{k: item["artifact"][k] for k in ("relative_path", "sha256")}}
    return result, binding


@pytest.mark.parametrize("source", ["patient_and_follow_up", "patient_table_only"])
def test_gdc_public_verifiers(tmp_path, gdc_pin, gdc_http, monkeypatch, source):
    result, binding = fetched_binding(tmp_path, monkeypatch, {**BCR, "bcr_event_source": source})
    assert all(c["decision"] in {"ACCEPT", "ACCEPT_WITH_CONTROLS"} for c in components(tmp_path, binding).values())
    directory = (tmp_path / result["inputs"]["table"]["artifact"]["relative_path"]).parent
    assert json.loads((directory / "verified_patient_barcodes.json").read_text()) == [barcode(i) for i in range(9)]
    (directory / "verified_patient_barcodes.json").write_text(json.dumps(["outsider"]))
    assert components(tmp_path, binding)["identity_and_reuse"]["decision"] == "REJECT_FOR_THIS_USE"


@pytest.mark.parametrize("change", [{"endpoint": "PFS"}, {"time": "PFS_MONTHS"}, {"event": "PFS_STATUS"},
                                    {"time_unit": "days"}, {"time_origin": " "}])
def test_gdc_endpoint_controls(gdc_pin, change):
    a = public.trusted_assessment(public.GDC_DATASET_ID, "survival_cox").assessment
    assert public.endpoint_controls(a, "survival_cox", BCR)
    assert not public.endpoint_controls(a, "survival_cox", {**BCR, **change})


def test_gdc_cohort_admission(tmp_path, gdc_pin, gdc_http, monkeypatch):
    result, binding = fetched_binding(tmp_path, monkeypatch,
        {"unit": "patient_id", "filters": {"SURGICAL_MARGIN": ["R0", "R1"]}}, "cohort_selection")
    assert result["fetch_manifest"]["assessment_ids"] == ["UA-0002"]
    assert all(c["decision"] in {"ACCEPT", "ACCEPT_WITH_CONTROLS"} for c in components(tmp_path, binding).values())


def test_bcr_focused_path(tmp_path, gdc_pin, gdc_http, monkeypatch):
    bridge, call = _focused_path(tmp_path, "survival_cox", endpoint="BCR")
    fetched = bridge.fetch_public_recipe_inputs(**{k: call[k] for k in ("task_id", "plan_id", "work_node_id", "method")},
        dataset_id=public.GDC_DATASET_ID, parameters=MUTATION)
    prepared = bridge.prepare_task_analysis_inputs(task_id=call["task_id"], method="survival_cox",
        parameters=MUTATION, inputs=fetched["inputs"],
        **{k: fetched[k] for k in ("decomposition_bundle_id", "expected_graph_id", "question_node_id")})
    assert prepared["input_bytes_verified"]
    call.update(inputs=fetched["inputs"], parameters=MUTATION)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    assert result["stage_manifest"]["admission_decision"] == "ACCEPT_WITH_CONTROLS"
    runner.assert_called_once()


def test_gdc_report_definition_and_counts(gdc_pin, gdc_http):
    _, manifest = fetch(MUTATION)
    summary = {"method": "survival_cox", "data": {**manifest, "inputs": {}, "statistical_unit": "PATIENT"},
               "cohort_flow": {"source_n": {"value": 9, "unit": "patients"}, "analyzed_n": 3,
                   "excluded": [{"reason": k, "n": manifest["dropped_counts"][k]} for k in gdc.EXCLUSIONS]},
               "key_results": [], "warnings": [], "limitations": "Synthetic fixture"}
    for image_bytes in (None, {}):
        report = report_text("BCR?", summary, {"inputs": {}, "outputs": {}}, {"figures": []}, image_bytes=image_bytes)
        for expected in ("UA-0001", "UA-0002", "Earliest dated YES", "diagnosis", "last_contact_days_to",
                         "BCR without date", "Not in linked cohort", "follow_up_yes_with_day"):
            assert expected in report


@pytest.mark.skipif(os.environ.get("PCA_RUN_LIVE_GDC") != "1", reason="Opt-in real GDC fetch")
def test_live_gdc_bcr_margin_fetch():
    trusted = public.trusted_assessment(public.GDC_DATASET_ID, "survival_cox")
    p = {**BCR, "time_origin": trusted.assessment["cohort_and_endpoint"]["endpoints"]["BCR"]["time_origin"]}
    tables, manifest = public_fetch._fetch_tables(trusted, "survival_cox", p)
    assert all(f["md5_verified"] for f in manifest["files"].values())
    assert len(tables["table"][1]) + sum(manifest["dropped_counts"][k] for k in gdc.EXCLUSIONS) == manifest["source_patient_count"]


@pytest.mark.parametrize("fault", ["raw_source", "unknown_patient", "endpoint", "margin", "linked_pin"])
def test_gdc_admission_rechecks_provenance(tmp_path, gdc_pin, gdc_http, monkeypatch, fault):
    _, binding = fetched_binding(tmp_path, monkeypatch, MUTATION if fault == "linked_pin" else BCR)
    item = binding["inputs"]["table"]
    table_path = tmp_path / item["relative_path"]
    directory = table_path.parent
    if fault == "raw_source":
        path = directory / "patient.txt"
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "linked_pin":
        config = json.loads(gdc_pin["config"].read_text())
        config["assessments"] = config["assessments"][:1]
        gdc_pin["config"].write_text(json.dumps(config))
    else:
        rows = list(csv.DictReader(io.StringIO(table_path.read_text()), delimiter="\t"))
        column, value = {"unknown_patient": ("patient_id", "TCGA-ZZ-9999"),
                         "endpoint": ("BCR_MONTHS", "999"), "margin": ("SURGICAL_MARGIN", "R2")}[fault]
        rows[0][column] = value
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        table_path.write_text(stream.getvalue())
        item["sha256"] = hashlib.sha256(table_path.read_bytes()).hexdigest()
        path = directory / "fetch_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["inputs"]["table"]["artifact"]["sha256"] = item["sha256"]
        path.write_text(json.dumps(manifest))
    assert components(tmp_path, binding)["identity_and_reuse"]["decision"] == "REJECT_FOR_THIS_USE"


@pytest.mark.parametrize("token", sorted(gdc.MISSING))
def test_biotab_missing_tokens(token):
    raw = biotab(["bcr_patient_barcode", "field"], [[barcode(0), token]])
    assert gdc.parse_biotab(raw)[1][0]["field"] == ""


@pytest.mark.parametrize("patient,follow,event,day,reason", [
    ({"biochemical_recurrence_indicator": "YES", "days_to_biochemical_recurrence_first": "10"}, [], 1, 10, None),
    ({"biochemical_recurrence_indicator": "NO", "last_contact_days_to": "100"},
     [{"new_tumor_event_type": "Biochemical Evidence of Disease", "days_to_biochemical_recurrence_first": "25"}], 1, 25, None),
    ({"biochemical_recurrence_indicator": "NO", "last_contact_days_to": "0"}, [], None, None, "Time <= 0"),
    ({"biochemical_recurrence_indicator": "NO", "new_tumor_event_type": "Biochemical Evidence of Disease",
      "days_to_biochemical_recurrence_first": "10"}, [], None, None, "Conflicting BCR records"),
    ({"biochemical_recurrence_indicator": "YES", "days_to_biochemical_recurrence_first": "NaN"}, [],
     None, None, "BCR without date"),
    # Follow-up rows silent on BCR do not exclude a NO patient and do not extend follow-up.
    ({"biochemical_recurrence_indicator": "NO", "last_contact_days_to": "300"},
     [{"last_contact_days_to": "900"}], 0, 300, None),
    ({"biochemical_recurrence_indicator": "NO", "last_contact_days_to": "300"},
     [{"biochemical_recurrence_indicator": "NO", "last_contact_days_to": "600"}, {"last_contact_days_to": "900"}],
     0, 600, None),
    ({"last_contact_days_to": "300"}, [{"last_contact_days_to": "900"}], None, None, "BCR status unknown"),
])
def test_bcr_additional_derivation_cases(patient, follow, event, day, reason):
    rows, dropped, counts = gdc.derive([{"bcr_patient_barcode": barcode(0), **patient}],
        [{"bcr_patient_barcode": barcode(0), **r} for r in follow])
    if reason:
        assert not rows and dropped[reason] == 1
    else:
        assert rows[barcode(0)]["BCR_STATUS"] == event
        assert rows[barcode(0)]["BCR_MONTHS"] == day / 30.4375
    assert len(rows) + sum(dropped.values()) == counts["source_patients"] == 1


def test_gdc_exactly_one_pin_and_rehashed_evidence(gdc_pin):
    config = json.loads(gdc_pin["config"].read_text())
    config["assessments"].append(config["assessments"][0])
    gdc_pin["config"].write_text(json.dumps(config))
    with pytest.raises(ValueError, match="TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        public.trusted_assessment(public.GDC_DATASET_ID, "survival_cox")
    gdc_pin["repin"]()
    path = next(gdc_pin["metadata"].iterdir())
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        public.trusted_assessment(public.GDC_DATASET_ID, "survival_cox")


def test_bcr_summary_fetch_counts(tmp_path):
    from pca_research_agent.analysis.result_summary import summarize_loaded
    from tests.unit.test_recipe_report import _public_summary_fixture
    directory, manifest, contents, path = _public_summary_fixture(tmp_path)
    fetch = json.loads(path.read_text())
    fetch.update(bcr_event_source="patient_table_only", assessment_ids=["UA-0002", "UA-0001"], bcr_definition={
        "derivation": "earliest YES", "time_origin": "diagnosis", "censor_field": "last_contact_days_to"},
        derivation_counts={"event": 1, "censored": 1}, linkage={"linked_n": 2, "unmatched_n": 1},
        dropped_counts={"BCR without date": 1, "BCR status unknown": 1, "Not in linked cohort": 1})
    path.write_text(json.dumps(fetch))
    summary = summarize_loaded(tmp_path, manifest, directory, contents)
    assert summary["cohort_flow"]["source_n"]["value"] == 5
    assert summary["cohort_flow"]["analyzed_n"] == 2
    assert sum(r["n"] for r in summary["cohort_flow"]["excluded"]) == 3
    assert summary["data"]["assessment_ids"] == ["UA-0002", "UA-0001"]
    assert summary["data"]["derivation_counts"] == {"event": 1, "censored": 1}
    from pca_research_agent.analysis.recipe_report import report_text
    text = report_text("BCR?", summary, manifest, {"figures": []})
    assert "BCR events counted from: patient_table_only" in text


def test_gdc_patient_cohort_summary():
    from pca_research_agent.analysis.result_summary import _summarize
    from tests.unit.test_recipe_result_summary import _payload
    contents = {"result.json": json.dumps(_payload("cohort_selection")).encode(),
                "selection_audit.tsv": b"patient_id\tselected\treason\np1\tTRUE\t\np2\tFALSE\tSURGICAL_MARGIN;\n",
                "selected_metadata.tsv": b"patient_id\tSURGICAL_MARGIN\np1\tR0\n"}
    summary = _summarize("cohort_selection", contents, {})
    assert summary["n"]["selected_patients"]["value"] == 1
    assert summary["n"]["excluded_patients"]["value"] == 1
    assert "selected_samples" not in summary["n"]


@pytest.mark.parametrize("source,days,status", [
    ("patient_and_follow_up", [45, 20, 120], [1, 1, 0]),
    ("patient_table_only", [60, 100, 90], [1, 0, 0]),
])
def test_bcr_event_source_same_fixture(gdc_pin, gdc_http, source, days, status):
    tables, manifest = fetch(p={**BCR, "bcr_event_source": source})
    rows = {r["patient_id"]: r for r in tables["table"][1]}
    assert manifest["bcr_event_source"] == source
    assert [rows[barcode(i)]["BCR_STATUS"] for i in range(3)] == status
    assert [rows[barcode(i)]["BCR_MONTHS"] for i in range(3)] == pytest.approx([d / 30.4375 for d in days])


@pytest.mark.parametrize("kind,suffix,expected", [("cna", "CNA", ["0", "-2"]),
                                                   ("alteration", "ALTERED", [1, 1])])
def test_bcr_cna_linkage_preserves_assay_exclusions(gdc_pin, gdc_http, kind, suffix, expected):
    source = {"kind": kind, "gene": "TP53"}
    if kind == "alteration":
        source.update(variant_classes="non_silent", cna_states=["-2", "2"])
    p = {**BCR, "exposure": "TP53_" + suffix, "exposure_source": source}
    tables, manifest = fetch(p)
    assert [r[p["exposure"]] for r in tables["table"][1]] == expected
    assert manifest["dropped_counts"]["not_assayed"] == 1
    assert manifest["dropped_counts"]["Not in linked cohort"] == 2
    assert manifest[kind + "_exposure"]["gene"] == "TP53"


RACE = {"mode": "gene_by_group", "gene": "TP53", "group_column": "race"}


@pytest.fixture
def race_pin(gdc_pin):
    headers, patients = gdc.parse_biotab(gdc_pin["files"]["patient"])
    races = ["WHITE", "BLACK", "ASIAN", "[Not Available]", "[Not Evaluated]",
             "[Unknown]", "WHITE", "WHITE", "BLACK"]
    raw = biotab([*headers, "race"], [[*[r[c] for c in headers], race]
                 for r, race in zip(patients, races, strict=True)])
    gdc_pin["files"]["patient"] = raw
    pin = gdc_pin["assessment"]["files"]["patient"]
    pin.update(md5sum=hashlib.md5(raw).hexdigest(), file_size=len(raw))
    gdc_pin["cbio"]["intended_uses"].append("genomic_association")
    samples = gdc_pin["samples"]
    samples[:] = [{"sampleId": f"s{i}", "patientId": barcode(i), "studyId": public.STUDY_ID,
                  "sampleType": "Primary Solid Tumor"} for i in [0, 1, 2, 3, 4, 5, 6, 8]]
    gdc_pin["sequenced"] = [f"s{i}" for i in range(7)]
    config = json.loads(gdc_pin["config"].read_text())
    from pathlib import Path
    (Path(config["assessments"][1]["source_metadata_dir"]) / "samples.json").write_text(json.dumps(samples))
    gdc_pin["repin"]()
    assessment = copy.deepcopy(gdc_pin["assessment"])
    assessment.update(assessment_id="UA-0003", extends="UA-0002", intended_uses=["genomic_association"])
    assessment["cohort_and_endpoint"]["group_fields"] = {
        "race": {"field": "race", "control": "Recorded race; exclude missing values; association only"}}
    config = json.loads(gdc_pin["config"].read_text())
    document = json.loads(Path(config["assessments"][0]["path"]).read_text())
    document["positive_assessments"] = [assessment]
    path = gdc_pin["config"].parent / "race_assessment.json"
    path.write_text(json.dumps(document))
    config["assessments"].append({**config["assessments"][0], "path": str(path),
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    gdc_pin["config"].write_text(json.dumps(config))
    return gdc_pin


def test_gdc_method_specific_assessment(race_pin):
    for method, expected in [("survival_cox", "UA-0002"), ("cohort_selection", "UA-0002"),
                             ("genomic_association", "UA-0003")]:
        assert public.trusted_assessment(public.GDC_DATASET_ID, method).assessment["assessment_id"] == expected
    config = json.loads(race_pin["config"].read_text())
    config["assessments"].append(config["assessments"][-1])
    race_pin["config"].write_text(json.dumps(config))
    with pytest.raises(ValueError, match="TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        public.trusted_assessment(public.GDC_DATASET_ID, "genomic_association")
    assert public.trusted_assessment(public.GDC_DATASET_ID, "survival_cox").assessment["assessment_id"] == "UA-0002"


@pytest.mark.parametrize("patch,expected,excluded", [
    ({}, [0, 1, 2, 6], 0),
    ({"groups": ["WHITE", "BLACK"]}, [0, 1, 6], 1),
    ({"group_map": {"W": ["WHITE"], "Other": ["BLACK", "ASIAN"]}}, [0, 1, 2, 6], 0),
])
def test_gdc_race_groups_and_linkage(race_pin, gdc_http, patch, expected, excluded):
    tables, manifest = fetch({**RACE, **patch}, "genomic_association")
    rows = tables["table"][1]
    assert [r["patient_id"] for r in rows] == [barcode(i) for i in expected]
    assert [r["TP53"] for r in rows] == [1, *[0] * (len(rows) - 1)]
    assert rows[0]["race"] == "WHITE"
    assert manifest["assessment_ids"] == ["UA-0003", "UA-0001"]
    assert manifest["linkage"]["linked_n"] == 7
    assert manifest["linkage"]["unmatched_n"] == 2
    assert manifest["dropped_counts"] == {"Not in linked cohort": 1, "not_assayed": 1,
                                           "missing_group": 3, "excluded_group": excluded}
    assert len(rows) + sum(manifest["dropped_counts"].values()) == 9
    assert manifest["mutation_frequency"]["analyzed_mutated_n"] == 1
    assert list(manifest["files"]) == ["patient"]
    assert not any("clinical-data" in str(call.url) for call in gdc_http)


@pytest.mark.parametrize("p", [{**RACE, "group_column": "AGE"}, {**RACE, "group_column": "RACE"},
                               {"feature_a": "TP53", "feature_b": "SPOP"}])
def test_gdc_other_group_refused(race_pin, gdc_http, p):
    a = public.trusted_assessment(public.GDC_DATASET_ID, "genomic_association").assessment
    assert not public.endpoint_controls(a, "genomic_association", p)
    with pytest.raises(ValueError, match="GDC_GROUP_NOT_COVERED"):
        fetch(p, "genomic_association")
    assert not gdc_http


@pytest.mark.parametrize("kind", ["mutation", "alteration"])
def test_gdc_race_admission(tmp_path, race_pin, gdc_http, monkeypatch, kind):
    p = {**RACE, "kind": kind}
    if kind == "alteration":
        p["cna_states"] = ["-2", "2"]
    result, binding = fetched_binding(tmp_path, monkeypatch, p, "genomic_association")
    assert all(c["decision"] in {"ACCEPT", "ACCEPT_WITH_CONTROLS"}
               for c in components(tmp_path, binding).values())
    if kind == "alteration":
        assert result["fetch_manifest"]["row_counts"] == {"table": 2}
        assert result["fetch_manifest"]["alteration_frequency"]["analyzed_altered_n"] == 2
    binding["parameters"]["group_column"] = "AGE"
    assert components(tmp_path, binding)["identity_and_reuse"]["decision"] == "REJECT_FOR_THIS_USE"


def test_gdc_race_focused_path(tmp_path, race_pin, gdc_http, monkeypatch):
    bridge, call = _focused_path(tmp_path, "genomic_association")
    fetched = bridge.fetch_public_recipe_inputs(**{k: call[k] for k in ("task_id", "plan_id", "work_node_id", "method")},
        dataset_id=public.GDC_DATASET_ID, parameters=RACE)
    prepared = bridge.prepare_task_analysis_inputs(task_id=call["task_id"], method="genomic_association",
        parameters=RACE, inputs=fetched["inputs"],
        **{k: fetched[k] for k in ("decomposition_bundle_id", "expected_graph_id", "question_node_id")})
    assert prepared["input_bytes_verified"]
    call.update(inputs=fetched["inputs"], parameters=RACE)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    assert result["stage_manifest"]["admission_decision"] == "ACCEPT_WITH_CONTROLS"
    runner.assert_called_once()


@pytest.mark.parametrize("fault", ["raw_source", "race", "group_definition", "linked_pin"])
def test_race_admission_rechecks_provenance(tmp_path, race_pin, gdc_http, monkeypatch, fault):
    _, binding = fetched_binding(tmp_path, monkeypatch, RACE, "genomic_association")
    item = binding["inputs"]["table"]
    table = tmp_path / item["relative_path"]
    directory = table.parent
    manifest_path = directory / "fetch_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if fault == "raw_source":
        path = directory / "patient.txt"
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "linked_pin":
        config = json.loads(race_pin["config"].read_text())
        del config["assessments"][1]
        race_pin["config"].write_text(json.dumps(config))
    elif fault == "group_definition":
        manifest["group_definition"]["field"] = "AGE"
    else:
        table.write_text(table.read_text().replace("WHITE", "BLACK"))
        item["sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
        manifest["inputs"]["table"]["artifact"]["sha256"] = item["sha256"]
    manifest_path.write_text(json.dumps(manifest))
    assert components(tmp_path, binding)["identity_and_reuse"]["decision"] == "REJECT_FOR_THIS_USE"


def test_race_hash_before_parse(race_pin, gdc_http, monkeypatch):
    race_pin["files"]["patient"] += b"x"
    parser = Mock(side_effect=AssertionError("must not parse"))
    monkeypatch.setattr(gdc, "parse_biotab", parser)
    with pytest.raises(ValueError, match="MD5_MISMATCH"):
        fetch(RACE, "genomic_association")
    parser.assert_not_called()
