"""Lean interface tests: synthetic pinned evidence, mocked HTTP and fake R only."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from pca_research_agent.analysis import public_admission as public
from pca_research_agent.analysis import recipe_figures, recipe_runner
from pca_research_agent.analysis.data_catalog import find_data
from pca_research_agent.analysis.lean_run import AUTOMATED_REVIEW, run_analysis
from pca_research_agent.analysis.recipes import RECIPES
from pca_research_agent.host_bridge import CodexHostBridge
from tests.unit import test_gdc_biotab as biotab
from tests.unit import test_public_admission as cbio
from tests.unit.test_recipe_report import _fake_figures

APPROVAL = {"researcher_id": "synthetic-researcher", "statement": "I approve this specific synthetic analysis and its omitted scope."}
QUESTION = "In the TCGA-PRAD PanCancer Atlas cohort, is age associated with PFS from diagnosis? Return a patient-level Cox model."
BCR_QUESTION = "Among patients with TCGA-PRAD primary tumors, is TP53 mutation associated with BCR from diagnosis? Return a Cox model."
RACE_QUESTION = "Among patients with TCGA-PRAD primary tumors, compare TP53 mutation frequency between recorded WHITE and BLACK race groups using Fisher's test."


@pytest.fixture
def pinned(tmp_path, monkeypatch):
    fixture = cbio.pinned.__wrapped__(tmp_path, monkeypatch)
    monkeypatch.delenv("PCA_UPSTREAM_ASSESSMENTS", raising=False)
    fixture["document"]["positive_assessments"][0]["assessment_id"] = "UA-0001"
    return fixture


@pytest.fixture
def fake_http(monkeypatch, pinned):
    return cbio.fake_http.__wrapped__(monkeypatch, pinned)


@pytest.fixture
def gdc_pin(tmp_path, monkeypatch):
    return biotab.gdc_pin.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture
def race_pin(gdc_pin):
    return biotab.race_pin.__wrapped__(gdc_pin)


@pytest.fixture
def gdc_http(gdc_pin, monkeypatch):
    return biotab.gdc_http.__wrapped__(gdc_pin, monkeypatch)


@pytest.fixture
def catalog_pin(race_pin):
    config = json.loads(race_pin["config"].read_text())
    pin = config["assessments"][1]
    path = Path(pin["path"])
    document = json.loads(path.read_text())
    attrs = [{"clinicalAttributeId": "AGE", "displayName": "Diagnosis Age", "patientAttribute": True},
             {"clinicalAttributeId": "PATH_T_STAGE", "displayName": "Pathological T stage", "patientAttribute": True},
             {"clinicalAttributeId": "TUMOR_PURITY", "displayName": "Tumor purity", "patientAttribute": False}]
    raw = json.dumps(attrs).encode()
    (Path(pin["source_metadata_dir"]) / "clinical_attributes.json").write_bytes(raw)
    document["source_files_sha256"]["clinical_attributes.json"] = hashlib.sha256(raw).hexdigest()
    document["positive_assessments"][0]["cohort_and_endpoint"].update(
        time_origin="diagnosis", definition="Synthetic PFS definition")
    path.write_text(json.dumps(document))
    pin["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    race_pin["config"].write_text(json.dumps(config))
    return race_pin


def test_catalog_all_admitted_uses_and_fields(catalog_pin):
    result = find_data()
    assert result == find_data()  # deterministic, including ordering
    entries = {entry["assessment_id"]: entry for entry in result["datasets"]}
    assert set(entries) == {"UA-0001", "UA-0002", "UA-0003"}
    assert entries["UA-0001"]["methods"] == ["cohort_selection", "genomic_association", "survival_cox"]
    endpoint = entries["UA-0001"]["endpoints"]["PFS"]
    assert endpoint["time"] == "PFS_MONTHS" and endpoint["event"] == "PFS_STATUS"
    assert endpoint["definition"] == "Synthetic PFS definition" and endpoint["time_origin"] == "diagnosis"
    assert entries["UA-0002"]["endpoints"]["BCR"]["derivation"].startswith("Earliest dated YES")
    assert entries["UA-0002"]["linkage"]["allowed_with"] == ["UA-0001"]
    assert entries["UA-0003"]["methods"] == ["genomic_association"]
    assert not entries["UA-0003"]["endpoints"]  # inherited BCR does not grant survival use
    for entry in entries.values():
        kinds = {source["kind"] for source in entry["exposure_sources"]}
        assert {"mutation", "cna", "alteration"} <= kinds
        assert set(entry["example_parameters"]) == set(entry["methods"])
    fields = {s.get("field"): s for s in entries["UA-0001"]["exposure_sources"]}
    assert fields["AGE"]["display_name"] == "Diagnosis Age"
    assert "TUMOR_PURITY" not in fields
    assert any(s.get("field") == "SURGICAL_MARGIN" and s["source_field"] == "residual_tumor"
               for s in entries["UA-0002"]["exposure_sources"])
    assert any(s.get("field") == "race" for s in entries["UA-0003"]["exposure_sources"])
    gaps = {gap["data_type"]: gap for gap in result["not_available"]}
    assert {"fusion", "expression", "composite_recurrence"} <= set(gaps)
    assert all(gap["agent_executable"] is False for gap in gaps.values())


@pytest.mark.parametrize("filters,expected", [
    ({"endpoint": "BCR"}, {"UA-0002"}),
    ({"field": "race"}, {"UA-0003"}),
    ({"field": "SURGICAL_MARGIN"}, {"UA-0002"}),
    ({"field": "Diagnosis Age"}, {"UA-0001", "UA-0002"}),
    ({"gene": "SPOP", "method": "genomic_association"}, {"UA-0001", "UA-0003"}),
])
def test_catalog_filters(catalog_pin, filters, expected):
    result = find_data(**filters)
    assert {entry["assessment_id"] for entry in result["datasets"]} == expected


def test_catalog_examples_preserve_requested_endpoint_and_gene(catalog_pin):
    entry, = find_data(endpoint="BCR", gene="TP53", method="survival_cox")["datasets"]
    example = entry["example_parameters"]["survival_cox"]
    assert example["endpoint"] == "BCR"
    assert example["exposure"] == "TP53_MUTATED"
    assert example["exposure_source"] == {"kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}
    entry, = find_data(endpoint="PFS", field="Diagnosis Age")["datasets"]
    assert entry["example_parameters"]["survival_cox"]["exposure"] == "AGE"


@pytest.mark.parametrize("filters", [{"endpoint": "composite recurrence"}, {"field": "fusion"},
                                     {"gene": "TMPRSS2::ERG"}, {"method": "differential_expression"}])
def test_filter_miss_lists_what_exists(catalog_pin, filters):
    result = find_data(**filters)
    assert result["status"] == "NO_MATCH" and not result["datasets"]
    assert {entry["assessment_id"] for entry in result["alternatives"]} == {"UA-0001", "UA-0002", "UA-0003"}
    assert "No admitted dataset matches" in result["message"]


def test_catalog_reads_accessions_and_phrases_and_compacts_host_replies(catalog_pin):
    from pca_research_agent.analysis import public_admission as public

    full = {e["assessment_id"]: e for e in find_data()["datasets"]}
    tcga = full["UA-0001"]["dataset_id"].split(":", 1)[1]
    by_accession = find_data(endpoint=f"{tcga} survival", compact=True)
    assert by_accession["interpreted_filters"]["dataset"] == tcga
    assert {e["assessment_id"] for e in by_accession["datasets"]} == {"UA-0001"}
    assert "exposure_sources" in by_accession["datasets"][0]  # narrowed: full detail
    assert find_data(endpoint="time to biochemical recurrence")["interpreted_filters"]["endpoint"] == "BCR"
    assert {e["assessment_id"] for e in find_data(endpoint="biochemical recurrence")["datasets"]} == {"UA-0002"}
    assert find_data(method="Cox proportional hazards")["interpreted_filters"]["method"] == "survival_cox"
    index = find_data(compact=True)
    assert index["status"] == "MATCHES_FOUND" and len(index["datasets"]) == 3
    assert all("exposure_sources" not in e and "endpoints" in e for e in index["datasets"])
    miss = find_data(method="drug_response", compact=True)
    assert miss["status"] == "NO_MATCH" and all("exposure_sources" not in e for e in miss["alternatives"])
    assert "not the set of suitable data" in miss["message"]
    # Codex review 2026-11-02: constraints beside an accession still filter; whole-word methods only.
    assert find_data(method=f"{tcga} differential_expression")["status"] == "NO_MATCH"
    assert find_data(field=f"{tcga} methylation")["status"] == "NO_MATCH"
    assert find_data(endpoint=f"{tcga} composite recurrence")["status"] == "NO_MATCH"
    assert find_data(method="Wilcoxon")["status"] == "NO_MATCH"
    assert find_data(gene=tcga.upper())["interpreted_filters"]["dataset"] == tcga.upper()
    assert find_data(endpoint="biochemical recurrence or death")["status"] == "NO_MATCH"
    assert find_data(endpoint="time to biochemical recurrence (BCR)")["interpreted_filters"]["endpoint"] == "BCR"
    same = find_data(dataset=f"cbioportal:{tcga}", field=f"{tcga} Diagnosis Age")
    assert same["interpreted_filters"]["conflicting_datasets"] == [] and same["status"] == "MATCHES_FOUND"
    card = find_data(dataset="cohort_cohort004", compact=True)
    assert card["status"] == "NO_MATCH" and "skill card name" in card["message"] and "GSE70768" in card["message"]
    clash = find_data(dataset=tcga, endpoint="GSE70768")
    assert clash["status"] == "NO_MATCH" and len(clash["interpreted_filters"]["conflicting_datasets"]) == 2
    assert public.DATASET_ID  # fixture still admits the TCGA release named above


@pytest.mark.parametrize("tamper", ["pin", "evidence", "unlisted"])
def test_catalog_never_lists_untrusted_pin(catalog_pin, tamper):
    config = json.loads(catalog_pin["config"].read_text())
    pin = config["assessments"][1]
    if tamper == "pin":
        Path(pin["path"]).write_text(Path(pin["path"]).read_text() + " ")
    elif tamper == "evidence":
        path = Path(pin["source_metadata_dir"]) / "clinical_attributes.json"
        path.write_text(path.read_text() + " ")
    else:
        del config["assessments"][1]
        catalog_pin["config"].write_text(json.dumps(config))
    entries = find_data()["datasets"]
    assert "UA-0001" not in {entry["assessment_id"] for entry in entries}
    assert not any(s.get("via_linkage") or s["kind"] in {"mutation", "cna", "alteration"}
                   for entry in entries for s in entry["exposure_sources"])


def test_unknown_origin_not_invented(pinned):
    pinned["repin"]()
    entry, = find_data()["datasets"]
    assert entry["endpoints"]["PFS"]["time_origin"].startswith("UNDOCUMENTED_IN_PINNED_EVIDENCE")
    assert entry["endpoints"]["PFS"]["definition"].startswith("UNDOCUMENTED_IN_PINNED_EVIDENCE")


def _runner(request_path, output_dir):
    """Fake estimates are fixture constants; counts are taken from synthetic inputs."""
    request = json.loads(request_path.read_text())
    p, method = request["parameters"], request["method"]
    with Path(request["inputs"]["table"]).open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    output_dir.mkdir()
    for name in RECIPES[method]["outputs"]:
        (output_dir / name).write_text("synthetic fixture\n")
    result = {"status": "SCIENTIFIC_REVIEW_REQUIRED", "method": method, "parameters": p,
              "n_patients": len(rows), "warnings": ["Synthetic fake-runner result"]}
    if method == "survival_cox":
        result["n_events"] = sum(int(row[p["event"]]) for row in rows)
        result.update(constant_hr_review_required=False, low_information_review_required=True)
        result["exposure_coding"] = {p["exposure"]: {"kind": "continuous"}}
        (output_dir / "cox.tsv").write_text(
            "term\texp(coef)\tci_low\tci_high\tPr(>|z|)\n" + p["exposure"] + "\t1.5\t1.1\t2.1\t0.02\n")
        (output_dir / "ph_diagnostics.tsv").write_text("term\tchisq\tdf\tp\nGLOBAL\t0.1\t1\t0.7\n")
    else:
        result["comparison"] = "WHITE versus BLACK, synthetic fixture"
        table = "group\tn\tcarriers\tproportion\tci_low\tci_high\n"
        for group in p["groups"]:
            members = [r for r in rows if r[p["group_column"]] == group]
            carriers = sum(int(r[p["gene"]]) for r in members)
            table += f"{group}\t{len(members)}\t{carriers}\t{carriers / len(members)}\t0\t1\n"
        (output_dir / "contingency.tsv").write_text(table)
        (output_dir / "association.tsv").write_text("odds_ratio\tci_low\tci_high\tp_value\n1.5\t0.2\t4\t0.7\n")
    (output_dir / "result.json").write_text(json.dumps(result))
    (output_dir / "sessionInfo.txt").write_text("Synthetic R fixture; no actual inference.")
    return subprocess.CompletedProcess([], 0, "", "")


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    monkeypatch.setattr(recipe_figures, "run_figure_script", _fake_figures)
    return CodexHostBridge(e2n_runs_root=tmp_path / "runs")


def _assert_success(result, bridge, endpoint=None):
    assert result["stage"] == "complete", result
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED"
    assert result["claim_level"] == "ASSOCIATION_ONLY"
    assert AUTOMATED_REVIEW in result["warnings"]
    assert result["key_results"] and result["n"]["n_patients"]["value"] > 0
    flow = result["cohort_flow"]
    assert flow["source_n"]["value"] - sum(r["n"] for r in flow["excluded"]) == flow["analyzed_n"]
    assert result["data_source"]["evidence_sha256"]
    assert Path(result["report_file"]).is_file()
    assert result["report_path"] == f"runs/{result['task_id']}/REPORT.html"
    assert "Synthetic" in Path(result["report_file"]).read_text()
    task = bridge._e2n_runs_root() / result["task_id"]
    all_json = [p.read_text() for p in task.rglob("*.json")]
    assert any("AUTOMATED_CHECKS_ONLY" in text for text in all_json)
    assert any(APPROVAL["researcher_id"] in text and APPROVAL["statement"] in text for text in all_json)
    assert any('"input_name":"TCGA-PRAD' in text.replace(': ', ':') for text in all_json)
    if endpoint:
        assert any('"clinical_endpoint"' in text and f'"{endpoint}"' in text for text in all_json)


def test_run_cbio_survival_native_path(pinned, fake_http, bridge):
    pinned["repin"]()
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "PFS")
    assert result["n"]["n_patients"]["value"] == 3 and result["n"]["n_events"]["value"] == 1
    assert result["key_results"][0]["hr"] == 1.5
    assert result["key_results"][0]["ci_low"] == 1.1
    assert result["key_results"][0]["p_value"] == 0.02
    assert fake_http[0]
    second = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS, APPROVAL, bridge=bridge)
    _assert_success(second, bridge, "PFS")
    assert second["task_id"] != result["task_id"]


def test_run_bcr_with_linked_exposure(gdc_pin, gdc_http, bridge):
    result = run_analysis(BCR_QUESTION, public.GDC_DATASET_ID, "survival_cox", biotab.MUTATION, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "BCR")
    assert result["data"]["assessment_ids"] == ["UA-0002", "UA-0001"]
    assert result["data"]["linkage"]["linked_n"] == 3
    assert result["n"]["n_patients"]["value"] == 3 and result["n"]["n_events"]["value"] == 2


def test_run_gene_by_race(race_pin, gdc_http, bridge):
    p = {**biotab.RACE, "groups": ["WHITE", "BLACK"]}
    result = run_analysis(RACE_QUESTION, public.GDC_DATASET_ID, "genomic_association", p, APPROVAL, bridge=bridge)
    _assert_success(result, bridge)
    assert result["data"]["assessment_ids"] == ["UA-0003", "UA-0001"]
    assert result["n"]["n_patients"]["value"] == 3
    assert [(r["group"], r["n"]["value"], r["carriers"]) for r in result["per_group_counts"]] == [
        ("WHITE", 2, 1), ("BLACK", 1, 0)]
    assert result["key_results"][-1]["odds_ratio"] == 1.5


def test_wrong_dataset_endpoint_hint(catalog_pin, gdc_http, bridge):
    result = run_analysis(BCR_QUESTION, public.DATASET_ID, "survival_cox", biotab.BCR, APPROVAL, bridge=bridge)
    assert result["stage"] == "validation" and result["error"] == "ENDPOINT_CONTROLS_NOT_VERIFIED"
    assert public.GDC_DATASET_ID in result["hint"]
    assert gdc_http == []
    assert not bridge._e2n_runs_root().exists()


@pytest.mark.parametrize("approval", [None, {}, {"researcher_id": "", "statement": "approved"},
    {"researcher_id": "researcher", "statement": "  "}, {"researcher_id": None, "statement": "approved"}])
def test_missing_approval_before_any_io(monkeypatch, approval):
    network = Mock(side_effect=AssertionError("network must not run"))
    catalog = Mock(side_effect=AssertionError("approval must precede discovery"))
    monkeypatch.setattr("httpx.Client", network)
    monkeypatch.setattr("pca_research_agent.analysis.lean_run.find_data", catalog)
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS, approval)
    assert result["stage"] == "approval" and result["error"].startswith("RESEARCHER_APPROVAL_REQUIRED")
    network.assert_not_called()
    catalog.assert_not_called()


@pytest.mark.parametrize("fault", ["subject", "parameters", "endpoint_columns", "groups"])
def test_deterministic_refusals_before_network(catalog_pin, gdc_http, bridge, fault):
    question, dataset, method, p = QUESTION, public.DATASET_ID, "survival_cox", dict(cbio.PFS)
    if fault == "subject":
        question = "Analyze age and PFS."
    elif fault == "parameters":
        p["competing_events"] = True
    elif fault == "endpoint_columns":
        p["time"] = "OS_MONTHS"
    else:
        dataset, method, p = public.GDC_DATASET_ID, "genomic_association", biotab.RACE
    result = run_analysis(question, dataset, method, p, APPROVAL, bridge=bridge)
    assert result["status"] == "REFUSED" and result["hint"], result
    assert gdc_http == []


def test_fetch_failure_reports_stage_and_keeps_native_artifacts(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    monkeypatch.setattr(bridge, "fetch_public_recipe_inputs", Mock(side_effect=ValueError("SYNTHETIC_FETCH_FAILURE")))
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS, APPROVAL, bridge=bridge)
    assert result["stage"] == "fetch" and result["error"] == "SYNTHETIC_FETCH_FAILURE", result
    assert result["hint"] and (bridge._e2n_runs_root() / result["task_id"]).is_dir()
    assert fake_http[0] == []


def test_run_untrusted_pin_refuses_before_network(pinned, fake_http, bridge):
    pinned["path"].write_text(pinned["path"].read_text() + " ")
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS, APPROVAL, bridge=bridge)
    assert result["error"] == "DATASET_ADMISSION_BLOCKED"
    assert result["stage"] == "validation" and result["hint"]
    assert not fake_http[0]
    assert not bridge._e2n_runs_root().exists()


@pytest.fixture(autouse=True)
def discovery_offline(tmp_path, monkeypatch):
    """Discovery never leaks real HTTP/cache state into the lean interface tests."""
    import httpx

    from pca_research_agent.analysis.data_completeness import COUNTS_URL

    monkeypatch.setenv("PCA_RUNS_ROOT", str(tmp_path / "runs"))
    original = httpx.Client.post

    def post(self, url, **kwargs):
        if url == COUNTS_URL:
            return httpx.Response(503, request=httpx.Request("POST", url))
        return original(self, url, **kwargs)

    monkeypatch.setattr(httpx.Client, "post", post)


def _aggregate_http(monkeypatch, categories):
    import httpx

    from pca_research_agent.analysis.data_completeness import COUNTS_URL

    calls = []

    def post(self, url, **kwargs):
        assert url == COUNTS_URL
        body = kwargs["json"]
        assert body["studyViewFilter"] == {"studyIds": [public.STUDY_ID]}
        assert set(body) == {"attributes", "studyViewFilter"}
        attribute = body["attributes"][0]["attributeId"]
        calls.append(attribute)
        return httpx.Response(200, request=httpx.Request("POST", url), json=[{
            "attributeId": attribute, "counts": categories.get(attribute, [{"value": "NA", "count": 3}])}])

    monkeypatch.setattr(httpx.Client, "post", post)
    return calls


def _entries_by_id(**kwargs):
    return {e["assessment_id"]: e for e in find_data(**kwargs)["datasets"]}


def _field(entry, name):
    return next(f for f in entry["exposure_sources"] if f.get("field") == name)


def _saved_biotab(root, fixture, assessment_id, stamp="2026-10-15T12:00:00+00:00", tag="first"):
    method = "genomic_association" if assessment_id == "UA-0003" else "survival_cox"
    trusted = public.trusted_assessment(public.GDC_DATASET_ID, method)
    directory = root / tag / "public_fetch" / "fetch1"
    directory.mkdir(parents=True)
    roles = ["patient"] if assessment_id == "UA-0003" else ["patient", "follow_up"]
    for role in roles:
        (directory / (role + ".txt")).write_bytes(fixture["files"][role])
    manifest = {"assessment_id": assessment_id, "evidence_sha256": list(trusted.evidence_sha256),
        "retrieved_at_utc": stamp, "files": {role: {**trusted.assessment["files"][role],
            "md5_verified": True} for role in roles}}
    path = directory / "fetch_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def test_completeness_aggregate_cache_and_endpoint_counts(catalog_pin, tmp_path, monkeypatch):
    calls = _aggregate_http(monkeypatch, {
        "AGE": [{"value": "65", "count": 2}, {"value": "NA", "count": 1}],
        "PFS_MONTHS": [{"value": "12", "count": 3}],
        "PFS_STATUS": [{"value": "1:PROGRESSION", "count": 1}, {"value": "0:CENSORED", "count": 1},
                       {"value": "[Not Available]", "count": 1}]})
    entries = _entries_by_id()
    age = _field(entries["UA-0001"], "AGE")["completeness"]
    assert age["non_missing"] == 2 and age["total"] == 8 and age["unit"] == "patient"
    assert age["retrieved_at"] and age["source"]["attribute"] == "AGE"
    endpoint = entries["UA-0001"]["endpoints"]["PFS"]["completeness"]
    assert endpoint["non_missing"] == {"time": 3, "status": 2}
    assert endpoint["event_count"] == 1
    assert len(calls) == len(set(calls))
    before = list(calls)
    assert entries == _entries_by_id()
    assert calls == before
    cache = list((tmp_path / "runs" / "data_completeness").glob("*.json"))
    assert len(cache) == len(calls)
    assert all("patientId" not in p.read_text() for p in cache)


def test_biotab_completeness_unknown_latest_verified_manifest(catalog_pin, tmp_path):
    root = tmp_path / "runs"
    entries = _entries_by_id()
    assert _field(entries["UA-0003"], "race")["completeness"] == "unknown (computed at first fetch)"
    assert entries["UA-0002"]["endpoints"]["BCR"]["completeness"] == "unknown (computed at first fetch)"
    _saved_biotab(root, catalog_pin, "UA-0003")
    latest = _saved_biotab(root, catalog_pin, "UA-0003", "2026-10-15T13:00:00+00:00", "latest")
    _saved_biotab(root, catalog_pin, "UA-0002", tag="bcr")
    entries = _entries_by_id()
    race = _field(entries["UA-0003"], "race")["completeness"]
    assert race["source"]["manifest"] == str(latest)
    _, rows = biotab.gdc.parse_biotab(catalog_pin["files"]["patient"])
    assert race["total"] == len(rows)
    assert race["non_missing"] == sum(bool(row["race"]) for row in rows)
    margin = _field(entries["UA-0002"], "SURGICAL_MARGIN")["completeness"]
    assert margin["non_missing"] == sum(bool(row["residual_tumor"]) for row in rows)
    endpoint = entries["UA-0002"]["endpoints"]["BCR"]["completeness"]
    _, _, counts = biotab.gdc.derive(rows, biotab.gdc.parse_biotab(catalog_pin["files"]["follow_up"])[1])
    assert endpoint["non_missing"] == {"time": counts["endpoint_eligible"], "status": counts["endpoint_eligible"]}
    assert endpoint["event_count"] == counts["event"]
    (latest.parent / "patient.txt").write_bytes(b"tampered")
    assert _field(_entries_by_id()["UA-0003"], "race")["completeness"]["retrieved_at"] == "2026-10-15T12:00:00+00:00"


def test_race_preference_uses_completeness(catalog_pin, tmp_path, monkeypatch):
    # Add RACE to the synthetic, hash-pinned cBioPortal attribute evidence.
    config = json.loads(catalog_pin["config"].read_text())
    pin = config["assessments"][1]
    path = Path(pin["path"])
    doc = json.loads(path.read_text())
    attrs_path = Path(pin["source_metadata_dir"]) / "clinical_attributes.json"
    attrs = json.loads(attrs_path.read_text())
    attrs.append({"clinicalAttributeId": "RACE", "patientAttribute": True})
    attrs_path.write_text(json.dumps(attrs))
    doc["source_files_sha256"]["clinical_attributes.json"] = hashlib.sha256(attrs_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(doc))
    pin["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    catalog_pin["config"].write_text(json.dumps(config))
    _aggregate_http(monkeypatch, {"RACE": [{"value": "WHITE", "count": 1}, {"value": "NA", "count": 2}]})
    _saved_biotab(tmp_path / "runs", catalog_pin, "UA-0003")
    entries = _entries_by_id(field="race")
    note = _field(entries["UA-0001"], "RACE")["prefer"]
    assert "Prefer gdc_biotab:TCGA-PRAD (UA-0003) race" in note
    assert "UA-0001 RACE: 1/8 patients" in note
    assert note == _field(entries["UA-0003"], "race")["prefer"]


def test_completeness_network_failure_keeps_catalog(catalog_pin, monkeypatch):
    import httpx

    def fail(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx.Client, "post", fail)
    entries = _entries_by_id()
    assert set(entries) == {"UA-0001", "UA-0002", "UA-0003"}
    assert _field(entries["UA-0001"], "AGE")["completeness"] == "unavailable"
    assert entries["UA-0001"]["endpoints"]["PFS"]["completeness"] == "unavailable"
    assert all("prefer" not in f for e in entries.values() for f in e["exposure_sources"])


def test_biotab_shared_source_manifest_and_unverified_rejection(catalog_pin, tmp_path):
    path = _saved_biotab(tmp_path / "runs", catalog_pin, "UA-0002")
    # The same pinned patient file can supply race even before a UA-0003 analysis.
    race = _field(_entries_by_id()["UA-0003"], "race")["completeness"]
    assert race["source"]["manifest"] == str(path)
    manifest = json.loads(path.read_text())
    manifest["files"]["patient"]["md5_verified"] = False
    path.write_text(json.dumps(manifest))
    assert _field(_entries_by_id()["UA-0003"], "race")["completeness"] == "unknown (computed at first fetch)"


@pytest.mark.parametrize("counts", [[{"value": "WHITE", "count": -1}],
                                    [{"value": "WHITE", "count": 999}],
                                    [{"value": "WHITE", "count": "2"}]])
def test_invalid_aggregate_counts_are_unavailable(catalog_pin, monkeypatch, counts):
    _aggregate_http(monkeypatch, {"AGE": counts})
    assert _field(_entries_by_id()["UA-0001"], "AGE")["completeness"] == "unavailable"


def _two_cna_parameters():
    return {"mode": "gene_pair", "feature_a": "BRCA2_DELETED", "feature_b": "RB1_DELETED",
            "feature_a_source": {"kind": "cna", "gene": "BRCA2", "cna_states": ["-1", "-2"]},
            "feature_b_source": {"kind": "cna", "gene": "RB1", "cna_states": ["-1", "-2"]}}


def test_two_gene_cna_carrier_parameter_grammar():
    from pca_research_agent.analysis.recipes import prepare_recipe

    parameters = _two_cna_parameters()
    assert prepare_recipe("genomic_association", parameters)["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
    for patch in ({"feature_a": "patient_id"}, {"feature_b": "unsafe label"},
                  {"feature_a_source": {"kind": "cna", "gene": "BRCA2"}},
                  {"feature_a_source": {"kind": "cna", "gene": "BRCA2", "cna_states": ["-3"]}}):
        assert prepare_recipe("genomic_association", {**parameters, **patch})["status"] == "INVALID_PARAMETERS"
    del parameters["feature_b_source"]
    assert prepare_recipe("genomic_association", parameters)["status"] == "INVALID_PARAMETERS"


def test_two_gene_cna_summary_full_counts_and_denominator():
    from pca_research_agent.analysis.result_summary import _summarize
    from tests.unit.test_recipe_result_summary import TABLES, _payload

    parameters = _two_cna_parameters()
    result = {**_payload("genomic_association"), "parameters": parameters}
    summary = _summarize("genomic_association", {
        "result.json": json.dumps(result).encode(),
        "contingency.tsv": TABLES["contingency.tsv"].encode(),
        "association.tsv": TABLES["association.tsv"].encode(),
    }, {})
    counts = summary["key_results"][:4]
    assert [(r["feature_a"], r["feature_b"], r["n"]["value"]) for r in counts] == [
        ("1", "1", 2), ("1", "0", 3), ("0", "1", 4), ("0", "0", 5)]
    assert summary["n"]["n_patients"]["value"] == 14
    assert all(r["n"]["denominator"] == 14 for r in counts)
    assert summary["patient_denominator"] == "patients with calls for both features"
    assert summary["feature_sources"]["feature_a"] == parameters["feature_a_source"]


@pytest.fixture
def release_pins(catalog_pin, tmp_path):
    """UA-0004 shape; every value and patient here is synthetic."""
    import copy

    config = json.loads(catalog_pin["config"].read_text())
    pan_pin = next(p for p in config["assessments"] if any(
        a["assessment_id"] == "UA-0001" for a in json.loads(Path(p["path"]).read_text())["positive_assessments"]))
    pan = json.loads(Path(pan_pin["path"]).read_text())
    pan_a = pan["positive_assessments"][0]
    pan_a["cohort_and_endpoint"]["endpoints"]["DFS"] = ["DFS_MONTHS", "DFS_STATUS"]
    pan_a["cohort_and_endpoint"]["endpoint_definitions"] = {"DFS_MONTHS": "Disease free (months) since initial treatment."}
    Path(pan_pin["path"]).write_text(json.dumps(pan))
    pan_pin["sha256"] = hashlib.sha256(Path(pan_pin["path"]).read_bytes()).hexdigest()
    legacy = copy.deepcopy(pan)
    a = legacy["positive_assessments"][0]
    a.update(assessment_id="UA-0004", study_id="prad_tcga",
             study_name="Prostate Adenocarcinoma (TCGA, Firehose Legacy)",
             source_release="Synthetic GDAC Firehose 2016-01-28",
             molecular_profiles={"cna": "prad_tcga_gistic", "mutation": "prad_tcga_mutations"},
             sample_lists={"prad_tcga_cna": 492, "prad_tcga_sequenced": 499})
    a.pop("linkage", None)
    a["cohort_and_endpoint"].update(
        endpoints={"DFS": ["DFS_MONTHS", "DFS_STATUS"], "OS": ["OS_MONTHS", "OS_STATUS"]},
        endpoint_definitions={"DFS_MONTHS": "Disease free (months) since initial diagnosis.",
                              "OS_MONTHS": "Overall survival (months) since initial diagnosis."})
    metadata = tmp_path / "legacy_metadata"
    metadata.mkdir()
    samples = [{"sampleId": "legacy" + str(i), "patientId": "lp" + str(i),
                "studyId": "prad_tcga", "sampleType": "Primary Solid Tumor"} for i in range(5)]
    samples.append({"sampleId": "TCGA-V1-A9O5-06", "patientId": "lp5",
                    "studyId": "prad_tcga", "sampleType": "Metastatic"})
    for name in pan["source_files_sha256"]:
        (metadata / name).write_bytes((Path(pan_pin["source_metadata_dir"]) / name).read_bytes())
    path = tmp_path / "legacy_assessment.json"
    pin = {"path": str(path), "source_metadata_dir": str(metadata)}
    config["assessments"].append(pin)

    def repin():
        (metadata / "samples.json").write_text(json.dumps(samples))
        legacy["source_files_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in metadata.iterdir()}
        path.write_text(json.dumps(legacy))
        pin["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        catalog_pin["config"].write_text(json.dumps(config))
    repin()
    return {"assessment": a, "document": legacy, "samples": samples, "repin": repin,
            "pin": pin, "config": config, "config_path": catalog_pin["config"]}


@pytest.fixture
def release_http(release_pins, monkeypatch):
    import httpx

    calls, faults = [], {}
    original = httpx.Client
    monkeypatch.setattr(original, "post", lambda self, url, **kwargs: self.request("POST", url, **kwargs))
    def handler(request):
        calls.append(request)
        path = request.url.path
        a = release_pins["assessment"]
        if path.endswith("/clinical-data-counts/fetch"):
            body = json.loads(request.content)
            study = body["studyViewFilter"]["studyIds"][0]
            attribute = body["attributes"][0]["attributeId"]
            total = 6 if study == "prad_tcga" else 8
            n = 5 if study == "prad_tcga" else 2
            counts = [{"value": "1:EVENT" if attribute.endswith("STATUS") else "12", "count": n},
                      {"value": "NA", "count": total - n}]
            return httpx.Response(200, json=[{"attributeId": attribute, "counts": counts}])
        if path.endswith("/clinical-data/fetch"):
            assert "/studies/prad_tcga/" in path
            body = json.loads(request.content)
            assert "lp5" not in body["ids"]
            rows = [{"studyId": "prad_tcga", "patientId": patient, "clinicalAttributeId": attr,
                     "value": ("1:EVENT" if patient == "lp0" else "0:CENSORED") if attr.endswith("STATUS")
                     else "60" if attr == "AGE" else "12"}
                    for patient in body["ids"] for attr in body["attributeIds"]]
            return httpx.Response(200, json=rows)
        if path.endswith("/samples"):
            assert "/studies/prad_tcga/" in path
            return httpx.Response(200, json=release_pins["samples"])
        if path.endswith("/molecular-profiles"):
            return httpx.Response(200, json=[{"studyId": "prad_tcga", "molecularProfileId": profile,
                "molecularAlterationType": "COPY_NUMBER_ALTERATION" if kind == "cna" else "MUTATION_EXTENDED",
                "datatype": "DISCRETE"} for kind, profile in a["molecular_profiles"].items()])
        if path.endswith("/sample-ids"):
            assert path.split("/")[-2] in a["sample_lists"].values() or path.split("/")[-2] in a["sample_lists"]
            return httpx.Response(200, json=[s["sampleId"] for s in release_pins["samples"]])
        if "/genes/" in path:
            gene = path.split("/")[-1]
            return httpx.Response(200, json={"hugoGeneSymbol": gene, "entrezGeneId": {"BRCA2": 675, "RB1": 5925}[gene]})
        if path.endswith("/molecular-data"):
            gene = int(request.url.params["entrezGeneId"])
            values = [-1, -2, 0, 0, 0, -2] if gene == 675 else [-2, 0, -1, 0, 0, -2]
            rows = [{"sampleId": s["sampleId"], "patientId": s["patientId"],
                     "molecularProfileId": a["molecular_profiles"]["cna"], "entrezGeneId": gene, "value": value}
                    for s, value in zip(release_pins["samples"], values, strict=True)]
            if faults.get("omit_cna"):
                rows.pop(0)
            return httpx.Response(200, json=rows)
        if path.endswith("/mutations"):
            return httpx.Response(200, json=[])
        if path.endswith("/gene-panel-data/fetch"):
            return httpx.Response(200, json=[{"sampleId": s["sampleId"], "profiled": True, "genePanelId": None}
                                             for s in release_pins["samples"]])  # whole exome
        raise AssertionError(str(request.url))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs))
    return calls, faults


def test_legacy_admission_catalog_and_dfs_compare(release_pins, release_http, tmp_path):
    assert public.trusted_assessment("cbioportal:prad_tcga", "survival_cox").assessment["assessment_id"] == "UA-0004"
    entries = {e["assessment_id"]: e for e in find_data(runs_root=tmp_path / "counts")["datasets"]}
    assert {"UA-0001", "UA-0002", "UA-0003", "UA-0004"} == entries.keys()
    legacy = entries["UA-0004"]
    assert legacy["study_name"] == release_pins["assessment"]["study_name"]
    assert legacy["source_release"] == release_pins["assessment"]["source_release"]
    assert legacy["release_aliases"] == ["TCGA Provisional", "Firehose Legacy", "GDAC Firehose 2016-01-28"]
    assert entries["UA-0001"]["release_aliases"] == ["PanCancer Atlas", "TCGA-CDR"]
    assert "PFS" not in legacy["endpoints"]
    dfs = legacy["endpoints"]["DFS"]
    assert "initial diagnosis" in dfs["time_origin"]
    assert dfs["completeness"]["non_missing"] == {"time": 5, "status": 5}
    assert _field(legacy, "AGE")["completeness"]["non_missing"] == 5
    note = dfs["prefer"]
    assert "5/6" in note and "2/8" in note
    assert "initial treatment" in note and "initial diagnosis" in note
    assert "same patients" in note and "must not be pooled" in note
    assert note == entries["UA-0001"]["endpoints"]["DFS"]["prefer"]


@pytest.mark.parametrize("fault", ["pin", "evidence", "duplicate", "method"])
def test_legacy_untrusted_or_ambiguous_not_listed(release_pins, release_http, tmp_path, fault):
    if fault == "pin":
        release_pins["pin"]["sha256"] = "0" * 64
    elif fault == "evidence":
        (Path(release_pins["pin"]["source_metadata_dir"]) / "samples.json").write_text("[]")
    elif fault == "duplicate":
        release_pins["config"]["assessments"].append(dict(release_pins["pin"]))
    else:
        release_pins["assessment"]["intended_uses"] = []
        release_pins["repin"]()
    release_pins["config_path"].write_text(json.dumps(release_pins["config"]))
    assert not any(e["dataset_id"] == "cbioportal:prad_tcga" for e in find_data(runs_root=tmp_path)["datasets"])
    with pytest.raises(ValueError, match="TRUSTED_PUBLIC_ASSESSMENT_REQUIRED"):
        public.trusted_assessment("cbioportal:prad_tcga", "survival_cox")


def test_legacy_pfs_and_cross_release_refusals(release_pins, release_http):
    result = run_analysis("TCGA-PRAD provisional PFS", "cbioportal:prad_tcga", "survival_cox", cbio.PFS, APPROVAL)
    assert result["error"] == "ENDPOINT_CONTROLS_NOT_VERIFIED"
    assert public.DATASET_ID in result["hint"]
    for dataset, params, question in [
        (public.GDC_DATASET_ID, {**biotab.MUTATION, "linked_dataset_id": "cbioportal:prad_tcga"}, BCR_QUESTION),
        ("cbioportal:prad_tcga", {**cbio.PFS, "dataset_ids": ["cbioportal:prad_tcga", public.DATASET_ID]}, QUESTION),
        (["cbioportal:prad_tcga", public.DATASET_ID], cbio.PFS, QUESTION),
        (public.GDC_DATASET_ID, biotab.MUTATION, "Link gdc_biotab:TCGA-PRAD to cbioportal:prad_tcga"),
    ]:
        result = run_analysis(question, dataset, "survival_cox", params, APPROVAL)
        assert "PUBLIC_USE_NOT_COVERED" in result["error"], result
        assert public.DATASET_ID in result["error"] + result["hint"]
    assert all(r.url.path.endswith("/clinical-data-counts/fetch") for r in release_http[0])


def test_legacy_two_cna_fetch_primary_counts(release_pins, release_http):
    from pca_research_agent.analysis.public_fetch import _fetch_tables

    trusted = public.trusted_assessment("cbioportal:prad_tcga", "genomic_association")
    tables, manifest = _fetch_tables(trusted, "genomic_association", _two_cna_parameters())
    columns, rows = tables["table"]
    assert columns == ["patient_id", "BRCA2_DELETED", "RB1_DELETED"]
    assert [r["patient_id"] for r in rows] == ["lp0", "lp1", "lp2", "lp3", "lp4"]
    counts = {(a, b): sum(r["BRCA2_DELETED"] == a and r["RB1_DELETED"] == b for r in rows)
              for a in (0, 1) for b in (0, 1)}
    assert counts == {(1, 1): 1, (1, 0): 1, (0, 1): 1, (0, 0): 2}
    assert manifest["both_profiled_n"] == 5
    assert manifest["dropped_counts"]["Non-primary sample excluded"] == 1
    assert manifest["feature_sources"]["feature_a"]["profile_id"] == "prad_tcga_gistic"
    assert manifest["feature_sources"]["feature_b"]["sample_list_id"] == "prad_tcga_cna"
    # The bounded API responses are kept and hashed per call, so the table can be rebuilt offline.
    import hashlib, json as _json
    bundle = manifest["_source_bytes"]["api_responses.json"]
    assert manifest["api_responses"]["sha256"] == hashlib.sha256(bundle).hexdigest()
    payloads = _json.loads(bundle)
    assert len(payloads) == len(manifest["calls"])
    assert all(call["response_sha256"] == hashlib.sha256(_json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
               for call, body in zip(manifest["calls"], payloads))
    # Missing a recorded call is still refused, never silently interpreted as neutral.
    release_http[1]["omit_cna"] = True
    with pytest.raises(ValueError, match="CNA_PROFILED_SAMPLES_MISSING_VALUES"):
        _fetch_tables(trusted, "genomic_association", _two_cna_parameters())


@pytest.mark.parametrize("method", ["cohort_selection", "survival_cox", "genomic_association"])
def test_legacy_primary_filter_and_duplicate_refusal(release_pins, release_http, method):
    from pca_research_agent.analysis.public_fetch import _fetch_tables

    p = ({"unit": "patient_id", "filters": {"sample_type": ["Primary Solid Tumor"]}}
         if method == "cohort_selection" else _two_cna_parameters() if method == "genomic_association"
         else {**cbio.PFS, "endpoint": "DFS", "time": "DFS_MONTHS", "event": "DFS_STATUS"})
    trusted = public.trusted_assessment("cbioportal:prad_tcga", method)
    tables, manifest = _fetch_tables(trusted, method, p)
    assert len(next(iter(tables.values()))[1]) == 5
    assert manifest["dropped_counts"]["Non-primary sample excluded"] == 1
    release_pins["samples"].append({**release_pins["samples"][0], "sampleId": "another-primary"})
    release_pins["repin"]()
    calls_before = len(release_http[0])
    with pytest.raises(ValueError, match="more than one primary sample"):
        _fetch_tables(public.trusted_assessment("cbioportal:prad_tcga", method), method, p)
    assert len(release_http[0]) == calls_before


def test_legacy_assessment_assay_ids_and_ua0001_fallback(release_pins, release_http):
    from pca_research_agent.analysis.public_fetch import _assay_ids, _fetch_tables

    pan = public.trusted_assessment(public.DATASET_ID, "genomic_association")
    assert _assay_ids(pan.assessment, "cna") == (public.STUDY_ID + "_gistic", public.STUDY_ID + "_cna")
    assert _assay_ids(pan.assessment, "mutation") == (public.STUDY_ID + "_mutations", public.STUDY_ID + "_sequenced")
    a = release_pins["assessment"]
    a["molecular_profiles"] = {"cna": "custom_discrete", "mutation": "custom_mutations"}
    a["sample_lists"] = {"cna": "custom_cna_samples", "mutation": "custom_sequenced_samples"}
    release_pins["repin"]()
    trusted = public.trusted_assessment("cbioportal:prad_tcga", "genomic_association")
    _, manifest = _fetch_tables(trusted, "genomic_association", _two_cna_parameters())
    assert manifest["feature_sources"]["feature_a"]["profile_id"] == "custom_discrete"
    assert manifest["feature_sources"]["feature_a"]["sample_list_id"] == "custom_cna_samples"
    _, manifest = _fetch_tables(trusted, "genomic_association", {"feature_a": "BRCA2", "feature_b": "RB1"})
    urls = [str(r.url) for r in release_http[0]]
    assert any("custom_mutations/mutations" in u for u in urls)
    assert any("custom_sequenced_samples/sample-ids" in u for u in urls)
    assert manifest["row_counts"]["table"] == 5


def test_legacy_lean_end_to_end(release_pins, release_http, bridge):
    params = {**cbio.PFS, "endpoint": "DFS", "time": "DFS_MONTHS", "event": "DFS_STATUS",
              "time_origin": "initial diagnosis"}
    result = run_analysis("In TCGA-PRAD provisional, is age associated with DFS?",
                          "cbioportal:prad_tcga", "survival_cox", params, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "DFS")
    assert result["n"]["n_patients"]["value"] == 5
    assert result["data_source"]["assessment_id"] == "UA-0004"
    assert result["cohort_flow"]["pinned_selection_samples_excluded"] == 1
    assert {"reason": "Non-primary sample excluded", "n": 1} in result["cohort_flow"]["excluded"]
    report = Path(result["report_file"]).read_text()
    assert "Non-primary sample excluded" in report
    # Patient-unit flow: the sample count is shown once more, labelled as samples; never as a bare duplicate.
    assert report.count("Non-primary sample excluded (samples)") == 1
    assert "grants no new execution authority" in report
    assert result.get("sensitivity_note") is None or "No built-in sensitivity" in result["sensitivity_note"]


def test_legacy_two_cna_lean_end_to_end(release_pins, release_http, bridge, monkeypatch):
    def pair_runner(request_path, output_dir):
        request = json.loads(request_path.read_text())
        p = request["parameters"]
        with Path(request["inputs"]["table"]).open() as stream:
            rows = list(csv.DictReader(stream, delimiter="\t"))
        output_dir.mkdir()
        (output_dir / "contingency.tsv").write_text("feature_a\tfeature_b\tn\n" + "".join(
            f"{a}\t{b}\t{sum(r[p['feature_a']] == a and r[p['feature_b']] == b for r in rows)}\n"
            for a, b in [("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")]))
        (output_dir / "association.tsv").write_text("odds_ratio\tci_low\tci_high\tp_value\n2\t0.1\t20\t0.5\n")
        (output_dir / "result.json").write_text(json.dumps({"status": "SCIENTIFIC_REVIEW_REQUIRED",
            "method": request["method"], "parameters": p, "n_patients": len(rows),
            "warnings": ["Synthetic fake estimates; counts computed from input"]}))
        (output_dir / "sessionInfo.txt").write_text("Synthetic R fixture")
        return subprocess.CompletedProcess([], 0, "", "")
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", pair_runner)
    result = run_analysis("In TCGA-PRAD provisional, compare BRCA2 and RB1 deletions per patient.",
        "cbioportal:prad_tcga", "genomic_association", _two_cna_parameters(), APPROVAL, bridge=bridge)
    _assert_success(result, bridge)
    cells = result["key_results"][:4]
    assert [(r["feature_a"], r["feature_b"], r["n"]["value"]) for r in cells] == [
        ("1", "1", 1), ("1", "0", 1), ("0", "1", 1), ("0", "0", 2)]
    assert all(r["n"]["denominator"] == 5 for r in cells)
    assert result["n"]["n_patients"]["value"] == 5


def test_gene_frequency_schema():
    from jsonschema import Draft202012Validator

    from pca_research_agent.analysis.recipes import parameter_schema, prepare_recipe

    validator = Draft202012Validator(parameter_schema("genomic_association"))
    for kind in ("mutation", "cna", "alteration"):
        p = {"mode": "gene_frequency", "gene": "PPP2R2A", "kind": kind}
        if kind != "mutation":
            p["cna_states"] = [-1]
        assert validator.is_valid(p)
        assert prepare_recipe("genomic_association", p)["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
        for key, value in (("groups", ["A"]), ("group_column", "RACE"), ("group_map", {"A": ["a"]}),
                           ("feature_a", "AR"), ("feature_b", "RB1")):
            assert not validator.is_valid({**p, key: value})
            assert prepare_recipe("genomic_association", {**p, key: value})["status"] == "INVALID_PARAMETERS"
    for kind in ("cna", "alteration"):
        p = {"mode": "gene_frequency", "gene": "PPP2R2A", "kind": kind}
        assert not validator.is_valid(p)
        assert prepare_recipe("genomic_association", p)["status"] == "INVALID_PARAMETERS"


def _frequency_runner(request_path, output_dir):
    request = json.loads(request_path.read_text())
    p = request["parameters"]
    with Path(request["inputs"]["table"]).open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    output_dir.mkdir()
    column = p["gene"] if p["kind"] == "mutation" else p["gene"] + "_ALTERED"
    n, carriers = len(rows), sum(int(r[column]) for r in rows)
    frequency = {"n": n, "carriers": carriers, "proportion": carriers/n,
                 "ci_low": 0.01, "ci_high": 0.99, "ci_method": "Wilson", "confidence_level": "95%",
                 "p_value": None, "p_value_reason": "Not applicable: no comparator or prespecified null hypothesis."}
    table = "category\tlabel\tn\n"
    if p["kind"] != "mutation":
        table += "".join(f"cna_state\t{s}\t{sum(r[p['gene'] + '_CNA'] == str(s) for r in rows)}\n"
                         for s in range(-2, 3))
    if p["kind"] != "cna":
        classes = [set(filter(None, r[p["gene"] + "_CLASSES"].split(";"))) for r in rows]
        table += "".join(f"mutation_class\t{c}\t{sum(c in cs for cs in classes)}\n"
                         for c in sorted(set().union(*classes)))
    (output_dir / "contingency.tsv").write_text(table)
    (output_dir / "association.tsv").write_text("odds_ratio\tci_low\tci_high\tp_value\tn\n")
    (output_dir / "result.json").write_text(json.dumps({"method": "genomic_association",
        "status": "SCIENTIFIC_REVIEW_REQUIRED", "parameters": p, "n_patients": n,
        "frequency": frequency, "warnings": ["Synthetic fake-runner result"]}))
    (output_dir / "sessionInfo.txt").write_text("Synthetic frequency runner")
    return subprocess.CompletedProcess([], 0, "", "")


@pytest.mark.parametrize("kind,n", [("cna", 3), ("mutation", 3), ("alteration", 2)])
def test_gene_frequency_lean_run(pinned, fake_http, bridge, monkeypatch, kind, n):
    pinned["repin"]()
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _frequency_runner)
    # Explicit scope isolates frequency mechanics from the "alteration" co-primary rule.
    p = {"mode": "gene_frequency", "gene": "TP53", "kind": kind, "definition_scope": "as_specified"}
    if kind != "mutation":
        p["cna_states"] = [-2]
    result = run_analysis("What proportion of TCGA-PRAD primary-tumor patients have TP53 alteration?",
                          public.DATASET_ID, "genomic_association", p, APPROVAL, bridge=bridge)
    _assert_success(result, bridge)
    row, = result["key_results"]
    assert row["n"]["value"] == n
    assert row["ci_method"] == "Wilson" and row["p_value"] is None
    assert "no comparator" in row["p_value_reason"]
    assert result["cohort_flow"]["excluded"] == [{"reason": "not_assayed", "n": 4-n}]
    assert len(result["per_state_counts"]) == (0 if kind == "mutation" else 5)
    html = Path(result["report_file"]).read_text()
    assert "Wilson" in html and "no comparator" in html
    assert "Primary-tumor patients" in html


def test_gene_frequency_catalog_both_cbio_releases(release_pins):
    entries = find_data(method="genomic_association")["datasets"]
    entries = [e for e in entries if e["dataset_id"].startswith("cbioportal:")]
    assert len(entries) == 2
    for entry in entries:
        assert entry["example_parameters"]["genomic_association"] == {
            "mode": "gene_frequency", "gene": "PPP2R2A", "kind": "cna", "cna_states": [-1]}


@pytest.mark.parametrize("notes", ["", "Optional context", "界" * 1000])
def test_approval_notes_accepted_and_recorded(pinned, fake_http, bridge, notes):
    pinned["repin"]()
    approval = {**APPROVAL, "notes": notes}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS, approval, bridge=bridge)
    _assert_success(result, bridge, "PFS")
    path = bridge._e2n_runs_root() / result["task_id"] / "researcher_approval.json"
    assert json.loads(path.read_text()) == approval


@pytest.mark.parametrize("field,value", [
    ("researcher_id", ""), ("researcher_id", "  "), ("researcher_id", None),
    ("statement", ""), ("statement", "  "), ("statement", None),
    ("notes", "x" * 1001), ("notes", None), ("notes", 42),
    ("unexpected_context", "extra"),
])
def test_invalid_approval_names_field_before_io(monkeypatch, field, value):
    catalog = Mock(side_effect=AssertionError("approval must precede discovery"))
    network = Mock(side_effect=AssertionError("network must not run"))
    monkeypatch.setattr("pca_research_agent.analysis.lean_run.find_data", catalog)
    monkeypatch.setattr("httpx.Client", network)
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS,
                          {**APPROVAL, field: value})
    assert result["status"] == "REFUSED" and result["stage"] == "approval"
    assert field in result["error"]
    catalog.assert_not_called()
    network.assert_not_called()


@pytest.mark.parametrize("field", ["researcher_id", "statement"])
def test_missing_approval_names_field(field):
    approval = {key: value for key, value in APPROVAL.items() if key != field}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", cbio.PFS, approval)
    assert result["stage"] == "approval" and field in result["error"]


@pytest.mark.parametrize("source", [None, "patient_table_only"])
def test_default_bcr_sensitivity_same_task(gdc_pin, gdc_http, bridge, monkeypatch, source):
    # Isolate BCR-source sensitivity from carrier-count widening on the small fixture.
    monkeypatch.setitem(RECIPES["survival_cox"], "minimum_group_size", 1)
    calls = []
    def runner(request_path, output_dir):
        calls.append((request_path, json.loads(request_path.read_text())["parameters"]))
        return _runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = dict(biotab.MUTATION)
    if source:
        parameters["bcr_event_source"] = source
    result = run_analysis(BCR_QUESTION, public.GDC_DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "BCR")
    assert len(calls) == 2
    assert [p.get("bcr_event_source", "patient_and_follow_up") for _, p in calls] == (
        ["patient_table_only", "patient_and_follow_up"] if source else ["patient_and_follow_up", "patient_table_only"])
    assert all(path.is_relative_to(bridge._e2n_runs_root() / result["task_id"]) for path, _ in calls)
    row, = result["sensitivity"]
    assert {"definition", "estimate", "ci", "p", "n", "events"} <= row.keys()
    assert row["estimate"] == 1.5 and row["p"] == 0.02
    assert row["ci"] == [1.1, 2.1]
    assert result["data"]["bcr_event_source"] == (source or "patient_and_follow_up")
    html = Path(result["report_file"]).read_text()
    assert "<h2>Sensitivity analyses</h2>" in html and "conclusion does not change" in html


@pytest.mark.parametrize("states,expected", [(["-1", "-2"], ["-2"]), (["1", "2"], ["2"])])
def test_default_cna_sensitivity_same_recipe(pinned, fake_http, bridge, monkeypatch, states, expected):
    pinned["repin"]()
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        completed = _runner(request_path, output_dir)
        if len(calls) == 2:
            (output_dir / "cox.tsv").write_text(
                "term\texp(coef)\tci_low\tci_high\tPr(>|z|)\nTP53_ALTERED\t0.8\t0.2\t2.0\t0.4\n")
        return completed
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = {**cbio.PFS, "exposure": "TP53_ALTERED", "exposure_source": {
        "kind": "alteration", "gene": "TP53", "variant_classes": "non_silent", "cna_states": states}}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "PFS")
    assert len(calls) == 2
    assert calls[0]["exposure_source"]["cna_states"] == list(map(str, states))
    assert calls[1]["exposure_source"]["cna_states"] == expected
    assert result["key_results"][0]["hr"] == 1.5
    assert result["sensitivity"][0]["estimate"] == 0.8
    assert "conclusion changes" in Path(result["report_file"]).read_text()
    assert "not significant at 0.05 with negative direction" in Path(result["report_file"]).read_text()


def test_disable_sensitivity_records_choice(gdc_pin, gdc_http, bridge, monkeypatch):
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        return _runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = {**biotab.MUTATION, "sensitivity": False}
    result = run_analysis(BCR_QUESTION, public.GDC_DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "BCR")
    assert len(calls) == 1 and result["sensitivity"] == []
    assert result["sensitivity_enabled"] is False
    assert parameters["sensitivity"] is False  # Never mutate caller parameters.
    assert "parameters.sensitivity = false" in Path(result["report_file"]).read_text()


def test_bcr_and_cna_sensitivity_vary_one_definition_at_a_time():
    from pca_research_agent.analysis.lean_run import _sensitivity_definitions
    parameters = {**biotab.BCR, "exposure": "TP53_ALTERED", "exposure_source": {
        "kind": "alteration", "gene": "TP53", "variant_classes": "non_silent", "cna_states": ["-1", "-2"]}}
    variants = _sensitivity_definitions("survival_cox", parameters)
    assert len(variants) == 2
    assert variants[0][1]["bcr_event_source"] == "patient_table_only"
    assert variants[0][1]["exposure_source"] == parameters["exposure_source"]
    assert variants[1][1].get("bcr_event_source", "patient_and_follow_up") == "patient_and_follow_up"
    assert variants[1][1]["exposure_source"]["cna_states"] == ["-2"]


def test_simultaneous_bcr_cna_sensitivity_runs_three_native_definitions(gdc_pin, gdc_http, bridge, monkeypatch):
    calls = []
    def runner(request_path, output_dir):
        parameters = json.loads(request_path.read_text())["parameters"]
        calls.append(parameters)
        completed = _runner(request_path, output_dir)
        path = output_dir / "result.json"
        result = json.loads(path.read_text())
        result["exposure_coding"] = {parameters["exposure"]: {"kind": "binary", "level": "1", "reference": "0"}}
        path.write_text(json.dumps(result))
        return completed
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = {**biotab.BCR, "exposure": "TP53_ALTERED", "exposure_source": {
        "kind": "alteration", "gene": "TP53", "variant_classes": "non_silent", "cna_states": ["-1", "-2"]}}
    result = run_analysis(BCR_QUESTION, public.GDC_DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "BCR")
    assert len(calls) == 3 and len(result["sensitivity"]) == 2
    assert [p.get("bcr_event_source", "patient_and_follow_up") for p in calls] == [
        "patient_and_follow_up", "patient_table_only", "patient_and_follow_up"]
    assert [p["exposure_source"]["cna_states"] for p in calls] == [["-1", "-2"], ["-1", "-2"], ["-2"]]
    assert result["data"]["bcr_event_source"] == "patient_and_follow_up"
    assert result["key_results"][0]["hr"] == 1.5


def test_t17_nonblocking_catalog(pinned):
    pinned["repin"]()
    result = find_data(field="methylation")
    assert "not that the question cannot be answered" in result["message"]
    gaps = {item["data_type"]: item for item in result["not_available"]}
    assert gaps["germline"]["host_compute_allowed"] is False
    for kind in ("expression", "methylation", "structural_variants", "fusion"):
        assert gaps[kind]["host_compute_allowed"] is True
        assert gaps[kind]["public_sources"]
    assert all(set(item) == {"data_type", "agent_executable", "public_sources", "host_compute_allowed", "note"}
               and item["agent_executable"] is False for item in gaps.values())
    endpoint = result["alternatives"][0]["endpoints"]["PFS"]
    assert endpoint["definition"].startswith("UNDOCUMENTED_IN_PINNED_EVIDENCE")
    assert endpoint["time_origin"].startswith("UNDOCUMENTED_IN_PINNED_EVIDENCE")


def test_t17_source_endpoint_labels(pinned):
    attrs = [{"clinicalAttributeId": name + suffix, "displayName": name + " source " + suffix,
              "description": "Disease free (months) since initial treatment." if name == "DFS" else "Source wording",
              "patientAttribute": True} for name in ("PFS", "DFS", "OS") for suffix in ("_MONTHS", "_STATUS")]
    raw = json.dumps(attrs).encode()
    (pinned["metadata"] / "clinical_attributes.json").write_bytes(raw)
    pinned["document"]["source_files_sha256"]["clinical_attributes.json"] = hashlib.sha256(raw).hexdigest()
    pinned["document"]["positive_assessments"][0]["cohort_and_endpoint"]["endpoints"] = {
        name: [name + "_MONTHS", name + "_STATUS"] for name in ("PFS", "DFS", "OS")}
    pinned["repin"]()
    entry, = find_data()["datasets"]
    for name in ("PFS", "DFS", "OS"):
        assert len(entry["endpoints"][name]["source_attributes"]) == 2
        assert all(a["display_name"].startswith(name + " source") for a in entry["endpoints"][name]["source_attributes"])
    assert "since initial treatment" in entry["endpoints"]["DFS"]["source_attributes"][0]["description"]


@pytest.mark.parametrize("kind,enabled", [("cna", True), ("mutation", True), ("cna", False)])
def test_t17_zero_carrier_widening(pinned, fake_http, bridge, monkeypatch, kind, enabled):
    pinned["repin"]()
    _, faults = fake_http
    faults["mutations"] = []
    faults["cna_records"] = [{"sampleId": f"s{i}", "patientId": f"p{i}", "value": value,
        "entrezGeneId": 7157, "molecularProfileId": public.STUDY_ID + "_gistic"}
        for i, value in [(0, 0), (1, -2 if kind == "mutation" else 1), (3, 0)]]
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        return _runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = {**cbio.PFS, "exposure": "TP53_CNA" if kind == "cna" else "TP53_MUTATED",
                  "exposure_source": {"kind": kind, "gene": "TP53"}, "sensitivity": enabled}
    if kind == "cna":
        parameters["exposure_groups"] = {"kind": "map", "reference": "other",
            "groups": {"amplified": ["2"], "other": ["-2", "-1", "0", "1"]}}
    else:
        parameters["exposure_source"]["variant_classes"] = "non_silent"
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert result["primary_result"]["status"] == "TOO_FEW_CARRIERS"
    assert result["key_results"] == []
    assert len(calls) == int(enabled)
    if enabled:
        assert "too few carriers: 0" in result["widened"]["reason"]
        assert result["widened"]["result"]["key_results"]
        if kind == "cna":
            assert calls[0]["exposure_groups"]["groups"]["amplified"] == ["1", "2"]
            assert "1" not in calls[0]["exposure_groups"]["groups"]["other"]
        else:
            assert calls[0]["exposure_source"]["kind"] == "alteration"
            assert calls[0]["exposure_source"]["cna_states"] == ["-2", "2"]
    else:
        assert result["widened"] == []
    assert ("Definition widened because the primary definition had too few carriers" in Path(result["report_file"]).read_text()) is enabled


def test_t17_frequency_exempt_and_minimum_size(monkeypatch):
    from pca_research_agent.analysis.lean_run import _carrier_checks

    p = {"mode": "gene_frequency", "gene": "TP53", "kind": "cna", "cna_states": ["2"]}
    assert _carrier_checks("genomic_association", p, [{"TP53_ALTERED": "0"}]) == []
    p.update(mode="gene_by_group", group_column="race")
    monkeypatch.setitem(RECIPES["genomic_association"], "minimum_group_size", 3)
    checks = _carrier_checks("genomic_association", p, [{"TP53_ALTERED": "1"}, {"TP53_ALTERED": "0"}])
    check, variant = checks[0]
    assert check["carriers"] == 1 and check["minimum_group_size"] == 3
    assert variant["cna_states"] == ["1", "2"]


@pytest.mark.parametrize("kind", ["cna", "alteration"])
@pytest.mark.parametrize("states,expected", [(["-1", "-2"], ["-2"]), (["1", "2"], ["2"])])
def test_t17_map_narrowing(kind, states, expected):
    from pca_research_agent.analysis.lean_run import _sensitivity_definitions

    p = {**cbio.PFS, "exposure_source": {"kind": kind, "gene": "TP53"},
         "exposure_groups": {"kind": "map", "reference": "other", "groups": {
             "carrier": states, "other": [v for v in ("-2", "-1", "0", "1", "2") if v not in states]}}}
    variants = _sensitivity_definitions("survival_cox", p)
    assert any(v["exposure_groups"]["groups"]["carrier"] == expected for _, v in variants)
    assert p["exposure_groups"]["groups"]["carrier"] == states


def test_t17_map_narrowing_executes(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        return _runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = {**cbio.PFS, "exposure": "TP53_CNA", "exposure_source": {"kind": "cna", "gene": "TP53"},
                  "exposure_groups": {"kind": "map", "reference": "other",
                      "groups": {"deleted": ["-1", "-2"], "other": ["0", "1", "2"]}}}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert len(calls) == 2
    assert calls[1]["exposure_groups"]["groups"]["deleted"] == ["-2"]
    assert len(result["sensitivity"]) == 1
    assert "Sensitivity analyses" in Path(result["report_file"]).read_text()


@pytest.mark.parametrize("states,wider", [(["2"], ["1", "2"]), (["-2"], ["-1", "-2"])])
def test_t17_pair_feature_widening(states, wider):
    from pca_research_agent.analysis.lean_run import _carrier_checks

    p = _two_cna_parameters()
    p["feature_a_source"]["cna_states"] = states
    checks = _carrier_checks("genomic_association", p, [{p["feature_a"]: "0", p["feature_b"]: "1"}])
    change, variant = checks[0]
    assert change["carriers"] == 0
    assert variant["feature_a_source"]["cna_states"] == wider
    assert variant["feature_b_source"] == p["feature_b_source"]


def test_t17_wider_definition_also_empty(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    fake_http[1]["mutations"] = []
    fake_http[1]["cna_records"] = [{"sampleId": f"s{i}", "patientId": f"p{i}", "value": 0,
        "entrezGeneId": 7157, "molecularProfileId": public.STUDY_ID + "_gistic"} for i in (0, 1, 3)]
    runner = Mock(side_effect=AssertionError("An empty carrier definition must not fit a model"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    p = {**cbio.PFS, "exposure": "TP53_MUTATED", "exposure_source": {
        "kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", p, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert result["widened"]["result"]["status"] == "TOO_FEW_CARRIERS"
    runner.assert_not_called()


def test_t17_zero_frequency_runs_without_widening(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    fake_http[1]["mutations"] = []
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        return _frequency_runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    p = {"mode": "gene_frequency", "kind": "mutation", "gene": "TP53"}
    result = run_analysis("TP53 mutation frequency in TCGA-PRAD", public.DATASET_ID,
                          "genomic_association", p, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert len(calls) == 1 and result["widened"] == []
    assert result["key_results"][0]["carriers"] == 0


def test_t17_small_nonzero_primary_preserved(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    monkeypatch.setitem(RECIPES["survival_cox"], "minimum_group_size", 2)
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        return _runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    p = {**cbio.PFS, "exposure": "TP53_MUTATED", "exposure_source": {
        "kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", p, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert len(calls) == 2
    assert calls[0]["exposure_source"]["kind"] == "mutation"
    assert result["key_results"][0]["hr"] == 1.5
    assert result["widened"]["carriers"] == 1
    assert "too few carriers: 1 &lt; minimum group size 2" in Path(result["report_file"]).read_text()


@pytest.mark.parametrize("states", [["-1", "-2"], ["-2"]])
def test_unqualified_deletion_frequency(pinned, fake_http, bridge, monkeypatch, states):
    pinned["repin"]()
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _frequency_runner)
    parameters = {"mode": "gene_frequency", "kind": "cna", "gene": "TP53",
                  "cna_states": states, "definition_scope": "unqualified", "sensitivity": False}
    result = run_analysis("TP53 deletion frequency in TCGA-PRAD", public.DATASET_ID,
                          "genomic_association", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert result["coprimary"] is True
    broad, strict = result["key_results"]
    assert broad["definition"] == {"cna_states": ["-1", "-2"]}
    assert strict["definition"] == {"cna_states": ["-2"]}
    assert all(r["coprimary"] and r["task_id"] == result["task_id"] for r in (broad, strict))
    assert broad["key_results"][0]["carriers"] >= strict["key_results"][0]["carriers"]
    assert result["agreement"].startswith(("Both definitions agree:", "Definitions disagree:"))
    assert result["sensitivity"] == []
    assert parameters["cna_states"] == states
    html = Path(result["report_file"]).read_text()
    assert html.index("<h2>Co-primary definitions</h2>") < html.index("<h2>Sensitivity analyses</h2>")
    assert html.count("<h2>Definition:") == 2


@pytest.mark.parametrize("scope", [None, "as_specified"])
def test_definition_scope_as_specified_unchanged(pinned, fake_http, bridge, monkeypatch, scope):
    pinned["repin"]()
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _frequency_runner)
    parameters = {"mode": "gene_frequency", "kind": "cna", "gene": "TP53", "cna_states": ["-1", "-2"]}
    if scope:
        parameters["definition_scope"] = scope
    result = run_analysis("TP53 deletion frequency in TCGA-PRAD", public.DATASET_ID,
                          "genomic_association", parameters, APPROVAL, bridge=bridge)
    _assert_success(result, bridge)
    assert "coprimary" not in result
    assert "carriers" in result["key_results"][0]
    assert len(result["sensitivity"]) == 1
    assert "Co-primary definitions" not in Path(result["report_file"]).read_text()


def test_unqualified_bcr_amplification(gdc_pin, gdc_http, bridge, monkeypatch):
    monkeypatch.setitem(RECIPES["survival_cox"], "minimum_group_size", 1)
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        return _runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = {**biotab.MUTATION, "definition_scope": "unqualified", "exposure": "TP53_ALTERED",
                  "exposure_source": {"kind": "alteration", "gene": "TP53",
                                      "variant_classes": "non_silent", "cna_states": ["2"]}}
    result = run_analysis(BCR_QUESTION, public.GDC_DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert result["coprimary"] and len(result["key_results"]) == 2
    assert len(calls) == 4
    assert [(p["exposure_source"]["cna_states"], p.get("bcr_event_source", "patient_and_follow_up")) for p in calls] == [
        (["1", "2"], "patient_and_follow_up"), (["1", "2"], "patient_table_only"),
        (["2"], "patient_and_follow_up"), (["2"], "patient_table_only")]
    assert len(result["sensitivity"]) == 2
    assert all(r["definition"] == {"bcr_event_source": "patient_table_only"} for r in result["sensitivity"])
    assert result["agreement"] == "Both definitions agree: significant at 0.05, positive direction."
    html = Path(result["report_file"]).read_text()
    assert html.index("Co-primary definitions") < html.index("Sensitivity analyses")


def test_unqualified_map_groups(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    monkeypatch.setitem(RECIPES["survival_cox"], "minimum_group_size", 1)
    parameters = {**cbio.PFS, "definition_scope": "unqualified", "exposure": "TP53_CNA",
                  "exposure_source": {"kind": "cna", "gene": "TP53"},
                  "exposure_groups": {"kind": "map", "reference": "other",
                      "groups": {"deleted": ["-1", "-2"], "other": ["0", "1", "2"]}}}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    broad, strict = result["key_results"]
    assert broad["definition"]["exposure_groups"]["groups"]["deleted"] == ["-1", "-2"]
    assert strict["definition"]["exposure_groups"]["groups"] == {
        "deleted": ["-2"], "other": ["0", "1", "2", "-1"]}
    assert result["sensitivity"] == []


def test_unqualified_gene_pair_variants():
    from pca_research_agent.analysis.lean_run import _coprimary_definitions

    parameters = _two_cna_parameters()
    parameters["feature_b_source"]["cna_states"] = ["2"]
    broad, strict = [p for _, p in _coprimary_definitions(parameters)]
    assert broad["feature_a_source"]["cna_states"] == ["-1", "-2"]
    assert broad["feature_b_source"]["cna_states"] == ["1", "2"]
    assert strict["feature_a_source"]["cna_states"] == ["-2"]
    assert strict["feature_b_source"]["cna_states"] == ["2"]


def test_invalid_definition_scope_refused_before_fetch(pinned, fake_http, bridge):
    pinned["repin"]()
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox",
                          {**cbio.PFS, "definition_scope": "automatic"}, APPROVAL, bridge=bridge)
    assert result["error"] == "INVALID_DEFINITION_SCOPE"
    assert result["stage"] == "validation"
    assert not fake_http[0]


def test_unqualified_zero_carrier_preserves_widening(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    _, faults = fake_http
    faults["cna_records"] = [{"sampleId": f"s{i}", "patientId": f"p{i}", "value": value,
        "entrezGeneId": 7157, "molecularProfileId": public.STUDY_ID + "_gistic"}
        for i, value in [(0, 0), (1, 1), (3, 0)]]
    parameters = {**cbio.PFS, "definition_scope": "unqualified", "exposure": "TP53_CNA",
                  "exposure_source": {"kind": "cna", "gene": "TP53"},
                  "exposure_groups": {"kind": "map", "reference": "other", "groups": {
                      "amplified": ["2"], "other": ["-2", "-1", "0", "1"]}}}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    broad, strict = result["key_results"]
    assert broad["key_results"]
    assert strict["status"] == "TOO_FEW_CARRIERS"
    assert strict["widened"][0]["result"]["key_results"]
    assert "unavailable" in result["agreement"]
    html = Path(result["report_file"]).read_text()
    assert "Co-primary definitions" in html and "too few carriers: 0" in html
    assert "Sensitivity analyses" in html


def test_unqualified_survival_disagreement(pinned, fake_http, bridge, monkeypatch):
    pinned["repin"]()
    monkeypatch.setitem(RECIPES["survival_cox"], "minimum_group_size", 1)
    def runner(request_path, output_dir):
        p = json.loads(request_path.read_text())["parameters"]
        completed = _runner(request_path, output_dir)
        if p["exposure_source"]["cna_states"] == ["-2"]:
            (output_dir / "cox.tsv").write_text(
                "term\texp(coef)\tci_low\tci_high\tPr(>|z|)\nTP53_ALTERED\t0.8\t0.2\t2.0\t0.4\n")
        return completed
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    parameters = {**cbio.PFS, "definition_scope": "unqualified", "exposure": "TP53_ALTERED",
                  "exposure_source": {"kind": "alteration", "gene": "TP53",
                                      "variant_classes": "non_silent", "cna_states": ["-1", "-2"]}}
    result = run_analysis(QUESTION, public.DATASET_ID, "survival_cox", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert result["agreement"].startswith("Definitions disagree:")
    assert "significant at 0.05, positive direction" in result["agreement"]
    assert "not significant at 0.05, negative direction" in result["agreement"]
    assert result["agreement"].endswith("the question's wording does not decide between them.")


@pytest.mark.parametrize("question,scope,expected", [
    ("How common are TP53 alterations in TCGA-PRAD?", None, True),
    ("TP53 mutation frequency in TCGA-PRAD", "unqualified", True),
    ("How common are TP53 alterations in TCGA-PRAD?", "as_specified", False),
    ("TP53 mutation frequency in TCGA-PRAD", None, False),
])
def test_unqualified_alteration_pairs_mutation_with_alteration(pinned, fake_http, bridge, monkeypatch,
                                                              question, scope, expected):
    # v7: hosts asked about "alterations" analysed mutations only.
    pinned["repin"]()
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _frequency_runner)
    parameters = {"mode": "gene_frequency", "kind": "mutation", "gene": "TP53", "sensitivity": False}
    if scope:
        parameters["definition_scope"] = scope
    result = run_analysis(question, public.DATASET_ID, "genomic_association", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    if not expected:
        assert "coprimary" not in result
        return
    assert result["coprimary"] is True
    mutation, alteration = result["key_results"]
    assert mutation["definition"] == {"definition": "mutation only (non_silent)"}
    assert alteration["definition"] == {"definition": "mutation OR CNA {-2,+2}"}
    assert result["agreement"].startswith(("Both definitions agree:", "Definitions disagree:"))
    assert parameters["kind"] == "mutation"


def test_alteration_coprimary_survival_exposure_validates():
    from pca_research_agent.analysis.lean_run import _alteration_coprimary, _validate
    parameters = {**cbio.PFS, "exposure": "TP53_MUTATED", "exposure_source": {
        "kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}}
    parameters, _ = _validate(public.DATASET_ID, "survival_cox", parameters)
    pairs = _alteration_coprimary(parameters, "Are TP53 alterations prognostic?", "as_specified", False)
    (label_m, mutation), (_label_a, alteration) = pairs
    assert mutation == parameters
    assert label_m == {"definition": "mutation only (non_silent)"}
    assert alteration["exposure"] == "TP53_ALTERED"
    assert alteration["exposure_source"] == {**parameters["exposure_source"], "kind": "alteration",
                                             "cna_states": ["-2", "2"]}
    _validate(public.DATASET_ID, "survival_cox", alteration)  # must not raise


@pytest.mark.parametrize("question", ["Does TP53 mutation alter survival?",
                                      "Is TP53 mutation associated with altered expression?"])
def test_alteration_regex_ignores_verb_and_adjective(question):
    from pca_research_agent.analysis.lean_run import _alteration_coprimary
    parameters = {"mode": "gene_frequency", "kind": "mutation", "gene": "TP53"}
    assert _alteration_coprimary(parameters, question, "as_specified", False) == []


def test_alteration_label_reports_actual_classes():
    from pca_research_agent.analysis.lean_run import _alteration_coprimary
    parameters = {"mode": "gene_frequency", "kind": "mutation", "gene": "TP53",
                  "variant_classes": ["Missense_Mutation"]}
    (label, _), _ = _alteration_coprimary(parameters, "TP53 alterations?", "as_specified", False)
    assert label == {"definition": "mutation only (Missense_Mutation)"}


def test_mixed_pair_keeps_cna_and_alteration_definitions():
    from pca_research_agent.analysis.lean_run import _alteration_coprimary, _coprimary_definitions
    parameters = {"mode": "gene_pair", "feature_a": "TP53_ALT", "feature_b": "PTEN_DEL",
                  "feature_a_source": {"kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"},
                  "feature_b_source": {"kind": "cna", "gene": "PTEN", "cna_states": ["-1", "-2"]}}
    cna = _coprimary_definitions(parameters)
    assert len(cna) == 2
    combined = _alteration_coprimary(parameters, "Do TP53 alterations and PTEN deletion co-occur?",
                                     "unqualified", True, cna)
    assert len(combined) == 4
    kinds = {variant["feature_a_source"]["kind"] for _, variant in combined}
    assert kinds == {"mutation", "alteration"}
    states = {tuple(variant["feature_b_source"]["cna_states"]) for _, variant in combined}
    assert len(states) == 2


FIREHOSE = {"endpoints": {"DFS": ["DFS_MONTHS", "DFS_STATUS"], "OS": ["OS_MONTHS", "OS_STATUS"]},
            "endpoint_definitions": {"DFS_MONTHS": "Disease free (months) since initial diagnosis.",
                                     "OS_MONTHS": "Overall survival (months) since initial diagnosis."}}
PANCAN = {"endpoints": {"PFS": ["PFS_MONTHS", "PFS_STATUS"], "OS": ["OS_MONTHS", "OS_STATUS"],
                        "DFS": ["DFS_MONTHS", "DFS_STATUS"]}}


@pytest.mark.parametrize("question", ["Do STK3 alterations tell us anything about prognosis?",
                                      "Is CDKN2AIPNL copy-number change associated with outcome?",
                                      "Are TRIM28 alterations associated with survival?"])
def test_unspecified_endpoint_runs_each_admitted_endpoint(question):
    # v8: hosts given "prognosis"/"outcome"/"survival" chose one endpoint; the paper used another.
    from pca_research_agent.analysis.data_catalog import UNDOCUMENTED
    from pca_research_agent.analysis.lean_run import _endpoint_coprimary
    parameters = {**cbio.PFS}
    pairs = _endpoint_coprimary("survival_cox", parameters, {"cohort_and_endpoint": PANCAN},
                                question, "as_specified", False)
    assert [label for label, _ in pairs] == [{"endpoint": "PFS"}, {"endpoint": "OS"}, {"endpoint": "DFS"}]
    assert pairs[0][1] == parameters  # the host's endpoint stays the headline, unchanged
    assert pairs[1][1]["time"] == "OS_MONTHS" and pairs[1][1]["event"] == "OS_STATUS"
    assert pairs[1][1]["time_origin"] == UNDOCUMENTED  # no pinned definition for PanCan OS
    legacy = {**cbio.PFS, "endpoint": "DFS", "time": "DFS_MONTHS", "event": "DFS_STATUS"}
    (_, dfs), (label, os_) = _endpoint_coprimary("survival_cox", legacy, {"cohort_and_endpoint": FIREHOSE},
                                                 question, "as_specified", False)
    assert label == {"endpoint": "OS"}
    assert os_["time_origin"] == "initial diagnosis (source attribute OS_MONTHS)"
    assert dfs == legacy


@pytest.mark.parametrize("question, scope, given, expected", [
    ("Is age associated with PFS from diagnosis?", "as_specified", False, 1),
    ("Is age associated with recurrence?", "as_specified", False, 1),
    ("Is age associated with prognosis?", "as_specified", True, 1),   # explicit as_specified wins
    ("Is age associated with PFS?", "unqualified", True, 1),          # a named endpoint always wins
    ("Is age associated with cancer-specific survival?", "as_specified", False, 1),
    ("Is age associated with time to death?", "as_specified", False, 1),
    ("Are metastasis-associated genes prognostic?", "as_specified", False, 3),  # exposure context
    ("Is castration resistance associated with survival?", "as_specified", False, 3),
    ("Is age associated with prognosis?", "unqualified", True, 3),
])
def test_endpoint_coprimary_triggers(question, scope, given, expected):
    from pca_research_agent.analysis.lean_run import _endpoint_coprimary
    pairs = _endpoint_coprimary("survival_cox", {**cbio.PFS}, {"cohort_and_endpoint": PANCAN},
                                question, scope, given)
    assert len(pairs) == (0 if expected == 1 else expected)
    assert _endpoint_coprimary("genomic_association", {"mode": "gene_frequency"},
                               {"cohort_and_endpoint": PANCAN}, "prognosis?", "unqualified", True) == []


def test_endpoint_coprimary_crosses_definition_pairs():
    from pca_research_agent.analysis.lean_run import _alteration_coprimary, _endpoint_coprimary
    parameters = {**cbio.PFS, "exposure": "TP53_MUTATED", "exposure_source": {
        "kind": "mutation", "gene": "TP53", "variant_classes": "non_silent"}}
    question = "Are TP53 alterations prognostic?"
    definitions = _alteration_coprimary(parameters, question, "as_specified", False)
    pairs = _endpoint_coprimary("survival_cox", parameters, {"cohort_and_endpoint": PANCAN},
                                question, "as_specified", False, definitions)
    assert len(pairs) == 6
    assert {(label["definition"], label["endpoint"]) for label, _ in pairs} == {
        (d, e) for d in ("mutation only (non_silent)", "mutation OR CNA {-2,+2}") for e in ("PFS", "OS", "DFS")}
    for label, variant in pairs:
        assert variant["endpoint"] == label["endpoint"]


def test_endpoint_coprimary_variants_validate(release_pins):
    from pca_research_agent.analysis.lean_run import _endpoint_coprimary, _validate
    legacy = {**cbio.PFS, "endpoint": "DFS", "time": "DFS_MONTHS", "event": "DFS_STATUS"}
    parameters, trusted = _validate("cbioportal:prad_tcga", "survival_cox", legacy)
    pairs = _endpoint_coprimary("survival_cox", parameters, trusted.assessment, "prognosis?", "as_specified", False)
    assert [label["endpoint"] for label, _ in pairs] == ["DFS", "OS"]
    for _, variant in pairs:
        _validate("cbioportal:prad_tcga", "survival_cox", variant)  # must not raise


def test_unspecified_endpoint_end_to_end(release_pins, release_http, bridge):
    legacy = {**cbio.PFS, "endpoint": "DFS", "time": "DFS_MONTHS", "event": "DFS_STATUS",
              "time_origin": "initial diagnosis", "sensitivity": False}
    result = run_analysis("In TCGA-PRAD provisional, is age prognostic?", "cbioportal:prad_tcga",
                          "survival_cox", legacy, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert result["coprimary"] is True
    assert [r["definition"] for r in result["key_results"]] == [{"endpoint": "DFS"}, {"endpoint": "OS"}]


@pytest.mark.parametrize("states, widened", [(["-1"], ["-1", "-2"]), (["1"], ["1", "2"]),
                                             (["-2"], ["-1", "-2"]), (["2"], ["1", "2"])])
def test_single_state_widening(states, widened):
    # v8 Q03: cna_states [-1] with an unqualified scope kept {-1} as the "broad" definition.
    from pca_research_agent.analysis.lean_run import _coprimary_definitions
    parameters = {"mode": "gene_frequency", "kind": "cna", "gene": "TP53", "cna_states": states}
    (broad_label, broad), (_, narrow) = _coprimary_definitions(parameters)
    assert broad["cna_states"] == widened
    assert narrow["cna_states"] == [widened[1]]


def test_coprimary_agreement_compares_every_branch(tmp_path):
    # R22-1: with three endpoints, a discordant third branch must not be hidden.
    from pca_research_agent.analysis.recipe_report import render_coprimary_report
    (tmp_path / "t").mkdir()

    def branch(endpoint, hr, p):
        summary = {"status": "SCIENTIFIC_REVIEW_REQUIRED", "method": "survival_cox", "n": {"n_patients": {"value": 10}},
                   "key_results": [{"term": "AGE", "hr": hr, "ci_low": hr / 2, "ci_high": hr * 2, "p_value": p}]}
        return {"definition": {"endpoint": endpoint}, "parameters": {**cbio.PFS, "endpoint": endpoint},
                "result": summary, "primary": {}, "runs": [], "widened": []}
    output = render_coprimary_report(tmp_path, "t", "prognosis?", [
        branch("PFS", 2.0, 0.01), branch("OS", 2.0, 0.01), branch("DFS", 0.8, 0.4)])
    assert output["agreement"].startswith("Co-primary analyses disagree (3 analyses)")
    assert "nominal" in output["multiplicity"] and "not adjusted" in output["multiplicity"]
    assert output["key_results"][1]["endpoint"]["endpoint"] == "OS"
    text = (tmp_path / "t" / "REPORT.html").read_text()
    assert "not adjusted" in text and "time_origin" in text


def test_endpoint_coprimary_keeps_cna_sensitivity(release_pins, release_http, bridge, monkeypatch):
    # R22-1: endpoint-only co-primaries must not drop the {-1,-2} -> {-2} sensitivity.
    calls = []
    def runner(request_path, output_dir):
        calls.append(json.loads(request_path.read_text())["parameters"])
        return _runner(request_path, output_dir)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    monkeypatch.setitem(RECIPES["survival_cox"], "minimum_group_size", 1)
    parameters = {**cbio.PFS, "endpoint": "DFS", "time": "DFS_MONTHS", "event": "DFS_STATUS",
                  "time_origin": "initial diagnosis", "exposure": "BRCA2_ALTERED", "exposure_source": {
                      "kind": "alteration", "gene": "BRCA2", "variant_classes": "non_silent",
                      "cna_states": ["-1", "-2"]}}
    result = run_analysis("In TCGA-PRAD provisional, is BRCA2 alteration prognostic?", "cbioportal:prad_tcga",
                          "survival_cox", parameters, APPROVAL, bridge=bridge)
    assert result["stage"] == "complete", result
    assert [r["definition"] for r in result["key_results"]] == [{"endpoint": "DFS"}, {"endpoint": "OS"}]
    assert sorted((c["endpoint"], tuple(c["exposure_source"]["cna_states"])) for c in calls) == [
        ("DFS", ("-1", "-2")), ("DFS", ("-2",)), ("OS", ("-1", "-2")), ("OS", ("-2",))]
    assert any("not adjusted" in w for w in result["warnings"])


def test_mapped_gain_group_widens_and_pairs():
    from pca_research_agent.analysis.lean_run import _coprimary_definitions
    parameters = {**cbio.PFS, "exposure": "MYC_CNA", "exposure_source": {"kind": "cna", "gene": "MYC"},
                  "exposure_groups": {"kind": "map", "reference": "neutral",
                                      "groups": {"gain": ["1"], "neutral": ["0"]}}}
    (_, broad), (_, narrow) = _coprimary_definitions(parameters)
    assert broad["exposure_groups"]["groups"]["gain"] == ["1", "2"]
    assert narrow["exposure_groups"]["groups"]["gain"] == ["2"]


def test_grounding_accepts_study_id_and_keeps_tcga_name_to_tcga():
    from pca_research_agent.analysis.lean_run import _Refusal, _grounded_intake
    params = {"mode": "gene_frequency", "gene": "TP53", "kind": "mutation"}
    _grounded_intake("TP53 mutation frequency in prad_su2c_2019?", "cbioportal:prad_su2c_2019",
                     "genomic_association", params)
    with pytest.raises(_Refusal) as refusal:
        _grounded_intake("TP53 mutation frequency in TCGA-PRAD?", "cbioportal:prad_mskcc",
                         "genomic_association", params)
    assert "prad_mskcc" in str(refusal.value.hint)  # never redirected to TCGA as the cohort
    _grounded_intake("TP53 mutation frequency in TCGA-PRAD?", "cbioportal:prad_tcga_pan_can_atlas_2018",
                     "genomic_association", params)


def test_question_naming_two_cohorts_is_refused(monkeypatch):
    from pca_research_agent.analysis import public_admission
    from pca_research_agent.analysis.lean_run import _Refusal, _grounded_intake
    monkeypatch.setattr(public_admission, "candidate_datasets",
                        lambda: {"cbioportal:prad_mskcc", "cbioportal:prad_su2c_2019", "gdc_biotab:TCGA-PRAD"})
    params = {"mode": "gene_frequency", "gene": "TP53", "kind": "mutation"}
    with pytest.raises(_Refusal) as refusal:
        _grounded_intake("TP53 frequency in prad_su2c_2019, not prad_mskcc?", "cbioportal:prad_mskcc",
                         "genomic_association", params)
    assert str(refusal.value) == "ONE_COHORT_PER_RUN" and "prad_su2c_2019" in refusal.value.hint
    _grounded_intake("TP53 frequency in prad_mskcc?", "cbioportal:prad_mskcc", "genomic_association", params)


def test_geo_bcr_has_no_biotab_event_source_sensitivity():
    from pca_research_agent.analysis.lean_run import _sensitivity_definitions
    p = {"endpoint": "BCR", "time": "BCR_MONTHS", "event": "BCR_STATUS", "exposure": "AR_EXPR_Z",
         "exposure_source": {"kind": "expression", "gene": "AR"}}
    assert not any("bcr_event_source" in d for d, _ in _sensitivity_definitions("survival_cox", p, "geo:GSE70769"))
    assert any("bcr_event_source" in d for d, _ in _sensitivity_definitions("survival_cox", p, "gdc_biotab:TCGA-PRAD"))


def test_genomic_dispatch_rejects_unknown_exposure_kind():
    from pca_research_agent.analysis.public_fetch import _genomic_rows
    with pytest.raises(ValueError, match="exposure kind expression is not available"):
        _genomic_rows(None, None, [], {}, {"kind": "expression", "gene": "AR"}, {}, assessment={})


def test_enabled_sensitivity_without_definitions_says_so(release_pins, release_http, bridge, monkeypatch):
    # Demonstration review (2026-11-01): sensitivity_enabled=true with no runs needs an explicit reason.
    from pca_research_agent.analysis import lean_run
    monkeypatch.setattr(lean_run, "_sensitivity_definitions", lambda *args: [])
    params = {**cbio.PFS, "endpoint": "DFS", "time": "DFS_MONTHS", "event": "DFS_STATUS",
              "time_origin": "initial diagnosis"}
    result = run_analysis("In TCGA-PRAD provisional, is age associated with DFS?",
                          "cbioportal:prad_tcga", "survival_cox", params, APPROVAL, bridge=bridge)
    _assert_success(result, bridge, "DFS")
    assert result["sensitivity_enabled"] is True and not result["sensitivity"]
    assert result["sensitivity_note"] == lean_run.NO_BUILTIN_SENSITIVITY
    record = json.loads((bridge._e2n_runs_root() / result["task_id"] / "sensitivity.json").read_text())
    assert record["note"] == lean_run.NO_BUILTIN_SENSITIVITY
    assert lean_run.NO_BUILTIN_SENSITIVITY in Path(result["report_file"]).read_text()
