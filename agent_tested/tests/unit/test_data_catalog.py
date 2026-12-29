import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from pca_research_agent.decomposition.data_catalog import find_resources

ROOT = Path(__file__).resolve().parents[2]


def test_modality_and_disease_are_not_inferred_from_paper_title():
    result = find_resources(stage="mcrpc", modality="bulk_rna", today=date(2026, 9, 30))
    assert [c["resource"]["resource_id"] for c in result["candidates"]] == ["cbioportal.prad_su2c_2019"]
    assert "FPKM" in result["candidates"][0]["resource"]["catalog"]["units"]
    spatial = find_resources(modality="spatial")
    assert [c["resource"]["resource_id"] for c in spatial["candidates"]] == ["geo.GSE278936"]
    assert [c["resource"]["resource_id"] for c in find_resources(modality="single_cell")["candidates"]] == ["geo.GSE141445"]
    assert find_resources(model="animal")["status"] == "CATALOG_GAP"


def test_freshness_and_local_reuse_do_not_authorize_execution(tmp_path):
    local_file = tmp_path / "manifest.json"
    local_file.write_text("{}")
    resource_id = "cbioportal.prad_su2c_2019"
    entry = find_resources(stage="mcrpc", modality="bulk_rna")["candidates"][0]
    inventory = {resource_id: {"path": str(local_file), "release": entry["resource"]["catalog"]["release"]}}
    result = find_resources(stage="mcrpc", modality="bulk_rna", local_inventory=inventory,
                            today=date(2027, 9, 30))["candidates"][0]
    assert result["refresh_required"]
    assert result["local_status"] == "LOCAL_CANDIDATE_VERIFY_HASH_AND_FORMAT"
    assert not result["passport_verified"] and not result["execution_authorized"]
    inventory[resource_id]["release"] = "wrong"
    assert find_resources(stage="mcrpc", modality="bulk_rna", local_inventory=inventory)["candidates"][0]["local_status"] == "NO_MATCHING_LOCAL_RELEASE"


def test_metadata_completeness_and_mcp_tool():
    from pca_research_agent.mcp_server import find_data_resources
    result = find_data_resources()
    assert len(result["candidates"]) == 5
    for candidate in result["candidates"]:
        entry = candidate["resource"]
        assert entry["resource_id"] and entry["official_page"] and entry["access"]
        for field in ("release", "checked_on", "units", "endpoints", "license", "limitations",
                      "verification_url", "acquisition_route"):
            assert entry["catalog"][field]
        assert len(candidate["entry_sha256"]) == 64


def test_species_does_not_mean_patient_or_survival_eligibility():
    human = find_resources(species="human")["candidates"]
    assert {c["resource"]["catalog"]["model"] for c in human} == {"patient", "cell_line"}
    model = find_resources(species="human", model="cell_line", modality="bulk_rna")["candidates"]
    assert [c["resource"]["resource_id"] for c in model] == ["geo.GSE202755"]
    assert "TPM" in model[0]["resource"]["catalog"]["units"]
    assert find_resources(model="cell_line", intended_use="survival_analysis")["status"] == "CATALOG_GAP"
    assert find_resources(species="mouse")["status"] == "CATALOG_GAP"
    assert find_resources(modality="proteomics_unregistered")["status"] == "CATALOG_GAP"


def test_source_snapshots_are_real_matching_hashed_metadata():
    base = ROOT / "docs/validation/catalog_sources"
    manifest = json.loads((base / "manifest-110088328ed41d7e.json").read_text())
    assert len(manifest["records"]) == 8
    entries = {c["resource"]["resource_id"]: c["resource"] for c in find_resources()["candidates"]}
    assert {r["resource_id"] for r in manifest["records"]} == set(entries)
    for record in manifest["records"]:
        raw = (base / record["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]
        entry = entries[record["resource_id"]]
        assert (ROOT / entry["catalog"]["source_evidence_manifest"]).is_file()
        assert record["registry_release"] == entry["catalog"]["release"]
        if "/geo/" in record["url"]:
            if "acc=GSE" in record["url"]:
                assert f"^SERIES = {entry['study_id']}" in raw.decode()
            else:
                assert "^SAMPLE = GSM4203181" in raw.decode()
        elif not record["url"].endswith("molecular-profiles"):
            payload = json.loads(raw)
            assert payload["studyId"] == entry["study_id"]
            assert entry["catalog"]["release"] == "cbioportal-import:" + payload["importDate"]


def test_capture_url_guard_blocks_data_files_and_other_hosts():
    from scripts.capture_catalog_metadata import allowed
    assert allowed("https://www.cbioportal.org/api/studies/prad_su2c_2019")
    assert not allowed("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141445/suppl/GSE141445_RAW.tar")
    assert not allowed("https://example.com/api/studies/prad_su2c_2019")


def test_missing_or_duplicate_entry_fails_instead_of_inventing_metadata(tmp_path):
    with pytest.raises(ValueError, match="filters"):
        find_resources(stage="")
    entry = find_resources()["candidates"][0]["resource"]
    first = tmp_path / "a.json"
    first.write_text(json.dumps(entry))
    (tmp_path / "b.json").write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="Duplicate"):
        find_resources(registry_path=tmp_path)
    entry["catalog"].pop("units")
    first.write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="Incomplete"):
        find_resources(registry_path=tmp_path)


def test_intake_passes_selected_modality_to_catalog(tmp_path):
    import copy

    from pca_research_agent.host_bridge import CodexHostBridge
    from tests.unit.test_unified_intake import CASES, prepare

    case = copy.deepcopy(CASES[0])
    intent = case["research_intent"]
    intent["context"]["data_modality"] = {"values": ["single_cell"], "status": "INFERRED", "evidence": ["Host method choice"]}
    response = prepare(CodexHostBridge(e2n_runs_root=tmp_path), case)
    assert [c["resource"]["resource_id"] for c in response["data_resources"]["candidates"]] == ["geo.GSE141445"]
    assert not any(response["permissions"].values())
    assert list(tmp_path.iterdir()) == []
    intent["context"]["data_modality"]["values"] = ["single_cell", "spatial"]
    mixed = prepare(CodexHostBridge(e2n_runs_root=tmp_path), case)["data_resources"]
    assert mixed["requires_context_split"]
    assert mixed["unapplied_multi_value_context"] == {"data_modality": ["single_cell", "spatial"]}
