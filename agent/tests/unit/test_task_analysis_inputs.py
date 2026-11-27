import copy
import hashlib

import pytest

from pca_research_agent.coordinator.input_binding import WorkNodeInputBindingError
from pca_research_agent.host_bridge import CodexHostBridge
from tests.unit.test_unified_task_plan import READY_CASES, approve, inputs


@pytest.fixture
def prepared(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    args, handoff = inputs(bridge, next(c for c in READY_CASES if c["id"] == "open"))
    result = bridge.research_task_plan(
        **args, scientific_review=approve(handoff["question_graph"]),
        expected_graph_id=handoff["question_graph"]["graph_id"], save_checkpoint=True)
    graph = result["question_graph"]
    node = next(n for n in graph["nodes"] if "dataset_discovery" in n["candidate_capability_classes"])
    source = tmp_path / args["task_id"] / "fixture.tsv"
    source.write_text("sample_id\tpatient_id\tstage\ns1\tp1\tprimary\n")
    source.chmod(0o600)
    ref = {"artifact_type": "synthetic_metadata", "relative_path": source.relative_to(tmp_path).as_posix(),
           "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "byte_size": source.stat().st_size,
           "media_type": "text/tab-separated-values"}
    call = {"task_id": args["task_id"],
            "decomposition_bundle_id": result["planning_checkpoint"]["decomposition_bundle_id"],
            "expected_graph_id": graph["graph_id"], "question_node_id": node["node_id"],
            "method": "cohort_selection", "parameters": {"unit": "patient_id", "filters": {"stage": ["primary"]}},
            "inputs": {"metadata": {"artifact": ref, "dataset_id": "synthetic", "release_id": "fixture-v1"}}}
    return bridge, call, source


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_native_source_and_input_hashes_bind_without_writes(prepared, tmp_path):
    bridge, call, _ = prepared
    before = snapshot(tmp_path)
    first = bridge.prepare_task_analysis_inputs(**call)
    assert first == CodexHostBridge(e2n_runs_root=tmp_path).prepare_task_analysis_inputs(**call)
    assert before == snapshot(tmp_path)
    assert first["input_bytes_verified"]
    for key in ("execution_authorized", "passport_verified", "input_semantics_verified",
                "dataset_identity_verified", "native_work_node_binding_persisted"):
        assert first[key] is False
    call["parameters"]["filters"]["stage"] = ["mcrpc"]
    second = bridge.prepare_task_analysis_inputs(**call)
    assert first["preparation_sha256"] != second["preparation_sha256"]
    assert first["record"]["parameters"]["filters"]["stage"] == ["primary"]


@pytest.mark.parametrize("field,value", [("expected_graph_id", "wrong"), ("question_node_id", "wrong"),
                                       ("task_id", "other-task"), ("decomposition_bundle_id", "wrong")])
def test_wrong_native_identity_rejected(prepared, field, value):
    bridge, call, _ = prepared
    call[field] = value
    with pytest.raises((ValueError, RuntimeError)):
        bridge.prepare_task_analysis_inputs(**call)


def test_method_cannot_change_research_branch(prepared):
    bridge, call, _ = prepared
    call.update(method="genomic_association", parameters={"feature_a": "X", "feature_b": "Y"})
    with pytest.raises(ValueError, match="candidate capability"):
        bridge.prepare_task_analysis_inputs(**call)


@pytest.mark.parametrize("fault", ["hash", "content", "symlink", "foreign", "traversal", "size", "media", "role", "release"])
def test_invalid_input_identity_rejected(prepared, fault, tmp_path):
    bridge, call, source = prepared
    ref = call["inputs"]["metadata"]["artifact"]
    if fault == "hash":
        ref["sha256"] = "0" * 64
    elif fault == "content":
        source.write_text("changed")
    elif fault == "symlink":
        link = source.with_name("link.tsv")
        link.symlink_to(source)
        ref["relative_path"] = link.relative_to(tmp_path).as_posix()
    elif fault == "foreign":
        ref["relative_path"] = "different-task/fixture.tsv"
    elif fault == "traversal":
        ref["relative_path"] = call["task_id"] + "/../fixture.tsv"
    elif fault == "size":
        ref["byte_size"] = 33 * 1024 * 1024
    elif fault == "media":
        ref["media_type"] = "application/json"
    elif fault == "role":
        call["inputs"]["extra"] = copy.deepcopy(call["inputs"]["metadata"])
    else:
        call["inputs"]["metadata"]["release_id"] = ""
    with pytest.raises((ValueError, WorkNodeInputBindingError)):
        bridge.prepare_task_analysis_inputs(**call)


def test_native_source_tampering_rejected(prepared, tmp_path):
    bridge, call, _ = prepared
    next(tmp_path.rglob("research_intent.json")).write_text("{}")
    with pytest.raises(RuntimeError):
        bridge.prepare_task_analysis_inputs(**call)


def test_mcp_only_delegates(monkeypatch):
    from pca_research_agent import mcp_server

    monkeypatch.setattr(mcp_server.bridge, "prepare_task_analysis_inputs", lambda *args: {"args": args})
    assert mcp_server.prepare_task_analysis_inputs("t", "b", "g", "q", "m", {}, {}) == {
        "args": ("t", "b", "g", "q", "m", {}, {})}


def test_local_source_type_is_bound_and_unknown_types_rejected(prepared):
    bridge, call, _ = prepared
    undeclared = bridge.prepare_task_analysis_inputs(**call)
    call["inputs"]["metadata"]["source_type"] = "LOCAL_RESEARCHER_TABLE"
    local = bridge.prepare_task_analysis_inputs(**call)
    assert local["preparation_sha256"] != undeclared["preparation_sha256"]
    assert local["record"]["inputs"]["metadata"]["source_type"] == "LOCAL_RESEARCHER_TABLE"
    assert local["passport_verified"] is False
    for value in [None, "PUBLIC", "local_researcher_table"]:
        call["inputs"]["metadata"]["source_type"] = value
        with pytest.raises(ValueError, match="source_type"):
            bridge.prepare_task_analysis_inputs(**call)
