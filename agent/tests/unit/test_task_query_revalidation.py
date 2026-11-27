"""Local revalidation retains old bytes and never repeats HTTP/model work."""
import json
from copy import deepcopy

import pytest

from tests.unit.test_budgeted_scientific_caller import TASK
from tests.unit.test_citation_verification import _esearch, _FakeResponse
from tests.unit.test_task_network_calls import setup


def test_revalidation_crash_recovers_same_intent(tmp_path, monkeypatch):
    network, args, fake, _ = blocked(tmp_path)
    old = network.control.network_calls(TASK)[0]
    append = network.control._append

    def crash_binding(*a, **kw):
        if kw.get("result_ref"):
            raise RuntimeError("simulated crash")
        return append(*a, **kw)

    monkeypatch.setattr(network.control, "_append", crash_binding)
    kwargs = {"source_receipt_sha256": old["receipt_sha256"], "operator_id": "synthetic operator"}
    with pytest.raises(RuntimeError, match="simulated crash"):
        network.control.revalidate_pubmed_case(TASK, **kwargs)
    monkeypatch.setattr(network.control, "_append", append)
    network.control.revalidate_pubmed_case(TASK, **kwargs)
    assert network.execute(**args)["result"]["outcome"] == "SUCCESS"
    assert len(fake.calls) == 1


def test_revalidation_rejects_mismatched_source_and_tampered_assessment(tmp_path):
    from pca_research_agent.coordinator.task_network_contract import validate_network_receipt

    network, _, _, _ = blocked(tmp_path)
    old = network.control.network_calls(TASK)[0]
    with pytest.raises(ValueError, match="latest original blocked"):
        network.control.revalidate_pubmed_case(TASK, source_receipt_sha256="0" * 64,
                                              operator_id="synthetic operator")
    network.control.revalidate_pubmed_case(TASK, source_receipt_sha256=old["receipt_sha256"],
                                          operator_id="synthetic operator")
    row = network.control.network_calls(TASK)[0]
    boundary = network.control.confirmed_boundary(TASK)["packet"]["front_door"]["task_boundary"]
    validate_network_receipt(row["request"], boundary, row["result"])
    changed = deepcopy(row["result"])
    changed["assessment"]["pmids"] = ["999"]
    with pytest.raises(ValueError, match="differs"):
        validate_network_receipt(row["request"], boundary, changed)


def test_revalidated_search_reaches_native_admission_without_requery(tmp_path):
    from tests.unit.test_task_literature_admission import prepared

    flow, args, _, _, fake = prepared(tmp_path, case_revalidation=True)
    control = flow.caller.control
    payload = control.literature_admission(flow.caller.task_id,
        args["task_literature_admission_artifact"])
    assert payload["admission"]["original_pmids"] == ["111", "222"]
    assert len(fake.calls) == 3  # one ESearch, one summary, one citation fetch


def blocked(tmp_path, translation='"spop"[Title/Abstract]'):
    raw = _esearch("111")
    raw["esearchresult"]["querytranslation"] = translation
    network, args, fake, guard = setup(tmp_path, [_FakeResponse(200, content=json.dumps(raw).encode())])
    with pytest.raises(ValueError, match="blocks further"):
        network.execute(**args)
    return network, args, fake, guard


def test_case_revalidation_preserves_history_and_reuses_response(tmp_path):
    network, args, fake, _ = blocked(tmp_path)
    old = network.control.network_calls(TASK)[0]
    path = network.control._runs_root / old["receipt_artifact"]["relative_path"]
    original = path.read_bytes()
    ref = network.control.revalidate_pubmed_case(TASK,
        source_receipt_sha256=old["receipt_sha256"], operator_id="synthetic operator")
    row = network.execute(**args)
    assert len(fake.calls) == 1
    assert path.read_bytes() == original
    assert row["result"]["original_receipt_sha256"] == old["receipt_sha256"]
    assert row["result"]["outcome"] == "SUCCESS"
    assert row["receipt_artifact"] == ref
    assert len(network.control.network_calls(TASK)) == 1
    with pytest.raises(ValueError, match="latest original blocked"):
        network.control.revalidate_pubmed_case(TASK,
            source_receipt_sha256=ref["sha256"], operator_id="synthetic operator")


@pytest.mark.parametrize("translation", ['"AR"[Title/Abstract]', '"spop"[MeSH Terms]'])
def test_non_case_failures_cannot_be_resolved(tmp_path, translation):
    network, _, fake, _ = blocked(tmp_path, translation)
    old = network.control.network_calls(TASK)
    with pytest.raises(ValueError, match="does not resolve"):
        network.control.revalidate_pubmed_case(TASK,
            source_receipt_sha256=old[0]["receipt_sha256"], operator_id="synthetic operator")
    assert network.control.network_calls(TASK) == old
    assert len(fake.calls) == 1
