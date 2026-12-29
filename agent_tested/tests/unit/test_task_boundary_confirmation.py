"""Synthetic offline confirmations never claim a real researcher decision."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.task_boundary_confirmation import (
    envelope_from_packet,
    packet_sha256,
    prepare_confirmation_packet,
)
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
from pca_research_agent.decomposition.front_door import prepare_research
from pca_research_agent.runtime.model_budget import TaskModelEnvelope
from tests.unit.test_claim_gated_front_door import ANSWERS, QUESTION


def setup(tmp_path):
    reference = tmp_path / "synthetic_symbols.tsv"
    reference.write_text("hgnc_id\tsymbol\tstatus\nHGNC:999\tSPOP\tApproved\n")
    symbols = HGNCApprovedSymbols(reference, expected_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
    draft = prepare_research(QUESTION, answer_rounds=ANSWERS, symbols=symbols, cost_ceiling_usd=1)
    envelope = TaskModelEnvelope(
        task_id="boundary-test", boundary_sha256=packet_sha256(draft["task_boundary"]),
        pricing_sha256="b" * 64, model="synthetic-model", stages=("scientific_review",),
        cost_ceiling_usd=1, input_price_per_million=1, output_price_per_million=2,
    )
    packet = prepare_confirmation_packet(draft, envelope, symbols=symbols)
    store = TaskBudgetControlStore(tmp_path / "runs")
    store.start_session(task_id="boundary-test", raw_request=QUESTION)
    return store, packet, symbols


def confirm(store, packet, symbols):
    return store.confirm_task_boundary(
        "boundary-test", packet, expected_sha256=packet_sha256(packet),
        researcher_id="synthetic-test-operator", symbols=symbols,
    )


def test_one_confirmation_binds_whole_envelope_and_replays(tmp_path):
    store, packet, symbols = setup(tmp_path)
    record = confirm(store, packet, symbols)
    assert record["scientific_review_required"] is True
    assert record["report_authorized"] is False
    store.bind_envelope("boundary-test", envelope_from_packet(packet))
    restarted = TaskBudgetControlStore(tmp_path / "runs")
    assert restarted.confirmed_boundary("boundary-test") == record
    assert confirm(restarted, packet, symbols) == record
    with restarted.read_state("boundary-test") as state:
        assert len(state.events) == 5


def test_packet_hash_is_explicit_and_cannot_be_substituted(tmp_path):
    store, packet, symbols = setup(tmp_path)
    with pytest.raises(ValueError, match="different packet"):
        store.confirm_task_boundary("boundary-test", packet, expected_sha256="f" * 64,
                                    researcher_id="synthetic-test-operator", symbols=symbols)
    with pytest.raises(ValueError, match="No researcher-confirmed"):
        store.confirmed_boundary("boundary-test")


def test_envelope_cannot_expand_after_confirmation(tmp_path):
    store, packet, symbols = setup(tmp_path)
    confirm(store, packet, symbols)
    with pytest.raises(ValueError, match="researcher-confirmed"):
        store.bind_envelope("boundary-test", replace(envelope_from_packet(packet), cost_ceiling_usd=2))
    with store.read_state("boundary-test") as state:
        assert len(state.events) == 3


@pytest.mark.parametrize("field", ["scientific_review_required", "model_execution_authorized"])
def test_front_door_permissions_cannot_be_forged(tmp_path, field):
    store, packet, symbols = setup(tmp_path)
    changed = deepcopy(packet)
    boundary = changed["front_door"]["task_boundary"]
    boundary[field] = not boundary[field]
    with pytest.raises(ValueError, match="replay differs"):
        confirm(store, changed, symbols)


def test_confirmation_cannot_be_added_after_standalone_budget(tmp_path):
    store, packet, symbols = setup(tmp_path)
    store.bind_envelope("boundary-test", envelope_from_packet(packet))
    with pytest.raises(ValueError, match="must precede"):
        confirm(store, packet, symbols)


def test_confirmation_cannot_target_another_session_question(tmp_path):
    _, packet, symbols = setup(tmp_path)
    other = TaskBudgetControlStore(tmp_path / "other_runs")
    other.start_session(task_id="boundary-test", raw_request="A different research question")
    with pytest.raises(ValueError, match="session question"):
        confirm(other, packet, symbols)


def test_cli_prepares_then_confirms_exact_packet_without_live_execution(tmp_path, capsys):
    from pca_research_agent.cli import main

    store, packet, symbols = setup(tmp_path)
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps(ANSWERS))
    model = tmp_path / "model.json"
    model.write_text(json.dumps(packet["model_envelope"]))
    shared = ["--hgnc-snapshot", str(tmp_path / "synthetic_symbols.tsv"), "--hgnc-sha256", symbols.sha256]
    assert main(["research", QUESTION, *shared, "--answers-file", str(answers),
                 "--model-envelope-file", str(model), "--cost-ceiling-usd", "1",
                 "--output-dir", str(tmp_path / "drafts")]) == 0
    prepared = json.loads(capsys.readouterr().out)
    assert prepared["confirmation_packet"] == packet
    arguments = ["research", QUESTION, *shared,
                 "--confirmation-packet", prepared["confirmation_packet_artifact_path"],
                 "--confirm-sha256", prepared["confirmation_packet_sha256"],
                 "--researcher-id", "synthetic-test-operator", "--runs-root", str(tmp_path / "runs")]
    assert main(arguments) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "TASK_BOUNDARY_CONFIRMED_EXECUTOR_NOT_READY"
    assert result["live_execution_started"] is False and result["report_authorized"] is False
    assert main(arguments) == 0
    capsys.readouterr()
    with store.read_state("boundary-test") as state:
        assert len(state.events) == 5
