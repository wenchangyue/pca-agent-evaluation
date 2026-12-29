from __future__ import annotations

import asyncio
import json

import pytest

from scripts import check_section2_host_acceptance as replay


@pytest.mark.parametrize("matches", [True, False])
def test_section2_default_run_preserves_file_bytes(tmp_path, monkeypatch, capsys, matches):
    frozen = tmp_path / "section2_host_acceptance.json"
    original = b'{ "records": [{"status": "HANDOFF_READY"}] }\n'
    frozen.write_bytes(original)
    monkeypatch.setattr(replay, "OUTPUT", frozen)

    async def build_record():
        return {"records": [{"status": "HANDOFF_READY" if matches else "OUT_OF_SCOPE"}]}

    monkeypatch.setattr(replay, "build_record", build_record)
    assert asyncio.run(replay.main([])) == (0 if matches else 1)
    assert frozen.read_bytes() == original
    output = capsys.readouterr().out
    if matches:
        assert output == "section2 replay: MATCH\n"
    else:
        assert output == "section2 replay: MISMATCH\n$.records[0].status\n"


def test_section2_write_requires_explicit_flag(tmp_path, monkeypatch, capsys):
    frozen = tmp_path / "section2_host_acceptance.json"
    frozen.write_text("{}\n")
    monkeypatch.setattr(replay, "OUTPUT", frozen)
    record = {"records": [{"status": "HANDOFF_READY"}]}

    async def build_record():
        return record

    monkeypatch.setattr(replay, "build_record", build_record)
    assert asyncio.run(replay.main(["--write"])) == 0
    assert json.loads(frozen.read_text()) == record
    assert capsys.readouterr().out == f"section2 replay: WROTE {frozen}\n"


def test_section2_comparison_reports_added_removed_and_changed_fields():
    assert replay.differing_keys(
        {"removed": None, "records": [True, "old"]},
        {"added": None, "records": [1, "new", "extra"]},
    ) == ["$.added", "$.records.length", "$.records[0]", "$.records[1]", "$.removed"]
