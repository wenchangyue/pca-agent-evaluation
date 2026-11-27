"""Recipe figures preserve source estimates and refuse changed artifacts or overwrite."""

import hashlib
import json
import os
import re
import struct
import subprocess
import zlib
from unittest.mock import Mock

import pytest

from pca_research_agent.analysis import recipe_figures, recipe_runner
from tests.unit.test_recipe_result_summary import (
    METHODS,
    TABLES,
    _args,
    _path,
    _payload,
    _read,
    _runner,
)


def _execute(root, method):
    bridge, call = _path(root, method)
    executed = bridge.execute_task_recipe(**call)
    assert executed["status"] == "SCIENTIFIC_REVIEW_REQUIRED", executed
    directory = root / call["task_id"] / "analyses" / executed["stage_manifest"]["analysis_id"]
    return bridge, call, directory


def _assert_png(path):
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert 0 < struct.unpack(">I", data[16:20])[0] <= 2200
    offset = 8
    chunks = []
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        block = data[offset + 4:offset + 8 + length]
        crc = struct.unpack(">I", data[offset + 8 + length:offset + 12 + length])[0]
        assert zlib.crc32(block) == crc
        if block[:4] == b"IDAT":
            chunks.append(block[4:])
        offset += length + 12
    assert block[:4] == b"IEND" and offset == len(data)
    assert zlib.decompress(b"".join(chunks))


def _assert_figures(report, directory):
    assert report["status"] == "SCIENTIFIC_REVIEW_REQUIRED"
    assert report["claim_level"] == "ASSOCIATION_ONLY"
    assert report["figures"]
    for figure in report["figures"]:
        path = directory / "figures" / figure["file"]
        _assert_png(path)
        assert "n =" in figure["caption"]
        assert not re.search(r"\d+\.\d{5,}", figure["caption"])
        assert not re.search(r"\b(causes|drives|induces|proves)\b", figure["caption"], re.IGNORECASE)
        if "sha256" in figure:
            assert figure["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
@pytest.mark.parametrize("method", [*METHODS, "genomic_association", "preranked_enrichment",
                                    "single_cell_preprocess", "survival_continuous"])
def test_real_r_figures(tmp_path, method):
    if method in METHODS:
        bridge, call, directory = _execute(tmp_path, method)
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        report = bridge.render_recipe_figures(**_args(call))
        assert all(p.read_bytes() == data for p, data in before.items())
        assert {p for p in tmp_path.rglob("*") if p.is_file()} - before.keys() == {
            directory / "figures" / "figure_hashes.json",
            directory / "figures" / "figures.json", directory / "figures" / f"{method}.png",
            *([directory / "figures" / "survival_cox_forest.png"] if method == "survival_cox" else [])}
        if method == "survival_cox":
            cox = _read(directory / "outputs", "cox.tsv")
            figure = report["figures"][0]
            for reported, row in zip(figure["reported_cox"], cox, strict=True):
                for field in ("exp(coef)", "ci_low", "ci_high", "Pr(>|z|)"):
                    assert reported[field] == row[field]
                expected = (
                    f"HR = {float(row['exp(coef)']):.2f} "
                    f"(95% CI {float(row['ci_low']):.2f}–{float(row['ci_high']):.2f}), p "
                )
                p_value = float(row["Pr(>|z|)"])
                expected += "< 0.001" if p_value < 0.001 else f"= {p_value:#.2g}"
                assert expected in figure["caption"]
            assert "Descriptive Kaplan-Meier" in figure["caption"]
            assert "diagnosis" in figure["caption"] and "PFS" in figure["caption"]
        if method == "cohort_selection":
            # The input may already be an upstream pinned selection; the figure must say which stage it shows.
            assert report["figures"][0]["caption"].startswith("Recipe filter stage only")
        with pytest.raises(ValueError, match="already exists"):
            bridge.render_recipe_figures(**_args(call))
    else:
        # Renderer fixtures for the remaining branches; these are not new kernel analyses.
        directory = tmp_path
        outputs = directory / "outputs"
        outputs.mkdir()
        actual_method = "survival_cox" if method == "survival_continuous" else method
        payload = _payload(actual_method)
        if method == "survival_continuous":
            payload["exposure_coding"] = {"group": {"kind": "continuous"}}
        for name, data in TABLES.items():
            (outputs / name).write_text(data)
        (outputs / "result.json").write_text(json.dumps(payload))
        completed = recipe_figures.run_figure_script({
            "method": actual_method, "parameters": payload["parameters"],
            "inputs": {}, "outputs_dir": str(outputs),
        })
        assert completed.returncode == 0, completed.stderr
        report = json.loads((directory / "figures" / "figures.json").read_text())
        if method == "survival_continuous":
            assert len(report["figures"]) == 1 and "continuous" in report["notes"][0]
            assert (directory / "figures" / "survival_cox_forest.png").exists()
    _assert_figures(report, directory)


@pytest.mark.parametrize("target", ["cox.tsv", "cox_model.rds", "sessionInfo.txt", "result.json",
                                    "input", "de_counts", "de_metadata"])
def test_tampered_hash_refused(tmp_path, monkeypatch, target):
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    method = "differential_expression" if target.startswith("de_") else "survival_cox"
    bridge, call, directory = _execute(tmp_path, method)
    if target in ("input", "de_counts", "de_metadata"):
        role = {"input": "table", "de_counts": "counts", "de_metadata": "metadata"}[target]
        path = tmp_path / call["inputs"][role]["artifact"]["relative_path"]
    else:
        path = directory / "outputs" / target
    path.write_text("tampered")
    runner = Mock(side_effect=AssertionError("Must refuse before R"))
    monkeypatch.setattr(recipe_figures, "run_figure_script", runner)
    with pytest.raises(ValueError, match="hash mismatch"):
        bridge.render_recipe_figures(**_args(call))
    runner.assert_not_called()
    assert not (directory / "figures").exists()


def test_second_call_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", _runner)
    bridge, call, directory = _execute(tmp_path, "cohort_selection")

    def fake_renderer(request):
        figures = directory / "figures"
        figures.mkdir()
        (figures / "figures.json").write_text(json.dumps({
            "status": "SCIENTIFIC_REVIEW_REQUIRED", "figures": [], "notes": ["test stub"],
        }))
        return subprocess.CompletedProcess([], 0, "", "")

    runner = Mock(side_effect=fake_renderer)
    monkeypatch.setattr(recipe_figures, "run_figure_script", runner)
    bridge.render_recipe_figures(**_args(call))
    before = (directory / "figures" / "figures.json").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        bridge.render_recipe_figures(**_args(call))
    assert (directory / "figures" / "figures.json").read_bytes() == before
    runner.assert_called_once()


def test_mcp_is_thin_forwarder(monkeypatch):
    from pca_research_agent import mcp_server

    runner = Mock(return_value={"sentinel": True})
    monkeypatch.setattr(mcp_server.bridge, "render_recipe_figures", runner)
    assert mcp_server.render_recipe_figures("task", "plan", "node") == {"sentinel": True}
    runner.assert_called_once_with("task", "plan", "node")
