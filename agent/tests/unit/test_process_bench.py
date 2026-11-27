import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("process_bench", ROOT / "scripts/eval/process_bench.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)


def make_arm(tmp_path, script):
    arm = tmp_path / "T1" / "B"
    (arm / "runs" / "x").mkdir(parents=True)
    (arm / "runs" / "x" / "agent_run.json").write_text("{}")
    (arm / "run_analysis.sh").write_text(script)
    (arm / "analysis.py").write_text("print('hi')\n")
    (arm / "data.tsv").write_text("a\tb\n")
    for name in ("TASK.md", "RESEARCHER_POLICY.md", "NOTES.md", "events.jsonl", "run.json"):
        (arm / name).write_text("gpt-6-astra arm B pca_agent")
    (arm / "REPORT.md").write_text("report")
    (arm / "results.json").write_text(json.dumps({"n_analysed": 10, "estimate": 1.5}))
    return arm


def test_code_files_exclude_data_outputs_harness_and_agent_runs(tmp_path):
    arm = make_arm(tmp_path, "echo ok\n")
    assert [str(p) for p in pb.code_files(arm)] == ["analysis.py", "run_analysis.sh"]


def test_code_files_skip_any_virtual_environment_and_tool_caches(tmp_path):
    arm = make_arm(tmp_path, "true\n")
    for rel in (".venv312/pyvenv.cfg", ".venv312/bin/activate_this.py", ".python/cpython/lib/os.py",
                ".uv-cache/x/setup.py", "clean/.envA/pyvenv.cfg", "clean/.envA/lib/a.py", "clean/analyse.py",
                ".uvpy/cpython-3.12/lib/python3.12/os.py", ".uvpy/cpython-3.12/lib/python3.12/json/__init__.py",
                "work/annopkg/Meta/package.rds", "work/annopkg/R/annopkg.R", "work/annopkg/DESCRIPTION.txt",
                "work/srcpkg/DESCRIPTION", "work/srcpkg/NAMESPACE", "work/srcpkg/inst/extdata/x.txt"):
        (arm / rel).parent.mkdir(parents=True, exist_ok=True)
        (arm / rel).write_text("x")
    files = {str(p) for p in pb.code_files(arm)}
    assert "clean/analyse.py" in files and "analysis.py" in files
    assert not any(f.startswith((".venv312", ".python", ".uv-cache", "clean/.envA", ".uvpy", "work/annopkg", "work/srcpkg"))
                   for f in files)

def test_bundle_is_blinded(tmp_path):
    arm = make_arm(tmp_path, "echo ok\n")
    out = tmp_path / "bundle"
    pb.bundle(arm, out)
    names = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()}
    assert names == {"REPORT.md", "results.json", "inventory.json", "code/analysis.py",
                     "code/run_analysis.sh", "code/data.tsv"}
    assert all("pca_agent" not in (out / n).read_text() for n in names)


@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS sandbox-exec not available")
def test_replay_runs_in_sandbox_and_compares_results(tmp_path):
    outside = tmp_path / "outside.txt"
    script = (f"echo escape > '{outside}' 2>/dev/null || true\n"
              "echo '{\"n_analysed\": 10, \"estimate\": 1.5}' > results.json\n")
    arm = make_arm(tmp_path, script)
    record = pb.replay(arm, timeout_min=1)
    assert record["exit"] == 0 and record["results_present"] and record["matches_submission"]
    assert not outside.exists()  # writes outside the replay directory are denied
    assert not (arm / "replay" / "data.tsv").exists()  # data are not copied; replay must re-fetch
    (arm / "results.json").write_text(json.dumps({"n_analysed": 11, "estimate": 1.5}))
    assert pb.replay(arm, timeout_min=1)["matches_submission"] is False


def test_replay_without_entrypoint_is_recorded(tmp_path):
    arm = make_arm(tmp_path, "")
    (arm / "run_analysis.sh").unlink()
    assert pb.replay(arm)["entrypoint"] is False


@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS sandbox-exec not available")
def test_replay_can_rewrite_files_copied_from_read_only_sources(tmp_path):
    arm = make_arm(tmp_path, "echo '{\"n_analysed\": 10, \"estimate\": 1.5}' > results.json\n"
                             "echo rewritten > config.json\n")
    (arm / "config.json").write_text("{}")
    (arm / "config.json").chmod(0o400)
    record = pb.replay(arm, timeout_min=1)
    assert record["exit"] == 0 and (arm / "replay" / "config.json").read_text().strip() == "rewritten"



@pytest.mark.skipif(shutil.which("sandbox-exec") is None, reason="macOS sandbox-exec not available")
def test_replay_removes_links_pointing_outside_but_keeps_inner_links(tmp_path):
    outside = tmp_path / "python3.12"
    outside.write_text("interpreter")
    arm = make_arm(tmp_path, f"mkdir -p .venv/bin && ln -s '{outside}' .venv/bin/python && ln -s python .venv/bin/python3 && ln -s ../run_analysis.sh .venv/inner\n"
                             "echo '{\"n_analysed\": 10, \"estimate\": 1.5}' > results.json\n")
    record = pb.replay(arm, timeout_min=1)
    assert record["exit"] == 0 and record["outside_symlinks_removed"] == 2  # python3 -> python also leads outside
    assert not (arm / "replay" / ".venv/bin/python").is_symlink() and outside.read_text() == "interpreter"
    assert (arm / "replay" / ".venv/inner").is_symlink()

def test_bundle_adds_question_inventory_small_tables_and_skips_clutter(tmp_path):
    arm = make_arm(tmp_path, "echo ok\n")
    (arm / "cohort.tsv").write_text("id\tx\n1\t2\n")
    (arm / "huge.csv").write_text("x" * (pb.MAX_TABLE_BYTES + 1))
    (arm / ".home").mkdir()
    (arm / ".home" / "cache.csv").write_text("a\n")
    (arm / "analysis.py~").write_text("old")
    out = tmp_path / "b"
    pb.bundle(arm, out, question="Is X associated with Y?")
    assert (out / "QUESTION.md").read_text().startswith("Is X")
    assert (out / "code" / "cohort.tsv").exists() and not (out / "code" / "huge.csv").exists()
    paths = {e["path"] for e in json.loads((out / "inventory.json").read_text())}
    assert "cohort.tsv" in paths and "huge.csv" in paths
    assert not any(p.startswith(".home") or p.endswith("~") or p in {"NOTES.md", "TASK.md"} for p in paths)
    assert not any("pca_agent" in (out / "code" / p).read_text() for p in ("cohort.tsv",))
