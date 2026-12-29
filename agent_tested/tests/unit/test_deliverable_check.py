"""Read-only deliverable check (D-278, D-279): static findings and the clean-replay recipe; never runs code."""
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from pca_research_agent.deliverable_check import check_deliverable, replay_copy_list

ROOT = Path(__file__).resolve().parents[2]
SOURCE = {"repository": "GEO", "accession": "GSE70768", "version": "GPL10558 series matrix",
          "retrieved": "2026-10-20", "licence": "NCBI GEO terms", "disease": "localised PCa, radical prostatectomy",
          "unit": "patient"}
INTEGRITY = {"record_linkage": "112 of 112 samples matched on GSM id, 0 duplicated keys",
             "measurement_identity": "log2 RMA expression per series matrix documentation",
             "analysed_population": "112 retrieved, 1 excluded for missing follow-up, n = 111",
             "unit_of_analysis": "one sample per patient, checked by patient id",
             "alternative_explanation": "batch by scan date: adjusted, estimate unchanged",
             "claims_vs_outputs": "each conclusion cites a printed estimate and interval"}
CLEAN = {
    "run_analysis.sh": "set -e\nuv pip install -r requirements.txt\n"
                       "Rscript -e 'install.packages(\"BiocManager\"); BiocManager::install(\"limma\")'\n"
                       "python3 analysis.py\nRscript model.R\n",
    "requirements.txt": "pandas==2.2.3  # pinned\nscikit-learn==1.5.2\n",
    "analysis.py": "import json, os\nimport pandas as pd\nfrom sklearn import linear_model\nimport helpers\n",
    "helpers.py": "VALUE = 1\n",
    "model.R": "library(package = 'limma')  # library(ghost)\nstats::lm(y ~ x)\nlibrary(pkg, character.only = TRUE)\n",
    "results.json": json.dumps({"estimate": 1.0, "data_sources": [SOURCE], "integrity_checks": INTEGRITY}),
    "REPORT.md": "See results.json.\n",
}


def _write(root, files):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def _kinds(result):
    return [i["kind"] for i in result["issues"]]


def test_clean_directory_has_no_static_issues(tmp_path):
    result = check_deliverable(str(_write(tmp_path, CLEAN)))
    assert result["issues"] == [] and result["status"] == "NO_STATIC_ISSUES_FOUND"
    assert result["checked"]["python_imports"] == ["pandas", "sklearn"]
    assert result["checked"]["r_packages"] == ["BiocManager", "limma"]  # ghost is a comment; pkg is a variable
    assert "results.json" not in result["clean_replay"]["copy"] and "no code was run" in result["caveat"]


def test_dependency_matching_uses_package_tokens(tmp_path):
    files = {**CLEAN, "requirements.txt": "numpy-financial==1.0\n", "analysis.py": "import numpy\n",
             "run_analysis.sh": "Rscript -e 'BiocManager::install(\"limma\")'\n", "model.R": "library(limma)\n"}
    detail = " ".join(i["detail"] for i in check_deliverable(str(_write(tmp_path, files)))["issues"])
    assert "'numpy'" in detail and "'BiocManager'" in detail and "'limma'" not in detail


def test_declarations_come_from_dependency_fields_and_live_code(tmp_path):
    files = {**CLEAN, "requirements.txt": "", "analysis.py": "import numpy\nimport scipy\nimport helpers\n",
             "pyproject.toml": 'name = "numpy"\n[project]\nname = "numpy"\ndependencies = ["scipy>=1.11"]\n',
             "run_analysis.sh": "# pip install numpy\nRscript -e 'install.packages(\"limma\")'\npython3 analysis.py\n",
             "model.R": 'library("limma", character.only = TRUE)\nlibrary("edgeR", character.only = TRUE)\n'}
    del files["helpers.py"]
    _write(tmp_path, {**files, "unused/helpers.py": "VALUE = 1\n"})
    result = check_deliverable(str(tmp_path))
    detail = " ".join(i["detail"] for i in result["issues"])
    assert "'numpy'" in detail and "'helpers'" in detail and "'scipy'" not in detail  # nested file is not importable
    assert "'edgeR'" in detail and "'limma'" not in detail
    _write(tmp_path, {"environment.yml": "channels:\n  - numpy\ndependencies:\n  - scipy=1.11\n  - pip:\n    - helpers\n"})
    detail = " ".join(i["detail"] for i in check_deliverable(str(tmp_path))["issues"])
    assert "'numpy'" in detail and "'scipy'" not in detail and "'helpers'" not in detail


def test_parse_errors_paths_and_entrypoint_are_reported(tmp_path):
    files = {**CLEAN, "broken.py": "def (:\n",
             "fetch.py": f"open('/tmp/cache.csv', 'w')\nopen('/mnt/data/x.csv')\n# open('/tmp/comment')\n"}
    kinds = _kinds(check_deliverable(str(_write(tmp_path, files)), entrypoint="missing.sh"))
    assert "python_parse_error" in kinds and kinds.count("tmp_path") == 1 and "absolute_path" in kinds
    assert "missing_entrypoint" in kinds
    assert "entrypoint_outside_directory" in _kinds(check_deliverable(str(tmp_path), entrypoint="../x.sh"))
    assert "unsupported_entrypoint" in _kinds(check_deliverable(str(tmp_path), entrypoint="REPORT.md"))


def test_source_records_need_every_field_and_a_real_retrieval_date(tmp_path):
    bad = {**SOURCE, "retrieved": "2026-19-39", "version": None}
    del bad["licence"]
    _write(tmp_path, {**CLEAN, "results.json": json.dumps({"data_sources": [bad]})})
    detail = " ".join(i["detail"] for i in check_deliverable(str(tmp_path))["issues"])
    assert "GEO lacks" in detail or "GSE70768 lacks" in detail
    assert "retrieval_date" in detail and "version" in detail and "licence_or_terms" in detail
    _write(tmp_path, {"results.json": json.dumps({"estimate": 1})})
    assert "missing_source_records" in _kinds(check_deliverable(str(tmp_path)))


def test_integrity_record_and_blocked_source_inventory(tmp_path):
    partial = {**INTEGRITY, "unit_of_analysis": "patient", "claims_vs_outputs": None}
    _write(tmp_path, {**CLEAN, "results.json": json.dumps({"data_sources": [SOURCE], "integrity_checks": partial})})
    found = [i for i in check_deliverable(str(tmp_path))["issues"] if i["kind"] == "integrity_checks_missing"]
    assert len(found) == 1 and "unit_of_analysis, claims_vs_outputs" in found[0]["detail"]  # too short, null
    blocked = {"blocked": "no follow-up field", "data_sources": [SOURCE]}
    _write(tmp_path, {"results.json": json.dumps(blocked)})
    kinds = _kinds(check_deliverable(str(tmp_path)))
    assert "blocked_without_source_inventory" in kinds and "integrity_checks_missing" not in kinds
    _write(tmp_path, {"results.json": json.dumps({**blocked, "sources_examined": ["GEO series matrix: all fields"]})})
    assert "blocked_without_source_inventory" not in _kinds(check_deliverable(str(tmp_path)))
    _write(tmp_path, {"results.json": json.dumps({**blocked, "sources_examined": [None]})})
    assert "blocked_without_source_inventory" in _kinds(check_deliverable(str(tmp_path)))
    # blocked: false is not blocked; empty, numeric-only and "not checked" entries do not count; a reasoned
    # not-applicable entry does.
    hollow = {**INTEGRITY, "record_linkage": "No joins required.", "measurement_identity": "not checked at all",
              "unit_of_analysis": [0, 0, 0, 0]}
    _write(tmp_path, {"results.json": json.dumps({"blocked": False, "data_sources": [SOURCE], "integrity_checks": hollow})})
    found = {i["kind"]: i["detail"] for i in check_deliverable(str(tmp_path))["issues"]}
    assert "blocked_without_source_inventory" not in found
    assert found["integrity_checks_missing"].endswith("lacks: measurement_identity, unit_of_analysis")
    reasoned = {**INTEGRITY, "record_linkage": "N/A: no joins were required because only one table was analysed.",
                "alternative_explanation": "Sensitivity analysis not performed because treatment dates are unavailable."}
    _write(tmp_path, {"results.json": json.dumps({"data_sources": [SOURCE], "integrity_checks": reasoned})})
    assert "integrity_checks_missing" not in _kinds(check_deliverable(str(tmp_path)))


def test_links_environments_and_caches_are_never_read(tmp_path):
    outside = _write(tmp_path / "outside", {"REPORT.md": "x" * 10, "results.json": json.dumps(
        {"data_sources": [SOURCE]})})
    root = _write(tmp_path / "work", {k: v for k, v in CLEAN.items() if k != "results.json"})
    (root / "results.json").symlink_to(outside / "results.json")
    (root / "linked.sh").symlink_to(root / "run_analysis.sh")
    _write(root, {".uvpy/cpython-3.12/lib/python3.12/os.py": "import nt_only\n", "venv312/pyvenv.cfg": "",
                  "venv312/lib/x.py": "import secret_dep\n", "work/pkg/DESCRIPTION": "Package: pkg\n",
                  "work/pkg/NAMESPACE": "", "work/pkg/R/a.R": "library(zzz)\n"})
    result = check_deliverable(str(root))
    assert _kinds(result) == ["missing_source_records"]  # the linked results.json is not read
    assert "missing_entrypoint" in _kinds(check_deliverable(str(root), entrypoint="linked.sh"))
    assert not any(c.startswith((".uvpy", "venv312", "work/pkg", "linked")) for c in result["clean_replay"]["copy"])
    (tmp_path / "dirlink").symlink_to(root)
    with pytest.raises(ValueError):
        check_deliverable(str(tmp_path / "dirlink"))


def test_copy_list_matches_the_evaluation_replay(tmp_path):
    spec = importlib.util.spec_from_file_location("process_bench", ROOT / "scripts/eval/process_bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    _write(tmp_path, {**CLEAN, "TASK.md": "t", "NOTES.md": "n", "environment.txt": "R 4.5", "nb.ipynb": "{}",
                      "data/big.csv": "a,b\n", ".home/x.py": "", ".python/x.py": "", "runs/x/agent.json": "{}",
                      "sub dir/step one.py": "print(1)\n"})
    assert replay_copy_list(tmp_path) == sorted(str(p) for p in bench.code_files(tmp_path))


@pytest.mark.skipif(shutil.which("rsync") is None or shutil.which("bash") is None, reason="needs rsync and bash")
def test_clean_replay_commands_run_and_compare(tmp_path):
    work = _write(tmp_path / "my work", {
        "run_analysis.sh": "set -e\nmkdir -p out\npython3 'sub dir/step one.py'\n",
        "sub dir/step one.py": "import json\njson.dump({'estimate': 0.1 + 0.2, 'n': 3}, open('results.json', 'w'))\n",
        "results.json": json.dumps({"estimate": 0.3, "n": 3}),
        "hand_made.csv": "made by hand\n"})
    replay = check_deliverable(str(work))["clean_replay"]
    assert "hand_made.csv" not in replay["copy"]
    run = subprocess.run(["bash", "-c", "\n".join(replay["commands"])], capture_output=True, text=True)
    assert run.returncode == 0 and "MATCH" in run.stdout
    (work / "results.json").write_text(json.dumps({"estimate": 0.4, "n": 3}))
    run = subprocess.run(["bash", "-c", "\n".join(replay["commands"])], capture_output=True, text=True)
    assert run.returncode == 1 and "DIFFERS: results.estimate" in run.stdout
    (work / "results.json").write_text("not json")
    run = subprocess.run(["bash", "-c", "\n".join(replay["commands"])], capture_output=True, text=True)
    assert run.returncode != 0 and "cannot read" in run.stderr
    # Run metadata is ignored; absent keys, nulls and type changes are differences.
    for delivered, made, expected in [({"estimate": 0.3, "n": 3, "generated_at": "2020-01-01"}, None, 0),
                                      ({"estimate": None, "n": 3}, {"n": 3}, 1),
                                      ({"estimate": True, "n": 3}, {"estimate": 1, "n": 3}, 1)]:
        (work / "results.json").write_text(json.dumps(delivered))
        if made is not None:
            (work / "sub dir/step one.py").write_text(f"import json\njson.dump({made!r}, open('results.json', 'w'))\n")
        run = subprocess.run(["bash", "-c", "\n".join(check_deliverable(str(work))["clean_replay"]["commands"])],
                             capture_output=True, text=True)
        assert run.returncode == expected, (delivered, run.stdout)
    # An entrypoint that writes matching results and then fails stops the replay.
    (work / "results.json").write_text(json.dumps({"n": 3}))
    (work / "run_analysis.sh").write_text("python3 'sub dir/step one.py'\nexit 3\n")
    run = subprocess.run(["bash", "-c", "\n".join(check_deliverable(str(work))["clean_replay"]["commands"])],
                         capture_output=True, text=True)
    assert run.returncode == 3 and "MATCH" not in run.stdout
