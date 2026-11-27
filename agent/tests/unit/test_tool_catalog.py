import json
import subprocess
from types import SimpleNamespace

import pytest

from pca_research_agent.decomposition import tool_catalog as catalog


def test_plot_combines_runtime_and_preserves_permissions():
    result = catalog.select_tools(["statistical_visualization"], input_type="tidy_source_table")
    assert result["status"] == "TOOLS_FOR_REVIEW"
    assert [x["tool"]["tool_id"] for x in result["tools"]] == ["r.base", "r.ggplot2"]
    for tool in result["tools"]:
        assert not tool["execution_authorized"] and not tool["installation_authorized"]
        assert tool["availability"]["status"] == "NOT_CHECKED"


def test_inputs_and_unsupported_analysis_are_not_silently_substituted():
    wrong = catalog.select_tools(["statistical_visualization"], input_type="raw_fastq")
    assert not wrong["tools"] and wrong["input_mismatches"]
    result = catalog.select_tools(["spatial_deconvolution", "wet_lab_execution", "unknown_method"])
    assert result["status"] == "CATALOG_GAP" and not result["tools"]
    assert len(result["uncovered_tasks"]) == 3


def test_verifier_keeps_original_constraints():
    tool = catalog.select_tools(["optional_cox_verification"])["tools"][0]["tool"]
    assert tool["approved_version"] == "0.30.3"
    assert tool["approved_distribution_sha256"] == "44802480a28d6cb836c7fea4a54ec0ba220eb31c6d7444589637a8bd66066e8c"


def test_combination_remote_not_probed(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Remote query must not execute anything")
    monkeypatch.setattr(catalog.subprocess, "run", forbidden)
    result = catalog.select_tools(["literature_retrieval", "molecular_data_retrieval"], probe_local=True)
    assert len(result["tools"]) == 2
    assert all(x["availability"]["status"] == "REMOTE_NOT_PROBED" for x in result["tools"])


def test_local_probe_uses_fixed_command_and_timeout(monkeypatch):
    monkeypatch.setattr(catalog.shutil, "which", lambda name: "/test/Rscript")
    def run(argv, **kwargs):
        assert argv[:3] == ["/test/Rscript", "--vanilla", "-e"]
        assert kwargs["timeout"] == 5 and "shell" not in kwargs
        return SimpleNamespace(returncode=0, stdout="test-version")
    monkeypatch.setattr(catalog.subprocess, "run", run)
    assert catalog._availability("r.ggplot2")["status"] == "PRESENT_VERSION_ONLY"
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("Rscript", 5)
    monkeypatch.setattr(catalog.subprocess, "run", timeout)
    assert catalog._availability("r.base")["status"] == "PROBE_FAILED"


def test_missing_r(monkeypatch):
    monkeypatch.setattr(catalog.shutil, "which", lambda name: None)
    assert catalog._availability("r.base")["status"] == "NOT_INSTALLED"


@pytest.mark.parametrize("tasks", [[], "plot", [None], [""]])
def test_invalid_request(tasks):
    with pytest.raises(ValueError):
        catalog.select_tools(tasks)


def test_dependency_cycle_rejected(tmp_path):
    for name, dep in [("a", "b"), ("b", "a")]:
        (tmp_path / f"{name}.json").write_text(json.dumps({
            "tool_id": name, "selection": {"tasks": ["test"], "input_types": [],
            "dependencies": [dep], "limits": [], "outputs": []}}))
    with pytest.raises(ValueError, match="Cyclic"):
        catalog.select_tools(["test"], registry_path=tmp_path)


def test_mcp_delegates():
    from pca_research_agent.mcp_server import select_research_tools
    assert select_research_tools(["literature_retrieval"])["tools"][0]["tool"]["tool_id"] == "ncbi.eutilities"


@pytest.mark.parametrize("task,input_type,expected", [
    ("survival_analysis", "patient_time_event_table", "r.survival"),
    ("differential_expression", "gene_integer_counts_with_sample_design", "r.DESeq2"),
    ("differential_expression", "donor_pseudobulk_integer_counts_with_design", "r.DESeq2"),
    ("preranked_pathway_enrichment", "named_gene_rank_vector_and_gene_sets", "r.fgsea"),
    ("single_cell_analysis", "anndata_counts_with_donor_metadata", "python.scanpy"),
])
def test_representative_analysis_selection(task, input_type, expected):
    result = catalog.select_tools([task], input_type=input_type)
    assert result["status"] == "TOOLS_FOR_REVIEW"
    assert result["tools"][-1]["tool"]["tool_id"] == expected
    assert not result["tools"][-1]["execution_authorized"]
    assert result["tools"][-1]["refresh_required"] is not None


@pytest.mark.parametrize("task,input_type", [
    ("survival_analysis", "cell_line_expression"),
    ("differential_expression", "TPM"),
    ("differential_expression", "log_expression"),
    ("preranked_pathway_enrichment", "selected_gene_list"),
    ("single_cell_analysis", "bulk_expression"),
])
def test_invalid_representations_do_not_select_analysis(task, input_type):
    result = catalog.select_tools([task], input_type=input_type)
    assert result["status"] == "CATALOG_GAP" and not result["tools"]


def test_multistep_inputs_and_dependency_deduplication():
    from pca_research_agent.mcp_server import select_research_tools
    inputs = {"differential_expression": "gene_integer_counts_with_sample_design",
              "preranked_pathway_enrichment": "named_gene_rank_vector_and_gene_sets",
              "statistical_visualization": "tidy_source_table"}
    result = select_research_tools(list(inputs), task_inputs=inputs)
    assert result["status"] == "TOOLS_FOR_REVIEW"
    assert [x["tool"]["tool_id"] for x in result["tools"]] == ["r.base", "r.DESeq2", "r.fgsea", "r.ggplot2"]
    assert len(result["tools"][0]["reasons"]) == 3


def test_unknown_input_is_explicit_not_compatible():
    result = catalog.select_tools(["survival_analysis"])
    assert result["status"] == "INPUT_DETAILS_REQUIRED"
    assert result["tasks_needing_input_type"] == ["survival_analysis"]
    assert not result["input_type_verified"]


def test_partial_combo_retains_missing_step():
    result = catalog.select_tools(["statistical_visualization", "new_method"],
                                  input_type="tidy_source_table")
    assert result["status"] == "CATALOG_GAP"
    assert result["uncovered_tasks"] == ["new_method"] and len(result["tools"]) == 2


def test_python_probe_reports_environment_without_import(monkeypatch):
    monkeypatch.setattr(catalog.metadata, "version", lambda name: "fixture-version")
    result = catalog._availability("python.scanpy")
    assert result["version"] == "fixture-version" and result["executable"]
    assert catalog._availability("python.base")["executable"] == result["executable"]
    assert catalog._availability("unknown.tool")["status"] == "NO_REGISTERED_PROBE"


@pytest.mark.parametrize("inputs", [{"other_task": "counts"}, {"survival_analysis": ""}, []])
def test_invalid_task_input_map(inputs):
    with pytest.raises(ValueError):
        catalog.select_tools(["survival_analysis"], task_inputs=inputs)


def test_registry_commands_are_never_used_by_probe(tmp_path, monkeypatch):
    entry = {"tool_id": "untrusted.tool", "smoke_test": "touch /tmp/should-never-execute",
             "selection": {"tasks": ["test"], "input_types": ["test"], "outputs": [],
                           "dependencies": [], "limits": []}}
    (tmp_path / "tool.json").write_text(json.dumps(entry))
    def forbidden(*args, **kwargs):
        raise AssertionError("No registry-provided command can execute")
    monkeypatch.setattr(catalog.subprocess, "run", forbidden)
    result = catalog.select_tools(["test"], input_type="test", probe_local=True, registry_path=tmp_path)
    assert result["tools"][0]["availability"]["status"] == "NO_REGISTERED_PROBE"
