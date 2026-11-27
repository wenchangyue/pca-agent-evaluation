import hashlib
from pathlib import Path

import pytest

from pca_research_agent.analysis.recipes import RECIPES, prepare_recipe
from pca_research_agent.decomposition.tool_catalog import select_tools


@pytest.mark.parametrize("method", RECIPES)
def test_preparation_is_read_only_and_not_authorization(method, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = prepare_recipe(method, {})
    assert result["status"] == "PARAMETERS_REQUIRED"
    assert result["missing_parameters"] == sorted(RECIPES[method]["parameters"])
    assert result["execution_authorized"] is False
    assert result["native_capability_registered"] is False
    assert result["script_sha256"] == hashlib.sha256(Path(result["script_path"]).read_bytes()).hexdigest()
    assert list(tmp_path.iterdir()) == []


def test_mcp_delegates_without_execution():
    from pca_research_agent.mcp_server import prepare_analysis_recipe

    params = {"feature_a": "assay_A", "feature_b": "assay_B"}
    result = prepare_analysis_recipe("genomic_association", params)
    assert result == prepare_recipe("genomic_association", params)
    assert result["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"


def test_unknown_method_and_extra_parameters_fail():
    with pytest.raises(ValueError, match="Unknown recipe"):
        prepare_recipe("arbitrary_script", {})
    with pytest.raises(ValueError, match="Unknown parameters"):
        prepare_recipe("genomic_association", {"execute": True})
    with pytest.raises(TypeError):
        prepare_recipe("genomic_association", [])


def test_selected_single_cell_tool_has_catalog_route():
    result = select_tools(["single_cell_preprocessing"],
                          input_type="gene_integer_counts_with_cell_sample_patient_metadata")
    assert [x["tool"]["tool_id"] for x in result["tools"]] == ["r.base", "r.Seurat"]
    assert not result["tools"][-1]["execution_authorized"]


@pytest.mark.parametrize("method,params", [
    ("genomic_association", {"feature_a": "X", "feature_b": "X"}),
    ("genomic_association", {"feature_a": " "}),
    ("cohort_selection", {"filters": {}}),
    ("cohort_selection", {"filters": {"stage": []}}),
    ("cohort_selection", {"filters": {"stage": [None]}}),
    ("cohort_selection", {"unit": "cell_id"}),
    ("survival_cox", {"competing_events": True}),
    ("survival_cox", {"competing_events": 0}),
    ("survival_cox", {"exposure": "x);system('bad')"}),
    ("survival_cox", {"covariates": {"age": 1}}),
    ("survival_cox", {"covariates": ["age", "age"]}),
    ("survival_cox", {"event": "event", "covariates": ["event"]}),
    ("survival_cox", {"time": "x", "event": "x"}),
    ("differential_expression", {"alpha": True}),
    ("differential_expression", {"alpha": 1}),
    ("differential_expression", {"pair_by": "sample_id"}),
    ("differential_expression", {"reference": "A", "contrast": "A"}),
    ("differential_expression", {"condition": "stage", "covariates": ["stage"]}),
    ("differential_expression", {"pair_by": "patient_id", "condition": "patient_id"}),
    ("preranked_enrichment", {"min_size": 20, "max_size": 10}),
    ("preranked_enrichment", {"min_size": 1.5}),
    ("single_cell_preprocess", {"max_mt_percent": 101}),
    ("single_cell_preprocess", {"min_features": 100, "max_features": 50}),
    ("single_cell_preprocess", {"n_pcs": 10, "n_features": 10}),
    ("single_cell_preprocess", {"mitochondrial_genes": []}),
    ("single_cell_preprocess", {"doublet_review": "ASSUMED"}),
])
def test_bad_values_fail_before_kernel_execution(method, params):
    result = prepare_recipe(method, params)
    assert result["status"] == "INVALID_PARAMETERS"
    assert result["parameter_errors"]
    assert result["recipe_sha256"] is None
    assert not result["execution_authorized"] and not result["input_data_validated"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), object()])
def test_non_json_or_nonfinite_values_rejected(value):
    with pytest.raises(ValueError, match="finite JSON"):
        prepare_recipe("differential_expression", {"alpha": value})


def test_recipe_identity_tracks_parameters_code_and_schema(monkeypatch):
    params = {"feature_a": "X", "feature_b": "Y"}
    first = prepare_recipe("genomic_association", params)
    same = prepare_recipe("genomic_association", dict(reversed(list(params.items()))))
    assert first["recipe_sha256"] == same["recipe_sha256"]
    params["feature_b"] = "Z"
    assert first["parameters"]["feature_b"] == "Y"
    assert first["recipe_sha256"] != prepare_recipe("genomic_association", params)["recipe_sha256"]
    monkeypatch.setattr(Path, "read_bytes", lambda self: b"changed kernel")
    assert same["recipe_sha256"] != prepare_recipe("genomic_association", same["parameters"])["recipe_sha256"]


@pytest.mark.parametrize("method", RECIPES)
def test_schemas_are_valid_and_required_keys_match(method):
    from jsonschema import Draft202012Validator

    schema = prepare_recipe(method, {})["parameter_schema"]
    Draft202012Validator.check_schema(schema)
    # Exposure grouping and source are optional survival declarations.
    optional = {"exposure_groups", "exposure_source", "bcr_event_source"} if method == "survival_cox" else set()
    if method == "genomic_association":
        assert schema["if"]["properties"]["mode"]["const"] == "gene_frequency"
        assert schema["then"]["required"] == ["gene", "kind"]
        nested = schema["else"]
        assert nested["if"]["properties"]["mode"]["const"] == "gene_by_group"
        assert nested["then"]["required"] == ["gene", "group_column"]
        assert nested["else"]["required"] == ["feature_a", "feature_b"]
    else:
        assert set(schema["properties"]) - optional == set(schema["required"])


@pytest.mark.parametrize("source", [
    None, "mutation", {"kind": "mutation", "gene": "TP53"},
    {"kind": "mutation", "gene": "TP53", "variant_classes": []},
    {"kind": "mutation", "gene": "TP53", "variant_classes": ["Silent", "Silent"]},
    {"kind": "mutation", "gene": "TP53", "variant_classes": "all"},
    {"kind": "expression", "gene": "TP53", "variant_classes": "non_silent"},
])
def test_mutation_exposure_source_validation(source):
    from tests.unit.test_public_admission import MUTATION_PFS

    result = prepare_recipe("survival_cox", {**MUTATION_PFS, "exposure_source": source})
    assert result["status"] == "INVALID_PARAMETERS"
    assert result["recipe_sha256"] is None


def test_mutation_exposure_name_and_hash():
    from tests.unit.test_public_admission import MUTATION_PFS

    result = prepare_recipe("survival_cox", MUTATION_PFS)
    assert result["status"] == "RECIPE_PREPARED_NOT_AUTHORIZED"
    wrong = prepare_recipe("survival_cox", {**MUTATION_PFS, "exposure": "AGE"})
    assert wrong["status"] == "INVALID_PARAMETERS"
    explicit = prepare_recipe("survival_cox", {**MUTATION_PFS, "exposure_source": {
        "kind": "mutation", "gene": "TP53", "variant_classes": ["Missense_Mutation"]}})
    clinical = prepare_recipe("survival_cox", {**MUTATION_PFS, "exposure_source": "clinical"})
    assert len({result["recipe_sha256"], explicit["recipe_sha256"], clinical["recipe_sha256"]}) == 3
