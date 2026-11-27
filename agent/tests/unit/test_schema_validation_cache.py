"""Metaschema caching must never cache instance admission or hide schema changes."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator, SchemaError, ValidationError, validators

from pca_research_agent import schema_validation


@pytest.fixture(autouse=True)
def clear_schema_cache():
    with schema_validation._LOCK:
        schema_validation._SUCCESSFUL_CHECKS.clear()
    yield
    with schema_validation._LOCK:
        schema_validation._SUCCESSFUL_CHECKS.clear()


def test_identical_content_reuses_check_but_mutation_is_rechecked():
    schema = {"type": "object", "properties": {"value": {"type": "string"}}}
    original = Draft202012Validator.check_schema
    with patch.object(Draft202012Validator, "check_schema", wraps=original) as checked:
        schema_validation.check_schema(schema)
        schema_validation.check_schema(dict(reversed(list(deepcopy(schema).items()))))
        assert checked.call_count == 1
        schema["properties"]["value"]["type"] = "integer"
        schema_validation.check_schema(schema)
        assert checked.call_count == 2
        schema["properties"]["value"]["type"] = "not-a-json-type"
        for _ in range(2):
            with pytest.raises(SchemaError) as cached_error:
                schema_validation.check_schema(schema)
            with pytest.raises(SchemaError) as original_error:
                original(schema)
            assert cached_error.value.message == original_error.value.message
            assert cached_error.value.path == original_error.value.path
        assert checked.call_count == 4


def test_every_instance_still_requires_validation_after_cache_hit():
    schema = {"type": "object", "required": ["value"], "properties": {"value": {"type": "integer"}}}
    for _ in range(2):
        schema_validation.check_schema(schema)
        validator = Draft202012Validator(schema)
        validator.validate({"value": 3})
        for rejected in ({}, {"value": "3"}, {"value": True}):
            with pytest.raises(ValidationError):
                validator.validate(rejected)


def test_concurrent_same_schema_is_checked_once():
    schema = {"type": "string", "minLength": 1}
    original = Draft202012Validator.check_schema
    with patch.object(Draft202012Validator, "check_schema", wraps=original) as checked:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(schema_validation.check_schema, [deepcopy(schema) for _ in range(32)]))
        assert checked.call_count == 1


def test_check_uses_same_snapshot_as_cache_key_if_caller_mutates_original():
    schema = {"type": "string"}
    original = Draft202012Validator.check_schema

    def mutate_caller_then_validate(snapshot):
        schema["type"] = "invalid-type"
        return original(snapshot)

    with patch.object(Draft202012Validator, "check_schema", side_effect=mutate_caller_then_validate):
        schema_validation.check_schema(schema)
        with pytest.raises(SchemaError):
            schema_validation.check_schema(schema)


def test_cache_is_bounded_and_evicts_least_recent_success(monkeypatch):
    monkeypatch.setattr(schema_validation, "_MAX_ENTRIES", 2)
    original = Draft202012Validator.check_schema
    with patch.object(Draft202012Validator, "check_schema", wraps=original) as checked:
        for title in ("one", "two", "one", "three", "two"):
            schema_validation.check_schema({"title": title, "type": "string"})
        assert checked.call_count == 4
    assert len(schema_validation._SUCCESSFUL_CHECKS) == 2


def test_custom_validator_retains_original_semantics_without_caching():
    custom = validators.extend(Draft202012Validator)
    custom.META_SCHEMA = {"type": "object", "required": ["custom_marker"]}
    original = custom.check_schema
    with patch.object(custom, "check_schema", wraps=original) as checked:
        for _ in range(2):
            schema_validation.check_schema({"custom_marker": True}, custom)
        assert checked.call_count == 2
        with pytest.raises(SchemaError):
            schema_validation.check_schema({"type": "string"}, custom)
    assert not schema_validation._SUCCESSFUL_CHECKS


@pytest.mark.parametrize("schema", [True, False, {"type": "string"}, {"enum": [1, "1", None]}])
def test_valid_json_schema_matches_uncached_result(schema):
    assert Draft202012Validator.check_schema(schema) is None
    assert schema_validation.check_schema(schema) is None
    assert schema_validation.check_schema(schema) is None


def test_non_json_python_values_keep_uncached_validation_behavior():
    schema = {"enum": ("a", "b")}
    for check in (Draft202012Validator.check_schema, schema_validation.check_schema):
        with pytest.raises(SchemaError):
            check(schema)
    assert not schema_validation._SUCCESSFUL_CHECKS


def test_metaschema_change_invalidates_previous_success(monkeypatch):
    schema = {"type": "string"}
    schema_validation.check_schema(schema)
    changed = deepcopy(Draft202012Validator.META_SCHEMA)
    changed["required"] = ["additional_required_marker"]
    monkeypatch.setattr(Draft202012Validator, "META_SCHEMA", changed)
    with pytest.raises(SchemaError):
        schema_validation.check_schema(schema)


def test_replaced_check_method_is_not_hidden_by_previous_success():
    schema = {"type": "string"}
    schema_validation.check_schema(schema)
    with (
        patch.object(Draft202012Validator, "check_schema", side_effect=SchemaError("changed")),
        pytest.raises(SchemaError, match="changed"),
    ):
        schema_validation.check_schema(schema)
def test_unhashable_keyword_callable_bypasses_cache(monkeypatch) -> None:
    original = Draft202012Validator.VALIDATORS["type"]

    class UnhashableValidator:
        __hash__ = None

        def __call__(self, *args, **kwargs):
            return original(*args, **kwargs)

    monkeypatch.setitem(Draft202012Validator.VALIDATORS, "type", UnhashableValidator())
    Draft202012Validator.check_schema({"type": "string"})
    schema_validation.check_schema({"type": "string"})
    assert not schema_validation._SUCCESSFUL_CHECKS
