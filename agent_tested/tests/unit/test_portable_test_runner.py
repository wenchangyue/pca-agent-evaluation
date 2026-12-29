from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_portable_tests as runner


def _config(*rules):
    return {"schema_version": "1.0.0", "exclusions": list(rules)}


def _rule(kind, selector):
    return {"kind": kind, "selector": selector, "reason": "Explicit fixture requirement"}


def test_node_class_and_module_exclusions_preserve_neighboring_tests():
    nodes = [
        "tests/unit/test_a.py::test_excluded[one]",
        "tests/unit/test_a.py::test_included",
        "tests/unit/test_b.py::LocalClass::test_one",
        "tests/unit/test_b.py::OtherClass::test_two",
        "tests/integration/test_live.py::test_old",
        "tests/integration/test_live.py::test_new",
    ]
    rules = runner.validate_config(
        _config(
            _rule("node", "tests/unit/test_a.py::test_excluded"),
            _rule("class", "tests/unit/test_b.py::LocalClass"),
            _rule("module", "tests/integration/test_live.py"),
        )
    )
    result = runner.select_scope(nodes, rules)
    assert result["selected_nodeids"] == [nodes[1], nodes[3]]
    assert len(result["excluded"]) == 4
    assert all(row["reason"] for row in result["excluded"])


def test_new_file_and_new_test_are_selected_without_allowlist_changes():
    nodes = ["tests/unit/test_new_feature.py::test_new", "tests/end_to_end/test_new.py::test_case"]
    assert runner.select_scope(nodes, [])["selected_nodeids"] == sorted(nodes)


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {"schema_version": "9", "exclusions": []},
        {"schema_version": "1.0.0", "exclusions": "all"},
        {"schema_version": "1.0.0", "exclusions": [], "allowlist": []},
        _config({"kind": "node", "selector": "tests/unit/test_a.py::test_one"}),
        _config({"kind": "node", "selector": "tests/unit/test_a.py::test_one", "reason": ""}),
        _config(_rule("glob", "tests/unit/test_a.py")),
        _config(_rule("module", "../tests/unit/test_a.py")),
        _config(_rule("module", "tests/unit/test_a.py::test_one")),
        _config(_rule("class", "tests/unit/test_a.py")),
        _config(_rule("node", "tests/unit/test_a.py")),
        _config(_rule("node", "tests/unit/test_a.py::test_*")),
        _config(_rule("module", "tests/unit/test_a.py"), _rule("module", "tests/unit/test_a.py")),
    ],
)
def test_invalid_exclusion_configuration_fails(payload):
    with pytest.raises(ValueError):
        runner.validate_config(payload)


def test_stale_exclusion_and_overlaps_fail_instead_of_shrinking_coverage():
    nodes = ["tests/unit/test_a.py::test_one"]
    with pytest.raises(ValueError, match="Stale"):
        runner.select_scope(nodes, [_rule("node", "tests/unit/test_a.py::test_removed")])
    with pytest.raises(ValueError, match="Overlapping"):
        runner.select_scope(
            nodes,
            [
                _rule("module", "tests/unit/test_a.py"),
                _rule("node", "tests/unit/test_a.py::test_one"),
            ],
        )
    with pytest.raises(ValueError, match="Duplicate collected"):
        runner.select_scope(nodes * 2, [])


def test_shards_are_disjoint_complete_deterministic_and_keep_modules_together():
    nodes = [
        f"tests/unit/test_{module}.py::test_{case}"
        for module in range(7)
        for case in range(module + 1)
    ]
    shards = runner.assign_shards(nodes, 4)
    assert sorted(node for shard in shards for node in shard) == sorted(nodes)
    assert len({node for shard in shards for node in shard}) == len(nodes)
    assert runner.assign_shards(list(reversed(nodes)), 4) == shards
    for module in range(7):
        assert sum(any(f"test_{module}.py::" in node for node in shard) for shard in shards) == 1
    with pytest.raises(ValueError):
        runner.assign_shards(nodes, 0)


def test_environment_enables_only_synthetic_product_entry_and_removes_credentials(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NCBI_EMAIL", "NCBI_API_KEY"):
        monkeypatch.setenv(name, "should-not-be-inherited")
    monkeypatch.setenv("PCA_RUN_FOCUSED_PRODUCT_ENTRY_SMOKE", "1")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k only_one")
    monkeypatch.setenv("PYTEST_PLUGINS", "untrusted_plugin")
    env = runner.execution_environment(Path("/fresh"))
    assert not any(
        name in env
        for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "NCBI_EMAIL", "NCBI_API_KEY")
    )
    assert env["PCA_RUN_PRODUCT_ENTRY_SMOKE"] == "1"
    assert env["PCA_RUN_FOCUSED_PRODUCT_ENTRY_SMOKE"] == "0"
    assert env["PCA_RUN_OPENAI_PROVIDER_LIVE"] == "0"
    assert env["PYTHONPATH"].split(":") == ["/fresh/src", "/fresh"]
    assert "PYTEST_ADDOPTS" not in env
    assert "PYTEST_PLUGINS" not in env


@pytest.mark.parametrize(
    ("skipped", "exit_code", "expected"), [(False, 0, 0), (True, 0, 1), (False, 1, 1)]
)
def test_parent_uses_separate_collection_execution_processes_and_fails_on_skip(
    tmp_path,
    monkeypatch,
    skipped,
    exit_code,
    expected,
):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/portable_test_scope.json").write_text(json.dumps(_config()))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if "--collect-only" in command:
            output = Path(command[command.index("--portable-collection-output") + 1])
            output.write_text(json.dumps(["tests/unit/test_a.py::test_one"]))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        path = Path(
            next(part.split("=", 1)[1] for part in command if part.startswith("--junitxml="))
        )
        path.write_text(
            '<testsuites><testsuite><testcase classname="tests.unit.test_a" name="test_one">'
            + ('<skipped message="missing dependency"/>' if skipped else "")
            + "</testcase></testsuite></testsuites>"
        )
        return SimpleNamespace(returncode=exit_code)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    scope = tmp_path / "scope.json"
    result = runner.main(
        [
            "--shard-count",
            "1",
            "--scope-output",
            str(scope),
            "--junitxml",
            str(tmp_path / "results.xml"),
        ]
    )
    assert result == expected
    assert len(calls) == 2
    assert "--collect-only" in calls[0][0]
    assert "--collect-only" not in calls[1][0]
    assert "scripts.run_portable_tests" not in calls[1][0]
    assert calls[0][1]["env"] == calls[1][1]["env"]
    report = json.loads(scope.read_text())
    assert report["selected_count"] == 1
    assert report["excluded_count"] == 0
    assert report["skip_count"] == int(skipped)
    assert report["status"] == ("PASS" if not expected else "FAIL")


def test_collection_failure_stops_before_execution(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/portable_test_scope.json").write_text(json.dumps(_config()))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    calls = []

    def failed_collection(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=2, stdout="import failed", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", failed_collection)
    scope = tmp_path / "scope.json"
    assert (
        runner.main(["--scope-output", str(scope), "--junitxml", str(tmp_path / "results.xml")])
        == 1
    )
    assert len(calls) == 1
    assert "Collection failed" in json.loads(scope.read_text())["error"]


def test_collection_plugin_writes_nodeids_without_executing_tests(tmp_path):
    output = tmp_path / "collected.json"
    session = SimpleNamespace(
        config=SimpleNamespace(getoption=lambda name: str(output)),
        items=[SimpleNamespace(nodeid="tests/unit/test_a.py::test_one")],
    )
    runner.pytest_collection_finish(session)
    assert json.loads(output.read_text()) == ["tests/unit/test_a.py::test_one"]


@pytest.mark.parametrize("tag", ["failure", "error", "skipped"])
def test_junit_rejects_failure_error_or_skip_even_when_pytest_reports_zero(tmp_path, tag):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuites><testsuite><testcase classname="tests.unit.test_a" name="test_one">'
        f"<{tag}/></testcase></testsuite></testsuites>"
    )
    result = runner.verify_junit(path, ["tests/unit/test_a.py::test_one"])
    assert not result["junit_complete_and_passed"]
    assert result["missing_nodeids"] == []


def test_junit_detects_deselected_node_even_without_skips(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuites><testsuite><testcase classname="tests.unit.test_a" name="test_one"/>'
        "</testsuite></testsuites>"
    )
    result = runner.verify_junit(
        path,
        [
            "tests/unit/test_a.py::test_one",
            "tests/unit/test_a.py::test_missing",
        ],
    )
    assert result["missing_nodeids"] == ["tests/unit/test_a.py::test_missing"]
    assert result["executed_node_count"] == 1
    assert result["skip_count"] == 0
    assert not result["junit_complete_and_passed"]


def test_junit_preserves_parameter_colons_and_tolerates_additional_subtest_records(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        "<testsuites><testsuite>"
        '<testcase classname="tests.unit.test_a.Example" name="test_one[a::b]"/>'
        '<testcase classname="tests.unit.test_a.Example" name="test_one[a::b] (subtest)"/>'
        "</testsuite></testsuites>"
    )
    result = runner.verify_junit(path, ["tests/unit/test_a.py::Example::test_one[a::b]"])
    assert result["junit_complete_and_passed"]
    assert result["executed_node_count"] == 1
    assert result["junit_testcase_count"] == 2
