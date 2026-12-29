"""Credential normalization and private scope-file creation boundaries."""

import importlib
import json
import os
import stat

import pytest

from pca_research_agent.analysis.reporting import _write_private as _report_write
from pca_research_agent.analysis.review import _write_private as _review_write
from pca_research_agent.decomposition.store import _write_private as _decomposition_write
from pca_research_agent.runtime import store_primitives
from pca_research_agent.runtime.store_primitives import (
    SENSITIVE_FIELD_NAMES_V1,
    reject_sensitive_json_fields,
)
from pca_research_agent.task_completion.coverage import _reject_credentials
from pca_research_agent.task_completion.store import _reject_credentials as _scope_scan
from pca_research_agent.task_completion.store import _write_private
from pca_research_agent.updates.lifelines_profile import _write_private as _profile_write


def _shared(content):
    reject_sensitive_json_fields(
        content, error_type=ValueError, invalid_json_message="invalid",
        sensitive_field_message="sensitive", nesting_message="nesting",
    )


@pytest.mark.parametrize("name", SENSITIVE_FIELD_NAMES_V1)
@pytest.mark.parametrize("scanner", [_shared, _reject_credentials, _scope_scan])
def test_sensitive_key_spellings_at_nested_depth(name, scanner):
    for spelling in {name, name.upper(), name.replace("_", "-"),
                     name.upper().replace("_", "-")}:
        with pytest.raises((ValueError, RuntimeError)):
            scanner(json.dumps({"records": [{spelling: "synthetic-value"}]}).encode())


@pytest.mark.parametrize("scanner", [_shared, _reject_credentials, _scope_scan])
def test_scanners_agree_on_invalid_deep_and_safe_inputs(scanner):
    scanner(b'{"token_count": 0, "records": [{"provenance": "safe"}]}')
    for content in (b"not-json", b"[" * 2000 + b"0" + b"]" * 2000):
        with pytest.raises((ValueError, RuntimeError)):
            scanner(content)


@pytest.mark.parametrize("writer", [
    _write_private, _report_write, _review_write, _decomposition_write, _profile_write,
    *[getattr(importlib.import_module("pca_research_agent." + module), function)
      for module, function in [
          ("analysis.spop_erg", "_write_private"),
          ("evidence.artifacts", "_write_private_file"),
          ("evidence.claim_direction", "_write_private"),
          ("evidence.evidence_appraisal", "_write_private"),
          ("evidence.explicit_claim", "_write_private"),
          ("evidence.full_text", "_write_private"),
          ("evidence.method_materials", "_write_private"),
          ("evidence.relevance", "_write_private_file"),
          ("planning.evidence_completion_import", "_write_private"),
          ("planning.focus_store", "_write_private"),
          ("planning.replan_authoring", "_write_private"),
          ("planning.runtime", "_write_private"),
          ("planning.store", "_write_private"),
          ("providers.openai_responses", "_write_private_file"),
          ("evidence.appraisal_dossier", "_write_private"),
          ("evidence.domain_appraisal", "_write_private"),
          ("evidence.external_appraisal_import", "_write_private"),
          ("task_completion.approval", "_write_private"),
      ]],
])
def test_scope_writer_is_private_exclusive_and_does_not_follow_symlinks(tmp_path, writer):
    target = tmp_path / "scope.json"
    writer(target, b"original")
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        writer(target, b"replacement")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        writer(link, b"replacement")
    assert target.read_bytes() == b"original"


@pytest.mark.parametrize("replace_path", [False, True])
def test_cleanup_removes_only_its_own_partial_file(tmp_path, monkeypatch, replace_path):
    target = tmp_path / "partial.json"

    def fail(descriptor):
        if replace_path:
            target.rename(tmp_path / "original.json")
            target.write_bytes(b"replacement")
        raise OSError("synthetic fsync failure")

    monkeypatch.setattr(store_primitives.os, "fsync", fail)
    with pytest.raises(OSError, match="synthetic fsync failure"):
        store_primitives.write_private(target, b"partial", cleanup_on_error=True)
    if replace_path:
        assert target.read_bytes() == b"replacement"
    else:
        assert not target.exists()


def test_coverage_replay_and_update_error_contracts(tmp_path):
    from pca_research_agent.task_completion.coverage import (
        ExecutionCoverageEpochError,
        _write_private_bytes,
    )
    from pca_research_agent.updates.store import CandidateUpdateStoreError
    from pca_research_agent.updates.store import _write_private as update_write

    target = tmp_path / "coverage.json"
    _write_private_bytes(target, b"original")
    _write_private_bytes(target, b"original")
    with pytest.raises(ExecutionCoverageEpochError):
        _write_private_bytes(target, b"different")
    with pytest.raises(CandidateUpdateStoreError):
        update_write(target, b"different")
    assert target.read_bytes() == b"original"


@pytest.mark.parametrize("operation", ["fchmod", "fdopen", "fsync"])
def test_private_writer_closes_descriptor_on_failure(tmp_path, monkeypatch, operation):
    descriptors = []
    real_open = os.open

    def capture(*args, **kwargs):
        descriptor = real_open(*args, **kwargs)
        descriptors.append(descriptor)
        return descriptor

    def fail(*args, **kwargs):
        raise OSError("synthetic failure")

    monkeypatch.setattr(store_primitives.os, "open", capture)
    monkeypatch.setattr(store_primitives.os, operation, fail)
    target = tmp_path / "failure.json"
    with pytest.raises(OSError, match="synthetic failure"):
        store_primitives.write_private(target, b"synthetic")
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
