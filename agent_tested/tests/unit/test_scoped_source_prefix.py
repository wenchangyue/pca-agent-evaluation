"""Prefix borrowing must avoid journal reads without skipping source validation."""
import pytest

from pca_research_agent.coordinator import scoped_literature_source as source


def test_prefix_isolation_nested_reset_and_verification(tmp_path, monkeypatch):
    calls = []

    def verify(**kwargs):
        calls.append(kwargs)
        return kwargs["budget"]

    monkeypatch.setattr(source, "verified_scoped_source", verify)
    assert source._SOURCE_PREFIX.get() is None
    with source.evidence_source_prefix(root=tmp_path, task_id="a", confirmation={"x": 1}, budget="outer"):
        assert source.load_evidence_question_source(runs_root=tmp_path, task_id="a",
                                                   source_id="scope_source_test") == "outer"
        with pytest.raises(ValueError, match="prefix owner"):
            source.load_evidence_question_source(runs_root=tmp_path, task_id="b", source_id="scope_source_test")
        with pytest.raises(ValueError, match="prefix owner"):
            source.load_evidence_question_source(runs_root=tmp_path / "other", task_id="a",
                                                source_id="scope_source_test")
        with pytest.raises(RuntimeError), source.evidence_source_prefix(
            root=tmp_path, task_id="a", confirmation={}, budget="inner"
        ):
            assert source.load_evidence_question_source(runs_root=tmp_path, task_id="a",
                                                       source_id="scope_source_test") == "inner"
            raise RuntimeError("failure")
        assert source.load_evidence_question_source(runs_root=tmp_path, task_id="a",
                                                   source_id="scope_source_test") == "outer"
    assert source._SOURCE_PREFIX.get() is None
    assert len(calls) == 3
