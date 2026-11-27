from pca_research_agent.coordinator.task_query_planning import query_coverage_diagnostic


def inspect(query):
    return query_coverage_diagnostic(query, gene="SPOP", disease_terms=["prostate cancer"])


def test_treatment_requirement_is_visible_without_changing_query():
    result = inspect('SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract] AND '
                     '("Prostatectomy"[MeSH Terms] OR "radical prostatectomy"[Title/Abstract])')
    assert result["mandatory_non_anchor_groups"] == [[
        {"term": "Prostatectomy", "field": "MeSH Terms"},
        {"term": "radical prostatectomy", "field": "Title/Abstract"},
    ]]
    assert not result["automatic_retry_authorized"]
    assert not result["scientific_completeness_assessed"]


def test_broad_query_is_not_declared_complete():
    result = inspect('SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract]')
    assert result["mandatory_non_anchor_groups"] == []
    assert result["status"] == "COVERAGE_NOT_ASSESSED"


def test_optional_qualifier_is_not_called_mandatory():
    result = inspect('SPOP[Title/Abstract] AND ("prostate cancer"[Title/Abstract] OR '
                     '("prostate cancer"[Title/Abstract] AND recurrence[Title/Abstract]))')
    assert result["mandatory_non_anchor_groups"] == []
