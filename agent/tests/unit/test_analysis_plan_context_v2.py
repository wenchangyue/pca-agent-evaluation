from __future__ import annotations

import pytest

from pca_research_agent.analysis.spop_erg import (
    AnalysisWorkflowError as SpopWorkflowError,
)
from pca_research_agent.analysis.spop_erg import (
    _validate_plan_context as validate_spop_context,
)
from pca_research_agent.analysis.tp53_pfs import (
    AnalysisWorkflowError as Tp53WorkflowError,
)
from pca_research_agent.analysis.tp53_pfs import (
    _validate_plan_context as validate_tp53_context,
)


def _legacy() -> dict[str, object]:
    return {
        "plan_id": "plan_0123456789abcdef",
        "plan_version": "1",
        "work_node_id": "work_0123456789abcdef",
        "question_node_id": "question_1",
        "capability_id": "pca.test.synthetic",
        "capability_version": "0.1.0",
    }


def _v2() -> dict[str, object]:
    return {
        "plan_context_version": "2.0.0",
        **_legacy(),
        "attempt_id": "attempt_0123456789abcdef",
        "attempt_number": 1,
        "execution_release_id": "execution_release_0123456789abcdef",
        "execution_release_sha256": "1" * 64,
        "delivery_scope_contract_id": (
            "delivery_scope_contract_0123456789abcdef"
        ),
        "input_disposition_id": "input_disposition_0123456789abcdef",
    }


@pytest.mark.parametrize(
    ("validator", "error_type"),
    (
        (validate_spop_context, SpopWorkflowError),
        (validate_tp53_context, Tp53WorkflowError),
    ),
)
def test_analysis_adapter_preserves_exact_legacy_and_v2_context(
    validator: object,
    error_type: type[Exception],
) -> None:
    validate = validator  # keep the parametrized callable readable below
    assert callable(validate)

    assert validate(_legacy()) == _legacy()
    assert validate(_v2()) == _v2()

    with pytest.raises(error_type, match="exact six-field"):
        validate(_legacy() | {"unexpected": "field"})
    with pytest.raises(error_type, match="exact attempt-bound"):
        invalid = _v2()
        invalid.pop("execution_release_sha256")
        validate(invalid)
    with pytest.raises(error_type, match="positive integer"):
        validate(_v2() | {"attempt_number": "1"})
