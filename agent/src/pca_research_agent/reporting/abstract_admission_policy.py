"""Explicit task-bound qualitative policy; absence retains historical quantity gates."""

QUALITATIVE_POLICY = "QUALITATIVE_SOURCE_CLASSIFICATION_V1"
QUANTITATIVE_POLICY = "QUANTITY_REQUIRED_V1"


def qualitative_policy():
    return {"contract": QUALITATIVE_POLICY, "quantity_audit_retained": True,
            "magnitude_claim_authorized": False, "target_claim_asserted": False,
            "causal_conclusion_authorized": False, "mechanism_established": False,
            "numerical_claim_policy": QUANTITATIVE_POLICY}


def permits_qualitative(scope):
    policy = scope.get("admission_policy")
    if policy is None:
        if scope.get("schema_version") == "0.3.0":
            raise ValueError("Qualitative scope is missing its admission policy")
        return False
    if scope.get("schema_version") != "0.3.0" or policy != qualitative_policy():
        raise ValueError("Invalid qualitative source-classification policy")
    return True
