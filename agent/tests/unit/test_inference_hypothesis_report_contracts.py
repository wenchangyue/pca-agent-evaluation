from __future__ import annotations

import copy
import unittest

from pca_research_agent.reporting.inference_hypothesis_contracts import (
    InferenceHypothesisReportContractError,
    InferenceHypothesisReportContractRegistry,
    validate_inference_hypothesis_report_contract_snapshot,
)


class InferenceHypothesisReportContractTests(unittest.TestCase):
    def test_contract_snapshot_round_trip(self) -> None:
        registry = InferenceHypothesisReportContractRegistry()
        contract = registry.contract()
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_inference_hypothesis_report_contract_snapshot(snapshot),
            contract.payload,
        )
        self.assertEqual(contract.payload["allowed_record_types"], ["INFERENCE", "HYPOTHESIS"])
        self.assertEqual(
            contract.payload["placement_policy"]["SOURCE_BOUND_INFERENCE_AND_HYPOTHESIS"][
                "target_section"
            ],
            "INFERENCE_AND_HYPOTHESIS",
        )

    def test_contract_snapshot_rejects_causal_promotion(self) -> None:
        registry = InferenceHypothesisReportContractRegistry()
        snapshot = registry.snapshot_payload(registry.contract())
        changed = copy.deepcopy(snapshot)
        changed["contract"]["project_safety_policy"]["causal_conclusion_allowed"] = True
        with self.assertRaises(InferenceHypothesisReportContractError):
            validate_inference_hypothesis_report_contract_snapshot(changed)

    def test_contract_snapshot_rejects_hypothesis_validation_change(self) -> None:
        registry = InferenceHypothesisReportContractRegistry()
        snapshot = registry.snapshot_payload(registry.contract())
        changed = copy.deepcopy(snapshot)
        changed["contract"]["project_safety_policy"]["hypothesis_validation_change_allowed"] = True
        with self.assertRaises(InferenceHypothesisReportContractError):
            validate_inference_hypothesis_report_contract_snapshot(changed)

    def test_contract_rejects_unsupported_source(self) -> None:
        with self.assertRaises(InferenceHypothesisReportContractError):
            InferenceHypothesisReportContractRegistry().contract(
                "pca.claim_ledger.evidence_admission",
                "0.1.0",
            )


if __name__ == "__main__":
    unittest.main()
