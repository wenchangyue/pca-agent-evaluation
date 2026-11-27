from __future__ import annotations

import copy
import unittest

from pca_research_agent.reporting.analysis_result_contracts import (
    AnalysisResultReportContractError,
    AnalysisResultReportContractRegistry,
    validate_analysis_result_report_contract_snapshot,
)


class AnalysisResultReportContractTests(unittest.TestCase):
    def test_contract_snapshot_round_trip(self) -> None:
        registry = AnalysisResultReportContractRegistry()
        contract = registry.contract()
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_analysis_result_report_contract_snapshot(snapshot),
            contract.payload,
        )
        self.assertEqual(contract.payload["allowed_record_type"], "ANALYSIS_RESULT")
        self.assertEqual(
            contract.payload["placement_policy"]
            ["ANALYSIS_RESULT_WITH_LIMITATIONS"]["target_section"],
            "ANALYSIS_RESULTS",
        )

    def test_contract_snapshot_rejects_role_promotion(self) -> None:
        registry = AnalysisResultReportContractRegistry()
        snapshot = registry.snapshot_payload(registry.contract())
        changed = copy.deepcopy(snapshot)
        changed["contract"]["project_safety_policy"][
            "secondary_result_promotion_allowed"
        ] = True
        with self.assertRaises(AnalysisResultReportContractError):
            validate_analysis_result_report_contract_snapshot(changed)

    def test_contract_rejects_unsupported_source(self) -> None:
        with self.assertRaises(AnalysisResultReportContractError):
            AnalysisResultReportContractRegistry().contract(
                "pca.claim_ledger.evidence_admission",
                "0.1.0",
            )


if __name__ == "__main__":
    unittest.main()
