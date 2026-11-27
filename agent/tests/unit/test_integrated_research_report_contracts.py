from __future__ import annotations

import copy
import unittest

from pca_research_agent.reporting.integrated_report_contracts import (
    IntegratedResearchReportAssemblyContractError,
    IntegratedResearchReportAssemblyContractRegistry,
    validate_integrated_research_report_assembly_contract_snapshot,
)


class IntegratedResearchReportAssemblyContractTests(unittest.TestCase):
    def test_contract_loads_with_fixed_sources_and_partial_boundary(self) -> None:
        registry = IntegratedResearchReportAssemblyContractRegistry()
        contract = registry.contract()
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_integrated_research_report_assembly_contract_snapshot(snapshot),
            contract.payload,
        )
        self.assertEqual(contract.payload["report_status"], "PARTIAL")
        self.assertEqual(
            [item["capability_id"] for item in contract.payload["source_capabilities"]],
            [
                "pca.reporting.combined_research_report_assembly",
                "pca.reporting.claim_ledger_inference_hypothesis_consumption",
            ],
        )

    def test_contract_snapshot_rejects_complete_report_permission(self) -> None:
        registry = IntegratedResearchReportAssemblyContractRegistry()
        snapshot = registry.snapshot_payload(registry.contract())
        changed = copy.deepcopy(snapshot)
        changed["contract"]["project_safety_policy"][
            "complete_research_report_generation_allowed"
        ] = True
        with self.assertRaises(IntegratedResearchReportAssemblyContractError):
            validate_integrated_research_report_assembly_contract_snapshot(changed)

    def test_contract_snapshot_rejects_causal_permission(self) -> None:
        registry = IntegratedResearchReportAssemblyContractRegistry()
        snapshot = registry.snapshot_payload(registry.contract())
        changed = copy.deepcopy(snapshot)
        changed["contract"]["project_safety_policy"]["causal_conclusion_allowed"] = True
        with self.assertRaises(IntegratedResearchReportAssemblyContractError):
            validate_integrated_research_report_assembly_contract_snapshot(changed)

    def test_contract_rejects_unsupported_source(self) -> None:
        with self.assertRaises(IntegratedResearchReportAssemblyContractError):
            IntegratedResearchReportAssemblyContractRegistry().contract(
                "pca.reporting.research_report_assembly",
                "0.1.0",
                "pca.reporting.claim_ledger_inference_hypothesis_consumption",
                "0.1.0",
            )


if __name__ == "__main__":
    unittest.main()
