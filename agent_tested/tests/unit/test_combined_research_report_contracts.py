from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.reporting.combined_report_contracts import (
    CombinedResearchReportAssemblyContractError,
    CombinedResearchReportAssemblyContractRegistry,
    validate_combined_research_report_assembly_contract_snapshot,
)


class CombinedResearchReportAssemblyContractTests(unittest.TestCase):
    def test_contract_loads_with_fixed_sources_and_safety_boundary(self) -> None:
        registry = CombinedResearchReportAssemblyContractRegistry()
        contract = registry.contract(
            "pca.reporting.claim_ledger_evidence_consumption",
            "0.1.0",
            "pca.reporting.claim_ledger_analysis_result_consumption",
            "0.1.0",
        )
        self.assertEqual(
            contract.contract_id,
            "pca.reporting.combined_research_report_assembly_v1",
        )
        self.assertEqual(len(contract.payload["review_dimensions"]), 12)
        self.assertEqual(
            contract.payload["report_kind"],
            "EVIDENCE_AND_ANALYSIS_RESEARCH_REPORT",
        )
        self.assertEqual(contract.payload["report_status"], "PARTIAL")
        self.assertFalse(
            contract.payload["content_policy"]["cross_source_narrative_generation_allowed"]
        )
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_combined_research_report_assembly_contract_snapshot(snapshot),
            contract.payload,
        )

    def test_unknown_source_capability_is_rejected(self) -> None:
        registry = CombinedResearchReportAssemblyContractRegistry()
        with self.assertRaisesRegex(
            CombinedResearchReportAssemblyContractError,
            "matches both sources",
        ):
            registry.contract(
                "pca.reporting.claim_ledger_evidence_consumption",
                "0.1.0",
                "pca.reporting.unknown",
                "0.1.0",
            )

    def test_semantic_drift_is_rejected_even_when_schema_valid(self) -> None:
        source = (
            Path(__file__).resolve().parents[2]
            / "registry"
            / "reporting"
            / "combined_research_report_assembly_v1.json"
        )
        payload = json.loads(source.read_text(encoding="utf-8"))
        payload["required_sections"][1:3] = reversed(payload["required_sections"][1:3])
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "combined_research_report_assembly_v1.json"
            target.write_text(json.dumps(payload), encoding="utf-8")
            registry = CombinedResearchReportAssemblyContractRegistry(Path(directory))
            with self.assertRaisesRegex(
                CombinedResearchReportAssemblyContractError,
                "scope or ordering policy",
            ):
                registry.contract(
                    "pca.reporting.claim_ledger_evidence_consumption",
                    "0.1.0",
                    "pca.reporting.claim_ledger_analysis_result_consumption",
                    "0.1.0",
                )


if __name__ == "__main__":
    unittest.main()
