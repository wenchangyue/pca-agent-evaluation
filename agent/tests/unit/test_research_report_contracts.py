from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.reporting.research_report_contracts import (
    ResearchReportAssemblyContractError,
    ResearchReportAssemblyContractRegistry,
    validate_research_report_assembly_contract_snapshot,
)


class ResearchReportAssemblyContractTests(unittest.TestCase):
    def test_registered_contract_and_snapshot_are_hash_bound(self) -> None:
        registry = ResearchReportAssemblyContractRegistry()
        contract = registry.contract(
            "pca.reporting.claim_ledger_evidence_consumption",
            "0.1.0",
        )
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_research_report_assembly_contract_snapshot(snapshot),
            contract.payload,
        )
        tampered = json.loads(json.dumps(snapshot))
        tampered["contract"]["project_safety_policy"][
            "research_task_completion_allowed"
        ] = True
        with self.assertRaises(ResearchReportAssemblyContractError):
            validate_research_report_assembly_contract_snapshot(tampered)

    def test_unknown_source_and_unsafe_registry_fail_closed(self) -> None:
        with self.assertRaises(ResearchReportAssemblyContractError):
            ResearchReportAssemblyContractRegistry().contract(
                "pca.reporting.unknown",
                "0.1.0",
            )
        source = Path("registry/reporting/research_report_assembly_v1.json")
        payload = json.loads(source.read_text())
        payload["content_policy"]["cross_claim_narrative_generation_allowed"] = True
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "research_report_assembly_v1.json").write_text(
                json.dumps(payload)
            )
            with self.assertRaises(ResearchReportAssemblyContractError):
                ResearchReportAssemblyContractRegistry(root).contract(
                    "pca.reporting.claim_ledger_evidence_consumption",
                    "0.1.0",
                )

    def test_section_and_branch_policy_cannot_drift(self) -> None:
        source = Path("registry/reporting/research_report_assembly_v1.json")
        payload = json.loads(source.read_text())
        payload["required_sections"][1:3] = reversed(
            payload["required_sections"][1:3]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "research_report_assembly_v1.json").write_text(
                json.dumps(payload)
            )
            with self.assertRaisesRegex(
                ResearchReportAssemblyContractError,
                "scope or ordering",
            ):
                ResearchReportAssemblyContractRegistry(root).contract(
                    "pca.reporting.claim_ledger_evidence_consumption",
                    "0.1.0",
                )


if __name__ == "__main__":
    unittest.main()
