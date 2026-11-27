from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.reporting.claim_ledger_contracts import (
    ClaimLedgerReportContractError,
    ClaimLedgerReportContractRegistry,
    validate_claim_ledger_report_contract_snapshot,
)


class ClaimLedgerReportContractTests(unittest.TestCase):
    def test_registered_contract_and_snapshot_are_hash_bound(self) -> None:
        registry = ClaimLedgerReportContractRegistry()
        contract = registry.contract(
            "pca.claim_ledger.evidence_admission",
            "0.1.0",
        )
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_claim_ledger_report_contract_snapshot(snapshot),
            contract.payload,
        )
        tampered = json.loads(json.dumps(snapshot))
        tampered["contract"]["project_safety_policy"][
            "source_statement_rewrite_allowed"
        ] = True
        with self.assertRaises(ClaimLedgerReportContractError):
            validate_claim_ledger_report_contract_snapshot(tampered)

    def test_unknown_source_and_unsafe_registry_fail_closed(self) -> None:
        with self.assertRaises(ClaimLedgerReportContractError):
            ClaimLedgerReportContractRegistry().contract(
                "pca.reporting.unknown",
                "0.1.0",
            )
        source = Path(
            "registry/reporting/claim_ledger_consumption_v1.json"
        )
        payload = json.loads(source.read_text())
        payload["project_safety_policy"][
            "whole_report_generation_allowed"
        ] = True
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "claim_ledger_consumption_v1.json").write_text(
                json.dumps(payload)
            )
            with self.assertRaises(ClaimLedgerReportContractError):
                ClaimLedgerReportContractRegistry(root).contract(
                    "pca.claim_ledger.evidence_admission",
                    "0.1.0",
                )

    def test_report_placement_policy_cannot_drift(self) -> None:
        source = Path(
            "registry/reporting/claim_ledger_consumption_v1.json"
        )
        payload = json.loads(source.read_text())
        payload["placement_policy"]["SOURCE_EVIDENCE"][
            "UNCERTAINTY_STATEMENT_ONLY"
        ]["target_section"] = "EVIDENCE_SYNTHESIS"
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "claim_ledger_consumption_v1.json").write_text(
                json.dumps(payload)
            )
            with self.assertRaisesRegex(
                ClaimLedgerReportContractError,
                "placement policy",
            ):
                ClaimLedgerReportContractRegistry(root).contract(
                    "pca.claim_ledger.evidence_admission",
                    "0.1.0",
                )


if __name__ == "__main__":
    unittest.main()
