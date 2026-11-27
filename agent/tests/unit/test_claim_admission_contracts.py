from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pca_research_agent.evidence.claim_admission_contracts import (
    ClaimAdmissionContractError,
    ClaimAdmissionContractRegistry,
    validate_claim_admission_contract_snapshot,
)


class ClaimAdmissionContractTests(unittest.TestCase):
    def test_registered_contract_and_snapshot_are_hash_bound(self) -> None:
        registry = ClaimAdmissionContractRegistry()
        contract = registry.contract(
            "pca.evidence.grade_certainty_assessment",
            "0.1.0",
        )
        snapshot = registry.snapshot_payload(contract)
        self.assertEqual(
            validate_claim_admission_contract_snapshot(snapshot),
            contract.payload,
        )
        tampered = json.loads(json.dumps(snapshot))
        tampered["contract"]["project_safety_policy"][
            "causal_conclusion_allowed"
        ] = True
        with self.assertRaises(ClaimAdmissionContractError):
            validate_claim_admission_contract_snapshot(tampered)

    def test_unknown_source_and_unsafe_registry_fail_closed(self) -> None:
        with self.assertRaises(ClaimAdmissionContractError):
            ClaimAdmissionContractRegistry().contract(
                "pca.evidence.unknown",
                "0.1.0",
            )
        source = Path("registry/claim_ledger/admission_v1.json")
        payload = json.loads(source.read_text())
        payload["project_safety_policy"][
            "automatic_researcher_approval_allowed"
        ] = True
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "admission_v1.json").write_text(json.dumps(payload))
            with self.assertRaises(ClaimAdmissionContractError):
                ClaimAdmissionContractRegistry(root).contract(
                    "pca.evidence.grade_certainty_assessment",
                    "0.1.0",
                )
