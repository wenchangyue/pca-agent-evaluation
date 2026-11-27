from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from pca_research_agent.evidence.domain_adjudication import (
    DomainAdjudicationError,
    _adjudication_contracts_from_snapshot,
)
from pca_research_agent.evidence.domain_adjudication_contracts import (
    DomainAdjudicationContractError,
    DomainAdjudicationContractRegistry,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MATERIAL_SHA256 = (
    "852bb266aaeb78c76504d0f8607d898c9d617aed5a47265d870607513a9985ec"
)


class DomainAdjudicationContractRegistryTests(unittest.TestCase):
    def test_official_contract_has_eight_ordered_metadata_only_scopes(
        self,
    ) -> None:
        registry = DomainAdjudicationContractRegistry()
        contract = registry.contract(
            "pca.method.robins_e_2024",
            "0.1.0",
            MATERIAL_SHA256,
        )
        scopes = contract.payload["method_scopes"]

        self.assertEqual(
            [item["scope_id"] for item in scopes],
            [
                "ROBINS_E_D1",
                "ROBINS_E_D2",
                "ROBINS_E_D3",
                "ROBINS_E_D4",
                "ROBINS_E_D5",
                "ROBINS_E_D6",
                "ROBINS_E_D7",
                "ROBINS_E_OVERALL",
            ],
        )
        self.assertEqual(
            (scopes[-1]["page_start"], scopes[-1]["page_end"]),
            (63, 65),
        )
        serialized = json.dumps(contract.payload)
        for forbidden in (
            "Signalling question",
            "Low risk of bias if",
            "Very high risk of bias if",
        ):
            self.assertNotIn(forbidden, serialized)

    def test_material_hash_and_snapshot_tampering_fail_closed(self) -> None:
        registry = DomainAdjudicationContractRegistry()
        with self.assertRaisesRegex(
            DomainAdjudicationContractError,
            "material SHA-256",
        ):
            registry.contract(
                "pca.method.robins_e_2024",
                "0.1.0",
                "0" * 64,
            )
        contract = registry.contract(
            "pca.method.robins_e_2024",
            "0.1.0",
            MATERIAL_SHA256,
        )
        snapshot = registry.snapshot_payload((contract,))
        _adjudication_contracts_from_snapshot(snapshot)
        tampered = deepcopy(snapshot)
        tampered["snapshot_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            DomainAdjudicationError,
            "snapshot SHA-256",
        ):
            _adjudication_contracts_from_snapshot(tampered)

    def test_duplicate_or_overlapping_scope_contract_fails(self) -> None:
        source = json.loads(
            (
                PROJECT_ROOT
                / "registry"
                / "domain_adjudication"
                / "robins_e_2024.json"
            ).read_text(encoding="utf-8")
        )
        cases = []
        duplicate = deepcopy(source)
        duplicate["method_scopes"][1]["scope_id"] = "ROBINS_E_D1"
        cases.append(duplicate)
        overlapping = deepcopy(source)
        overlapping["method_scopes"][1]["page_start"] = 28
        cases.append(overlapping)
        for index, payload in enumerate(cases):
            with (
                self.subTest(case=index),
                tempfile.TemporaryDirectory() as temp_dir,
            ):
                directory = Path(temp_dir)
                (directory / "contract.json").write_text(
                    json.dumps(payload),
                    encoding="utf-8",
                )
                with self.assertRaises(
                    DomainAdjudicationContractError
                ):
                    DomainAdjudicationContractRegistry(directory)


if __name__ == "__main__":
    unittest.main()
