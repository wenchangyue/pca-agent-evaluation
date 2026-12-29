from __future__ import annotations

import json
import unittest
from collections.abc import Mapping
from typing import Any

from pca_research_agent.analysis.cbioportal import CbioPortalAdapter
from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError
from pca_research_agent.analysis.tp53_pfs import (
    Tp53PfsWorkflowConfig,
    _validate_and_transform,
)


class _Response:
    def __init__(self, payload: object, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.content = json.dumps(payload).encode()

    def json(self) -> object:
        return self._payload


class _Client:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Mapping[str, Any] | None]] = []
        self.study = {
            "studyId": "prad_tcga_pan_can_atlas_2018",
            "cancerTypeId": "prad",
            "name": "Prostate Adenocarcinoma (TCGA, PanCancer Atlas)",
            "publicStudy": True,
            "allSampleCount": 4,
            "importDate": "2026-01-01 00:00:00",
            "referenceGenome": "hg19",
        }
        self.samples = [
            {
                "studyId": "prad_tcga_pan_can_atlas_2018",
                "sampleId": f"S{i}",
                "patientId": f"P{i}",
                "sampleType": "Primary Solid Tumor",
            }
            for i in range(1, 5)
        ]
        self.tp53_gene = {
            "entrezGeneId": 7157,
            "hugoGeneSymbol": "TP53",
            "type": "protein-coding",
        }
        self.erg_gene = {
            "entrezGeneId": 2078,
            "hugoGeneSymbol": "ERG",
            "type": "protein-coding",
        }
        self.mutations = [
            {
                "studyId": "prad_tcga_pan_can_atlas_2018",
                "molecularProfileId": "prad_tcga_pan_can_atlas_2018_mutations",
                "sampleId": "S1",
                "patientId": "P1",
                "entrezGeneId": 7157,
                "mutationType": "Missense_Mutation",
            },
            {
                "studyId": "prad_tcga_pan_can_atlas_2018",
                "molecularProfileId": "prad_tcga_pan_can_atlas_2018_mutations",
                "sampleId": "S2",
                "patientId": "P2",
                "entrezGeneId": 7157,
                "mutationType": "Nonsense_Mutation",
            },
        ]
        self.structural_variants = [
            {
                "studyId": "prad_tcga_pan_can_atlas_2018",
                "molecularProfileId": (
                    "prad_tcga_pan_can_atlas_2018_structural_variants"
                ),
                "sampleId": "S3",
                "patientId": "P3",
                "site1EntrezGeneId": 2078,
                "site1HugoSymbol": "ERG",
                "site2EntrezGeneId": 7113,
                "site2HugoSymbol": "TMPRSS2",
                "svStatus": "SOMATIC",
            }
        ]
        self.clinical = []
        for index in range(1, 5):
            values = {
                "PFS_MONTHS": str(index * 10),
                "PFS_STATUS": (
                    "1:PROGRESSION" if index in {1, 3} else "0:CENSORED"
                ),
                "AGE": str(50 + index),
                "PATH_T_STAGE": "T3A" if index in {1, 3} else "T2C",
            }
            for attribute_id, value in values.items():
                self.clinical.append(
                    {
                        "patientId": f"P{index}",
                        "studyId": "prad_tcga_pan_can_atlas_2018",
                        "patientAttribute": True,
                        "clinicalAttributeId": attribute_id,
                        "value": value,
                    }
                )

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        timeout: float,
    ) -> _Response:
        del timeout
        self.calls.append(("GET", url, params))
        if url.endswith("/studies/prad_tcga_pan_can_atlas_2018"):
            return _Response(self.study)
        if url.endswith("/studies/prad_tcga_pan_can_atlas_2018/samples"):
            return _Response(self.samples)
        if url.endswith(
            "/sample-lists/prad_tcga_pan_can_atlas_2018_sequenced/sample-ids"
        ):
            return _Response(["S1", "S2", "S3", "S4"])
        if url.endswith("/genes/TP53"):
            return _Response(self.tp53_gene)
        if url.endswith("/genes/ERG"):
            return _Response(self.erg_gene)
        if url.endswith("/mutations"):
            return _Response(self.mutations)
        raise AssertionError(f"Unexpected GET {url}")

    def post(
        self,
        url: str,
        *,
        json: Mapping[str, Any],
        timeout: float,
    ) -> _Response:
        del timeout
        self.calls.append(("POST", url, json))
        if url.endswith("/structural-variant/fetch"):
            return _Response(self.structural_variants)
        if "/clinical-data/fetch?" in url:
            self.assert_clinical_filter(json)
            return _Response(self.clinical)
        raise AssertionError(f"Unexpected POST {url}")

    @staticmethod
    def assert_clinical_filter(payload: Mapping[str, Any]) -> None:
        if set(payload["ids"]) != {"P1", "P2", "P3", "P4"}:
            raise AssertionError("Clinical request did not use the selected patients")
        if set(payload["attributeIds"]) != {
            "PFS_MONTHS",
            "PFS_STATUS",
            "AGE",
            "PATH_T_STAGE",
        }:
            raise AssertionError("Clinical request was not a minimal attribute slice")


def _fetch(client: _Client):
    return CbioPortalAdapter(
        client=client,
        enforce_backoff=False,
    ).fetch_tp53_pfs_slice(
        study_id="prad_tcga_pan_can_atlas_2018",
        mutation_profile_id="prad_tcga_pan_can_atlas_2018_mutations",
        structural_variant_profile_id=(
            "prad_tcga_pan_can_atlas_2018_structural_variants"
        ),
        sequenced_sample_list_id="prad_tcga_pan_can_atlas_2018_sequenced",
    )


class Tp53PfsAnalysisTests(unittest.TestCase):
    def test_minimal_survival_slice_builds_one_row_per_patient(self) -> None:
        rows, checks = _validate_and_transform(
            _fetch(_Client()),
            Tp53PfsWorkflowConfig(),
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(row["tp53_mutant"] for row in rows), 2)
        self.assertEqual(sum(row["pfs_event"] for row in rows), 2)
        self.assertEqual(sum(row["erg_sv_positive"] for row in rows), 1)
        self.assertEqual({item.severity.value for item in checks}, {"PASS"})

    def test_adapter_requests_only_registered_clinical_attributes(self) -> None:
        client = _Client()
        _fetch(client)
        clinical_calls = [
            item for item in client.calls if "/clinical-data/fetch?" in item[1]
        ]
        self.assertEqual(len(clinical_calls), 1)
        self.assertEqual(
            set(clinical_calls[0][2]["attributeIds"]),
            {"PFS_MONTHS", "PFS_STATUS", "AGE", "PATH_T_STAGE"},
        )

    def test_duplicate_patient_fails_independence_gate(self) -> None:
        client = _Client()
        cohort = _fetch(client)
        cohort.samples[1]["patientId"] = "P1"
        with self.assertRaisesRegex(AnalysisWorkflowError, "one sample per patient"):
            _validate_and_transform(cohort, Tp53PfsWorkflowConfig())

    def test_non_protein_altering_tp53_record_is_rejected(self) -> None:
        client = _Client()
        client.mutations[0]["mutationType"] = "Silent"
        with self.assertRaisesRegex(AnalysisWorkflowError, "non-protein-altering"):
            _validate_and_transform(_fetch(client), Tp53PfsWorkflowConfig())

    def test_unknown_pfs_code_is_rejected(self) -> None:
        client = _Client()
        record = next(
            item
            for item in client.clinical
            if item["patientId"] == "P1"
            and item["clinicalAttributeId"] == "PFS_STATUS"
        )
        record["value"] = "DEAD"
        with self.assertRaisesRegex(AnalysisWorkflowError, "Unexpected PFS_STATUS"):
            _validate_and_transform(_fetch(client), Tp53PfsWorkflowConfig())

    def test_missing_path_stage_is_warning_not_primary_endpoint_failure(self) -> None:
        client = _Client()
        client.clinical = [
            item
            for item in client.clinical
            if not (
                item["patientId"] == "P4"
                and item["clinicalAttributeId"] == "PATH_T_STAGE"
            )
        ]
        rows, checks = _validate_and_transform(
            _fetch(client),
            Tp53PfsWorkflowConfig(),
        )
        self.assertEqual(rows[3]["path_t_stage"], "")
        path_check = next(
            item for item in checks if item.validation_id == "path_t_stage_missingness"
        )
        self.assertEqual(path_check.severity.value, "WARNING")


if __name__ == "__main__":
    unittest.main()
