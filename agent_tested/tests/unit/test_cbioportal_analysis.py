from __future__ import annotations

import json
import unittest
from collections.abc import Mapping
from typing import Any

from pca_research_agent.analysis.cbioportal import CbioPortalAdapter
from pca_research_agent.analysis.spop_erg import (
    AnalysisWorkflowError,
    SpopErgWorkflowConfig,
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
    def __init__(self, *, first_study_status: int = 200) -> None:
        self.first_study_status = first_study_status
        self.study_calls = 0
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
        self.spop_gene = {
            "entrezGeneId": 8405,
            "hugoGeneSymbol": "SPOP",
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
                "entrezGeneId": 8405,
                "mutationType": "Missense_Mutation",
            }
        ]
        self.structural_variants = [
            {
                "studyId": "prad_tcga_pan_can_atlas_2018",
                "molecularProfileId": ("prad_tcga_pan_can_atlas_2018_structural_variants"),
                "sampleId": "S3",
                "patientId": "P3",
                "site1EntrezGeneId": 2078,
                "site1HugoSymbol": "ERG",
                "site2EntrezGeneId": 7113,
                "site2HugoSymbol": "TMPRSS2",
                "svStatus": "SOMATIC",
            }
        ]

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
            self.study_calls += 1
            if self.study_calls == 1 and self.first_study_status != 200:
                return _Response({"message": "retry"}, self.first_study_status)
            return _Response(self.study)
        if url.endswith("/studies/prad_tcga_pan_can_atlas_2018/samples"):
            return _Response(self.samples)
        if url.endswith("/genes/SPOP"):
            return _Response(self.spop_gene)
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
        raise AssertionError(f"Unexpected POST {url}")


def _fetch(client: _Client):
    return CbioPortalAdapter(
        client=client,
        max_attempts=2,
        enforce_backoff=False,
    ).fetch_spop_erg_slice(
        study_id="prad_tcga_pan_can_atlas_2018",
        mutation_profile_id="prad_tcga_pan_can_atlas_2018_mutations",
        structural_variant_profile_id=("prad_tcga_pan_can_atlas_2018_structural_variants"),
        sequenced_sample_list_id="prad_tcga_pan_can_atlas_2018_sequenced",
    )


class CbioPortalAnalysisTests(unittest.TestCase):
    def test_minimal_slice_validates_and_builds_one_row_per_patient(self) -> None:
        cohort = _fetch(_Client())
        rows, checks = _validate_and_transform(cohort, SpopErgWorkflowConfig())
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(row["spop_mutant"] for row in rows), 1)
        self.assertEqual(sum(row["erg_sv_positive"] for row in rows), 1)
        self.assertEqual({item.severity.value for item in checks}, {"PASS"})

    def test_adapter_retries_transient_study_failure(self) -> None:
        client = _Client(first_study_status=503)
        cohort = _fetch(client)
        self.assertEqual(cohort.study["cancerTypeId"], "prad")
        self.assertEqual(client.study_calls, 2)
        self.assertEqual(cohort.calls[0].attempts, 2)

    def test_wrong_cancer_type_fails_closed(self) -> None:
        client = _Client()
        client.study["cancerTypeId"] = "brca"
        with self.assertRaisesRegex(AnalysisWorkflowError, "cancer_type mismatch"):
            _validate_and_transform(_fetch(client), SpopErgWorkflowConfig())

    def test_duplicate_patient_fails_independence_gate(self) -> None:
        client = _Client()
        client.samples[1]["patientId"] = "P1"
        with self.assertRaisesRegex(AnalysisWorkflowError, "one sample per patient"):
            _validate_and_transform(_fetch(client), SpopErgWorkflowConfig())

    def test_wrong_gene_identity_fails_closed(self) -> None:
        client = _Client()
        client.spop_gene["entrezGeneId"] = 999
        with self.assertRaisesRegex(AnalysisWorkflowError, "SPOP_entrez mismatch"):
            _validate_and_transform(_fetch(client), SpopErgWorkflowConfig())

    def test_non_protein_altering_spop_record_is_rejected(self) -> None:
        client = _Client()
        client.mutations[0]["mutationType"] = "Silent"
        with self.assertRaisesRegex(AnalysisWorkflowError, "non-protein-altering"):
            _validate_and_transform(_fetch(client), SpopErgWorkflowConfig())

    def test_non_erg_structural_variant_is_rejected(self) -> None:
        client = _Client()
        client.structural_variants[0]["site1EntrezGeneId"] = 1
        with self.assertRaisesRegex(AnalysisWorkflowError, "does not involve ERG"):
            _validate_and_transform(_fetch(client), SpopErgWorkflowConfig())


if __name__ == "__main__":
    unittest.main()
