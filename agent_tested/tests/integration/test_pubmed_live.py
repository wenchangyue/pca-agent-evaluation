from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.citation_models import CitationVerificationStatus
from pca_research_agent.evidence.citations import PubMedCitationVerifier
from pca_research_agent.evidence.models import (
    EvidenceManifestStatus,
    PubMedSearchRequest,
)
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter


@unittest.skipUnless(
    os.getenv("NCBI_EMAIL"),
    "NCBI_EMAIL is required for the policy-compliant live PubMed smoke test",
)
class PubMedLiveIntegrationTests(unittest.TestCase):
    def test_live_pubmed_search_and_summary(self) -> None:
        with TemporaryDirectory() as temp_directory:
            store = EvidenceArtifactStore(Path(temp_directory) / "runs")
            manifest = PubMedEUtilitiesAdapter().search(
                PubMedSearchRequest(
                    query='"prostate cancer"[Title/Abstract]',
                    retmax=1,
                    sort="pub_date",
                ),
                artifact_store=store,
                task_id="live-pubmed-smoke",
            )
            self.assertIn(
                manifest.status,
                {EvidenceManifestStatus.COMPLETE, EvidenceManifestStatus.PARTIAL},
            )
            self.assertGreaterEqual(manifest.total_count, 1)
            self.assertGreaterEqual(manifest.returned_count, 1)
            self.assertTrue(manifest.records[0].pmid.isdigit())
            self.assertTrue(manifest.records[0].title)
            self.assertEqual(len(manifest.raw_response_artifacts), 2)
            store.verify(manifest)
            citation = PubMedCitationVerifier().verify(
                manifest,
                artifact_store=store,
            )
            self.assertEqual(
                citation.status,
                CitationVerificationStatus.VERIFIED,
            )
            self.assertTrue(citation.can_proceed_to_relevance_screening)
            self.assertFalse(citation.can_enter_claim_ledger)
            self.assertEqual(citation.verified_count, 1)
            store.verify_citation(citation)

            all_content = b"".join(
                path.read_bytes() for path in store.root.rglob("*") if path.is_file()
            )
            self.assertNotIn(os.environ["NCBI_EMAIL"].encode(), all_content)
            api_key = os.getenv("NCBI_API_KEY", "")
            if api_key:
                self.assertNotIn(api_key.encode(), all_content)


if __name__ == "__main__":
    unittest.main()
