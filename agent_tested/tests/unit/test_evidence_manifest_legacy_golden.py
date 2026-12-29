from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pca_research_agent.evidence.citation_models import CitationVerificationManifest
from pca_research_agent.evidence.models import EvidenceSearchManifest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LEGACY_ARTIFACTS = (
    (
        (
            "runs/dev-pubmed-artifact-20260727/evidence/"
            "evidence_da051bdbaaf1225e/evidence_manifest.json"
        ),
        "70a6cbd956ae5077b7323b9856e8064e32ceeee0311f3e1a0cc5759db4a11a89",
        EvidenceSearchManifest,
    ),
    (
        (
            "runs/tp53-pfs-evidence-replay-20260811/evidence/"
            "evidence_b3143b132e532209/evidence_manifest.json"
        ),
        "68ce6f400578d7f30c01a8c83f2f01455f2bacf99d05559de1cf5dd55932c9b1",
        EvidenceSearchManifest,
    ),
    (
        (
            "runs/dev-pubmed-mcp-redacted-20260727/evidence/"
            "evidence_6f2941871edc5bd7/citation_verification/"
            "citation_9afa9440e276663f/citation_verification_manifest.json"
        ),
        "b8082eae943eb34c089b243db64ac11d79784728829e128e923b8881ebeacf5f",
        CitationVerificationManifest,
    ),
    (
        (
            "runs/tp53-pfs-evidence-replay-20260811/evidence/"
            "evidence_b3143b132e532209/citation_verification/"
            "citation_fc8233372d9103f6/citation_verification_manifest.json"
        ),
        "9d671df383544f128142127ff99b2c21821795c69f856c6a0c52f6222a570ab3",
        CitationVerificationManifest,
    ),
)


@pytest.mark.parametrize(("relative_path", "expected_sha256", "model"), LEGACY_ARTIFACTS)
def test_pre_m4g_manifest_exact_bytes_replay(
    relative_path: str,
    expected_sha256: str,
    model: type[EvidenceSearchManifest | CitationVerificationManifest],
) -> None:
    content = (PROJECT_ROOT / relative_path).read_bytes()
    assert hashlib.sha256(content).hexdigest() == expected_sha256
    payload = json.loads(content)
    restored = model.from_dict(payload)
    replayed = json.dumps(
        restored.to_dict(),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    assert replayed == content
