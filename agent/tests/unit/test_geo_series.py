import gzip
import hashlib
import math

import pytest

from pca_research_agent.analysis import geo_series
from pca_research_agent.analysis.public_admission import TrustedAssessment


def _matrix():
    lines = [
        "!Series_title\t\"toy\"",
        "!Sample_geo_accession\t\"GSM1\"\t\"GSM2\"\t\"GSM3\"\t\"GSM4\"",
        "!Sample_characteristics_ch1\t\"biochemical relapse (bcr): Y\"\t\"biochemical relapse (bcr): N\"\t"
        "\"biochemical relapse (bcr): N\"\t\"biochemical relapse (bcr): N/A\"",
        "!Sample_characteristics_ch1\t\"time to bcr (months): 12\"\t\"time to bcr (months): N/A\"\t"
        "\"time to bcr (months): N/A\"\t\"time to bcr (months): N/A\"",
        "!Sample_characteristics_ch1\t\"total follow up (months): 40\"\t\"total follow up (months): 60\"\t"
        "\"total follow up (months): 30\"\t\"total follow up (months): 10\"",
        "!series_matrix_table_begin",
        "\"ID_REF\"\t\"GSM1\"\t\"GSM2\"\t\"GSM3\"\t\"GSM4\"",
        "\"P_low\"\t1\t2\t3\t4",
        "\"P_high\"\t8\t10\t12\t9",
        "\"P_anti\"\t20\t20\t20\t20",
        "\"P_other\"\t5\t5\t5\t5",
        "!series_matrix_table_end",
    ]
    return gzip.compress(("\n".join(lines) + "\n").encode())


def _annotation():
    lines = ["^PLATFORM = GPLX", "!platform_table_begin", "ID\tGene Symbol\tOrientation",
             "P_low\tAR\tSense (Fully Exonic)", "P_high\tAR\tSense (Fully Exonic)",
             "P_anti\tAR\tAntisense", "P_other\tAR /// KLK3\tSense", "!platform_table_end"]
    return gzip.compress(("\n".join(lines) + "\n").encode())


def _assessment(matrix, annotation, included=("GSM1", "GSM2", "GSM3", "GSM4")):
    return {
        "assessment_id": "UA-TEST", "repository": "GEO", "study_id": "GSE1",
        "series_matrix": {"url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE1/m.txt.gz",
                          "sha256": hashlib.sha256(matrix).hexdigest()},
        "platform_annotation": {"url": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLX.soft.gz",
                                "sha256": hashlib.sha256(annotation).hexdigest(), "format": "soft_family",
                                "symbol_column": "Gene Symbol",
                                "probe_filter": {"column": "Orientation", "prefix": "Sense"}},
        "expression": {"scale": "log2 RMA", "probe_rule": "highest_mean_unique_probe"},
        "identity_and_reuse": {"sample_selection": {"included_sample_ids": list(included)},
                               "controls": ["Prostatectomy tumours only."]},
        "cohort_and_endpoint": {"endpoints": {"BCR": ["BCR_MONTHS", "BCR_STATUS"]}},
        "endpoint_derivation": {"BCR": {"event_field": "biochemical relapse (bcr)",
                                        "event_values": {"1": ["Y"], "0": ["N"]},
                                        "time_if_event": "time to bcr (months)",
                                        "time_if_censored": "total follow up (months)"}},
    }


def _params():
    return {"endpoint": "BCR", "time": "BCR_MONTHS", "event": "BCR_STATUS", "exposure": "AR_EXPR_Z",
            "exposure_source": {"kind": "expression", "gene": "AR"}}


@pytest.fixture
def served(monkeypatch):
    files = {}
    matrix, annotation = _matrix(), _annotation()
    files[hashlib.sha256(matrix).hexdigest()] = matrix
    files[hashlib.sha256(annotation).hexdigest()] = annotation
    monkeypatch.setattr(geo_series, "_download", lambda url, sha, cache: files[sha])
    return matrix, annotation


def test_survival_table_derives_endpoint_and_standardises_expression(served):
    matrix, annotation = served
    trusted = TrustedAssessment(_assessment(matrix, annotation), (), ())
    tables, manifest = geo_series.fetch_tables(trusted, "survival_cox", _params())
    columns, rows = tables["table"]
    assert columns == ["patient_id", "BCR_MONTHS", "BCR_STATUS", "AR_EXPR_Z"]
    # GSM4 has BCR N/A and is excluded; event time for GSM1, follow-up for censored GSM2/GSM3
    assert [(r["patient_id"], r["BCR_MONTHS"], r["BCR_STATUS"]) for r in rows] == [
        ("GSM1", 12.0, 1), ("GSM2", 60.0, 0), ("GSM3", 30.0, 0)]
    assert manifest["dropped_counts"]["Endpoint status missing or not in the assessed values"] == 1
    # antisense and multi-gene probes ignored; highest-mean unique sense probe chosen blind to outcome
    assert manifest["expression_exposure"]["probe"] == "P_high"
    assert manifest["expression_exposure"]["candidate_probes"] == 2
    z = [r["AR_EXPR_Z"] for r in rows]
    assert abs(sum(z)) < 1e-6 and math.isclose(z[2], 1.0, rel_tol=1e-6)


def test_gene_absent_from_platform_is_refused(served):
    matrix, annotation = served
    trusted = TrustedAssessment(_assessment(matrix, annotation), (), ())
    p = _params() | {"exposure": "TP53_EXPR_Z", "exposure_source": {"kind": "expression", "gene": "TP53"}}
    with pytest.raises(ValueError, match="GENE_NOT_ON_PLATFORM"):
        geo_series.fetch_tables(trusted, "survival_cox", p)


def test_selection_outside_matrix_and_bad_assessment_are_refused(served):
    matrix, annotation = served
    with pytest.raises(ValueError, match="SAMPLE_SELECTION_DIFFERS"):
        geo_series.fetch_tables(TrustedAssessment(_assessment(matrix, annotation, ("GSM1", "GSM9")), (), ()),
                                "survival_cox", _params())
    broken = _assessment(matrix, annotation)
    broken["series_matrix"]["url"] = "https://example.org/m.txt.gz"
    with pytest.raises(ValueError, match="GEO_ASSESSMENT_INVALID: series_matrix.url"):
        geo_series.validate_assessment(broken)


def test_download_rejects_changed_file(tmp_path, monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def iter_bytes(self):
            yield b"changed"

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def stream(self, method, url):
            outer = self

            class Context:
                def __enter__(self_inner):
                    return Response()

                def __exit__(self_inner, *exc):
                    return False
            return Context()

    monkeypatch.setattr(geo_series.httpx, "Client", Client)
    with pytest.raises(ValueError, match="GEO_FILE_HASH_MISMATCH"):
        geo_series._download("https://ftp.ncbi.nlm.nih.gov/geo/x", "0" * 64, tmp_path)


def test_rewritten_table_is_rejected_against_pinned_source(served):
    matrix, annotation = served
    trusted = TrustedAssessment(_assessment(matrix, annotation), (), ())
    tables, _ = geo_series.fetch_tables(trusted, "survival_cox", _params())
    columns, rows = tables["table"]
    as_read = {"table": (columns, [{c: str(r[c]) for c in columns} for r in rows])}
    geo_series.verify_tables(trusted, "survival_cox", _params(), as_read)  # unchanged: accepted
    forged = {"table": (columns, [dict(as_read["table"][1][0], AR_EXPR_Z="12345"), *as_read["table"][1][1:]])}
    with pytest.raises(ValueError, match="GEO_TABLE_DIFFERS_FROM_PINNED_SOURCE"):
        geo_series.verify_tables(trusted, "survival_cox", _params(), forged)


def test_patient_flow_starts_at_admitted_patients(served):
    matrix, annotation = served
    specimens = tuple({"sampleId": g, "patientId": g} for g in ("GSM1", "GSM2", "GSM3", "GSM4", "GSM5"))
    trusted = TrustedAssessment(_assessment(matrix, annotation), specimens, ())
    _, manifest = geo_series.fetch_tables(trusted, "survival_cox", _params())
    assert manifest["source_patient_count"] == manifest["primary_patient_count"] == 4
    assert manifest["specimens_outside_selection"] == 0  # the toy matrix holds only the 4 admitted GSMs
