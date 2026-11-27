import json

import httpx
import pytest

from pca_research_agent.evidence_lookup import lookup

ESEARCH = {"esearchresult": {"idlist": ["111"]}}
EFETCH = b"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>111</PMID><Article>
<Journal><JournalIssue><PubDate><Year>2022</Year></PubDate></JournalIssue><Title>Cancers</Title></Journal>
<ArticleTitle>Activin B in prostate cancer</ArticleTitle><Abstract><AbstractText>Text.</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList></Article>
</MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId></ArticleIdList></PubmedData>
</PubmedArticle></PubmedArticleSet>"""


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_pubmed_records_carry_links_and_label():
    def handler(request):
        if "esearch" in request.url.path:
            return httpx.Response(200, json=ESEARCH)
        return httpx.Response(200, content=EFETCH)
    result = lookup("pubmed", query="INHBB prostate cancer", client=_client(handler))
    record = result["records"][0]
    assert (record["pmid"], record["doi"], record["year"]) == ("111", "10.1/x", "2022")
    assert record["url"] == "https://pubmed.ncbi.nlm.nih.gov/111/"
    assert result["evidence_class"] == "RETRIEVED_PUBLISHED_RECORDS"
    assert "not evidence of absence" in result["note"]


def test_open_targets_ranks_by_genetic_association_and_reports_unmapped():
    def handler(request):
        body = json.loads(request.content)
        if "mapIds" in body["query"]:
            return httpx.Response(200, json={"data": {"mapIds": {"mappings": [
                {"term": "AAA", "hits": [{"id": "E1", "name": "AAA"}]},
                {"term": "BBB", "hits": [{"id": "E2", "name": "BBB"}]},
                {"term": "ZZZ9", "hits": []}]}}})
        assert body["variables"]["d"] == "MONDO_0008315"
        return httpx.Response(200, json={"data": {"disease": {"id": "MONDO_0008315", "name": "prostate cancer",
            "associatedTargets": {"rows": [
                {"target": {"id": "E1", "approvedSymbol": "AAA"}, "score": 0.6,
                 "datatypeScores": [{"id": "literature", "score": 0.9}, {"id": "genetic_association", "score": 0.2}]},
                {"target": {"id": "E2", "approvedSymbol": "BBB"}, "score": 0.3,
                 "datatypeScores": [{"id": "genetic_association", "score": 0.8}]}]}}}})
    records = lookup("open_targets", genes=["AAA", "BBB", "ZZZ9"], client=_client(handler))["records"]
    assert [r["gene"] for r in records] == ["BBB", "AAA", "ZZZ9"]
    assert records[2] == {"gene": "ZZZ9", "unmapped": True}


def test_gwas_catalog_reads_every_page_and_states_scope():
    pages = []

    def handler(request):
        assert request.url.params["efo_trait"] == "prostate carcinoma"
        assert request.url.params["include_child_traits"] == "true"
        page = int(request.url.params["page"])
        pages.append(page)
        return httpx.Response(200, json={"page": {"totalPages": 2}, "_embedded": {"associations": [
            {"efo_traits": [{"efo_trait": "prostate carcinoma"}], "p_value": [1e-8, 6e-22][page],
             "snp_allele": [{"rs_id": f"rs{page}"}], "accession_id": "GCST1", "pubmed_id": "1"}]}})
    records = lookup("gwas_catalog", genes=["AAA"], client=_client(handler))["records"]
    assert sorted(pages) == [0, 1]
    assert [r["rsid"] for r in records] == [["rs1"], ["rs0"]]  # sorted by p across pages
    assert records[0]["query_scope"].startswith("prostate carcinoma") and records[0]["partial"] is False


def test_gwas_catalog_zero_hits_are_scoped_not_absolute():
    records = lookup("gwas_catalog", genes=["AAA"],
                     client=_client(lambda r: httpx.Response(200, json={})))["records"]
    assert records == [{"gene": "AAA", "records_in_query_scope": 0,
                        "query_scope": "prostate carcinoma (MONDO_0005159) and child traits"}]


@pytest.mark.parametrize("source, limit", [("open_targets", 50), ("gwas_catalog", 40)])
def test_oversized_gene_lists_are_rejected_not_truncated(source, limit):
    with pytest.raises(ValueError, match=f"at most {limit} genes"):
        lookup(source, genes=[f"G{i}" for i in range(limit + 1)], client=_client(lambda r: httpx.Response(500)))


def test_open_targets_l2g_ranks_genes_within_prostate_credible_sets():
    def handler(request):
        body = json.loads(request.content)
        if "search" in body["query"]:
            return httpx.Response(200, json={"data": {"search": {"hits": [{"id": "4_1_G_C"}]}}})
        def cs(trait, preds):
            return {"studyLocusId": trait, "study": {"id": "S", "traitFromSource": trait},
                    "l2GPredictions": {"rows": [{"target": {"approvedSymbol": g}, "score": s} for g, s in preds]}}
        return httpx.Response(200, json={"data": {"variant": {"id": "4_1_G_C", "rsIds": ["rs9"], "credibleSets": {
            "count": 3, "rows": [cs("Prostate cancer", [("AAA", 0.9), ("BBB", 0.1)]),
                                 cs("Prostate cancer", [("AAA", 0.8)]),
                                 cs("Height", [("BBB", 0.99)])]}}}})
    record = lookup("open_targets_l2g", query="rs9", client=_client(handler))["records"][0]
    assert record["prostate_credible_sets"] == 2 and record["credible_sets_all_traits"] == 3
    assert record["genes"][0] == {"gene": "AAA", "prostate_credible_sets": 2, "top_l2g_in": 2,
                                  "median_l2g": 0.9, "max_l2g": 0.9}


def test_clinical_trials_scoped_to_prostate_cancer():
    def handler(request):
        assert request.url.params["query.cond"] == "prostate cancer"
        return httpx.Response(200, json={"studies": [{"protocolSection": {
            "identificationModule": {"nctId": "NCT1", "briefTitle": "T"},
            "designModule": {"phases": ["PHASE3"]}, "statusModule": {"overallStatus": "COMPLETED"}}}]})
    record = lookup("clinical_trials", query="olaparib", client=_client(handler))["records"][0]
    assert record["nct_id"] == "NCT1" and record["url"] == "https://clinicaltrials.gov/study/NCT1"


@pytest.mark.parametrize("kwargs, message", [
    ({"source": "web"}, "source must be one of"),
    ({"source": "open_targets"}, "needs genes"),
    ({"source": "pubmed"}, "needs query"),
    ({"source": "gwas_catalog", "genes": ["A B; drop"]}, "not a gene symbol"),
])
def test_lookup_rejects_bad_requests(kwargs, message):
    with pytest.raises(ValueError, match=message):
        lookup(**kwargs, client=_client(lambda r: httpx.Response(500)))


def test_clinvar_reports_classification_and_prostate_trait():
    def handler(request):
        if "esearch" in request.url.path:
            assert request.url.params["db"] == "clinvar"
            return httpx.Response(200, json={"esearchresult": {"idlist": ["9"]}})
        return httpx.Response(200, json={"result": {"uids": ["9"], "9": {
            "title": "HOXB13 c.251G>A", "accession": "VCV9", "genes": [{"symbol": "HOXB13"}],
            "germline_classification": {"description": "Pathogenic", "review_status": "multiple submitters",
                                        "trait_set": [{"trait_name": "Familial prostate cancer"}]}}}})
    record = lookup("clinvar", query="rs138213197", client=_client(handler))["records"][0]
    assert record["germline_classification"] == "Pathogenic" and record["prostate_trait"] is True
    assert record["url"] == "https://www.ncbi.nlm.nih.gov/clinvar/variation/9/"


def test_chembl_keeps_prostate_indications_only():
    def handler(request):
        path = request.url.path
        if path.endswith("molecule/search.json"):
            return httpx.Response(200, json={"molecules": [{"molecule_chembl_id": "CHEMBL1", "pref_name": "DRUG",
                                                            "max_phase": "4.0"}]})
        if path.endswith("mechanism.json"):
            return httpx.Response(200, json={"mechanisms": [{"mechanism_of_action": "AR antagonist",
                                                             "action_type": "ANTAGONIST", "target_chembl_id": "T1"}]})
        return httpx.Response(200, json={"drug_indications": [
            {"efo_term": "prostate carcinoma", "max_phase_for_ind": "4.0"},
            {"efo_term": "breast carcinoma", "max_phase_for_ind": "2.0"}]})
    record = lookup("chembl", query="drug", client=_client(handler))["records"][0]
    assert record["mechanisms"][0]["mechanism"] == "AR antagonist"
    assert record["prostate_indications"] == [{"indication": "prostate carcinoma", "max_phase_for_indication": "4.0"}]


def test_supplementary_files_lists_pmc_files_and_figshare_deposits_without_downloading():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        host, path = request.url.host, request.url.path
        if host == "www.ebi.ac.uk":
            assert request.url.params["query"] == 'DOI:"10.1/paper"'
            return httpx.Response(200, json={"resultList": {"result": [{
                "doi": "10.1/paper", "pmid": "9", "pmcid": "PMC1", "title": "T", "hasSuppl": "Y",
                "isOpenAccess": "N", "journalInfo": {"journal": {"title": "J"}}}]}})
        if host == "pmc.ncbi.nlm.nih.gov":
            return httpx.Response(200, text='<a href="/articles/instance/1/bin/NIHMS1-supplement-2.xlsx">S2</a>')
        if host == "api.crossref.org" and path.endswith("10.1/paper"):
            return httpx.Response(200, json={"message": {"relation": {"has-preprint": [
                {"id-type": "doi", "id": "10.1/tables.v1"}, {"id-type": "doi", "id": "10.1/tables"}]}}})
        if host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"title": ["Tables S1-S9 from T"], "type": "posted-content",
                "resource": {"primary": {"URL": "https://x.figshare.com/articles/dataset/Tables/42"}}}})
        if host == "api.figshare.com":
            assert path == "/v2/articles/42"
            return httpx.Response(200, json={"license": {"name": "CC BY"}, "files": [
                {"name": "s1.xlsx", "size": 10, "download_url": "https://ndownloader.figshare.com/files/7"}]})
        raise AssertionError(f"unexpected request {request.url}")

    result = lookup("supplementary_files", query="https://doi.org/10.1/paper", client=_client(handler))
    kinds = [r["kind"] for r in result["records"]]
    assert kinds == ["article", "pmc_supplementary_file", "related_item", "deposited_file"]
    assert result["records"][1]["url"] == "https://pmc.ncbi.nlm.nih.gov/articles/instance/1/bin/NIHMS1-supplement-2.xlsx"
    assert result["records"][3]["licence"] == "CC BY"
    assert "ndownloader" not in " ".join(seen)  # file locations are listed, never fetched
    assert "do not circumvent" in result["note"]


def test_supplementary_files_rejects_free_text():
    with pytest.raises(ValueError, match="DOI, PMID or PMCID"):
        lookup("supplementary_files", query="Annala ctDNA", client=_client(lambda r: httpx.Response(500)))


def test_supplementary_files_keeps_other_routes_when_one_fails():
    def handler(request):
        host = request.url.host
        if host == "www.ebi.ac.uk":
            return httpx.Response(403)
        if host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"relation": {}}})
        raise AssertionError(f"unexpected request {request.url}")

    result = lookup("supplementary_files", query="DOI:10.1/ABC", client=_client(handler))
    kinds = [r["kind"] for r in result["records"]]
    assert kinds == ["article", "route_failed"]
    assert result["records"][0]["url"] == "https://doi.org/10.1/ABC"


def test_supplementary_files_pmc_timeout_keeps_bundle_and_relative_links_resolve():
    def handler(request):
        if request.url.host == "www.ebi.ac.uk":
            return httpx.Response(200, json={"resultList": {"result": [
                {"pmcid": "PMC1", "hasSuppl": "Y", "isOpenAccess": "Y"}]}})
        raise httpx.ReadTimeout("slow", request=request)

    records = lookup("supplementary_files", query="PMC1", client=_client(handler))["records"]
    assert [r["kind"] for r in records] == ["article", "pmc_article_page", "europepmc_supplementary_bundle", "route_failed"]

    from pca_research_agent.evidence_lookup import _supplement_links
    page = ('<a href=bin/t1.xls>a</a> <a class="x" href="/articles/PMC1/bin/t2.xlsx?download=1">b</a> '
            '<a href="/about">c</a> <a data-href="bin/no.csv" href="#">d</a>')
    assert _supplement_links(page, "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/") == [
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/bin/t1.xls",
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/bin/t2.xlsx?download=1"]


def test_supplementary_files_figshare_version_and_result_cap():
    asked = []

    def handler(request):
        host, path = request.url.host, request.url.path
        if host == "www.ebi.ac.uk":
            return httpx.Response(200, json={"resultList": {"result": [{"doi": "10.1/p"}]}})
        if host == "api.crossref.org" and path.endswith("10.1/p"):
            return httpx.Response(200, json={"message": {"relation": {"has-preprint": [{"id-type": "doi", "id": "10.1/t.v1"}]}}})
        if host == "api.crossref.org":
            return httpx.Response(200, json={"message": {"resource": {"primary": {"URL": "https://x.figshare.com/articles/dataset/T/42/3"}}}})
        asked.append(path)
        return httpx.Response(200, json={"files": [{"name": f"f{i}"} for i in range(5)]})

    records = lookup("supplementary_files", query="10.1/p", max_results=3, client=_client(handler))["records"]
    assert asked == ["/v2/articles/42/versions/3"]
    assert records[1]["doi"] == "10.1/t.v1"
    assert len(records) == 4 and records[-1]["kind"] == "truncated"
