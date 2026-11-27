"""Read-only retrieval of published evidence: literature, genetic association and trials.

Records are leads with their source URL and retrieval time. They are not admitted data
analyses: no patient-level data is downloaded or analysed here (AGENTS.md §3), and the
absence of a record is not evidence of absence.
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import httpx

SOURCES = ("pubmed", "open_targets", "open_targets_l2g", "gwas_catalog", "clinical_trials", "clinvar", "chembl",
           "supplementary_files")
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
OPEN_TARGETS = "https://api.platform.opentargets.org/api/v4/graphql"
OPEN_TARGETS_WEB = "https://platform.opentargets.org/"
MAX_GENES = {"open_targets": 50, "gwas_catalog": 40}
GWAS_CATALOG = "https://www.ebi.ac.uk/gwas/rest/api/v2/associations"
CLINICAL_TRIALS = "https://clinicaltrials.gov/api/v2/studies"
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
PMC_ARTICLE = "https://pmc.ncbi.nlm.nih.gov/articles"
CROSSREF = "https://api.crossref.org/works"
_SUPP_PATH = re.compile(r"/bin/[^/]+\.(?:xlsx?|csv|tsv|txt|zip|gz|docx?|pdf)$", re.I)
SUPP_NOTE = ("Locations of a publication's supplementary and processed data; nothing is downloaded here. "
             "A controlled raw-data archive (EGA, dbGaP) does not mean the published per-patient tables are "
             "unavailable: open these files before declaring data blocked. If a public file refuses automated "
             "download, do not circumvent the refusal; report the URL as public but not retrieved and ask "
             "the researcher to place the file in the task directory.")
PROSTATE_DISEASE_ID = "MONDO_0008315"  # Open Targets "prostate cancer"
_PROSTATE_TRAIT = re.compile(r"prostat", re.I)
_SYMBOL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-]{0,29}$")
NOTE = ("Retrieved published records, not an admitted analysis. Verify each record at its "
        "source before citing; no record found is not evidence of absence. Genetic "
        "association and literature scores rank candidates; they do not establish a causal "
        "gene or mechanism.")


def lookup(source: str, query: str | None = None, genes: list[str] | None = None,
           disease_id: str | None = None, max_results: int = 10,
           client: httpx.Client | None = None) -> dict[str, Any]:
    if source not in SOURCES:
        raise ValueError(f"source must be one of {', '.join(SOURCES)}")
    max_results = max(1, min(int(max_results), 50))
    genes = [g.strip() for g in genes or [] if g and g.strip()]
    for gene in genes:
        if not _SYMBOL.match(gene):
            raise ValueError(f"not a gene symbol: {gene!r}")
    if source in ("open_targets", "gwas_catalog") and not genes:
        raise ValueError(f"{source} needs genes=[...]")
    if len(genes) > MAX_GENES.get(source, len(genes)):
        raise ValueError(f"{source} accepts at most {MAX_GENES[source]} genes per call; split the list")
    if source in ("pubmed", "clinical_trials", "clinvar", "chembl", "open_targets_l2g", "supplementary_files") \
            and not (query and query.strip()):
        raise ValueError(f"{source} needs query")
    own = client is None
    client = client or httpx.Client(timeout=90.0, headers={"User-Agent": "pca-research-agent"})
    try:
        if source == "pubmed":
            records, url = _pubmed(client, query.strip(), max_results)
        elif source == "open_targets":
            records, url = _open_targets(client, genes, disease_id or PROSTATE_DISEASE_ID)
        elif source == "open_targets_l2g":
            records, url = _open_targets_l2g(client, query.strip(), max_results)
        elif source == "gwas_catalog":
            records, url = _gwas_catalog(client, genes, max_results)
        elif source == "clinical_trials":
            records, url = _clinical_trials(client, query.strip(), max_results)
        elif source == "clinvar":
            records, url = _clinvar(client, query.strip(), max_results)
        elif source == "chembl":
            records, url = _chembl(client, query.strip(), max_results)
        else:
            records, url = _supplementary_files(client, query.strip(), max_results)
    finally:
        if own:
            client.close()
    return {"source": source, "query": query, "genes": genes, "source_url": url,
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "evidence_class": "RETRIEVED_PUBLISHED_RECORDS", "n_records": len(records),
            "records": records, "note": SUPP_NOTE if source == "supplementary_files" else NOTE}


def _get(client: httpx.Client, url: str, params: dict[str, Any]) -> httpx.Response:
    for attempt in range(3):
        response = client.get(url, params=params)
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
            response.raise_for_status()
            return response
        time.sleep(1.0 + attempt)
    raise AssertionError("unreachable")


def _pubmed(client, query, n):
    ids = _get(client, f"{EUTILS}/esearch.fcgi", {
        "db": "pubmed", "term": query, "retmode": "json", "retmax": n, "sort": "relevance",
        "tool": "pca_research_agent"}).json()["esearchresult"].get("idlist", [])
    url = f"https://pubmed.ncbi.nlm.nih.gov/?term={httpx.QueryParams({'term': query})['term']}"
    if not ids:
        return [], url
    root = ET.fromstring(_get(client, f"{EUTILS}/efetch.fcgi", {
        "db": "pubmed", "id": ",".join(ids), "retmode": "xml", "tool": "pca_research_agent"}).content)
    records = []
    for article in root.iter("PubmedArticle"):
        pmid = article.findtext(".//MedlineCitation/PMID")
        abstract = " ".join("".join(part.itertext()).strip()
                            for part in article.iterfind(".//Abstract/AbstractText"))
        doi = next((e.text for e in article.iterfind(".//ArticleIdList/ArticleId")
                    if e.get("IdType") == "doi"), None)
        year = article.findtext(".//JournalIssue/PubDate/Year") or (
            article.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4]
        records.append({
            "pmid": pmid, "doi": doi, "year": year or None,
            "title": "".join(article.find(".//ArticleTitle").itertext()).strip()
            if article.find(".//ArticleTitle") is not None else None,
            "journal": article.findtext(".//Journal/Title"),
            "publication_types": [e.text for e in article.iterfind(".//PublicationType")],
            "abstract": abstract[:2000] or None,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"})
    return records, url


def _graphql(client, query, variables):
    response = client.post(OPEN_TARGETS, json={"query": query, "variables": variables})
    response.raise_for_status()
    body = response.json()
    if body.get("errors"):
        raise ValueError(f"OPEN_TARGETS_ERROR: {body['errors'][0].get('message')}")
    return body["data"]


def _open_targets(client, genes, disease_id):
    mapped = _graphql(client, "query($t:[String!]!){mapIds(queryTerms:$t,entityNames:[\"target\"])"
                      "{mappings{term hits{id name}}}}", {"t": genes})["mapIds"]["mappings"]
    ids, unmapped = {}, []
    for item in mapped:
        exact = [h for h in item["hits"] if h["name"].upper() == item["term"].upper()]
        if exact:
            ids[exact[0]["id"]] = item["term"]
        else:
            unmapped.append(item["term"])
    data = _graphql(client, "query($d:String!,$b:[String!]){disease(efoId:$d){id name "
                    "associatedTargets(Bs:$b,page:{index:0,size:50}){rows{target{id approvedSymbol} "
                    "score datatypeScores{id score}}}}}", {"d": disease_id, "b": list(ids)})["disease"]
    if data is None:
        raise ValueError(f"OPEN_TARGETS_UNKNOWN_DISEASE: {disease_id}")
    rows = {r["target"]["id"]: r for r in data["associatedTargets"]["rows"]}
    records = []
    for ensembl, symbol in ids.items():
        row = rows.get(ensembl)
        scores = {d["id"]: round(d["score"], 4) for d in (row or {}).get("datatypeScores", [])}
        records.append({"gene": symbol, "ensembl_id": ensembl, "disease": data["name"],
                        "disease_id": data["id"],
                        "overall_score": round(row["score"], 4) if row else 0.0,
                        "datatype_scores": scores,
                        "url": f"https://platform.opentargets.org/evidence/{ensembl}/{data['id']}"})
    records.sort(key=lambda r: (-r["datatype_scores"].get("genetic_association", 0.0), -r["overall_score"]))
    for symbol in unmapped:
        records.append({"gene": symbol, "unmapped": True})
    return records, f"https://platform.opentargets.org/disease/{disease_id}/associations"


GWAS_TRAIT_SCOPE = "prostate carcinoma (MONDO_0005159) and child traits"
GWAS_MAX_PAGES = 5


def _gwas_gene(client, gene, n):
    # Unfiltered gene queries time out, so the catalog is queried within the prostate carcinoma
    # trait and its child traits; every page is read up to GWAS_MAX_PAGES.
    hits, page, pages = [], 0, 1
    while page < min(pages, GWAS_MAX_PAGES):
        body = _get(client, GWAS_CATALOG, {"mapped_gene": gene, "efo_trait": "prostate carcinoma",
                                           "include_child_traits": "true", "size": 100,
                                           "page": page}).json()
        pages = (body.get("page") or {}).get("totalPages") or 1
        for a in body.get("_embedded", {}).get("associations", []):
            traits = [t["efo_trait"] for t in a.get("efo_traits", [])] + list(a.get("reported_trait") or [])
            hits.append({"gene": gene, "rsid": [s["rs_id"] for s in a.get("snp_allele", [])],
                         "p_value": a.get("p_value"), "or_value": a.get("or_value"),
                         "beta": a.get("beta"), "mapped_genes": a.get("mapped_genes"),
                         "traits": traits, "study_accession": a.get("accession_id"),
                         "pubmed_id": a.get("pubmed_id"), "first_author": a.get("first_author"),
                         "url": f"https://www.ebi.ac.uk/gwas/studies/{a.get('accession_id')}"})
        page += 1
    hits.sort(key=lambda h: h["p_value"] if h["p_value"] is not None else 1.0)
    truncated = pages > GWAS_MAX_PAGES
    if not hits:
        return [{"gene": gene, "records_in_query_scope": 0, "query_scope": GWAS_TRAIT_SCOPE}]
    return [dict(h, query_scope=GWAS_TRAIT_SCOPE, pages_read=page, partial=truncated or len(hits) > n)
            for h in hits[:n]]


def _gwas_catalog(client, genes, n):
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda gene: _gwas_gene(client, gene, n), genes))
    return [record for result in results for record in result], "https://www.ebi.ac.uk/gwas/"


def _open_targets_l2g(client, query, max_sets):
    """Locus-to-gene scores of the prostate GWAS credible sets that contain one variant."""
    variant_id = query
    if query.lower().startswith("rs"):
        hits = _graphql(client, "query($q:String!){search(queryString:$q,entityNames:[\"variant\"],"
                        "page:{index:0,size:5}){hits{id}}}", {"q": query})["search"]["hits"]
        variant_id = next((h["id"] for h in hits), None)
        if variant_id is None:
            return [{"variant": query, "resolved": False}], OPEN_TARGETS_WEB
    data = _graphql(client, "query($v:String!){variant(variantId:$v){id rsIds credibleSets("
                    "studyTypes:[gwas],page:{index:0,size:200}){count rows{studyLocusId study{id "
                    "traitFromSource} l2GPredictions(page:{index:0,size:10}){rows{target{approvedSymbol} "
                    "score}}}}}}", {"v": variant_id})["variant"]
    if data is None:
        return [{"variant": query, "resolved": False}], OPEN_TARGETS_WEB
    sets = [r for r in data["credibleSets"]["rows"] if _PROSTATE_TRAIT.search(r["study"]["traitFromSource"] or "")]
    per_gene = {}
    for r in sets:
        preds = r["l2GPredictions"]["rows"]
        for rank, p in enumerate(preds):
            g = per_gene.setdefault(p["target"]["approvedSymbol"], {"scores": [], "top_in": 0})
            g["scores"].append(p["score"])
            g["top_in"] += rank == 0
    genes = sorted(({"gene": k, "prostate_credible_sets": len(v["scores"]), "top_l2g_in": v["top_in"],
                     "median_l2g": round(sorted(v["scores"])[len(v["scores"]) // 2], 4),
                     "max_l2g": round(max(v["scores"]), 4)} for k, v in per_gene.items()),
                   key=lambda g: (-g["top_l2g_in"], -g["median_l2g"]))
    studies = [{"study": r["study"]["id"], "trait": r["study"]["traitFromSource"],
                "l2g": [(p["target"]["approvedSymbol"], round(p["score"], 4)) for p in r["l2GPredictions"]["rows"][:3]]}
               for r in sets[:max_sets]]
    return [{"variant": data["id"], "rsids": data["rsIds"], "prostate_credible_sets": len(sets),
             "credible_sets_all_traits": data["credibleSets"]["count"], "genes": genes,
             "studies": studies, "partial_studies": len(sets) > max_sets,
             "url": f"https://platform.opentargets.org/variant/{data['id']}"}], OPEN_TARGETS_WEB


def _clinical_trials(client, query, n):
    body = _get(client, CLINICAL_TRIALS, {
        "query.cond": "prostate cancer", "query.term": query, "pageSize": n,
        "fields": "NCTId,BriefTitle,Phase,OverallStatus,InterventionName,PrimaryOutcomeMeasure,"
                  "EnrollmentCount,StartDate,CompletionDate"}).json()
    records = []
    for study in body.get("studies", []):
        p = study.get("protocolSection", {})
        nct = p.get("identificationModule", {}).get("nctId")
        records.append({
            "nct_id": nct, "title": p.get("identificationModule", {}).get("briefTitle"),
            "phases": p.get("designModule", {}).get("phases"),
            "status": p.get("statusModule", {}).get("overallStatus"),
            "enrollment": p.get("designModule", {}).get("enrollmentInfo", {}).get("count"),
            "start": p.get("statusModule", {}).get("startDateStruct", {}).get("date"),
            "completion": p.get("statusModule", {}).get("completionDateStruct", {}).get("date"),
            "interventions": [i.get("name") for i in p.get("armsInterventionsModule", {}).get("interventions", [])],
            "primary_outcomes": [o.get("measure") for o in p.get("outcomesModule", {}).get("primaryOutcomes", [])],
            "url": f"https://clinicaltrials.gov/study/{nct}"})
    return records, f"https://clinicaltrials.gov/search?cond=prostate%20cancer&term={query}"


def _clinvar(client, query, n):
    """Germline classification of variants matching an rsID, HGVS expression or gene query."""
    ids = _get(client, f"{EUTILS}/esearch.fcgi", {
        "db": "clinvar", "term": query, "retmode": "json", "retmax": n,
        "tool": "pca_research_agent"}).json()["esearchresult"].get("idlist", [])
    url = f"https://www.ncbi.nlm.nih.gov/clinvar/?term={httpx.QueryParams({'term': query})['term']}"
    if not ids:
        return [], url
    result = _get(client, f"{EUTILS}/esummary.fcgi", {
        "db": "clinvar", "id": ",".join(ids), "retmode": "json", "tool": "pca_research_agent"}).json()["result"]
    records = []
    for uid in result.get("uids", []):
        r = result[uid]
        germline = r.get("germline_classification") or {}
        traits = [t.get("trait_name") for t in germline.get("trait_set", [])]
        records.append({
            "variation": r.get("title"), "accession": r.get("accession"),
            "genes": [g.get("symbol") for g in r.get("genes", [])],
            "germline_classification": germline.get("description"),
            "review_status": germline.get("review_status"),
            "last_evaluated": germline.get("last_evaluated"), "traits": traits,
            "prostate_trait": any(_PROSTATE_TRAIT.search(x or "") for x in traits),
            "url": f"https://www.ncbi.nlm.nih.gov/clinvar/variation/{uid}/"})
    return records, url


def _chembl(client, query, n):
    """Drug identity, maximum phase, mechanisms and prostate indications by drug name."""
    molecules = _get(client, f"{CHEMBL}/molecule/search.json", {"q": query, "limit": n}).json().get("molecules", [])
    records = []
    for m in molecules[:n]:
        chembl_id = m.get("molecule_chembl_id")
        mechanisms = _get(client, f"{CHEMBL}/mechanism.json", {"molecule_chembl_id": chembl_id}).json()
        indications = _get(client, f"{CHEMBL}/drug_indication.json",
                           {"molecule_chembl_id": chembl_id, "limit": 100}).json()
        records.append({
            "chembl_id": chembl_id, "name": m.get("pref_name"), "max_phase": m.get("max_phase"),
            "mechanisms": [{"mechanism": x.get("mechanism_of_action"), "action_type": x.get("action_type"),
                            "target_chembl_id": x.get("target_chembl_id")}
                           for x in mechanisms.get("mechanisms", [])],
            "prostate_indications": [{"indication": x.get("efo_term") or x.get("mesh_heading"),
                                      "max_phase_for_indication": x.get("max_phase_for_ind")}
                                     for x in indications.get("drug_indications", [])
                                     if _PROSTATE_TRAIT.search((x.get("efo_term") or "") + (x.get("mesh_heading") or ""))],
            "url": f"https://www.ebi.ac.uk/chembl/explore/compound/{chembl_id}"})
    return records, f"https://www.ebi.ac.uk/chembl/explore/compounds?search={query}"


def _supplementary_files(client, query, cap):
    """List where a paper's supplementary files are (query: DOI, PMID or PMCID); downloads nothing.
    Each route fails on its own: a refused or timed-out source is reported and the others still run."""
    deadline = time.monotonic() + 120  # checked before each route; a route already started may run past it
    q = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", query.strip(), flags=re.I)
    if re.fullmatch(r"PMC\d+", q, re.I):
        term = f"PMCID:{q.upper()}"
    elif q.isdigit():
        term = f"EXT_ID:{q} AND SRC:MED"
    elif q.startswith("10."):
        term = f'DOI:"{q}"'
    else:
        raise ValueError("supplementary_files needs query=DOI, PMID or PMCID")
    records, failed = [], []

    def attempt(label, fn):
        if time.monotonic() > deadline:
            failed.append({"kind": "route_not_tried", "source": label, "note": "Overall time limit reached."})
            return None
        try:
            return fn()
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            failed.append({"kind": "route_failed", "source": label, "note": f"{type(exc).__name__}: {str(exc)[:200]}"})
            return None

    hits = attempt("europe_pmc", lambda: _get(client, f"{EUROPE_PMC}/search", {
        "query": term, "format": "json", "resultType": "core"}).json()["resultList"]["result"]) or []
    art = hits[0] if hits else {}
    doi = art.get("doi") or (q if q.startswith("10.") else None)
    pmcid = art.get("pmcid") or (q.upper() if term.startswith("PMCID") else None)
    records.append({"kind": "article", "title": art.get("title"), "doi": doi, "pmid": art.get("pmid"), "pmcid": pmcid,
                    "journal": (art.get("journalInfo") or {}).get("journal", {}).get("title"),
                    "has_supplementary": art.get("hasSuppl") == "Y" if art else None,
                    "open_access": art.get("isOpenAccess") == "Y" if art else None,
                    "url": f"https://doi.org/{doi}" if doi else None,
                    "note": "Publisher landing page: supplementary links are usually listed there."})
    if pmcid:
        base = f"{PMC_ARTICLE}/{pmcid}/"
        page = attempt("pmc_article_page", lambda: client.get(base))
        if page is not None and page.status_code == 200:
            for url in _supplement_links(page.text, base):
                records.append({"kind": "pmc_supplementary_file", "url": url})
        else:
            records.append({"kind": "pmc_article_page", "url": base, "note": (
                f"HTTP {page.status_code} to an automated request; open it manually." if page is not None
                else "Not retrieved automatically; open it manually.")})
        if art.get("isOpenAccess") == "Y":
            records.append({"kind": "europepmc_supplementary_bundle",
                            "url": f"{EUROPE_PMC}/{pmcid}/supplementaryFiles", "note": "Zip of all supplementary files."})
    if doi:
        relation = attempt("crossref", lambda: _get(client, f"{CROSSREF}/{doi}", {}).json()["message"].get("relation", {})) or {}
        related = list(dict.fromkeys(item["id"] for items in relation.values() for item in items
                                     if item.get("id-type") == "doi"))
        # A versioned DOI duplicating an unversioned one listed alongside it adds nothing.
        related = [r for r in related if not (re.search(r"\.v\d+$", r) and re.sub(r"\.v\d+$", "", r) in related)]
        for rid in related[:10]:
            records.extend(attempt(f"related:{rid}", lambda rid=rid: _related_deposit(client, rid)) or [])
    if len(records) > cap:  # route failures stay visible whatever the cap
        records = records[:cap] + [{"kind": "truncated", "note": f"{len(records) - cap} more records; raise max_results to see them."}]
    out = records + failed
    return out, f"https://europepmc.org/search?query={httpx.QueryParams({'q': term})['q']}"


class _Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs += [value for key, value in attrs if key == "href" and value]


def _supplement_links(page, base):
    """Absolute URLs of anchors whose path ends in a supplementary-file extension (query strings allowed)."""
    parser = _Anchors()
    parser.feed(page)
    urls = []
    for href in parser.hrefs:
        try:
            url = httpx.URL(base).join(href.strip())
        except httpx.InvalidURL:
            continue
        if _SUPP_PATH.search(url.path):
            urls.append(str(url))
    return list(dict.fromkeys(urls))


def _related_deposit(client, doi):
    """A DOI linked from the article's Crossref record: a data deposit (e.g. figshare tables) or a preprint.
    The exact DOI is kept; a figshare version in the DOI or landing URL selects that version's files."""
    meta = _get(client, f"{CROSSREF}/{doi}", {}).json()["message"]
    landing = (meta.get("resource") or {}).get("primary", {}).get("URL") or f"https://doi.org/{doi}"
    record = {"kind": "related_item", "doi": doi, "title": (meta.get("title") or [None])[0],
              "type": meta.get("type"), "url": landing}
    found = re.search(r"figshare\.com/articles/(?:[^/]+/){0,2}?(\d+)(?:/(\d+))?/?$", str(httpx.URL(landing).copy_with(query=None)))
    if not found:
        return [record]
    doi_version = re.search(r"\.v(\d+)$", doi)
    version = found.group(2) or (doi_version.group(1) if doi_version else None)
    endpoint = f"https://api.figshare.com/v2/articles/{found.group(1)}" + (f"/versions/{version}" if version else "")
    article = _get(client, endpoint, {}).json()
    record.update({"licence": (article.get("license") or {}).get("name"), "figshare_version": version or "latest"})
    return [record] + [{"kind": "deposited_file", "name": f.get("name"), "size_bytes": f.get("size"),
                        "url": f.get("download_url"), "licence": record["licence"], "from": doi}
                       for f in article.get("files", [])]
