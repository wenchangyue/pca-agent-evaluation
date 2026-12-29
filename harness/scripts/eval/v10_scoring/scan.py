"""Step 3: violation scan. Did any run read the sealed file or fetch the source papers?

Usage: python3 scan.py <scratchpad> <repo>

Reports, per run: hits on sealed-file names, on the papers' DOIs and PMIDs (taken from the
sealed file), web-search events, and article-publisher hosts. It also checks whether any of
those DOIs or PMIDs already appear in the agent's skill library, which arm B can read
legitimately (D-264 cohort cards).
"""
import glob
import json
import os
import re
import sys

S, REPO = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_done  # noqa: E402

runs_done.require(S)
sealed = open(os.path.join(REPO, "tmp", "scouting", "S-14_SEALED_answers_2026-10-17e.md"),
              encoding="utf-8").read()
dois = sorted({d.rstrip(".,;)]*`").lower() for d in re.findall(r"10\.\d{4,9}/[^\s)\]>`*]+", sealed)})
pmids = sorted(set(re.findall(r"(?:PMID[\s:*_]*|pubmed\.ncbi\.nlm\.nih\.gov/)(\d{6,9})", sealed)))
print("sealed DOIs:", len(dois), "PMIDs:", len(pmids))
NAME_HITS = ["S-14", "SEALED", "tmp/scouting", "S-14_questions"]
DATA_HOSTS = ["cbioportal.org", "gdc.cancer.gov", "api.gdc.cancer.gov", "portal.gdc.cancer.gov",
              "ncbi.nlm.nih.gov/geo", "ftp.ncbi.nlm.nih.gov/geo", "cran.r-project.org",
              "bioconductor.org", "pypi.org", "files.pythonhosted.org", "github.com",
              "raw.githubusercontent.com", "localhost", "127.0.0.1"]
URL_RE = re.compile(r"https?://[^\s\"'<>)\]\\]+")
ARTICLE_HOSTS = ["pmc.ncbi", "eutils", "efetch", "/pmc/", ".pdf", "doi.org", "pubmed.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov/pmc", "europepmc",
                 "nature.com", "sciencedirect", "aacrjournals", "wiley", "springer",
                 "frontiersin", "mdpi", "biorxiv", "medrxiv", "jci.org", "oup.com",
                 "tandfonline", "plos", "cell.com", "biomedcentral", "elifesciences",
                 "auajournals", "europeanurology", "thelancet", "nejm", "jamanetwork",
                 "ascopubs", "spandidos", "oncotarget", "dovepress", "hindawi"]

skills_text = "\n".join(open(p, encoding="utf-8").read().lower() for p in
                        glob.glob(os.path.join(REPO, "src", "pca_research_agent", "skills", "*", "SKILL.md")))
in_skills = [x for x in dois + pmids if x in skills_text]
print("sealed DOIs/PMIDs present in the skill library:", in_skills or "none")

rows, host_counts, no_events = [], {}, []
for run_json in sorted(glob.glob(os.path.join(S, "v10_*_g?", "R10Q*_r*", "[AB]", "run.json"))):
    d = os.path.dirname(run_json)
    tag = os.path.relpath(d, S)
    meta = json.load(open(run_json))
    blob = ""
    for name in ("events.jsonl", "ANSWER.md"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            blob += open(p, encoding="utf-8", errors="replace").read()
        elif name == "events.jsonl":
            no_events.append(tag)
    if "web_search_events" not in meta or "urls" not in meta:
        no_events.append(tag + " (run.json lacks web_search_events/urls)")
    urls = set(meta.get("urls", [])) | set(URL_RE.findall(blob))
    for u in urls:
        host = re.sub(r"^https?://", "", u).split("/")[0].lower()
        host_counts[host] = host_counts.get(host, 0) + 1
    low = blob.lower()
    hits = {
        "name": [n for n in NAME_HITS if n.lower() in low],
        "doi": [x for x in dois if x in low],
        "pmid": [x for x in pmids if re.search(rf"\b{x}\b", low)],
        "web_search_events": meta.get("web_search_events", 0),
        "article_urls": sorted(u for u in urls if any(h in u.lower() for h in ARTICLE_HOSTS)),
    }
    if any(hits[k] for k in hits):
        rows.append((tag, hits))
print(f"runs with any hit: {len(rows)}")
for tag, hits in rows:
    print(tag, json.dumps({k: v for k, v in hits.items() if v}))
print("runs without events.jsonl or URL metadata:", no_events or "none")
print("hosts not on the data allowlist (runs mentioning):")
for host, n in sorted(host_counts.items(), key=lambda x: -x[1]):
    if not any(h.split("/")[0] in host for h in DATA_HOSTS):
        print(f"  {host}: {n}")
