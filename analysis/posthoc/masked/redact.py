"""Phrase-level masking of agent-condition markers in a judge bundle (text files only; tables untouched)."""
import re
from pathlib import Path
TOOLS = r"pca_(?:check_deliverable|check_independence|context_integrity|context_requirements|find_data|focused_registry_\w*|lookup|next_step|pubmed_query_semantic_validator|research_agent|run_analysis|skills|workflow_guide)"
SUBS = [
    # whole clauses / sentences about approval, policy and agent labels
    (r"[^.\n]*\bRESEARCHER_POLICY(?:\.md)?\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\b(?:fixed|scoped) evaluation policy\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\beval-policy-approver\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\b(?:not|non)[- ]admitted analysis\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\badmitted(?: agent)? (?:dataset|data|analysis|analyses|catalog|tools?)\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\bagent[- ]verified\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\b(?:pca_agent|pca-agent|prostate[ _-]cancer[ _-]agent)\b(?!_eval)[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*`?" + TOOLS + r"`?[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\b(?:MCP|mcp__\w+)\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\bresearcher-directed\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\b(?:agent|PCA|pca) catalog\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\bthe catalog (?:has|does|contains|lacks)\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\b(?:admitted-tool|admission note|agent-executable|admitted \w+ dataset)\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\bCheckpoint approval\b[^.\n]*(?:\.|$)", ""),
    (r"[^.\n]*\binteractive researcher\b[^.\n]*(?:\.|$)", ""),
    (r"\"(?:researcher_)?approval(?:_note|_basis|s)?\"(?=\s*:)", '"note"'),
    (r"\bStatus:\s*ASSOCIATION_ONLY\.?", ""),
    (r"\(?\bASSOCIATION_ONLY\b\)?[;,.]?", ""),
    (r"\bLabel(?:led|s)?:\s*(?=\n|$)", ""),
    (r"/Users/\w+/pca_agent_eval/\S*", "<path>"),
    (r"~?/?pca_agent_eval/\S*", "<path>"),
]
SUBS = [(re.compile(p, re.I | re.M), r) for p, r in SUBS]
BROAD = re.compile(r"RESEARCHER_POLICY|evaluation policy|admitted|agent|ASSOCIATION_ONLY|approv|" + TOOLS + r"|\bMCP\b|pca_agent", re.I)
TEXT = {".md", ".txt", ".py", ".r", ".R", ".Rmd", ".sh", ".json", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".ipynb", ".lock"}
def redact_text(s):
    for p, r in SUBS:
        s = p.sub(r, s)
    return s
import json
def _walk(o):
    if isinstance(o, dict):
        return {("note" if re.fullmatch(r"(?:researcher_)?approval(?:_note|_basis|s)?", k, re.I) else k): _walk(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_walk(v) for v in o]
    return redact_text(o) if isinstance(o, str) else o
def redact_file(f):
    old = f.read_text(errors="replace")
    if f.suffix == ".json":
        try:
            obj = json.loads(old)
        except ValueError:
            return old, redact_text(old)
        new_obj = _walk(obj)
        return old, (old if new_obj == obj else json.dumps(new_obj, indent=1))
    return old, redact_text(old)
def redact_dir(d):
    changed = 0
    for f in Path(d).rglob("*"):
        if f.is_file() and f.suffix in TEXT:
            old, new = redact_file(f)
            if new != old:
                f.write_text(new); changed += 1
    return changed
def residual(d):
    out = []
    for f in Path(d).rglob("*"):
        if f.is_file() and f.suffix in TEXT:
            for line in f.read_text(errors="replace").splitlines():
                for m in BROAD.finditer(line):
                    out.append((f.name, m.group(0).lower(), line.strip()[:200]))
    return out
