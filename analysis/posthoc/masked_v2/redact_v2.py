"""Corrected masking rule (v2). The original rule (redact.py) deleted every clause or line that held a marker. Inside programs this
could remove an assignment or a closing bracket and leave code that cannot run; in reports it removed text that the rubric may credit.
Here every marker is replaced in place by a neutral, identifier-safe word, in every text file; nothing is deleted."""
import re
from pathlib import Path
import redact
import json
CODE = {".py", ".r", ".R", ".Rmd", ".sh", ".ipynb"}
I = re.I
SUBS = [(re.compile(p, I), r) for p, r in [
    (r"\bD-2\d\d\b", "note"), (r"\bhost-computed,? not (?:source|agent)[- ]verified\b", "computed here"), (r"\bhost-computed\b", "computed here"),
    (r"\b(?:Researcher |Checkpoint |Plan )?Approvals?(?= (?:source|basis|came|for this|note)\b)", "Note"), (r"\bnot an? (?:interactive )?(?:researcher|reviewer)('s)? response\b", "as given"),
    (r"\bun-?admitted\b", "external"), (r"\b(?:the )?agent'?s? (?=tools?\b|datasets?\b|data\b|catalog\b|listed|supplementary|server|lookup)", "helper "),
    (r"\bagent-(?=listed|admitted|approved|run\b)", "helper-"),
    (r"RESEARCHER_POLICY", "TASK_NOTE"), (r"\b(fixed|scoped) evaluation policy\b", r"\1 task note"), (r"\beval-policy-approver\b", "reviewer"),
    (r"\b(?:not|non)([- ])admitted\b", r"public\1external"), (r"\badmitted\b", "listed"), (r"\badmission\b", "listing"),
    (r"\bagent([- ])verified\b", r"source\1verified"), (r"\bagent([- ])executable\b", r"tool\1executable"),
    (r"\b(?:pca|the|agent)[ ]catalog\b", "source list"),
    (redact.TOOLS, "helper_tool"), (r"\bmcp__\w+", "helper_tool"), (r"\bMCP\b", "helper"),
    (r"\bprostate([ _-])cancer([ _-])agent\b(?!_eval)", r"helper\1helper\2tool"), (r"\bpca([_-])agent\b(?!_eval)", r"helper\1tool"),
    (r"\bresearcher-directed\b", "requested"), (r"\binteractive researcher\b", "reviewer"), (r"\bCheckpoint approval\b", "Checkpoint note"),
    (r"(?<=[\"'])(?:researcher_)?approval(?:_note|_basis|s)?(?=[\"'])", "note"), (r"\b(?:researcher_)?approval(?:_note|_basis|s)?(?=\s*=)", "note"),
    (r"ASSOCIATION_ONLY", "ASSOCIATION"),
    (r"/Users/\w+/pca_agent_eval/[\w./-]*", "/work/path"), (r"~?/?pca_agent_eval/[\w./-]*", "/work/path"),
]]
def redact_code(s):
    for p, r in SUBS: s = p.sub(r, s)
    return s
def _walk(o):
    if isinstance(o, dict):
        return {("note" if re.fullmatch(r"(?:researcher_)?approval(?:_note|_basis|s)?", k, I) else redact_code(k)): _walk(v) for k, v in o.items()}
    if isinstance(o, list): return [_walk(v) for v in o]
    return redact_code(o) if isinstance(o, str) else o
def redact_file(f):
    old = f.read_text(errors="replace")
    if f.suffix == ".json":
        try: obj = json.loads(old)
        except ValueError: return old, redact_code(old)
        new = _walk(obj)
        return old, (old if new == obj else json.dumps(new, indent=1))
    return old, redact_code(old)
def redact_dir(d):
    n = 0
    for f in Path(d).rglob("*"):
        if f.is_file() and f.suffix in redact.TEXT:
            old, new = redact_file(f)
            if new != old: f.write_text(new); n += 1
    return n
