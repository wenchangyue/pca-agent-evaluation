#!/usr/bin/env python3
"""Corrected masked re-judging (rule v2) of held-out test 2 and the frontier-host test. A bundle whose v2 text equals its original-rule
text reuses the three original masked verdicts (identical judge input); every other bundle is judged three times with the official judge.
Usage: run_v2.py count | judge [WORKERS] | score"""
import collections, hashlib, importlib.util, json, os, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path("DEVELOPMENT_REPOSITORY"); E = Path.home() / "pca_agent_eval"; H = Path(__file__).resolve().parent
sys.path.insert(0, str(R / "scripts/eval")); sys.path.insert(0, str(H)); sys.path.insert(0, str(E / "pcab12_frontier")); os.environ["PATH"] = str(E / "pcab12_frontier/bin") + ":" + os.environ["PATH"]
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
pb = load("pb", R / "scripts/eval/process_bench.py"); ej = load("ej", E / "pcab12_frontier/sealed/evaluate_judge.py")
import redact, redact_v2
RULES = {root: load("rules_" + root, E / root / "s28_rules.py") for root in ("pcab11", "pcab12_frontier")}
TESTS = {"pcab11": (("sonnet", "luna"), E / "paper_posthoc/masked/verdicts"), "pcab12_frontier": (("opus56", "astra63"), E / "pcab12_frontier/masked/verdicts")}
REPS = ("m1", "m2", "m3")
name = lambda r, t, a: f"{r}_{t}.json" if a == "A" else f"{r}_{t}_{a}.json"
def jobs(): return [(root, f"fin{i}_{h}", f"P11-T{t}", a) for root, (hs, _) in TESTS.items() for i in (1, 2, 3) for h in hs for t in range(1, 15) for a in "AB"]
def digest(d): return hashlib.sha256(b"".join(str(f.relative_to(d)).encode() + b"\0" + f.read_bytes() for f in sorted(Path(d).rglob("*")) if f.is_file())).hexdigest()
def build(job, dest, rule):
    root, r, t, a = job; J = E / root / "sealed/judge_runs"
    pb.bundle(E / root / r / t / a, dest, question=(J / f"question_{t}.md").read_text()); restore_inventory(job, dest); rule.redact_dir(dest)
ORIGINAL = json.loads((H / "original_inventories.json").read_text())  # 30 test 2 runs whose files over 2 MB were removed locally on 2026-12-22
def restore_inventory(job, dest):
    old = ORIGINAL.get("/".join(job[1:])) if job[0] == "pcab11" else None
    if old: (dest / "inventory.json").write_text(json.dumps(old, indent=1) + "\n")
def same(job):
    with tempfile.TemporaryDirectory(prefix="m2-") as tmp:
        build(job, Path(tmp) / "1", redact); build(job, Path(tmp) / "2", redact_v2); return digest(Path(tmp) / "1") == digest(Path(tmp) / "2")
def reuse():
    f = H / "reuse.json"
    if not f.exists(): f.write_text(json.dumps([[*j, same(j)] for j in jobs()]))
    return {tuple(x[:4]): x[4] for x in json.loads(f.read_text())}
def where(job, rep, ru):
    root, r, t, a = job; return (TESTS[root][1] if ru[job] else H / "verdicts" / root) / rep / name(r, t, a)
def judge_one(x):
    job, rep, ru = x; v = where(job, rep, ru); root, r, t, a = job
    if v.exists() and "verdicts" in json.loads(v.read_text()): return
    assert not ru[job], v
    v.parent.mkdir(parents=True, exist_ok=True); S = E / root / "sealed"
    with tempfile.TemporaryDirectory(prefix="m2-") as tmp:
        b = Path(tmp) / "submission"; build(job, b, redact_v2); pb.judge(b, S / f"judge_runs/rubric_{t}.json", S / "judge_prompt.md", v, as_is=True)
def score(original=False):
    ru = {j: True for j in jobs()} if original else reuse(); rubrics = RULES["pcab12_frontier"].frozen_rubrics(require_final=True); off = {}; rows = []
    for root in TESTS:
        for a in "AB":
            for x in json.loads((E / root / f"sealed/judge_runs/majority_scores_{a}.json").read_text()): off[(root, x[0], x[1], a)] = x[2]
    for job in jobs():
        root, r, t, a = job; reps = [json.loads(p.read_text()).get("verdicts") for p in (where(job, d, ru) for d in REPS) if p.exists()]
        reps = [RULES[root].authorize_infra(v, r, t, E / root / r / t / a) for v in reps if v and RULES[root].valid_verdicts(v, rubrics[t])]; merged = []
        for item in (reps[0] if reps else []):
            top, n = collections.Counter(next(x["verdict"] for x in rep if x["item_id"] == item["item_id"]) for rep in reps).most_common(1)[0]
            merged.append({**item, "verdict": top if n > len(reps) / 2 else "FAIL"})
        rows.append(dict(test=root, run=r, task=t, arm=a, masked=ej.score(rubrics[t], merged)["final_score"] if reps else None, official=off[job], n_valid=len(reps), rejudged=not ru[job]))
    if original: return rows
    (H / "masked_v2_rows.json").write_text(json.dumps(rows, indent=1)); print(len(rows), collections.Counter(x["n_valid"] for x in rows), "rejudged", sum(x["rejudged"] for x in rows))
if __name__ == "__main__":
    ru = reuse(); print("bundles", len(ru), "reuse", sum(ru.values()), "judge calls", 3 * (len(ru) - sum(ru.values())), collections.Counter((j[1].split("_")[1], j[3]) for j in ru if not ru[j]))
    if sys.argv[1] == "judge":
        js = [(j, d, ru) for d in REPS for j in jobs() if not ru[j]]
        with ThreadPoolExecutor(int(sys.argv[2])) as p: list(p.map(judge_one, js))
        score()
    elif sys.argv[1] == "score": score()
