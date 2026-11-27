#!/usr/bin/env python3
"""Post hoc masked re-judging of test 2 (S-28). For every co-primary run: build the official blinded bundle,
mask agent-condition markers (redact.py), and judge it three times with the official judge (same prompt, rubric,
model and settings via process_bench.judge). Scoring mirrors pcab11/score_majority.py.
Usage: python run_masked.py judge [WORKERS] [--limit N] | python run_masked.py score"""
import collections, importlib.util, json, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
R = Path("/Users/wenchang/prostate cancer agent"); P = Path.home() / "pca_agent_eval/pcab11"; S = P / "sealed"; J = S / "judge_runs"
H = Path(__file__).resolve().parent; OUT = H / "verdicts"
sys.path.insert(0, str(R / "scripts/eval")); sys.path.insert(0, str(P)); sys.path.insert(0, str(H))
spec = importlib.util.spec_from_file_location("pb", R / "scripts/eval/process_bench.py"); pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
spec = importlib.util.spec_from_file_location("ej", S / "evaluate_judge.py"); ej = importlib.util.module_from_spec(spec); spec.loader.exec_module(ej)
import s28_rules, redact
REPS = ("m1", "m2", "m3"); RUNS = [f"fin{i}_{h}" for i in (1, 2, 3) for h in ("sonnet", "luna")]
def name(r, t, arm): return f"{r}_{t}.json" if arm == "A" else f"{r}_{t}_{arm}.json"
def jobs():
    return [(r, t.name, arm) for r in RUNS for t in sorted((P / r).glob("P11-*")) for arm in "AB"
            if (t / arm / "run.json").exists() and json.loads((t / arm / "run.json").read_text()).get("seconds") is not None]
def judge_one(job):
    (r, t, arm), rep = job
    v = OUT / rep / name(r, t, arm)
    if v.exists() and "verdicts" in json.loads(v.read_text()):
        return
    v.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mask-") as tmp:
        b = Path(tmp) / "submission"
        pb.bundle(P / r / t / arm, b, question=(J / f"question_{t}.md").read_text())
        redact.redact_dir(b)
        pb.judge(b, J / f"rubric_{t}.json", S / "judge_prompt.md", v, as_is=True)
def score():
    rubrics = s28_rules.frozen_rubrics(require_final=True); rows = []
    for r, t, arm in jobs():
        a = P / r / t / arm
        reps = [json.loads((OUT / d / name(r, t, arm)).read_text()).get("verdicts") for d in REPS if (OUT / d / name(r, t, arm)).exists()]
        reps = [s28_rules.authorize_infra(v, r, t, a) for v in reps if v and s28_rules.valid_verdicts(v, rubrics[t])]
        if not reps:
            rows.append(dict(run=r, task=t, arm=arm, masked=None, n_valid=0)); continue
        merged = []
        for item in reps[0]:
            votes = [next(x["verdict"] for x in rep if x["item_id"] == item["item_id"]) for rep in reps]
            top, n = collections.Counter(votes).most_common(1)[0]
            merged.append({**item, "verdict": top if n > len(reps) / 2 else "FAIL"})
        rows.append(dict(run=r, task=t, arm=arm, masked=ej.score(rubrics[t], merged)["final_score"], n_valid=len(reps)))
    off = {(x[0], x[1], arm): x[2] for arm in "AB" for x in json.loads((J / f"majority_scores_{arm}.json").read_text())}
    for row in rows: row["official"] = off[(row["run"], row["task"], row["arm"])]
    (H / "masked_rows.json").write_text(json.dumps(rows, indent=1))
    print("runs", len(rows), "scored", sum(r["masked"] is not None for r in rows), "valid verdicts", collections.Counter(r["n_valid"] for r in rows))
if __name__ == "__main__":
    if sys.argv[1] == "judge":
        js = [(j, rep) for rep in REPS for j in jobs()]
        if "--limit" in sys.argv: js = js[:int(sys.argv[sys.argv.index("--limit") + 1])]
        with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1) as pool:
            list(pool.map(judge_one, js))
        print("verdict files", sum(1 for _ in OUT.rglob("*.json")))
    else:
        score()
