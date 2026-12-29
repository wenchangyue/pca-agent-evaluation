#!/usr/bin/env python3
"""Score each run from the per-item majority of three independent judge verdicts (real, real_retest, real_r3).
A single flipped critical item can move a task score by ~45 points, so one judge call is not stable enough.
Prints scores only (no rubric content). Usage: ARM=A python3 score_majority.py <run roots...>"""
import collections, importlib.util, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fingerprint
S = Path.home() / "pca_agent_eval/pcab12_frontier/sealed"; P = S.parent; J = S / "judge_runs"
spec = importlib.util.spec_from_file_location("ej", S / "evaluate_judge.py"); ej = importlib.util.module_from_spec(spec); spec.loader.exec_module(ej)
import s28_rules
rubrics = s28_rules.frozen_rubrics(require_final=os.environ.get("CALIBRATION") != "1")

ARM = os.environ.get("ARM", "A"); REPS = ("real", "real_retest", "real_r3")
def name(r, t): return f"{r}_{t}.json" if ARM == "A" else f"{r}_{t}_{ARM}.json"
rows, flips = [], 0
for r in sys.argv[1:]:
    for t in sorted(p.name for p in (P / r).glob("P11-*")):
        arm = P / r / t / ARM
        if not (arm / "run.json").exists():
            continue
        fp = fingerprint.fingerprint(arm, t)  # only verdicts on the current submission count
        reps = [json.loads((J / d / name(r, t)).read_text())["verdicts"] for d in REPS if fingerprint.valid(J / d / name(r, t), fp)]
        reps = [s28_rules.authorize_infra(v, r, t, arm) for v in reps if s28_rules.valid_verdicts(v, rubrics[t])]
        if not reps:  # pre-registered: no valid verdict -> missing run
            rows.append((r, t, None, "0/3 verdicts")); print(r, t, ARM, "missing", 0); continue
        merged = []
        for item in reps[0]:
            votes = [next(x["verdict"] for x in rep if x["item_id"] == item["item_id"]) for rep in reps]
            top, n = collections.Counter(votes).most_common(1)[0]
            flips += len(set(votes)) > 1
            # Majority of the valid verdicts (3, 2 or 1); any split without a majority counts as FAIL.
            merged.append({**item, "verdict": top if n > len(reps) / 2 else "FAIL"})
        s = ej.score(rubrics[t], merged)
        single = [ej.score(rubrics[t], rep)["final_score"] for rep in reps]
        rows.append((r, t, s["final_score"], single))
        print(r, t, ARM, "majority", s["final_score"], "single", single)
(J / f"majority_scores_{ARM}.json").write_text(json.dumps(rows))
print("items with any disagreement:", flips)
