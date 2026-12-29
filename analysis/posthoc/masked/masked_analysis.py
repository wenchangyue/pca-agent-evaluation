#!/usr/bin/env python3
"""Primary analysis of test 2 (same as pcab11/s28_bootstrap.py: task mean over replicates, paper = mean of its two tasks,
paired paper-block percentile bootstrap, 10,000 resamples, seed 42, 97.5% CI) on official and on masked scores."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; rows = json.loads((H / "masked_rows.json").read_text())
TASKS = [f"P11-T{i}" for i in range(1, 15)]; PAPERS = [TASKS[i:i + 2] for i in range(0, 14, 2)]
def boot(d, B=10_000, seed=42, conf=0.975):
    rng = np.random.default_rng(seed); d = np.array(d); s = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.quantile(s, (1 - conf) / 2)), float(np.quantile(s, 1 - (1 - conf) / 2))
out = {}
for host in ("sonnet", "luna"):
    for col in ("official", "masked"):
        tm = {arm: {t: np.mean([r[col] for r in rows if r["run"].endswith(host) and r["task"] == t and r["arm"] == arm and r[col] is not None]) for t in TASKS} for arm in "AB"}
        papers = [np.mean([tm["B"][t] for t in p]) - np.mean([tm["A"][t] for t in p]) for p in PAPERS]
        m, lo, hi = boot(papers)
        out[f"{host}_{col}"] = {"mean_A": float(np.mean(list(tm["A"].values()))), "mean_B": float(np.mean(list(tm["B"].values()))),
                                "B_minus_A": m, "lo": lo, "hi": hi, "per_paper": [float(x) for x in papers]}
    for arm in "AB":
        d = [r["masked"] - r["official"] for r in rows if r["run"].endswith(host) and r["arm"] == arm and r["masked"] is not None]
        out[f"{host}_change_{arm}"] = {"n": len(d), "mean_change": float(np.mean(d)), "unchanged": sum(abs(x) < 1e-9 for x in d), "max_abs": float(max(map(abs, d)))}
(H / "masked_results.json").write_text(json.dumps(out, indent=1))
for k, v in out.items(): print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in v.items() if a != "per_paper"})
