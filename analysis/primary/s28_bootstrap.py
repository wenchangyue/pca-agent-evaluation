#!/usr/bin/env python3
"""S-28 co-primary analysis as pre-registered (PCA_AGENT_BENCHMARK_V5_S28_PREREG_2026-11-07.md, "Endpoints and analysis").
Task score = mean over the host's valid replicates; paper score = mean of its two tasks (P11-T(2k-1), P11-T(2k) share one
DOI); paired paper-block percentile bootstrap, 10,000 resamples, seed 42, 97.5% CI per co-primary (Bonferroni).
Sensitivity: paired task-level bootstrap over 14 tasks. Reads majority_scores_{A,B}.json; prints and writes s28_primary.json.
Exploratory hosts add arm C (Biomni) after "|": host:A/B roots|C roots; then B-C and A-C are reported too.
Usage: python3 s28_bootstrap.py conf host:rep_root,...[|c_root,...] ..."""
import json, sys
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parent; J = E.parents[1] / "test2/scores"
CONF = float(sys.argv[1]); HOSTS = dict(a.split(":") for a in sys.argv[2:])
TASKS = [f"P11-T{i}" for i in range(1, 15)]; PAPERS = [TASKS[i:i + 2] for i in range(0, 14, 2)]


def task_means(arm, roots):
    rows = json.loads((J / f"majority_scores_{arm}.json").read_text())
    by = {t: [s for r, tt, s, _ in rows if r in roots and tt == t and s is not None] for t in TASKS}
    return {t: (float(np.mean(v)) if v else None) for t, v in by.items()}, {t: len(v) for t, v in by.items()}


def boot(units, B=10_000, seed=42):
    rng = np.random.default_rng(seed); d = np.array(units)
    stats = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    a = (1 - CONF) / 2
    return float(d.mean()), float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


out = {}
def compare(X, Y):
    kept = [t for t in TASKS if X[t] is not None and Y[t] is not None]
    papers = [np.mean([X[t] for t in p if t in kept]) - np.mean([Y[t] for t in p if t in kept]) for p in PAPERS if any(t in kept for t in p)]
    if len(papers) < 3:
        return "not estimable"
    m, lo, hi = boot(papers); _, tlo, thi = boot([X[t] - Y[t] for t in kept])
    return {"diff": m, "lo": lo, "hi": hi, "task_lo": tlo, "task_hi": thi, "n_papers": len(papers), "tasks_dropped": [t for t in TASKS if t not in kept]}


for host, spec in HOSTS.items():
    roots, _, croots = spec.partition("|")
    roots = roots.split(","); A, nA = task_means("A", roots); B, nB = task_means("B", roots)
    kept = [t for t in TASKS if A[t] is not None and B[t] is not None]
    papers = []
    for p in PAPERS:
        ts = [t for t in p if t in kept]
        if ts:
            papers.append((p[0], np.mean([B[t] for t in ts]) - np.mean([A[t] for t in ts]), np.mean([A[t] for t in ts]), np.mean([B[t] for t in ts])))
    res = {"replicates_A": nA, "replicates_B": nB, "tasks_dropped": [t for t in TASKS if t not in kept],
           "n_papers": len(papers), "mean_A": float(np.mean([A[t] for t in kept])), "mean_B": float(np.mean([B[t] for t in kept])),
           "per_paper": {p: {"A": a, "B": b, "B_minus_A": d} for p, d, a, b in papers},
           "per_task": {t: {"A": A[t], "B": B[t]} for t in TASKS}}
    if len(papers) >= 3:
        m, lo, hi = boot([d for _, d, _, _ in papers]); res["paper_block"] = {"diff": m, "lo": lo, "hi": hi, "established": lo > 0}
        m, lo, hi = boot([B[t] - A[t] for t in kept]); res["task_level"] = {"diff": m, "lo": lo, "hi": hi}
    else:
        res["paper_block"] = "not estimable"
    if croots:
        C, nC = task_means("C", croots.split(",")); res["replicates_C"] = nC; res["per_task_C"] = C
        res["mean_C"] = float(np.mean([v for v in C.values() if v is not None]))
        for name, (X, Y) in {"B_minus_C": (B, C), "A_minus_C": (A, C)}.items():
            res[name] = c = compare(X, Y)
            print(f"   {name}: {c['diff']:+.1f} [{c['lo']:+.1f}, {c['hi']:+.1f}] ({CONF:.1%}), task-level [{c['task_lo']:+.1f}, {c['task_hi']:+.1f}]" if isinstance(c, dict) else f"   {name}: {c}")
    out[host] = res
    pb = res["paper_block"]
    if isinstance(pb, dict):
        print(f"{host}: A {res['mean_A']:.1f}  B {res['mean_B']:.1f}  papers {res['n_papers']}  "
              f"paper-block B-A {pb['diff']:+.1f} [{pb['lo']:+.1f}, {pb['hi']:+.1f}] ({CONF:.1%})  "
              f"task-level [{res['task_level']['lo']:+.1f}, {res['task_level']['hi']:+.1f}]  established={pb['established']}")
    else:  # fewer than 3 papers remain (pre-registered): reported, and written below like any other result
        print(f"{host}: papers {res['n_papers']}  paper-block B-A {pb}")
    for p, v in res["per_paper"].items():
        print(f"   {p}/{int(p.split('T')[1]) + 1}: A {v['A']:.1f}  B {v['B']:.1f}  diff {v['B_minus_A']:+.1f}")
(E / f"s28_primary_{'_'.join(HOSTS)}.json").write_text(json.dumps(out, indent=1))
