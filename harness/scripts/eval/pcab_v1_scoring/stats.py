"""PCa-Bench v1 statistics as pre-registered (docs/validation/PCA_BENCH_V1_PREREG_2026-10-18.md).

Input: bench_score.py TSVs. Paired item-level differences with a 95% percentile bootstrap over
items (10,000 resamples, seed 42). P01 excluded from the primary analysis.
Usage: stats.py OUT.json HOST=TSV[,TSV...] ...   (systems inside each TSV: A, B and optionally C)
"""
import csv
import json
import random
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f, delimiter="\t"))
    return rows


def pair(rows, x, y, key, exclude=("P01",)):
    by = defaultdict(dict)
    cat = {}
    for r in rows:
        if r["item"] in exclude:
            continue
        by[r["item"]][r["system"]] = float(r[key])
        cat[r["item"]] = r["category"]
    items = sorted(i for i in by if x in by[i] and y in by[i])
    diffs = [by[i][y] - by[i][x] for i in items]
    rng = random.Random(42)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) for _ in range(10000))
    per_cat = defaultdict(lambda: [0, 0, 0])
    for i in items:
        c = per_cat[cat[i]]
        c[0] += by[i][x]; c[1] += by[i][y]; c[2] += 1
    return {"items": len(items), x: sum(by[i][x] for i in items), y: sum(by[i][y] for i in items),
            "diff": sum(diffs), "ci95": [boots[249], boots[9749]],
            "by_category": {k: {x: v[0], y: v[1], "n": v[2]} for k, v in sorted(per_cat.items())}}


def status(rows):
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        out[r["system"]][r["status"]] += 1
    return {k: dict(v) for k, v in out.items()}


if __name__ == "__main__":
    result = {}
    for spec in sys.argv[2:]:
        host, paths = spec.split("=", 1)
        rows = load(paths.split(","))
        systems = sorted({r["system"] for r in rows})
        entry = {"status": status(rows)}
        for key in ("reward", "reward_first_line"):
            entry[key] = {"B_vs_A": pair(rows, "A", "B", key)}
            if "C" in systems:
                entry[key]["B_vs_C"] = pair(rows, "C", "B", key)
                entry[key]["C_vs_A"] = pair(rows, "A", "C", key)
        entry["P01_reported_separately"] = {r["system"]: r["reward"] for r in rows if r["item"] == "P01"}
        result[host] = entry
    json.dump(result, open(sys.argv[1], "w"), indent=1)
    print(json.dumps(result, indent=1))
