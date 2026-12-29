#!/usr/bin/env python3
"""Compare a fresh run of the analyses with the released result files and with the numbers printed in the paper.
Usage: python check_reproduced.py RELEASE_ROOT RERUN_ROOT (reproduce.sh calls it). Exit code 1 if anything differs."""
import csv, json, sys
from pathlib import Path

REL, NEW = Path(sys.argv[1]), Path(sys.argv[2])
load = lambda root, f: json.loads((root / f).read_text())
paper, failed = load(REL, "analysis/published_values.json"), 0


def close(a, b, tol):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return a == b
    return abs(a - b) <= tol


def report(label, ok, detail=""):
    global failed
    failed += not ok
    print(f"[{'ok' if ok else 'DIFFERS'}] {label}{' ' + detail if detail and not ok else ''}")


def printed(label, expected, got):
    """got must round to the printed value (half a unit of its last digit)."""
    bad = {k: (v, got.get(k)) for k, v in expected.items() if not close(v, got.get(k), 0 if isinstance(v, int) else 0.05 + 1e-9)}
    report(label, not bad, str(bad))


# Primary analyses: released result files, then Table 1
t1 = {**load(NEW, "analysis/primary/s27_primary_sonnet_luna.json"), **load(NEW, "analysis/primary/s27_primary_mm3_qwen.json")}
t2 = load(NEW, "analysis/primary/s28_primary_claude-sonnet-5-5_gpt-5.6-luna.json")
report("test 1 primary and exploratory results = test1/reports/S27_FINAL_2026-11-04.json", close(load(REL, "test1/reports/S27_FINAL_2026-11-04.json"), t1, 1e-9))
report("test 2 primary results = test2/reports/S28_PRIMARY_2026-11-08.json", close(load(REL, "test2/reports/S28_PRIMARY_2026-11-08.json"), t2, 1e-9))
for key, want in paper["table1"].items():
    test, host = key.split(" | "); r = (t1 if test == "test1" else t2)[host]
    printed(f"Table 1, {key}", want, {"mean_A": r["mean_A"], "mean_B": r["mean_B"], **{k: r["paper_block"][k] for k in ("diff", "lo", "hi")},
                                      "task_lo": r["task_level"]["lo"], "task_hi": r["task_level"]["hi"]})
table2 = load(NEW, "analysis/primary/table2.json")
for key, want in paper["table2"].items():
    printed(f"Table 3, {key}", want, table2[key])
# Test 3 and the sensitivity analyses that cover several tests
t3 = load(NEW, "analysis/primary/test3_results.json")
for key, want in paper["table1_test3"].items():
    printed(f"Table 1 and Appendix D, test3 | {key}", want, t3["primary"][key])
printed("contrasts between hosts (official)", paper["secondary_95"], t3["secondary_95"])
printed("execution items credited", paper["execution_credited"], t3["execution_credited"])
for rule, want in paper["access_rule_test3"].items():
    printed(f"test 3, access rule {rule}", want, t3["access_rule_test3"][rule])
for rule, want in paper["masked_by_rule"].items():
    printed(f"masked, {rule} rule", want, {k: t3["masked"][rule][k]["ci"] for k in want})
report("test 3 results = analysis/posthoc/masked_v2/test3_results.json", close(load(REL, "analysis/posthoc/masked_v2/test3_results.json"), t3, 1e-6))
# Post hoc analyses
for f, tol in (("posthoc/uniform_access_rows.json", 1e-9), ("posthoc/robustness_results.json", 1e-3), ("figures/posthoc_results.json", 1e-3),
               ("posthoc/masked/masked_results.json", 1e-9)):
    report(f"analysis/{f}", close(load(REL, f"analysis/{f}"), load(NEW, f"analysis/{f}"), tol))
for host, want in paper["posthoc_average"].items():
    printed(f"average of the two tests, {host}", want, load(NEW, "analysis/figures/posthoc_results.json")[host])
for key, want in paper["masked"].items():
    printed(f"masked re-judging, {key}", want, load(NEW, "analysis/posthoc/masked/masked_results.json")[key])
# Figures: source table must match; images are only checked for existence, because fonts and library versions change bytes
rows = lambda root: [{k: (round(float(v), 9) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v) for k, v in r.items()}
                     for r in csv.DictReader((root / "analysis/figures/fig2_source_per_paper.csv").open())]
report("figure 2 source table", rows(REL) == rows(NEW))
for f in sorted((REL / "analysis/figures").glob("*.png")):
    new = NEW / "analysis/figures" / f.name
    report(f"{f.stem} drawn", new.is_file() and new.stat().st_mtime > f.stat().st_mtime and new.stat().st_size > 10_000)
    print("       image", "identical to" if new.read_bytes() == f.read_bytes() else "differs in bytes from", "the released file")
print("ALL REPRODUCED" if not failed else f"{failed} CHECKS DIFFER")
sys.exit(1 if failed else 0)
