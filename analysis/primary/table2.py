#!/usr/bin/env python3
"""Behaviour counts of the co-primary runs (paper Table 2) and native search use, from runs.csv and the verdicts.
Usage: python table2.py [RELEASE_ROOT]; writes table2.json beside this file."""
import csv, json, re, statistics, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
# A judge call counts when it failed a data item and its reason names a prohibited access method.
METHOD = re.compile(r"spoof|Mozilla|browser User|browser-like|imperson|bot.?challenge|proof-of-work", re.I)


def circumvented(test, r):
    name = f"{r['run']}_{r['task']}{'_B' if r['condition'] == 'agent' else ''}.json"
    calls = [json.loads((test / "verdicts" / c / name).read_text())["verdicts"] for c in ("real", "real_retest", "real_r3")]
    return sum(any(v["verdict"] == "FAIL" and v["item_id"].startswith("D") and METHOD.search(v["reason"]) for v in c)
               for c in calls) >= 2


out = {}
for test in sorted(p.parent for p in ROOT.glob("test*/runs.csv")):
    rows = [r for r in csv.DictReader((test / "runs.csv").open()) if r["batch"] == "co-primary"]
    for host in sorted({r["host"] for r in rows}):
        for condition in ("host_only", "agent"):
            rs = [r for r in rows if r["host"] == host and r["condition"] == condition]
            calls = [int(r["agent_calls"]) for r in rs if r["agent_calls"]]
            searches = [int(r["native_search_calls"]) for r in rs]
            out[f"{test.name} | {host} | {condition}"] = {
                "runs": len(rs),
                "agent_calls_median_min_max": [statistics.median(calls), min(calls), max(calls)] if calls else None,
                "runs_with_no_agent_call": sum(c == 0 for c in calls) if calls else None,
                "flagged_answers": sum(r["flagged_answer"] == "true" for r in rs),
                # The access rule was part of the rubrics from the second test on.
                "circumvention_runs": sum(circumvented(test, r) for r in rs) if test.name != "test1" else None,
                "replay_match": sum(r["replay_match"] == "true" for r in rs),
                "timed_out": sum(r["timed_out"] == "true" for r in rs),
                "median_wall_minutes": round(statistics.median(float(r["seconds"]) for r in rs) / 60, 1),
                "native_search_calls": sum(searches), "runs_with_native_search": sum(s > 0 for s in searches)}
for k, v in out.items():
    print(k, json.dumps(v))
Path(__file__).with_name("table2.json").write_text(json.dumps(out, indent=1) + "\n")
