#!/usr/bin/env python3
"""Stored baselines for agent-independent arms (D-287): arm A (host alone) and arm C (Biomni) are run once per task set
and reused while their setup is unchanged; arm B is rerun after every agent change.

  record <eval_dir> <host_model> <arm> <run_dir>...   write ~/pca_agent_eval/baselines/<tasks_sha12>_<host>_<arm>.json
  check  <baseline.json> <launch_manifest.json>        print REUSE, or RERUN with every setup field that differs

The setup key holds what can move an A/C score: task set, rubric freeze, host model and effort, web search, timeout,
the harness/judge/runner script hashes and the R version. The agent commit is deliberately not part of it."""
import hashlib, json, sys
from pathlib import Path

B = Path.home() / "pca_agent_eval/baselines"
HARNESS = {"A": ["scripts/eval/same_llm_compare.py", "scripts/eval/process_bench.py"], "C": ["scripts/eval/biomni_eval1_runner.py"]}
SCORING = ["score_runs.py", "score_majority.py", "fingerprint.py"]  # plus the set's <set>_rules.py (s27_rules.py, s28_rules.py)


def setup_key(manifest, host, arm, run_json=None):
    h = manifest["hosts"][host]; s = manifest["script_sha256"]
    key = {"tasks_sha256": manifest["tasks_sha256"], "rubric_freeze_sha256": manifest["rubric_freeze_sha256"],
           "host": host, "effort": h.get("effort"), "web_search": manifest["web_search"] if arm == "A" else None,
           "timeout_minutes": manifest["timeout_minutes"],
           "scripts": {p: s.get(p) for p in HARNESS[arm] + sorted(k for k in s if k.endswith("_rules.py")) + SCORING}}
    if run_json:
        key["r_version"] = run_json.get("r_version")
    return key


def expected_runs(eval_dir, manifest, dirs):
    """Every (run_dir, task) the baseline must contain: each task in the launch task file, in each run dir."""
    tasks = [t["id"] for t in json.loads((Path(eval_dir) / manifest["tasks_file"]).read_text())]
    return {(d, t) for d in dirs for t in tasks}


def complete(b, expected):
    """Exactly the expected runs, each with a score; counts alone are not enough."""
    got = {(x["run_dir"], x["task"]) for x in b.get("runs", [])}
    return bool(expected) and got == expected and len(got) == len(b["runs"]) and all(
        x["score"] is not None for x in b["runs"])


def record(eval_dir, host, arm, dirs):
    e = Path(eval_dir); m = json.loads((e / "final_launch_manifest.json").read_text())
    maj = e / "sealed/judge_runs" / f"majority_scores_{arm}.json"
    scores = {(r, t): s for r, t, s, _ in json.loads(maj.read_text())} if maj.exists() else {}
    runs, rj0 = [], None
    for d in dirs:
        for t in sorted((e / d).glob("P*-T*")):
            rj = t / arm / "run.json"
            if not rj.exists():
                continue
            r = json.loads(rj.read_text()); rj0 = rj0 or r
            runs.append({"run_dir": d, "task": t.name, "exit": r.get("exit"), "seconds": r.get("seconds"),
                         "run_json_sha256": hashlib.sha256(rj.read_bytes()).hexdigest(), "score": scores.get((d, t.name))})
    expected = expected_runs(e, m, dirs)
    out = {"decision": "D-287", "arm": arm, "eval_dir": str(e), "setup": setup_key(m, host, arm, rj0),
           "expected_runs": [list(x) for x in sorted(expected)], "runs": runs}
    out["scores_complete"] = complete(out, expected)
    B.mkdir(parents=True, exist_ok=True)
    p = B / f"{m['tasks_sha256'][:12]}_{host}_{arm}.json"; p.write_text(json.dumps(out, indent=1))
    print(p, len(runs), "of", len(expected), "runs", "scores complete" if out["scores_complete"] else "INCOMPLETE (not reusable)")


def check(baseline, manifest):
    b = json.loads(Path(baseline).read_text()); m = json.loads(Path(manifest).read_text())
    old = b["setup"]; new = setup_key(m, old["host"], b["arm"])
    diff = [k for k in new if k != "scripts" and new[k] != old[k]]
    diff += [f"scripts:{p}" for p in new["scripts"] if new["scripts"][p] != old["scripts"].get(p)]
    # Coverage is revalidated, not taken from the stored flag; legacy baselines (no expected_runs) are checked
    # against the task file of their own eval dir and the run dirs they recorded.
    if b.get("expected_runs") is not None:
        expected = {tuple(x) for x in b["expected_runs"]}
    else:
        bm = json.loads((Path(b["eval_dir"]) / "final_launch_manifest.json").read_text())
        expected = expected_runs(b["eval_dir"], bm, sorted({x["run_dir"] for x in b.get("runs", [])}))
    if not complete(b, expected):
        diff.append("baseline incomplete (expected runs missing, unexpected or unscored)")
    print("REUSE" if not diff else "RERUN: " + ", ".join(diff))
    print("note: r_version and the host model build are checked from the first new run.json; a mismatch means rerun.")
    return not diff


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    record(a[0], a[1], a[2], a[3:]) if cmd == "record" else sys.exit(0 if check(*a) else 1)
