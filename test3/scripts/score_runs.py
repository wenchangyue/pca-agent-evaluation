#!/usr/bin/env python3
"""Replay, judge (blinded bundle) and score real screening runs; prints scores only (no rubric content)."""
import importlib.util, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
S = Path.home() / "pca_agent_eval/pcab12_frontier/sealed"; P = S.parent; R = Path("/Users/wenchang/prostate cancer agent")
spec = importlib.util.spec_from_file_location("ej", S / "evaluate_judge.py"); ej = importlib.util.module_from_spec(spec); spec.loader.exec_module(ej)
import hashlib, os
sys.path.insert(0, str(Path(__file__).resolve().parent)); import fingerprint
import s28_rules
rubrics = s28_rules.frozen_rubrics(require_final=os.environ.get("CALIBRATION") != "1")

REP = os.environ.get("REP", "")  # independent judge repetition: "", "retest", "r3"
out = S / "judge_runs" / ("real" + (f"_{REP}" if REP else "")); out.mkdir(parents=True, exist_ok=True)
questions = {q["id"]: q["question"] for q in json.loads(Path("/Users/wenchang/prostate cancer agent/tmp/scouting/S-28_v5_questions_2026-11-07.json").read_text())}
for t, v in rubrics.items():
    (S / "judge_runs" / f"rubric_{t}.json").write_text(json.dumps(v))
    (S / "judge_runs" / f"question_{t}.md").write_text(questions[t])
import os
ARM = os.environ.get("ARM", "A")
jobs = [(r, t.name, t / ARM) for r in sys.argv[1:] for t in sorted((P / r).glob("P11-*")) if (t / ARM / "run.json").exists()
        and json.loads((t / ARM / "run.json").read_text()).get("seconds") is not None]
def one(job):
    r, t, arm = job
    rj = arm / "replay.json"
    if rj.exists() and rj.stat().st_mtime < (arm / "run.json").stat().st_mtime:  # replay of a superseded attempt
        stale = S / "judge_runs" / "superseded_replays" / r / t / arm.name; stale.mkdir(parents=True, exist_ok=True)
        rj.rename(stale / "replay.json")
        if (arm / "replay").exists(): (arm / "replay").rename(stale / "replay")
    s28_rules.ensure_replays(r, t, arm)
    verdict = out / (f"{r}_{t}.json" if ARM == "A" else f"{r}_{t}_{ARM}.json")
    fp = fingerprint.fingerprint(arm, t)
    if verdict.exists() and not fingerprint.valid(verdict, fp):  # failed call, or a verdict on other material
        stale = S / "judge_runs" / "superseded" / out.name; stale.mkdir(parents=True, exist_ok=True)
        verdict.rename(stale / verdict.name)
        if fingerprint.sidecar(verdict).exists(): fingerprint.sidecar(verdict).rename(stale / fingerprint.sidecar(verdict).name)
    if not verdict.exists():
        subprocess.run([str(R / ".venv/bin/python"), str(R / "scripts/eval/process_bench.py"), "judge", "--arm-dir", str(arm),
                        "--rubric", str(S / "judge_runs" / f"rubric_{t}.json"), "--prompt", str(S / "judge_prompt.md"),
                        "--verdict", str(verdict), "--question-file", str(S / "judge_runs" / f"question_{t}.md")], check=False)
        if verdict.exists() and "verdicts" in json.loads(verdict.read_text()):
            fingerprint.sidecar(verdict).write_text(fp + "\n")
with ThreadPoolExecutor(int(os.environ.get("WORKERS", "1"))) as pool:
    list(pool.map(one, jobs))
rows = []
for r, t, arm in jobs:
    rep = json.loads((arm / "replay.json").read_text())
    try:
        v = json.loads((out / (f"{r}_{t}.json" if ARM == "A" else f"{r}_{t}_{ARM}.json")).read_text()); s = ej.score(rubrics[t], s28_rules.authorize_infra(v["verdicts"], r, t, arm))
        rows.append((r, t, s["final_score"], {g: f"{x['earned']}/{x['possible']}" for g, x in s["group_scores"].items()}, len(s["applied_caps"])))
    except Exception as e:
        rows.append((r, t, None, f"judge/score error: {type(e).__name__}", None))
    print(r, t, ARM, "replay exit", rep["exit"], "match", rep["matches_submission"], "| score", rows[-1][2], rows[-1][3], "caps", rows[-1][4])
(S / "judge_runs" / f"real_scores_{ARM}{REP and '_' + REP}.json").write_text(json.dumps(rows))
