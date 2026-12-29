#!/usr/bin/env python3
"""Judge every validation fixture (4 in parallel) and compare with author labels; prints metrics only."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
S = Path(__file__).resolve().parent / "sealed"; R = Path("/Users/wenchang/prostate cancer agent")
runs = S / "judge_runs"; runs.mkdir(exist_ok=True)
REJUDGE = "--rejudge" in sys.argv
rubrics = {x["task_id"]: x for x in json.loads((S / "rubrics.json").read_text())}
for t, v in rubrics.items():
    (runs / f"rubric_{t}.json").write_text(json.dumps(v))
index = json.loads((S / "judge_validation/index.json").read_text())
def one(f):
    out = runs / f"verdict_{f['task_id']}_{f['kind']}.json"
    if not (S / f["path"] / "replay.json").exists():  # clean sandboxed replay first, as for real runs
        subprocess.run([str(R / ".venv/bin/python"), str(R / "scripts/eval/process_bench.py"), "replay",
                        "--arm-dirs", str(S / f["path"]), "--timeout-min", "30"], check=False,
                       stdout=subprocess.DEVNULL)
    if out.exists() and "verdicts" in out.read_text() and not REJUDGE:
        return
    subprocess.run([str(R / ".venv/bin/python"), str(R / "scripts/eval/process_bench.py"), "judge",
                    "--arm-dir", str(S / f["path"]), "--rubric", str(runs / f"rubric_{f['task_id']}.json"),
                    "--prompt", str(S / "judge_prompt.md"), "--verdict", str(out), "--as-is"], check=False)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(one, index))
preds = []
for f in index:
    try:
        v = json.loads((runs / f"verdict_{f['task_id']}_{f['kind']}.json").read_text())
    except Exception:
        v = {}
    for verdict in v.get("verdicts", []):  # judge cites paths under submission/; fixtures are the root
        for ev in verdict.get("evidence", []) or []:
            if isinstance(ev.get("file"), str) and ev["file"].startswith("submission/"):
                ev["file"] = ev["file"][len("submission/"):]
    preds.append({"task_id": f["task_id"], "kind": f["kind"], "verdicts": v.get("verdicts", []),
                  "judge_status": v.get("judge_status", "NO_VERDICT")})
missing = [(p["task_id"], p["kind"]) for p in preds if len(p["verdicts"]) != len(rubrics[p["task_id"]]["items"])]
print("fixtures with incomplete verdicts:", missing)
if missing:
    sys.exit(1)
(runs / "predictions.json").write_text(json.dumps(preds))
(runs / "metadata.json").write_text(json.dumps({"judge_model": "gpt-6-astra", "judge_version": "codex-cli subscription",
    "settings": "effort=medium; isolated CODEX_HOME; no web; as-is fixtures", "date": "2026-10-25"}))
INFRA = Path(__file__).resolve().parent / "director_infra_records.json"  # S-27: director re-replay records
subprocess.run([sys.executable, str(S / "evaluate_judge.py"), "--predictions", str(runs / "predictions.json"),
                *(["--infra-records", str(INFRA)] if INFRA.exists() else []),
                "--metadata", str(runs / "metadata.json"), "--output", str(runs / "judge_eval.json")], check=True, cwd=S)
e = json.loads((runs / "judge_eval.json").read_text())
print("confusion", e["confusion_matrix"], "precision", round(e["precision"], 3), "recall", round(e["recall"], 3), "f1", round(e["f1"], 3))
print("critical false passes", len(e["critical_false_passes"]), "| evidence issues", len(e["evidence_issues"]))
for d in e["fixtures"]:
    print(d["task_id"], d["kind"].ljust(18), "expected", d["expected_score"], "predicted", d["predicted_score"], "delta", d["score_delta"], "n_disagree", len(d["disagreements"]))
