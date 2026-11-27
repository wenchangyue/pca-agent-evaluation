#!/bin/bash
# D-289 S-28 official test. Agent frozen at the commit in final_agent_commit.txt; settings in final_launch_manifest.json.
E=~/pca_agent_eval/pcab11
REPO="/Users/wenchang/prostate cancer agent"
UA="$REPO/config/upstream_use_assessments.json"
# Pre-registered halt: a zero-call B run in ANY S-28 run directory stops every chain before its next run
# (the S-27 rerun launcher checked only the current replicate).
export PCA_HALT_GLOB="$E/fin*/HALT_zero_agent_calls.json"  # also checked by the harness before every task
halted(){ ls $E/fin*/HALT_zero_agent_calls.json >/dev/null 2>&1; }

# Pre-launch: record the agent commit and refuse to start unless the frozen inputs are what the manifest says.
# First launch records HEAD; a resume must run at that same commit.
HEAD_NOW=$(git -C "$REPO" rev-parse HEAD)
[ -e "$E/final_agent_commit.txt" ] || echo "$HEAD_NOW" > "$E/final_agent_commit.txt"
[ "$(cat "$E/final_agent_commit.txt")" = "$HEAD_NOW" ] || {
  echo "prelaunch: FAILED recorded commit $(cat "$E/final_agent_commit.txt") != HEAD $HEAD_NOW" >> "$E/final_prelaunch.log"
  echo failed > "$E/final_status.txt"; exit 1; }
"$REPO/.venv/bin/python" - "$E" "$REPO" >> "$E/final_prelaunch.log" 2>&1 <<'PY' || { echo failed > "$E/final_status.txt"; exit 1; }
import hashlib, json, subprocess, sys
from pathlib import Path
E, R = Path(sys.argv[1]), Path(sys.argv[2])
m = json.loads((E / "final_launch_manifest.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad = [k for k, v in m["script_sha256"].items() if sha(R / k if k.startswith("scripts/") else E / k) != v]
bad += ["tasks"] * (sha(E / m["tasks_file"]) != m["tasks_sha256"])
bad += ["rubric freeze"] * (sha(E / "sealed/RUBRIC_FREEZE.json") != m["rubric_freeze_sha256"])
commit = (E / "final_agent_commit.txt").read_text().strip()
if subprocess.run(["git", "-C", str(R), "diff", "--quiet", m["agent_source_unchanged_since"], commit, "--", "src/"]).returncode:
    bad.append("agent src/ differs from " + m["agent_source_unchanged_since"])
inst = next(Path.home().glob(".local/share/uv/tools/prostate-cancer-research-agent/lib/python*/site-packages/pca_research_agent"))
h = hashlib.sha256()
for p in sorted(x for x in inst.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
    h.update(str(p.relative_to(inst)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
bad += ["installed agent tree"] * (h.hexdigest() != m["installed_tree_sha256"])
print("prelaunch:", "OK, commit " + commit if not bad else "FAILED " + ", ".join(bad))
sys.exit(1 if bad else 0)
PY

ab(){ # outdir model arm
  halted && { echo "skipped: halt present" > "$1_$3.log"; return; }
  ( cd "$REPO" && python3 scripts/eval/same_llm_compare.py run --out "$1" --model "$2" --arm "$3" --timeout-min 60 \
      --effort medium --web-search --resume --upstream-assessments "$UA" ) > "$1_$3.log" 2>&1
  echo "exit=$?" > "$1_$3.done"
}
# Sonnet and luna: three replicates in sequence, A and B in parallel within a replicate
( for r in 1 2 3; do halted && break; ab $E/fin${r}_sonnet claude-sonnet-5-5 A & ab $E/fin${r}_sonnet claude-sonnet-5-5 B & wait; done ) &
( for r in 1 2 3; do halted && break; ab $E/fin${r}_luna gpt-5.6-luna A & ab $E/fin${r}_luna gpt-5.6-luna B & wait; done ) &
wait
# Status: halted (a halt file exists); completed (168 finished run.json and every chain exited 0); otherwise failed.
RUNS=$(ls $E/fin{1,2,3}_{sonnet,luna}/P11-T*/{A,B}/run.json 2>/dev/null)
if halted; then status=halted
elif [ "$(echo "$RUNS" | grep -c run.json)" = 168 ] && ! grep -L '"seconds": [0-9]' $RUNS | grep -q . && \
     ! cat $E/fin{1,2,3}_{sonnet,luna}_{A,B}.done 2>/dev/null | grep -qv '^exit=0$' && \
     [ "$(cat $E/fin{1,2,3}_{sonnet,luna}_{A,B}.done 2>/dev/null | wc -l | tr -d ' ')" = 12 ]; then status=completed
else status=failed; fi
echo "$status" > $E/final_status.txt
[ "$status" = completed ] && echo done > $E/final_all.done
[ "$status" = completed ]
