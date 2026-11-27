#!/bin/bash
# Pre-registered halt handling after the director's diagnosis "agent available, not called" (S-28 prereg):
# archive the halt with the diagnosis, record --accept-zero-call for that run, archive launcher logs, relaunch.
# Usage: resume_after_halt.sh <run_root> <task> <model> "<evidence sentence>"
set -e
E=~/pca_agent_eval/pcab11; REPO="/Users/wenchang/prostate cancer agent"; ROOT=$1; TASK=$2; MODEL=$3; EVID=$4
mkdir -p $E/$ROOT/halts
python3 - "$E/$ROOT" "$TASK" "$EVID" <<'PY'
import json, sys, time
from pathlib import Path
root, task, evid = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
h = root / "HALT_zero_agent_calls.json"; rec = json.loads(h.read_text()); assert rec["task"] == task
rec.update(diagnosis="agent available, not called", evidence=[evid,
  "Codex events do not record tool listing, so availability is inferred (residual uncertainty, as S-27)"],
  decision="kept and scored as delivered; reported as zero-call (S-28 pre-registration, halt rule)",
  diagnosed=time.strftime("%Y-%m-%d"))
(root / "halts" / f"HALT_{task}_{time.strftime('%Y-%m-%d')}.json").write_text(json.dumps(rec, indent=1)); h.unlink()
PY
( cd "$REPO" && python3 scripts/eval/same_llm_compare.py run --out $E/$ROOT --model $MODEL --arm B --task $TASK \
    --timeout-min 60 --effort medium --web-search --resume --accept-zero-call $TASK \
    --upstream-assessments config/upstream_use_assessments.json )
python3 -c "import json,sys;assert json.load(open('$E/$ROOT/$TASK/B/run.json'))['zero_call_accepted']"
n=$(ls $E/launch_attempts/final_status_*.txt | wc -l | tr -d ' '); n=$((n+1))
cd $E && mv final_status.txt launch_attempts/final_status_${n}_$(cat final_status.txt).txt && mv final_launch.out launch_attempts/final_launch_${n}.out
for f in fin*_{A,B}.log fin*_{A,B}.done; do [ -f $f ] && mv $f launch_attempts/${f%.*}_${n}.${f##*.}; done
nohup bash $E/final_launch.sh > $E/final_launch.out 2>&1 & disown
echo "resumed (attempt $((n+1)))"
