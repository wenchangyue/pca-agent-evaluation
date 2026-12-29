#!/bin/bash
# Official scoring as test 2: replay + judge call 1, then calls 2 and 3; then majority. Replays run 6 at a time per condition.
cd ~/pca_agent_eval/pcab12_frontier; export PATH="$PWD/bin:$PATH"; PY="/Users/wenchang/prostate cancer agent/.venv/bin/python"
D="fin1_opus56 fin2_opus56 fin3_opus56 fin1_astra63 fin2_astra63 fin3_astra63"
arm(){ ARM=$1 WORKERS=5 "$PY" score_runs.py $D > score_$1_r1.log 2>&1
  ( ARM=$1 REP=retest WORKERS=5 "$PY" score_runs.py $D > score_$1_retest.log 2>&1 ) & ( ARM=$1 REP=r3 WORKERS=5 "$PY" score_runs.py $D > score_$1_r3.log 2>&1 ) & wait; }
arm A & arm B & wait
for a in A B; do ARM=$a "$PY" score_majority.py $D > majority_$a.log 2>&1; done; echo done > score_all.done
