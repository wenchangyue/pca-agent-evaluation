#!/bin/bash
# Score the targeted B rerun: replay + judge rep 1, then reps 2-3 in parallel (same pipeline as score_final.sh).
cd ~/pca_agent_eval/pcab10
D="fix1_sonnet fix2_sonnet fix3_sonnet fix1_luna fix2_luna fix3_luna"
ARM=B WORKERS=3 python3 score_runs.py $D > score_fix_B_r1.log 2>&1
( ARM=B REP=retest WORKERS=3 python3 score_runs.py $D > score_fix_B_retest.log 2>&1 ) &
( ARM=B REP=r3 WORKERS=3 python3 score_runs.py $D > score_fix_B_r3.log 2>&1 ) &
wait; echo done > score_fix_B.done
