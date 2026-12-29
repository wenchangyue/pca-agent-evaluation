#!/bin/bash
# S-27 official scoring, co-primary hosts (Sonnet, luna): replay + judge rep 1, then reps 2-3 in parallel; A and B in parallel.
cd ~/pca_agent_eval/pcab10
D="fin1_sonnet fin2_sonnet fin3_sonnet fin1_luna fin2_luna fin3_luna"
arm(){ ARM=$1 WORKERS=3 python3 score_runs.py $D > score_final_$1_r1.log 2>&1
       ( ARM=$1 REP=retest WORKERS=3 python3 score_runs.py $D > score_final_$1_retest.log 2>&1 ) &
       ( ARM=$1 REP=r3 WORKERS=3 python3 score_runs.py $D > score_final_$1_r3.log 2>&1 ) &
       wait; echo done > score_final_$1.done; }
arm A & arm B & wait
