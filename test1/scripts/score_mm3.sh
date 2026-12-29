#!/bin/bash
# S-27 exploratory scoring, MiniMax-M3: A/B on fin_mm3, C on finC_mm3; replay + judge rep 1, then reps 2-3; arms in parallel.
cd ~/pca_agent_eval/pcab10
arm(){ ARM=$1 WORKERS=3 python3 score_runs.py $2 > score_mm3_$1_r1.log 2>&1
       ( ARM=$1 REP=retest WORKERS=3 python3 score_runs.py $2 > score_mm3_$1_retest.log 2>&1 ) &
       ( ARM=$1 REP=r3 WORKERS=3 python3 score_runs.py $2 > score_mm3_$1_r3.log 2>&1 ) &
       wait; cp sealed/judge_runs/real_scores_$1*.json sealed/judge_runs/mm3_summaries/ 2>/dev/null; echo done > score_mm3_$1.done; }
mkdir -p sealed/judge_runs/mm3_summaries
arm A fin_mm3 & arm B fin_mm3 & arm C finC_mm3 & wait
