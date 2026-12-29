#!/bin/bash
# D-287 targeted arm-B rerun after the over-blocking fix (rule: docs/validation/S27_RERUN_RULE_2026-11-04.md).
E=~/pca_agent_eval/pcab10
REPO="/Users/wenchang/prostate cancer agent"
UA="$REPO/config/upstream_use_assessments.json"
b(){ # outdir model
  for t in P10-T3 P10-T11 P10-T12 P10-T13 P10-T14; do
    [ -f "$1/HALT_zero_agent_calls.json" ] && { echo "halt present, stop" >> "$1_B.log"; break; }
    ( cd "$REPO" && python3 scripts/eval/same_llm_compare.py run --out "$1" --task $t --model "$2" --arm B --timeout-min 60 \
        --web-search --resume --upstream-assessments "$UA" ) >> "$1_B.log" 2>&1
    echo "$t exit=$?" >> "$1_B.done"
  done
}
( for r in 1 2 3; do b $E/fix${r}_sonnet claude-sonnet-5-5; done ) &
( for r in 1 2 3; do b $E/fix${r}_luna gpt-5.6-luna; done ) &
wait
echo done > $E/fix_all.done
