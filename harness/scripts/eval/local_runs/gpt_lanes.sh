#!/bin/zsh
# PCa-Bench v1 GPT-host lanes (subscription). Usage: gpt_lanes.sh REPO
REPO=$1; E=~/pca_agent_eval
CLEANPATH=$(echo "$PATH" | tr ':' '\n' | grep -v "prostate cancer agent/.venv" | paste -sd: -)
cd "$REPO"
for h in astra luna; do m=gpt-6-astra; [ $h = luna ] && m=gpt-5.6-luna
  for g in a b; do
    (PATH="$CLEANPATH" python3 scripts/eval/same_llm_compare.py run --out $E/pcab_v1_${h}_$g --model $m \
      --upstream-assessments "$REPO/config/upstream_use_assessments.json" --timeout-min 20 --effort medium --resume \
      > $E/pcab_v1_${h}_$g.log 2>&1 < /dev/null; echo "LANE_DONE $h $g $(date)" >> $E/gpt_lanes.done) &
  done
done
wait
