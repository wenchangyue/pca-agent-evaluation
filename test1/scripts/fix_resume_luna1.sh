#!/bin/bash
# Resume fix1_luna after the zero-call halt on P10-T12 (accepted as delivered; luna Sinha excluded from the analysis by researcher decision 2026-11-05).
E=~/pca_agent_eval/pcab10; REPO="/Users/wenchang/prostate cancer agent"; UA="$REPO/config/upstream_use_assessments.json"
for t in P10-T13 P10-T14; do
  ( cd "$REPO" && python3 scripts/eval/same_llm_compare.py run --out $E/fix1_luna --task $t --model gpt-5.6-luna --arm B --timeout-min 60 \
      --web-search --resume --accept-zero-call P10-T12 --upstream-assessments "$UA" ) >> $E/fix1_luna_B.log 2>&1
  echo "$t exit=$?" >> $E/fix1_luna_B.done
done
echo done > $E/fix_resume_luna1.done
