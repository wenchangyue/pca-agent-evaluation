#!/bin/bash
# Resume one arm after a diagnosed zero-call halt: resume_ab.sh <outdir> <model> <arm> [--accept-zero-call TASK ...]
REPO="/Users/wenchang/prostate cancer agent"; out=$1; model=$2; arm=$3; shift 3
( cd "$REPO" && python3 scripts/eval/same_llm_compare.py run --out "$out" --model "$model" --arm "$arm" --timeout-min 60 \
    --web-search --resume "$@" --upstream-assessments "$REPO/config/upstream_use_assessments.json" ) > "${out}_${arm}.log" 2>&1
echo "exit=$?" > "${out}_${arm}.done"
