#!/bin/bash
# D-286 S-27 official test. Agent frozen at the commit in final_agent_commit.txt; settings in final_launch_manifest.json.
E=~/pca_agent_eval/pcab10
REPO="/Users/wenchang/prostate cancer agent"
UA="$REPO/config/upstream_use_assessments.json"
BPY="$REPO/external/biomni_compare/.venv/bin/python"
BRUN="$REPO/scripts/eval/biomni_eval1_runner.py"
BDATA="$REPO/external/biomni_compare/data"
TASKS="$E/cal/s27_tasks.json"
halted(){ ls $E/fin*/HALT_zero_agent_calls.json >/dev/null 2>&1; }  # pre-registered halt: any zero-call B run stops every chain
ab(){ # outdir model arm
  halted && { echo "skipped: halt present" > "$1_$3.log"; return; }
  ( cd "$REPO" && python3 scripts/eval/same_llm_compare.py run --out "$1" --model "$2" --arm "$3" --timeout-min 60 \
      --web-search --resume --upstream-assessments "$UA" ) > "$1_$3.log" 2>&1
  echo "exit=$?" > "$1_$3.done"
}
biomni(){ # model outdir
  halted && { echo "skipped: halt present" > "$2.log"; return; }
  ( cd "$REPO" && "$BPY" "$BRUN" --tasks "$TASKS" --out "$2" --model "$1" --data "$BDATA" --max-minutes 60 ) > "$2.log" 2>&1
  echo "exit=$?" > "$2.done"
}
# Sonnet and luna: three replicates in sequence, A and B in parallel within a replicate
( for r in 1 2 3; do ab $E/fin${r}_sonnet claude-sonnet-5-5 A & ab $E/fin${r}_sonnet claude-sonnet-5-5 B & wait; done ) &
( for r in 1 2 3; do ab $E/fin${r}_luna gpt-5.6-luna A & ab $E/fin${r}_luna gpt-5.6-luna B & wait; done ) &
# MiniMax-M3: A and B in parallel, then Biomni C
( ab $E/fin_mm3 MiniMax-M3 A & ab $E/fin_mm3 MiniMax-M3 B & wait; biomni MiniMax-M3 $E/finC_mm3 ) &
# qwen (one local Ollama model): strictly sequential A, B, C
( ab $E/fin_qwen qwen3.6:35b A; ab $E/fin_qwen qwen3.6:35b B; biomni qwen3.6:35b $E/finC_qwen ) &
wait
echo done > $E/final_all.done
