#!/bin/zsh
# Local-model evaluation worker K of N over $E/tasks/jobs.txt (line i goes to worker i % N).
# Line format: ab|<out>|<task>|<A or B>   or   c|<out>|<task>|<single-task json>
# Usage: worker.sh REPO K N [MODEL]. Outputs under E (default ~/pca_agent_eval, outside the repo).
# A/B arms run through the harness with --resume; C runs Biomni. Every arm, Biomni included, gets
# a PATH without this repository's virtual environment (PCa-Bench v1: Biomni's pip resolved to it).
REPO=$1; K=$2; N=$3; M=${4:-qwen3.6:35b}; E=${E:-$HOME/pca_agent_eval}
CLEANPATH=$(echo "$PATH" | tr ':' '\n' | grep -v "prostate cancer agent/.venv" | paste -sd: -)
cd "$REPO"; i=0
while IFS='|' read -r kind out task extra; do
  if (( i % N == K )); then
    echo "START $kind $out $task $extra $(date)" >> $E/worker_$K.log
    if [[ $kind == ab ]]; then
      PATH="$CLEANPATH" python3 scripts/eval/same_llm_compare.py run --out $E/$out --task $task --arm $extra \
        --model $M --upstream-assessments "$REPO/config/upstream_use_assessments.json" --timeout-min 20 \
        --effort medium --resume >> $E/worker_$K.log 2>&1 < /dev/null
    else
      B="$REPO/external/biomni_compare"
      (cd "$B/work" && PATH="$CLEANPATH" ../.venv/bin/python "$REPO/scripts/eval/biomni_eval1_runner.py" \
        --tasks $extra --out $E/$out --model $M --data "$B/data" --max-minutes 20 \
        >> $E/worker_$K.log 2>&1 < /dev/null)
    fi
    echo "END $kind $out $task $(date)" >> $E/worker_$K.log
  fi
  i=$((i+1))
done < $E/tasks/jobs.txt
echo "WORKER_DONE $K $(date)" >> $E/workers.done
