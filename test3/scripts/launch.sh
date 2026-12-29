#!/bin/bash
# D-292 frontier-host extension of S-28. Frozen inputs are checked before launch; 3 replicates per host in parallel, A and B in parallel.
E=~/pca_agent_eval/pcab12_frontier; REPO="/Users/wenchang/prostate cancer agent"; UA="$REPO/config/upstream_use_assessments.json"
export PATH="$E/bin:$HOME/.local/bin:$PATH"
"$REPO/.venv/bin/python" "$E/prelaunch.py" >> $E/prelaunch.log 2>&1 || { echo failed > $E/status.txt; exit 1; }
ab(){ ( cd "$REPO" && python3 scripts/eval/same_llm_compare.py run --out "$HOME/pca_agent_eval/frontier_runs/$1" --model "$2" --arm "$3" --timeout-min 60 --effort medium \
   --web-search --resume --keep-zero-call --upstream-assessments "$UA" ) > "$E/$1_$3.log" 2>&1 </dev/null; echo "exit=$?" > "$E/$1_$3.done"; }
for r in 1 2 3; do for a in A B; do ab fin${r}_opus56 claude-opus-5-6 $a & ab fin${r}_astra63 gpt-6.3-astra $a & done; done; wait
"$REPO/.venv/bin/python" $E/check_runs.py > $E/check_runs.log 2>&1; echo finished > $E/status.txt
