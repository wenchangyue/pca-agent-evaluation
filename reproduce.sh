#!/bin/bash
# Rerun the score, primary, sensitivity and figure analyses of the paper from this release (exceptions: README.md) and compare the results with the released files and the paper.
# Works in a temporary copy: no file of the release is changed. No model call, no download. Needs less than one minute.
# Requirements: Python >= 3.12 with numpy; R >= 4.3 with jsonlite, ggplot2 (>= 4.0), dplyr, patchwork, ragg.
# Usage: ./reproduce.sh            (PYTHON=/path/to/python3 RSCRIPT=/path/to/Rscript to choose the interpreters)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; PY="${PYTHON:-python3}"; R="${RSCRIPT:-Rscript}"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT
export PYTHONDONTWRITEBYTECODE=1
"$PY" -c 'import numpy' || { echo "numpy is missing: $PY -m pip install -r analysis/requirements.txt"; exit 1; }
"$R" -e 'p <- c("jsonlite","ggplot2","dplyr","patchwork","ragg"); m <- p[!vapply(p, requireNamespace, TRUE, quietly=TRUE)]; if (length(m)) stop("missing R packages: ", paste(m, collapse=", "))' >/dev/null
for d in "$ROOT"/test*/ "$ROOT/analysis"; do cp -R "${d%/}" "$WORK/"; done
sleep 1; cd "$WORK/analysis"
step(){ echo; echo "== $*"; }

step "Run scores from the judge verdicts"; "$PY" primary/scores_from_verdicts.py
step "Test 1, co-primary hosts (97.5% CI)"
"$PY" primary/s27_bootstrap.py 0.975 sonnet:fin1_sonnet,fin2_sonnet,fin3_sonnet luna:fin1_luna,fin2_luna,fin3_luna
step "Test 1, exploratory hosts (95% CI)"
"$PY" primary/s27_bootstrap.py 0.95 'mm3:fin_mm3|finC_mm3' 'qwen:fin_qwen|finC_qwen'
step "Test 2, co-primary hosts (97.5% CI)"
"$PY" primary/s28_bootstrap.py 0.975 claude-sonnet-5-5:fin1_sonnet,fin2_sonnet,fin3_sonnet gpt-5.6-luna:fin1_luna,fin2_luna,fin3_luna
step "Test 3 (frontier hosts) and sensitivity analyses"; "$PY" primary/test3.py
step "Table 2: behaviour counts"; "$PY" primary/table2.py
step "Post hoc: one access rule for all tasks (test 2)"; "$PY" posthoc/uniform_access.py
step "Post hoc: t intervals and permutation tests"; "$R" posthoc/robustness.R > robustness.log && echo "written to posthoc/robustness_results.json"
step "Post hoc: masked re-judging"; "$PY" posthoc/masked/masked_analysis.py
step "Figures"; "$R" figures/make_figures.R
step "Post hoc: average of the two tests, detectable difference"; "$R" figures/posthoc.R > posthoc.log && echo "written to figures/posthoc_results.json"
step "Comparison with the released results and the paper"; "$PY" check_reproduced.py "$ROOT" "$WORK"
