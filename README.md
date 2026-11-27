# Evaluating a prostate cancer research agent against matched language-model hosts

Materials for the paper of the same title. Two held-out tests compared one language model working alone
(host only, condition A) with the same model offered the agent (condition B), on 14 tasks from 7 published
prostate cancer studies per test, three runs per task, condition and host.

## Contents

| Folder | What it holds |
|---|---|
| `agent/` | Agent source (MCP server, skill library, registry) at the commit used in test 2 (`38cb10c`). `TEST1_TO_TEST2.diff` turns it back into the test-1 commit (`68072bf`). Apache-2.0. |
| `harness/` | Evaluation harness at the test-2 commit: host launch, sandboxed replay, judge bundle and judge call (`process_bench.py`). |
| `test1/`, `test2/` | Per test: `preregistration/`, `tasks/` (task prompts and source lists), `judge/` (frozen rubrics, judge prompt, scoring code, validation results), `verdicts/` (every judge verdict; three independent calls per run: `real`, `real_retest`, `real_r3`), `scores/` (per-run majority scores and the primary analysis output), `manifests/` (launch manifests, agent commit), `scripts/` (launch, scoring and bootstrap scripts), `reports/` (result reports and deviation logs). |
| `analysis/` | Figure scripts and their source tables (`figures/`); post hoc analyses (`posthoc/`): small-sample checks, uniform access rule, masked re-judging. |
| `paper/` | LaTeX source and the compiled manuscript. |

Verdict file names: `<replicate>_<host>_<task>.json` is the host-only run and `..._B.json` the agent-condition
run. A `.fp` file binds each verdict to the hash of the submission it judged.

## Reproducing the numbers

- Primary analysis, test 2: `python test2/scripts/s28_bootstrap.py 0.975 sonnet:fin1_sonnet,fin2_sonnet,fin3_sonnet luna:fin1_luna,fin2_luna,fin3_luna`
  (reads `scores/majority_scores_{A,B}.json`; paths inside the scripts point to the original evaluation folders and need editing).
- Test 1: `test1/scripts/s27_bootstrap.py`, same method.
- Figures: `Rscript analysis/figures/make_figures.R`; post hoc power: `analysis/figures/posthoc.R`.
- Post hoc: `analysis/posthoc/robustness.R`, `analysis/posthoc/uniform_access.py`, `analysis/posthoc/masked/`.

## Not included

- Source data tables and files the hosts retrieved (papers, supplements, GEO files): redistribution terms differ
  between sources. Each task names its source paper by DOI in `tasks/`.
- Code and reports written by the hosts during runs, and run transcripts: some host code worked around site
  access checks (paper, Broader impact), and transcripts contain retrieved text.
- The rubric contents were hidden from the hosts and from the author who ran the evaluation during the tests; they are released now
  that both tests are complete.

## License

Code: Apache-2.0 (`LICENSE`). Paper text and figures: see the preprint.
