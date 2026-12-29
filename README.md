# Adding a prostate cancer research agent to general language models: no established improvement in three pre-registered tests

Materials for the paper of the same title. Three held-out tests compared one language model working alone (host only) with
the same model offered the agent (agent condition), on 14 tasks from 7 published prostate cancer studies per test, with
three runs per task, condition and host (504 runs). **No test established an improvement for any model**, whether smaller (Claude Sonnet
5.5, GPT-5.6 luna; tests 1 and 2) or frontier (Claude Opus 5.6, GPT-6.3 Astra; test 3, on the tasks of test 2). In a descriptive
comparison of runs seven weeks apart, with different program versions and data access, the frontier models alone scored 24 to 26 points higher
than the smaller models with the agent. The published agent Biomni,
run on two other models, did not establish an improvement over the same model alone either (exploratory).

- **To use the agent:** follow [`agent/README.md`](agent/README.md) (three commands; Claude Code, Codex or another MCP
  client). That folder is version 0.2.0, which was changed after the tests and was not evaluated.
- **To check the paper:** run `./reproduce.sh` (see below).

## Contents

| Folder | What it holds |
|---|---|
| `agent/` | The agent to install, version 0.2.0. **Not the evaluated version.** |
| `agent_tested/` | The evaluated agent, exactly as at the commit of test 2 (`38cb10c`). To get the test-1 version (`68072bf`): `git apply -R --directory=agent_tested agent_tested/TEST1_TO_TEST2.diff`, run from this folder. |
| `harness/` | Evaluation harness at the test-2 commit: host launch, sandboxed replay, judge bundle and judge call. For test 1: `git apply -R --directory=harness harness/TEST1_TO_TEST2.diff`, run from this folder. For test 3 only the host-launch script changed: `git apply --directory=harness harness/TEST2_TO_TEST3.diff`. |
| `test1/`, `test2/`, `test3/` | One folder per test, described below. `test3/` is the frontier-host test; its tasks and rubrics are those of test 2. |
| `analysis/` | `primary/` (bootstrap, scores from verdicts, behaviour counts of Table 3, `test3.py` for the third test and all sensitivity analyses), `posthoc/` (small-sample checks, one access rule, masked re-judging with the original rule in `masked/` and the corrected rule in `masked_v2/`), `figures/` (scripts, source tables, images), `published_values.json` (numbers printed in the paper). |
| `paper/` | LaTeX source with figures, and the compiled manuscript. Compile `preprint.tex`, for example with `tectonic paper/preprint.tex`. |
| `reproduce.sh` | Reruns the score, primary, sensitivity and figure analyses (exceptions below) and compares the results with the released files and the paper. |

Each test folder holds `preregistration/`, `tasks/` (task prompts and source lists), `judge/` (frozen rubrics, judge prompt,
scoring code, validation results), `verdicts/` (three independent judge calls per run: `real`, `real_retest`, `real_r3`),
`scores/` (per-run scores and the primary results), `runs.csv` (one row per scored run), `manifests/` (launch manifests,
agent commit), `scripts/` (launch and scoring scripts as they were run) and `reports/` (results and deviations).
In `test3/` the primary results are in `reports/` and `analysis/posthoc/masked_v2/test3_results.json`, the agent is that of test 2 (source
unchanged since `329edae`, see `manifests/launch_manifest.json`), and `masked_original_rule/` holds the masked re-judging with the original rule.

### `runs.csv`

| Column | Meaning |
|---|---|
| `run`, `replicate`, `task`, `host` | Run folder, replicate number, task and host model |
| `condition` | `host_only`, `agent`, or `biomni` (exploratory comparison, test 1) |
| `batch` | `co-primary`; `exploratory` (test 1, MiniMax-M3 and Qwen); `targeted rerun` (test 1, five tasks, after a change of the agent) |
| `agent_calls` | Calls to the agent's tools; empty where the agent was not offered |
| `seconds`, `timed_out` | Wall time of the host session; whether it reached 60 minutes |
| `flagged_answer` | First line of the answer matches `BLOCKED`, `infeasib`, `cannot be computed/estimated` or `not (publicly) accessible` |
| `replay_exit`, `replay_match` | Exit code of the last sandbox replay of the delivered code; whether it reproduced the host's own result fields |
| `infra_authorized` | Both allowed replays failed, so the judge could exclude an item for an infrastructure failure |
| `native_search_calls` | Calls of the host's own web tools (Codex `web_search`; Claude Code `WebSearch`, `WebFetch`); empty where no event log exists |
| `score` | Process score, 0 to 100, from the per-item majority of three judge calls |

### Verdict files

Files that start with `cal_astra_` are the host-only GPT-6 Astra calibration runs made before each rubric freeze; they are not test runs and are not in `runs.csv`.

`<run>_<task>.json` is a host-only run, `..._B.json` an agent run and `..._C.json` a Biomni run. Each item has its verdict,
the judge's reason and the file and line cited. The text that the judge quoted from those files was removed, because it
reproduced host code and parts of retrieved articles. The `.fp` file next to a verdict is a SHA-256 fingerprint of what the
judge saw (the submission, run record, rubric, judge prompt and question). It does not cover the verdict file, so removing the
quotes does not affect it. It cannot be recomputed here, because the submissions are not released.

## What can be reproduced

`./reproduce.sh` takes less than a minute and needs no network and no model. It works in a temporary copy and changes no file here.

- Python 3.12 or later with numpy: `python3 -m pip install -r analysis/requirements.txt`
- R 4.3 or later: `install.packages(c("jsonlite", "ggplot2", "dplyr", "patchwork", "ragg"))`

It recomputes, and compares with the released files and the printed numbers:

- every run score from the judge verdicts, including the masked re-judging;
- the primary estimates and intervals of all tests (Table 1) and the behaviour counts (Table 3);
- the post hoc analyses and all figures (figure files can differ in bytes when fonts or library versions differ).

The audit of the shared temporary directory and the power calculations for test 3 are supplied as recorded results; `reproduce.sh` does not rerun them.

**What cannot be reproduced from this repository:** the host runs, the sandbox replays and the judge calls. They need the
unreleased submissions, and hosted models change over time. `analysis/posthoc/masked/run_masked.py`, `collateral.py` and
`scan2.py`, the scripts in `analysis/posthoc/masked_v2/` and `analysis/posthoc/biomni/`, and everything in `test1/scripts/`, `test2/scripts/`, `test3/scripts/` and `harness/`, are records of what was run and do not run
here.

## Not included

- Source data tables and files the hosts retrieved (papers, supplements, GEO files): redistribution terms differ between
  sources. Each task names its source paper by DOI in `tasks/`.
- Code and reports written by the hosts, run transcripts, and the judge's quotes from them: some host code worked around
  site access checks (paper, Broader impact), and these files contain retrieved text.
- Run-level data of the earlier comparisons (paper, Tables 2, 4 and 9; the Biomni runs of test 1 are in `test1/`), the two earlier GPT-6 Astra task sets and the host-only
  reruns. Only summary estimates are released (`analysis/figures/fig3_process_rounds.csv`).
- The commit history of the private development repository. The pre-registrations were committed there before each test
  (2 and 8 November and 28 December 2026), but that timing cannot be checked from this release.
- The dataset assessment files that the evaluated agent read from the authors' computer. Without them
  `agent_tested/` finds no datasets and its analysis runner refuses. `agent/` includes them.

## Changes made for the release

- Judge quotes were removed from every folder of verdicts.
- In `test1/reports/S27_RERUN_RESULT_2026-11-05.md` the name of a bot-check cookie was withheld.
- `analysis/primary/s27_bootstrap.py` and `s28_bootstrap.py` differ from the scripts as run (`test*/scripts/`) only in the
  path of the score files. The scripts as run are unchanged; those listed in a launch manifest still match its SHA-256.
- Internal labels were removed from the heading of `analysis/posthoc/masked/PLAN.md` and from script comments.
- Some frozen records still contain the original local paths.
- In `test1/judge/paper_selection.json` one sentence on an access check was shortened.
- This repository was recreated in December 2026 without the history of its first public version (November 2026).
- In `analysis/posthoc/masked_v2/` a local path was replaced in five scripts, and `run_v2.py` gained a function after the plan was written (see the end of `PLAN_V2.md`), so its hash there refers to the first version.

**Correction.** `test2/reports/PCA_AGENT_BENCHMARK_V5_S28_RESULT_2026-11-08.md` gives a median wall time of 3.5 minutes for
GPT-5.6 luna host only. The value from `runs.csv` is 3.4 minutes (3.44).

**Pre-registration statements.** The pre-registrations of tests 1 and 2 call the judge independent of the agent's author. GPT-6 Astra, the judge, had
written part of the agent (paper, Appendix G and J).

**Validation dates.** The metadata in `judge/validation/judge_eval.json` carry a hard-coded date of 25 October 2026. The three validation runs
took place on 2 November, 7 November and 28 December 2026.

The rubrics were hidden from the hosts and from the author who ran the evaluation until tests 1 and 2 were complete. They have
been public since late November 2026, before test 3 (see the paper for the exposure check), so these tasks should not be used as a held-out test for models with web access or later training data.

## Licence

Code: Apache-2.0 (`LICENSE`). Paper text and figures: see the preprint.
