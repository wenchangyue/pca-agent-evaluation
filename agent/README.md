# Prostate Cancer Research Agent 0.2.0

A package of skill cards and tools that a general coding agent, such as Claude Code or Codex, can use when a researcher
asks a prostate cancer question. The language model of the host does the reasoning. The package gives it research
guidance (73 skill cards on datasets, endpoints, methods and pitfalls), a catalogue of 8 public datasets it can analyse,
a runner for cohort selection, mutation or copy-number association and Cox survival analyses, literature and database
lookup, a cohort-overlap check and a checker for finished analyses. It is an MCP server; it contains no language model.

**This version was not evaluated.** The paper tested an earlier version, which is in [`../agent_tested/`](../agent_tested/).
Version 0.2.0 was changed after those tests: the dataset evidence is now bundled, `setup` and `doctor` commands were
added, and the server instructions are shorter. In three tests, including one with Claude Opus 5.6 and GPT-6.3 Astra, the package did not establish an improvement in the quality
of analyses over the same host working alone, and in a descriptive comparison a stronger model alone scored higher than a smaller model with the package. Read the paper before you rely on it.

**Research use only.** It gives no medical advice. Do not enter patient identifiers or any identifiable patient data.

## Install

You need [uv](https://docs.astral.sh/uv/) and an MCP host: [Claude Code](https://code.claude.com/docs) or the
[Codex CLI](https://developers.openai.com/codex/cli). From the folder that contains `agent/`:

```sh
git clone https://github.com/wenchangyue/pca-agent-evaluation
cd pca-agent-evaluation
uv tool install --python 3.12 ./agent
pca-agent setup      # registers the server with Claude Code and/or Codex, whichever is installed
pca-agent doctor     # checks the server, datasets, R and registration
```

If the shell does not find `pca-agent`, run `uv tool update-shell` and open a new terminal.

Analyses that the package runs itself also need **R 4.3 or later** with three packages:

```r
install.packages(c("survival", "jsonlite", "ggplot2"))
```

A working installation reports 9 tools, 73 skill cards and 8 executable datasets (9 use assessments). `setup` never changes an entry
named `pca-agent` that already exists, and it copies Codex's `config.toml` before adding one. It writes reports to
`~/pca-agent-runs`; use `--runs-root FOLDER` to change this, `--host claude` or `--host codex` to register one host, and
`--dry-run` to see the commands without running them.

**Another MCP client** (Claude Desktop, Cursor and others):

```sh
pca-agent setup --host json
```

Add the printed `pca-agent` entry to the `mcpServers` object in the configuration file of the client, next to the entries already there.

## Try it

Restart the host and ask:

> In the MSKCC primary prostate cancer cohort (prad_mskcc), is PTEN deep deletion associated with disease-free survival? Show me the
> plan first and wait for my approval.

The host shows the cohort, definitions and method, waits for your approval, runs the Cox model on data downloaded from
cBioPortal and returns the path of `REPORT.html`. The result is an association in one cohort, not a mechanism.

## Without R

The skill cards, dataset catalogue, literature and database lookup, cohort-overlap check and delivery checker work.
`pca_run_analysis` does not, and `pca-agent doctor` reports the missing analysis engine as FAIL.

## Limits

- The built-in runner covers 8 datasets and three kinds of analysis. For other data the host writes its own code, and the
  package only adds guidance and checks.
- Installation was tested on macOS. Linux and Windows were not tested.
- The checks are automatic. They do not replace review by an expert.
- The development test suite needs files that are not in this folder and is not included.

## The tested version

To run the version that was evaluated, install it in its own environment and select the nine tools used in the tests
with `PCA_MCP_TOOLSET=core` (without it, that version exposes 213 tools):

```sh
uv venv --python 3.12 tested-env
uv pip install --python tested-env/bin/python ./agent_tested
claude mcp add pca-agent-tested -e PCA_MCP_TOOLSET=core -e PCA_RUNS_ROOT="$PWD/tested-runs" -- "$PWD/tested-env/bin/pca-agent-mcp"
```

It needs dataset assessment files that were on the authors' computer. Without them `pca_find_data` returns no dataset and
`pca_run_analysis` refuses; the other tools work.

## Update or remove

```sh
uv tool install --python 3.12 --reinstall ./agent
claude mcp remove pca-agent; codex mcp remove pca-agent
uv tool uninstall prostate-cancer-research-agent
```

## Licence

Code: Apache-2.0 (`LICENSE`). The bundled dataset evidence is public metadata from cBioPortal, the NCI Genomic Data Commons
and NCBI GEO, with its own attribution (`src/pca_research_agent/dataset_evidence/README.md`); the software licence does not
extend to it.
