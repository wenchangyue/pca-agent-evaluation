# Same-host comparison pilot (T13-1)

Harness only. No model run or scientific scoring is part of its tests.

```sh
python scripts/eval/same_llm_compare.py prepare --tasks /path/questions.json --out /outside/repo/pilot
python scripts/eval/same_llm_compare.py run --out /outside/repo/pilot --upstream-assessments /path/upstream_use_assessments.json
python scripts/eval/same_llm_compare.py collect --out /outside/repo/pilot
```

`questions.json` is a list of objects with exactly `id` and `question`. IDs must
contain only letters, digits, underscores and hyphens, starting with a letter or
digit. Question text is preserved. `run` also accepts `--task ID`, `--arm A|B`,
and `--timeout-min 30`. B accepts the assessments path from the flag or
`PCA_UPSTREAM_ASSESSMENTS`. Install `pca-agent-mcp` on PATH before running B.
Both arms require R >= 4.3, Python and Codex CLI with subscription file auth.
The harness refuses API-key auth and strips API-key/provider environment settings.
A keychain-only login requires a subscription file-auth setup before running.

Prepare refuses nonempty output roots and paths inside this repository. Run
refuses any arm containing files beyond its prepared task/policy, so old results
cannot be silently reused or overwritten. Each invocation uses a fresh temporary
CODEX_HOME with only subscription auth copied (mode 0600); that temporary home
is removed afterwards. User configuration/rules and project instruction discovery
are disabled, as are host skills, memory, plugins, apps, browser integrations and
subagents. Both arms receive the same settings except B's MCP configuration.
Installed Python/R libraries remain usable. Network is enabled for public data.

Repository/answer/literature read prohibitions are prompt instructions, not an OS
read-access jail. Codex's workspace-write sandbox restricts writes but permits
reads outside the arm, and shell networking can reach literature sites. The
harness does not claim to enforce semantic compliance or complete network
isolation. A director needing hard read isolation must run it in a separately
provisioned environment. Native `web_search` is explicitly disabled in both arms.

B's fixed RESEARCHER_POLICY.md supplies the exact scoped pre-approval and
`eval-policy-approver` identity. The host is instructed to attribute checkpoint
approvals to that policy. `run.json` records the supplied policy source; this
records authorization provenance, not proof that a checkpoint was reached or
that the host obeyed the policy.

## Offline flag verification

Verified with installed `codex-cli 0.153.4`, without model calls:

- `codex --help` and `codex exec --help`: `-c` accepts TOML values and dotted
  paths; JSONL, ephemeral execution, workspace sandbox, non-repo execution,
  ignore-user-config and ignore-rules options are present.
- In a disposable CODEX_HOME, `codex mcp add pca_agent --env
  PCA_MCP_TOOLSET=core --env PCA_RUNS_ROOT=/example/B/runs --env
  PCA_UPSTREAM_ASSESSMENTS=/example/assessments.json -- pca-agent-mcp`
  generated `[mcp_servers.pca_agent] command` and its `env` table.
- `codex -c 'mcp_servers.pca_agent.command="pca-agent-mcp"' -c
  'mcp_servers.pca_agent.args=[]' -c 'mcp_servers.pca_agent.env={...}' mcp get
  pca_agent --json` round-tripped the stdio command, empty args and all three
  environment entries. Separate dotted env keys were also round-tripped.
- `codex features list` supplies the feature names used for host isolation.

Exact B overrides (each supplied as a separate `-c` argument; strings TOML-quoted):

```text
mcp_servers.pca_agent.command="<resolved PATH entry for pca-agent-mcp>"
mcp_servers.pca_agent.args=[]
mcp_servers.pca_agent.env.PCA_MCP_TOOLSET="core"
mcp_servers.pca_agent.env.PCA_RUNS_ROOT="<absolute arm B directory>/runs"
mcp_servers.pca_agent.env.PCA_UPSTREAM_ASSESSMENTS="<director-supplied absolute path>"
```

A receives no MCP flags. Both use `codex exec -m gpt-6-astra -c
model_reasoning_effort=medium`. Complete argv is recorded per arm in `run.json`.

## Outputs and interpretation

Each arm retains `events.jsonl`, `stderr.log`, and `run.json` (wall seconds, exit,
timeout, argv, R version, observed token usage, MCP count, URLs/hosts and malformed
JSONL count). Timeout kills the process group, retains partial events, and records
exit 124. Other exits are preserved. Interrupted runs retain an unfinished record
and cannot be restarted over their evidence.

`collect` writes results.tsv including unrun arms with blank exit/time/token
fields. Tokens sum completed-turn input and output usage; cached input is not
added twice. Missing usage remains blank, never reported as zero. MCP calls are
counted by unique item ID to avoid double counting started/completed events.
Hosts/URLs are strings visible in events, including commands, outputs and prose;
they are **not a verified or exhaustive list of contacted hosts**. Native search
events are counted separately in run.json for review. ANSWER.md must exist and
be nonempty for `has_answer=True`; its content is never scored or read by collect.
