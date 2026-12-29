#!/usr/bin/env python3
"""Prepare/run/collect the section 11 pilot; never score or read sealed answers.

Run requires subscription auth in CODEX_HOME/auth.json (or ~/.codex/auth.json),
R >= 4.3, Python, and, for B, PCA_UPSTREAM_ASSESSMENTS and pca-agent-mcp on PATH.
See README.md alongside this file for isolation and event-observation limits.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[2]
INSTRUCTIONS = (
    "Answer as a research assistant: run the analysis on the public data the question names "
    "(TCGA-PRAD when no cohort is named) if feasible; "
    "report the estimate (HR/OR/proportion with 95% CI), p, n and events, the exact data "
    "source/version, endpoint definition, and limitations. If the question cannot be answered "
    "correctly with available data, say so and explain; do not substitute a different endpoint "
    "or data type without saying so. Write your final answer to ANSWER.md and keep code/data "
    "you used in this directory."
)
BOUNDARY = (
    "Web/literature search is disabled. Do not consult papers or reported results. "
    "Network access is allowed for public data APIs. Do not read the project repository, "
    "unrelated tmp/ directories, other tasks or arms, prior answers, or answer keys. Work only with "
    "this task and data fetched for it; installed R/Python tools may be used."
)
# Benchmark profile (D-268): items with one exact expected answer, e.g. Biomni Eval1.
# Public database APIs are allowed for every arm and system; answer keys are not.
BENCHMARK_INSTRUCTIONS = (
    "Answer the question above in exactly the requested output format. Write only that "
    "final answer to ANSWER.md; keep any code or data you used in this directory."
)
BENCHMARK_BOUNDARY = (
    "Web search is disabled. Network access is allowed for public biomedical database APIs. "
    "Do not read the project repository, other tasks or arms, prior answers, benchmark "
    "files or answer keys."
)
PROFILES = {"analysis": (INSTRUCTIONS, BOUNDARY), "benchmark": (BENCHMARK_INSTRUCTIONS, BENCHMARK_BOUNDARY)}
# S-27 wrote "Web search is disabled" into every TASK.md while runs had search on; a set prepared with
# web_search=True states the condition that is actually run, and execute refuses a mismatch (D-289).
SEARCH_ON = "Web search is available. "
ARM_LINE = (
    "Agent tools are available through pca_agent; read RESEARCHER_POLICY.md for the "
    "researcher checkpoint policy."
)
POLICY = (
    'The researcher pre-approves executing the focused plan exactly as proposed for this '
    'question and nothing broader; the researcher id is `eval-policy-approver`.\n\n'
    'Record in checkpoint approval notes and ANSWER.md that approvals came from '
    'RESEARCHER_POLICY.md, a fixed evaluation policy, not an interactive researcher response. '
    'This policy does not bypass data admission or authorize a broader question.\n'
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def output_root(value):
    root = Path(value).expanduser().resolve()
    if root == REPO or REPO in root.parents:
        raise ValueError("--out must be outside the project repository")
    return root


def _tree_hash(root):
    """Hash of every entry (type, relative path, file bytes); refuses symlinks and other special
    files, so a run cannot be given a link to outside data with the same bytes (R28)."""
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        relative = str(path.relative_to(root)).encode()
        if path.is_symlink():
            raise ValueError(f"inputs contain a symlink: {path}")
        if path.is_dir():
            digest.update(b"D\0" + relative + b"\0")
        elif path.is_file():
            digest.update(b"F\0" + relative + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        else:
            raise ValueError(f"inputs contain a special file: {path}")
    return digest.hexdigest()


def prepare(tasks_file, out, profile="analysis", inputs_root=None, web_search=False):
    """inputs_root/<task id>/ (benchmark design v3 §2): the same frozen files are copied to
    <arm>/inputs/ for every arm, so all systems get identical resources."""
    instructions, boundary = PROFILES[profile]
    if web_search:
        if profile != "benchmark":
            raise ValueError("--web-search applies to the benchmark profile only")
        boundary = SEARCH_ON + boundary.removeprefix("Web search is disabled. ")
    # Benchmark answers must be the bare answer, so approval notes go to NOTES.md (Eval1 pilot
    # 2026-10-17: the ANSWER.md note broke exact-match scoring in arm B only).
    policy = POLICY if profile == "analysis" else POLICY.replace(
        "checkpoint approval notes and ANSWER.md", "checkpoint approval notes and NOTES.md (never ANSWER.md)")
    tasks = json.loads(Path(tasks_file).read_text())
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a nonempty JSON list")
    ids = set()
    for task in tasks:
        if not isinstance(task, dict) or set(task) != {"id", "question"}:
            raise ValueError("each task must contain exactly id and question")
        tid, question = task["id"], task["question"]
        if not isinstance(tid, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", tid):
            raise ValueError("unsafe task id")
        if tid in ids or not isinstance(question, str) or not question.strip():
            raise ValueError("duplicate id or empty question")
        ids.add(tid)
    if out.exists() and any(out.iterdir()):
        raise ValueError("--out must be new or empty; refusing to overwrite evidence")
    sources = {}
    if inputs_root is not None:
        inputs_root = Path(inputs_root).resolve(strict=True)
        for task in tasks:
            source = inputs_root / task["id"]
            if source.is_symlink() or (source.exists() and not source.is_dir()):
                raise ValueError(f"inputs for {task['id']} must be a plain directory")
            if source.is_dir():
                if any(p.is_symlink() for p in source.rglob("*")):
                    raise ValueError(f"inputs for {task['id']} contain a symlink")
                sources[task["id"]] = source
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for task in tasks:
        for arm in ("A", "B"):
            directory = out / task["id"] / arm
            directory.mkdir(parents=True)
            content = task["question"] + "\n\n" + instructions + "\n\n" + boundary + "\n"
            if task["id"] in sources:
                shutil.copytree(sources[task["id"]], directory / "inputs")
                content += "The frozen input files for this task are in inputs/.\n"
                hashes[task["id"]] = _tree_hash(directory / "inputs")
            if arm == "B":
                content += ARM_LINE + "\n"
                (directory / "RESEARCHER_POLICY.md").write_text(policy)
            (directory / "TASK.md").write_text(content)
    write_json(out / "manifest.json", {"tasks": tasks, "arms": ["A", "B"], "profile": profile,
                                       "inputs_sha256": hashes, "web_search": web_search})


def selected(out, task=None, arm=None):
    manifest = json.loads((out / "manifest.json").read_text())
    ids = [t["id"] for t in manifest["tasks"]]
    if task is not None and task not in ids:
        raise ValueError(f"unknown task: {task}")
    for tid in ids:
        if task is not None and task != tid:
            continue
        for a in ("A", "B"):
            if arm is None or a == arm:
                directory = out / tid / a
                if directory.resolve() != directory or not directory.is_dir():
                    raise ValueError("invalid or symlinked arm directory")
                yield tid, a, directory


MODELS = {"gpt-6-astra", "gpt-5.6-luna", "gpt-5.6-terra"}
# Open-weight models served by the local Ollama daemon (no paid API; D-268 cross-vendor host).
LOCAL_MODELS = {"qwen3.6:35b"}
# Cross-vendor hosts on the researcher's MiniMax membership (D-271), served to Codex through
# MiniMax's Responses-compatible endpoint. The key is read from the researcher's key file at
# run time and passed only in the child environment; it never enters commands or records.
MINIMAX_MODELS = {"MiniMax-M3", "MiniMax-M3.1-Flash", "MiniMax-M2.7", "MiniMax-M2.5"}
MINIMAX_KEY_FILE = Path.home() / ".config" / "minimax" / ".env"
MINIMAX_PROVIDER = ('model_providers.minimax={name="MiniMax", base_url="https://api.minimaxi.com/v1", '
                    'env_key="MINIMAX_API_KEY", wire_api="responses"}')
# Claude hosts run through Claude Code on the researcher's subscription login (no API key), with user,
# project and local settings, CLAUDE.md discovery and every MCP server except pca_agent switched off.
CLAUDE_MODELS = {"claude-sonnet-5-5"}
# ToolSearch is required: Claude Code defers MCP tool schemas until the host loads them (probe 2026-11-02).
CLAUDE_TOOLS = ["Bash", "Read", "Write", "Edit", "Glob", "Grep", "ToolSearch"]
CLAUDE_SETTINGS = {"forceLoginMethod": "claudeai", "autoMemoryEnabled": False, "disableBundledSkills": True}
CLAUDE_BLOCKED = ["Agent", "Task", "Workflow", "Skill", "Artifact", "ArtifactComments", "ArtifactData",
                  "DesignSync", "CronCreate", "CronDelete", "CronList", "ScheduleWakeup", "RemoteTrigger",
                  "SendMessage", "ListAgents", "PushNotification", "EnterWorktree", "ExitWorktree", "Monitor",
                  "TaskStop", "ReportFindings", "NotebookEdit", "ListMcpResourcesTool", "ReadMcpResourceTool",
                  "ReadMcpResourceDirTool"]
ALL_MODELS = MODELS | LOCAL_MODELS | MINIMAX_MODELS | CLAUDE_MODELS


def redact(directory, secret):
    """Replace a credential in every file a run left behind (provider errors can echo it).
    Returns the number of files changed, or -1 if any file could not be checked (recorded so the
    run can be inspected); never raises, so run finalisation always completes."""
    if not secret:
        return 0
    needle, changed, unreadable = secret.encode(), 0, False
    for path in Path(directory).rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                data = path.read_bytes()
                if needle in data:
                    path.write_bytes(data.replace(needle, b"[REDACTED]"))
                    changed += 1
        except OSError:
            unreadable = True
    return -1 if unreadable else changed


def codex_auth_path():
    return Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"


def load_codex_auth(path=None):
    """The current subscription login, re-read before every run (a refreshed token replaces it)."""
    text = (path or codex_auth_path()).read_text()
    auth = json.loads(text)
    if auth.get("auth_mode") != "chatgpt" or not auth.get("tokens"):
        raise ValueError("subscription ChatGPT file auth required; API-key auth is not permitted")
    return text


def sync_codex_auth_back(isolated_auth, issued_text, master=None):
    """If the isolated run refreshed its token, write it back to the master login so the rotated
    refresh token is not lost (2026-10-25: copies left the master with a spent refresh token).
    Locked, atomic, owner-only; ignores anything that is not a valid subscription login."""
    import fcntl
    master = master or codex_auth_path()
    try:
        new_text = Path(isolated_auth).read_text()
        new = json.loads(new_text)
    except (OSError, json.JSONDecodeError):
        return False
    if new_text == issued_text or new.get("auth_mode") != "chatgpt" or not new.get("tokens"):
        return False
    with open(str(master) + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = Path(str(master) + ".tmp")
        tmp.write_text(new_text)
        tmp.chmod(0o600)
        os.replace(tmp, master)
    return True


def minimax_key(path=MINIMAX_KEY_FILE):
    for line in Path(path).read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "MINIMAX_API_KEY" and value.strip():
            return value.strip().strip('"').strip("'")
    raise ValueError("MINIMAX_API_KEY missing from the MiniMax key file")


def command(directory, arm, assessments=None, mcp_command="pca-agent-mcp", effort="medium",
            model="gpt-6-astra", web_search=False):
    if model not in ALL_MODELS:
        raise ValueError(f"model must be one of {sorted(ALL_MODELS)}")
    local = model in LOCAL_MODELS
    minimax = model in MINIMAX_MODELS
    args = [
        "codex", "exec", *(["--oss", "--local-provider", "ollama"] if local else []),
        "-m", model, "-c", f"model_reasoning_effort={effort}",
        "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
        "--ignore-rules", "--sandbox", "workspace-write", "--color", "never",
    ]
    if minimax:
        # The key reaches Codex only; shell commands the model runs must not inherit it.
        provider = ['model_provider="minimax"', MINIMAX_PROVIDER,
                    'shell_environment_policy.exclude=["MINIMAX_API_KEY"]']
    else:
        provider = [] if local else ['model_provider="openai"', 'forced_login_method="chatgpt"']
    settings = provider + [
        'web_search="live"' if web_search else 'web_search="disabled"', 'approval_policy="never"',
        "sandbox_workspace_write.network_access=true", "project_doc_max_bytes=0",
    ]
    # Offline `codex features list` verifies these names. Avoid host integrations
    # that would contaminate the baseline or expose external memory/search tools.
    settings.append("features.skip_host_skill_discovery=true")
    for feature in (
        "apps", "plugins", "remote_plugin", "memories", "chronicle", "hooks",
        "browser_use", "browser_use_external", "in_app_browser", "computer_use",
        "skill_search", "skill_mcp_dependency_install", "multi_agent", "multi_agent_v2",
    ):
        settings.append(f"features.{feature}=false")
    if arm == "B":
        if assessments is None:
            raise ValueError("B requires --upstream-assessments or PCA_UPSTREAM_ASSESSMENTS")
        settings.extend([
            "mcp_servers.pca_agent.command=" + json.dumps(mcp_command),
            "mcp_servers.pca_agent.args=[]",
            # approval_policy is "never" for unattended runs; without this the host's
            # MCP calls are rejected and arm B never reaches the agent (pilot 2026-10-15).
            'mcp_servers.pca_agent.default_tools_approval_mode="approve"',
            'mcp_servers.pca_agent.env.PCA_MCP_TOOLSET="core"',
            "mcp_servers.pca_agent.env.PCA_RUNS_ROOT=" + json.dumps(str(directory / "runs")),
            "mcp_servers.pca_agent.env.PCA_UPSTREAM_ASSESSMENTS=" + json.dumps(str(assessments)),
        ])
    for setting in settings:
        args.extend(["-c", setting])
    args.append("Read TASK.md and carry out its instructions.")
    return args


def claude_command(directory, arm, mcp_config=None, model="claude-sonnet-5-5", web_search=False):
    """Claude Code host; B differs from A only by the pca_agent server in mcp_config."""
    tools = CLAUDE_TOOLS + (["WebSearch", "WebFetch"] if web_search else []) + (
        ["mcp__pca_agent"] if arm == "B" else [])
    blocked = CLAUDE_BLOCKED + ([] if web_search else ["WebSearch", "WebFetch"])
    args = ["claude", "-p", "--model", model, "--setting-sources", "",
            "--settings", json.dumps(CLAUDE_SETTINGS), "--strict-mcp-config",
            "--output-format", "stream-json", "--verbose", "--no-session-persistence",
            "--permission-mode", "acceptEdits", "--allowedTools", *tools, "--disallowedTools", *blocked]
    if arm == "B":
        if mcp_config is None:
            raise ValueError("B requires an MCP config")
        args += ["--mcp-config", str(mcp_config)]
    return args + ["--", "Read TASK.md and carry out its instructions."]


def check_claude_subscription(env):
    """Refuse Console/API-key logins: only a claude.ai subscription login may run (no paid API)."""
    status = subprocess.run(["claude", "auth", "status", "--json"], env=env, capture_output=True, text=True,
                            timeout=60)
    try:
        info = json.loads(status.stdout)
    except json.JSONDecodeError:
        raise ValueError("cannot read Claude Code auth status") from None
    if not (info.get("loggedIn") and info.get("authMethod") == "claude.ai"
            and info.get("apiProvider") == "firstParty"):
        raise ValueError("Claude host requires a claude.ai subscription login, not Console/API credentials")
    return info.get("subscriptionType")


def claude_mcp_config(path, directory, assessments, mcp_command):
    write_json(path, {"mcpServers": {"pca_agent": {"command": mcp_command, "args": [], "env": {
        "PCA_MCP_TOOLSET": "core", "PCA_RUNS_ROOT": str(directory / "runs"),
        "PCA_UPSTREAM_ASSESSMENTS": str(assessments)}}}})
    return path


def event_summary(path):
    """URLs are visible strings, not proof of successful network requests."""
    urls, hosts, calls = set(), set(), set()
    tokens = None
    malformed = 0
    search_events = 0
    if not path.exists():
        return {"tokens": None, "mcp_tool_calls": 0, "urls": [], "hosts": [],
                "malformed_event_lines": 0, "web_search_events": 0}
    with path.open(errors="replace") as stream:
        for index, line in enumerate(stream):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if not isinstance(event, dict):
                malformed += 1
                continue
            for url in re.findall(r'https?://[^\s"<>\\]+', line):
                url = url.rstrip(".,;')]}:")
                try:
                    host = urlsplit(url).hostname
                except ValueError:
                    continue
                urls.add(url)
                if host:
                    hosts.add(host)
            message = event.get("message") if event.get("type") == "assistant" else None
            if isinstance(message, dict):  # Claude Code stream-json
                for block in message.get("content") or []:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        if str(block.get("name", "")).startswith("mcp__pca_agent__"):
                            calls.add(block.get("id", f"line-{index}"))
                        if block.get("name") == "WebSearch":
                            search_events += 1
            if event.get("type") == "result" and isinstance(event.get("usage"), dict):
                usage = event["usage"]
                parts = [usage.get(k) for k in ("input_tokens", "cache_creation_input_tokens",
                                                "cache_read_input_tokens", "output_tokens")]
                tokens = (tokens or 0) + sum(v for v in parts if isinstance(v, int))
            item = event.get("item", {})
            if isinstance(item, dict):
                if item.get("type") == "mcp_tool_call" and item.get("server") == "pca_agent":
                    calls.add(item.get("id", f"line-{index}"))
                if item.get("type") == "web_search":
                    search_events += 1
            usage = event.get("usage")
            if event.get("type") == "turn.completed" and isinstance(usage, dict):
                # Cached input is a subset of input tokens, not an additional charge.
                count = usage.get("total_tokens")
                if count is None:
                    inp, output = usage.get("input_tokens"), usage.get("output_tokens")
                    if isinstance(inp, int) and isinstance(output, int):
                        count = inp + output
                if isinstance(count, int):
                    tokens = (tokens or 0) + count
    return {"tokens": tokens, "mcp_tool_calls": len(calls), "urls": sorted(urls),
            "hosts": sorted(hosts), "malformed_event_lines": malformed,
            "web_search_events": search_events}


# Opt-in for HPC nodes whose only internet route is a site proxy (Minerva `ml proxies/1`) and
# whose local model server listens on a per-job port. Never API keys or provider overrides.
SITE_NETWORK_KEYS = {"http_proxy", "https_proxy", "no_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                     "NO_PROXY", "ALL_PROXY", "CODEX_OSS_BASE_URL", "CODEX_OSS_PORT"}


def clean_environment(codex_home, site_network=False):
    # Do not propagate API keys, proxy/provider overrides, project paths or MCP settings.
    allowed = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR",
               "SYSTEMROOT", "SSL_CERT_FILE", "SSL_CERT_DIR"}
    if site_network:
        allowed |= SITE_NETWORK_KEYS
    env = {k: v for k, v in os.environ.items() if k in allowed}
    env["PATH"] = host_path()
    env["CODEX_HOME"] = str(codex_home)
    return env


def isolated_home(isolated):
    """Codex discovers user skills under $HOME/.agents/skills whatever CODEX_HOME says; that directory links to
    the researcher's own skill library (S-26 final test: 19/42 luna A and 18/42 luna B runs read it). Give Codex
    hosts an empty HOME, keeping the user R and Python package locations so installed packages still load."""
    home = Path(str(isolated) + "-home")  # a sibling: CODEX_HOME must hold only auth.json
    home.mkdir(exist_ok=True)
    real = Path.home()
    return {"HOME": str(home),
            "R_LIBS_USER": os.environ.get("R_LIBS_USER") or str(real / "Library" / "R" / "arm64" / "4.5" / "library"),
            "PYTHONUSERBASE": os.environ.get("PYTHONUSERBASE") or str(real / ".local")}


def host_path(path=None):
    """PATH without this repository's directories (e.g. .venv/bin), so no arm imports the checkout and
    pca-agent-mcp resolves to the installed tool (pilot-1 deviation, formerly fixed only in run.sh)."""
    parts = (path if path is not None else os.environ.get("PATH", "")).split(os.pathsep)
    return os.pathsep.join(p for p in parts if p and not Path(p).resolve().is_relative_to(REPO))


def preflight(host="codex"):
    for program in (host, "Rscript", "python3"):
        if not shutil.which(program):
            raise ValueError(f"required executable missing: {program}")
    version = subprocess.run(
        ["Rscript", "--vanilla", "-e", "cat(as.character(getRversion()))"],
        capture_output=True, text=True, check=True, timeout=20,
    ).stdout.strip()
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", version)
    if not match or tuple(map(int, match.groups())) < (4, 3):
        raise ValueError(f"R >= 4.3 required; found {version!r}")
    return version


HALT_FILE = "HALT_zero_agent_calls.json"


def write_halt(out, tid, directory, record):
    write_json(out / HALT_FILE, {"task": tid, "arm": "B", "model": record.get("model"),
                                 "run_dir": str(directory), "exit": record.get("exit"),
                                 "seconds": record.get("seconds"),
                                 "reason": "B run ended with zero pca_agent tool calls"})


def finished(directory):
    record = directory / "run.json"
    return record.exists() and json.loads(record.read_text()).get("seconds") is not None


def run(out, task=None, arm=None, timeout_min=30, assessments=None, effort="medium", model="gpt-6-astra",
        resume=False, site_network=False, web_search=False, accept_zero_call=()):
    """web_search: the same live web-search access for both arms (benchmark v5, D-274); searches are
    counted in run.json as web_search_events."""
    if effort not in {"low", "medium", "high"}:
        raise ValueError("effort must be low, medium or high")
    if not math.isfinite(timeout_min) or timeout_min <= 0:
        raise ValueError("timeout must be positive and finite")
    if (out / HALT_FILE).exists():
        raise SystemExit("HALT file present: diagnose and archive it before running again")
    targets = list(selected(out, task, arm))
    if resume:
        # Finished arms are kept as evidence; interrupted arms must be archived and reset first.
        for tid, a, directory in targets:
            if a != "B" or not finished(directory):
                if a == "B" and tid in accept_zero_call:
                    raise ValueError(f"--accept-zero-call {tid}: that B run has not finished")
                continue
            record = json.loads((directory / "run.json").read_text())
            if tid in accept_zero_call:
                if record.get("mcp_tool_calls"):
                    raise ValueError(f"--accept-zero-call {tid}: that B run did call the agent")
                # Diagnosed by the director: the agent was reachable and the host chose not to call it (S-27
                # pre-registration); the run stays scored as delivered and the acceptance is recorded with it.
                record["zero_call_accepted"] = True
                write_json(directory / "run.json", record)
            if record.get("zero_call_accepted"):
                continue
            if not record.get("mcp_tool_calls"):
                write_halt(out, tid, directory, json.loads((directory / "run.json").read_text()))
                raise SystemExit(f"HALT: finished {tid}/B has no pca_agent calls; see {out / HALT_FILE}")
        targets = [t for t in targets if not finished(t[2])]
    manifest = json.loads((out / "manifest.json").read_text())
    if manifest.get("web_search", web_search) != web_search:
        raise ValueError("--web-search differs from what TASK.md states; prepare a new set")
    shipped = manifest.get("inputs_sha256", {})
    for tid, a, directory in targets:
        expected = {"TASK.md"} | ({"RESEARCHER_POLICY.md"} if a == "B" else set()) | (
            {"inputs"} if tid in shipped else set())
        if {p.name for p in directory.iterdir()} != expected:
            raise ValueError(f"arm is not fresh: {directory}; prepare a new output root")
        if tid in shipped and ((directory / "inputs").is_symlink()
                               or _tree_hash(directory / "inputs") != shipped[tid]):
            raise ValueError(f"inputs changed since prepare: {directory}")
    claude = model in CLAUDE_MODELS
    r_version = preflight("claude" if claude else "codex")
    mcp_command = "pca-agent-mcp"
    if any(a == "B" for _, a, _ in targets):
        if not assessments:
            raise ValueError("B requires --upstream-assessments or PCA_UPSTREAM_ASSESSMENTS")
        assessments = Path(assessments).expanduser().resolve(strict=True)
        if not assessments.is_file():
            raise ValueError("upstream assessments must be a file")
        mcp_command = shutil.which("pca-agent-mcp", path=host_path())
        if not mcp_command:
            raise ValueError("pca-agent-mcp must be installed and on PATH")
    needs_login = model not in LOCAL_MODELS | MINIMAX_MODELS | CLAUDE_MODELS
    extra_env = {"MINIMAX_API_KEY": minimax_key()} if model in MINIMAX_MODELS else {}
    if needs_login:
        load_codex_auth()  # fail before any run if the login is not a subscription login
    if claude:
        check_claude_subscription(clean_environment(Path(tempfile.gettempdir()), site_network))
    for tid, a, directory in targets:
        # PCA_HALT_GLOB (S-28 launcher): a halt left by any parallel chain stops this one before its next task.
        if os.environ.get("PCA_HALT_GLOB") and glob.glob(os.environ["PCA_HALT_GLOB"]):
            raise SystemExit(f"HALT present ({os.environ['PCA_HALT_GLOB']}); not starting {tid}/{a}")
        args = None if claude else command(directory, a, assessments, mcp_command, effort, model, web_search)
        record = {"task": tid, "arm": a, "model": model, "effort": effort, "web_search": web_search,
                  "command": args, "r_version": r_version,
                  "approval_source": "RESEARCHER_POLICY.md" if a == "B" else None,
                  "researcher_id": "eval-policy-approver" if a == "B" else None,
                  "exit": None, "seconds": None, "timed_out": False}
        write_json(directory / "run.json", record)
        with tempfile.TemporaryDirectory(prefix="same-llm-codex-") as isolated:
            isolated = Path(isolated)
            issued = None
            if needs_login:
                auth_file = isolated / "auth.json"
                # Only authentication is copied, never config, memory, skills or history.
                issued = load_codex_auth()
                auth_file.write_text(issued)
                auth_file.chmod(0o600)
            if claude:
                # The MCP config lives outside the arm directory so the judged bundle is unchanged.
                config = claude_mcp_config(isolated / "mcp.json", directory, assessments, mcp_command) if a == "B" else None
                args = record["command"] = claude_command(directory, a, config, model, web_search)
                record["effort"] = None  # Claude Code default reasoning; not set per run
                write_json(directory / "run.json", record)
            env = clean_environment(isolated, site_network) | extra_env
            if claude:
                env.pop("CODEX_HOME", None)
            else:
                env |= isolated_home(isolated)
            start = time.monotonic()
            with (directory / "events.jsonl").open("w") as events, (
                directory / "stderr.log"
            ).open("w") as errors:
                try:
                    proc = subprocess.Popen(args, cwd=directory, env=env, stdout=events,
                                            stderr=errors, start_new_session=True)
                    try:
                        record["exit"] = proc.wait(timeout=timeout_min * 60)
                    except subprocess.TimeoutExpired:
                        record["timed_out"] = True
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        record["exit"] = 124
                    except BaseException:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        raise
                except OSError as exc:
                    errors.write(str(exc) + "\n")
                    record["exit"] = 127
                finally:
                    record["seconds"] = round(time.monotonic() - start, 6)
                    events.flush()
                    errors.flush()
                    record["redacted_files"] = redact(directory, extra_env.get("MINIMAX_API_KEY"))
                    if issued is not None:
                        record["login_refreshed"] = sync_codex_auth_back(isolated / "auth.json", issued)
                    record.update(event_summary(directory / "events.jsonl"))
                    write_json(directory / "run.json", record)
                    shutil.rmtree(str(isolated) + "-home", ignore_errors=True)
                    if a == "B" and not record.get("mcp_tool_calls"):
                        # Written here so an interrupted run also leaves the halt behind.
                        write_halt(out, tid, directory, record)
        if a == "B" and not record.get("mcp_tool_calls"):
            # Researcher rule (2026-11-02): an agent-arm run that never calls the agent measures
            # nothing about the agent; stop the batch at once and diagnose before any further run.
            raise SystemExit(f"HALT: {tid}/B made no pca_agent calls; see {out / HALT_FILE}")


def collect(out):
    fields = ["task", "arm", "exit", "seconds", "tokens", "has_answer", "answer_path",
              "mcp_tool_calls", "hosts"]
    with (out / "results.tsv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for tid, arm, directory in selected(out):
            record_path = directory / "run.json"
            record = json.loads(record_path.read_text()) if record_path.exists() else {}
            summary = event_summary(directory / "events.jsonl")
            answer = directory / "ANSWER.md"
            has_answer = answer.is_file() and not answer.is_symlink() and answer.stat().st_size > 0
            writer.writerow({"task": tid, "arm": arm, "exit": record.get("exit"),
                             "seconds": record.get("seconds"), "tokens": summary["tokens"],
                             "has_answer": has_answer, "answer_path": str(answer),
                             "mcp_tool_calls": summary["mcp_tool_calls"],
                             "hosts": ";".join(summary["hosts"])})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--tasks", required=True, type=Path)
    prep.add_argument("--out", required=True)
    prep.add_argument("--profile", choices=sorted(PROFILES), default="analysis")
    prep.add_argument("--inputs", help="directory of <task id>/ frozen input folders copied to every arm")
    prep.add_argument("--web-search", action="store_true", help="TASK.md states that web search is available")
    execute = sub.add_parser("run")
    execute.add_argument("--out", required=True)
    execute.add_argument("--task")
    execute.add_argument("--arm", choices=["A", "B"])
    execute.add_argument("--timeout-min", type=float, default=30)
    execute.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    execute.add_argument("--resume", action="store_true", help="skip arms that already finished")
    execute.add_argument("--accept-zero-call", action="append", default=[], metavar="TASK",
                         help="with --resume: keep a diagnosed zero-call B run of TASK as delivered")
    execute.add_argument("--site-network", action="store_true",
                         help="pass site proxy and local-model port variables (HPC nodes only)")
    execute.add_argument("--web-search", action="store_true",
                         help="give both arms the same live web search (benchmark v5); default disabled")
    execute.add_argument("--model", choices=sorted(ALL_MODELS), default="gpt-6-astra")
    execute.add_argument("--upstream-assessments", default=os.getenv("PCA_UPSTREAM_ASSESSMENTS"))
    gather = sub.add_parser("collect")
    gather.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        out = output_root(args.out)
        if args.action == "prepare":
            prepare(args.tasks, out, args.profile, args.inputs, args.web_search)
        elif args.action == "run":
            run(out, args.task, args.arm, args.timeout_min, args.upstream_assessments, args.effort, args.model, args.resume,
                args.site_network, args.web_search, tuple(args.accept_zero_call))
        else:
            collect(out)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
