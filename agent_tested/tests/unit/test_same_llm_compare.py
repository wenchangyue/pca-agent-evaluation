"""The pilot tests never launch a real model or MCP server."""

import csv
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/eval/same_llm_compare.py"
spec = importlib.util.spec_from_file_location("same_llm_compare", SCRIPT)
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


@pytest.fixture
def prepared(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([
        {"id": "Q01", "question": "First question?\nVerbatim second line."},
        {"id": "Q02", "question": "Second question?"},
    ]))
    out = tmp_path / "pilot"
    harness.main(["prepare", "--tasks", str(tasks), "--out", str(out)])
    return out


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    codex = bindir / "codex"
    codex.write_text("#!/usr/bin/env python3\n" + r'''
import json, os, pathlib, subprocess, sys, time
cwd = pathlib.Path.cwd()
home = pathlib.Path(os.environ["CODEX_HOME"])
assert set(p.name for p in home.iterdir()) == {"auth.json"}
assert "OPENAI_API_KEY" not in os.environ
assert "PCA_UPSTREAM_ASSESSMENTS" not in os.environ
(cwd / "invocation.json").write_text(json.dumps({
    "args": sys.argv[1:], "cwd": str(cwd), "codex_home": str(home), "home": os.environ.get("HOME"),
    "r_libs_user": os.environ.get("R_LIBS_USER")}))
if not (cwd / "TASK.md").read_text().startswith("NOMCP"):
    print(json.dumps({"type": "item.started", "item": {
        "id": "m1", "type": "mcp_tool_call", "server": "pca_agent"}}), flush=True)
    print(json.dumps({"type": "item.completed", "item": {
        "id": "m1", "type": "mcp_tool_call", "server": "pca_agent"}}), flush=True)
print(json.dumps({"type": "item.completed", "item": {
    "type": "command_execution", "command": "curl https://www.cbioportal.org/api/studies"}}),
    flush=True)
print("fake stderr", file=sys.stderr, flush=True)
if (cwd / "TASK.md").read_text().startswith("TIMEOUT"):
    child = subprocess.Popen([sys.executable, "-c",
        "import time,pathlib; time.sleep(0.7); pathlib.Path('child-survived').touch()"])
    time.sleep(60)
print(json.dumps({"type": "turn.completed", "usage": {
    "input_tokens": 100, "cached_input_tokens": 80, "output_tokens": 20}}), flush=True)
(cwd / "ANSWER.md").write_text("Fake answer, never scientifically scored.")
sys.exit(7 if (cwd / "TASK.md").read_text().startswith("FAIL") else 0)
''')
    codex.chmod(0o755)
    for name, body in [("Rscript", "print('4.3.3')"), ("pca-agent-mcp", "raise SystemExit(99)")]:
        executable = bindir / name
        executable.write_text(f"#!/usr/bin/env python3\n{body}\n")
        executable.chmod(0o755)
    auth_home = tmp_path / "auth"
    auth_home.mkdir()
    (auth_home / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"fake": 1}}))
    (auth_home / "config.toml").write_text('[mcp_servers.forbidden]\ncommand="forbidden"\n')
    (auth_home / "AGENTS.md").write_text("Forbidden global instructions")
    monkeypatch.setenv("CODEX_HOME", str(auth_home))
    monkeypatch.setenv("PATH", str(bindir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-child")
    assessments = tmp_path / "upstream assessments.json"
    assessments.write_text("{}")
    monkeypatch.setenv("PCA_UPSTREAM_ASSESSMENTS", str(assessments))
    return assessments


def test_layout_and_verbatim_prompt(prepared):
    for tid in ("Q01", "Q02"):
        a, b = prepared / tid / "A", prepared / tid / "B"
        assert {p.name for p in a.iterdir()} == {"TASK.md"}
        assert {p.name for p in b.iterdir()} == {"TASK.md", "RESEARCHER_POLICY.md"}
        assert (b / "TASK.md").read_text() == (a / "TASK.md").read_text() + harness.ARM_LINE + "\n"
        assert "eval-policy-approver" in (b / "RESEARCHER_POLICY.md").read_text()
        assert "approvals came from" in (b / "RESEARCHER_POLICY.md").read_text()
    assert (prepared / "Q01/A/TASK.md").read_text().startswith(
        "First question?\nVerbatim second line.\n")


def test_run_flags_isolation_and_collect(prepared, fake_tools):
    harness.main(["run", "--out", str(prepared), "--task", "Q01"])
    invocations = []
    for arm in ("A", "B"):
        directory = prepared / "Q01" / arm
        invocation = json.loads((directory / "invocation.json").read_text())
        args = invocation["args"]
        invocations.append(args)
        assert args[:5] == ["exec", "-m", "gpt-6-astra", "-c", "model_reasoning_effort=medium"]
        assert 'web_search="disabled"' in args
        assert "sandbox_workspace_write.network_access=true" in args
        assert 'forced_login_method="chatgpt"' in args
        assert "--ignore-user-config" in args
        assert "features.apps=false" in args
        assert "features.plugins=false" in args
        assert "features.skip_host_skill_discovery=true" in args
        assert "project_doc_max_bytes=0" in args
        assert "--search" not in args
        assert invocation["cwd"] == str(directory)
        assert not Path(invocation["codex_home"]).exists()
        # Codex reads user skills from $HOME/.agents/skills; hosts get an empty, removed HOME (2026-11-02).
        assert invocation["home"] != str(Path.home()) and not Path(invocation["home"]).exists()
        assert invocation["r_libs_user"]
        record = json.loads((directory / "run.json").read_text())
        assert record["exit"] == 0 and record["seconds"] > 0
        assert record["tokens"] == 120
        assert record["urls"] == ["https://www.cbioportal.org/api/studies"]
        assert (directory / "stderr.log").read_text() == "fake stderr\n"
        if arm == "A":
            assert not any("mcp_servers" in arg for arg in args)
            assert record["approval_source"] is None
        else:
            assert any(arg.startswith("mcp_servers.pca_agent.command=") for arg in args)
            assert 'mcp_servers.pca_agent.args=[]' in args
            assert 'mcp_servers.pca_agent.env.PCA_MCP_TOOLSET="core"' in args
            assert ("mcp_servers.pca_agent.env.PCA_RUNS_ROOT=" +
                    json.dumps(str(directory / "runs"))) in args
            assert ("mcp_servers.pca_agent.env.PCA_UPSTREAM_ASSESSMENTS=" +
                    json.dumps(str(fake_tools))) in args
            assert record["approval_source"] == "RESEARCHER_POLICY.md"
    assert invocations[0] == [
        arg for i, arg in enumerate(invocations[1])
        if not arg.startswith("mcp_servers.")
        and not (arg == "-c" and invocations[1][i + 1].startswith("mcp_servers."))
    ]
    assert not (prepared / "Q02/A/run.json").exists()
    harness.main(["collect", "--out", str(prepared)])
    with (prepared / "results.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 4
    assert rows[0]["tokens"] == "120"
    assert rows[0]["mcp_tool_calls"] == "1"  # started/completed deduplicated
    assert rows[0]["has_answer"] == "True"
    assert rows[0]["hosts"] == "www.cbioportal.org"
    assert rows[2]["exit"] == rows[2]["tokens"] == ""
    assert rows[2]["has_answer"] == "False"
    with pytest.raises(ValueError, match="not fresh"):
        harness.run(prepared, "Q01", "A")


def test_timeout_kills_descendants_and_keeps_partial_events(prepared, fake_tools):
    directory = prepared / "Q01/A"
    (directory / "TASK.md").write_text("TIMEOUT")
    harness.run(prepared, "Q01", "A", timeout_min=0.005)
    record = json.loads((directory / "run.json").read_text())
    assert record["exit"] == 124 and record["timed_out"] is True
    assert record["seconds"] < 5
    assert record["tokens"] is None and record["mcp_tool_calls"] == 1
    time.sleep(0.8)
    assert not (directory / "child-survived").exists()
    assert not (directory / "ANSWER.md").exists()


def test_nonzero_exit(prepared, fake_tools):
    (prepared / "Q01/A/TASK.md").write_text("FAIL")
    harness.run(prepared, "Q01", "A")
    assert json.loads((prepared / "Q01/A/run.json").read_text())["exit"] == 7


def test_partial_events_and_usage(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text('\n'.join([
        json.dumps({"type": "turn.completed", "usage": {"total_tokens": 13}}),
        json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 20, "cached_input_tokens": 10, "output_tokens": 2}}),
        json.dumps({"item": {"type": "web_search", "url": "https://example.org/paper"}}),
        '[1,2]', '{"truncated":',
    ]))
    summary = harness.event_summary(events)
    assert summary["tokens"] == 35
    assert summary["malformed_event_lines"] == 2
    assert summary["web_search_events"] == 1
    assert summary["hosts"] == ["example.org"]


@pytest.mark.parametrize("tid", ["../escape", "/absolute", "x/y", "..", ""])
def test_unsafe_ids(tmp_path, tid):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": tid, "question": "q"}]))
    with pytest.raises(ValueError, match="unsafe"):
        harness.prepare(tasks, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_no_overwrite_and_outside_repo(prepared, tmp_path):
    with pytest.raises(ValueError, match="outside"):
        harness.output_root(harness.REPO / "runs/pilot")
    tasks = tmp_path / "tasks.json"
    with pytest.raises(ValueError, match="overwrite"):
        harness.prepare(tasks, prepared)
    with pytest.raises(ValueError, match="unknown task"):
        list(harness.selected(prepared, "absent"))


def test_api_key_auth_and_missing_assessments_rejected(prepared, fake_tools):
    with pytest.raises(ValueError, match="upstream-assessments"):
        harness.run(prepared, "Q01", "B")
    auth = Path(os.environ["CODEX_HOME"]) / "auth.json"
    auth.write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "fake"}))
    with pytest.raises(ValueError, match="subscription"):
        harness.run(prepared, "Q01", "A")
    assert not (prepared / "Q01/A/events.jsonl").exists()


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_bad_timeout(prepared, timeout):
    with pytest.raises(ValueError, match="timeout"):
        harness.run(prepared, "Q01", "A", timeout)


def test_local_model_uses_ollama_without_subscription_auth(tmp_path):
    args = harness.command(tmp_path, "A", model="qwen3.6:35b")
    assert args[:7] == ["codex", "exec", "--oss", "--local-provider", "ollama", "-m", "qwen3.6:35b"]
    assert 'forced_login_method="chatgpt"' not in args and 'model_provider="openai"' not in args
    assert 'web_search="disabled"' in args
    with pytest.raises(ValueError, match="model must be one of"):
        harness.command(tmp_path, "A", model="llama-unknown")


def test_minimax_model_uses_key_file_provider_never_in_args(tmp_path, monkeypatch):
    args = harness.command(tmp_path, "A", model="MiniMax-M3")
    assert args[:4] == ["codex", "exec", "-m", "MiniMax-M3"]
    assert 'model_provider="minimax"' in args and harness.MINIMAX_PROVIDER in args
    assert 'forced_login_method="chatgpt"' not in args and 'web_search="disabled"' in args
    key_file = tmp_path / ".env"
    key_file.write_text('MINIMAX_GROUP_ID=1\nMINIMAX_API_KEY="sentinel-key"\n')
    assert harness.minimax_key(key_file) == "sentinel-key"
    assert not any("sentinel-key" in a for a in args)
    key_file.write_text("MINIMAX_API_KEY=\n")
    with pytest.raises(ValueError, match="MINIMAX_API_KEY missing"):
        harness.minimax_key(key_file)
    monkeypatch.setenv("MINIMAX_API_KEY", "ambient")
    assert "MINIMAX_API_KEY" not in harness.clean_environment(tmp_path)  # only the run adds it
    assert 'shell_environment_policy.exclude=["MINIMAX_API_KEY"]' in args  # model shells never see it


def test_redact_removes_credential_from_every_run_file(tmp_path):
    (tmp_path / "events.jsonl").write_text('{"error": "provider rejected sentinel-key"}\n')
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "stderr.log").write_text("auth sentinel-key failed")
    (tmp_path / "clean.txt").write_text("nothing here")
    assert harness.redact(tmp_path, "sentinel-key") == 2
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert "sentinel-key" not in path.read_text()
    assert "[REDACTED]" in (tmp_path / "events.jsonl").read_text()
    assert harness.redact(tmp_path, None) == 0
    locked = tmp_path / "locked.txt"
    locked.write_text("sentinel-key")
    locked.chmod(0)
    try:
        assert harness.redact(tmp_path, "sentinel-key") == -1  # flagged, never raises
    finally:
        locked.chmod(0o600)


def test_frozen_inputs_identical_for_both_arms_and_tamper_checked(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": "T1", "question": "q1"}, {"id": "T2", "question": "q2"}]))
    inputs = tmp_path / "inputs"
    (inputs / "T1" / "sub").mkdir(parents=True)
    (inputs / "T1" / "table.tsv").write_text("a\tb\n1\t2\n")
    (inputs / "T1" / "sub" / "doc.txt").write_text("readme")
    out = tmp_path / "out"
    harness.main(["prepare", "--tasks", str(tasks), "--out", str(out), "--profile", "benchmark",
                  "--inputs", str(inputs)])
    for arm in "AB":
        assert (out / "T1" / arm / "inputs" / "table.tsv").read_text() == "a\tb\n1\t2\n"
        assert "inputs/" in (out / "T1" / arm / "TASK.md").read_text()
        assert not (out / "T2" / arm / "inputs").exists()  # no inputs for T2
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["inputs_sha256"]) == {"T1"}
    (out / "T1" / "B" / "inputs" / "table.tsv").write_text("tampered")
    monkeypatch.setattr(harness, "preflight", lambda host="codex": "4.4.0")
    with pytest.raises(ValueError, match="inputs changed since prepare"):
        harness.run(out, "T1", "B", assessments=tasks)
    bad = tmp_path / "bad"
    (bad / "T1").mkdir(parents=True)
    (bad / "T1" / "link").symlink_to(tasks)
    with pytest.raises(ValueError, match="symlink"):
        harness.prepare(tasks, tmp_path / "out2", "benchmark", bad)


def test_benchmark_profile_task_text(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": "E1", "question": "Output only the gene symbol."}]))
    out = tmp_path / "out"
    harness.main(["prepare", "--tasks", str(tasks), "--out", str(out), "--profile", "benchmark"])
    text = (out / "E1/B/TASK.md").read_text()
    assert harness.BENCHMARK_INSTRUCTIONS in text and harness.BENCHMARK_BOUNDARY in text
    assert harness.INSTRUCTIONS not in text and harness.ARM_LINE in text
    assert json.loads((out / "manifest.json").read_text())["profile"] == "benchmark"
    policy = (out / "E1/B/RESEARCHER_POLICY.md").read_text()
    assert "NOTES.md (never ANSWER.md)" in policy and "notes and ANSWER.md" not in policy


def test_resume_skips_finished_arms_and_runs_the_rest(prepared, fake_tools):
    harness.main(["run", "--out", str(prepared), "--task", "Q01"])
    first = (prepared / "Q01/A/run.json").read_text()
    with pytest.raises(ValueError, match="not fresh"):
        harness.run(prepared, assessments=fake_tools)
    harness.main(["run", "--out", str(prepared), "--resume", "--upstream-assessments", str(fake_tools)])
    assert (prepared / "Q01/A/run.json").read_text() == first  # finished arm untouched
    assert json.loads((prepared / "Q02/A/run.json").read_text())["exit"] == 0


def test_claude_host_isolation_flags_and_agent_call_count(prepared, fake_tools, tmp_path):
    claude = fake_tools.parent / "bin" / "claude"
    claude.write_text("#!/usr/bin/env python3\n" + r'''
import json, os, pathlib, sys
cwd = pathlib.Path.cwd()
assert "ANTHROPIC_API_KEY" not in os.environ and "OPENAI_API_KEY" not in os.environ
args = sys.argv[1:]
config = args[args.index("--mcp-config") + 1] if "--mcp-config" in args else None
(cwd / "invocation.json").write_text(json.dumps({"args": args,
    "config": json.loads(pathlib.Path(config).read_text()) if config else None}))
blocks = [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}]
if config:
    blocks.append({"type": "tool_use", "id": "t2", "name": "mcp__pca_agent__pca_skills", "input": {}})
print(json.dumps({"type": "assistant", "message": {"content": blocks}}), flush=True)
print(json.dumps({"type": "result", "usage": {"input_tokens": 10, "cache_read_input_tokens": 5,
                                             "output_tokens": 3}}), flush=True)
(cwd / "ANSWER.md").write_text("Fake answer.")
''')
    claude.chmod(0o755)
    calls = []
    harness_check = harness.check_claude_subscription
    harness.check_claude_subscription = lambda env: calls.append(env) or "max"
    try:
        harness.run(prepared, task="Q01", assessments=fake_tools, model="claude-sonnet-5-5")
    finally:
        harness.check_claude_subscription = harness_check
    assert len(calls) == 1 and "ANTHROPIC_API_KEY" not in calls[0]
    for arm in ("A", "B"):
        directory = prepared / "Q01" / arm
        invocation = json.loads((directory / "invocation.json").read_text())
        args = invocation["args"]
        assert args[:4] == ["-p", "--model", "claude-sonnet-5-5", "--setting-sources"]
        assert args[4] == "" and "--strict-mcp-config" in args and "--no-session-persistence" in args
        assert json.loads(args[args.index("--settings") + 1]) == {
            "forceLoginMethod": "claudeai", "autoMemoryEnabled": False, "disableBundledSkills": True}
        assert "ToolSearch" in args[args.index("--allowedTools"):args.index("--disallowedTools")]
        assert "Agent" in args and "Skill" in args and "WebSearch" in args  # blocked; search off by default
        record = json.loads((directory / "run.json").read_text())
        assert record["tokens"] == 18 and record["effort"] is None
        assert record["mcp_tool_calls"] == (1 if arm == "B" else 0)
        assert {p.name for p in directory.iterdir()} >= {"run.json", "events.jsonl", "ANSWER.md"}
        assert not (directory / "mcp.json").exists()
        if arm == "B":
            server = invocation["config"]["mcpServers"]["pca_agent"]
            assert server["env"]["PCA_MCP_TOOLSET"] == "core"
            assert "mcp__pca_agent" in args
        else:
            assert invocation["config"] is None and "mcp__pca_agent" not in args


def test_agent_arm_without_agent_calls_halts_the_batch(prepared, fake_tools):
    for arm in ("A", "B"):
        task = prepared / "Q01" / arm / "TASK.md"
        task.write_text("NOMCP " + task.read_text())
    with pytest.raises(SystemExit, match="HALT: Q01/B made no pca_agent calls"):
        harness.run(prepared, assessments=fake_tools)
    halt = json.loads((prepared / "HALT_zero_agent_calls.json").read_text())
    assert halt["task"] == "Q01" and halt["arm"] == "B"
    assert not (prepared / "Q02" / "A" / "run.json").exists()  # nothing ran after the halt
    with pytest.raises(SystemExit, match="HALT file present"):
        harness.run(prepared, task="Q02", assessments=fake_tools)
    (prepared / "HALT_zero_agent_calls.json").unlink()  # removing the halt does not unlock resume
    with pytest.raises(SystemExit, match="finished Q01/B has no pca_agent calls"):
        harness.run(prepared, assessments=fake_tools, resume=True)
    assert (prepared / "HALT_zero_agent_calls.json").exists()
    (prepared / "HALT_zero_agent_calls.json").unlink()  # director diagnosis: host ignored a reachable agent
    harness.main(["run", "--out", str(prepared), "--resume", "--accept-zero-call", "Q01",
                  "--upstream-assessments", str(fake_tools)])
    assert json.loads((prepared / "Q01/B/run.json").read_text())["zero_call_accepted"] is True
    assert json.loads((prepared / "Q02/B/run.json").read_text())["mcp_tool_calls"] == 1
    harness.main(["run", "--out", str(prepared), "--resume", "--upstream-assessments", str(fake_tools)])  # kept
    with pytest.raises(ValueError, match="did call the agent"):
        harness.run(prepared, assessments=fake_tools, resume=True, accept_zero_call=("Q02",))


def test_halt_from_another_chain_stops_before_the_next_task(prepared, fake_tools, tmp_path, monkeypatch):
    other = tmp_path / "other_chain"; other.mkdir()
    monkeypatch.setenv("PCA_HALT_GLOB", str(tmp_path / "*" / "HALT_zero_agent_calls.json"))
    (other / "HALT_zero_agent_calls.json").write_text("{}")
    with pytest.raises(SystemExit, match="HALT present"):
        harness.run(prepared, assessments=fake_tools)
    assert not (prepared / "Q01" / "A" / "run.json").exists()


@pytest.mark.parametrize("status,ok", [
    ({"loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty"}, True),
    ({"loggedIn": True, "authMethod": "console", "apiProvider": "firstParty"}, False),
    ({"loggedIn": False}, False)])
def test_claude_host_requires_subscription_login(monkeypatch, status, ok):
    monkeypatch.setattr(harness.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 0, stdout=json.dumps(status), stderr=""))
    if ok:
        harness.check_claude_subscription({})
    else:
        with pytest.raises(ValueError, match="subscription login"):
            harness.check_claude_subscription({})


def test_only_pca_agent_server_calls_count(tmp_path):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps({"type": "item.completed", "item": {
        "id": "x", "type": "mcp_tool_call", "server": "other"}}) + "\n")
    assert harness.event_summary(events)["mcp_tool_calls"] == 0


def test_site_network_passes_only_proxy_and_local_model_port(monkeypatch, tmp_path):
    monkeypatch.setenv("https_proxy", "http://proxy:3128")
    monkeypatch.setenv("CODEX_OSS_PORT", "11500")
    monkeypatch.setenv("OPENAI_API_KEY", "sentinel")
    assert "https_proxy" not in harness.clean_environment(tmp_path)
    env = harness.clean_environment(tmp_path, site_network=True)
    assert env["https_proxy"] == "http://proxy:3128" and env["CODEX_OSS_PORT"] == "11500"
    assert "OPENAI_API_KEY" not in env


def test_run_refuses_inputs_replaced_by_symlink_or_with_added_directory_link(tmp_path, monkeypatch):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": "T1", "question": "q1"}]))
    inputs = tmp_path / "inputs"
    (inputs / "T1").mkdir(parents=True)
    (inputs / "T1" / "table.tsv").write_text("same bytes")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "table.tsv").write_text("same bytes")
    out = tmp_path / "out"
    harness.prepare(tasks, out, "benchmark", inputs)
    monkeypatch.setattr(harness, "preflight", lambda host="codex": "4.4.0")
    target = out / "T1" / "A" / "inputs" / "table.tsv"
    target.unlink()
    target.symlink_to(outside / "table.tsv")  # identical bytes through a link
    with pytest.raises(ValueError, match="symlink"):
        harness.run(out, "T1", "A", assessments=tasks)
    (out / "T1" / "B" / "inputs" / "extra").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        harness.run(out, "T1", "B", assessments=tasks)


def test_web_search_is_off_by_default_and_identical_for_both_arms_when_enabled(tmp_path):
    for model in ("gpt-6-astra", "MiniMax-M3", "qwen3.6:35b"):
        assert 'web_search="disabled"' in harness.command(tmp_path, "A", model=model)
        a = harness.command(tmp_path, "A", model=model, web_search=True)
        b = harness.command(tmp_path, "B", assessments=tmp_path, model=model, web_search=True)
        assert 'web_search="live"' in a and 'web_search="live"' in b
        assert 'web_search="disabled"' not in a + b


def test_refreshed_login_is_written_back_and_others_ignored(tmp_path):
    master = tmp_path / "auth.json"
    issued = json.dumps({"auth_mode": "chatgpt", "tokens": {"refresh_token": "old"}})
    master.write_text(issued)
    copy = tmp_path / "run" / "auth.json"
    copy.parent.mkdir()
    copy.write_text(issued)
    assert harness.sync_codex_auth_back(copy, issued, master) is False  # unchanged
    copy.write_text(json.dumps({"auth_mode": "chatgpt", "tokens": {"refresh_token": "new"}}))
    assert harness.sync_codex_auth_back(copy, issued, master) is True
    assert json.loads(master.read_text())["tokens"]["refresh_token"] == "new"
    assert oct(master.stat().st_mode & 0o777) == "0o600"
    copy.write_text(json.dumps({"auth_mode": "apikey", "OPENAI_API_KEY": "x"}))
    assert harness.sync_codex_auth_back(copy, issued, master) is False  # never an API key
    copy.write_text("not json")
    assert harness.sync_codex_auth_back(copy, issued, master) is False
    assert harness.load_codex_auth(master) == master.read_text()


def test_host_path_drops_repository_directories():
    repo_bin = str(harness.REPO / ".venv" / "bin")
    assert harness.host_path(os.pathsep.join([repo_bin, "/usr/bin"])) == "/usr/bin"


def test_benchmark_web_search_task_text(tmp_path):
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": "E1", "question": "Q?"}]))
    out = tmp_path / "out"
    harness.main(["prepare", "--tasks", str(tasks), "--out", str(out), "--profile", "benchmark", "--web-search"])
    text = (out / "E1/A/TASK.md").read_text()
    assert "Web search is available." in text and "Web search is disabled" not in text
    assert json.loads((out / "manifest.json").read_text())["web_search"] is True
    with pytest.raises(ValueError, match="differs"):
        harness.run(out, task="E1", arm="A", web_search=False)
    with pytest.raises(ValueError, match="benchmark profile"):
        harness.prepare(tasks, tmp_path / "out2", "analysis", web_search=True)
