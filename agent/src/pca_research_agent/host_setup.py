"""`pca-agent setup` registers the MCP server with a host; `pca-agent doctor` checks that an installation can work."""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SERVER_NAME = "pca-agent"
HOSTS = {"claude": "Claude Code", "codex": "Codex"}
R_PACKAGES = ("survival", "jsonlite", "ggplot2")
DEFAULT_RUNS_ROOT = Path.home() / "pca-agent-runs"


def server_command() -> str:
    """The server installed next to this interpreter, so the host never picks up another copy from PATH."""
    beside = Path(sys.executable).parent / "pca-agent-mcp"
    found = str(beside) if beside.is_file() else shutil.which("pca-agent-mcp")
    if not found:
        raise RuntimeError("pca-agent-mcp not found; install the package first")
    return found


def server_environment(runs_root: Path) -> dict[str, str]:
    env = {"PCA_MCP_TOOLSET": "core", "PCA_RUNS_ROOT": str(runs_root)}
    rscript = shutil.which("Rscript")
    if rscript:  # desktop hosts often start servers without the shell PATH
        env["PATH"] = os.pathsep.join(dict.fromkeys(
            [str(Path(rscript).parent), "/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/bin"]))
    if os.environ.get("PCA_UPSTREAM_ASSESSMENTS"):
        env["PCA_UPSTREAM_ASSESSMENTS"] = str(Path(os.environ["PCA_UPSTREAM_ASSESSMENTS"]).expanduser().resolve())
    return env


def registration(host: str, runs_root: Path, command: str | None = None) -> list[str]:
    command = command or server_command()
    env = server_environment(runs_root)
    if host == "claude":
        flags = [part for key, value in env.items() for part in ("-e", f"{key}={value}")]
        return ["claude", "mcp", "add", "--scope", "user", SERVER_NAME, *flags, "--", command]
    if host == "codex":
        flags = [part for key, value in env.items() for part in ("--env", f"{key}={value}")]
        return ["codex", "mcp", "add", SERVER_NAME, *flags, "--", command]
    raise ValueError(f"unknown host {host!r}")


def json_configuration(runs_root: Path, command: str | None = None) -> dict:
    """The `mcpServers` block used by Claude Desktop, Cursor and most other MCP clients."""
    return {"mcpServers": {SERVER_NAME: {"command": command or server_command(), "args": [],
                                         "env": server_environment(runs_root)}}}


def registered(host: str, run=subprocess.run) -> str | None:
    """The host's own description of an existing `pca-agent` entry, or None."""
    done = run([host, "mcp", "get", SERVER_NAME], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    return done.stdout if done.returncode == 0 else None


def back_up_codex_configuration() -> Path | None:
    """`codex mcp add` rewrites config.toml, and some versions drop fields they do not know; keep a copy."""
    config = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "config.toml"
    if not config.is_file():
        return None
    copy = config.with_name("config.toml.before-pca-agent")
    number = 1
    while copy.exists():
        copy = config.with_name(f"config.toml.before-pca-agent-{number}")
        number += 1
    shutil.copy2(config, copy)
    return copy


def setup(host: str, runs_root: Path, dry_run: bool = False, run=subprocess.run) -> int:
    runs_root = runs_root.expanduser().resolve()
    if host == "json":
        print(json.dumps(json_configuration(runs_root), indent=2))
        return 0
    chosen = [h for h in HOSTS if shutil.which(h)] if host == "auto" else [host]
    if not chosen:
        print("Neither `claude` nor `codex` is on PATH. For another MCP client, paste the output of:\n"
              "  pca-agent setup --host json", file=sys.stderr)
        return 1
    failed = added = 0
    for name in chosen:
        args = registration(name, runs_root)
        if dry_run:
            print(" ".join(json.dumps(a) if " " in a else a for a in args))
            continue
        if not shutil.which(name):
            print(f"{HOSTS[name]}: `{name}` is not on PATH", file=sys.stderr)
            failed += 1
            continue
        if registered(name, run) is not None:
            print(f"{HOSTS[name]}: '{SERVER_NAME}' is already registered; its entry, including its reports folder, was left "
                  f"unchanged. To replace it, first save any settings you added, then run: {name} mcp remove {SERVER_NAME}")
            continue
        runs_root.mkdir(parents=True, exist_ok=True)
        saved = back_up_codex_configuration() if name == "codex" else None
        done = run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if saved:
            print(f"{HOSTS[name]}: a copy of the previous configuration is in {saved}")
        if done.returncode == 0:
            added += 1
            print(f"{HOSTS[name]}: registered as '{SERVER_NAME}'. Restart the host, then ask a prostate cancer "
                  "research question.")
        else:
            detail = (done.stderr or done.stdout).strip()
            print(f"{HOSTS[name]}: not registered. {detail}", file=sys.stderr)
            failed += 1
    if added:
        print(f"Analysis reports will be written to {runs_root}")
    return 1 if failed else 0


def _command() -> str:
    try:
        return server_command()
    except RuntimeError:
        return "pca-agent-mcp"


async def _probe(command: str, runs_root: str, quiet) -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "TMPDIR",
                                                       "PCA_UPSTREAM_ASSESSMENTS"}}
    server = StdioServerParameters(command=command, cwd=runs_root, env={
        **env, "PCA_MCP_TOOLSET": "core", "PCA_RUNS_ROOT": runs_root})
    async with stdio_client(server, errlog=quiet) as streams, ClientSession(*streams) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        found = await session.call_tool("pca_find_data", {})
        skills = await session.call_tool("pca_skills", {})
    entries = json.loads(found.content[0].text)["datasets"]
    return {"tools": len(tools), "assessments": len(entries), "datasets": len({e["dataset_id"] for e in entries}),
            "skills": len(json.loads(skills.content[0].text)["matches"])}


def _r_status(run=subprocess.run) -> tuple[bool, str]:
    rscript = shutil.which("Rscript")
    if not rscript:
        return False, "Rscript not found. Install R 4.3 or later: https://cran.r-project.org"
    packages = ",".join(f"'{p}'" for p in R_PACKAGES)
    code = (f"cat(as.character(getRversion()), '\\n'); p <- c({packages}); "
            "cat(p[!vapply(p, requireNamespace, TRUE, quietly=TRUE)])")
    done = run([rscript, "-e", code], capture_output=True, text=True)
    lines = done.stdout.split("\n")
    if done.returncode or not lines[0].strip():
        return False, "Rscript failed to start"
    version, missing = lines[0].strip(), " ".join(lines[1:]).split()
    if tuple(int(x) for x in version.split(".")[:2]) < (4, 3):
        return False, f"R {version} is too old; 4.3 or later is needed"
    if missing:
        return False, f"R {version}; missing packages. In R: install.packages(c({', '.join(repr(m) for m in missing)}))"
    return True, f"R {version} with {', '.join(R_PACKAGES)}"


def doctor() -> int:
    """Print one line per check. R is needed only for analyses run by the agent itself."""
    ok = True
    try:
        with tempfile.TemporaryDirectory() as tmp, open(os.devnull, "w") as quiet:
            found = asyncio.run(asyncio.wait_for(_probe(server_command(), tmp, quiet), 120))
        good = found["tools"] == 9 and found["skills"] > 0 and found["assessments"] > 0
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] server: {found['tools']} tools, {found['skills']} skill cards, "
              f"{found['datasets']} executable datasets ({found['assessments']} use assessments)")
    except Exception as error:  # noqa: BLE001 - a diagnostic must report, not crash
        ok = False
        print(f"[FAIL] server did not answer: {type(error).__name__}: {error}")
    r_ok, message = _r_status()
    ok &= r_ok
    print(f"[{'ok' if r_ok else 'FAIL'}] analysis engine: {message}")
    connected = []
    for name, label in HOSTS.items():
        if not shutil.which(name):
            print(f"[--] {label}: not installed")
            continue
        entry = registered(name)
        if entry is None:
            print(f"[--] {label}: not registered; run: pca-agent setup --host {name}")
        elif "enabled: false" in entry.lower() or "failed to connect" in entry.lower():
            ok = False
            print(f"[FAIL] {label}: registered but disabled or not connecting; see: {name} mcp get {SERVER_NAME}")
        elif not re.search(r"(?im)^\s*command:\s*" + re.escape(_command()) + r"\s*$", entry):
            ok = False
            print(f"[FAIL] {label}: registered with another command than this installation; see: {name} mcp get {SERVER_NAME}")
        else:
            connected.append(label)
            print(f"[ok] {label}: registered with this installation")
    if not ok:
        print("Fix the FAIL lines, then run `pca-agent doctor` again.")
    elif connected:
        print(f"Ready in {' and '.join(connected)}.")
    else:
        print("The server works, but neither Claude Code nor Codex uses it yet. Run `pca-agent setup`, or `pca-agent setup "
              "--host json` for another MCP client.")
    return 0 if ok else 1
