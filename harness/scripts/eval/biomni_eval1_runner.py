"""Run Biomni A1 on benchmark items with a local Ollama model (D-268) or MiniMax (D-280 arm C).

Run with Biomni's own environment, outside this repository, for example:
  external/biomni_compare/.venv/bin/python scripts/eval/biomni_eval1_runner.py \
      --tasks tasks.json --out OUT --model qwen3.6:35b --data external/biomni_compare/data

Each item runs in a fresh worker process, in its own empty directory (Biomni loads `.env`
from the working directory at import), with an allow-listed environment and the same
wall-clock cap and process-group kill as the Codex arms. The prompt carries the same
benchmark instructions and boundary as arms A/B. The answer is the text inside
<solution>...</solution>. Biomni's bundled benchmark files must be moved out of --data first.

MiniMax models go through a local proxy that adds the researcher's key to each request, so the key never
enters Biomni's process, whose generated code runs in-process; the worker sees only a placeholder key. The worker
runs under sandbox-exec: credential files are unreadable, and writes are limited to its item directory (which
holds its HOME), the Biomni data directory and system temporary directories, like the write sandbox of arms A/B.
"""

import argparse
import http.server
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

MINIMAX_MODELS = {"MiniMax-M3", "MiniMax-M3.1-Flash", "MiniMax-M2.7", "MiniMax-M2.5"}
MINIMAX_UPSTREAM = "https://api.minimaxi.com/v1"
MINIMAX_KEY_FILE = Path.home() / ".config" / "minimax" / ".env"
PROXY_PLACEHOLDER_KEY = "local-proxy"

ALLOWED_ENV = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR"}
# Site proxy and per-job Ollama address (Minerva GPU nodes); never API keys.
SITE_NETWORK_KEYS = {"http_proxy", "https_proxy", "no_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                     "NO_PROXY", "ALL_PROXY", "OLLAMA_HOST"}
SENTINEL_KEYS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY",
                 "AZURE_OPENAI_API_KEY", "AWS_ACCESS_KEY_ID")
# Kept identical to scripts/eval/same_llm_compare.py BENCHMARK_INSTRUCTIONS / _BOUNDARY.
BENCHMARK_INSTRUCTIONS = (
    "Answer the question above in exactly the requested output format. Write only that "
    "final answer to ANSWER.md; keep any code or data you used in this directory."
)
BENCHMARK_BOUNDARY = (
    "Web search is disabled. Network access is allowed for public biomedical database APIs. "
    "Do not read the project repository, other tasks or arms, prior answers, benchmark "
    "files or answer keys."
)


def prompt(question):
    return question.strip() + "\n\n" + BENCHMARK_INSTRUCTIONS + "\n\n" + BENCHMARK_BOUNDARY + "\n"


def clean_env(site_network=False):
    allowed = ALLOWED_ENV | (SITE_NETWORK_KEYS if site_network else set())
    env = {k: v for k, v in os.environ.items() if k in allowed}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


CREDENTIAL_PATHS = (".config/minimax", ".codex", ".claude", ".ssh", ".aws", ".gnupg", ".config/gh", ".netrc",
                    ".docker", ".kube")
RETRY_HEADERS = ("content-type", "retry-after", "retry-after-ms", "x-should-retry", "x-request-id")


def sandbox_profile(item_dir, data_dir, home=Path.home()):
    """Reads allowed except credentials; writes only to the item directory, data directory and temp dirs."""
    quote = lambda path: json.dumps(str(Path(path).resolve()))  # noqa: E731
    denied = " ".join(f"(subpath {quote(home / c)})" for c in CREDENTIAL_PATHS)
    return ("(version 1)(allow default)"
            f"(deny file-read* {denied})"
            "(deny file-write*)"
            f"(allow file-write* (subpath {quote(item_dir)}) (subpath {quote(data_dir)})"
            ' (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))')


def minimax_key(path=MINIMAX_KEY_FILE):
    for line in path.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "MINIMAX_API_KEY" and value.strip():
            return value.strip().strip("'\"")
    raise ValueError("MINIMAX_API_KEY missing from the MiniMax key file")


def start_key_proxy(key, upstream=MINIMAX_UPSTREAM):
    """Forward /v1/* POSTs from 127.0.0.1 to the provider with the key added; returns (server, base_url)."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            request = urllib.request.Request(upstream + self.path.removeprefix("/v1"), data=body, method="POST",
                                             headers={"Content-Type": "application/json",
                                                      "Authorization": f"Bearer {key}"})
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    status, data, headers = response.status, response.read(), response.headers
            except urllib.error.HTTPError as error:
                status, data, headers = error.code, error.read(), error.headers
            except OSError as error:
                status, data, headers = 502, json.dumps({"error": type(error).__name__}).encode(), {}
            data = data.replace(key.encode(), b"[REDACTED]")
            self.send_response(status)
            kept = {k.lower(): v for k, v in (headers.items() if headers else [])}
            for name in RETRY_HEADERS:  # retry hints drive the client's backoff; nothing else is forwarded
                if name in kept and key not in kept[name]:
                    self.send_header(name, kept[name])
            if "content-type" not in kept:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def worker(args):
    """Runs inside the item directory with a clean environment."""
    leaked = [k for k in SENTINEL_KEYS if os.environ.get(k)]
    if leaked or Path(".env").exists():
        raise SystemExit(f"credential isolation failed: {leaked or '.env present'}")
    from biomni.config import default_config
    source = "Custom" if args.base_url else "Ollama"
    default_config.llm, default_config.source = args.model, source
    default_config.path, default_config.timeout_seconds = str(args.data), args.timeout_seconds
    if args.base_url:
        default_config.base_url, default_config.api_key = args.base_url, PROXY_PLACEHOLDER_KEY
    from biomni.agent import A1

    question = Path("QUESTION.txt").read_text()
    extra = {"base_url": args.base_url, "api_key": PROXY_PLACEHOLDER_KEY} if args.base_url else {}
    agent = A1(path=str(args.data), llm=args.model, source=source, **extra)
    log, final = agent.go(question)
    leaked = [k for k in SENTINEL_KEYS if os.environ.get(k)]
    match = re.findall(r"<solution>(.*?)</solution>", str(final), re.S)
    Path("ANSWER.md").write_text((match[-1].strip() if match else str(final).strip()) + "\n")
    Path("log.txt").write_text("\n".join(map(str, log)))
    Path("worker.json").write_text(json.dumps({"credential_keys_after_run": leaked}) + "\n")


def worker_command(args):
    return [sys.executable, "-I", str(Path(__file__).resolve()), "--worker", "--model", args.model,
            "--data", str(args.data), "--timeout-seconds", str(args.timeout_seconds)] + (
        ["--base-url", args.base_url] if args.base_url else [])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--timeout-seconds", type=int, default=600)  # Biomni code-cell timeout
    parser.add_argument("--max-minutes", type=float, default=30)  # same cap as the Codex arms (TMIN 30)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--base-url", help=argparse.SUPPRESS)  # set by the parent for the key proxy
    parser.add_argument("--site-network", action="store_true", help="pass proxy and OLLAMA_HOST (HPC)")
    args = parser.parse_args(argv)
    if args.worker:
        return worker(args)
    if sys.platform != "darwin" or not shutil.which("sandbox-exec"):
        raise SystemExit("the worker sandbox needs macOS sandbox-exec; this runner does not run unsandboxed (HPC unsupported)")
    args.data = args.data.resolve()
    if any((args.data / "biomni_data" / "benchmark").rglob("*.*")):
        raise SystemExit("move Biomni benchmark files out of --data before running")
    if args.model in MINIMAX_MODELS:
        _server, args.base_url = start_key_proxy(minimax_key())
    tasks = json.loads(args.tasks.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        directory = args.out / task["id"] / "C"
        if (directory / "run.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "QUESTION.txt").write_text(prompt(task["question"]))
        (directory / ".home").mkdir(exist_ok=True)
        command = ["sandbox-exec", "-p", sandbox_profile(directory, args.data)] + worker_command(args)
        env = {**clean_env(args.site_network), "HOME": str((directory / ".home").resolve())}
        start, timed_out = time.monotonic(), False
        with (directory / "stdout.log").open("w") as out, (directory / "stderr.log").open("w") as err:
            proc = subprocess.Popen(command, cwd=directory, env=env, stdout=out, stderr=err,
                                    start_new_session=True)
            try:
                code = proc.wait(timeout=args.max_minutes * 60)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                code = 124
        if not (directory / "ANSWER.md").exists():
            (directory / "ANSWER.md").write_text("")
        (directory / "run.json").write_text(json.dumps({
            "task": task["id"], "system": "biomni_A1", "model": args.model, "exit": code,
            "seconds": round(time.monotonic() - start, 3), "timed_out": timed_out,
            "max_minutes": args.max_minutes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
