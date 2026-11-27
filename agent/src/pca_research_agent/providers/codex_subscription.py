"""Subscription-only Codex transport. Never imports or calls the OpenAI API SDK.

The host's requested model is not a server-returned model attestation. Native
receipts must retain that distinction. A transport result is not claim admission.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import selectors
import signal
import subprocess
import tempfile
import time
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from pca_research_agent.providers.openai_responses import _openai_schema_subset
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import require_format_support

TRANSPORT = "CODEX_CHATGPT_SUBSCRIPTION_V1"
SEMANTICS = "SUBSCRIPTION_USAGE_SOFT_STOP"
MAX_BYTES = 4_000_000
SCHEMA_PROJECTION = "SUBSCRIPTION_SCHEMA_SUBSET_V2"


def subscription_wire_schema(schema, *, version=SCHEMA_PROJECTION):
    """Transport-only superset; full local validation retains exclusivity."""
    if version not in {"SUBSCRIPTION_SCHEMA_SUBSET_V1", SCHEMA_PROJECTION}:
        raise ValueError("Unknown subscription schema projection")
    def unions(value):
        if isinstance(value, list):
            return [unions(item) for item in value]
        if not isinstance(value, dict):
            return value
        if "oneOf" in value and "anyOf" in value:
            raise ValueError("Mixed schema unions need an explicit transport contract")
        result = {}
        for key, item in value.items():
            target = "anyOf" if key == "oneOf" else key
            if key in {"properties", "$defs"}:
                result[target] = {name: unions(child) for name, child in item.items()}
            elif key in {"const", "enum"}:
                result[target] = item
            else:
                result[target] = unions(item)
        if version == SCHEMA_PROJECTION and "const" in result and "type" not in result:
            literal = result["const"]
            types = {str: "string", bool: "boolean", int: "integer", float: "number",
                     type(None): "null", list: "array", dict: "object"}
            result["type"] = types[type(literal)]
        return result
    return unions(_openai_schema_subset(schema))

# Exact informational messages observed in codex-cli 0.153.4. Do not accept
# arbitrary error items, backend errors, or tool events under this exception.
_STARTUP_MESSAGES = (
    ("CODE_MODE_DISABLED", re.compile(re.escape(
        "Code Mode is unavailable because code-mode host is disabled. "
        "Code mode will fail closed; enable `features.code_mode_host` and install `codex-code-mode-host`."))),
    ("SKILLS_EXCLUDED", re.compile(
        r"Exceeded skills context budget\. All skill descriptions were removed and "
        r"[0-9]{1,6} additional skills were not included in the model-visible skills list\.")),
)


class SubscriptionTransportError(RuntimeError):
    """Sanitized message, with raw stdout for private native diagnostics only."""
    def __init__(self, raw, *, exit_code=None, reason, stderr=b""):
        super().__init__("Subscription transport unresolved; inspect private task diagnostics")
        self.diagnostic = {"reason": reason, "exit_code": exit_code,
                           "stdout_hex": raw.hex(), "stdout_sha256": hashlib.sha256(raw).hexdigest(),
                           "stderr_hex": stderr.hex(), "stderr_sha256": hashlib.sha256(stderr).hexdigest()}


def schema_rejection_observation(diagnostic):
    """Recognize a definite request rejection, never infer usage or permission."""
    if diagnostic.get("reason") != "NONZERO_EXIT" or diagnostic.get("exit_code") != 1:
        return None
    try:
        raw = bytes.fromhex(diagnostic["stdout_hex"])
        if hashlib.sha256(raw).hexdigest() != diagnostic["stdout_sha256"]:
            return None
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if not events or events[-1].get("type") != "turn.failed":
            return None
        for event in events:
            if event.get("type") == "turn.completed":
                return None
            if (event.get("type", "").startswith("item.")
                    and event.get("item", {}).get("type") != "error"):
                return None  # Generated content/tool work is not a preflight failure.
        failure = json.loads(events[-1]["error"]["message"])
        detail = failure["error"]
        if (failure.get("status") != 400 or detail.get("type") != "invalid_request_error"
                or detail.get("code") != "invalid_json_schema"
                or detail.get("param") != "text.format.schema"):
            return None
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return {"failure_kind": "PROVIDER_SCHEMA_REJECTED", "provider_status": 400,
            "generation_observed": False, "usage_known": False,
            "automatic_retry": False, "accounting_status": "UNRESOLVED_NOT_SETTLED"}


def subscription_failure_result(task_id, error):
    """Public blocked projection; private diagnostics are not successful receipts."""
    schema_rejected = schema_rejection_observation(error.diagnostic)
    rejected = error.diagnostic.get("reason") == "ValidationError"
    return {
        "status": "BLOCKED_BY_MODEL_OUTPUT" if rejected else "BLOCKED_BY_SUBSCRIPTION_TRANSPORT",
        "task_id": task_id,
        "failure_kind": ("PROVIDER_SCHEMA_REJECTED" if schema_rejected else
                         "OUTPUT_CONTRACT_REJECTED" if rejected else "TRANSPORT_OUTCOME_UNRESOLVED"),
        "next_action": "INSPECT_SAVED_DIAGNOSTIC_NO_AUTOMATIC_RETRY",
        "accounting_status": "UNRESOLVED_NOT_SETTLED",
        "automatic_retry": False,
        "research_execution_authorized": False,
        "report_authorized": False,
        "research_task_completed": False,
    }


def validate_subscription_wire_schema(schema):
    """Local check for a known provider restriction; not a full provider emulator."""
    def inspect(node, path):
        if not isinstance(node, dict):
            return
        if "const" in node and "type" not in node:
            raise ValueError("Subscription literal schema needs explicit type at " + path)
        for key in ("properties", "$defs"):
            for name, child in node.get(key, {}).items():
                inspect(child, path + "/" + key + "/" + name)
        if "items" in node:
            inspect(node["items"], path + "/items")
        for index, child in enumerate(node.get("anyOf", [])):
            inspect(child, path + "/anyOf/" + str(index))
    inspect(schema, "#")


DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "multi_agent", "multi_agent_v2", "apps",
    "plugins", "hooks", "memories", "shell_snapshot", "browser_use",
    "browser_use_external", "computer_use", "code_mode", "code_mode_host",
)


@dataclass(frozen=True)
class SubscriptionConfig:
    executable: str
    model: str = "gpt-5.6-sol"
    reasoning_effort: str = "medium"
    timeout_seconds: int = 180
    max_output_tokens: int = 8192  # Post-call ceiling, NOT a CLI generation cap.
    max_retries: int = 0
    max_task_calls: int = 24
    max_task_seconds: int = 3600
    resume_started_at_utc: str | None = None  # Explicit supervised recovery window only.

    def __post_init__(self):
        if (not Path(self.executable).is_absolute() or not self.model
                or self.reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}
                or type(self.timeout_seconds) is not int or not 1 <= self.timeout_seconds <= 600
                or type(self.max_output_tokens) is not int or not 256 <= self.max_output_tokens <= 128000
                or self.max_retries != 0):
            raise ValueError("Invalid subscription configuration")
        if (type(self.max_task_calls) is not int or not 1 <= self.max_task_calls <= 24
                or type(self.max_task_seconds) is not int or not 1 <= self.max_task_seconds <= 3600):
            raise ValueError("Invalid subscription task limits")
        if self.resume_started_at_utc is not None:
            stamp = datetime.fromisoformat(self.resume_started_at_utc)
            if stamp.tzinfo is None or stamp > datetime.now(UTC):
                raise ValueError("Invalid subscription recovery window")


def subscription_environment(environ=None):
    """Allowlist ambient variables; never pass API keys or custom endpoints."""
    source = os.environ if environ is None else environ
    keys = ("HOME", "PATH", "LANG", "LC_ALL", "TMPDIR", "USER", "LOGNAME")
    return {key: source[key] for key in keys if key in source}


def subscription_readiness(config, *, runner=subprocess.run):
    """Read-only auth mode check; does not consume a model turn or read tokens."""
    result = runner(
        [config.executable, "login", "status"], env=subscription_environment(),
        capture_output=True, text=True, timeout=15, check=False,
    )
    if result.returncode != 0 or (result.stdout + result.stderr).strip() != "Logged in using ChatGPT":
        raise ValueError("ChatGPT subscription login required; API fallback is forbidden")
    return {"auth_method": "chatgpt", "account_access_verified": False,
            "model_availability_verified": False, "live_execution_started": False}


def invocation(config, directory, schema_path):
    args = [config.executable, "exec", "--ignore-user-config", "--ephemeral",
            "--skip-git-repo-check", "--sandbox", "read-only", "--json",
            "--color", "never", "-C", str(directory), "--model", config.model,
            "--output-schema", str(schema_path)]
    settings = {
        "forced_login_method": "chatgpt", "model_provider": "openai",
        "model_reasoning_effort": config.reasoning_effort,
        "approval_policy": "never", "web_search": "disabled",
        "project_doc_max_bytes": 0,
        "skills.max_context_tokens": 1,
        "suppress_unstable_features_warning": True,
    }
    for key, value in settings.items():
        args += ["-c", f"{key}={json.dumps(value)}"]
    for feature in DISABLED_FEATURES:
        args += ["--disable", feature]
    args += ["--enable", "skip_host_skill_discovery"]
    for parent in (Path(directory), *Path(directory).parents):
        path = parent / ".codex" / "config.toml"
        if path == Path.home() / ".codex" / "config.toml" or not path.exists():
            continue  # user config is ignored by the explicit CLI flag
        data = tomllib.loads(path.read_text())
        if set(data) - {"mcp_servers"}:
            raise ValueError("Unreviewed project Codex configuration in subscription path")
        for name in data.get("mcp_servers", {}):
            args += ["-c", f"mcp_servers.{json.dumps(name)}.enabled=false"]
            # Ignored/untrusted config may omit the transport. A disabled entry
            # still needs a valid transport to pass the CLI's config parser.
            args += ["-c", f'mcp_servers.{json.dumps(name)}.command="/usr/bin/false"',
                     "-c", f"mcp_servers.{json.dumps(name)}.args=[]",
                     "-c", f"mcp_servers.{json.dumps(name)}.required=false"]
    return args + ["-"]


def parse_events(raw, *, exit_code):
    if type(exit_code) is not int or exit_code != 0 or not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("CLI failed or receipt limit exceeded")
    phase, thread_id, output, usage = "initial", None, None, None
    diagnostics = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        if not isinstance(event, dict):
            raise TypeError("Malformed CLI event")
        kind = event.get("type")
        if kind == "thread.started" and phase == "initial":
            thread_id = event.get("thread_id")
            if not isinstance(thread_id, str) or not thread_id.strip():
                raise ValueError("Missing thread identity")
            phase = "thread"
        elif kind == "turn.started" and phase == "thread":
            phase = "turn"
        elif (kind == "item.completed" and phase in {"thread", "turn"}
              and output is None and isinstance(event.get("item"), dict)
              and event["item"].get("type") == "error"):
            item = event["item"]
            code = next((name for name, pattern in _STARTUP_MESSAGES
                         if isinstance(item.get("message"), str)
                         and pattern.fullmatch(item["message"])), None)
            if (set(event) != {"type", "item"} or set(item) != {"id", "type", "message"}
                    or not isinstance(item["id"], str)
                    or re.fullmatch(r"item_[0-9]{1,10}", item["id"]) is None
                    or code is None or any(row["code"] == code for row in diagnostics)):
                raise ValueError("Unrecognized or repeated CLI diagnostic")
            diagnostics.append({"code": code, "item_id": item["id"], "message": item["message"]})
        elif kind in {"item.started", "item.updated", "item.completed"} and phase == "turn":
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") not in {"reasoning", "agent_message"}:
                raise ValueError("Unexpected tool activity")
            if kind == "item.completed" and item["type"] == "agent_message":
                if output is not None or not isinstance(item.get("text"), str) or not item["text"].strip():
                    raise ValueError("Missing or ambiguous final output")
                output = item["text"]
        elif kind == "turn.completed" and phase == "turn" and output is not None:
            usage = event.get("usage")
            if not isinstance(usage, dict):
                raise TypeError("Usage unavailable")
            if set(usage) - {"input_tokens", "cached_input_tokens", "output_tokens",
                             "reasoning_output_tokens", "cache_write_input_tokens"}:
                raise ValueError("Unknown usage counter")
            if "cache_write_input_tokens" in usage and (
                type(usage["cache_write_input_tokens"]) is not int
                or usage["cache_write_input_tokens"] < 0
            ):
                raise ValueError("Invalid cache-write token usage")
            for name in ("input_tokens", "cached_input_tokens", "output_tokens"):
                if type(usage.get(name)) is not int or usage[name] < 0:
                    raise ValueError("Invalid usage")
            if usage["cached_input_tokens"] > usage["input_tokens"]:
                raise ValueError("Invalid cached input usage")
            if "reasoning_output_tokens" in usage and (
                type(usage["reasoning_output_tokens"]) is not int
                or not 0 <= usage["reasoning_output_tokens"] <= usage["output_tokens"]
            ):
                raise ValueError("Invalid reasoning token usage")
            phase = "done"
        else:
            raise ValueError("Failed, repeated or out-of-order CLI event")
    if phase != "done":
        raise ValueError("Unresolved CLI outcome")
    result = {"thread_id": thread_id, "usage": usage, "output_text": output,
            "raw_sha256": hashlib.sha256(raw).hexdigest(), "reported_cost_usd": None,
            "model_returned": None, "model_identity_assurance": "HOST_CONFIGURED_ONLY"}
    if diagnostics:
        result["startup_diagnostics"] = diagnostics
    return result


def _run_bounded(args, prompt, timeout):
    """Bound both output streams; kill/reap process group on uncertainty."""
    started = time.monotonic()
    streams = {"stdout": bytearray(), "stderr": bytearray()}
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=subscription_environment(),
                          start_new_session=True) as process:
        try:
            # Prompt stays off argv. Bound input before starting this function.
            with selectors.DefaultSelector() as selector:
                os.set_blocking(process.stdin.fileno(), False)
                selector.register(process.stdin, selectors.EVENT_WRITE, "stdin")
                selector.register(process.stdout, selectors.EVENT_READ, "stdout")
                selector.register(process.stderr, selectors.EVENT_READ, "stderr")
                written = 0
                while selector.get_map():
                    if time.monotonic() - started >= timeout:
                        raise TimeoutError("Subscription call timed out; do not retry blindly")
                    for key, _ in selector.select(timeout=0.1):
                        if key.data == "stdin":
                            written += os.write(process.stdin.fileno(), prompt[written:written+65536])
                            if written == len(prompt):
                                selector.unregister(process.stdin)
                                process.stdin.close()
                            continue
                        chunk = os.read(key.fileobj.fileno(), 65536)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        streams[key.data].extend(chunk)
                        if sum(len(value) for value in streams.values()) > MAX_BYTES:
                            raise ValueError("Subscription output limit exceeded")
            code = process.wait(timeout=max(0.1, timeout - (time.monotonic() - started)))
            if code != 0:
                raise SubscriptionTransportError(bytes(streams["stdout"]), exit_code=code,
                    reason="NONZERO_EXIT", stderr=bytes(streams["stderr"]))
            return bytes(streams["stdout"]), code
        except (TimeoutError, ValueError, OSError, subprocess.TimeoutExpired) as error:
            raise SubscriptionTransportError(bytes(streams["stdout"]), reason=type(error).__name__,
                stderr=bytes(streams["stderr"])) from None
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


class CodexSubscriptionTransport:
    def __init__(self, config, *, workspace, runner=_run_bounded):
        self.config, self.workspace, self.runner = config, Path(workspace), runner

    def execute(self, request):
        """Caller must persist the native reservation BEFORE calling this method."""
        if request.get("transport") != TRANSPORT:
            raise ValueError("Not a subscription request")
        body = request["request_body"]
        if body["model"] != self.config.model or body["reasoning"] != {"effort": self.config.reasoning_effort}:
            raise ValueError("Subscription request/config mismatch")
        schema = body["output_schema"]
        require_format_support()
        Draft202012Validator.check_schema(schema)
        wire_schema = subscription_wire_schema(schema)
        validate_subscription_wire_schema(wire_schema)
        prompt = (body["instructions"] + "\n" + json.dumps(request["input_payload"],
                  ensure_ascii=False, sort_keys=True)).encode()
        if len(prompt) > 1_000_000:
            raise ValueError("Subscription prompt limit exceeded")
        subscription_readiness(self.config)
        remaining = min(self.config.timeout_seconds,
                        (datetime.fromisoformat(request["stop_at_utc"]) - datetime.now(UTC)).total_seconds())
        if remaining <= 0:
            raise ValueError("Subscription task deadline exceeded")
        with tempfile.TemporaryDirectory(prefix="codex-call-", dir=self.workspace) as directory:
            schema_path = Path(directory) / "output.schema.json"
            # Wire syntax is narrower than the authoritative local contract.
            # Never mutate that contract or use this projection to admit output.
            write_private(schema_path, json.dumps(wire_schema).encode())
            raw, code = self.runner(invocation(self.config, directory, schema_path), prompt,
                                    remaining)
        try:
            parsed = parse_events(raw, exit_code=code)
            candidate = json.loads(parsed["output_text"])
            Draft202012Validator(
                schema, format_checker=Draft202012Validator.FORMAT_CHECKER,
            ).validate(candidate)
        except (ValueError, TypeError, ValidationError) as error:
            raise SubscriptionTransportError(raw, exit_code=code, reason=type(error).__name__) from None
        return {"raw_jsonl": raw.decode(), "exit_code": code, "observation": parsed,
                "parsed_output": candidate, "wire_schema": wire_schema,
                "wire_schema_projection": SCHEMA_PROJECTION}
