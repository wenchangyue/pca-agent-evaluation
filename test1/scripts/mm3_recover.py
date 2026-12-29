#!/usr/bin/env python3
"""MiniMax recovery after the 2026-11-03 service overload (S-27 pre-registration: an infrastructure stop is archived
and rerun once; a second infrastructure stop is scored as delivered).

1. Wait until a minimal MiniMax request succeeds (probe every 30 min, at most 24 probes).
2. Archive every MiniMax A/B run that stopped for infrastructure (service error before or during the run, or killed by
   the director's pause) and has not been rerun yet; reset it from pristine/ and rerun it. Unstarted runs just run.
3. Repeat step 2 until nothing eligible is left, then run the Biomni C arm.
A zero-call halt caused by a service error is handled by the same rule; any other halt stops this script for the
director's diagnosis. The key is read from the key file and never printed.
"""
import json, shutil, subprocess, sys, time, urllib.request
from datetime import datetime
from pathlib import Path

E = Path.home() / "pca_agent_eval/pcab10"; REPO = Path("/Users/wenchang/prostate cancer agent")
OUT = E / "fin_mm3"; ARCHIVE = OUT / "infra_first_attempt"; LOG = E / "mm3_recover.log"
HALT = OUT / "HALT_zero_agent_calls.json"


def log(msg):
    with LOG.open("a") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')} {msg}\n")


def key():
    for line in (Path.home() / ".config/minimax/.env").read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "MINIMAX_API_KEY":
            return value.strip().strip('"')
    raise SystemExit("no key")


def probe():
    body = json.dumps({"model": "MiniMax-M3", "input": "Reply with OK.", "max_output_tokens": 16}).encode()
    req = urllib.request.Request("https://api.minimaxi.com/v1/responses", body,
                                 {"Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status == 200
    except Exception as e:
        log(f"probe failed: {type(e).__name__} {getattr(e, 'code', '')}")
        return False


def service_error(arm_dir):
    ev = arm_dir / "events.jsonl"
    text = ev.read_text(errors="replace") if ev.exists() else ""
    return '"turn.failed"' in text and ("high demand" in text or "Reconnecting" in text)


def status(arm_dir):
    rj = arm_dir / "run.json"
    if not rj.exists():
        return "unstarted"
    r = json.loads(rj.read_text())
    if r.get("seconds") is None:
        return "interrupted"
    if r.get("exit") not in (0, 124) and service_error(arm_dir):
        return "service_error"
    return "delivered"


def handle_halt():
    if not HALT.exists():
        return True
    h = json.loads(HALT.read_text()); arm_dir = Path(h["run_dir"])
    if not service_error(arm_dir):
        log(f"genuine zero-call halt on {h['task']}/B: stopping for director diagnosis")
        return False
    h["diagnosis"] = {"by": "mm3_recover.py (director rule)", "at": datetime.now().isoformat(timespec="seconds"),
                      "verdict": "agent not reached: MiniMax service error (turn.failed)", "action": "rerun-once rule"}
    (OUT / "halts").mkdir(exist_ok=True)
    (OUT / "halts" / f"HALT_{h['task']}_B_{int(time.time())}.json").write_text(json.dumps(h, indent=1))
    HALT.unlink()
    return True


def run_arm(arm):
    with (E / f"mm3_recover_{arm}.log").open("a") as f:
        return subprocess.Popen(
            ["python3", "scripts/eval/same_llm_compare.py", "run", "--out", str(OUT), "--model", "MiniMax-M3",
             "--arm", arm, "--timeout-min", "60", "--web-search", "--resume", "--upstream-assessments",
             str(REPO / "config/upstream_use_assessments.json")], cwd=REPO, stdout=f, stderr=subprocess.STDOUT)


def one_pass():
    """Archive and reset eligible runs; return True if anything was (re)run."""
    todo = []
    for t in sorted(OUT.glob("P10-*")):
        for arm in "AB":
            d = t / arm; s = status(d); first = ARCHIVE / f"{t.name}_{arm}"
            if s == "unstarted":
                todo.append(arm)
            elif s in ("interrupted", "service_error"):
                if first.exists():
                    log(f"{t.name}/{arm}: second infrastructure stop, scored as delivered")
                    continue
                ARCHIVE.mkdir(exist_ok=True); d.rename(first)
                shutil.copytree(E / "pristine" / t.name / arm, d)
                log(f"{t.name}/{arm}: {s}; first attempt archived, reset for one rerun")
                todo.append(arm)
    if not todo:
        return False
    procs = [run_arm(a) for a in sorted(set(todo))]
    while any(p.poll() is None for p in procs):
        time.sleep(30)
        if not handle_halt():
            return None
    # an arm that stopped on a service-error halt leaves later tasks unstarted: clear and continue
    if not handle_halt():
        return None
    return True


def main():
    log("start")
    for i in range(24):
        if probe():
            log("probe ok"); break
        time.sleep(1800)
    else:
        log("service still unavailable after 24 probes; stopping"); return
    while True:
        r = one_pass()
        if r is None:
            return
        if r is False:
            break
    log("A/B done; starting Biomni C")
    rc = subprocess.call([str(REPO / "external/biomni_compare/.venv/bin/python"), str(REPO / "scripts/eval/biomni_eval1_runner.py"),
                          "--tasks", str(E / "cal/s27_tasks.json"), "--out", str(E / "finC_mm3"), "--model", "MiniMax-M3",
                          "--data", str(REPO / "external/biomni_compare/data"), "--max-minutes", "60"], cwd=REPO,
                         stdout=(E / "finC_mm3.log").open("a"), stderr=subprocess.STDOUT)
    (E / "finC_mm3.done").write_text(f"exit={rc}\n"); log(f"Biomni C exit {rc}; done")
    (E / "mm3_recover.done").write_text("done\n")


if __name__ == "__main__":
    main()
