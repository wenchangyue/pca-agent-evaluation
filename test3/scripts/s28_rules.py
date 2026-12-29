"""S-28 scoring rules (copied unchanged from the S-27 pre-registered rules, paths changed) shared by score_runs.py and score_majority.py (Codex review, 2026-11-02).

- Replays: a failed replay gets exactly one more director replay; the first attempt is archived; the attempt state
  is kept in attempts.json, so an interrupted scoring run resumes the outstanding attempt instead of skipping it.
- Infrastructure: a judge's INDETERMINATE_INFRA stands only when both recorded attempts failed with an integer exit
  and the record is bound (by fingerprint) to the exact submission being scored; otherwise it is scored as FAIL.
- Freeze: scoring refuses unless rubrics.json and judge_prompt.md match RUBRIC_FREEZE.json and each task's judge
  copy (judge_runs/rubric_<task>.json, which verdict fingerprints cover) equals the frozen rubric.
"""
import hashlib, json, subprocess, sys, time
from pathlib import Path

S = Path.home() / "pca_agent_eval/pcab12_frontier/sealed"; P = S.parent; R = Path("/Users/wenchang/prostate cancer agent")
sys.path.insert(0, str(P)); import fingerprint
INFRA = "INDETERMINATE_INFRA"


def frozen_rubrics(require_final=True):
    freeze_file = S / "RUBRIC_FREEZE.json" if (S / "RUBRIC_FREEZE.json").exists() else P / "cal_freeze.json"
    if require_final and freeze_file.name != "RUBRIC_FREEZE.json":
        sys.exit("REFUSED: no RUBRIC_FREEZE.json; official scoring needs the frozen rubric (D-276)")
    freeze = json.loads(freeze_file.read_text())
    for name, key in (("rubrics.json", "rubrics_sha256"), ("judge_prompt.md", "judge_prompt_sha256")):
        if hashlib.sha256((S / name).read_bytes()).hexdigest() != freeze[key]:
            sys.exit(f"REFUSED: {name} differs from the frozen hash (D-276)")
    rubrics = {x["task_id"]: x for x in json.loads((S / "rubrics.json").read_text())}
    for t, v in rubrics.items():
        copy = S / "judge_runs" / f"rubric_{t}.json"
        if copy.exists() and json.loads(copy.read_text()) != v:
            sys.exit(f"REFUSED: judge copy of the {t} rubric differs from the frozen rubric")
    return rubrics


def _attempts_file(r, t, arm):
    return S / "judge_runs" / "first_replays" / r / t / arm.name / "attempts.json"


def submission_hash(arm):
    """The submission itself: every solver file and run.json, excluding replay outputs."""
    h = hashlib.sha256()
    for f in sorted(arm.rglob("*")):
        rel = f.relative_to(arm)
        if f.is_file() and rel.parts[0] not in ("replay", "replay.json"):
            h.update(str(rel).encode() + b"\0" + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _write(record, state):
    record.parent.mkdir(parents=True, exist_ok=True)
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(record)  # atomic


def _replay(arm):
    subprocess.run([str(R / ".venv/bin/python"), str(R / "scripts/eval/process_bench.py"), "replay", "--arm-dirs",
                    str(arm), "--timeout-min", "45"], check=False, stdout=subprocess.DEVNULL)
    rj = arm / "replay.json"
    return json.loads(rj.read_text()).get("exit") if rj.exists() else None


def _run_attempt(record, state, k, arm):
    """Record that attempt k started before running it; an attempt interrupted before its result was stored is
    recovered from replay.json if written after the start, else counted as used (exit null): never a third replay."""
    rj = arm / "replay.json"
    if state.get("started") != k:
        state = {**state, "started": k, "started_at": time.time()}
        _write(record, state)
        exit_code = _replay(arm)
    else:
        written = rj.exists() and rj.stat().st_mtime >= state["started_at"]
        exit_code = json.loads(rj.read_text()).get("exit") if written else None
    state = {**state, "exits": state.get("exits", []) + [exit_code], "attempts": k}
    state.pop("started", None)
    _write(record, state)
    return state


def ensure_replays(r, t, arm):
    """Bind to the submission, run the first replay and, if it failed, exactly one director re-replay; resumable."""
    record = _attempts_file(r, t, arm)
    state = json.loads(record.read_text()) if record.exists() else {"submission": submission_hash(arm), "exits": []}
    if state["submission"] != submission_hash(arm):
        sys.exit(f"REFUSED: {r}/{t}/{arm.name} changed after its replay record was started")
    if not record.exists():
        _write(record, state)
    rj = arm / "replay.json"
    if state.get("attempts", 0) < 1:
        if rj.exists() and state.get("started") is None:  # replayed before attempt records existed (calibration)
            state = {**state, "exits": [json.loads(rj.read_text()).get("exit")], "attempts": 1}
            _write(record, state)
        else:
            state = _run_attempt(record, state, 1, arm)
    if state["exits"][0] == 0 or state.get("attempts") == 2:
        return
    archive = record.parent
    if rj.exists() and not (archive / "replay.json").exists() and state.get("started") is None:
        rj.rename(archive / "replay.json")
        if (arm / "replay").exists():
            (arm / "replay").rename(archive / "replay")
    _run_attempt(record, state, 2, arm)


def authorize_infra(verdicts, r, t, arm):
    """Keep INDETERMINATE_INFRA only with two recorded failed attempts bound to this exact submission."""
    record = _attempts_file(r, t, arm)
    ok = False
    if record.exists():
        state = json.loads(record.read_text())
        exits = state.get("exits", [])
        first = record.parent / "replay.json"
        current = arm / "replay.json"
        ok = (state.get("attempts") == 2 and len(exits) == 2 and all(type(e) is int and e != 0 for e in exits)
              and state.get("submission") == submission_hash(arm)
              and first.exists() and json.loads(first.read_text()).get("exit") == exits[0]
              and current.exists() and json.loads(current.read_text()).get("exit") == exits[1])
    return [{**v, "verdict": "FAIL"} if v.get("verdict") == INFRA and not ok else v for v in verdicts]


def valid_verdicts(verdicts, rubric):
    """A judge repetition counts only with every rubric item exactly once and an allowed value."""
    ids = [v.get("item_id") for v in verdicts if isinstance(v, dict)]
    return (len(ids) == len(verdicts) and sorted(ids) == sorted(i["id"] for i in rubric["items"])
            and all(v.get("verdict") in ("PASS", "FAIL", INFRA) for v in verdicts))
