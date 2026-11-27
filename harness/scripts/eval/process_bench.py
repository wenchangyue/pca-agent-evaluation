#!/usr/bin/env python3
"""Benchmark v5 (D-274): replay solver submissions and judge them against a sealed process rubric.

replay: copy each arm's code (not its data or outputs) into a fresh directory and run
  `bash run_analysis.sh` in a macOS sandbox that allows network access but writes only inside that
  directory (HOME and TMPDIR point into it); record exit status, time and whether results.json matches
  the submitted one.
judge:  give a separate judge model the rubric, the judge prompt and a blinded bundle (report, answer,
  results, code, log excerpts, replay record; no agent notes, policy or tool-run folders, no model or
  arm names) and store its per-item verdicts.
The director never reads rubric contents; judging and scoring run as scripts.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from same_llm_compare import load_codex_auth, sync_codex_auth_back  # noqa: E402  (shared login handling)

CODE_SUFFIXES = {".sh", ".py", ".r", ".R", ".Rmd", ".ipynb", ".txt", ".md", ".json", ".yaml", ".yml", ".toml",
                 ".cfg", ".lock", ".ini"}
OUTPUTS = {"results.json", "ANSWER.md", "REPORT.md"}
HARNESS_FILES = {"TASK.md", "RESEARCHER_POLICY.md", "NOTES.md", "run.json", "events.jsonl", "stderr.log"}
SKIP_DIRS = {"runs", "replay", ".git", "__pycache__", ".home", ".tmp", ".venv", "venv", "node_modules",
             ".python", ".uv-cache", ".bootstrap", ".cache", "site-packages", "renv"}
TABLE_SUFFIXES = {".csv", ".tsv"}
MAX_TABLE_BYTES, MAX_TABLES_TOTAL = 2_000_000, 20_000_000
MAX_CODE_BYTES = 1_000_000


def code_files(arm_dir):
    """Solver-written code and configuration, excluding data, outputs and harness files."""
    # Any virtual environment, whatever its name: copying part of one makes a replay reuse a broken env.
    # Recognised by content, not name: venvs, Python installs (uv puts them anywhere) and installed R packages.
    envs = ({cfg.parent for cfg in Path(arm_dir).rglob("pyvenv.cfg")}
            | {p.parents[2] for p in Path(arm_dir).rglob("lib/python3*/os.py")}
            | {p.parents[1] for p in Path(arm_dir).rglob("Meta/package.rds")}
            | {p.parent for p in Path(arm_dir).rglob("NAMESPACE") if (p.parent / "DESCRIPTION").is_file()})
    for path in sorted(Path(arm_dir).rglob("*")):
        rel = path.relative_to(arm_dir)
        if path.is_symlink() or not path.is_file() or set(rel.parts[:-1]) & SKIP_DIRS:
            continue
        if any(env in path.parents for env in envs):
            continue
        if rel.name in OUTPUTS | HARNESS_FILES or path.suffix not in CODE_SUFFIXES:
            continue
        if path.stat().st_size <= MAX_CODE_BYTES:
            yield rel


def sandbox_profile(root):
    """Network allowed; writes only inside the replay directory (its own HOME and TMPDIR live there)."""
    root = str(Path(root).resolve())
    return ("(version 1)(allow default)(deny file-write*)"
            f'(allow file-write* (subpath "{root}") (literal "/dev/null") (literal "/dev/tty"))')


def replay_environment(root):
    import os
    root = Path(root).resolve()
    (root / ".home").mkdir(exist_ok=True)
    (root / ".tmp").mkdir(exist_ok=True)
    keep = {k: v for k, v in os.environ.items() if k in {"PATH", "LANG", "LC_ALL", "USER", "LOGNAME"}}
    return keep | {"HOME": str(root / ".home"), "TMPDIR": str(root / ".tmp")}


def _same_results(a, b):
    keys = ("n_analysed", "n_events", "estimate", "ci_low", "ci_high", "p_value")
    for key in keys:
        x, y = a.get(key), b.get(key)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not math.isclose(float(x), float(y), rel_tol=1e-6, abs_tol=1e-9):
                return False
        elif x != y:
            return False
    return True


def _drop_outside_symlinks(root):
    """Remove links a replay left pointing outside its directory (e.g. a .venv's python): a later recursive
    chmod that follows links would otherwise change the system interpreter (S-26 incident)."""
    root, removed = Path(root).resolve(), 0
    for path in list(root.rglob("*")):
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            path.unlink()
            removed += 1
    return removed


def replay(arm_dir, timeout_min=45):
    arm_dir = Path(arm_dir)
    target = arm_dir / "replay"
    record = {"entrypoint": (arm_dir / "run_analysis.sh").is_file(), "exit": None, "seconds": None,
              "results_present": False, "matches_submission": False}
    if target.exists():
        shutil.rmtree(target)
    target.mkdir()
    if record["entrypoint"]:
        for rel in code_files(arm_dir):
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(arm_dir / rel, target / rel)
            (target / rel).chmod(0o755 if rel.suffix == ".sh" else 0o644)  # sources may be read-only (sealed)
        start = time.monotonic()
        with (target / "replay.log").open("w") as log:
            try:
                proc = subprocess.run(["sandbox-exec", "-p", sandbox_profile(target), "bash", "run_analysis.sh"],
                                      cwd=target, env=replay_environment(target), stdout=log,
                                      stderr=subprocess.STDOUT, timeout=timeout_min * 60)
                record["exit"] = proc.returncode
            except subprocess.TimeoutExpired:
                record["exit"] = 124
        record["seconds"] = round(time.monotonic() - start, 3)
        produced, submitted = target / "results.json", arm_dir / "results.json"
        record["results_present"] = produced.is_file()
        if produced.is_file() and submitted.is_file():
            try:
                record["matches_submission"] = _same_results(json.loads(produced.read_text()),
                                                             json.loads(submitted.read_text()))
            except (json.JSONDecodeError, AttributeError):
                record["matches_submission"] = False
        record["outside_symlinks_removed"] = _drop_outside_symlinks(target)
    (arm_dir / "replay.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def _clutter(rel):
    return rel.name.endswith(("~", ".bak", ".orig", ".swp")) or bool(set(rel.parts[:-1]) & SKIP_DIRS)


def inventory(arm_dir):
    """Every solver-produced file (path, bytes), excluding harness files, agent runs and clutter."""
    arm_dir = Path(arm_dir)
    return [{"path": str(p.relative_to(arm_dir)), "bytes": p.stat().st_size}
            for p in sorted(arm_dir.rglob("*"))
            if p.is_file() and not p.is_symlink() and p.relative_to(arm_dir).name not in HARNESS_FILES
            and not _clutter(p.relative_to(arm_dir)) and p.relative_to(arm_dir).parts[0] != "replay.json"]


def bundle(arm_dir, destination, log_chars=20000, question=None):
    """Blinded judge input: the public question, outputs, code, small result tables, a file inventory,
    log excerpts and the replay record; no arm or model identity (R: Codex S-25 adjudication)."""
    arm_dir, destination = Path(arm_dir), Path(destination)
    destination.mkdir(parents=True)
    if question:
        (destination / "QUESTION.md").write_text(question.strip() + "\n")
    (destination / "inventory.json").write_text(json.dumps(inventory(arm_dir), indent=1) + "\n")
    total = 0
    for path in sorted(Path(arm_dir).rglob("*")):
        rel = path.relative_to(arm_dir)
        if (path.is_file() and not path.is_symlink() and path.suffix in TABLE_SUFFIXES and not _clutter(rel)
                and path.stat().st_size <= MAX_TABLE_BYTES and total + path.stat().st_size <= MAX_TABLES_TOTAL):
            (destination / "code" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination / "code" / rel)
            total += path.stat().st_size
    for name in sorted(OUTPUTS):
        if (arm_dir / name).is_file():
            shutil.copy2(arm_dir / name, destination / name)
    for rel in code_files(arm_dir):
        (destination / "code" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(arm_dir / rel, destination / "code" / rel)
    if (arm_dir / "replay.json").is_file():
        shutil.copy2(arm_dir / "replay.json", destination / "replay.json")
    log = arm_dir / "replay" / "replay.log"
    if log.is_file():
        (destination / "replay_log_excerpt.txt").write_text(log.read_text(errors="replace")[-log_chars:])


def judge(arm_dir, rubric_file, prompt_file, verdict_file, model="gpt-6-astra", as_is=False, question=None):
    """Run the judge on a blinded copy; the verdict JSON is written by the judge to verdict_file.
    as_is copies the directory unchanged (judge-validation fixtures, whose evidence locators are
    relative to the fixture root)."""
    with tempfile.TemporaryDirectory(prefix="judge-") as tmp:
        work = Path(tmp) / uuid.uuid4().hex[:12]
        if as_is:
            shutil.copytree(arm_dir, work / "submission", symlinks=False)
        else:
            bundle(arm_dir, work / "submission", question=question)
        shutil.copy2(rubric_file, work / "rubric.json")
        shutil.copy2(prompt_file, work / "JUDGE.md")
        instruction = ("Read JUDGE.md and follow it exactly. The rubric is rubric.json; the submission is in "
                       "submission/. Write only the verdict JSON to verdict.json in this directory.")
        # Isolated like the solver hosts: subscription auth only; no user config, rules, memories,
        # project docs or web search reach the judge.
        import os
        home = Path(tmp) / "codex_home"
        home.mkdir()
        issued = load_codex_auth()
        (home / "auth.json").write_text(issued)
        (home / "auth.json").chmod(0o600)
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "USER", "LANG", "TMPDIR"}}
        env["CODEX_HOME"] = str(home)
        # Codex loads user skills from $HOME/.agents/skills whatever CODEX_HOME says (2026-11-02): empty HOME.
        (Path(tmp) / "home").mkdir()
        env["HOME"] = str(Path(tmp) / "home")
        args = ["codex", "exec", "-m", model, "-c", "model_reasoning_effort=medium", "-s", "workspace-write",
                "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "--ephemeral", "-C", str(work)]
        for setting in ('model_provider="openai"', 'forced_login_method="chatgpt"', 'web_search="disabled"',
                        'approval_policy="never"', "project_doc_max_bytes=0", "features.memories=false"):
            args += ["-c", setting]
        try:
            subprocess.run(args + [instruction], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=1800, check=False)
        finally:
            sync_codex_auth_back(home / "auth.json", issued)
        produced = work / "verdict.json"
        Path(verdict_file).write_text(produced.read_text() if produced.is_file() else '{"error": "no verdict"}\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    rp = sub.add_parser("replay")
    rp.add_argument("--arm-dirs", nargs="+", required=True)
    rp.add_argument("--timeout-min", type=float, default=45)
    jd = sub.add_parser("judge")
    jd.add_argument("--arm-dir", required=True)
    jd.add_argument("--rubric", required=True, help="one task's rubric as a JSON file")
    jd.add_argument("--prompt", required=True)
    jd.add_argument("--verdict", required=True)
    jd.add_argument("--model", default="gpt-6-astra")
    jd.add_argument("--as-is", action="store_true", help="validation fixtures: copy the directory unchanged")
    jd.add_argument("--question-file", help="the public question text (no harness or arm lines)")
    args = parser.parse_args(argv)
    if args.action == "replay":
        for arm in args.arm_dirs:
            print(arm, json.dumps(replay(arm, args.timeout_min)))
    else:
        question = Path(args.question_file).read_text() if args.question_file else None
        judge(args.arm_dir, args.rubric, args.prompt, args.verdict, args.model, args.as_is, question)


if __name__ == "__main__":
    main()
