"""Deterministic scoring of benchmark runs (Biomni Eval1 items and PCa-Bench), no LLM judge.

Expected observations come from the task list (item x repeat) and the systems given, so a
missing or interrupted run is scored 0 with status MISSING instead of vanishing from the
denominator. Unexpected run directories are rejected.

Rules: exact_upper (Biomni Eval1 GWAS/screen rule, strip().upper()), letter, exact, and
numeric_tolerance. `reward` applies the rule to the whole ANSWER.md (primary);
`reward_first_line` applies it to the first line with markdown emphasis and a leading
'label:' removed (secondary, reported separately).

Usage: bench_score.py --key KEY.json --tasks TASKS.json --run A=ROOT --run B=ROOT --run C=ROOT
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

EVAL1_UPPER = {"gwas_causal_gene_pharmaprojects", "gwas_causal_gene_opentargets",
               "gwas_causal_gene_gwas_catalog", "screen_gene_retrieval"}
_NUMBER = re.compile(r"^[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?%?$")


def load_key(path):
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and "items" in data:  # Biomni Eval1 extract
        return {f"E{r['instance_id']}": {"answer": r["answer"], "scoring": "exact_upper",
                                         "tolerance": None, "category": r["task_name"]}
                for r in data["items"] if r["task_name"] in EVAL1_UPPER}
    return {r["id"]: {"answer": r["answer"], "scoring": r["scoring"], "tolerance": r.get("tolerance"),
                      "category": r["category"]} for r in data}


def first_line(text):
    line = next((l for l in text.splitlines() if l.strip()), "")
    line = line.replace("*", "").replace("`", "").strip()
    return re.sub(r"^[^:]{0,40}:\s*", "", line).strip() if ":" in line else line


def reward(entry, answer):
    rule, truth, answer = entry["scoring"], str(entry["answer"]), answer.strip()
    if rule == "exact_upper":
        return float(answer.upper() == truth.strip().upper())
    if rule == "exact":
        return float(answer == truth.strip())
    if rule == "letter":
        return float(len(answer) == 1 and answer.upper() == truth.strip().upper())
    if rule == "numeric_tolerance":
        if not _NUMBER.match(answer.replace(",", "")):
            return 0.0
        value, target = float(answer.replace(",", "").rstrip("%")), float(str(truth).rstrip("%"))
        tol = entry["tolerance"]
        if isinstance(tol, dict):
            bound = tol.get("absolute", 0) or abs(target) * tol.get("relative", 0)
        else:
            bound = float(tol or 0)
        return float(math.isfinite(value) and abs(value - target) <= bound + 1e-12)
    raise ValueError(f"unknown scoring rule {rule}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--run", action="append", required=True, help="SYSTEM=ROOT; arm dir ROOT/<task>/<SYSTEM>")
    args = parser.parse_args(argv)
    key = load_key(args.key)
    tasks = [t["id"] for t in json.loads(Path(args.tasks).read_text())]
    runs = dict(r.split("=", 1) for r in args.run)
    for system, root in runs.items():
        for directory in Path(root).glob(f"*/{system}"):
            if directory.parent.name not in tasks:
                raise SystemExit(f"unexpected run directory {directory}")
    out = sys.stdout
    out.write("\t".join(["task", "item", "repeat", "system", "category", "status", "answer", "truth",
                         "reward", "reward_first_line"]) + "\n")
    for task in tasks:
        item, _, repeat = task.partition("_r")
        if item not in key:
            continue
        entry = key[item]
        for system, root in runs.items():
            directory = Path(root) / task / system
            record = directory / "run.json"
            path = directory / "ANSWER.md"
            if not record.exists():
                status, text = "MISSING", ""
            else:
                meta = json.loads(record.read_text())
                status = "TIMEOUT" if meta.get("timed_out") else "OK"
                text = path.read_text().strip() if path.exists() else ""
            out.write("\t".join([task, item, repeat or "1", system, entry["category"], status,
                                 text.replace("\t", " ").replace("\n", " | ")[:120], str(entry["answer"]),
                                 str(reward(entry, text)), str(reward(entry, first_line(text)))]) + "\n")


if __name__ == "__main__":
    main()
