#!/usr/bin/env python3
"""Score harness runs on public benchmarks against the answer key (D-270).

Eval1 items use Biomni's official reward (`BiomniEval1._compute_reward`, loaded from the pinned
checkout in external/biomni_compare); HLE items use a case-insensitive letter match. The whole
ANSWER.md (stripped) is the answer after `parse`, which applies only the format that item's prompt
requests (ambiguous answers score 0);
the raw-string reward and the first-line reward are reported too.
Writes one TSV row per run and prints per-arm totals by task group.
"""

import argparse
import csv
import importlib.util
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OFFICIAL = REPO / "external" / "biomni_compare" / "src" / "biomni" / "eval" / "biomni_eval1.py"


def official_reward():
    spec = importlib.util.spec_from_file_location("biomni_eval1_official", OFFICIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scorer = object.__new__(module.BiomniEval1)  # skip __init__, which downloads the dataset
    return scorer._compute_reward


# The answer format each task's prompt requests; every other task is scored on the bare text.
FORMATS = {"lab_bench_dbqa": "tag", "lab_bench_seqqa": "tag", "crispr_delivery": "template"}
# The exact label of each template line, as written in the prompt.
TEMPLATE_LABELS = {"crispr_delivery": "Most relevant method (select one letter a-f)"}
FIELDS = ["out", "item", "group", "arm", "model", "timed_out", "has_answer", "reward", "reward_raw",
          "reward_first_line", "seconds", "mcp_tool_calls"]


def parse(text, group):
    """Apply only the format this item's prompt requests, identically for every arm and system.
    'tag': the single answer inside [ANSWER]...[/ANSWER]; conflicting tagged answers are ambiguous.
    'template': the value on the prompt's one-line '- label: value' template. Returns None when the
    requested format is not met unambiguously; other groups get the stripped text unchanged."""
    text = text.strip()
    fmt = FORMATS.get(group)
    if fmt == "tag":
        tagged = {t.strip() for t in re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", text, re.S)}
        return tagged.pop() if len(tagged) == 1 else (None if tagged else text)
    if fmt == "template":
        label = re.escape(TEMPLATE_LABELS[group])
        line = re.fullmatch(r"-[ \t]*" + label + r":[ \t]*(\S[^\n]*)", text)
        return line.group(1).strip() if line else text
    return text


def reward(entry, answer, compute):
    if entry["rule"] == "eval1":
        return compute(entry["task_name"], answer, entry["answer"])
    if entry["rule"] == "letter":
        return 1.0 if answer.strip().upper() == entry["answer"].strip().upper() else 0.0
    raise ValueError(f"unknown rule {entry['rule']}")


def score(out_dirs, key_path, tsv):
    key = json.loads(Path(key_path).read_text())
    compute = official_reward()
    rows = []
    for out in out_dirs:
        out = Path(out)
        for item_id in sorted(key):
            for arm_dir in sorted(p for p in (out / item_id).glob("*") if p.is_dir()):
                record = arm_dir / "run.json"
                run = json.loads(record.read_text()) if record.exists() else {}
                path = arm_dir / "ANSWER.md"
                text = path.read_text(errors="replace").strip() if path.is_file() else ""
                first = text.splitlines()[0].strip() if text else ""
                entry = key[item_id]
                parsed, parsed_first = parse(text, entry["group"]), parse(first, entry["group"])
                rows.append({"out": out.name, "item": item_id, "group": entry["group"], "arm": arm_dir.name,
                             "model": run.get("model"), "timed_out": run.get("timed_out"),
                             "has_answer": bool(text),
                             "reward": reward(entry, parsed, compute) if parsed else 0.0,
                             "reward_raw": reward(entry, text, compute) if text else 0.0,
                             "reward_first_line": reward(entry, parsed_first, compute) if parsed_first else 0.0,
                             "seconds": run.get("seconds"), "mcp_tool_calls": run.get("mcp_tool_calls")})
    with open(tsv, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    totals = {}
    for row in rows:
        cell = totals.setdefault((row["out"], row["arm"]), {})
        cell.setdefault(row["group"], []).append(row["reward"])
    for (out, arm), groups in sorted(totals.items()):
        means = {g: round(sum(v) / len(v), 3) for g, v in sorted(groups.items())}
        print(out, arm, "task-mean", round(sum(means.values()) / len(means), 3), json.dumps(means))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", nargs="+", required=True, help="harness output roots")
    parser.add_argument("--key", required=True)
    parser.add_argument("--tsv", required=True)
    args = parser.parse_args(argv)
    score(args.out, args.key, args.tsv)


if __name__ == "__main__":
    main()
