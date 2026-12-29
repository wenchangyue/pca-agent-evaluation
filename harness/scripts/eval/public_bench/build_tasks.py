#!/usr/bin/env python3
"""Turn public agent benchmarks into harness tasks plus a separate answer key (D-270).

Sources (downloaded under ~/pca_agent_eval/benchmarks, never inside the repository):
  eval1: Biomni Eval1 (433 items, 10 tasks; Apache-2.0), scored by its official reward function.
  hle:   Biomni's 52-item HLE biology/medicine subset (multiple choice; letter match).

Tasks contain only id and question; answers go to a key file (mode 600) that no run can see.
The selection is a seeded random sample per task so pilot and final rounds stay disjoint.
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

import pandas as pd

ANSWER_LINE = "Write the final answer to ANSWER.md exactly in the requested format, with nothing else."


def eval1_items(path):
    frame = pd.read_parquet(path)
    for row in frame.itertuples():
        yield {"id": f"E1_{row.task_name}_{row.task_instance_id}", "group": row.task_name,
               "question": row.prompt, "answer": row.answer, "rule": "eval1",
               "task_name": row.task_name, "task_instance_id": int(row.task_instance_id)}


def hle_items(path):
    frame = pd.read_parquet(path)
    for row in frame.itertuples():
        has_image = isinstance(row.image, str) and bool(row.image.strip())
        yield {"id": "HLE_" + re.sub(r"[^A-Za-z0-9_-]", "_", str(row.id)), "group": "hle",
               "question": row.question + "\n\nAnswer with the single letter of the correct choice.",
               "answer": str(row.answer).strip(), "rule": "letter", "has_image": has_image}


def build(root, per_group, exclude, seed, out_tasks, out_key, include_images=False):
    items = list(eval1_items(root / "eval1" / "biomni_eval1_dataset.parquet"))
    items += [i for i in hle_items(root / "hle_biomni_sampled_bio_med.parquet")
              if include_images or not i["has_image"]]
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate item ids after normalisation")
    excluded = set(json.loads(Path(exclude).read_text())) if exclude else set()
    rng = random.Random(seed)
    groups = {}
    for item in items:
        if item["id"] not in excluded:
            groups.setdefault(item["group"], []).append(item)
    chosen = []
    for group in sorted(groups):
        pool = sorted(groups[group], key=lambda i: i["id"])
        chosen += pool if per_group is None else rng.sample(pool, min(per_group, len(pool)))
    tasks = [{"id": i["id"], "question": i["question"] + "\n\n" + ANSWER_LINE} for i in chosen]
    key = {i["id"]: {k: v for k, v in i.items() if k not in {"question", "has_image"}} for i in chosen}
    # The key is created owner-only before any answer is written, and never overwrites evidence.
    descriptor = os.open(out_key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(json.dumps(key, indent=1) + "\n")
    Path(out_tasks).write_text(json.dumps(tasks, indent=1) + "\n")
    counts = {}
    for i in chosen:
        counts[i["group"]] = counts.get(i["group"], 0) + 1
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "pca_agent_eval" / "benchmarks")
    parser.add_argument("--per-group", type=int, help="items sampled per task; omit for all")
    parser.add_argument("--exclude", help="JSON list of item ids to leave out (e.g. pilot items)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-images", action="store_true")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args(argv)
    counts = build(args.root, args.per_group, args.exclude, args.seed, args.tasks, args.key,
                   args.include_images)
    print(json.dumps({"items": sum(counts.values()), "per_group": counts}))


if __name__ == "__main__":
    main()
