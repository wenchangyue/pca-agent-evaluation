#!/usr/bin/env python3
"""Recompute every run score from the released judge verdicts and compare it with the released majority scores.

Rule (as in test*/scripts/score_majority.py): per-item majority of the valid judge calls; no majority counts as FAIL;
the frozen scoring code (test*/judge/evaluate_judge.py) turns the item verdicts into a score.
An INDETERMINATE_INFRA verdict stands only when both sandbox replays of that run failed. The replay files are not
released, so runs.csv gives the outcome of that check in the column infra_authorized.
Usage: python scores_from_verdicts.py [RELEASE_ROOT]"""
import collections, csv, importlib.util, json, sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
INFRA = "INDETERMINATE_INFRA"
SUFFIX = {"A": "", "B": "_B", "C": "_C"}


def scorer(test):
    spec = importlib.util.spec_from_file_location(f"judge_{test.name}", test / "judge/evaluate_judge.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.score, {r["task_id"]: r for r in json.loads((test / "judge/rubrics.json").read_text())}


def majority_score(score, rubric, folders, name, infra_ok):
    ids = sorted(i["id"] for i in rubric["items"])
    calls = [json.loads((d / name).read_text()).get("verdicts") for d in folders if (d / name).exists()]
    calls = [{v["item_id"]: v["verdict"] for v in c} for c in calls if c and sorted(v["item_id"] for v in c) == ids]
    if not calls:
        return None
    merged = []
    for item in ids:
        votes = ["FAIL" if c[item] == INFRA and not infra_ok else c[item] for c in calls]
        top, n = collections.Counter(votes).most_common(1)[0]
        merged.append({"item_id": item, "verdict": top if n > len(calls) / 2 else "FAIL"})
    return score(rubric, merged)["final_score"]


def main():
    bad = 0
    for test in sorted(p.parent for p in ROOT.glob("test*/runs.csv")):
        score, rubrics = scorer(test)
        rows = list(csv.DictReader((test / "runs.csv").open()))
        folders = [test / "verdicts" / c for c in ("real", "real_retest", "real_r3")]
        differ = []
        for r in rows:
            arm = {"host_only": "A", "agent": "B", "biomni": "C"}[r["condition"]]
            got = majority_score(score, rubrics[r["task"]], folders, f"{r['run']}_{r['task']}{SUFFIX[arm]}.json",
                                 r["infra_authorized"] == "true")
            if got is None or abs(got - float(r["score"])) > 1e-9:
                differ.append((r["run"], r["task"], arm, r["score"], got))
        print(f"{test.name}: {len(rows)} run scores recomputed from verdicts, {len(differ)} differ")
        for d in differ[:20]: print("   ", *d)
        bad += len(differ)
    # Masked re-judging. Original rule: tests 2 and 3. Corrected rule: a bundle that both rules leave identical keeps its original verdicts.
    post = ROOT / "analysis/posthoc"
    original = {"test2": post / "masked/verdicts", "test3": ROOT / "test3/masked_original_rule/verdicts"}
    folder = {"pcab11": "test2", "pcab12_frontier": "test3"}
    load = lambda f: json.loads((post / f).read_text())
    sets = {"original rule": [("test2", r, original["test2"]) for r in load("masked/masked_rows.json")]
                             + [("test3", r, original["test3"]) for r in load("masked_v2/test3_original_rule_rows.json")],
            "corrected rule": [(folder[r["test"]], r, post / "masked_v2/verdicts" / r["test"] if r["rejudged"] else original[folder[r["test"]]])
                               for r in load("masked_v2/masked_v2_rows.json")]}
    tools = {t: scorer(ROOT / t) for t in original}
    infra = {(t, r["run"], r["task"], r["condition"]): r["infra_authorized"] == "true"
             for t in original for r in csv.DictReader((ROOT / t / "runs.csv").open())}
    for label, rows in sets.items():
        differ = 0
        for test, r, verdicts in rows:
            score, rubrics = tools[test]
            got = majority_score(score, rubrics[r["task"]], [verdicts / m for m in ("m1", "m2", "m3")],
                                 f"{r['run']}_{r['task']}{SUFFIX[r['arm']]}.json",
                                 infra[(test, r["run"], r["task"], {"A": "host_only", "B": "agent"}[r["arm"]])])
            differ += got is None or abs(got - r["masked"]) > 1e-9
        print(f"masked re-judging, {label}: {len(rows)} run scores recomputed from verdicts, {differ} differ")
        bad += differ
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
