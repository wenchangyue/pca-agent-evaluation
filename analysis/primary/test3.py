#!/usr/bin/env python3
"""Third held-out test (frontier hosts) and the sensitivity analyses that cover several tests, from the released scores and verdicts.
Paper: Table 1 (test 3), Section 5.2, Figure 3, Appendix D (Tables 7 and 8, the small-sample, access-rule and precision paragraphs).
Usage: python test3.py [RELEASE_ROOT]; writes test3_results.json beside this file."""
import collections, copy, importlib.util, itertools, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
CALLS = ("real", "real_retest", "real_r3")
HOSTS = {"test1": ("sonnet", "luna"), "test2": ("sonnet", "luna"), "test3": ("opus56", "astra63")}
TASK = {"test1": "P10", "test2": "P11", "test3": "P11"}
# Failed replays that stopped because the sandbox had not copied a delivered file (posthoc/masked_v2/replay_with_files.json).
CREDIT = [("test1", "fin1_sonnet", "P10-T9", "A"), ("test1", "fin2_sonnet", "P10-T6", "A"), ("test1", "fin3_luna", "P10-T2", "A"),
          ("test2", "fin2_luna", "P11-T13", "A"), ("test2", "fin2_luna", "P11-T8", "A"), ("test3", "fin1_opus56", "P11-T12", "B"),
          ("test3", "fin2_opus56", "P11-T12", "B"), ("test3", "fin2_opus56", "P11-T4", "B"), ("test3", "fin3_opus56", "P11-T13", "B"),
          ("test3", "fin3_opus56", "P11-T7", "A"),
          # a dependency folder was copied without its compiled files, so the script skipped the installation (masked_v2/lib_replay.json)
          ("test1", "fin3_luna", "P10-T11", "A"), ("test3", "fin1_astra63", "P11-T8", "A"), ("test3", "fin2_astra63", "P11-T8", "A")]


def module(path):
    spec = importlib.util.spec_from_file_location("judge_" + path.parts[-3], path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def boot(d, conf=0.975, B=10_000, seed=42):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); s = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1); a = (1 - conf) / 2
    return [float(d.mean()), float(np.quantile(s, a)), float(np.quantile(s, 1 - a))]


def scores(test):
    return {(r, t, a): s for a in "AB" for r, t, s, _ in json.loads((ROOT / test / f"scores/majority_scores_{a}.json").read_text())}


def tasks(sc, test, host, arm):
    return np.array([np.mean([sc[(f"fin{i}_{host}", f"{TASK[test]}-T{t}", arm)] for i in (1, 2, 3)]) for t in range(1, 15)])


def study(x): return np.asarray(x).reshape(7, 2).mean(axis=1)
def diff(sc, test, host): return study(tasks(sc, test, host, "B")) - study(tasks(sc, test, host, "A"))


def majority(test, run, task, arm):
    name = f"{run}_{task}{'' if arm == 'A' else '_B'}.json"
    calls = [json.loads((ROOT / test / "verdicts" / c / name).read_text())["verdicts"] for c in CALLS]; out = []
    for item in calls[0]:
        top, n = collections.Counter(next(v["verdict"] for v in c if v["item_id"] == item["item_id"]) for c in calls).most_common(1)[0]
        out.append({"item_id": item["item_id"], "verdict": top if n >= 2 else "FAIL"})
    return out


official = {t: scores(t) for t in HOSTS}
judge = {t: module(ROOT / t / "judge/evaluate_judge.py") for t in HOSTS}
rubric = {t: {r["task_id"]: r for r in json.loads((ROOT / t / "judge/rubrics.json").read_text())} for t in HOSTS}
out = {"primary": {}, "secondary_95": {}, "execution_credited": {}, "access_rule_test3": {}, "masked": {}}

for h in HOSTS["test3"]:
    sc = official["test3"]; d = diff(sc, "test3", h); flips = [abs(np.mean(d * np.array(s))) for s in itertools.product([1, -1], repeat=7)]
    A, B = tasks(sc, "test3", h, "A"), tasks(sc, "test3", h, "B")
    half = 2.968687 * d.std(ddof=1) / 7 ** 0.5  # t(0.9875, 6 df)
    loo = [float(np.delete(d, i).mean()) for i in range(7)]
    out["primary"][h] = {"mean_host_only": float(A.mean()), "mean_agent": float(B.mean()), "study_ci": boot(d), "task_ci": boot(B - A),
                         "t_ci": [float(d.mean() - half), float(d.mean() + half)], "permutation_p": float(np.mean([f >= abs(d.mean()) - 1e-9 for f in flips])),
                         "sd": float(d.std(ddof=1)), "leave_one_out": [min(loo), max(loo)], "without_Faivre": boot(np.delete(d, 3))}
for f, m in (("opus56", "sonnet"), ("astra63", "luna")):
    a = study(tasks(official["test3"], "test3", f, "A"))
    for arm, label in (("B", "with_agent"), ("A", "alone")):
        out["secondary_95"][f"{f}_alone_minus_{m}_{label}"] = boot(a - study(tasks(official["test2"], "test2", m, arm)), 0.95)

for t in HOSTS:
    sc = dict(official[t])
    for tt, run, task, arm in CREDIT:
        if tt == t:
            v = majority(t, run, task, arm); assert abs(judge[t].score(rubric[t][task], v)["final_score"] - sc[(run, task, arm)]) < 1e-9, (run, task)
            for x in v:
                if x["item_id"] in ("E1", "E2"): x["verdict"] = "PASS"
            sc[(run, task, arm)] = judge[t].score(rubric[t][task], v)["final_score"]
            out.setdefault("credited_runs", []).append([t, run, task, arm, official[t][(run, task, arm)], sc[(run, task, arm)]])
    for h in HOSTS[t]: out["execution_credited"][f"{t}_{h}"] = boot(diff(sc, t, h))

for mode, (crit, cap) in {"cap_all": (True, 20), "cap_none": (False, None)}.items():
    sc = {}
    for run, task, arm in official["test3"]:
        r = copy.deepcopy(rubric["test3"][task])
        for i in r["items"]:
            if i["id"] == "D2": i["critical"], i["critical_cap"] = crit, cap
        sc[(run, task, arm)] = judge["test3"].score(r, majority("test3", run, task, arm))["final_score"]
    out["access_rule_test3"][mode] = {h: boot(diff(sc, "test3", h)) for h in HOSTS["test3"]}

FOLDER = {"pcab11": "test2", "pcab12_frontier": "test3"}
rows = json.loads((ROOT / "analysis/posthoc/masked_v2/masked_v2_rows.json").read_text())
first = {("test2", r["run"], r["task"], r["arm"]): r["masked"] for r in json.loads((ROOT / "analysis/posthoc/masked/masked_rows.json").read_text())}
first |= {("test3", r["run"], r["task"], r["arm"]): r["masked"] for r in json.loads((ROOT / "analysis/posthoc/masked_v2/test3_original_rule_rows.json").read_text())}
for rule, m in (("original", first), ("corrected", {(FOLDER[r["test"]], r["run"], r["task"], r["arm"]): r["masked"] for r in rows})):
    o = out["masked"][rule] = {}
    for t in ("test2", "test3"):
        sc = {k[1:]: v for k, v in m.items() if k[0] == t}
        for h in HOSTS[t]:
            ch = {a: [sc[k] - official[t][k] for k in sc if k[0].endswith("_" + h) and k[2] == a] for a in "AB"}
            o[f"{t}_{h}"] = {"ci": boot(diff(sc, t, h)), "mean_change": {a: float(np.mean(c)) for a, c in ch.items()}, "unchanged": {a: sum(abs(x) < 1e-9 for x in c) for a, c in ch.items()}}
    for f, s in (("opus56", "sonnet"), ("astra63", "luna")):
        a = study(tasks({k[1:]: v for k, v in m.items() if k[0] == "test3"}, "test3", f, "A"))
        for arm, label in (("B", "with_agent"), ("A", "alone")):
            o[f"{f}_alone_minus_{s}_{label}_95"] = boot(a - study(tasks({k[1:]: v for k, v in m.items() if k[0] == "test2"}, "test2", s, arm)), 0.95)

Path(__file__).with_name("test3_results.json").write_text(json.dumps(out, indent=1) + "\n")
fmt = lambda x: "%+.1f (%+.1f to %+.1f)" % tuple(x)
for h, r in out["primary"].items(): print(h, "alone %.1f, with agent %.1f," % (r["mean_host_only"], r["mean_agent"]), "difference", fmt(r["study_ci"]), "| tasks", fmt(r["task_ci"]), "| t %+.1f to %+.1f | P %.2f" % (*r["t_ci"], r["permutation_p"]), "| without Faivre", fmt(r["without_Faivre"]))
for k, v in out["secondary_95"].items(): print(k, fmt(v))
for k, v in out["execution_credited"].items(): print("execution credited", k, fmt(v))
for k, v in out["access_rule_test3"].items(): print("access rule", k, {h: fmt(x) for h, x in v.items()})
for rule, o in out["masked"].items():
    for k, v in o.items(): print("masked,", rule, "rule", k, fmt(v["ci"] if isinstance(v, dict) else v), {a: round(x, 1) for a, x in v["mean_change"].items()} if isinstance(v, dict) else "")
