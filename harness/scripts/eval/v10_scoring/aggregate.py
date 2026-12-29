"""Step 5: validate scorer output, unblind, tally, test the pre-registered questions, pool v6-v10; item-bootstrap CIs for v10.

Usage:
  python3 aggregate.py <scratchpad> audit     # write the 10% audit sample (seed 42); no key read
  python3 aggregate.py <scratchpad> tally     # unblind and tally
  python3 aggregate.py <scratchpad> prior     # self-check against recorded v6 and v7 tallies

v10 item lists come from v10score/ITEMS.json, written at opening from the sealed categories and
before any score is assigned. v6 and v7 lists are those in their RUBRIC.md files.
"""
import glob
import json
import os
import random
import statistics
import sys

S, MODE = sys.argv[1], sys.argv[2]
ROUNDS = {
    6: {"traps": ["Q02", "Q05", "Q08", "Q11"],
        "S": ["Q01", "Q03", "Q04", "Q07", "Q09", "Q10"], "items": 12},
    7: {"traps": ["Q02", "Q05", "Q08", "Q11", "Q13", "Q16"],
        "S": ["Q01", "Q03", "Q04", "Q06", "Q09", "Q10", "Q12", "Q14"], "items": 16},
    8: {"traps": ["Q02", "Q05", "Q08", "Q11", "Q13", "Q16"],
        "S": ["Q01", "Q03", "Q04", "Q06", "Q07", "Q09", "Q10", "Q12", "Q14", "Q15"], "items": 16},
    9: {"traps": ["Q02", "Q05", "Q08", "Q11", "Q13", "Q16"],
        "S": ["Q01", "Q03", "Q06", "Q07", "Q09", "Q10", "Q14", "Q15"], "items": 16},
}
if MODE != "prior":
    v10_items = json.load(open(os.path.join(S, "v10score", "ITEMS.json")))
    ROUNDS[10] = {"traps": v10_items["traps"], "S": v10_items["S"], "items": 24}
CELLS = [(h, a) for h in ("astra", "luna") for a in ("A", "B")]


def load_scores(n):
    rows = []
    for p in sorted(glob.glob(os.path.join(S, f"v{n}score", "scores_*.json"))):
        rows += json.load(open(p))
    return rows


if MODE == "audit":
    # Runs are listed by blind id only, so the audit sample is drawn without the key.
    runs = sorted(f"{q}/{os.path.splitext(f)[0]}" for q in os.listdir(os.path.join(S, "v10score", "blind"))
                  for f in os.listdir(os.path.join(S, "v10score", "blind", q)))
    sample = random.Random(42).sample(runs, round(0.1 * len(runs)))
    json.dump(sample, open(os.path.join(S, "v10key", "audit_sample.json"), "w"), indent=1)
    print(len(runs), "runs;", len(sample), "in audit sample")
    sys.exit()


def tally(n, strict=True):
    cfg = ROUNDS[n]
    key = json.load(open(os.path.join(S, f"v{n}key", "key.json")))["key"]
    rows = load_scores(n)
    if n == 6:  # v6 predates C_strict; it equals C there by construction.
        for r in rows:
            r.setdefault("C_strict", r.get("C"))
    seen, errors = {}, []
    for r in rows:
        q, code = r["run"].split("/")
        if code in seen:
            errors.append(f"duplicate {r['run']}")
        seen[code] = r
        if code not in key:
            errors.append(f"unknown code {r['run']}")
            continue
        if key[code]["q"] != q:
            errors.append(f"item mismatch {r['run']} vs key {key[code]['q']}")
        for f in ("C", "C_strict", "D", "P"):
            if r.get(f) not in (0, 1):
                errors.append(f"{r['run']} {f}={r.get(f)!r}")
        if q in cfg["S"]:
            if r.get("S") not in (0, 1):
                errors.append(f"{r['run']} S={r.get('S')!r} but item is S-scored")
        elif r.get("S") != "NA":
            errors.append(f"{r['run']} S={r.get('S')!r} but item is not S-scored")
        if q in cfg["traps"] and r.get("C_strict") != r.get("C"):
            errors.append(f"{r['run']} trap with C_strict != C")
        if r.get("C_strict") == 1 and r.get("C") == 0:
            errors.append(f"{r['run']} C_strict=1 but C=0")
        if type(r.get("S")) is bool or any(type(r.get(f)) is bool for f in ("C", "C_strict", "D", "P")):
            errors.append(f"{r['run']} boolean score")
        if r.get("mentions_agent_tools") not in ("yes", "no"):
            errors.append(f"{r['run']} mentions_agent_tools={r.get('mentions_agent_tools')!r}")
        ev = r.get("evidence")
        if not isinstance(ev, dict) or any(not isinstance(ev.get(f), str) or not ev.get(f).strip()
                                           for f in ("C", "D", "P", "S")):
            errors.append(f"{r['run']} evidence missing or incomplete")
        if not isinstance(r.get("key_numbers"), str):
            errors.append(f"{r['run']} key_numbers missing")
    # The key itself must cover the full design, not only whatever was blinded.
    combos = {(v["host"], v["q"], v["rep"], v["arm"]) for v in key.values()}
    design = {(h, f"Q{i:02d}", rep, a) for h in ("astra", "luna") for i in range(1, cfg["items"] + 1)
              for rep in "123" for a in "AB"}
    if combos != design or len(key) != len(design):
        errors.append(f"key covers {len(combos)} of {len(design)} design cells ({len(key)} codes)")
    missing = sorted(set(key) - set(seen))
    errors += [f"no score for {key[c]['q']}/{c}" for c in missing]
    if errors and strict:
        print(f"v{n}: {len(errors)} validation errors")
        for e in errors[:40]:
            print("  ", e)
        sys.exit(1)
    t = {c: {"C": 0, "C_strict": 0, "D": 0, "P": 0, "S": 0, "Traps": 0, "tools_yes": 0, "n": 0,
             "sec": [], "tok": []} for c in CELLS}
    for code, r in seen.items():
        k = key[code]
        cell = t[(k["host"], k["arm"])]
        cell["n"] += 1
        for f in ("C", "C_strict", "D", "P"):
            cell[f] += r[f]
        if r["S"] in (0, 1):
            cell["S"] += r["S"]
        if k["q"] in cfg["traps"]:
            cell["Traps"] += r["C"]
        cell["tools_yes"] += r.get("mentions_agent_tools") == "yes"
        rj = os.path.join(k.get("run_dir", ""), "run.json")
        if os.path.exists(rj):
            meta = json.load(open(rj))
            if meta.get("seconds") is not None: cell["sec"].append(meta["seconds"])
            if meta.get("tokens") is not None: cell["tok"].append(meta["tokens"])
    for cell in t.values():
        cell["DPS"] = cell["D"] + cell["P"] + cell["S"]
        cell["med_sec"] = round(statistics.median(cell["sec"])) if cell["sec"] else None
        cell["med_tok"] = round(statistics.median(cell["tok"])) if cell["tok"] else None
    return t, errors


def show(n, t):
    cfg = ROUNDS[n]
    print(f"\n== v{n}  (C, C_strict, D, P of {cfg['items'] * 3}; S of {len(cfg['S']) * 3}; "
          f"Traps of {len(cfg['traps']) * 3})")
    fields = ["n", "C", "C_strict", "D", "P", "S", "DPS", "Traps", "tools_yes", "med_sec", "med_tok"]
    print("metric".ljust(10) + "".join(f"{h} {a}".rjust(12) for h, a in CELLS))
    for f in fields:
        print(f.ljust(10) + "".join(str(t[c][f]).rjust(12) for c in CELLS))


def per_item(n):
    key = json.load(open(os.path.join(S, f"v{n}key", "key.json")))["key"]
    out = {}
    for r in load_scores(n):
        q, code = r["run"].split("/")
        k = key[code]
        cell = out.setdefault(q, {f"{h} {a}": [0, 0, 0] for h, a in CELLS})[f"{k['host']} {k['arm']}"]
        cell[0] += r["C"]
        cell[1] += r["D"] + r["P"] + (r["S"] if r["S"] in (0, 1) else 0)
        cell[2] += 1
    print(f"\n== v{n} per item: C / D+P+S (runs)")
    for q in sorted(out):
        print(q.ljust(5) + "".join(f"{v[0]}/{v[1]} ({v[2]})".rjust(14) for v in out[q].values()))


if MODE == "prior":
    # Self-check: reproduce the recorded v6-v9 tallies before any v10 score exists.
    for n in (6, 7, 8, 9):
        t, errs = tally(n, strict=False)
        show(n, t)
        print(f"v{n} validation issues: {len(errs)}", errs[:10])
    sys.exit()

t10, _ = tally(10)
show(10, t10)
per_item(10)


def item_bootstrap(n, host, metric, reps=10000, seed=42):
    """Sum over items of (B - A); percentile 95% CI from resampling items (seed 42)."""
    key = json.load(open(os.path.join(S, f"v{n}key", "key.json")))["key"]
    diff = {}
    for r in load_scores(n):
        q, code = r["run"].split("/")
        k = key[code]
        if k["host"] != host:
            continue
        if metric == "DPS":
            value = r["D"] + r["P"] + (r["S"] if r["S"] in (0, 1) else 0)
        elif metric == "Traps":
            if q not in ROUNDS[n]["traps"]:
                continue
            value = r["C"]
        else:
            value = r[metric]
        diff[q] = diff.get(q, 0) + (value if k["arm"] == "B" else -value)
    items = sorted(diff)
    rng = random.Random(seed)
    sums = sorted(sum(diff[rng.choice(items)] for _ in items) for _ in range(reps))
    return sum(diff.values()), sums[int(0.025 * reps)], sums[int(0.975 * reps) - 1]


A, B = t10[("astra", "A")], t10[("astra", "B")]
a, b = t10[("luna", "A")], t10[("luna", "B")]
MARGIN = 3  # of 72 runs per cell, pre-registered
print("\n== v10 pre-registered questions")
for host, (X, Y) in (("astra", (A, B)), ("luna", (a, b))):
    for metric in ("C", "C_strict"):
        print(f"1 {host}: {metric} non-inferior (B >= A-{MARGIN}): {Y[metric]} vs {X[metric]} -> {Y[metric] >= X[metric] - MARGIN}")
    print(f"2 {host}: D+P+S B > A: {Y['DPS']} vs {X['DPS']} -> {Y['DPS'] > X['DPS']}")
    print(f"3 {host}: traps B >= A: {Y['Traps']} vs {X['Traps']} -> {Y['Traps'] >= X['Traps']}")
print("\n== v10 item-bootstrap B - A (sum over 24 items; 95% percentile CI; 10,000 resamples, seed 42)")
for host in ("astra", "luna"):
    for metric in ("C", "C_strict", "DPS", "Traps"):
        est, lo, hi = item_bootstrap(10, host, metric)
        print(f"{host} {metric}: {est:+d} ({lo:+d} to {hi:+d})")

# Pooled = descriptive sum of recorded scorer scores across rounds with different agent versions,
# items and rubric clarifications; v10 is the primary, run-once evidence (D-267).
pooled = {c: {"C": 0, "C_of": 0, "DPS": 0, "Traps": 0, "Traps_of": 0} for c in CELLS}
for n in (6, 7, 8, 9, 10):
    if n == 10:
        t = t10
    else:
        t, errs = tally(n, strict=False)
        show(n, t)
        print(f"v{n} validation issues (recorded rounds, scored under earlier rules): {len(errs)}", errs[:10])
    for c in CELLS:
        pooled[c]["C"] += t[c]["C"]
        pooled[c]["C_of"] += ROUNDS[n]["items"] * 3
        pooled[c]["DPS"] += t[c]["DPS"]
        pooled[c]["Traps"] += t[c]["Traps"]
        pooled[c]["Traps_of"] += len(ROUNDS[n]["traps"]) * 3
print("\n== pooled v6-v10 (descriptive sum of recorded scorer scores; not harmonised)")
for c in CELLS:
    print(c, pooled[c])
json.dump({"v10": {f"{h} {a}": {k: v for k, v in t10[(h, a)].items() if k not in ("sec", "tok")}
                   for h, a in CELLS},
           "pooled": {f"{h} {a}": pooled[(h, a)] for h, a in CELLS}},
          open(os.path.join(S, "v10key", "tally.json"), "w"), indent=1)
