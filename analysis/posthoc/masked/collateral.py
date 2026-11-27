import importlib.util, json, sys, tempfile, statistics as st
from pathlib import Path
R = Path("/Users/wenchang/prostate cancer agent"); sys.path.insert(0, str(R / "scripts/eval"))
spec = importlib.util.spec_from_file_location("pb", R / "scripts/eval/process_bench.py"); pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
import redact
P = Path.home() / "pca_agent_eval/pcab11"; rows = []
for run in sorted(P.glob("fin[123]_*")):
    if not run.is_dir(): continue
    for t in sorted(run.glob("P11-*")):
        for arm in "AB":
            d = t / arm
            if not (d / "run.json").exists(): continue
            with tempfile.TemporaryDirectory() as tmp:
                b = Path(tmp) / "s"; pb.bundle(d, b)
                before = {n: (b / n).read_text(errors="replace") for n in ("REPORT.md", "ANSWER.md") if (b / n).exists()}
                bad_json = 0
                redact.redact_dir(b)
                for f in b.rglob("*.json"):
                    try: json.loads(f.read_text())
                    except ValueError: bad_json += 1
                after = {n: (b / n).read_text(errors="replace") for n in before}
                rows.append(dict(run=run.name, task=t.name, arm=arm, before=sum(map(len, before.values())),
                                 removed=sum(len(before[n]) - len(after[n]) for n in before), bad_json=bad_json))
json.dump(rows, open("collateral.json", "w"), indent=0)
for a in "AB":
    s = [r for r in rows if r["arm"] == a]
    frac = [r["removed"] / r["before"] for r in s if r["before"]]
    print(a, "n", len(s), "median % of report/answer chars removed", round(100 * st.median(frac), 2), "max", round(100 * max(frac), 1),
          "bundles >5%", sum(f > .05 for f in frac), "invalid json files", sum(r["bad_json"] for r in s))
