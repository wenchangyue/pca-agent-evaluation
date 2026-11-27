import importlib.util, json, sys, tempfile
from collections import Counter
from pathlib import Path
R = Path("/Users/wenchang/prostate cancer agent"); sys.path.insert(0, str(R / "scripts/eval"))
spec = importlib.util.spec_from_file_location("pb", R / "scripts/eval/process_bench.py"); pb = importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
import redact
P = Path.home() / "pca_agent_eval/pcab11"
res = {"A": Counter(), "B": Counter()}; nres = Counter(); changed = Counter(); examples = []
for run in sorted(P.glob("fin[123]_*")):
    if not run.is_dir(): continue
    for t in sorted(run.glob("P11-*")):
        for arm in "AB":
            d = t / arm
            if not (d / "run.json").exists(): continue
            with tempfile.TemporaryDirectory() as tmp:
                pb.bundle(d, Path(tmp) / "s")
                pre = redact.residual(Path(tmp) / "s")
                c = redact.redact_dir(Path(tmp) / "s"); changed[arm] += c > 0
                r = redact.residual(Path(tmp) / "s")
                res[arm].update({k for _, k, _ in r}); nres[arm] += bool(r)
                nres[arm + "_pre"] += bool(pre)
                examples += [(run.name, t.name, arm, *x) for x in r]
print("bundles changed", dict(changed)); print("bundles with residual broad marker", dict(nres))
for a in "AB": print(a, res[a].most_common(20))
json.dump(examples, open("residual_examples.json", "w"), indent=0)
