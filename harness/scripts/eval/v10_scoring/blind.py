"""Step 2: copy v10 answers to random codes for arm-blind scoring. The key stays outside v10score/.

Usage: python3 blind.py <scratchpad>
"""
import glob
import json
import os
import random
import re
import sys

S = sys.argv[1]
out = os.path.join(S, "v10score", "blind")
key_path = os.path.join(S, "v10key", "key.json")
if os.path.exists(out) and os.listdir(out):
    sys.exit(f"{out} is not empty; refusing to re-blind.")
os.makedirs(out, exist_ok=True)
os.makedirs(os.path.dirname(key_path), exist_ok=True)
random.seed(10)  # round-specific seed
paths = sorted(glob.glob(os.path.join(S, "v10_*_g?", "R10Q*_r*", "[AB]", "ANSWER.md")))
codes = random.sample(range(10000, 99999), len(paths))
key = {}
for path, code in zip(paths, codes):
    m = re.search(r"v10_(astra|luna)_g\d/R10(Q\d\d)_r(\d)/([AB])/ANSWER.md$", path)
    host, q, rep, arm = m.groups()
    dest = os.path.join(out, q, f"{code}.md")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    # Content is copied as written; only the path (host, repeat, arm) is hidden.
    open(dest, "w", encoding="utf-8").write(open(path, encoding="utf-8").read())
    key[str(code)] = {"host": host, "q": q, "rep": rep, "arm": arm,
                      "run_dir": os.path.dirname(path)}
expected = {f"{h}{q}{r}{a}" for h in ("astra", "luna") for q in [f"Q{i:02d}" for i in range(1, 25)]
            for r in "123" for a in "AB"}
missing = sorted(expected - {f"{v['host']}{v['q']}{v['rep']}{v['arm']}" for v in key.values()})
json.dump({"key": key, "missing": missing}, open(key_path, "w"), indent=1)
per_q = {q: len(os.listdir(os.path.join(out, q))) for q in sorted(os.listdir(out))}
print(len(key), "anonymised; missing:", missing)
print("per item:", per_q)
