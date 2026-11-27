"""Step 1 of v10 scoring: check that every run finished, then verify and split the sealed answers.

Usage: python3 open_sealed.py <scratchpad> <repo>

The sealed file is opened only when runs_done.require() passes for all 288 runs.
"""
import hashlib
import json
import os
import re
import sys

S, REPO = sys.argv[1], sys.argv[2]
SEALED = os.path.join(REPO, "tmp", "scouting", "S-14_SEALED_answers_2026-10-17e.md")
SHA = "6ae929a23a55148e1081c12a36bfe8acf5ef39b4a29a0357b0661a675d346711"
OUT = os.path.join(S, "v10score")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import runs_done  # noqa: E402

runs_done.require(S)

data = open(SEALED, "rb").read()
digest = hashlib.sha256(data).hexdigest()
print("sealed sha256", digest, "MATCH" if digest == SHA else "MISMATCH")
if digest != SHA:
    sys.exit("Hash mismatch; stop.")

text = data.decode("utf-8")
parts = re.split(r"(?m)^## (Q\d\d)\b.*$", text)
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "SEALED_PREAMBLE.md"), "w", encoding="utf-8").write(parts[0])
items = {}
for q, body in zip(parts[1::2], parts[2::2]):
    path = os.path.join(OUT, f"sealed_{q}.md")
    if os.path.exists(path):
        sys.exit(f"{path} exists; refusing to overwrite.")
    open(path, "w", encoding="utf-8").write(f"## {q}\n{body}")
    # Field labels only (bold text ending in a colon), so the category can be read from format.
    items[q] = sorted(set(re.findall(r"\*\*([^*\n]{1,60}?):?\*\*:?", body)))
missing = [f"Q{i:02d}" for i in range(1, 25) if f"Q{i:02d}" not in items]
print("split items:", len(items), "missing:", missing)
for q in sorted(items):
    print(f"  {q}: {items[q]}")
