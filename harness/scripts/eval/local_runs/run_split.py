"""Run the full local pytest suite in 4 parallel groups of test files.

Usage: run_split.py REPO OUTDIR PYTHON
Prints `seconds=N failures=K` (K = groups with a nonzero exit) and each group's last line.
"""
import subprocess
import sys
import time
from pathlib import Path

repo, out, python = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
files = sorted((repo / "tests").rglob("test_*.py"), key=lambda p: -p.stat().st_size)
groups = [[] for _ in range(4)]
for i, f in enumerate(files):  # snake order balances size
    groups[i % 8 if i % 8 < 4 else 7 - i % 8].append(str(f.relative_to(repo)))
start = time.time()
procs = [subprocess.Popen([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *g], cwd=repo,
                          stdout=(out / f"g{i}.out").open("w"), stderr=subprocess.STDOUT)
         for i, g in enumerate(groups)]
codes = [p.wait() for p in procs]
print(f"seconds={round(time.time() - start)} failures={sum(c != 0 for c in codes)}")
for i in range(4):
    lines = [l for l in (out / f"g{i}.out").read_text().splitlines() if l.strip()]
    print(lines[-1] if lines else "")
