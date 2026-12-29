#!/usr/bin/env python3
"""Biomni C (MiniMax-M3) rerun after the 2026-11-03 05:41 Token Plan stop (error 2056): every C run failed in ~9 s.
S-27 rule: an infrastructure stop is archived and rerun once. Wait for the quota (probe every 30 min, at most 24),
move finC_mm3 to finC_mm3_infra_first_attempt, rerun the C arm once. Reuses mm3_recover's probe and log."""
import subprocess
import time
from pathlib import Path

import mm3_recover as m

E = m.E; REPO = m.REPO; C = E / "finC_mm3"; FIRST = E / "finC_mm3_infra_first_attempt"


def main():
    m.log("C rerun: start")
    for _ in range(24):
        if m.probe():
            m.log("C rerun: probe ok"); break
        time.sleep(1800)
    else:
        m.log("C rerun: service still unavailable after 24 probes; stopping"); return
    if not FIRST.exists():
        C.rename(FIRST); (E / "finC_mm3.done").rename(FIRST / "finC_mm3.done")
    rc = subprocess.call([str(REPO / "external/biomni_compare/.venv/bin/python"), str(REPO / "scripts/eval/biomni_eval1_runner.py"),
                          "--tasks", str(E / "cal/s27_tasks.json"), "--out", str(C), "--model", "MiniMax-M3",
                          "--data", str(REPO / "external/biomni_compare/data"), "--max-minutes", "60"], cwd=REPO,
                         stdout=(E / "finC_mm3_rerun.log").open("a"), stderr=subprocess.STDOUT)
    (E / "finC_mm3.done").write_text(f"exit={rc}\n"); m.log(f"C rerun: Biomni C exit {rc}; done")


if __name__ == "__main__":
    main()
