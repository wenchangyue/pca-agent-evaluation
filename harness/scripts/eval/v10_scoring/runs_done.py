"""Shared completion gate: the sealed file may be read only when every v10 run has finished."""
import glob
import json
import os

EXPECTED = [(h, f"Q{i:02d}", r, a) for h in ("astra", "luna") for i in range(1, 25)
            for r in "123" for a in "AB"]


def check(S):
    """Return (blocking, notes). Blocking: missing dir, run.json, exit still null, or no answer."""
    blocking, notes = [], []
    for h, q, r, a in EXPECTED:
        hits = glob.glob(os.path.join(S, f"v10_{h}_g?", f"R10{q}_r{r}", a))
        tag = f"{h} {q} r{r} {a}"
        if len(hits) != 1:
            blocking.append(f"{tag}: {len(hits)} run dirs")
            continue
        d = hits[0]
        rj = os.path.join(d, "run.json")
        if not os.path.exists(rj):
            blocking.append(f"{tag}: no run.json")
            continue
        meta = json.load(open(rj))
        # The runner writes run.json with exit=null before the host starts.
        if meta.get("exit") is None:
            blocking.append(f"{tag}: exit is null (still running or killed)")
        elif meta.get("exit") != 0 or meta.get("timed_out"):
            notes.append(f"{tag}: exit={meta.get('exit')} timed_out={meta.get('timed_out')}")
        ans = os.path.join(d, "ANSWER.md")
        if not os.path.exists(ans) or os.path.getsize(ans) == 0:
            blocking.append(f"{tag}: no or empty ANSWER.md")
        if not os.path.exists(os.path.join(d, "events.jsonl")):
            notes.append(f"{tag}: no events.jsonl")
    return blocking, notes


def require(S):
    blocking, notes = check(S)
    print(f"runs expected {len(EXPECTED)}; blocking {len(blocking)}; notes {len(notes)}")
    for x in blocking + notes:
        print("  ", x)
    if blocking:
        raise SystemExit("Runs not all finished; sealed file NOT opened.")
