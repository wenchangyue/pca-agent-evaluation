"""Submission fingerprint for verdict caching (D-281 review fix, 2026-10-31).
A cached verdict is valid only for the exact material the judge saw: the blinded bundle (outputs, code,
tables, inventory, replay record), the completion record, the task rubric, the judge prompt and the question."""
import hashlib, importlib.util, json, tempfile
from pathlib import Path
S = Path.home() / "pca_agent_eval/pcab12_frontier/sealed"; R = Path("/Users/wenchang/prostate cancer agent")
_spec = importlib.util.spec_from_file_location("pb", R / "scripts/eval/process_bench.py")
pb = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(pb)
def fingerprint(arm_dir, task):
    arm_dir = Path(arm_dir); h = hashlib.sha256()
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "b"
        pb.bundle(arm_dir, dest, question=(S / "judge_runs" / f"question_{task}.md").read_text())
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                h.update(str(p.relative_to(dest)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    for p in (arm_dir / "run.json", S / "judge_runs" / f"rubric_{task}.json", S / "judge_prompt.md"):
        h.update(p.name.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()
def sidecar(verdict): return Path(str(verdict)[:-5] + ".fp")
def valid(verdict, fp):
    v = Path(verdict); s = sidecar(v)
    return v.exists() and s.exists() and s.read_text().strip() == fp and "verdicts" in json.loads(v.read_text())
