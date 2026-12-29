"""Post hoc: replay again the 10 runs whose replay failed on a delivered file that the harness had not copied, now with that file (and any
further delivered file the replay reports missing, up to 3 rounds). Works on a temporary copy; official records are not touched."""
import importlib.util,json,re,shutil,sys,tempfile
from pathlib import Path
R=Path("DEVELOPMENT_REPOSITORY"); E=Path.home()/"pca_agent_eval"; sys.path.insert(0,str(R/"scripts/eval"))
spec=importlib.util.spec_from_file_location("pb",R/"scripts/eval/process_bench.py"); pb=importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
orig=pb.code_files; out=[]
for m in [x for x in json.loads((E/"masked_v2/replay_missing.json").read_text()) if x["hit"]]:
    src=E/m["root"]/m["run"]/m["task"]/m["arm"]; extra=[Path(h) for h in m["hit"] if h!="table2.jpg"]
    with tempfile.TemporaryDirectory(prefix="rwf-") as tmp:
        d=Path(tmp)/"arm"; d.mkdir()
        for rel in list(orig(src))+[Path("results.json")]:
            (d/rel).parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src/rel,d/rel)
        for rnd in range(3):
            for e in extra: (d/e).parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src/e,d/e)
            pb.code_files=lambda a:[*orig(a),*extra]
            rec=pb.replay(d,20); log=(d/"replay/replay.log").read_text(errors="replace")[-3000:]
            if rec["exit"]==0: break
            new=[p.relative_to(src) for p in src.rglob("*") if p.is_file() and not set(p.relative_to(src).parts)&{"replay",".venv","runs"} and p.name in log and p.relative_to(src) not in extra and not (d/p.relative_to(src)).exists()]
            if not new: break
            extra+=new
        out.append({k:m[k] for k in("root","run","task","arm")}|{"files":[str(x) for x in extra],"exit":rec["exit"],"match":rec["matches_submission"],"tail":log[-300:]}); print(out[-1],flush=True)
(E/"masked_v2/replay_with_files.json").write_text(json.dumps(out,indent=1))
