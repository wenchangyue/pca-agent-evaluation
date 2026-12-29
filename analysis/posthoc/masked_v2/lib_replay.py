"""Three more failed replays: a compiled library inside a package folder that the host delivered was not copied, although the
package's Python files were, so the script skipped its installation step. Replay without that folder, as in a clean directory."""
import importlib.util,json,shutil,sys,tempfile
from pathlib import Path
R=Path("DEVELOPMENT_REPOSITORY"); E=Path.home()/"pca_agent_eval"; sys.path.insert(0,str(R/"scripts/eval"))
s=importlib.util.spec_from_file_location("pb",R/"scripts/eval/process_bench.py"); pb=importlib.util.module_from_spec(s); s.loader.exec_module(pb); out=[]
for root,run,task,arm,lib in (("pcab10","fin3_luna","P10-T11","A",".analysis_deps"),("pcab12_frontier","fin1_astra63","P11-T8","A","deps"),("pcab12_frontier","fin2_astra63","P11-T8","A","lib")):
    src=E/root/run/task/arm; J=E/root/"sealed/judge_runs"
    with tempfile.TemporaryDirectory(prefix="lib-") as tmp:
        d=Path(tmp)/"arm"; d.mkdir(); base=[r for r in pb.code_files(src) if r.parts[0]!=lib]
        for rel in base+[Path("results.json")]: (d/rel).parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src/rel,d/rel)
        o=pb.code_files; pb.code_files=lambda a:base; rec=pb.replay(d,20); pb.code_files=o; log=(d/"replay/replay.log").read_text(errors="replace")[-250:]
    sc=[x[2] for x in json.load(open(J/"majority_scores_A.json")) if x[0]==run and x[1]==task][0]
    out.append(dict(root=root,run=run,task=task,arm=arm,library=lib,exit=rec["exit"],match=rec["matches_submission"],official=sc,tail=log)); print(out[-1])
import os
json.dump({"PATH":os.environ["PATH"],"runs":out},open(sys.argv[1],"w"),indent=1)
