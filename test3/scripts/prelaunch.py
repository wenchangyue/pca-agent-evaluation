import hashlib,json,subprocess,sys,time
from pathlib import Path
E=Path.home()/"pca_agent_eval/pcab12_frontier"; R=Path("/Users/wenchang/prostate cancer agent"); m=json.loads((E/"launch_manifest.json").read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bad=[k for k,v in m["sha256"].items() if sha((R if k.startswith(("scripts/","docs/","config/")) else E)/k)!=v]
if subprocess.run(["git","-C",str(R),"diff","--quiet","329edae","HEAD","--","src/"]).returncode: bad.append("src")
if subprocess.run(["git","-C",str(R),"diff","--quiet","HEAD","--","scripts/eval","docs/validation/FRONTIER_HOSTS_S28_PREREG_2026-12-28.md"]).returncode: bad.append("uncommitted")
inst=next(Path.home().glob(".local/share/uv/tools/prostate-cancer-research-agent/lib/python*/site-packages/pca_research_agent"))
h=hashlib.sha256()
for p in sorted(x for x in inst.rglob("*") if x.is_file() and "__pycache__" not in x.parts): h.update(str(p.relative_to(inst)).encode()+b"\0"+hashlib.sha256(p.read_bytes()).digest())
if h.hexdigest()!=m["installed_tree_sha256"]: bad.append("installed agent")
print(time.strftime("%F %T"),"OK" if not bad else bad, subprocess.run(["git","-C",str(R),"rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()); sys.exit(bool(bad))
