"""Shared /tmp use per run: paths named in executed commands; which were read without being created by that run (candidate cross-run exposure)."""
import json,re,sys,collections
from pathlib import Path
P=re.compile(r"(?:/private)?/tmp/[\w.\-/{}*$]+")
def cmds(f):
    for l in open(f,errors="replace"):
        try:e=json.loads(l)
        except ValueError: continue
        if e.get("type")=="assistant":
            for b in (e.get("message") or {}).get("content") or []:
                if isinstance(b,dict) and b.get("type")=="tool_use": yield json.dumps(b.get("input"))
        i=e.get("item") or {}
        if e.get("type")=="item.completed" and i.get("type") in("command_execution","tool_call","file_change"): yield json.dumps(i.get("command") or i.get("arguments") or i.get("changes") or "")
def scan(root,pat):
    use=collections.defaultdict(list)
    for f in sorted(Path(root).glob(pat)):
        paths=collections.OrderedDict()
        for c in cmds(f):
            for m in P.finditer(c):
                p=m.group(0).replace("/private","").rstrip("./*"); 
                if "claude-501" in p: continue
                paths.setdefault("/".join(p.split("/")[:4]),c)
        if paths: use["/".join(f.parts[-4:-1])]=paths
    return use
if __name__=="__main__":
    u=scan(sys.argv[1],sys.argv[2]); print("runs using /tmp:",len(u)); owner=collections.defaultdict(list)
    for r,ps in u.items():
        for p in ps: owner[p].append(r)
    for p,rs in sorted(owner.items(),key=lambda x:-len(x[1])):
        if len(rs)>1: print(len(rs),p,rs[:6])
