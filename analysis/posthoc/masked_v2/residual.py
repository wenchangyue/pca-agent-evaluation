import sys,json,tempfile,collections,random,importlib.util
from pathlib import Path
R=Path("DEVELOPMENT_REPOSITORY"); sys.path.insert(0,str(R/"scripts/eval"))
spec=importlib.util.spec_from_file_location("pb",R/"scripts/eval/process_bench.py"); pb=importlib.util.module_from_spec(spec); spec.loader.exec_module(pb)
import redact,redact_v2
E=Path.home()/"pca_agent_eval"; ch=collections.Counter(); L=collections.defaultdict(list); col=[]
for root,hs in (("pcab11",("sonnet","luna")),("pcab12_frontier",("opus56","astra63"))):
  for i in(1,2,3):
    for h in hs:
      for t in range(1,15):
        for a in "AB":
          with tempfile.TemporaryDirectory(prefix="dmg-") as tmp:
            b=Path(tmp)/"s"; pb.bundle(E/root/f"fin{i}_{h}/P11-T{t}/{a}",b)
            js=[f for f in b.rglob("*.json")]
            ok=lambda f:(lambda:json.loads(f.read_text()))
            good=[f for f in js if not _bad(f)] if False else js
            before={}
            for f in js:
                try: json.loads(f.read_text(errors="replace")); before[f]=1
                except ValueError: pass
            n=redact_v2.redact_dir(b); ch[(h,a,n>0)]+=1
            for f in before: json.loads(f.read_text(errors="replace"))
            for name,m,line in redact.residual(b): L[(a,m)].append((h,t,name,line))
print(sorted(ch.items())); print({k:len(v) for k,v in L.items()})
random.seed(1)
for k,v in L.items():
    if k[0]=="B":
        for x in random.sample(v,min(18,len(v))): print(k,x[0],x[1],x[2],x[3][:170])
json.dump(sorted(f"{h}|{a}|{c}" for (h,a,c) in ch),open("/dev/null","w"))
