"""Every comparison that includes Biomni: with the same model, Biomni minus model alone, agent condition minus model alone, agent condition minus
Biomni. 95% percentile bootstrap (10,000 resamples, seed 42) over the unit named in each row. Also: replays of these runs that stopped on a file the
sandbox had not copied, timeouts, and scores with the execution items credited in those runs."""
import collections,csv,importlib.util,json,re
from pathlib import Path
import numpy as np
E=Path.home()/"pca_agent_eval"; out={}
def boot(d,B=10000,seed=42,tot=False):
    d=np.asarray(d,float); rng=np.random.default_rng(seed); s=d[rng.integers(0,len(d),size=(B,len(d)))]; s=s.sum(1) if tot else s.mean(1); e=d.sum() if tot else d.mean()
    return [round(float(e),4),round(float(np.quantile(s,.025)),4),round(float(np.quantile(s,.975)),4)]
def load(n,p):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
if __name__=="__main__":
  for root,P in(("pcab9","P9"),("pcab10","P10")):
    J=E/root/"sealed/judge_runs"; S={a:json.loads((J/f"majority_scores_{a}.json").read_text()) for a in "ABC"}
    for h in("mm3","qwen"):
        pick={a:{x[1]:x[2] for x in S[a] if re.search(rf"^fin.*{h}",x[0])} for a in "ABC"}
        T=[t for t in(f"{P}-T{i}" for i in range(1,15)) if all(pick[a].get(t) is not None for a in "ABC")]
        v={a:np.array([pick[a][t] for t in T],float) for a in "ABC"}; r={"n_tasks":len(T),"runs":{a:sorted({x[0] for x in S[a] if re.search(rf'^fin.*{h}',x[0])}) for a in "ABC"},"mean":{a:round(float(v[a].mean()),2) for a in "ABC"}}
        for nm,(x,y) in {"biomni_minus_alone":("C","A"),"agent_minus_alone":("B","A"),"agent_minus_biomni":("B","C")}.items():
            d=v[x]-v[y]; r[nm+"|tasks"]=boot(d)
            st=collections.defaultdict(list); [st[(int(t.split("T")[1])+1)//2].append(z) for t,z in zip(T,d)]; r[nm+"|studies"]=boot([np.mean(z) for z in st.values()])
        out[f"{root}|{h}"]=r; print(root,h,json.dumps(r))
