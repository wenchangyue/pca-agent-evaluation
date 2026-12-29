#!/usr/bin/env python3
"""D-292 analysis, as pre-registered (docs/validation/FRONTIER_HOSTS_S28_PREREG_2026-12-28.md). Written before any score was read.
Primary: paired study-level bootstrap (10,000 resamples, seed 42) of B - A, 97.5% CI per host. Sensitivity: tasks, paired t, exact sign-flip.
Secondary (95%): frontier A - same-vendor mid-tier B, and frontier A - mid-tier A. All repeated on masked scores."""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy import stats
E=Path(__file__).resolve().parent; O=E.parent/"pcab11"
T=[f"P11-T{i}" for i in range(1,15)]; P=[T[i:i+2] for i in range(0,14,2)]
def boot(d,conf,B=10_000,seed=42):
    rng=np.random.default_rng(seed); d=np.asarray(d,float); s=d[rng.integers(0,len(d),size=(B,len(d)))].mean(axis=1); a=(1-conf)/2
    return [float(d.mean()),float(np.quantile(s,a)),float(np.quantile(s,1-a))]
def official(root):
    return {(r,t,a):s for a in "AB" for r,t,s,_ in json.loads((root/f"sealed/judge_runs/majority_scores_{a}.json").read_text())}
def masked(f): return {(x["run"],x["task"],x["arm"]):x["masked"] for x in json.loads(Path(f).read_text())}
def tm(sc,host,arm):
    return {t:float(np.mean([v for (r,tt,a),v in sc.items() if r.endswith("_"+host) and tt==t and a==arm and v is not None])) for t in T}
def study(x): return np.array([np.mean([x[t] for t in p]) for p in P])
def primary(sc,h):
    A,B=tm(sc,h,"A"),tm(sc,h,"B"); d=study(B)-study(A); n=len(d); t=stats.t.ppf(1-0.0125,n-1)*d.std(ddof=1)/n**.5
    flips=[abs(np.mean(d*np.array(s))) for s in itertools.product([1,-1],repeat=n)]
    loo=[float(np.delete(d,i).mean()) for i in range(n)]
    return {"mean_A":float(study(A).mean()),"mean_B":float(study(B).mean()),"study_975":boot(d,.975),"task_975":boot([B[t_]-A[t_] for t_ in T],.975),
            "t_975":[float(d.mean()-t),float(d.mean()+t)],"perm_p":float(np.mean([f>=abs(d.mean())-1e-9 for f in flips])),"sd":float(d.std(ddof=1)),"leave_one_out":[min(loo),max(loo)],
            "per_study":{p[0]:[float(a),float(b)] for p,a,b in zip(P,study(A),study(B))},"n_runs":{a:sum(1 for (r,_,aa),v in sc.items() if r.endswith("_"+h) and aa==a and v is not None) for a in "AB"},
            "replicate_means":{a:[float(np.mean([sc[(f"fin{i}_{h}",t_,a)] for t_ in T if sc.get((f"fin{i}_{h}",t_,a)) is not None])) for i in (1,2,3)] for a in "AB"}}
def contrast(x,y): return boot(study(x)-study(y),.95)
out={}
sets={"official":(official(E),official(O))}
if (E/"masked/masked_rows.json").exists(): sets["masked"]=(masked(E/"masked/masked_rows.json"),masked("/Users/wenchang/prostate cancer agent/docs/paper/manuscript/posthoc/masked/masked_rows.json"))
for name,(new,old) in sets.items():
    o=out[name]={h:primary(new,h) for h in ("opus56","astra63")}; o["check_test2"]={h:primary(old,h)["study_975"] for h in ("sonnet","luna")}
    for f,m in (("opus56","sonnet"),("astra63","luna")):
        o[f"{f}_A_minus_{m}_B"]=contrast(tm(new,f,"A"),tm(old,m,"B")); o[f"{f}_A_minus_{m}_A"]=contrast(tm(new,f,"A"),tm(old,m,"A"))
(E/"frontier_results.json").write_text(json.dumps(out,indent=1))
for name,o in out.items():
    print("==",name)
    for k,v in o.items():
        if isinstance(v,dict) and "mean_A" in v: print(k,"A %.1f B %.1f"%(v["mean_A"],v["mean_B"]),"B-A",[round(x,1) for x in v["study_975"]],"task",[round(x,1) for x in v["task_975"]],"t",[round(x,1) for x in v["t_975"]],"P",round(v["perm_p"],2),"LOO",[round(x,1) for x in v["leave_one_out"]],"n",v["n_runs"],{q:[round(z,1) for z in w] for q,w in v["replicate_means"].items()})
        else: print(k,v if isinstance(v,dict) else [round(x,1) for x in v])
