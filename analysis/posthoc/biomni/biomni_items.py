import csv,json,collections,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent)); from biomni_all import boot
E=Path.home()/"pca_agent_eval"; res={}
for name,f,drop in(("v1","scores/pcab_qwen.tsv",{"P01"}),("v2","scores_v2/qwen.tsv",set()),("eval1","scores/eval1_qwen.tsv",{"E377"})):
    R=[r for r in csv.DictReader((E/f).open(),delimiter="\t") if r["item"] not in drop]; s=collections.defaultdict(dict); st=collections.Counter()
    for r in R: s[(r["item"],r["repeat"])][r["system"]]=float(r["reward"]); st[(r["system"],r["status"])]+=1
    keys=sorted(s); o={"n":len(keys),"correct":{a:sum(s[k][a] for k in keys) for a in "ABC"},"status":{f"{a}:{b}":c for (a,b),c in sorted(st.items())}}
    items=sorted({k[0] for k in keys})
    for nm,(x,y) in {"biomni_minus_alone":("C","A"),"agent_minus_alone":("B","A"),"agent_minus_biomni":("B","C")}.items():
        o[nm]=boot([sum(s[k][x]-s[k][y] for k in keys if k[0]==i) for i in items],tot=True)
    cat=collections.defaultdict(lambda:collections.Counter()); [cat[r["category"]].update({r["system"]:float(r["reward"]),"n":1 if r["system"]=="A" else 0}) for r in R]; o["cat"]={k:dict(v) for k,v in cat.items()}
    if name=="eval1": o["per_item"]={i:{a:[s[k][a] for k in keys if k[0]==i] for a in "ABC"} for i in items}
    res[name]=o; print(name,json.dumps(o))
json.dump(res,open(E/"paper_posthoc/biomni_items.json","w"),indent=1)
