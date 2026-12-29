import json,sys
sys.argv=["x","none"]
import run_v2 as m
new={(x["test"],x["run"],x["task"],x["arm"]):x["masked"] for x in m.score(original=True)}
old={(root,x["run"],x["task"],x["arm"]):x["masked"] for root,f in (("pcab11",m.E/"paper_posthoc/masked/masked_rows.json"),("pcab12_frontier",m.E/"pcab12_frontier/masked/masked_rows.json")) for x in json.loads(f.read_text())}
print("identical",sum(new[k]==old[k] for k in old),"of",len(old),len(new)); print([(k,new[k],old[k]) for k in old if new[k]!=old[k]][:5])
